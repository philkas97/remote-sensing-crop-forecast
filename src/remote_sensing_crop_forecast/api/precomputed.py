"""The weekly precompute: field outlooks of known fields, in a file the API serves.

`scripts/precompute_outlooks.py` runs `run_precompute` over the fields listed in
`settings.known_fields_file`; each outlook is computed by the forecast endpoint's own
season path (`app.precompute_entry`), so a precomputed outlook and a live one cannot
differ. The forecast endpoint serves an outlook from `settings.outlook_file` when it
is fresh for the request (`fresh_entry`) and computes it live otherwise.

The file is JSON, `format` "rscf-field-outlooks", `format_version` 1. The version is
bumped only by a change that breaks a reader; new keys do not bump it, and readers
ignore keys they do not know. Events, crop dates, the departure alert and the
productivity index are in the format from version 1 on; the field outlook fills the
first three (v3 practical T4, T8, T9) and the API serves them as the live path does
(T12). The productivity index stays empty: it failed its test (T10).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from remote_sensing_crop_forecast.forecast.field_outlook import (
    CropDate,
    DepartureAlert,
    Event,
    FieldOutlook,
)
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.api.schemas import ForecastRequest
    from remote_sensing_crop_forecast.field import FieldExtractor
    from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel
    from remote_sensing_crop_forecast.sources import InvekosSource

logger = logging.getLogger(__name__)

FORMAT = "rscf-field-outlooks"
FORMAT_VERSION = 1

#: A precomputed outlook older than this is not served: the precompute runs weekly,
#: and a day's slack covers a run that finished late.
MAX_AGE = timedelta(days=8)

#: How far, in degrees, a request's field centre may lie from the precomputed one
#: (about 10 m): the explorer sends the centre of the parcel's bounding box, which the
#: precompute computes the same way, so they agree to rounding.
CENTRE_TOLERANCE_DEG = 1e-4

#: How far a request's latest observation may differ from the precomputed one. The
#: file and the field mean carry four decimals.
VALUE_TOLERANCE = 1e-3

#: The explorer's default range of a season (`frontend/src/App.tsx`).
SEASON_START = (3, 1)
SEASON_END = (10, 28)


class KnownField(BaseModel):
    """A field the weekly precompute computes the outlook for.

    The coordinates are a point inside the parcel; INVEKOS cannot be searched by
    parcel id (attribute filters are ignored, `InvekosSource.list_parcels`), so the
    parcel is found at the point and `parcel_id`, if given, checks it. `snar_code`
    overrides the crop INVEKOS declares for the year.
    """

    name: str | None = None
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    parcel_id: str | None = None
    snar_code: str | None = None


class _KnownFields(BaseModel):
    fields: list[KnownField]


def load_known_fields(path: Path | str) -> list[KnownField]:
    """The known fields of a config file: `{"fields": [{"lat": .., "lon": .., ...}]}`."""
    return _KnownFields.model_validate_json(Path(path).read_text()).fields


@dataclass(frozen=True, eq=False)
class OutlookEntry:
    """One field's precomputed outlook and what it was computed from.

    `as_of`, `hindcast_from`, `last_observed` and `last_value` describe the request
    the outlook answers, on its 5-day grid: the as-of date is its last grid step (or
    the crop's forecast date, when the season was over), the last observation the
    latest clear step on or before it.
    """

    lat: float
    lon: float
    snar_code: str
    metric: str
    step_days: int
    last_observed: date
    last_value: float
    outlook: FieldOutlook
    computed_at: datetime
    model: str
    name: str | None = None
    parcel_id: str | None = None
    hindcast_from: date | None = None
    field_errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Lookup:
    """What a forecast request asks for, in the terms an entry is matched on."""

    lat: float | None
    lon: float | None
    parcel_id: str | None
    snar_code: str | None
    metric: str
    step_days: int
    as_of: date
    hindcast_from: date | None
    last_observed: date
    last_value: float
    model: str


def fresh_entry(
    entries: Iterable[OutlookEntry], lookup: Lookup, now: datetime | None = None
) -> OutlookEntry | None:
    """The precomputed outlook that answers `lookup`, or `None` to compute it live.

    Fresh means: the same field (parcel id, or the field centre within
    `CENTRE_TOLERANCE_DEG`), crop, metric and step; the same as-of date and hindcast
    date as the live path would use; the same latest observation, date and value, so
    the precompute saw every scene the request has and the request is the field mean
    it computed (not one cell, not another range end); the model now loaded; and
    computed within `MAX_AGE`.
    """
    now = now or datetime.now(UTC)
    for entry in entries:
        if lookup.parcel_id is not None and entry.parcel_id is not None:
            same_field = lookup.parcel_id == entry.parcel_id
        elif lookup.lat is not None and lookup.lon is not None:
            same_field = (
                abs(lookup.lat - entry.lat) <= CENTRE_TOLERANCE_DEG
                and abs(lookup.lon - entry.lon) <= CENTRE_TOLERANCE_DEG
            )
        else:
            same_field = False
        if (
            same_field
            and entry.snar_code == lookup.snar_code
            and entry.metric == lookup.metric
            and entry.step_days == lookup.step_days
            and entry.outlook.as_of == lookup.as_of
            and entry.hindcast_from == lookup.hindcast_from
            and entry.last_observed == lookup.last_observed
            and abs(entry.last_value - lookup.last_value) <= VALUE_TOLERANCE
            and entry.model == lookup.model
            and timedelta(0) <= now - entry.computed_at <= MAX_AGE
        ):
            return entry
    return None


# -- the file ----------------------------------------------------------------------


def write_outlooks(
    path: Path | str, entries: Sequence[OutlookEntry], computed_at: datetime
) -> None:
    """Write `entries` to `path`, replacing it in one step so the API never reads half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "computed_at": computed_at.isoformat(),
        "fields": [_entry_to_dict(entry) for entry in entries],
    }
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(payload, stream, separators=(",", ":"))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_outlooks(path: Path | str) -> list[OutlookEntry]:
    """The entries of an outlook file; `ValueError` if it is not one this reader knows."""
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not a field-outlook file")
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported field-outlook format {payload.get('format_version')!r}")
    return [_entry_from_dict(raw) for raw in payload["fields"]]


_CACHE: dict[Path, tuple[int, list[OutlookEntry]]] = {}


def cached_outlooks(path: Path | str) -> list[OutlookEntry]:
    """`read_outlooks`, reread only when the file changed; `[]` when there is none or
    it cannot be read, so a broken file means live forecasts, not failed ones."""
    path = Path(path)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return []
    cached = _CACHE.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    try:
        entries = read_outlooks(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("precomputed outlooks in %s not used: %s", path, exc)
        entries = []
    _CACHE[path] = (stamp, entries)
    return entries


def outlook_to_dict(outlook: FieldOutlook) -> dict[str, Any]:
    """A field outlook as JSON: the fan as quantile rows over `dates`."""
    return {
        "as_of": outlook.as_of.isoformat(),
        "crop": outlook.crop,
        "dates": [day.isoformat() for day in outlook.dates],
        "quantiles": [round(float(level), 3) for level in QUANTILE_LEVELS],
        "fan": [[round(float(v), 4) for v in row] for row in outlook.fan],
        "calendar_median": [
            None if not np.isfinite(v) else round(float(v), 4) for v in outlook.calendar_median
        ],
        "corrected": outlook.corrected,
        "memory_seasons": outlook.memory_seasons,
        "events": [
            {
                "type": event.type,
                "occurred": event.occurred.isoformat(),
                "detected": event.detected.isoformat(),
                "reaction": event.reaction,
                "restarted": event.restarted,
            }
            for event in outlook.events
        ],
        "crop_dates": [
            {
                "name": crop_date.name,
                "expected": crop_date.expected.isoformat(),
                "earliest": crop_date.earliest.isoformat(),
                "latest": crop_date.latest.isoformat(),
            }
            for crop_date in outlook.crop_dates
        ],
        "alert": None
        if outlook.alert is None
        else {
            "active": outlook.alert.active,
            "since": None if outlook.alert.since is None else outlook.alert.since.isoformat(),
            "below_edge": outlook.alert.below_edge,
        },
        "productivity": outlook.productivity,
        "scored_from": None if outlook.scored_from is None else outlook.scored_from.isoformat(),
    }


def outlook_from_dict(raw: dict[str, Any]) -> FieldOutlook:
    if raw["quantiles"] != [round(float(level), 3) for level in QUANTILE_LEVELS]:
        raise ValueError(f"unexpected quantile levels {raw['quantiles']}")
    alert = raw.get("alert")
    return FieldOutlook(
        as_of=date.fromisoformat(raw["as_of"]),
        crop=raw["crop"],
        dates=tuple(date.fromisoformat(day) for day in raw["dates"]),
        fan=np.array(raw["fan"], dtype=float),
        calendar_median=np.array(
            [np.nan if v is None else v for v in raw["calendar_median"]], dtype=float
        ),
        corrected=bool(raw["corrected"]),
        memory_seasons=int(raw["memory_seasons"]),
        events=tuple(
            Event(
                type=item["type"],
                occurred=date.fromisoformat(item["occurred"]),
                detected=date.fromisoformat(item["detected"]),
                reaction=item["reaction"],
            )
            for item in raw.get("events", [])
        ),
        crop_dates=tuple(
            CropDate(
                name=item["name"],
                expected=date.fromisoformat(item["expected"]),
                earliest=date.fromisoformat(item["earliest"]),
                latest=date.fromisoformat(item["latest"]),
            )
            for item in raw.get("crop_dates", [])
        ),
        alert=None
        if alert is None
        else DepartureAlert(
            active=bool(alert["active"]),
            since=None if alert.get("since") is None else date.fromisoformat(alert["since"]),
            below_edge=alert.get("below_edge"),
        ),
        productivity=raw.get("productivity"),
        scored_from=None
        if raw.get("scored_from") is None
        else date.fromisoformat(raw["scored_from"]),
    )


def _entry_to_dict(entry: OutlookEntry) -> dict[str, Any]:
    return {
        "name": entry.name,
        "parcel_id": entry.parcel_id,
        "lat": entry.lat,
        "lon": entry.lon,
        "snar_code": entry.snar_code,
        "metric": entry.metric,
        "step_days": entry.step_days,
        "last_observed": entry.last_observed.isoformat(),
        "last_value": round(entry.last_value, 4),
        "hindcast_from": None if entry.hindcast_from is None else entry.hindcast_from.isoformat(),
        "computed_at": entry.computed_at.isoformat(),
        "model": entry.model,
        "field_errors": entry.field_errors,
        "outlook": outlook_to_dict(entry.outlook),
    }


def _entry_from_dict(raw: dict[str, Any]) -> OutlookEntry:
    return OutlookEntry(
        name=raw.get("name"),
        parcel_id=raw.get("parcel_id"),
        lat=float(raw["lat"]),
        lon=float(raw["lon"]),
        snar_code=str(raw["snar_code"]),
        metric=raw["metric"],
        step_days=int(raw["step_days"]),
        last_observed=date.fromisoformat(raw["last_observed"]),
        last_value=float(raw["last_value"]),
        hindcast_from=None
        if raw.get("hindcast_from") is None
        else date.fromisoformat(raw["hindcast_from"]),
        computed_at=datetime.fromisoformat(raw["computed_at"]),
        model=raw["model"],
        field_errors=dict(raw.get("field_errors") or {}),
        outlook=outlook_from_dict(raw["outlook"]),
    )


# -- the model a file belongs to ---------------------------------------------------

_FINGERPRINTS: weakref.WeakKeyDictionary[CropSeasonModel, str] = weakref.WeakKeyDictionary()


def model_fingerprint(model: CropSeasonModel) -> str:
    """`CropSeasonModel.fingerprint`, computed once per loaded model: a refitted model
    never serves outlooks or maps computed with the one before it. (Files written before
    the as-of rule carry a shorter hash and are not served either.)"""
    cached = _FINGERPRINTS.get(model)
    if cached is None:
        cached = _FINGERPRINTS[model] = model.fingerprint()
    return cached


# -- the run -----------------------------------------------------------------------


def run_precompute(
    fields: Sequence[KnownField],
    out: Path | str,
    *,
    request_for: Callable[[KnownField], ForecastRequest],
    now: datetime | None = None,
) -> list[OutlookEntry]:
    """Compute the outlook of every field and write them to `out`.

    `request_for` builds the forecast request the explorer would send for a field
    (`explorer_request` in practice). A field whose data cannot be fetched, or whose
    crop has no calendar, is logged and left out; the others are still written.
    """
    from fastapi import HTTPException

    from remote_sensing_crop_forecast.api.app import precompute_entry
    from remote_sensing_crop_forecast.sources.base import SourceError

    now = now or datetime.now(UTC)
    entries: list[OutlookEntry] = []
    for known in fields:
        label = known.name or f"{known.lat:.5f},{known.lon:.5f}"
        try:
            entry = precompute_entry(request_for(known), name=known.name, now=now)
        except (SourceError, ValueError, HTTPException) as exc:
            logger.warning("%s: no outlook: %s", label, getattr(exc, "detail", exc))
            continue
        if entry is None:
            logger.warning("%s: crop %s has no season calendar", label, known.snar_code)
            continue
        entries.append(entry)
        logger.info("%s: outlook as of %s", label, entry.outlook.as_of)
    write_outlooks(out, entries, now)
    return entries


def explorer_request(
    known: KnownField,
    start: date,
    end: date,
    *,
    metric: str = "lai",
    history_years: int = 4,
    invekos: InvekosSource | None = None,
    extractor: FieldExtractor | None = None,
) -> ForecastRequest:
    """The forecast request the field explorer sends for `known` over `start`-`end`:
    the parcel's field mean from the same extraction as `/api/grid` (10 m cells, the
    default edge buffer), the centre of its bounding box, to the season end."""
    from shapely.geometry import Point, mapping

    from remote_sensing_crop_forecast.api.schemas import ForecastRequest
    from remote_sensing_crop_forecast.field import FieldExtractor
    from remote_sensing_crop_forecast.sources import InvekosSource

    invekos = invekos or InvekosSource()
    extractor = extractor or FieldExtractor()
    point = Point(known.lon, known.lat)
    bbox = (known.lon - 1e-4, known.lat - 1e-4, known.lon + 1e-4, known.lat + 1e-4)
    match = next(
        (
            (parcel, geometry)
            for parcel, geometry in invekos.list_parcels(bbox, end.year, limit=20)
            if geometry.covers(point)
        ),
        None,
    )
    if match is None:
        raise ValueError(f"no INVEKOS parcel in {end.year} covers {known.lat}, {known.lon}")
    parcel, geometry = match
    if known.parcel_id and parcel.parcel_id and known.parcel_id != parcel.parcel_id:
        raise ValueError(
            f"the parcel at {known.lat}, {known.lon} is {parcel.parcel_id}, not {known.parcel_id}"
        )
    grid = extractor.extract(mapping(geometry), start, end, cell_size_m=10.0, metrics=[metric])
    min_lon, min_lat, max_lon, max_lat = grid.bounds
    return ForecastRequest(
        dates=grid.dates,
        values=grid.field_mean(metric),
        metric=metric,
        snar_code=known.snar_code or parcel.snar_code,
        horizon=0,
        freq_days=5,
        lat=(min_lat + max_lat) / 2,
        lon=(min_lon + max_lon) / 2,
        parcel_id=parcel.parcel_id or known.parcel_id,
        history_years=history_years,
    )


__all__ = [
    "FORMAT",
    "FORMAT_VERSION",
    "MAX_AGE",
    "KnownField",
    "Lookup",
    "OutlookEntry",
    "cached_outlooks",
    "explorer_request",
    "fresh_entry",
    "load_known_fields",
    "model_fingerprint",
    "outlook_from_dict",
    "outlook_to_dict",
    "read_outlooks",
    "run_precompute",
    "write_outlooks",
]
