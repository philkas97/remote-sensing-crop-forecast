"""Hand labels of management events, the ground truth event detection is scored on.

A **field-season** is one site in one harvest year with the crop INVEKOS declares for
it. About 300 of them, stratified by crop calendar (`forecast/crops.py`), are drawn
from the fit and test seasons and labelled by looking at the observed LAI curve
against the crop's calendar band. Each label names one event:

* ``cut`` — grassland mown: a step down, regrowth after;
* ``harvest`` — a sustained collapse with no recovery within the crop cycle;
* ``resowing_bare`` — re-sown, or a field that stays bare past the calendar's
  emergence;
* ``unexplained_drop`` — a sustained mid-season drop outside the harvest window,
  with no signature of a management event (`CONTEXT.md`); never given a cause;
* ``none`` — nothing happened that the curve shows.

A field-season with several events (three cuts) has one row per event; one with no
event has a single ``none`` row. The labels are made without seeing the rule
detector's output, so that they can score it.

Pure apart from the labels file's read and write.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS

#: Band edges drawn behind a curve: the crop's 10-90 % range and its median.
BAND_LEVELS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


@dataclass(frozen=True)
class FieldSeason:
    """One site in one harvest year, with the crop it carried."""

    dataset: str
    site_id: str
    year: int
    snar_code: str
    crop_key: str
    crop_name: str
    lat: float
    lon: float
    bundesland: str | None = None

    @property
    def key(self) -> str:
        """Stable across redraws: what a label points at."""
        return f"{self.dataset}/{self.site_id}/{self.year}"


def draw_sample(
    seasons: Iterable[FieldSeason], n_total: int = 300, seed: int = 20261213
) -> list[FieldSeason]:
    """A seeded draw of `n_total` field-seasons, as even over crop groups as they allow.

    Every crop group gets the same share; one with fewer field-seasons than its share
    gives all it has, and the rest is shared again among the others. The draw depends
    on the seed and the set of candidates, not on their order. Sorted by crop group,
    then key.
    """
    by_crop: dict[str, list[FieldSeason]] = defaultdict(list)
    for season in sorted(set(seasons), key=lambda s: s.key):
        by_crop[season.crop_key].append(season)

    quota = {crop: 0 for crop in by_crop}
    remaining = min(n_total, sum(len(v) for v in by_crop.values()))
    open_crops = sorted(by_crop)
    while remaining > 0 and open_crops:
        share, extra = divmod(remaining, len(open_crops))
        still_open = []
        for index, crop in enumerate(open_crops):
            want = share + (1 if index < extra else 0)
            take = min(want, len(by_crop[crop]) - quota[crop])
            quota[crop] += take
            remaining -= take
            if quota[crop] < len(by_crop[crop]):
                still_open.append(crop)
        open_crops = still_open

    rng = random.Random(seed)
    sample: list[FieldSeason] = []
    for crop in sorted(by_crop):
        sample.extend(sorted(rng.sample(by_crop[crop], quota[crop]), key=lambda s: s.key))
    return sample


def season_span(season: FieldSeason) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last day of the field-season: its crop calendar's cut of the year."""
    calendar = CROP_CALENDARS[season.crop_key]
    start_year = season.year - 1 if calendar.season_start_previous_year else season.year
    return (
        pd.Timestamp(start_year, *calendar.season_start),
        pd.Timestamp(season.year, *calendar.season_end),
    )


def _rounded(values: np.ndarray, digits: int = 3) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def season_record(
    season: FieldSeason,
    frame: pd.DataFrame,
    climatology: SeasonalClimatology | None,
    target: str = "lai",
) -> dict[str, Any]:
    """One field-season as the labelling page and the curve renderer draw it.

    The observed curve over the crop's season, `None` wherever the step was not a
    clear observation (an interpolated value is ours, not the field's), and the
    crop's calendar band on the same dates.
    """
    start, end = season_span(season)
    rows = frame.loc[start:end]
    values = rows[target].to_numpy(dtype=float)
    if "observed" in rows.columns:
        values = np.where(rows["observed"].to_numpy(dtype=float) > 0, values, np.nan)
    dates = pd.DatetimeIndex(rows.index)

    band: dict[str, list[float | None]] = {}
    if climatology is not None:
        quantiles = climatology.quantiles_on(target, dates)
        for name, level in BAND_LEVELS.items():
            column = int(np.argmin(np.abs(QUANTILE_LEVELS - level)))
            band[name] = _rounded(quantiles[:, column])

    return {
        "key": season.key,
        "dataset": season.dataset,
        "site_id": season.site_id,
        "year": season.year,
        "snar_code": season.snar_code,
        "crop_key": season.crop_key,
        "crop_label": CROP_CALENDARS[season.crop_key].label,
        "crop_name": season.crop_name,
        "lat": round(season.lat, 6),
        "lon": round(season.lon, 6),
        "bundesland": season.bundesland,
        "dates": [d.date().isoformat() for d in dates],
        target: _rounded(values),
        "band": band,
    }


EVENT_TYPES = ("cut", "harvest", "resowing_bare", "unexplained_drop", "none")
CONFIDENCES = ("high", "medium", "low")
LABEL_COLUMNS = (
    "key",
    "crop_key",
    "type",
    "date",
    "confidence",
    "labeller",
    "labelled_on",
    "note",
)


@dataclass(frozen=True)
class EventLabel:
    """One labelled event of one field-season, or its single `none`.

    `date` is the best estimate of when the event happened, read off the curve:
    between the last clear observation before it and the first after it.
    """

    key: str
    crop_key: str
    type: str
    date: str | None
    confidence: str
    labeller: str
    labelled_on: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"{self.key}: event type {self.type!r} not in {EVENT_TYPES}")
        if self.confidence not in CONFIDENCES:
            raise ValueError(f"{self.key}: confidence {self.confidence!r} not in {CONFIDENCES}")
        if (self.type == "none") != (self.date is None):
            raise ValueError(f"{self.key}: a {self.type!r} label needs a date iff it is an event")
        for value in (self.date, self.labelled_on):
            if value is not None:
                date.fromisoformat(value)  # raises ValueError on anything but ISO


def write_labels(path: Path | str, labels: Iterable[EventLabel]) -> None:
    """The labels file: one CSV row per event, sorted by field-season and date."""
    ordered = sorted(labels, key=lambda label: (label.key, label.date or "", label.type))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        for label in ordered:
            row = asdict(label)
            row["date"] = row["date"] or ""
            writer.writerow(row)


def read_labels(path: Path | str) -> list[EventLabel]:
    """Every label in the file, validated; an empty date is a `none`."""
    with Path(path).open(newline="") as handle:
        return [
            EventLabel(**{**row, "date": row["date"] or None})  # type: ignore[arg-type]
            for row in csv.DictReader(handle)
        ]


def draw_spot_check(labels: Iterable[EventLabel], n: int = 30, seed: int = 20261213) -> list[str]:
    """A seeded draw of `n` labelled field-seasons (keys) for the user to check.

    Drawn over field-seasons, not rows, so that three cuts of one meadow count once,
    and uniformly, so that agreement estimates the labels as they are.
    """
    keys = sorted({label.key for label in labels})
    return sorted(random.Random(seed).sample(keys, min(n, len(keys))))


def label_summary(labels: Iterable[EventLabel]) -> pd.DataFrame:
    """Per crop group (and `total`): field-seasons labelled and events per type."""
    rows = list(labels)
    frame = pd.DataFrame(
        [(label.key, label.crop_key, label.type) for label in rows],
        columns=["key", "crop_key", "type"],
    )
    counts = (
        frame.groupby(["crop_key", "type"]).size().unstack(fill_value=0) if rows else pd.DataFrame()
    )
    counts = counts.reindex(columns=list(EVENT_TYPES), fill_value=0)
    counts.insert(0, "field_seasons", frame.groupby("crop_key")["key"].nunique())
    counts.loc["total"] = [frame["key"].nunique(), *counts[list(EVENT_TYPES)].sum()]
    return counts.fillna(0).astype(int)


__all__ = [
    "BAND_LEVELS",
    "CONFIDENCES",
    "EVENT_TYPES",
    "EventLabel",
    "FieldSeason",
    "draw_sample",
    "read_labels",
    "season_record",
    "season_span",
    "write_labels",
]
