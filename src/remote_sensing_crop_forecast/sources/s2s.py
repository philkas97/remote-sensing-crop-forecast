"""EC46 as it was issued, from ECMWF's S2S archive on the ECMWF Data Store (ADR-0009).

Evaluation only. The live outlook runs keyless on Open-Meteo (``sources/subseasonal``);
this module exists because Open-Meteo keeps no past runs, and a forecast that cannot
be scored cannot be trusted.

Verified without a key on 2026-12-02, from the public process description
(``https://ecds.ecmwf.int/api/retrieve/v1/processes/s2s-forecasts``) and the
collection's constraints file (``docs/research/data-sources.md``, §2.5):

- dataset ``s2s-forecasts``; keys ``origin`` (``ecmwf``), ``forecast_type``
  (``control_forecast`` / ``perturbed_forecast``), ``level_type`` (``single_level``),
  ``variable``, ``year``, ``month``, ``day``, ``time`` (``00:00``), ``leadtime_hour``,
  ``area`` [N, W, S, E], ``data_format`` (``grib`` only).
- ``2_m_temperature`` (note ``2_m``) is a daily average, ``leadtime_hour``
  ``0_24`` .. ``1080_1104``. ``total_precipitation`` is accumulated from step 0,
  ``leadtime_hour`` ``0``, ``6``, .. ``1104``.
- ECMWF runs at 00 UTC on Mondays and Thursdays from 2015-01-01, daily from 2023;
  574 Thursdays in 2015-2025. 1.5 degree grid; 50 perturbed members before
  2023-06-28, 100 after (the control is a separate ``forecast_type``).

Downloads are cropped to Austria and written once to ``settings.s2s_dir``; a file that
exists is never fetched again, which is this module's form of the cache rule.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.models import EnsembleDaily
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

DATASET = "s2s-forecasts"
#: N, W, S, E on the 1.5 degree grid: 46.5-49.5 N x 9-18 E, 3 x 7 points around Austria.
AUSTRIA_AREA = [49.5, 9.0, 46.5, 18.0]
DAYS = 46

GROUPS: dict[str, dict[str, list[str]]] = {
    "t2m": {
        "variable": ["2_m_temperature"],
        "leadtime_hour": [f"{24 * j}_{24 * (j + 1)}" for j in range(DAYS)],
    },
    "tp": {
        "variable": ["total_precipitation"],
        "leadtime_hour": [str(24 * j) for j in range(DAYS + 1)],
    },
}


def read_key(settings: Settings) -> str | None:
    """The ECDS token: RSCF_ECDS_KEY, else the ``key:`` line of ~/.ecdsapirc."""
    if settings.ecds_key:
        return settings.ecds_key
    rc = Path(settings.ecds_rc_file).expanduser()
    if not rc.exists():
        return None
    for line in rc.read_text().splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "key" and value.strip():
            return value.strip()
    return None


class EcdsCatalogue(HttpSource):
    """The public, keyless half of the Data Store: what exists, not the data."""

    namespace = "ecds"

    def constraints(self, dataset: str = DATASET) -> list[dict[str, Any]]:
        collection = self.get_json(f"{self.settings.ecds_url}/catalogue/v1/collections/{dataset}")
        links = {link.get("rel"): link.get("href") for link in collection.get("links", [])}
        if "constraints" not in links:
            raise SourceError(f"{dataset} lists no constraints link")
        payload = self.get_json(links["constraints"])
        if not isinstance(payload, list):
            raise SourceError(f"{dataset} constraints are not a list")
        return payload


#: More EC46 fields for the crop work, one GRIB per group (``s2s_fetch.py --groups``).
#: Variable and leadtime lists are a cross product; only pairs that exist come back
#: (as for ``BOTH``), so one request carries daily means and daily accumulations.
#: tmax: the 6 h maximum and minimum of 2 m temperature, every 6 h for 46 days (daily
#: max/min from four steps: heat and frost days). land: daily means of soil moisture
#: 0-20 and 0-100 cm and of the 2 m dewpoint (vapour pressure deficit with t2m), and
#: the accumulated downward solar radiation and latent heat flux (evaporation).
EXTRA_GROUPS: dict[str, dict[str, list[str]]] = {
    "tmax": {
        "variable": [
            "maximum_2_m_temperature_in_the_last_6_hours",
            "minimum_2_m_temperature_in_the_last_6_hours",
        ],
        "leadtime_hour": [str(6 * j) for j in range(1, 4 * DAYS + 1)],
    },
    "land": {
        "variable": [
            "soil_moisture_top_20_cm",
            "soil_moisture_top_100_cm",
            "2_m_dewpoint_temperature",
            "surface_solar_radiation_downwards",
            "surface_latent_heat_flux",
        ],
        "leadtime_hour": [f"{24 * j}_{24 * (j + 1)}" for j in range(DAYS)]
        + [str(24 * j) for j in range(DAYS + 1)],
    },
}


REFORECASTS = "s2s-reforecasts"
VARIABLES = {"t2m": "2_m_temperature", "tp": "total_precipitation"}
SHORT_NAMES = {"t2m": "2t", "tp": "tp"}
#: Both variables in one file: halves the requests, and the queue, not the bytes, is
#: what a download costs (about 11 min per request in Dec 2026).
BOTH = "both"


def _rows(constraints: list[dict[str, Any]], origin: str, variable: str) -> list[dict[str, Any]]:
    return [
        row
        for row in constraints
        if origin in row.get("origin", [])
        and "single_level" in row.get("level_type", [])
        and variable in row.get("variable", [])
        and "perturbed_forecast" in row.get("forecast_type", [])
    ]


def initialisations(
    constraints: list[dict[str, Any]], origin: str = "ecmwf", weekday: int = 3
) -> list[date]:
    """00 UTC perturbed runs of ``origin`` with daily-mean 2 m temperature, on one weekday."""
    dates: set[date] = set()
    for row in _rows(constraints, origin, VARIABLES["t2m"]):
        for y in row.get("year", []):
            for m in row.get("month", []):
                for d in row.get("day", []):
                    try:
                        day = date(int(y), int(m), int(d))
                    except ValueError:
                        continue
                    if day.weekday() == weekday:
                        dates.add(day)
    return sorted(dates)


def ecmwf_initialisations(constraints: list[dict[str, Any]], weekday: int = 3) -> list[date]:
    return initialisations(constraints, "ecmwf", weekday)


def leadtimes(constraints: list[dict[str, Any]], origin: str, group: str) -> list[str]:
    """The daily leadtime_hour values a model offers, up to DAYS days.

    Read from the constraints, not assumed: NCEP's daily means start at ``24_48`` and
    its precipitation at step 6, CNRM runs 61 days, ECCC 39. Temperature: the 24 h
    means ending on a whole day; precipitation: the accumulations at whole days.
    """
    offered = {
        lt
        for row in _rows(constraints, origin, VARIABLES[group])
        for lt in row.get("leadtime_hour", [])
    }
    keep: list[tuple[int, str]] = []
    for lt in offered:
        if group == "t2m":
            if "_" not in lt:
                continue
            a, b = (int(x) for x in lt.split("_"))
            if b - a == 24 and b % 24 == 0 and b <= 24 * DAYS:
                keep.append((b, lt))
        elif "_" not in lt and int(lt) % 24 == 0 and int(lt) <= 24 * DAYS:
            keep.append((int(lt), lt))
    return [lt for _, lt in sorted(keep)]


def hindcast_years(constraints: list[dict[str, Any]], origin: str, model_day: date) -> list[str]:
    """The hyear values of the reforecasts made for one model date (ECMWF: 20 years)."""
    years: set[str] = set()
    for row in _rows(constraints, origin, VARIABLES["t2m"]):
        if (
            str(model_day.year) in row.get("year", [])
            and f"{model_day.month:02d}" in row.get("month", [])
            and f"{model_day.day:02d}" in row.get("day", [])
        ):
            years.update(row.get("hyear", []))
    return sorted(years)


class S2SArchive:
    """Monthly GRIB files of one model's perturbed members over Austria, fetched once.

    ``dataset`` is ``s2s-forecasts`` (as issued) or ``s2s-reforecasts`` (the same model
    version rerun for 20 past years on the same calendar day). Files live under
    ``s2s_dir/<origin>/<group>/YYYY-MM.grib``; reforecasts under ``refc-<group>``, by
    the month of the model date.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        origin: str = "ecmwf",
        dataset: str = DATASET,
    ) -> None:
        self.settings = settings or default_settings
        self.origin = origin
        self.dataset = dataset

    def path(self, group: str, year: int, month: int | list[int]) -> Path:
        """``<year>-<month>.grib``, or ``<year>.grib`` for a request over several months."""
        folder = f"refc-{group}" if self.dataset == REFORECASTS else group
        name = f"{year}" if isinstance(month, list) else f"{year}-{month:02d}"
        return Path(self.settings.s2s_dir) / self.origin / folder / f"{name}.grib"

    def request(
        self,
        group: str,
        year: int,
        month: int | list[int],
        days: list[int],
        leadtime_hour: list[str] | None = None,
        hyears: list[str] | None = None,
    ) -> dict[str, Any]:
        """One request; ``month`` a list asks for those months at once.

        Year, month and day are a cross product, but only runs that exist come back, so
        a whole year of a weekly model in one request costs one job in the ECDS queue
        (which, not the bytes, sets the pace: hours per job on a busy day).
        """
        months = month if isinstance(month, list) else [month]
        if group == BOTH:
            if leadtime_hour is None:
                raise ValueError("a combined request needs its leadtimes")
            fields: dict[str, list[str]] = {
                "variable": [VARIABLES["t2m"], VARIABLES["tp"]],
                "leadtime_hour": leadtime_hour,
            }
        else:
            fields = dict({**GROUPS, **EXTRA_GROUPS}[group])
            if leadtime_hour is not None:
                fields["leadtime_hour"] = leadtime_hour
        request: dict[str, Any] = {
            "origin": self.origin,
            "forecast_type": "perturbed_forecast",
            "level_type": "single_level",
            **fields,
            "year": [str(year)],
            "month": [f"{m:02d}" for m in months],
            "day": [f"{d:02d}" for d in sorted(days)],
            "time": ["00:00"],
            "area": AUSTRIA_AREA,
            "data_format": "grib",
        }
        if self.dataset == REFORECASTS:
            if not hyears:
                raise ValueError("a reforecast request needs its hindcast years")
            # day x hday is a cross product, but only matching pairs exist and only
            # those come back (verified 2026-12-03: 2 days x 20 years -> 40 runs)
            if len(months) > 1:
                raise ValueError("reforecasts are requested one month at a time")
            request.update(hyear=hyears, hmonth=request["month"], hday=request["day"])
        return request

    def fetch_month(
        self,
        group: str,
        year: int,
        month: int | list[int],
        days: list[int],
        leadtime_hour: list[str] | None = None,
        hyears: list[str] | None = None,
    ) -> Path:
        out = self.path(group, year, month)
        if out.exists():
            return out
        key = read_key(self.settings)
        if key is None:
            raise SourceError(
                "No ECDS token. ADR-0009: create a free account at https://ecds.ecmwf.int, "
                "accept the S2S licence on the dataset page, then set RSCF_ECDS_KEY or "
                f"write 'key: <token>' to {self.settings.ecds_rc_file}."
            )
        import cdsapi  # optional extra `s2s`

        out.parent.mkdir(parents=True, exist_ok=True)
        client = cdsapi.Client(url=self.settings.ecds_url, key=key, quiet=True, progress=False)
        requests: list[dict[str, Any]] = []

        def fetch(part: list[int], target: Path) -> None:
            request = self.request(group, year, month, part, leadtime_hour, hyears)
            try:
                client.retrieve(self.dataset, request, str(target))
                requests.append(request)
            except Exception as exc:
                # The service refuses requests over a cost limit ("cost limits
                # exceeded"); GRIB messages concatenate, so halves can be joined.
                if "cost limit" not in str(exc) or len(part) < 2:
                    raise
                half = len(part) // 2
                a, b = target.with_suffix(".a.part"), target.with_suffix(".b.part")
                fetch(part[:half], a)
                fetch(part[half:], b)
                target.write_bytes(a.read_bytes() + b.read_bytes())
                a.unlink()
                b.unlink()

        tmp = out.with_suffix(".part")
        fetch(sorted(days), tmp)
        tmp.rename(out)
        out.with_suffix(".request.json").write_text(json.dumps(requests, indent=1))
        return out


def daily_from_accumulation(accumulated: np.ndarray) -> np.ndarray:
    """Daily totals from a series accumulated since step 0 (last axis: steps 0, 24, ..).

    ECMWF's accumulation can dip by rounding; a day never rains a negative amount.
    """
    return np.clip(np.diff(accumulated, axis=-1), 0.0, None)


def place_days(values: np.ndarray, hours: np.ndarray, group: str) -> np.ndarray:
    """Steps on axis 2 -> days 0..DAYS-1 on axis 2 (NaN where the model has none).

    Temperature: a 24 h mean ending at hour h is day h / 24 - 1. Precipitation: the
    accumulation since the start at whole days; a missing step 0 is the zero it is by
    definition (NCEP starts at 6 h). Steps must be whole, consecutive days: EC46 ran
    32 days until May 2015, NCEP's temperature starts on day 1, CNRM runs 61 days.
    """
    if group == "tp" and (len(hours) == 0 or hours[0] != 0):
        shape = list(values.shape)
        shape[2] = 1
        values = np.concatenate([np.zeros(shape), values], axis=2)
        hours = np.concatenate([[0], hours])
    if np.any(hours % 24) or np.any(np.diff(hours) != 24):
        raise SourceError(f"steps are not consecutive whole days: {hours[:4]}..")
    if group == "tp":
        values = np.moveaxis(daily_from_accumulation(np.moveaxis(values, 2, -1)), -1, 2)
        first = int(hours[0]) // 24  # day 0 is the 0..24 h accumulation
    else:
        first = int(hours[0]) // 24 - 1
    out_shape = list(values.shape)
    out_shape[2] = DAYS
    out = np.full(out_shape, np.nan)
    n = min(values.shape[2], DAYS - first)
    out[:, :, first : first + n] = values[:, :, :n]
    return out


def load_daily(path: Path, group: str, model_year: int | None = None) -> EnsembleDaily:
    """One monthly GRIB as daily values: (init, member, day, lat, lon), degC or mm.

    For reforecasts (``model_year`` given) ``inits`` are the hindcast dates and
    ``model_dates`` the real-time runs they were made for.
    """
    import xarray as xr  # optional extra `s2s`

    ds = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": SHORT_NAMES[group]}},
    )
    if not ds.data_vars:
        raise SourceError(f"no {SHORT_NAMES[group]} in {path}")
    da = ds[next(iter(ds.data_vars))]
    for dim in ("time", "number", "step"):
        if dim not in da.dims:
            da = da.expand_dims(dim)
    da = da.transpose("time", "number", "step", "latitude", "longitude")
    hours = np.atleast_1d(da["step"].values / np.timedelta64(1, "h")).astype(int)
    order = np.argsort(hours)
    values = da.values[:, :, order].astype(float)
    hours = hours[order]
    units = str(da.attrs.get("units", ""))
    if group == "t2m":
        if units != "K":
            raise SourceError(f"2 m temperature in unexpected units {units!r}")
        values = values - 273.15
    elif group == "tp":
        if units not in ("kg m**-2", "kg m-2", "m"):
            raise SourceError(f"precipitation in unexpected units {units!r}")
        if units == "m":
            values = values * 1000.0
    else:
        raise SourceError(f"unknown S2S group {group!r}")
    values = place_days(values, hours, group)
    inits = [date.fromisoformat(str(t)[:10]) for t in np.atleast_1d(da["time"].values)]
    return EnsembleDaily(
        inits=inits,
        latitude=da["latitude"].values,
        longitude=da["longitude"].values,
        values=values,
        model_dates=_model_dates(inits, model_year),
    )


def _model_dates(inits: list[date], model_year: int | None) -> list[date] | None:
    return None if model_year is None else [d.replace(year=model_year) for d in inits]


def load_daily_cached(path: Path, group: str, model_year: int | None = None) -> EnsembleDaily:
    """``load_daily`` once per GRIB and variable, kept beside it as ``.npz``.

    Decoding all 264 monthly files with cfgrib takes about ten minutes; the cache
    makes every later scoring run start in seconds. Rebuilt when the GRIB is newer.
    """
    single = path.parent.name == group
    cache = path.with_suffix(".daily.npz") if single else path.with_suffix(f".{group}.npz")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        z = np.load(cache)
        inits = [date.fromisoformat(str(s)) for s in z["inits"]]
        return EnsembleDaily(
            inits=inits,
            latitude=z["latitude"],
            longitude=z["longitude"],
            values=z["values"],
            model_dates=_model_dates(inits, model_year),
        )
    d = load_daily(path, group, model_year)
    np.savez(
        cache,
        inits=np.array([i.isoformat() for i in d.inits]),
        latitude=d.latitude,
        longitude=d.longitude,
        values=d.values.astype(np.float32),
    )
    return d


__all__ = [
    "AUSTRIA_AREA",
    "BOTH",
    "DATASET",
    "DAYS",
    "GROUPS",
    "REFORECASTS",
    "EcdsCatalogue",
    "S2SArchive",
    "daily_from_accumulation",
    "ecmwf_initialisations",
    "hindcast_years",
    "initialisations",
    "leadtimes",
    "load_daily",
    "load_daily_cached",
    "place_days",
    "read_key",
]
