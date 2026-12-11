"""The built-in optional feature groups of the correction (ADR-0010).

Imported by `correction` the first time a group is looked up by name, so each group's
dependencies load only when it is used. Each group reads what it needs from the
window: its past covariates (named in `FeatureGroup.covariates`, which the window
builders add to `SITE_COVARIATES`), its place and its dates. Nothing here fetches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast import phenology
from remote_sensing_crop_forecast.forecast.correction import (
    RECENT_DAYS,
    FeatureGroup,
    register_group,
)
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.outlook import OutlookTable


def _past(window: ForecastWindow, names: tuple[str, ...]) -> np.ndarray | None:
    """`(len(names), context)` of the window's past covariates, or None if one is missing."""
    have = window.past_covariate_names
    if window.past_context is None or any(name not in have for name in names):
        return None
    rows = np.asarray(window.past_context, dtype=float)
    return np.vstack([rows[have.index(name)] for name in names])


def _phenology(window: ForecastWindow, crop: str) -> dict[str, Any]:
    """Wang-Engel development by the forecast date, per crop (`phenology.CARDINAL`).

    `dev_origin`: development units since the crop's season start; `dev_anom`: the same
    minus this site's earlier seasons on the same date; `vern_frac`: the share of a
    winter crop's cold requirement met. All from the site's own temperature up to the
    forecast date.
    """
    temperature = _past(window, phenology.TEMPERATURE_COLUMNS)
    if temperature is None:
        return {}
    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps[:n])
    origin = pd.Timestamp(timestamps[-1])
    start = phenology.season_start(crop, origin)
    lat = float(window.latitude)
    return {
        "dev_origin": phenology.development_units(
            timestamps, temperature, crop, lat, start, origin
        ),
        "dev_anom": phenology.development_anomaly(timestamps, temperature, crop, lat, origin),
        "vern_frac": phenology.vernalisation_fraction(timestamps, temperature, crop, start, origin),
    }


register_group(
    FeatureGroup(
        name="phenology",
        columns=("dev_origin", "dev_anom", "vern_frac"),
        compute=_phenology,
        covariates=phenology.TEMPERATURE_COLUMNS,
    )
)


# -- weather_outlook: EC46 at the site (ADR-0011) ---------------------------------------

_OUTLOOK: dict[Path, OutlookTable] = {}


def outlook_table() -> OutlookTable:
    """The EC46 outlook table (`scripts/ec46_outlook_table.py`), loaded once."""
    from remote_sensing_crop_forecast.config import settings

    path = settings.s2s_dir / "ec46_outlook.npz"
    if path not in _OUTLOOK:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing: build it with scripts/ec46_outlook_table.py (ADR-0009)"
            )
        _OUTLOOK[path] = OutlookTable.load(path)
    return _OUTLOOK[path]


def _weather_outlook(window: ForecastWindow, crop: str) -> dict[str, Any]:
    """The latest EC46 run's anomalies from the forecast date to each horizon step."""
    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps)
    origin = pd.Timestamp(timestamps[n - 1])
    steps = timestamps[n : n + window.horizon]
    return dict(outlook_table().features(window.latitude, window.longitude, origin, steps))


register_group(
    FeatureGroup(
        name="weather_outlook",
        columns=("fc_tm_anom", "fc_rr_anom", "fc_tm_sd", "fc_cover"),
        compute=_weather_outlook,
    )
)


# -- field_analog: the field's own earlier seasons of the same crop ---------------------

#: Days around a date whose scenes count as "on that date" in an earlier season.
ANALOG_DAYS = 10


def _field_analog(window: ForecastWindow, crop: str) -> dict[str, Any]:
    """What this field's earlier seasons of the same crop looked like on each step's date.

    `analog_lai`: the mean, over those seasons, of the observed target within
    `ANALOG_DAYS` of the step's date shifted into that season; `analog_dep`: this
    season's last month against the same seasons on the forecast date (how far ahead or
    behind it runs); `analog_n`: how many seasons there were. The existing `memory`
    feature is one departure from the calendar over whole seasons of any crop; this is
    the same crop only, per step, in the field's own units.
    """
    from remote_sensing_crop_forecast.forecast.crops import calendar_for

    n = window.context_length
    timestamps = pd.DatetimeIndex(window.timestamps)
    context = timestamps[:n]
    origin = pd.Timestamp(context[-1])
    values = np.asarray(window.target_context[0], dtype=float)
    seen = (np.asarray(window.observed_context) > 0) & np.isfinite(values)
    years = sorted(
        int(year)
        for year, snar in (window.crop_history or {}).items()
        if int(year) < origin.year and (cal := calendar_for(snar)) is not None and cal.key == crop
    )

    def around(day: pd.Timestamp) -> float:
        near = seen & (np.abs((context - day).days) <= ANALOG_DAYS)
        return float(np.mean(values[near])) if near.any() else float("nan")

    def analog(day: pd.Timestamp) -> float:
        found = [around(day - pd.DateOffset(years=origin.year - year)) for year in years]
        found = [v for v in found if np.isfinite(v)]
        return float(np.mean(found)) if found else float("nan")

    steps = timestamps[n : n + window.horizon]
    recent = seen & (context > origin - pd.Timedelta(days=RECENT_DAYS))
    now = float(np.mean(values[recent])) if recent.any() else float("nan")
    return {
        "analog_lai": np.array([analog(pd.Timestamp(step)) for step in steps]),
        # The earlier seasons at the middle of `now`'s window, so both span the same days.
        "analog_dep": now - analog(origin - pd.Timedelta(days=RECENT_DAYS / 2)),
        "analog_n": float(len(years)),
    }


register_group(
    FeatureGroup(
        name="field_analog",
        columns=("analog_lai", "analog_dep", "analog_n"),
        compute=_field_analog,
    )
)
