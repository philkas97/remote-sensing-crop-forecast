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
from remote_sensing_crop_forecast.forecast.correction import FeatureGroup, register_group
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
