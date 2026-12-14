"""The forecast map: a season forecast for every interior pixel of one field (ADR-0013, P9).

pixel forecast = field forecast x (1 + deviation), as `scripts/pixel_backtest.py` scores
it:

* the **field forecast** is the season model on the field-mean curve (the mean of the
  season's interior pixels, `pixel_series.field_mean_frame`), with the site's weather
  and soil, built into a window exactly as the backtest builds it;
* the **deviation** of every interior pixel comes from the model's deviation part, all
  pixels and steps in one numpy batch. A model without one (every v2 file) carries the
  zone map of earlier seasons forward instead, the bar the deviation has to beat, and
  says so.

Pure: the pixels arrive as a `PixelField` read by the caller, the weather and soil as
columns on the 5-day grid (`map_grid`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CropCalendar, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import windows_at_origins
from remote_sensing_crop_forecast.forecast.deviation import (
    CROP_INDEX,
    DEVIATION_FEATURES,
    deviation_rows,
    zone_map_forecast,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.pixel_series import field_mean_frame
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.pixels import PixelField

#: The grid step, as every point series and the backtest use it.
STEP = pd.Timedelta(days=5)
#: Context of the field forecast in steps, and the share of it that must be observed:
#: the settings `pixel_backtest.py` scored the field forecast with.
CONTEXT_STEPS = 460
MIN_OBSERVED = 0.15

STANDING = DEVIATION_FEATURES.index("standing")


class MapError(ValueError):
    """The field cannot be mapped on this date, with a reason a user can act on."""


@dataclass(frozen=True)
class MapForecast:
    """The field forecast and every interior pixel's deviation from it."""

    #: Forecast steps: after the forecast date, up to the crop's season end.
    dates: list[date]
    #: The field forecast's quantiles on `dates`, `(n_quantiles, n_dates)`.
    field: np.ndarray
    #: Indices of the season's interior pixels into the `PixelField`.
    pixels: np.ndarray
    #: Each pixel's relative departure from the field forecast, `(n_pixels, n_dates)`.
    deviation: np.ndarray
    #: Each pixel's standing in earlier seasons (the zone map), NaN without any.
    standing: np.ndarray
    #: `trees`: the deviation model; `zone_map`: earlier seasons carried forward.
    method: Literal["trees", "zone_map"]
    #: Whether the field forecast had the learned correction (else the anchored calendar).
    corrected: bool
    calendar: CropCalendar


def map_grid(first: date, origin: date, horizon_end: date) -> pd.DatetimeIndex:
    """The 5-day grid with a step on `origin`, from `first` on to past `horizon_end`."""
    back = (origin - first).days // STEP.days
    ahead = -(-(horizon_end - origin).days // STEP.days) + 1
    start = pd.Timestamp(origin) - back * STEP
    return pd.date_range(start, periods=back + ahead + 1, freq=STEP)


def forecast_map(
    field: PixelField,
    covariates: pd.DataFrame,
    season: int,
    origin: date,
    model: CropSeasonModel,
    residual_model: Any | None = None,
) -> MapForecast:
    """Forecast every interior pixel of `season` from `origin` to the season end.

    `covariates` holds the site's weather and soil on the grid the pixels are binned
    on (`map_grid`); a column the model reads and the frame lacks is a gap.
    """
    parcel = field.parcels.get(season)
    snar_code = parcel.snar_code if parcel is not None else None
    calendar = calendar_for(snar_code)
    profile = model.profile_for(snar_code)
    if calendar is None or profile is None:
        raise MapError(f"crop {snar_code!r} has no crop calendar in the season model")
    horizon_end = date(season, *calendar.horizon_end)
    if origin >= horizon_end:
        raise MapError(
            f"the {calendar.label.lower()} season ends on {horizon_end:%d %B %Y}; "
            "pick a forecast date before it"
        )

    groups = model.correction.groups if model.correction is not None else ()
    names = window_covariates(groups)
    frame = field_mean_frame(field, covariates.reindex(columns=list(names)))
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=names,
        future_covariates=(),
        freq="5D",
        context_length=CONTEXT_STEPS,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=MIN_OBSERVED,
    )
    windows = windows_at_origins(
        frame,
        spec,
        origins=[("map", origin)],
        horizon_end=horizon_end,
        latitude=field.lat,
        longitude=field.lon,
        crop_name=parcel.crop_name if parcel is not None else None,
        snar_code=snar_code,
        require_scorable=False,
    )
    if not windows:
        raise MapError("too few clear scenes of this field before the forecast date")
    history = {
        year: p.snar_code for year, p in field.parcels.items() if p is not None and p.snar_code
    }
    window = dataclasses.replace(windows[0], crop_history=history)
    forecaster = CropSeasonForecaster(model, residual_model)
    fan = np.asarray(forecaster.predict(window))[0]
    level = pd.DataFrame(fan.T, index=window.timestamps[-window.horizon :])

    rows = deviation_rows(
        field,
        covariates.index,
        season,
        origin,
        horizon_end,
        with_target=False,
        crop_index=CROP_INDEX[calendar.key],
    )
    if rows.X.shape[0] == 0:
        raise MapError(f"no interior pixel of this field in the {season} season")
    pixels = np.unique(rows.pixel)
    dates = pd.DatetimeIndex(np.unique(rows.target_date))
    if model.deviation is not None:
        method: Literal["trees", "zone_map"] = "trees"
        values = model.deviation.predict(rows.X)
    else:
        method = "zone_map"
        values = zone_map_forecast(rows)
    deviation = np.full((len(pixels), len(dates)), np.nan)
    deviation[np.searchsorted(pixels, rows.pixel), dates.get_indexer(rows.target_date)] = values
    standing = pd.Series(rows.X[:, STANDING]).groupby(rows.pixel).first().reindex(pixels).to_numpy()
    field_fan = level.reindex(dates).to_numpy().T
    if not np.isfinite(field_fan).all():
        raise MapError(f"the {calendar.label.lower()} calendar has no value on some forecast dates")
    return MapForecast(
        dates=[stamp.date() for stamp in dates],
        field=field_fan,
        pixels=pixels,
        deviation=deviation,
        standing=standing,
        method=method,
        corrected=forecaster.corrects(window),
        calendar=calendar,
    )
