"""The forecast map: v2 on every interior pixel of one field (ADR-0016, ticket P8b).

Two forecasts, both by the season model as it ships:

* the **field forecast**: the model on the field-mean curve (the mean of the season's
  interior pixels, `pixel_series.field_mean_frame`);
* **every interior pixel's own forecast**: the model on that pixel's own curve over all
  its seasons (`pixel_series.pixel_frames`), as `scripts/pixel_backtest.py` scores its
  `v2_pixel` method: same features, same cleaning, same calendar. Weather and soil are
  the field's.

The two levels need not agree: the mean of the pixel forecasts is not the forecast of the
mean. A pixel with too few clear readings of its own gets no forecast; nothing is put in
its place.

Pure: the pixels arrive as a `PixelField` read by the caller, the weather and soil as
columns on the 5-day grid (`map_grid`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.crops import CropCalendar, calendar_for
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, windows_at_origins
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.pixel_series import field_mean_frame, pixel_frames
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.pixels import PixelField

#: The grid step, as every point series and the backtest use it.
STEP = pd.Timedelta(days=5)
#: Context of a forecast in steps, and the share of it that must be observed: the
#: settings `pixel_backtest.py` scored v2 on single pixels with.
CONTEXT_STEPS = 460
MIN_OBSERVED = 0.15
#: Pixels per TiRex-2 call.
BATCH_PIXELS = 64


class MapError(ValueError):
    """The field cannot be mapped on this date, with a reason a user can act on."""


@dataclass(frozen=True)
class MapForecast:
    """The field forecast and every interior pixel's own."""

    #: Forecast steps: after the forecast date, up to the crop's season end.
    dates: list[date]
    #: The field forecast's quantiles on `dates`, `(n_quantiles, n_dates)`.
    field: np.ndarray
    #: Indices of the season's interior pixels into the `PixelField`.
    pixels: np.ndarray
    #: Each pixel's own quantiles, `(n_pixels, n_quantiles, n_dates)`; NaN throughout for
    #: a pixel with too little history.
    fans: np.ndarray
    #: Whether the forecasts had the learned correction (else the anchored calendar).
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
    *,
    progress: Callable[[int, int], None] | None = None,
    batch_pixels: int = BATCH_PIXELS,
) -> MapForecast:
    """Forecast the field and every interior pixel of `season` from `origin` to season end.

    `covariates` holds the site's weather and soil on the grid the pixels are binned
    on (`map_grid`); a column the model reads and the frame lacks is a gap.
    `progress(done, total)` counts the interior pixels, from 0 once the field forecast is
    in; they go through TiRex-2 and the trees `batch_pixels` at a time.
    """
    parcel = field.parcels.get(season)
    snar_code = parcel.snar_code if parcel is not None else None
    calendar = calendar_for(snar_code)
    if calendar is None or model.profile_for(snar_code) is None:
        raise MapError(f"crop {snar_code!r} has no crop calendar in the season model")
    horizon_end = date(season, *calendar.horizon_end)
    if origin >= horizon_end:
        raise MapError(
            f"the {calendar.label.lower()} season ends on {horizon_end:%d %B %Y}; "
            "pick a forecast date before it"
        )

    groups = model.correction.groups if model.correction is not None else ()
    names = window_covariates(groups)
    site = covariates.reindex(columns=list(names))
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
    history = {
        year: p.snar_code for year, p in field.parcels.items() if p is not None and p.snar_code
    }

    def window(frame: pd.DataFrame, lat: float, lon: float) -> ForecastWindow | None:
        """The forecast window of one curve, or None with too few clear readings."""
        found = windows_at_origins(
            frame,
            spec,
            origins=[("map", origin)],
            horizon_end=horizon_end,
            latitude=lat,
            longitude=lon,
            crop_name=parcel.crop_name if parcel is not None else None,
            snar_code=snar_code,
            require_scorable=False,
        )
        return dataclasses.replace(found[0], crop_history=history) if found else None

    field_window = window(field_mean_frame(field, site), field.lat, field.lon)
    if field_window is None:
        raise MapError("too few clear scenes of this field before the forecast date")
    forecaster = CropSeasonForecaster(model, residual_model)
    steps = field_window.timestamps[-field_window.horizon :]
    ahead = np.asarray(steps > pd.Timestamp(origin))
    field_fan = np.asarray(forecaster.predict(field_window))[0][:, ahead]
    if not np.isfinite(field_fan).all():
        raise MapError(f"the {calendar.label.lower()} calendar has no value on some forecast dates")

    interior = field.interior.get(season)
    pixels = np.flatnonzero(interior) if interior is not None else np.zeros(0, dtype=int)
    if not pixels.size:
        raise MapError(f"no interior pixel of this field in the {season} season")
    if progress is not None:
        progress(0, len(pixels))
    windows: list[ForecastWindow] = []
    rows: list[int] = []
    for row, (pixel, frame) in enumerate(pixel_frames(field, site, season)):
        found = window(frame, float(field.pixel_lat[pixel]), float(field.pixel_lon[pixel]))
        if found is not None:
            windows.append(found)
            rows.append(row)
    if not windows:
        raise MapError("no pixel of this field has enough clear scenes of its own")

    fans = np.full((len(pixels), *field_fan.shape), np.nan)
    for start in range(0, len(windows), batch_pixels):
        end = min(start + batch_pixels, len(windows))
        fans_ahead = forecaster.predict_batch(windows[start:end])
        for row, fan in zip(rows[start:end], fans_ahead, strict=True):
            fans[row] = np.asarray(fan)[0][:, ahead]
        if progress is not None:
            # A pixel without a forecast is dealt with too, so the count ends at `total`.
            progress(rows[end] if end < len(windows) else len(pixels), len(pixels))
    return MapForecast(
        dates=[stamp.date() for stamp in steps[ahead]],
        field=field_fan,
        pixels=pixels,
        fans=fans,
        corrected=forecaster.corrects(field_window),
        calendar=calendar,
    )
