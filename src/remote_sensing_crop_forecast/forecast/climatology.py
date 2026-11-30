"""Telling a forecaster the crop calendar.

Measured on 123 winter-wheat site-years (`scripts/season_backtest.py`, 2025 and 2026):
a climatology of the crop — the usual LAI on each day of the year, fitted on earlier
seasons — anchored at the field's last clear scene beats zero-shot TiRex-2 at every
forecast date, by 37 % in April and by two thirds in June. TiRex-2 underpredicts the
spring rise (bias -1.26 LAI from 15 April) and overpredicts the stand after harvest
(+1.13 from 15 June): a general time-series model has never been told that wheat
reaches LAI 5 to 6 by late May and is off the field by the end of July, and a
six-year context of a rotation field (maize one year, beet the next) does not tell
it either.

Two standard ways to hand a model that knowledge, both here:

* `ClimatologyResidual` — forecast the field's *departure* from the crop calendar
  and add the calendar back. The model then only has to say whether this field runs
  ahead of or behind the crop, which is the part it can read from the context.
* `with_climatology_covariate` — the calendar curve as a known-future covariate over
  context and horizon. Genuinely known in advance: it is fitted on seasons before
  the one being forecast.

`SeasonalClimatology` itself lives in `baselines` because, used alone, it is a
baseline.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

#: Row name of the calendar curve among a window's future covariates.
CLIMATOLOGY_COVARIATE = "climatology"


def climatology_curve(
    climatology: SeasonalClimatology, target: str, timestamps: pd.DatetimeIndex
) -> np.ndarray:
    """The climatological median on `timestamps`, gap-free.

    Days the climatology left NaN (too few clear scenes in midwinter) are filled by
    linear interpolation along the dates and held flat at the ends. That is not
    inventing data: the curve is a property of the calendar, smooth by construction,
    and a covariate or a residual base with holes in it would hand the model gaps
    that say nothing about the field.
    """
    median = climatology.quantiles_on(target, timestamps)[:, MEDIAN_INDEX]
    finite = np.isfinite(median)
    if not finite.any():
        return median
    positions = np.arange(median.size, dtype=float)
    return np.asarray(np.interp(positions, positions[finite], median[finite]), dtype=float)


class ClimatologyResidual:
    """Wrap a forecaster so it predicts the departure from the crop calendar.

    The context is shifted by the calendar curve on its own dates, the wrapped model
    forecasts that residual, and the curve on the horizon dates is added back to every
    quantile. Shifting all quantiles by the same amount keeps the model's own fan
    width, so CRPS and coverage stay the model's.
    """

    def __init__(
        self, base: Any, climatology: SeasonalClimatology, name: str | None = None
    ) -> None:
        self.base = base
        self.climatology = climatology
        self.name = name or f"{getattr(base, 'name', type(base).__name__)}-resid"

    def _curves(self, window: ForecastWindow) -> np.ndarray:
        """`(n_targets, context + horizon)` calendar curve per target."""
        timestamps = pd.DatetimeIndex(window.timestamps)
        return np.vstack(
            [climatology_curve(self.climatology, t, timestamps) for t in window.target_names]
        )

    def to_residual(self, window: ForecastWindow) -> ForecastWindow:
        curves = self._curves(window)
        split = window.context_length
        return dataclasses.replace(
            window,
            target_context=window.target_context - curves[:, :split],
            target_horizon=window.target_horizon - curves[:, split:],
        )

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        residual = [self.to_residual(window) for window in windows]
        predict_batch = getattr(self.base, "predict_batch", None)
        raw = (
            predict_batch(residual)
            if predict_batch is not None
            else [self.base.predict(window) for window in residual]
        )
        out: list[np.ndarray] = []
        for window, quantiles in zip(windows, raw, strict=True):
            horizon_curve = self._curves(window)[:, window.context_length :]
            out.append(np.asarray(quantiles) + horizon_curve[:, None, : window.horizon])
        return out

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return self.predict_batch([window])[0]


def with_climatology_covariate(
    windows: Sequence[ForecastWindow], climatology: SeasonalClimatology
) -> list[ForecastWindow]:
    """The same windows with the calendar curve of their first target appended as a
    known-future covariate, over context and horizon."""
    out: list[ForecastWindow] = []
    for window in windows:
        timestamps = pd.DatetimeIndex(window.timestamps)
        curve = climatology_curve(climatology, window.target_names[0], timestamps)[None, :]
        future = curve if window.future_full is None else np.vstack([window.future_full, curve])
        out.append(
            dataclasses.replace(
                window,
                future_full=future,
                future_covariate_names=(*window.future_covariate_names, CLIMATOLOGY_COVARIATE),
            )
        )
    return out


__all__ = [
    "CLIMATOLOGY_COVARIATE",
    "ClimatologyResidual",
    "climatology_curve",
    "with_climatology_covariate",
]
