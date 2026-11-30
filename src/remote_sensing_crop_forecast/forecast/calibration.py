"""Constant-offset correction, as a control for anything that claims to have learned.

The fine-tuning result in docs/research/forecasting.md improved MAE by 4.8% and moved
the bias from +0.219 to -0.004 — which is a description of a level correction, not of
a better-shaped curve. A fine-tune that only re-centres the forecast has learned one
number, however many parameters it updated to get there.

This module makes that testable: fit a single offset per target on the same training
split the fine-tune saw, subtract it from every quantile of the zero-shot model, and
score the result on the same held-out windows. If the corrected zero-shot lands where
the fine-tuned model does, the fine-tune bought a constant. If it does not, the
remainder is what the fine-tune actually learned.

Wrapping rather than subclassing keeps this usable for any forecaster the harness
accepts, baselines included — it only needs `predict_batch`.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow

logger = logging.getLogger(__name__)

#: How to reduce per-window bias into one offset.
#:
#: `median` is the default because MAE is the metric under dispute, and the constant
#: shift minimising absolute error is the median of the errors, not their mean. `mean`
#: is the shift that minimises squared error, and is what the reported `bias` column
#: averages — both are offered so a comparison cannot be accused of picking whichever
#: estimator happened to flatter the control.
STATISTICS = ("median", "mean")


class BiasCorrected:
    """`inner`, with a constant per-target offset subtracted from every quantile.

    Shifting all nine quantile rows by the same amount leaves the interval widths
    untouched, so CRPS and 80% coverage stay meaningful comparisons rather than
    becoming artefacts of a re-scaled band.
    """

    def __init__(self, inner: Any, offsets: dict[str, float], name: str | None = None) -> None:
        self.inner = inner
        self.offsets = offsets
        self.name = name or f"{getattr(inner, 'name', type(inner).__name__)}_bias_corrected"

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return self.predict_batch([window])[0]

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        corrected = []
        for window, quantiles in zip(windows, self.inner.predict_batch(windows), strict=True):
            shifted = np.array(quantiles, dtype=float, copy=True)
            for index, target in enumerate(window.target_names):
                shifted[index] -= self.offsets.get(target, 0.0)
            corrected.append(shifted)
        return corrected


def fit_bias_offsets(
    forecaster: Any,
    windows: list[ForecastWindow],
    statistic: str = "median",
    batch_size: int = 32,
) -> dict[str, float]:
    """One offset per target, measured on `windows` — which must not include the
    windows the correction will later be scored on, for the same reason a fine-tune
    may not train on its own test split.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}")

    from remote_sensing_crop_forecast.forecast.evaluate import score_forecaster

    scored = score_forecaster(forecaster, windows, batch_size=batch_size)
    if scored.empty:
        raise ValueError("no window could be scored — cannot fit an offset")

    reduce = np.nanmedian if statistic == "median" else np.nanmean
    offsets = {
        str(target): float(reduce(group["bias"].to_numpy(dtype=float)))
        for target, group in scored.groupby("target")
    }
    logger.info("fitted %s bias offsets on %d windows: %s", statistic, len(windows), offsets)
    return offsets


__all__ = ["STATISTICS", "BiasCorrected", "fit_bias_offsets"]
