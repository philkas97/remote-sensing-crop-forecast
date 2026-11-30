"""Forecast scoring: point accuracy, scale-free accuracy, and calibration.

Three families, because each answers a different question and any one alone misleads:

* **Point** (MAE, RMSE) — how far off, in the target's own units. Comparable across
  models on the same target, meaningless across targets: an MAE of 0.05 is excellent
  for NDVI and negligible for LAI.
* **Scale-free** (MASE) — how far off relative to a seasonal-naive baseline. Below 1
  means the model beats the baseline. This is the number to quote across targets and
  the one the literature reports.
* **Probabilistic** (pinball loss, CRPS, interval coverage) — whether the predicted
  uncertainty is honest. A model whose 80% interval contains the truth 40% of the
  time is confidently wrong, and no point metric will reveal it.

Every function ignores NaN in the truth, because a horizon step with no cloud-free
observation has no ground truth to score against.
"""

from __future__ import annotations

import numpy as np

#: The nine quantile levels TiRex-2 emits, in order.
QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

#: Index of the median within that set.
MEDIAN_INDEX = 4


def mae(truth: np.ndarray, prediction: np.ndarray) -> float:
    valid = _valid(truth, prediction)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(truth[valid] - prediction[valid])))


def rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    valid = _valid(truth, prediction)
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.mean((truth[valid] - prediction[valid]) ** 2)))


def bias(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean signed error. Separates systematic drift from random scatter."""
    valid = _valid(truth, prediction)
    if not valid.any():
        return float("nan")
    return float(np.mean(prediction[valid] - truth[valid]))


def mase(truth: np.ndarray, prediction: np.ndarray, context: np.ndarray, season: int = 1) -> float:
    """Mean Absolute Scaled Error against a naive forecast on the context.

    The denominator is the in-context mean absolute change at lag `season`, so MASE is
    unitless and comparable across targets on wildly different scales.

    Two things to keep in mind before reading much into the absolute value.

    The denominator is taken over consecutive *observations*, not consecutive grid
    slots, because cloud gaps mean the two differ. That is the right naive reference
    for an irregular series — it asks what a one-observation-ahead guess would cost —
    but it makes the denominator depend on how cloudy the window happened to be.

    And the numerator averages error over the whole horizon while the denominator is a
    one-step change, so values above 1 are normal for a multi-step forecast and grow
    with the horizon. Comparing MASE across papers is only meaningful when the horizon
    and the denominator convention match; comparing it across models on the same
    windows, as the backtest does, always is.
    """
    numerator = mae(truth, prediction)
    if np.isnan(numerator):
        return float("nan")

    finite = context[np.isfinite(context)]
    if finite.size <= season:
        return float("nan")

    denominator = float(np.mean(np.abs(finite[season:] - finite[:-season])))
    if denominator < 1e-9:
        # A flat context makes MASE undefined rather than infinite; reporting NaN is
        # more honest than a huge number driven by a near-zero denominator.
        return float("nan")
    return numerator / denominator


def smape(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Symmetric MAPE in percent. Unstable near zero, so read it alongside MAE."""
    valid = _valid(truth, prediction)
    if not valid.any():
        return float("nan")
    t, p = truth[valid], prediction[valid]
    denominator = (np.abs(t) + np.abs(p)) / 2.0
    usable = denominator > 1e-9
    if not usable.any():
        return float("nan")
    return float(np.mean(np.abs(t[usable] - p[usable]) / denominator[usable]) * 100.0)


def pinball_loss(
    truth: np.ndarray, quantiles: np.ndarray, levels: np.ndarray = QUANTILE_LEVELS
) -> float:
    """Mean pinball (quantile) loss over all levels.

    `quantiles` has shape `(n_levels, horizon)`. This is the proper scoring rule for
    quantile forecasts: it rewards sharpness only when calibration holds.
    """
    valid = np.isfinite(truth)
    if not valid.any():
        return float("nan")

    losses = []
    for level, predicted in zip(levels, quantiles, strict=True):
        error = truth[valid] - predicted[valid]
        losses.append(np.mean(np.maximum(level * error, (level - 1.0) * error)))
    return float(np.mean(losses))


def crps(truth: np.ndarray, quantiles: np.ndarray, levels: np.ndarray = QUANTILE_LEVELS) -> float:
    """CRPS approximated from the quantile grid.

    For a finite set of equally spaced levels the mean pinball loss is proportional
    to CRPS; scaling by 2 puts it on the conventional scale so the number can be
    compared with published values.
    """
    return 2.0 * pinball_loss(truth, quantiles, levels)


def interval_coverage(
    truth: np.ndarray, quantiles: np.ndarray, lower: int = 0, upper: int = 8
) -> float:
    """Share of truths inside the prediction interval.

    With the default indices this is the 10-90% interval, which should contain about
    0.8 of observations. Materially below that means the model is overconfident.
    """
    valid = np.isfinite(truth)
    if not valid.any():
        return float("nan")
    inside = (truth[valid] >= quantiles[lower][valid]) & (truth[valid] <= quantiles[upper][valid])
    return float(np.mean(inside))


def evaluate_forecast(
    truth: np.ndarray,
    quantiles: np.ndarray,
    context: np.ndarray,
    season: int = 1,
) -> dict[str, float]:
    """Every metric for one target of one window.

    `quantiles` is `(n_levels, horizon)`; the median row is taken as the point
    forecast, which is the right choice for MAE — the median minimises absolute
    error, the mean minimises squared error.
    """
    median = quantiles[MEDIAN_INDEX]
    return {
        "mae": mae(truth, median),
        "rmse": rmse(truth, median),
        "bias": bias(truth, median),
        "mase": mase(truth, median, context, season=season),
        "smape": smape(truth, median),
        "pinball": pinball_loss(truth, quantiles),
        "crps": crps(truth, quantiles),
        "coverage_80": interval_coverage(truth, quantiles),
        "n_scored": int(np.isfinite(truth).sum()),
    }


def _valid(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return np.isfinite(truth) & np.isfinite(prediction)


__all__ = [
    "MEDIAN_INDEX",
    "QUANTILE_LEVELS",
    "bias",
    "crps",
    "evaluate_forecast",
    "interval_coverage",
    "mae",
    "mase",
    "pinball_loss",
    "rmse",
    "smape",
]
