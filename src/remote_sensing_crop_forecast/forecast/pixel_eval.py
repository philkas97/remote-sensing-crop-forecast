"""Scoring forecasts of a field's pixels (ADR-0013, ticket P6).

Two questions, scored apart:

* **level**: mean absolute error over every observed pixel and step;
* **pattern**: the same after removing the field mean of each step from both truth
  and forecast (`forecast.relational.anomaly`, over pixels instead of zones), plus the
  rank agreement of the pixels per step. A constant offset cancels here, which is the
  point: the within-field question is where the field does worse, not how much LAI
  it will have.

Every interval is a bootstrap over fields: a field's pixels are near-duplicates, and
resampling them would report the noise of one field as a result.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.relational import summarise
from remote_sensing_crop_forecast.zones import DEFAULT_N_ZONES, assign_zones

#: Fewest observed pixels a step needs before its rank agreement counts.
MIN_RANK_PIXELS = 5
#: Zone metrics `zone_scores` reports, from `relational.summarise`.
ZONE_METRICS = ("anomaly_mae", "uniform_anomaly_mae", "rank_agreement", "spread_ratio")


def combine(field_forecast: np.ndarray, deviation: np.ndarray) -> np.ndarray:
    """Pixel forecast `(n_pixels, n_steps)` = field forecast `(n_steps,)` x (1 + deviation)."""
    result: np.ndarray = field_forecast[None, :] * (1.0 + deviation)
    return result


def score_pixels(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Level and pattern error of one field's pixel forecast, `(n_pixels, n_steps)`."""
    scored = np.isfinite(truth) & np.isfinite(prediction)
    n_cells = int(scored.sum())
    if n_cells == 0:
        return {"mae": np.nan, "pattern_mae": np.nan, "rank": np.nan, "n_cells": 0}
    mae = float(np.abs(truth - prediction)[scored].mean())

    t = np.where(scored, truth, np.nan)
    p = np.where(scored, prediction, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        t_anomaly = t - np.nanmean(t, axis=0, keepdims=True)
        p_anomaly = p - np.nanmean(p, axis=0, keepdims=True)
    pattern_mae = float(np.abs(t_anomaly - p_anomaly)[scored].mean())

    ranks = []
    for step in range(truth.shape[1]):
        keep = scored[:, step]
        if keep.sum() < MIN_RANK_PIXELS:
            continue
        a = pd.Series(truth[keep, step]).rank().to_numpy()
        b = pd.Series(prediction[keep, step]).rank().to_numpy()
        if a.std() > 0 and b.std() > 0:
            ranks.append(float(np.corrcoef(a, b)[0, 1]))
    return {
        "mae": mae,
        "pattern_mae": pattern_mae,
        "rank": float(np.mean(ranks)) if ranks else np.nan,
        "n_cells": n_cells,
    }


def zone_scores(
    truth: np.ndarray,
    prediction: np.ndarray,
    prior_level: np.ndarray,
    n_zones: int = DEFAULT_N_ZONES,
) -> dict[str, float]:
    """The zone metrics of `relational` on zones drawn from earlier seasons.

    Pixels are grouped into `n_zones` quantile zones of `prior_level` (their standing
    relative to the field in the prior seasons, never the scored one), and truth and
    forecast are averaged per zone: the question a farmer's management zones ask.
    """
    empty = {f"zone_{name}": float("nan") for name in ZONE_METRICS}
    zones = assign_zones(prior_level, n_zones)
    if zones.max() < 2:
        return empty
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        zone_truth = np.vstack(
            [np.nanmean(truth[zones == z], axis=0) for z in range(1, n_zones + 1)]
        )
        zone_prediction = np.vstack(
            [np.nanmean(prediction[zones == z], axis=0) for z in range(1, n_zones + 1)]
        )
    scores = summarise(zone_truth, zone_prediction)
    return {f"zone_{name}": float(scores[name]) for name in ZONE_METRICS}


def prior_contrast(prior_level: np.ndarray) -> float:
    """P90 - P10 of the pixels' prior standing: how uneven the field was before.

    The screen of `build_zones.py`, on earlier seasons only, so selecting the uneven
    fields cannot peek at the season being scored.
    """
    finite = prior_level[np.isfinite(prior_level)]
    if finite.size < 2:
        return float("nan")
    return float(np.percentile(finite, 90) - np.percentile(finite, 10))


def field_bootstrap_gain(
    rows: pd.DataFrame,
    base: str,
    new: str,
    *,
    group: str = "field",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean relative gain of `new` over `base` in percent, per field, and its interval.

    Each field first gets its own gain (`1 - new / base` over its rows), so every field
    weighs the same; then the fields are resampled.
    """
    per_field = rows.groupby(group)[[base, new]].mean()
    per_field = per_field[(per_field[base] > 0) & per_field[new].notna()]
    if per_field.empty:
        return float("nan"), float("nan"), float("nan")
    gains = 100.0 * (1.0 - per_field[new] / per_field[base]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, gains.size, size=(n_resamples, gains.size))
    means = gains[draws].mean(axis=1)
    tail = 100.0 * (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(gains.mean()), float(low), float(high)


def field_bootstrap_mean(
    rows: pd.DataFrame,
    column: str,
    *,
    group: str = "field",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of `column` with every field weighing the same, and its interval over fields."""
    per_field = rows.groupby(group)[column].mean().dropna().to_numpy()
    if per_field.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, per_field.size, size=(n_resamples, per_field.size))
    means = per_field[draws].mean(axis=1)
    tail = 100.0 * (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(per_field.mean()), float(low), float(high)
