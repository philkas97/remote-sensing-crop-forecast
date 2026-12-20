"""Outlier removal for optical canopy series.

The SCL band catches obvious cloud but misses thin haze, cirrus edges and partially
shadowed pixels. What survives looks like a plausible observation and lands in the
series as a sharp one-off dip — real example from the Marchfeld, 2024:

    06-30  LAI 2.02
    07-05  LAI 0.81   <- haze, SCL says VEGETATION
    07-10  LAI 2.85

A dip like that is not canopy behaviour. Leaves do not vanish and regrow in ten days.

The hard part is that a cropland series also contains *genuine* discontinuities of
similar magnitude — ploughing a cover crop under, or harvesting, drops LAI from 5 to
0.3 between two acquisitions. Removing those would destroy the most informative
events in the series.

The distinction is not magnitude, it is what the neighbours do:

* **Spike**: the point disagrees with both neighbours, and the neighbours agree with
  each other. Before and after look alike, so nothing lasting happened.
* **Step**: the point disagrees with the earlier neighbour and agrees with the later
  one. The neighbours disagree with each other, because the level genuinely moved.

So a point is rejected only when its excursion from the local level is large *in
relation to how much the surrounding points differ among themselves*. A textbook
Hampel filter on the raw values cannot make this call, and on a steeply growing
canopy it also suffers masking — the outlier inflates the very deviation estimate
meant to catch it.

**What a forecaster may know.** The shape test needs the scene *after* a point, so a
series despiked over its whole record has used, for the last scene before any date, a
scene from after that date. On that date the last scene has no successor and stays.
Every judgement depends on the two neighbours only, so a record needs one number more
per grid step to be read as of any date: the step's value as known at its own end
(`known_at_step_end`). `as_of` puts the two together. Contexts are read that way in the
fit, the backtests and the app; truths keep the whole record, the same for every model.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

#: Scale factor making the MAD a consistent estimator of the standard deviation for
#: normally distributed data.
_MAD_TO_SIGMA = 1.4826


def spike_mask(
    values: np.ndarray,
    n_sigma: float = 2.0,
    min_absolute_deviation: float = 0.0,
    step_ratio: float = 1.3,
) -> np.ndarray:
    """Boolean mask of isolated spikes. NaN entries are never flagged.

    Two independent gates, both of which must fire:

    * **magnitude** — the point departs from the mean of its two nearest finite
      neighbours by more than `min_absolute_deviation`, in the variable's own units.
      Where no per-variable threshold is supplied this falls back to `n_sigma` robust
      deviations of the residual.
    * **shape** — that departure exceeds `step_ratio` times the gap between the two
      neighbours. This is the scale-free test that tells a spike from a real level
      change: on measured Austrian series a haze spike scores about 2.0 and a harvest
      step about 0.5.

    The magnitude gate is deliberately a fixed threshold rather than an adaptive one.
    A robust scale estimated from the residuals masks itself here — a single spike
    contributes three large residuals (its own and its two neighbours'), which
    inflates the very scale meant to detect it — and a steeply growing canopy has
    genuine curvature that inflates it further. Since we know each variable's usable
    range, naming the threshold outright is both simpler and more reliable.

    Gaps are skipped rather than interpolated: the comparison runs over the finite
    observations in order, which is the right neighbour relation for a cloud-gapped
    series.
    """
    if values.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {values.shape}")

    mask = np.zeros(values.shape, dtype=bool)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if finite_positions.size < 3:
        return mask

    observed = values[finite_positions]
    previous = observed[:-2]
    current = observed[1:-1]
    following = observed[2:]

    residual = current - 0.5 * (previous + following)
    neighbour_gap = np.abs(following - previous)

    if min_absolute_deviation > 0.0:
        threshold = min_absolute_deviation
    else:
        scale = _MAD_TO_SIGMA * float(np.median(np.abs(residual - np.median(residual))))
        threshold = n_sigma * scale

    is_spike = (np.abs(residual) > threshold) & (np.abs(residual) > step_ratio * neighbour_gap)
    mask[finite_positions[1:-1][is_spike]] = True
    return mask


def despike(
    values: np.ndarray,
    n_sigma: float = 2.0,
    min_absolute_deviation: float = 0.0,
    step_ratio: float = 1.3,
) -> np.ndarray:
    """Copy of `values` with detected spikes replaced by NaN.

    Rejected points become gaps rather than interpolated values: we know the
    measurement is wrong, but not what the truth was, and the observation mask
    already tells the model how to treat a gap.
    """
    cleaned = np.array(values, dtype=float, copy=True)
    cleaned[spike_mask(values, n_sigma, min_absolute_deviation, step_ratio)] = np.nan
    return cleaned


def despike_frame(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
    n_sigma: float = 2.0,
    min_absolute_deviation: dict[str, float] | None = None,
    step_ratio: float = 1.3,
) -> tuple[pd.DataFrame, int]:
    """Despike selected columns; returns the cleaned frame and the rejection count."""
    result = frame.copy()
    minimums = min_absolute_deviation or {}
    removed = 0

    for column in columns or list(frame.columns):
        if column not in result.columns:
            continue
        mask = spike_mask(
            result[column].to_numpy(dtype=float),
            n_sigma=n_sigma,
            min_absolute_deviation=minimums.get(column, 0.0),
            step_ratio=step_ratio,
        )
        removed += int(mask.sum())
        result.loc[mask, column] = np.nan

    return result, removed


#: Minimum departure worth calling an outlier, per variable, in that variable's own
#: units. Set at roughly each variable's own retrieval noise, so an excursion has to
#: exceed what the measurement could plausibly produce by itself. For LAI that is
#: about 1.0, the RMSE validation studies report for the SNAP retrieval over
#: cropland — a smaller threshold starts rejecting ordinary retrieval scatter.
DEFAULT_MIN_DEVIATION = {
    "lai": 1.0,
    "cire": 1.0,
    "gcvi": 1.0,
    "ndvi": 0.08,
    "ndre": 0.08,
    "evi": 0.08,
    "fapar": 0.08,
    "fcover": 0.08,
    "ndmi": 0.08,
}

#: A despiked column's twin in a feature frame: the step's value as known at its end.
AS_OF_SUFFIX = "_as_of"


def known_at_step_end(values: np.ndarray, cleaned: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """`cleaned` (the despiked scenes) with each grid step's last scene put back.

    `steps` is each scene's grid step, non-decreasing. At the end of a step its last scene
    has no successor yet, so nothing has been able to call it a spike.
    """
    known = np.array(cleaned, dtype=float, copy=True)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size:
        own = np.asarray(steps)[finite]
        last = finite[np.append(own[1:] != own[:-1], True)]
        known[last] = np.asarray(values, dtype=float)[last]
    return known


def as_of(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """A series on its grid as it was known at the end of its last step.

    `values` holds the steps judged with every scene of the record, `known` each step's
    value at its own end. They can differ in the last step with a scene only: every
    earlier scene has its successor by then.
    """
    out = np.array(values, dtype=float, copy=True)
    seen = np.flatnonzero(np.isfinite(known))
    if seen.size:
        out[seen[-1]] = known[seen[-1]]
    return out


def clear_steps(dates: Sequence[date], values: np.ndarray, start: date) -> list[int]:
    """The steps from `start` on with a clear LAI scene: observed and not a haze spike
    among the series' other scenes, those before `start` included."""
    values = np.asarray(values, dtype=float)
    spikes = spike_mask(values, min_absolute_deviation=DEFAULT_MIN_DEVIATION["lai"])
    clear = np.isfinite(values) & ~spikes
    return [i for i, day in enumerate(dates) if day >= start and clear[i]]


def clear_scenes(
    dates: Sequence[date], values: np.ndarray, start: date
) -> list[tuple[date, float]]:
    """`clear_steps` as `(day, LAI)`: what the events, crop dates and alert are read off."""
    return [(dates[i], float(values[i])) for i in clear_steps(dates, values, start)]


__all__ = [
    "AS_OF_SUFFIX",
    "DEFAULT_MIN_DEVIATION",
    "as_of",
    "clear_scenes",
    "clear_steps",
    "despike",
    "despike_frame",
    "known_at_step_end",
    "spike_mask",
]
