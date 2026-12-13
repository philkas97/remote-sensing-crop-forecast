"""Productivity index against the official yields: one field-season, one correlation.

`scripts/validate_yield.py` is the run; this module holds the two steps whose
correctness decides whether the run means anything, so they can be tested offline.

* `season_metrics` turns one site's multi-year series into the metrics of one crop
  season, integrating from the crop's emergence to its canopy collapse — not the
  previous crop's late summer, not the catch crop after harvest.
* `within_correlation` correlates a metric with the published yield after removing
  each crop x Bundesland mean, with a percentile bootstrap interval over cells. That
  is the number the T10 pass criterion (docs/research/v3-experiments.md) is read off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crop_cycle import (
    cycle_bounds,
    is_autumn_sown,
    vegetation_span,
    winter_trough,
)
from remote_sensing_crop_forecast.productivity import ProductivityMetrics, productivity_metrics
from remote_sensing_crop_forecast.sources.crop import crop_group


@dataclass(frozen=True)
class YieldCrop:
    """A crop the index is tested on: its SNAR codes and its Eurostat code."""

    key: str
    snar_codes: tuple[str, ...]
    eurostat: str


#: The crops of the T10 criterion. Codes follow the Eurostat definitions rather than
#: our crop groups: C1111 is common winter wheat *and spelt* (so not durum, which is
#: C1120, and not winter mixed cereal); C1500 is grain maize *and corn-cob mix* (so
#: not seed-maize propagation, which is managed for seed rather than grain).
YIELD_CROPS: tuple[YieldCrop, ...] = (
    YieldCrop("winter_wheat", ("138", "145"), "C1111"),
    YieldCrop("grain_maize", ("105", "106"), "C1500"),
)


def yield_crop_for(snar_code: str | None) -> YieldCrop | None:
    """The tested crop a SNAR code belongs to, or None."""
    return next((crop for crop in YIELD_CROPS if snar_code in crop.snar_codes), None)


def season_metrics(
    frame: pd.DataFrame,
    year: int,
    snar_code: str,
    target: str = "lai",
) -> ProductivityMetrics | None:
    """The productivity metrics of one site's crop in one harvest year.

    `frame` is the site's whole series (a `data/*/series/*.csv.gz` frame). It is cut
    to `cycle_bounds` for the crop, then clipped to `vegetation_span` — emergence to
    canopy collapse, with an autumn-sown crop read from its dormancy trough on (its
    small autumn share of the absorbed radiation is left out with the previous crop).
    A season whose span cannot be read returns None rather than a guess: an integral
    over a span nobody measured would credit the crop with somebody else's canopy.
    """
    group = crop_group(snar_code)
    start, end = cycle_bounds(year, group, snar_code)
    cut = frame.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if cut.empty or target not in cut.columns:
        return None
    observed = cut["observed"] > 0 if "observed" in cut.columns else None
    series = cut[target] if observed is None else cut[target].where(observed)
    if is_autumn_sown(group, snar_code):
        # The cut opens in August on the previous crop. Its canopy would be found
        # as this crop's collapse, so both ends are read after the dormancy trough.
        trough = winter_trough(series)
        if trough is not None:
            series = series[series.index >= trough]
    span = vegetation_span(series)
    if span is None:
        return None
    return productivity_metrics(cut.loc[span[0] : span[1]])


def within_correlation(
    cells: pd.DataFrame,
    metric: str,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
    yield_column: str = "yield_t_ha",
) -> dict[str, Any]:
    """Within-Bundesland anomaly correlation of one metric with the published yield.

    `cells` has one row per crop x Bundesland x year with columns `crop`, `nuts2`,
    `metric` and `yield_column`. Both sides lose their crop x Bundesland mean first;
    a region with one cell is dropped, since its anomaly is an exact zero on both
    sides. The interval is a percentile bootstrap over the remaining cells' anomaly
    pairs. `r_raw` is the plain correlation over the same cells, for contrast.
    """
    usable = cells[["crop", "nuts2", "year", metric, yield_column]].dropna()
    sizes = usable.groupby(["crop", "nuts2"])[metric].transform("size")
    usable = usable[sizes > 1]
    result: dict[str, Any] = {
        "metric": metric,
        "n_cells": len(usable),
        "n_regions": int(usable.groupby(["crop", "nuts2"]).ngroups) if len(usable) else 0,
        "r_raw": None,
        "r_within": None,
        "ci_low": None,
        "ci_high": None,
    }
    if len(usable) < 4:
        return result

    grouped = usable.groupby(["crop", "nuts2"])
    x = (usable[metric] - grouped[metric].transform("mean")).to_numpy(dtype=float)
    y = (usable[yield_column] - grouped[yield_column].transform("mean")).to_numpy(dtype=float)
    r_within = _pearson(x, y)
    if r_within is None:
        return result

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(x), size=len(x))
        r = _pearson(x[pick], y[pick])
        if r is not None:
            draws.append(r)
    tail = (1.0 - confidence) / 2.0
    result.update(
        r_raw=_pearson(
            usable[metric].to_numpy(dtype=float), usable[yield_column].to_numpy(dtype=float)
        ),
        r_within=r_within,
        ci_low=float(np.quantile(draws, tail)),
        ci_high=float(np.quantile(draws, 1.0 - tail)),
    )
    return result


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson r, or None when either side is constant."""
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


__all__ = [
    "YIELD_CROPS",
    "YieldCrop",
    "season_metrics",
    "within_correlation",
    "yield_crop_for",
]
