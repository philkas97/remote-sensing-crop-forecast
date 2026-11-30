"""Productivity metrics at a point — candidates for the thing yield is validated against.

There is no point-level yield ground truth and there will not be one
(docs/research/yield-target.md), so a productivity metric here is not fitted, it is
**defined**. That is what makes it usable at all: a definition needs no labels. It is
also what makes validation mandatory — a definition can be perfectly computable and
mean nothing, and the only way to find out is to aggregate it to NUTS-2 and correlate
it against the published Eurostat yield.

This module therefore offers *several* candidates rather than one answer. Which of
them tracks yield is `scripts/validate_yield.py`'s question, not this module's.

The physical argument for the leading candidate is Monteith: dry-matter production is
proportional to the photosynthetically active radiation the canopy absorbs over the
season. From our data that is the integral of FAPAR x PAR, and everything else here is
a cheaper approximation of it — `fapar_days` drops the radiation term, `lai_integral`
and `ndvi_integral` drop the physics and keep the greenness.

Three things decide whether these numbers mean anything, and all three are the
caller's responsibility:

* **Integrate the crop cycle, not the calendar.** Past canopy collapse the signal is
  stubble or a catch crop. Integrating to 31 October adds a second, foreign canopy to
  the declared crop's total — measured at 34 % of arable windows in
  docs/research/forecasting.md. Pass a series already clipped by
  `forecast.crop_cycle`.
* **Report coverage next to the value.** These are trapezoids over irregular,
  cloud-gapped observations. A series seen four times integrates to a number that
  looks exactly like one seen forty times, so `observed_fraction` travels with the
  metric and a thin series must be excluded rather than trusted.
* **Compare within a region.** That the Marchfeld out-produces the Mühlviertel is
  something a soil map already says. A metric earns its keep by separating the good
  year from the bad one *inside* one region — see `scripts/validate_yield.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Photosynthetically active radiation as a share of incoming shortwave radiation.
#: The standard broadband value; it varies a few percent with sky conditions, which is
#: far below the uncertainty in FAPAR retrieval itself.
PAR_FRACTION = 0.48

#: The radiation column to integrate against. Named explicitly because the obvious
#: alternative is wrong: SPARTACUS `geosphere_SA` is **sunshine duration in seconds**,
#: not global radiation (docs/research/data-sources.md), and integrating FAPAR against
#: it would produce a number in the units of nothing at all.
RADIATION_COLUMN = "open_meteo_shortwave_radiation_sum"


@dataclass(frozen=True)
class ProductivityMetrics:
    """Every candidate metric for one point-season, with the coverage behind them.

    `observed_fraction` and `n_observations` are not diagnostics to be dropped later:
    a metric computed over four cloud-free days and one computed over forty are the
    same type and wildly different evidence, and only these fields tell them apart.
    """

    apar_mj: float | None
    """Absorbed PAR over the season, MJ m-2. The Monteith quantity."""

    fapar_days: float | None
    """FAPAR integrated over time, in days. Monteith without the radiation term."""

    lai_integral: float | None
    """LAI integrated over time, m2 m-2 days."""

    ndvi_integral: float | None
    """NDVI integrated over time, in days. The literature's usual choice."""

    peak_lai: float | None
    """Maximum LAI reached. The single number a practitioner would name."""

    canopy_days: float | None
    """Days with LAI above `canopy_threshold` — a duration rather than an amount."""

    observed_fraction: float
    n_observations: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None


def integrate(series: pd.Series) -> float | None:
    """Trapezoidal integral of an irregular series against its own time axis, in days.

    Only finite values contribute, and the time axis is the real one — so a cloud gap
    is bridged by a straight line rather than dropped, which is the honest reading of
    "the canopy was there in between". A series with fewer than two finite points has
    no integral and returns `None` rather than 0.0: zero is a canopy that never grew,
    absent is a canopy nobody saw, and a mean over a region must not confuse them.
    """
    finite = series[np.isfinite(series.to_numpy(dtype=float))]
    if len(finite) < 2:
        return None
    days = (finite.index - finite.index[0]).total_seconds().to_numpy() / 86400.0
    return float(np.trapezoid(finite.to_numpy(dtype=float), days))


def absorbed_par(
    fapar: pd.Series, radiation: pd.Series, par_fraction: float = PAR_FRACTION
) -> float | None:
    """Absorbed PAR over the season, MJ m-2 — the Monteith integral.

    `radiation` is the shortwave sum *per grid step* (it accumulates, so
    `forecast.dataset` sums rather than averages it into each bin), which is why this
    is a weighted sum over steps and not a trapezoid over time: the energy of a step
    is already the step's total, and integrating it again over days would multiply the
    season in twice.

    FAPAR is interpolated onto the radiation steps it is missing at, because radiation
    is complete and FAPAR is not — the sun went on shining through the cloud that hid
    the canopy. Steps outside FAPAR's observed span are dropped rather than
    extrapolated.
    """
    values = pd.DataFrame({"fapar": fapar, "radiation": radiation}).sort_index()
    if values["fapar"].notna().sum() < 2:
        return None
    first, last = values["fapar"].first_valid_index(), values["fapar"].last_valid_index()
    inside = values.loc[first:last].copy()
    inside["fapar"] = inside["fapar"].interpolate(method="index")
    usable = inside.dropna(subset=["fapar", "radiation"])
    if usable.empty:
        return None
    return float((usable["fapar"] * usable["radiation"] * par_fraction).sum())


def canopy_duration(lai: pd.Series, threshold: float) -> float | None:
    """Days the canopy stayed above `threshold`.

    Duration rather than amount, and the two come apart: a stand that peaks high and
    ripens early and one that stays moderate for months can integrate to the same
    number while yielding very differently. Measured between the first and last
    crossing at step resolution, so it is as coarse as the grid.
    """
    finite = lai[np.isfinite(lai.to_numpy(dtype=float))]
    if len(finite) < 2:
        return None
    above = finite > threshold
    if not above.any():
        return 0.0
    days = (finite.index - finite.index[0]).total_seconds().to_numpy() / 86400.0
    step = np.gradient(days) if len(days) > 1 else np.array([0.0])
    return float(step[above.to_numpy()].sum())


def productivity_metrics(
    frame: pd.DataFrame,
    canopy_threshold: float = 1.0,
    radiation_column: str = RADIATION_COLUMN,
) -> ProductivityMetrics:
    """Every candidate for one point-season, from a `build_feature_frame` frame.

    The frame must already be clipped to the crop's cycle — see the module docstring.
    Missing columns produce `None` for the metrics that need them rather than an
    error, because which columns exist depends on the `FeatureSpec` the frame was
    built with, and a run that never asked for FAPAR should not crash here.
    """
    index = pd.DatetimeIndex(frame.index)
    observed = (
        frame["observed"].to_numpy(dtype=float)
        if "observed" in frame
        else np.zeros(len(frame), dtype=float)
    )

    def column(name: str) -> pd.Series | None:
        return frame[name] if name in frame.columns else None

    lai, fapar, ndvi = column("lai"), column("fapar"), column("ndvi")
    radiation = column(radiation_column)

    return ProductivityMetrics(
        apar_mj=(
            absorbed_par(fapar, radiation) if fapar is not None and radiation is not None else None
        ),
        fapar_days=integrate(fapar) if fapar is not None else None,
        lai_integral=integrate(lai) if lai is not None else None,
        ndvi_integral=integrate(ndvi) if ndvi is not None else None,
        peak_lai=(
            float(np.nanmax(lai.to_numpy(dtype=float)))
            if lai is not None and np.isfinite(lai.to_numpy(dtype=float)).any()
            else None
        ),
        canopy_days=canopy_duration(lai, canopy_threshold) if lai is not None else None,
        observed_fraction=float(observed.mean()) if observed.size else 0.0,
        n_observations=int(observed.sum()),
        start=index[0] if len(index) else None,
        end=index[-1] if len(index) else None,
    )


#: The metric fields `scripts/validate_yield.py` ranks, in the order it reports them:
#: most physically motivated first, so a tie is broken towards the one with a reason.
CANDIDATE_METRICS: tuple[str, ...] = (
    "apar_mj",
    "fapar_days",
    "lai_integral",
    "peak_lai",
    "canopy_days",
    "ndvi_integral",
)

__all__ = [
    "CANDIDATE_METRICS",
    "PAR_FRACTION",
    "RADIATION_COLUMN",
    "ProductivityMetrics",
    "absorbed_par",
    "canopy_duration",
    "integrate",
    "productivity_metrics",
]
