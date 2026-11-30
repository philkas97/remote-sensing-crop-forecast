"""Soil water at a point: the one place where soil and weather stop being separate.

Hanging soil properties and weather onto a model as two more covariate blocks does not
give it what a farmer has. The farmer's judgement is a *product* of the two — ten days
without rain mean something different on 45 mm of plant-available water than on 180 mm,
and that difference is the whole content of "sandiger Boden, der geht bei Trockenheit
schnell in Notreife".

So this module runs a bucket. Rain fills it, evapotranspiration empties it, and its
size is the plant-available water capacity of *this* point, read from the soil survey
rather than assumed. What comes out is a small set of series that state, per day, how
much water the stand actually has and how long it has been short — which is a stress
signal no reanalysis grid can give, because a 25 km cell has no soil.

Deliberately the simplest model that keeps the coupling honest (FAO-56 chapter 8,
single-layer). It has no rooting-depth growth, no capillary rise, no runoff curve. Each
of those is a real process, and each would need a parameter this project cannot measure
per point; a more elaborate model would look more precise and be less checkable. What
it does have is the one thing that matters here: a capacity that differs between fields.

Not a substitute for a measurement. It is a *derived covariate* — a physically
reasonable summary of rain, demand and storage — and it should be validated the way
`docs/research/yield-target.md` validates a productivity metric: by whether it explains
something downstream, not by whether it looks plausible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Plant-available water capacity when the point's own soil could not be read, in mm
#: over the rooting zone. A mid-range Austrian arable value; a run that hits this
#: often is a run whose soil source is failing, which is worth noticing rather than
#: smoothing over — `soil_water_capacity` reports which one it used.
DEFAULT_CAPACITY_MM = 140.0

#: Fraction of the capacity that can be depleted before the crop is stressed at all.
#: FAO-56's `p` for cereals at moderate demand; below `(1 - p)` of full, transpiration
#: falls short of the atmospheric demand and the stand starts closing stomata.
DEPLETION_THRESHOLD = 0.55

#: eBOD's `nutzbare_feldkapazitaet` is an ordinal class, not a measurement — the
#: class label carries the millimetre range ("mittel (140-220 mm)"), so the mapping is
#: to the midpoint of each documented band. Treating the class number itself as a
#: quantity would be the Ackerwert mistake in a new place (see CONTEXT.md).
EBOD_NFK_CLASS_MM: dict[int, float] = {
    1: 40.0,  # sehr gering
    2: 90.0,  # gering
    3: 180.0,  # mittel (140-220 mm)
    4: 260.0,  # hoch
    5: 340.0,  # sehr hoch
}


@dataclass(frozen=True)
class WaterCapacity:
    """How much plant-available water this point holds, and where the number came from.

    The provenance is not bookkeeping: a run where most points fell back to the
    default is a run whose soil coupling does not exist, and the resulting stress
    series would be a relabelled precipitation deficit. Count them.
    """

    millimetres: float
    source: str


def soil_water_capacity(
    ebod_site: dict[str, float | str] | None = None,
    soilgrids_site: dict[str, float | str] | None = None,
    default_mm: float = DEFAULT_CAPACITY_MM,
) -> WaterCapacity:
    """Plant-available water capacity in mm, preferring the Austrian survey.

    eBOD first: it is the national soil survey, mapped at field scale, and its
    `nutzbare_feldkapazitaet` is the quantity this bucket *is*. SoilGrids' `awc` is
    the global fallback at 250 m — it covers points eBOD does not (eBOD maps
    agricultural land only), but it is a model output rather than a survey.

    SoilGrids' `awc_0_30cm_mm` describes the top 30 cm alone. Cereals root deeper, so
    it is scaled to a nominal 60 cm rooting zone rather than used as-is; that factor
    is a stand-in for the rooting depth this module deliberately does not model, and
    it is why eBOD — whose classes already describe the profile — is preferred.
    """
    if ebod_site:
        raw = ebod_site.get("nutzbare_feldkapazitaet")
        if isinstance(raw, int | float) and int(raw) in EBOD_NFK_CLASS_MM:
            return WaterCapacity(EBOD_NFK_CLASS_MM[int(raw)], "ebod_nfk_class")

    if soilgrids_site:
        awc = soilgrids_site.get("awc_0_30cm_mm")
        if isinstance(awc, int | float) and awc > 0:
            return WaterCapacity(float(awc) * 2.0, "soilgrids_awc_0_30cm_x2")

    return WaterCapacity(default_mm, "default")


@dataclass(frozen=True)
class WaterBalance:
    """Daily soil water state. Every array is as long as the input weather."""

    #: Plant-available water in the rooting zone, mm.
    soil_water_mm: np.ndarray
    #: Share of capacity still available, 0 to 1 — the comparable form across soils.
    relative_available: np.ndarray
    #: How far below the stress threshold the store sits, mm. Zero when unstressed.
    water_deficit_mm: np.ndarray
    #: Consecutive days spent under the stress threshold, reset by refill. In days,
    #: not in steps — `run_balance` scales by `step_days`, so a balance stepped on a
    #: five-day grid reports the same number as one stepped daily.
    stress_days: np.ndarray
    capacity: WaterCapacity


def run_balance(
    precipitation_mm: np.ndarray,
    et0_mm: np.ndarray,
    capacity: WaterCapacity,
    crop_coefficient: float = 1.0,
    initial_fraction: float = 0.7,
    depletion_threshold: float = DEPLETION_THRESHOLD,
    step_days: float = 1.0,
) -> WaterBalance:
    """Step a single-layer bucket through the season.

    `crop_coefficient` scales reference ET to the actual crop (FAO-56 `Kc`). Left at
    1.0 by default rather than filled with a per-crop table: `Kc` varies through the
    season with canopy development, and this project *measures* canopy development —
    so the honest place to introduce it is a caller that passes FAPAR or LAI, not a
    constant guessed per crop group here.

    Missing weather is carried, not zeroed: a NaN precipitation day is a day we do not
    know about, and treating it as dry would manufacture a drought. The store is held
    through the gap and the outputs are NaN for those days, so a downstream mean is
    taken over days that were actually observed.

    `step_days` is how many days one element of the input arrays covers. It does not
    change the bucket arithmetic — rain and demand are already totals per step — but
    it is what makes `stress_days` a duration rather than a count of array elements.
    A balance run on a five-day grid with `step_days=1` would report "12 stress days"
    for what was really sixty, and that number is meant to be comparable across runs
    with different grids.

    `initial_fraction` starts the bucket at 70 % of capacity — an Austrian field at the
    end of winter recharge. It matters less than it looks: over a season the store is
    driven by the weather and the initial value washes out within a few weeks, but a
    caller that starts mid-season should say so.
    """
    rain = np.asarray(precipitation_mm, dtype=float)
    demand = np.asarray(et0_mm, dtype=float) * crop_coefficient
    n = len(rain)

    store = np.full(n, np.nan)
    deficit = np.full(n, np.nan)
    stress = np.full(n, np.nan)

    threshold = capacity.millimetres * depletion_threshold
    current = capacity.millimetres * initial_fraction
    run = 0.0

    for i in range(n):
        if not np.isfinite(rain[i]) or not np.isfinite(demand[i]):
            # Unknown day: the store stands still and nothing is recorded for it.
            continue
        # Anything above capacity has drained past the roots — it is gone, not stored.
        current = min(capacity.millimetres, max(0.0, current + rain[i] - demand[i]))
        store[i] = current
        deficit[i] = max(0.0, threshold - current)
        run = run + step_days if current < threshold else 0.0
        stress[i] = run

    with np.errstate(invalid="ignore"):
        relative = store / capacity.millimetres

    return WaterBalance(
        soil_water_mm=store,
        relative_available=relative,
        water_deficit_mm=deficit,
        stress_days=stress,
        capacity=capacity,
    )


__all__ = [
    "DEFAULT_CAPACITY_MM",
    "DEPLETION_THRESHOLD",
    "EBOD_NFK_CLASS_MM",
    "WaterBalance",
    "WaterCapacity",
    "run_balance",
    "soil_water_capacity",
]
