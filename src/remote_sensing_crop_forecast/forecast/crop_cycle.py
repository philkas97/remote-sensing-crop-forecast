"""The crop cycle: sowing to canopy collapse, per point-season.

The pipeline used to window a fixed calendar season, 1 March to 31 October, the same
for every crop. A crop cycle does not work that way, and measured on the 703 held-out
windows the mismatch cost more than tidiness (docs/research/forecasting.md, "Die
Saison ist nicht der Kulturzyklus"):

* 34 % of arable windows forecast a field the declared crop had already left — 79 %
  of the winter-cereal ones. Stubble and bare soil are flat and easy, so those
  windows flattered every model that was scored on them.
* Not one window in the evaluation reached back to sowing. A 120-day context anchored
  at 1 March cannot produce a horizon before late June, and a winter cereal is sown
  the previous autumn, before the season even opens.
* Windows after harvest were labelled `green_up` — that is a catch crop emerging,
  recorded as the declared crop's emergence.

Two pieces fix that, and they are deliberately different in kind:

`cycle_bounds()` is a **collection** decision — how much calendar to fetch, so the
autumn of a winter crop is on disk at all. It is coarse and generous on purpose;
fetching a month too much costs cache, fetching a month too little costs a refetch.

`detect_canopy_collapse()` is a **measurement** — where this particular stand, in this
particular year, stopped being a canopy. It has to be per series: the probe behind
this module put winter cereal's median at 26 June but its 10-90 % span at 8 June to
22 July, and `oilseed` spans 28 June to 8 September because winter rape and sunflower
share one group. No calendar rule survives that spread.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd


def season_bounds(year: int, season: tuple[int, int]) -> tuple[date, date]:
    """The exact date range one season is collected over, and scored over later.

    There is one definition of this because the requested dates are part of the
    weather cache key (`SourceBase.get_json` keys on url + params). Collecting a
    season as 1 March - 31 October and then asking for 1 March - 28 October when
    building windows is not a near-miss, it is a guaranteed cache miss on every
    single point-season: a sweep that should be cache-only turns into hundreds of
    live fetches and a 429 from both weather APIs, with the affected bundles
    silently losing their weather covariates rather than failing.
    """
    start_month, end_month = season
    start = date(year, start_month, 1)
    end = date(year, end_month, 1) + timedelta(days=31)
    end = date(end.year, end.month, 1) - timedelta(days=1)
    # A season still in progress ends yesterday: asking for future dates costs
    # requests that can only come back empty.
    return start, min(end, date.today() - timedelta(days=1))


#: SNAR codes sown in the autumn of the *previous* calendar year. Keyed by crop, not
#: by crop group, because a group is too coarse to carry this: `oilseed` holds
#: WINTERRAPS (sown mid-August) alongside SOJABOHNEN, SONNENBLUMEN and ÖLKÜRBIS, all
#: spring-sown. Deciding by group put 44 of 51 sampled oilseed point-seasons into a
#: cycle that opens eight months before their sowing — found by breaking the group's
#: detected collapse dates down by crop name: winter rape at 2 July against soy at 1
#: September, in one "group median" of 27 August that described neither.
#:
#: `winter_cereal` needs no such list: every code in that group is autumn-sown, which
#: is what the group means.
AUTUMN_SOWN_CODES = frozenset({"301"})  # WINTERRAPS
AUTUMN_SOWN_GROUPS = frozenset({"winter_cereal"})

#: The cycle start, as (month, year offset). The offset is what the calendar season
#: could not express: a winter cereal sown in October 2023 is the 2024 crop. August
#: rather than October so winter rape's establishment is inside the window too.
AUTUMN_CYCLE_START = (8, -1)
DEFAULT_CYCLE_START = (3, 0)


def is_autumn_sown(crop_group: str | None, snar_code: str | None = None) -> bool:
    """Whether this crop was sown in the previous autumn."""
    if crop_group in AUTUMN_SOWN_GROUPS:
        return True
    return snar_code is not None and snar_code in AUTUMN_SOWN_CODES


#: The cycle ends where the calendar season already ended, deliberately: only the
#: *start* needed fixing. Trimming the tail per crop would move the requested date
#: range, and the requested range is part of the weather cache key — a month of
#: cosmetic tightening would refetch every point-season for no gain (the bug in
#: `dataset.season_bounds`' docstring, learned once already). The measured collapse
#: trims the tail anyway, which is the trim that matters.
CYCLE_END_MONTH = 10

#: Groups that never produce one sowing-to-harvest curve, so a collapse date is
#: meaningless for them — a cut is not a harvest, and the stand regrows.
MULTI_CUT_GROUPS = frozenset({"grassland", "forage_legume_grass", "alpine_pasture"})

#: What a window is actually forecasting.
STANDING = "standing"
POST_HARVEST = "post_harvest"
MULTI_CUT = "multi_cut"
UNKNOWN = "unknown"


def cycle_bounds(
    year: int, crop_group: str | None, snar_code: str | None = None
) -> tuple[date, date]:
    """Calendar range to collect for one crop-season, clipped to yesterday.

    Deliberately wider than the cycle: the collapse detector trims the tail, and
    nothing can trim a head that was never fetched.
    """
    start_month, offset = (
        AUTUMN_CYCLE_START if is_autumn_sown(crop_group, snar_code) else DEFAULT_CYCLE_START
    )
    # The end comes from the one shared definition, so a spring crop's cycle bounds
    # are byte-identical to its cached season bounds and cost no refetch at all.
    _, end = season_bounds(year, (start_month, CYCLE_END_MONTH))
    return date(year + offset, start_month, 1), end


@dataclass(frozen=True)
class CollapseConfig:
    """Thresholds for `detect_canopy_collapse`, named so an experiment can move them.

    `fraction` is of the *amplitude above the baseline*, not of the peak: a stand
    peaking at LAI 6 over a bare-soil baseline of 0.4 has collapsed at 2.4, while one
    peaking at 2.0 has collapsed at 0.9. A fraction of the raw peak would call the
    first one standing and the second one gone at the same absolute value.
    """

    fraction: float = 0.35
    #: Below the threshold this many consecutive steps before it counts. One step is a
    #: cloud artefact the despiker let through; two in a row is the stand.
    persistence: int = 2
    #: Minimum amplitude for the series to be a crop cycle at all. Below this nothing
    #: ever closed, so there is no collapse to find — a failed stand, or bare ground.
    min_amplitude: float = 0.8
    min_observations: int = 8
    #: Baseline percentile: the bare-ground level this stand returns to.
    baseline_percentile: float = 10.0


#: Threshold for *emergence* rather than canopy closure, as a share of the amplitude
#: above bare ground. The default 0.35 answers "is there a canopy"; 0.12 answers "has
#: this field started growing", which is a different and earlier date.
#:
#: The gap between the two is not cosmetic. Measured over 1008 stands with a
#: detectable cycle: closure-to-collapse runs 55-85 days by crop group, while
#: emergence-to-collapse runs 70-105 — the emergence threshold recovers two to three
#: weeks of early growth that the closure threshold calls "not yet the crop". Those
#: weeks are precisely the part a forecast is wanted for.
#:
#: Not lower than 0.12: below roughly a tenth of the amplitude the threshold sits
#: inside the noise of a bare-soil signal, and a single warm-spell weed flush dates
#: emergence to February.
EMERGENCE_FRACTION = 0.12


def detect_emergence(
    series: pd.Series,
    config: CollapseConfig | None = None,
    autumn_sown: bool = False,
) -> pd.Timestamp | None:
    """When this stand started growing, or None if it never did.

    The counterpart to `detect_canopy_collapse`: same machinery, lower threshold. What
    it marks is the first sustained rise out of bare ground — not sowing, which no
    source we have records (see `CropCycle`), and which precedes this by one to three
    weeks depending on temperature.

    `autumn_sown` clips at the dormancy trough first, so a winter cereal's emergence
    is dated to its own autumn establishment rather than to the previous crop's
    green-up. Same argument as in `detect_cycle`.
    """
    config = config or CollapseConfig()
    cycle = detect_cycle(
        series,
        config=replace(config, fraction=EMERGENCE_FRACTION),
        autumn_sown=autumn_sown,
    )
    return cycle.start


def vegetation_span(
    series: pd.Series,
    config: CollapseConfig | None = None,
    autumn_sown: bool = False,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Emergence to canopy collapse — the stretch a forecast of *this crop* may target.

    Deliberately asymmetric in how it is used: a forecast **horizon** must lie inside
    this span, because outside it the thing being predicted is not the declared crop.
    The **context** is under no such restriction — history before emergence, including
    the previous crop and the bare ground between, is exactly the site memory the
    model is meant to have.

    Wider than `CropCycle.observable_span`, which opens at canopy closure. That one
    answers "when is the canopy up"; this one answers "when is the crop growing", and
    the growing part is what a forecast is for.

    Returns `None` when either end is unmeasurable — a stand that never closed, a
    series too short, or a multi-cut sward. Never guess: a span invented for a field
    whose cycle could not be read would silently admit windows over somebody else's
    crop.
    """
    config = config or CollapseConfig()
    start = detect_emergence(series, config, autumn_sown=autumn_sown)
    collapse = detect_canopy_collapse(series, config)
    if start is None or collapse is None or collapse <= start:
        return None
    return start, collapse


def detect_canopy_collapse(
    series: pd.Series, config: CollapseConfig | None = None
) -> pd.Timestamp | None:
    """When this stand stopped being a canopy, or None if it never was one.

    Returns the first index after the seasonal peak where the value stays below the
    threshold for `persistence` steps. This marks *green gone*, which for a cereal
    runs ahead of the combine — the crop yellows and the canopy thins for a fortnight
    before it is cut. That is the honest thing to detect from reflectance, and the
    right boundary for forecasting: past it, the signal is no longer the crop.

    Never call this on multi-cut grassland. The first cut satisfies every condition
    here and the stand then regrows, so the answer would be confidently wrong — use
    `MULTI_CUT_GROUPS` to route those elsewhere.
    """
    config = config or CollapseConfig()
    filled = series.interpolate(limit_area="inside")
    values = filled.to_numpy(dtype=float)
    if np.isfinite(values).sum() < config.min_observations:
        return None

    peak_index = int(np.nanargmax(values))
    peak = values[peak_index]
    baseline = float(np.nanpercentile(values, config.baseline_percentile))
    if not np.isfinite(peak) or peak - baseline < config.min_amplitude:
        return None

    threshold = baseline + config.fraction * (peak - baseline)
    below = values < threshold

    # Scan from the first closed canopy rather than the tallest one, for the same
    # reason `detect_cycle` does: a catch crop that out-grows the crop it follows
    # would otherwise move the harvest date months into the autumn.
    sustained = _sustained_above(values, threshold, config.persistence)
    first_run = next((i for i in range(len(values)) if sustained[i]), peak_index)
    scan_from = min(first_run, peak_index)

    run = 0
    for index in range(scan_from + 1, len(values)):
        if not np.isfinite(values[index]):
            continue
        run = run + 1 if below[index] else 0
        if run >= config.persistence:
            return filled.index[index - config.persistence + 1]
    return None


@dataclass(frozen=True)
class CropCycle:
    """Where one stand's cycle begins, peaks and ends, as far as it is observable.

    Every field is optional on purpose. Sowing is not in any source we have — INVEKOS
    is a subsidy declaration, not a planting log, checked live against the endpoint —
    and an Austrian autumn is largely opaque to an optical sensor. Naming a date we
    cannot see would be worse than admitting the gap, because everything downstream
    would then trust it.

    `start` is the first sustained rise out of bare ground; `resumption` is the last
    one before the peak. For a spring crop they are the same date. For a winter cereal
    they are the autumn establishment and the spring restart, with the winter dip
    between — and when the autumn was never observed, `start` collapses onto
    `resumption` and `has_winter_dip` is False, which is the honest reading of a
    series that simply begins in January.
    """

    start: pd.Timestamp | None = None
    resumption: pd.Timestamp | None = None
    peak: pd.Timestamp | None = None
    collapse: pd.Timestamp | None = None

    @property
    def has_winter_dip(self) -> bool:
        """Two separate green-ups, so the autumn establishment really was seen."""
        if self.start is None or self.resumption is None:
            return False
        return bool((self.resumption - self.start) > pd.Timedelta(days=60))

    @property
    def observable_span(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """The stretch where the declared crop is actually on the field and visible.

        This is the window a forecast of *the crop* may live in. Outside it the signal
        belongs to something else — bare soil, a catch crop, the next crop.
        """
        begin = self.resumption or self.start
        if begin is None or self.collapse is None:
            return None
        return begin, self.collapse


def _sustained_above(values: np.ndarray, threshold: float, persistence: int) -> np.ndarray:
    """True where the series is above `threshold` and stays there for `persistence`."""
    above = values >= threshold
    sustained = above.copy()
    for offset in range(1, persistence):
        shifted = np.roll(above, -offset)
        shifted[-offset:] = above[-offset:]
        sustained &= shifted
    return sustained


def winter_trough(series: pd.Series) -> pd.Timestamp | None:
    """The dormancy minimum that separates the previous crop from this one.

    Needed because a cycle that opens in August opens on somebody else's field. The
    detector was measured doing exactly that: on 15 of 56 winter-cereal cycles the
    global peak sat in the *previous* August — one Marchfeld series peaks at LAI 5.8
    in August 2018 (the preceding crop), drops to 0.4 by October, and only then does
    the winter wheat establish and run to 4.4 the following May. Taking the highest
    point of such a series finds the wrong crop and dates its harvest to September.

    Between December and February nothing in Austria is growing: the previous crop is
    off, the new one is dormant. That trough is the only boundary in the signal that
    reliably belongs to neither, so it is where an autumn-sown cycle starts counting.
    Returns None when the series does not span a dormancy period at all.
    """
    if series.empty:
        return None
    index = pd.DatetimeIndex(series.index)
    dormant = series[(index.month == 12) | (index.month <= 2)]
    dormant = dormant.dropna()
    if dormant.empty:
        return None
    return pd.Timestamp(dormant.idxmin())


def detect_cycle(
    series: pd.Series,
    config: CollapseConfig | None = None,
    autumn_sown: bool = False,
) -> CropCycle:
    """The observable cycle of one stand: rise, peak, and canopy end.

    Uses the same threshold as `detect_canopy_collapse`, deliberately: a stand that
    counts as closed on the way up must count as gone at the same level on the way
    down, or the cycle would be defined by two different ideas of "a canopy".

    `autumn_sown` clips the series at the dormancy trough first, so the tail of the
    preceding crop cannot be mistaken for this one — see `winter_trough`. Pass it for
    the groups in `CYCLE_START`, whose window deliberately opens in the previous
    summer.
    """
    config = config or CollapseConfig()
    if autumn_sown:
        trough = winter_trough(series)
        if trough is not None:
            series = series[series.index >= trough]
    filled = series.interpolate(limit_area="inside")
    values = filled.to_numpy(dtype=float)
    if np.isfinite(values).sum() < config.min_observations:
        return CropCycle()

    peak_index = int(np.nanargmax(values))
    peak = values[peak_index]
    baseline = float(np.nanpercentile(values, config.baseline_percentile))
    if not np.isfinite(peak) or peak - baseline < config.min_amplitude:
        return CropCycle()

    threshold = baseline + config.fraction * (peak - baseline)
    sustained = _sustained_above(values, threshold, config.persistence)

    rises = [
        index for index in range(1, len(values)) if sustained[index] and not sustained[index - 1]
    ]
    if not rises:
        return CropCycle(peak=filled.index[peak_index])

    # The *first* closed canopy, not the tallest. A catch crop sown after harvest can
    # out-grow the crop it follows — measured on six of 56 winter-cereal cycles, where
    # the global maximum dated the wheat harvest to September because the green cover
    # that followed peaked higher. The declared crop is the one that closes first.
    first_run_end = len(values) - 1
    for index in range(rises[0] + 1, len(values)):
        if not sustained[index]:
            first_run_end = index
            break
    crop_peak = rises[0] + int(np.nanargmax(values[rises[0] : first_run_end + 1]))
    before_peak = [index for index in rises if index <= crop_peak]

    collapse = detect_canopy_collapse(series, config)
    if collapse is not None and pd.Timestamp(collapse) < filled.index[crop_peak]:
        collapse = None

    return CropCycle(
        start=filled.index[rises[0]],
        resumption=filled.index[before_peak[-1]] if before_peak else None,
        peak=filled.index[crop_peak],
        collapse=collapse,
    )


def classify_window(
    horizon_start: pd.Timestamp | date,
    crop_group: str | None,
    collapse: pd.Timestamp | date | None,
) -> str:
    """Which of the three regimes a window belongs to.

    They must never be averaged into one number again: measured on the held-out
    windows, mean absolute error was 0.41 after harvest against 0.75 in the standing
    crop, so a mixed aggregate mostly reports how many stubble fields it contained.
    """
    if crop_group in MULTI_CUT_GROUPS:
        return MULTI_CUT
    if collapse is None:
        return UNKNOWN
    horizon = pd.Timestamp(horizon_start)
    return POST_HARVEST if horizon >= pd.Timestamp(collapse) else STANDING


__all__ = [
    "AUTUMN_CYCLE_START",
    "AUTUMN_SOWN_CODES",
    "AUTUMN_SOWN_GROUPS",
    "CYCLE_END_MONTH",
    "EMERGENCE_FRACTION",
    "MULTI_CUT",
    "MULTI_CUT_GROUPS",
    "POST_HARVEST",
    "STANDING",
    "UNKNOWN",
    "CollapseConfig",
    "CropCycle",
    "classify_window",
    "cycle_bounds",
    "detect_canopy_collapse",
    "detect_cycle",
    "detect_emergence",
    "is_autumn_sown",
    "season_bounds",
    "vegetation_span",
    "winter_trough",
]
