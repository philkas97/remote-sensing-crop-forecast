"""Management zones inside one field, and the series each zone carries.

A field is not uniform, and the question a farmer asks is rarely "what is the field's
average". It is "the sandy corner runs out of water first — does that show, and does
it show *before* it is visible from the road". This module turns a `FieldGrid` into a
small number of zones ordered from the weakest part of the field to the strongest,
and gives each zone one time series.

Three decisions here carry the whole design.

**Zones come from the field's own history, never from the season being forecast.**
Ranking cells by this year's canopy and then asking a model to predict this year's
canopy per zone would score a forecast against a partition that already read the
answer. The zoning statistics therefore take the years they may use, and the callers
pass seasons that ended before the forecast date (`prior_years`).

**A zone is an average of cells, not a representative cell.** A single 10 m pixel of
LAI carries the retrieval's own noise; the mean over a few dozen cells of the same
productivity class is the same quantity measured many times. The zone series is what
gets forecast, which is also closer to how a farmer would act — on a patch, not a
pixel.

**The history is a rotation, not a row of wheat years.** A field that carries wheat in
the forecast year carried maize, sugar beet or barley in most of the years before it,
and a fixed calendar window means something different for each: April to June is the
standing canopy of a winter cereal and bare soil under a maize crop. Averaging that
window over a rotation ranks cells partly by when they were sown and when they
emerged. `crop_robust_level` therefore measures every year inside that year's *own*
season — each cell's near-peak LAI while the field's main crop stands — puts the
years on one scale by normalising within the year, and only then averages. The
older calendar-window statistic (`seasonal_mean`) stays, so the two can be compared.
And a cell only counts if it lay inside the site's declared parcel in every year used
(`stable_cells`): the polygon a field is read with is one year's boundary, and in
another year part of it was the neighbour's Schlag.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np

#: Default number of zones. Five is the convention in the precision-agriculture
#: literature and the one the question is usually posed in ("Zone 1 gegen Zone 5"),
#: and it keeps roughly 20 % of a field's cells in each class — enough cells to
#: average, few enough classes that the extremes are genuinely different ground.
DEFAULT_N_ZONES = 5

#: Months the main crop of a year can stand in. March to September covers every
#: Kulturart in these rotations — a winter cereal peaks in May or June, maize and
#: sugar beet in August or September. October is left out because the *next* crop
#: stands there: rapeseed or a winter cereal sown in late summer reaches a real
#: canopy before winter, and it belongs to the following year's declaration.
SEASON_MONTHS: tuple[int, int] = (3, 9)

#: Share of its own peak the field must hold for a date to count as standing canopy.
#: Half is low enough to keep the whole plateau of every crop, and high enough to
#: drop bare soil, an emerging stand, and a catch crop after the harvest — those are
#: the dates where cells differ by *when* things happened rather than by how well.
SEASON_FRACTION = 0.5

#: Upper quantile of a cell's readings inside the season. Near the peak rather than
#: the mean over the window: a cell that emerges a week late but reaches the same
#: canopy is not a weak cell, and a mean over the window would call it one. Not the
#: maximum either, which is one cloud-edge retrieval away from an outlier.
PEAK_QUANTILE = 0.9

#: A date counts towards the field's own curve only when this share of its cells
#: read on it. A median over the few cells a cloud gap left is the median of a
#: corner, and a peak found on it is the corner's peak.
MIN_DATE_COVERAGE = 0.5

#: Readings a cell needs inside the season for its near-peak value to mean anything.
MIN_CELL_OBSERVATIONS = 3

#: Fewest well-covered dates a year needs inside `SEASON_MONTHS` before its season is
#: located at all. Below this the "peak" is whichever date was clear. Calendar dates,
#: not scenes: where tiles overlap one acquisition arrives as up to three scenes.
MIN_SEASON_DATES = 4

#: Field-median LAI below which a year has no crop season to measure. 2022 is the
#: case in point — four March scenes in the catalogue, "peaking" at LAI 0.3 — and a
#: ranking of bare soil by its retrieval noise is not a productivity map.
MIN_PEAK_LAI = 1.0

Normalisation = Literal["rank", "zscore"]


@dataclass(frozen=True)
class ZoneSeries:
    """One zone of one field: which cells, and the mean series over them.

    `values` is `(n_dates,)` with NaN where no cell of the zone had a reading, which
    is a cloudy date rather than a gap in the zone.
    """

    zone: int
    cell_indices: np.ndarray
    values: np.ndarray
    #: Mean of the ranking statistic over this zone's cells — the productivity level
    #: the zone was defined by, carried so a report can say what "zone 1" means here.
    level: float

    @property
    def n_cells(self) -> int:
        return int(self.cell_indices.size)


def seasonal_mean(
    values: np.ndarray,
    dates: list[date],
    years: tuple[int, ...],
    months: tuple[int, int] = (4, 6),
) -> np.ndarray:
    """Per-cell mean of `values` over the given years and month range.

    `values` is `(n_cells, n_dates)`. The window matters: averaging a whole calendar
    year mixes bare soil into the statistic and ranks cells by how early they were
    ploughed. April to June is the standing canopy for a winter cereal, which is when
    a weak patch of a field actually looks different from a strong one.

    Cells with no reading in the window come back NaN and are excluded from zoning by
    `assign_zones` rather than silently landing in the lowest class.

    Only right for years that carried a winter cereal. Over a rotation the same
    window is bare soil in a maize year and a young stand in a sugar-beet year, so the
    mean ranks cells by sowing and emergence as much as by productivity — kept as the
    original zoning, for comparison with `crop_robust_level`.
    """
    selected = [
        index
        for index, day in enumerate(dates)
        if day.year in years and months[0] <= day.month <= months[1]
    ]
    if not selected:
        return np.full(values.shape[0], np.nan)
    window = values[:, selected]
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(np.isfinite(window), window, np.nan), axis=1)


@dataclass(frozen=True)
class SeasonWindow:
    """Where one year's main crop stood on this field, read off the field's own curve.

    Found from the data rather than looked up by Kulturart: the declared crop says
    *what* grew, but the sowing date, a late spring or a catch crop decide *when* it
    stood, and those are exactly the things a fixed table gets wrong.
    """

    year: int
    start: date
    peak: date
    end: date
    #: The field's median LAI at its peak, so a report can tell a maize canopy from a
    #: thin spring cereal without the crop code.
    peak_lai: float
    #: Well-covered dates inside the window — how much the peak statistic rests on.
    n_dates: int


def _running_median(series: np.ndarray) -> np.ndarray:
    """Three-point running median; the ends take the three points nearest them.

    One hazy or cloud-edge date can spike the field median; a median of three removes
    a single such date without shifting a real peak that lasts two acquisitions. Not
    a two-point median at the ends: that is a mean, and a spike on the first clear
    day of March would come through it at half height.
    """
    out = series.astype(float).copy()
    if series.size < 3:
        return out
    for index in range(series.size):
        lo = min(max(0, index - 1), series.size - 3)
        out[index] = float(np.median(series[lo : lo + 3]))
    return out


def _daily(values: np.ndarray, dates: list[date], keep: list[int]) -> tuple[list[date], np.ndarray]:
    """The columns `keep`, one per calendar day, duplicates averaged per cell.

    Where Sentinel-2 tiles overlap, one acquisition arrives as two or three scenes a
    few seconds apart. Counted separately they pass a minimum-dates test on one clear
    morning, and they defeat a running median: a spike seen three times is the median
    of its own neighbourhood.
    """
    days = sorted({dates[index] for index in keep})
    out = np.full((values.shape[0], len(days)), np.nan)
    position = {day: column for column, day in enumerate(days)}
    sums = np.zeros_like(out)
    counts = np.zeros(out.shape, dtype=int)
    for index in keep:
        column = position[dates[index]]
        finite = np.isfinite(values[:, index])
        sums[finite, column] += values[finite, index]
        counts[finite, column] += 1
    seen = counts > 0
    out[seen] = sums[seen] / counts[seen]
    return days, out


def season_window(
    values: np.ndarray,
    dates: list[date],
    year: int,
    *,
    cells: np.ndarray | None = None,
    months: tuple[int, int] = SEASON_MONTHS,
    fraction: float = SEASON_FRACTION,
    min_coverage: float = MIN_DATE_COVERAGE,
    min_dates: int = MIN_SEASON_DATES,
    min_peak: float = MIN_PEAK_LAI,
) -> SeasonWindow | None:
    """The stretch of `year` in which the field's main crop stood, or None.

    The field median over `cells` is followed through the year's months, one value
    per calendar day; the window is the contiguous run of well-covered days around
    its (running-median) peak that stays above `fraction` of that peak. Contiguous,
    so that a second, smaller canopy later in the year — a catch crop after the
    harvest — is not stitched onto the main one.
    """
    mask = np.ones(values.shape[0], dtype=bool) if cells is None else np.asarray(cells, bool)
    if not mask.any():
        return None

    candidates = [
        index
        for index, day in enumerate(dates)
        if day.year == year and months[0] <= day.month <= months[1]
    ]
    if not candidates:
        return None
    days, block = _daily(values[mask], dates, candidates)
    covered = [
        column
        for column in range(len(days))
        if np.isfinite(block[:, column]).mean() >= min_coverage
    ]
    if len(covered) < min_dates:
        return None

    medians = np.array([float(np.nanmedian(block[:, column])) for column in covered])
    smooth = _running_median(medians)
    top = int(np.argmax(smooth))
    peak = float(smooth[top])
    if not np.isfinite(peak) or peak < min_peak:
        return None

    threshold = fraction * peak
    lo = top
    while lo > 0 and smooth[lo - 1] >= threshold:
        lo -= 1
    hi = top
    while hi < len(covered) - 1 and smooth[hi + 1] >= threshold:
        hi += 1
    return SeasonWindow(
        year=year,
        start=days[covered[lo]],
        peak=days[covered[top]],
        end=days[covered[hi]],
        peak_lai=round(peak, 3),
        n_dates=hi - lo + 1,
    )


def season_peak(
    values: np.ndarray,
    dates: list[date],
    year: int,
    *,
    cells: np.ndarray | None = None,
    quantile: float = PEAK_QUANTILE,
    min_observations: int = MIN_CELL_OBSERVATIONS,
    months: tuple[int, int] = SEASON_MONTHS,
    fraction: float = SEASON_FRACTION,
    min_coverage: float = MIN_DATE_COVERAGE,
    min_dates: int = MIN_SEASON_DATES,
    min_peak: float = MIN_PEAK_LAI,
) -> tuple[np.ndarray, SeasonWindow | None]:
    """Each cell's near-peak LAI inside the year's own season, in LAI units.

    Every reading inside the window counts, including days too cloudy to locate the
    season by — a cell that was clear on a half-cloudy day read its own canopy. Cells
    outside `cells`, or with fewer than `min_observations` days read, come back NaN.
    """
    out = np.full(values.shape[0], np.nan)
    window = season_window(
        values,
        dates,
        year,
        cells=cells,
        months=months,
        fraction=fraction,
        min_coverage=min_coverage,
        min_dates=min_dates,
        min_peak=min_peak,
    )
    if window is None:
        return out, None

    selected = [index for index, day in enumerate(dates) if window.start <= day <= window.end]
    _, block = _daily(values, dates, selected)
    enough = np.isfinite(block).sum(axis=1) >= min_observations
    if cells is not None:
        enough &= np.asarray(cells, bool)
    if enough.any():
        out[enough] = np.nanquantile(block[enough], quantile, axis=1)
    return out, window


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """0-based ranks with ties sharing their mean rank."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for index in np.flatnonzero(counts > 1):
        tied = inverse == index
        ranks[tied] = ranks[tied].mean()
    return ranks


def normalise(level: np.ndarray, method: Normalisation = "rank") -> np.ndarray:
    """Put one year's per-cell statistic on a scale that is comparable across years.

    A maize canopy and a barley canopy differ in LAI by more than the weak and the
    strong corner of either, so raw values averaged over a rotation are dominated by
    whichever crops happened to be the tall ones. Within-year normalisation keeps only
    where each cell stood *relative to the rest of the field that year*.

    `rank` maps to [0, 1] by percentile rank — robust to a few outlier cells and the
    default. `zscore` keeps the shape of the distribution, so a year with a real
    contrast weighs more than a year that was flat apart from noise.
    """
    out = np.full(level.shape, np.nan)
    finite = np.isfinite(level)
    count = int(finite.sum())
    if count < 2:
        return out
    present = level[finite]
    if method == "rank":
        out[finite] = _average_ranks(present) / (count - 1)
    elif method == "zscore":
        spread = float(present.std())
        out[finite] = 0.0 if spread == 0 else (present - present.mean()) / spread
    else:
        raise ValueError(f"unknown normalisation {method!r}")
    return out


@dataclass(frozen=True)
class Zoning:
    """A field's productivity ranking from its history, and what it rests on."""

    #: Per cell, the across-year mean of the normalised near-peak LAI. NaN for a cell
    #: that is not zoned: outside the stable mask, or read in too few of the years.
    level: np.ndarray
    #: The years that actually contributed — a requested year without a locatable
    #: season is dropped, not padded.
    years: tuple[int, ...]
    windows: tuple[SeasonWindow, ...]
    #: Per contributing year, each cell's raw near-peak LAI. Kept for the zone-map
    #: baseline, which needs the departures in LAI units, not in ranks.
    peaks: Mapping[int, np.ndarray] = field(default_factory=dict)
    method: str = "rank"


def crop_robust_level(
    values: np.ndarray,
    dates: list[date],
    years: Iterable[int],
    *,
    cells: np.ndarray | None = None,
    method: Normalisation = "rank",
    min_year_share: float = 0.5,
    quantile: float = PEAK_QUANTILE,
    months: tuple[int, int] = SEASON_MONTHS,
    fraction: float = SEASON_FRACTION,
) -> Zoning:
    """Rank a field's cells by their productivity over a crop rotation.

    Per year: each cell's near-peak LAI inside that year's own season
    (`season_peak`), normalised across the field's cells (`normalise`). Then the mean
    over years. A cell needs a value in at least `min_year_share` of the contributing
    years; one clear reading in one year is not a history.

    The caller decides which years are history. They must precede the season being
    forecast — see `prior_years`.
    """
    peaks: dict[int, np.ndarray] = {}
    windows: list[SeasonWindow] = []
    for year in sorted(set(years)):
        peak, window = season_peak(
            values, dates, year, cells=cells, quantile=quantile, months=months, fraction=fraction
        )
        if window is None or np.isfinite(peak).sum() < 2:
            continue
        peaks[year] = peak
        windows.append(window)

    level = np.full(values.shape[0], np.nan)
    if peaks:
        stack = np.vstack([normalise(peak, method) for peak in peaks.values()])
        count = np.isfinite(stack).sum(axis=0)
        needed = max(1, int(np.ceil(min_year_share * len(peaks))))
        enough = count >= needed
        if enough.any():
            level[enough] = np.nanmean(stack[:, enough], axis=0)
    return Zoning(
        level=level,
        years=tuple(peaks),
        windows=tuple(windows),
        peaks=peaks,
        method=method,
    )


def zone_departure(
    peaks: Mapping[int, np.ndarray], zones: np.ndarray, *, relative: bool = False
) -> np.ndarray:
    """Each zone's usual near-peak LAI against the mean over zones, averaged over years.

    Index `i` is zone `i + 1`. Each year is measured inside its own season, so a maize
    year contributes its canopy rather than its bare soil in May. "Mean over zones"
    rather than over cells, matching `forecast.relational.anomaly`.

    `relative=False` gives the departure in LAI. `relative=True` gives it as a share
    of the field's level that year (-0.1 is a zone with a tenth less canopy), which is
    the form a zone map is applied in: multiplied onto a forecast field level, the
    pattern shrinks as the canopy ripens off and is gone at the harvest, where an
    LAI offset carried to the end of July would predict a weak corner still a unit
    behind on stubble. Relative also puts a maize year and a barley year on one scale
    before they are averaged.
    """
    n_zones = int(zones.max()) if zones.size else 0
    if n_zones < 1 or not peaks:
        return np.zeros(n_zones)
    rows = []
    for peak in peaks.values():
        means = np.full(n_zones, np.nan)
        for zone in range(1, n_zones + 1):
            members = (zones == zone) & np.isfinite(peak)
            if members.any():
                means[zone - 1] = float(peak[members].mean())
        if np.isfinite(means).sum() < 2:
            continue
        centre = float(np.nanmean(means))
        if relative:
            if centre <= 0:
                continue
            rows.append(means / centre - 1.0)
        else:
            rows.append(means - centre)
    if not rows:
        return np.zeros(n_zones)
    with np.errstate(invalid="ignore"):
        departure = np.nanmean(np.vstack(rows), axis=0)
    return np.nan_to_num(departure, nan=0.0)


def prior_years(forecast_year: int, years: Iterable[int]) -> tuple[int, ...]:
    """The years strictly before `forecast_year`, oldest first.

    Strictly before, not merely "other than": a zone map a farmer could have had on
    the forecast date was drawn from seasons that had ended by then, and a later
    season would carry the field's response to this year's weather back into it.
    """
    return tuple(sorted({year for year in years if year < forecast_year}))


#: Share of a cell that must lie inside a year's declared parcel for that cell to
#: count as this field in that year. Not 1.0: INVEKOS boundaries are re-digitised
#: between years and shift by a few metres, which is not a different field.
MIN_PARCEL_SHARE = 0.75

#: Share of the forecast-year field a zoning year's parcel must cover for that year
#: to be used at all. Below it the parcel was mostly somewhere else that year — the
#: Schlag was split or merged — and intersecting it in would shrink the field to a
#: remnant; dropping the year keeps the field and loses one season. Half, not more:
#: on the first six fields the history parcels covered 62-82 % of the wheat-year
#: polygon in every year alike (a boundary that moved once), and a stricter bar would
#: have discarded the whole history instead of the strip that changed hands.
MIN_FIELD_SHARE = 0.5


@dataclass(frozen=True)
class StableCells:
    """Cells that were this field in every year used, and which years survived."""

    mask: np.ndarray
    years: tuple[int, ...]
    #: Years left out because their parcel covered too little of the field, with
    #: the share it did cover.
    dropped: Mapping[int, float]


def stable_cells(
    shares: Mapping[int, np.ndarray],
    forecast_year: int,
    years: Iterable[int],
    *,
    cells: np.ndarray | None = None,
    min_share: float = MIN_PARCEL_SHARE,
    min_field_share: float = MIN_FIELD_SHARE,
) -> StableCells:
    """Restrict a field to the cells that belonged to it in every year used.

    `shares[year]` is each cell's area share inside that year's parcel at the site.
    The polygon a field was read with is one year's boundary; in another year part of
    it can be a neighbour's Schlag with another crop, and a cell there describes the
    neighbour. The forecast year's parcel is required; a history year without a
    parcel, or whose parcel covers less than `min_field_share` of the field, is
    dropped rather than intersected in.
    """
    if forecast_year not in shares:
        raise KeyError(f"no parcel for the forecast year {forecast_year}")
    base = np.ones(np.asarray(shares[forecast_year]).shape, dtype=bool)
    if cells is not None:
        base &= np.asarray(cells, bool)
    mask = base & (np.asarray(shares[forecast_year]) >= min_share)

    kept: list[int] = []
    dropped: dict[int, float] = {}
    for year in sorted(set(years)):
        if year not in shares:
            dropped[year] = 0.0
            continue
        inside = np.asarray(shares[year]) >= min_share
        covered = float(inside[mask].mean()) if mask.any() else 0.0
        if covered < min_field_share:
            dropped[year] = round(covered, 3)
            continue
        kept.append(year)
        mask = mask & inside
    return StableCells(mask=mask, years=tuple(kept), dropped=dropped)


def assign_zones(level: np.ndarray, n_zones: int = DEFAULT_N_ZONES) -> np.ndarray:
    """Zone index 1..n per cell, by quantile of `level`. NaN cells get 0.

    Quantiles of the field's own distribution, not fixed LAI thresholds: a zone is a
    statement about *this* field's variation, and a threshold that splits one field
    into five classes puts another entirely in one.
    """
    zones = np.zeros(level.shape[0], dtype=int)
    finite = np.isfinite(level)
    if finite.sum() < n_zones:
        return zones

    ranks = np.argsort(np.argsort(level[finite]))
    edges = np.linspace(0, finite.sum(), n_zones + 1)[1:-1]
    zones[finite] = np.searchsorted(edges, ranks, side="right") + 1
    return zones


def zone_series(values: np.ndarray, zones: np.ndarray, level: np.ndarray) -> list[ZoneSeries]:
    """One mean series per zone, weakest first.

    Means ignore missing cells rather than propagating them: on a partly cloudy date
    some cells of a zone read and others do not, and the mean of what was seen is a
    better estimate of the zone than a NaN.
    """
    out: list[ZoneSeries] = []
    for zone in range(1, int(zones.max()) + 1 if zones.size else 1):
        members = np.flatnonzero(zones == zone)
        if members.size == 0:
            continue
        block = values[members]
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(np.where(np.isfinite(block), block, np.nan), axis=0)
        out.append(
            ZoneSeries(
                zone=zone,
                cell_indices=members,
                values=mean,
                level=float(np.nanmean(level[members])),
            )
        )
    return out


def zone_contrast(series: list[ZoneSeries]) -> float:
    """How far apart the extremes of the field are, in the zoning statistic.

    The number that decides whether a field is worth this test at all: on a uniform
    field every zone is the same ground and a perfect relative forecast is
    indistinguishable from a broken one.
    """
    if len(series) < 2:
        return 0.0
    levels = [s.level for s in series]
    return float(max(levels) - min(levels))


__all__ = [
    "DEFAULT_N_ZONES",
    "MIN_FIELD_SHARE",
    "MIN_PARCEL_SHARE",
    "MIN_PEAK_LAI",
    "PEAK_QUANTILE",
    "SEASON_FRACTION",
    "SEASON_MONTHS",
    "SeasonWindow",
    "StableCells",
    "ZoneSeries",
    "Zoning",
    "assign_zones",
    "crop_robust_level",
    "normalise",
    "prior_years",
    "season_peak",
    "season_window",
    "seasonal_mean",
    "stable_cells",
    "zone_contrast",
    "zone_departure",
    "zone_series",
]
