"""Zoning a field from its own history, when the history is a crop rotation.

The property these tests defend: a zone is a statement about *productivity*, so a
cell that was sown or emerged late but grew the same canopy must not land in a weaker
zone — and a year in which part of the read polygon was somebody else's Schlag must
not decide where that part goes.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from remote_sensing_crop_forecast.zones import (
    MIN_PEAK_LAI,
    assign_zones,
    crop_robust_level,
    normalise,
    prior_years,
    season_peak,
    season_window,
    seasonal_mean,
    stable_cells,
    zone_departure,
)


def _dates(year: int, step_days: int = 10) -> list[date]:
    """One acquisition every `step_days`, February to November."""
    start, end = date(year, 2, 1), date(year, 11, 30)
    out = []
    day = start
    while day <= end:
        out.append(day)
        day += timedelta(days=step_days)
    return out


def _curve(days: list[date], peak_day: date, peak: float, width_days: float) -> np.ndarray:
    """A single-peaked canopy: Gaussian in time, zero far from the peak."""
    offsets = np.array([(d - peak_day).days for d in days], dtype=float)
    return peak * np.exp(-0.5 * (offsets / width_days) ** 2)


def _field(
    days: list[date],
    peak_day: date,
    peaks: np.ndarray,
    width_days: float = 30.0,
    delays: np.ndarray | None = None,
) -> np.ndarray:
    """`(n_cells, n_dates)`: each cell its own peak height and, optionally, a delay."""
    delays = np.zeros(peaks.size) if delays is None else delays
    return np.vstack(
        [
            _curve(days, peak_day + timedelta(days=int(lag)), float(height), width_days)
            for height, lag in zip(peaks, delays, strict=True)
        ]
    )


# --- the season window -------------------------------------------------------------


def test_season_window_finds_a_winter_cereal_in_may_and_maize_in_august():
    days = _dates(2023)
    peaks = np.linspace(3.0, 5.0, 10)
    cereal = season_window(_field(days, date(2023, 5, 20), peaks), days, 2023)
    maize = season_window(_field(days, date(2023, 8, 10), peaks), days, 2023)

    assert cereal is not None and maize is not None
    assert cereal.start.month in (4, 5) and cereal.end.month in (5, 6)
    assert maize.start.month in (7, 8) and maize.end.month in (8, 9)


def test_a_catch_crop_after_the_harvest_is_not_part_of_the_season():
    """Contiguous around the peak: a smaller second canopy is a different crop."""
    days = _dates(2023)
    peaks = np.full(10, 5.0)
    main = _field(days, date(2023, 5, 20), peaks, width_days=20)
    catch = _field(days, date(2023, 9, 1), np.full(10, 3.0), width_days=12)
    window = season_window(main + catch, days, 2023)

    assert window is not None
    assert window.end < date(2023, 7, 15)


def test_duplicate_scenes_of_one_day_count_once():
    """Overlapping tiles deliver one acquisition two or three times. A spike seen three
    times must neither pass the minimum-dates test nor survive the running median."""
    days = _dates(2023)
    values = _field(days, date(2023, 6, 1), np.full(8, 4.0))
    # A hazy outlier on 2023-03-12, as three scenes.
    spike_day = date(2023, 3, 12)
    spike = np.full((8, 3), 9.0)
    triplicated = np.hstack([values, spike])
    triplicated_days = days + [spike_day] * 3
    window = season_window(triplicated, triplicated_days, 2023)

    assert window is not None
    assert window.peak.month in (5, 6)

    # Three scenes of one clear day are one date, not three.
    few = [date(2023, 5, 1)] * 3 + [date(2023, 6, 1)] * 3
    assert season_window(np.full((5, 6), 4.0), few, 2023, min_dates=3) is None


def test_bare_soil_is_not_a_season():
    """2022 in the catalogue: a few March scenes 'peaking' at LAI 0.3."""
    days = _dates(2022)
    flat = np.full((10, len(days)), 0.3)
    assert season_window(flat, days, 2022) is None
    assert MIN_PEAK_LAI > 0.3


def test_a_year_without_enough_clear_dates_has_no_season():
    days = _dates(2023)
    values = _field(days, date(2023, 6, 1), np.full(10, 4.0))
    values[:, 3:] = np.nan  # clouded out after March
    assert season_window(values, days, 2023) is None


# --- the per-cell statistic ---------------------------------------------------------


def test_season_peak_does_not_punish_a_late_cell_that_grows_the_same_canopy():
    """The core of the crop-robust zoning. In a maize year a fixed April-June window
    is emergence, so a late-sown strip reads as weak; near-peak LAI in the crop's own
    season does not."""
    days = _dates(2023, step_days=5)
    peaks = np.full(6, 4.5)
    delays = np.array([0, 0, 0, 21, 21, 21])  # half the field emerged three weeks late
    maize = _field(days, date(2023, 8, 1), peaks, width_days=35, delays=delays)

    calendar = seasonal_mean(maize, days, (2023,))
    peak, window = season_peak(maize, days, 2023)

    assert window is not None
    # The calendar window calls the late half weaker...
    assert calendar[3:].mean() < 0.8 * calendar[:3].mean()
    # ...the season's own peak sees the same canopy.
    assert np.allclose(peak[:3].mean(), peak[3:].mean(), rtol=0.08)


def test_season_peak_ranks_cells_by_canopy():
    days = _dates(2024)
    peaks = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    peak, _ = season_peak(_field(days, date(2024, 5, 20), peaks), days, 2024)
    assert np.all(np.diff(peak) > 0)


def test_season_peak_leaves_excluded_and_unread_cells_nan():
    days = _dates(2024)
    values = _field(days, date(2024, 5, 20), np.full(5, 4.0))
    values[4] = np.nan
    cells = np.array([True, True, False, True, True])
    peak, _ = season_peak(values, days, 2024, cells=cells)
    assert np.isnan(peak[2]) and np.isnan(peak[4])
    assert np.isfinite(peak[[0, 1, 3]]).all()


# --- normalisation and the multi-year level -----------------------------------------


def test_rank_normalisation_maps_onto_zero_one_and_shares_ties():
    scaled = normalise(np.array([5.0, 1.0, 3.0, 3.0, np.nan]))
    assert scaled[1] == pytest.approx(0.0)
    assert scaled[0] == pytest.approx(1.0)
    assert scaled[2] == scaled[3] == pytest.approx(0.5)
    assert np.isnan(scaled[4])


def test_zscore_normalisation_is_centred_and_unit():
    scaled = normalise(np.array([1.0, 2.0, 3.0, 4.0]), "zscore")
    assert scaled.mean() == pytest.approx(0.0)
    assert scaled.std() == pytest.approx(1.0)


def test_unknown_normalisation_is_an_error():
    with pytest.raises(ValueError):
        normalise(np.array([1.0, 2.0]), "minmax")  # type: ignore[arg-type]


def _rotation(
    productivity: np.ndarray, delays: np.ndarray
) -> tuple[np.ndarray, list[date], dict[int, str]]:
    """Three seasons on one field: wheat, maize with uneven emergence, barley.

    The same soil decides the canopy every year; only the maize year adds a sowing
    delay that has nothing to do with it.
    """
    blocks, days = [], []
    plans = [
        (2021, date(2021, 5, 25), 1.0, np.zeros_like(delays), "138"),
        (2022, date(2022, 8, 5), 1.1, delays, "105"),
        (2023, date(2023, 5, 15), 0.9, np.zeros_like(delays), "110"),
    ]
    for year, peak_day, scale, lag, _ in plans:
        year_days = _dates(year, step_days=5)
        blocks.append(_field(year_days, peak_day, scale * productivity, 30, lag))
        days += year_days
    return np.hstack(blocks), days, {year: crop for year, _, _, _, crop in plans}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(normalise(a), normalise(b))[0, 1])


def test_crop_robust_level_recovers_productivity_through_a_maize_year():
    rng = np.random.default_rng(0)
    productivity = np.linspace(3.0, 5.0, 40)
    # Random strips sown late in the maize year, unrelated to the soil.
    delays = rng.choice([0, 25], size=40)
    values, days, _ = _rotation(productivity, delays)

    zoning = crop_robust_level(values, days, (2021, 2022, 2023))
    assert zoning.years == (2021, 2022, 2023)
    assert _spearman(zoning.level, productivity) > 0.99


def test_over_a_summer_crop_rotation_the_calendar_window_ranks_sowing_dates():
    """The failure the crop-robust zoning exists for. Maize, sugar beet, maize: in
    April to June each of those years is bare soil and emergence, so the calendar mean
    sorts cells by which strip came up first — a different strip every year."""
    rng = np.random.default_rng(1)
    productivity = np.linspace(3.0, 5.0, 40)
    blocks, days = [], []
    for year, peak_day in (
        (2021, date(2021, 8, 5)),
        (2022, date(2022, 8, 25)),
        (2023, date(2023, 8, 1)),
    ):
        year_days = _dates(year, step_days=5)
        lag = rng.choice([0, 12, 25], size=40)
        blocks.append(_field(year_days, peak_day, productivity, 35, lag))
        days += year_days
    values = np.hstack(blocks)

    calendar = seasonal_mean(values, days, (2021, 2022, 2023))
    zoning = crop_robust_level(values, days, (2021, 2022, 2023))

    assert _spearman(zoning.level, productivity) > 0.95
    assert _spearman(calendar, productivity) < 0.6


def test_crop_robust_level_drops_a_year_without_a_season():
    productivity = np.linspace(3.0, 5.0, 20)
    values, days, _ = _rotation(productivity, np.zeros(20))
    bare = [i for i, d in enumerate(days) if d.year == 2022]
    values[:, bare] = 0.2
    zoning = crop_robust_level(values, days, (2021, 2022, 2023))
    assert zoning.years == (2021, 2023)
    assert set(zoning.peaks) == {2021, 2023}


def test_crop_robust_level_leaves_excluded_cells_unzoned():
    productivity = np.linspace(3.0, 5.0, 20)
    values, days, _ = _rotation(productivity, np.zeros(20))
    cells = np.ones(20, dtype=bool)
    cells[:4] = False
    zoning = crop_robust_level(values, days, (2021, 2023), cells=cells)
    zones = assign_zones(zoning.level, 4)
    assert np.isnan(zoning.level[:4]).all()
    assert (zones[:4] == 0).all()
    assert set(zones[4:].tolist()) == {1, 2, 3, 4}


def test_zone_departure_is_in_lai_and_centred():
    productivity = np.linspace(3.0, 5.0, 20)
    values, days, _ = _rotation(productivity, np.zeros(20))
    zoning = crop_robust_level(values, days, (2021, 2023))
    zones = assign_zones(zoning.level, 4)
    departure = zone_departure(zoning.peaks, zones)

    assert departure.shape == (4,)
    assert departure.sum() == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(departure) > 0)
    # Weakest to strongest quarter of a 3-5 LAI field: about 1.5 LAI apart.
    assert 1.0 < departure[-1] - departure[0] < 2.0


def test_relative_zone_departure_is_a_share_of_the_level_and_scale_free():
    """A year with twice the canopy everywhere is the same pattern, not twice the map."""
    productivity = np.linspace(3.0, 5.0, 20)
    values, days, _ = _rotation(productivity, np.zeros(20))
    zoning = crop_robust_level(values, days, (2021, 2023))
    zones = assign_zones(zoning.level, 4)
    relative = zone_departure(zoning.peaks, zones, relative=True)
    doubled = zone_departure({y: 2 * p for y, p in zoning.peaks.items()}, zones, relative=True)

    assert relative.sum() == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(relative, doubled)
    # 3-5 LAI around a level of 4: the extremes are a few tenths off the mean.
    assert -0.4 < relative[0] < -0.1 < 0.1 < relative[-1] < 0.4


# --- which years, which cells -------------------------------------------------------


def test_prior_years_never_include_the_forecast_year_or_later():
    assert prior_years(2025, [2020, 2021, 2023, 2024, 2025, 2026]) == (2020, 2021, 2023, 2024)
    assert prior_years(2026, [2026, 2025, 2024]) == (2024, 2025)
    assert prior_years(2020, [2020, 2021]) == ()


def test_stable_cells_drop_the_strip_that_was_a_neighbour():
    n = 10
    shares = {
        2026: np.ones(n),
        # In 2024 the parcel stopped short of the last two cells.
        2024: np.array([1.0] * 8 + [0.1, 0.0]),
        2023: np.ones(n),
    }
    result = stable_cells(shares, 2026, [2023, 2024])
    assert result.years == (2023, 2024)
    assert result.mask.tolist() == [True] * 8 + [False, False]
    assert not result.dropped


def test_a_year_whose_parcel_was_mostly_elsewhere_is_dropped_not_intersected():
    """Intersecting a year that covered a third of the field would leave a remnant."""
    n = 9
    shares = {
        2026: np.ones(n),
        2021: np.array([1.0] * 3 + [0.0] * 6),
        2023: np.ones(n),
    }
    result = stable_cells(shares, 2026, [2021, 2023])
    assert result.years == (2023,)
    assert result.dropped == {2021: pytest.approx(0.333, abs=1e-3)}
    assert result.mask.all()


def test_a_year_without_a_parcel_is_dropped_and_the_forecast_year_is_required():
    shares = {2026: np.ones(4), 2023: np.ones(4)}
    result = stable_cells(shares, 2026, [2022, 2023])
    assert result.years == (2023,)
    assert 2022 in result.dropped
    with pytest.raises(KeyError):
        stable_cells(shares, 2025, [2023])


def test_stable_cells_respect_the_measured_mask():
    """Edge cells are copies of their neighbour, not measurements."""
    shares = {2026: np.ones(5), 2024: np.ones(5)}
    measured = np.array([False, True, True, True, False])
    result = stable_cells(shares, 2026, [2024], cells=measured)
    assert result.mask.tolist() == measured.tolist()
