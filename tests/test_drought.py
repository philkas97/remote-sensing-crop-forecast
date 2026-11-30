"""Drought physics, checked against the FAO-56 worked examples.

These are the reference values in FAO Irrigation and Drainage Paper 56, which is the
document the formulas come from. Checking against them is the difference between
"the code runs" and "the code computes Ra".
"""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.drought import (
    extraterrestrial_radiation,
    hargreaves_et0,
    penman_monteith_et0,
    standardised_anomaly,
    vapour_pressure_deficit,
)


def test_ra_matches_the_fao56_worked_example():
    """FAO-56 Example 8: 20 degrees south, 3 September -> Ra = 32.2 MJ m-2 d-1."""
    assert extraterrestrial_radiation(-20.0, 246) == pytest.approx(32.2, abs=0.2)


def test_ra_spans_the_expected_range_over_an_austrian_year():
    """A plausibility band for 48 degrees north, not a cited table value.

    Mid-July is a bit over 40 MJ and mid-January under 10 — a factor of four between
    the solstices, which is the seasonal envelope every Austrian ET0 estimate sits in.
    """
    assert 39.0 < extraterrestrial_radiation(48.0, 196) < 42.0
    assert 8.0 < extraterrestrial_radiation(48.0, 15) < 11.0


def test_ra_peaks_at_the_summer_solstice_in_the_north():
    days = range(1, 366)
    peak = max(days, key=lambda d: extraterrestrial_radiation(48.0, d))
    assert 165 <= peak <= 180, "northern-hemisphere Ra must peak around 21 June"


def test_ra_is_defined_inside_the_polar_night():
    """The sunset-hour-angle clamp: no exception, and no radiation."""
    assert extraterrestrial_radiation(80.0, 350) == pytest.approx(0.0, abs=0.2)


def test_et0_is_a_plausible_austrian_summer_rate():
    """A hot dry July day in eastern Austria: a few mm, not a fraction and not tens."""
    et0 = hargreaves_et0(
        t_min=np.array([15.0]),
        t_max=np.array([32.0]),
        t_mean=np.array([23.5]),
        latitude_deg=48.2,
        day_of_year=np.array([196]),
    )
    assert 4.0 < et0[0] < 8.0


def test_et0_rises_with_temperature_and_with_the_daily_range():
    warm = hargreaves_et0(
        np.array([15.0]), np.array([32.0]), np.array([23.5]), 48.2, np.array([196])
    )
    cool = hargreaves_et0(
        np.array([10.0]), np.array([20.0]), np.array([15.0]), 48.2, np.array([196])
    )
    narrow = hargreaves_et0(
        np.array([21.0]), np.array([26.0]), np.array([23.5]), 48.2, np.array([196])
    )
    assert warm[0] > cool[0]
    assert warm[0] > narrow[0], "a wide diurnal range means clear skies, hence more ET0"


def test_et0_never_goes_negative_in_deep_winter():
    et0 = hargreaves_et0(
        np.array([-25.0]), np.array([-18.0]), np.array([-21.0]), 48.2, np.array([15])
    )
    assert et0[0] == 0.0


def test_et0_propagates_gaps_rather_than_filling_them():
    et0 = hargreaves_et0(
        np.array([np.nan]), np.array([30.0]), np.array([20.0]), 48.2, np.array([196])
    )
    assert np.isnan(et0[0]), "a missing day must not read as zero evapotranspiration"


def test_anomaly_needs_a_baseline_it_can_measure_a_spread_from():
    assert np.isnan(standardised_anomaly(np.array(5.0), np.array([1.0, 2.0])))
    assert np.isnan(standardised_anomaly(np.array(5.0), np.array([2.0, 2.0, 2.0])))


def test_anomaly_is_the_distance_in_baseline_standard_deviations():
    baseline = np.array([10.0, 12.0, 14.0, 16.0, 18.0])  # mean 14, sd 3.16
    assert standardised_anomaly(np.array(14.0), baseline) == pytest.approx(0.0)
    assert standardised_anomaly(np.array(7.7), baseline) == pytest.approx(-2.0, abs=0.05)


# --- Volles FAO-56 Penman-Monteith -------------------------------------------------


def test_penman_monteith_agrees_with_hargreaves_on_a_calm_day():
    """The two methods should not disagree wildly where Hargreaves is at its best —
    a calm day, where the temperature range really is a fair proxy for radiation."""
    kw = dict(
        t_min=np.array([16.0]),
        t_max=np.array([32.0]),
        t_mean=np.array([24.0]),
        latitude_deg=48.2,
        day_of_year=np.array([196]),
    )
    hargreaves = hargreaves_et0(**kw)[0]
    penman = penman_monteith_et0(
        **kw,
        relative_humidity=np.array([45.0]),
        wind_2m=np.array([2.5]),
        solar_radiation=np.array([26.0]),
    )[0]
    assert penman == pytest.approx(hargreaves, rel=0.15)


def test_penman_monteith_sees_wind_that_hargreaves_cannot():
    """The reason the full method was worth wiring up: wind is the term that decides
    how fast a dry spell empties a soil, and Hargreaves has no input for it."""
    kw = dict(
        t_min=np.array([16.0]),
        t_max=np.array([32.0]),
        t_mean=np.array([24.0]),
        relative_humidity=np.array([45.0]),
        solar_radiation=np.array([26.0]),
        latitude_deg=48.2,
        day_of_year=np.array([196]),
    )
    calm = penman_monteith_et0(**kw, wind_2m=np.array([2.5]))[0]
    windy = penman_monteith_et0(**kw, wind_2m=np.array([6.0]))[0]
    assert windy > calm * 1.2


def test_et0_is_never_negative():
    et0 = penman_monteith_et0(
        t_min=np.array([-12.0]),
        t_max=np.array([-4.0]),
        t_mean=np.array([-8.0]),
        relative_humidity=np.array([95.0]),
        wind_2m=np.array([1.0]),
        solar_radiation=np.array([1.5]),
        latitude_deg=48.2,
        day_of_year=np.array([15]),
    )
    assert et0[0] >= 0.0


def test_vpd_uses_the_mean_of_the_extremes_not_the_extreme_of_the_mean():
    """The saturation curve is convex, so e° at the mean temperature understates the
    daily saturation — by most on exactly the wide-range day the number is for."""
    from remote_sensing_crop_forecast.drought import saturation_vapour_pressure

    t_min, t_max = np.array([10.0]), np.array([34.0])
    correct = vapour_pressure_deficit(t_min, t_max, np.array([50.0]))[0]
    naive_saturation = saturation_vapour_pressure(np.array([22.0]))[0]
    naive = naive_saturation - naive_saturation * 0.5
    assert correct > naive


def test_vpd_is_zero_at_saturation():
    assert vapour_pressure_deficit(np.array([20.0]), np.array([20.0]), np.array([100.0]))[0] == (
        pytest.approx(0.0)
    )
