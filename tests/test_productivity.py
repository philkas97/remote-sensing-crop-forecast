"""Productivity metrics — the candidates yield gets validated against.

Pure functions over a series, so everything here is offline and exact. What the tests
protect is mostly the difference between *zero* and *unknown*: these numbers get
averaged into a crop x region x year cell and correlated, and a single 0.0 standing in
for "nobody saw this field" moves a cell's mean in a way no later step can detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.productivity import (
    PAR_FRACTION,
    absorbed_par,
    canopy_duration,
    integrate,
    productivity_metrics,
)


def _series(values, freq="5D", start="2024-04-01"):
    index = pd.date_range(start, periods=len(values), freq=freq)
    return pd.Series(values, index=index, dtype=float)


def test_integrate_is_the_area_under_the_curve_in_days():
    # A constant 2.0 held over 20 days is 40 unit-days, whatever the sampling.
    assert integrate(_series([2.0] * 5)) == pytest.approx(40.0)


def test_integrate_uses_the_real_time_axis_not_the_step_count():
    # Same five values, twice the spacing -> twice the integral. A metric that
    # counted steps would report the same number for both.
    dense = integrate(_series([2.0] * 5, freq="5D"))
    sparse = integrate(_series([2.0] * 5, freq="10D"))
    assert sparse == pytest.approx(2 * dense)


def test_integrate_bridges_a_cloud_gap_rather_than_dropping_it():
    # The canopy did not cease to exist while the cloud passed; a straight line
    # across the gap is the honest reading, and dropping the gap would shorten the
    # season instead.
    gappy = _series([2.0, np.nan, np.nan, 2.0])
    assert integrate(gappy) == pytest.approx(30.0)


def test_a_series_nobody_saw_has_no_integral_rather_than_a_zero_one():
    # The distinction the whole module rests on: 0.0 is a field that grew nothing,
    # None is a field nobody observed, and averaging them together is how a region's
    # cell quietly acquires a wrong mean.
    assert integrate(_series([np.nan, np.nan, np.nan])) is None
    assert integrate(_series([1.0])) is None
    assert integrate(_series([0.0, 0.0, 0.0])) == 0.0


def test_absorbed_par_weights_fapar_by_the_energy_of_each_step():
    # Radiation is already a per-step sum, so APAR is a weighted sum, not a second
    # integration over days.
    fapar = _series([0.5, 0.5, 0.5])
    radiation = _series([100.0, 100.0, 100.0])
    assert absorbed_par(fapar, radiation) == pytest.approx(3 * 0.5 * 100.0 * PAR_FRACTION)


def test_absorbed_par_interpolates_fapar_because_the_sun_kept_shining():
    # Radiation is complete where FAPAR is not: the cloud hid the canopy, not the sky.
    fapar = _series([0.4, np.nan, 0.6])
    radiation = _series([100.0, 100.0, 100.0])
    # The interpolated middle step is 0.5, so the total is (0.4+0.5+0.6)*100*0.48.
    assert absorbed_par(fapar, radiation) == pytest.approx(1.5 * 100.0 * PAR_FRACTION)


def test_absorbed_par_does_not_extrapolate_beyond_what_was_observed():
    # Steps before the first and after the last FAPAR observation are dropped, not
    # filled — inventing a canopy outside the observed span would inflate the season.
    fapar = _series([np.nan, 0.5, 0.5, np.nan])
    radiation = _series([100.0, 100.0, 100.0, 100.0])
    assert absorbed_par(fapar, radiation) == pytest.approx(1.0 * 100.0 * PAR_FRACTION)


def test_absorbed_par_needs_two_observations():
    assert absorbed_par(_series([np.nan, 0.5, np.nan]), _series([100.0] * 3)) is None


def test_canopy_duration_counts_days_above_the_threshold():
    # Three of five 5-day steps above 1.0.
    duration = canopy_duration(_series([0.2, 1.5, 2.0, 1.5, 0.3]), threshold=1.0)
    assert duration == pytest.approx(15.0)


def test_a_canopy_that_never_closed_has_zero_duration_not_an_unknown_one():
    # Here 0.0 is the right answer and None would be wrong: the field was observed
    # throughout and simply never got above the threshold.
    assert canopy_duration(_series([0.1, 0.2, 0.3]), threshold=1.0) == 0.0


def test_productivity_metrics_reports_coverage_beside_every_value():
    frame = pd.DataFrame(
        {
            "lai": [0.5, 2.0, 3.0, 1.0],
            "fapar": [0.2, 0.6, 0.8, 0.3],
            "ndvi": [0.3, 0.7, 0.8, 0.4],
            "open_meteo_shortwave_radiation_sum": [80.0, 90.0, 95.0, 85.0],
            "observed": [1.0, 1.0, 0.0, 1.0],
        },
        index=pd.date_range("2024-04-01", periods=4, freq="5D"),
    )
    metrics = productivity_metrics(frame)

    assert metrics.peak_lai == pytest.approx(3.0)
    assert metrics.apar_mj is not None and metrics.apar_mj > 0
    # Three of four steps carry a real acquisition — the number that says how much
    # evidence is behind everything above it.
    assert metrics.observed_fraction == pytest.approx(0.75)
    assert metrics.n_observations == 3


def test_missing_columns_yield_none_rather_than_an_error():
    # Which columns exist depends on the FeatureSpec the frame was built with; a run
    # that never asked for FAPAR should still get its LAI metrics.
    frame = pd.DataFrame(
        {"lai": [1.0, 2.0, 3.0], "observed": [1.0, 1.0, 1.0]},
        index=pd.date_range("2024-04-01", periods=3, freq="5D"),
    )
    metrics = productivity_metrics(frame)

    assert metrics.apar_mj is None
    assert metrics.fapar_days is None
    assert metrics.lai_integral is not None
    assert metrics.peak_lai == pytest.approx(3.0)
