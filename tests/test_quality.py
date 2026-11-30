"""Spike rejection.

The cases below are real Austrian series, not invented ones. The filter has to make
a distinction that magnitude alone cannot: an atmospheric spike and a harvest are
both large sudden drops, and only one of them should be removed.
"""

from __future__ import annotations

import numpy as np

from remote_sensing_crop_forecast.forecast.quality import (
    DEFAULT_MIN_DEVIATION,
    despike,
    despike_frame,
    spike_mask,
)

LAI_THRESHOLD = DEFAULT_MIN_DEVIATION["lai"]

#: Marchfeld 2024, LAI. The 0.805 on 07-05 is thin haze that SCL classified as
#: VEGETATION; blue reflectance on that date is several times its neighbours'.
HAZE_SPIKE = np.array([1.577, 1.876, 2.449, 2.017, 0.805, 2.847, 2.388, 2.541, 3.166, 3.159, 2.060])

#: Machland 2024, silage maize harvested in early September. A real, permanent step.
HARVEST_STEP = np.array([5.5, 5.3, 5.4, 5.2, 0.29, 0.25, 0.24, 0.22, 0.20, 0.26])


def test_rejects_a_real_haze_spike():
    mask = spike_mask(HAZE_SPIKE, min_absolute_deviation=LAI_THRESHOLD)
    assert mask[4], "the 07-05 haze pixel was not detected"
    assert mask.sum() == 1, f"expected one rejection, got {HAZE_SPIKE[mask]}"


def test_keeps_a_harvest_step():
    """The single most important negative case.

    Harvest is the largest and most informative event in a cropland series. A filter
    that removes it would delete exactly what a growth model needs to learn.
    """
    assert not spike_mask(HARVEST_STEP, min_absolute_deviation=LAI_THRESHOLD).any()


def test_keeps_a_smooth_growth_curve():
    curve = np.array([0.2, 0.3, 0.6, 1.2, 1.9, 2.4, 3.2, 3.8, 4.1, 4.0])
    assert not spike_mask(curve, min_absolute_deviation=LAI_THRESHOLD).any()


def test_keeps_a_flat_noisy_winter_series():
    """Where the series barely moves, ordinary scatter must not look like a spike."""
    winter = np.array([0.20, 0.22, 0.19, 0.24, 0.18, 0.23, 0.21, 0.20, 0.22, 0.19])
    assert not spike_mask(winter, min_absolute_deviation=LAI_THRESHOLD).any()


def test_tolerates_retrieval_scatter_below_the_threshold():
    """A 0.5 excursion is within the SNAP LAI retrieval's own noise, so it stays."""
    series = np.array([1.9, 1.876, 2.449, 2.017, 1.95, 2.0, 2.1, 2.05])
    assert not spike_mask(series, min_absolute_deviation=LAI_THRESHOLD).any()


def test_detects_a_spike_across_cloud_gaps():
    """Neighbours are the adjacent *observations*, not the adjacent grid slots."""
    gappy = np.array([2.0, np.nan, 2.2, 0.3, 2.4, np.nan, 2.6, 2.8, 3.0, np.nan])
    mask = spike_mask(gappy, min_absolute_deviation=LAI_THRESHOLD)
    assert mask[3]
    assert mask.sum() == 1


def test_detects_multiple_independent_spikes():
    series = np.array([2.0, 0.2, 2.1, 2.2, 0.3, 2.3, 2.4, 2.5, 2.6, 2.7])
    mask = spike_mask(series, min_absolute_deviation=LAI_THRESHOLD)
    assert mask[1] and mask[4]


def test_never_flags_nan():
    series = np.array([2.0, np.nan, 0.2, np.nan, 2.1, 2.2])
    assert not spike_mask(series, min_absolute_deviation=LAI_THRESHOLD)[np.isnan(series)].any()


def test_endpoints_are_never_flagged():
    """The first and last observation have no neighbour pair to be judged against,
    so they are kept rather than guessed at."""
    series = np.array([9.0, 2.0, 2.1, 2.2, 2.3, 9.0])
    mask = spike_mask(series, min_absolute_deviation=LAI_THRESHOLD)
    assert not mask[0] and not mask[-1]


def test_short_series_is_returned_untouched():
    for length in (0, 1, 2):
        series = np.arange(length, dtype=float)
        assert not spike_mask(series, min_absolute_deviation=LAI_THRESHOLD).any()


def test_despike_replaces_with_nan_rather_than_interpolating():
    """We know the value is wrong; we do not know what it should have been."""
    cleaned = despike(HAZE_SPIKE, min_absolute_deviation=LAI_THRESHOLD)
    assert np.isnan(cleaned[4])
    assert np.array_equal(cleaned[:4], HAZE_SPIKE[:4])
    assert np.array_equal(cleaned[5:], HAZE_SPIKE[5:])


def test_despike_does_not_mutate_its_input():
    original = HAZE_SPIKE.copy()
    despike(HAZE_SPIKE, min_absolute_deviation=LAI_THRESHOLD)
    assert np.array_equal(HAZE_SPIKE, original)


def test_despike_frame_reports_how_much_it_removed():
    import pandas as pd

    frame = pd.DataFrame({"lai": HAZE_SPIKE, "ndvi": np.full(len(HAZE_SPIKE), 0.5)})
    cleaned, removed = despike_frame(
        frame, columns=["lai"], min_absolute_deviation=DEFAULT_MIN_DEVIATION
    )
    assert removed == 1
    assert cleaned["lai"].isna().sum() == 1
    assert cleaned["ndvi"].notna().all(), "untouched columns must stay untouched"


def test_step_ratio_controls_the_spike_versus_step_decision():
    """Raising the ratio makes the filter more conservative, never less."""
    strict = spike_mask(HAZE_SPIKE, min_absolute_deviation=LAI_THRESHOLD, step_ratio=10.0)
    default = spike_mask(HAZE_SPIKE, min_absolute_deviation=LAI_THRESHOLD)
    assert strict.sum() <= default.sum()
