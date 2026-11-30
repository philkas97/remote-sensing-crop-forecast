"""Vegetation index maths."""

from __future__ import annotations

import math

import pytest

from remote_sensing_crop_forecast.indices import (
    INDEX_FUNCTIONS,
    cire,
    compute_all,
    evi,
    kndvi,
    msavi2,
    ndvi,
    savi,
)

# Reflectances typical of a closed cereal canopy in June. The red-edge ramp
# B04 < B05 < B06 < B07 < B08 is what the chlorophyll indices read.
DENSE_CANOPY = {
    "B02": 0.030,
    "B03": 0.055,
    "B04": 0.035,
    "B05": 0.090,
    "B06": 0.250,
    "B07": 0.340,
    "B08": 0.380,
    "B11": 0.180,
    "B12": 0.090,
}

# Bare soil after cultivation: reflectance rises smoothly with wavelength and there
# is no red-edge ramp, which is exactly what distinguishes soil from canopy.
BARE_SOIL = {
    "B02": 0.110,
    "B03": 0.140,
    "B04": 0.180,
    "B05": 0.215,
    "B06": 0.230,
    "B07": 0.240,
    "B08": 0.250,
    "B11": 0.320,
    "B12": 0.280,
}


def test_ndvi_separates_canopy_from_bare_soil():
    canopy = ndvi(DENSE_CANOPY)
    soil = ndvi(BARE_SOIL)
    assert canopy is not None and soil is not None
    assert canopy > 0.8
    assert soil < 0.2
    assert canopy > soil


def test_ndvi_matches_manual_calculation():
    expected = (0.380 - 0.035) / (0.380 + 0.035)
    assert ndvi(DENSE_CANOPY) == pytest.approx(expected)


def test_indices_return_none_when_a_band_is_missing():
    # A cloudy or partially-read observation must not raise; it yields no index.
    assert ndvi({"B04": 0.1}) is None
    assert evi({"B08": 0.4, "B04": 0.05}) is None
    assert cire({"B08": 0.4}) is None


def test_indices_return_none_on_zero_denominator():
    assert ndvi({"B08": 0.0, "B04": 0.0}) is None


def test_red_edge_indices_keep_responding_where_ndvi_saturates():
    """The reason this project does not rely on NDVI alone.

    Two canopies differing only in chlorophyll produce nearly identical NDVI but
    clearly different CIre.
    """
    lower_chlorophyll = {**DENSE_CANOPY, "B05": 0.130}
    ndvi_gap = abs(ndvi(DENSE_CANOPY) - ndvi(lower_chlorophyll))
    cire_gap = abs(cire(DENSE_CANOPY) - cire(lower_chlorophyll))
    assert ndvi_gap == pytest.approx(0.0, abs=1e-9)
    assert cire_gap > 1.0


def test_savi_soil_factor_reduces_soil_influence():
    assert savi(BARE_SOIL) < ndvi(BARE_SOIL)


def test_msavi2_is_finite_for_realistic_inputs():
    for bands in (DENSE_CANOPY, BARE_SOIL):
        value = msavi2(bands)
        assert value is not None
        assert math.isfinite(value)


def test_kndvi_is_monotonic_in_ndvi():
    low = kndvi(BARE_SOIL)
    high = kndvi(DENSE_CANOPY)
    assert low is not None and high is not None
    assert high > low
    assert 0.0 <= high <= 1.0


def test_compute_all_skips_indices_with_missing_inputs():
    result = compute_all({"B04": 0.05, "B08": 0.40})
    assert "ndvi" in result
    assert "evi" not in result  # needs blue
    assert "ndmi" not in result  # needs SWIR
    assert "mtci" not in result  # needs the red-edge bands
    assert all(math.isfinite(v) for v in result.values())


def test_unbounded_indices_separate_canopy_from_soil_more_widely_than_ndvi():
    """The measured reason this project does not forecast NDVI alone: the unbounded
    ratios keep responding where the normalised differences compress."""
    from remote_sensing_crop_forecast.indices import gcvi, mtci

    ndvi_ratio = ndvi(DENSE_CANOPY) / ndvi(BARE_SOIL)
    gcvi_ratio = gcvi(DENSE_CANOPY) / gcvi(BARE_SOIL)
    assert gcvi_ratio > ndvi_ratio
    assert mtci(DENSE_CANOPY) > mtci(BARE_SOIL)


def test_compute_all_covers_every_registered_index_when_all_bands_present():
    result = compute_all(DENSE_CANOPY)
    assert set(result) == set(INDEX_FUNCTIONS)


def test_compute_all_on_empty_bands_is_empty():
    assert compute_all({}) == {}
