"""LAI, FAPAR and FCOVER retrieval.

These wrap ESA's published S2ToolBox networks, so the tests check that we drive them
correctly — input order, angle conventions, unit ranges and the domain rules — rather
than re-deriving the science.
"""

from __future__ import annotations

import math

import pytest

from remote_sensing_crop_forecast.biophysical import (
    INPUT_ANGLES,
    INPUT_BANDS,
    VARIABLES,
    ViewingGeometry,
    compute_all,
    retrieve,
)
from remote_sensing_crop_forecast.snap_coefficients import COEFFICIENTS

# A closed canopy, Marchfeld, late July 2024 — the observation that retrieved LAI 3.17.
DENSE_CANOPY = {
    "B03": 0.060,
    "B04": 0.041,
    "B05": 0.098,
    "B06": 0.290,
    "B07": 0.360,
    "B8A": 0.400,
    "B11": 0.180,
    "B12": 0.085,
}

# Bare soil at the same point in May.
BARE_SOIL = {
    "B03": 0.140,
    "B04": 0.167,
    "B05": 0.200,
    "B06": 0.230,
    "B07": 0.245,
    "B8A": 0.263,
    "B11": 0.320,
    "B12": 0.270,
}

#: Typical Austrian summer acquisition geometry.
GEOMETRY = ViewingGeometry(sun_zenith=27.3, view_zenith=5.7, sun_azimuth=151.5, view_azimuth=103.6)


# --- coefficient integrity ------------------------------------------------------


def test_every_variable_has_a_complete_network():
    for name in VARIABLES:
        coefficients = COEFFICIENTS[name]
        assert len(coefficients["input_min"]) == 11
        assert len(coefficients["input_max"]) == 11
        assert len(coefficients["layer1_weights"]) == 5
        assert all(len(w) == 11 for w in coefficients["layer1_weights"])
        assert len(coefficients["layer1_bias"]) == 5
        assert len(coefficients["layer2_weights"]) == 5
        assert len(coefficients["domain_min"]) == len(coefficients["domain_max"]) == 8


def test_input_layout_is_eight_bands_then_three_angles():
    """Input order is fixed by how the networks were trained; a permutation would
    produce plausible-looking nonsense rather than an error."""
    assert len(INPUT_BANDS) == 8
    assert len(INPUT_ANGLES) == 3
    assert INPUT_BANDS == ("B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")


def test_variables_are_the_three_esa_products():
    assert set(VARIABLES) == {"lai", "fapar", "fcover"}


# --- geometry -------------------------------------------------------------------


def test_geometry_converts_stac_sun_elevation_to_zenith():
    """STAC reports elevation; the networks want zenith. Feeding elevation straight
    through would be a 90-degree error that still produces a number."""
    geometry = ViewingGeometry.from_stac_properties(
        {
            "view:sun_elevation": 62.7,
            "view:sun_azimuth": 151.5,
            "view:incidence_angle": 5.7,
            "view:azimuth": 103.6,
        }
    )
    assert geometry is not None
    assert geometry.sun_zenith == pytest.approx(27.3)


def test_geometry_is_none_when_an_angle_is_missing():
    assert ViewingGeometry.from_stac_properties({"view:sun_elevation": 62.7}) is None


def test_geometry_emits_cosines_in_network_order():
    view, sun, relative = GEOMETRY.as_network_inputs()
    assert view == pytest.approx(math.cos(math.radians(5.7)))
    assert sun == pytest.approx(math.cos(math.radians(27.3)))
    assert relative == pytest.approx(math.cos(math.radians(151.5 - 103.6)))


def test_relative_azimuth_is_symmetric():
    """Cosine of the difference, so swapping sun and view azimuth changes nothing."""
    swapped = ViewingGeometry(27.3, 5.7, sun_azimuth=103.6, view_azimuth=151.5)
    assert swapped.as_network_inputs()[2] == pytest.approx(GEOMETRY.as_network_inputs()[2])


# --- retrieval ------------------------------------------------------------------


def test_dense_canopy_retrieves_a_plausible_lai():
    lai = retrieve("lai", DENSE_CANOPY, GEOMETRY)
    assert lai is not None
    assert 2.0 < lai < 8.0, f"LAI {lai} is not a closed-canopy value"


def test_bare_soil_retrieves_a_near_zero_lai():
    lai = retrieve("lai", BARE_SOIL, GEOMETRY)
    assert lai is not None
    assert lai < 1.0


def test_lai_separates_canopy_from_soil():
    assert retrieve("lai", DENSE_CANOPY, GEOMETRY) > retrieve("lai", BARE_SOIL, GEOMETRY)


@pytest.mark.parametrize("variable", ["fapar", "fcover"])
def test_fractions_stay_within_zero_and_one(variable: str):
    """Both are fractions by definition; a value outside [0, 1] means we have driven
    the network wrongly."""
    for bands in (DENSE_CANOPY, BARE_SOIL):
        value = retrieve(variable, bands, GEOMETRY)
        if value is not None:
            assert 0.0 <= value <= 1.0


def test_dense_canopy_absorbs_more_par_than_bare_soil():
    assert retrieve("fapar", DENSE_CANOPY, GEOMETRY) > retrieve("fapar", BARE_SOIL, GEOMETRY)


def test_missing_band_yields_none_rather_than_a_guess():
    incomplete = {k: v for k, v in DENSE_CANOPY.items() if k != "B06"}
    assert retrieve("lai", incomplete, GEOMETRY) is None


def test_unknown_variable_is_an_error_not_a_silent_none():
    with pytest.raises(ValueError, match="unknown biophysical variable"):
        retrieve("chlorophyll", DENSE_CANOPY, GEOMETRY)


def test_out_of_domain_input_is_rejected_under_strict_mode():
    """Outside the training domain the network extrapolates, and an extrapolated LAI
    is indistinguishable from a real one — so we refuse instead."""
    absurd = {**DENSE_CANOPY, "B04": 0.95}
    assert retrieve("lai", absurd, GEOMETRY, strict_domain=True) is None


def test_domain_check_can_be_disabled_deliberately():
    absurd = {**DENSE_CANOPY, "B04": 0.95}
    relaxed = retrieve("lai", absurd, GEOMETRY, strict_domain=False)
    assert relaxed is None or isinstance(relaxed, float)


def test_output_respects_the_declared_ceiling():
    ceiling = COEFFICIENTS["lai"]["output_ceiling"]
    for bands in (DENSE_CANOPY, BARE_SOIL):
        value = retrieve("lai", bands, GEOMETRY)
        if value is not None:
            assert value <= ceiling


# --- compute_all ----------------------------------------------------------------


def test_compute_all_returns_every_variable_for_a_good_observation():
    assert set(compute_all(DENSE_CANOPY, GEOMETRY)) == set(VARIABLES)


def test_compute_all_without_geometry_is_empty():
    """Same contract as indices.compute_all, so callers can treat the two alike."""
    assert compute_all(DENSE_CANOPY, None) == {}


def test_compute_all_with_missing_bands_is_empty():
    assert compute_all({"B04": 0.05}, GEOMETRY) == {}


def test_compute_all_values_are_finite():
    for value in compute_all(DENSE_CANOPY, GEOMETRY).values():
        assert math.isfinite(value)


def test_retrieval_responds_to_viewing_geometry():
    """Geometry is a real network input, not decoration: the same reflectances seen
    at a very different sun angle should not retrieve an identical LAI."""
    steep = ViewingGeometry(sun_zenith=15.0, view_zenith=2.0, sun_azimuth=180.0, view_azimuth=90.0)
    shallow = ViewingGeometry(
        sun_zenith=65.0, view_zenith=2.0, sun_azimuth=180.0, view_azimuth=90.0
    )
    a = retrieve("lai", DENSE_CANOPY, steep, strict_domain=False)
    b = retrieve("lai", DENSE_CANOPY, shallow, strict_domain=False)
    assert a is not None and b is not None
    assert a != pytest.approx(b)
