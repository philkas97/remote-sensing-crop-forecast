"""Field grid extraction.

The tests that matter here are about the two grids not being confused — the 10 m
pixel grid we read and the display cell grid we aggregate onto — and about cells that
only clip the field boundary being excluded rather than reported with a neighbour's
values.
"""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.biophysical import ViewingGeometry
from remote_sensing_crop_forecast.field import (
    BIOPHYSICAL_BANDS,
    BIOPHYSICAL_METRICS,
    DEFAULT_EDGE_BUFFER_M,
    MIN_CELL_COVERAGE,
    FieldExtractor,
    FieldGrid,
    GridCell,
    _aggregate_to_cells,
    _bands_for_metrics,
    _erode,
    _fill_extrapolated,
    _metric_rasters,
    index_band_requirements,
)

GEOMETRY = ViewingGeometry(sun_zenith=27.3, view_zenith=5.7, sun_azimuth=151.5, view_azimuth=103.6)

#: A square field, roughly 1.1 km on a side at this latitude.
SQUARE_FIELD = {
    "type": "Polygon",
    "coordinates": [
        [[16.70, 48.21], [16.71, 48.21], [16.71, 48.22], [16.70, 48.22], [16.70, 48.21]]
    ],
}


# --- band selection -------------------------------------------------------------


def test_only_the_needed_bands_are_requested():
    """Reading fewer bands is the difference between one and six range requests per
    scene, so the mapping must be tight rather than convenient."""
    assert _bands_for_metrics(["ndvi"]) == {"B04", "B08"}
    assert _bands_for_metrics(["ndmi"]) == {"B08", "B11"}
    assert _bands_for_metrics(["ndvi", "ndmi"]) == {"B04", "B08", "B11"}


def test_biophysical_metrics_pull_the_full_eight_band_input():
    """The networks take a fixed input vector; there is no subset to economise on."""
    for metric in BIOPHYSICAL_METRICS:
        assert _bands_for_metrics([metric]) == set(BIOPHYSICAL_BANDS)


def test_biophysical_bands_do_not_contain_the_wide_nir_band():
    """B8A and B08 are different bands. The networks read the narrow one; every
    vegetation index reads the wide one. Confusing them is the bug below."""
    assert "B8A" in BIOPHYSICAL_BANDS
    assert "B08" not in BIOPHYSICAL_BANDS


def test_biophysical_and_index_requirements_are_unioned_not_replaced():
    """Regression, found in the running app.

    Requesting LAI used to *replace* the band set rather than extend it, so NDVI,
    CIre and NDMI silently lost B08 and came back empty for every cell. LAI is in the
    default metric list, so this broke the default view — and it failed quietly, as a
    metric with no data rather than an error.
    """
    bands = _bands_for_metrics(["lai", "cire", "ndvi", "ndmi", "fapar"])
    assert set(BIOPHYSICAL_BANDS) <= bands, "the network's input vector must survive"
    assert "B08" in bands, "the indices lost their NIR band"
    assert {"B04", "B05", "B11"} <= bands


@pytest.mark.parametrize("metric", sorted(index_band_requirements()))
def test_every_index_gets_the_bands_its_formula_reads(metric: str):
    """The requirement table is hand-written, so hold it against the formulas."""
    from remote_sensing_crop_forecast.indices import ARRAY_FORMULAS

    required = index_band_requirements()[metric]
    declared = set(ARRAY_FORMULAS[metric][0])
    assert declared == required, f"{metric} formula reads {declared}, table says {required}"
    assert required <= _bands_for_metrics([metric])


def test_unknown_metric_falls_back_to_the_ndvi_bands():
    assert _bands_for_metrics(["nonexistent"]) == {"B04", "B08"}


# --- cell aggregation -----------------------------------------------------------


def test_aggregation_averages_the_pixels_of_each_cell():
    raster = np.array([[1.0, 2.0], [3.0, 4.0]])
    # Left column is cell 0, right column cell 1.
    cell_index = np.array([[0, 1], [0, 1]], dtype=np.int32)
    result = _aggregate_to_cells(raster, cell_index, 2)
    assert result[0] == pytest.approx(2.0)
    assert result[1] == pytest.approx(3.0)


def test_aggregation_ignores_pixels_outside_the_field():
    """-1 marks a pixel outside the boundary; including it would blend in the
    neighbouring field."""
    raster = np.array([[1.0, 99.0], [3.0, 99.0]])
    cell_index = np.array([[0, -1], [0, -1]], dtype=np.int32)
    result = _aggregate_to_cells(raster, cell_index, 1)
    assert result[0] == pytest.approx(2.0)


def test_aggregation_ignores_cloudy_pixels():
    raster = np.array([[1.0, np.nan], [3.0, np.nan]])
    cell_index = np.array([[0, 0], [0, 0]], dtype=np.int32)
    assert _aggregate_to_cells(raster, cell_index, 1)[0] == pytest.approx(2.0)


def test_a_fully_cloudy_cell_is_nan_not_zero():
    raster = np.full((2, 2), np.nan)
    cell_index = np.zeros((2, 2), dtype=np.int32)
    assert np.isnan(_aggregate_to_cells(raster, cell_index, 1)[0])


def test_aggregation_of_a_missing_raster_is_all_nan():
    assert np.isnan(_aggregate_to_cells(None, np.zeros((2, 2), dtype=np.int32), 4)).all()


# --- per-pixel metrics ----------------------------------------------------------


def _reflectance(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    canopy = {
        "B02": 0.030,
        "B03": 0.060,
        "B04": 0.041,
        "B05": 0.098,
        "B06": 0.290,
        "B07": 0.360,
        "B08": 0.400,
        "B8A": 0.400,
        "B11": 0.180,
        "B12": 0.085,
    }
    return {band: np.full(shape, value) for band, value in canopy.items()}


def test_metric_rasters_computes_indices_and_biophysical_together():
    shape = (4, 4)
    result = _metric_rasters(
        _reflectance(shape), np.ones(shape, dtype=bool), GEOMETRY, ["ndvi", "lai", "ndmi"]
    )
    assert set(result) == {"ndvi", "lai", "ndmi"}
    assert np.isfinite(result["ndvi"]).all()
    assert np.isfinite(result["lai"]).all()


def test_unusable_pixels_become_nan():
    shape = (4, 4)
    mask = np.ones(shape, dtype=bool)
    mask[0, :] = False  # a cloudy row
    result = _metric_rasters(_reflectance(shape), mask, GEOMETRY, ["ndvi"])
    assert np.isnan(result["ndvi"][0, :]).all()
    assert np.isfinite(result["ndvi"][1:, :]).all()


def test_biophysical_metrics_are_skipped_without_geometry():
    """No sun and view angles means no defensible LAI, so it is omitted rather than
    guessed at — but the plain indices still come through."""
    shape = (2, 2)
    result = _metric_rasters(_reflectance(shape), np.ones(shape, dtype=bool), None, ["ndvi", "lai"])
    assert np.isfinite(result["ndvi"]).all()
    assert np.isnan(result["lai"]).all()


def test_vectorised_metrics_match_the_scalar_reference():
    """The guard against the two code paths drifting apart."""
    from remote_sensing_crop_forecast.biophysical import compute_all as biophysical_scalar
    from remote_sensing_crop_forecast.indices import compute_all as indices_scalar

    bands = {
        "B02": 0.030,
        "B03": 0.060,
        "B04": 0.041,
        "B05": 0.098,
        "B06": 0.290,
        "B07": 0.360,
        "B08": 0.400,
        "B8A": 0.400,
        "B11": 0.180,
        "B12": 0.085,
    }
    metrics = ["ndvi", "ndmi", "cire", "lai", "fapar"]
    arrays = _metric_rasters(
        {b: np.array([[v]]) for b, v in bands.items()},
        np.ones((1, 1), dtype=bool),
        GEOMETRY,
        metrics,
    )
    expected = {**indices_scalar(bands), **biophysical_scalar(bands, GEOMETRY)}
    for name in metrics:
        assert float(arrays[name][0, 0]) == pytest.approx(expected[name], rel=1e-9)


# --- pixel and cell geometry ----------------------------------------------------


def test_pixel_shape_follows_field_size_at_native_resolution():
    extractor = FieldExtractor()
    # ~0.01 degrees of latitude is about 1.1 km, so ~111 pixels at 10 m.
    height, width = extractor._pixel_shape((16.70, 48.21, 16.71, 48.22))
    assert 100 <= height <= 120
    # Longitude degrees are shorter at 48 N, so the field is narrower than it is tall.
    assert width < height


def test_pixel_shape_is_capped_for_an_absurd_extent():
    """A polygon drawn over half of Austria must not try to allocate gigabytes."""
    extractor = FieldExtractor()
    height, width = extractor._pixel_shape((9.5, 46.4, 17.0, 49.0))
    assert height <= 512 and width <= 512


def test_pixel_shape_never_degenerates_to_zero():
    extractor = FieldExtractor()
    height, width = extractor._pixel_shape((16.70, 48.21, 16.700001, 48.210001))
    assert height >= 1 and width >= 1


def test_cell_assignment_marks_inside_and_outside():
    from shapely.geometry import shape

    extractor = FieldExtractor()
    polygon = shape(SQUARE_FIELD)
    bounds = polygon.bounds
    cell_index, coverage, counts = extractor._cell_assignment(polygon, bounds, (20, 20), 4, 4)

    # A square field filling its own bounding box: every cell is fully covered.
    assert coverage.shape == (16,)
    assert (coverage > 0.9).all()
    assert (cell_index >= 0).all()
    assert counts.sum() == 400


def test_cells_barely_clipping_the_boundary_are_excluded():
    """A triangular field leaves corner cells almost empty. Reporting them would show
    a value dominated by whatever lies outside the field."""
    from shapely.geometry import shape

    triangle = {
        "type": "Polygon",
        "coordinates": [[[16.70, 48.21], [16.71, 48.21], [16.70, 48.22], [16.70, 48.21]]],
    }
    extractor = FieldExtractor()
    polygon = shape(triangle)
    _, coverage, _ = extractor._cell_assignment(polygon, polygon.bounds, (40, 40), 4, 4)

    assert (coverage < MIN_CELL_COVERAGE).any(), "expected some corner cells to be sparse"
    assert (coverage > 0.9).any(), "expected some interior cells to be full"


# --- FieldGrid ------------------------------------------------------------------


def _grid() -> FieldGrid:
    from datetime import date

    cells = [
        GridCell(
            row=0,
            col=0,
            bounds=(0, 0, 1, 1),
            coverage=1.0,
            pixel_count=9,
            metrics={"lai": [1.0, 2.0, None]},
        ),
        GridCell(
            row=0,
            col=1,
            bounds=(1, 0, 2, 1),
            coverage=1.0,
            pixel_count=9,
            metrics={"lai": [3.0, None, None]},
        ),
    ]
    return FieldGrid(
        rows=1,
        cols=2,
        bounds=(0, 0, 2, 1),
        dates=[date(2024, 6, 1), date(2024, 6, 6), date(2024, 6, 11)],
        cells=cells,
        metrics=["lai"],
        scene_count=5,
        usable_scene_count=3,
    )


def test_field_mean_averages_the_cells_present_on_each_date():
    assert _grid().field_mean("lai") == [2.0, 2.0, None]


def test_field_mean_of_an_unknown_metric_is_all_none():
    assert _grid().field_mean("nonexistent") == [None, None, None]


def test_cell_lookup_by_position():
    grid = _grid()
    assert grid.cell(0, 1) is not None
    assert grid.cell(5, 5) is None


def test_cell_geojson_is_a_closed_ring_with_its_position():
    feature = _grid().cells[0].as_geojson()
    ring = feature["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1], "a GeoJSON polygon ring must close"
    assert feature["properties"]["row"] == 0
    assert feature["properties"]["col"] == 0


# --- edge correction -------------------------------------------------------------


def test_erosion_shrinks_the_field_by_the_requested_strip():
    from shapely.geometry import shape

    polygon = shape(SQUARE_FIELD)
    core, applied = _erode(polygon, DEFAULT_EDGE_BUFFER_M, polygon.bounds)
    assert applied == DEFAULT_EDGE_BUFFER_M
    assert core.area < polygon.area
    assert core.within(polygon)


def test_zero_buffer_leaves_the_field_alone():
    from shapely.geometry import shape

    polygon = shape(SQUARE_FIELD)
    core, applied = _erode(polygon, 0.0, polygon.bounds)
    assert applied == 0.0
    assert core.equals(polygon)


def test_a_buffer_that_would_erase_a_narrow_field_is_not_applied():
    """A hedgerow strip or a narrow headland parcel is thinner than twice the buffer.

    Eroding it leaves nothing, and returning an empty grid would be worse than
    measuring the whole thing and saying the correction was skipped.
    """
    from shapely.geometry import shape

    sliver = shape(
        {
            "type": "Polygon",
            # About 8 m tall — narrower than a 10 m strip on each side.
            "coordinates": [
                [
                    [16.70, 48.21],
                    [16.71, 48.21],
                    [16.71, 48.21007],
                    [16.70, 48.21007],
                    [16.70, 48.21],
                ]
            ],
        }
    )
    core, applied = _erode(sliver, DEFAULT_EDGE_BUFFER_M, sliver.bounds)
    assert applied == 0.0
    assert core.equals(sliver)


def test_erosion_is_isotropic_enough_at_austrian_latitudes():
    """Longitude degrees are shorter than latitude degrees at 48 N, so a buffer applied
    in raw degrees would cut far more off the sides than off the top."""
    from shapely.geometry import shape

    polygon = shape(SQUARE_FIELD)
    core, _ = _erode(polygon, 20.0, polygon.bounds)

    import math

    min_lon, min_lat, _, max_lat = polygon.bounds
    core_min_lon, core_min_lat, _, _ = core.bounds
    metres_per_degree_lat = 111_132.0

    lat_inset_m = (core_min_lat - min_lat) * metres_per_degree_lat
    lon_inset_m = (
        (core_min_lon - min_lon)
        * metres_per_degree_lat
        * math.cos(math.radians(0.5 * (min_lat + max_lat)))
    )
    # Both insets should be in the same ballpark as the requested 20 m.
    assert 10 < lat_inset_m < 40
    assert 10 < lon_inset_m < 40


def _cell(row: int, col: int, values: list[float | None], extrapolated: bool) -> GridCell:
    return GridCell(
        row=row,
        col=col,
        bounds=(0, 0, 1, 1),
        coverage=1.0,
        pixel_count=1,
        extrapolated=extrapolated,
        metrics={"lai": list(values)},
    )


def test_edge_cells_adopt_the_nearest_measured_cell():
    measured_near = _cell(0, 0, [1.0, 2.0], extrapolated=False)
    measured_far = _cell(0, 9, [9.0, 9.0], extrapolated=False)
    rim = _cell(0, 1, [None, None], extrapolated=True)

    _fill_extrapolated([measured_near, measured_far, rim], ["lai"], 2)
    assert rim.metrics["lai"] == [1.0, 2.0]


def test_extrapolation_source_is_fixed_across_dates():
    """The same neighbour on every date, so scrubbing the timeline does not make the
    edge flicker between whichever cell happened to be clear."""
    left = _cell(0, 0, [1.0, None, 3.0], extrapolated=False)
    right = _cell(0, 8, [5.0, 5.0, 5.0], extrapolated=False)
    rim = _cell(0, 1, [None, None, None], extrapolated=True)

    _fill_extrapolated([left, right, rim], ["lai"], 3)
    # Including the gap: a cloudy source stays a gap rather than being papered over.
    assert rim.metrics["lai"] == [1.0, None, 3.0]


def test_extrapolation_does_not_touch_measured_cells():
    measured = _cell(0, 0, [1.0, 2.0], extrapolated=False)
    rim = _cell(0, 1, [None, None], extrapolated=True)
    _fill_extrapolated([measured, rim], ["lai"], 2)
    assert measured.metrics["lai"] == [1.0, 2.0]


def test_extrapolation_is_a_no_op_without_a_rim_or_without_a_core():
    only_measured = [_cell(0, 0, [1.0], extrapolated=False)]
    _fill_extrapolated(only_measured, ["lai"], 1)
    assert only_measured[0].metrics["lai"] == [1.0]

    only_rim = [_cell(0, 0, [None], extrapolated=True)]
    _fill_extrapolated(only_rim, ["lai"], 1)
    assert only_rim[0].metrics["lai"] == [None]
