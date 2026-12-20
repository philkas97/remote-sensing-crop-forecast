"""The pixel store (ADR-0013): a site's parcel read whole at 10 m, every season.

What matters: a pixel is the same place in every season; only measured interior pixels
are kept; a pixel counts for a season only if its centre lies inside that season's
parcel, shrunk by the edge buffer, so its crop is the crop of its own parcel that year.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from remote_sensing_crop_forecast.field import FieldGrid, GridCell
from remote_sensing_crop_forecast.pixels import PixelField, SeasonParcel, pixel_field_from_grid

#: 10 m at 48.2° N: about 0.0001344° of longitude and 0.00008998° of latitude.
DLON = 0.0001344
DLAT = 0.00008998
LON0, LAT0 = 16.7, 48.2


def _grid(rows: int = 3, cols: int = 4, extrapolated: set[tuple[int, int]] = frozenset()):
    """A rows x cols grid of 10 m cells with LAI = row + col/10 on two dates."""
    max_lat = LAT0 + rows * DLAT
    cells = []
    for row in range(rows):
        for col in range(cols):
            bounds = (
                LON0 + col * DLON,
                max_lat - (row + 1) * DLAT,
                LON0 + (col + 1) * DLON,
                max_lat - row * DLAT,
            )
            value = row + col / 10
            cells.append(
                GridCell(
                    row=row,
                    col=col,
                    bounds=bounds,
                    coverage=1.0,
                    pixel_count=1,
                    extrapolated=(row, col) in extrapolated,
                    metrics={"lai": [value, None]},
                )
            )
    return FieldGrid(
        rows=rows,
        cols=cols,
        bounds=(LON0, LAT0, LON0 + cols * DLON, max_lat),
        dates=[date(2024, 5, 1), date(2024, 5, 6)],
        cells=cells,
        metrics=["lai"],
        scene_count=2,
        usable_scene_count=2,
        edge_buffer_m=10.0,
    )


def _box(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> dict:
    ring = [
        [lon_min, lat_min],
        [lon_max, lat_min],
        [lon_max, lat_max],
        [lon_min, lat_max],
        [lon_min, lat_min],
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def _parcel(year: int, geometry: dict, snar: str = "138") -> SeasonParcel:
    return SeasonParcel(year=year, snar_code=snar, crop_name="X", geometry=geometry)


WHOLE = _box(LON0 - 1e-6, LAT0 - 1e-6, LON0 + 4 * DLON + 1e-6, LAT0 + 3 * DLAT + 1e-6)
LEFT_HALF = _box(LON0 - 1e-6, LAT0 - 1e-6, LON0 + 2 * DLON, LAT0 + 3 * DLAT + 1e-6)


def test_extrapolated_cells_are_not_pixels():
    field = pixel_field_from_grid(
        "s1", LAT0, LON0, _grid(extrapolated={(0, 0)}), {2024: _parcel(2024, WHOLE)}, 0.0
    )
    assert len(field.rows) == 11
    assert (0, 0) not in set(zip(field.rows.tolist(), field.cols.tolist(), strict=True))


def test_values_follow_their_pixel_and_missing_readings_are_nan():
    field = pixel_field_from_grid("s1", LAT0, LON0, _grid(), {2024: _parcel(2024, WHOLE)}, 0.0)
    index = list(zip(field.rows.tolist(), field.cols.tolist(), strict=True)).index((2, 3))
    assert field.lai[index, 0] == pytest.approx(2.3)
    assert np.isnan(field.lai[index, 1])


def test_a_pixel_counts_only_in_seasons_its_centre_lies_in_that_seasons_parcel():
    parcels = {2023: _parcel(2023, LEFT_HALF, "311"), 2024: _parcel(2024, WHOLE, "138")}
    field = pixel_field_from_grid("s1", LAT0, LON0, _grid(), parcels, 0.0)
    cols_2023 = set(field.cols[field.interior[2023]].tolist())
    assert cols_2023 == {0, 1}
    assert field.interior[2024].all()
    assert field.parcels[2023].snar_code == "311"


def test_the_edge_buffer_removes_pixels_along_that_seasons_boundary():
    """The same erosion as the field explorer (`field._erode`): the buffer is converted
    to degrees with the longitude factor, so at 48° N a 10 m buffer takes 10 m east and
    west but 15 m north and south. On a 6 x 6 field of 10 m pixels that keeps columns
    1-4 (centres 15-45 m from the edge) and rows 2-3 (centres 25-35 m)."""
    six = _box(LON0, LAT0, LON0 + 6 * DLON, LAT0 + 6 * DLAT)
    field = pixel_field_from_grid("s1", LAT0, LON0, _grid(6, 6), {2024: _parcel(2024, six)}, 10.0)
    inside = field.interior[2024]
    kept = set(zip(field.rows[inside].tolist(), field.cols[inside].tolist(), strict=True))
    assert kept == {(r, c) for r in (2, 3) for c in range(1, 5)}


def test_a_season_without_a_parcel_has_no_interior_pixels():
    field = pixel_field_from_grid(
        "s1", LAT0, LON0, _grid(), {2024: _parcel(2024, WHOLE), 2022: None}, 0.0
    )
    assert not field.interior[2022].any()
    assert field.parcels[2022] is None


def test_the_store_round_trips(tmp_path):
    parcels = {2023: _parcel(2023, LEFT_HALF, "311"), 2024: _parcel(2024, WHOLE), 2022: None}
    field = pixel_field_from_grid("s1", LAT0, LON0, _grid(), parcels, 10.0)
    path = field.save(tmp_path)
    loaded = PixelField.load(path)

    assert loaded.site_id == "s1"
    assert loaded.dates == field.dates
    np.testing.assert_array_equal(loaded.rows, field.rows)
    np.testing.assert_array_equal(loaded.lai, field.lai)
    np.testing.assert_allclose(loaded.pixel_lat, field.pixel_lat)
    assert set(loaded.interior) == {2022, 2023, 2024}
    for year in loaded.interior:
        np.testing.assert_array_equal(loaded.interior[year], field.interior[year])
    assert loaded.parcels == field.parcels
    assert loaded.edge_buffer_m == 10.0
