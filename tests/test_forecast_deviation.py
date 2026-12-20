"""Deviation windows and within-field features (ADR-0013, ticket P4).

The deviation model forecasts a pixel's departure from its field mean as a share of
the field level. These tests pin what it may see: nothing from the origin on, a
standing in the field from earlier seasons only, and only interior pixels of the
season.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.deviation import (
    DEVIATION_FEATURES,
    MIN_FIELD_LAI,
    deviation_rows,
    pixel_matrix,
    zone_map_forecast,
)
from remote_sensing_crop_forecast.pixels import PixelField, SeasonParcel

#: 10 m at 48.2° N.
DLON, DLAT = 0.0001344, 0.00008998
LON0, LAT0 = 16.7, 48.2
GRID = pd.date_range("2021-08-02", "2024-11-30", freq="5D")


def _box(cols: int, rows: int) -> dict:
    ring = [
        [LON0, LAT0],
        [LON0 + cols * DLON, LAT0],
        [LON0 + cols * DLON, LAT0 + rows * DLAT],
        [LON0, LAT0 + rows * DLAT],
        [LON0, LAT0],
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def _field(factor: np.ndarray, years=(2022, 2023, 2024)) -> PixelField:
    """A 1 x n strip of pixels; pixel i reads `factor[i]` times a seasonal canopy."""
    n = len(factor)
    days = [d.date() for d in GRID]
    canopy = np.array(
        [3.0 * np.exp(-((((d - date(d.year, 6, 1)).days) / 45.0) ** 2)) for d in days]
    )
    lai = (factor[:, None] * canopy[None, :]).astype(np.float32)
    parcel = {
        year: SeasonParcel(year=year, snar_code="138", crop_name="W", geometry=_box(n, 1))
        for year in years
    }
    return PixelField(
        site_id="f1",
        lat=LAT0,
        lon=LON0,
        bounds=(LON0, LAT0, LON0 + n * DLON, LAT0 + DLAT),
        grid_rows=1,
        grid_cols=n,
        edge_buffer_m=0.0,
        dates=days,
        rows=np.zeros(n, dtype=np.int32),
        cols=np.arange(n, dtype=np.int32),
        pixel_lat=np.full(n, LAT0 + 0.5 * DLAT),
        pixel_lon=LON0 + (np.arange(n) + 0.5) * DLON,
        lai=lai,
        interior={year: np.ones(n, dtype=bool) for year in years},
        parcels=parcel,
    )


FACTORS = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
ORIGIN = date(2024, 5, 1)
END = date(2024, 7, 31)


def test_the_target_is_the_relative_departure_from_the_field_mean():
    rows = deviation_rows(_field(FACTORS), GRID, 2024, ORIGIN, END)
    assert rows.y.size > 0
    # Field mean is 1.0 x canopy, so pixel i departs by factor - 1 at every step.
    np.testing.assert_allclose(rows.y, FACTORS[rows.pixel] - 1.0, atol=1e-5)
    assert (rows.target_date > np.datetime64(ORIGIN)).all()
    assert (rows.target_date <= np.datetime64(END)).all()


def test_no_feature_reads_the_origin_or_later():
    field = _field(FACTORS)
    before = deviation_rows(field, GRID, 2024, ORIGIN, END).X
    later = np.array([d >= ORIGIN for d in field.dates])
    field.lai[:, later] = field.lai[::-1][:, later]  # scramble the future
    after = deviation_rows(field, GRID, 2024, ORIGIN, END).X
    np.testing.assert_array_equal(before, after)


def test_the_standing_comes_from_earlier_seasons_only():
    field = _field(FACTORS)
    standing = DEVIATION_FEATURES.index("standing")
    before = deviation_rows(field, GRID, 2024, ORIGIN, END).X[:, standing]
    in_2024 = np.array([d.year == 2024 for d in field.dates])
    field.lai[:, in_2024] = field.lai[::-1][:, in_2024]
    after = deviation_rows(field, GRID, 2024, ORIGIN, END).X[:, standing]
    np.testing.assert_allclose(before, after)
    rows = deviation_rows(field, GRID, 2024, ORIGIN, END)
    np.testing.assert_allclose(before, FACTORS[rows.pixel] - 1.0, atol=0.02)


def test_pixels_outside_the_seasons_parcel_are_not_rows():
    field = _field(FACTORS)
    field.interior[2024] = np.array([True, True, False, True, True])
    rows = deviation_rows(field, GRID, 2024, ORIGIN, END)
    assert 2 not in set(rows.pixel.tolist())


def test_steps_where_the_field_is_bare_are_not_targets():
    rows = deviation_rows(_field(FACTORS), GRID, 2024, date(2024, 3, 1), date(2024, 11, 30))
    matrix, _ = pixel_matrix(_field(FACTORS), GRID)
    steps = np.searchsorted(GRID.values, rows.target_date)
    field_mean = np.nanmean(matrix[:, steps], axis=0)
    assert (field_mean >= MIN_FIELD_LAI - 1e-6).all()


def test_the_edge_distance_grows_towards_the_middle():
    field = _field(np.ones(7))
    edge = DEVIATION_FEATURES.index("edge_m")
    rows = deviation_rows(field, GRID, 2024, ORIGIN, END)
    by_pixel = {int(p): float(v) for p, v in zip(rows.pixel, rows.X[:, edge], strict=True)}
    # A 1-pixel-high strip: every centre is ~5 m from the long edge.
    assert all(v == pytest.approx(5.0, abs=0.5) for v in by_pixel.values())


def test_without_targets_every_horizon_step_of_every_interior_pixel_is_a_row():
    field = _field(FACTORS)
    rows = deviation_rows(field, GRID, 2024, ORIGIN, END, with_target=False)
    steps = ((pd.Timestamp(ORIGIN) < GRID) & (pd.Timestamp(END) >= GRID)).sum()
    assert rows.X.shape[0] == len(FACTORS) * steps
    assert np.isnan(rows.y).all()


def test_the_zone_map_forecast_carries_the_prior_standing():
    field = _field(FACTORS)
    rows = deviation_rows(field, GRID, 2024, ORIGIN, END)
    np.testing.assert_allclose(zone_map_forecast(rows), FACTORS[rows.pixel] - 1.0, atol=0.02)


def test_dates_are_on_the_grid():
    rows = deviation_rows(_field(FACTORS), GRID, 2024, ORIGIN, END)
    assert set(pd.DatetimeIndex(rows.target_date)) <= set(GRID)
    assert (pd.DatetimeIndex(rows.target_date) - pd.Timestamp(ORIGIN)).min() <= timedelta(5)


def test_a_scene_after_the_origin_does_not_judge_the_last_one_before_it():
    field = _field(FACTORS)
    last = max(i for i, d in enumerate(field.dates) if d < ORIGIN)
    field.lai[0, last] += 3.0  # a spike only the next scene can call one
    features = deviation_rows(field, GRID, 2024, ORIGIN, END).X
    field.lai[:, last + 1 :] = np.nan
    alone = deviation_rows(field, GRID, 2024, ORIGIN, END, with_target=False).X
    recent = DEVIATION_FEATURES.index("dev_recent")
    assert features[0, recent] == pytest.approx(alone[0, recent])
    assert features[0, recent] > -0.1  # struck, the pixel would run at its usual -0.2


def test_the_context_ends_with_the_step_before_the_windows_origin():
    """`windows_at_origins` starts a forecast at the first grid step on or after the
    origin; the deviation features must read the same last step as the pixel's window."""
    field = _field(FACTORS)
    origin = date(2024, 5, 1)
    step = GRID[GRID.searchsorted(pd.Timestamp(origin)) - 1]
    assert step + pd.Timedelta(days=5) > pd.Timestamp(origin)  # the origin is off the grid
    level = DEVIATION_FEATURES.index("field_level")
    rows = deviation_rows(field, GRID, 2024, origin, END)
    matrix, _ = pixel_matrix(field, GRID)
    expected = matrix[:, GRID.get_loc(step)].mean()
    np.testing.assert_allclose(rows.X[:, level], expected, rtol=1e-5)
