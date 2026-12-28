"""v2 on every pixel of a field (ADR-0017, ticket P8b).

The reference is the backtest that measured it: `pixel_backtest._v2_on_pixels`, with the
shipped season model. The map is built separately, so these tests compare two
implementations, not one with itself.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.correction import window_covariates
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, windows_at_origins
from remote_sensing_crop_forecast.forecast.deviation import deviation_rows
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.pixel_map import MapError, forecast_map, map_grid
from remote_sensing_crop_forecast.forecast.pixel_series import field_mean_frame, pixel_frames
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)
from remote_sensing_crop_forecast.pixels import PixelField, SeasonParcel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

#: 10 m at 48.2° N.
DLON, DLAT = 0.0001344, 0.00008998
LON0, LAT0 = 16.7, 48.2
ORIGIN = date(2025, 5, 15)
SEASON_END = date(2025, 7, 31)
#: Wheat in every other season, maize between: a rotation the field memory must follow.
CROPS = {year: "138" if year % 2 else "171" for year in range(2019, 2026)}


class LastValue:
    """In TiRex-2's place: a fan around the mean of the last ten values it is shown.

    Unlike a constant it depends on each window's own curve, so a pixel handed the
    wrong curve gets the wrong forecast.
    """

    def __init__(self) -> None:
        self.batches: list[int] = []

    def predict_batch(self, windows: list[Any]) -> list[np.ndarray]:
        self.batches.append(len(windows))
        spread = np.linspace(-0.4, 0.4, 9)[:, None]
        return [
            np.nanmean(w.target_context[0][-10:]) + np.tile(spread, (1, w.horizon))[None]
            for w in windows
        ]


def _field(n: int = 8, joined_this_season: tuple[int, ...] = ()) -> PixelField:
    """A strip of `n` interior pixels seen every ten days, some hidden by cloud.

    Pixel 0 carries least canopy, the last one most. Pixels in `joined_this_season`
    lay in a neighbour's field until the 2025 season.
    """
    rng = np.random.default_rng(3)
    days = [d.date() for d in pd.date_range("2018-08-03", ORIGIN, freq="10D")]
    doy = np.array([d.timetuple().tm_yday for d in days], dtype=float)
    canopy = 0.4 + 4.5 * np.exp(-(((doy - 145) / 40.0) ** 2))
    lai = np.linspace(0.7, 1.3, n)[:, None] * canopy[None, :]
    lai += rng.normal(0, 0.05, lai.shape)
    lai[rng.random(lai.shape) < 0.3] = np.nan
    interior = {year: np.ones(n, dtype=bool) for year in CROPS}
    for year in range(2019, 2025):
        interior[year][list(joined_this_season)] = False
    return PixelField(
        site_id="strip",
        lat=LAT0,
        lon=LON0,
        bounds=(LON0, LAT0, LON0 + n * DLON, LAT0 + DLAT),
        grid_rows=1,
        grid_cols=n,
        edge_buffer_m=10.0,
        dates=days,
        rows=np.zeros(n, dtype=int),
        cols=np.arange(n),
        pixel_lat=np.full(n, LAT0 + DLAT / 2),
        pixel_lon=LON0 + (np.arange(n) + 0.5) * DLON,
        lai=lai.astype(np.float32),
        interior=interior,
        parcels={y: SeasonParcel(y, code, None, {}) for y, code in CROPS.items()},
    )


def _site(model: CropSeasonModel) -> pd.DataFrame:
    """Weather and soil on the map's grid: every column the model's trees read."""
    assert model.correction is not None
    grid = map_grid(date(2018, 8, 1), ORIGIN, SEASON_END)
    rng = np.random.default_rng(5)
    names = window_covariates(model.correction.groups)
    return pd.DataFrame({name: rng.uniform(0, 30, len(grid)) for name in names}, index=grid)


@pytest.fixture(scope="module")
def shipped() -> CropSeasonModel:
    model = CropSeasonModel.load_default()
    assert model is not None and model.correction is not None
    return model


def _spec(model: CropSeasonModel) -> FeatureSpec:
    """The settings of `pixel_backtest.py`."""
    return FeatureSpec(
        targets=("lai",),
        past_covariates=window_covariates(model.correction.groups if model.correction else ()),
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )


def _backtest_medians(
    field: PixelField, site: pd.DataFrame, model: CropSeasonModel, dates: list[date]
) -> np.ndarray:
    """What `pixel_backtest.py` scores as `v2_pixel`, for every interior pixel."""
    from pixel_backtest import Case, Site, _v2_on_pixels

    unused: Any = None
    case = Case(Site(field, site, unused), 2025, "map", ORIGIN, SEASON_END, "winter_wheat", unused)
    chosen = np.flatnonzero(field.interior[2025])
    out = _v2_on_pixels(
        CropSeasonForecaster(model, LastValue()),
        case,
        chosen,
        _spec(model),
        pd.DatetimeIndex(dates),
    )
    assert out is not None
    return out


def test_the_map_and_the_backtest_forecast_every_pixel_alike(shipped: CropSeasonModel) -> None:
    field, site = _field(), _site(shipped)

    result = forecast_map(field, site, 2025, ORIGIN, shipped, LastValue())

    assert result.dates[0] > ORIGIN
    assert result.dates[-1] <= SEASON_END
    np.testing.assert_array_equal(result.pixels, np.arange(8))
    medians = result.fans[:, MEDIAN_INDEX]
    reference = _backtest_medians(field, site, shipped, result.dates)
    assert np.isfinite(reference).all()
    np.testing.assert_allclose(medians, reference, rtol=1e-9)
    # Not eight copies of one curve: the pixels differ, and each has its own band.
    assert np.ptp(medians[:, 0]) > 1.0
    assert (np.diff(result.fans, axis=1) >= 0).all()


def test_a_pixel_with_too_little_history_gets_no_forecast_and_nothing_in_its_place(
    shipped: CropSeasonModel,
) -> None:
    # Pixels 2 and 5 lay in a neighbour's field until this season: what was read there
    # belongs to other crops, so they have one spring of their own.
    field, site = _field(joined_this_season=(2, 5)), _site(shipped)

    result = forecast_map(field, site, 2025, ORIGIN, shipped, LastValue())

    np.testing.assert_array_equal(result.pixels, np.arange(8))
    without = np.isnan(result.fans).all(axis=(1, 2))
    np.testing.assert_array_equal(np.flatnonzero(without), [2, 5])
    assert np.isfinite(result.fans[~without]).all()
    # The backtest leaves out the same pixels, and forecasts the others alike.
    reference = _backtest_medians(field, site, shipped, result.dates)
    np.testing.assert_allclose(result.fans[:, MEDIAN_INDEX], reference, rtol=1e-9)


def test_a_field_whose_pixels_all_have_too_little_history_is_refused(
    shipped: CropSeasonModel,
) -> None:
    # The field mean has readings from other pixels of earlier seasons; no pixel of this
    # season's parcel has enough of its own.
    field = _field(joined_this_season=(0, 1, 2, 3, 4, 5))
    field.interior[2025][[6, 7]] = False

    with pytest.raises(MapError, match="enough clear scenes"):
        forecast_map(field, _site(shipped), 2025, ORIGIN, shipped, LastValue())


def test_the_pixels_go_through_in_batches_and_each_batch_is_reported(
    shipped: CropSeasonModel,
) -> None:
    field, site, tirex = _field(), _site(shipped), LastValue()
    seen: list[tuple[int, int]] = []

    batched = forecast_map(
        field,
        site,
        2025,
        ORIGIN,
        shipped,
        tirex,
        progress=lambda done, total: seen.append((done, total)),
        batch_pixels=3,
    )

    assert seen == [(0, 8), (3, 8), (6, 8), (8, 8)]
    assert max(tirex.batches) == 3
    # How the pixels are grouped changes nothing.
    at_once = forecast_map(field, site, 2025, ORIGIN, shipped, LastValue())
    np.testing.assert_allclose(batched.fans, at_once.fans)


# --- nothing after the forecast date may reach a forecast made on it (P8c) ----------


def _with_what_came_after(field: PixelField, level: float) -> PixelField:
    """The same record up to the forecast date, without a clear scene in its last three
    weeks, then read every five days at `level` from the forecast date on."""
    last = ORIGIN - timedelta(days=21)
    lai = field.lai.copy()
    lai[:, [d > last for d in field.dates]] = np.nan
    later = [ORIGIN + timedelta(days=5 * i) for i in range(1, 16)]
    after = np.full((len(field.rows), len(later)), level, dtype=np.float32)
    return dataclasses.replace(
        field, dates=[*field.dates, *later], lai=np.concatenate([lai, after], axis=1)
    )


def _windows(field: PixelField, site: pd.DataFrame, model: CropSeasonModel) -> list[ForecastWindow]:
    """The field mean's window, then every pixel's."""
    frames = [field_mean_frame(field, site), *(f for _, f in pixel_frames(field, site, 2025))]
    windows = []
    for frame in frames:
        windows += windows_at_origins(
            frame,
            _spec(model),
            origins=[("map", ORIGIN)],
            horizon_end=SEASON_END,
            latitude=LAT0,
            longitude=LON0,
            snar_code="138",
            require_scorable=False,
        )
    assert len(windows) == 1 + len(field.rows)
    return windows


def test_a_reading_after_the_forecast_date_changes_no_context_value(
    shipped: CropSeasonModel,
) -> None:
    site = _site(shipped)
    bare = _windows(_with_what_came_after(_field(), 0.2), site, shipped)
    dense = _windows(_with_what_came_after(_field(), 7.0), site, shipped)

    for one, other in zip(bare, dense, strict=True):
        np.testing.assert_array_equal(one.target_context, other.target_context)
        np.testing.assert_array_equal(one.observed_context, other.observed_context)
        # What came after is the truth to score against, so it does differ there.
        assert np.nanmax(one.target_horizon) < np.nanmin(other.target_horizon)
        # The gap up to the forecast date stays a gap, as in the series v2 was fitted on.
        assert np.isnan(one.target_context[0, -3:]).all()


def test_a_reading_after_the_forecast_date_changes_no_forecast(shipped: CropSeasonModel) -> None:
    site = _site(shipped)
    bare, dense = (
        forecast_map(
            _with_what_came_after(_field(), level), site, 2025, ORIGIN, shipped, LastValue()
        )
        for level in (0.2, 7.0)
    )

    np.testing.assert_array_equal(bare.field, dense.field)
    np.testing.assert_array_equal(bare.fans, dense.fans)


def test_a_reading_after_the_forecast_date_changes_no_deviation_feature() -> None:
    # The split's deviation model bins the readings itself and never saw filled values.
    grid = map_grid(date(2018, 8, 1), ORIGIN, SEASON_END)
    bare, dense = (
        deviation_rows(
            _with_what_came_after(_field(), level),
            grid,
            2025,
            ORIGIN,
            SEASON_END,
            with_target=False,
        )
        for level in (0.2, 7.0)
    )

    assert len(bare.X)
    np.testing.assert_array_equal(bare.X, dense.X)


@pytest.mark.parametrize("day", [date(2024, 8, 10), date(2024, 9, 30)])
def test_a_winter_field_on_stubble_is_refused_as_harvested(
    shipped: CropSeasonModel, day: date
) -> None:
    # The wheat of 2023 as a 2024 season, on a date after its end.
    field = _field()
    keep = [i for i, scene in enumerate(field.dates) if scene <= day]
    field = dataclasses.replace(
        field,
        dates=[field.dates[i] for i in keep],
        lai=field.lai[:, keep],
        parcels={**field.parcels, 2024: SeasonParcel(2024, "138", None, {})},
    )
    names = window_covariates(shipped.correction.groups)  # type: ignore[union-attr]
    grid = map_grid(date(2018, 8, 1), day, date(2024, 7, 31))
    site = pd.DataFrame(1.0, index=grid, columns=list(names))

    with pytest.raises(MapError, match=r"harvested around .*not recognisable yet"):
        forecast_map(field, site, 2024, day, shipped, LastValue())
