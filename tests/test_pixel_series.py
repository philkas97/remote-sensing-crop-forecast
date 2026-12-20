"""Field-mean curves from the pixel store, in the point-series format (ticket P3).

The field forecast is the v2 model on the field-mean curve. That curve must come out
exactly like a point series (5-day grid, `observed` flag, the site's weather), with
only interior pixels of the season the date belongs to in the mean.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.pixel_series import (
    field_mean_frame,
    pixel_frames,
    season_of,
)
from remote_sensing_crop_forecast.pixels import PixelField, SeasonParcel


def _point_frame() -> pd.DataFrame:
    """A 5-day grid from 1 August 2023: its bins in May 2024 open on the 2nd, 7th, 12th."""
    index = pd.date_range("2023-08-01", "2024-07-31", freq="5D")
    return pd.DataFrame(
        {
            "B04": 0.1,
            "ndvi": 0.5,
            "lai": 9.9,
            "fapar": 0.3,
            "observed": 1,
            "geosphere_TM": np.arange(len(index), dtype=float),
            "soil_clay_0_30cm": 20.0,
        },
        index=index.rename("date"),
    )


def _field(lai: np.ndarray, dates: list[date], interior: dict[int, list[bool]]) -> PixelField:
    n = lai.shape[0]
    parcel = SeasonParcel(year=2024, snar_code="138", crop_name="W", geometry={})
    return PixelField(
        site_id="s1",
        lat=48.2,
        lon=16.7,
        bounds=(0, 0, 1, 1),
        grid_rows=1,
        grid_cols=n,
        edge_buffer_m=10.0,
        dates=dates,
        rows=np.zeros(n, dtype=np.int32),
        cols=np.arange(n, dtype=np.int32),
        pixel_lat=np.full(n, 48.2),
        pixel_lon=np.full(n, 16.7),
        lai=lai.astype(np.float32),
        interior={year: np.array(mask) for year, mask in interior.items()},
        parcels={year: parcel for year in interior},
    )


def _crops(**codes: str) -> dict[int, SeasonParcel | None]:
    return {
        int(year[1:]): SeasonParcel(int(year[1:]), code, None, {}) for year, code in codes.items()
    }


def test_after_a_cereal_harvest_a_date_belongs_to_the_next_season():
    parcels = _crops(y2023="138", y2024="138")
    assert season_of(date(2023, 7, 31), parcels) == 2023
    assert season_of(date(2023, 8, 1), parcels) == 2024
    assert season_of(date(2023, 11, 1), parcels) == 2024  # sown in autumn
    assert season_of(date(2024, 5, 1), parcels) == 2024
    # A year without a parcel, or without a calendar, ends with the cereals.
    assert season_of(date(2022, 8, 1), parcels) == 2023


@pytest.mark.parametrize(
    ("code", "last"),
    [
        ("171", date(2023, 7, 31)),  # no calendar of its own
        ("173", date(2023, 9, 30)),  # grain maize
        ("308", date(2023, 9, 30)),  # soybean
        ("651", date(2023, 10, 15)),  # sugar beet
        ("513", date(2023, 9, 15)),  # potato
        ("717", date(2023, 9, 30)),  # grassland
    ],
)
def test_a_summer_crop_keeps_its_dates_until_its_own_season_ends(code, last):
    parcels = _crops(y2023=code, y2024="138")
    assert season_of(last, parcels) == 2023
    assert season_of(last + timedelta(days=1), parcels) == 2024


def test_an_august_reading_of_maize_comes_from_this_years_parcel():
    # The field had pixels 0 and 1 in maize in 2023; only pixel 1 is still in it in 2024.
    field = _field(
        np.array([[4.0], [2.0]]), [date(2023, 8, 12)], {2023: [True, True], 2024: [False, True]}
    )
    field.parcels.update(_crops(y2023="173", y2024="138"))
    frame = field_mean_frame(field, _point_frame())
    assert frame.loc["2023-08-11", "lai"] == pytest.approx(3.0)
    own = dict(pixel_frames(field, _point_frame(), 2023))
    assert own[0].loc["2023-08-11", "lai"] == pytest.approx(4.0)


def test_curves_are_despiked_and_say_what_was_known_at_each_step():
    """The rule of the point series the season model was fitted on (`quality.as_of`)."""
    dates = [date(2024, 5, day) for day in (3, 8, 13, 18)]
    lai = np.array([[4.0, 0.5, 4.2, 4.4]] * 2)
    field = _field(lai, dates, {2024: [True, True]})
    frames = [field_mean_frame(field, _point_frame())]
    frames += [frame for _, frame in pixel_frames(field, _point_frame(), 2024)]
    for frame in frames:
        assert np.isnan(frame.loc["2024-05-07", "lai"])
        assert frame.loc["2024-05-07", "observed"] == 0
        assert frame.loc["2024-05-07", "lai_as_of"] == pytest.approx(0.5)
        assert frame.loc["2024-05-07", "observed_as_of"] == 1
        assert frame.loc["2024-05-12", "lai_as_of"] == pytest.approx(4.2)


def test_the_field_mean_uses_only_that_seasons_interior_pixels():
    dates = [date(2024, 5, 3)]
    lai = np.array([[1.0], [3.0], [100.0]])  # the third pixel is outside the 2024 parcel
    field = _field(lai, dates, {2024: [True, True, False]})
    frame = field_mean_frame(field, _point_frame())
    assert frame.loc["2024-05-02", "lai"] == pytest.approx(2.0)
    assert frame.loc["2024-05-02", "observed"] == 1


def test_a_date_with_too_few_observed_pixels_is_a_gap():
    dates = [date(2024, 5, 3)]
    lai = np.array([[1.0], [np.nan], [np.nan], [np.nan]])
    field = _field(lai, dates, {2024: [True, True, True, True]})
    frame = field_mean_frame(field, _point_frame(), min_observed_fraction=0.5)
    assert frame.loc["2024-05-02", "observed"] == 0


def test_an_unobserved_step_stays_empty_like_in_a_point_series():
    """Filled over the whole record, a gap before the forecast date would lean towards the
    next reading after it (P8c). The window builder fills gaps inside its own context."""
    dates = [date(2024, 5, 3), date(2024, 5, 13)]
    lai = np.array([[1.0, 3.0], [1.0, 3.0]])
    field = _field(lai, dates, {2024: [True, True]})
    frames = [field_mean_frame(field, _point_frame())]
    frames += [frame for _, frame in pixel_frames(field, _point_frame(), 2024)]
    assert len(frames) == 3
    for frame in frames:
        assert frame["lai"].dropna().to_dict() == pytest.approx(
            {pd.Timestamp("2024-05-02"): 1.0, pd.Timestamp("2024-05-12"): 3.0}
        )
        np.testing.assert_array_equal(frame["observed"] == 1, frame["lai"].notna())


def test_weather_and_soil_are_kept_and_point_spectra_dropped():
    field = _field(np.array([[1.0]]), [date(2024, 5, 3)], {2024: [True]})
    point = _point_frame()
    frame = field_mean_frame(field, point)
    pd.testing.assert_series_equal(frame["geosphere_TM"], point["geosphere_TM"])
    assert "soil_clay_0_30cm" in frame.columns
    for column in ("B04", "ndvi", "fapar"):
        assert column not in frame.columns


def test_pixel_frames_yield_each_interior_pixel_of_the_season():
    dates = [date(2024, 5, 3)]
    lai = np.array([[1.0], [3.0], [5.0]])
    field = _field(lai, dates, {2024: [True, False, True]})
    found = dict(pixel_frames(field, _point_frame(), 2024))
    assert sorted(found) == [0, 2]
    assert found[2].loc["2024-05-02", "lai"] == pytest.approx(5.0)
    assert "geosphere_TM" in found[2].columns
