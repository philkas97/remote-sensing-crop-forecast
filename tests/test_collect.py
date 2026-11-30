"""Time-series assembly — the step that turns irregular observations into model input."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from remote_sensing_crop_forecast.collect import (
    build_growth_series,
    date_range_for_season,
    observations_to_frame,
    weather_to_frame,
)
from remote_sensing_crop_forecast.models import (
    Observation,
    PointBundle,
    PointQuery,
    SceneClass,
    WeatherSeries,
)

QUERY = PointQuery(lat=48.217875, lon=16.705794, start=date(2024, 4, 1), end=date(2024, 9, 30))


def _observation(day: int, ndvi: float, scene_class: SceneClass = SceneClass.VEGETATION):
    return Observation(
        datetime=datetime(2024, 5, 1) + timedelta(days=day),
        collection="sentinel-2-c1-l2a",
        item_id=f"item-{day}",
        reflectance={"B04": 0.04, "B08": 0.40},
        scene_class=scene_class,
        indices={"ndvi": ndvi, "ndre": ndvi * 0.7},
    )


def _bundle(observations, weather=None) -> PointBundle:
    return PointBundle(query=QUERY, observations=observations, weather=weather or [])


# --- observations_to_frame ------------------------------------------------------


def test_observations_frame_is_time_indexed_and_sorted():
    bundle = _bundle([_observation(10, 0.6), _observation(0, 0.2), _observation(5, 0.4)])
    frame = observations_to_frame(bundle)
    assert list(frame["ndvi"]) == [0.2, 0.4, 0.6]
    assert frame.index.is_monotonic_increasing


def test_observations_frame_exposes_bands_and_indices_as_columns():
    frame = observations_to_frame(_bundle([_observation(0, 0.5)]))
    assert {"B04", "B08", "ndvi", "ndre", "usable", "scene_class"} <= set(frame.columns)


def test_observations_frame_can_include_cloudy_rows():
    bundle = _bundle([_observation(0, 0.5), _observation(1, 0.0, SceneClass.CLOUD_HIGH_PROB)])
    assert len(observations_to_frame(bundle, usable_only=True)) == 1
    assert len(observations_to_frame(bundle, usable_only=False)) == 2


def test_observations_frame_is_empty_when_there_are_no_observations():
    assert observations_to_frame(_bundle([])).empty


# --- weather_to_frame ----------------------------------------------------------


def _weather(source: str, variable: str, values: list[float]) -> WeatherSeries:
    return WeatherSeries(
        source=source,
        resource="test",
        timestamps=[datetime(2024, 5, 1) + timedelta(days=i) for i in range(len(values))],
        variables={variable: values},
        units={variable: "degC"},
    )


def test_weather_frame_prefixes_columns_with_their_source():
    """Both providers expose a temperature; unprefixed columns would collide and one
    provider's values would silently overwrite the other's."""
    bundle = _bundle(
        [],
        weather=[
            _weather("geosphere", "TX", [20.0, 21.0]),
            _weather("open_meteo", "TX", [19.5, 20.5]),
        ],
    )
    frame = weather_to_frame(bundle)
    assert "geosphere_TX" in frame.columns
    assert "open_meteo_TX" in frame.columns


def test_weather_frame_can_select_one_source():
    bundle = _bundle(
        [], weather=[_weather("geosphere", "TX", [20.0]), _weather("open_meteo", "TX", [19.5])]
    )
    frame = weather_to_frame(bundle, source="geosphere")
    assert list(frame.columns) == ["geosphere_TX"]


def test_weather_frame_is_empty_without_weather():
    assert weather_to_frame(_bundle([])).empty


def test_weather_frame_combines_tz_aware_and_tz_naive_sources():
    """GeoSphere stamps a UTC offset, Open-Meteo does not. pandas refuses to compare
    the two rather than misaligning them, so the frame builder must normalise."""

    aware = WeatherSeries(
        source="geosphere",
        resource="spartacus",
        timestamps=[datetime(2024, 5, 1, tzinfo=UTC)],
        variables={"TX": [20.0]},
    )
    naive = WeatherSeries(
        source="open_meteo",
        resource="archive",
        timestamps=[datetime(2024, 5, 1)],
        variables={"temperature_2m_max": [19.5]},
    )
    frame = weather_to_frame(_bundle([], weather=[aware, naive]))
    # One row: both series describe the same instant, so they must align, not stack.
    assert len(frame) == 1
    assert frame["geosphere_TX"].iloc[0] == 20.0
    assert frame["open_meteo_temperature_2m_max"].iloc[0] == 19.5


def test_growth_series_joins_tz_aware_weather_onto_naive_observations():

    observations = [_observation(d, 0.2 + d * 0.02) for d in range(0, 21, 5)]
    weather = WeatherSeries(
        source="geosphere",
        resource="spartacus",
        timestamps=[datetime(2024, 5, 1, tzinfo=UTC) + timedelta(days=i) for i in range(20)],
        variables={"RR": [2.0] * 20},
    )
    series = build_growth_series(_bundle(observations, [weather]), freq="5D")
    assert "geosphere_RR" in series.columns
    assert series["geosphere_RR"].notna().any()


# --- build_growth_series -------------------------------------------------------


def test_growth_series_resamples_onto_a_regular_grid():
    """TiRex-2 expects even spacing; Sentinel-2 does not provide it."""
    bundle = _bundle([_observation(d, 0.2 + d * 0.01) for d in (0, 3, 11, 19, 27)])
    series = build_growth_series(bundle, index="ndvi", freq="5D")
    spacing = series.index.to_series().diff().dropna().unique()
    assert len(spacing) == 1
    assert spacing[0] == pd.Timedelta(days=5)


def test_growth_series_marks_which_steps_are_real_observations():
    """Without this mask the model learns that interpolated stretches are signal."""
    bundle = _bundle([_observation(0, 0.2), _observation(20, 0.8)])
    series = build_growth_series(bundle, index="ndvi", freq="5D")
    assert set(series["observed"].unique()) <= {0, 1}
    assert series["observed"].sum() < len(series)
    assert series["observed"].iloc[0] == 1


def test_growth_series_interpolates_gaps_but_keeps_the_mask_honest():
    bundle = _bundle([_observation(0, 0.2), _observation(20, 0.8)])
    series = build_growth_series(bundle, index="ndvi", freq="5D", interpolate=True)
    assert series["ndvi"].notna().all()
    interpolated = series[series["observed"] == 0]
    assert len(interpolated) > 0
    assert interpolated["ndvi"].notna().all()


def test_growth_series_without_interpolation_leaves_gaps_visible():
    bundle = _bundle([_observation(0, 0.2), _observation(20, 0.8)])
    series = build_growth_series(bundle, index="ndvi", freq="5D", interpolate=False)
    assert series["ndvi"].isna().any()


def test_growth_series_averages_several_observations_in_one_bin():
    """Two acquisitions three days apart fall in one 5-day bin; their mean is a
    better estimate than whichever one happened to be picked."""
    bundle = _bundle([_observation(0, 0.30), _observation(2, 0.40)])
    series = build_growth_series(bundle, index="ndvi", freq="5D")
    assert series["ndvi"].iloc[0] == pytest.approx(0.35)


def test_growth_series_excludes_cloudy_observations():
    bundle = _bundle(
        [
            _observation(0, 0.20),
            _observation(2, 0.99, SceneClass.CLOUD_HIGH_PROB),
            _observation(10, 0.50),
        ]
    )
    series = build_growth_series(bundle, index="ndvi", freq="5D")
    # 0.99 is a cloud-bright artefact and must not appear anywhere in the target.
    assert series["ndvi"].max() < 0.9


def test_growth_series_sums_fluxes_and_averages_states():
    """Averaging a daily precipitation sum over a 5-day bin understates rainfall
    fivefold; temperature must not be summed either."""
    observations = [_observation(d, 0.2 + d * 0.02) for d in range(0, 21, 5)]
    weather = WeatherSeries(
        source="geosphere",
        resource="spartacus",
        timestamps=[datetime(2024, 5, 1) + timedelta(days=i) for i in range(20)],
        variables={"RR": [2.0] * 20, "TX": [20.0] * 20},
        units={"RR": "mm", "TX": "degC"},
    )
    series = build_growth_series(_bundle(observations, [weather]), freq="5D")
    assert series["geosphere_RR"].iloc[0] == pytest.approx(10.0)  # 5 days x 2 mm
    assert series["geosphere_TX"].iloc[0] == pytest.approx(20.0)  # mean, not 100


def test_growth_series_joins_weather_when_the_grids_start_on_different_days():
    """The bug this guards: weather resampled on its own anchor lands between the
    observation bins, and every weather column comes back NaN. Here the first
    observation is on 3 May while the weather record starts on 1 May."""
    observations = [_observation(d, 0.2 + d * 0.02) for d in (2, 7, 12, 17)]
    weather = WeatherSeries(
        source="geosphere",
        resource="spartacus",
        timestamps=[datetime(2024, 5, 1) + timedelta(days=i) for i in range(20)],
        variables={"RR": [2.0] * 20, "TX": [20.0] * 20},
        units={"RR": "mm", "TX": "degC"},
    )
    series = build_growth_series(_bundle(observations, [weather]), freq="5D")
    assert series["geosphere_TX"].notna().any(), "weather failed to align with the grid"
    assert series["geosphere_TX"].iloc[0] == pytest.approx(20.0)
    assert series["geosphere_RR"].iloc[0] == pytest.approx(10.0)


def test_growth_series_supports_any_registered_index():
    bundle = _bundle([_observation(d, 0.2 + d * 0.02) for d in (0, 5, 10, 15)])
    series = build_growth_series(bundle, index="ndre", freq="5D")
    assert "ndre" in series.columns


def test_growth_series_is_empty_for_an_unknown_index():
    bundle = _bundle([_observation(0, 0.5)])
    assert build_growth_series(bundle, index="nonexistent").empty


def test_growth_series_is_empty_when_every_observation_is_cloudy():
    bundle = _bundle([_observation(d, 0.0, SceneClass.CLOUD_HIGH_PROB) for d in (0, 5)])
    assert build_growth_series(bundle).empty


def test_growth_series_is_empty_for_an_empty_bundle():
    assert build_growth_series(_bundle([])).empty


# --- season helpers ------------------------------------------------------------


def test_date_range_for_season_defaults_to_the_whole_year():
    assert date_range_for_season(2024) == (date(2024, 1, 1), date(2024, 12, 31))


def test_date_range_for_season_ends_on_the_last_day_of_the_month():
    assert date_range_for_season(2024, 3, 9) == (date(2024, 3, 1), date(2024, 9, 30))


def test_date_range_for_season_handles_february_in_a_leap_year():
    assert date_range_for_season(2024, 1, 2) == (date(2024, 1, 1), date(2024, 2, 29))
