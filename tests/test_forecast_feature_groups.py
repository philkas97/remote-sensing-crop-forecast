"""Optional feature groups of the correction (v2, T3).

A group adds columns to the v1 feature list; a model file records the groups it was
fitted with, and a file without them is a v1 model that predicts exactly as before.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast import correction
from remote_sensing_crop_forecast.forecast.correction import (
    FEATURES,
    FeatureGroup,
    TreeEnsemble,
    feature_names,
    group_features,
    register_group,
)
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow


def _window(horizon: int = 4) -> ForecastWindow:
    timestamps = pd.date_range("2025-03-01", periods=10 + horizon, freq="5D")
    return ForecastWindow(
        target_context=np.ones((1, 10)),
        target_horizon=np.ones((1, horizon)),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=timestamps,
        observed_context=np.ones(10),
        observed_horizon=np.ones(horizon),
        latitude=48.2,
        longitude=16.7,
        snar_code="138",
        label="may15",
    )


@pytest.fixture
def toy_group():
    """A group with one scalar and one per-step column, removed again afterwards."""
    group = FeatureGroup(
        name="toy",
        columns=("toy_scalar", "toy_step"),
        compute=lambda window, crop: {
            "toy_scalar": 2.0 if crop == "winter_wheat" else 3.0,
            "toy_step": np.arange(window.horizon, dtype=float),
        },
    )
    register_group(group)
    yield group
    correction.FEATURE_GROUPS.pop("toy", None)


def test_without_groups_the_features_are_the_v1_list():
    assert feature_names(()) == FEATURES


def test_a_group_appends_its_columns_in_order(toy_group):
    assert feature_names(("toy",)) == (*FEATURES, "toy_scalar", "toy_step")


def test_an_unknown_group_is_refused():
    with pytest.raises(KeyError, match="no_such_group"):
        feature_names(("no_such_group",))


def test_a_group_name_is_registered_once(toy_group):
    with pytest.raises(ValueError, match="toy"):
        register_group(toy_group)


def test_group_features_broadcast_scalars_and_keep_steps(toy_group):
    block = group_features(_window(horizon=4), "winter_wheat", ("toy",))
    assert block.shape == (4, 2)
    assert np.allclose(block[:, 0], 2.0)
    assert np.allclose(block[:, 1], [0, 1, 2, 3])


def test_a_missing_column_is_nan(toy_group):
    group = FeatureGroup("sparse", ("only_this",), lambda window, crop: {})
    register_group(group)
    try:
        block = group_features(_window(), "winter_wheat", ("sparse",))
        assert np.isnan(block).all()
    finally:
        correction.FEATURE_GROUPS.pop("sparse", None)


def test_no_groups_give_an_empty_block():
    assert group_features(_window(horizon=3), "winter_wheat", ()).shape == (3, 0)


def test_a_v1_payload_loads_without_groups():
    payload = TreeEnsemble(0.2, []).to_dict()
    payload.pop("groups", None)
    restored = TreeEnsemble.from_dict(payload)
    assert restored.groups == ()
    assert restored.features == FEATURES


def test_groups_round_trip_through_json(toy_group):
    names = feature_names(("toy",))
    ensemble = TreeEnsemble(0.5, [], names, ("toy",))
    restored = TreeEnsemble.from_dict(json.loads(json.dumps(ensemble.to_dict())))
    assert restored.groups == ("toy",)
    assert restored.features == names
    rows = np.zeros((2, len(names)))
    assert np.allclose(restored.predict(rows), ensemble.predict(rows))


def test_a_payload_whose_features_do_not_match_its_groups_is_refused(toy_group):
    payload = TreeEnsemble(0.0, [], feature_names(("toy",)), ("toy",)).to_dict()
    payload["groups"] = []
    with pytest.raises(ValueError, match="feature"):
        TreeEnsemble.from_dict(payload)


def test_fit_records_the_groups(toy_group):
    pytest.importorskip("sklearn")
    names = feature_names(("toy",))
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(300, len(names)))
    target = rows[:, -1]
    fitted = TreeEnsemble.fit(rows, target, groups=("toy",))
    assert fitted.groups == ("toy",)
    assert fitted.features == names


def test_a_group_asks_the_window_for_its_covariates_once():
    from remote_sensing_crop_forecast.forecast.correction import SITE_COVARIATES, window_covariates

    group = FeatureGroup("needs", ("n",), lambda w, c: {}, covariates=("geosphere_TX", "gdd"))
    register_group(group)
    try:
        assert window_covariates(()) == SITE_COVARIATES
        assert window_covariates(("needs",)) == (*SITE_COVARIATES, "geosphere_TX")
    finally:
        correction.FEATURE_GROUPS.pop("needs", None)


# -- built-in groups ---------------------------------------------------------------------


def _weather_window(origin: str = "2025-05-16", warm: float = 0.0) -> ForecastWindow:
    """Seven years of 5-day temperatures; `warm` degrees added to the current season."""
    timestamps = pd.date_range("2018-09-01", origin, freq="5D")
    n = len(timestamps)
    doy = timestamps.dayofyear.to_numpy()
    tm = 10 - 10 * np.cos(2 * np.pi * (doy - 15) / 365)
    tm = np.where(timestamps >= pd.Timestamp("2024-10-01"), tm + warm, tm)
    names = ("geosphere_TN", "geosphere_TM", "geosphere_TX")
    timestamps = timestamps.append(pd.date_range(timestamps[-1], periods=5, freq="5D")[1:])
    return ForecastWindow(
        target_context=np.ones((1, n)),
        target_horizon=np.ones((1, 4)),
        past_context=np.vstack([tm - 5, tm, tm + 5]),
        future_full=None,
        target_names=("lai",),
        timestamps=timestamps,
        observed_context=np.ones(n),
        observed_horizon=np.ones(4),
        latitude=48.2,
        longitude=16.7,
        snar_code="138",
        label="may15",
        past_covariate_names=names,
    )


def test_phenology_is_a_built_in_group_that_reads_temperature():
    names = feature_names(("phenology",))
    assert names[len(FEATURES) :] == ("dev_origin", "dev_anom", "vern_frac")
    from remote_sensing_crop_forecast.forecast.correction import window_covariates

    assert {"geosphere_TN", "geosphere_TM", "geosphere_TX"} <= set(
        window_covariates(("phenology",))
    )


def test_phenology_runs_ahead_in_a_warm_season_and_vernalises_winter_crops_only():
    normal = group_features(_weather_window(), "winter_wheat", ("phenology",))[0]
    warm = group_features(_weather_window(warm=2.0), "winter_wheat", ("phenology",))[0]
    maize = group_features(_weather_window(warm=2.0), "grain_maize", ("phenology",))[0]
    dev_origin, dev_anom, vern = 0, 1, 2
    assert warm[dev_origin] > normal[dev_origin] > 0
    assert warm[dev_anom] > 5.0
    assert abs(normal[dev_anom]) < 3.0
    assert 0.9 < normal[vern] <= 1.0  # by mid-May a winter has vernalised wheat
    assert np.isnan(maize[vern])


def test_phenology_without_temperature_is_nan():
    block = group_features(_window(), "winter_wheat", ("phenology",))
    assert np.isnan(block).all()


def test_weather_outlook_reads_the_table_at_the_site(tmp_path, monkeypatch):
    from remote_sensing_crop_forecast.config import settings
    from remote_sensing_crop_forecast.forecast import feature_groups
    from remote_sensing_crop_forecast.forecast.outlook import OutlookTable

    inits = pd.DatetimeIndex(["2024-05-09", "2025-05-08"])
    tm = np.full((2, 46, 2, 2), 15.0)
    tm[1] += 2.0
    table = OutlookTable(inits, np.array([49.0, 48.0]), np.array([16.0, 17.0]), tm, tm * 0, tm * 0)
    table.save(tmp_path / "ec46_outlook.npz")
    monkeypatch.setattr(settings, "s2s_dir", tmp_path)
    monkeypatch.setattr(feature_groups, "_OUTLOOK", {})

    march = group_features(_window(horizon=4), "winter_wheat", ("weather_outlook",))
    assert march.shape == (4, 4)
    assert np.isnan(march).all()  # forecast date 2025-03-16: no run within a week

    timestamps = pd.date_range("2025-03-26", periods=14, freq="5D")  # forecast date 2025-05-10
    may = ForecastWindow(**{**_window().__dict__, "timestamps": timestamps})
    block = group_features(may, "winter_wheat", ("weather_outlook",))
    assert np.allclose(block[:, 0], 2.0)  # 2025 against 2024
    assert np.allclose(block[:, 3], 1.0)


def _rotation_window() -> ForecastWindow:
    """Wheat (SNAR 138) in 2022, 2024 and now 2025; maize (173) in 2023.

    LAI is 3 in 2022, 5 in 2024 and 4 this season; maize stands at 1.
    """
    timestamps = pd.date_range("2021-09-01", "2025-05-15", freq="5D")
    n = len(timestamps)
    harvest_year = np.where(timestamps.month >= 9, timestamps.year + 1, timestamps.year)
    lai = np.select(
        [harvest_year == 2022, harvest_year == 2023, harvest_year == 2024],
        [3.0, 1.0, 5.0],
        default=4.0,
    )
    horizon = 3
    all_times = timestamps.append(pd.date_range(timestamps[-1], periods=horizon + 1, freq="5D")[1:])
    return ForecastWindow(
        target_context=lai[None, :],
        target_horizon=np.full((1, horizon), 4.0),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=all_times,
        observed_context=np.ones(n),
        observed_horizon=np.ones(horizon),
        latitude=48.2,
        longitude=16.7,
        snar_code="138",
        label="may15",
        crop_history={2022: "138", 2023: "173", 2024: "138", 2025: "138"},
    )


def test_field_analog_averages_the_fields_earlier_seasons_of_the_same_crop():
    names = feature_names(("field_analog",))
    assert names[len(FEATURES) :] == ("analog_lai", "analog_dep", "analog_n")
    block = group_features(_rotation_window(), "winter_wheat", ("field_analog",))
    assert np.allclose(block[:, 0], 4.0)  # mean of 3 (2022) and 5 (2024), maize left out
    assert np.allclose(block[:, 1], 0.0)  # this season (4) against them at the forecast date
    assert np.allclose(block[:, 2], 2)


def test_field_analog_without_earlier_seasons_of_the_crop_is_nan():
    window = ForecastWindow(**{**_rotation_window().__dict__, "crop_history": {2023: "173"}})
    block = group_features(window, "winter_wheat", ("field_analog",))
    assert np.isnan(block[:, :2]).all()
    assert np.allclose(block[:, 2], 0)


def test_fit_survives_a_column_that_is_missing_throughout_and_never_splits_on_it():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(500, len(FEATURES)))
    rows[:, 5] = np.nan
    fitted = TreeEnsemble.fit(rows, rows[:, 0])
    assert all(5 not in tree["feature"][~tree["leaf"]] for tree in fitted.trees)
    probe = rows.copy()
    probe[:, 5] = 7.0
    assert np.allclose(fitted.predict(probe), fitted.predict(rows))
