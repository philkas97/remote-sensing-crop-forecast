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
