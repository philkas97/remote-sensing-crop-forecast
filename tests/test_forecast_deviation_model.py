"""The deviation model: sampling, weights, leaves that one field cannot fill (ticket P5)."""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.forecast.correction import TREE_PARAMS
from remote_sensing_crop_forecast.forecast.deviation import DEVIATION_CLIP, DEVIATION_FEATURES
from remote_sensing_crop_forecast.forecast.deviation_model import (
    DeviationModel,
    deviation_tree_params,
    field_folds,
    field_weights,
    sample_pixels,
)
from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel


def test_the_sample_is_capped_and_repeatable():
    first = sample_pixels(400, cap=50, seed=0, key="f1/2024")
    assert len(first) == 50
    assert len(set(first.tolist())) == 50
    np.testing.assert_array_equal(first, sample_pixels(400, cap=50, seed=0, key="f1/2024"))
    assert not np.array_equal(first, sample_pixels(400, cap=50, seed=0, key="f2/2024"))


def test_a_small_field_keeps_every_pixel():
    np.testing.assert_array_equal(sample_pixels(30, cap=50, seed=0, key="f"), np.arange(30))


def test_every_field_season_weighs_the_same():
    groups = np.array(["a"] * 50 + ["b"] * 10)
    weights = field_weights(groups)
    assert weights[groups == "a"].sum() == pytest.approx(weights[groups == "b"].sum())


def test_every_field_falls_in_exactly_one_fold_of_even_size():
    fields = [f"f{i}" for i in range(23)]
    folds = field_folds(fields, k=5, seed=0)
    assert set(folds) == set(fields)
    sizes = np.bincount(list(folds.values()), minlength=5)
    assert sizes.max() - sizes.min() <= 1
    assert folds == field_folds(list(reversed(fields)), k=5, seed=0)
    assert folds != field_folds(fields, k=5, seed=1)


def test_the_smallest_leaf_grows_with_the_pixels_per_field():
    """A v2 leaf held 200 rows of single-pixel sites; with 50 pixels a field it must
    hold 50 times as many, or one field's pixels could fill it alone."""
    params = deviation_tree_params(pixels_per_field=50)
    assert params["min_samples_leaf"] == TREE_PARAMS["min_samples_leaf"] * 50
    assert params["early_stopping"] is False


def test_it_learns_a_pattern_and_clips_its_forecast():
    pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(0)
    n = 4000
    X = np.full((n, len(DEVIATION_FEATURES)), np.nan)
    standing = rng.uniform(-0.3, 0.3, n)
    X[:, DEVIATION_FEATURES.index("standing")] = standing
    y = 0.8 * standing + rng.normal(0, 0.02, n)
    model = DeviationModel.fit(X, y, np.ones(n), pixels_per_field=1, params={"max_iter": 50})
    predicted = model.predict(X)
    assert np.corrcoef(predicted, y)[0, 1] > 0.9
    X[0, DEVIATION_FEATURES.index("standing")] = 100.0
    assert DEVIATION_CLIP[0] <= model.predict(X[:1])[0] <= DEVIATION_CLIP[1]


def test_the_model_round_trips_inside_the_season_model():
    pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, len(DEVIATION_FEATURES)))
    y = 0.1 * X[:, 0]
    deviation = DeviationModel.fit(X, y, np.ones(600), pixels_per_field=1, params={"max_iter": 5})
    season = CropSeasonModel({}, None, deviation=deviation)
    loaded = CropSeasonModel.from_dict(season.to_dict())
    assert loaded.deviation is not None
    np.testing.assert_allclose(loaded.deviation.predict(X), deviation.predict(X))
    assert loaded.deviation.pixels_per_field == 1


def test_a_model_without_a_deviation_part_writes_none():
    payload = CropSeasonModel({}, None).to_dict()
    assert "deviation" not in payload
    assert CropSeasonModel.from_dict(payload).deviation is None
