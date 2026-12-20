"""Scoring a field's pixels and resampling fields (ticket P6).

Level and pattern are scored apart: a forecast half a unit too high everywhere is
wrong in level and perfect in pattern, and the within-field question is the second.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.pixel_eval import (
    combine,
    field_bootstrap_gain,
    field_bootstrap_mean,
    prior_contrast,
    score_pixels,
    zone_scores,
)

TRUTH = np.array(
    [
        [1.0, 2.0, np.nan],
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 5.0],
    ]
)


def test_an_offset_forecast_is_wrong_in_level_and_right_in_pattern():
    truth = np.add.outer(np.arange(6.0), np.arange(3.0))
    scores = score_pixels(truth, truth + 0.5)
    assert scores["mae"] == pytest.approx(0.5)
    assert scores["pattern_mae"] == pytest.approx(0.0)
    assert scores["rank"] == pytest.approx(1.0)


def test_a_step_with_too_few_pixels_has_no_rank():
    assert np.isnan(score_pixels(TRUTH, TRUTH)["rank"])


def test_a_uniform_forecast_scores_the_whole_pattern_as_error():
    field_mean = np.nanmean(TRUTH, axis=0, keepdims=True)
    scores = score_pixels(TRUTH, np.repeat(field_mean, 3, axis=0))
    assert scores["pattern_mae"] > 0
    assert scores["mae"] == pytest.approx(scores["pattern_mae"], rel=0.5)


def test_only_observed_cells_are_scored():
    prediction = TRUTH.copy()
    prediction[0, 2] = 100.0  # truth there is NaN
    assert score_pixels(TRUTH, prediction)["mae"] == pytest.approx(0.0)
    assert score_pixels(TRUTH, prediction)["n_cells"] == 8


def test_the_pixel_forecast_is_the_field_forecast_times_one_plus_the_deviation():
    field = np.array([2.0, 4.0])
    deviation = np.array([[0.1, 0.1], [-0.5, 0.0]])
    np.testing.assert_allclose(combine(field, deviation), [[2.2, 4.4], [1.0, 4.0]])


def test_the_bootstrap_resamples_fields_not_rows():
    rows = pd.DataFrame(
        {
            "field": ["a"] * 10 + ["b"],
            "base": [1.0] * 10 + [1.0],
            "new": [0.5] * 10 + [1.5],
        }
    )
    gain, low, high = field_bootstrap_gain(rows, "base", "new", group="field", n_resamples=500)
    # Per field: a gains 50 %, b loses 50 %; fields weigh the same, so the mean is 0.
    assert gain == pytest.approx(0.0, abs=1e-9)
    assert low < 0 < high


def test_the_mean_weighs_every_field_the_same():
    rows = pd.DataFrame({"field": ["a"] * 9 + ["b"], "mae": [1.0] * 9 + [3.0]})
    mean, low, high = field_bootstrap_mean(rows, "mae", group="field", n_resamples=500)
    assert mean == pytest.approx(2.0)
    assert 1.0 <= low < mean < high <= 3.0


def test_zones_come_from_the_prior_level_and_score_the_zone_means():
    # Ten pixels: the prior level orders them, the truth follows it, the forecast too.
    level = np.linspace(-0.2, 0.2, 10)
    truth = 3.0 + np.outer(level, [1.0, 2.0, 3.0])
    scores = zone_scores(truth, truth + 1.0, level, n_zones=5)
    assert scores["zone_rank_agreement"] == pytest.approx(1.0)
    assert scores["zone_anomaly_mae"] == pytest.approx(0.0)
    assert scores["zone_spread_ratio"] == pytest.approx(1.0)


def test_without_a_prior_level_there_are_no_zone_scores():
    truth = np.ones((10, 3))
    scores = zone_scores(truth, truth, np.full(10, np.nan), n_zones=5)
    assert np.isnan(scores["zone_rank_agreement"])


def test_contrast_is_the_spread_of_the_prior_level():
    level = np.linspace(0.0, 1.0, 101)
    assert prior_contrast(level) == pytest.approx(0.8)
    assert np.isnan(prior_contrast(np.full(4, np.nan)))
