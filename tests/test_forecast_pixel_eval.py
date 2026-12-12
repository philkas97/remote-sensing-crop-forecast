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
    score_pixels,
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
