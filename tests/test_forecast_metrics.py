"""Forecast metrics."""

from __future__ import annotations

import numpy as np
import pytest

from remote_sensing_crop_forecast.forecast.metrics import (
    MEDIAN_INDEX,
    QUANTILE_LEVELS,
    bias,
    crps,
    evaluate_forecast,
    interval_coverage,
    mae,
    mase,
    pinball_loss,
    rmse,
    smape,
)


def _quantiles(median: np.ndarray, spread: float = 0.1) -> np.ndarray:
    """A symmetric quantile fan around a median forecast."""
    offsets = (QUANTILE_LEVELS - 0.5) * 2.0 * spread
    return median[None, :] + offsets[:, None]


def test_mae_and_rmse_are_zero_for_a_perfect_forecast():
    truth = np.array([1.0, 2.0, 3.0])
    assert mae(truth, truth) == 0.0
    assert rmse(truth, truth) == 0.0


def test_rmse_penalises_a_single_large_error_more_than_mae():
    truth = np.array([1.0, 1.0, 1.0, 1.0])
    prediction = np.array([1.0, 1.0, 1.0, 5.0])
    assert rmse(truth, prediction) > mae(truth, prediction)


def test_metrics_ignore_missing_truth():
    """A cloudy horizon step has no ground truth and must not be scored."""
    truth = np.array([1.0, np.nan, 3.0])
    prediction = np.array([1.0, 99.0, 3.0])
    assert mae(truth, prediction) == 0.0


def test_metrics_are_nan_when_nothing_is_scorable():
    truth = np.array([np.nan, np.nan])
    prediction = np.array([1.0, 2.0])
    assert np.isnan(mae(truth, prediction))
    assert np.isnan(rmse(truth, prediction))


def test_bias_separates_systematic_drift_from_scatter():
    truth = np.array([1.0, 1.0])
    over = np.array([1.5, 1.5])
    scattered = np.array([1.5, 0.5])
    assert bias(truth, over) == pytest.approx(0.5)
    assert bias(truth, scattered) == pytest.approx(0.0)
    # Identical MAE, opposite meaning — which is exactly why bias is reported too.
    assert mae(truth, over) == pytest.approx(mae(truth, scattered))


def test_mase_is_one_when_the_forecast_matches_naive_error():
    context = np.array([1.0, 2.0, 3.0, 4.0])  # constant step of 1
    truth = np.array([5.0, 6.0])
    prediction = np.array([6.0, 7.0])  # off by exactly one step
    assert mase(truth, prediction, context) == pytest.approx(1.0)


def test_mase_below_one_means_better_than_naive():
    context = np.array([1.0, 2.0, 3.0, 4.0])
    truth = np.array([5.0, 6.0])
    assert mase(truth, np.array([5.2, 6.2]), context) < 1.0


def test_mase_is_scale_free():
    """The point of MASE: comparable across targets on different scales."""
    context = np.array([1.0, 2.0, 3.0, 4.0])
    truth, prediction = np.array([5.0, 6.0]), np.array([5.5, 6.5])
    small = mase(truth, prediction, context)
    large = mase(truth * 1000, prediction * 1000, context * 1000)
    assert small == pytest.approx(large)


def test_mase_is_nan_for_a_flat_context():
    """A constant context makes the denominator zero; NaN is more honest than a
    huge number driven by floating-point dust."""
    assert np.isnan(mase(np.array([1.0]), np.array([2.0]), np.array([3.0, 3.0, 3.0])))


def test_smape_is_zero_for_a_perfect_forecast():
    truth = np.array([1.0, 2.0])
    assert smape(truth, truth) == pytest.approx(0.0)


def test_pinball_loss_is_minimised_by_a_correct_quantile_fan():
    truth = np.array([1.0, 1.0, 1.0])
    centred = pinball_loss(truth, _quantiles(np.array([1.0, 1.0, 1.0])))
    shifted = pinball_loss(truth, _quantiles(np.array([2.0, 2.0, 2.0])))
    assert centred < shifted


def test_pinball_rewards_sharpness_only_when_calibrated():
    truth = np.array([1.0, 1.0, 1.0])
    median = np.array([1.0, 1.0, 1.0])
    sharp = pinball_loss(truth, _quantiles(median, spread=0.01))
    wide = pinball_loss(truth, _quantiles(median, spread=1.0))
    # Correctly centred: being sharp is rewarded.
    assert sharp < wide

    offset = np.array([3.0, 3.0, 3.0])
    sharp_wrong = pinball_loss(truth, _quantiles(offset, spread=0.01))
    wide_wrong = pinball_loss(truth, _quantiles(offset, spread=1.0))
    # Badly centred: being sharp is punished.
    assert sharp_wrong > wide_wrong


def test_crps_is_twice_the_pinball_loss():
    truth = np.array([1.0, 2.0])
    quantiles = _quantiles(np.array([1.1, 1.9]))
    assert crps(truth, quantiles) == pytest.approx(2.0 * pinball_loss(truth, quantiles))


def test_coverage_is_one_when_the_interval_contains_everything():
    truth = np.array([1.0, 1.0])
    assert interval_coverage(truth, _quantiles(np.array([1.0, 1.0]), spread=5.0)) == 1.0


def test_coverage_is_zero_for_an_overconfident_forecast():
    """A deterministic baseline emits the same value at every level, so its interval
    has zero width — correctly scored as never containing the truth."""
    truth = np.array([1.0, 2.0])
    point = np.repeat(np.array([[5.0, 5.0]]), len(QUANTILE_LEVELS), axis=0)
    assert interval_coverage(truth, point) == 0.0


def test_evaluate_forecast_uses_the_median_as_the_point_forecast():
    truth = np.array([1.0, 2.0, 3.0])
    quantiles = _quantiles(truth)
    result = evaluate_forecast(truth, quantiles, context=np.array([1.0, 2.0, 3.0, 4.0]))
    assert result["mae"] == pytest.approx(0.0)
    assert quantiles[MEDIAN_INDEX] == pytest.approx(truth)


def test_evaluate_forecast_reports_every_metric_and_the_scored_count():
    truth = np.array([1.0, np.nan, 3.0])
    result = evaluate_forecast(
        truth, _quantiles(np.array([1.0, 2.0, 3.0])), context=np.array([1.0, 2.0, 3.0])
    )
    assert {"mae", "rmse", "bias", "mase", "smape", "pinball", "crps", "coverage_80"} <= set(result)
    assert result["n_scored"] == 2
