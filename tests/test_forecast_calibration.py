"""The bias-correction control.

These tests exist to keep the control honest, not to check arithmetic: if the offset
could be fitted on the windows it is later scored on, or if it silently shifted the
interval widths, it would stop being a fair comparison against a fine-tuned model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.calibration import BiasCorrected, fit_bias_offsets
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS


def _window(truth: float, context: float = 1.0, horizon: int = 4) -> ForecastWindow:
    context_length = 6
    return ForecastWindow(
        target_context=np.full((1, context_length), context),
        target_horizon=np.full((1, horizon), truth),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=context_length + horizon, freq="5D"),
        observed_context=np.ones(context_length),
        observed_horizon=np.ones(horizon),
        latitude=48.0,
        longitude=16.0,
    )


class _ConstantForecaster:
    """Predicts the same quantile fan every time, so the offset is exactly known."""

    name = "constant"

    def __init__(self, level: float) -> None:
        self.level = level

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        spread = np.linspace(-0.5, 0.5, len(QUANTILE_LEVELS))
        return [
            np.tile((self.level + spread)[:, None], (1, 1, w.horizon)).reshape(
                1, len(QUANTILE_LEVELS), w.horizon
            )
            for w in windows
        ]


def test_offset_is_the_systematic_error_and_correcting_it_removes_the_bias():
    windows = [_window(truth=1.0) for _ in range(5)]
    forecaster = _ConstantForecaster(level=1.3)

    offsets = fit_bias_offsets(forecaster, windows)

    assert offsets["lai"] == pytest.approx(0.3, abs=1e-9)

    corrected = BiasCorrected(forecaster, offsets)
    median = corrected.predict(windows[0])[0][MEDIAN_INDEX]
    assert median == pytest.approx(1.0, abs=1e-9)


def test_correction_shifts_the_band_without_changing_its_width():
    """CRPS and coverage are only fair comparisons if the interval is not re-scaled."""
    window = _window(truth=1.0)
    forecaster = _ConstantForecaster(level=1.3)

    before = forecaster.predict_batch([window])[0][0]
    after = BiasCorrected(forecaster, {"lai": 0.3}).predict(window)[0]

    assert np.allclose(after, before - 0.3)
    assert np.allclose(np.diff(after, axis=0), np.diff(before, axis=0))


def test_an_unknown_target_is_left_uncorrected_rather_than_guessed():
    window = _window(truth=1.0)
    forecaster = _ConstantForecaster(level=1.3)

    after = BiasCorrected(forecaster, {"ndvi": 5.0}).predict(window)[0]

    assert np.allclose(after, forecaster.predict_batch([window])[0][0])


def test_mean_and_median_estimators_differ_on_a_skewed_error_distribution():
    """Which estimator is used has to be a stated choice: the median is the shift that
    minimises MAE, the mean the one that minimises squared error, and one outlier
    window is enough to separate them."""
    windows = [_window(truth=1.0) for _ in range(4)] + [_window(truth=-5.0)]
    forecaster = _ConstantForecaster(level=1.0)

    assert fit_bias_offsets(forecaster, windows, "median")["lai"] == pytest.approx(0.0)
    assert fit_bias_offsets(forecaster, windows, "mean")["lai"] == pytest.approx(1.2)


def test_an_unknown_statistic_is_rejected():
    with pytest.raises(ValueError, match="statistic must be one of"):
        fit_bias_offsets(_ConstantForecaster(1.0), [_window(1.0)], "mode")
