"""Routing a window to the model trained for its crop.

Offline throughout: the routing decision is bookkeeping over `ForecastWindow.crop_group`
and needs no weights. What it must get right is that predictions come back in the order
the caller passed them — `evaluate.score_forecaster` zips predictions against windows
positionally, so a reordered list would silently score every window against another
window's forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.routing import CropRoutedForecaster, routed_coverage


class StubForecaster:
    """Returns a constant every window, so a prediction identifies its forecaster."""

    def __init__(self, value: float, name: str) -> None:
        self.value = value
        self.name = name
        self.seen = 0

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        self.seen += len(windows)
        return [np.full((1, 9, w.horizon), self.value) for w in windows]


def _window(snar_code: str | None) -> ForecastWindow:
    return ForecastWindow(
        target_context=np.ones((1, 4)),
        target_horizon=np.ones((1, 2)),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=6, freq="5D"),
        observed_context=np.ones(4),
        observed_horizon=np.ones(2),
        latitude=48.2,
        longitude=16.7,
        snar_code=snar_code,
    )


@pytest.fixture
def routed() -> tuple[CropRoutedForecaster, dict[str, StubForecaster], StubForecaster]:
    per_crop = {
        "maize": StubForecaster(1.0, "maize"),
        "winter_cereal": StubForecaster(2.0, "winter_cereal"),
    }
    fallback = StubForecaster(9.0, "global")
    return CropRoutedForecaster(dict(per_crop), fallback=fallback), per_crop, fallback


def test_each_window_goes_to_the_model_for_its_crop(routed):
    forecaster, _per_crop, _fallback = routed
    assert forecaster.predict(_window("105"))[0, 0, 0] == 1.0  # maize
    assert forecaster.predict(_window("110"))[0, 0, 0] == 2.0  # winter cereal


def test_a_crop_without_a_model_falls_back(routed):
    forecaster, _per_crop, fallback = routed
    assert forecaster.predict(_window("301"))[0, 0, 0] == 9.0  # oilseed, not trained
    assert forecaster.predict(_window("999999"))[0, 0, 0] == 9.0  # unmapped
    assert forecaster.predict(_window(None))[0, 0, 0] == 9.0  # no declaration
    assert fallback.seen == 3


def test_a_mixed_batch_comes_back_in_the_order_it_was_passed(routed):
    forecaster, _per_crop, _fallback = routed
    # Interleaved so a per-model regrouping that forgot to reorder would show up.
    windows = [_window(c) for c in ("105", "110", "301", "105", "110")]
    values = [f[0, 0, 0] for f in forecaster.predict_batch(windows)]
    assert values == [1.0, 2.0, 9.0, 1.0, 2.0]


def test_a_mixed_batch_calls_each_model_once_with_its_whole_share(routed):
    forecaster, per_crop, fallback = routed
    forecaster.predict_batch([_window(c) for c in ("105", "110", "105", "301")])
    assert per_crop["maize"].seen == 2
    assert per_crop["winter_cereal"].seen == 1
    assert fallback.seen == 1


def test_an_empty_batch_is_not_an_error(routed):
    forecaster, _per_crop, _fallback = routed
    assert forecaster.predict_batch([]) == []


def test_routed_coverage_counts_what_the_per_crop_models_actually_reach():
    windows = [_window(c) for c in ("105", "110", "301", None)]
    covered, total, counts = routed_coverage(windows, {"maize": object()})
    assert (covered, total) == (1, 4)
    assert counts == {"maize": 1, "oilseed": 1, "unknown": 1, "winter_cereal": 1}
