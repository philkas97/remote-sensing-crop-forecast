"""Growth-curve forecasting with TiRex-2.

The pieces are deliberately separable so that the exploration phase can vary one
thing at a time:

* `features.py`  — what goes in and what comes out (`FeatureSpec`)
* `dataset.py`   — turning collected bundles into supervised windows
* `scaling.py`   — normalisation fitted on context only
* `baselines.py` — the reference forecasters a foundation model must beat
* `metrics.py`   — point, scale-free and probabilistic scores
* `tirex.py`     — the TiRex-2 adapter
* `evaluate.py`  — the backtest harness that ties it together
"""

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, build_windows
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.metrics import evaluate_forecast
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

__all__ = [
    "FeatureSpec",
    "ForecastWindow",
    "TiRexForecaster",
    "build_windows",
    "evaluate_forecast",
]
