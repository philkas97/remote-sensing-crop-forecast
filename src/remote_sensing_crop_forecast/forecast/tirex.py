"""TiRex-2 adapter.

Wraps the model so the harness sees the same interface as a baseline. The real work
here is layout and scaling: TiRex-2 wants channels-first tensors with a specific
covariate contract, and the normalisation has to be undone on the way out so scores
come out in physical units.

The model is 82.5M parameters and runs on CPU, so nothing about this needs a GPU —
a forecast for one window takes a couple of seconds cold and well under one warm.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.scaling import Scaler

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "NX-AI/TiRex-2"


class TiRexForecaster:
    """Zero-shot multivariate forecasting with TiRex-2."""

    name = "tirex2"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "cpu",
        normalise: bool = False,
        squash: bool = False,
        name: str | None = None,
    ) -> None:
        # Overridable because a backtest can carry the published checkpoint and a
        # fine-tuned one at once, and `score_forecaster` keys its rows on this name —
        # two forecasters called "tirex2" would collapse into one row per target.
        if name is not None:
            self.name = name
        self.checkpoint = checkpoint
        self.device = device
        self.normalise = normalise
        self.squash = squash
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """Load lazily: importing torch and fetching weights costs about a minute,
        and nothing that merely constructs a forecaster should pay that."""
        if self._model is None:
            from tirex2 import load_model

            logger.info("loading %s on %s", self.checkpoint, self.device)
            self._model = load_model(self.checkpoint, device=self.device)
        return self._model

    def adapted(self, payload: Mapping[str, Any], crop: str) -> Any:
        """This model with a crop adapter on its head (`forecast.adapter`, v3 T15), for
        one crop: what a season model with an adapter forecasts the departure with."""
        from remote_sensing_crop_forecast.forecast.adapter import AdaptedTiRex, CropAdapter

        return AdaptedTiRex(self, CropAdapter.from_dict(payload), crop)

    def predict(self, window: ForecastWindow) -> np.ndarray:
        """Quantile forecast of shape `(n_targets, n_levels, horizon)`."""
        return self.predict_batch([window])[0]

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        """Forecast several windows in one pass.

        Batching matters: per-call overhead dominates a single small window, and a
        backtest runs hundreds of them.
        """
        if not windows:
            return []

        import torch
        from tirex2 import TimeseriesType

        series: list[Any] = []
        scalers: list[Scaler | None] = []

        for window in windows:
            target = window.target_context
            past = window.past_context
            future = window.future_full

            scaler: Scaler | None = None
            if self.normalise:
                # Context only. Fitting on the horizon would leak the answer.
                scaler = Scaler.fit(target, squash=self.squash)
                target = scaler.transform(target)
                if past is not None and past.size:
                    past = Scaler.fit(past, squash=self.squash).transform(past)
                if future is not None and future.size:
                    # Future covariates span the horizon, so their statistics must
                    # still come only from the context portion.
                    context_part = future[:, : window.context_length]
                    future = Scaler.fit(context_part, squash=self.squash).transform(future)
            scalers.append(scaler)

            series.append(
                TimeseriesType(
                    target=_tensor(torch, target),
                    past_covariates=_tensor(torch, past)
                    if past is not None and past.size
                    else None,
                    future_covariates=(
                        _tensor(torch, future) if future is not None and future.size else None
                    ),
                )
            )

        horizon = windows[0].horizon
        if any(window.horizon != horizon for window in windows):
            # One `prediction_length` covers the whole batch, so a mixed batch would
            # forecast every window to the first one's length and score the rest
            # against the wrong steps. Calendar-anchored windows have exactly this
            # shape — group them by origin before calling.
            raise ValueError("predict_batch needs one horizon per batch")
        raw = self.model.forecast(series, prediction_length=horizon, output_type="numpy")

        results: list[np.ndarray] = []
        for quantiles, scaler in zip(raw, scalers, strict=True):
            quantiles = np.asarray(quantiles, dtype=float)
            # The model forecasts in patches, so a prediction_length that is not a
            # whole number of them comes back long — 10 steps for a 9-step horizon.
            # Trimming here rather than at the caller keeps every consumer's
            # assumption true: a forecast has exactly as many steps as the window's
            # horizon, whatever the horizon happens to be.
            quantiles = quantiles[..., :horizon]
            results.append(scaler.inverse_transform(quantiles) if scaler else quantiles)
        return results


def _tensor(torch: Any, array: np.ndarray) -> Any:
    """Float32 tensor, NaN preserved.

    TiRex-2 handles NaN in the context natively — verified — so gaps are passed
    through rather than filled. Filling them here would hide the very sparsity the
    model is supposed to reason about.
    """
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


__all__ = ["DEFAULT_CHECKPOINT", "TiRexForecaster"]
