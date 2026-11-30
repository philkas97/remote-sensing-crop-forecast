"""Routing a window to the model trained for its crop.

One model per Kulturart is a different bet from one model for everything: maize and
winter cereal have close to opposite phenology — one greens up while the other is
already ripening — so a single set of weights has to represent both curve shapes at
once, and a per-crop model does not.

The bet is not free. Splitting the training set seven ways means each model sees a
seventh of the windows, and a foundation model fine-tuned on too few examples is
worse than one fine-tuned on many. Which side wins is an empirical question, which is
why this module exists as a *forecaster* rather than as the pipeline: it is scored on
the same held-out windows as the global fine-tune and the zero-shot model, and
`scripts/finetune.py --per-crop` reports all three side by side.

Routing happens on `ForecastWindow.crop_group`, which comes from the INVEKOS
declaration rather than from anything the model infers — so unlike the growth-phase
router measured in docs/research/forecasting.md, this one cannot be wrong about what
it is routing. The crop is known at forecast time; the phase is not.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow

logger = logging.getLogger(__name__)


class _Forecaster(Protocol):
    """The half of the forecaster interface this module needs."""

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]: ...


class CropRoutedForecaster:
    """Dispatch each window to the forecaster trained on its crop group.

    `fallback` catches everything with no model of its own: a crop group too small to
    have been trained, and any window whose SNAR code is unmapped or missing. Passing
    the global fine-tune there is what makes this a strict extension of it — the
    routed model can only differ from the global one on groups that actually got
    their own weights.
    """

    def __init__(
        self,
        per_crop: dict[str, Any],
        fallback: Any,
        name: str = "tirex2_per_crop",
    ) -> None:
        self.per_crop = per_crop
        self.fallback = fallback
        self.name = name

    def forecaster_for(self, window: ForecastWindow) -> Any:
        group = window.crop_group
        return self.per_crop.get(group, self.fallback) if group else self.fallback

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return self.predict_batch([window])[0]

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        """Forecast a mixed batch, one sub-batch per model.

        Regrouping matters for more than tidiness: every model here holds its own
        82.5M-parameter checkpoint, so calling them window by window would reload
        nothing but would give up the batching that `TiRexForecaster.predict_batch`
        exists for. Results are written back by original index, so the caller gets
        them in the order it passed them — `score_forecaster` zips predictions
        against windows positionally and would silently mis-score a reordered list.
        """
        if not windows:
            return []

        buckets: dict[int, list[int]] = {}
        models: list[Any] = []
        for index, window in enumerate(windows):
            model = self.forecaster_for(window)
            for position, known in enumerate(models):
                if known is model:
                    buckets[position].append(index)
                    break
            else:
                buckets[len(models)] = [index]
                models.append(model)

        out: list[np.ndarray | None] = [None] * len(windows)
        for position, indices in buckets.items():
            model = models[position]
            logger.info(
                "routing %d/%d windows to %s",
                len(indices),
                len(windows),
                getattr(model, "name", type(model).__name__),
            )
            for index, forecast in zip(
                indices, model.predict_batch([windows[i] for i in indices]), strict=True
            ):
                out[index] = forecast

        missing = [i for i, forecast in enumerate(out) if forecast is None]
        if missing:  # only reachable if a sub-forecaster returned a short list
            raise RuntimeError(f"no forecast produced for window indices {missing}")
        return [forecast for forecast in out if forecast is not None]


def routed_coverage(
    windows: Sequence[ForecastWindow], per_crop: dict[str, Any]
) -> tuple[int, int, dict[str, int]]:
    """How many windows a per-crop set actually covers, and how they split.

    Reported before scoring because it decides how to read the result: if only a
    third of the test windows have a model of their own, the routed score is two
    thirds the global fine-tune and any difference is diluted by the same factor.
    """
    counts: dict[str, int] = {}
    covered = 0
    for window in windows:
        group = window.crop_group or "unknown"
        counts[group] = counts.get(group, 0) + 1
        if group in per_crop:
            covered += 1
    return covered, len(windows), dict(sorted(counts.items()))


__all__ = ["CropRoutedForecaster", "routed_coverage"]
