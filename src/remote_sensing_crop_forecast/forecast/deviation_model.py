"""The deviation model: a pixel's departure from its field mean (ADR-0013, ticket P5).

Gradient-boosted trees on `deviation.DEVIATION_FEATURES`, the same machinery as the
correction (`correction.TreeEnsemble`). Three things guard against learning single
fields instead of patterns, because neighbouring pixels are near-duplicates:

* at most `cap` pixels per field and season (`sample_pixels`), the same pixels for
  every forecast date of that field-season;
* every field-season weighs the same (`field_weights`);
* the smallest leaf grows with the pixels per field (`deviation_tree_params`), so a
  leaf needs about as many fields as a v2 leaf needed single-pixel sites.

No early stopping: it would validate on a random split of rows, with neighbouring
pixels on both sides of it.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from remote_sensing_crop_forecast.forecast.correction import TREE_PARAMS, TreeEnsemble
from remote_sensing_crop_forecast.forecast.deviation import DEVIATION_CLIP, DEVIATION_FEATURES

#: Interior pixels per field and season the deviation model is fitted on.
DEFAULT_PIXELS_PER_FIELD = 50


def sample_pixels(n_pixels: int, *, cap: int, seed: int, key: str) -> np.ndarray:
    """At most `cap` of `n_pixels` indices, sorted; the same for the same seed and key.

    `key` names the field and season, so every forecast date of a field-season uses
    the same pixels and two fields never share a draw.
    """
    if n_pixels <= cap:
        return np.arange(n_pixels)
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    return np.sort(rng.choice(n_pixels, size=cap, replace=False))


def field_folds(fields: Sequence[str], *, k: int, seed: int = 0) -> dict[str, int]:
    """Each field's fold in `0..k-1` for leave-field-out: a shuffled round robin.

    Depends on the set of fields, not their order, so a fold is the same in every run.
    """
    ordered = sorted(set(fields))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ordered))
    return {ordered[i]: int(position % k) for position, i in enumerate(order)}


def field_weights(groups: np.ndarray) -> np.ndarray:
    """Weight `1 / rows of its group` per row, so every group sums to one."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights: np.ndarray = 1.0 / counts[inverse]
    return weights


def deviation_tree_params(pixels_per_field: int) -> dict[str, Any]:
    """`correction.TREE_PARAMS` with the smallest leaf scaled to the pixels per field."""
    return {
        **TREE_PARAMS,
        "min_samples_leaf": int(TREE_PARAMS["min_samples_leaf"]) * max(1, pixels_per_field),
        "early_stopping": False,
    }


@dataclass
class DeviationModel:
    """Forecasts a pixel's relative departure from its field mean."""

    ensemble: TreeEnsemble
    pixels_per_field: int

    def predict(self, rows: np.ndarray) -> np.ndarray:
        clipped: np.ndarray = np.clip(self.ensemble.predict(rows), *DEVIATION_CLIP)
        return clipped

    @classmethod
    def fit(
        cls,
        rows: np.ndarray,
        target: np.ndarray,
        weights: np.ndarray,
        *,
        pixels_per_field: int = DEFAULT_PIXELS_PER_FIELD,
        params: Mapping[str, Any] | None = None,
    ) -> DeviationModel:
        from sklearn.ensemble import HistGradientBoostingRegressor

        if rows.shape[1] != len(DEVIATION_FEATURES):
            raise ValueError(
                f"rows have {rows.shape[1]} columns, the features {len(DEVIATION_FEATURES)}"
            )
        keep = np.isfinite(target)
        rows = rows[keep].copy()
        rows[:, np.isnan(rows).all(axis=0)] = 0.0
        model = HistGradientBoostingRegressor(
            **{**deviation_tree_params(pixels_per_field), **(params or {})}
        )
        model.fit(rows, target[keep], sample_weight=weights[keep])
        return cls(TreeEnsemble.from_sklearn(model, DEVIATION_FEATURES), pixels_per_field)

    def to_dict(self) -> dict[str, Any]:
        return {"pixels_per_field": self.pixels_per_field, **self.ensemble.to_dict()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DeviationModel:
        ensemble = TreeEnsemble.from_dict(payload, expected_features=DEVIATION_FEATURES)
        return cls(ensemble, int(payload["pixels_per_field"]))
