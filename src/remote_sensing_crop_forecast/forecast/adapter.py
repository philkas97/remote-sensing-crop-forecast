"""A small adapter on TiRex-2's frozen head, shared over crops (v3, T15).

The season forecaster asks TiRex-2 for the field's departure from its crop calendar
(`climatology.ClimatologyResidual`, with the observation mask), and the correction
trees read that forecast (`resid_dep`, `resid_width`). This module trains one adapter
for that question, shared by every crop, with the crop as an input; trunk and head stay
frozen (ADR-0008: a full fine-tune does not fit on this machine).

The adapter is a residual head next to the published one: from the normed stack output
of a forecast token and the crop (one-hot), a two-layer MLP gives a correction to the
head's raw output, in the head's own scaled space, before the instance scaling is
undone. Its output layer starts at zero, so an untrained adapter is exactly the
published model, and training starts from zero-shot.

The trunk runs once per window (`finetune.cache_trunk`); `head_items` runs the frozen
norm and head once more and keeps their output, so an epoch only runs the adapter.
Hyperparameters, the number of epochs included, are chosen by leave-one-season-out on
the fit seasons (`select_by_season`); zero epochs, the published model, is a candidate.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.finetune import (
    TrunkFeatures,
    _batches,
    _weighted_mean,
    cache_trunk,
    head_output_to_forecasts,
    pinball_loss,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdapterConfig:
    """One candidate setting; the epochs are chosen alongside it, per candidate."""

    hidden: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    seed: int = 0


#: The candidates `select_by_season` chooses from, fixed before any season is read.
DEFAULT_GRID: tuple[AdapterConfig, ...] = (
    AdapterConfig(hidden=32, learning_rate=3e-4),
    AdapterConfig(hidden=32, learning_rate=1e-3),
    AdapterConfig(hidden=128, learning_rate=3e-4),
    AdapterConfig(hidden=128, learning_rate=1e-3),
)
#: The most epochs a candidate trains for; each epoch up to it is a candidate too.
DEFAULT_MAX_EPOCHS = 12


class CropAdapter(torch.nn.Module):  # type: ignore[misc]
    """`delta = W2 silu(W1 [normed; onehot(crop)] + b1) + b2`, added to the head output.

    `W2` and `b2` start at zero, so the untrained adapter changes nothing.
    """

    def __init__(
        self, crops: Sequence[str], embedding_dim: int, n_outputs: int, hidden: int = 64
    ) -> None:
        super().__init__()
        self.crops = tuple(crops)
        self.embedding_dim = embedding_dim
        self.n_outputs = n_outputs
        self.hidden = hidden
        self.inner = torch.nn.Linear(embedding_dim + len(self.crops), hidden)
        self.outer = torch.nn.Linear(hidden, n_outputs)
        torch.nn.init.zeros_(self.outer.weight)
        torch.nn.init.zeros_(self.outer.bias)

    def crop_index(self, crop: str) -> int:
        if crop not in self.crops:
            raise KeyError(f"the adapter was not trained for crop {crop!r}")
        return self.crops.index(crop)

    def forward(self, normed: torch.Tensor, crops: torch.Tensor) -> torch.Tensor:
        """`normed` `(rows, tokens, embedding_dim)`, `crops` `(rows,)` crop indices."""
        onehot = torch.nn.functional.one_hot(crops, len(self.crops)).to(normed.dtype)
        onehot = onehot[:, None, :].expand(-1, normed.shape[1], -1)
        x = torch.nn.functional.silu(self.inner(torch.cat([normed, onehot], dim=-1)))
        out: torch.Tensor = self.outer(x)
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def to_dict(self) -> dict[str, Any]:
        """Plain lists, for the season model's JSON file."""
        return {
            "kind": "crop_residual_head",
            "crops": list(self.crops),
            "embedding_dim": self.embedding_dim,
            "n_outputs": self.n_outputs,
            "hidden": self.hidden,
            "weights": {
                name: tensor.detach().cpu().tolist() for name, tensor in self.state_dict().items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CropAdapter:
        adapter = cls(
            payload["crops"],
            int(payload["embedding_dim"]),
            int(payload["n_outputs"]),
            int(payload["hidden"]),
        )
        adapter.load_state_dict(
            {
                name: torch.tensor(values, dtype=torch.float32)
                for name, values in payload["weights"].items()
            }
        )
        adapter.eval()
        return adapter


@dataclass(frozen=True)
class HeadItem:
    """One window as the adapter sees it: the frozen norm's and head's output."""

    normed: torch.Tensor
    base: torch.Tensor
    loc: torch.Tensor
    scale: torch.Tensor
    is_binary: torch.Tensor | None
    truth: torch.Tensor
    horizon: int
    crop: int

    def to(self, device: str | torch.device) -> HeadItem:
        """The same window with its tensors on `device` (training runs on the CPU)."""
        return HeadItem(
            normed=self.normed.to(device),
            base=self.base.to(device),
            loc=self.loc.to(device),
            scale=self.scale.to(device),
            is_binary=None if self.is_binary is None else self.is_binary.to(device),
            truth=self.truth.to(device),
            horizon=self.horizon,
            crop=self.crop,
        )


def head_items(model: Any, trunk: Sequence[TrunkFeatures], crops: Sequence[int]) -> list[HeadItem]:
    """Run the frozen norm and head once per window, in eval mode, and keep both."""
    model.eval()
    out: list[HeadItem] = []
    with torch.no_grad():
        for item, crop in zip(trunk, crops, strict=True):
            normed = model.stack_out_norm(item.features)
            out.append(
                HeadItem(
                    normed=normed,
                    base=model.output_patch_embedding(normed),
                    loc=item.loc,
                    scale=item.scale,
                    is_binary=item.is_binary,
                    truth=item.truth,
                    horizon=item.horizon,
                    crop=int(crop),
                )
            )
    return out


def adapted_forecasts(
    model: Any, adapter: CropAdapter, items: Sequence[HeadItem]
) -> list[torch.Tensor]:
    """`(n_targets, quantiles, horizon)` per window; `items` share one horizon."""
    horizon = items[0].horizon
    if any(item.horizon != horizon for item in items):
        raise ValueError("adapted_forecasts needs one horizon per batch")
    normed = torch.cat([item.normed for item in items])
    base = torch.cat([item.base for item in items])
    crops = torch.cat(
        [
            torch.full((item.normed.shape[0],), item.crop, dtype=torch.long, device=normed.device)
            for item in items
        ]
    )
    return head_output_to_forecasts(model, base + adapter(normed, crops), items)


def _loss(model: Any, adapter: CropAdapter, items: Sequence[HeadItem]) -> torch.Tensor:
    forecasts = adapted_forecasts(model, adapter, items)
    return torch.stack(
        [pinball_loss(f, item.truth) for f, item in zip(forecasts, items, strict=True)]
    ).mean()


def evaluate_adapter(model: Any, adapter: CropAdapter, items: Sequence[HeadItem]) -> float:
    """Mean pinball loss per window (`finetune._weighted_mean`)."""
    rng = np.random.default_rng(0)
    losses: list[tuple[float, int]] = []
    with torch.no_grad():
        for batch in _batches(items, 1024, rng, shuffle=False):
            losses.append((float(_loss(model, adapter, batch).item()), len(batch)))
    return _weighted_mean(losses)


@dataclass
class TrainingCurve:
    """Loss per window after each epoch; index 0 is before any step."""

    train: list[float] = field(default_factory=list)
    val: list[float] = field(default_factory=list)


def train_adapter(
    model: Any,
    items: Sequence[HeadItem],
    crops: Sequence[str],
    config: AdapterConfig,
    epochs: int,
    val_items: Sequence[HeadItem] = (),
) -> tuple[CropAdapter, TrainingCurve]:
    """Train an adapter for `epochs` epochs from zero, AdamW on the pinball loss."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    first = items[0]
    adapter = CropAdapter(crops, first.normed.shape[-1], first.base.shape[-1], config.hidden)
    adapter.to(first.normed.device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    curve = TrainingCurve()

    adapter.eval()
    curve.train.append(evaluate_adapter(model, adapter, items))
    if val_items:
        curve.val.append(evaluate_adapter(model, adapter, val_items))
    for _ in range(epochs):
        adapter.train()
        losses: list[tuple[float, int]] = []
        for batch in _batches(items, config.batch_size, rng, shuffle=True):
            optimizer.zero_grad()
            loss = _loss(model, adapter, batch)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            losses.append((float(loss.item()), len(batch)))
        adapter.eval()
        # The running loss over the epoch: re-scoring every training window after each
        # epoch would cost as much again, and only the held-out loss decides anything.
        curve.train.append(_weighted_mean(losses))
        if val_items:
            curve.val.append(evaluate_adapter(model, adapter, val_items))
    return adapter, curve


@dataclass(frozen=True)
class AdapterSelection:
    """The chosen setting and epochs, and the held-out loss of every candidate."""

    config: AdapterConfig
    epochs: int
    #: One row per candidate and epoch: the held-out loss per window, over the folds.
    table: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "epochs": self.epochs, "table": self.table}


def select_by_season(
    model: Any,
    items: Sequence[HeadItem],
    seasons: Sequence[int],
    crops: Sequence[str],
    grid: Sequence[AdapterConfig] = DEFAULT_GRID,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
) -> AdapterSelection:
    """Leave one season out: each candidate is trained on the other seasons and scored
    on the held one after every epoch; the lowest held-out loss per window, pooled over
    the folds, wins. Epoch 0 (the published model) is a candidate, so an adapter that
    does not help is chosen away."""
    season_of = np.asarray(seasons)
    table: list[dict[str, Any]] = []
    best: tuple[float, AdapterConfig, int] | None = None
    for config in grid:
        totals = np.zeros(max_epochs + 1)
        count = 0
        for held in sorted(set(season_of.tolist())):
            train = [item for item, s in zip(items, season_of, strict=True) if s != held]
            val = [item for item, s in zip(items, season_of, strict=True) if s == held]
            if not train or not val:
                continue
            _, curve = train_adapter(model, train, crops, config, max_epochs, val)
            totals += np.asarray(curve.val) * len(val)
            count += len(val)
            logger.info("adapter %s, held %s: %s", config, held, np.round(curve.val, 4))
        losses = totals / count
        for epoch, loss in enumerate(losses):
            table.append({**asdict(config), "epochs": epoch, "held_out_loss": float(loss)})
            if best is None or loss < best[0]:
                best = (float(loss), config, epoch)
    if best is None:
        raise ValueError("select_by_season needs at least two seasons")
    return AdapterSelection(config=best[1], epochs=best[2], table=table)


@dataclass(frozen=True)
class FittedAdapters:
    """What the season forecaster's fit needs: the choice, one adapter per held-out fit
    season (for the trees' out-of-fold rows) and the adapter on every season."""

    selection: AdapterSelection
    by_held_season: dict[int, CropAdapter]
    final: CropAdapter


def fit_adapters(
    model: Any,
    items: Sequence[HeadItem],
    seasons: Sequence[int],
    crops: Sequence[str],
    grid: Sequence[AdapterConfig] = DEFAULT_GRID,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
) -> FittedAdapters:
    """Choose by season (`select_by_season`), then train the chosen setting without
    each season in turn and on all of them (`adapters_for`)."""
    selection = select_by_season(model, items, seasons, crops, grid, max_epochs)
    return adapters_for(model, items, seasons, crops, selection)


def adapters_for(
    model: Any,
    items: Sequence[HeadItem],
    seasons: Sequence[int],
    crops: Sequence[str],
    selection: AdapterSelection,
) -> FittedAdapters:
    """The adapters of a setting already chosen: one without each season, one on all.
    The shipped model's refit on every season takes the choice made on the fit seasons."""
    season_of = np.asarray(seasons)
    by_held: dict[int, CropAdapter] = {}
    for held in sorted(set(season_of.tolist())):
        train = [item for item, s in zip(items, season_of, strict=True) if s != held]
        by_held[int(held)], _ = train_adapter(
            model, train, crops, selection.config, selection.epochs
        )
    final, _ = train_adapter(model, items, crops, selection.config, selection.epochs)
    return FittedAdapters(selection, by_held, final)


def is_trending(model: Any, window: ForecastWindow) -> bool:
    """Whether TiRex-2's test-time differencing (`tta_diff`, on in the published
    config) would difference one of the window's targets.

    The adapter path runs with differencing off (`finetune._model_batch`), the only
    branch of the postprocessing it can follow with a gradient. Such a window is left
    to the published path, whole, in training and forecasting alike. On departures
    from the calendar with 460 context steps it does not happen (0 of 945 winter-wheat
    windows of 2023), so this is a guard, not a filter that changes the data.
    """
    target = torch.from_numpy(np.ascontiguousarray(window.target_context, dtype=np.float32))
    return any(model.postprocessor._detect_trends(target))


class AdaptedTiRex:
    """A TiRex-2 forecaster whose head carries the crop adapter, for one crop.

    Same `predict_batch` contract as `TiRexForecaster`: the trunk runs as published
    (`finetune.cache_trunk`), then the frozen head and the adapter. A window the
    published model would difference (`is_trending`) gets the published forecast.
    """

    def __init__(self, tirex: Any, adapter: CropAdapter, crop: str) -> None:
        self.tirex = tirex
        self.adapter = adapter
        self.crop = adapter.crop_index(crop)
        self.name = f"{getattr(tirex, 'name', 'tirex2')}-adapted"

    def predict_batch(self, windows: list[ForecastWindow]) -> list[np.ndarray]:
        if not windows:
            return []
        model = self.tirex.model.model
        out: list[np.ndarray] = [np.empty(0)] * len(windows)
        trending = [i for i, w in enumerate(windows) if is_trending(model, w)]
        if trending:
            published = self.tirex.predict_batch([windows[i] for i in trending])
            for i, forecast in zip(trending, published, strict=True):
                out[i] = np.asarray(forecast, dtype=float)
        rest = [i for i in range(len(windows)) if i not in set(trending)]
        if not rest:
            return out
        self.adapter.to(next(model.parameters()).device)
        trunk = cache_trunk(model, [windows[i] for i in rest])
        items = head_items(model, trunk, [self.crop] * len(trunk))
        by_horizon: dict[int, list[int]] = {}
        for position, item in enumerate(items):
            by_horizon.setdefault(item.horizon, []).append(position)
        with torch.no_grad():
            for positions in by_horizon.values():
                forecasts = adapted_forecasts(model, self.adapter, [items[p] for p in positions])
                for p, forecast in zip(positions, forecasts, strict=True):
                    out[rest[p]] = forecast.detach().cpu().numpy().astype(float)
        return out

    def predict(self, window: ForecastWindow) -> np.ndarray:
        return self.predict_batch([window])[0]


__all__ = [
    "DEFAULT_GRID",
    "DEFAULT_MAX_EPOCHS",
    "AdaptedTiRex",
    "AdapterConfig",
    "AdapterSelection",
    "CropAdapter",
    "FittedAdapters",
    "HeadItem",
    "adapted_forecasts",
    "adapters_for",
    "evaluate_adapter",
    "fit_adapters",
    "head_items",
    "is_trending",
    "select_by_season",
    "train_adapter",
]
