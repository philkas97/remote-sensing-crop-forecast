"""Homemade TiRex-2 fine-tuning.

The open-source `tirex-2` package deliberately withholds fine-tuning as a paid "Pro"
feature (see docs/adr/0008-homemade-tirex2-finetuning.md): no training code ships, and
its inference path (`TiRex2.predict`) is `@torch.no_grad`-gated at two levels, with a
further explicit `output.detach().cpu()` at the top of
`Postprocessor.transform_output`. This module reaches around that gate rather than
through it — legitimate under the Apache-2.0 licence, but unsupported and liable to
break on a future `tirex2` upgrade that changes those internals. Read the ADR before
touching `_forward_batch`/`_differentiable_transform_output`.

The technique, verified end-to-end in a feasibility spike before this module was
written:

1. `TiRex2.forward()` itself is not gradient-gated — the block cutting the graph is
   the transform/scale steps around it.
2. `Postprocessor.transform_input()` and `.scale()`/`.input_transform()` are not
   gradient-gated either; only `transform_output()`'s first line is.
3. With `tta_diff=False` (differencing off — every `row_is_diff` is `False`),
   `transform_output()`'s only other branch is the raw-row band-calibration formula,
   which is pure differentiable tensor arithmetic. `_differentiable_transform_output`
   is that same formula with the `.detach().cpu()` dropped.
4. The model's own `context_len`/`future_len` are fixed architecture maxima (2048 /
   320 for the published checkpoint) that every window gets padded to internally. The
   forecast is *not* simply at `output[..., context_len:]`: each output token predicts
   the patch after it, so the raw tensor is shifted forward by one `output_patch_size`
   (32). `_forward_batch` reproduces `TiRex2._predict`'s three slices — drop the last
   token, keep the trailing `future_len`, then take `horizon` — before postprocessing,
   which is also the only order that leaves the band calibration a `t_idx` of 1..horizon.
5. With only the head training, the frozen trunk's output never changes, so
   `cache_trunk` runs it once per window and `_forward_cached` trains the head on the
   cached features — the same forecasts and gradients as `_forward_batch` (pinned by
   the network tests), at a few milliseconds per window instead of the trunk's cost
   every epoch. Opt-in through `FinetuneConfig.cache_trunk`.

Training data must be split by point, never by window — `forecast.dataset.split_by_point`.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np
import torch

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.tirex import DEFAULT_CHECKPOINT

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "model-config.yaml"
CKPT_FILENAME = "model.ckpt"


@dataclass(frozen=True)
class FinetuneConfig:
    """One experiment configuration, same idiom as `FeatureSpec`."""

    checkpoint: str = DEFAULT_CHECKPOINT
    device: str = "cpu"
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    epochs: int = 5
    batch_size: int = 16
    grad_clip_norm: float = 1.0
    #: Stop after this many epochs without a new best val loss.
    patience: int = 2
    seed: int = 42

    #: Also write every epoch's weights to `out_dir/epoch-NN/`, not just the best.
    #: `out_dir` itself still holds the lowest-val-loss checkpoint, so nothing that
    #: reads a checkpoint directory needs to know about this. Costs one full copy of
    #: the model per epoch on disk (~330 MB), which is why it is opt-in.
    keep_every_epoch: bool = False

    #: Train only the parameters whose name starts with one of these prefixes, and
    #: freeze the rest. `None` trains all 82.5M. `HEAD_ONLY` is the measured default
    #: for this machine, not a preference: a full fine-tune needs ~7.4 GB of
    #: activation memory *per window in the batch* and ~9.6 s per window on CPU, so
    #: batch 16 wants ~120 GB and one epoch over 3590 windows takes ~9.6 h. Freezing
    #: the 79.5M-parameter stack stops the backward pass at the head: 3.2 GB at batch
    #: 16 and 0.69 s per window, measured on the same machine. It is also the lever
    #: ADR-0008 already named for the overfitting risk of a small point sample.
    trainable_prefixes: tuple[str, ...] | None = None

    #: Divide each target's pinball loss by its own spread, so a multi-target run
    #: weights LAI, CIre and NDVI equally instead of by how wide they happen to be.
    #: See `pinball_loss(scales=...)`. No effect on a single-target run.
    balance_targets: bool = False

    #: Run the frozen trunk once per window and train the head on its cached output
    #: (`cache_trunk`), instead of re-running all 82.5M parameters every epoch. Only
    #: valid when nothing before `stack_out_norm` trains — `finetune` refuses it
    #: otherwise — and then it trains the same function: the trunk is frozen and in
    #: eval mode, so its output is the same tensor every epoch. Opt-in so the full
    #: path stays the reference the cached one is tested against.
    cache_trunk: bool = False


@dataclass
class FinetuneReport:
    """What happened during one `finetune()` call, for `finetune_report.json`."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    stopped_early: bool = False
    n_train_windows: int = 0
    n_val_windows: int = 0
    #: Val loss of the published head, before any step. The number every epoch has to
    #: beat: a best epoch above it is a fine-tune that made this task worse.
    initial_val_loss: float = float("nan")
    #: Wall-clock seconds per epoch (train + val), and for building the trunk cache.
    epoch_seconds: list[float] = field(default_factory=list)
    cache_seconds: float = 0.0


def pinball_loss(
    forecast: torch.Tensor, truth: torch.Tensor, scales: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean pinball loss over `QUANTILE_LEVELS`, the proper score TiRex-2's quantile
    heads are meant to minimise — same loss family `metrics.evaluate_forecast` scores
    with (as CRPS = 2x mean pinball loss), so a falling training loss should correspond
    to a falling backtest CRPS.

    `forecast` is `(n_targets, 9, horizon)`, `truth` is `(n_targets, horizon)`. NaN in
    `truth` (a cloudy horizon step) is excluded, never treated as zero — the horizon
    is ground truth, and scoring against an invented value would optimise the wrong
    thing.

    `scales` is a per-target divisor of shape `(n_targets,)`. Without it the loss is
    in raw physical units, which silently weights the targets by their spread: over
    200 collected series the interquartile range is 1.81 for LAI, 1.84 for CIre and
    0.58 for NDVI, so a multi-target fine-tune spends roughly three times less
    gradient on NDVI than on LAI purely because NDVI is bounded. Passing
    `target_scales()` makes the trade explicit and equal. Off by default: it changes
    what a run optimises, and every such change here is measured before it is adopted.
    """
    levels = torch.tensor(QUANTILE_LEVELS, dtype=forecast.dtype, device=forecast.device)
    levels = levels.view(1, -1, 1)
    finite = torch.isfinite(truth).unsqueeze(1).expand_as(forecast)
    truth_filled = torch.nan_to_num(truth, nan=0.0).unsqueeze(1)
    diff = truth_filled - forecast
    loss = torch.maximum(levels * diff, (levels - 1) * diff)
    if scales is not None:
        loss = loss / scales.to(loss.device, loss.dtype).view(-1, 1, 1)
    loss = torch.where(finite, loss, torch.zeros_like(loss))
    n_scored = finite.sum()
    if n_scored == 0:
        return torch.zeros((), dtype=forecast.dtype, device=forecast.device)
    return loss.sum() / n_scored


def target_scales(windows: Sequence[ForecastWindow], floor: float = 1e-3) -> np.ndarray:
    """Robust per-target spread over a window set, for `pinball_loss(scales=...)`.

    The interquartile range of every finite context value, per target row. Context
    only — the horizon is what the loss is scored against, and deriving the weights
    it is divided by from the answer would be a leak, small but real. IQR rather than
    standard deviation because a management event (a harvest step) is a legitimate
    part of the series that would inflate a moment-based estimate.

    A target that is constant or entirely missing falls back to `floor`, so a degenerate
    row cannot divide the loss by zero and blow the run up.
    """
    if not windows:
        return np.ones(0)
    stacked = np.concatenate([w.target_context for w in windows], axis=1)
    scales = np.empty(stacked.shape[0], dtype=float)
    for index, row in enumerate(stacked):
        finite = row[np.isfinite(row)]
        spread = (
            float(np.percentile(finite, 75) - np.percentile(finite, 25)) if finite.size else 0.0
        )
        scales[index] = max(spread, floor)
    return scales


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def _differentiable_transform_output(
    postprocessor: Any,
    output: torch.Tensor,
    group_sample_map: dict[int, int],
    group_vector: torch.Tensor,
    target_mask: torch.Tensor,
    group_target_indices: dict[int, list[int]],
    **_ignored: Any,
) -> list[torch.Tensor]:
    """Gradient-preserving copy of `Postprocessor.transform_output`'s raw-row branch.

    Valid whenever `tta_diff=False` was passed to `transform_input`, which forces
    every `row_is_diff` to `False` and so never enters the diff/integrate branch of
    the real method — only this one, the per-row band calibration. `group_vector` and
    `target_mask` are indices, not data the loss needs a gradient through, so they are
    detached; `output` — the model's raw prediction — is not.
    """
    # Kept on `output`'s device rather than moved to CPU like the real method does:
    # that one detaches and `.cpu()`s `output` too, but here `output` must stay on the
    # training device with its graph intact, and a boolean mask has to live on the same
    # device as the tensor it indexes.
    device = output.device
    group_vector_idx = group_vector.detach().to(device)
    target_mask_idx = target_mask.detach().to(device)

    sample_rows: dict[int, list[torch.Tensor | None]] = {}
    for group_id, sample_idx in group_sample_map.items():
        target_indices = group_target_indices[group_id]
        sample_rows[sample_idx] = [None] * len(target_indices)

        mask = (group_vector_idx == group_id) & target_mask_idx
        rescaled = _calibrate_band(postprocessor, output[mask])

        for row, target_idx in zip(rescaled, target_indices, strict=True):
            sample_rows[sample_idx][target_idx] = row

    return [torch.stack(sample_rows[i], dim=0) for i in sorted(sample_rows)]  # type: ignore[arg-type]


def _calibrate_band(postprocessor: Any, rows: torch.Tensor) -> torch.Tensor:
    """`transform_output`'s raw-row band calibration, on `(rows, n_quantiles, horizon)`.

    The quantiles' offset from the median is widened by `t^(raw_band_exponent - 0.5)`
    at step `t`, so the formula is only right on exactly the scored steps, counted
    from 1. One copy, shared by the full and the cached training path, so the two
    cannot drift apart in the one piece of postprocessing they both reimplement.
    """
    q_med = rows.shape[1] // 2
    median_step = rows[:, q_med : q_med + 1, :]
    offset = rows - median_step
    t_idx = torch.arange(1, rows.shape[-1] + 1, dtype=rows.dtype, device=rows.device)
    horizon_factor = t_idx ** (float(postprocessor.cfg.raw_band_exponent) - 0.5)
    band_scale = float(postprocessor.cfg.raw_band_scale) ** 0.5
    calibrated: torch.Tensor = median_step + band_scale * horizon_factor * offset
    return calibrated


def _model_batch(
    model: Any, windows: list[ForecastWindow]
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The padded batch `TiRex2.forward` takes, and `transform_input`'s bookkeeping.

    Everything `_forward_batch` does before it calls the model, split out so the
    trunk cache builds its input in exactly the same way — a cache fed a differently
    padded series would hold features of a different forecast.
    """
    horizon = windows[0].horizon
    if any(w.horizon != horizon for w in windows):
        # One `horizon` drives the padding, the three slices and the loss shape, so a
        # mixed batch would train every window against the first one's length. Batches
        # are bucketed by horizon in `_batches`; this is the guard that keeps a future
        # caller from reintroducing the silent version of the bug.
        raise ValueError("_forward_batch needs one horizon per batch")
    device = next(model.parameters()).device

    context = [_tensor(w.target_context).to(device) for w in windows]
    past_covariates = [
        _tensor(w.past_context).to(device)
        if w.past_context is not None and w.past_context.size
        else None
        for w in windows
    ]
    future_covariates: list[torch.Tensor | None] = []
    for w in windows:
        if w.future_full is None or not w.future_full.size:
            future_covariates.append(None)
            continue
        fc = _tensor(w.future_full)
        expected = w.context_length + horizon
        if fc.shape[-1] > expected:
            fc = fc[..., :expected]
        future_covariates.append(fc.to(device))

    batch, _args, kwargs = model.postprocessor.transform_input(
        context,
        horizon,
        past_covariates=past_covariates,
        past_future_covariates=future_covariates,
        tta_diff=False,
    )
    batch = {k: v.to(device) for k, v in batch.items()}

    x = batch["x"]
    right_pad = model.future_len - horizon
    x = torch.nn.functional.pad(x, (0, right_pad), value=torch.nan)
    max_ts_len = model.context_len + model.future_len
    pad_len = max_ts_len - x.shape[-1]
    x = (
        torch.nn.functional.pad(x, (pad_len, 0), value=torch.nan)
        if pad_len > 0
        else x[..., -max_ts_len:]
    )
    padded = {"x": x, "group_vector": batch["group_vector"], "target_mask": batch["target_mask"]}
    return padded, kwargs


def _forward_batch(model: Any, windows: list[ForecastWindow]) -> list[torch.Tensor]:
    """Gradient-tracked forecast for a batch of windows: `(n_targets, 9, horizon)` each.

    The differentiable counterpart of `TiRexForecaster.predict_batch` — same
    `TimeseriesType`-shaped inputs, but built and run without `torch.no_grad()`
    anywhere, via `model.postprocessor.transform_input`/`.forward`/
    `_differentiable_transform_output` directly rather than `model.predict`.
    """
    horizon = windows[0].horizon
    batch, kwargs = _model_batch(model, windows)

    raw = model(batch)
    raw = raw[0] if isinstance(raw, tuple) else raw

    # The same three slices as `TiRex2._predict`, in the same order and — critically —
    # *before* postprocessing. Each output token predicts the patch that follows it, so
    # the raw tensor is shifted forward by one `output_patch_size`; dropping the last
    # token and keeping the trailing `future_len` is what realigns it with the horizon.
    # Indexing at `context_len` instead reads one whole patch too far out, and slicing
    # after `transform_output` additionally lets the band calibration's `t_idx` run
    # over the entire padded sequence rather than 1..horizon.
    raw = raw[..., : -model.output_patch_size]
    raw = raw[:, :, -model.future_len :]
    raw = raw[:, :, :horizon]

    return _differentiable_transform_output(model.postprocessor, raw, **kwargs)


def _batch_loss(
    model: Any, windows: list[ForecastWindow], scales: torch.Tensor | None = None
) -> torch.Tensor:
    forecasts = _forward_batch(model, windows)
    device = next(model.parameters()).device
    losses = [
        pinball_loss(forecast, _tensor(w.target_horizon).to(device), scales)
        for forecast, w in zip(forecasts, windows, strict=True)
    ]
    return torch.stack(losses).mean()


# --- the head-only shortcut: run the frozen trunk once --------------------------------
#
# With `HEAD_ONLY` the 79.5M-parameter stack is frozen *and* in eval mode (see
# `set_train_mode`), so what it hands the head is a deterministic function of the
# window: the same tensor every epoch. `TiRex2.forward` splits cleanly there — after
# the stack loop the head reads nothing but the stack's output and the scaler state:
#
#     stack_out_norm -> dropout(training=root.training) -> output_patch_embedding
#     -> unflatten/transpose -> tokenizer.output_transform -> scaler.re_scale
#
# and every one of those steps is per token or per row (an RMS norm and an MLP over the
# embedding axis, a reshape, an affine per row). So the trunk runs once per window, the
# target rows' stack output is kept at only the tokens `_forward_batch`'s slices read,
# and an epoch runs the head on those: one token of 512 values per window for a
# horizon under 32 steps, instead of 74 tokens on every row of the batch.


@dataclass(frozen=True)
class TrunkFeatures:
    """One window as the head sees it, after the frozen trunk has run.

    `features` is the stack's output — the input to `stack_out_norm` — for the
    window's target rows at the tokens the forecast is read from, `(n_targets,
    n_tokens, embedding_dim)`. `loc`/`scale`/`is_binary` are TiRex-2's own instance
    normalisation for those rows, which `forward` applies again on the way out. The
    covariate rows are not kept: they reach the forecast only through the stack, and
    their effect is already inside `features`.
    """

    features: torch.Tensor
    loc: torch.Tensor
    scale: torch.Tensor
    is_binary: torch.Tensor | None
    truth: torch.Tensor
    horizon: int


def _forecast_tokens(model: Any, n_tokens: int, horizon: int) -> slice:
    """The output tokens `_forward_batch`'s three slices read, for `horizon` steps.

    The model emits `output_patch_size` steps per token. Dropping the last token and
    keeping the trailing `future_len` steps leaves tokens `[n - 1 - future_len / P,
    n - 1)` — exact, because `TiRex2.__init__` asserts `future_len % P == 0` — and the
    first `horizon` of those steps fall in the first `ceil(horizon / P)` of them.
    """
    patch = model.output_patch_size
    first = n_tokens - 1 - model.future_len // patch
    return slice(first, first + -(-horizon // patch))


def cache_trunk(
    model: Any, windows: list[ForecastWindow], batch_size: int = 16
) -> list[TrunkFeatures]:
    """Run the frozen trunk once per window and keep what the head reads, in order.

    The model is put in eval mode and left there: these features are only valid for
    a trunk run without dropout, which is also the only way inference runs it. The
    trunk itself is the package's own `forward`, not a copy — a pre-hook on
    `stack_out_norm` captures its input — so nothing here can disagree with it about
    the embedding, the masks or the stack. Only the head half is reimplemented, in
    `_forward_cached`, and the network test pins the two halves together.
    """
    model.eval()
    device = next(model.parameters()).device
    captured: list[torch.Tensor] = []
    hook = model.stack_out_norm.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0])
    )
    by_horizon: dict[int, list[int]] = {}
    for index, window in enumerate(windows):
        by_horizon.setdefault(window.horizon, []).append(index)

    cached: list[TrunkFeatures | None] = [None] * len(windows)
    try:
        with torch.no_grad():
            for horizon, indices in sorted(by_horizon.items()):
                if horizon > model.future_len:
                    # `_predict` truncates such a horizon with a warning; the slices
                    # here would silently read past the padded future instead.
                    raise ValueError(f"horizon {horizon} > model future_len {model.future_len}")
                for start in range(0, len(indices), batch_size):
                    chunk = indices[start : start + batch_size]
                    batch, kwargs = _model_batch(model, [windows[i] for i in chunk])
                    captured.clear()
                    model(batch)
                    stack_out = captured[-1]
                    _, (loc, scale, is_binary) = model.scaler.scale(batch["x"])
                    tokens = _forecast_tokens(model, stack_out.shape[-2], horizon)
                    group_vector = kwargs["group_vector"].to(device)
                    target_mask = kwargs["target_mask"].to(device)
                    for group_id, sample_idx in kwargs["group_sample_map"].items():
                        # The rows `_differentiable_transform_output` would read, in
                        # the same order. `.clone()` so a kept slice does not pin the
                        # whole batch's (rows, 74, 512) output in memory.
                        rows = (group_vector == group_id) & target_mask
                        window = windows[chunk[sample_idx]]
                        cached[chunk[sample_idx]] = TrunkFeatures(
                            features=stack_out[rows][:, tokens, :].clone(),
                            loc=loc[rows].clone(),
                            scale=scale[rows].clone(),
                            is_binary=None if is_binary is None else is_binary[rows].clone(),
                            truth=_tensor(window.target_horizon).to(device),
                            horizon=horizon,
                        )
    finally:
        hook.remove()
    return cached  # type: ignore[return-value]


def _forward_cached(model: Any, items: Sequence[TrunkFeatures]) -> list[torch.Tensor]:
    """`_forward_batch`'s forecasts from cached trunk features: only the head runs.

    The second half of `TiRex2.forward` — including the functional dropout between
    norm and head, which reads the *root* module's `training` flag and is therefore
    off under `set_train_mode(HEAD_ONLY)` exactly as it is in the full path — then
    `_forward_batch`'s horizon cut and the band calibration.
    """
    horizon = items[0].horizon
    if any(item.horizon != horizon for item in items):
        raise ValueError("_forward_cached needs one horizon per batch")
    features = torch.cat([item.features for item in items])
    x = model.stack_out_norm(features)
    x = torch.nn.functional.dropout(x, model.dropout, training=model.training)
    return head_output_to_forecasts(model, model.output_patch_embedding(x), items)


class _ScaledRows(Protocol):
    """What `head_output_to_forecasts` needs of each window besides the head output."""

    @property
    def loc(self) -> torch.Tensor: ...
    @property
    def scale(self) -> torch.Tensor: ...
    @property
    def is_binary(self) -> torch.Tensor | None: ...
    @property
    def horizon(self) -> int: ...


def head_output_to_forecasts(
    model: Any, x: torch.Tensor, items: Sequence[_ScaledRows]
) -> list[torch.Tensor]:
    """The head's raw output `(rows, tokens, quantiles x patch)` as one forecast
    `(n_targets, quantiles, horizon)` per window: `TiRex2.forward`'s last steps
    (unpatch, undo the instance scaling), the horizon cut and the band calibration.

    Split out of `_forward_cached` so an adapter on the head's output
    (`forecast.adapter`) runs exactly the same postprocessing.
    """
    horizon = items[0].horizon
    x = torch.unflatten(x, -1, (model.num_quantiles, model.output_patch_size))
    x = torch.transpose(x, 1, 2)
    x = model.tokenizer.output_transform(x, {"len": x.shape[-2]})
    binary = [item.is_binary for item in items]
    scaler_state = (
        torch.cat([item.loc for item in items]),
        torch.cat([item.scale for item in items]),
        None if any(b is None for b in binary) else torch.cat(binary),  # type: ignore[arg-type]
    )
    x = model.scaler.re_scale(x, scaler_state)
    x = _calibrate_band(model.postprocessor, x[..., :horizon])
    return list(torch.split(x, [item.loc.shape[0] for item in items]))


def _cached_batch_loss(
    model: Any, items: Sequence[TrunkFeatures], scales: torch.Tensor | None = None
) -> torch.Tensor:
    forecasts = _forward_cached(model, items)
    losses = [
        pinball_loss(forecast, item.truth, scales)
        for forecast, item in zip(forecasts, items, strict=True)
    ]
    return torch.stack(losses).mean()


class _HasHorizon(Protocol):
    @property
    def horizon(self) -> int: ...


_Item = TypeVar("_Item", bound=_HasHorizon)


def _batches(
    windows: Sequence[_Item], batch_size: int, rng: np.random.Generator, shuffle: bool
) -> list[list[_Item]]:
    """Batches of one horizon length each, shuffled within and across the buckets.

    Bucketing is not an optimisation. A batch is a single `prediction_length` all the
    way through `_forward_batch`, so mixing lengths trains every window in the batch
    against the first one's horizon. Sliding windows are all one length and fall out
    as a single bucket; calendar-anchored windows are not — a forecast made in April
    runs twice as far as one made in June — and those are exactly the windows a
    season-forecast fine-tune trains on.
    """
    buckets: dict[int, list[_Item]] = {}
    for window in windows:
        buckets.setdefault(window.horizon, []).append(window)

    batches: list[list[_Item]] = []
    for horizon in sorted(buckets):
        group = buckets[horizon]
        order = rng.permutation(len(group)) if shuffle else np.arange(len(group))
        batches.extend(
            [group[i] for i in order[start : start + batch_size]]
            for start in range(0, len(group), batch_size)
        )
    if shuffle:
        # Otherwise every epoch walks the horizons shortest-first, so each epoch ends
        # on the same kind of window and the optimiser sees one length at a time.
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


#: The output head and the norm feeding it — everything after the frozen stack.
HEAD_ONLY: tuple[str, ...] = ("output_patch_embedding", "stack_out_norm")


def apply_trainable_prefixes(model: Any, prefixes: tuple[str, ...] | None) -> list[Any]:
    """Freeze every parameter outside `prefixes`, and return the ones left trainable.

    Raises rather than silently training nothing when no parameter matches: a typo in
    a prefix would otherwise produce a run whose loss never moves, which looks exactly
    like a fine-tune that simply did not help.
    """
    if prefixes is None:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return list(model.parameters())

    trainable = []
    for name, parameter in model.named_parameters():
        keep = name.startswith(prefixes)
        parameter.requires_grad_(keep)
        if keep:
            trainable.append(parameter)
    if not trainable:
        raise ValueError(f"no parameter matches {prefixes!r} — nothing would train")
    return trainable


def _head_only(prefixes: tuple[str, ...] | None) -> bool:
    """Whether every trainable prefix lies inside `HEAD_ONLY`, i.e. after the stack."""
    return prefixes is not None and all(prefix.startswith(HEAD_ONLY) for prefix in prefixes)


def set_train_mode(model: Any, prefixes: tuple[str, ...] | None) -> None:
    """Train mode for what is trained, eval mode for what is frozen.

    `requires_grad_(False)` freezes the weights but not the behaviour: TiRex-2 has 26
    dropout layers at p=0.1 in its embedding and stack, and `model.train()` switches
    them all on. A head trained that way learns to read a randomly perturbed trunk
    that inference never produces, because `predict` runs the trunk in eval mode.
    A frozen module is a fixed feature extractor and is run as one.
    """
    if prefixes is None:
        model.train()
        return
    model.eval()
    for name, module in model.named_modules():
        if name and name.startswith(prefixes):
            module.train()


def _weighted_mean(values: list[tuple[float, int]]) -> float:
    """Mean loss per window, not per batch.

    Batches are bucketed by horizon, so a bucket's last batch can hold one window and
    would otherwise count as much as a full one in the epoch's loss — and the
    validation loss is what early stopping and the checkpoint choice run on.
    """
    total = sum(count for _, count in values)
    return float(sum(loss * count for loss, count in values) / total) if total else float("nan")


def finetune(
    train_windows: list[ForecastWindow],
    val_windows: list[ForecastWindow],
    config: FinetuneConfig,
    out_dir: Path,
) -> FinetuneReport:
    """Fine-tune, early-stopping on val pinball loss, saving the best checkpoint.

    `train_windows`/`val_windows` must already be point-disjoint — see
    `forecast.dataset.split_by_point` — this function does not check that, the same
    way `backtest()` trusts its caller to have split by season.
    """
    from tirex2 import load_model

    if not train_windows or not val_windows:
        raise ValueError("finetune() needs non-empty train and val windows")
    if config.cache_trunk and not _head_only(config.trainable_prefixes):
        # A cached trunk output is only the trunk's output while the trunk does not
        # change; training any of it against a cache would silently train nothing
        # there, which is the failure `apply_trainable_prefixes` refuses for a typo.
        raise ValueError(
            f"cache_trunk needs trainable_prefixes inside {HEAD_ONLY}, "
            f"got {config.trainable_prefixes!r}"
        )

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    logger.info("loading %s on %s for fine-tuning", config.checkpoint, config.device)
    forecast_model = load_model(config.checkpoint, device=config.device)
    model = forecast_model.model

    trainable = apply_trainable_prefixes(model, config.trainable_prefixes)
    logger.info(
        "training %.2fM of %.2fM parameters (prefixes=%s)",
        sum(p.numel() for p in trainable) / 1e6,
        sum(p.numel() for p in model.parameters()) / 1e6,
        config.trainable_prefixes,
    )

    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )

    scales: torch.Tensor | None = None
    if config.balance_targets:
        # From the training split only. Fitting them on train+val would let the
        # early-stopping signal see a statistic of its own data, which is the same
        # class of leak as fitting a scaler on the horizon.
        raw = target_scales(train_windows)
        scales = torch.from_numpy(raw).to(torch.float32)
        logger.info(
            "balancing targets by context IQR: %s",
            {
                name: round(float(v), 4)
                for name, v in zip(train_windows[0].target_names, raw, strict=True)
            },
        )

    report = FinetuneReport(n_train_windows=len(train_windows), n_val_windows=len(val_windows))
    epochs_without_improvement = 0

    # Either the windows themselves or their cached trunk output; `_batches` buckets
    # both by horizon the same way, so the two paths see the same batch composition.
    train_items: Sequence[_HasHorizon] = train_windows
    val_items: Sequence[_HasHorizon] = val_windows
    if config.cache_trunk:
        started = time.perf_counter()
        train_items = cache_trunk(model, train_windows, config.batch_size)
        val_items = cache_trunk(model, val_windows, config.batch_size)
        report.cache_seconds = time.perf_counter() - started
        logger.info(
            "cached the trunk for %d windows in %.0f s",
            len(train_items) + len(val_items),
            report.cache_seconds,
        )

    def batch_loss(batch: list[Any]) -> torch.Tensor:
        if config.cache_trunk:
            return _cached_batch_loss(model, batch, scales)
        return _batch_loss(model, batch, scales)

    def validate() -> float:
        model.eval()
        val_losses: list[tuple[float, int]] = []
        with torch.no_grad():
            # Postprocessing itself must stay gradient-tracked for training (see
            # module docstring), but nothing needs a gradient here — this reruns the
            # same forward path purely for a loss number.
            for batch in _batches(val_items, config.batch_size, rng, shuffle=False):
                val_losses.append((float(batch_loss(batch).item()), len(batch)))
        return _weighted_mean(val_losses)

    report.initial_val_loss = validate()
    logger.info("val before training (published head): %.4f", report.initial_val_loss)

    for epoch in range(config.epochs):
        started = time.perf_counter()
        set_train_mode(model, config.trainable_prefixes)
        train_losses: list[tuple[float, int]] = []
        for batch in _batches(train_items, config.batch_size, rng, shuffle=True):
            optimizer.zero_grad()
            loss = batch_loss(batch)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip_norm)
            optimizer.step()
            train_losses.append((float(loss.item()), len(batch)))
        epoch_train_loss = _weighted_mean(train_losses)
        report.train_loss.append(epoch_train_loss)

        epoch_val_loss = validate()
        report.val_loss.append(epoch_val_loss)
        report.epoch_seconds.append(time.perf_counter() - started)

        logger.info(
            "epoch %d/%d: train=%.4f val=%.4f (%.1f s)",
            epoch + 1,
            config.epochs,
            epoch_train_loss,
            epoch_val_loss,
            report.epoch_seconds[-1],
        )

        if config.keep_every_epoch:
            save_checkpoint(model, config.checkpoint, out_dir / f"epoch-{epoch + 1:02d}")

        if epoch_val_loss < report.best_val_loss:
            report.best_val_loss = epoch_val_loss
            report.best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(model, config.checkpoint, out_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                report.stopped_early = True
                logger.info("stopping early after %d epochs without improvement", config.patience)
                break

    return report


#: Where `finetune_per_crop` puts one crop's weights inside its output directory.
def crop_checkpoint_dir(out_dir: Path, group: str) -> Path:
    """`out_dir/crop-<group>/`, the per-crop counterpart of the global `out_dir`.

    A subdirectory rather than a sibling so one run's artefacts stay together: the
    global fine-tune's own `model.ckpt` sits in `out_dir`, and every per-crop model
    beside it under a prefixed name that cannot collide with the checkpoint files.
    """
    return out_dir / f"crop-{group}"


@dataclass
class PerCropReport:
    """What `finetune_per_crop` trained, and what it refused to.

    `skipped` is as much of the result as `trained` is: a crop group that fell below
    the window floor is not a failure to report later, it is the finding that this
    sample cannot support a model for that Kulturart yet.
    """

    trained: dict[str, FinetuneReport] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    train_counts: dict[str, int] = field(default_factory=dict)
    val_counts: dict[str, int] = field(default_factory=dict)


def finetune_per_crop(
    train_windows: list[ForecastWindow],
    val_windows: list[ForecastWindow],
    config: FinetuneConfig,
    out_dir: Path,
    min_train_windows: int = 100,
    min_val_windows: int = 20,
) -> PerCropReport:
    """One fine-tune per crop group, from an already-made point split.

    `train_windows`/`val_windows` must come from a single `split_by_point` over *all*
    windows, not from a per-crop split — see `group_windows_by_crop`, which explains
    why. This function only filters what it is given.

    Every group trains from the same pretrained `config.checkpoint`, never from the
    global fine-tune: chaining them would make each crop's model depend on how well
    the global run happened to go, and the comparison this exists to support —
    per-crop against global on identical held-out windows — would no longer isolate
    the crop conditioning. Groups below the window floors are skipped with a reason
    rather than trained on a handful of examples, because a head fine-tuned on 30
    windows mostly memorises them.
    """
    from remote_sensing_crop_forecast.forecast.dataset import group_windows_by_crop

    grouped_train = group_windows_by_crop(train_windows)
    grouped_val = group_windows_by_crop(val_windows)

    report = PerCropReport()
    for group in sorted(grouped_train):
        train_group = grouped_train[group]
        val_group = grouped_val.get(group, [])
        report.train_counts[group] = len(train_group)
        report.val_counts[group] = len(val_group)

        if len(train_group) < min_train_windows:
            report.skipped[group] = f"{len(train_group)} train windows < {min_train_windows}"
            logger.info("skipping %s: %s", group, report.skipped[group])
            continue
        if len(val_group) < min_val_windows:
            report.skipped[group] = f"{len(val_group)} val windows < {min_val_windows}"
            logger.info("skipping %s: %s", group, report.skipped[group])
            continue

        group_dir = crop_checkpoint_dir(out_dir, group)
        logger.info(
            "fine-tuning %s on %d train / %d val windows -> %s",
            group,
            len(train_group),
            len(val_group),
            group_dir,
        )
        report.trained[group] = finetune(train_group, val_group, config, group_dir)

    if not report.trained:
        raise ValueError(
            "no crop group met the window floors "
            f"(train>={min_train_windows}, val>={min_val_windows}); "
            f"counts were {report.train_counts}"
        )
    return report


def save_checkpoint(model: Any, source_checkpoint: str, out_dir: Path) -> None:
    """Write `model-config.yaml` + `model.ckpt`, the exact shape `tirex2.load_model`
    expects from a local directory — so `TiRexForecaster(checkpoint=str(out_dir))`
    loads a fine-tuned checkpoint with no changes to that class at all.
    """
    from tirex2.base import _resolve_ckpt_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = _resolve_ckpt_dir(source_checkpoint)
    shutil.copy(source_dir / CONFIG_FILENAME, out_dir / CONFIG_FILENAME)
    torch.save({"state_dict": model.state_dict()}, out_dir / CKPT_FILENAME)


__all__ = [
    "CKPT_FILENAME",
    "CONFIG_FILENAME",
    "HEAD_ONLY",
    "FinetuneConfig",
    "FinetuneReport",
    "PerCropReport",
    "TrunkFeatures",
    "apply_trainable_prefixes",
    "cache_trunk",
    "crop_checkpoint_dir",
    "finetune",
    "finetune_per_crop",
    "pinball_loss",
    "save_checkpoint",
    "set_train_mode",
    "target_scales",
]
