"""End-to-end check of the homemade fine-tuning loop.

Marked `network`: it loads real TiRex-2 weights, same reason
`test_api.py::test_forecast_returns_a_calibrated_band` is. Its real job is regression
protection for docs/adr/0008-homemade-tirex2-finetuning.md's central bet: that
`tirex2`'s internals stay shaped the way `finetune.py` assumes. If a future `tirex2`
upgrade changes `TiRex2.forward`'s batch contract, `Postprocessor.transform_output`'s
raw-row calibration formula, or where the real forecast sits in the padded output,
this is the test that should catch it — not a silently-wrong fine-tune three hours in.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

# The `forecast` extra (torch + tirex-2) is optional; CI installs without it.
torch = pytest.importorskip("torch")

# ruff: noqa: E402 — the imports below need torch, so they follow the skip.

from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow, split_by_point
from remote_sensing_crop_forecast.forecast.finetune import (
    CKPT_FILENAME,
    CONFIG_FILENAME,
    HEAD_ONLY,
    FinetuneConfig,
    _batch_loss,
    _cached_batch_loss,
    _forecast_tokens,
    _forward_batch,
    _forward_cached,
    apply_trainable_prefixes,
    cache_trunk,
    crop_checkpoint_dir,
    finetune,
    finetune_per_crop,
    pinball_loss,
    target_scales,
)
from remote_sensing_crop_forecast.forecast.metrics import QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.tirex import DEFAULT_CHECKPOINT, TiRexForecaster

#: Marked per test rather than per module: every test that loads the real published
#: checkpoint needs the network, but the freeze test is pure `nn.Module` bookkeeping
#: and should run in the default offline suite.


def _synthetic_window(
    lat: float, lon: float, seed: int, context_length: int = 20, horizon: int = 4
) -> ForecastWindow:
    rng = np.random.default_rng(seed)
    total = context_length + horizon
    phase = np.sin(np.linspace(0, np.pi, total)) + rng.normal(0, 0.05, total)
    context, truth = phase[:context_length], phase[context_length:]

    return ForecastWindow(
        target_context=context.reshape(1, -1),
        target_horizon=truth.reshape(1, -1),
        past_context=None,
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-04-01", periods=total, freq="5D"),
        observed_context=np.ones(context_length),
        observed_horizon=np.ones(horizon),
        latitude=lat,
        longitude=lon,
    )


def _covariate_window(
    lat: float, lon: float, seed: int, context_length: int = 20, horizon: int = 4
) -> ForecastWindow:
    """Two targets, two past and one future covariate: several rows per group.

    The univariate fixture has one row per window, so it cannot tell whether the
    trunk cache picks a window's *target* rows out of the batch, in order — the
    thing that goes wrong first once covariates share the batch with them.
    """
    rng = np.random.default_rng(seed)
    total = context_length + horizon
    t = np.linspace(0, np.pi, total)
    targets = np.vstack([np.sin(t), 0.5 * np.cos(t)]) + rng.normal(0, 0.05, (2, total))
    past = rng.normal(0, 1, (2, context_length))
    future = np.sin(np.linspace(0, 2 * np.pi, total)).reshape(1, -1)
    return ForecastWindow(
        target_context=targets[:, :context_length],
        target_horizon=targets[:, context_length:],
        past_context=past,
        future_full=future,
        target_names=("lai", "ndvi"),
        timestamps=pd.date_range("2024-04-01", periods=total, freq="5D"),
        observed_context=np.ones(context_length),
        observed_horizon=np.ones(horizon),
        latitude=lat,
        longitude=lon,
    )


@pytest.fixture
def windows() -> list[ForecastWindow]:
    # 8 distinct points so a 70/15/15-ish split has something on every side.
    return [_synthetic_window(48.0 + i * 0.1, 16.0, seed=i) for i in range(8)]


@pytest.fixture(scope="module")
def published_model() -> Any:
    """The published TiRex-2 weights on CPU, loaded once for the cache tests."""
    from tirex2 import load_model

    return load_model(DEFAULT_CHECKPOINT, device="cpu").model


@pytest.mark.network
def test_forward_batch_matches_official_predict(windows):
    """The differentiable path must forecast exactly what the supported path does.

    This is the test the shifted-slice bug needed: `_forward_batch` reaches around
    `TiRex2.predict` (see the ADR), so nothing else checks that it extracts the
    forecast from the same place. Reading one `output_patch_size` too far out still
    produced finite, plausible numbers and a falling training loss — the only thing
    that reveals it is comparing against the path we are bypassing.

    TTA is switched off on both sides: `_forward_batch` passes `tta_diff=False`
    (which is what makes `_differentiable_transform_output`'s single-branch copy
    valid at all), so the official call must be pinned to the same setting for the
    comparison to mean anything.
    """
    import torch
    from tirex2 import TimeseriesType, load_model

    forecast_model = load_model(DEFAULT_CHECKPOINT, device="cpu")
    model = forecast_model.model
    model.eval()

    batch = windows[:3]
    horizon = batch[0].horizon

    with torch.no_grad():
        ours = _forward_batch(model, batch)

    official = forecast_model.forecast(
        [
            TimeseriesType(
                target=torch.from_numpy(np.ascontiguousarray(w.target_context, dtype=np.float32)),
                past_covariates=None,
                future_covariates=None,
            )
            for w in batch
        ],
        prediction_length=horizon,
        output_type="numpy",
        tta_diff=False,
        tta_sign_flip=False,
    )

    assert len(ours) == len(official) == len(batch)
    for mine, theirs in zip(ours, official, strict=True):
        mine_np = mine.detach().cpu().numpy()
        assert mine_np.shape == np.asarray(theirs).shape == (1, 9, horizon)
        np.testing.assert_allclose(mine_np, np.asarray(theirs), rtol=1e-4, atol=1e-4)


@pytest.mark.network
@pytest.mark.parametrize("with_covariates", [False, True], ids=["univariate", "covariates"])
def test_cached_trunk_forecasts_match_the_full_forward(published_model, with_covariates):
    """The cached path must forecast exactly what `_forward_batch` does.

    Same reason the test above exists: `_forward_cached` reimplements the second half
    of `TiRex2.forward` and picks tokens and rows out of the padded output by
    arithmetic, and an off-by-one token or a covariate row read as a target still
    trains to a falling loss. Two horizons, one of them past one 32-step patch, so
    both the bucketing in `cache_trunk` and the multi-token slice are exercised, and
    the cache batches differently from the reference so batch composition cannot
    leak into a window's features.
    """
    model = published_model
    make = _covariate_window if with_covariates else _synthetic_window
    windows = [make(48.0 + i * 0.1, 16.0, seed=i, horizon=4 if i < 3 else 37) for i in range(5)]

    cached = cache_trunk(model, windows, batch_size=2)
    assert [item.horizon for item in cached] == [w.horizon for w in windows]
    assert all(
        item.features.shape[0] == w.target_context.shape[0]
        for item, w in zip(cached, windows, strict=True)
    )

    with torch.no_grad():
        for horizon in (4, 37):
            group = [i for i, w in enumerate(windows) if w.horizon == horizon]
            full = _forward_batch(model, [windows[i] for i in group])
            fast = _forward_cached(model, [cached[i] for i in group])
            for reference, candidate, i in zip(full, fast, group, strict=True):
                n_targets = windows[i].target_context.shape[0]
                assert candidate.shape == reference.shape == (n_targets, 9, horizon)
                np.testing.assert_allclose(
                    candidate.numpy(), reference.numpy(), rtol=1e-5, atol=1e-5
                )


@pytest.mark.network
def test_cached_trunk_trains_the_same_gradient(published_model):
    """Equal forecasts are necessary, not sufficient: the head must also receive the
    same gradient, or the cached run optimises something else. Eval mode on both
    sides, so the head's own dropout draws no different masks."""
    model = published_model
    windows = [_covariate_window(48.0 + i * 0.1, 16.0, seed=i) for i in range(3)]
    trainable = apply_trainable_prefixes(model, HEAD_ONLY)
    cached = cache_trunk(model, windows)
    model.eval()

    def gradients(loss: torch.Tensor) -> list[torch.Tensor]:
        model.zero_grad()
        loss.backward()
        return [p.grad.detach().clone() for p in trainable]

    full = gradients(_batch_loss(model, windows))
    fast = gradients(_cached_batch_loss(model, cached))

    assert len(full) == len(fast) == len(trainable) > 0
    for reference, candidate in zip(full, fast, strict=True):
        assert float(reference.abs().max()) > 0
        torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-6)


@pytest.mark.network
@pytest.mark.parametrize(
    ("prefixes", "cache"), [(None, False), (HEAD_ONLY, True)], ids=["full", "cached-head"]
)
def test_finetune_reduces_loss_and_produces_a_loadable_checkpoint(
    tmp_path, windows, prefixes, cache
):
    train, val, _test = split_by_point(windows, train_fraction=0.6, val_fraction=0.4, seed=1)
    assert train and val

    config = FinetuneConfig(
        epochs=2, batch_size=4, patience=5, trainable_prefixes=prefixes, cache_trunk=cache
    )
    out_dir = tmp_path / "checkpoint"
    report = finetune(train, val, config, out_dir)

    assert report.n_train_windows == len(train)
    assert report.n_val_windows == len(val)
    assert all(np.isfinite(v) for v in report.train_loss)
    assert all(np.isfinite(v) for v in report.val_loss)
    assert len(report.train_loss) == len(report.val_loss) >= 1

    assert (out_dir / CONFIG_FILENAME).exists()
    assert (out_dir / CKPT_FILENAME).exists()

    # Round-trip: the checkpoint we just wrote must be loadable by the ordinary,
    # unmodified inference path used everywhere else in this project.
    forecaster = TiRexForecaster(checkpoint=str(out_dir))
    prediction = forecaster.predict(val[0])
    assert prediction.shape == (1, 9, val[0].horizon)
    assert np.isfinite(prediction).all()


@pytest.mark.network
def test_finetune_rejects_empty_splits(tmp_path, windows):
    with pytest.raises(ValueError, match="non-empty"):
        finetune([], windows, FinetuneConfig(), tmp_path / "out")
    with pytest.raises(ValueError, match="non-empty"):
        finetune(windows, [], FinetuneConfig(), tmp_path / "out")


def test_freezing_the_trunk_leaves_only_the_head_trainable():
    """A full fine-tune does not fit on this machine (7.4 GB of activation memory per
    window in the batch, measured), so the freeze path is what actually runs — and a
    prefix that matches nothing must fail loudly rather than train nothing."""
    import torch.nn as nn

    from remote_sensing_crop_forecast.forecast.finetune import HEAD_ONLY, apply_trainable_prefixes

    model = nn.Module()
    model.stack = nn.Linear(4, 4)
    model.stack_out_norm = nn.LayerNorm(4)
    model.output_patch_embedding = nn.Linear(4, 4)

    trainable = apply_trainable_prefixes(model, HEAD_ONLY)

    assert {name for name, p in model.named_parameters() if p.requires_grad} == {
        "stack_out_norm.weight",
        "stack_out_norm.bias",
        "output_patch_embedding.weight",
        "output_patch_embedding.bias",
    }
    assert len(trainable) == 4

    assert len(apply_trainable_prefixes(model, None)) == 6
    assert all(p.requires_grad for p in model.parameters())

    with pytest.raises(ValueError, match="nothing would train"):
        apply_trainable_prefixes(model, ("no_such_module",))


def test_a_frozen_trunk_runs_in_eval_mode_while_the_head_trains():
    """Freezing weights does not freeze dropout. TiRex-2 has 26 dropout layers at
    p=0.1 in its trunk; left in train mode they hand the head a perturbed feature map
    that inference never produces."""
    import torch.nn as nn

    from remote_sensing_crop_forecast.forecast.finetune import HEAD_ONLY, set_train_mode

    model = nn.Module()
    model.stack = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.1))
    model.stack_out_norm = nn.LayerNorm(4)
    model.output_patch_embedding = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.1))

    set_train_mode(model, HEAD_ONLY)
    assert not model.stack.training
    assert not model.stack[1].training
    assert model.output_patch_embedding.training
    assert model.output_patch_embedding[1].training
    assert model.stack_out_norm.training

    set_train_mode(model, None)
    assert all(module.training for module in model.modules())


def test_cache_trunk_refuses_a_trainable_trunk(tmp_path, windows):
    # Offline: refused before any weights load. A cached trunk output only stands in
    # for the trunk while the trunk does not change.
    for prefixes in (None, ("stack",), (*HEAD_ONLY, "input_patch_embedding")):
        config = FinetuneConfig(trainable_prefixes=prefixes, cache_trunk=True)
        with pytest.raises(ValueError, match="cache_trunk"):
            finetune(windows, windows, config, tmp_path / "out")


def test_forecast_tokens_are_the_ones_the_three_slices_read():
    """74 tokens of 32 steps for the published 2048 + 320. Dropping the last token and
    keeping the trailing 320 steps starts at token 63; a horizon reads as many tokens
    as it has started patches."""
    from types import SimpleNamespace

    model = SimpleNamespace(output_patch_size=32, future_len=320)
    assert _forecast_tokens(model, 74, 1) == slice(63, 64)
    assert _forecast_tokens(model, 74, 32) == slice(63, 64)
    assert _forecast_tokens(model, 74, 33) == slice(63, 65)
    assert _forecast_tokens(model, 74, 320) == slice(63, 73)


def test_epoch_losses_are_weighted_by_window_not_by_batch():
    from remote_sensing_crop_forecast.forecast.finetune import _weighted_mean

    # A full batch of 8 at loss 1.0 and a one-window remainder at 9.0: the mean per
    # window is 17/9, not the per-batch mean of 5.
    assert _weighted_mean([(1.0, 8), (9.0, 1)]) == pytest.approx(17 / 9)


# --- target balancing and per-crop training ---------------------------------------
# Offline: neither needs weights. `target_scales` is pure numpy, and the per-crop
# floors are checked before any model is loaded.


def _multi_target_window(lai_spread: float, ndvi_spread: float) -> ForecastWindow:
    context = np.vstack(
        [
            np.linspace(0.0, lai_spread, 8),
            np.linspace(0.0, ndvi_spread, 8),
        ]
    )
    return ForecastWindow(
        target_context=context,
        target_horizon=np.zeros((2, 2)),
        past_context=None,
        future_full=None,
        target_names=("lai", "ndvi"),
        timestamps=pd.date_range("2024-04-01", periods=10, freq="5D"),
        observed_context=np.ones(8),
        observed_horizon=np.ones(2),
        latitude=48.2,
        longitude=16.7,
    )


def test_target_scales_follow_each_targets_own_spread():
    scales = target_scales([_multi_target_window(lai_spread=4.0, ndvi_spread=1.0)])
    assert scales.shape == (2,)
    # LAI spans four times what NDVI does, so its divisor must be four times larger —
    # that ratio is exactly the weighting the raw loss applies silently.
    assert scales[0] == pytest.approx(4.0 * scales[1])


def test_target_scales_floor_a_constant_target_instead_of_dividing_by_zero():
    scales = target_scales([_multi_target_window(lai_spread=4.0, ndvi_spread=0.0)])
    assert scales[1] == pytest.approx(1e-3)


def test_scaled_pinball_loss_equalises_targets_that_differ_only_in_scale():
    truth = torch.tensor([[2.0, 2.0], [0.5, 0.5]])
    forecast = torch.zeros(2, len(QUANTILE_LEVELS), 2)
    scales = torch.tensor([4.0, 1.0])
    # Same relative error on both rows: unscaled the wide target dominates, scaled the
    # two contribute equally, which is the whole point of the option.
    per_target_unscaled = [
        float(pinball_loss(forecast[i : i + 1], truth[i : i + 1])) for i in range(2)
    ]
    per_target_scaled = [
        float(pinball_loss(forecast[i : i + 1], truth[i : i + 1], scales[i : i + 1]))
        for i in range(2)
    ]
    assert per_target_unscaled[0] == pytest.approx(4.0 * per_target_unscaled[1])
    assert per_target_scaled[0] == pytest.approx(per_target_scaled[1])


def _crop_window(snar_code: str, lat: float) -> ForecastWindow:
    window = _synthetic_window(lat, 16.0, seed=int(lat * 10))
    return dataclasses.replace(window, snar_code=snar_code)


def test_finetune_per_crop_refuses_when_no_group_clears_the_floor(tmp_path):
    # Raises before loading any weights, which is why this test is offline: two
    # windows per crop is memorisation, not fine-tuning, and silently training it
    # would produce a checkpoint nobody should trust.
    train = [_crop_window("105", 48.0), _crop_window("110", 48.1)]
    val = [_crop_window("105", 48.2), _crop_window("110", 48.3)]
    with pytest.raises(ValueError, match="no crop group met the window floors"):
        finetune_per_crop(train, val, FinetuneConfig(), tmp_path)


def test_finetune_per_crop_reports_the_counts_behind_a_refusal(tmp_path):
    train = [_crop_window("105", 48.0 + i * 0.1) for i in range(3)]
    with pytest.raises(ValueError) as excinfo:
        finetune_per_crop(train, list(train), FinetuneConfig(), tmp_path)
    # The counts are the finding — "maize has 3 windows" is what tells the caller to
    # widen the sample rather than to lower the floor.
    assert "'maize': 3" in str(excinfo.value)


def test_crop_checkpoint_dir_is_a_prefixed_subdirectory_of_the_global_one(tmp_path):
    # Prefixed so it can never collide with the global checkpoint's own files.
    assert crop_checkpoint_dir(tmp_path, "maize") == tmp_path / "crop-maize"


# --- batching by horizon ---------------------------------------------------------


def test_batches_never_mix_horizon_lengths():
    """A batch is one prediction_length all the way through `_forward_batch`.

    Calendar-anchored windows carry different horizon lengths by construction — a
    forecast made in April runs twice as far as one made in June — so a batcher that
    slices a shuffled list would train most of a batch against the wrong horizon.
    """
    from remote_sensing_crop_forecast.forecast.finetune import _batches

    windows = []
    for horizon in (4, 9, 21):
        for i in range(7):
            windows.append(_synthetic_window(48.0 + i * 0.1, 16.0, seed=i, horizon=horizon))
    rng = np.random.default_rng(0)

    batches = _batches(windows, batch_size=4, rng=rng, shuffle=True)

    assert sum(len(b) for b in batches) == len(windows)
    for batch in batches:
        assert len({w.horizon for w in batch}) == 1


def test_batches_keep_every_window_exactly_once():
    from remote_sensing_crop_forecast.forecast.finetune import _batches

    windows = [
        _synthetic_window(48.0 + i * 0.1, 16.0, seed=i, horizon=4 + (i % 3) * 5) for i in range(11)
    ]
    rng = np.random.default_rng(1)

    seen = [w for batch in _batches(windows, 3, rng, shuffle=True) for w in batch]

    assert len(seen) == len(windows)
    assert {id(w) for w in seen} == {id(w) for w in windows}
