"""The crop adapter on TiRex-2's frozen head (T15), on tiny synthetic data.

A stand-in for TiRex-2's head (`_TinyHead`) keeps these tests offline: the adapter
reads only what the real head reads after the frozen trunk — the stack output, the
instance scaling, the band calibration — so a head of 8 features and patches of 4
steps exercises the same code. The network test at the end pins the adapter path to
the published model's own forecast.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# ruff: noqa: E402 — the imports below need torch, so they follow the skip.

from remote_sensing_crop_forecast.forecast.adapter import (
    AdapterConfig,
    CropAdapter,
    adapted_forecasts,
    fit_adapters,
    head_items,
    select_by_season,
    train_adapter,
)
from remote_sensing_crop_forecast.forecast.finetune import TrunkFeatures
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

CROPS = ("maize", "wheat")
DIM = 8
PATCH = 4


class _TinyHead(torch.nn.Module):  # type: ignore[misc]
    """What `finetune._forward_cached` reads of TiRex-2, at toy size, in eval mode."""

    num_quantiles = 9
    output_patch_size = PATCH
    dropout = 0.0

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.stack_out_norm = torch.nn.LayerNorm(DIM)
        self.output_patch_embedding = torch.nn.Linear(DIM, 9 * PATCH)
        # A published head that forecasts zero with a fixed fan around it.
        with torch.no_grad():
            self.output_patch_embedding.weight.zero_()
            bias = torch.linspace(-0.4, 0.4, 9).repeat_interleave(PATCH)
            self.output_patch_embedding.bias.copy_(bias)
        self.tokenizer = SimpleNamespace(
            output_transform=lambda x, state: torch.reshape(
                x, (x.shape[0], -1, PATCH * state["len"])
            )
        )
        self.scaler = SimpleNamespace(
            re_scale=lambda x, s: x * s[1][:, None] + s[0][:, None],
        )
        self.postprocessor = SimpleNamespace(
            cfg=SimpleNamespace(raw_band_exponent=0.5, raw_band_scale=1.0)
        )
        self.eval()


def _trunk(seed: int, crop: int, shift: float, horizon: int = 3) -> TrunkFeatures:
    """One window: random stack output, truth at `shift` from the head's zero median,
    spread about as wide as the head's fan."""
    rng = np.random.default_rng(seed)
    features = torch.from_numpy(rng.normal(size=(1, 1, DIM)).astype(np.float32))
    truth = (shift + rng.normal(0.0, 0.3, size=(1, horizon))).astype(np.float32)
    truth[0, -1] = np.nan  # a cloudy step: never scored
    return TrunkFeatures(
        features=features,
        loc=torch.zeros(1, 1),
        scale=torch.ones(1, 1),
        is_binary=None,
        truth=torch.from_numpy(truth),
        horizon=horizon,
    )


def _items(model: Any, shifts: dict[int, float], n: int = 40, seed: int = 0) -> list[Any]:
    """`n` windows per crop index, each crop's truth at its own shift."""
    trunk, crops = [], []
    for crop, shift in shifts.items():
        for k in range(n):
            trunk.append(_trunk(seed + 1000 * crop + k, crop, shift))
            crops.append(crop)
    return head_items(model, trunk, crops)


def test_an_untrained_adapter_leaves_the_published_forecast_unchanged():
    model = _TinyHead()
    items = _items(model, {0: 1.0, 1: -1.0}, n=3)
    adapter = CropAdapter(CROPS, DIM, 9 * PATCH, hidden=16)

    out = adapted_forecasts(model, adapter, items)

    expected = np.linspace(-0.4, 0.4, 9)
    for forecast in out:
        assert forecast.shape == (1, 9, 3)
        np.testing.assert_allclose(forecast[0, :, 0].detach().numpy(), expected, atol=1e-6)


def _median(model: Any, adapter: CropAdapter, items: list[Any]) -> float:
    with torch.no_grad():
        out = adapted_forecasts(model, adapter, items)
    return float(np.mean([f[0, MEDIAN_INDEX, :2].numpy() for f in out]))


def test_training_learns_each_crops_own_departure_through_the_crop_input():
    """One adapter for both crops: the crop input is what lets it move maize up and
    wheat down at once, when the stack output alone does not tell them apart."""
    model = _TinyHead()
    items = _items(model, {0: 1.0, 1: -1.0})
    config = AdapterConfig(hidden=16, learning_rate=1e-2, batch_size=16)

    adapter, curve = train_adapter(model, items, CROPS, config, epochs=30)

    assert curve.train[-1] < 0.5 * curve.train[0]
    maize = [item for item in items if item.crop == 0]
    wheat = [item for item in items if item.crop == 1]
    assert _median(model, adapter, maize) == pytest.approx(1.0, abs=0.2)
    assert _median(model, adapter, wheat) == pytest.approx(-1.0, abs=0.2)
    # The frozen head itself did not move.
    assert float(model.output_patch_embedding.weight.detach().abs().sum()) == 0.0


def test_the_adapter_round_trips_through_plain_lists():
    model = _TinyHead()
    items = _items(model, {0: 1.0, 1: -1.0}, n=8)
    adapter, _ = train_adapter(model, items, CROPS, AdapterConfig(hidden=8), epochs=2)

    payload = adapter.to_dict()
    loaded = CropAdapter.from_dict(json.loads(json.dumps(payload)))

    assert payload["crops"] == list(CROPS)
    for a, b in zip(
        adapted_forecasts(model, adapter, items),
        adapted_forecasts(model, loaded, items),
        strict=True,
    ):
        np.testing.assert_allclose(a.detach().numpy(), b.detach().numpy(), atol=1e-6)


def test_a_crop_the_adapter_never_saw_is_refused():
    adapter = CropAdapter(CROPS, DIM, 9 * PATCH)
    with pytest.raises(KeyError, match="potato"):
        adapter.crop_index("potato")


GRID = (AdapterConfig(hidden=8, learning_rate=1e-2, batch_size=16),)


def test_selection_trains_when_every_held_season_gains():
    model = _TinyHead()
    parts = [_items(model, {0: 1.0}, n=20, seed=s * 100) for s in range(3)]
    flat = [item for part in parts for item in part]
    seasons = [2019 + s for s in range(3) for _ in range(20)]

    selection = select_by_season(model, flat, seasons, CROPS, GRID, max_epochs=6)

    assert selection.epochs > 0
    assert len(selection.table) == 7  # epochs 0..6 of the one candidate


def test_selection_keeps_the_published_head_when_no_held_season_gains():
    """Seasons depart from the calendar in turn up and down: what the other seasons
    teach is wrong for the held one, so zero epochs — the published model — must win."""
    model = _TinyHead()
    shifts = (1.0, -1.0, 1.0, -1.0)
    parts = [_items(model, {0: shift}, n=20, seed=s * 100) for s, shift in enumerate(shifts)]
    flat = [item for part in parts for item in part]
    seasons = [2019 + s for s in range(4) for _ in range(20)]

    selection = select_by_season(model, flat, seasons, CROPS, GRID, max_epochs=6)

    assert selection.epochs == 0


def test_fit_adapters_holds_one_adapter_per_season_and_one_on_all():
    model = _TinyHead()
    parts = [_items(model, {0: 1.0, 1: -1.0}, n=10, seed=s * 100) for s in range(3)]
    flat = [item for part in parts for item in part]
    seasons = [2019 + s for s in range(3) for _ in range(20)]

    fitted = fit_adapters(model, flat, seasons, CROPS, GRID, max_epochs=4)

    assert sorted(fitted.by_held_season) == [2019, 2020, 2021]
    assert fitted.final.crops == CROPS
    assert fitted.selection.to_dict()["epochs"] == fitted.selection.epochs


def _network_window(seed: int, trending: bool) -> Any:
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow

    rng = np.random.default_rng(seed)
    context, horizon = 60, 7
    steps = np.arange(context + horizon, dtype=float)
    values = (0.05 * steps if trending else np.sin(steps / 6.0)) + rng.normal(0, 0.1, steps.size)
    observed = (rng.random(context) > 0.3).astype(float)
    return ForecastWindow(
        target_context=values[None, :context],
        target_horizon=values[None, context:],
        past_context=observed[None, :],
        future_full=None,
        target_names=("lai",),
        timestamps=pd.date_range("2024-01-01", periods=context + horizon, freq="5D"),
        observed_context=observed,
        observed_horizon=np.ones(horizon),
        latitude=48.0,
        longitude=16.0,
        past_covariate_names=("observed",),
    )


@pytest.mark.network
def test_an_untrained_adapter_forecasts_what_the_published_tirex_does():
    """The adapter path reaches around `TiRex2.forecast` (ADR-0008). Untrained, it must
    give the forecast the season model has always used — test-time differencing on,
    which the adapter path cannot run, so a trending context goes to the published
    path as it is."""
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    tirex = TiRexForecaster()
    windows = [_network_window(seed, trending=seed % 2 == 1) for seed in range(4)]
    payload = CropAdapter(CROPS, 512, 288, hidden=8).to_dict()

    ours = tirex.adapted(payload, "wheat").predict_batch(windows)
    theirs = tirex.predict_batch(windows)

    for mine, published in zip(ours, theirs, strict=True):
        assert mine.shape == (1, 9, 7)
        np.testing.assert_allclose(mine, published, rtol=1e-4, atol=1e-4)
