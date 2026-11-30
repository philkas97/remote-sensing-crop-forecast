# ADR-0008: Homemade TiRex-2 fine-tuning against Pro-gated internals

Status: accepted — 2026-08-26 (cost figures corrected 2026-08-30)

## Context

`docs/research/forecasting.md`'s "Nächste Schritte" ranks fine-tuning first: zero-shot
is the floor, not the ceiling, and the closest published comparison (a GRU trained on
20.6M rows) shows what training buys over it. Before writing a training loop, the
`tirex-2` PyPI package (v0.2.1, installed) was checked for one: it has none.

The package's own README states it directly, not as an omission:

> Our pro version extends TiRex-2 with additional capabilities, including: ...
> **Finetuning: models fine-tuned on your data or with different pretraining** ... If
> you are interested in any of these, please contact us at contact@nx-ai.com.

This is a deliberate commercial boundary, not a gap. It shows up in the code as more
than an absent feature: `TiRex2.predict()` is `@torch.no_grad`-decorated, `_predict()`
wraps its call to `self(batch)` in a second, redundant `with torch.no_grad():`, and
`Postprocessor.transform_output()` opens with an unconditional `output.detach().cpu()`
— three independent gradient cuts stacked on the one inference path the package
exposes. Reaching a gradient to the model's parameters means going around all three.

Given that, the user explicitly chose to build a homemade training loop anyway, as a
documented experiment — not a guaranteed win. This ADR records why that is a
reasonable thing to attempt, what going around the gate actually requires, and what
the honest risks are.

## Decision

**Build our own training path in `forecast/finetune.py`, calling `TiRex2.forward()`
directly rather than through `predict()`/`forecast()`.** This is legitimate reuse: the
package is Apache-2.0, `TiRex2` is an ordinary `nn.Module`, and nothing here modifies
the installed package — it calls public methods (`postprocessor.transform_input`,
`model(batch)`) that happen not to be gradient-gated, and reimplements one already-
public, undecorated method (`transform_output`) minus its two `.detach()` calls.

Verified in a feasibility spike before any of `finetune.py` was written:

1. `TiRex2.forward()` itself is not gradient-gated. Calling it directly (bypassing
   `predict()`/`_predict()`) yields a differentiable output.
2. `Postprocessor.transform_input()`, `Scaler.scale()`, and `Tokenizer.input_transform()`
   are not gradient-gated either — only `transform_output()`'s first line is.
3. With `tta_diff=False` passed to `transform_input()` (trend-differencing off), every
   `row_is_diff` comes out `False`, so `transform_output()` never enters its
   diff/integrate branch — only the raw-row band-calibration formula, which is pure
   differentiable tensor arithmetic (`clone`, indexing, an affine rescale from two
   public config values, `raw_band_scale`/`raw_band_exponent`). Dropping that method's
   two `.detach().cpu()` calls and keeping everything else identical reproduces its
   output with `requires_grad=True`.
4. The published checkpoint's `context_len`/`future_len` (2048/320) are fixed
   architecture maxima every window gets padded to internally, not our own window
   sizes. `_predict()` does this padding under `torch.no_grad()`; `finetune.py`
   reproduces it identically outside that context.
5. Extracting the forecast from the raw output is *not* a slice at `context_len`.
   Each output token predicts the patch following it, so the raw tensor is shifted
   forward by one `output_patch_size` (32). `_predict()` undoes that with three
   slices — drop the last token, keep the trailing `future_len`, take
   `prediction_length` — and only then calls `transform_output`. `_forward_batch`
   must do the same, in the same order: the band calibration derives its `t_idx`
   from the tensor's own last dimension, so postprocessing before slicing would
   both read the wrong steps and widen the band over the whole padded sequence.

   This was originally recorded here as a plain `output[..., context_len:]` slice and
   implemented that way. It is corrected because a review measured it: against
   `TiRexForecaster.predict_batch` on the same window the two paths disagreed by up
   to 0.97, and reproducing `_predict()`'s slice order brought the difference to
   exactly 0. `tests/test_forecast_finetune.py::test_forward_batch_matches_official_predict`
   is the regression guard — the old code trained happily against a 32-step-shifted
   target and reported only a falling loss, so nothing short of an equivalence check
   against the supported path would have caught it.

Loss is mean pinball loss over the 9 published quantile levels, matching what
`metrics.evaluate_forecast` scores as CRPS, so training loss and backtest CRPS move
in the same direction by construction.

**Cost, corrected — a full fine-tune does not fit on this machine.** This ADR first
recorded "~4.5s on one window; batching amortises most of that (~9.6s for 16
windows)", and said nothing about memory. Both halves were wrong in the direction
that matters. The first real run was killed by the kernel at 71.7 GB on a 48 GB
machine (`memorystatus: killing largest compressed process python3.14 71697 MB`).
Measured afterwards, one forward+backward step on this CPU (Apple Silicon, no CUDA;
MPS available but untested for training — flashrnn's CPU path is what TiRex-2's own
docs rely on):

| Variant | Batch | Peak RSS | s/window |
|---|---|---|---|
| full (82.5M params) | 1 | 10.6 GB | 8.6 |
| full | 4 | 32.9 GB | 9.6 |
| full | 8 | 35.2 GB | 21.6 |
| head only (1.79M params) | 4 | 1.5 GB | 0.88 |
| head only | 16 | 3.2 GB | 0.69 |

So ~7.4 GB of activation memory *per window in the batch* — batch 16 wants ~120 GB —
and batching buys no speed-up at all for the full variant; past batch 4 it gets
slower under memory pressure. The 9.6s figure was per window, not per batch of 16.
The driver is structural: every window is padded to the checkpoint's `context_len`
2048 + `future_len` 320, so a backward pass carries activations for 2368 steps to
train on a 24+6-step window.

Consequence: on the real split (3590 train windows) a full epoch is ~9.6 h against
~41 min with the stack frozen. `FinetuneConfig.trainable_prefixes` implements the
freeze, and `HEAD_ONLY` (`output_patch_embedding` + `stack_out_norm`) is what
actually runs — which is the lever "Alternatives considered" below already named for
the overfitting risk, arrived at by a different road than expected.

**Split strictly by point** (`dataset.split_by_point`), never by window, for the same
reason `split_by_season` exists: sliding windows from one point overlap and are
strongly correlated, so a model fine-tuned and evaluated with the same point on both
sides of the split looks better than it is.

**Save fine-tuned checkpoints as a local directory** (`model-config.yaml` +
`model.ckpt`, copied/written by `finetune.save_checkpoint`) — the exact shape
`tirex2.load_model()` already accepts from a local path. `TiRexForecaster(checkpoint=
str(out_dir))` then loads a fine-tuned model with zero changes to that class, and the
same `scripts/backtest.py` harness scores it identically to zero-shot.

## Consequences

**Unsupported and upgrade-fragile.** Every technique above depends on the exact
internal shape of `tirex2==0.2.1`'s `postprocessor`, `forward()`'s batch-dict contract,
and the specific branch structure of `transform_output()`. A future `tirex2` release
could change any of these silently — there is no vendor guarantee this keeps working,
and no changelog obligation on their side to warn us. `tests/test_forecast_finetune.py`
(marked `network`, loads real weights) exists specifically to catch that: it runs a
real fine-tune-and-reload round trip and should fail loudly, not silently produce a
wrong gradient, the day an upgrade breaks an assumption here.

**High overfitting risk on a small point sample.** Fine-tuning behind a foundation
model still needs training data whose independent unit is the *point*, not the
window. Before this experiment, cost drove the sample size (12-24 verified points);
`scripts/build_dataset.py collect --stratum history` was run for the 377 already-
sampled `history`-stratum points specifically to give the training split enough
independent point-seasons to move the model without memorising a handful of curves.

**A negative result is a valid result.** This project's own discipline
(docs/research/forecasting.md corrects two earlier over-confident readings, on
covariates and on calibration, once the sample grew) applies here too: if the
fine-tuned checkpoint does not beat zero-shot on the held-out, point-disjoint test
split, that is reported as measured, not hidden or re-run until it looks better.

## Alternatives considered

**Contact NX-AI for Pro / licensed fine-tuning.** The clean path, and still open — but
outside what this session can execute (a business relationship, not a coding task),
and the user chose the homemade experiment now rather than waiting on it.

**Scaffolding only, no real training run.** Lower risk, but produces no number, and
the whole point of the "Nächste Schritte" ranking is that fine-tuning is expected to
matter most — a document describing an untested training loop does not answer that.

**Freeze most layers, fine-tune only the output heads.** Recorded here as the next
lever if a full fine-tune overfitted visibly. It became the *only* lever, for a
reason this ADR did not anticipate: the full fine-tune exceeds the machine's memory
by more than 2x (see the cost table above), so there is no full-fine-tune baseline to
compare against on this hardware. Implemented as `FinetuneConfig.trainable_prefixes`
/ `HEAD_ONLY`; a prefix matching no parameter raises rather than training nothing,
because a run whose loss never moves looks exactly like a fine-tune that did not
help.
