# ADR-0006: Backtest protocol — baselines, splits and stratification

Status: accepted — 2026-08-22

## Context

Zero-shot foundation models are easy to evaluate flatteringly. Three traps apply
directly here.

Sliding windows overlap, so a random train/test split places near-duplicates on both
sides. Vegetation series are smooth and strongly autocorrelated, so persistence is a
genuinely strong forecaster and a model reported without it can look good while
adding nothing. And normalisation fitted over a whole window tells the model the
horizon's mean and variance before it predicts them.

## Decision

**Always report baselines.** `last_value`, `context_mean` and `linear_trend` are
scored on identical windows in every run. Deterministic baselines emit the same value
at all nine quantile levels, which correctly scores as maximally overconfident.

**Split by season and point, never at random.** `split_by_season` divides on the year
a window starts in.

**Fit scalers on the context only**, never the horizon.

**Report three metric families.** Point (MAE, RMSE) for magnitude in the target's
own units; MASE for scale-free comparison across targets and against the literature;
pinball loss, CRPS and 80 % interval coverage for whether the uncertainty is honest.
No single family is sufficient — a model can win on MAE while being badly calibrated,
or lose on MAE while being the only one that knows what it does not know.

**Stratify by growth phase.** Every window is labelled `green_up`, `stable`,
`senescence` or `unobserved`, because the aggregate hides a very large effect.

## Consequences

Measured results and their interpretation live in
[docs/research/forecasting.md](../research/forecasting.md); this ADR fixes the
protocol, not the numbers.

The stratification requirement came out of the data. On one senescence window TiRex-2
scored MAE 0.031 against the baseline's 0.182 — a sixfold win — while losing to the
same baseline on the season average. Reporting only the average would have been
true and useless.

Windows whose horizon is entirely cloud-covered cannot be scored. They are kept for
inspection but excluded by `require_scorable`, which biases the evaluation set
towards clearer periods — worth remembering when comparing with studies that
interpolate their ground truth instead.

Two defaults were settled by measurement rather than argument. Normalisation is off,
because TiRex-2 scales internally and our extra pass changed nothing; the machinery
stays because a fine-tuned model may need it. Context interpolation is on, because it
is the largest single lever available (LAI MAE 0.640 to 0.580) even though TiRex-2
accepts NaN natively — at the cost of calibration, with 80 % coverage falling from
0.81 to 0.65.

That trade is worth stating plainly: interpolation makes the model sharper than it is
entitled to be, and only wins because CRPS rewards the sharpness more than it
punishes the miscalibration. A deployment where the interval is the product rather
than the point forecast should turn it off.

Sample size decided one conclusion outright. On 34 windows from 2 points, covariates
appeared to contribute −0.7 % and were written off as noise. On 131 windows from 12
points they contribute −5.2 % on LAI and −3.9 % on NDVI, consistently. The same small
sample also made the model look 2x worse than the Swiss benchmark when the real gap
is 14 %, and made calibration look poor (0.59) when it is fine (0.81). Nothing below
roughly a hundred windows across several regions should be treated as a result here.

## Amendment, 2026-12-20: contexts as of the forecast date, and what the headline includes

**Contexts hold what was known on the forecast date**, truths the whole record
([ADR-0005](0005-reject-atmospheric-spikes-preserve-management-steps.md), amendment). A
test changes and removes every scene after an origin and requires the same context
(`tests/test_forecast_dataset.py`).

**The headline backtest calls the forecaster without the events.** It scores every date of
the season to the calendar's season end, so it includes forecasts the app does not make:
of the 25,151 test forecasts on the fields v2 was scored on, 15.3 % were made after a
detected harvest, for which the app serves no forecast, and 4.2 % after a detected cut,
from which the app restarts and the backtest does not (56 % of the grassland forecasts).
On the three named dates it is 3.8 % and 2.4 % (42 % of grassland). The events are scored
apart, the restart against no restart (ADR-0014, ADR-0016).
