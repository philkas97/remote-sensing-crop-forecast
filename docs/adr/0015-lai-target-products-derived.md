# ADR-0015: LAI stays the target; what people decide with is derived and scored on its own

Status: accepted — 2026-12-13 (v3 practical package, Q1). The productivity index failed
its test and is not shipped (`docs/research/v3-experiments.md`, T10).

## Context

The forecaster predicts the leaf area index of a field on each 5-day step to the end of
its crop's season (ADR-0004). Farmers and agricultural institutions do not decide by
an LAI value. They decide by dates (when the stand peaks, ripens, is harvested), by
whether a field runs worse than expected and since when, and by whether the season is
good or bad. Two ways out were considered:

- **Change the target**, to FAPAR (closer to productivity, but retrieved by the same
  network) or to yield. Yield exists only per crop, Bundesland and year (`CONTEXT.md`,
  `docs/research/yield-target.md`), so a field-level yield target cannot be trained.
- **Keep LAI and derive products from the forecast.** LAI is physical, saturates
  least, and is observed every few days, so the forecast itself stays checkable.

## Decision

LAI stays the forecast target. Products are derived from the forecast fan and the
observed series in one place, the **field outlook**:

- crop dates (peak, maturity, harvest);
- the departure alert;
- a relative productivity index, shipped only after it passes a test against the
  official yields that is fixed before it is computed.

Each product has its own metric and its own thresholds. Those thresholds are set on
the fit seasons. The API, the weekly precompute and the backtest all go through the
field outlook.

## Consequences

A product can fail without the forecast failing, and the other way round, so both are
reported. A product cannot be shown without its metric. A later wish for "a yield
forecast" goes through the productivity index and its test, not through a new target.
