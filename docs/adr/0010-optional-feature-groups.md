# ADR-0010: Optional feature groups for the correction

Status: accepted — 2026-12-11 (release v2)

## Context

v2 tries several new inputs for the correction trees: a calibrated EC46 outlook,
per-crop phenology, soil moisture, analog years. ADR-0006 lets an input into the
shipped model only when it wins in the honest backtest, and the user wants the ones
that lose kept in the release as runnable code, not deleted. Until now the feature
list was one fixed tuple (`correction.FEATURES`), and a model file fitted on any other
list was refused, so every experiment lived in a script of its own with its own copy
of the row building (`scripts/experiments/v2_weather_oracle.py`, `v3_phenology.py`).

## Decision

- `FEATURES` stays the v1 list. A **feature group** (`correction.FeatureGroup`: name,
  columns, `compute(window, crop)`) appends columns after it. Groups are registered by
  name; built-in ones live in `forecast/feature_groups.py`, imported on first use.
- The model file records the groups its trees were fitted with (`"groups"` in the
  correction). Prediction computes exactly those, through the same
  `correction_features` the backtest fits with. A file without `"groups"` is a v1
  model and predicts as before.
- `crop_backtest.py --features GROUP …` fits, scores and ships with groups on.
- A group that fails ADR-0006 stays registered and documented, switched off: the
  shipped model is fitted without it.

## Consequences

- An experiment is one function plus one backtest run, scored by the same harness and
  paired against the same windows as the shipped model.
- A group whose inputs need an account or a large archive (EC46 from the S2S archive,
  ADR-0009) can be evaluated, but shipping it would also need a live source for the
  web app. That is part of its ship decision, not only the score.
