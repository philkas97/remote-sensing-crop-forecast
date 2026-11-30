# Results

Written by `scripts/crop_backtest.py`; do not edit by hand. Scores are on the
2024–2026 seasons, with everything fitted on 2019–2021 and 2023. Target: LAI.

| File | Content |
|---|---|
| `crop_season_summary.csv` | Mean MAE, CRPS and 80 % coverage per crop (`crop_key`), forecast date (`label`) and model; `n` forecasts each |
| `crop_season_paired.csv` | The season forecaster against each reference on the same forecasts: `gain_pct` with its 95 % bootstrap interval (`ci_low_pct`, `ci_high_pct`) |
| `crop_season_fit.csv` | Per crop: curves the calendar was fitted on, fit and test windows, anchoring timescale, the blend weight chosen per forecast date |

Models: `crop_season` (the shipped forecaster), `climatology_anchored`,
`climatology`, `tirex2` (zero-shot, raw curve), `tirex2-resid` (zero-shot on the
calendar residual), `last_value` (persistence), `context_mean`, `double_logistic`,
`linear_trend`.
