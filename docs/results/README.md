# Results

Written by `scripts/crop_backtest.py`; do not edit by hand. Scores are on the
2024–2026 seasons, with everything fitted on 2019–2023. Target: LAI.

| File | Content |
|---|---|
| `crop_season_summary.csv` | Mean MAE, CRPS and 80 % coverage per crop (`crop_key`), forecast date (`label`) and model; `n` forecasts each |
| `crop_season_paired.csv` | The season forecaster against each reference on the same forecasts: `gain_pct` with its 95 % bootstrap interval (`ci_low_pct`, `ci_high_pct`) |
| `crop_season_fit.csv` | Per crop: curves the calendar was fitted on, fit and test windows (test: every date, the new fields included), anchoring timescale |
| `crop_season_all_origins.csv` | The season forecaster against each reference (`vs`) on every 5-day forecast date: pooled, per season and per crop, with a bootstrap over field-seasons |
| `crop_season_new_fields.csv` | The same on the fields v3 added to the fit (`--extra-sites`); they are in none of the other tables |

Event labels (v3, ticket T5), from `scripts/event_labels.py`:

| File | Content |
|---|---|
| `event_label_sample.csv` | The field-seasons to label: seeded draw, even over crop groups (`sample`) |
| `event_labels.csv` | Hand labels, one row per event (`type`, `date`, `confidence`, `labeller`, `labelled_on`, `note`); a field-season without an event has one `none` row. Written by hand or from the labelling page, read by `forecast/event_labels.py` |
| `event_labels_spotcheck.csv` | The 30 field-seasons drawn for the user's check, with `verdict` (agree / disagree / unsure) |
| `event_labels_report.md` | Counts per crop group and type, how the labels were read, the spot-check list (`report`) |

Models: `crop_season` (the shipped forecaster), `climatology_anchored`,
`climatology`, `tirex2` (zero-shot, raw curve), `tirex2-resid` (zero-shot on the
calendar residual), `last_value` (persistence), `context_mean`, `double_logistic`,
`linear_trend`.
