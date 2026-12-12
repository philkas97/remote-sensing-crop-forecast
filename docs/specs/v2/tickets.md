# Tickets: Release v2.0.0

Spec: [spec.md](spec.md). Status: `todo`, `doing`, `done`, `blocked`. "Blocked by" lists the
tickets that must be done first. One commit per ticket on `release/v2`, test first where
there is code.

| # | Ticket | Blocked by | Status |
|---|---|---|---|
| T1 | Integrate the existing work | — | done |
| T2 | Data refresh: v1 model on the refetched data, then 2022 in the fit | — | done |
| T3 | Optional feature groups in the correction | T1 | done |
| T4 | EC46 for 2026 and the extra fields | — | done for the 2026 runs; extra fields (tmax, land) still downloading |
| T5 | `weather_outlook` feature group | T3, T4 | done (not shipped; full run with 2026: +0.8 %, fails the rule) |
| T6 | `phenology` feature group, per crop | T3 | done (not shipped) |
| T7 | Per-crop correction hyperparameters | T3 | done (not shipped) |
| T8 | Extra sites in the backtest | T2, collection | done (shipped) |
| T9 | Experiments: soil moisture, analog years, site error memory, band calibration | T3 | done: analog years, band per lead (not shipped); soil moisture, error memory deferred |
| T10 | Experiment: per-crop TiRex-2 fine-tune | T1 | deferred (ADR-0012) |
| T11 | `docs/research/v2-experiments.md`, README, ADRs | T2, T5–T10 | done |
| T12 | Ship: model, results, figures, CHANGELOG, 2.0.0, tag | T11 | doing |

## T1 — Integrate the existing work

Bring onto `release/v2`, one commit per source:
- `poc/austria-s2s`: `sources/s2s.py`, `sources/subseasonal.py`, `subseasonal.py`,
  `subseasonal_calibration.py`, the `subseasonal_*` and `s2s_fetch` scripts, tests,
  ADR-0009, `docs/research/subseasonal-austria.md` and its CSVs, the config/pyproject
  changes (`s2s` extra).
- `farm-remote-sensing`: the Sentinel-2 transient-read fix and its test; the
  harmonization results; `build_sites.py` options used by the refetch (`--fill-2022`,
  `--refetch`, `--bands`) if not on main.
- `v2/weather-outlook`: `forecast/phenology.py` and its test; the oracle, embedding and
  phenology scripts moved to `scripts/experiments/`; `docs/research/v2-weather-outlook.md`.
- `main`: `docs/research/seasonal-weather.md`.

Accept: full non-network test suite, ruff and mypy pass.

## T2 — Data refresh

Run A: v1 settings on the refetched `data/sites` + `data/wheat`. Run B: the same with 2022
as a fit season. Report A against the v1 tables (reproduction), B against A paired per
crop (non-inferiority). Accept: both tables in `v2-experiments.md`; B ships if not
significantly worse.

## T3 — Optional feature groups

`correction.py`: a registry of feature groups, each a function
`(window, crop) -> dict[str, float]` with its column names. `TreeEnsemble` / the season
model file record the groups; prediction computes them; a model file without the field
is a v1 model. `crop_backtest.py --features …`. Tests first: v1 model round-trips and
predicts identically; a group's columns appear in order; unknown group is an error.

## T4 — EC46 data

Fetch the 2026 real-time runs (months 3–8, t2m+tp, then tmax/land) after the running
extra-field job. Accept: archive covers every origin of the fit and test seasons.

## T5 — `weather_outlook`

For a site and origin: the latest EC46 run at or before the origin, `blend40`-calibrated
(weights and bias from other years), bilinear to the site; weekly tm and rr anomalies
and heat-day probability for weeks 1–6, plus horizon means over the weeks the step
falls into. Cache per run. Tests: interpolation, run selection, NaN past day 46, no year
leakage. Experiment: backtest with the group on; ship rule.

## T6 — `phenology`

Wang-Engel development rate with cardinal temperatures per crop from the literature
(cited in code), vernalisation days for winter crops, development anomaly against the
site's own normal (`dev_anom` was wheat-only and failed: −0.5 % [−1.0, −0.1]). Tests on
known curves. Experiment: backtest with the group on; ship rule.

## T7 — Per-crop hyperparameters

Tune `max_leaf_nodes`, `min_samples_leaf`, `learning_rate` per crop with
leave-one-year-out on the fit seasons only; pooled crops with too few rows keep the
global set. Experiment against global settings; ship rule.

## T8 — Extra sites

Add `data/extra_*` to `crop_backtest.py --sites` once the collection is done; map their
SNAR codes to the crop calendars. Report v1 sites and all sites separately.

## T9 — Small experiments (at most one evening each)

1. Soil moisture at the origin: EC46 day-0 soil moisture (land fields) as an anomaly.
2. Analog years: the k past seasons with the closest weather to date as a forecast and
   as a feature.
3. Site error memory: the field's own forecast errors in earlier seasons (the existing
   `memory` is the departure from the calendar, not the error).
4. Band calibration: quantile calibration of the 10–90 % band per crop and lead.

Each: a feature group or option, a backtest, a row in `v2-experiments.md`.

## T10 — Per-crop TiRex-2 fine-tune

`finetune.py --per-crop` on the fit seasons; residual TiRex-2 fans in the correction
from the per-crop heads. GPU, weekend. Ship rule.

## T11 — Documentation

`docs/research/v2-experiments.md`: every experiment since v1 (weather oracle, `dev_anom`,
AlphaEarth embeddings, sub-seasonal steps 1–5 incl. GBM, EMOS, multi-model, reforecasts,
T2, T5–T10). README: results, "What else was tried", sub-seasonal section. One ADR per
decision (feature groups; EC46 as a covariate; data additions).

## T12 — Ship

Refit and write `crop_season_model.json` with the groups that passed; regenerate
`docs/results/*.csv` and figures; CHANGELOG; version 2.0.0; local tag `v2.0.0`. Code
review against `main`, PR body. Push only when the user says so.
