# Spec: Release v2.0.0

Status: agreed 2026-12-11 (grilled, Q1–Q12). Branch `release/v2`. Tickets: [tickets.md](tickets.md).

## Problem

Since `main` a2e8971 (2026-12-01) the work has spread over four worktrees, none of it
committed: a sub-seasonal weather PoC with a calibrated EC46 outlook (`poc/austria-s2s`),
a weather oracle and two rejected crop-model ideas (`v2/weather-outlook`), a Sentinel-2
cache bug fix with a full data refetch that fills 2022 (`farm-remote-sensing`), and 172
extra sites still downloading. The shipped season model has not changed, and nothing
the experiments found, positive or negative, is visible in the README.

## Goal

Ship v2.0.0: the best season model the honest backtest supports, the sub-seasonal
outlook as a module, and every experiment, including the rejected ones, documented and
reproducible. The four goals the user set:

1. weather forecasts in the model;
2. crop-specific models and parameters in the model;
3. additional data;
4. more experiments and other approaches; rejected ones documented (incl. satellite
   embeddings).

## Rules (decided)

- **Evaluation protocol: ADR-0006, unchanged.** Fit 2019–2023, test 2024–2026,
  paired bootstrap per crop and origin against the shipped v1 model and the baselines.
  2022 joins the fit seasons only.
- **Ship rule for features and methods:** a significant gain (paired 95 % CI above 0)
  on the test seasons, pooled over crops, and no crop significantly worse.
- **Ship rule for data** (2022 in the fit, the extra sites): not significantly worse.
- **What fails the rule ships anyway, switched off:** as an optional feature group of
  the correction (default off, named in the model file when on), plus a row in
  `docs/research/v2-experiments.md`.
- The v1 comparison is reported on the v1 sites; the extra sites are scored for their
  own crops.
- Compute only in evenings and at weekends, with `nice`. Downloads any time.

## Scope

### In

| Area | What |
|---|---|
| Data | Refetched `data/sites` + `data/wheat` (2022 filled, poisoned cache entries re-read); 2022 as a fit season; the extra sites (legume, oilseed, root crop, spring cereal); EC46 extra fields (Tmax/Tmin, soil moisture) |
| Weather forecast | `blend40`-calibrated EC46 weekly anomalies at any site and origin (tm, rr, heat days; weeks 1–6) as the correction feature group `weather_outlook` |
| Crop-specific | Per-crop phenology (Wang-Engel with literature cardinal temperatures, vernalisation for winter crops) as feature group `phenology`; per-crop correction hyperparameters |
| Experiments | Per-crop TiRex-2 fine-tune; soil moisture at the origin (EC46 day-0 analysis, ERA5-Land only if that is not enough); analog years; site memory of past forecast errors; quantile calibration of the band |
| Module | `subseasonal` from `poc/austria-s2s` (sources, calibration, scripts, ADR-0009, research doc) |
| Fixes | Sentinel-2 transient read errors no longer cached as "no pixel" (with test) |
| Docs | `docs/research/v2-experiments.md` (one row per experiment); README results and "What else was tried"; CHANGELOG; ADRs for each decision; experiment scripts runnable under `scripts/experiments/` |
| Release | version 2.0.0, local tag `v2.0.0` |

### Out

- AI Weather Quest (`poc/aiwq`): stays its own branch.
- Benchmarks (CY-Bench etc.): own branch `poc/benchmarks`, research first.
- Pushing, the GitHub release, issues: only when the user says so (`gh` is not installed;
  spec and tickets live here until then).

## Design

- **Optional feature groups.** `correction.FEATURES` stays the v1 base set. A feature
  group (`weather_outlook`, `phenology`, `soil_moisture`, `analogs`, …) adds columns
  computed by one function `(window, crop, origin) -> dict[str, float]`. The model file
  lists the groups it was fitted with; prediction computes exactly those, so a v1 model
  file still loads and predicts unchanged. `crop_backtest.py --features GROUP …` picks
  them.
- **EC46 at a site.** The S2S archive is on a 1.5° grid around Austria (3 × 7 points).
  A site takes the bilinear interpolation of the calibrated anomalies; the forecast at
  an origin is the latest run at or before it (Monday/Thursday runs). Weeks past day 46
  are NaN. Fit seasons 2019–2023 and test 2024–2026 need the archive through 2026; it
  currently ends 2025-12, so 2026 runs must be fetched.
- **Calibration without leakage.** `blend40` weights and the bias correction are fitted
  on years other than the scored season, as in the PoC.
- **Layering** (AGENTS.md): HTTP only in `sources/s2s.py`; anomalies and calibration in
  `subseasonal_calibration.py`; feature computation in `forecast/`.

## Acceptance criteria

1. `crop_backtest.py` on the refreshed data reproduces the v1 tables within noise, and
   the 2022-in-fit run is reported against it (non-inferiority).
2. Every feature group and experiment has one row in `docs/research/v2-experiments.md`
   with setup, pooled and per-crop gain with 95 % CI, verdict and the command that
   reproduces it.
3. The shipped `crop_season_model.json`, `docs/results/*.csv` and the README results
   agree (AGENTS.md).
4. `uv run pytest -m "not network"`, `ruff` and `mypy src` pass.
5. A v1 model file still loads and predicts identically.
6. CHANGELOG lists what shipped, what is opt-in, and what was rejected.
