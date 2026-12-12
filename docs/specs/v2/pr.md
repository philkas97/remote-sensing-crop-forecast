## Summary

Release 2.0.0. The season forecaster is unchanged in its features. It is fitted on more data: the 2022 season, 168 more fields, and peas and field beans as a 13th crop. Every new input that was tried ships switched off, with its result.

```diff
 season forecaster = anchored crop calendar + correction trees (43 features)
-  fit seasons 2019 2020 2021 2023           ~320 fields, 12 crops
+  fit seasons 2019 2020 2021 2022 2023      479 fields, 13 crops (+ peas & field beans)
+  optional feature groups, off in the shipped model (ADR-0010, ADR-0012):
+    phenology        Wang-Engel thermal time per crop, vernalisation
+    weather_outlook  EC46 anomalies at the site (ADR-0011)
+    field_analog     the field's own earlier seasons of the same crop
+  --per-crop  --band-by-lead                 methods, off
```

```text
src/remote_sensing_crop_forecast/
├── models.py                  + EC46Run, EnsembleDaily
├── sources/s2s.py             + ECMWF S2S archive (free ECDS account, ADR-0009)
├── sources/subseasonal.py     + EC46 today via Open-Meteo
├── sources/sentinel2.py       ~ a failed read is no longer cached as "no pixel"
├── subseasonal*.py            + weekly outlook for 9 regions (research module)
├── forecast/feature_groups.py + the three groups
├── forecast/outlook.py        + EC46 runs as a table, anomalies at a site
├── forecast/correction.py     ~ groups, per-crop trees, band per lead
├── forecast/season_model.py   ~ correction_for(crop), per-step band
└── api/app.py, cli.py         ~ fetch the covariates the model's groups read
```

The ship rule was written before the runs (`docs/specs/v2/spec.md`). A feature or method ships only with a significant pooled gain and no crop significantly worse. Data ships if it is not significantly worse. All runs and verdicts are in `docs/research/v2-experiments.md`.

## Evidence

- **Before (v1, run A):** MAE 0.730 on the 2021 held-out forecasts of the v1 sites (2024–2026).
  **After (v2, run `extra`):** MAE 0.695 on the same forecasts. That is **+4.8 % [3.6, 5.9]** and CRPS +5.0 % [3.9, 6.0]. Each season is better on its own: 2024 +6.3 %, 2025 +2.6 %, 2026 +7.1 %. No crop is significantly worse. Pooled over all 3416 forecasts, v2 is 16 % [15, 17] better than the anchored calendar (v1: 13 %).
- **Before:** a v2-format model file did not exist.
  **After:** `tests/test_forecast_v1_model.py` loads v1's shipped model (main a2e8971, cut to one crop and five trees). Its correction and band are bit-identical to what v1's code computed.
- **Before:** the web app built every window from `SITE_COVARIATES`, so a model with `phenology` would have predicted with NaN temperatures and raised no error.
  **After:** `test_a_located_forecast_fetches_what_the_models_feature_groups_read` fails without the fix and passes with it.
- Every commit passes `pytest -m "not network"` on its own; at the head, 633 tests pass. `ruff` and `mypy src` are clean.
- Network tests (2026-12-12): 23 of 25 pass (SoilGrids timed out once, then passed). The two failures are outside the code: GeoSphere's AROME feed has served no forecast since its run of 2026-11-04; the API returns `"timestamps": []`.
- The outlook table rebuilt after the `EnsembleDaily` refactor is identical to the old one on all 334 runs.

## Merge Danger

**Door:** two-way

The shipped model is a JSON file in the package; reverting restores v1's. The model format only grew: v1 files still load and predict identically. Nothing is migrated or deleted.

**Blast Radius:** forecasts

Every season forecast from the web app and the CLI changes, mostly for the better. Two things to know:

- Soybean, sunflower and winter barley are within noise of v1 (−1.5 % to −0.2 %, none significant).
- Peas and field beans now get a calendar of their own. Before, they fell back to zero-shot TiRex-2. They have only 7 test site-years per date (one date −5 %, n.s.).

The weather outlook was rerun with the 2026 EC46 runs: +0.8 % [0.3, 1.3], 2025 and two crops significantly worse, 2026 no gain. It stays off.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
