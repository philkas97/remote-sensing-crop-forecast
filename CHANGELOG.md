# Changelog

## 2.0.0 — 2026-12-14

The season forecaster is 4.8 % [3.6, 5.9] more accurate than v1 on the same held-out
forecasts (CRPS 5.0 % [3.9, 6.0]), better in each test season 2024, 2025 and 2026, and
no crop is significantly worse. Against the anchored crop calendar it now gains 16 %
[15, 17] on 3416 forecasts (v1: 13 % on 1994).

### Shipped

- **2022 in the fit.** Sentinel-2 Collection 1 has no 2022; it is filled from
  `sentinel-2-l2a` with the offset flagged per item and the view angles from
  Collection 1 (`build_sites.py collect --fill-2022`; LAI agrees to 0.02 on 1217 pairs,
  `docs/results/harmonization.csv`).
- **168 more fields** for legumes, oilseeds, root crops and spring cereals
  (`data/extra_*`, planned by `scripts/plan_collection.py`).
- **A 13th crop: peas and field beans**, with its own calendar.
- **Sentinel-2 reads:** a network error while reading a scene is no longer cached as
  "no pixel" (`TransientReadError`); 7465 lost entries in the v1 data were re-read.
- **Weekly weather outlook (research module):** `subseasonal`, `sources/s2s.py`,
  `subseasonal_calibration.py` and `scripts/subseasonal_*.py` — EC46, S2S multi-model
  and reforecasts for nine Austrian regions, scored against SPARTACUS
  (`docs/research/subseasonal-austria.md`, ADR-0009). The ECMWF archive needs a free
  ECDS account (extra `s2s`).

### Opt-in, off in the shipped model

Each failed the shipping rule (ADR-0006, ADR-0012) and ships as code:

- Optional feature groups for the correction (ADR-0010), chosen with
  `crop_backtest.py --features …`:
  - `phenology`: thermal time per crop (Wang–Engel), vernalisation;
  - `weather_outlook`: the EC46 outlook at the site (ADR-0011,
    `scripts/ec46_outlook_table.py`);
  - `field_analog`: the field's own earlier seasons of the same crop.
- `--per-crop`: trees and settings per crop, each crop free to drop the groups.
- `--band-by-lead`: the band scaled per crop and lead time.
- A model file without groups loads and predicts as in v1; one with groups records
  them and computes them at prediction.

### Tried and rejected

All with numbers in `docs/research/v2-experiments.md` and the README's
"What else was tried":

- perfect weather over the horizon (oracle): +4.2 %, an upper bound;
- the season's development lead over the wheat calendar (`dev_anom`): −0.5 %;
- AlphaEarth satellite embeddings: −0.5 % to +0.1 %;
- in the weekly outlook: gradient boosting on observations, EMOS, a multi-model mix,
  calibration on reforecasts — all below `blend40`.

### Not done

- Soil moisture at the forecast date (EC46 land fields still downloading).
- A TiRex-2 fine-tune per crop.
- Site memory of past forecast errors as its own feature (the field's past departures
  from its calendars are already features).

## v1 — 2026-12-01 (package version 0.1.0, commit a2e8971)

First release: season forecasts of crop canopies in Austria for twelve crops,
13 % [11, 14] better than the anchored crop calendar on 1994 held-out forecasts.
