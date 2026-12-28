# remote-sensing-crop-forecast — Agent Guide

Remote sensing and growth-curve forecasting for Austrian agriculture, across all crops.
Given **any point in Austria and any date**, the project assembles satellite spectral,
weather, soil and crop-type data into a time series, and forecasts that series forward
with TiRex-2.

## Project state (v3.0.0, not yet released)

1. Data collection — point and whole-field queries over all four data domains. ✅
2. Time-series assembly + vegetation indices and LAI/FAPAR/FCOVER. ✅
3. Forecasting with TiRex-2: zero-shot, fine-tuned, and the **season forecaster for
   every crop** (`forecast/crops.py`, `forecast/season_model.py`,
   `forecast/correction.py`) — the crop calendar anchored at the field, shifted by a
   tree correction learned from TiRex-2's forecasts and the field's earlier seasons. ✅
4. Field explorer: FastAPI backend + MapLibre frontend, forecast and downloads. ✅
5. Weekly weather outlook for Austrian regions (`subseasonal.py`,
   `subseasonal_calibration.py`, `sources/s2s.py`): research, not wired into the
   season model (ADR-0009, ADR-0011). 🔬

v2 fitted the same model on more data (2022, extra sites, 13 crops); every new
feature tried for it ships switched off as a feature group (ADR-0010, ADR-0012). v3
refits it on 203 more fields and puts the field outlook around it: events, crop dates,
the departure alert (off by default, `RSCF_DEPARTURE_ALERT=true` switches it on; ADR-0015,
ADR-0016), and a forecast map of every interior 10 m pixel, the season model run on each
pixel's own curve (ADR-0017).
`docs/research/v2-experiments.md`, `v3-experiments.md` and `pixel-forecast.md` are the
record; a new input ships only by the rules in ADR-0014.

The shipped season model is `src/remote_sensing_crop_forecast/forecast/crop_season_model.json`,
written by `scripts/crop_backtest.py`; regenerate it there, never by hand. Its scores
are `docs/results/*.csv` and the README's results section — keep the three in sync.

Read [docs/research/data-sources.md](docs/research/data-sources.md) before touching
anything under `src/remote_sensing_crop_forecast/sources/`. It records which endpoints were
verified live, the exact parameter names, and the unit/scaling traps for each source.

## Commands

```bash
uv sync --all-extras          # install (creates .venv)
uv run uvicorn remote_sensing_crop_forecast.api.app:app --reload   # explorer backend
cd frontend && npm run dev    # explorer frontend, http://localhost:5173
uv run rscf --help             # CLI
uv run python scripts/warm_cache.py       # pre-fetch points before experimenting
uv run --extra forecast python scripts/precompute_outlooks.py   # weekly: outlooks of config/known_fields.json for the API
uv run python scripts/build_dataset.py sample    # v2: draw point-seasons
uv run python scripts/build_dataset.py collect   # v2: fetch every point's season (hours)
uv run python scripts/build_sites.py sample      # v3: draw sites + their crop rotation
uv run python scripts/build_sites.py collect     # v3: fetch each site's whole span
uv run python scripts/build_sites.py --out-dir data/wheat sample --groups winter_cereal \
    --snar-codes 138 --stratum wheat --reference-years 2025 2026   # v4: one Kulturart
uv run python scripts/rebuild_series.py rebuild sites wheat   # series again from the pixel cache, with the as-of columns, into data/asof
uv run python scripts/drought_index.py weather   # water balance per point, 2018-2026
uv run python scripts/drought_index.py vegetation  # NDMI/NDVI anomaly (Sentinel-2)
uv run python scripts/backtest.py         # TiRex-2 vs baselines
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps  # every crop: fit, score, ship; the shipped run's flags: README, "Reproducing the results"
uv run --extra notebooks python scripts/make_figures.py   # README figures (architecture.svg is hand-drawn)
uv run --extra notebooks python scripts/make_showcase.py   # the README top figure (picked examples) + limitations.png
uv run rscf season --lat .. --lon .. --date 2025-05-15   # season forecast at a point
uv run python scripts/season_backtest.py --residual  # v4: mid-Apr/May/Jun -> 31 July, with climatology
uv run python scripts/season_finetune.py --arm univariate --residual  # TiRex-2 head on the calendar residual
uv run python scripts/build_zones.py screen && uv run python scripts/build_zones.py collect
uv run python scripts/build_pixels.py      # v3: every site's parcel whole at 10 m (hours)
uv run --extra train --extra forecast python scripts/pixel_backtest.py --device mps  # v3: pixel forecasts; inputs: docs/research/pixel-forecast.md
uv run python scripts/zone_backtest.py    # within-field zones: relative, not absolute
uv run python scripts/finetune.py --points data/dataset/points.jsonl  # global; --per-crop for one model per Kulturart
uv run python scripts/validate_yield.py --sites data/sites data/wheat  # rank productivity metrics vs Eurostat
uv run python scripts/evaluate_indices.py # rank indices by saturation
uv run pytest -m "not network"   # unit tests, no external calls
uv run pytest -m network         # live API smoke tests
uv run ruff check --fix . && uv run ruff format .
uv run mypy src
```

`uv` is the package manager. Never call `pip` directly, never edit `.venv` by hand.

## Architecture

```
src/remote_sensing_crop_forecast/
  models.py        Pydantic domain types — the contract between layers
  config.py        Settings (endpoints, cache dir, timeouts) via pydantic-settings
  cache.py         Content-addressed on-disk JSON cache
  sources/
    base.py        DataSource protocol + shared HTTP client
    sentinel2.py   Earth Search STAC → COG windowed pixel reads
    mirror.py      A European mirror of the same Collection-1 scenes
    sentinel1.py   Sentinel-1 radar backscatter at a point, terrain corrected
    weather.py     GeoSphere DataHub (primary, AT) + Open-Meteo (soil moisture/ET0)
    soil.py        SoilGrids REST + BFW eBOD vector tiles
    crop.py        AMA INVEKOS via LFRZ OGC API Features
    nuts.py        Eurostat GISCO NUTS boundaries -> region label + strata
    subseasonal.py EC46 via Open-Meteo: today's run, daily members, weekly anomalies
    s2s.py         ECMWF S2S archive (ECDS, free account): EC46, reforecasts, other models
    yield_stats.py Eurostat apro_cpshr — the *validation target*, not an input
  indices.py       Vegetation index formulas — pure functions over reflectance
  ebod_legends.py  eBOD class codes to the values they stand for
  biophysical.py   LAI / FAPAR / FCOVER via the ESA S2ToolBox networks
  snap_coefficients.py  Generated ESA coefficients — do not hand-edit
  collect.py       Orchestrator: point + date range → PointBundle
  cli.py           Typer CLI
  field.py         Whole-field extraction on a grid, via windowed COG reads
  pixels.py        The pixel store: a site's parcel whole at 10 m, every season (ADR-0013)
  sampling.py      Stratified random field points from INVEKOS x NUTS
  drought.py       FAO-56 ET0 (Hargreaves + Penman-Monteith), VPD, anomalies — pure
  water_balance.py Soil-water bucket sized by the point's own nFK — soil x weather
  productivity.py  Candidate yield proxies over a growth curve — pure functions
  yield_validation.py  A productivity index against the official yields
  api/
    app.py         FastAPI endpoints: parcels, grid, forecast
    schemas.py     Wire format, deliberately separate from models.py
    precomputed.py Weekly field outlooks of known fields: file format, freshness, run
  zones.py         Management zones inside one field — pure, over a FieldGrid
  subseasonal.py   Weekly outlooks: regions, quintiles, RPS, baselines — pure
  subseasonal_calibration.py  Ensembles onto quintile probabilities, one normal scale — pure
  forecast/
    features.py    FeatureSpec — the one object an experiment varies
    crops.py       Crop calendars: SNAR codes grouped by timing, origins, season end
    season_model.py  The season forecaster: anchored crop calendar + learned correction
    field_outlook.py The field outlook: the one entry point for a field on an as-of date (ADR-0015)
    correction.py  Its correction: features, field memory, trees as plain arrays
    feature_groups.py  Optional correction inputs, off in the shipped model (ADR-0010)
    phenology.py   Thermal time per crop (Wang-Engel), vernalisation — pure
    pixel_map.py   The forecast map: the season model on every interior pixel (ADR-0017)
    pixel_series.py  Series from the pixel store, in the point-series format
    pixel_eval.py  Scoring forecasts of a field's pixels
    deviation.py   Deviation windows: a pixel's departure from its field mean
    deviation_model.py  The trees on those windows (ADR-0013)
    crop_dates.py  Peak, maturity and harvest, read off a growth curve
    departure.py   The departure alert: a field below what was forecast for it
    event_labels.py  Hand labels of management events
    event_scoring.py  The event rules scored against those labels
    adapter.py     A small shared adapter on TiRex-2's frozen head (off)
    outlook.py     EC46 runs as a table, anomalies at a site and forecast date
    season.py      The winter-wheat season experiment: origins, horizon end, arms
    relational.py  Scoring the pattern inside a field, with the level removed
    dataset.py     Bundles → supervised ForecastWindows
    crop_cycle.py  Emergence, canopy collapse, regime of a window (standing / post-harvest)
    events.py      Management events by rule: cut, harvest, re-sowing, unexplained drop
    quality.py     Spike rejection that preserves management events
    scaling.py     Normalisation fitted on context only
    baselines.py   Persistence, context mean, linear trend, double logistic, climatology
    climatology.py The crop calendar as a residual base or a known-future covariate
    calibration.py The constant-offset control for a fine-tune
    routing.py     Dispatch a window to the model trained for its crop
    metrics.py     MAE / RMSE / MASE / pinball / CRPS / coverage
    tirex.py       TiRex-2 adapter
    finetune.py    Homemade TiRex-2 head fine-tune (ADR-0008)
    evaluate.py    Backtest harness, loaders, paired bootstrap
```

Layering rule: `sources/*` know about HTTP and one external API each. They return
`models.py` types and nothing else. `collect.py` composes sources; it must not
contain HTTP calls or provider-specific field names. `indices.py` is pure — no I/O.

## Non-negotiables for this codebase

- **Every external call goes through the cache.** These are free public APIs with
  undocumented rate limits; an uncached loop will get us blocked. See `cache.py`.
  The one exception is the Planetary Computer's SAS token: a key that expires within the
  hour, kept in the process (`docs/research/data-sources.md`, 1.1).
- **Never invent an endpoint or parameter name.** If it is not in
  `docs/research/data-sources.md`, verify it with a real request first, then document it.
- **Units and scaling are the main bug source here.** SoilGrids returns integers with
  a per-property `d_factor`; Sentinel-2 L2A is `DN/10000`; GeoSphere precipitation is
  `kg m-2` (= mm). Convert at the source boundary, so everything above it is SI.
- **Cloud masking is per pixel, not per scene.** `eo:cloud_cover` describes a
  110×110 km tile and says nothing about our point. Decide with the SCL band.
- **Prefer `sentinel-2-c1-l2a`** over `sentinel-2-l2a`: Collection-1 is uniformly
  reprocessed, so it is radiometrically consistent across years. Time series built on
  the older collection contain a processing-baseline step change.
- **Attribution is a legal requirement.** AMA data is CC BY 4.0, BFW eBOD is CC BY 3.0.
  Any user-facing output must carry the source names.
- **Never evaluate a forecaster without baselines.** Vegetation curves are smooth and
  autocorrelated, so persistence is strong. A model reported alone can look good while
  adding nothing. `backtest()` includes them by default; do not turn that off.
- **A context knows only its own past.** A stored series is despiked with the whole
  record, which lets the scene after a forecast date judge the last one before it. Contexts
  are read through `quality.as_of` (`*_as_of` columns); truths keep the whole record
  (ADR-0005, amendment).
- **Fit scalers on the context, never the horizon.** Anything else leaks the answer
  and produces a backtest that looks excellent and predicts nothing.
- **Split by season and point, never at random.** Sliding windows overlap, so a
  random split puts near-duplicates on both sides of it.
- **Report stratified by growth phase.** A single average across green-up, plateau
  and senescence answers no useful question — the phases differ by a factor of six
  in difficulty (measured on 2638 windows; it read as eight on 131).
- **There is no point-level yield ground truth, and there will not be one.** Public
  yield data is regional (Eurostat `apro_cpshr`, NUTS-2 = Bundesland). Any
  productivity metric is therefore defined physically at the point and *validated by
  aggregation* against that statistic — and the test that counts is the year-to-year
  one within a region, not the spatial one. See `docs/research/yield-target.md`.
- **Every crop gets its own calendar, grouped by timing, not by `CROP_GROUPS`.**
  `oilseed` pools winter rapeseed (harvested July) with soybean (sown May); one
  climatology over both is the average of two crops never green at the same time.
  Measured over 13 crops and 25 151 held-out forecasts, one per 5-day step
  (`scripts/crop_backtest.py --score-all-origins`, seasons 2024-2026), the season
  forecaster is 13 % [12, 15] better than the anchored calendar (each test season
  significant on its own), 32 % better than zero-shot TiRex-2 and 61 % better than
  persistence; its 80 % band covers 85 %. On the 3428 forecasts from the three named
  dates per crop: 15 % [13, 16]. A fixed TiRex-2 blend weight per
  date had gained only 1.6 %: the gain is in the *correction* (`forecast/correction.py`),
  which reads TiRex-2's two forecasts, the field's earlier seasons against their own
  crops' calendars and its last scenes. Its training rows must stay out of fold (each
  season forecast with calendars fitted without it) and its design is chosen on the
  fit seasons only — the test seasons have been looked at. Weather, soil and place
  ride in windows as past covariates (`correction.SITE_COVARIATES`) for the trees
  only: anything that calls TiRex-2 must strip them (`season_model._with_mask`,
  `crop_backtest._Plain`). With them and a per-crop band scale: +12.7 % [11.1, 14.3],
  bands 75-94 % per crop. Sugar beet from July on is still the exception (raw TiRex-2
  is better).
- **2022 and more data are prepared, not collected.** `build_sites.py collect
  --fill-2022` reads 2022 from `sentinel-2-l2a` (offset per item, view angles borrowed
  from Collection 1 on the same orbit); run `scripts/check_harmonization.py` first and
  `scripts/plan_collection.py` for the commands. A calendar day with fewer than 20 pooled scenes widens its pooling window
  (`SeasonalClimatology.fit`, up to ±30 days) instead of going NaN — a hole inside a
  season silently drops forecast steps from MAE and counts them as misses in coverage.
  `crop_backtest.py` splits by season, not by site; held-out sites (5 folds) move
  the anchored calendar by +0.4 % [0.1, 0.8] pooled, potato excepted (+19 %, 8
  fitting seasons). The web app hindcasts a finished season (`hindcast_from`) rather
  than forecasting stubble: from the crop's middle forecast date, else the earlier
  ones, else the later ones — the first with 60 days of observations before it.
- **A season-scale forecast is judged against the crop's climatology first.**
  Persistence and a context mean are short-horizon references; from 15 April to
  31 July the reference is what wheat usually does on those dates. Measured on 369
  calendar-anchored winter-wheat forecasts (123 field-seasons, 2025 and 2026), a
  climatology fitted on 2020-2024 and anchored at the field's last clear scene
  (`baselines.AnchoredClimatology`) has MAE 0.94 / 0.77 / 0.38 LAI at the April /
  May / June origin, against 1.50 / 0.92 / 1.20 for zero-shot TiRex-2 — which
  underpredicts the spring rise (bias -1.26) and keeps the stand standing after
  harvest (+1.13). Leaving each site out of the fit changes it by under 0.01: this is
  the crop calendar, not field memory. `scripts/season_backtest.py` fits and scores
  both climatologies by default; a model that does not beat them knows less than
  the calendar.
- **Forecast the departure from the crop calendar, not the raw curve.** Subtracting
  the climatology before the model and adding it back after
  (`forecast/climatology.ClimatologyResidual`, `season_backtest.py --residual`) is the
  largest lever measured in this project: +29 / +28 / +39 % MAE for TiRex-2 at the
  April / May / June origin, and every one of six foundation models improves on it.
  The same curve as a future covariate is worth +5 / +2 / +10 %. Fine-tunes train on
  the residual too (`season_finetune.py --residual`); its climatology for a training
  year is fitted without that year. Best measured so far, on the 30 held-out sites:
  Chronos-2 with a LoRA fine-tune on the residual (official `fit`, 3 seeds, mean MAE
  0.65 against 0.72 for the anchored climatology) — but its 80 % intervals cover
  only 44-68 %.
- **Covariates are worth a few percent, and most of it is the observation mask.**
  Each block arm in `forecast/season.py` carries `observed` and the day-of-year terms,
  so read a block against `calendar`, not against `univariate`. With a paired
  bootstrap over the same 123 field-seasons: `observed` alone gains 2.0 / 2.2 / 8.7 %
  over LAI alone, the day-of-year terms add nothing on top of it (June: -3.5 %); beyond
  the calendar arm the other canopy indices add 0.8 / 1.3 / 1.9 %, weather 0.3 / -1.0 /
  -0.2 % (all inside the noise), and soil plus water balance **-1.5 / -1.5 / -6.1 %**.
  On the climatology residual no covariate helps. Before adding a covariate, say which
  of these numbers it beats, with its interval (`paired.csv`).
- **Inside one field, score the pattern and not the level.** A forecast that is
  half a LAI unit too high everywhere still answers "which corner goes first", which
  is what a variable-rate decision runs on. `forecast/relational.py` removes the
  level from both sides and scores the anomaly, the zone ordering, the spread and
  the senescence timing — each against a **uniform-field null**, because a number
  without that null cannot say whether the model knows anything about the interior.
  Zones come from the field's own earlier seasons, never from the one being
  forecast: ranking cells by this year's canopy hands the partition the answer —
  and each earlier year is measured in its own season and normalised within it
  (`zones.crop_robust_level`), because a rotation's maize year is bare soil in May.
  The bar is the farmer's existing zone map: on 23 field-years it beats the uniform
  field by 17 / 26 % in April / May, and no per-zone model forecast beats it. Per pixel a
  forecast does: field forecast x (1 + learned deviation) has 14.6 % [13.0, 16.2] less
  pattern error than the zone map on 117 wheat sites (`docs/research/pixel-forecast.md`).
- **A forecast is made on a date, not at a random offset.** A sliding window
  averaged over the season answers "how well do we do on an arbitrary fortnight",
  spends most of its windows outside the vegetation period, and hides the only
  comparison that matters agronomically: what an extra month of observation buys.
  Score fixed calendar origins to a fixed season end
  (`dataset.windows_at_origins`, `scripts/season_backtest.py`) — mid-April,
  mid-May and mid-June to 31 July for winter wheat — and report each origin
  separately, because their horizons differ in length and in which part of the
  cycle they cross.
- **Do not draw conclusions from a handful of windows.** Measured the hard way,
  twice. On 34 windows from 2 points, covariates looked worthless, calibration looked
  broken, and the gap to the literature looked twice as large as it is; all three
  reversed at 131 windows across 12 points. Then 131 windows turned out to be small
  too: at 2638 windows across 473 points the green-up MASE fell from 9.0 to 4.9, the
  phase spread from 13x to 6x, and covariates that had looked promising measured as
  neutral-to-harmful. Use `scripts/sample_points.py` and `scripts/warm_cache.py`
  before believing an ablation, and report n next to every number.
- **One Sentinel-2 observation per date, and only the bands in use.** Tiles overlap
  and duplicate a date up to four times at a UTM zone boundary; twelve bands over
  every duplicate costs 40x what the same series costs deduplicated and narrowed
  (490 s vs 10 s per point-season, measured). `fetch(one_per_date=True)` is the
  default — do not turn it off to "get more scenes", they are the same scenes.
- **A drought answer needs both halves.** The water balance is the forcing, the
  canopy response (NDMI first) is the impact, and the gap between them is where soil
  and crop live. Ranking regions by rainfall alone answers a meteorological question,
  not an agricultural one.
- **Read windows, never loop points, for anything covering an area.** A windowed COG
  read costs one HTTP range request whatever its size. Querying a field cell by cell
  is fifty thousand requests where one window per band per scene is five hundred.
- **Clip cells to the field boundary before drawing them.** An edge cell painted as a
  full rectangle colours the neighbouring field with this field's values.
- **Two colour jobs, two scales.** Sequential single-hue for magnitude, diverging with
  a neutral midpoint for departure from a reference. Never a rainbow, never a hue at a
  diverging midpoint, and run the palette validator rather than eyeballing it.
- **A frozen module runs in eval mode.** `requires_grad_(False)` does not switch off
  dropout; TiRex-2 has 26 dropout layers in its trunk, and a head trained under
  `model.train()` learns from features inference never produces
  (`finetune.set_train_mode`). Likewise, NaN padding before a record starts stays NaN
  — back-filling it makes early-year training windows mostly invented.
- Type-annotate everything; `mypy` runs in strict mode.
- German is fine in docs and comments where the domain is German (Kulturart, Schlag,
  Ackerwert) — keep identifiers in English.

## Domain vocabulary

| Term | Meaning |
|---|---|
| **Feldstück** | Management unit of one farm with a single land-use type |
| **Schlag** | Contiguous part of a Feldstück with one crop in one growing season — our unit of observation |
| **INVEKOS** | Austrian integrated administration and control system; source of crop data |
| **SNAR code** | AMA crop-type code (`snar_code` / `snar_bezeichnung`) |
| **Ackerwert** | Austrian arable-land valuation from eBOD; an ordinal 1–5 class, *not* a 0–100 score |
| **SCL** | Sentinel-2 Scene Classification Layer, used for cloud/shadow masking |
| **SPARTACUS** | GeoSphere gridded daily AT climate dataset, 1 km |
| **INCA** | GeoSphere hourly analysis/nowcast system, 1 km |
| **LAI** | Leaf area index, m² leaf per m² ground — our primary forecast target |
| **FAPAR** | Fraction of absorbed photosynthetically active radiation |
| **Growth phase** | `green_up`, `stable` or `senescence`; results are stratified by it |
| **Management event** | Ploughing, cutting, harvest or re-sowing — a real step in the series that spike rejection must preserve (`forecast/events.py`) |

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `philkas97/remote-sensing-crop-forecast`, via the `gh` CLI.
See [docs/agents/issue-tracker.md](docs/agents/issue-tracker.md).

### Triage labels

The five canonical triage labels, unchanged.
See [docs/agents/triage-labels.md](docs/agents/triage-labels.md).

### Domain docs

Single-context: `CONTEXT.md` plus ADRs in `docs/adr/`.
See [docs/agents/domain.md](docs/agents/domain.md).
