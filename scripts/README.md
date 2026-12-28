# Scripts

Entry points for collecting data and running experiments. Library code lives in
`src/remote_sensing_crop_forecast/`; these files parse arguments, call it, and write results.
Everything they fetch goes through the on-disk cache under `data/cache/`, and
everything they produce lands under `data/` (git-ignored) unless noted.

Run any of them with `uv run python scripts/<name>.py --help`.

## The main path: data → season forecast → figures

| Script | What it does | Time |
|---|---|---|
| `build_sites.py` | Draw sites from INVEKOS (`sample`) and collect each site's continuous multi-year record (`collect`) — the dataset every season result is measured on. `--snar-codes` draws a single crop; `--exclude DIR...` keeps the draw off the fields of datasets already collected (and off fields it drew itself); `--fill-2022` reads the year Collection 1 lacks, `--refetch` adds it to sites already collected | hours, cold |
| `crop_backtest.py` | Fit the crop calendars and the out-of-fold correction (needs `--extra train`), score the season forecaster for every crop on held-out seasons, write `docs/results/*.csv` and the shipped model `forecast/crop_season_model.json`. `--score-all-origins` fits on the named dates and scores on every 5-day grid step of each crop's season (v3's headline); `--all-origins` also fits on them; `--extra-sites` adds datasets to the fit and scores their fields apart; `--reference-model` scores a saved model on the same windows and pairs the two | ~45 min (MPS); ~2 h with `--score-all-origins`; ~3 h with `--all-origins` |
| `make_figures.py` | Draw `docs/figures/*.png` from the results, the shipped model and the scored one (`--extra notebooks`) | ~1 min |
| `make_showcase.py` | Draw the README's top figure `docs/figures/showcase.png`: four picked winter-wheat forecasts and the pooled error of all crops, and `docs/figures/limitations.png`: three forecasts that failed; `--list` prints every candidate so the pick can be checked | ~2 min |
| `plan_collection.py` | Count fitting and test seasons per crop in the collected datasets and print the `build_sites.py` commands for the shortfall, each new dataset excluding the fields of those before it (offline; nothing downloads until you run them) | seconds |
| `check_harmonization.py` | Before training on 2022 from `sentinel-2-l2a` (`build_sites.py collect --fill-2022`): compare it with Collection 1 on the same acquisitions in 2021 and 2023, per band and for LAI | ~20 min for 20 sites |
| `noise_floor.py` | How much of a forecast's error is the satellite's own noise, from triplets of clear scenes (offline) | seconds |
| `collect_sites_loop.sh` | Run `build_sites.py collect` in short batches that pause while the network is down | — |
| `collect_openmeteo_loop.sh` | Fill Open-Meteo gaps at the pace of its daily quota | — |

## Weekly precompute for the API

`precompute_outlooks.py` computes the field outlook of every known field into the file
the forecast endpoint serves, so those fields answer at once instead of after a live
extraction and forecast.

```bash
nice -n 10 uv run --extra forecast python scripts/precompute_outlooks.py   # this year's season
uv run python scripts/precompute_outlooks.py --fields my_fields.json --year 2025 --any-time
```

- **Known fields**: `config/known_fields.json` (`RSCF_KNOWN_FIELDS_FILE`), a list of
  `{"name", "lat", "lon", "parcel_id", "snar_code"}`. Only `lat`/`lon` are required: a
  point inside the parcel. INVEKOS cannot be searched by parcel id, so the parcel is
  found at the point; `parcel_id` checks it, `snar_code` overrides the declared crop.
- **What it computes**: for each field, the parcel's field mean over the explorer's
  default range (1 March to 28 October of `--year`), extracted as `/api/grid` does,
  then the outlook through the endpoint's own season path to the season end, with 4
  earlier seasons of history. A field whose data cannot be fetched, or whose crop has no
  calendar, is logged and left out. A finished season is stored as its hindcast, as the
  endpoint would answer it.
- **Output**: `data/outlooks/field_outlooks.json` (`RSCF_OUTLOOK_FILE`), replaced in one
  step. JSON with `format: "rscf-field-outlooks"` and `format_version: 1`; per field its
  centre, parcel id, crop, the latest observation it saw, the model's fingerprint, and the
  outlook (`as_of`, `dates`, `quantiles`, `fan`, `calendar_median`, `corrected`,
  `memory_seasons`, `events`, `crop_dates`, `alert` and `productivity`). `alert` is `null`
  unless the run has `RSCF_DEPARTURE_ALERT=true`; `productivity` stays empty, as the index
  failed its test. New keys do not bump the version; readers ignore keys they do not know.
- **When the API serves it** (`api/precomputed.py`, `fresh_entry`): a request to the
  season end (horizon 0) for the same parcel id or field centre (within ~10 m), crop,
  metric and step, whose as-of date and latest observation (date and value) are the ones
  the precompute saw, with the model now loaded, computed at most 8 days ago. The
  response is the live one with `precomputed_at` set. Anything else, a newer scene, one
  cell's series or another range among them, is computed live.
- **When to run**: weekly, at night or at the weekend (it refuses on weekdays 07:30-18:00
  without `--any-time`), e.g. Sunday 03:00 from cron. Cold, a field takes as long as
  opening it in the explorer for the first time; everything goes through the cache.

## Experiments behind `docs/research/`

| Script | Question |
|---|---|
| `season_backtest.py` | Winter wheat from fixed dates to 31 July: which covariates, the climatology, the residual |
| `season_finetune.py` | Fine-tune a TiRex-2 head on that task (`--residual` for the calendar residual) |
| `backtest.py` | Sliding-window TiRex-2 vs baselines over the v2 point-seasons, stratified by phase |
| `finetune.py` | Head-only TiRex-2 fine-tune on sliding windows; `--per-crop` for one model per crop |
| `zone_backtest.py` / `build_zones.py` | Within-field zones: does a forecast get the pattern inside a field right? |
| `build_pixels.py`, then `build_field_means.py` | Read each site's parcel whole at 10 m, every season; write its field-mean curves in the point-series format |
| `pixel_backtest.py` | Forecasts per pixel: field forecast x (1 + deviation) against the uniform field, the zone map of earlier seasons and v2 on each pixel's own curve (`docs/research/pixel-forecast.md`). `experiments/pixel_cuts.py` cuts its `pixels.csv` by season and date |
| `fit_deviation.py` | Refit the deviation model on all seasons; the shipped map does not read it (ADR-0017) |
| `evaluate_indices.py` | Which vegetation index saturates least (why the target is LAI, not NDVI) |
| `validate_yield.py` | Which productivity metric tracks the Eurostat regional yield |
| `drought_index.py` | Water balance and canopy response per region, against each point's own history |

## Datasets and utilities

| Script | What it does |
|---|---|
| `build_dataset.py` | v2 dataset: stratified point-seasons (one season per point) |
| `sample_points.py`, `sample_grassland.py` | Draw verified sample points |
| `warm_cache.py` | Pre-fetch points before an experiment, so it runs from cache |
| `export_review.py`, `build_review_page.py` | Export held-out forecasts into a self-contained review page (`tools/`) |
| `event_labels.py` | v3 event labels: draw the ~300 field-seasons (`sample`), draw their curves and contact sheets (`render`, `--extra notebooks`), write the labelling page's data (`bundle`, then `build_review_page.py --template tools/event_labels.template.html`), and the spot-check draw and counts (`report`). Labels live in `docs/results/event_labels.csv` |
| `generate_ebod_legends.py` | Regenerate `ebod_legends.py` from the published eBOD styles |
