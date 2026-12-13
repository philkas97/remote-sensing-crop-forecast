# Scripts

Entry points for collecting data and running experiments. Library code lives in
`src/remote_sensing_crop_forecast/`; these files parse arguments, call it, and write results.
Everything they fetch goes through the on-disk cache under `data/cache/`, and
everything they produce lands under `data/` (git-ignored) unless noted.

Run any of them with `uv run python scripts/<name>.py --help`.

## The main path: data → season forecast → figures

| Script | What it does | Time |
|---|---|---|
| `build_sites.py` | Draw sites from INVEKOS (`sample`) and collect each site's continuous multi-year record (`collect`) — the dataset every season result is measured on. `--snar-codes` draws a single crop; `--fill-2022` reads the year Collection 1 lacks, `--refetch` adds it to sites already collected | hours, cold |
| `crop_backtest.py` | Fit the crop calendars and the out-of-fold correction (needs `--extra train`), score the season forecaster for every crop on held-out seasons, write `docs/results/*.csv` and the shipped model `forecast/crop_season_model.json` | ~45 min (MPS) |
| `make_figures.py` | Draw `docs/figures/*.png` from the results, the shipped model and the scored one (`--extra notebooks`) | ~1 min |
| `make_showcase.py` | Draw the README's top figure `docs/figures/showcase.png`: four picked winter-wheat forecasts and the pooled error of all crops, and `docs/figures/limitations.png`: three forecasts that failed; `--list` prints every candidate so the pick can be checked | ~2 min |
| `plan_collection.py` | Count fitting and test seasons per crop in the collected datasets and print the `build_sites.py` commands for the shortfall (offline; nothing downloads until you run them) | seconds |
| `check_harmonization.py` | Before training on 2022 from `sentinel-2-l2a` (`build_sites.py collect --fill-2022`): compare it with Collection 1 on the same acquisitions in 2021 and 2023, per band and for LAI | ~20 min for 20 sites |
| `noise_floor.py` | How much of a forecast's error is the satellite's own noise, from triplets of clear scenes (offline) | seconds |
| `collect_sites_loop.sh` | Run `build_sites.py collect` in short batches that pause while the network is down | — |
| `collect_openmeteo_loop.sh` | Fill Open-Meteo gaps at the pace of its daily quota | — |

## Experiments behind `docs/research/`

| Script | Question |
|---|---|
| `season_backtest.py` | Winter wheat from fixed dates to 31 July: which covariates, the climatology, the residual |
| `season_finetune.py` | Fine-tune a TiRex-2 head on that task (`--residual` for the calendar residual) |
| `backtest.py` | Sliding-window TiRex-2 vs baselines over the v2 point-seasons, stratified by phase |
| `finetune.py` | Head-only TiRex-2 fine-tune on sliding windows; `--per-crop` for one model per crop |
| `zone_backtest.py` / `build_zones.py` | Within-field zones: does a forecast get the pattern inside a field right? |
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
