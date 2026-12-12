# Tickets: Season forecasts per pixel

Spec: [spec.md](spec.md). Status: `todo`, `doing`, `done`, `blocked`. "Blocked by" lists
the tickets that must be done first. One commit per ticket on `v3/pixel-forecast`, test
first where there is code.

| # | Ticket | Blocked by | Status |
|---|---|---|---|
| P1 | Pixel store and collector, pilot on five sites | — | doing |
| P1b | The 2022 fill in whole-field reads | P1 | done |
| P2 | Full collection of the 488 sites | P1, P1b | todo |
| P3 | Field-mean curves and pixel series through the loader | P1 | todo |
| P4 | Deviation windows and within-field features | P3 | todo |
| P5 | Deviation model: fit, sampling, field weights, scaled leaves | P4 | todo |
| P6 | Backtest on pixels: field + deviation, v2 per pixel, field bootstrap | P3, P5 | todo |
| P7 | Within-field metrics at pixel and zone level | P6 | todo |
| P8 | Runs, overfitting checks, ship decision | P2, P6, P7 | todo |
| P9 | Forecast map endpoint, timed on a 20 ha field | P5 | todo |
| P10 | Forecast map in the frontend | P9 | todo |
| P11 | Docs: README at pixel level, research doc, CHANGELOG | P8, P10 | todo |

## P1 — Pixel store and collector, pilot

`pixels.py` (`PixelField`, `pixel_field_from_grid`) and `scripts/build_pixels.py`: for
each collected site, the INVEKOS parcel at the site point in every season 2019–2026,
one 10 m read over their union (LAI only), interior masks per season. Resumable, logs
failures to `errors.jsonl`, waits through weekday work hours.

Accept: store round trip, edge pixels excluded, a pixel counts only in seasons it lies in
that season's parcel (tests); a pilot on five sites with time and disk per site and the
projection for all 488.

## P1b — The 2022 fill in whole-field reads

Collection 1 has no summer 2022; the point series fill it from `sentinel-2-l2a`
(`--fill-2022`). `FieldExtractor` searches the fill collection for its years, borrows the
view angles from Collection 1 on the same orbit, applies the offset per item, and
prefers Collection 1 at the same instant. `build_pixels.py` fills by default.

## P2 — Full collection

Run P1 over `data/sites`, `data/wheat`, `data/extra_*` in the evenings and at weekends.
A report lists every missing site and why.

## P3 — Field-mean curves and pixel series through the loader

From a `PixelField`: the field-mean curve per season (mean over that season's interior
pixels where enough were observed) and each interior pixel's own curve, both with the
site's weather and soil, in the form `load_crop_curves` / `load_origin_windows` read.

Accept: the point store reproduces today's windows exactly; on a fixture field the field
mean equals the mean of the interior pixels, and edge or out-of-season pixels never
enter.

## P4 — Deviation windows and within-field features

Per pixel, season and origin: the deviation (pixel minus field mean) up to the origin,
its target over the horizon, and the features: departure so far and its recent trend,
prior-years standing in the field (`zones.crop_robust_level` per pixel, earlier seasons
only), the pixel's own history features, distance to the edge, crop, origin, lead, the
field's spread so far.

Accept: tests on a fixture field, including that no feature reads the season being
forecast or later.

## P5 — Deviation model

Gradient-boosted trees on the deviation (`correction.TreeEnsemble` machinery), at most
50 pixels per field and season (`--pixels-per-field`, fixed seed), weights
`1 / n_pixels(field, season)`, `min_samples_leaf` scaled to the pixels per field. Saved
as an optional part of the model file.

Accept: tests for the sampler (cap, seed, no field across the split), the weights, the
scaled leaves, and that a v2 model file without the part predicts exactly as before.

## P6 — Backtest on pixels

`crop_backtest.py --pixels`: out of fold, the field forecast (v2) on field-mean curves,
plus the deviation forecast per pixel; v2 alone on each pixel's own curve as the
reference; the zone-map and uniform-field baselines. Field id in `windows.csv`;
`v3_compare_backtests.py` and `compare_crps.py` resample fields.

## P7 — Within-field metrics

Pattern sharpness against the uniform field, rank correlation, zone pairs and spread
ratio (`forecast/relational.py`), at pixel level and for five zones from earlier
seasons; the uneven subset screened as `build_zones.py screen` does.

## P8 — Runs and the ship decision

1. v2 on the pixel test set (reference).
2. Field + deviation vs v2 at level; vs uniform field and zone map within the field.
3. Overfitting checks: leave-field-out, 1 vs 50 pixels per field, fit-test gap.
4. Results in `docs/research/pixel-forecast.md`; ship per the rule.

## P9 — Forecast map endpoint

`POST /api/forecast-map`: field geometry and forecast date; the 10 m grid, each interior
pixel's history from the same window reads, the field forecast and every pixel's
deviation in one batch; progress for the frontend. Edge pixels returned without a
forecast. Timed on a 20 ha field; over a minute → ask the user.

## P10 — Frontend

Map layer: each pixel's forecast departure from the forecast field mean on a selected
date, slider, default the crop's usual peak; edge pixels grey; click a pixel for its fan
in the chart. Field forecast first, map in the background with progress.

## P11 — Docs

README results at pixel level (v2 single-pixel numbers as a reference row), the figures,
`docs/research/pixel-forecast.md`, CHANGELOG, AGENTS.md, `docs/frontend.md`.
