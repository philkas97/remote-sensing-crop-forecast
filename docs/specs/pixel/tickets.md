# Tickets: Season forecasts per pixel

Spec: [spec.md](spec.md). Status: `todo`, `doing`, `done`, `blocked`. "Blocked by" lists
the tickets that must be done first. One commit per ticket on `v3/pixel-forecast`, test
first where there is code.

| # | Ticket | Blocked by | Status |
|---|---|---|---|
| P1 | Pixel store and collector, pilot on five sites | — | done |
| P1b | The 2022 fill in whole-field reads | P1 | done |
| P1c | European mirror for identical products | P1 | done |
| P2 | Collection: the 120 wheat sites first, then the rest | P1, P1b, P1c | doing (wheat 120/120 done 2026-12-14; the rest after the v3 field collection) |
| P3 | Field-mean curves and pixel series through the loader | P1 | done |
| P4 | Deviation windows and within-field features | P3 | done |
| P5 | Deviation model: fit, sampling, field weights, scaled leaves | P4 | done |
| P6 | Backtest on pixels: field + deviation, v2 per pixel, field bootstrap | P3, P5 | done |
| P7 | Within-field metrics at pixel and zone level | P6 | done |
| P8 | Runs, overfitting checks, ship decision | P2, P6, P7 | done (2026-12-19, 117 wheat sites: passes the ship rule; the curves were faulty, figures superseded by P8c) |
| P8b | The map is drawn by v2 on each pixel's own curve (user, 2026-12-19) | P8 | done (2026-12-19; kept by the user on 2026-12-21 after P8c) |
| P8c | P8 again, on curves without readings from after the forecast date | P8, P8b | done (2026-12-20: the split passes the rule again, v2 per pixel is no longer better inside the field) |
| P9 | Forecast map endpoint, timed on a 20 ha field | P5 | done (first request ~90 s, repeat 1.6 s after P9b; plan in P9b) |
| P9b | Forecast map speed: cache scene search, weather and soil | P9 | done (repeat 1.6 s, fresh process 4.9 s) |
| P10 | Forecast map in the frontend | P9 | done |
| P9c | Forecast map: a timeout in the mirror's URL signing must fall back to Collection 1, not end the map with a 500 | P9 | done |
| P11 | Docs: the map in README and CHANGELOG, research doc | P8b, P8c, P10 | done (2026-12-20) |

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

## P1c — European mirror for identical products

Collection 1 comes from AWS us-west-2 at ~12 kB/s per connection (measured
2026-12-12; the line itself does 3.3 MB/s), and a field read pulls whole 1024 x 1024
tiles: 35-55 min per site in the pilot, scenes lost to truncated tiles. The Planetary
Computer serves the ESA products from West Europe at ~2 MB/s in 512 x 512 tiles.
`sources/mirror.py` reads a scene there only when it holds the identical product (same
`s2:product_uri`: baseline and generation time); those pixels were bit-identical in all
compared scenes. 2018-2021 (original baselines 02.xx-03.00, ~-1000 DN plus processing
differences) and regenerated scenes stay on Collection 1. Same cache keys; a failed
mirror read falls back to Collection 1. `build_pixels.py` uses it unless `--no-mirror`.
The scenes left on us-west-2 get a total read timeout of 300 s instead of 30 s
(`Settings.s2_read_timeout_s`): a whole tile takes two minutes there, and cut off at
30 s it was retried from scratch three times and lost. The stall guard is unchanged.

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

`scripts/pixel_backtest.py`, its own script and not a `crop_backtest.py` flag: a pixel
forecast is a matrix per field and date, where `windows.csv` scores one row per window.
The field forecast is the v2 model fitted on the field-mean curves of the fit seasons
(`crop_backtest.py` on `build_field_means.py` output, `scored_model.json`); the deviation
model is fitted on the fit seasons; both are scored on the test seasons. Methods: pixel
(field x (1 + deviation)), uniform field, zone map, persistence of the last 30 days,
and v2 on each pixel's own curve for a sample of pixels (`v2_pixel` against
`pixel_sub` on the same pixels). `pixels.csv` carries the field id; `summary.csv` gives
gains with bootstrap intervals over fields (`pixel_eval.field_bootstrap_gain`).

## P7 — Within-field metrics

Pixel level: level MAE, pattern MAE (field mean removed per step), rank agreement.
Zone level: five quantile zones of the prior-years standing, `relational.summarise` on
the zone means (anomaly MAE, uniform anomaly MAE, rank agreement, spread ratio). The
uneven half: fields whose prior contrast (P90 - P10 of the standing) is at least the
median, screened on earlier seasons only (`pixel_eval.prior_contrast`).

## P8 — Runs and the ship decision

1. v2 on the pixel test set (reference).
2. Field + deviation vs v2 at level; vs uniform field and zone map within the field.
3. Overfitting checks: leave-field-out, 1 vs 50 pixels per field, fit-test gap.
4. Results in `docs/research/pixel-forecast.md`; ship per the rule.

## P8b — v2 on every pixel draws the map

User decision of 2026-12-19, after P8: v2 run on each pixel's own curve gets the pattern
inside the field better than field x (1 + deviation) and needs no second model. This
replaces the split of ADR-0013 for the shipped map; P8's ship rule and its result stay
as written.

- `/api/forecast-map` forecasts every interior pixel from its own history with the
  shipped season model, as `pixel_backtest.py`'s `v2_pixel` does: same features, same
  cleaning, same calendar. A test holds the map and the backtest to the same numbers.
- Pixels go through TiRex-2 and the trees in batches, with progress in the stream. A
  finished map is cached per field, crop, forecast date and model.
- Each pixel has its own fan; the map and the click use it. Pixels with too little
  history get no forecast and say so. No silent fallback to the zone map.
- The field forecast above the map stays the field-mean one. Its level can differ from
  the mean of the pixel fans; report by how much on the timed field. The map keeps
  colouring the departure from the mean of the pixel forecasts.
- The packaged model gets no deviation part. Deviation model, its backtest and
  `fit_deviation.py` stay as the experiment's code; what only served the old map goes.
- New ADR (what was chosen, against what, with P8's numbers, and that the choice was made
  after seeing 2024-2026, so 2027 is its test); ADR-0013 points to it.
- Timed on wheat site `9317c59e60bf` (1946 interior pixels, window cache warm): total and
  the share of the pixel forecasts, first and repeat. Drawn once in headless Chrome
  against the real API, not a stub.

Done 2026-12-19 ([ADR-0017](../../adr/0017-v2-on-every-pixel-draws-the-map.md)).
`forecast/pixel_map.py` builds one window per interior pixel and sends 64 at a time
through TiRex-2; the correction trees now take a whole batch in one pass. The response
carries a fan per pixel (`fan`, null without a forecast), `pixel_mean`, `n_forecast` and
`cached`; `deviation`, `standing` and `deviation_model` are gone. A finished map is kept in
the cache namespace `forecast_map` under the rule of the scene search (`get_range`). It is
not kept when weather or soil were missing or a scene was lost to the network
(`FieldGrid.lost_reads`).

Timed on `9317c59e60bf` (22.3 ha, 1946 interior / 284 edge pixels, 2026-05-15), window and
scene-search caches warm, API under `nice -n 5` on CPU, no backtest running, load average
7.2 at the start and 4.7 at the end (desktop apps and a virtual machine running):

| | first request | second, same process | new process |
|---|---|---|---|
| parcels, stored-map lookup | 1.6 s | 0.1 s | 1.3 s |
| scene search, window reads + LAI | 1.1 s | | |
| weather and soil (live) | 7.6 s | | |
| field forecast (with loading TiRex-2) | 4.6 s | | |
| 1946 pixel forecasts x 15 steps | 103.4 s (87 %) | | |
| total at the client | 118.7 s | 0.1 s | 1.4 s |

All 1946 interior pixels got a forecast. The mean of the pixel forecasts lies below the
field forecast by 0.10 LAI on average over the 15 dates (absolute 0.11, most 0.23 on
4 June, field 4.61 against 4.39).

Checked on 50 of these pixels: `pixel_backtest._v2_on_pixels`, given the record the endpoint
read, returns the map's medians to the fourth decimal. With the site's stored weather and
soil instead of the live ones they differ by 0.026 LAI on average (the stored series has
INCA humidity and wind for the water balance, the live request does not).

Browser check, headless Chrome against the real API: field picked, forecast, map drawn
112 s after it was asked for, slider moved, pixel clicked, its fan in the chart
(`data/experiments/p8b/map.png`, `map_pixel.png`). It found that a click sent the outline
MapLibre had drawn, rounded to its tile grid, so a field in the cache was read again from
scratch and its finished map would have been missed; the click now sends the parcel as the
API delivered it (`lib/parcels.ts`). A pixel with too little history was not seen in the
browser: this field has none (covered by tests).

Open: P8's pixel curves, and so its scores, contain readings from after the forecast date.
Fixed in P8c, which also changes the live map; the timing and the map figures above are from
before that fix. The comparison that led to P8b did not hold in P8c's run.

## P8c — P8 again, on curves without readings from after the forecast date

Status: done (2026-12-20). The result is at the end of this section. The map decision is open
with the user. (Decided on 2026-12-21: v2 per pixel keeps drawing the map.)

Found in P8b. `pixel_series._on_point_grid` interpolated every pixel and field-mean curve
over the whole record, before the window is cut at the forecast date. The steps after the
last clear scene then leaned towards the next scene, after the forecast date, and TiRex-2
read them. Affected in P8: the curves `v2_pixel` runs on, the field-mean curves the field
forecast runs on, and the 117 wheat sites in the fit of P8's field model
(`data/pixel_fields/wheat`: all 32251 unobserved
steps of 60405 filled). Not affected: the ten
point-series datasets (no unobserved step filled), so v2's own numbers stand.

Fixed before the run, and not changed after it:

- P8's rule (da3a75c, `docs/research/pixel-forecast.md`) is applied unchanged: the same
  three conditions, sites, fit seasons 2019–2023, test seasons 2024–2026, settings and
  seeds.
- The only change is that an unobserved step stays empty, as in a point series. The
  test seasons 2024–2026 are scored a second time only because of this bug.
- All results are reported whichever way they go, old beside new: the three conditions,
  the verdict per crop, `v2_pixel` against `pixel_sub`, leave-field-out.
- The map keeps running v2 on every pixel (ADR-0017) whatever comes out. If v2 per pixel is
  no longer better inside the field, the user decides again.

Steps: tests, then the fix; every consumer of these curves checked, the live map included
(its stored maps are not served any more); field means rebuilt into
`data/pixel_fields_p8c/wheat`; runs into `data/experiments/p8c_field_model` and
`p8c_pixel` (other folders in the end, see below). Nothing of P8 is overwritten.

Done so far:

- Tests: a reading after the forecast date changes no context value and no forecast, for a
  pixel and for the field mean, and no deviation feature (that one passed before the fix).
- Consumers read: the climatology fit keeps observed steps only, P8's scoring truth comes
  from the raw pixel readings, the crop-cycle functions skip empty steps. `crop_backtest.py`
  also scored the field-mean sites on filled horizon steps; those are empty now, so P8's
  field model scores on them are not comparable with the new ones.
- Field means rebuilt: 117 sites, the observed values and all other columns equal P8's, the
  32251 unobserved steps are empty. `pixel_backtest._test_cases` gives the same 918 cases.
  In 393 of them the context now ends in one or more empty steps (at most 9).
- Smoke run of both scripts on four fields with test seasons 2022 and 2023, fit seasons
  2019-2021: both exit 0. No test season scored.
- Live map: `MAP_VERSION` 2, so maps stored before the fix are not served. On `9317c59e60bf`
  (as timed in P8b, load average 1.1 at the start, 3.8 at the end): first request 106.5 s, of
  that 102.6 s for the pixel forecasts; repeat 0.1 s. Against the map of P8b the pixel
  forecasts move by 0.086 LAI on average (at most 0.70). 50 pixels equal
  `pixel_backtest._v2_on_pixels` to the fourth decimal. The browser check passed
  (`data/experiments/p8c/map.png`, `map_pixel.png`).

Changed on 2026-12-20, before any run (review of v3):

- **August readings.** Readings from 1 August on were taken from the next season's parcel,
  so the truths of maize, soybean, beet, potato and grassland in August and September came
  from the wrong interior pixels, or from none. `pixel_series.season_of` now asks the crop's
  calendar; `pixel_backtest.py` takes its truths, standings and curves from it.
- **Despiking.** Pixel and field-mean curves were not despiked at all, unlike the point
  series v2 was fitted on. They are now, per curve: contexts with scenes up to the forecast
  date, truths with the whole record (ADR-0005, amendment).
- **Context.** The deviation features stopped one 5-day step before the windows of the field
  forecast and of `v2_pixel` did when the forecast date lay off the grid. Both now end with
  the step before the first grid step on or after the date.

So before the runs the field means must be built again with this code into a new folder
(`build_field_means.py --pixels data/pixels/wheat --sites data/asof/wheat --out
data/pixel_fields_asof/wheat`; `data/pixel_fields_p8c` has neither change), and the driver's
arguments change:

- field model: `--sites data/asof/sites data/pixel_fields_asof/wheat data/asof/extra_legume
  data/asof/extra_oilseed data/asof/extra_root_crop data/asof/extra_spring_cereal`
  (`crop_backtest.py` refuses series without the `*_as_of` columns), into new `--out-dir`
  and `--results-dir`;
- pixel run: `--sites data/asof/wheat`, the new field model, and `--v2-model
  data/experiments/v3_final_asof/base/scored_model.json`, v2's method fitted on as-of
  contexts, instead of `p8/v2_scored_model.json`.

Done 2026-12-20, run at ea17ce2 by `data/experiments/p8d/p8d_driver.sh` (the older
`p8c/p8c_driver.sh` was never started): field means into `data/pixel_fields_asof/wheat`,
field model into `data/experiments/p8d_field_model`, pixel run into
`data/experiments/p8d_pixel`. 117 fields, 918 cases, as in P8. Gains [95 %]:

| | corrected | P8 |
|---|---|---|
| 1. pattern, split against the uniform field | +21.3 % [19.6, 23.0] | +18.6 % [16.8, 20.3] |
| 2. pattern, split against the zone map | +14.6 % [13.0, 16.2] | +12.9 % [11.1, 14.7] |
| 1, 2. a crop significantly worse (from 10 fields) | none; none below 10 fields either | none |
| 3. level, split against v2 per pixel | −0.7 % [−1.8, 0.4] | −0.8 % [−2.1, 0.5] |
| leave-field-out against the zone map | +14.2 % [12.6, 15.8] | +12.7 % [10.9, 14.5] |
| not in the rule: pattern, split against v2 per pixel | +2.1 % [−0.0, 4.2] | −2.3 % [−4.5, −0.3] |

- **The rule passes again**, all three conditions.
- **v2 per pixel is no longer better inside the field.** Split against v2 per pixel at the
  pattern: grain maize +6.5 % [3.1, 10.0] and winter barley +10.5 % [5.0, 16.1] for the
  split, winter wheat −0.9 % [−4.0, 1.8]. The level advantage on wheat is gone over all
  dates (−0.6 % [−2.5, 1.2]), not from 15 June (−7.4 % [−11.7, −3.4]; pattern −8.8 %
  [−14.3, −4.0]).
- The corrections were not run apart, so which one moved which figure is not known.
- Old against new in full: `docs/research/pixel-forecast.md`; ADR-0017.

Decided by the user, 2026-12-21: v2 per pixel keeps drawing the map in v3 (ADR-0017). Nothing
in the map's code was changed.

## P9 — Forecast map endpoint

`POST /api/forecast-map`: field geometry and forecast date; the 10 m grid, each interior
pixel's history from the same window reads, the field forecast and every pixel's
deviation in one batch; progress for the frontend. Edge pixels returned without a
forecast. Timed on a 20 ha field; over a minute → ask the user.

Done 2026-12-14: the response is newline-delimited JSON (`MapProgress` lines, then
`ForecastMapResult` or `MapFailure`); the read spans 1 Aug 2018 to the forecast date
over the union of the parcels at the point since 2019, as the pixel store reads it;
without a deviation part in the model the zone map is carried forward and the note says
so. Timed on wheat site `9317c59e60bf` (22.3 ha, 1946 interior / 284 edge pixels,
2026-05-15), with the pixel store's window cache warm:

| | first request | second, same process | new process (uvicorn) |
|---|---|---|---|
| scene search (STAC, 2022 fill, view angles, mirror match; uncached) | 37.8 s | 36.3 s | 114.1 s |
| window reads from cache + LAI | (in the above, 1.0 s) | | |
| weather and soil 2018-2026 | 38.5 s (cold) | 0.0 s | 7.4 s |
| field forecast + 1946 pixels x 15 steps (zone map; second: 300 trees) | 6.2 s (TiRex-2 load) | 0.5 s | 1.8 s |
| total | 82.7 s | 37.1 s | 123.8 s |

A field whose window reads are not cached reads 8 seasons cold: 1174-1189 s per site in
the wheat collection (`pixels_wheat.log`). Over a minute either way: nothing coarsened
or cached further until the user decides.

Again after P9b (2026-12-14, same field and date, window cache warm, scene search and
site bundle caches empty before the first request; wall time at the client):

| | first request | second, same process | new process (uvicorn) |
|---|---|---|---|
| parcels | 0.2 s | 0.1 s | 0.4 s |
| scene search (9 calendar years; then from `scene_search`) | 77.5 s | 0.0 s | 0.1 s |
| window reads from cache + LAI | 1.4 s | 1.0 s | 1.5 s |
| weather and soil (then from `site`) | 1.1 s | 0.0 s | 0.0 s |
| field forecast + 1946 pixels x 15 steps (zone map) | 8.2 s (TiRex-2 load) | 0.3 s | 2.6 s |
| total | 88.7 s | 1.6 s | 4.9 s |

The first search of a field still takes over a minute (36-114 s in P9: Earth Search and
the Planetary Computer, uncached); the stream now reports it year by year (`search`).

## P10 — Frontend

Map layer: each pixel's forecast departure from the forecast field mean on a selected
date, slider, default the crop's usual peak; edge pixels grey; click a pixel for its fan
in the chart. Field forecast first, map in the background with progress.

Done 2026-12-14. After a field forecast of LAI in a crop's calendar (not of a cell),
the frontend asks `/api/forecast-map` for the same forecast date (the hindcast date,
else the last observation) and reads its stream (`lib/forecastMap.readMapStream`): the
"Forecast map" panel shows the step of five, a progress bar, the time so far and that a
field never read before takes about 20 minutes. When the map is in, the map shows it
instead of the observed grid (an Observed / Forecast switch): each interior pixel's
forecast LAI minus the forecast field mean on the slider's date, on the diverging
scale with its 95th-percentile extent per date; edge pixels in `EDGE_FILL` grey. The
slider opens on the date nearest the crop's usual peak, which the endpoint now returns
(`usual_peak`, the calendar's maximum over the season; `calendar_median` on the map
dates). Clicking an interior pixel draws its fan (field fan x (1 + deviation)) in the
chart in the second series colour, with the usual curve. A map from a model without a
deviation part carries a "Zone-map fallback" warning. Frontend tests: vitest
(`npm test`), 17 on the pure module and 3 on the diverging scale, which drew a cell
below the field mean blue although its comment, the legend and this doc say red (fixed
for the observed grid too).

Browser check 2026-12-14, headless Chrome: against the real API on wheat site
`9317c59e60bf` it did not get through. The 2026 `/api/grid` read was not cached and
stalled on half-closed sockets, and the map stream stopped at scene 277 of 397 with a
500: a scene not in the window cache, and the Planetary Computer token request
(`mirror.sign`) timed out. That error escapes the mirror's fallback to Collection 1.
The drawing was checked against a stub API with this field's real 2026 parcel and
synthetic values: progress, map, edge pixels, slider, pixel fan, zone-map warning.

## P11 — Docs

README results at pixel level (v2 single-pixel numbers as a reference row), the figures,
`docs/research/pixel-forecast.md`, CHANGELOG, AGENTS.md, `docs/frontend.md`.

Done 2026-12-20: the map has its own section in the README (what it shows, how good it is
and against what, time, when there is none, where it fails) and an entry in the CHANGELOG.
Not as planned: the README's main results stay on one pixel per field, because only the 117
wheat sites have been read as whole fields (P2). No screenshot of the map: the ones in
`data/experiments/p8b` and `p8c` are from before the field outlook stood beside the map and
before the corrections of 2026-12-20.

## P9b — Forecast map speed

P9 took 37–124 s on 22 ha (scene search 36–114 s uncached, weather and soil 39 s cold,
forecast under 6 s). Plan, 2026-12-14: cache the scene search and weather/soil per field
so that a repeat request takes seconds; the frontend shows the field forecast first and
loads the map with progress (P10); known fields' maps join the weekly precompute only if
P8 ships the map. A field never read before stays about 20 minutes; the UI says so.

Done 2026-12-14. A field read searches one calendar year at a time, and each search
(Collection 1, the 2022 fill, the mirror) is kept in the cache namespace `scene_search`,
keyed by catalogue, collection, footprint (the field's bounding box, 7 decimals), the
year's start and end, the cloud limit and the item cap; items are kept slim (id,
collection, properties, asset hrefs), 4.4 MB for this field. A later forecast date
searches only its own year again. The site's weather, soil and rotation are kept as one
bundle in `site` (point, start, end; `PointCollector.collect_site`), not kept when
GeoSphere, eBOD or INVEKOS failed; the per-process `lru_cache` is gone. Refresh rule
(`JsonCache.get_range`): a result whose range ended at least `cache_settle_days` (7)
before it was fetched is settled and lives `cache_ttl_days` (30) like every cached
response; a range still open then (ends today, last week or in the future, as every
current season's site bundle does) is fetched again after `cache_open_range_hours` (6).
A failed mirror search is not kept.

## P9c — A timeout in the mirror's URL signing

Found in P10: the SAS token fetch behind `PlanetaryMirror.sign` timed out at scene 277
of 397 of an uncached field, outside the fallback, and the map stream ended with a 500.

Done 2026-12-14. `FieldExtractor._read` counts a signing failure like any mirror
failure: the band is read from Collection 1. The forecast map and `build_pixels.py`
both read through it. After a failed token fetch, `sign` fails at once for
`TOKEN_RETRY_S` (60 s) without asking again, so a token outage costs one timeout, not
one per band of every scene left.
