# Spec: Season forecasts per pixel

Status: agreed 2026-12-12 (grilled, Q1–Q19). Branch `v3/pixel-forecast` from
`release/v2`. Decision record: [ADR-0013](../../adr/0013-pixels-are-the-unit.md).
Tickets: [tickets.md](tickets.md).

**Amended 2026-12-19** ([ADR-0017](../../adr/0017-v2-on-every-pixel-draws-the-map.md),
ticket P8b): the map runs v2 on every pixel's own curve and colours each pixel against the
mean of the pixel forecasts. "Field forecast plus pixel deviation" below describes the
experiment, not the shipped map. After the corrected run of 2026-12-20 (P8c) the user decided
on 2026-12-21 that v2 per pixel keeps drawing it.

## Problem

The season model knows one pixel per field: every site is a single 10 m point at least
~20 m inside its parcel. A field has a sandy corner and a good middle, and the farmer's
question is where it does worse; one pixel per field cannot answer it, because the
model never sees two places of the same field drift apart. The web app reads whole
fields at 10 m but forecasts only one series, the field mean or a selected cell.

## Goal

1. Forecast every interior pixel of a field, so that sub-areas that fall behind or run
   ahead are detected before they show.
2. Every result (backtest tables, README, figures) is computed at pixel level.
3. The web app shows a **forecast map**: a season forecast for every interior pixel.
4. We measure whether the forecast gets the inside of a field right, against the zone
   map the farm already has.

## The model: field forecast plus pixel deviation (Q19)

**pixel forecast = field forecast + deviation forecast**

- **Field forecast.** The v2 season model, unchanged, on the field-mean curve (the mean
  of the field's interior pixels). It carries the level. It sees one curve per field,
  so many pixels cannot overfit it.
- **Deviation forecast.** A second model forecasts each pixel's departure from the
  field mean over the horizon. It is fitted on many pixels per field, because the
  contrasts inside a field are what it has to learn. Its features describe the pixel
  *within its field*:
  - its departure from the field mean so far this season, and its trend over the last
    weeks;
  - its standing in the field in earlier seasons (the zone map per pixel: each earlier
    season measured inside its own crop's season, normalised within the field,
    averaged; `zones.crop_robust_level`);
  - its own history (as the v2 field-history features, per pixel);
  - its distance to the parcel edge;
  - the crop, the origin, the lead, and the field's spread so far (how uneven it is).
- **The bar for the deviation forecast** is the zone map of earlier seasons carried
  forward (and the uniform field, which forecasts no deviation). If it cannot beat the
  zone map, the farm's own map is the better answer and the forecast map shows that.
- The band of a pixel combines the field band and the deviation's own spread.

## Rules (decided)

- **Unit:** the 10 m pixel; the map is 10 m and never coarsened automatically, also on
  large fields (Q7, Q13).
- **Edge pixels** (inside the 10 m edge buffer) are not fitted, scored or forecast; the
  map draws them grey (Q9).
- **History per pixel** from its own earlier seasons; a pixel counts for a season only
  if it lies in that season's parcel (Q3).
- **Training the deviation model:** at most 50 interior pixels per field and season,
  fixed seed; each field weighs the same (Q15).
- **Testing:** all interior pixels; each field weighs the same; intervals by bootstrap
  over fields (Q15).
- **Split** by season as in ADR-0006 (fit 2019–2023, test 2024–2026); a field's pixels
  never straddle the split.
- **Against overfitting to fields with many pixels:** neighbouring pixels are
  near-duplicates, so the effective sample is the number of fields.
  - The deviation trees' `min_samples_leaf` is scaled so that a leaf cannot be built
    from one field; no early stopping on a random split of rows.
  - Checks next to the main run: leave-field-out (fields never seen in the fit, test
    seasons), 1 vs 50 pixels per field on the same fields, and the gap between fit and
    test error.
- **Ship rule** (ADR-0006, ADR-0012, ADR-0013):
  - within the field, the pixel forecast must beat the uniform field **and** the
    prior-years zone map (pattern sharpness, field bootstrap); the deviation features
    are features, so the feature rule applies: a significant pooled gain and no crop
    significantly worse;
  - at level, the pixel forecast is not significantly worse in MAE than v2 on the same
    test pixels.
- **v2 is scored on the same pixel test set** (Q16): v2 applied to each pixel's own
  curve. Its single-pixel numbers stay in the README as a reference row.
- **Web app:** the field forecast comes first, as today; the map follows in the
  background with progress (Q11, Q17).
- **Map display:** each pixel's forecast departure from the forecast field mean on a
  selectable forecast date, slider, default the crop's usual peak; click a pixel for its
  fan in the chart (Q10).
- **Data:** the 488 existing sites, each read as its parcels 2019–2026 at 10 m. The
  within-field evaluation also reports an uneven subset screened from them (variance in
  earlier seasons, as `build_zones.py screen`); the 23 zone fields are among the sites
  and are read again at 10 m (Q5, Q12, Q18).
- **Compute** only in the evenings and at weekends, with `nice`; the collector waits
  through weekday work hours.
- Local only: no push, no MR, until the user says so.

## Design

- **Pixel store** (`pixels.py`). One compressed file per site: every measured pixel of
  one 10 m grid read over the union of the site's parcels, August 2018 to November 2026,
  LAI only; per season a mask of the pixels inside that season's parcel shrunk by the
  edge buffer, and that parcel (crop, geometry). The grid is fixed per site, so a pixel
  is the same place in every season. Weather and soil are the field's, from the site's
  point series.
- **Field-mean curve** per site and season: the mean over that season's interior pixels
  on each date where enough of them were observed. It enters the v2 loader like a point
  series, so the field forecast needs no new code path in the model.
- **Deviation windows** (`forecast/`): per pixel, season and origin, the deviation
  series (pixel minus field mean) up to the origin and its target over the horizon, plus
  the within-field features above. A new feature module, tested on a fixture field.
- **Deviation model.** Gradient-boosted trees on the deviation per horizon step, with the
  same machinery as the correction (`correction.TreeEnsemble`), its own settings
  (scaled `min_samples_leaf`), saved in the model file as an optional part: a v2 file
  without it predicts exactly as before.
- **Sampling and weights** live in the backtest: training samples per field and season
  with a fixed seed; the fit and every summary weight a pixel by
  `1 / n_pixels(field, season)`.
- **Bootstrap over fields.** `v3_compare_backtests.py` and `compare_crps.py` resample
  fields (with all their pixels).
- **Within-field metrics** from `forecast/relational.py` and `zones.py`: pattern
  sharpness against the uniform field, rank correlation, zone pairs, spread ratio; at
  pixel level and at five zones from earlier seasons, so the October zone results are
  comparable.
- **Web app.** A new endpoint takes the 10 m grid the explorer already reads, the
  pixels' history from the same window reads, forecasts the field mean (v2) and the
  deviation of every interior pixel in one batch (the trees are numpy).
- **Layering** (AGENTS.md): reading in `sources/` and `field.py`; series and features in
  `forecast/`; HTTP only in sources.

## Acceptance criteria

1. The pixel store holds all 488 sites for 2019–2026, or lists each missing site with
   its reason.
2. `crop_backtest.py --pixels` runs out of fold: the field forecast on field-mean
   curves, the deviation model on pixels, and v2 on each pixel's own curve, on the same
   test pixels.
3. Every number in the README's results is at pixel level, with field-bootstrap
   intervals; v2's single-pixel numbers are a labelled reference row.
4. The within-field comparison (pixel forecast vs uniform field vs prior-years zone
   map), the overfitting checks and the ship decision are in
   `docs/research/pixel-forecast.md`, with n and intervals.
5. The web app shows the forecast map for a field; on a 20 ha field the time is
   measured and reported (above a minute: ask the user before anything is coarsened).
6. A v1 or v2 model file still loads and predicts identically.
7. `uv run pytest -m "not network"`, `ruff` and `mypy src` pass.

## Out

- New crops, new sites, new features for the field forecast: it stays v2's.
- Merging `release/v2` into `main`, pushing, releases: only on the user's word.
