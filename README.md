# remote-sensing-crop-forecast

[![CI](https://github.com/philkas97/remote-sensing-crop-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/philkas97/remote-sensing-crop-forecast/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Satellite, weather, soil and crop data for any field in Austria — and a forecast of
how its crop will develop until harvest, for twelve crops, with
[TiRex-2](https://github.com/NX-AI/tirex-2).**

- **Data for any point or field.** Sentinel-2 (15 vegetation indices plus LAI, FAPAR
  and FCOVER), daily weather, soil profiles and ten years of crop rotation, from free
  public sources that need no API key or account.
- **A season forecast for every major crop.** From a date in spring or summer to the
  end of the crop's season, with an uncertainty band — measured on held-out seasons
  against the crop's own calendar, zero-shot TiRex-2 and persistence.
- **A web app** to click any Austrian field, see its growth curve and the pattern
  inside it at 10 m, forecast it, and download all of it as CSV or GeoJSON.

![Four winter-wheat fields the model never saw, forecast in mid-April: grey dots are Sentinel-2 leaf area before the forecast date, the blue line and band are the season forecast built on TiRex-2, the dashed orange line is what winter wheat usually does, and crosses are what actually happened. Below, mean error over all 1,994 held-out forecasts: 0.94 for the usual crop curve, 0.85 adjusted to the field, 0.74 for the season forecaster, 13 % lower.](docs/figures/showcase.png)

*Four winter-wheat fields the model never saw, forecast in mid-April 2024 and 2025. These
are **picked** good cases, two below and two above the usual curve (43 of 131 fields
pass the filter in [`scripts/make_showcase.py`](scripts/make_showcase.py); the median
field's error is 0.63, against 0.13–0.23 here). The bars are the honest part: mean
error over every held-out forecast of all 12 crops. Typical cases, one per crop, are
under [Results](#results); forecasts that failed are under
[Where it fails](#where-it-fails).*

## How it works

![How the season forecaster works: the field's leaf area, its crop's calendar and its crop rotation feed five building blocks; boosted trees learn how wrong the anchored calendar will be at each step and shift its band by that much. Below: trained on 2019–2023, each season forecast without itself; scored once on 2024–2026.](docs/figures/architecture.svg)

Three terms, for anyone new to this:

- **Leaf area index (LAI)** is square metres of leaf per square metre of ground: 0 on
  bare soil, 4–6 under a closed wheat or maize canopy. It is estimated from Sentinel-2
  every few days when the sky is clear, and it is what the forecast predicts.
- **The crop calendar** is what a crop usually does: for every day of the year, the
  spread of LAI over all fields of that crop in earlier seasons. Winter wheat peaks in
  late May and is harvested in July; maize peaks in August.
- **[TiRex-2](https://github.com/NX-AI/tirex-2)** is a pretrained time-series model. On
  its own it does not know crop calendars, so it is asked a narrower question: how far
  will this field stay above or below its calendar?

The forecast is built in three steps:

1. **Anchor the calendar at the field.** Take the crop's usual curve, measure how far
   the field sits above or below it at its last clear scene, and let that departure
   fade with a crop-specific timescale (20–60 days). This alone is the strongest
   baseline, the second line of the results table.
2. **Ask TiRex-2 twice**: about the field's departure from the calendar (told which
   scenes are real and which interpolated), and about the raw curve.
3. **Learn what the anchored calendar gets wrong.** Gradient-boosted trees predict,
   step by step, the anchored calendar's error from 43 features: TiRex-2's two
   forecasts, how far the field ran from *its crops'* calendars in earlier seasons (a
   rotation field's maize year is compared with maize), its last clear scenes, the
   season's weather so far (heat sum, rain, water balance), the soil, the place, the
   calendar itself and the lead time. The anchored band is shifted by that correction
   and widened per crop until it holds 80 % of out-of-fold truths. With nothing to go
   on, the trees predict no correction and the calendar stands.

Code: [`forecast/crops.py`](src/remote_sensing_crop_forecast/forecast/crops.py),
[`forecast/season_model.py`](src/remote_sensing_crop_forecast/forecast/season_model.py),
[`forecast/correction.py`](src/remote_sensing_crop_forecast/forecast/correction.py). The fitted
model ships with the package (about 1 MB of JSON, trees included), so the web app and the
CLI forecast without any training data, and without scikit-learn.

## Results

The season forecaster was scored on **1994 forecasts**: every site-year of 12 crops
in the 2024, 2025 and 2026 seasons (~320 fields across Austria), from three fixed
forecast dates per crop to that crop's season end. Everything the scored model was
fitted on comes from 2019–2023; the shipped model is refitted on all seasons.

| model, all 12 crops pooled | MAE (LAI) | CRPS | 80 % band covers |
|---|---|---|---|
| **Season forecaster** (anchored calendar + learned correction) | **0.74** | **0.59** | 85 % |
| Crop calendar, anchored at the field | 0.85 | 0.66 | 74 % |
| Crop calendar alone | 0.94 | 0.72 | 76 % |
| TiRex-2 on the departure from the calendar | 0.97 | 0.78 | 73 % |
| TiRex-2 zero-shot on the raw curve | 1.26 | 1.01 | 67 % |
| Persistence (last observation) | 1.87 | 1.87 | — |

Paired on the same 1994 forecasts, with 95 % bootstrap intervals, the season
forecaster is **13 % [11, 14] better than the anchored crop calendar**, the strongest
baseline — [10, 15] when the bootstrap resamples whole fields (309) instead of single
forecasts. It is better in each test season on its own (2024: +12 % [10, 14], n = 878;
2025: +10 % [8, 13], n = 879; 2026: +28 % [22, 34], n = 237), and it is 21 % [19, 23]
better than the plain calendar, 42 % [39, 45] better than zero-shot TiRex-2 and 61 %
[58, 63] better than persistence. Its 80 % band holds 75–94 % of the truths per crop
(before calibration: 47–94 %); pooled it is on the wide side, 85 %.

The anchored calendar already does most of the work. The correction on top of it is
what knows *this* field and *this* season: TiRex-2's reading of its departure from the
calendar, the weather so far, the soil, how far the field ran from its crops'
calendars in earlier seasons, and its last scenes. With the field's history blanked
out it still gained 11 % [10, 13] in an exploratory run on the same test seasons; the
web app fetches that history in the background (`/api/history`).

![Six held-out seasons: what the forecaster saw (grey), what it predicted (blue band), the crop's usual curve (dotted), and what actually happened (crosses)](docs/figures/example_forecasts.png)

*Six forecasts on seasons the model never saw, one per crop. Grey: Sentinel-2 LAI before
the forecast date. Blue: the forecast, median and 10–90 %. Dotted: what this crop
usually does. Crosses: what happened.*

![Mean absolute error per crop and forecast date: the season forecaster sits left of the anchored calendar for most crops and dates, well left of zero-shot TiRex-2 and persistence, except for sugar beet from July on](docs/figures/skill_by_crop.png)

| crop | forecast date → season end | n | season forecaster | calendar, anchored | gain [95 %] | TiRex-2 zero-shot | persistence | 80 % band covers |
|---|---|---|---|---|---|---|---|---|
| Winter rye & triticale | 15.4. → 31.7. | 23 | **0.59** | 0.67 | +13 % [-4, +30] | 1.10 | 1.19 | 89 % |
|  | 15.5. → 31.7. | 23 | **0.55** | **0.55** | -1 % [-21, +18] | 0.87 | 1.86 | 88 % |
|  | 15.6. → 31.7. | 23 | **0.25** | 0.28 | +9 % [-12, +29] | 0.43 | 1.23 | 86 % |
| Winter barley | 15.4. → 15.7. | 43 | **0.80** | **0.80** | -0 % [-15, +14] | 1.36 | 1.88 | 80 % |
|  | 15.5. → 15.7. | 43 | **0.64** | 0.66 | +3 % [-4, +11] | 1.33 | 2.65 | 80 % |
|  | 15.6. → 15.7. | 43 | **0.28** | 0.37 | **+23 % [+11, +35]** | 0.81 | 1.55 | 81 % |
| Sunflower & oil pumpkin | 1.6. → 15.9. | 19 | **0.73** | 0.74 | +2 % [-7, +10] | 1.04 | 1.13 | 84 % |
|  | 1.7. → 15.9. | 19 | **0.60** | 0.64 | +7 % [-6, +24] | 0.90 | 1.22 | 90 % |
|  | 1.8. → 15.9. | 19 | **0.43** | 0.51 | +15 % [-5, +32] | 0.75 | 1.35 | 92 % |
| Winter wheat | 15.4. → 31.7. | 210 | **0.71** | 0.93 | **+24 % [+19, +29]** | 1.37 | 1.68 | 94 % |
|  | 15.5. → 31.7. | 210 | **0.54** | 0.76 | **+29 % [+23, +35]** | 0.96 | 1.87 | 94 % |
|  | 15.6. → 31.7. | 210 | **0.30** | 0.39 | **+24 % [+19, +28]** | 1.11 | 2.38 | 94 % |
| Spring cereals | 1.5. → 15.8. | 16 | **0.72** | 0.82 | +12 % [-1, +26] | 1.12 | 1.31 | 93 % |
|  | 1.6. → 15.8. | 16 | **0.55** | 0.70 | **+21 % [+9, +32]** | 0.76 | 1.60 | 94 % |
|  | 1.7. → 15.8. | 16 | **0.51** | 0.57 | +10 % [-3, +23] | 0.88 | 1.73 | 86 % |
| Potato | 1.6. → 15.9. | 10 | **1.02** | 1.10 | +7 % [-0, +12] | 1.21 | 1.76 | 74 % |
|  | 1.7. → 15.9. | 10 | **0.77** | 0.91 | **+15 % [+3, +27]** | 0.86 | 1.48 | 82 % |
|  | 1.8. → 15.9. | 10 | **0.51** | **0.51** | -1 % [-17, +16] | 0.58 | 1.51 | 86 % |
| Winter rapeseed | 15.3. → 15.7. | 17 | **0.77** | 0.92 | **+17 % [+5, +28]** | 2.10 | 1.96 | 86 % |
|  | 15.4. → 15.7. | 17 | **0.82** | 0.83 | +1 % [-24, +26] | 1.24 | 1.63 | 84 % |
|  | 15.5. → 15.7. | 17 | **0.69** | 0.80 | +14 % [-6, +36] | 1.26 | 2.19 | 83 % |
| Soybean | 1.6. → 30.9. | 52 | **0.92** | 0.95 | +3 % [-3, +9] | 1.57 | 1.68 | 82 % |
|  | 1.7. → 30.9. | 52 | **0.88** | 0.92 | +4 % [-4, +13] | 1.39 | 1.75 | 88 % |
|  | 1.8. → 30.9. | 52 | **0.70** | 0.78 | **+11 % [+2, +20]** | 1.14 | 2.24 | 88 % |
| Grain maize | 1.6. → 30.9. | 142 | **0.94** | 1.02 | **+8 % [+4, +13]** | 1.91 | 2.17 | 72 % |
|  | 1.7. → 30.9. | 142 | **0.92** | 1.03 | **+10 % [+5, +16]** | 1.23 | 1.63 | 74 % |
|  | 1.8. → 30.9. | 142 | **0.74** | 0.81 | **+8 % [+3, +13]** | 0.93 | 1.87 | 78 % |
| Silage maize | 1.6. → 15.9. | 72 | **0.94** | 0.97 | +3 % [-3, +10] | 2.11 | 2.43 | 78 % |
|  | 1.7. → 15.9. | 72 | **0.98** | 1.06 | +8 % [-1, +17] | 1.90 | 2.23 | 82 % |
|  | 1.8. → 15.9. | 72 | **0.89** | 1.02 | **+13 % [+5, +20]** | 1.12 | 1.31 | 82 % |
| Grassland & clover grass | 1.5. → 30.9. | 40 | 1.30 | **1.25** | -4 % [-10, +3] | 1.43 | 2.26 | 75 % |
|  | 15.6. → 30.9. | 40 | **1.07** | 1.13 | +5 % [-1, +14] | 1.22 | 1.57 | 79 % |
|  | 1.8. → 30.9. | 39 | **0.98** | 1.05 | +7 % [-1, +16] | 1.22 | 1.27 | 82 % |
| Sugar beet | 1.6. → 15.10. | 21 | **1.40** | 1.57 | **+11 % [+2, +21]** | 1.89 | 2.00 | 82 % |
|  | 1.7. → 15.10. | 21 | 1.31 | 1.58 | **+17 % [+6, +29]** | **1.16** | 1.38 | 82 % |
|  | 1.8. → 15.10. | 21 | 1.21 | 1.50 | **+19 % [+9, +30]** | **0.84** | 1.53 | 84 % |

Mean absolute error of leaf area index (m² leaf per m² ground; a closed canopy is
4–6) from each forecast date to the crop's season end, n site-years per date; the
best value in each row is bold, as is a gain over the anchored calendar whose
interval excludes zero. Every date is its own question — the horizons differ in
length and in the part of the cycle they cross — so they are not averaged. 15 of the
36 dates are significantly better than the anchored calendar, none significantly
worse. CRPS and all pairings: [`docs/results/`](docs/results). Reproduce with
`scripts/crop_backtest.py`.

### Where it fails

Read this before using it. A quarter of the 1994 held-out forecasts are off by more
than 1 LAI on average — three in four for sugar beet, one in two for grassland, one in
eleven for winter wheat.

![Three held-out forecasts that missed: a grassland field mown days after the 5 May 2025 forecast, a soybean field that stayed bare until August 2024 while the forecast grew it normally, and a sugar beet field that peaked in early July 2024 and fell by September while the forecast kept rising](docs/figures/limitations.png)

*Three forecasts that went wrong, picked from the worst of their crop to show how it
fails: a cut, a field that stayed bare (sown late, or re-sown — the data does not say),
and a beet canopy that peaked and fell weeks early. Drawn by
[`scripts/make_showcase.py`](scripts/make_showcase.py) with the model as scored.*

- **Sugar beet from July on.** Beet keeps its canopy until a harvest that can fall
  anywhere from September to November, so its calendar is a poor reference: from
  1 July and 1 August zero-shot TiRex-2 on the raw curve is better (1.16 / 0.84
  against 1.31 / 1.21, 21 site-years each). Its band is now widened by 1.45 and
  covers 82–84 %.
- **Small crops have small samples.** Potato has 10 test site-years per date and a
  scored calendar from 8 fitting seasons (2019–2023; the shipped model is refitted on
  19); peas and field beans (5 fitting seasons) have no calendar yet and fall back to
  zero-shot TiRex-2. Most small-crop dates are not significant either way.
- **Some dates do not gain.** Grassland on 1 May (−4 % [−10, +3], n = 40), winter rye
  on 15 May, potato on 1 August and winter barley on 15 April sit at or just below
  zero — none significantly, but the correction does not help everywhere.
- **Some bands are now too wide.** Calibrated per crop on the fit seasons, the band
  over-covers on the test seasons for winter wheat (94 %) and spring cereals and
  sunflower (up to 92 %): honest, but wider than it needs to be there.
- **The test seasons ripened early.** 2024–2026 senesced earlier than the 2019–2023
  calendar expects, and the correction reads that from the fields' last scenes; part
  of its gain is that shift, which a calendar refitted on more seasons would partly
  absorb.
- **Fields recur across seasons.** The split is by season, so a test field's earlier
  seasons are in the calendar it is scored with — and the correction uses them on
  purpose. Refitting the calendar with each test field's site held out (5 folds by
  site) changes the anchored calendar's MAE by +0.4 % [0.1, 0.8] pooled over the 1994
  forecasts — except potato (+19 %, 30 forecasts), whose 8 fitting seasons cannot
  spare a fifth. The correction's design was also checked with season *and* site
  held out on the fit seasons (+4.0 % against +5.3 % with the season held out only),
  so it does not rest on recognising fields.
- **Management is not in the data.** Cutting dates, ploughing and the harvest date are
  farm decisions; for grassland the calendar is an average over cutting regimes.

### The crop calendars

![Small multiples: the median LAI curve and its 10–90 % range for each of the twelve crops](docs/figures/crop_calendars.png)

The calendar is fitted from every clear Sentinel-2 scene of a crop across Austrian
fields and seasons: nine quantiles of LAI per day of the year. Grouped by **timing**,
not by botany — winter rapeseed and soybean are both "oilseed" in the subsidy
registry, and are never green at the same time.

### What else was tried

Every design decision was made on the 2019–2023 seasons alone, leaving one season out
at a time; the test seasons were scored once per finished candidate.

| design | fit seasons, leave-one-out | test 2024–2026, n = 1994 |
|---|---|---|
| Blend TiRex-2 in at a fixed weight per crop and date (first release) | +0.2 % | +1.6 % [0.5, 2.7] |
| One blend weight for all crops | +0.6 % | — |
| Blend weight per lead time, TiRex-2 told which scenes are real | +1.0 % | +2.2 % [1.6, 2.8] |
| … plus the field's history as an additive shift | +2.4 % | +1.9 % [1.1, 2.8] |
| Slide the calendar in time to match the field | −0.5 to −25 % | — |
| Tree correction | +3.6 % | +11.1 % [9.7, 12.6] |
| … plus the season's weather and the soil | +4.3 % | — |
| **… plus weather, soil and place (shipped)** | **+5.3 %** (season and site held out: +4.0 %) | **+12.7 % [11.1, 14.3]** |
| The same, field history blanked out | — | +11.2 % [9.8, 12.6] |

Gain in MAE over the anchored calendar. The shipped row also calibrates its band per
crop, which cost 0.7 % CRPS on the fit seasons and took per-crop coverage there from
60–83 % to 77–82 %. The test seasons gain more than the fit seasons
for two reasons: their windows nearly always reach three or four earlier seasons of the
field (the fit seasons' often none, as the archive starts in 2018/19), and they ripened
earlier than the 2019–2023 calendar expects, which the correction reads from the last
scenes. The last row is an exploratory run with the field history blanked out, as
for a web-app forecast whose history has not loaded. Details
and the dead ends: [`docs/research/forecasting.md`](docs/research/forecasting.md).

## What the research found

Two months of experiments on Austrian fields, written up in
[`docs/research/`](docs/research) (in German) and [`docs/adr/`](docs/adr). The
findings that shaped the design:

1. **Forecast LAI, not NDVI.** NDVI saturates once a canopy closes: on a maize stand
   in July it rose 16 % while LAI doubled. On 54 clear scenes at two fields, every
   unbounded ratio (LAI, CIre, GCVI, IRECI, MTCI) keeps 64–73 % of its spread in a
   dense canopy, NDVI 23 %.
   → [index-selection.md](docs/research/index-selection.md)
2. **For a whole season, the crop calendar beats every foundation model used raw.**
   Six time-series foundation models (TiRex-2, Chronos-2, TimesFM-2.5/3, Moirai-2,
   Timestral) were run zero-shot on winter wheat (369 forecasts, 123 field-seasons);
   none beat the anchored calendar. A
   general model has never been told that wheat stands at LAI 5–6 in late May and is
   off the field by August.
3. **Forecast the departure from the calendar.** On the same 369 forecasts every one
   of the six models improves on the residual (13–41 %). As a covariate, the same
   curve is worth only 2–10 %.
4. **Covariates are worth a few percent, and most of that is the observation mask.**
   Paired over the same 123 winter-wheat field-seasons: telling the model which steps
   are real observations and which are interpolated gains 2–9 %. Weather adds nothing measurable (−1 to +0.3 %), soil and water balance
   make it worse (−1.5 to −6 %).
5. **Score forecasts made on a date.** A sliding window averaged over the season
   mostly measures stubble and winter. Fixed dates (mid-April, mid-May, mid-June) to a
   fixed season end answer the agronomic question: what does another month of
   observation buy?
6. **Inside a field, the farm's own zone map is hard to beat.** Zones from earlier
   seasons predict which part of a field develops first better than any per-zone
   model forecast (+17 / +26 % over a uniform field in April / May, 23 field-years).
7. **Small samples lie.** On 34 windows covariates looked worthless; on 131 they
   looked helpful; on 2638 they were neutral. Every number in the docs carries its n.
8. **Sentinel-2 Collection 1 has no summer 2022.** The reprocessed collection returns
   no scenes for that season, so 2022 is excluded rather than mixed with the older,
   inconsistent processing baseline.

Fine-tuning was explored too: a homemade head-only TiRex-2 fine-tune
([ADR-0008](docs/adr/0008-homemade-tirex2-finetuning.md)), and Chronos-2 with LoRA on
the residual — the best single result on winter wheat, MAE 0.65 against 0.72 for the
anchored calendar on 30 test fields. Neither is in the shipped model yet: Chronos-2
beat the calendar only in May, with intervals barely clear of zero, and its 80 % band
covered 44–68 %.

## Next steps

There is room left: the satellite's own noise (`scripts/noise_floor.py`, on 13 633
locally straight triplets of clear scenes) is about 0.06 LAI on bare soil and 0.26
under a closed canopy, against a forecast error of 0.74. Ordered by what they should
return for the effort; contributions welcome.

1. **More fields for the small crops** — prepared, not yet run. Potato has 8 fitting
   seasons, sunflower 18, rapeseed 24, sugar beet 28, spring cereals 28; peas and field
   beans (5) have no calendar at all. `scripts/plan_collection.py` counts what each
   crop has and prints the commands for the shortfall: 172 new sites in four crop
   groups, about 12 hours of Sentinel-2 reads.
2. **Fill 2022** — prepared, not yet run. Collection 1 has no 2022; `sentinel-2-l2a`
   has, with the offset flagged per item and the view angles missing, which are taken
   from Collection 1 on the same orbit (`--fill-2022`). On 27 acquisitions clear in
   both collections in 2021 and 2023 the reflectances agree to the fourth decimal and
   LAI to 0.03; `scripts/check_harmonization.py --sites 20` is the check to run before
   training on it. Neither collection on Earth Search reaches back before 2018.
3. **A band per crop and lead time.** Calibrated per crop it now over-covers for winter
   wheat (94 %); with more seasons the scale can follow the lead time too.
4. **Keep a clean holdout.** 2024–2026 have now been looked at. Further choices should
   be made by leaving one of all seven (eight with 2022) seasons out at a time, with
   2027 kept untouched as the next real test.

## Quick start

```bash
git clone https://github.com/philkas97/remote-sensing-crop-forecast.git
cd remote-sensing-crop-forecast
uv sync --all-extras          # Python 3.11+, installs TiRex-2 and torch (CPU is fine)
```

[`uv`](https://docs.astral.sh/uv/) is the package manager. Without the `forecast`
extra (`uv sync --extra api`) everything works except TiRex-2: the season forecast
then uses the anchored crop calendar alone.

### Season forecast at a point

```console
$ uv run rscf season --lat 48.217875 --lon 16.705794 --date 2025-05-15
WINTERWEICHWEIZEN (SNAR 138) -> Winter wheat calendar, corrected by TiRex-2 and 3 earlier season(s) of this field
forecast from 2025-05-15 to 2025-07-31, 115 clear scenes in the history

date             p10     p50     p90   usual   truth
2025-05-29    0.86    2.63    4.51    3.81    4.49
2025-06-08    1.02    2.98    5.01    3.72    3.30
2025-06-18    0.04    1.74    4.26    2.71    2.12
2025-06-28    0.00    0.70    3.18    1.36    0.65
2025-07-08    0.10    0.35    1.64    0.61       .
...                                            (every 10th day shown)
season forecast     MAE 0.41  CRPS 0.41  80% coverage 100%
calendar, anchored  MAE 0.41  CRPS 0.42  80% coverage 100%
persistence         MAE 1.65  CRPS 1.65
```

The crop and its rotation come from the subsidy registry, the history (1500 days by
default, so the correction sees earlier seasons) from Sentinel-2. For a date in
the past the observed values are printed alongside; the first run at a new point
takes a few minutes, after that it is cached. The shipped model was refitted on every
season including 2025, so a past date like this one is a demonstration, not a test —
the held-out skill is the table under [Results](#results).

### The data at a point

```bash
uv run rscf crop   --lat 48.217875 --lon 16.705794 --from 2016 --to 2025   # crop rotation
uv run rscf series --lat 48.217875 --lon 16.705794 --start 2024-04-01 --end 2024-09-30
uv run rscf collect --lat .. --lon .. --start .. --end ..   # everything, as JSON
uv run rscf --help
```

As a library:

```python
from datetime import date
from remote_sensing_crop_forecast import PointQuery
from remote_sensing_crop_forecast.collect import PointCollector, build_growth_series

query = PointQuery(lat=48.217875, lon=16.705794, start=date(2024, 4, 1), end=date(2024, 9, 30))
with PointCollector() as collector:
    bundle = collector.collect(query)

series = build_growth_series(bundle, index="lai", freq="5D")
print(bundle.crops[0].crop_name, bundle.attributions())
```

## Web app

```bash
uv run uvicorn remote_sensing_crop_forecast.api.app:app --port 8000   # backend
cd frontend && npm install && npm run dev                    # http://localhost:5173
```

![The field explorer: a winter-wheat parcel in the Marchfeld on the orthophoto, its LAI on a 10 m grid coloured by departure from the field mean, and below it the season forecast as made on 15 May 2024, with what happened afterwards as crosses](docs/figures/web_app.png)

- **Pick any field** on the 30 cm orthophoto; outlines are the INVEKOS parcels of the
  chosen season.
- **See inside it.** Every Sentinel-2 scene of the season, read on a grid down to the
  native 10 m and clipped to the field boundary, coloured by each cell's departure
  from the field mean — which is where soil, drainage and management show.
- **Forecast it** to the end of its crop's season, with the band and the crop's usual
  curve for comparison. For a season that is already over, the forecast is made
  from one of the crop's forecast dates (15 May for winter wheat) with only the
  observations up to it, and what happened afterwards is drawn as crosses. The
  field's earlier seasons load in the background and join the forecast once in; the
  season's weather and the soil always do.
- **Weather & site**: temperature, rain, growing degree days, soil moisture, the soil
  profile and the crop rotation.
- **Download** the field mean, every cell on every date (CSV), the cells on one date
  (GeoJSON for QGIS), the forecast and the weather. Every file carries its licence
  notices.

Full guide: [docs/frontend.md](docs/frontend.md).

## Data sources

All free, all keyless, all verified with live requests. The traps in each (units,
scaling, parameter names) are in [data-sources.md](docs/research/data-sources.md).

| Domain | Source | Resolution | Coverage |
|---|---|---|---|
| Optical satellite | [Earth Search](https://element84.com/earth-search/) STAC → Sentinel-2 Collection 1 L2A | 10–60 m, ~5 days | 2015– |
| Radar satellite | Sentinel-1 RTC via Microsoft Planetary Computer | 10 m, ~6 days | 2015– |
| Weather (Austria) | [GeoSphere Austria DataHub](https://data.hub.geosphere.at/) — SPARTACUS, INCA, AROME | 1 km | 1961– |
| Weather (derived) | [Open-Meteo](https://open-meteo.com/) — ERA5, soil moisture, ET₀ | ~25 km | 1940– |
| Soil (global) | [ISRIC SoilGrids](https://soilgrids.org/) v2.0 | 250 m | worldwide |
| Soil (Austria) | [BFW eBOD](https://bodenkarte.at/) | field-level | Austria |
| Crop type | [AMA INVEKOS](https://www.ama.at/) via LFRZ OGC API | per parcel and year | 2015– |
| Yield (validation only) | Eurostat `apro_cpshr` | Bundesland | annual |

Every subsidised parcel in Austria is declared each year, so INVEKOS is effectively a
complete crop-type ground truth for every field, queryable by point.

Every external call is cached on disk under `data/cache/`: these are free services
with undocumented rate limits, and a collection replays the same queries many times.
A six-month collection at one point takes about two minutes cold and under a second
warm. `RSCF_CACHE_ENABLED=false` bypasses it; any setting in
[config.py](src/remote_sensing_crop_forecast/config.py) takes an `RSCF_` environment variable.

## Reproducing the results

The collected series are not in the repository (they are ~70 MB and rebuildable).
Collecting them takes hours on a cold cache:

```bash
uv run python scripts/build_sites.py sample && uv run python scripts/build_sites.py collect
uv run python scripts/build_sites.py --out-dir data/wheat sample --groups winter_cereal \
    --snar-codes 138 --stratum wheat --reference-years 2025 2026
uv run python scripts/build_sites.py --out-dir data/wheat collect
uv run python scripts/crop_backtest.py --device mps   # or cpu; ~10-25 min
uv run --extra notebooks python scripts/make_figures.py
uv run --extra notebooks python scripts/make_showcase.py --device mps
```

`crop_backtest.py` writes the tables in `docs/results/` and the shipped model. See
[scripts/README.md](scripts/README.md) for every experiment behind the research notes.

## Project layout

```
src/remote_sensing_crop_forecast/
  sources/      one module per external API, returning SI units
  collect.py    point + date range -> PointBundle (all sources)
  field.py      whole-field extraction on a grid, one windowed read per band and scene
  indices.py, biophysical.py   vegetation indices; LAI/FAPAR/FCOVER (ESA S2ToolBox nets)
  forecast/     windows, baselines, metrics, TiRex-2 adapter, crop calendars, season model
  api/          FastAPI backend of the web app
frontend/       React + MapLibre web app
scripts/        data collection and experiments
docs/           research notes, ADRs, results, figures
```

Development: `uv run pytest -m "not network"`, `uv run ruff check . && uv run ruff
format .`, `uv run mypy src` (strict). See [CONTRIBUTING.md](CONTRIBUTING.md) — and
[AGENTS.md](AGENTS.md), which lists the rules every experiment here follows.

## Licence and attribution

Code: [MIT](LICENSE). The data is not ours, and its licences travel with it —
`PointBundle.attributions()` returns them, and the web app and every download carry
them:

- Contains modified Copernicus Sentinel data
- Crop data: Agrarmarkt Austria (AMA), CC BY 4.0
- Soil map: BFW, bodenkarte.at, CC BY 3.0
- Weather: GeoSphere Austria (CC BY 4.0), Open-Meteo (CC BY 4.0)
- Soil data: ISRIC SoilGrids (CC BY 4.0)
- Basemap: basemap.at (CC BY 4.0)

The shipped season model (`forecast/crop_season_model.json`: crop calendars and the
correction's trees) is derived from the data above — Copernicus Sentinel, AMA
INVEKOS, GeoSphere Austria weather and the BFW soil map — and carries the same
attributions. No raw data is in this repository; everything is fetched from the
sources when you run it.

TiRex-2 is by [NX-AI](https://github.com/NX-AI/tirex-2): code and weights Apache-2.0
(© NXAI GmbH), downloaded from Hugging Face on first use, not redistributed here.
Open-Meteo's free API is for non-commercial use; commercial use needs one of its
plans (its data stays CC BY 4.0). This is a summary, not legal advice — check each
source's terms for your use. If you use this work, please cite it via [CITATION.cff](CITATION.cff).
