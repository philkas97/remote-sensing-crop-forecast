# remote-sensing-crop-forecast

[![CI](https://github.com/philkas97/remote-sensing-crop-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/philkas97/remote-sensing-crop-forecast/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Satellite, weather, soil and crop data for any field in Austria — and a forecast of
how its crop will develop until harvest, for thirteen crops, with
[TiRex-2](https://github.com/NX-AI/tirex-2).**

- **Data for any point or field.** Sentinel-2 (15 vegetation indices plus LAI, FAPAR
  and FCOVER), daily weather, soil profiles and ten years of crop rotation, from free
  public sources that need no API key or account.
- **A season forecast for every major crop.** From a date in spring or summer to the
  end of the crop's season, with an uncertainty band — measured on held-out seasons
  against the crop's own calendar, zero-shot TiRex-2 and persistence.
- **A field outlook on top of it**: management events seen in the curve (a cut
  restarts the forecast, a harvest ends it), expected dates for peak, maturity and
  harvest with a range in days, and a hint when a field runs below its forecast. Each
  comes with its own [measured skill](#the-field-outlook).
- **A web app** to click any Austrian field, see its growth curve and the pattern
  inside it at 10 m, forecast it, and download all of it as CSV or GeoJSON.

![Four winter-wheat fields the model never saw, forecast in mid-April: grey dots are Sentinel-2 leaf area before the forecast date, the blue line and band are the season forecast built on TiRex-2, the dashed orange line is what winter wheat usually does, and crosses are what actually happened. Below, mean error over all 3,416 held-out forecasts: 0.91 for the usual crop curve, 0.80 adjusted to the field, 0.68 for the season forecaster, 16 % lower.](docs/figures/showcase.png)

*Four winter-wheat fields the model never saw, forecast in mid-April 2024 and 2025. These
are **picked** good cases, two below and two above the usual curve (46 of 133 fields
pass the filter in [`scripts/make_showcase.py`](scripts/make_showcase.py); the median
field's error is 0.63, against 0.22–0.46 here). The bars are the honest part: mean
error over every held-out forecast of all 13 crops. Typical cases, one per crop, are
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

The season forecaster was scored on **3416 forecasts**: every site-year of 13 crops
in the 2024, 2025 and 2026 seasons (479 fields across Austria), from three fixed
forecast dates per crop to that crop's season end. Everything the scored model was
fitted on comes from 2019–2023, 2022 included; the shipped model is refitted on all
seasons. The series run on a 5-day grid, so a forecast date is in effect rounded up to
the field's next grid step, at most 4 days later. The last step before it can hold
scenes from up to 3 days after the named date; no scored day is among them.

| model, all 13 crops pooled | MAE (LAI) | CRPS | 80 % band covers |
|---|---|---|---|
| **Season forecaster** (anchored calendar + learned correction) | **0.68** | **0.55** | 87 % |
| Crop calendar, anchored at the field | 0.80 | 0.63 | 79 % |
| TiRex-2 on the departure from the calendar | 0.87 | 0.70 | 74 % |
| Crop calendar alone | 0.91 | 0.70 | 79 % |
| TiRex-2 zero-shot on the raw curve | 1.05 | 0.83 | 70 % |
| Persistence (last observation) | 1.75 | 1.75 | — |

Paired on the same 3416 forecasts, with 95 % bootstrap intervals, the season
forecaster is **16 % [15, 17] better than the anchored crop calendar**, the strongest
baseline — [14, 18] when the bootstrap resamples whole fields (479) instead of single
forecasts. It is better in each test season on its own (2024: +14 % [12, 16],
n = 1361; 2025: +13 % [11, 15], n = 1341; 2026: +25 % [23, 27], n = 714), and it is
26 % [24, 27] better than the plain calendar, 36 % [34, 37] better than zero-shot
TiRex-2 and 61 % [60, 62] better than persistence. Its 80 % band holds 74–92 % of the
truths per crop; pooled it is on the wide side, 87 %.

**What changed in v2.** The same model, fitted on more: the 2022 season, which the
first release had to leave out (see [What the research found](#what-the-research-found),
item 8), and 168 more fields chosen for the small crops, which brings peas and field
beans in as a 13th crop. On the 2021 forecasts of the first release's fields, v2 is
**4.8 % [3.6, 5.9] better than v1** (CRPS 5.0 % [3.9, 6.0]), better in every test
season, and no crop is significantly worse. Every new *feature* tried for v2 — crop
phenology, the EC46 weather outlook, a correction per crop, a band per lead time, the
field's own analog years — failed the shipping rule; they are in the code, switched
off, and under [What else was tried](#what-else-was-tried). All changes: [CHANGELOG.md](CHANGELOG.md).

The anchored calendar already does most of the work. The correction on top of it is
what knows *this* field and *this* season: TiRex-2's reading of its departure from the
calendar, the weather so far, the soil, how far the field ran from its crops'
calendars in earlier seasons, and its last scenes. With the field's history blanked
out it still gained 11 % [10, 13] in an exploratory run on the first release's test
set; the web app fetches that history in the background (`/api/history`).

![Six held-out seasons: what the forecaster saw (grey), what it predicted (blue band), the crop's usual curve (dotted), and what actually happened (crosses)](docs/figures/example_forecasts.png)

*Six forecasts on seasons the model never saw, one per crop. Grey: Sentinel-2 LAI before
the forecast date. Blue: the forecast, median and 10–90 %. Dotted: what this crop
usually does. Crosses: what happened.*

![Mean absolute error per crop and forecast date: the season forecaster sits left of the anchored calendar for nearly every crop and date, well left of zero-shot TiRex-2 and persistence](docs/figures/skill_by_crop.png)

| crop | forecast date → season end | n | season forecaster | calendar, anchored | gain [95 %] | TiRex-2 zero-shot | persistence | 80 % band covers |
|---|---|---|---|---|---|---|---|---|
| Winter rye & triticale | 15.4. → 31.7. | 50 | **0.56** | 0.65 | **+15 % [+3, +27]** | 0.86 | 1.15 | 89 % |
|  | 15.5. → 31.7. | 50 | **0.38** | 0.43 | +11 % [-3, +23] | 0.58 | 1.60 | 88 % |
|  | 15.6. → 31.7. | 50 | **0.26** | 0.33 | **+23 % [+10, +36]** | 0.47 | 1.26 | 83 % |
| Winter barley | 15.4. → 15.7. | 74 | **0.77** | 0.82 | +6 % [-3, +16] | 1.32 | 1.89 | 84 % |
|  | 15.5. → 15.7. | 74 | **0.59** | 0.64 | +8 % [-0, +16] | 1.16 | 2.65 | 79 % |
|  | 15.6. → 15.7. | 74 | **0.26** | 0.36 | **+27 % [+17, +38]** | 0.60 | 1.39 | 82 % |
| Sunflower & oil pumpkin | 1.6. → 15.9. | 52 | **0.66** | 0.72 | **+8 % [+1, +15]** | 0.92 | 1.05 | 89 % |
|  | 1.7. → 15.9. | 52 | **0.58** | 0.69 | **+16 % [+8, +23]** | 0.71 | 1.15 | 90 % |
|  | 1.8. → 15.9. | 52 | **0.45** | 0.51 | **+13 % [+5, +21]** | 0.55 | 1.01 | 91 % |
| Winter wheat | 15.4. → 31.7. | 359 | **0.68** | 0.91 | **+25 % [+21, +28]** | 1.17 | 1.56 | 90 % |
|  | 15.5. → 31.7. | 359 | **0.54** | 0.74 | **+27 % [+23, +31]** | 0.81 | 1.83 | 90 % |
|  | 15.6. → 31.7. | 359 | **0.28** | 0.38 | **+27 % [+23, +30]** | 0.85 | 2.19 | 91 % |
| Spring cereals | 1.5. → 15.8. | 40 | **0.67** | 0.81 | **+17 % [+8, +26]** | 1.03 | 1.25 | 83 % |
|  | 1.6. → 15.8. | 40 | **0.46** | 0.59 | **+22 % [+15, +29]** | 0.64 | 1.78 | 85 % |
|  | 1.7. → 15.8. | 40 | **0.31** | 0.37 | **+16 % [+6, +26]** | 0.62 | 1.49 | 85 % |
| Potato | 1.6. → 15.9. | 18 | **0.81** | 0.92 | **+11 % [+1, +23]** | 0.94 | 1.50 | 88 % |
|  | 1.7. → 15.9. | 18 | 0.64 | 0.70 | +10 % [-3, +23] | **0.61** | 1.37 | 91 % |
|  | 1.8. → 15.9. | 18 | 0.42 | **0.40** | -6 % [-21, +10] | 0.50 | 1.23 | 88 % |
| Peas & field beans | 1.5. → 15.8. | 7 | 0.81 | **0.77** | -5 % [-15, +4] | 0.85 | 1.01 | 74 % |
|  | 1.6. → 15.8. | 7 | **0.84** | 0.93 | **+9 % [+2, +16]** | 0.98 | 1.17 | 78 % |
|  | 1.7. → 15.8. | 7 | **0.82** | 0.92 | **+11 % [+3, +22]** | 0.99 | 1.55 | 70 % |
| Winter rapeseed | 15.3. → 15.7. | 29 | **0.80** | 0.89 | +10 % [-2, +24] | 1.78 | 1.88 | 86 % |
|  | 15.4. → 15.7. | 29 | **0.74** | 0.81 | +9 % [-6, +25] | 1.19 | 1.56 | 90 % |
|  | 15.5. → 15.7. | 29 | **0.71** | 0.74 | +3 % [-11, +17] | 1.10 | 2.04 | 82 % |
| Soybean | 1.6. → 30.9. | 97 | **0.86** | 0.91 | **+6 % [+1, +11]** | 1.40 | 1.61 | 88 % |
|  | 1.7. → 30.9. | 97 | **0.88** | 0.95 | **+8 % [+3, +13]** | 1.26 | 1.68 | 94 % |
|  | 1.8. → 30.9. | 97 | **0.67** | 0.75 | **+12 % [+6, +17]** | 0.96 | 2.13 | 93 % |
| Grain maize | 1.6. → 30.9. | 217 | **0.93** | 1.07 | **+13 % [+10, +17]** | 1.52 | 2.02 | 78 % |
|  | 1.7. → 30.9. | 217 | **0.87** | 1.04 | **+16 % [+11, +21]** | 1.10 | 1.60 | 82 % |
|  | 1.8. → 30.9. | 217 | **0.68** | 0.78 | **+14 % [+9, +18]** | 0.80 | 1.79 | 86 % |
| Silage maize | 1.6. → 15.9. | 87 | **0.97** | 1.04 | **+7 % [+1, +14]** | 1.73 | 2.50 | 81 % |
|  | 1.7. → 15.9. | 87 | **0.94** | 1.07 | **+12 % [+3, +21]** | 1.65 | 2.15 | 87 % |
|  | 1.8. → 15.9. | 87 | **0.81** | 0.97 | **+17 % [+8, +25]** | 0.99 | 1.32 | 90 % |
| Grassland & clover grass | 1.5. → 30.9. | 65 | **1.06** | 1.12 | +5 % [-0, +11] | 1.21 | 1.93 | 82 % |
|  | 15.6. → 30.9. | 65 | **0.95** | 1.08 | **+12 % [+5, +19]** | 1.10 | 1.54 | 84 % |
|  | 1.8. → 30.9. | 64 | **0.83** | 0.96 | **+14 % [+6, +22]** | 0.98 | 1.04 | 86 % |
| Sugar beet | 1.6. → 15.10. | 44 | **1.23** | 1.28 | +4 % [-3, +11] | 1.81 | 2.21 | 82 % |
|  | 1.7. → 15.10. | 44 | **1.02** | 1.21 | **+15 % [+2, +28]** | 1.50 | 1.46 | 89 % |
|  | 1.8. → 15.10. | 44 | **0.90** | 1.09 | **+17 % [+6, +28]** | 0.95 | 1.38 | 93 % |

Mean absolute error of leaf area index (m² leaf per m² ground; a closed canopy is
4–6) from each forecast date to the crop's season end, n site-years per date; the
best value in each row is bold, as is a gain over the anchored calendar whose
interval excludes zero. Every date is its own question — the horizons differ in
length and in the part of the cycle they cross — so they are not averaged. 28 of the
39 dates are significantly better than the anchored calendar, none significantly
worse. Peas and field beans have 7 test site-years per date: read their intervals
as rough. CRPS and all pairings: [`docs/results/`](docs/results). Reproduce with
`scripts/crop_backtest.py`.

### The field outlook

People decide by dates and by "does this field need a look", not by an LAI value. The
field outlook derives these from the forecast and the observed curve in one place
([`forecast/field_outlook.py`](src/remote_sensing_crop_forecast/forecast/field_outlook.py),
[ADR-0015](docs/adr/0015-lai-target-products-derived.md)); the API, the web app and the
weekly precompute all read it there. Every threshold was set on the 2019–2023 seasons,
and the test seasons were scored once. All numbers, in German:
[`docs/research/v3-experiments.md`](docs/research/v3-experiments.md).

**Crop dates.** Peak is the day of the highest LAI, maturity the first day below half of
it, harvest the collapse of the canopy. Scored in days on every forecast date of
2024–2026 from which the date still lay ahead:

| date | forecasts (field-seasons) | error, forecast | error, calendar | gain [95 %] | range holds |
|---|---|---|---|---|---|
| Harvest | 12 069 (774) | **8.0 days** | 9.0 | **1.0 [0.8, 1.2]** | 84 % |
| Maturity | 13 780 (885) | **8.5 days** | 9.1 | **0.6 [0.3, 0.8]** | 86 % |
| Peak | 9854 (1040) | **14.3 days** | 14.7 | 0.4 [0.0, 0.8] | 85 % |

The gain over the crop calendar is real but small. The range is meant to hold 80 % of
the true dates; for harvest it is about three weeks wide. Grassland gets no dates, sugar
beet and potato the peak only, silage maize no maturity.

**Management events.** Fixed rules read cuts, harvests, re-sowings and unexplained drops
from the curve. They were scored against 332 hand labels on 300 field-seasons:

| event | found, all labels | found, high- and medium-confidence labels | what the forecast does |
|---|---|---|---|
| Cut (grassland) | 28 of 36, 78 % [62, 90] | 24 of 29, 83 % [65, 97] | restarts from the new level: +1.6 % [0.4, 2.9] MAE afterwards |
| Harvest | 208 of 248, 84 % [79, 88] | 95 of 114, 83 % [75, 90] | ends |
| Re-sowing, bare field | 0 of 17 | 0 of 16 | nothing, flag only |
| Unexplained drop | 2 of 15 | 2 of 9 | nothing, flag only |

An event is reported 11 days [8, 12] after it happened (median), and 44 % of that delay
is cloud. One labeller, an AI agent, made all labels from the curves and satellite
images; the project owner looked through a sample and accepted the labels as a whole,
without a verdict per case. Nearly half are marked low-confidence, because the curve
does not say what happened.

<!-- The README describes the departure alert here only. The numbers also live in
     departure.SHIPPED_SKILL, which the API sends with every alert. -->
**Departure alert: a hint, not a warning to act on.** It comes on when three clear
observations in a row lie below the 30 % edge of the forecast made before them. On 1110
field-seasons of 2024–2026:

| precision | recall | median lead | against fields picked at random |
|---|---|---|---|
| 0.19 [0.15, 0.23] | 0.45 [0.37, 0.53] | 79 days [74, 83] before the season end | 1.26 times as often right [1.06, 1.45] |

It caught a little under half of the seasons that ended in the lowest tenth of their
crop, but four of five alerts were for a season that did not. Use it to choose where to
look first. The web app and the API show it as a hint, with these numbers.

### Where it fails

Read this before using it. A fifth of the 3416 held-out forecasts are off by more
than 1 LAI on average — one in two for sugar beet, one in three for grassland and
maize, one in twelve for winter wheat.

![Three held-out forecasts that missed: a grassland field mown days after the 5 May 2025 forecast, a soybean field that stayed bare until August 2024 while the forecast grew it normally, and a sugar beet field that peaked in early July 2024 and fell by September while the forecast kept rising](docs/figures/limitations.png)

*Three forecasts that went wrong, picked from the worst of their crop to show how it
fails: a cut, a field that stayed bare (sown late, or re-sown — the data does not say),
and a beet canopy that peaked and fell weeks early. Drawn by
[`scripts/make_showcase.py`](scripts/make_showcase.py) with the model as scored.*

- **Sugar beet is still the hardest crop.** Beet keeps its canopy until a harvest
  that can fall anywhere from September to November, so its calendar is a poor
  reference. In the first release zero-shot TiRex-2 beat the forecaster on it from
  July on; with twice the beet fields that is gone (1.02 / 0.90 against 1.50 / 0.95,
  44 site-years each), but its errors are still the largest.
- **Small crops have small samples.** Peas and field beans have 7 test site-years per
  date, potato 18, rapeseed 29. Most small-crop dates are not significant either way.
- **Some dates do not gain.** Potato on 1 August (−6 % [−21, +10], n = 18) and peas
  and field beans on 1 May (−5 % [−15, +4], n = 7) sit below zero, rapeseed on 15 May
  and sugar beet on 1 June barely above — none significantly, but the correction does
  not help everywhere.
- **Some bands are too wide, one too narrow.** Calibrated per crop on the fit seasons,
  the band over-covers on the test seasons for soybean and sugar beet from July on and
  for winter wheat and sunflower (90–94 %), and under-covers for peas and field beans
  (70–78 %).
- **The test seasons ripened early.** 2024–2026 senesced earlier than the 2019–2023
  calendar expects, and the correction reads that from the fields' last scenes; part
  of its gain is that shift, which a calendar refitted on more seasons would partly
  absorb.
- **Fields recur across seasons.** The split is by season, so a test field's earlier
  seasons are in the calendar it is scored with — and the correction uses them on
  purpose. Refitting the calendar with each test field's site held out (5 folds by
  site) changed the anchored calendar's MAE by +0.4 % [0.1, 0.8] pooled over the first
  release's 1994 forecasts — except potato (+19 %, 30 forecasts), whose 8 fitting
  seasons then could not spare a fifth. The correction's design was also checked with season *and* site
  held out on the fit seasons (+4.0 % against +5.3 % with the season held out only),
  so it does not rest on recognising fields.
- **Management is not in the data.** Cutting dates, ploughing and the harvest date are
  farm decisions; for grassland the calendar is an average over cutting regimes. A cut
  or a harvest is only seen after it has happened.
- **Re-sown and bare fields go unnoticed.** The rules found none of the 17 labelled
  ones. Restarting the forecast on what they did report made it 85 % worse [5, 197], so
  a re-sowing is only flagged. The soybean field in the figure above would fail the
  same way today.
- **Grain maize harvest comes earlier than forecast**, by 11 days on average in
  2024–2026, and its range holds only 71 % of the dates. Silage maize peaks are 34 days
  off, with the calendar just as far.

### The crop calendars

![Small multiples: the median LAI curve and its 10–90 % range for each of the thirteen crops](docs/figures/crop_calendars.png)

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

#### In v2

The same protocol, with one rule written down before the runs
([`docs/specs/v2/spec.md`](docs/specs/v2/spec.md)): a new feature or method ships only
if it gains significantly pooled *and* no crop gets significantly worse; more data
ships if it is not significantly worse. Each line is one full backtest against the
model before it, paired on the same forecasts, with a bootstrap over site-seasons.

| tried for v2 | test 2024–2026 | verdict |
|---|---|---|
| **2022 as a fifth fit season** | **+3.7 % [2.5, 4.9]**; soybean −6.4 % [−11.6, −1.0] | shipped (data) |
| **168 more fields for the small crops**, peas and field beans as a 13th crop | **+1.1 % [0.3, 1.8]** on the first release's fields; soybean back to +4.6 % | shipped (data) |
| Crop phenology: thermal time per crop (Wang–Engel), vernalisation | +4.7 % [2.8, 6.4], but 2024 alone (+11.8 %); 2025 −2.1 %, soybean −11.2 %, sunflower −13.9 % | off |
| … with each crop free to drop it | +5.0 % [3.1, 6.7]; soybean and sunflower still worse | off |
| The EC46 weather outlook for the next six weeks | +0.8 % [0.3, 1.3]; 2024 +3.2 %, 2025 −1.3 %, 2026 −0.6 %; soybean −2.2 %, peas and field beans −2.1 % | off |
| Perfect weather over the horizon (an oracle, upper bound) | +4.2 % [3.4, 5.2] | — |
| The season's development lead over the wheat calendar (`dev_anom`) | −0.5 % [−1.0, −0.1] | dropped |
| AlphaEarth satellite embeddings of the field | −0.5 % to +0.1 % | dropped |
| The field's own analog years (same crop, same day, earlier seasons) | +0.6 % [0.1, 1.2] before the extra fields, +0.4 % [−0.2, 0.9] after | off |
| Trees and settings of its own per crop | −0.2 % [−0.8, 0.3] | off |
| A band per crop *and* lead time | MAE ±0; CRPS +0.5 % [0.4, 0.6], three crops worse | off |

Gain in MAE. "Dropped" lives on only as an experiment script under
`scripts/experiments/`. "Off" means the code ships switched off, as an optional feature group of
the correction ([ADR-0010](docs/adr/0010-optional-feature-groups.md)):
`crop_backtest.py --features phenology weather_outlook field_analog`, `--per-crop`,
`--band-by-lead`. The weather lines share one pattern: trees fitted with a warm, early
season learn a link that holds in 2024 and turns in 2025. Even perfect knowledge of the
weather over the horizon is worth only 4 %, because a field's canopy depends more on
the field than on the coming weeks; the real outlook is worth about a fifth of that
(+0.8 %), and not reliably. The satellite embeddings (Google's AlphaEarth, 64 numbers per 10 m
pixel and year) know nothing about a field that its own Sentinel-2 curve and the soil
map do not already say. All numbers, the reasons, and how to rerun each line:
[`docs/research/v2-experiments.md`](docs/research/v2-experiments.md) (in German).

#### In v3

v3 asked what makes the forecast usable on any day, not what makes it more accurate. A
third rule joined the two above ([ADR-0014](docs/adr/0014-capabilities-ship-if-not-worse.md)):
a new *capability* ships if nothing gets significantly worse.

| tried for v3 | test 2024–2026 | verdict |
|---|---|---|
| Correction and band refitted on every 5-day step | −0.1 % [−0.8, 0.5] on every date, **−0.7 % [−1.3, −0.2]** on the old dates; grain maize, sugar beet, potato worse | off (`--all-origins`) |
| A band per crop and lead time, fitted on every date | CRPS +0.8 % [0.7, 0.9], silage maize −0.3 % [−0.4, −0.3]; 4 of 13 crops hold 75–85 %, as before | off |
| **Restart after a cut** | **+1.6 % [0.4, 2.9]** on 1063 forecasts after a cut | shipped |
| Restart after a re-sowing | −85 % [−197, −5] on 86 forecasts | off, flagged only |
| **Harvest range from the 20/80 % edges**, chosen out of fold on the fit seasons | holds 84 % instead of 68 % | shipped |
| A TiRex-2 fine-tune: one small adapter shared by all crops | +0.2 % [−0.2, 0.6]; 2024 +1.4 %, 2025 −0.9 % | off (`--adapter`) |
| A productivity index (absorbed radiation) against the official yields | year-to-year r = 0.35 for winter wheat, 0.45 for grain maize; 0.5 was the bar set beforehand | dropped |
| Sentinel-1 radar for event detection | not built: clouds cause 44 % of the delay, the bar was half | — |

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
   no scenes for that season. `sentinel-2-l2a` has them, with the offset flagged per
   item and the view angles taken from Collection 1 on the same orbit; on 1217 pairs
   clear in both collections LAI agrees to 0.02 (MAE,
   [`docs/results/harmonization.csv`](docs/results/harmonization.csv)). The first
   release left 2022 out; v2 fits on it (`build_sites.py collect --fill-2022`).

Fine-tuning was explored too: a homemade head-only TiRex-2 fine-tune
([ADR-0008](docs/adr/0008-homemade-tirex2-finetuning.md)), and Chronos-2 with LoRA on
the residual — the best single result on winter wheat, MAE 0.65 against 0.72 for the
anchored calendar on 30 test fields. Neither is in the shipped model: Chronos-2
beat the calendar only in May, with intervals barely clear of zero, and its 80 % band
covered 44–68 %.

## Next steps

There is room left: the satellite's own noise (`scripts/noise_floor.py`, on 13 633
locally straight triplets of clear scenes) is about 0.06 LAI on bare soil and 0.26
under a closed canopy, against a forecast error of 0.68. Ordered by what they should
return for the effort; contributions welcome.

1. **Score on 2027.** 2024–2026 have now been looked at by two releases. The weather
   and phenology features gained in 2024 and lost in 2025; a season none of the
   choices was made on is the test that decides whether any of them ships.
2. **Soil moisture at the forecast date** from EC46's land fields or ERA5-Land, the
   one weather quantity the oracle above did not cover. The fields are partly
   downloaded (ADR-0009, a free ECMWF account).
3. **More fields still.** Potato (26 fitting seasons) and peas and field beans (68,
   but 7 test site-years per date) remain the thinnest; `scripts/plan_collection.py`
   prints the commands for the shortfall.
4. **See re-sown and bare fields.** The emergence threshold sits in the noise of bare
   soil, and winter crops are not checked at all; both are cheap to fix on the tuning
   half of the labels. A learned detector needs more than the 17 and 15 labels there are.
5. **Another look at fine-tuning, on 2027.** The shared adapter made TiRex-2's own
   forecast of the departure 14 % better on held-out fit seasons, and almost none of it
   reached the season forecast. Chronos-2 with LoRA, the best single result on winter
   wheat (see above), was not tried inside the correction.

## Weekly weather outlook (research)

Alongside the season forecast, a research module asks how well the next one to six
weeks can be forecast for nine Austrian arable regions — warmer, wetter or drier than
usual — scored against SPARTACUS at 1 km, as quintile probabilities, the way the
AI Weather Quest scores them. Short version:
without a weather model almost nothing is known beyond week 1; ECMWF's EC46 knows
temperature well in week 1 (RPSS 0.50) and a little in weeks 3–4 (0.08), and
precipitation not at all from week 3. Blending EC46 with the 40-year trend, one weight
per lead (`blend40`), was the best of everything tried; EMOS, a multi-model mix of
NCEP, CNRM and ECCC, and calibration on 20 years of reforecasts all came out
significantly worse. Heat days (≥ 30 °C) in weeks 3–4 of summer keep real skill
(RPSS +0.13). Code: [`subseasonal.py`](src/remote_sensing_crop_forecast/subseasonal.py),
[`sources/s2s.py`](src/remote_sensing_crop_forecast/sources/s2s.py),
`scripts/subseasonal_*.py`; the archive needs a free ECMWF account
([ADR-0009](docs/adr/0009-s2s-archive-behind-a-free-account.md)); write-up in
[`docs/research/subseasonal-austria.md`](docs/research/subseasonal-austria.md) (in
German).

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
- **Read the [field outlook](#the-field-outlook)** under the curve: what happened on the
  field so far, and the expected crop dates with their range.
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

The collected series are not in the repository (about 100 MB and rebuildable).
Collecting them takes a day or two on a cold cache:

```bash
uv run python scripts/build_sites.py sample
uv run python scripts/build_sites.py collect --fill-2022
uv run python scripts/build_sites.py --out-dir data/wheat sample --groups winter_cereal \
    --snar-codes 138 --stratum wheat --reference-years 2025 2026
uv run python scripts/build_sites.py --out-dir data/wheat collect --fill-2022
uv run python scripts/plan_collection.py --with-2022   # prints the commands for data/extra_*
uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \
    --fit-years 2019 2020 2021 2022 2023 \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal       # ~30 min on mps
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
