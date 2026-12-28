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
  harvest with a range in days. Each comes with its own [measured skill](#the-field-outlook).
- **A forecast map** of which parts of a field will fall behind the rest, with a
  forecast for every 10 m pixel. [How good it is](#the-forecast-map) was measured on
  wheat sites only.
- **A web app** to click any Austrian field, see its growth curve and the pattern
  inside it at 10 m, forecast it, and download the data as CSV or GeoJSON.

![Four winter-wheat fields the model never saw, forecast in mid-April: grey dots are Sentinel-2 leaf area before the forecast date, the blue line and band are the season forecast built on TiRex-2, the dashed orange line is what winter wheat usually does, and crosses are what actually happened. Below, mean error over all 3,428 held-out forecasts: 0.90 for the usual crop curve, 0.79 adjusted to the field, 0.67 for the season forecaster, 15 % lower.](docs/figures/showcase.png)

*Four winter-wheat fields the model never saw, forecast in mid-April 2024 and 2025. These
are **picked** good cases, two below and two above the usual curve (42 of 133 fields
pass the filter in [`scripts/make_showcase.py`](scripts/make_showcase.py), but the last
one drawn no longer does: 13 of its 15 observations lie in the band; the median field's
error is 0.64, against 0.25–0.43 here). The bars are the honest part: mean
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
   fade with a crop-specific timescale (20–45 days). This alone is the strongest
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

The season forecaster was scored on every site-year of 13 crops in the 2024, 2025 and
2026 seasons: 1143 field-seasons on 479 fields across Austria. A forecast can be made
on any day, so there are two counts:

- **every date**: each 5-day step from the crop's first forecast date to its season
  end, **25 151 forecasts**;
- **the named dates**: the three fixed dates per crop that v1 and v2 were scored on,
  **3428 forecasts**.

Everything the scored model was fitted on comes from 2019–2023; the shipped model is
refitted on all seasons. The series run on a 5-day grid, so a forecast date is in effect
rounded up to the field's next grid step, at most 4 days later. The last step before it
can hold scenes from up to 3 days after the named date; no scored day is among them.

| model, all 13 crops pooled | MAE (LAI), every date | CRPS | 80 % band covers | MAE (LAI), named dates | CRPS | 80 % band covers |
|---|---|---|---|---|---|---|
| **Season forecaster** (anchored calendar + learned correction) | **0.58** | **0.46** | 85 % | **0.67** | **0.54** | 85 % |
| Crop calendar, anchored at the field | 0.67 | 0.52 | 80 % | 0.79 | 0.62 | 79 % |
| TiRex-2 on the departure from the calendar | 0.74 | 0.59 | 75 % | 0.88 | 0.70 | 74 % |
| Crop calendar alone | 0.80 | 0.61 | 79 % | 0.90 | 0.68 | 80 % |
| TiRex-2 zero-shot on the raw curve | 0.85 | 0.68 | 71 % | 1.07 | 0.84 | 69 % |
| Persistence (last observation) | 1.47 | 1.47 | — | 1.77 | 1.77 | — |

Against the anchored crop calendar, the strongest baseline, the season forecaster is
**13 % [12, 15] better on every date and 15 % [13, 16] on the named dates**. All
intervals are 95 %, from a paired bootstrap that resamples whole field-seasons. It is
better in each test season on its own:

| gain over the anchored calendar | every date | named dates |
|---|---|---|
| 2024 | +13 % [11, 15] | +12 % [10, 15] |
| 2025 | +10 % [7, 12] | +13 % [10, 16] |
| 2026 | +22 % [19, 26] | +24 % [21, 27] |

On every date it is also 28 % [26, 30] better than the plain calendar, 32 % [30, 35]
better than zero-shot TiRex-2 and 61 % [59, 62] better than persistence. For sugar beet
(+0.5 % [−10, 10]) and potato (+5 % [−8, 16]) the gain on every date is not significant.

**What the backtest counts that the app does not serve.** The scores on every date
ignore cuts and harvests. Of the 25 151 forecasts, 15.3 % were made after a detected
harvest, where the app serves none, and 4.2 % after a detected cut, where the app
restarts and the backtest does not (56 % of the grassland forecasts). On the named dates
it is 3.8 % and 2.4 %.

**Corrected on 2026-12-20.** Up to then the scores had a fault, in both earlier releases
too: whether the last scene before a forecast date was kept or struck as a haze spike
depended on the scene after it. Contexts now hold only what was known on the date. The
model was refitted and scored again with no other change. The gain over the anchored
calendar fell from 14.0 % to 13.4 % on every date and from 15.0 % to 14.9 % on the named
ones. Figures from earlier releases and for what was tried and left out, below, were
measured before the correction, unless a line says otherwise.

**What changed in v3.** Two things in the data, none in the method:

- **Peas and field beans under their current codes.** The registry has used new codes
  since 2023, which the first two releases did not read. Their test site-years go from
  7 to 11. On the same forecasts this model is as good as v2's (0.00 % [−0.01, 0.00]).
- **203 more fields in the fit**, drawn for peas and field beans, potato and rapeseed.
  On the 479 fields above, the model is as good as without them on every date (+0.1 %
  [−0.4, 0.7]) and **0.7 % [0.2, 1.2] better** on the named ones. That is uneven: on
  every date 2024 gains 1.1 % and 2026 2.2 %, but **2025 is significantly worse, −1.7 %
  [−2.6, −0.9]**, and so are **spring cereals, −2.0 % [−4.3, −0.2]**, about 0.01 LAI.
  The crops the fields were drawn for did not gain significantly: potato +0.6 %
  [−2.9, 4.1], peas and field beans +0.8 % [−4.0, 4.1], rapeseed +0.6 % [−1.6, 2.8].
  The fields ship because the rule for data asks that the pooled result is not
  significantly worse.

The gain over the anchored calendar is smaller than v2's method reaches without the new
fields (14 % [13, 16] on every date, 16 % [14, 17] on the named ones), although the
forecast is no worse: the calendar is fitted on the new fields too, and improved more.
The new fields are scored apart: on their own 12 041 forecasts (197 fields, 554
field-seasons) the forecaster is 18 % [15, 20] better than the anchored calendar. All
changes: [CHANGELOG.md](CHANGELOG.md).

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
| Winter rye & triticale | 15.4. → 31.7. | 50 | **0.56** | 0.66 | **+15 % [+3, +27]** | 0.86 | 1.15 | 87 % |
|  | 15.5. → 31.7. | 50 | **0.37** | 0.44 | **+17 % [+3, +30]** | 0.59 | 1.63 | 87 % |
|  | 15.6. → 31.7. | 50 | **0.23** | 0.29 | **+21 % [+8, +33]** | 0.47 | 1.26 | 87 % |
| Winter barley | 15.4. → 15.7. | 74 | **0.77** | 0.82 | +6 % [−3, +14] | 1.32 | 1.89 | 82 % |
|  | 15.5. → 15.7. | 74 | **0.59** | 0.63 | +7 % [−1, +15] | 1.28 | 2.64 | 78 % |
|  | 15.6. → 15.7. | 74 | **0.26** | 0.36 | **+26 % [+17, +36]** | 0.60 | 1.41 | 81 % |
| Sunflower & oil pumpkin | 1.6. → 15.9. | 52 | **0.66** | 0.72 | **+8 % [+2, +14]** | 0.96 | 1.09 | 88 % |
|  | 1.7. → 15.9. | 52 | **0.58** | 0.69 | **+16 % [+7, +25]** | 0.70 | 1.13 | 92 % |
|  | 1.8. → 15.9. | 52 | **0.45** | 0.51 | **+12 % [+3, +20]** | 0.69 | 1.16 | 93 % |
| Winter wheat | 15.4. → 31.7. | 359 | **0.68** | 0.90 | **+25 % [+20, +29]** | 1.16 | 1.56 | 85 % |
|  | 15.5. → 31.7. | 359 | **0.52** | 0.72 | **+28 % [+23, +33]** | 0.82 | 1.83 | 85 % |
|  | 15.6. → 31.7. | 359 | **0.28** | 0.37 | **+24 % [+20, +28]** | 0.86 | 2.18 | 86 % |
| Spring cereals | 1.5. → 15.8. | 40 | **0.66** | 0.81 | **+18 % [+8, +27]** | 1.03 | 1.25 | 84 % |
|  | 1.6. → 15.8. | 40 | **0.46** | 0.59 | **+22 % [+15, +30]** | 0.64 | 1.81 | 85 % |
|  | 1.7. → 15.8. | 40 | **0.35** | 0.37 | +7 % [−3, +18] | 0.61 | 1.53 | 82 % |
| Potato | 1.6. → 15.9. | 18 | **0.84** | 0.93 | **+10 % [+1, +21]** | 0.94 | 1.50 | 81 % |
|  | 1.7. → 15.9. | 18 | **0.64** | 0.71 | +9 % [−6, +25] | 0.80 | 1.38 | 91 % |
|  | 1.8. → 15.9. | 18 | 0.43 | **0.38** | −13 % [−33, +7] | 0.52 | 1.24 | 85 % |
| Peas & field beans | 1.5. → 15.8. | 11 | **0.72** | 0.81 | +11 % [−3, +26] | 0.86 | 1.49 | 81 % |
|  | 1.6. → 15.8. | 11 | **0.77** | 0.90 | **+15 % [+8, +24]** | 0.81 | 1.72 | 74 % |
|  | 1.7. → 15.8. | 11 | **0.57** | 0.66 | **+14 % [+6, +25]** | 0.70 | 1.23 | 80 % |
| Winter rapeseed | 15.3. → 15.7. | 29 | **0.82** | 0.88 | +7 % [−4, +18] | 1.78 | 1.95 | 85 % |
|  | 15.4. → 15.7. | 29 | **0.74** | 0.82 | +10 % [−2, +23] | 1.27 | 1.64 | 88 % |
|  | 15.5. → 15.7. | 29 | **0.65** | 0.72 | +10 % [−4, +24] | 1.32 | 2.22 | 84 % |
| Soybean | 1.6. → 30.9. | 97 | **0.86** | 0.91 | **+6 % [+2, +10]** | 1.40 | 1.61 | 85 % |
|  | 1.7. → 30.9. | 97 | **0.87** | 0.94 | **+7 % [+2, +12]** | 1.27 | 1.68 | 91 % |
|  | 1.8. → 30.9. | 97 | **0.69** | 0.78 | **+12 % [+6, +18]** | 1.03 | 2.19 | 90 % |
| Grain maize | 1.6. → 30.9. | 217 | **0.93** | 1.06 | **+12 % [+8, +16]** | 1.52 | 2.02 | 77 % |
|  | 1.7. → 30.9. | 217 | **0.86** | 1.01 | **+14 % [+9, +19]** | 1.10 | 1.61 | 83 % |
|  | 1.8. → 30.9. | 217 | **0.69** | 0.78 | **+12 % [+7, +16]** | 0.81 | 1.82 | 87 % |
| Silage maize | 1.6. → 15.9. | 87 | **0.95** | 1.04 | **+8 % [+3, +14]** | 1.73 | 2.46 | 85 % |
|  | 1.7. → 15.9. | 87 | **0.94** | 1.07 | **+12 % [+4, +20]** | 1.67 | 2.17 | 89 % |
|  | 1.8. → 15.9. | 87 | **0.83** | 0.98 | **+15 % [+7, +23]** | 1.06 | 1.36 | 92 % |
| Grassland & clover grass | 1.5. → 30.9. | 65 | **1.06** | 1.13 | **+6 % [+1, +11]** | 1.23 | 1.92 | 84 % |
|  | 15.6. → 30.9. | 65 | **0.95** | 1.06 | **+10 % [+3, +18]** | 1.09 | 1.51 | 83 % |
|  | 1.8. → 30.9. | 64 | **0.83** | 0.90 | **+8 % [+1, +14]** | 0.99 | 1.10 | 83 % |
| Sugar beet | 1.6. → 15.10. | 44 | **1.19** | 1.22 | +3 % [−4, +10] | 1.81 | 2.21 | 80 % |
|  | 1.7. → 15.10. | 44 | **1.00** | 1.12 | +10 % [−4, +23] | 1.48 | 1.69 | 87 % |
|  | 1.8. → 15.10. | 44 | **0.90** | 1.00 | +10 % [−2, +21] | 0.99 | 1.56 | 85 % |

Mean absolute error of leaf area index (m² leaf per m² ground; a closed canopy is
4–6) from each forecast date to the crop's season end, n site-years per date; the
best value in each row is bold, as is a gain over the anchored calendar whose
interval excludes zero. Every date is its own question — the horizons differ in
length and in the part of the cycle they cross — so they are not averaged. 27 of the
39 dates are significantly better than the anchored calendar, none significantly
worse. Peas and field beans have 11 test site-years per date: read their intervals
as rough. CRPS, every date, the new fields and all pairings:
[`docs/results/`](docs/results). Reproduce with `scripts/crop_backtest.py`.

### The field outlook

People decide by dates and by "does this field need a look", not by an LAI value. The
field outlook derives these from the forecast and the observed curve in one place
([`forecast/field_outlook.py`](src/remote_sensing_crop_forecast/forecast/field_outlook.py),
[ADR-0015](docs/adr/0015-lai-target-products-derived.md)); the API, the web app and the
weekly precompute all read it there. Every threshold was set on the 2019–2023 seasons
and kept when the model was refitted; the scores are the shipped model's. All numbers, in German:
[`docs/research/v3-experiments.md`](docs/research/v3-experiments.md).

**Crop dates.** Peak is the day of the highest LAI, maturity the first day below half of
it, harvest the collapse of the canopy. Scored in days on every forecast date of
2024–2026 from which the date still lay ahead:

| date | forecasts (field-seasons) | error, forecast | error, calendar | gain [95 %] | range holds |
|---|---|---|---|---|---|
| Harvest | 12 105 (778) | **8.1 days** | 9.0 | **1.0 [0.7, 1.2]** | 82 % |
| Maturity | 13 829 (889) | **8.5 days** | 9.2 | **0.6 [0.4, 0.9]** | 84 % |
| Peak | 9877 (1043) | **14.2 days** | 14.9 | **0.7 [0.4, 1.0]** | 85 % |

The gain over the crop calendar is real but small. The range is meant to hold 80 % of
the true dates; for harvest it is about three weeks wide. Grassland gets no dates, sugar
beet and potato the peak only, silage maize no maturity.

**Management events.** Fixed rules read cuts, harvests, re-sowings and unexplained drops
from the curve. They were scored against 332 hand labels on 300 field-seasons (316 events and 16
field-seasons without one):

| event | found, all labels | found, high- and medium-confidence labels | what the forecast does |
|---|---|---|---|
| Cut (grassland) | 28 of 36, 78 % [62, 90] | 24 of 29, 83 % [65, 97] | restarts from the new level: +2.4 % [1.5, 3.5] MAE afterwards |
| Harvest | 207 of 248, 83 % [78, 88] | 95 of 114, 83 % [75, 90] | ends |
| Re-sowing, bare field | 0 of 17 | 0 of 16 | nothing, flag only |
| Unexplained drop | 2 of 15 | 2 of 9 | nothing, flag only |

An event is reported 11 days [9, 12] after it happened (median), and 44 % of that delay
is cloud. One labeller, an AI agent, made all labels from the curves and satellite
images; the project owner looked through a sample and accepted the labels as a whole,
without a verdict per case. Nearly half are marked low-confidence, because the curve
does not say what happened.

<!-- The README describes the departure alert here only. The numbers also live in
     departure.SHIPPED_SKILL, which the API sends with every alert when it is on. -->
**Departure alert: off in v3.** It is in the code but not served: `RSCF_DEPARTURE_ALERT=true`
switches it on for the API, the web app and the weekly precompute. It comes on when three clear
observations in a row lie below the 30 % edge of the forecast made before them. On 1114
field-seasons of 2024–2026:

| precision | recall | median lead | against fields picked at random |
|---|---|---|---|
| 0.17 [0.14, 0.21] | 0.49 [0.42, 0.57] | 81 days [77, 84] before the season end | 1.17 times as often right [1.00, 1.34] |

It caught just under half of the seasons that ended in the lowest tenth of their crop,
but five of six alerts were for a season that did not, and it was barely better than
picking fields at random. In 2025 it was worse (precision 0.05, with 6 % bad seasons). Use it to choose where to
look first, if at all. Switched on, the web app and the API show it as a hint, with these
numbers.

### The forecast map

The field forecast is one curve for the whole field. The forecast map runs the season
model on the own curve of every 10 m pixel inside the field, over all its seasons since
2018. It colours each pixel by how far its forecast lies above or below the mean of the
pixel forecasts on a chosen date. It shows where the field will fall behind, not how high
the crop will stand. A click on a pixel shows its own curve with its 10–90 % band. The
outer 10 m are not forecast.

**How good it is.** Measured on 117 wheat sites read as whole fields, for wheat and the
crops of their rotation: 918 field forecasts from the named dates of 2024–2026, every field
weighing the same, intervals over fields. The *pattern error* is the error left once the
level of the field is taken out of forecast and truth:

| | pattern error (LAI) | error with the level (LAI) | rank agreement of the pixels |
|---|---|---|---|
| Uniform field: the field forecast everywhere | 0.330 | 0.711 | — |
| Zone map of the field's earlier seasons, carried forward | 0.298 | 0.676 | 0.28 |
| Split: field forecast × learned deviation of the pixel | 0.255 | 0.655 | 0.38 |
| *On 50 pixels per field and season:* | | | |
| Split | 0.253 | 0.652 | 0.38 |
| **Season model on each pixel's own curve, what the map runs** | 0.259 | 0.646 | 0.39 |

Two methods were tested. The *split* has 21.3 % [19.6, 23.0] less pattern error than the
uniform field and 14.6 % [13.0, 16.2] less than the zone map. The method behind the map was
only compared with the split, on the same pixels, and over all crops the two do not differ
significantly: pattern +2.1 % [−0.0, 4.2] for the split, level −0.7 % [−1.8, 0.4]. The map
keeps running the season model on each pixel, which is built and tested; the split is a
candidate for a later release (decided on 2026-12-21,
[ADR-0017](docs/adr/0017-v2-on-every-pixel-draws-the-map.md)). The scores are for v2's
method fitted on 2019–2023; the shipped fit, with 203 more fields, was not scored on pixels.

**How long it takes.** About 20 minutes for a field never read before, because eight
seasons of Sentinel-2 are read at 10 m. After that a new forecast date takes one to two
minutes on a 22 ha field, and the same date again about a second. The field forecast does
not wait for it.

**When there is no map.** After a detected cut or harvest, after the season's end, for a
crop without a calendar, and when the field has too few clear scenes. A single pixel with
too little history of its own stays blank. The app says why.

**Where it fails.**

- It was measured on wheat sites and the crops of their rotation only, not on grassland
  farms or vegetable land. Grassland, spring cereals, peas and field beans, sunflower and
  oil pumpkin have 2 to 4 test fields each, and there not even the split gains significantly
  over the uniform field.
- On grain maize and winter barley the map's method gets the pattern significantly worse
  than the split, which has 6.5 % [3.1, 10.0] and 10.5 % [5.0, 16.1] less error. On winter
  wheat from 15 June it is the other way round: there the split has 8.8 % [4.0, 14.3] more.
- A rank agreement of 0.39 is moderate. Read the map as areas, not pixel by pixel.
- Most of the error is the field's level, and the map does not improve on that much.
- A re-sown or bare part of the field, or a cut the rules miss, is not recognised.

All numbers, also by crop, date and season, in German:
[`docs/research/pixel-forecast.md`](docs/research/pixel-forecast.md).

### Where it fails

Read this before using it. A fifth of the 3428 forecasts on the named dates are off by
more than 1 LAI on average — one in two for sugar beet, one in three for grassland and
maize, one in twelve for winter wheat.

![Three held-out forecasts that missed: a grassland field mown days after the 5 May 2025 forecast, a soybean field that stayed bare until August 2024 while the forecast grew it normally, and a sugar beet field that peaked in early July 2024 and fell by September while the forecast kept rising](docs/figures/limitations.png)

*Three forecasts that went wrong, picked from the worst of their crop to show how it
fails: a cut, a field that stayed bare (sown late, or re-sown — the data does not say),
and a beet canopy that peaked and fell weeks early. Drawn by
[`scripts/make_showcase.py`](scripts/make_showcase.py) with the model as scored.*

- **Sugar beet is still the hardest crop.** Beet keeps its canopy until a harvest
  that can fall anywhere from September to November, so its calendar is a poor
  reference. The forecaster has been better than zero-shot TiRex-2 on it since v2
  (1.00 / 0.90 against 1.48 / 0.99 in July and August, 44 site-years each), but its
  errors are the largest, and over every date it is not significantly better than the
  calendar.
- **Small crops have small samples.** Peas and field beans have 11 test site-years per
  date, potato 18, rapeseed 29. The new fields raised what the model learns from, not
  this count. On the new fields themselves potato gains 7 % [1, 13] and peas and field
  beans 9 % [6, 12] over the anchored calendar.
- **Some dates do not gain.** Potato on 1 August sits below zero (−13 % [−33, +7],
  n = 18), though not significantly. Eleven others gain with an interval that still
  reaches zero, among them rapeseed and sugar beet on all three dates and barley in April and May.
- **The new fields did not help everyone.** Spring cereals are 2.0 % worse for them and
  2025 is 1.7 % worse (see above).
- **Some bands are too wide.** Calibrated per crop on the fit seasons and meant to hold
  80 %, the band holds 91 % for sunflower and 87–89 % for silage maize, soybean and rye
  on the named dates. Six of 13 crops stay within 75–85 %; rapeseed, potato and wheat miss
  it by less than half a point. The narrowest dates are peas and
  field beans on 1 June (74 %), maize on 1 June (77 %) and barley on 15 May (78 %).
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
  2024–2026, although its range holds 77 % of the dates. Silage maize peaks are 34 days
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

v3 asked what makes the forecast usable on any day more than what makes it more
accurate. A third rule joined the two above ([ADR-0014](docs/adr/0014-capabilities-ship-if-not-worse.md)):
a new *capability* ships if nothing gets significantly worse.

| tried for v3 | test 2024–2026 | verdict |
|---|---|---|
| Correction and band refitted on every 5-day step | −0.1 % [−0.8, 0.5] on every date, **−0.7 % [−1.3, −0.2]** on the old dates; grain maize, sugar beet, potato worse | off (`--all-origins`) |
| A band per crop and lead time, fitted on every date | CRPS +0.8 % [0.7, 0.9], silage maize −0.3 % [−0.4, −0.3]; 4 of 13 crops hold 75–85 %, as before | off |
| **Restart after a cut** | **+2.4 % [1.5, 3.5]** on 1063 forecasts after a cut (corrected, shipped fit; +1.6 % [0.4, 2.9] before) | shipped |
| Restart after a re-sowing | −85 % [−197, −5] on 86 forecasts | off, flagged only |
| **Harvest range from the 20/80 % edges**, chosen out of fold on the fit seasons | holds 84 % instead of 68 % with v2's fit, 82 % with the shipped one | shipped |
| A TiRex-2 fine-tune: one small adapter shared by all crops | +0.2 % [−0.2, 0.6]; 2024 +1.4 %, 2025 −0.9 % | off (`--adapter`) |
| **Peas and field beans under the registry's codes since 2023** | 0.00 % [−0.01, 0.00] on the same forecasts | shipped (data) |
| **203 more fields** for peas and field beans, potato and rapeseed | +0.1 % [−0.4, 0.7] on every date, **+0.7 % [0.2, 1.2]** on the old dates; 2025 **−1.7 % [−2.6, −0.9]**, spring cereals −2.0 % [−4.3, −0.2] (corrected scores) | shipped (data) |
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
   A model fitted on many pixels per field does beat it, by 14.6 % on 117 wheat sites
   ([The forecast map](#the-forecast-map)).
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
under a closed canopy, against a forecast error of 0.67 on the named dates. Ordered by what they should
return for the effort; contributions welcome.

1. **Score on 2027.** 2024–2026 have now been looked at by three releases. The weather
   and phenology features gained in 2024 and lost in 2025; a season none of the
   choices was made on is the test that decides whether any of them ships. It also tests
   the choice of method for the forecast map.
2. **Soil moisture at the forecast date** from EC46's land fields or ERA5-Land, the
   one weather quantity the oracle above did not cover. The fields are partly
   downloaded (ADR-0009, a free ECMWF account).
3. **More test seasons for small crops, not more fitting fields.** The fitting seasons of
   potato went from 26 to 86 and of peas and field beans from 68 to 150, with no
   significant gain on the fields scored since v2.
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
2025-05-29    1.31    2.96    4.96    3.49    4.49
2025-06-08    1.04    2.70    5.10    3.11    3.30
2025-06-18    0.34    1.70    4.38    2.12    2.12
2025-06-28    0.07    0.59    2.94    0.99    0.65
2025-07-08    0.09    0.29    1.26    0.52       .
...                                            (every 10th day shown)
season forecast     MAE 0.41  CRPS 0.37  80% coverage 100%
calendar, anchored  MAE 0.28  CRPS 0.36  80% coverage 100%
persistence         MAE 1.65  CRPS 1.65
```

The crop and its rotation come from the subsidy registry, the history (1500 days by
default, so the correction sees earlier seasons) from Sentinel-2. For a date in
the past the observed values are printed alongside; the first run at a new point
takes a few minutes, after that it is cached. The shipped model was refitted on every
season including 2025, so a past date like this one is a demonstration, not a test —
the held-out skill is the table under [Results](#results). On this field the calendar
alone came closer.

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

*The app at the first release. Since then red marks cells below the field mean, not above
it; the season forecast is corrected, not blended; and the field outlook and the forecast
map have been added.*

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
- **See the [forecast map](#the-forecast-map)** once it is ready: it loads in the
  background after a forecast of the field's LAI, with its progress, and has a date slider.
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
    --fit-years 2019 2020 2021 2022 2023 --score-all-origins \
    --sites data/sites data/wheat data/extra_legume data/extra_oilseed \
            data/extra_root_crop data/extra_spring_cereal \
    --extra-sites data/extra_v3_pulses data/extra_v3_pulses_topup \
            data/extra_v3_potato data/extra_v3_rapeseed         # ~2 h on mps
uv run --extra notebooks python scripts/make_figures.py
uv run --extra notebooks python scripts/make_showcase.py --device mps
```

Series collected before 2026-12-20 lack the columns that say what was known on each
date, and the backtest refuses them. `scripts/rebuild_series.py` adds them from the pixel
cache, into `data/asof/`; the figure scripts then take `--data-root data/asof`.

The `data/extra_v3_*` fields are sampled with the commands in
[`docs/specs/practical/tickets.md`](docs/specs/practical/tickets.md) (T11, T17).
`--score-all-origins` also writes `docs/results/crop_season_all_origins.csv`,
`--extra-sites` the new fields' own scores.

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
