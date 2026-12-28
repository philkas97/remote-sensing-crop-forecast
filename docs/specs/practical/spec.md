# Spec: v3 practical package — forecasts from any day, management events, a band that holds, products

Status: agreed 2026-12-13 (grilled, Q1–Q16; seams agreed). Branch `v3/practical` from
`release/v2` 4218e2d. Goes into v3 together with the pixel forecast map
(`v3/pixel-forecast`, ADR-0013 there) if that passes its own ship rule. Tickets:
[tickets.md](tickets.md). Pushing, a merge request or GitHub issues only when the user
says so; the project's tracker is GitHub, but `gh` is not installed, so the spec lives
here as in v2 and the pixel work.

## Problem Statement

The season forecaster answers a question nobody in agriculture asks: what will the
**leaf area index** of this field be on each 5-day step until its crop's season ends,
seen from one of three fixed forecast dates per crop. v2 is the best model the honest
backtest supports (16 % better than the anchored crop calendar), but a farmer, an
adviser or an agricultural institution cannot use it as it stands:

- **It is scored from three dates a year.** Its correction trees are fitted on forecast
  windows at those dates only. A field's state is wanted every week, and an event
  (a storm, a cut, a late sowing) never falls on 15 May. The API already forecasts from
  the last observation of any series, but the trees have never been fitted or scored
  there.
- **It does not notice what happened to the field.** Its worst forecasts are a grass
  cut days after the forecast date, a soybean field that stayed bare until August, and
  a beet canopy that collapsed weeks early. The model keeps forecasting the crop's
  usual curve through all three. `forecast/quality.py` already keeps management events
  in the series rather than smoothing them away, but nothing reacts to them.
- **Its band is not reliable enough to act on.** The 80 % band holds 70–94 % of the
  truths depending on the crop. Anyone who sets a threshold on it ("more than the lower
  edge below expectation means inspect the field") needs it to hold what it says.
- **It answers in LAI.** Decisions hang on dates (when does the stand close, peak,
  ripen, when is it harvested), on whether a field runs worse than expected and since
  when, and on whether the season is a good or a bad one. None of these is in the
  output.
- **Small crops have small samples.** Peas and field beans have 21 test forecasts,
  potato 54, rapeseed 87; their gain over the anchored calendar is 6–8 % against 26 %
  for winter wheat.

## Solution

LAI stays what the model forecasts (ADR-0004): it is physical, saturates least and is
observed every few days, so every forecast can be checked. On top of it the release
delivers what people decide with, computed in one place, the **field outlook**:

1. **A forecast from any day.** Fitted and scored on every 5-day grid step of each
   crop's season, horizon to the season end, not only on three dates.
2. **Management events, detected and acted on.** A cut, a harvest, a re-sowing or a
   field that stays bare is detected in the recent series, flagged, and the forecast
   restarts from what the field now is. A sustained drop with no clear cause is
   flagged and left alone.
3. **A band that holds.** For every crop with at least 50 test forecasts, the 80 %
   band holds 75–85 % of the truths.
4. **Products derived from the forecast:** crop dates (peak, maturity, harvest), a
   departure alert when a field falls below its band, and, only if it passes a test
   against the official yield statistics, a relative productivity index.
5. **More fields for the weak crops**, collected alongside.
6. **Delivery:** the field outlook through the API, shown in the field explorer, and
   precomputed weekly for known fields.

> Superseded for the departure alert: three clear observations below the 30 % edge, off by
> default ([ADR-0016](../../adr/0016-v3-practical-ships-a-field-outlook-around-v2s-model.md),
> amendment 2026-12-21).

Each gets a metric a practitioner recognises: band coverage per crop, date error in
days, alert precision, recall and lead time, event detection against hand labels.

## User Stories

Farmer and adviser:

1. As a farmer, I want a forecast of my field's canopy from today, whatever today is, so that I can plan the next weeks with the current state rather than the state on a fixed date.
2. As a farmer, I want the forecast to update every week, so that it always starts from the latest clear satellite scene.
3. As a farmer, I want to see when my crop is expected to peak, so that I can time measures that depend on the canopy's development.
4. As a farmer growing cereals, rapeseed, pulses, sunflower or soybean, I want an expected maturity date, so that I can plan harvest capacity and contractors.
5. As a farmer, I want the expected maturity date to come with an uncertainty in days, so that I know how much to trust it.
6. As a farmer, I want to be warned when my field runs below what its crop usually does at this point, so that I go and look before it is too late to act.
7. As a farmer, I want to see since when my field has run below expectation, so that I can link it to a weather event or a management decision.
8. As a grassland farmer, I want a cut to be recognised and the forecast to restart from the cut level, so that the regrowth forecast is useful instead of predicting the uncut canopy.
9. As a farmer whose field was re-sown, I want the forecast to shift the crop calendar to the new sowing, so that it does not expect a canopy that cannot be there yet.
10. As a farmer, I want the forecast to stop at harvest, so that it does not show a canopy on a stubble field.
11. As a farmer, I want a sudden unexplained drop in my field flagged without the forecast pretending to know the cause, so that I check what happened.
12. As a farmer, I want the band around the forecast to mean what it says, so that "outside the band" is a reliable signal and not noise.
13. As a farmer of a small crop (peas, field beans, potato, rapeseed), I want forecasts as good as for wheat, so that the tool is worth using on all my fields.
14. As an adviser, I want to see a field's events, dates and alert together with the forecast, so that I can discuss the field with the farmer from one screen.
15. As an adviser, I want to compare the forecast with what the crop calendar alone would say, so that I see what the model adds for this field.
16. As an adviser, I want the forecast to say when it has restarted after an event, so that I do not misread a jump in the curve.

Agricultural institution (chamber, cooperative, insurer, administration):

17. As an institution, I want the same field outlook for many fields at once, precomputed weekly, so that I can screen a region without waiting for live computations.
18. As an institution, I want departure alerts to come with a known precision and recall, so that I can decide how many alerts my staff can follow up.
19. As an institution, I want the alert's lead time, so that I know how early a bad season shows.
20. As an institution, I want detected events typed (cut, harvest, re-sowing or bare field, unexplained drop), so that I can separate management from damage.
21. As an institution, I want the share of correctly detected events per type, so that I know which types to rely on.
22. As an institution, I want a productivity index only if it is shown to separate good from bad years in the official statistics, so that I do not base decisions on a number with no proven meaning.
23. As an institution, I want the date of detection relative to the event, so that I know how long cloud cover delays it.
24. As an institution, I want unexplained drops not to be labelled as a known cause, so that the output never claims more than the data supports.

Project owner and developer:

25. As the project owner, I want v2's results on its three old forecast dates not to get significantly worse, so that the figures already published stay true.
26. As the project owner, I want the new capabilities judged by "not significantly worse than v2" and new features or methods still by "significant gain", so that capabilities can ship without lowering the bar for model changes.
27. As the project owner, I want every threshold of the products (alert edge, number of observations, date definitions) fixed on the fit seasons before the test seasons are scored, so that the reported numbers are honest.
28. As the project owner, I want the productivity test's pass criterion written down before it is computed, so that a failed test is reported as failed.
29. As the project owner, I want the TiRex-2 fine-tune tried once, shared over all crops, after the any-day forecast exists, so that a long-deferred idea gets a fair test.
30. As the project owner, I want radar added to event detection only if cloud gaps measurably delay detection, so that we do not add a data source that changes nothing.
31. As a developer, I want one function that returns the whole field outlook, so that the API, the weekly precompute and the backtest cannot drift apart.
32. As a developer, I want the field outlook testable with synthetic series, so that each event type and product can be checked without network or model files.
33. As a developer, I want the backtest to score all grid origins and the new metrics in the same paired framework as before, so that every comparison uses one harness.
34. As a developer, I want the event labels stored as data with the labeller and date, so that the detection score can be recomputed and the labels reviewed.
35. As a developer, I want the API response to grow by optional fields only, so that the existing frontend keeps working.
36. As a reviewer, I want a review page for spot-checking event labels, so that I can confirm 30 of them quickly.

## Implementation Decisions

**Target and products (Q1).** LAI stays the forecast target; ADR-0004 is unchanged.
Products are derived from the forecast fan and the observed series and scored on
their own metrics. The productivity index ships only if it passes the statistics test
(below). A new ADR records "LAI is the target; products are derived and scored
separately" so that no later change swaps the target for a product.

**The field outlook (the main seam).** A new pure module in `forecast/` with one entry
point. Input: the field's observed series (dates and values, with the observation
mask), its crop (SNAR code) and crop history, the season model, the as-of date, and
the forecast settings. Output, one value object:

- the forecast fan (quantiles × steps to the season end) and the calendar median;
- the events detected up to the as-of date, each with type, date, detection date and
  whether the forecast restarted on it;
- the crop dates (peak, maturity, harvest) as expected dates with a 10–90 % range in
  days, or absent where the crop has none;
- the departure alert: active or not, since when, and how far below the band edge;
- the productivity index only if enabled (after the test passes).

The API, the weekly precompute and the backtest all call this entry point and nothing
below it.

**Forecast from any day (Q3).** Origins become every grid step of a crop's season from
its first possible origin to its season end, subject to the existing minimum share of
observed context. The correction trees are fitted on windows from all these origins
of the fit seasons; the band scales are fitted out of fold on the same set. The three
named origins per crop stay in the crop calendars as reporting dates. Scoring: paired
bootstrap over field-seasons against v2 on all origins (the new headline figure) and
on v2's three old origins (guard against loss).

**Management events (Q4, Q14).** Rule-based detection first, built on the step
detection in `forecast/quality.py` (ADR-0005) and on emergence and canopy collapse in
`forecast/crop_cycle.py`. Types and the forecast's reaction:

| Type | Typical signature | Reaction |
|---|---|---|
| Cut (grassland) | step down, regrowth after | flag; restart from the new level |
| Harvest | sustained collapse with no recovery within the crop cycle | flag; forecast ends |
| Re-sowing / bare field | no green-up by the calendar's emergence, or a collapse followed by a second emergence early in the season | flag; shift the calendar to the observed emergence |
| Unexplained drop | sustained mid-season drop outside the crop's harvest window | flag only |

A learned detector is added only if a type stays below 80 % detection on held-out
labels (labels the rules were not tuned on). "Management event" in `CONTEXT.md` is
widened to name re-sowing, and "unexplained drop" is added as a separate term because
it is not a management decision.

**Event labels (Q9).** About 300 field-seasons, stratified by crop group, are labelled
by hand from the curves and, where unclear, Sentinel-2 true-colour chips. Each label
records type, date, labeller and labelling date, and lives as a data file next to the
results. The user spot-checks 30 labels on a review page built from the existing
Prüfstand template. Detection is scored per type (share detected, false detections,
date error), and separately as the forecast gain after a restart.

**Reliable band (Q5).** Pass criterion: on the test seasons, every crop with at least
50 test forecasts has an 80 % band coverage in [75 %, 85 %], and pooled CRPS is not
significantly worse than v2's. Crops with fewer forecasts are reported, not judged.
The band scales are refitted on all origins (more windows per crop); how they are fitted
(per crop, per lead bucket, leave-one-season-out) is chosen on the fit seasons only.

**Crop dates (Q6).** Defined on the forecast median and, for the range, on the fan;
truth from the later observed series with the same definition:

- **peak**: the date of the highest LAI in the season;
- **maturity**: the first date after the peak with LAI below 50 % of the peak, for
  cereals, rapeseed, pulses, sunflower and soybean;
- **harvest**: the harvest event (above), for arable crops.

Grassland gets no dates, only cuts; sugar beet and potato get the peak only. Metric:
error in days per crop and lead, against the same dates read off the anchored crop
calendar.

> Superseded for the departure alert: three clear observations below the 30 % edge, off by
> default ([ADR-0016](../../adr/0016-v3-practical-ships-a-field-outlook-around-v2s-model.md),
> amendment 2026-12-21).

**Departure alert (Q7).** Active when two consecutive clear observations lie below the
10 % edge of the forecast made before them. Truth: the field-season's LAI sum to the
season end lies in the lowest tenth of its crop's field-seasons. Metrics: precision,
recall, lead time in days. The edge (10 %) and the count (2) are set on the fit seasons.

**Productivity index (Q8).** Absorbed radiation over the season (FAPAR × radiation,
Monteith), from the existing productivity metrics, averaged per crop × Bundesland ×
year and compared with the official yields (Eurostat `apro_cpshr`, the Statistik
Austria figures at NUTS-2) for 2019–2025 with the existing yield-validation script.
Pass, fixed before the computation: within-Bundesland anomaly correlation r ≥ 0.5 with
a 95 % interval above 0, for winter wheat and grain maize; cells with fewer than 5
fields are left out. If it fails, it is not shipped and the result is written up.

**Ship rule (Q10).** A new ADR next to ADR-0006: a **capability** (any-day forecast,
restart after events) ships if it is not significantly worse than v2 on all origins
and on the old origins, and no crop is significantly worse; no gain is required.
**Features and methods** (the fine-tune, a learned detector, a new band method) still
need a significant gain, as in ADR-0006. Data needs "not significantly worse".

**TiRex-2 fine-tune (Q11).** One adapter shared over all crops, trained on the
departure from the calendar with the trunk frozen (ADR-0008), on windows from all
origins of the fit seasons. It runs as the last experiment, paired against the
any-day model, and needs a significant gain. No per-crop fine-tune.
_Contradicts ADR-0012_, which defers the fine-tune to the 2027 test season so that
2024–2026 do not decide a third round of model ideas. Reopened because the question
changed. The fine-tune is no longer chosen against v2's three dates. It runs on a
training set many times larger (all origins) for a task v2 never had: short leads and
restarts after events. The risk ADR-0012 names stays, so the report says this is the
second model decision taken on 2024–2026, and 2027 re-checks it.

**More fields (Q12).** Point series (not pixels) for about 100 more pea and field-bean
fields, 60 potato and 40 rapeseed, sampled with the existing collection planner,
2019–2026 with 2022 filled. Data rule. If INVEKOS has too few such fields, the shortfall
is reported.

**Radar (Q16).** Sentinel-1 is added to event detection, not to the forecast, only if
the median delay between a labelled event and its detection exceeds 10 days and more
than half of that delay comes from cloud gaps. The radar source module exists.

**Delivery (Q15).** The forecast endpoint returns the field outlook's events, crop
dates and alert as optional fields; existing fields are unchanged. The field explorer
shows events on the curve, the dates, and the alert. A weekly batch computes the
outlook for known fields into a file the API serves; new fields are computed live.
No exports until someone asks.

**Model file.** The season model file records that it was fitted on all origins and
which band method it uses; a v2 model file still loads and predicts as before.

**Compute.** Heavy runs only in evenings and at weekends with `nice`; collection any
time.

## Testing Decisions

A good test checks what the field outlook, the backtest or the API returns, never how
it computes it: a series goes in, events, dates, alerts and a fan come out.

- **Field outlook (most tests).** Synthetic series per case, without network or
  trained model files (a small fitted model or a stub forecaster as in the season-model
  tests):
  - a grass cut, which must be detected, typed, and restart the forecast at the new level;
  - a harvest, after which the forecast must end;
  - a field bare until late summer, which must shift the calendar;
  - a re-sowing;
  - an unexplained mid-season drop, which is flagged without a restart;
  - an atmospheric spike, which must not be an event;
  - a field below its band for two clear observations, which must raise the alert; one observation must not
    (three since ADR-0016's amendment of 2026-12-21);
  - crop dates on a known curve, with grassland none and beet the peak only;
  - an as-of date mid-season and on a cloudy stretch.
- **Backtest harness.** Origins on every grid step; band coverage per crop with the
  50-forecast threshold; date error; alert precision, recall and lead time; event
  detection against labels; the paired comparison on all origins and on the old
  origins. Prior art: the existing evaluate and pixel-eval tests (small frames,
  known answers).
- **API contract.** The forecast response carries the new optional fields with the
  right shape, and an old request still gets the old fields. Prior art: the existing
  API tests.
- **Productivity test.** The existing productivity tests stay; the pass criterion is
  checked in the script's output, not in a unit test.
- **Model file.** A v2 model file loads and predicts unchanged; an all-origins file
  round-trips.

## Out of Scope

- Changing the forecast target from LAI (to FAPAR or yield).
- Yield in t/ha, at a point or per field.
- A per-crop TiRex-2 fine-tune.
- Radar as a forecast feature (tried in v1, no gain), and radar in detection unless
  Q16's criterion is met.
- Exports for institutions (CSV per region and the like) until someone asks.
- The pixel forecast map (its own spec on `v3/pixel-forecast`).
- Benchmarks: CY-Bench and beating the Swiss LAI study are dropped; no release text
  claims a benchmark was beaten.
- Insurance-specific products (damage estimates against claims); the outlook is
  general for agricultural institutions.
- Pushing, the merge request and GitHub issues, until the user says so.

## Further Notes

- The any-day forecast is mostly a change in fitting and scoring: the API already
  forecasts from the last observation of any series.
- The test seasons 2024–2026 ripened early; refitting on all origins also gives the
  correction more windows from the seasons it does see.
- Hand labels are the only ground truth for events. The report must say how many there
  are per type and that the user checked a sample.
- The productivity test is the first time `scripts/validate_yield.py` is run and
  written up.
- Merge order for v3: this branch and `v3/pixel-forecast` both start from
  `release/v2`; ADR numbers start at 0014 here because 0013 is taken there.
