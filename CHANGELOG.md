# Changelog

## 3.0.0 — 2026-12-30

v3 makes the forecast usable on any day and derives from it what people decide with. The
season forecaster keeps v2's method and is fitted on 203 more fields. On v2's test
fields it is as accurate as v2's method on every forecast date (+0.1 % [−0.4, 0.7],
25 151 forecasts) and 0.7 % [0.2, 1.2] better on v2's three dates per crop (3428).
Against the anchored crop calendar it gains 13 % [12, 15] on every date and 15 %
[13, 16] on the old ones. v2's method measured the same way gains 14 % [13, 16] and 16 %
[14, 17]: the calendar is fitted on the new fields too and improved more than the
forecast.

### Shipped

- **Field outlook** (`forecast/field_outlook.py`, ADR-0015): one entry point for a field
  on an as-of date, read by the API, the web app and the weekly precompute.
  - *Management events*: cuts (found 28 of 36) and harvests (207 of 248) from the curve.
    A cut restarts the forecast (+2.4 % [1.5, 3.5] MAE afterwards), a harvest ends it.
    Re-sowings (0 of 17) and unexplained drops (2 of 15) are flagged only.
  - *Crop dates* for peak, maturity and harvest, each with a range: 0.6 to 1.0 days
    closer than the calendar (harvest 8.1 days off against 9.0). The harvest range holds
    82 % of the dates after a wider choice on the fit seasons.
  - *Departure alert*, **off by default** (`RSCF_DEPARTURE_ALERT=true` switches it on,
    ADR-0016): precision 0.17 [0.14, 0.21], recall 0.49 [0.42, 0.57], 81 days before the
    season end, but only 1.17 times as often right as picking fields at random
    [1.00, 1.34].
- **Forecast map** (`/api/forecast-map`, `forecast/pixel_map.py`, ADR-0013, ADR-0017): a
  season forecast for every interior 10 m pixel of a field, from the pixel's own curve since
  2018, coloured by its distance from the mean of the pixel forecasts. A click shows the
  pixel's own band.
  - *How good*: measured on 117 wheat sites and the crops of their rotation, 918 field
    forecasts of 2024–2026. Splitting the forecast into field × learned deviation has
    21.3 % [19.6, 23.0] less pattern error than a uniform field and 14.6 % [13.0, 16.2]
    less than the zone map of earlier seasons. The map runs the season model on each pixel
    instead; over all crops the two do not differ significantly (+2.1 % [−0.0, 4.2] for the
    split). The map stays with the season model on each pixel (decided on 2026-12-21); the
    split is a candidate for a later release.
  - *Time*: about 20 minutes for a field never read before, one to two minutes for a new
    forecast date on a 22 ha field, about a second for the same date again.
  - *No map* after a detected cut or harvest, nor for a winter crop between its season's end
    and 1 October; the API and the web app say why.
- **Faster whole-field reads**: identical Sentinel-2 products come from a European mirror
  (`sources/mirror.py`), and scene searches, weather and soil are kept on disk.
- **Scores on every forecast date**, not only three per crop
  (`crop_backtest.py --score-all-origins`, `docs/results/crop_season_all_origins.csv`).
- **203 more fields in the fit**, drawn for peas and field beans, potato and rapeseed.
  2025 gets significantly worse for them (−1.7 % [−2.6, −0.9], old dates −0.9 %
  [−1.8, −0.1]) and so do spring cereals (−2.0 % [−4.3, −0.2]). The three crops they were drawn for do not gain
  significantly. `--extra-sites` scores such fields apart
  (`docs/results/crop_season_new_fields.csv`).
- **Peas and field beans under the registry's codes since 2023** (SNAR 211, 213, 214).
- **Weekly precompute** for known fields (`scripts/precompute_outlooks.py`,
  `config/known_fields.json`), served by the forecast endpoint.
- 300 field-seasons labelled for management events, by one labeller, an AI agent
  (`docs/results/event_labels.csv`).

### Fixed

- **`rscf season` in autumn forecasts the winter crop just sown**, not the season that
  was harvested in summer. Where INVEKOS has not published that season's declaration yet,
  it says so.
- **`rscf season` reads nothing from after `--date`.** Its last 5-day step held the scenes
  and the weather of up to four days past the date, so a past forecast from the command
  line was closer to the truth than it could have been on that day.
- **The short-range weather forecast (AROME) is read again.** GeoSphere stopped issuing
  `nwp-v1` on 2026-11-04; it still answered, with no hours, so the forecast covariates went
  missing without an error. v3 reads `nwp-v2`, and an answer without hours is now an error
  that the API logs. Only the plain TiRex-2 forecast (no crop calendar for the crop or
  index) uses AROME.
- **Today's weather forecast is no longer put into a request dated in the past** (crops
  without a calendar). AROME is used only for a request whose last date is today or at most
  two days back, its reach of about 60 hours; the step length plays no part. Its hours mostly
  fall into the grid step the last date lies in; they reach the first forecast step only where
  the run crosses that step's end.
- **An INVEKOS outage is reported as one.** It read as "no parcel here", and a forecast map
  made then lacked seasons and was cached like that. The crop
  rotation at a point read the same way, and a site bundle without it was cached.
- **A harvested winter field stays harvested on the forecast map until 1 October**, when its
  next season begins. A map dated August or September was drawn for the next season, on
  stubble with nothing sown. It now says when the field was harvested, or that the season
  ended where clouds hid the harvest, and that a new crop is not recognisable yet.
- **A winter crop sown this autumn is no longer taken for harvested.** The season's end was
  taken in the calendar year of the last date. A range that reaches back to the summer's
  harvest, like the web app's default, is still about the season harvested then. The range
  begins with its first clear scene: a cloudy date says nothing about the field.
- **A hindcast and a past request no longer read weather from after their date.** The
  last 5-day step of the context was summed whole, up to four days past the date. The
  fit and the scores were not affected: a backtest context ends where its forecast begins.
- **No forecast is scored or fitted with a reading from after its date any more**
  (ADR-0005). Whether the last scene before a forecast date was kept or struck as a haze
  spike depended on the scene after it. This affected the fit and the scores of v1 and
  v2 as well; the correction to 2.0.0's figures stands below that section's own. The app
  now strikes spikes in the running season by the same rule. `scripts/rebuild_series.py`
  rebuilds collected series from the pixel cache.
- **The web app's colours** for the departure from the field mean were the wrong way round:
  cells below the mean were blue, although the legend said red.
- **The departure alert and the crop dates** no longer depend on the horizon shown: both
  are read to the season end. There is no alert before the crop's first scored forecast
  date, and a forecast made earlier than that says that none so early was tested.
- **A winter crop in November** belongs to the season just sown, for the weather
  features as for the calendar.

### Opt-in, off in the shipped model

Each failed its rule (ADR-0014, ADR-0016) and ships as code:

- `--all-origins`: correction and band fitted on every 5-day step, −0.7 % [−1.3, −0.2]
  on the old dates.
- A band per crop and lead time fitted on every date: CRPS +0.8 %, but silage maize is
  worse and no more crops hold their 80 %.
- `--adapter`: a TiRex-2 fine-tune shared by all crops, +0.2 % [−0.2, 0.6].

### Tried and rejected

- Restarting the forecast after a re-sowing: 85 % worse [5, 197].
- A productivity index from absorbed radiation: year-to-year r 0.35 for winter wheat and
  0.45 for grain maize against the official yields; 0.5 was the bar.

### Not done

- Radar for event detection: 44 % of the delay was cloud, the bar was half.
- A learned detector for re-sown and bare fields.

## 2.0.0 — 2026-12-14

The season forecaster is 4.8 % [3.6, 5.9] more accurate than v1 on the same held-out
forecasts (CRPS 5.0 % [3.9, 6.0]), better in each test season 2024, 2025 and 2026, and
no crop is significantly worse. Against the anchored crop calendar it now gains 16 %
[15, 17] on 3416 forecasts (v1: 13 % on 1994).

> **Correction, 2026-12-20.** These figures were measured with a fault: whether the last
> scene before a forecast date counted as a haze spike depended on the scene after it.
> v1's had it too. Fitted and scored again without it, v2's method is 4.4 % [3.4, 5.4]
> more accurate than v1's on the same 2021 forecasts (CRPS 5.2 % [4.2, 6.1]), still
> better in each season and with no crop significantly worse in MAE (soybean's CRPS is,
> −3.2 % [−6.4, −0.1]). Against the anchored calendar it gains 15.5 % [14.3, 16.7]
> instead of 15.7 % [14.5, 17.0] on the 3416 forecasts. The optional features and the
> rejected ideas below were not measured again.

### Shipped

- **2022 in the fit.** Sentinel-2 Collection 1 has no 2022; it is filled from
  `sentinel-2-l2a` with the offset flagged per item and the view angles from
  Collection 1 (`build_sites.py collect --fill-2022`; LAI agrees to 0.02 on 1217 pairs,
  `docs/results/harmonization.csv`).
- **168 more fields** for legumes, oilseeds, root crops and spring cereals
  (`data/extra_*`, planned by `scripts/plan_collection.py`).
- **A 13th crop: peas and field beans**, with its own calendar.
- **Sentinel-2 reads:** a network error while reading a scene is no longer cached as
  "no pixel" (`TransientReadError`); 7465 lost entries in the v1 data were re-read.
- **Weekly weather outlook (research module):** `subseasonal`, `sources/s2s.py`,
  `subseasonal_calibration.py` and `scripts/subseasonal_*.py` — EC46, S2S multi-model
  and reforecasts for nine Austrian regions, scored against SPARTACUS
  (`docs/research/subseasonal-austria.md`, ADR-0009). The ECMWF archive needs a free
  ECDS account (extra `s2s`).

### Opt-in, off in the shipped model

Each failed the shipping rule (ADR-0006, ADR-0012) and ships as code:

- Optional feature groups for the correction (ADR-0010), chosen with
  `crop_backtest.py --features …`:
  - `phenology`: thermal time per crop (Wang–Engel), vernalisation;
  - `weather_outlook`: the EC46 outlook at the site (ADR-0011,
    `scripts/ec46_outlook_table.py`);
  - `field_analog`: the field's own earlier seasons of the same crop.
- `--per-crop`: trees and settings per crop, each crop free to drop the groups.
- `--band-by-lead`: the band scaled per crop and lead time.
- A model file without groups loads and predicts as in v1; one with groups records
  them and computes them at prediction.

### Tried and rejected

All with numbers in `docs/research/v2-experiments.md` and the README's
"What else was tried":

- perfect weather over the horizon (oracle): +4.2 %, an upper bound;
- the season's development lead over the wheat calendar (`dev_anom`): −0.5 %;
- AlphaEarth satellite embeddings: −0.5 % to +0.1 %;
- in the weekly outlook: gradient boosting on observations, EMOS, a multi-model mix,
  calibration on reforecasts — all below `blend40`.

### Not done

- Soil moisture at the forecast date (EC46 land fields still downloading).
- A TiRex-2 fine-tune per crop.
- Site memory of past forecast errors as its own feature (the field's past departures
  from its calendars are already features).

## v1 — 2026-12-01 (package version 0.1.0, commit a2e8971)

First release: season forecasts of crop canopies in Austria for twelve crops,
13 % [11, 14] better than the anchored crop calendar on 1994 held-out forecasts.
