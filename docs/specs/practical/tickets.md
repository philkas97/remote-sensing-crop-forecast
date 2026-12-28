# Tickets: v3 practical package

Spec: [spec.md](spec.md). Status: `todo`, `doing`, `done`, `blocked`, `waiting` (on the
user or on a condition). "Blocked by" lists the tickets that must be done first.
Integration branch: `v3/practical`.

| # | Ticket | Blocked by | Status |
|---|---|---|---|
| T1 | Field outlook: the one entry point, forecast fan + calendar median; API forecast goes through it | — | done |
| T2 | Forecast from any day: origins on every grid step, trees and band fitted on all origins, paired scoring on all and old origins | — | done (refit fails ADR-0014; v2 fit kept, scored on all origins) |
| T3 | Band that holds: per-crop coverage criterion, band method chosen on fit seasons | T2 | done (method fails ADR-0014: silage maize worse; v2 band kept) |
| T4 | Management events: rule detection, typed, restart in the field outlook | T1 | done |
| T5 | Event labels: sample, labelling page, ~300 labels | — | done |
| T6 | User spot-check of 30 labels | T5 | done (labels accepted as a whole; no per-case verdicts; some fields unreadable) |
| T7 | Event scoring: detection per type vs labels, restart gain, delay and its cloud share | T2, T4, T5 | done |
| T8 | Crop dates in the field outlook + date error metric | T1, T2 | done |
| T9 | Departure alert in the field outlook + precision, recall, lead time | T1, T2 | done (precision 0.19, recall 0.45, lift 1.26 after T17: ships as a hint, user 2026-12-19; off by default since 2026-12-21, user, ADR-0016) |
| T10 | Productivity index test against official yields | — | done (failed: not shipped) |
| T11 | More fields for weak crops: sample and collect | — | done (39 + 60 + 40 fields collected; gaps being filled, see T16) |
| T12 | API fields and field explorer: events, dates, alert | T4, T8, T9 | done (explorer checked in a browser on `v3/integration`, 2026-12-20) |
| T13 | Weekly precompute for known fields, served by the API | T1 | done |
| T14 | Radar in event detection, only if Q16's criterion holds | T7 | done (not needed: delay 11 d, cloud share 44 %) |
| T15 | TiRex-2 adapter fine-tune shared over crops | T2, T3 | done (2026-12-19: no significant gain, +0.2 % [−0.2; 0.6]; not shipped, v2 without the adapter stays) |
| T17 | User decisions of 2026-12-13: re-sowing only flagged; SNAR 211/213/214 to pulses, top-up draw | T4, T11 | done (64 top-up pulse fields collected; gaps being filled, see T16) |
| T16 | Final runs, ship decisions, docs (README, CHANGELOG, research doc) | all others | done (2026-12-20: 203 new fields ship, +0.7 % [0.1; 1.2]; spring cereals −2.2 %. Corrected the same day, T18 in `v3-experiments.md`: +0.1 % [−0.4; 0.7] and −2.0 %) |

Rules for every ticket:

- Test first (the `tdd` skill), through the seams the spec names: the field outlook
  first, then the backtest harness, then the API contract.
- Data is not in git. In a worktree, link `data` to the release worktree's data
  (`ln -s ../rscf-release/data data`). Its
  directories are themselves links into the shared cache and series.
- Heavy runs (backtests, fits, fine-tunes) only Saturday and Sunday or weekdays
  18:00–07:30, with `nice`. Downloads any time. If a heavy run would fall into
  Mon–Fri 07:30–18:00, do not start it; report instead.
- `uv run pytest -m "not network"`, `uv run ruff check . && uv run ruff format .`,
  `uv run mypy src` (strict) pass before a ticket is done.
- Thresholds of products are set on the fit seasons 2019–2023 only. Test seasons
  2024–2026 are scored once per decision.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  Nothing is pushed.

## T1 — Field outlook: the one entry point

A new pure module in `forecast/` with one entry point: observed series (dates, values,
observation mask), SNAR code and crop history, the season model, the as-of date, and
the forecast settings in; one value object out. For now it holds the forecast fan to
the season end and the calendar median. Events, crop dates and the alert stay empty
until T4, T8 and T9 fill them. The API forecast endpoint's season path calls it, with
no change in its response.

Done when: the field outlook returns the same fan the API returned before on the same
request (test against the existing API test cases), an as-of date mid-season and one
on a cloudy stretch are tested, and the API tests pass unchanged.

## T2 — Forecast from any day

Origins on every 5-day grid step of each crop's season, from its first possible origin
to its season end, with the existing minimum share of observed context. The correction
trees and the band scales are fitted on windows from all these origins of the fit
seasons. The model file records that it was fitted on all origins. A v2 model file
still loads and predicts as before. `crop_backtest.py` gets a switch for all origins.
The run is paired against v2 on all origins (new headline) and on v2's three old
origins (guard), bootstrap over field-seasons, per crop. The capability rule
(ADR-0014) decides.

Done when: harness tests cover all-origin windows and the two paired comparisons; the
full run is done in permitted hours, and its result is a row in a new
`docs/research/v3-experiments.md` with the ADR-0014 verdict.

## T3 — Band that holds

Base after T2: the shipped v2 fit, scored on all origins (refitting on all origins failed ADR-0014, `v3-experiments.md` row 1). Its band covers 0.861 pooled on all origins.

Coverage of the 80 % band per crop on the test seasons. Criterion: every crop with at
least 50 test forecasts in [75 %, 85 %], pooled CRPS not significantly worse than v2.
Candidate band methods (per crop, per lead bucket, leave-one-season-out out-of-fold)
are compared on the fit seasons only; the chosen one is scored once on the test
seasons. A new band method is a method (ADR-0014): it needs a significant CRPS gain or,
if CRPS is equal, it must meet the coverage criterion that the current method misses.
State in the result which applied.

Done when: the coverage metric with the 50-forecast threshold is tested in the harness,
the choice on the fit seasons is documented, and the test-season result is a row in
`v3-experiments.md`.

## T4 — Management events

Rule-based detection in the field outlook, built on `forecast/quality.py` (ADR-0005)
and `forecast/crop_cycle.py`. Types: cut (grassland), harvest, re-sowing / bare field,
unexplained drop. Each event has type, date, detection date and whether it restarted
the forecast. Restart: from the new level after a cut, with the calendar shifted to the
observed emergence after a re-sowing, forecast ends at harvest. An unexplained drop is
flagged only. Atmospheric spikes are not events.

Done when: synthetic-series tests for each type, for a spike, and for each restart
behaviour pass through the field outlook. Rule thresholds are set on fit-season series
only.

## T5 — Event labels

About 300 field-seasons, stratified by crop group, sampled from the fit and test
seasons of `data/sites`, `data/wheat` and `data/extra_*`. A labelling page built from
the Prüfstand template shows each field-season's curve and, on request, Sentinel-2
true-colour chips around candidate dates. Labels (type, date, labeller, labelling
date, note) are written to a data file under `docs/results/`. The labels are made
independently of the T4 rules: the labeller must not see their output.

Done when: the sample and the page are reproducible by a script, the labels file has
about 300 labelled field-seasons with counts per type and crop group, and the 30
field-seasons for T6 are drawn at random and listed.

## T6 — User spot-check

The user checks the 30 drawn labels on the page and records agree, disagree or
unsure. Waiting on the user.

Done when: agreement per type is in the labels file's report.

## T7 — Event scoring

Score T4's detection against T5's labels in the backtest: per type, the share detected,
false detections per field-season and date error. Score the forecast gain after a
restart (paired, on the windows after events). Measure the delay between a labelled
event and its detection, and how much of it falls in cloud gaps. That decides T14
(Q16: median delay > 10 days and more than half from cloud gaps). If a type stays below
80 % detection on held-out labels (labels not used to tune the rules), a learned
detector is proposed as a follow-up, not built here.

Done when: harness tests for each score on small known frames, and the scores and the
T14 decision are a section of `v3-experiments.md`.

## T8 — Crop dates

Peak, maturity and harvest in the field outlook, with a 10–90 % range in days from the
fan. Definitions per spec (maturity for cereals, rapeseed, pulses, sunflower, soybean;
grassland none; sugar beet and potato peak only). The truth uses the same definitions
on the observed series. Metric: error in days per crop and lead, against the dates
read off the anchored crop calendar.

Done when: tests on known curves through the field outlook (including grassland none
and beet peak only), the metric is tested in the harness, and the scores are a section
of `v3-experiments.md`.

## T9 — Departure alert

Active when two consecutive clear observations lie below the 10 % edge of the forecast
made before them. Since when, and how far below. Truth: the field-season's LAI sum to
the season end in the lowest tenth of its crop. Precision, recall, lead time in days.
Edge and count set on the fit seasons; test seasons scored once.

Done when: tests through the field outlook (two observations raise it, one does not),
the metrics are tested in the harness, and the scores are a section of
`v3-experiments.md`.

## T10 — Productivity index test

Absorbed radiation over the season per field-season from `productivity.py`, averaged
per crop × Bundesland × year, against the official yields (Eurostat `apro_cpshr`,
NUTS-2) 2019–2025 with `scripts/validate_yield.py`. Pass, fixed before the computation:
within-Bundesland anomaly correlation r ≥ 0.5 with a 95 % interval above 0, for winter
wheat and grain maize; cells with fewer than 5 fields left out. The criterion is
committed before the script is run. If it passes, the field outlook can return the
index (switched on in T16); if it fails, it is written up and not shipped.

Done when: the criterion commit precedes the result commit, and the result (pass or
fail, with r, interval and cell counts) is a section of `v3-experiments.md`.

## T11 — More fields for weak crops

About 100 more pea and field-bean fields, 60 potato, 40 rapeseed, sampled with the
existing collection planner into new `data/extra_*` directories, point series
2019–2026 with 2022 filled. The collection runs in the background; the ticket is done
when sampling is reproducible and collection has been started and logged. The fields
enter the fit in T16 under the data rule. Report a shortfall if INVEKOS has too few.

Done when: the sampling command and its counts are documented, the collection runs,
and its log path is recorded here.

**Sampling (2026-12-13, branch `v3/practical-t11`).** `build_sites.py sample` gained
`--exclude DIR...`: a parcel that holds a site of those datasets, or a site drawn
earlier in the same run, is never drawn, so the new sites are other fields, not the
old ones under new ids. Reference years 2021, 2023, 2024, 2025 instead of the
planner's 2021 and 2023: a site drawn for a small crop carries it in about one season
(planner: 1.1–1.4 seasons per site), so drawing only in fit years would add almost no
test seasons. Seed 11; INVEKOS responses are cached, so a rerun draws the same sites.
Commands: `data/extra_v3_sample.sh` (`--all` redraws pulses too), in order, each
excluding `data/sites data/wheat data/extra_legume data/extra_oilseed
data/extra_root_crop data/extra_spring_cereal` and the new datasets before it:

```
uv run python scripts/build_sites.py -v --out-dir data/extra_v3_pulses sample \
    --groups legume --snar-codes 201 202 208 212 622 625 --per-group 25 \
    --reference-years 2021 2023 2024 2025 --stratum extra_v3_pulses \
    --years 2019 2020 2021 2022 2023 2024 2025 2026 --seed 11 --exclude <old>
uv run python scripts/build_sites.py -v --out-dir data/extra_v3_potato sample \
    --groups root_crop --snar-codes 513 519 524 525 --per-group 15 ... \
    --exclude <old> data/extra_v3_pulses
uv run python scripts/build_sites.py -v --out-dir data/extra_v3_rapeseed sample \
    --groups oilseed --snar-codes 301 302 --per-group 10 ... \
    --exclude <old> data/extra_v3_pulses data/extra_v3_potato
```

| Dataset | Sites (asked) | Drawn per reference year 2021/23/24/25 | Crop seasons 2019–23 / 2024–26 |
|---|---|---|---|
| `data/extra_v3_pulses` | 39 (100) | 25 / 11 / 0 / 3 | 40 / 5 |
| `data/extra_v3_potato` | 60 (60) | 15 / 15 / 15 / 15 | 53 / 41 |
| `data/extra_v3_rapeseed` | 40 (40) | 10 / 10 / 10 / 10 | 34 / 23 |

No site id is shared with the 488 existing sites; the nearest new site lies 454 m from
an old one and 262 m from another new one.

**Pulses shortfall: our code list, not INVEKOS.** Since 2023 INVEKOS codes peas as
213 (WINTERKÖRNERERBSEN) and 214 (SOMMERKÖRNERERBSEN) and field beans as 211
(WINTERACKERBOHNEN) and 212; 201 (KÖRNERERBSEN) and 202 (ACKERBOHNEN) end in 2022
(counted over the cached INVEKOS responses: 2023 has ~1400 parcels coded 213/214, none
coded 201). INVEKOS has the fields.
`CROP_GROUPS` (`sources/crop.py`) and the pulses calendar know only 201 202 208 212
622 625, so peas from 2023 on and winter field beans belong to no group: the sampler
cannot draw them (2024: 0 of 25), and the backtest has no pulse windows for them, which
is why pulses have so few test forecasts. Seed potato 527 (SAATKARTOFFELN) is
unmapped likewise. Adding 211 213 214 to `legume`/pulses (and 527 to potato) changes
the crop covariate and the windows of existing sites, so it is a decision for T16, not
part of this ticket; after it, a top-up draw with `--exclude ... data/extra_v3_pulses`
reaches the 100. The collected series do not depend on the code list.

**Collection.** Started 2026-12-13 13:22 as one detached process, PID 45046
(`nohup nice -n 10 sh data/extra_v3_collect.sh > data/extra_v3_collect.log 2>&1 &`),
which runs `build_sites.py --out-dir <dir> collect --fill-2022 --workers 5 --years
2019 … 2026 --end 2026-11-30` for pulses, potato, rapeseed one after the other. Logs:
`data/extra_v3_collect.log` (start and end of each dataset) and
`data/extra_v3_<crop>/collect.log`, all under
`../rscf-release/data/`. About 10 h for
139 sites at the measured Sentinel-2 ceiling; longer while the pixel collection
shares it. Resumable: rerun the script after an interruption.

## T12 — API fields and field explorer

From T4: after a detected harvest the field outlook's fan is empty; the API must say the season has ended instead of returning an empty forecast. From T13: the explorer must send `parcel_id`.

The forecast response gains optional fields: events, crop dates, alert. Existing
fields unchanged. The field explorer draws events on the curve, lists the dates with
their range, and shows the alert with since-when.

Done when: API contract tests for the new fields and for an old request, and the
frontend builds and shows the three on a known field.

**Done (2026-12-14, branch `v3/practical-t12`).** `/api/forecast` gained optional
`events` (type, occurred, detected, reaction), `crop_dates` (expected, earliest,
latest), `alert` (active, since, below_edge, precision, recall, lead_days, note) and
`season_ended` (the harvest date; the fan is then empty and the note says the season
has ended). Re-sowing and unexplained drop come as events with reaction `flag` and a
"check the field" sentence in the note. The alert's test-season skill lives once in
code, `departure.SHIPPED_SKILL` (T9 after T17: 0.185, 0.451, 79 days; with T16's fit 0.174, 0.476, 81 days); the API sends
it with every alert and the explorer shows the server's note. The precompute file
needed no change (format 1 already held the fields); a served outlook carries the
same fields as a live one. The explorer sends `parcel_id` for the field mean (not
for a cell), draws events as marked rules on the curve, crop dates as range bars,
the alert as a tint from `since`, and lists all three under the chart (in English,
as the explorer is). Tests: `tests/test_api_field_outlook.py`. The API response was checked live on
site 5f67d4d54699 (grain maize 2025); the explorer in headless Chrome on `v3/integration`
(winter wheat 2026: alert, crop dates, harvest; no cut or unexplained drop was drawn).

## T13 — Weekly precompute

Done 05ae625. Open for T12: the explorer must send `parcel_id`; `history_years` is not part of the match.

A script computes the field outlook for known fields (the parcels the explorer has
served or a configured list) into a file the API serves; unknown fields are computed
live. Runs in permitted hours.

Done when: a test that the API serves a precomputed outlook and falls back to live,
and the script is documented in `scripts/README.md`.

## T14 — Radar in event detection

Only if T7 finds median delay > 10 days with more than half from cloud gaps. Then
Sentinel-1 joins event detection (not the forecast), using the existing source module,
and T7's scores are rerun.

Done when: either T7's numbers show the criterion fails (ticket closed as not needed),
or radar detection is tested and rescored.

## T15 — TiRex-2 adapter fine-tune

One adapter shared over all crops on the departure from the calendar, trunk frozen
(ADR-0008), windows from all origins of the fit seasons. Paired against the any-day
model, needs a significant gain (ADR-0014). Reopens ADR-0012 for this one question; the
write-up says it is the second model decision on 2024–2026 and that 2027 re-checks it.

Done when: the run is done in permitted hours and is a row in `v3-experiments.md` with
its verdict.

## T16 — Final runs and docs

Data gaps (found 2026-12-19): of the 203 new fields 6 have no series (Sentinel-2 search failed) and about 45 lack Open-Meteo weather (HTTP 429); about 20 lack SoilGrids. `data/extra_v3_fill.sh` (log `extra_v3_fill.log`) refetches them with one worker and an hour between rounds; the series before the fill are in each dataset's `before_fill/`. The runs with the new fields start only after the log says "all complete" or the remaining gaps are named in the report.

From T9, decided by the user on 2026-12-19: the departure alert ships, worded as a hint everywhere, with its numbers next to it (precision 0.19 [0.15; 0.23], recall 0.45 [0.37; 0.53], lead 79 days, lift 1.26 after T17, the figures the decision was made on; with the shipped fit 0.17, 0.48, 81 days, 1.19 [1.01; 1.36]). Its chosen rule (30 % edge, 3 scenes) sits at the edge of the search grid. On 2026-12-21 the user switched it off by default (ADR-0016, amendment).

From T6: the user accepted the labels as a whole but gave no per-case verdicts; some fields cannot be read from the curve at all. Report detection also on high- and medium-confidence labels only, and say that one labeller made them.

From T8: the harvest range covers 0.68 (grain maize 0.50) of an intended 0.80; any widening is chosen on the fit seasons. Silage maize peak is 34 days off. The T8 backtest read dates outside the field outlook and without restarts; the final run must go through the field outlook.

From T11: since 2023 peas are SNAR 213/214 and field beans 211, and no crop group maps them; that is why only 39 of 100 pulse fields could be drawn. Mapping them changes existing windows: decide with the user, then draw the rest.

From T7: restart after re-sowing is significantly worse (−85 %, 8 field-seasons) and its detection finds 0 of 17; it must not ship as a restart. Unexplained drops: 2 of 15 detected. A learned detector for these two types is due under Q14, but 17 and 15 labels cannot train one; decide with the user.

The shipped model, as the tickets came out: v2's method with the new pulse codes and the
203 new fields in the fit (data rule). It is fitted on v2's three named origins per crop,
because T2 failed, with v2's band, because T3 failed, without the adapter (T15) and
without the productivity index (T10). README results on all and on the old origins, the
products and their metrics, "Where it fails" updated; CHANGELOG; `v3-experiments.md`
complete; ADR statuses, ADR-0016. The forecast map is documented on the pixel branch (P11).

Done when: all of the above is committed and the user has the summary. No push.

## T17 — User decisions of 2026-12-13

The user decided on 2026-12-13, after T7 and T11:

1. **Re-sowing and unexplained drop are flags only in v3.** A detected re-sowing no
   longer restarts the forecast (T7: detection 0/17, restart −85 %); it is shown like an
   unexplained drop. The learned detector for both types (Q14) is postponed past v3.
2. **SNAR 211, 213, 214 join the pulses group** (peas and field beans under their codes
   since 2023). This changes existing windows and therefore the v2 figures; T16 reports
   the base again on the new mapping. Then draw the missing pulse fields (target 100,
   excluding every field already held) and collect them after T11's collection.

Acceptance: the event tests show re-sowing as `flag`; the crop-group tests cover the
three codes in both mappings; the top-up sample and its collection are running.

**Done (2026-12-13, branch `v3/practical-t17`).** Re-sowing is reacted to with
`flag`: no restart, no calendar shift; the detector rules are unchanged (a harvest
after a second emergence is still read on the new stand). `EventReading` lost its
calendar shift. The three codes were checked over the cached INVEKOS responses before
mapping: 211 WINTERACKERBOHNEN, 213 WINTERKÖRNERERBSEN, 214 SOMMERKÖRNERERBSEN in
2023-2026 only, never under another name. Note that 211 and 213 are autumn-sown and
read on the pulses calendar, which starts on 1 January.

Top-up: `data/extra_v3_pulses_topup/sample.sh` (seed 17, reference years 2021 2023
2024 2025, `--per-group 16`, the legume codes with 211 213 214, `--exclude` the six
v2 datasets and the three `extra_v3_*`: 627 sites). 64 sites, 16 per reference year,
so 103 pulse fields with the 39 of `data/extra_v3_pulses`; pulse seasons 2019-23 / 2024-26:
38 / 38. Collection: `data/extra_v3_pulses_topup/collect.sh`, started 19:50 detached
(`nohup caffeinate -i sh collect.sh >> collect.log`, PID 80804); it polls every 5 min
until no other `build_sites.py` collect (nor T11's `extra_v3_collect.sh`) runs, then
collects with T11's settings under `nice -n 20`. Log:
`../rscf-release/data/extra_v3_pulses_topup/collect.log`.
