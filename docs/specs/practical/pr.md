## What and why

Release 3.0.0, to be merged into `main` after v2. It makes the forecast usable on any day and derives from it what people decide with. The season forecaster keeps v2's method and is fitted on 203 more fields. Around it comes a field outlook (events, crop dates; the departure alert is in the code but off) and a forecast map of every interior 10 m pixel.

```text
/api/forecast, weekly precompute
  field_outlook                 one entry point for a field on a date (ADR-0015)
    read_events                 cut → restart · harvest → end · re-sowing, drop → flag only
    season model                v2's method, 203 more fields
    crop dates                  peak, maturity, harvest, each with a range
    departure alert             off unless RSCF_DEPARTURE_ALERT=true
/api/forecast-map (new)         season model on every pixel's own curve
                                streams its progress, finished maps kept on disk
```

**Fixed**, v2's faults first:

- **Readings from after the forecast date.** Haze spikes were judged with the following scene (in v1 and v2, fit and scores included). Hindcasts, past requests and `rscf season --date` also read up to 4 days of later weather or scenes. In the app and the CLI a context now ends with what was known on the date. In the backtest a named origin such as "apr15" is the first 5-day grid step on or after that date, so its context can hold scenes from up to 3 days after the label; it still ends before the first forecast step. The fixes of 2026-12-28 did not change the fit or the scores.
- **AROME.** v2 lost its short-range weather forecast without an error when GeoSphere stopped the `nwp-v1` product. v3 reads `nwp-v2`, and uses today's run only for a request whose last date is at most two days back.
- A winter crop sown this autumn is no longer taken for harvested, in the app and in `rscf season`.
- An INVEKOS outage is reported as one, not as "no parcel here".

**Decided by the user on 2026-12-21:**

- **The forecast map stays v2 per pixel.** The alternative, the split (field forecast × learned deviation), is not significantly better at the pattern overall (+2.1 % [−0.0, 4.2]). It is better on grain maize and winter barley, v2 per pixel on winter wheat from 15 June (ADR-0017). The split is a candidate for a later release.
- **The departure alert is off.** Precision 0.17 [0.14, 0.21], recall 0.49 [0.42, 0.57], only 1.17 times as often right as picking fields at random [1.00, 1.34] (ADR-0016, amendment).

**Season rules around sowing** (decided on 2026-12-28):

- A harvested winter-crop field stays "harvested" until 1 October and has no map, also where clouds hid the harvest. The field forecast says the season has ended; over a date range that starts after the harvest it still draws the stubble. Volunteers or a catch crop on the stubble cannot be told from a sowing. From 1 October the next season is forecast, whether or not anything has come up.
- A date range that reaches back to the previous harvest counts as the harvested season; "just sown" applies when it starts after that harvest.

What failed its rule stays in the code, switched off (`--all-origins`, `--adapter`, the band per lead time), or was dropped (productivity index). All runs: `docs/research/v3-experiments.md` and `pixel-forecast.md`.

A collection of whole-field data beyond wheat is running. It is not part of this PR.

## How it was checked

- [x] `uv run pytest -m "not network"` passes: 953 tests with every extra; 928 passed, 7 skipped with CI's extras
- [x] `uv run ruff check . && uv run ruff format --check . && uv run mypy src`
- [x] For a forecasting change: numbers with `n`, against the baselines and the crop climatology (below)
- [x] For a new source: endpoint and parameters recorded in `docs/research/data-sources.md`

Also the 28 network tests and the frontend's 33 tests pass. All on macOS; CI on this PR is the first run on ubuntu.

Test seasons 2024–2026, paired, 95 % intervals.

- **Accuracy.** MAE over every forecast date (25 151 forecasts): v3 0.58, anchored crop calendar 0.67, crop calendar alone 0.80, TiRex-2 zero-shot 0.85, persistence 1.47. That is 13 % [12, 15] better than the anchored calendar.
- **Against v2's method** the 203-field fit is **as good, not better**, over every date: +0.1 % [−0.4, 0.7]. On v2's three dates per crop +0.7 % [0.2, 1.2] (3428). Significantly worse on every date: 2025 (−1.7 % [−2.6, −0.9]) and spring cereals (−2.0 % [−4.3, −0.2]).
- **After a cut. Before:** the forecast ran on from the uncut sward. **After:** it restarts, +2.4 % [1.5, 3.5] on 1063 forecasts. 28 of 36 cuts and 207 of 248 harvests are found, none of 17 re-sowings (labels by one AI agent).
- **Inside the field. Before:** one curve per field. **After:** on 117 wheat sites (918 field forecasts), the split has 21.3 % [19.6, 23.0] less pattern error than a uniform field and 14.6 % [13.0, 16.2] less than the zone map of earlier seasons. The map's own method was compared with the split only.
- **Leak. Before:** a later reading could change a forecast. **After:** `test_a_reading_after_the_forecast_date_changes_no_forecast` (map), `test_a_past_forecast_reads_nothing_from_after_its_date` (CLI), `test_a_hindcast_reads_no_weather_from_after_its_date` (API).
- **Alert off.** `test_with_the_alert_off_a_field_below_its_band_gets_no_alert_and_no_word_of_one`.

No screenshot: the ones of the map are from before the last changes to the app.

## Merge Danger

**Door:** two-way. The model is a JSON file in the package; reverting restores v2's. New cache entries lie beside the old ones. Nothing is migrated or deleted.

**Blast Radius:** forecasts

- Every season forecast changes a little.
- After a detected harvest `/api/forecast` returns no forecast dates and sets `season_ended`. A client that expects a fan must handle that. There is no map after a detected cut or harvest, nor for a winter crop from its season's end to 30 September; the reason is given.
- The API gained fields and one endpoint. Where an INVEKOS outage used to give an empty answer, the forecast map now reports an error.
- `crop_backtest.py` refuses series collected before 2026-12-20; `scripts/rebuild_series.py` adds the missing columns from the pixel cache.
- A first map of a field reads eight seasons, about 20 minutes. A new date on a 22 ha field keeps the CPU busy for one to two minutes.
- The map was measured on wheat sites and the crops of their rotation only, and not with the shipped 203-field fit.
- 2024–2026 have now been used for three releases. 2027 is the first season none of the choices was made on.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
