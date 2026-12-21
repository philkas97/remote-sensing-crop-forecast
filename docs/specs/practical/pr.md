## Summary

v3, `v3/integration` against `release/v2`. The season forecaster keeps v2's method and is fitted on 203 more fields. Around it comes a field outlook (events, crop dates; the departure alert is in the code but off) and a forecast map of every interior 10 m pixel. Contexts no longer hold anything from after the forecast date.

**Decided by the user on 2026-12-21:**

- **The forecast map stays v2 per pixel.** On corrected curves neither it nor the split (field forecast × learned deviation) is significantly better at the pattern overall (+2.1 % [−0.0, 4.2] for the split). The split is better on grain maize and winter barley, v2 per pixel on winter wheat from 15 June, and v2 per pixel is built and tested (ADR-0017). The split is a candidate for a later release.
- **The departure alert is off.** Precision 0.17 [0.14, 0.21], recall 0.49 [0.42, 0.57], only 1.17 times as often right as picking fields at random [1.00, 1.34]. The code stays; `RSCF_DEPARTURE_ALERT=true` switches it on (ADR-0016, amendment).

```text
/api/forecast, weekly precompute
  field_outlook                 one entry point for a field on a date (ADR-0015)
    read_events                 cut → restart · harvest → end · re-sowing, drop → flag only
    season model                v2's method, 203 more fields
    crop dates                  peak, maturity, harvest, each with a range
    departure alert             off unless RSCF_DEPARTURE_ALERT=true
/api/forecast-map (new)         streams its progress, finished maps kept on disk
  refused after a cut or harvest, with the reason
  season model on every pixel's own curve
```

```diff
 context of a forecast
-  haze spikes struck with the whole record, the scene after the date included
+  haze spikes struck with scenes up to the forecast date (quality.as_of)
```

What failed its rule stays in the code, switched off (`--all-origins`, `--adapter`, the band per lead time), or was dropped (productivity index). All runs: `docs/research/v3-experiments.md` and `pixel-forecast.md`.

## Evidence

Test seasons 2024–2026, paired, 95 % bootstrap intervals.

- **Accuracy. Before:** v2's method. **After:** the 203-field fit, **as good, not better**, over every date: +0.1 % [−0.4, 0.7] on 25 151 forecasts. On v2's three dates per crop +0.7 % [0.2, 1.2] (3428). Significantly worse on every date: 2025 (−1.7 % [−2.6, −0.9]) and spring cereals (−2.0 % [−4.3, −0.2]). Against the anchored calendar it gains 13 % [12, 15].
- **After a cut. Before:** the forecast ran on from the uncut sward. **After:** it restarts, +2.4 % [1.5, 3.5] on 1063 forecasts. 28 of 36 cuts and 207 of 248 harvests are found; none of 17 re-sown fields.
- **Inside the field. Before:** one curve per field. **After:** on 117 wheat sites (918 field forecasts), the split has 21.3 % [19.6, 23.0] less pattern error than a uniform field and 14.6 % [13.0, 16.2] less than the zone map of earlier seasons. No crop is significantly worse. The map's own method was compared with the split only.
- **Leak. Before:** a later scene could change a forecast. **After:** `test_a_reading_after_the_forecast_date_changes_no_forecast` holds for pixels and the field mean. `test_the_map_and_the_backtest_forecast_every_pixel_alike` ties the map to its backtest.
- **Alert off.** `test_with_the_alert_off_a_field_below_its_band_gets_no_alert_and_no_word_of_one` and `test_with_the_alert_off_a_precomputed_alert_is_not_served`; the alert's own tests run with it switched on.
- **Checks (2026-12-21):** 913 tests pass, network tests included; `ruff` and `mypy src` are clean; the frontend's 33 tests pass and it builds.

No screenshot: the ones of the map are from before the last changes to the app.

## Merge Danger

**Door:** two-way

The model is a JSON file in the package; reverting restores v2's. The API only gained optional fields and one endpoint. New cache entries lie beside the old ones. Nothing is migrated or deleted.

**Blast Radius:** forecasts

- Every season forecast changes a little.
- After a detected harvest `/api/forecast` returns no forecast dates and sets `season_ended`. A client that expects a fan must handle that.
- `crop_backtest.py` refuses series collected before 2026-12-20; `scripts/rebuild_series.py` adds the missing columns from the pixel cache.
- A first map of a field reads eight seasons, about 20 minutes. A new date on a 22 ha field keeps the CPU busy for one to two minutes.
- The map was measured on wheat sites and the crops of their rotation only, and not with the shipped 203-field fit.
- 2024–2026 have now been used for three releases. 2027 is the first season none of the choices was made on.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
