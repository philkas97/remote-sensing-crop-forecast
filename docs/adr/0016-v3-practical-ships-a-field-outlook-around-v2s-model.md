# ADR-0016: v3 ships a field outlook around v2's model, refitted on more fields

Status: accepted — 2026-12-20 (v3 practical package, T16)

## Context

v3 set out to make the season forecast usable on any day and to derive from it what
people decide with (ADR-0015). Each change had its rule before its run (ADR-0014): a
capability must not be worse, a feature or method must gain, data must not be
significantly worse. All were scored on the test seasons 2024–2026, paired, with a
bootstrap over field-seasons (`docs/research/v3-experiments.md`).

Model changes, gain in MAE over the model before [95 %]:

- Correction and band refitted on every 5-day origin: −0.1 % [−0.8, 0.5] on all
  origins, −0.7 % [−1.3, −0.2] on the old ones; three crops worse. **Failed.**
- A band per crop and lead time: CRPS +0.8 %, silage maize worse. **Failed.**
- A TiRex-2 adapter shared over the crops: +0.2 % [−0.2, 0.6]; 2025 worse. **Failed.**
- A productivity index: year-to-year r 0.35 and 0.45 against a bar of 0.5. **Failed.**
- Peas and field beans under their codes since 2023: 0.00 %. **Passed** as data.
- 203 more fields in the fit: +0.1 % [−0.4, 0.7] on all origins, +0.7 % [0.2, 1.2] on
  the old ones. Spring cereals −2.0 % [−4.3, −0.2], 2025 −1.7 % [−2.6, −0.9].
  **Passed** as data. (Before the as-of correction below: +0.7 % [0.1, 1.2] and +0.6 %
  [0.0, 1.1].)

Products:

- Restart after a cut: +2.4 % [1.5, 3.5] (+1.6 % [0.4, 2.9] when decided). Restart after a re-sowing: −85 %.
- Crop dates with a range, and a departure alert that is right 1.17 times [1.00, 1.34] as
  often as chance with the shipped fit (1.24 with v2's method; 1.19 and 1.26 when
  decided).

## Decision

- The shipped model is v2's method, fitted on its three named origins per crop with the
  203 extra fields and the new codes. Its features, its band method and TiRex-2 are
  unchanged.
- The data rule reads the pooled result, as for 2022 in ADR-0012, where soybean lost
  6.4 %. Spring cereals and 2025 are named wherever the gain is.
- The headline is the score on every origin. The old origins stay next to it.
- Only a cut restarts a forecast, a harvest ends it. Re-sowings and unexplained drops
  are flags.
- The departure alert ships as a hint, with its numbers next to it, by the user's
  decision of 2026-12-19. **Switched off by default since 2026-12-21** (see the
  amendment below).
- What failed stays in the code switched off (`--all-origins`, `--band-by-lead`,
  `--adapter`) or is dropped (the index). None is re-decided on 2024–2026.

## Consequences

- The anchored calendar gains more from the new fields than the forecaster does, so the
  headline gain is below v2's although the forecasts are no worse.
- More fitting fields did not significantly help the crops they were drawn for. The next
  thing small crops need is test seasons.
- The three test seasons have now been used for three releases. 2027 is the first
  season none of the choices was made on.
- Every product is scored apart from the LAI error, and a change to the model means
  scoring them again.

## Amendment 2026-12-20: contexts as of the forecast date

Every score above was first measured with contexts whose last scene had been judged by
the scene after it (ADR-0005, amendment). Fit, backtest and products were run again
without that, with the same rules, thresholds, features and crops (T18 in
`docs/research/v3-experiments.md`). The figures for the 203 fields, the restart after a
cut and the alert are the new ones; the rest, the failed candidates and the re-sowing
restart, were not run again and stand as decided.

No ship rule came out differently. Two results are weaker than when the user decided: the
203 fields no longer gain significantly on every origin, and the alert's lift over chance
only just excludes 1 (lower bound 1.004).

## Amendment 2026-12-21: the departure alert is off

On the corrected contexts the alert was right for 17 of 100 flagged field-seasons, where
15 of 100 picked at random would have ended in the lowest tenth of their crop (lift 1.17
[1.004, 1.34]). The user decided on 2026-12-21 that v3 does not serve it. Its code, its
rule and its scores stay: `settings.departure_alert` (`RSCF_DEPARTURE_ALERT=true`) switches
it on for the API, the web app and the weekly precompute, and `OutlookSettings` keeps it on
for the backtests. With it off the response's `alert` is `null`, also for an outlook the
precompute computed while it was on, and no note mentions it.
