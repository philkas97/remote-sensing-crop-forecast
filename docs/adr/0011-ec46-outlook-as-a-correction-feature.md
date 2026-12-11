# ADR-0011: The EC46 outlook as a correction feature

Status: accepted — 2026-12-11 (release v2; whether it ships follows from its backtest)

## Context

The user asked for weather forecasts in the season model. The weather oracle
(`docs/research/v2-weather-outlook.md`) puts the ceiling at +4.2 % MAE for perfect
horizon weather and +2.9 % for six perfect weeks, so a real forecast can add at most a
fraction of that. The sub-seasonal PoC (`docs/research/subseasonal-austria.md`) found
EC46 skill in temperature to week 3–4 and almost none in precipitation after week 2.
Past runs come only from ECMWF's S2S archive (ADR-0009: free account, evaluation only);
Open-Meteo serves the live run but keeps no history.

## Decision

- A feature group `weather_outlook` (ADR-0010) gives the trees, per horizon step, the
  latest EC46 run's mean temperature anomaly, summed precipitation anomaly and mean
  temperature spread from the forecast date to that step, and the share of those days
  the run covers. The run is the latest at or before the forecast date, at most a week
  old: what was available that day.
- **Anomalies against the model's own climate**, from the runs of the other years
  within a week of the same calendar date, at the same lead day and grid cell. This is
  the PoC's `ec46_cal` bias correction, needs no observation and leaves the forecast
  year out. The `blend40` shrinkage the PoC uses for categorical outlooks is not
  applied: the trees learn the weight against the calendar.
- **Cumulative, not weekly; no heat days yet.** The spec asked for weekly anomalies of
  weeks 1–6 and heat days. The trees need one value per horizon step, and a step's
  canopy answers to the weather since the forecast date, so each column is the
  cumulative mean (temperature) or sum (precipitation) from the forecast date to the
  step — what the weather oracle measured too. Heat days need daily Tmax, which the
  `tmax` download (`s2s.EXTRA_GROUPS`) brings but `load_daily` does not read yet; the
  group goes without them until it passes on mean temperature.
- **The model climate uses every other year**, later ones included: a 2024 forecast's
  anomaly is taken against the 2015–2023 and 2025–2026 runs. The forecast year's own
  run never enters, so the target does not leak, but a forecaster in 2024 could not have
  had the later runs. With ECMWF's reforecasts (20 years per run) this would be exact;
  for an experiment that fails anyway it was not worth the extra download.
- One table per run on the 1.5° grid (`forecast/outlook.py`, built by
  `scripts/ec46_outlook_table.py`), interpolated bilinearly to the site.

## Consequences

- The backtest needs runs for every forecast date of the fit and test seasons, 2026
  included. Without them the trees see NaN where they were trained on values.
- Shipping it would need a live source: the Open-Meteo EC46 run (`sources/subseasonal.py`)
  turned into the same anomalies, with the archive's table as the model climate. That
  work is only worth doing if the group passes ADR-0006.
