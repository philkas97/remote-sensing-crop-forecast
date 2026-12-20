# ADR-0012: v2 ships more data, not new features

Status: accepted — 2026-12-11 (release v2). The fine-tune deferred here was reopened
once for v3, as one adapter shared over the crops, and failed the same rule
([ADR-0016](0016-v3-practical-ships-a-field-outlook-around-v2s-model.md)); 2027 decides next.

## Context

v2 set out to put the weather forecast, crop-specific models and more data into the
season forecaster. The rule was written before the runs (`docs/specs/v2/spec.md`,
ADR-0006): a feature or method ships only with a significant pooled gain on the test
seasons 2024–2026 and no crop significantly worse; data ships if it is not
significantly worse. Every candidate was run as one full `crop_backtest.py` against the
model before it, paired on the same forecasts, bootstrap over site-seasons
(`docs/research/v2-experiments.md`).

Results, gain in MAE [95 %]:

- 2022 as a fit season: +3.7 % [2.5, 4.9]; soybean −6.4 %.
- 168 extra sites for the small crops: +1.1 % [0.3, 1.8] on the v1 sites; soybean
  +4.6 %.
- Per-crop phenology: +4.7 % [2.8, 6.4], from 2024 alone; 2025 and two crops
  significantly worse. With each crop free to drop it: the same.
- EC46 outlook (all sites, 2024–26): +0.8 % [0.3, 1.3]; 2025 and two crops
  significantly worse, 2026 no gain (−0.6 %).
- Field analog years: +0.6 % [0.1, 1.2] on the old base, +0.4 % [−0.2, 0.9] once the
  extra sites were in.
- Per-crop trees: −0.2 %. Band per lead time: three crops significantly worse in CRPS.

## Decision

- v2's model is the v1 correction, unchanged in its features, fitted with 2022 and the
  extra sites (13 crops, peas and field beans new): +4.8 % [3.6, 5.9] over v1 on the v1
  sites, no crop significantly worse.
- Every new feature group and method ships switched off (ADR-0010) and documented.
- None is re-decided on 2024–2026 again. The next test season, 2027, decides.
- Not run for v2: a TiRex-2 fine-tune per crop, soil moisture at the forecast date, a
  memory of the correction's own past errors per field. With no new input carrying
  from one season to the next, a fine-tune chosen on the same test seasons would face
  the same question; they wait for 2027 (`v2-experiments.md`, rows 11, 14, 15).

## Consequences

- The weather and phenology features share one failure: trees fitted with a warm,
  early season learn a link that holds in 2024 and turns in 2025. Five fit seasons are
  too few to learn how the weather of one season shifts a crop, and the test seasons
  have now been looked at twice. Choosing on them again would fit the test set.
- The web app and the CLI need nothing new at runtime: no EC46 archive, no ECMWF
  account, no extra covariates.
- Soybean was the one crop the 2022 season hurt; the extra fields brought it back. The
  small crops remain the thinnest part (potato 26 fitting seasons, peas and field beans
  7 test site-years per date).
