# Event labels

Written by `scripts/event_labels.py report` on 2026-12-13; labels in `event_labels.csv`, sample in `event_label_sample.csv`.

300 of 300 sampled field-seasons labelled. Field-seasons and events per crop group (a field-season can carry several events; `none` is one per field-season without an event):

| crop group | field-seasons | cut | harvest | resowing_bare | unexplained_drop | none |
|---|---:|---:|---:|---:|---:|---:|
| grain_maize | 24 | 0 | 18 | 1 | 0 | 5 |
| grassland_forage | 23 | 36 | 3 | 2 | 1 | 1 |
| potato | 23 | 0 | 22 | 0 | 0 | 1 |
| pulses | 23 | 0 | 22 | 2 | 0 | 0 |
| silage_maize | 23 | 0 | 22 | 0 | 0 | 1 |
| soybean | 23 | 0 | 17 | 2 | 4 | 2 |
| spring_cereal | 23 | 0 | 21 | 1 | 1 | 0 |
| sugar_beet | 23 | 0 | 16 | 0 | 5 | 3 |
| sunflower_pumpkin | 23 | 0 | 19 | 2 | 1 | 3 |
| winter_barley | 23 | 0 | 22 | 2 | 1 | 0 |
| winter_rapeseed | 23 | 0 | 21 | 4 | 0 | 0 |
| winter_rye_triticale | 23 | 0 | 23 | 0 | 1 | 0 |
| winter_wheat | 23 | 0 | 22 | 1 | 1 | 0 |
| **total** | 300 | 36 | 248 | 17 | 15 | 16 |

Confidence over all rows: high 52, medium 124, low 156.

## How the labels were read

Each label comes from the field's clear observations drawn over its crop's calendar
band (`event_labels.py render`), without the rule detector's output.

- **Date**: the best estimate of when the event happened, between the last clear
  observation before it and the first after it. Across a cloud gap that is the middle
  of the gap, and the confidence is `low`.
- **harvest**: the date the green canopy reaches bare-soil level at the end of the
  crop's cycle. For cereals, rapeseed and pulses LAI cannot tell ripening from the
  cut, so it is the end of the fall; for potato the haulm collapse; for oil pumpkin
  the end of the vine canopy. No `harvest` label when the record ends with the canopy
  still standing (those field-seasons are `none` if nothing else happened).
- **cut**: a step down in grassland or clover grass, usually followed by regrowth.
  Forage mixtures cut once with no regrowth (vetch-, pea-cereal mixes) are `harvest`.
- **resowing_bare**: the field stays bare long past the calendar's green-up, or is
  bare over the winter for an autumn-sown crop. Date: the observed emergence if a
  canopy follows, otherwise the date by which the calendar has the crop green.
- **unexplained_drop**: a sustained fall of the canopy in mid-season, before the
  crop's usual ripening or harvest, with no sign of a management cause. Never given
  a cause in `type`; possible causes are in the note only.
- Not labelled: catch and cover crops ended before the crop's sowing, catch crops
  after harvest, and single-observation dips that recover (atmospheric spikes).
- `confidence` says how sure the type and date are: `high` (a clean step within
  about ten days), `medium`, `low` (gap, gradual change or doubtful type).

## Spot-check (T6): 30 field-seasons, drawn at random (seed 20261213)

The user records agree / disagree / unsure in `event_labels_spotcheck.csv`.

| # | field-season | labels | verdict |
|---:|---|---|---|
| 117 | `extra_legume/1fbf4cdd1fc4/2025` | harvest 2025-09-28 |  |
| 71 | `extra_legume/21d381db57ca/2019` | harvest 2019-07-08 |  |
| 186 | `extra_legume/2c97569d8dbd/2025` | resowing_bare 2025-07-10; harvest 2025-09-30 |  |
| 76 | `extra_legume/5e1766c66bc7/2023` | harvest 2023-07-25 |  |
| 80 | `extra_legume/79a8533e5e32/2023` | harvest 2023-07-05 |  |
| 82 | `extra_legume/7f1e94ce3e17/2023` | harvest 2023-07-08 |  |
| 119 | `extra_legume/9d5e9b58a834/2019` | harvest 2019-09-28 |  |
| 258 | `extra_legume/c0dd105430f5/2020` | harvest 2020-08-05 |  |
| 280 | `extra_oilseed/0d7b013b863d/2022` | harvest 2022-06-12 |  |
| 191 | `extra_oilseed/31fdde09c37f/2026` | harvest 2026-09-22 |  |
| 233 | `extra_oilseed/323174f97cbe/2023` | harvest 2023-06-25 |  |
| 234 | `extra_oilseed/37b43a2fc6a0/2023` | harvest 2023-06-27 |  |
| 5 | `extra_oilseed/5a9fbca322e2/2023` | harvest 2023-10-16 |  |
| 32 | `extra_root_crop/914da6973010/2019` | harvest 2019-06-20 |  |
| 215 | `extra_root_crop/adc19a844fd5/2026` | unexplained_drop 2026-05-28 |  |
| 58 | `extra_spring_cereal/f8e6e33cf1f7/2024` | harvest 2024-09-15 |  |
| 59 | `sites/06ec185b6c93/2025` | harvest 2025-08-12 |  |
| 60 | `sites/098b6e87261e/2020` | harvest 2020-08-25 |  |
| 288 | `sites/3254719cb844/2025` | harvest 2025-06-18 |  |
| 268 | `sites/57061e3ffcc8/2020` | unexplained_drop 2020-04-25; harvest 2020-06-25 |  |
| 153 | `sites/60a95ffe6ca7/2019` | harvest 2019-07-12 |  |
| 178 | `sites/65c14f113992/2021` | harvest 2021-10-30 |  |
| 105 | `sites/689a6a3d4026/2023` | harvest 2023-09-17 |  |
| 41 | `sites/b8cec42a821f/2019` | cut 2019-05-10 |  |
| 159 | `sites/d6cc976b4249/2025` | harvest 2025-07-03 |  |
| 66 | `sites/d7563fa906cd/2024` | harvest 2024-06-28 |  |
| 135 | `wheat/57c56d67c380/2024` | harvest 2024-09-05 |  |
| 295 | `wheat/631ecf18317d/2024` | harvest 2024-06-15 |  |
| 252 | `wheat/b3937ba99490/2022` | harvest 2022-06-15 |  |
| 300 | `wheat/feecba4239fd/2022` | harvest 2022-06-30 |  |
