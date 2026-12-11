# ADR-0009: ECMWF's S2S archive behind a free account, for evaluation only

Status: accepted — 2026-12-02 (PoC, branch `poc/austria-s2s`)

## Context

ADR-0001 builds the project on sources that need no account. The sub-seasonal PoC
(`docs/research/subseasonal-austria.md`) gets ECMWF's extended-range ensemble (EC46)
keyless from Open-Meteo, but Open-Meteo keeps no past runs: `past_days` reaches back
about a month and `start_date` is refused before 2025-09-01. Without past runs at
known lead times, EC46 cannot be scored. The alternative was to archive Open-Meteo
ourselves and wait about three months for a first number, a year for one per season.

ECMWF's S2S database holds EC46 as issued: twice a week from 2015, daily from
2023-06-28, 46 days, on a 1.5 degree grid, plus reforecasts. It is free, CC BY 4.0 for
ECMWF's data, with a 48-hour delay for ECMWF. Since 2026 it is served by the ECMWF
Data Store (ECDS) through the CDS API, and that needs an account, a personal access
token and a one-off licence acceptance on the dataset page.

## Decision

Use the S2S archive (`s2s-forecasts`, origin `ecmwf`) behind a free ECDS account,
for **evaluation only**: scoring EC46 against SPARTACUS over 2015-2025, and fitting
whatever calibration that scoring shows is needed.

- The token is read from `RSCF_ECDS_KEY` or a separate `~/.ecdsapirc`, never from
  `~/.cdsapirc`: that file belongs to the Copernicus CDS, and one file cannot
  hold both services' URLs.
- Everything that serves a forecast (CLI, web app, `subseasonal_outlook.py`) stays
  keyless on Open-Meteo. Nothing a user runs needs the account.
- Downloads are cropped to Austria (`area`), stored once under `data/s2s/` and never
  fetched again: the same rule as the JSON cache, for binary GRIB.

## Consequences

EC46 can be scored on about ten years of Thursdays now, paired with the keyless
baselines on the same weeks, instead of on three months of our own archive next
spring.

The exception is narrow but real: the evaluation can no longer be rerun from a fresh
clone with `uv sync` alone. `scripts/s2s_fetch.py` says so and stops when no token is
found.

Two things differ between the archive and the live source, and the scoring has to
carry both: the archive is 1.5 degrees where Open-Meteo serves 36 km, and its
ensemble was 51 members before 2023-06-28 and 101 after. A calibration fitted on the
archive transfers to the live outlook only as far as those differences allow; that
is a measurement to make, not an assumption.
