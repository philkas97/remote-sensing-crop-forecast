# ADR-0003: Resample onto a regular grid and carry an observation mask

Status: accepted — 2026-08-21

## Context

TiRex-2 expects regularly spaced time series. Sentinel-2 does not provide them:
revisits are roughly every five days, but cloud removes an irregular subset, leaving
gaps from days to weeks. Weather arrives on its own daily grid.

Interpolating the gaps is unavoidable if the model needs even spacing. Doing only
that is harmful — the model cannot distinguish a measured value from a manufactured
one, and long smooth interpolated stretches look like confident real signal.

## Decision

Resample the vegetation index onto a fixed cadence (default 5 days), averaging
multiple acquisitions that land in one bin, and emit an `observed` column that is 1
where the bin contained a real cloud-free acquisition and 0 where it did not.
Interpolate the target by default, but never without the mask.

Align weather onto the *same* grid the observations define, rather than resampling it
independently. Sum accumulating variables (precipitation, radiation,
evapotranspiration, durations) and average state variables (temperatures, moisture).

## Consequences

The mask becomes a covariate the model can use to discount interpolated regions, and
a data-quality measure for filtering training samples — the CLI reports it as a
coverage percentage.

Aligning weather explicitly rather than by independent resampling was not optional.
`pandas.resample` anchors each series to its own origin, so weather bins landed
between observation bins and every weather column came back NaN — silently, since a
left join produces missing values rather than an error. `resample(origin=...)` does
not fix it either: the parameter is ignored for day-and-longer frequencies. Binning
weather rows onto the observation grid directly makes alignment true by construction
at any cadence. A regression test uses deliberately misaligned start dates.

Sources disagree about timezone awareness — GeoSphere stamps a UTC offset, Open-Meteo
does not — and pandas raises rather than misaligning when the two meet. Indices are
normalised to naive UTC in the one place that sees multiple providers.

Averaging within a bin loses sub-cadence detail. At 5 days against a ~5 day revisit
that is rarely more than one observation, and the mean of two is a better estimate
than an arbitrary pick.

The cadence stays configurable. Multi-cut forage and grassland produce saw-tooth
traces rather than one seasonal curve, so `has_single_growth_curve()` exists to keep
them out of single-curve training sets.
