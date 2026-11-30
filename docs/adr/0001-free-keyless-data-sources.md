# ADR-0001: Build on free, keyless data sources

Status: accepted — 2026-08-21

## Context

The project needs satellite spectral data, weather, soil and crop type for arbitrary
points in Austria. Each domain has commercial options (Sentinel Hub, Planet, paid
BFW shapefiles) and free ones, and the free ones vary in whether they require an
account.

The immediate goal is a working data-collection API, not a production service. Every
credential requirement is friction that blocks that goal, and every paid dependency
is a decision that is hard to reverse once code is written against it.

## Decision

Use only sources that need no account, no API key and no payment:

- Sentinel-2 via Earth Search STAC on AWS Open Data, read as COGs over anonymous HTTPS
- GeoSphere Austria DataHub for Austrian gridded weather
- Open-Meteo for derived agronomic variables and non-Austrian coverage
- ISRIC SoilGrids for depth-resolved soil properties
- BFW eBOD public vector tiles for the Austrian soil map
- AMA INVEKOS via the LFRZ OGC API Features service for crop type

Each provider is confined to one module under `sources/`, behind domain types in
`models.py`. Swapping a provider is a new source module plus a config change.

## Consequences

The whole pipeline runs immediately after `uv sync`, with no setup step. This is
worth a lot for onboarding and for CI.

The main cost is satellite throughput. Point extraction from COGs means one HTTP
range read per band per scene, which does not scale to training-set sizes: a single
point-year over twelve bands is roughly 800 requests. Accepted for now, with two
mitigations already in place — per-pixel disk caching, and bounded concurrency after
unbounded concurrency triggered S3 throttling and turned a two-minute job into forty.

For bulk backfill we will need a second satellite provider. The Copernicus Data Space
Ecosystem's Sentinel Hub Statistical API aggregates server-side and is the obvious
candidate; it requires OAuth2 credentials, which is exactly the friction this ADR
avoids for now but which is justified once volume is the constraint.

Secondary consequences: BFW's free tier is a generalised tile set rather than the
full-attribute shapefiles, so `ackerwert` and soil classes come at coarser fidelity
than BFW sells. SoilGrids has been taken offline for maintenance before, so eBOD acts
as its Austrian fallback rather than a mere supplement.

Attribution is a licence obligation, not a courtesy: AMA is CC BY 4.0 and BFW is
CC BY 3.0. `PointBundle.attributions()` derives the required notices from the data
actually present, so the frontend cannot forget them.
