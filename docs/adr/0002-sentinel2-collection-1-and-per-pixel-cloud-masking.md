# ADR-0002: Use Sentinel-2 Collection-1 and mask clouds per pixel

Status: accepted — 2026-08-21

## Context

Earth Search offers several Sentinel-2 L2A collections, and STAC items carry an
`eo:cloud_cover` property. Both invite a choice that is easy to get wrong in ways
that do not fail loudly.

`sentinel-2-l2a` spans multiple processing baselines. Baseline 04.00 introduced a
radiometric offset, so digital numbers before and after it are not comparable. A time
series crossing that boundary contains a step change that looks like a real signal.

`eo:cloud_cover` describes an entire 110 × 110 km tile. Our unit of observation is a
single 10 m pixel. Over Austria, partial cloud is the norm, so tile-level cloud cover
is close to uninformative about any given pixel.

## Decision

Default to `sentinel-2-c1-l2a` (Collection-1), which is uniformly reprocessed and
therefore radiometrically consistent across years.

Decide pixel usability from the Scene Classification Layer (SCL) band alone. Treat
classes 4, 5, 6 and 7 (vegetation, not-vegetated, water, unclassified) as usable, and
everything else — cloud, cirrus, both shadow classes, snow, saturated, no-data — as
not. Use `eo:cloud_cover` only as a permissive scene prefilter, set at 90 %.

Read the SCL pixel first and skip the reflectance reads entirely when it is not
usable.

## Consequences

Time series are comparable across years without a baseline correction step.

Clear pixels under mostly-cloudy tiles are retained. In testing over the Marchfeld,
several usable observations sat under tiles reporting more than 50 % cloud; a
tile-level filter at a conventional threshold would have discarded them, thinning the
series exactly where revisits are already scarce. A live test asserts this case stays
covered.

Reading SCL first cuts roughly ten of thirteen range requests for every cloudy scene,
which over eastern Austria is most of them outside summer.

Observations are kept in the bundle even when the pixel is unusable, with
`is_usable` false. Knowing a date was cloudy is information the forecasting model can
use through the observation mask, and discarding it at collection time would throw
that away irreversibly.

An observation with no SCL reading is treated as unusable rather than assumed clear:
we cannot prove the pixel is clean, and a false clear pixel is a spurious data point
in the target series.
