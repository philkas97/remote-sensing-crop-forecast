# ADR-0007: Field explorer — windowed reads, MapLibre, and basemap.at

Status: accepted — 2026-08-22

## Context

The explorer had to show a field's spatial pattern on a grid and its time series with
a forecast. The obvious implementation — call the existing point API once per grid
cell — does not work. A 10×10 grid over 40 scenes and 13 bands is over fifty thousand
HTTP range requests for one field, which is hours.

## Decision

**Read windows, not points.** A windowed COG read costs one range request whatever
its size, so one read per band per scene covers an entire Feldstück at native 10 m
resolution — about five hundred requests instead of fifty thousand. `field.py` reads
the field's bounding box, computes metrics per pixel, then aggregates pixels into
display cells.

**MapLibre GL JS** as the renderer: open source, no API key, no account.

**basemap.at 30 cm orthophoto** as the basemap. A grid of coloured squares is only
interpretable if you can see what lies under it — the tramlines, the headland, the
wet corner. On a street map the overlay is abstract colour. basemap.at is Austrian
government data, free, keyless, CC BY 4.0.

**React + TypeScript + Vite**, with the chart written as plain SVG rather than pulled
from a library, because the mark specification is exact and fighting a library's
defaults to reach it costs more than drawing it.

**FastAPI** for the backend, reusing the package directly. It also proxies INVEKOS,
which sends no CORS headers and therefore cannot be called from a browser at all.

## Consequences

A cold field over a full season takes about ninety seconds; the same field is under a
second once cached. The UI states that rather than pretending otherwise.

Two resolutions coexist and must not be confused: the 10 m pixel grid we read, and
the display cell grid we aggregate onto. A cell averages the pixels inside both
itself and the field boundary.

Cells are **clipped to the field polygon** before being sent. Painting an edge cell's
full rectangle colours the neighbouring field with this field's values, which looks
like data and is not.

The default colour mode is **deviation from the field mean**, not absolute value.
Measured on a real field, absolute mode renders the whole field near-uniform because
the seasonal signal dominates everything else; the deviation mode on the same field
and date shows a clear north-east weakness. Absolute answers "how much canopy",
deviation answers "which part of this field is underperforming", and only the second
is a question a grid view is needed for.

The absolute scale's domain is fixed across the whole period rather than recomputed
per date. Per-date rescaling would make every date look alike and encode within-date
rank instead of magnitude, hiding the season entirely.

Three things this cost, worth stating: MapLibre v6's web worker is broken under
Vite's dependency pre-bundling and fails silently — no error, no event, only GeoJSON
sources that never load while raster tiles keep working — so `optimizeDeps.exclude`
carries a comment explaining why removing it breaks the map. Serving the frontend
from the API in production is not set up; `npm run build` produces static files and
where they are hosted is left open. And the explorer reads INVEKOS parcels for one
year at a time, so a field whose boundary changed between years must be re-selected.
