# Context: remote-sensing-crop-forecast

## Purpose

Predict crop growth trajectories anywhere in Austria. The system observes a point on
the ground over time — spectrally from satellites, meteorologically from gridded
weather analyses, and structurally from soil and crop-registry data — and extrapolates
the resulting vegetation time series into the future.

## Glossary

**Point query** — the atomic request: one WGS84 coordinate plus one date or date range.
Everything the system does is built from point queries.

**Observation** — one satellite acquisition reduced to a single pixel at the query
point: reflectance per band, plus the SCL class that says whether the pixel is usable.

**Vegetation index** — a scalar derived from reflectances (NDVI, NDRE, NDMI, …).
Pure function of one observation; no I/O, no state. Indices divide into *bounded*
ones (normalised differences, which saturate once a canopy closes) and *unbounded*
ratios (which do not). That distinction, not the individual formula, is what decides
whether an index is useful mid-season.

**Biophysical variable** — a physical canopy quantity retrieved by inverting a
radiative transfer model: LAI (m² leaf per m² ground), FAPAR and FCOVER (fractions).
Unlike an index, it has a defined unit and meaning.

**Growth curve** — the seasonal trajectory of a canopy variable for one pixel (or a
field mean) in one growing season. This is what we forecast.

**Growth phase** — where a window sits on that curve: `green_up`, `stable` or
`senescence`. Difficulty differs between them by about a factor of six, so results
are always reported stratified by phase.

**Management event** — ploughing, cutting, harvest or re-sowing. A real, permanent step in the
series, caused by a human decision rather than by physics, and therefore not
predictable from reflectance history. Distinguishing these from atmospheric spikes is
a core requirement of the data-quality layer. The field outlook detects cut, harvest
and re-sowing (or a field that stays bare). It restarts the forecast after a cut and
ends it at harvest; a re-sowing is only flagged, like an unexplained drop (v3: the
rules found none of the labelled re-sowings, and acting on them made the forecast
worse).

**Unexplained drop** — a sustained drop in the middle of the season, outside the
crop's harvest window, with no signature of a management event. It may be hail,
flooding, lodging or a decision the data cannot name, so it is flagged and the
forecast is not restarted. Never labelled with a cause.

**Restart** — after a detected management event the forecast starts again from what
the field now is: from the new level after a cut; after harvest it ends.

**Field outlook** — everything the project says about one field on one as-of date:
the forecast fan to the season end, detected events, crop dates and the departure
alert (off by default where it is served). One function computes it; the API, the weekly precompute and the backtest call
only that (ADR-0015).

**Origin** — the date a forecast is made from. Since v3 every 5-day grid step of the
crop's season is an origin; the three named origins per crop are reporting dates.

**Crop dates** — dates read off a growth curve with one definition for the forecast
and the observed curve: peak (highest LAI), maturity (first date after the peak below
50 % of it; cereals, rapeseed, pulses, sunflower, soybean), harvest (the harvest
event).

**Departure alert** — raised when consecutive clear observations lie below the band
edge of the forecast made before them: the spec's rule is two below the 10 % edge, the
rule set on the fit seasons and shipped is three below the 30 % edge. It holds while
the field stays below that forecast, and says since when. A cut or a harvest does not
raise it; a flagged re-sowing, like an unexplained drop, may. Scored
by precision, recall and lead time against seasons that end in the lowest tenth of their
crop. About one alert in six is right, little more often than for fields picked at random,
so v3 does not serve it by default (`RSCF_DEPARTURE_ALERT=true` switches it on; ADR-0016).
Switched on, it is shown as a hint where to look first.

**Capability** — a change that makes the model usable where it was not, rather than
more accurate where it was (any-day forecast, restart). Ships if not significantly
worse (ADR-0014).

**Forecast window** — one supervised example: a context block the model sees and a
horizon block it must predict, with covariates spanning both.

**Covariate roles** — *past* covariates are known only in the context; *future*
covariates are known across the horizon too. Only calendar terms and genuine weather
forecasts qualify as future covariates. Putting a measured value there tells the model
tomorrow's weather.

**Feldstück** — an Austrian management unit: a contiguous area of one farm with a
single land-use type.

**Schlag** — a contiguous part of a Feldstück carrying exactly one crop for one
growing season. This is our unit of observation for crop identity, because a Feldstück
can hold several crops.

**Kulturart / SNAR code** — the crop growing on a Schlag, as registered with AMA.
Carried in the `snar_code` (numeric) and `snar_bezeichnung` (German label) fields.

**INVEKOS** — Austria's integrated administration and control system for agricultural
subsidies. Because every subsidised parcel is declared annually, it is a near-complete
crop-type ground truth for Austria from 2015 onward.

**Ackerwert** — the Austrian arable-land valuation from the official soil survey
(eBOD). An **ordinal class from 1 to 5**, not a 0–100 score: `ackerwert = 5` means
"hochwertig". A single figure summarising site productivity, and therefore the
obvious covariate for a productivity metric — but it must be treated as a class,
never averaged as if it were a measurement.

**Pixel** — one 10 m Sentinel-2 grid cell inside a parcel: the unit the season model
is fitted on, scored on and forecasts (ADR-0013). Its crop in a season is the crop of
the parcel containing it that season.

**Interior pixel** — a pixel outside the parcel's edge buffer (10 m by default). Only
interior pixels are measured, fitted, scored and forecast; edge pixels hold headland,
tracks and hedge shadow.

**Field mean** — the mean curve of a parcel's interior pixels. The field forecast is a
forecast of this curve, made by the same model as the pixels.

**Forecast map** — the season forecast of every interior pixel of a field, each from its
own curve by the season model, shown as the pixel's departure from the mean of the pixel
forecasts on a chosen date (ADR-0017). That mean is not the field forecast: the mean of
the forecasts and the forecast of the mean can differ. A pixel with too little history
has no forecast. After a detected cut or harvest of the mapped season there is no map.

**Season end** — the date a crop's forecast stops and past which it counts as harvested:
the calendar's horizon end of the season a date lies in. A winter crop's season begins on
1 October, so in November it is the stand just sown; a series that reaches back to the
harvest before is still about that one. Until 1 October a harvested winter field stays
harvested and has no map: volunteers or a catch crop on the stubble cannot be told from a
sowing. The field forecast says the season has ended.

**Point bundle** — the assembled result of a point query across all four domains
(spectral, weather, soil, crop). The unit we cache, serialise, and eventually feed to
the model.

**Regular grid / resampling** — Sentinel-2 observations arrive irregularly and with
cloud gaps; TiRex-2 expects evenly spaced series. Resampling to a fixed cadence with
an accompanying observation mask is a required step, not an optimisation.

## Boundaries

In scope now: the season forecast of every crop with a calendar (the anchored crop
calendar plus a correction learned with TiRex-2), the field outlook around it, and the
forecast map of a field's pixels, in the API and the web app. A change ships by the
backtest (ADR-0006, ADR-0014).

Done: point-based data collection across the four domains, index and biophysical
computation, time-series assembly, the backtest harness, the zero-shot and head-only
fine-tuning studies, and the field explorer.

Out of scope: field-boundary delineation, yield estimation in absolute units, and
anything requiring commercial imagery.

## Key constraints

Data sources are free public APIs with undocumented rate limits. Caching is part of
the architecture. Attribution obligations (AMA CC BY 4.0, BFW CC BY 3.0) follow the
data into any user-facing surface.

There is no *point-level* yield ground truth. INVEKOS gives crop type and area, not
tonnes per hectare, and combine yield maps are private, so yield at a point is not a
supervised problem we can pose. Yield *is* published per crop, year and Bundesland
(Eurostat `apro_cpshr`, NUTS-2), which is a validation target rather than a training
target: a productivity metric is defined at the point and checked by aggregating it
to that level. See docs/research/yield-target.md.

An irreducible share of the variance is human decisions. No model seeing only
reflectance can know when a field will be ploughed or harvested, which bounds what
any forecaster here can achieve.
