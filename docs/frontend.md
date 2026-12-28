# Field explorer — running it

A map of Austrian fields, an evaluation grid over any one of them, down to 10 m, and a
forecast of the field and of every pixel inside it. Two processes: the FastAPI backend and the Vite dev server.

```bash
# terminal 1 — backend
uv sync --all-extras
uv run uvicorn remote_sensing_crop_forecast.api.app:app --reload --port 8000

# terminal 2 — frontend
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Open http://localhost:5173. Zoom into farmland — the Marchfeld is where it opens —
and click a parcel.

## What you are looking at

**The basemap is a 30 cm orthophoto** from basemap.at, deliberately. A grid of
coloured squares only means something if you can see the field under it.

**Parcel outlines are INVEKOS**, the Austrian subsidy registry, for the selected
season. Clicking one evaluates it: one windowed Sentinel-2 read per band per scene
across the whole growing season, on a grid clipped to the field boundary (10 m cells
unless you choose coarser ones).

**The colour mode matters more than the metric.** Two options:

- *Deviation from field mean* (the default) — a diverging blue↔red scale over each
  cell's departure from the field average on that date; red is below it. This is the mode worth using.
  The seasonal signal cancels out, so what remains is soil, drainage and management.
- *Absolute value* — a single-hue sequential scale over the value itself. On any one
  date the whole field is close to uniform, because the season dominates everything.
  Useful for reading magnitude, not pattern.

**The date range** is set explicitly, not just by year — and it decides how much
history the forecast sees. The context is exactly the observations inside the range,
binned to five-day steps; the chart header states both counts. A narrow range means a
short context.

**The edge buffer** excludes a strip along the parcel boundary from measurement. The
INVEKOS boundary is the legal parcel edge, not the edge of the crop: the first pixels
inside it routinely contain the headland, a farm track, or the shadow of a hedge.
Measured on a Marchfeld field, that 10 m strip read LAI 1.31 against the interior's
0.94 — 39% high, with three times the scatter. Rim cells are still drawn so the field
looks whole, but their values are carried in from the nearest interior cell by
nearest-neighbour assignment and marked with a dashed outline. They are inferred, not
observed.

**Resolution** goes down to 10 m, which is Sentinel-2's own pixel size — one cell is
one pixel and nothing is averaged. That is where within-field structure actually shows
up; a 10x10 grid averages most of it away. Coarser cells trade detail for a calmer
picture and a smaller payload.

**The "Weather & site" tab** shows what explains the curve: air temperature as a
min-max band, daily precipitation, cumulative growing degree days, topsoil moisture,
the soil profile and the crop rotation. Four small charts sharing one time axis rather
than one chart with several y scales — a dual axis would invent correlations that are
artefacts of how the scales were aligned.

Note on the soil classes: eBOD publishes ordinal class codes, not measurements.
`ackerwert = 5` means "hochwertig", the top of a five-class scale, not five points out
of a hundred. The UI shows the published label and never the bare code.

**The metrics are ordered by how much they are worth forecasting.** LAI and CIre lead
because they keep responding once the canopy has closed; NDVI is offered because
every published benchmark uses it, not because it is good. See
[research/index-selection.md](research/index-selection.md).

**The timeline** shows every cloud-free observation. Tick opacity encodes how much of
the field that date actually saw, so a barely-observed date looks weaker than a clear
one. The view opens on the peak of the season among well-observed dates, which is
where spatial differences are largest.

**The chart** draws every cell faintly behind the field mean, so the spread is
visible at a glance. Selecting a cell on the map draws its curve in the second series
colour. The forecast continues the line dashed, with a 10–90% band.

**The forecast** runs in the crop's calendar when the parcel's crop has one — thirteen
crops cover almost all of Austria's arable land (`forecast/crops.py`). It is the
crop's usual curve, anchored at the field's last clear scene, then shifted step by
step by a correction learned on earlier seasons from TiRex-2's forecasts of this
field (`forecast/correction.py`). The dotted grey line is the
usual curve itself, so you can see whether the field runs ahead of or behind its
crop. Without TiRex-2 installed the forecast is the anchored calendar alone, which is
still the strongest single model measured. Crops without a calendar fall back to
zero-shot TiRex-2 on the raw curve, and the note under the chart says which you got.

**Earlier seasons and the weather** come with it. As soon as a field is open, the app
asks `/api/history` in the background for four years of Sentinel-2 at the field
centre and its crop rotation — minutes on a cold cache, which is why it does not wait
for it. The line above the chart says "loading earlier seasons…" and then how many
earlier seasons there are to compare; a forecast asked for after that includes them
(`history_years`). The season's weather and the soil at the field are fetched with
every season forecast. The note under the chart says how many earlier seasons the
correction compared.

**The forecast horizon** defaults to *To end of season* — the calendar's season end,
e.g. 31 July for winter wheat, 30 September for grain maize. Fixed horizons of 15 to
90 days remain available.

**A season that is over** — the default range ends on 28 October, after every
harvest — is forecast as a hindcast: from one of the crop's forecast dates (the
middle one, 15 May for winter wheat, 1 July for maize, or the nearest one with 60
days of observations before it) with only the observations up to it. The
observations after that date — of the field mean, or of the selected cell — are
drawn as crosses on the forecast's dates,
so the chart shows what the forecast would have said and what happened. The note
under the chart names the date; the API returns it as `hindcast_from`.

**The field outlook** comes with every LAI forecast to the season end and is listed
under the chart, with the day it stands on. Management events the rules read in the curve so far stand as marked
rules on it; after a cut the forecast has restarted from the new level, after a harvest
there is none and the note says the season has ended; a re-sowing or an unexplained drop
is only flagged, with the advice to check the field. Expected dates for peak, maturity
and harvest are drawn as bars over their range. With the departure alert
switched on (`RSCF_DEPARTURE_ALERT=true`, off in v3), a grey tint marks the chart from the
day the field fell below its forecast. It is a hint where to look first, not a warning, and
the server's note says how often such a hint is right. How good each of these is:
[README, the field outlook](../README.md#the-field-outlook).

**The forecast map** follows a forecast of the field mean of LAI, in the background: the
season model on every interior 10 m pixel's own curve since 2018
([ADR-0017](adr/0017-v2-on-every-pixel-draws-the-map.md)). Colour is the pixel's forecast
minus the mean of the pixel forecasts on the slider's date; red falls behind the rest of
the field. The panel also shows the field forecast, whose level can differ from that mean.
Clicking a pixel draws its own fan in the chart. Grey is the edge strip, which is not
forecast. Dark pixels have too little history of their own, as where the parcel grew this
season: they get no forecast, and nothing stands in for it. After a detected cut or harvest
there is no map, and the panel says why: a harvest ends the season, and a forecast of every
pixel after a cut has not been tested. How good the map is, and on which fields that was
measured: [README, the forecast map](../README.md#the-forecast-map). Why the season model on
each pixel draws it, and not field forecast × learned deviation: ADR-0017.

**On a narrow screen** (up to 800 px) the map, the panel and the chart stand in one column
and the page scrolls; wider, the chart row takes at most 60 % of the height.

**The table view** is the accessible twin of the grid — a continuous colour encoding
must never be the only way to read a value.

## Downloads

Everything on screen can be saved, built in the browser from what is already loaded:

| Button | File |
|---|---|
| Field mean (CSV) | one row per acquisition date, every metric |
| All cells, all dates (CSV) | long format: date, row, col, lat, lon, coverage, every metric |
| Cells on *date* (GeoJSON) | the clipped cell polygons with every metric on the selected date, for QGIS |
| Download forecast (CSV) | p10 / p50 / p90, the crop's usual curve, and persistence |
| Download weather (CSV) | *Weather & site* tab: daily GeoSphere and Open-Meteo variables |

Each file carries the licence notices as `#` comment lines (read them with
`pandas.read_csv(path, comment="#")`). Keep them when you pass the data on.

## What it will not tell you

Measured on held-out seasons, the season forecast has a mean absolute LAI error of
0.5-1.0 for most crops (see the README's results). Its 80 % band covers about 85 % of
what happened — a little wider than it should be. Sugar beet and grassland have
the largest errors.

The *Weather covariates* switch is for the raw-curve path only, where weather enters
TiRex-2 as **past** covariates, and is off by default (the season forecast always reads the
season's weather, through its correction): measured on 123 winter-wheat site-years it is worth between -1 and +0.3 % —
inside the noise.

Multi-cut grassland, forage and permanent crops get a warning: their traces are
saw-teeth of repeated cuts, not one seasonal curve, and a growth-curve forecast does
not fit them.

Management events — cutting, ploughing, harvest — are not predictable from reflectance
history. A forecast crossing one will be wrong. The field outlook reports a cut or a
harvest only once it has been seen, 11 days later in the median, and it misses
re-sown and bare fields.

## Timing

A field over a full season takes about ninety seconds the first time and under a
second afterwards. Everything is cached on disk under `data/cache/`.

The forecast map reads eight seasons, about twenty minutes for a field never read before.
After that a new forecast date took just under two minutes on a 22 ha field (1946 pixels,
CPU), nearly all of it the pixel forecasts. The finished map is kept per field, crop, date and model, so
the same date again comes in about a second.

## Configuration

`VITE_API_BASE` points the frontend at the backend; it defaults to
`http://localhost:8000`. Backend settings take `RSCF_`-prefixed environment
variables — see [config.py](../src/remote_sensing_crop_forecast/config.py).
