# ADR-0013: Pixels, not one point per field, are the unit of the model and of every result

Status: accepted — 2026-12-12 (grilled with the user; spec: `docs/specs/pixel/spec.md`).
Amended 2026-12-19 by [ADR-0017](0017-v2-on-every-pixel-draws-the-map.md): the shipped map
runs v2 on every pixel's own curve instead of field forecast + deviation forecast. Whether
it stays that way has been open with the user since 2026-12-20, when the corrected P8 run no
longer found v2 per pixel better inside the field.

## Context

Every dataset so far holds one 10 m Sentinel-2 pixel per field: the site point, at
least ~20 m inside its parcel. The season model is fitted and scored on those pixels,
so the README's "479 fields" are 479 pixels. The field explorer reads whole fields at
10 m, but the forecast runs on one series only, the field mean or one selected cell.

A field is rarely uniform, and the question a farmer has is where it does worse. One
pixel per field cannot answer that, and it cannot show whether the model's error is
the field's or the pixel's. The zone experiment of October 2026
(`docs/research/forecasting.md`, "Zonen im Schlag, wiederholt") found the farm's own
zone map of earlier seasons beat every per-zone model inside the field. That was
TiRex-2 alone, before the anchored calendar and the correction trees.

## Decision

- **The unit is the 10 m pixel.** Each site is read as its whole parcel, every season,
  2019–2026, at 10 m (`field.FieldExtractor`). Pixels in the edge buffer
  (`DEFAULT_EDGE_BUFFER_M`) are not measured and are neither fitted, scored nor
  forecast.
- **Each pixel has its own history.** Its crop in a season is the crop of the parcel
  containing it that season (INVEKOS); its field-history features come from its own
  earlier seasons. Weather and soil stay those of the field.
- **The forecast splits in two: pixel = field forecast + deviation forecast.** The v2
  model, unchanged, forecasts the field-mean curve and carries the level; it sees one
  curve per field, so many pixels cannot overfit it. A second model forecasts each
  pixel's departure from the field mean from features that place the pixel within its
  field: its departure so far, its standing in earlier seasons (the zone map per
  pixel), its own history, its distance to the edge. One pixel per field cannot teach
  this, because the model never sees two places of one field drift apart; plain pixels
  in the v2 model would be near-duplicates that add little but overfitting.
- **The deviation model samples at most 50 interior pixels per field and season**
  (fixed seed), every field weighs the same, and its trees' smallest leaf is scaled so
  that one field cannot fill it.
- **Testing uses every interior pixel.** Results weight each field equally, and every
  interval is a bootstrap over fields, not over pixels.
- **Splits stay by season** (ADR-0006), and a field's pixels always fall on the same
  side.
- **The ship rule (ADR-0006, ADR-0012) gains a within-field part.** A pixel forecast
  ships only if it gets the pattern inside the field more right than both the uniform
  field and the zone map of earlier seasons, and is not significantly worse in MAE than
  v2 on the pixels v2 was built on.
- **The deviation forecast must beat the zone map of earlier seasons**, the bar that
  beat every model in October, and the uniform field.
- **The web app** shows the field forecast first; the forecast map of every interior
  pixel follows, at 10 m, never coarsened automatically.

## Consequences

- The data must be read again: 488 sites as whole parcels over eight seasons. A
  whole-parcel read costs about twice a point read; the collection runs in the
  evenings and at weekends.
- The v2 model is scored on the new pixel test set as well, so the gain is measured on
  the same pixels; v2's single-pixel numbers stay in the README as a reference row.
- Supersedes ADR-0006 where it implies one point per field; its baselines, season
  split, metric families and stratification stand.
