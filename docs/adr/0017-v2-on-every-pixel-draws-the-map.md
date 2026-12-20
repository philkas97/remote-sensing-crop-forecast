# ADR-0017: The shipped v2 model, run on every pixel, draws the forecast map

Status: accepted — 2026-12-19 (decided by the user after P8). Replaces, for the map, the
split of [ADR-0013](0013-pixels-are-the-unit.md) into field forecast and deviation
forecast. The rest of ADR-0013 stands.

## Context

ADR-0013 split a pixel's forecast into the v2 forecast of the field mean and a second
model for the pixel's departure from it. P8 scored that split against a rule written
before the full runs, and it passed (`docs/research/pixel-forecast.md`): pattern MAE
inside the field +18.6 % [16.8, 20.3] against the uniform field and +12.9 % [11.1, 14.7]
against the zone map of earlier seasons, level −0.8 % [−2.1, 0.5] against v2 on the same
pixels.

The same run held the reference the rule did not ask about: the v2 model on each pixel's
own curve. On the same pixels of 117 wheat sites, test seasons 2024–2026:

| | field x (1 + deviation) | v2 per pixel |
|---|---|---|
| MAE (LAI) | 0.645 | 0.642 |
| pattern MAE (LAI) | 0.266 | 0.260 |
| rank correlation inside the field | 0.35 | 0.40 |

The split is significantly worse than v2 per pixel at the pattern (−2.3 % [−4.5, −0.3]),
and for winter wheat at the level too (−3.4 % [−5.8, −0.9]). On the other crops the two
do not differ significantly.

## Decision

- The forecast map runs the season model as it ships on every interior pixel's own curve,
  as `v2_pixel` in `scripts/pixel_backtest.py` does: same features, same cleaning, same
  calendar. A test holds the map and that function to the same numbers.
- Each pixel has its own 10–90 % fan, used by the map and by the click.
- A pixel with too few clear readings of its own gets no forecast, and the map says so.
  Nothing stands in for it, neither the zone map nor the field forecast.
- The field forecast above the map stays the forecast of the field-mean curve. The map
  colours each pixel against the mean of the pixel forecasts, not against the field
  forecast, because the two levels can differ.
- The packaged model gets no deviation part. The deviation model, its backtest and
  `scripts/fit_deviation.py` stay as the experiment's code.

## What was set against it

- **Field x (1 + deviation)**, the split above: passes the rule and is fast, but is less
  accurate than v2 per pixel where they differ, and needs a second model fitted, shipped
  and kept in step with the first.
- **The zone map carried forward**, what the map showed until now: the farm's own map
  scaled to the field forecast, and no forecast of this season's pattern.

## Consequences

- **The choice was made after seeing the test seasons 2024–2026**, on a comparison that
  was not a condition of P8's rule. It is not a held-out result. The season 2027 is its
  test: the same comparison, v2 per pixel against the split.
- **P8's figures above are provisional.** Its pixel and field-mean curves were interpolated
  over the whole record before they were cut at the forecast date, so the steps after the
  last clear scene leaned towards the next one, and TiRex-2 read them. 393 of the 918 test
  cases had such steps. The split's deviation model did not read them, so the comparison
  may favour v2 per pixel; by how much is not known until P8 is rerun on the corrected
  curves (ticket P8c). On one field (`9317c59e60bf`, 50 pixels, 15 May 2026) removing those
  readings moved the pixel forecasts by 0.078 LAI on average, the MAE from 0.534 to 0.520
  and the pattern MAE from 0.302 to 0.306.
- **The live map leaves the steps after the last clear scene empty**, as in the point series
  the shipped model was fitted on. Until P8c it held the last clear value there; it never
  read anything from after the forecast date.
- The map costs TiRex-2 twice per pixel instead of once per field. Timings are in
  `docs/specs/pixel/tickets.md` (P8b); a finished map is kept on disk.
- The map reads whatever season model the package ships. Since the v3 integration that is
  v2's method refitted on 203 more fields ([ADR-0016](0016-v3-practical-ships-a-field-outlook-around-v2s-model.md));
  the figures above were measured with the v2 fit. A refit changes the model's fingerprint,
  which is part of a stored map's key, so an older model's maps are never served on.
- Measured on wheat sites and the crops in their rotation only.

## Amendment, 2026-12-20: which season, which scenes, and when there is no map

- **A date belongs to the season of the crop in the ground.** Until then every date from
  1 August on counted as the next season's, so maize, soybean, beet, potato and grassland
  were mapped for a season that had not begun, and their August readings were taken from
  next year's parcel. Now this year's season lasts to the end of its crop's calendar; a
  winter crop sown in autumn belongs to the next.
- **A scene of the forecast date is in the context**, as in the field forecast, and every
  pixel's curve is filtered like the point series the model was fitted on (ADR-0005).
- **No map after a cut or a harvest** read on the mean of the interior pixels. After a cut
  the field forecast restarts; pixel forecasts that did have not been scored, so the map is
  refused with the reason rather than drawn from the uncut sward.
