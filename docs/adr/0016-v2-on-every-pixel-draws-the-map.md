# ADR-0016: The shipped v2 model, run on every pixel, draws the forecast map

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
- **P8's pixel curves carry readings from after the forecast date.** They are
  interpolated over the whole record before they are cut at the forecast date
  (`pixel_series._on_point_grid`), so the steps after the last clear scene lean towards
  the next one, and TiRex-2 reads them. The backtest's 5-day grid can also have a bin that
  straddles the forecast date. The field-mean curves are built the same way. The split's
  deviation model reads only bins closed by the forecast date, so the comparison above
  may favour v2 per pixel. By how much over all fields was not measured. On one field
  (`9317c59e60bf`, 50 pixels, 15 May 2026) removing those readings moved the pixel
  forecasts by 0.078 LAI on average, the MAE from 0.534 to 0.520 and the pattern MAE from
  0.302 to 0.306.
- **The live map reads nothing after the forecast date, but holds the last clear value up
  to it.** Same function, shorter record. The shipped model was fitted on point series
  whose gap after the last clear scene stays empty. Leaving it empty on the same 50 pixels
  moves the forecasts by 0.092 LAI on average. Both points have one fix, not interpolating
  in `_on_point_grid` (the window builder fills gaps inside the context itself). It changes
  what P8 scored, so it belongs with a rerun of P8 and is not made here.
- The map costs TiRex-2 twice per pixel instead of once per field. Timings are in
  `docs/specs/pixel/tickets.md` (P8b); a finished map is kept on disk.
- Measured on wheat sites and the crops in their rotation only.
