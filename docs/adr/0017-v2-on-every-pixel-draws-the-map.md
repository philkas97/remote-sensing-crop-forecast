# ADR-0017: The shipped v2 model, run on every pixel, draws the forecast map

Status: accepted — 2026-12-19 (decided by the user after P8), confirmed 2026-12-21 after
the comparison behind it did not hold on corrected curves (see "The comparison turned").
Replaces, for the map, the split of [ADR-0013](0013-pixels-are-the-unit.md) into
field forecast and deviation forecast. The rest of ADR-0013 stands.

## Context

ADR-0013 split a pixel's forecast into the v2 forecast of the field mean and a second
model for the pixel's departure from it. P8 scored that split on 117 wheat sites, test
seasons 2024–2026, against a rule written before the full runs. P8's curves turned out to be
faulty, and the run was repeated on corrected ones (ticket P8c,
`docs/research/pixel-forecast.md`). The split passes the rule both times:

| the split, gain [95 %] | corrected, 2026-12-20 | P8, 2026-12-19 |
|---|---|---|
| pattern MAE against the uniform field | +21.3 % [19.6, 23.0] | +18.6 % [16.8, 20.3] |
| pattern MAE against the zone map of earlier seasons | +14.6 % [13.0, 16.2] | +12.9 % [11.1, 14.7] |
| level MAE against v2 on the same pixels | −0.7 % [−1.8, 0.4] | −0.8 % [−2.1, 0.5] |

The same runs held a reference the rule did not ask about, v2 on each pixel's own curve, on
the same pixels:

| | split, corrected | v2 per pixel, corrected | split, P8 | v2 per pixel, P8 |
|---|---|---|---|---|
| MAE (LAI) | 0.652 | 0.646 | 0.645 | 0.642 |
| pattern MAE (LAI) | 0.253 | 0.259 | 0.266 | 0.260 |
| rank correlation inside the field | 0.38 | 0.39 | 0.35 | 0.40 |

**What the user decided on (P8).** The split was significantly worse than v2 per pixel at
the pattern (−2.3 % [−4.5, −0.3]), and for winter wheat at the level too (−3.4 %
[−5.8, −0.9]).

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

- **Field x (1 + deviation)**, the split above: passes the rule and is fast, but by P8's
  figures was less accurate than v2 per pixel where they differed (no longer so, see
  below), and needs a second model fitted, shipped and kept in step with the first.
- **The zone map carried forward**, what the map showed until now: the farm's own map
  scaled to the field forecast, and no forecast of this season's pattern.

## The comparison turned, 2026-12-20

P8c fixed beforehand that the user decides again if v2 per pixel is no longer better inside
the field. It no longer is. Gain of the split over v2 per pixel [95 %], positive means the
split is better:

| | pattern, corrected | pattern, P8 | level, corrected | level, P8 |
|---|---|---|---|---|
| all 918 cases | +2.1 % [−0.0, 4.2] | −2.3 % [−4.5, −0.3] | −0.7 % [−1.8, 0.4] | −0.8 % [−2.1, 0.5] |
| winter wheat | −0.9 % [−4.0, 1.8] | −7.6 % [−11.1, −4.5] | −0.6 % [−2.5, 1.2] | −3.4 % [−5.8, −0.9] |
| … from 15 June | −8.8 % [−14.3, −4.0] | −13.3 % [−18.9, −8.3] | −7.4 % [−11.7, −3.4] | −13.6 % [−18.7, −8.8] |
| grain maize | +6.5 % [3.1, 10.0] | +3.5 % [−0.2, 6.8] | +0.2 % [−2.3, 2.5] | +1.4 % [−0.5, 3.3] |
| winter barley | +10.5 % [5.0, 16.1] | +3.4 % [−1.8, 8.4] | −3.1 % [−6.6, 0.2] | −3.1 % [−6.6, 0.3] |

- Over all cases neither is significantly better, at the pattern or at the level.
- The split is now significantly better at the pattern on grain maize and winter barley. v2
  per pixel is still significantly better on winter wheat from 15 June, at both.
- Several corrections ran together (empty steps, August readings, despiking, the end of the
  context, refitted reference and field forecast). Which of them moved which figure is not
  known.

**Decided again by the user, 2026-12-21: v2 per pixel keeps drawing the map in v3.** Neither
method is significantly better over all cases, v2 per pixel is significantly better on the
most common crop late in its season, and it is built, wired into the app and tested. The
split would need its deviation model fitted on all seasons, packaged and checked again; it
needs TiRex-2 once per field instead of once per pixel. It stays the candidate for a later
release, above all for grain maize and winter barley, where it is better at the pattern.

## Consequences

- **The choice was made after seeing the test seasons 2024–2026**, on a comparison that
  was not a condition of P8's rule. It is not a held-out result. The season 2027 is its
  test: the same comparison, v2 per pixel against the split.
- **A new choice would not be held out either**: 2024–2026 have now been scored twice for
  it.
- **What was wrong in P8.** Its pixel and field-mean curves were interpolated over the whole
  record before they were cut at the forecast date, so the steps after the last clear scene
  leaned towards the next one, and TiRex-2 read them: 393 of the 918 test cases. The split's
  deviation model did not read them. The other corrections are listed in
  `docs/research/pixel-forecast.md`.
- **The live map leaves the steps after the last clear scene empty**, as in the point series
  the shipped model was fitted on. Until P8c it held the last clear value there; it never
  read anything from after the forecast date.
- The map costs TiRex-2 twice per pixel instead of twice per field. Timings are in
  `docs/specs/pixel/tickets.md` (P8b); a finished map is kept on disk.
- The map reads whatever season model the package ships. Since the v3 integration that is
  v2's method refitted on 203 more fields ([ADR-0016](0016-v3-practical-ships-a-field-outlook-around-v2s-model.md));
  the figures above were measured with v2's method without those fields. A refit changes
  the model's fingerprint, which is part of a stored map's key, so an older model's maps
  are never served on.
- Measured on wheat sites and the crops in their rotation only.

## Amendment, 2026-12-20: which season, which scenes, and when there is no map

- **A date belongs to the season of the crop in the ground.** Until then every date from
  1 August on counted as the next season's, so maize, soybean, beet, potato and grassland
  were mapped for a season that had not begun, and their August readings were taken from
  next year's parcel. Now the map takes its season as the field forecast does
  (`crops.season_start`): a winter crop's next season begins on 1 October, any other on
  1 January.
- **A harvested winter field stays harvested until then** (decided 2026-12-28). In August
  and September the harvest is read off the curve and named; where clouds hid it, the
  season's end counts. Either way the map says that a new crop is not recognisable yet:
  volunteers or a catch crop on stubble rise like a sowing, and winter rapeseed sown in
  August cannot be told from them. The calendars' emergence marks cannot decide it either:
  for winter crops they date the spring restart (8 to 20 March). The price: from 1 October
  the next season is drawn whether or not anything has come up.
- **A scene of the forecast date is in the context**, as in the field forecast, and every
  pixel's curve is filtered like the point series the model was fitted on (ADR-0005).
- **No map after a cut or a harvest** read on the mean of the interior pixels. After a cut
  the field forecast restarts; pixel forecasts that did have not been scored, so the map is
  refused with the reason rather than drawn from the uncut sward.
