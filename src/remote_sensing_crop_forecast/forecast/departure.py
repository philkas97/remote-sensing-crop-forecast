"""The departure alert: a field running below what was forecast for it.

**Rule (v3 practical spec, Q7).** The alert is active on an as-of date when the last
`AlertRule.count` clear observations of the current crop season all lie below the
band edge (`AlertRule.edge`, a quantile level) of the forecast made before them: the
forecast as of the grid step before the first of them, so it knew nothing of any.
Clear means observed and not a haze spike (ADR-0005, as `events` reads scenes).

* **It holds** as long as the field stays below: the alert is active when, for some
  clear observation at least `count` back, every clear observation from there to the
  last lies below the edge of the forecast made before it. A forecast made after the
  first low scene is anchored at it and would let a field that stays low off after
  two steps; the forecast from before the run does not.
* **Since when**: `since`, the earliest such observation: from then on the field has
  run below what was expected before.
* **How far below**: `below_edge`, the edge of that forecast minus the last
  observation, in LAI (m²/m²).

The alert is raised first, in a season, exactly when the rule above says: the last
`count` clear observations below the forecast before them. What "holds" adds only
changes how long it stays on, not when it comes on.

**Management is not a bad season.** A cut (`events.read_events`, reaction "restart")
puts the field below any forecast made before it, so a reference forecast must have
been made on or after the date the latest such event was detected; the observations
before that date are not read. After a harvest (reaction "end") the alert is off: the
crop is off the field. An unexplained drop does not hold the alert back: a drop nobody
can name is what it is for. Nor does a re-sowing or a bare field, which since v3 T17
is only flagged like one (the rules found none of the labelled re-sowings).

The rule does not forecast. It asks `edge_as_of(k)` for the band edge of the forecast
made as of grid step `k` (`None` where there is none), so the field outlook can hand
it live forecasts and the backtest stored fans (`evaluate.first_alerts`): one rule,
two sources.

**How the edge and the count were set**: on the fit seasons 2019-2023 only, by
`scripts/experiments/v3_departure_alert.py` (`docs/research/v3-experiments.md`, T9).
The spec starts from the 10 % edge and two scenes. The v2 fit's fans on every grid
origin of 2192 fit field-seasons were replayed with the edge at 10, 20 or 30 % and
one, two or three scenes, and the pair with the best F1 against the seasons that ended
in the lowest tenth of their crop was chosen, as fixed before the computation: the
30 % edge and three scenes (F1 0.21, precision 0.14, recall 0.42; the spec's pair
0.11). The 30 % edge flags more departures, and the third scene keeps one cloudy
pair or a passing dip from raising it.

Pure: nothing here fetches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from remote_sensing_crop_forecast.forecast.events import EventReading
from remote_sensing_crop_forecast.forecast.quality import DEFAULT_MIN_DEVIATION, spike_mask

#: The band edge of a forecast made as of one grid step: its value per forecast date.
EdgeForecast = Mapping[date, float]


@dataclass(frozen=True)
class AlertRule:
    """`edge`: the quantile level of the band edge; `count`: clear observations in a row.

    The defaults were chosen on the fit seasons (module docstring)."""

    edge: float = 0.3
    count: int = 3


@dataclass(frozen=True)
class DepartureAlert:
    """The departure alert on an as-of date.

    `since` is the first clear observation of the run below the band, `below_edge` how
    far the last one lies below the band edge (LAI); both `None` when inactive.
    """

    active: bool
    since: date | None = None
    below_edge: float | None = None


INACTIVE = DepartureAlert(active=False)


@dataclass(frozen=True)
class AlertSkill:
    """How well an alert rule found bad seasons, scored once on the test seasons.

    `precision`: the share of alerted field-seasons that ended in the lowest tenth of
    their crop; `recall`: the share of those that were alerted; `lead_days`: the median
    days from the first alert to the season end; `lift`: the precision over the share of
    all field-seasons that ended so, which is what picking fields at random would get.
    """

    precision: float
    recall: float
    lead_days: int
    lift: float
    seasons: str


#: The skill of the shipped rule (`AlertRule()`): `docs/research/v3-experiments.md`,
#: T16, the rule chosen in T9 scored on the test seasons with the shipped fit. The one
#: place these numbers live in code; the API sends them with every alert and the explorer
#: reads them from there. It ships as a hint with these numbers next to it (user,
#: 2026-12-19).
SHIPPED_SKILL = AlertSkill(
    precision=0.174, recall=0.476, lead_days=81, lift=1.19, seasons="2024-2026"
)


def read_departure(
    dates: Sequence[date],
    values: np.ndarray,
    edge_as_of: Callable[[int], EdgeForecast | None],
    reading: EventReading,
    *,
    season_start: date,
    rule: AlertRule | None = None,
) -> DepartureAlert:
    """The alert on `dates[-1]` for a field's series on its grid (NaN where cloudy),
    given what `read_events` made of the same series."""
    rule = rule or AlertRule()
    if reading.ended:
        return INACTIVE
    # A forecast made on or after the last restart's detection sees only scenes after
    # it, so those are the only scenes it can be held to.
    restarts = [event.detected for event in reading.events if event.restarted]
    made_after = max(restarts, default=None)
    values = np.asarray(values, dtype=float)
    spikes = spike_mask(values, min_absolute_deviation=DEFAULT_MIN_DEVIATION["lai"])
    clear = [
        i
        for i, day in enumerate(dates)
        if day >= season_start
        and (made_after is None or day > made_after)
        and np.isfinite(values[i])
        and not spikes[i]
    ]
    if len(clear) < rule.count:
        return INACTIVE

    def below(first: int) -> EdgeForecast | None:
        """The edge of the forecast before `clear[first]` if every clear observation
        from there on lies below it, else `None`."""
        origin = clear[first] - 1
        edge = None if origin < 0 else edge_as_of(origin)
        if edge is None:
            return None
        for i in clear[first:]:
            limit = edge.get(dates[i])
            if limit is None or not np.isfinite(limit) or values[i] >= limit:
                return None
        return edge

    # Every run start that leaves at least `count` scenes, latest first; the earliest
    # one that holds is the alert's start. One forecast per start: the season's clear
    # scenes after the last restart, a few dozen at most.
    since: int | None = None
    raised: EdgeForecast | None = None
    for first in range(len(clear) - rule.count, -1, -1):
        edge = below(first)
        if edge is not None:
            since, raised = first, edge
    if since is None or raised is None:
        return INACTIVE
    last = clear[-1]
    return DepartureAlert(
        active=True,
        since=dates[clear[since]],
        below_edge=float(raised[dates[last]] - values[last]),
    )


__all__ = [
    "INACTIVE",
    "SHIPPED_SKILL",
    "AlertRule",
    "AlertSkill",
    "DepartureAlert",
    "EdgeForecast",
    "read_departure",
]
