"""Management events and unexplained drops, read off a field's series by rule.

The field outlook (`field_outlook.py`) calls `read_events` on the LAI series up to the
as-of date and acts on what it returns. Only the current crop season is read (from
1 October before the harvest year for an autumn-sown crop, else from 1 January), on
clear scenes only, after haze spikes are removed with the ADR-0005 filter: a spike's
neighbours agree with each other, so it is never an event. Types and reactions (v3
practical spec, Q4):

* **cut** (multi-cut crops: grassland, clover grass): a *sustained drop*, a step
  down from one clear scene to the next of at least `min_drop` and `min_drop_share`
  of the level before it, which the following clear scene does not recover by half.
  The forecast restarts from the new level: the season's scenes before the cut are
  hidden from it, so the anchor, the recent-scene features of the correction and
  TiRex-2 see the cut sward, not the uncut one.
* **harvest** (arable crops): a canopy collapse as `crop_cycle` defines it (two clear
  scenes below 35 % of the field's amplitude above bare ground) inside the crop's
  harvest window, which opens `harvest_lead_days` before the calendar median's own
  collapse. The forecast ends: the crop is off the field.
* **resowing** (arable crops), for re-sowing or a field that stays bare: a sustained
  drop to bare ground before the harvest window followed by a second emergence
  before it; or, for a spring crop, no emergence `late_emergence_days` after the
  calendar median's emergence. The calendar is shifted to the observed emergence (to
  the as-of date while the field is still bare), and the scenes of a failed stand
  are hidden as after a cut.
* **unexplained_drop** (arable crops): a sustained drop between the calendar's
  emergence and the harvest window that is not followed by a second emergence. Hail,
  flooding, lodging or a decision the data cannot name: flagged, the forecast is not
  touched, and no cause is given.

Emergence and collapse use `crop_cycle`'s rules on both sides: on the calendar
median (`calendar_marks`) and on the field.

**How the thresholds were set, on the fit seasons 2019-2023 only.** `min_drop` is the
LAI retrieval noise ADR-0005 already uses (1.0); `min_drop_share` (0.4) and
`max_recovery` (0.5) are fixed choices, not tuned. The two date thresholds come from
`scripts/experiments/v3_event_thresholds.py`: for each crop it fits the calendar on
the fit-season fields of `data/sites`, `data/wheat` and `data/extra_*` and measures
every fit-season field's emergence and canopy collapse against the calendar's.
`HARVEST_LEAD_DAYS` is the 5 % tail of how early fields collapse (so 95 % of the fit
seasons' collapses fall inside the window), `LATE_EMERGENCE_DAYS` the 95 % tail of
how late spring crops emerge, both per crop with at least 50 measured fields, rounded
up to the 5-day grid and never below the value pooled over crops (35 days each).
Silage maize opens its window early (135 days) because its fit-season collapses
scatter from May: cut for silage whenever the farm decides. With these values the
rules, run on every fit-season field-season, find 1.8 cuts per grassland season, a
harvest in 64-100 % of arable field-seasons (sugar beet lowest, often lifted after
31 October), a re-sowing in 0-2 % and an unexplained drop in 0-9 % (sunflower and
pumpkin highest). No test season and no hand label was read; the rules are scored
against the T5 labels in T7.

Pure: nothing here fetches, and nothing reads labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.crop_cycle import (
    EMERGENCE_FRACTION,
    CollapseConfig,
    detect_cycle,
    detect_emergence,
)
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
from remote_sensing_crop_forecast.forecast.quality import DEFAULT_MIN_DEVIATION, spike_mask

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile

#: The target the rules read and their thresholds are in.
EVENT_TARGET = "lai"

#: The key of the value pooled over crops in the per-crop thresholds.
DEFAULT = "default"

#: Set on the fit seasons by `scripts/experiments/v3_event_thresholds.py` (module
#: docstring).
HARVEST_LEAD_DAYS: Mapping[str, int] = {
    DEFAULT: 35,
    "grain_maize": 35,
    "pulses": 35,
    "silage_maize": 135,
    "soybean": 35,
    "spring_cereal": 35,
    "sugar_beet": 55,
    "sunflower_pumpkin": 40,
    "winter_barley": 35,
    "winter_rapeseed": 35,
    "winter_rye_triticale": 35,
    "winter_wheat": 35,
}
LATE_EMERGENCE_DAYS: Mapping[str, int] = {
    DEFAULT: 35,
    "grain_maize": 35,
    "pulses": 60,
    "silage_maize": 35,
    "soybean": 35,
    "spring_cereal": 50,
    "sugar_beet": 35,
    "sunflower_pumpkin": 50,
}

EventType = Literal["cut", "harvest", "resowing", "unexplained_drop"]
Reaction = Literal["restart", "end", "flag"]


@dataclass(frozen=True)
class Event:
    """A detected management event or unexplained drop.

    `occurred` is the first clear scene that shows it; `detected` the scene that
    confirmed it, the earliest date the outlook could know. `reaction` is what the
    forecast did: restarted, ended (harvest) or nothing but the flag.
    """

    type: EventType
    occurred: date
    detected: date
    reaction: Reaction

    @property
    def restarted(self) -> bool:
        return self.reaction == "restart"


@dataclass(frozen=True)
class EventRules:
    """The rule thresholds, in LAI. How each was set is in the module docstring."""

    #: A step down at least this large, from one clear scene to the next.
    min_drop: float = DEFAULT_MIN_DEVIATION["lai"]
    #: ... and at least this share of the level before it.
    min_drop_share: float = 0.4
    #: The next clear scene recovers less than this share of the drop.
    max_recovery: float = 0.5
    #: Per crop key (`DEFAULT` for the rest): the harvest window opens this many days
    #: before the calendar's canopy collapse.
    harvest_lead_days: Mapping[str, int] = field(default_factory=lambda: HARVEST_LEAD_DAYS)
    #: Per crop key: a spring crop not up this many days after the calendar's
    #: emergence is late.
    late_emergence_days: Mapping[str, int] = field(default_factory=lambda: LATE_EMERGENCE_DAYS)

    def harvest_lead(self, crop: str) -> timedelta:
        return timedelta(self.harvest_lead_days.get(crop, self.harvest_lead_days[DEFAULT]))

    def late_emergence(self, crop: str) -> timedelta:
        return timedelta(self.late_emergence_days.get(crop, self.late_emergence_days[DEFAULT]))


@dataclass(frozen=True)
class EventReading:
    """What the rules found and what the forecast should do about it.

    `hide_before`: the season's scenes before this date are no longer the field.
    `ended`: the crop is off the field, so there is nothing left to forecast.
    `calendar_shift_days`: the crop emerged this much later than its calendar, so the
    calendar is read this many days back.
    """

    events: tuple[Event, ...] = ()
    hide_before: date | None = None
    ended: bool = False
    calendar_shift_days: int = 0

    def visible(self, dates: Sequence[date], values: np.ndarray, autumn_sown: bool) -> np.ndarray:
        """`values` with the season's scenes before `hide_before` hidden (NaN): what
        the field now is, after a cut or a failed stand."""
        values = np.asarray(values, dtype=float)
        if self.hide_before is None or not dates:
            return values
        start = season_start(dates[-1], autumn_sown)
        hidden = np.array([start <= day < self.hide_before for day in dates])
        return np.where(hidden, np.nan, values)


@dataclass(frozen=True)
class CalendarMarks:
    """Where the crop's calendar median emerges and collapses in one season, read with
    the same rules `crop_cycle` reads a field with, and its bare and peak levels."""

    season_start: date
    baseline: float
    peak: float
    emergence: date | None
    collapse: date | None

    @property
    def emergence_level(self) -> float:
        return self.baseline + EMERGENCE_FRACTION * (self.peak - self.baseline)


def calendar_marks(profile: CropProfile, day: date) -> CalendarMarks:
    """The calendar marks of the crop season `day` lies in."""
    calendar = profile.calendar
    start = season_start(day, calendar.autumn_sown)
    harvest_year = start.year + 1 if calendar.autumn_sown else start.year
    index = pd.date_range(start, date(harvest_year, *calendar.season_end), freq="D")
    median = profile.climatology.quantiles_on(EVENT_TARGET, index)[:, MEDIAN_INDEX]
    curve = pd.Series(median, index=index)
    if not np.isfinite(median).any():
        return CalendarMarks(start, np.nan, np.nan, None, None)
    config = CollapseConfig()
    emergence = detect_emergence(curve, config, autumn_sown=calendar.autumn_sown)
    # `detect_cycle` clips an autumn-sown curve at its winter trough first: winter
    # rape's autumn rosette would otherwise "collapse" in December.
    collapse = detect_cycle(curve, config, autumn_sown=calendar.autumn_sown).collapse
    return CalendarMarks(
        season_start=start,
        baseline=float(np.nanpercentile(median, config.baseline_percentile)),
        peak=float(np.nanmax(median)),
        emergence=None if emergence is None else pd.Timestamp(emergence).date(),
        collapse=None if collapse is None else pd.Timestamp(collapse).date(),
    )


def season_start(day: date, autumn_sown: bool) -> date:
    """The first day of the crop season `day` lies in: 1 October before the harvest
    year for an autumn-sown crop, else 1 January (`CropCalendar.season_start`)."""
    if not autumn_sown:
        return date(day.year, 1, 1)
    return date(day.year if day.month >= 10 else day.year - 1, 10, 1)


def read_events(
    dates: Sequence[date],
    values: np.ndarray,
    profile: CropProfile,
    rules: EventRules | None = None,
) -> EventReading:
    """The events of the current crop season in a field's LAI series on its grid
    (NaN where no clear scene fell), up to its last step."""
    rules = rules or EventRules()
    marks = calendar_marks(profile, dates[-1])
    seen = _clear_scenes(dates, values, marks.season_start)
    drops = _sustained_drops(seen, rules)
    if profile.calendar.multi_cut:
        cuts = [Event("cut", seen[i][0], seen[j][0], "restart") for i, j in drops]
        return EventReading(tuple(cuts), hide_before=cuts[-1].occurred if cuts else None)

    events: list[Event] = []
    harvest_open = (
        None if marks.collapse is None else marks.collapse - rules.harvest_lead(profile.crop)
    )
    shift = 0
    hide_before = None
    for i, j in drops:
        day = seen[i][0]
        if marks.emergence is None or day < marks.emergence:
            continue
        if harvest_open is not None and day >= harvest_open:
            continue
        # Down to bare ground and up again before the harvest window: sown again.
        rise = _rise(seen, marks.emergence_level, j) if seen[i][1] < marks.emergence_level else None
        if rise is not None and (harvest_open is None or seen[rise][0] < harvest_open):
            confirmed = rise + CollapseConfig().persistence - 1
            events.append(Event("resowing", day, seen[confirmed][0], "restart"))
            shift = (seen[rise][0] - marks.emergence).days
            hide_before = day
        else:
            events.append(Event("unexplained_drop", day, seen[j][0], "flag"))
    if not profile.calendar.autumn_sown and marks.emergence is not None:
        late = marks.emergence + rules.late_emergence(profile.crop)
        bare = _bare_at(seen, marks, late) if dates[-1] >= late else None
        if bare is not None and not any(event.occurred < late for event in events):
            events.append(Event("resowing", late, seen[bare][0], "restart"))
            rise = _rise(seen, marks.emergence_level, bare)
            shift = ((dates[-1] if rise is None else seen[rise][0]) - marks.emergence).days
    # A resown crop is harvested from its own canopy, not the failed stand's.
    stand = [scene for scene in seen if hide_before is None or scene[0] >= hide_before]
    harvest = None if harvest_open is None else _collapse(stand, marks, harvest_open)
    if harvest is not None:
        events.append(Event("harvest", stand[harvest[0]][0], stand[harvest[1]][0], "end"))
    return EventReading(
        tuple(events), hide_before, ended=harvest is not None, calendar_shift_days=shift
    )


def _clear_scenes(
    dates: Sequence[date], values: np.ndarray, start: date
) -> list[tuple[date, float]]:
    """The season's clear scenes, haze spikes removed (ADR-0005)."""
    values = np.asarray(values, dtype=float)
    spikes = spike_mask(values, min_absolute_deviation=DEFAULT_MIN_DEVIATION["lai"])
    return [
        (day, float(value))
        for day, value, spike in zip(dates, values, spikes, strict=True)
        if day >= start and np.isfinite(value) and not spike
    ]


def _sustained_drops(seen: list[tuple[date, float]], rules: EventRules) -> list[tuple[int, int]]:
    """`(i, j)`: scene `i` is a step down from the scene before, scene `j` confirms it."""
    out = []
    for i in range(1, len(seen) - 1):
        before, low, after = seen[i - 1][1], seen[i][1], seen[i + 1][1]
        drop = before - low
        if drop < rules.min_drop or drop < rules.min_drop_share * before:
            continue
        if after - low < rules.max_recovery * drop:
            out.append((i, i + 1))
    return out


def _rise(seen: list[tuple[date, float]], level: float, start: int = 0) -> int | None:
    """The first scene from `start` on where the field rises to `level` from below and
    stays there for the next scene too: an emergence (`crop_cycle.detect_emergence`)."""
    persistence = CollapseConfig().persistence
    for i in range(start, len(seen) - persistence + 1):
        if i > 0 and seen[i - 1][1] >= level:
            continue
        if all(value >= level for _, value in seen[i : i + persistence]):
            return i
    return None


def _bare_at(seen: list[tuple[date, float]], marks: CalendarMarks, late: date) -> int | None:
    """The first clear scene on or after `late` if it is still bare and the field did
    not come up around the calendar's emergence; else `None`.

    A rise as much earlier than the calendar's emergence as `late` is after it (a
    cover crop in March) is not this crop coming up."""
    assert marks.emergence is not None
    after = next((i for i, (day, _) in enumerate(seen) if day >= late), None)
    if after is None or seen[after][1] >= marks.emergence_level:
        return None
    earliest = marks.emergence - (late - marks.emergence)
    rise = _rise(seen, marks.emergence_level)
    while rise is not None and seen[rise][0] < late:
        if seen[rise][0] >= earliest:
            return None
        rise = _rise(seen, marks.emergence_level, rise + 1)
    return after


def _collapse(
    seen: list[tuple[date, float]], marks: CalendarMarks, opens: date
) -> tuple[int, int] | None:
    """`(i, j)`: the first canopy collapse from `opens` on, as `detect_canopy_collapse`
    defines it, over clear scenes only. The level is the share of the field's own
    amplitude so far above the calendar's bare level: mid-season the field's own bare
    level is not known yet."""
    config = CollapseConfig()
    season_max = -np.inf
    for i, (day, value) in enumerate(seen[:-1]):
        season_max = max(season_max, value)
        amplitude = season_max - marks.baseline
        if day < opens or amplitude < config.min_amplitude:
            continue
        level = marks.baseline + config.fraction * amplitude
        run = seen[i : i + config.persistence]
        if len(run) == config.persistence and all(v < level for _, v in run):
            return i, i + config.persistence - 1
    return None


__all__ = [
    "EVENT_TARGET",
    "CalendarMarks",
    "Event",
    "EventReading",
    "EventRules",
    "EventType",
    "Reaction",
    "calendar_marks",
    "read_events",
    "season_start",
]
