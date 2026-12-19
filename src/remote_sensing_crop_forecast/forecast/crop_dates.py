"""Crop dates: peak, maturity and harvest, read off a growth curve (v3 practical, Q6).

One definition for the forecast and for the observed curve (`CONTEXT.md`, "Crop
dates"), so the forecast date and its truth are the same thing:

* **peak**: the date of the highest LAI of the season;
* **maturity**: the first date after the peak with LAI below `MATURITY_SHARE` of the
  peak, for cereals (grain maize included), rapeseed, pulses, sunflower and pumpkin,
  and soybean;
* **harvest**: the harvest event (`events.read_events`) once it is seen; before that
  the same rule on the forecast: the first two steps in a row inside the crop's
  harvest window below the collapse level (bare ground plus 35 % of the amplitude).

Grassland gets no dates (only its cuts, as events), sugar beet and potato the peak
only (both stay green until they are lifted), silage maize peak and harvest (cut
green, before it would mature).

The curve a date is read off is the field's clear scenes from 1 January of the harvest
year up to the as-of date (a winter crop's autumn canopy is not its peak; haze spikes
removed, ADR-0005; a failed stand hidden as the outlook hides
it) followed by one curve of the forecast fan. The expected date comes from the
median; the range from a pair of the fan's edges at a fixed level:

* maturity and harvest: the level is the one read off the median (half its peak, its
  collapse level). The lower edge falls below it first, so it gives the earliest
  date; the upper edge last, so it gives the latest. An upper edge that never falls
  below the level inside the horizon gives the horizon's last step: "not before
  then".
* peak: the steps where the upper edge reaches the expected peak, first to last:
  where the canopy may still top what the median expects.

Which edges is set per date on the fit seasons (`RANGE_LEVELS`,
`scripts/experiments/v3_crop_dates.py`), so that the range holds 80 % of the fit
seasons' true dates, as the 10-90 % range it is meant to be. The 10 % and 90 % edges
themselves hold far more: the edges are quantiles of LAI on each day, not of the date,
and a field whose canopy runs low also matures at a lower level (half its own peak),
so reading the 10 % edge at the median's level calls its maturity too early.

With no fan (the observed curve, or a forecast that ended at harvest) the range is
the date itself.

Pure: nothing here fetches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal

import numpy as np

from remote_sensing_crop_forecast.forecast.crop_cycle import CollapseConfig
from remote_sensing_crop_forecast.forecast.events import (
    EVENT_TARGET,
    Event,
    EventRules,
    calendar_marks,
    read_events,
)
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.quality import DEFAULT_MIN_DEVIATION, spike_mask

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile

CropDateName = Literal["peak", "maturity", "harvest"]

#: Maturity: the first date after the peak below this share of it.
MATURITY_SHARE = 0.5
#: The crops (calendar keys) that get a maturity date.
MATURITY_CROPS = frozenset(
    {
        "winter_wheat",
        "winter_barley",
        "winter_rye_triticale",
        "spring_cereal",
        "grain_maize",
        "winter_rapeseed",
        "pulses",
        "sunflower_pumpkin",
        "soybean",
    }
)
#: The crops that get the peak only.
PEAK_ONLY_CROPS = frozenset({"sugar_beet", "potato"})
#: Per date, the upper quantile level of the fan's edge pair its range is read from
#: (0.9: the 10 % and 90 % edges; 0.7: the 30 % and 70 % edges). Set on the fit
#: seasons (module docstring), the harvest's on forecasts made out of fold: on those the
#: 30/70 % edges chosen first held 67 % of the harvests, the 20/80 % edges 81 % (v3 T16).
RANGE_LEVELS: Mapping[str, float] = {"peak": 0.7, "maturity": 0.8, "harvest": 0.8}


@dataclass(frozen=True)
class CropDate:
    """An expected crop date with its 10-90 % range."""

    name: str
    expected: date
    earliest: date
    latest: date


def date_names(profile: CropProfile) -> tuple[CropDateName, ...]:
    """The crop dates `profile`'s crop gets."""
    if profile.calendar.multi_cut:
        return ()
    if profile.crop in PEAK_ONLY_CROPS:
        return ("peak",)
    if profile.crop in MATURITY_CROPS:
        return ("peak", "maturity", "harvest")
    return ("peak", "harvest")


def read_crop_dates(
    dates: Sequence[date],
    values: np.ndarray,
    profile: CropProfile,
    events: Sequence[Event] = (),
    forecast_dates: Sequence[date] = (),
    fan: np.ndarray | None = None,
    *,
    range_levels: Mapping[str, float] = RANGE_LEVELS,
) -> tuple[CropDate, ...]:
    """The crop dates of the season `dates[-1]` lies in.

    `dates`, `values`: the field's LAI on its grid up to the as-of date, NaN where no
    clear scene fell, with the scenes a cut or failed stand made obsolete already
    hidden (`EventReading.visible`). `events`: what `read_events` found on them.
    `forecast_dates`, `fan` (`(n_quantiles, len(forecast_dates))`): the forecast
    after the as-of date, or nothing. `range_levels`: for choosing them on the fit
    seasons.
    """
    names = date_names(profile)
    if not names or not dates:
        return ()
    marks = calendar_marks(profile, dates[-1])
    # From 1 January of the harvest year: a winter crop's autumn canopy is not its
    # peak (it was the season's highest in 29 of 901 fit-season winter-crop seasons).
    harvest_year = marks.season_start.year + int(profile.calendar.autumn_sown)
    observed = _clear_scenes(dates, values, date(harvest_year, 1, 1))
    curves = _curves(observed, forecast_dates, fan)
    median = curves[MEDIAN_INDEX] if fan is not None and len(forecast_dates) else curves[0]
    if not median or not np.isfinite(marks.baseline):
        return ()
    peak_index = int(np.argmax([value for _, value in median]))
    peak_day, peak = median[peak_index]
    config = CollapseConfig()
    if peak - marks.baseline < config.min_amplitude:
        return ()

    out = [_peak(curves, median, peak_index, peak, range_levels["peak"])]
    if "maturity" in names:
        level = MATURITY_SHARE * peak
        found = _range(
            curves,
            median,
            lambda day: day > peak_day,
            level,
            persistence=1,
            upper_level=range_levels["maturity"],
        )
        if found is not None:
            out.append(CropDate("maturity", *found))
    if "harvest" in names:
        harvest = next((event for event in events if event.type == "harvest"), None)
        if harvest is not None:
            day = harvest.occurred
            out.append(CropDate("harvest", day, day, day))
        elif marks.collapse is not None:
            opens = marks.collapse - EventRules().harvest_lead(profile.crop)
            level = marks.baseline + config.fraction * (peak - marks.baseline)
            found = _range(
                curves,
                median,
                lambda day: day >= opens and day > peak_day,
                level,
                persistence=config.persistence,
                upper_level=range_levels["harvest"],
            )
            if found is not None:
                out.append(CropDate("harvest", *found))
    return tuple(out)


def observed_crop_dates(
    dates: Sequence[date], values: np.ndarray, profile: CropProfile
) -> tuple[CropDate, ...]:
    """The crop dates of the observed season: the truth a forecast's dates are scored
    against, read with the same rules, events and hiding as the outlook."""
    return crop_dates_as_of(dates, values, profile)


def crop_dates_as_of(
    dates: Sequence[date],
    values: np.ndarray,
    profile: CropProfile,
    forecast_dates: Sequence[date] = (),
    fan: np.ndarray | None = None,
    *,
    range_levels: Mapping[str, float] = RANGE_LEVELS,
) -> tuple[CropDate, ...]:
    """`read_crop_dates` after reading the events on `values` the way the field
    outlook does: for a backtest that has the fan already."""
    values = np.asarray(values, dtype=float)
    if not dates or EVENT_TARGET not in profile.climatology.tables:
        return ()
    reading = read_events(dates, values, profile)
    visible = reading.visible(dates, values, profile.calendar.autumn_sown)
    if reading.ended:
        forecast_dates, fan = (), None
    return read_crop_dates(
        dates,
        visible,
        profile,
        reading.events,
        forecast_dates,
        fan,
        range_levels=range_levels,
    )


Curve = list[tuple[date, float]]


def _clear_scenes(dates: Sequence[date], values: np.ndarray, start: date) -> Curve:
    """The season's clear scenes, haze spikes removed (ADR-0005)."""
    values = np.asarray(values, dtype=float)
    spikes = spike_mask(values, min_absolute_deviation=DEFAULT_MIN_DEVIATION[EVENT_TARGET])
    return [
        (day, float(value))
        for day, value, spike in zip(dates, values, spikes, strict=True)
        if day >= start and np.isfinite(value) and not spike
    ]


def _curves(observed: Curve, forecast_dates: Sequence[date], fan: np.ndarray | None) -> list[Curve]:
    """One curve per quantile of the fan: the observed scenes, then that quantile."""
    if fan is None or not len(forecast_dates):
        return [observed]
    return [
        observed + [(day, float(v)) for day, v in zip(forecast_dates, row, strict=True)]
        for row in np.asarray(fan, dtype=float)
    ]


def _peak(curves: list[Curve], median: Curve, index: int, peak: float, level: float) -> CropDate:
    expected = median[index][0]
    if len(curves) == 1:
        return CropDate("peak", expected, expected, expected)
    upper = curves[_quantile_index(level)]
    reach = [day for day, value in upper if value >= peak] or [expected]
    return CropDate("peak", expected, min(reach[0], expected), max(reach[-1], expected))


def _range(
    curves: list[Curve],
    median: Curve,
    after: Callable[[date], bool],
    level: float,
    persistence: int,
    upper_level: float,
) -> tuple[date, date, date] | None:
    """Expected, earliest and latest date the curves fall below `level` for
    `persistence` steps in a row, from the first step `after` accepts on."""
    expected = _first_below(median, after, level, persistence)
    if expected is None:
        return None
    if len(curves) == 1:
        return expected, expected, expected
    low, high = curves[_quantile_index(1 - upper_level)], curves[_quantile_index(upper_level)]
    earliest = _first_below(low, after, level, persistence) or expected
    latest = _first_below(high, after, level, persistence) or high[-1][0]
    return expected, min(earliest, expected), max(latest, expected)


def _quantile_index(level: float) -> int:
    return int(np.argmin(np.abs(QUANTILE_LEVELS - level)))


def _first_below(
    curve: Curve, after: Callable[[date], bool], level: float, persistence: int
) -> date | None:
    for i in range(len(curve) - persistence + 1):
        if not after(curve[i][0]):
            continue
        if all(value < level for _, value in curve[i : i + persistence]):
            return curve[i][0]
    return None


__all__ = [
    "MATURITY_CROPS",
    "MATURITY_SHARE",
    "PEAK_ONLY_CROPS",
    "RANGE_LEVELS",
    "CropDate",
    "CropDateName",
    "crop_dates_as_of",
    "date_names",
    "observed_crop_dates",
    "read_crop_dates",
]
