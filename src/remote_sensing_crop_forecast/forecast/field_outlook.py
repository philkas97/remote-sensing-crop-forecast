"""The field outlook: everything the project says about one field on one as-of date.

One entry point, `field_outlook`, for the API, the weekly precompute and the backtest
(ADR-0015), so the three cannot drift apart. It takes the field's observed series on a
regular grid, its crop and crop history, the season model and the as-of date, and
returns one `FieldOutlook`: the forecast fan from the as-of date to the crop's season
end and the calendar median on the same steps.

The management events of the current crop season (`events.read_events`, LAI only)
are read first and acted on: after a cut the season's earlier scenes are hidden from
the forecast, after a harvest there is no forecast (no dates, an empty fan). A
re-sowing and an unexplained drop are only listed. The crop dates (peak, maturity,
harvest with their 10-90 % range, `crop_dates.py`) are read off the season's clear
scenes and the fan, LAI only. The departure alert (`departure.read_departure`, LAI
only) holds the season's clear scenes against the outlooks this function gave as of
earlier grid steps, from the first scored origin on: before it there is no alert. Alert
and crop dates are read off the forecast to the season end, whatever horizon is shown.

Pure: nothing here fetches. Weather and soil ride in the series as covariates on the
same grid, the way the training windows carried them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast import quality
from remote_sensing_crop_forecast.forecast.climatology import climatology_curve
from remote_sensing_crop_forecast.forecast.correction import field_memory
from remote_sensing_crop_forecast.forecast.crop_dates import CropDate, read_crop_dates
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.departure import (
    AlertRule,
    DepartureAlert,
    EdgeForecast,
    read_departure,
)
from remote_sensing_crop_forecast.forecast.events import (
    EVENT_TARGET,
    Event,
    EventReading,
    read_events,
)
from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS
from remote_sensing_crop_forecast.forecast.season_model import (
    CropSeasonForecaster,
    CropSeasonModel,
)

#: Steps forecast when the season has already ended on the as-of date: a forecast of
#: stubble to the end of the year helps nobody, but the caller asked for one.
AFTER_SEASON_STEPS = 6


class NoCalendarError(ValueError):
    """The crop, or the target, has no calendar in the season model."""


class OffSeasonError(ValueError):
    """The forecast steps lie where the crop's calendar has no value at all."""


@dataclass(frozen=True)
class FieldSeries:
    """A field's observed series on a regular grid of `OutlookSettings.step_days`.

    `values` is `None` or NaN where no clear scene fell into the step: that is the
    observation mask. `known` is each step's value as known at its own end, for a series
    whose haze spikes were struck with later scenes (`quality.as_of`): an outlook as of an
    earlier step then sees what was known on that step. Without it `values` are taken as
    they are on every date. `covariates` are `(len(covariate_names), len(dates))` on the
    same grid (weather and soil, `correction.SITE_COVARIATES` and the feature groups'
    columns), or `None`. `since` is the first scene of the range the caller asked about, where
    the series holds history before it: it says which season an autumn date is about
    (`crops.season_end`).
    """

    dates: Sequence[date]
    values: Sequence[float | None]
    covariates: np.ndarray | None = None
    covariate_names: tuple[str, ...] = ()
    latitude: float = 0.0
    longitude: float = 0.0
    known: Sequence[float | None] | None = None
    since: date | None = None


@dataclass(frozen=True)
class OutlookSettings:
    """How the outlook forecasts.

    `horizon` is the number of steps returned, or `None` for "to the crop's season end",
    at most `max_horizon`. The alert and the crop dates do not depend on either: they are
    read off the forecast to the season end.
    `act_on_events` off reads and lists the events but forecasts as v2 did, as if
    nothing had happened: the base the restart is scored against (v3 T7).
    `departure_alert` off skips the alert (`FieldOutlook.alert` stays `None`); the API
    turns it off unless `settings.departure_alert` asks for it.
    """

    metric: str = "lai"
    step_days: int = 5
    horizon: int | None = None
    max_horizon: int = 48
    act_on_events: bool = True
    departure_alert: bool = True
    alert: AlertRule = field(default_factory=AlertRule)


@dataclass(frozen=True)
class FieldOutlook:
    """What `field_outlook` returns.

    `fan` is `(n_quantiles, horizon)` on `dates`, the steps after the as-of date;
    `calendar_median` is the crop's usual value on the same dates (NaN where the
    calendar has none). `corrected` says whether the learned correction ran or the
    anchored calendar alone; `memory_seasons` how many earlier seasons of the field
    it compared with their crops' calendars. `scored_from` is set when the outlook was
    made before the first date of its season that forecasts were scored from; there is no
    alert then.
    """

    as_of: date
    crop: str
    dates: tuple[date, ...]
    fan: np.ndarray
    calendar_median: np.ndarray
    corrected: bool
    memory_seasons: int
    events: tuple[Event, ...] = ()
    crop_dates: tuple[CropDate, ...] = ()
    alert: DepartureAlert | None = None
    productivity: float | None = None
    scored_from: date | None = None

    @property
    def median(self) -> np.ndarray:
        return np.asarray(self.fan[MEDIAN_INDEX])

    @property
    def lower(self) -> np.ndarray:
        """The 10 % edge of the 80 % band."""
        return np.asarray(self.fan[0])

    @property
    def upper(self) -> np.ndarray:
        """The 90 % edge of the 80 % band."""
        return np.asarray(self.fan[-1])


def field_outlook(
    series: FieldSeries,
    snar_code: str | None,
    model: CropSeasonModel,
    as_of: date,
    *,
    crop_history: Mapping[int, str] | None = None,
    settings: OutlookSettings | None = None,
    tirex: Any | None = None,
) -> FieldOutlook:
    """The field outlook of `series` as of `as_of`.

    The forecast starts after the last grid step on or before `as_of`: observations
    after it are not used, and an as-of date beyond the series' end (a cloudy
    stretch) extends the grid with empty steps, so the forecast stays anchored at the
    last clear scene. `tirex` is the residual model the correction reads; without it
    the fan is the anchored calendar alone.

    The departure alert (LAI only, else `None`) compares the season's clear scenes
    with the outlooks as of earlier grid steps, each computed here as this function
    would have computed it then, from the first scored origin on.

    Raises `NoCalendarError` when the crop or metric has no calendar and
    `OffSeasonError` when the forecast falls where the calendar has no value.
    """
    settings = settings or OutlookSettings()

    def to_season_end(day: date) -> tuple[FieldOutlook, list[date], np.ndarray, EventReading]:
        return _outlook(series, snar_code, model, day, crop_history, settings, tirex)

    season, dates, values, reading = to_season_end(as_of)
    profile = model.profile_for(snar_code)
    assert profile is not None  # `_outlook` raised otherwise
    shown = min(settings.horizon or len(season.dates), settings.max_horizon)
    outlook = season
    if shown > len(season.dates) and not reading.ended:
        outlook, *_ = _outlook(
            series, snar_code, model, as_of, crop_history, settings, tirex, horizon=shown
        )
    outlook = dataclasses.replace(
        season,
        dates=outlook.dates[:shown],
        fan=outlook.fan[:, :shown],
        calendar_median=outlook.calendar_median[:shown],
    )
    if not np.isfinite(outlook.fan).all():
        raise OffSeasonError(
            f"the forecast dates lie outside the {profile.calendar.label.lower()} season, "
            "where its calendar has no data"
        )
    if (
        not settings.departure_alert
        or settings.metric != EVENT_TARGET
        or outlook.scored_from is not None
    ):
        return outlook
    step = timedelta(days=settings.step_days)
    first_scored = profile.calendar.first_scored_origin(dates[-1])
    edge_index = int(np.flatnonzero(np.isclose(QUANTILE_LEVELS, settings.alert.edge))[0])

    def edge_as_of(k: int) -> EdgeForecast | None:
        # A forecast as of step `k` starts with the step after it. The alert was scored
        # with forecasts from the first named origin on, so no earlier one counts.
        if dates[k] + step < first_scored:
            return None
        before, *_ = to_season_end(dates[k])
        return dict(zip(before.dates, before.fan[edge_index].tolist(), strict=True))

    alert = read_departure(
        dates,
        values,
        edge_as_of,
        reading,
        season_start=profile.calendar.season_began(dates[-1]),
        rule=settings.alert,
    )
    return dataclasses.replace(outlook, alert=alert)


def _outlook(
    series: FieldSeries,
    snar_code: str | None,
    model: CropSeasonModel,
    as_of: date,
    crop_history: Mapping[int, str] | None,
    settings: OutlookSettings,
    tirex: Any | None,
    horizon: int | None = None,
) -> tuple[FieldOutlook, list[date], np.ndarray, EventReading]:
    """The outlook to the crop's season end (or `horizon` steps) without its alert, with
    the series as of `as_of` (before any scenes are hidden) and what the event rules read
    in it. The fan is NaN where the crop's calendar has no value."""
    profile = model.profile_for(snar_code)
    if profile is None or settings.metric not in profile.climatology.tables:
        raise NoCalendarError(f"no {settings.metric} calendar for SNAR {snar_code!r}")

    step = timedelta(days=settings.step_days)
    dates, observed_values, covariates = _as_of(series, as_of, step)
    listed = (
        read_events(dates, observed_values, profile)
        if settings.metric == EVENT_TARGET
        else EventReading()
    )
    reading = listed if settings.act_on_events else EventReading()
    scored_from = profile.calendar.not_scored_before(dates[-1] + step)
    values = reading.visible(dates, observed_values, profile.calendar.autumn_sown)
    if reading.ended:
        ended = FieldOutlook(
            as_of=as_of,
            crop=profile.crop,
            dates=(),
            fan=np.empty((len(QUANTILE_LEVELS), 0)),
            calendar_median=np.empty(0),
            corrected=False,
            memory_seasons=0,
            events=listed.events,
            crop_dates=read_crop_dates(dates, values, profile, listed.events),
            scored_from=scored_from,
        )
        return ended, dates, observed_values, listed
    if horizon is None:
        end = profile.calendar.season_ends(dates[-1], series.since)
        horizon = _steps_to_season_end(dates[-1], end, step)
    observed = np.isfinite(values).astype(float)
    real = [dates[-1] + step * (i + 1) for i in range(horizon)]
    timestamps = pd.DatetimeIndex([pd.Timestamp(d) for d in [*dates, *real]])
    window = ForecastWindow(
        target_context=interpolate_interior(values)[None, :],
        target_horizon=np.full((1, horizon), np.nan),
        future_full=None,
        target_names=(settings.metric,),
        timestamps=timestamps,
        observed_context=observed,
        observed_horizon=np.zeros(horizon),
        latitude=series.latitude,
        longitude=series.longitude,
        snar_code=snar_code,
        crop_history=dict(crop_history) if crop_history else None,
        past_context=covariates,
        past_covariate_names=series.covariate_names if covariates is not None else (),
    )

    forecaster = CropSeasonForecaster(model, tirex)
    fan = forecaster.predict(window)[0]
    _, memory_seasons = field_memory(
        window, window.crop_history, model.climatologies(), settings.metric
    )
    outlook = FieldOutlook(
        as_of=as_of,
        crop=profile.crop,
        dates=tuple(real),
        fan=fan,
        calendar_median=climatology_curve(
            profile.climatology, settings.metric, timestamps[-horizon:]
        ),
        corrected=forecaster.corrects(window),
        memory_seasons=memory_seasons,
        events=listed.events,
        crop_dates=(
            read_crop_dates(dates, values, profile, listed.events, real, fan)
            if settings.metric == EVENT_TARGET and np.isfinite(fan).all()
            else ()
        ),
        scored_from=scored_from,
    )
    return outlook, dates, observed_values, listed


def _as_of(
    series: FieldSeries, as_of: date, step: timedelta
) -> tuple[list[date], np.ndarray, np.ndarray | None]:
    """The series cut after `as_of`, or extended with empty steps up to it."""
    dates = list(series.dates)
    if len(dates) != len(series.values):
        raise ValueError("dates and values must have equal length")
    if not dates or as_of < dates[0]:
        raise ValueError(f"as-of date {as_of} lies before the series starts")
    if any(later - earlier != step for earlier, later in pairwise(dates)):
        raise ValueError(f"the series is not on a regular {step.days}-day grid")
    values = _floats(series.values)
    covariates = series.covariates

    keep = sum(1 for day in dates if day <= as_of)
    dates, values = dates[:keep], values[:keep]
    if series.known is not None:
        if len(series.known) != len(series.values):
            raise ValueError("known and values must have equal length")
        values = quality.as_of(values, _floats(series.known)[:keep])
    covariates = None if covariates is None else covariates[:, :keep]
    extra = (as_of - dates[-1]).days // step.days
    if extra:
        dates += [dates[-1] + step * (i + 1) for i in range(extra)]
        values = np.concatenate([values, np.full(extra, np.nan)])
        if covariates is not None:
            covariates = np.hstack([covariates, np.full((covariates.shape[0], extra), np.nan)])
    return dates, values, covariates


def _floats(values: Sequence[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _steps_to_season_end(last: date, end: date, step: timedelta) -> int:
    """Steps from `last` to the season end; `AFTER_SEASON_STEPS` when the season is already
    over."""
    if end <= last:
        return AFTER_SEASON_STEPS
    return max(1, -(-(end - last).days // step.days))


def interpolate_interior(values: np.ndarray) -> np.ndarray:
    """Fill gaps between observations linearly; leave the steps before the first and
    after the last observation empty, as the training windows had them."""
    out = np.array(values, dtype=float, copy=True)
    finite = np.flatnonzero(np.isfinite(out))
    if finite.size == 0:
        return out
    inside = np.arange(finite[0], finite[-1] + 1)
    out[inside] = np.interp(inside, finite, out[finite])
    return out


__all__ = [
    "AlertRule",
    "CropDate",
    "DepartureAlert",
    "Event",
    "FieldOutlook",
    "FieldSeries",
    "NoCalendarError",
    "OffSeasonError",
    "OutlookSettings",
    "field_outlook",
    "interpolate_interior",
]
