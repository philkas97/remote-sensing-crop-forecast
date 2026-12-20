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
earlier grid steps.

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
    season_start,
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
    columns), or `None`.
    """

    dates: Sequence[date]
    values: Sequence[float | None]
    covariates: np.ndarray | None = None
    covariate_names: tuple[str, ...] = ()
    latitude: float = 0.0
    longitude: float = 0.0
    known: Sequence[float | None] | None = None


@dataclass(frozen=True)
class OutlookSettings:
    """How the outlook forecasts.

    `horizon` is a number of steps, or `None` for "to the crop's season end", capped
    at `max_horizon` so a 1-day step cannot turn into a year of TiRex-2 steps.
    `act_on_events` off reads and lists the events but forecasts as v2 did, as if
    nothing had happened: the base the restart is scored against (v3 T7).
    """

    metric: str = "lai"
    step_days: int = 5
    horizon: int | None = None
    max_horizon: int = 48
    act_on_events: bool = True
    alert: AlertRule = field(default_factory=AlertRule)


@dataclass(frozen=True)
class FieldOutlook:
    """What `field_outlook` returns.

    `fan` is `(n_quantiles, horizon)` on `dates`, the steps after the as-of date;
    `calendar_median` is the crop's usual value on the same dates (NaN where the
    calendar has none). `corrected` says whether the learned correction ran or the
    anchored calendar alone; `memory_seasons` how many earlier seasons of the field
    it compared with their crops' calendars.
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
    would have computed it then.

    Raises `NoCalendarError` when the crop or metric has no calendar and
    `OffSeasonError` when the forecast falls where the calendar has no value.
    """
    settings = settings or OutlookSettings()
    outlook, dates, values, reading = _outlook(
        series, snar_code, model, as_of, crop_history, settings, tirex
    )
    if settings.metric != EVENT_TARGET:
        return outlook
    edge_index = int(np.flatnonzero(np.isclose(QUANTILE_LEVELS, settings.alert.edge))[0])

    def edge_as_of(k: int) -> EdgeForecast | None:
        try:
            before, *_ = _outlook(series, snar_code, model, dates[k], crop_history, settings, tirex)
        except (NoCalendarError, OffSeasonError):
            return None
        return dict(zip(before.dates, before.fan[edge_index].tolist(), strict=True))

    profile = model.profile_for(snar_code)
    assert profile is not None  # `_outlook` raised otherwise
    alert = read_departure(
        dates,
        values,
        edge_as_of,
        reading,
        season_start=season_start(dates[-1], profile.calendar.autumn_sown),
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
) -> tuple[FieldOutlook, list[date], np.ndarray, EventReading]:
    """The outlook without its alert, with the series as of `as_of` (before any scenes
    are hidden) and what the event rules read in it."""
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
        )
        return ended, dates, observed_values, listed
    horizon = settings.horizon or _steps_to_season_end(
        dates[-1], profile.calendar.horizon_end, step, settings.max_horizon
    )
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
    if not np.isfinite(fan).all():
        raise OffSeasonError(
            f"the forecast dates lie outside the {profile.calendar.label.lower()} season, "
            "where its calendar has no data"
        )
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
            if settings.metric == EVENT_TARGET
            else ()
        ),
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


def _steps_to_season_end(
    last: date, horizon_end: tuple[int, int], step: timedelta, max_horizon: int
) -> int:
    """Steps from `last` to the crop's season end in that year, at most `max_horizon`;
    `AFTER_SEASON_STEPS` when the season is already over."""
    end = date(last.year, *horizon_end)
    if end <= last:
        return AFTER_SEASON_STEPS
    return min(max_horizon, max(1, -(-(end - last).days // step.days)))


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
