"""Management events in the field outlook: detected, typed, and acted on.

Synthetic series through `field_outlook`, the one entry point (ADR-0015): a series
goes in, events and a fan come out. Each crop gets a small calendar fitted from known
curves, so its emergence and canopy-collapse dates are known by construction:

* soybean: bare (LAI 0.3) until day 140, a sine canopy peaking in mid-July, bare
  again from day 255. The median curve reaches the emergence level around 24 May and
  falls below the collapse level around 30 August.
* grassland: green from April to October at about LAI 3.3.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.correction import FEATURES, TreeEnsemble
from remote_sensing_crop_forecast.forecast.field_outlook import (
    FieldSeries,
    OutlookSettings,
    field_outlook,
)
from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

SOYBEAN = "308"
GRASS = "701"
YEARS = (2019, 2020, 2021, 2022, 2023)


def _soy_shape(day: date | pd.DatetimeIndex) -> np.ndarray:
    doy = np.asarray(pd.DatetimeIndex([day] if isinstance(day, date) else day).dayofyear, float)
    return np.clip(np.sin(np.pi * (doy - 140) / 115), 0, None) * ((doy > 140) & (doy < 255))


def _grass_shape(day: date | pd.DatetimeIndex) -> np.ndarray:
    doy = np.asarray(pd.DatetimeIndex([day] if isinstance(day, date) else day).dayofyear, float)
    return np.clip(np.sin(np.pi * (doy - 70) / 240), 0, None) * ((doy > 70) & (doy < 310))


def _model(crop: str, shape, *, correction: TreeEnsemble | None = None) -> CropSeasonModel:
    curves = []
    for year in YEARS:
        index = pd.date_range(f"{year}-01-01", f"{year}-10-31", freq="5D")
        for level in (3.0, 4.0, 5.0):
            curves.append(pd.Series(0.3 + level * shape(index), index=index))
    profile = CropProfile(
        crop=crop,
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=YEARS,
        n_curves=len(curves),
    )
    return CropSeasonModel({crop: profile}, correction=correction)


def _soy_model() -> CropSeasonModel:
    return _model("soybean", _soy_shape)


def _grid(start: str, end: str) -> list[date]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    return [first + timedelta(days=5 * i) for i in range((last - first).days // 5 + 1)]


def _field(
    shape, start: str, end: str, overrides: dict[str, float | None] | None = None
) -> FieldSeries:
    """A field on its crop's usual curve (level 4), with some steps replaced."""
    dates = _grid(start, end)
    values: list[float | None] = [float(0.3 + 4.0 * shape(d)[0]) for d in dates]
    for day, value in (overrides or {}).items():
        values[dates.index(date.fromisoformat(day))] = value
    return FieldSeries(dates=dates, values=values)


class _ZeroTirex:
    """Stands in for TiRex-2: forecasts zero everywhere, with the right shape."""

    def predict_batch(self, windows):
        return [np.zeros((1, 9, w.horizon)) for w in windows]


def _season_max_tree(above: float, shift: float) -> TreeEnsemble:
    """A correction that lifts the forecast by `shift` when the field's season maximum
    so far exceeds `above`: it reads what the forecast still remembers of the field."""
    feature = FEATURES.index("season_max")
    tree = {
        "feature": np.array([feature, 0, 0]),
        "threshold": np.array([above, 0.0, 0.0]),
        "missing_left": np.array([True, False, False]),
        "left": np.array([1, 0, 0]),
        "right": np.array([2, 0, 0]),
        "leaf": np.array([False, True, True]),
        "value": np.array([0.0, 0.0, shift]),
    }
    return TreeEnsemble(baseline=0.0, trees=[tree])


def test_a_grass_cut_is_detected_and_the_forecast_restarts_from_the_new_level():
    # A sward at LAI 3.8 is cut on 25 May (0.8) and regrows (1.2, 1.7).
    series = _field(
        _grass_shape,
        "2024-03-01",
        "2024-06-04",
        {
            **{d: 3.8 for d in ("2024-05-05", "2024-05-10", "2024-05-15", "2024-05-20")},
            "2024-05-25": 0.8,
            "2024-05-30": 1.2,
            "2024-06-04": 1.7,
        },
    )
    # The correction lifts a field that was tall this season by 1.5: had the forecast
    # kept the uncut canopy in view, it would forecast the uncut sward again.
    model = _model("grassland_forage", _grass_shape, correction=_season_max_tree(3.0, 1.5))

    outlook = field_outlook(series, GRASS, model, date(2024, 6, 4), tirex=_ZeroTirex())

    (cut,) = outlook.events
    assert cut.type == "cut"
    assert cut.occurred == date(2024, 5, 25) and cut.detected == date(2024, 5, 30)
    assert cut.restarted
    assert outlook.corrected
    # From 1.7, relaxing towards the calendar (3.9) over 20 days, and not lifted by
    # the uncut canopy: without the restart the first step would be about 3.8.
    assert 1.7 < outlook.median[0] < 2.5


def test_a_haze_spike_is_not_an_event():
    # One hazy scene in a sward and in a soybean canopy: its neighbours agree with
    # each other and not with it (ADR-0005).
    grass = _field(_grass_shape, "2024-03-01", "2024-07-19", {"2024-06-09": 0.9})
    soy = _field(_soy_shape, "2024-03-01", "2024-08-08", {"2024-07-09": 1.0})
    grass_model = _model("grassland_forage", _grass_shape)

    assert field_outlook(grass, GRASS, grass_model, date(2024, 7, 19)).events == ()
    assert field_outlook(soy, SOYBEAN, _soy_model(), date(2024, 8, 8)).events == ()


def test_a_sudden_mid_season_drop_is_flagged_and_the_forecast_does_not_restart():
    # A soybean canopy at LAI 4 falls to 1.8 on 9 July and stays there: hail,
    # flooding or something the data cannot name, weeks before any harvest.
    drop = {"2024-07-09": 1.8, "2024-07-14": 1.9, "2024-07-19": 2.0}
    model = _soy_model()
    as_of = date(2024, 7, 19)

    outlook = field_outlook(
        _field(_soy_shape, "2024-03-01", "2024-07-19", drop), SOYBEAN, model, as_of
    )
    usual = field_outlook(_field(_soy_shape, "2024-03-01", "2024-07-19"), SOYBEAN, model, as_of)

    (event,) = outlook.events
    assert event.type == "unexplained_drop"
    assert event.occurred == date(2024, 7, 9) and event.detected == date(2024, 7, 14)
    assert event.reaction == "flag" and not event.restarted
    # Flag only: the same calendar to the same season end, anchored at the new level.
    assert outlook.dates == usual.dates
    np.testing.assert_allclose(outlook.calendar_median, usual.calendar_median)
    assert outlook.median[0] < usual.median[0] - 1.0


def test_after_a_harvest_the_forecast_ends():
    # The soybean canopy is cut off on 23 August, inside the harvest window, and the
    # next clear scene shows bare ground again.
    harvest = {"2024-08-23": 0.4, "2024-08-28": 0.4}
    series = _field(_soy_shape, "2024-03-01", "2024-08-28", harvest)
    model = _soy_model()

    outlook = field_outlook(series, SOYBEAN, model, date(2024, 8, 28))

    (event,) = outlook.events
    assert event.type == "harvest"
    assert event.occurred == date(2024, 8, 23) and event.detected == date(2024, 8, 28)
    assert event.reaction == "end"
    assert outlook.dates == () and outlook.fan.shape == (9, 0)
    assert outlook.calendar_median.shape == (0,)
    # One bare scene is not yet a harvest: the forecast still runs to the season end.
    unconfirmed = field_outlook(series, SOYBEAN, model, date(2024, 8, 23))
    assert unconfirmed.events == () and unconfirmed.dates[-1] >= date(2024, 9, 30)


def _peak(outlook) -> date:
    return outlook.dates[int(np.nanargmax(outlook.calendar_median))]


def test_a_field_still_bare_in_summer_shifts_the_calendar_to_now():
    # No soybean came up: the field is bare (LAI 0.3) through 19 July, long after the
    # calendar's emergence around 23 May.
    bare = {day.isoformat(): 0.3 for day in _grid("2024-03-01", "2024-07-19")}
    series = _field(_soy_shape, "2024-03-01", "2024-07-19", bare)
    model = _soy_model()
    usual = field_outlook(
        _field(_soy_shape, "2024-03-01", "2024-05-05"), SOYBEAN, model, date(2024, 5, 5)
    )

    outlook = field_outlook(series, SOYBEAN, model, date(2024, 7, 19))

    (event,) = outlook.events
    assert event.type == "resowing" and event.restarted
    assert date(2024, 5, 23) < event.occurred <= event.detected <= date(2024, 7, 19)
    assert (event.detected - event.occurred).days < 5
    # Not emerged by the as-of date, so it emerges on it at the earliest: the
    # calendar starts again at emergence and peaks about 57 days after its usual peak.
    assert outlook.calendar_median[0] < 1.5
    assert 50 <= (_peak(outlook) - _peak(usual)).days <= 65
    assert outlook.median[0] < 1.0


def test_a_late_emergence_shifts_the_calendar_to_the_observed_emergence():
    # Bare through 9 July, then the soybean comes up on 14 July.
    late = {day.isoformat(): 0.3 for day in _grid("2024-03-01", "2024-07-09")}
    late |= {"2024-07-14": 1.0, "2024-07-19": 1.4}
    series = _field(_soy_shape, "2024-03-01", "2024-07-19", late)
    model = _soy_model()
    usual = field_outlook(
        _field(_soy_shape, "2024-03-01", "2024-05-05"), SOYBEAN, model, date(2024, 5, 5)
    )

    outlook = field_outlook(series, SOYBEAN, model, date(2024, 7, 19))

    (event,) = outlook.events
    assert event.type == "resowing" and event.restarted
    # Emerged 14 July against the calendar's 23 May: 52 days late.
    assert 45 <= (_peak(outlook) - _peak(usual)).days <= 60


def test_a_failed_stand_that_comes_up_again_is_a_resowing():
    # The soybean came up on time, was ploughed under on 14 June and sown again: bare
    # for three weeks, then a second emergence on 4 July.
    resown = {d: 0.3 for d in ("2024-06-14", "2024-06-19", "2024-06-24", "2024-06-29")}
    resown |= {"2024-07-04": 0.9, "2024-07-09": 1.2}
    series = _field(_soy_shape, "2024-03-01", "2024-07-09", resown)
    model = _soy_model()
    usual = field_outlook(
        _field(_soy_shape, "2024-03-01", "2024-05-05"), SOYBEAN, model, date(2024, 5, 5)
    )

    # Before the second emergence nothing says it was sown again: a flag, no restart.
    (drop,) = field_outlook(series, SOYBEAN, model, date(2024, 6, 29)).events
    assert drop.type == "unexplained_drop" and drop.occurred == date(2024, 6, 14)

    outlook = field_outlook(series, SOYBEAN, model, date(2024, 7, 9))

    (event,) = outlook.events
    assert event.type == "resowing" and event.restarted
    assert event.occurred == date(2024, 6, 14) and event.detected == date(2024, 7, 9)
    # Second emergence 4 July against the calendar's 23 May: 42 days late.
    assert 35 <= (_peak(outlook) - _peak(usual)).days <= 50


def test_not_acting_on_events_lists_them_and_forecasts_as_v2_did():
    # The paired restart score needs v2's forecast on the same series: the cut is
    # read and listed, but the forecast keeps the uncut canopy in view (lifted by the
    # correction), and after a harvest it still runs to the season end.
    cut = {
        **{d: 3.8 for d in ("2024-05-05", "2024-05-10", "2024-05-15", "2024-05-20")},
        "2024-05-25": 0.8,
        "2024-05-30": 1.2,
        "2024-06-04": 1.7,
    }
    grass = _field(_grass_shape, "2024-03-01", "2024-06-04", cut)
    model = _model("grassland_forage", _grass_shape, correction=_season_max_tree(3.0, 1.5))
    as_v2 = OutlookSettings(act_on_events=False)

    outlook = field_outlook(
        grass, GRASS, model, date(2024, 6, 4), settings=as_v2, tirex=_ZeroTirex()
    )

    (event,) = outlook.events
    assert event.type == "cut" and event.occurred == date(2024, 5, 25)
    # Lifted by 1.5 above the path anchored at 1.7: the uncut canopy still counts.
    assert outlook.median[0] > 3.0

    soy = _field(_soy_shape, "2024-03-01", "2024-08-28", {"2024-08-23": 0.4, "2024-08-28": 0.4})
    harvested = field_outlook(soy, SOYBEAN, _soy_model(), date(2024, 8, 28), settings=as_v2)
    assert [e.type for e in harvested.events] == ["harvest"]
    assert harvested.dates[-1] >= date(2024, 9, 30)
