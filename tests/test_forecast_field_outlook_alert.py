"""The departure alert in the field outlook: raised, dated, and kept off management.

Synthetic series through `field_outlook` (ADR-0015). The soybean calendar is fitted
from curves of one shape at three levels (3, 4, 5), so the band's 10 % edge runs near
the level-3 curve once the forecast relaxes to the calendar; a field on level 4 stays
inside it. The grassland calendar is the sward of the events tests.

Most tests use the spec's rule (10 % edge, two scenes), stated explicitly; the
outlook's default is the rule chosen on the fit seasons (30 % edge, three scenes).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.departure import AlertRule
from remote_sensing_crop_forecast.forecast.field_outlook import (
    FieldOutlook,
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


def _model(crop: str, shape) -> CropSeasonModel:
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
    return CropSeasonModel({crop: profile})


#: The rule the spec starts from: the 10 % edge, two clear scenes.
SPEC = OutlookSettings(alert=AlertRule(edge=0.1, count=2))


def _outlook(series: FieldSeries, snar: str, model: CropSeasonModel, as_of: date) -> FieldOutlook:
    """The outlook with the spec's rule."""
    return field_outlook(series, snar, model, as_of, settings=SPEC)


def _grid(start: str, end: str) -> list[date]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    return [first + timedelta(days=5 * i) for i in range((last - first).days // 5 + 1)]


def _field(shape, end: str, overrides: dict[str, float | None] | None = None) -> FieldSeries:
    """A field on its crop's usual curve (level 4) from 1 March to `end`, some steps
    replaced (those after `end` are ignored)."""
    dates = _grid("2024-03-01", end)
    values: list[float | None] = [float(0.3 + 4.0 * shape(d)[0]) for d in dates]
    for day, value in (overrides or {}).items():
        if date.fromisoformat(day) in dates:
            values[dates.index(date.fromisoformat(day))] = value
    return FieldSeries(dates=dates, values=values)


#: A soybean canopy that stops growing in early July: LAI 2.6 and 2.5 where the
#: calendar's poorest curve (level 3) stands at about 3.2.
STALLED = {"2024-07-04": 2.6, "2024-07-09": 2.5}


def test_two_clear_observations_below_the_band_raise_the_alert_and_one_does_not():
    model = _model("soybean", _soy_shape)

    raised = _outlook(_field(_soy_shape, "2024-07-09", STALLED), SOYBEAN, model, date(2024, 7, 9))
    one = _outlook(_field(_soy_shape, "2024-07-04", STALLED), SOYBEAN, model, date(2024, 7, 4))
    usual = _outlook(_field(_soy_shape, "2024-07-09"), SOYBEAN, model, date(2024, 7, 9))

    assert raised.alert is not None and raised.alert.active
    assert raised.alert.since == date(2024, 7, 4)
    assert raised.alert.below_edge is not None and 0.2 < raised.alert.below_edge < 1.5
    assert one.alert is not None and not one.alert.active
    assert usual.alert is not None and not usual.alert.active


def test_the_alert_holds_while_the_field_stays_below_and_says_since_when():
    # The canopy stalls on 4 July and stays at LAI 2.5 for three weeks, then a scene
    # back on its usual curve ends the run.
    stall = {**STALLED, "2024-07-14": 2.5, "2024-07-19": 2.5, "2024-07-24": 2.5}
    recovered = {**stall, "2024-07-29": 4.3}
    model = _model("soybean", _soy_shape)

    held = _outlook(_field(_soy_shape, "2024-07-24", stall), SOYBEAN, model, date(2024, 7, 24))
    over = _outlook(_field(_soy_shape, "2024-07-29", recovered), SOYBEAN, model, date(2024, 7, 29))

    assert held.alert is not None and held.alert.active
    assert held.alert.since == date(2024, 7, 4)
    assert held.alert.below_edge is not None and held.alert.below_edge > 0.5
    assert over.alert is not None and not over.alert.active


def test_a_grass_cut_does_not_raise_the_alert_but_a_poor_regrowth_does():
    # A sward at LAI 3.8 is cut on 25 May (0.8): every scene after it lies far below
    # the forecast made before the cut, and that is management, not a bad season.
    cut = {
        **{d: 3.8 for d in ("2024-05-05", "2024-05-10", "2024-05-15", "2024-05-20")},
        "2024-05-25": 0.8,
        "2024-05-30": 1.2,
        "2024-06-04": 1.7,
    }
    model = _model("grassland_forage", _grass_shape)

    for as_of in ("2024-05-30", "2024-06-04"):
        outlook = _outlook(
            _field(_grass_shape, as_of, cut), GRASS, model, date.fromisoformat(as_of)
        )
        assert [event.type for event in outlook.events] == ["cut"]
        assert outlook.alert is not None and not outlook.alert.active

    # The sward then stops regrowing: held against forecasts made after the cut was
    # seen, that is a departure again.
    stuck = {**cut, "2024-06-09": 1.7, "2024-06-14": 1.6, "2024-06-19": 1.6}
    outlook = _outlook(_field(_grass_shape, "2024-06-19", stuck), GRASS, model, date(2024, 6, 19))
    assert outlook.alert is not None and outlook.alert.active
    assert outlook.alert.since is not None and outlook.alert.since > date(2024, 5, 30)


def test_a_harvest_does_not_raise_the_alert():
    # Two bare scenes inside the harvest window: the crop is off the field.
    harvest = {"2024-08-23": 0.4, "2024-08-28": 0.4}
    series = _field(_soy_shape, "2024-08-28", harvest)

    outlook = _outlook(series, SOYBEAN, _model("soybean", _soy_shape), date(2024, 8, 28))

    assert [event.type for event in outlook.events] == ["harvest"]
    assert outlook.alert is not None and not outlook.alert.active


def test_the_default_rule_is_the_one_chosen_on_the_fit_seasons():
    # Three clear scenes below the 30 % edge raise it; two do not.
    model = _model("soybean", _soy_shape)
    stall = {**STALLED, "2024-07-14": 2.5}

    two = field_outlook(_field(_soy_shape, "2024-07-09", stall), SOYBEAN, model, date(2024, 7, 9))
    three = field_outlook(
        _field(_soy_shape, "2024-07-14", stall), SOYBEAN, model, date(2024, 7, 14)
    )

    assert OutlookSettings().alert == AlertRule(edge=0.3, count=3)
    assert two.alert is not None and not two.alert.active
    assert three.alert is not None and three.alert.active
    assert three.alert.since == date(2024, 7, 4)


def test_the_alert_compares_with_forecasts_made_on_what_was_known_then():
    # The scene on 4 July dips and the next is back on the curve, so as of 9 July the
    # dip is haze and gone. The forecast made on 4 July was still anchored at it: the
    # outlook as of then must be the one a series ending on 4 July gives.
    dipped = _field(_soy_shape, "2024-07-09", {"2024-07-04": 1.0})
    struck = _field(_soy_shape, "2024-07-09", {"2024-07-04": None})
    model = _model("soybean", _soy_shape)
    series = FieldSeries(dates=dipped.dates, values=struck.values, known=dipped.values)

    then = _outlook(series, SOYBEAN, model, date(2024, 7, 4))
    now = _outlook(series, SOYBEAN, model, date(2024, 7, 9))

    ended = _outlook(
        _field(_soy_shape, "2024-07-04", {"2024-07-04": 1.0}), SOYBEAN, model, date(2024, 7, 4)
    )
    without = _outlook(struck, SOYBEAN, model, date(2024, 7, 9))
    assert np.array_equal(then.fan, ended.fan)
    assert np.array_equal(now.fan, without.fan)


@pytest.mark.parametrize("settings", [{"horizon": 2}, {"horizon": 48}, {"max_horizon": 3}])
def test_the_horizon_shown_changes_neither_the_alert_nor_the_crop_dates(settings):
    stall = {**STALLED, "2024-07-14": 2.5, "2024-07-19": 2.5, "2024-07-24": 2.5}
    model = _model("soybean", _soy_shape)
    series = _field(_soy_shape, "2024-07-24", stall)
    day = date(2024, 7, 24)

    whole = field_outlook(series, SOYBEAN, model, day)
    shown = field_outlook(series, SOYBEAN, model, day, settings=OutlookSettings(**settings))

    assert whole.alert is not None and whole.alert.active
    assert shown.alert == whole.alert
    assert [d.name for d in whole.crop_dates] == ["peak", "maturity", "harvest"]
    assert shown.crop_dates == whole.crop_dates
    steps = min(len(shown.dates), len(whole.dates))
    assert len(shown.dates) == next(iter(settings.values()))
    np.testing.assert_allclose(shown.fan[:, :steps], whole.fan[:, :steps])


def test_there_is_no_alert_before_the_first_scored_date():
    # Grassland is scored from 1 May. This sward stands still from mid-April.
    still = {d.isoformat(): 0.4 for d in _grid("2024-03-01", "2024-06-30") if d.month >= 4}
    model = _model("grassland_forage", _grass_shape)

    def alert_on(day: str) -> FieldOutlook:
        return _outlook(_field(_grass_shape, day, still), GRASS, model, date.fromisoformat(day))

    early = alert_on("2024-04-25")
    assert early.alert is None
    assert early.scored_from == date(2024, 5, 1)
    # From then on only forecasts made on or after that date can raise it, as in the
    # replay that scored it (`evaluate.first_alerts`).
    later = alert_on("2024-05-25")
    assert later.scored_from is None
    assert later.alert is not None and later.alert.active
    assert later.alert.since is not None and later.alert.since >= date(2024, 5, 1)
