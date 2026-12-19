"""Crop dates in the field outlook: peak, maturity and harvest with a 10-90 % range.

Synthetic series through `field_outlook`, the one entry point (ADR-0015). The soybean
calendar is fitted from known curves (levels 3, 4 and 5 on a sine canopy between day
140 and 255), so its dates are known by construction: the median curve (level 4,
LAI 4.3 at its top) peaks on day 197-198 (15 July in 2024), falls below half its peak
(2.15) on day 238 (25 August) and below the collapse level (bare 0.3 plus 35 % of the
amplitude, 1.7) on day 242 (29 August).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.crop_dates import crop_dates_as_of
from remote_sensing_crop_forecast.forecast.field_outlook import (
    FieldSeries,
    OutlookSettings,
    field_outlook,
)
from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

SOYBEAN = "308"
SUGAR_BEET = "651"
WHEAT = "138"
GRASS = "701"
YEARS = (2019, 2020, 2021, 2022, 2023)


def _soy_shape(day: date | pd.DatetimeIndex) -> np.ndarray:
    doy = np.asarray(pd.DatetimeIndex([day] if isinstance(day, date) else day).dayofyear, float)
    return np.clip(np.sin(np.pi * (doy - 140) / 115), 0, None) * ((doy > 140) & (doy < 255))


def _wheat_shape(day: date | pd.DatetimeIndex) -> np.ndarray:
    """Green from March to mid-July, at its top on day 130 (10 May in 2024)."""
    doy = np.asarray(pd.DatetimeIndex([day] if isinstance(day, date) else day).dayofyear, float)
    return np.clip(np.sin(np.pi * (doy - 60) / 140), 0, None) * ((doy > 60) & (doy < 200))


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


def _dates(outlook) -> dict:
    return {crop_date.name: crop_date for crop_date in outlook.crop_dates}


def _near(day: date, expected: str, days: int = 5) -> bool:
    return abs((day - date.fromisoformat(expected)).days) <= days


def test_a_soybean_field_on_its_usual_curve_gets_peak_maturity_and_harvest():
    series = _field(_soy_shape, "2024-03-01", "2024-05-05")

    outlook = field_outlook(series, SOYBEAN, _model("soybean", _soy_shape), date(2024, 5, 5))

    dates = _dates(outlook)
    assert list(dates) == ["peak", "maturity", "harvest"]
    # The top is flat (within 1 % for ten days) and the grid has 5-day steps.
    assert _near(dates["peak"].expected, "2024-07-15", days=7)
    assert _near(dates["maturity"].expected, "2024-08-25")
    assert _near(dates["harvest"].expected, "2024-08-29")
    for crop_date in dates.values():
        assert crop_date.earliest <= crop_date.expected <= crop_date.latest
    # The band is wide (levels 3 to 5): a lower canopy falls below half the expected
    # peak earlier, a taller one later.
    assert dates["maturity"].earliest < dates["maturity"].latest


def test_grassland_gets_no_crop_dates_and_sugar_beet_the_peak_only():
    grass = _field(_grass_shape, "2024-03-01", "2024-05-05")
    beet = _field(_soy_shape, "2024-03-01", "2024-05-05")

    grass_outlook = field_outlook(
        grass, GRASS, _model("grassland_forage", _grass_shape), date(2024, 5, 5)
    )
    beet_outlook = field_outlook(
        beet, SUGAR_BEET, _model("sugar_beet", _soy_shape), date(2024, 5, 5)
    )

    assert grass_outlook.crop_dates == ()
    assert list(_dates(beet_outlook)) == ["peak"]


def test_a_peak_already_seen_is_the_fields_own_and_maturity_is_still_forecast():
    # This field peaked early and high: LAI 6.0 on 24 June, then back on its curve.
    series = _field(
        _soy_shape,
        "2024-03-01",
        "2024-08-08",
        {"2024-06-19": 5.8, "2024-06-24": 6.0, "2024-06-29": 5.9},
    )

    outlook = field_outlook(series, SOYBEAN, _model("soybean", _soy_shape), date(2024, 8, 8))

    dates = _dates(outlook)
    peak = dates["peak"]
    assert peak.expected == peak.earliest == peak.latest == date(2024, 6, 24)
    # Half of the field's own peak (3.0) comes a week before half the calendar's.
    assert date(2024, 8, 8) < dates["maturity"].expected < date(2024, 8, 25)


def test_after_the_harvest_its_date_is_the_events_and_the_season_is_read_off_the_field():
    # Harvested on 2 September, seen bare again on 7 September.
    series = _field(_soy_shape, "2024-03-01", "2024-09-07", {"2024-09-02": 0.4, "2024-09-07": 0.4})

    outlook = field_outlook(series, SOYBEAN, _model("soybean", _soy_shape), date(2024, 9, 7))

    assert outlook.dates == ()
    dates = _dates(outlook)
    assert dates["harvest"].expected == dates["harvest"].latest == date(2024, 9, 2)
    assert _near(dates["peak"].expected, "2024-07-15", days=7)
    assert dates["peak"].earliest == dates["peak"].latest == dates["peak"].expected
    # Below half the peak (2.15) on 28 August: LAI 1.8 on the field's own curve.
    assert dates["maturity"].expected == date(2024, 8, 28)


def test_a_winter_crops_autumn_canopy_is_not_its_peak():
    # A lush autumn stand (LAI 5.5 through November) above its spring canopy (4.3):
    # the crop's peak is the one in the harvest year.
    autumn = {d.isoformat(): 5.5 for d in _grid("2023-11-01", "2023-11-30")}
    series = _field(_wheat_shape, "2023-10-02", "2024-04-19", autumn)

    outlook = field_outlook(series, WHEAT, _model("winter_wheat", _wheat_shape), date(2024, 4, 19))

    assert _near(_dates(outlook)["peak"].expected, "2024-05-10", days=7)


@pytest.mark.parametrize(
    ("as_of", "overrides", "events"),
    [
        ("2024-07-04", {}, []),
        # A failed stand that comes up again: flagged, and nothing restarts (T17).
        (
            "2024-07-14",
            {"2024-06-24": 0.3, "2024-06-29": 0.3, "2024-07-04": 0.4},
            ["resowing"],
        ),
        ("2024-09-07", {"2024-09-02": 0.4, "2024-09-07": 0.4}, ["harvest"]),
    ],
)
def test_a_backtest_holding_the_fan_reads_the_dates_the_outlook_gives(as_of, overrides, events):
    """The crop dates of 25 000 windows are read off fans forecast in batches (T16). That
    stands for the outlook only if the two read the same dates, events included."""
    series = _field(_soy_shape, "2024-03-01", as_of, overrides)
    model = _model("soybean", _soy_shape)
    day = date.fromisoformat(as_of)

    outlook = field_outlook(series, SOYBEAN, model, day)
    as_v2 = field_outlook(
        series, SOYBEAN, model, day, settings=OutlookSettings(act_on_events=False)
    )
    values = np.array([np.nan if v is None else v for v in series.values])

    assert [event.type for event in outlook.events] == events
    assert outlook.crop_dates == crop_dates_as_of(
        series.dates, values, model.profiles["soybean"], as_v2.dates, as_v2.fan
    )
    assert len(outlook.crop_dates) == 3
