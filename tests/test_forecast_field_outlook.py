"""The field outlook: one entry point for everything said about a field on a date.

A series goes in, a fan and the calendar median come out. The expected fans in
`fixtures/field_outlook_v2_api.json` are what `/api/forecast` returned on its own test
cases before the field outlook existed (v2), so the outlook is held to the published
behaviour, not to itself.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
from remote_sensing_crop_forecast.forecast.field_outlook import (
    FieldSeries,
    OutlookSettings,
    field_outlook,
)
from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

V2_API = json.loads((Path(__file__).parent / "fixtures" / "field_outlook_v2_api.json").read_text())


def _wheat_model(first_month: str = "10-01", *, correction: float | None = None) -> CropSeasonModel:
    """The winter-wheat stub of the API tests: nine curves over three seasons.

    `first_month="03-01"` gives the summer-only calendar, NaN in autumn."""
    curves = []
    for year in (2020, 2021, 2023):
        start = f"{year - 1}-{first_month}" if first_month == "10-01" else f"{year}-{first_month}"
        index = pd.date_range(start, f"{year}-08-31", freq="5D")
        doy = index.dayofyear.to_numpy(dtype=float)
        shape = np.clip(np.sin(np.pi * (doy - 60) / 140), 0, None) * ((doy > 60) & (doy < 200))
        for level in (4.0, 5.0, 6.0):
            curves.append(pd.Series(0.3 + level * shape, index=index))
    profile = CropProfile(
        crop="winter_wheat",
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    model = CropSeasonModel({"winter_wheat": profile})
    if correction is not None:
        model.correction = TreeEnsemble(baseline=correction, trees=[])
    return model


class _ZeroTirex:
    """Stands in for TiRex-2: forecasts zero everywhere, with the right shape."""

    def predict_batch(self, windows):
        return [np.zeros((1, 9, w.horizon)) for w in windows]


def _series(dates: list[str], values: list[float | None]) -> FieldSeries:
    return FieldSeries(dates=[date.fromisoformat(d) for d in dates], values=values)


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in values]


def _assert_same_fan(outlook, expected: dict) -> None:
    assert [d.isoformat() for d in outlook.dates] == expected["dates"]
    assert _rounded(outlook.median) == expected["median"]
    assert _rounded(outlook.lower) == expected["lower"]
    assert _rounded(outlook.upper) == expected["upper"]
    assert _rounded(outlook.calendar_median) == expected["calendar_median"]


def test_the_calendar_forecast_is_the_fan_the_v2_api_returned():
    case = V2_API["calendar_without_tirex"]
    request = case["request"]

    outlook = field_outlook(
        _series(request["dates"], request["values"]),
        snar_code="138",
        model=_wheat_model(),
        as_of=date(2024, 4, 26),
    )

    _assert_same_fan(outlook, case["response"])
    assert not outlook.corrected
    assert outlook.events == ()
    assert outlook.alert is not None  # filled since T9; the fan is what is held here
    # Winter wheat gets its three dates (T8), read off the same fan.
    assert [d.name for d in outlook.crop_dates] == ["peak", "maturity", "harvest"]


def test_the_corrected_forecast_is_the_fan_the_v2_api_returned():
    case = V2_API["correction_with_history"]
    request = case["request"]

    outlook = field_outlook(
        _series(request["dates"], request["values"]),
        snar_code="138",
        model=_wheat_model(correction=0.3),
        as_of=date.fromisoformat(request["dates"][-1]),
        crop_history={int(y): code for y, code in request["crop_history"].items()},
        settings=OutlookSettings(horizon=request["horizon"]),
        tirex=_ZeroTirex(),
    )

    _assert_same_fan(outlook, case["response"])
    assert outlook.corrected
    assert outlook.memory_seasons == case["response"]["memory_seasons"] == 1


def test_mid_season_it_forecasts_from_the_as_of_date_with_what_was_seen_by_then():
    # The v2 API hindcast this finished season from 15 May: the same fan comes out of
    # the whole season's series with 15 May as the as-of date.
    case = V2_API["hindcast_of_a_finished_season"]
    request = case["request"]
    as_of = date.fromisoformat(case["response"]["hindcast_from"])
    model = _wheat_model("03-01")

    outlook = field_outlook(_series(request["dates"], request["values"]), "138", model, as_of)

    _assert_same_fan(outlook, case["response"])
    assert outlook.as_of == as_of and outlook.dates[0] == date(2024, 5, 20)
    # What came after the as-of date does not move the forecast.
    later = [
        v if d <= "2024-05-15" else 9.0
        for d, v in zip(request["dates"], request["values"], strict=True)
    ]
    replay = field_outlook(_series(request["dates"], later), "138", model, as_of)
    np.testing.assert_array_equal(replay.fan, outlook.fan)


def test_on_a_cloudy_stretch_it_forecasts_from_the_as_of_date_anchored_at_the_last_scene():
    # Clear scenes until 26 April, then three weeks of cloud. The forecast is made on
    # 16 May, so its steps start after it, but without a new scene the field's last
    # departure from the calendar is the one of 26 April: on the shared dates the
    # anchored calendar gives what it gave on 26 April.
    april = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
    series = _series(april, [2.0, 2.4, None, 3.1, 3.5, 3.9])
    model = _wheat_model()

    cloudy = field_outlook(series, "138", model, as_of=date(2024, 5, 16))
    clear = field_outlook(series, "138", model, as_of=date(2024, 4, 26))

    assert cloudy.dates[0] == date(2024, 5, 21)
    assert cloudy.dates[-1] >= date(2024, 7, 31) > cloudy.dates[-2]
    shared = len(cloudy.dates)
    assert clear.dates[-shared:] == cloudy.dates
    np.testing.assert_allclose(cloudy.fan, clear.fan[:, -shared:])


def test_an_as_of_date_before_the_series_is_refused():
    series = _series(["2024-04-01", "2024-04-06"], [2.0, 2.4])
    with pytest.raises(ValueError, match="before the series starts"):
        field_outlook(series, "138", _wheat_model(), as_of=date(2024, 3, 1))
