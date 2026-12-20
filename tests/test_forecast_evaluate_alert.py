"""The departure alert in the backtest harness: replayed on stored fans, scored per
field-season against the seasons that ended in the lowest tenth of their crop."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.departure import AlertRule
from remote_sensing_crop_forecast.forecast.evaluate import (
    alert_scores,
    departure_truth,
    first_alerts,
)
from remote_sensing_crop_forecast.forecast.season_model import CropProfile


def _soy_profile() -> CropProfile:
    curves = []
    for year in (2019, 2020, 2021):
        index = pd.date_range(f"{year}-01-01", f"{year}-10-31", freq="5D")
        doy = index.dayofyear.to_numpy(dtype=float)
        shape = np.clip(np.sin(np.pi * (doy - 140) / 115), 0, None) * ((doy > 140) & (doy < 255))
        for level in (3.0, 4.0, 5.0):
            curves.append(pd.Series(0.3 + level * shape, index=index))
    return CropProfile("soybean", SeasonalClimatology.fit({"lai": curves}), 20.0)


def test_the_alert_is_replayed_on_stored_fans_and_dated_when_first_raised():
    # A soybean field at LAI 4 from June, low (2.0) from 5 July. Every stored forecast
    # puts its band edge at 3.0, so the first low scene is below it at once.
    dates = [date(2024, 1, 1) + timedelta(days=5 * i) for i in range(60)]
    values = np.array([4.0 if date(2024, 6, 1) <= d < date(2024, 7, 5) else np.nan for d in dates])
    values[[i for i, d in enumerate(dates) if d >= date(2024, 7, 5)]] = 2.0
    edges = {t: {0.1: {d: 3.0 for d in dates if d > t}} for t in dates if t >= date(2024, 5, 27)}
    one, two = AlertRule(edge=0.1, count=1), AlertRule(edge=0.1, count=2)

    raised = first_alerts(dates, values, edges, _soy_profile(), [one, two])

    low = [d for d in dates if d >= date(2024, 7, 5)]
    assert raised == {one: low[0], two: low[1]}
    # No stored forecast before the scene, no alert.
    assert first_alerts(dates, values, {}, _soy_profile(), [two]) == {two: None}


def test_the_replay_reads_a_dip_before_the_scene_that_explains_it():
    # One scene at LAI 1.5 between scenes at 4.0: the whole record strikes it as haze.
    # On its own day nothing followed it yet, so a rule of one scene is raised then; on
    # the day after it, the dip is gone.
    dates = [date(2024, 1, 1) + timedelta(days=5 * i) for i in range(45)]
    known = np.array([4.0 if d >= date(2024, 6, 1) else np.nan for d in dates])
    dip = next(i for i, d in enumerate(dates) if d >= date(2024, 7, 1))
    known[dip] = 1.5
    record = known.copy()
    record[dip] = np.nan
    edges = {t: {0.1: {d: 3.0 for d in dates if d > t}} for t in dates if t >= date(2024, 5, 27)}
    one, two = AlertRule(edge=0.1, count=1), AlertRule(edge=0.1, count=2)

    raised = first_alerts(dates, record, edges, _soy_profile(), [one, two], known=known)

    assert raised == {one: dates[dip], two: None}


def test_the_truth_is_the_lowest_tenth_of_the_crops_fit_seasons():
    # Wheat's fit seasons sum to 1 ... 10: the 10th percentile is 1.9. Maize's to
    # 11 ... 20: 11.9. The cut is set on the fit seasons and applied to the test ones.
    frame = pd.DataFrame(
        {
            "crop": ["wheat"] * 12 + ["maize"] * 11,
            "season": [2019] * 10 + [2024, 2024] + [2019] * 10 + [2024],
            "lai_sum": [*range(1, 11), 1.5, 2.5, *range(11, 21), 11.5],
        }
    )

    bad = departure_truth(frame, fit_years=[2019])

    assert bad.tolist() == ([True] + [False] * 9 + [True, False] + [True] + [False] * 9 + [True])


def test_precision_recall_and_lead_time_per_field_season():
    # Three bad seasons, two of them alerted 30 and 60 days before the season end;
    # one good season alerted too, two not.
    end = date(2024, 7, 31)
    frame = pd.DataFrame(
        {
            "bad": [True, True, True, False, False, False],
            "raised": [date(2024, 7, 1), date(2024, 6, 1), None, date(2024, 7, 20), None, None],
            "season_end": [end] * 6,
        }
    )

    scores = alert_scores(frame)

    assert scores["field_seasons"] == 6 and scores["bad"] == 3 and scores["alerts"] == 3
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["lead_days"] == pytest.approx(45.0)
    for name in ("precision", "recall", "lead_days"):
        assert scores[f"{name}_lo"] <= scores[name] <= scores[f"{name}_hi"]
