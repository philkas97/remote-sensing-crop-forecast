"""The EC46 outlook as correction features (v2, T5): run choice, anomalies, the grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from remote_sensing_crop_forecast.forecast.outlook import OutlookTable

LAT = np.array([49.5, 48.0, 46.5])
LON = np.array([15.0, 16.5])


def _table(years=(2019, 2020, 2021), warm_year=2021, warm=3.0) -> OutlookTable:
    """Thursday runs in May; tm is 15 degC everywhere, `warm` degrees more in `warm_year`.

    Rain is 2 mm a day, the spread 1 K. The east column (16.5 E) is 1 degC warmer.
    """
    inits = []
    for year in years:
        inits += [d for d in pd.date_range(f"{year}-05-01", f"{year}-05-31") if d.weekday() == 3]
    n = len(inits)
    tm = np.full((n, 46, 3, 2), 15.0)
    tm[..., 1] += 1.0
    for i, init in enumerate(inits):
        if init.year == warm_year:
            tm[i] += warm
    return OutlookTable(
        inits=pd.DatetimeIndex(inits),
        latitude=LAT,
        longitude=LON,
        tm=tm,
        tm_sd=np.ones_like(tm),
        rr=np.full_like(tm, 2.0),
    )


def test_the_run_is_the_latest_at_or_before_the_origin_within_a_week():
    table = _table()
    assert table.run_for(pd.Timestamp("2021-05-15")) == pd.Timestamp("2021-05-13")
    assert table.run_for(pd.Timestamp("2021-05-13")) == pd.Timestamp("2021-05-13")
    assert table.run_for(pd.Timestamp("2021-04-20")) is None  # no run within 7 days


def test_the_anomaly_is_against_the_other_years_only():
    table = _table()
    steps = pd.date_range("2021-05-20", periods=3, freq="5D")
    features = table.features(48.0, 15.0, pd.Timestamp("2021-05-15"), steps)
    # 2021 is 3 K warmer than 2019 and 2020, its own year left out of the climate
    assert np.allclose(features["fc_tm_anom"], 3.0)
    assert np.allclose(features["fc_rr_anom"], 0.0)
    assert np.allclose(features["fc_tm_sd"], 1.0)


def test_a_normal_year_has_a_small_anomaly():
    features = _table().features(
        48.0, 15.0, pd.Timestamp("2019-05-15"), pd.date_range("2019-05-20", periods=2, freq="5D")
    )
    # against 2020 (normal) and 2021 (+3): -1.5
    assert np.allclose(features["fc_tm_anom"], -1.5)


def test_steps_past_the_forecast_keep_the_covered_days_and_say_so():
    table = _table()
    origin = pd.Timestamp("2021-05-13")
    steps = pd.DatetimeIndex([origin + pd.Timedelta(days=d) for d in (10, 45, 60)])
    features = table.features(48.0, 15.0, origin, steps)
    assert np.allclose(features["fc_cover"], [1.0, 1.0, 45 / 60])
    assert np.isfinite(features["fc_tm_anom"]).all()


def test_the_site_value_is_interpolated_between_cells():
    table = _table(years=(2021,), warm=0.0)
    raw = table.site_series(48.0, 15.75, pd.Timestamp("2021-05-13"))
    assert raw is not None
    assert np.allclose(raw["tm"], 15.5)  # halfway between 15 and 16


def test_without_a_run_every_feature_is_nan():
    features = _table().features(
        48.0, 15.0, pd.Timestamp("2018-05-15"), pd.date_range("2018-05-20", periods=2, freq="5D")
    )
    assert all(np.isnan(v).all() for v in features.values())


def test_a_site_outside_the_grid_is_nan():
    features = _table().features(
        52.0, 15.0, pd.Timestamp("2021-05-15"), pd.date_range("2021-05-20", periods=2, freq="5D")
    )
    assert np.isnan(features["fc_tm_anom"]).all()


def test_the_table_round_trips(tmp_path):
    table = _table()
    table.save(tmp_path / "t.npz")
    loaded = OutlookTable.load(tmp_path / "t.npz")
    assert (loaded.inits == table.inits).all()
    assert np.allclose(loaded.tm, table.tm)


def test_a_table_with_mismatched_shapes_is_refused():
    table = _table()
    with pytest.raises(ValueError, match="shape"):
        OutlookTable(table.inits, LAT, LON, table.tm, table.tm_sd[:1], table.rr)


def test_a_shorter_run_counts_only_its_days_and_does_not_spoil_the_climate():
    table = _table()
    short = table.inits.year == 2019
    table.tm[short, 32:] = np.nan
    table.rr[short, 32:] = np.nan
    table.tm_sd[short, 32:] = np.nan
    table._climate.clear()
    origin = pd.Timestamp("2021-05-13")
    late = table.features(48.0, 15.0, origin, pd.DatetimeIndex([origin + pd.Timedelta(days=40)]))
    assert np.allclose(late["fc_tm_anom"], 3.0)  # 2020 alone covers days 32-45

    origin = pd.Timestamp("2019-05-16")
    own = table.features(48.0, 15.0, origin, pd.DatetimeIndex([origin + pd.Timedelta(days=40)]))
    assert np.allclose(own["fc_cover"], 31 / 40)
