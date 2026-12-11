import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast.sources.subseasonal import parse


def test_lead_weeks_match_the_quest_windows() -> None:
    init = pd.Timestamp("2026-11-12")  # Thursday; Quest window 1 starts 30 Nov
    assert ss.week_start(init, 3) == pd.Timestamp("2026-11-30")
    assert ss.week_start(init, 4) == pd.Timestamp("2026-12-07")
    assert ss.week_start(init, 1).dayofweek == 0


def test_weekly_covers_the_seven_days_from_each_date() -> None:
    daily = pd.Series(np.arange(10.0), index=pd.date_range("2020-01-01", periods=10))
    assert ss.weekly(daily, "sum").iloc[0] == 21.0
    assert ss.weekly(daily, "mean").iloc[3] == 6.0
    assert np.isnan(ss.weekly(daily, "mean").iloc[4])


def test_climatology_takes_100_weeks_from_the_previous_20_years() -> None:
    dates, years = ss.climatology_dates(pd.Timestamp("2020-03-02"))
    assert len(dates) == 100 and years.min() == 2000 and years.max() == 2019


def test_probabilities_and_categories_agree_on_ties() -> None:
    q = np.array([0.0, 0.0, 1.0, 2.0])
    assert list(ss.categorize(0.0, q)) == [0, 0, 1, 0, 0]
    assert list(ss.probabilities(np.array([0.0, 0.0, 2.0, -1.0]), q)) == [0.25, 0, 0.5, 0, 0.25]
    assert np.isnan(ss.categorize(0.0, np.zeros(4))).all()


def test_rps_of_uniform_against_the_middle_quintile() -> None:
    obs = np.array([0, 0, 1, 0, 0.0])
    assert np.isclose(ss.rps(ss.UNIFORM, obs), 0.2**2 + 0.4**2 + 0.4**2 + 0.2**2)
    assert ss.rps(obs, obs) == 0.0


def test_persistence_recovers_a_known_damping() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 0.5 * x + rng.normal(scale=0.5, size=500)
    fit = ss.Persistence.fit(x, y)
    assert abs(fit.alpha - 0.5) < 0.05 and 0.6 < fit.spread < 0.8


def test_recentre_keeps_spread() -> None:
    assert list(ss.recentre(np.array([0.0, 2.0, 4.0]), 1.0)) == [-1.0, 1.0, 3.0]


def test_scaled_climatology_is_uniform_at_a_nil_anomaly() -> None:
    rng = np.random.default_rng(2)
    samples = rng.gamma(0.7, 8.0, size=100)
    q = ss.bounds(samples)
    assert np.allclose(ss.probabilities(ss.scale_climatology(samples, 0.0), q), 0.2)
    wetter = ss.probabilities(ss.scale_climatology(samples, 5.0), q)
    assert wetter[4] > 0.2 and wetter[0] < 0.2


def test_ec46_plain_name_is_the_control_member() -> None:
    days = ["2026-12-02", "2026-12-03"]
    daily = {"time": days}
    for name in ("temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
                 "precipitation_sum", "et0_fao_evapotranspiration"):  # fmt: skip
        daily[name] = [1.0, 2.0]
        for i in range(1, 51):
            daily[f"{name}_member{i:02d}"] = [float(i), None]
    weekly = {
        "time": ["2026-11-30"],
        "temperature_2m_anomaly": [0.5],
        "precipitation_anomaly": [None],
    }
    run = parse({"daily": daily}, {"weekly": weekly}, pd.Timestamp("2026-12-02").date())
    assert run.members["temperature_2m_mean"].shape == (51, 2)
    assert run.members["temperature_2m_mean"][0, 0] == 1.0  # control first
    assert np.isnan(run.members["precipitation_sum"][5, 1])
    assert np.isnan(run.anomalies["precipitation_anomaly"][0])


def test_annual_slope_reads_the_trend_of_yearly_means() -> None:
    index = pd.date_range("2000-01-01", "2020-12-31", freq="D")
    weeks = pd.Series(0.05 * (index.year - 2000).to_numpy(dtype=float), index=index)
    assert np.isclose(ss.annual_slope(weeks, 2020), 0.05)
    shifted = ss.trend_samples(np.zeros(3), np.array([2010.0, 2015.0, 2019.0]), 2020, 0.05)
    assert np.allclose(shifted, [0.5, 0.25, 0.05])


def test_annual_slope_window_sets_the_years_it_reads() -> None:
    # flat until 2000, then 0.1 per year: 20 years see only the rise, 40 the bend too
    index = pd.date_range("1970-01-01", "2020-12-31", freq="D")
    years = index.year.to_numpy(dtype=float)
    weeks = pd.Series(0.1 * np.clip(years - 2000, 0, None), index=index)
    assert np.isclose(ss.annual_slope(weeks, 2020), 0.1)
    assert 0.0 < ss.annual_slope(weeks, 2020, window=40) < 0.1
    assert ss.annual_slope(weeks, 1985, window=40) == 0.0  # 15 of 40 years: no slope


def test_member_weeks_take_days_4_to_10_for_lead_one() -> None:
    daily = np.tile(np.arange(46.0), (3, 1))
    assert list(ss.member_weeks(daily, 1, "mean")) == [7.0] * 3  # mean of days 4..10
    assert ss.member_weeks(daily, 6, "sum")[0] == sum(range(39, 46))


def test_bias_correction_moves_to_the_observed_climate() -> None:
    members = np.array([10.0, 12.0, 14.0])
    shifted = ss.bias_corrected(members, model_mean=11.0, obs_mean=9.0, multiplicative=False)
    assert list(shifted) == [8.0, 10.0, 12.0]
    widened = ss.bias_corrected(members, 11.0, 9.0, False, inflation=2.0)
    assert list(widened) == [6.0, 10.0, 14.0]
    assert list(ss.bias_corrected(np.array([2.0, 4.0]), 4.0, 2.0, True)) == [1.0, 2.0]


def test_nearest_cell() -> None:
    lat, lon = np.array([49.5, 48.0, 46.5]), np.arange(9.0, 18.1, 1.5)
    assert ss.nearest_cell(lat, lon, 48.25, 16.6) == (1, 5)
