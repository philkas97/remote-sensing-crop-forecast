from __future__ import annotations

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.subseasonal_calibration import (
    Z_BOUNDS,
    GaussianRegression,
    gaussian_probabilities,
    pit_z,
    rolling_window,
    rps_rows,
    window_anomaly,
)


def test_pit_z_is_zero_at_the_median_and_finite_outside_the_samples() -> None:
    samples = np.arange(100.0)
    z = pit_z(np.array([49.5, -10.0, 1000.0, np.nan]), samples)
    assert abs(z[0]) < 1e-12
    assert np.isfinite(z[:3]).all() and z[1] < -2 and z[2] > 2
    assert np.isnan(z[3])


def test_pit_z_quintiles_match_the_fixed_bounds() -> None:
    samples = np.random.default_rng(0).normal(size=100)
    q = np.quantile(samples, [0.2, 0.4, 0.6, 0.8])
    assert np.allclose(pit_z(q, samples), Z_BOUNDS, atol=0.05)


def test_standard_normal_gives_climatological_probabilities() -> None:
    p = gaussian_probabilities(np.zeros(3), np.ones(3))
    assert np.allclose(p, 0.2)
    shifted = gaussian_probabilities(np.array([1.0]), np.array([0.5]))[0]
    assert shifted[4] > 0.4 and shifted[0] < 0.01 and np.isclose(shifted.sum(), 1.0)


def test_rps_rows_is_zero_for_a_perfect_forecast() -> None:
    obs = np.eye(5)
    assert np.allclose(rps_rows(obs, obs), 0.0)
    # uniform vs an outer quintile: 0.8^2 + 0.6^2 + 0.4^2 + 0.2^2
    assert np.allclose(rps_rows(np.full((5, 5), 0.2), obs)[[0, 4]], 1.2)


def test_window_anomaly_sees_a_warm_month() -> None:
    days = pd.date_range("1990-01-01", "2020-12-31")
    rng = np.random.default_rng(1)
    series = pd.Series(rng.normal(size=len(days)), index=days)
    series.loc["2020-06-01":"2020-06-30"] += 5.0
    rolled = rolling_window(series, 30, "mean")
    assert window_anomaly(rolled, pd.Timestamp("2020-07-01")) > 10
    assert abs(window_anomaly(rolled, pd.Timestamp("2019-07-01"))) < 4
    # the window ends the day before: June 2nd..July 1st is no longer all June
    assert window_anomaly(rolled, pd.Timestamp("2020-07-02")) < window_anomaly(
        rolled, pd.Timestamp("2020-07-01")
    )


def test_regression_recovers_a_signal_and_its_noise() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=4000)
    y = 0.3 + 0.6 * x + rng.normal(scale=0.5, size=4000)
    X = np.column_stack([np.ones_like(x), x])
    model = GaussianRegression.fit(X, y, ridge=0.0)
    _, sigma = model.predict(X)
    assert np.allclose(model.beta, [0.3, 0.6], atol=0.05)
    assert np.allclose(sigma, 0.5, atol=0.03)


def test_regression_narrows_with_a_confident_spread() -> None:
    rng = np.random.default_rng(3)
    spread = rng.uniform(0.2, 1.0, size=6000)
    y = rng.normal(scale=spread)
    X = np.ones((len(y), 1))
    S = np.column_stack([np.ones_like(spread), np.log(spread)])
    model = GaussianRegression.fit(X, y, S=S, ridge=0.0)
    _, sigma = model.predict(X[:2], S[np.argsort(spread)[[0, -1]]])
    assert sigma[0] < 0.4 and sigma[1] > 0.8
