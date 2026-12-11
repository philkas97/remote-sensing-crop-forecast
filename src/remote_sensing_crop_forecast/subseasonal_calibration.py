"""Statistical post-processing of sub-seasonal ensembles onto quintile probabilities.

Research module (release v2; ``docs/research/subseasonal-austria.md``). Every
quantity is put on one scale before it is
combined: the percentile a value has in the observed climatology of its week (the
100 samples of ``subseasonal.climatology``), mapped through the inverse normal CDF.
In that space the quintile bounds are fixed (``Z_BOUNDS``), the trend is a shift,
and a model's anomaly, persistence and a dry soil are all numbers of the same kind,
so one regression can weigh them against each other and say how wide the result is.

A forecast is then a normal distribution N(mu, sigma) in that space; its quintile
probabilities are the mass between the bounds.

Pure: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from remote_sensing_crop_forecast.subseasonal import CLIM_YEARS, QUANTILES

#: The quintile bounds 20/40/60/80 % in standard-normal space.
Z_BOUNDS = np.asarray(norm.ppf(QUANTILES), dtype=float)


def pit_z(x: np.ndarray | float, samples: np.ndarray) -> np.ndarray:
    """Normal score of x under the empirical distribution of ``samples``.

    Mid-rank plotting position (ties split evenly), so a value equal to the median of
    the samples maps to 0 and nothing maps to infinity: with n samples the range is
    about +-2.6 for n = 100.
    """
    s = np.sort(np.asarray(samples, dtype=float)[np.isfinite(samples)])
    n = len(s)
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if n == 0:
        return np.full(xs.shape, np.nan)
    below = np.searchsorted(s, xs, side="left")
    upto = np.searchsorted(s, xs, side="right")
    p = (below + 0.5 * (upto - below) + 0.5) / (n + 1)
    out = norm.ppf(p)
    out[~np.isfinite(xs)] = np.nan
    return np.asarray(out, dtype=float)


def gaussian_probabilities(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Quintile probabilities of N(mu, sigma) in normal-score space: (n,) -> (n, 5)."""
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), mu.shape)
    cdf = norm.cdf((Z_BOUNDS[None, :] - mu[:, None]) / sigma[:, None])
    edges = np.concatenate([np.zeros((len(mu), 1)), cdf, np.ones((len(mu), 1))], axis=1)
    return np.asarray(np.diff(edges, axis=1), dtype=float)


def rps_rows(forecast: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Ranked probability score per row: (n, 5) x (n, 5) -> (n,)."""
    diff = np.cumsum(forecast, axis=1) - np.cumsum(observed, axis=1)
    return np.asarray(np.sum(diff**2, axis=1), dtype=float)


def rolling_window(daily: pd.Series, days: int, operation: str) -> pd.Series:
    """Sum or mean of the ``days`` days *before* each date (NaN if any is missing)."""
    rolled = daily.rolling(days, min_periods=days)
    out = rolled.sum() if operation == "sum" else rolled.mean()
    return out.shift(1)


def window_anomaly(rolled: pd.Series, end: pd.Timestamp) -> float:
    """Standardised anomaly of a ``rolling_window`` value at ``end``.

    Against the same calendar window in each of the CLIM_YEARS years before; NaN if the
    window or fewer than half the reference years are incomplete. Used for what the
    observations say at the start of a forecast: last week's and last month's warmth,
    the last two months' water balance (a soil-moisture proxy).
    """
    x = rolled.get(end, np.nan)
    stops = pd.DatetimeIndex([end - pd.DateOffset(years=j) for j in range(1, CLIM_YEARS + 1)])
    ref = rolled.reindex(stops).to_numpy(dtype=float)
    ref = ref[np.isfinite(ref)]
    if not np.isfinite(x) or len(ref) < CLIM_YEARS // 2 or ref.std(ddof=1) == 0:
        return float("nan")
    return float((x - ref.mean()) / ref.std(ddof=1))


@dataclass(frozen=True)
class GaussianRegression:
    """mu = X beta, log sigma = S gamma, fitted by maximum likelihood (EMOS-style).

    With S a column of ones (the default) sigma is one number; give S the ensemble's
    spread to let a confident ensemble narrow the forecast. A small ridge on beta
    (not on the intercept, the first column) keeps eleven years of Thursdays from
    chasing noise.
    """

    beta: np.ndarray
    gamma: np.ndarray
    n: int

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        S: np.ndarray | None = None,
        ridge: float = 1.0,
    ) -> GaussianRegression:
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        S = np.ones((len(y), 1)) if S is None else S
        ok &= np.isfinite(S).all(axis=1)
        X, y, S = X[ok], y[ok], S[ok]
        p = X.shape[1]
        penalty = np.eye(p) * ridge
        penalty[0, 0] = 0.0
        beta = np.linalg.solve(X.T @ X + penalty, X.T @ y)
        resid = y - X @ beta
        gamma0 = np.zeros(S.shape[1])
        gamma0[0] = np.log(max(float(np.std(resid)), 1e-3))
        if S.shape[1] == 1:
            return cls(beta=beta, gamma=gamma0, n=len(y))

        def nll(theta: np.ndarray) -> float:
            b, g = theta[:p], theta[p:]
            log_sigma = np.clip(S @ g, -5.0, 3.0)
            r = (y - X @ b) / np.exp(log_sigma)
            return float(np.sum(log_sigma + 0.5 * r**2) + 0.5 * ridge * np.sum(b[1:] ** 2))

        res = minimize(nll, np.concatenate([beta, gamma0]), method="L-BFGS-B")
        return cls(beta=res.x[:p], gamma=res.x[p:], n=len(y))

    def predict(self, X: np.ndarray, S: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        S = np.ones((len(X), 1)) if S is None else S
        return X @ self.beta, np.exp(np.clip(S @ self.gamma, -5.0, 3.0))


__all__ = [
    "Z_BOUNDS",
    "GaussianRegression",
    "gaussian_probabilities",
    "pit_z",
    "rolling_window",
    "rps_rows",
    "window_anomaly",
]
