"""Weekly outlooks for Austrian farming regions, scored the way the AI Weather Quest is.

Research module (release v2; ``docs/research/subseasonal-austria.md``). The Quest
scores weekly means as five climatological
quintiles with the ranked probability skill score; doing the same here means an
Austrian number can be read next to a Quest leaderboard number. The rules are the
Quest's (read from ECMWF's ``AI-WQ-package`` 3.34, 2026-12-02):

- Weeks run Monday to Sunday. From a Thursday initialisation, lead week k starts
  ``4 + 7 (k - 1)`` days later; the Quest scores k = 3 (days 19-25) and k = 4 (26-32).
- The climatology of a week starting on d is the 100 weekly values starting at
  d - j years + {-4, -2, 0, 2, 4} days, j = 1..20; its 20/40/60/80 % quantiles are the
  quintile bounds. A value equal to a bound goes up.
- RPS against the uniform 0.2 forecast; RPSS = 1 - sum(RPS) / sum(RPS_clim).

The truth here is SPARTACUS at a point (1 km), not ERA5 on a 1.5 degree grid: that is
the scale a farm decision lives on, and the scale the crop forecaster's weather comes
from.

Pure: no I/O. Fetching is in ``sources/``, scoring loops in ``scripts/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

#: Farming regions as one representative SPARTACUS point each (lat, lon). Chosen for
#: arable land, spread over the climates the crop project's sites come from.
REGIONS: dict[str, tuple[float, float]] = {
    "Marchfeld": (48.25, 16.60),
    "Weinviertel": (48.60, 16.40),
    "Nordburgenland": (47.95, 16.90),
    "Südoststeiermark": (46.90, 15.80),
    "Traun-Enns-Platte": (48.15, 14.30),
    "Mostviertel": (48.10, 15.10),
    "Waldviertel": (48.60, 15.20),
    "Innviertel": (48.25, 13.40),
    "Klagenfurter Becken": (46.65, 14.40),
}

#: Weekly target -> how seven days become one value.
OPERATION: dict[str, str] = {"tm": "mean", "rr": "sum", "cwb": "sum"}
LEAD_WEEKS = (1, 2, 3, 4, 5, 6)
CLIM_YEARS = 20
CLIM_OFFSETS = (-4, -2, 0, 2, 4)
QUANTILES = (0.2, 0.4, 0.6, 0.8)
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}  # fmt: skip


def week_start(init: pd.Timestamp, lead: int) -> pd.Timestamp:
    """Monday of lead week ``lead`` after a Thursday initialisation."""
    return init + pd.Timedelta(days=4 + 7 * (lead - 1))


def weekly(daily: pd.Series, operation: str) -> pd.Series:
    """Value of the seven days starting at each date (NaN if any day is missing)."""
    rolled = daily.rolling(7, min_periods=7)
    out = rolled.sum() if operation == "sum" else rolled.mean()
    return out.shift(-6)


@lru_cache(maxsize=8192)
def climatology_dates(start: pd.Timestamp) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The 100 week-start dates of the climatology for a week starting ``start``."""
    dates, years = [], []
    for j in range(-CLIM_YEARS, 0):
        for offset in CLIM_OFFSETS:
            dates.append(start + relativedelta(years=j) + relativedelta(days=offset))
            years.append(start.year + j)
    return pd.DatetimeIndex(dates), np.asarray(years, dtype=float)


def climatology(weeks: pd.Series, start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """The 100 climatological weekly values for a week starting ``start``, and their years."""
    dates, years = climatology_dates(start)
    return weeks.reindex(dates).to_numpy(dtype=float), years


def bounds(samples: np.ndarray) -> np.ndarray:
    return np.asarray(np.quantile(samples, QUANTILES), dtype=float)


def categorize(x: float, q: np.ndarray) -> np.ndarray:
    """One-hot quintile of x under bounds q; NaN if all four bounds coincide."""
    if q.min() == q.max():
        return np.full(5, np.nan)
    out = np.zeros(5)
    if x < q[0]:
        out[0] = 1.0
    elif x >= q[3]:
        out[4] = 1.0
    else:
        for i in range(1, 4):
            if q[i - 1] <= x < q[i]:
                out[i] = 1.0
                break
    return out


def probabilities(samples: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Fraction of samples in each quintile."""
    if q.min() == q.max():
        return np.full(5, np.nan)
    idx = np.searchsorted(q, samples, side="right")  # bound goes up; empty bins stay empty
    return np.bincount(idx, minlength=5)[:5] / len(samples)


def rps(forecast: np.ndarray, observed: np.ndarray) -> float:
    return float(np.sum((np.cumsum(forecast) - np.cumsum(observed)) ** 2))


UNIFORM = np.full(5, 0.2)


def annual_slope(weeks: pd.Series, target_year: int, window: int = CLIM_YEARS) -> float:
    """OLS trend per year of the annual means of ``weeks`` over the ``window`` years before.

    One value per year, not the 100 samples of one week: a per-week slope over 20
    years was noise that cost RPSS 0.10 on rain at the Austrian points, and on the
    Quest grid the same switch turned the trend from -0.028 to +0.020 (tas, 2019-22).
    A longer window steadies the slope further: over 40 years the trend reference
    gained RPSS +0.008 to +0.014 on temperature at the Austrian points (2015-2025).
    """
    years = np.arange(target_year - window, target_year)
    means = weeks.groupby(weeks.index.year).mean().reindex(years).to_numpy(dtype=float)
    ok = np.isfinite(means)
    if ok.sum() < window // 2:
        return 0.0
    dy = years[ok] - years[ok].mean()
    return float(np.sum(dy * (means[ok] - means[ok].mean())) / np.sum(dy**2))


def trend_samples(
    samples: np.ndarray, years: np.ndarray, target_year: int, slope: float | None = None
) -> np.ndarray:
    """Carry each sample to the target year along a trend (default: OLS of the samples)."""
    if slope is None:
        dy = years - years.mean()
        slope = float(np.sum(dy * (samples - samples.mean())) / np.sum(dy**2))
    return samples + slope * (target_year - years)


@dataclass(frozen=True)
class Persistence:
    """Damped anomaly persistence for one region, target, lead and season."""

    alpha: float
    spread: float
    n: int

    @classmethod
    def fit(cls, last_anomalies: np.ndarray, target_anomalies: np.ndarray) -> Persistence:
        ok = np.isfinite(last_anomalies) & np.isfinite(target_anomalies)
        x, y = last_anomalies[ok], target_anomalies[ok]
        if len(x) < 10:
            return cls(alpha=0.0, spread=1.0, n=len(x))
        alpha = float(np.clip(np.sum(x * y) / max(np.sum(x * x), 1e-12), 0.0, 1.0))
        explained = alpha**2 * np.mean(x * x)
        spread = float(np.sqrt(np.clip(1.0 - explained / max(np.mean(y * y), 1e-12), 0.05, 1.0)))
        return cls(alpha=alpha, spread=spread, n=len(x))

    def apply(self, shifted: np.ndarray, last_anomaly: float) -> np.ndarray:
        mean = shifted.mean()
        return mean + self.alpha * last_anomaly + self.spread * (shifted - mean)


def recentre(members: np.ndarray, centre: float) -> np.ndarray:
    """Temperature: members moved to a new mean, keeping their departures from it."""
    return centre + (members - members.mean())


def scale_climatology(samples: np.ndarray, anomaly: float) -> np.ndarray:
    """Precipitation: the observed climatology scaled so its mean moves by ``anomaly``.

    The members' own spread is not used for rain. A 36 km grid box rarely has a dry
    week where a 1 km point does, so the members' shape is not the point's shape, and
    without the model's climatology it cannot be mapped onto it: shifting members and
    clipping at zero put 0.37 / 0.37 into the outer quintiles at the Marchfeld for an
    anomaly of -0.1 mm, scaling them 0.04 / 0.35 for +0.1 mm. Scaling the observed
    climatology returns exactly 0.2 per quintile at a nil anomaly; it is overdispersed
    at short leads, which calibration on archived runs has to fix.
    """
    mean = samples.mean()
    if mean <= 0.0:
        return samples
    return samples * (max(mean + anomaly, 0.0) / mean)


def nearest_cell(
    latitude: np.ndarray, longitude: np.ndarray, lat: float, lon: float
) -> tuple[int, int]:
    """Index of the grid row and column nearest a point (regular lat-lon grid)."""
    return int(np.argmin(np.abs(latitude - lat))), int(np.argmin(np.abs(longitude - lon)))


def member_weeks(daily: np.ndarray, lead: int, operation: str) -> np.ndarray:
    """Each member's value for lead week ``lead`` of a Thursday run: (members, days) -> (members,).

    Day j of a run is the j-th day from its 00 UTC start, so lead week k is days
    4 + 7 (k - 1) .. 10 + 7 (k - 1); week 6 ends on day 45, the run's last.
    """
    first = 4 + 7 * (lead - 1)
    week = daily[:, first : first + 7]
    if week.shape[1] < 7:
        raise ValueError(f"lead week {lead} runs past the forecast")
    return week.sum(axis=1) if operation == "sum" else week.mean(axis=1)


def bias_corrected(
    members: np.ndarray,
    model_mean: float,
    obs_mean: float,
    multiplicative: bool,
    inflation: float = 1.0,
) -> np.ndarray:
    """Members moved from the model's climate to the observed one.

    Temperature shifts by (observed - model) climatological mean; precipitation scales
    by their ratio. ``inflation`` widens the members around their mean (temperature
    only), for a 1.5 degree ensemble scored against a 1 km point.
    """
    if multiplicative:
        ratio = obs_mean / model_mean if model_mean > 0 else 1.0
        return members * ratio
    centre = members.mean()
    return centre - model_mean + obs_mean + inflation * (members - centre)


__all__ = [
    "CLIM_YEARS",
    "LEAD_WEEKS",
    "OPERATION",
    "REGIONS",
    "SEASONS",
    "UNIFORM",
    "Persistence",
    "annual_slope",
    "bias_corrected",
    "bounds",
    "categorize",
    "climatology",
    "climatology_dates",
    "member_weeks",
    "nearest_cell",
    "probabilities",
    "recentre",
    "rps",
    "scale_climatology",
    "trend_samples",
    "week_start",
    "weekly",
]
