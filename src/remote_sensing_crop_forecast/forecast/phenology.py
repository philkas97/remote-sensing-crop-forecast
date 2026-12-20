"""How far a crop's development runs ahead of its normal year — a Wang-Engel model.

The season forecaster's correction knows the season's heat sum (`gdd_season`), but a
heat sum with one base temperature for every crop says little about development:
wheat develops from 0 degC and needs a cold spell before it can flower, maize does
nothing below 8 degC, and wheat speeds up as the days lengthen. Wang & Engel (1998,
Agric. Syst. 58: 1-24) write the daily development rate as

    r = r_max * f(T) * f(P) * f(V)

with a beta-shaped temperature response between three cardinal temperatures, a
photoperiod response for long-day crops and a vernalisation response for winter
crops. Development units are its sum from the season start (r_max = 1 per day).

The quantity of interest is the **anomaly**: units reached by the forecast date minus
the mean the same site reached by the same date in its *earlier* seasons, all read
from a window's own context. The correction gets it as the optional feature group
`phenology` (`forecast/feature_groups.py`, ADR-0010). As `dev_anom` alone, in the backtest
(`crop_backtest.py`, fit 2019-2023, test 2024-2026, 1994 windows) it cost 0.5 % MAE
[-1.0, -0.1]. Its gain shows only once the trees have seen another warm season
(forward-chained: 2025 +10.5 % after training on 2024, 2026 -4.4 %), see
`docs/research/v2-weather-outlook.md`. Cardinal values are crop-model defaults.

Pure functions, no I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.forecast import crops

#: Development cardinal temperatures (Tmin, Topt, Tmax), degC. Wheat from Wang & Engel
#: (1998); the others rounded from crop-model defaults (APSIM, WOFOST, CERES).
CARDINAL: dict[str, tuple[float, float, float]] = {
    "winter_wheat": (0.0, 27.5, 40.0),
    "winter_barley": (0.0, 26.0, 38.0),
    "winter_rye_triticale": (0.0, 26.0, 38.0),
    "winter_rapeseed": (0.0, 25.0, 35.0),
    "spring_cereal": (0.0, 27.0, 38.0),
    "grain_maize": (8.0, 30.0, 42.0),
    "silage_maize": (8.0, 30.0, 42.0),
    "soybean": (7.0, 30.0, 40.0),
    "sunflower_pumpkin": (6.0, 28.0, 40.0),
    "sugar_beet": (3.0, 25.0, 35.0),
    "potato": (2.0, 22.0, 32.0),
    "pulses": (1.0, 25.0, 35.0),
    "grassland_forage": (3.0, 25.0, 35.0),
}
#: Long-day crops: development speeds up with day length.
LONG_DAY = frozenset(
    {
        "winter_wheat",
        "winter_barley",
        "winter_rye_triticale",
        "winter_rapeseed",
        "spring_cereal",
        "pulses",
    }
)
#: Winter crops: need vernalisation, and their season starts on 1 October.
WINTER = frozenset({"winter_wheat", "winter_barley", "winter_rye_triticale", "winter_rapeseed"})
#: Vernalisation cardinal temperatures (winter wheat, Wang & Engel 1998) and the
#: vernalisation days at which half the requirement is met.
VERNALISATION = (-1.3, 4.9, 15.7)
VERNALISATION_HALF_DAYS = 22.5
#: f(P) = 1 - exp(-omega * P), critical day length 0 h (Wang & Engel 1998).
PHOTOPERIOD_OMEGA = 0.225
#: Daily minimum, mean and maximum temperature, as `correction.SITE_COVARIATES` names them.
TEMPERATURE_COLUMNS = ("geosphere_TN", "geosphere_TM", "geosphere_TX")
#: Earlier seasons a site needs before its anomaly is trusted.
MIN_EARLIER_SEASONS = 2


def beta_response(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    """Wang-Engel temperature response: 0 at and outside (tmin, tmax), 1 at topt."""
    t = np.asarray(t, dtype=float)
    alpha = np.log(2.0) / np.log((tmax - tmin) / (topt - tmin))
    x = np.clip(t - tmin, 0.0, None)
    span = (topt - tmin) ** alpha
    response = (2 * x**alpha * span - x ** (2 * alpha)) / span**2
    inside = (t > tmin) & (t < tmax)
    return np.where(inside, np.clip(response, 0.0, 1.0), np.where(np.isnan(t), np.nan, 0.0))


def day_length(latitude: float, day_of_year: np.ndarray) -> np.ndarray:
    """Hours of daylight including civil twilight (sun 6 degrees below the horizon)."""
    declination = np.radians(23.44) * np.sin(2 * np.pi * (284 + np.asarray(day_of_year)) / 365.0)
    phi = np.radians(latitude)
    cos_hour = (np.sin(np.radians(-6.0)) - np.sin(phi) * np.sin(declination)) / (
        np.cos(phi) * np.cos(declination)
    )
    return np.asarray(24.0 / np.pi * np.arccos(np.clip(cos_hour, -1.0, 1.0)), dtype=float)


def season_start(crop: str, when: pd.Timestamp) -> pd.Timestamp:
    """Where development is counted from: a winter crop's season start
    (`crops.season_start`), else 1 March. A spring crop's season opens on 1 January, but
    nothing it could develop from is in the ground in January."""
    if crop in WINTER:
        return pd.Timestamp(crops.season_start(when.date(), autumn_sown=True))
    return pd.Timestamp(when.year, 3, 1)


def development_units(
    timestamps: pd.DatetimeIndex,
    temperature: np.ndarray,
    crop: str,
    latitude: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:
    """Development units from `start` up to and including `end`.

    `temperature` is `(3, n)`: minimum, mean and maximum on the steps of `timestamps`
    (5-day means on the training grid). The temperature response is averaged over the
    three, which keeps some of the curvature a mean temperature alone would lose. NaN
    if a third or more of the steps lack temperature, or the span is not covered.
    """
    if crop not in CARDINAL or len(timestamps) < 2:
        return float("nan")
    picked = (timestamps >= start) & (timestamps <= end)
    if not picked.any() or timestamps[0] > start:
        return float("nan")
    steps = timestamps[picked]
    tn, tm, tx = (np.asarray(row, dtype=float)[picked] for row in temperature)
    if np.isnan(tm).mean() > 1 / 3:
        return float("nan")
    step_days = float(np.median(np.diff(timestamps.values).astype("timedelta64[s]").astype(float)))
    step_days /= 86_400.0
    with np.errstate(invalid="ignore"):
        f_t = np.nanmean([beta_response(t, *CARDINAL[crop]) for t in (tn, tm, tx)], axis=0)
    f_p = np.ones(len(steps))
    if crop in LONG_DAY:
        f_p = 1 - np.exp(-PHOTOPERIOD_OMEGA * day_length(latitude, steps.dayofyear.to_numpy()))
    f_v = np.ones(len(steps))
    if crop in WINTER:
        days = np.cumsum(np.nan_to_num(beta_response(tm, *VERNALISATION)) * step_days)
        f_v = days**5 / (VERNALISATION_HALF_DAYS**5 + days**5)
    return float(np.nansum(f_t * f_p * f_v) * step_days)


def vernalisation_fraction(
    timestamps: pd.DatetimeIndex,
    temperature: np.ndarray,
    crop: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:
    """How far a winter crop's cold requirement is met by `end`, 0 to 1.

    Wang-Engel vernalisation: effective days from the response to the mean
    temperature, summed from `start`, through the same sigmoid `development_units`
    applies. NaN for crops that need no vernalisation or where the span is not covered.
    """
    if crop not in WINTER or len(timestamps) < 2:
        return float("nan")
    picked = (timestamps >= start) & (timestamps <= end)
    if not picked.any() or timestamps[0] > start:
        return float("nan")
    tm = np.asarray(temperature[1], dtype=float)[picked]
    if np.isnan(tm).mean() > 1 / 3:
        return float("nan")
    step_days = float(np.median(np.diff(timestamps.values).astype("timedelta64[s]").astype(float)))
    step_days /= 86_400.0
    days = float(np.nansum(beta_response(tm, *VERNALISATION)) * step_days)
    return days**5 / (VERNALISATION_HALF_DAYS**5 + days**5)


def development_anomaly(
    timestamps: pd.DatetimeIndex,
    temperature: np.ndarray,
    crop: str,
    latitude: float,
    origin: pd.Timestamp,
) -> float:
    """Units by `origin` minus the mean of the same date in the site's earlier seasons.

    Only seasons before this one, and only as far as the context reaches: in a
    forecast nothing later exists. NaN with fewer than `MIN_EARLIER_SEASONS`.
    """
    now = development_units(
        timestamps, temperature, crop, latitude, season_start(crop, origin), origin
    )
    if np.isnan(now):
        return float("nan")
    earlier = []
    for back in range(1, 10):
        then = origin - pd.DateOffset(years=back)
        units = development_units(
            timestamps, temperature, crop, latitude, season_start(crop, then), then
        )
        if not np.isnan(units):
            earlier.append(units)
    if len(earlier) < MIN_EARLIER_SEASONS:
        return float("nan")
    return now - float(np.mean(earlier))


__all__ = [
    "CARDINAL",
    "TEMPERATURE_COLUMNS",
    "beta_response",
    "day_length",
    "development_anomaly",
    "development_units",
    "season_start",
    "vernalisation_fraction",
]
