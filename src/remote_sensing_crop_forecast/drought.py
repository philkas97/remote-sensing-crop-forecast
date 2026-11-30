"""Drought quantities derived from daily weather — pure functions, no I/O.

The project's weather source for Austria is GeoSphere SPARTACUS, which carries
minimum, mean and maximum temperature, precipitation and sunshine duration, but no
evapotranspiration. Precipitation alone is not a drought index: the same 200 mm over
a cool cloudy summer and over a hot one leave the crop in completely different
states. So ET0 has to be estimated here.

We use **Hargreaves-Samani**, the method FAO-56 prescribes when only air temperature
is available. It needs the daily temperature range as its stand-in for radiation, and
extraterrestrial radiation, which is pure astronomy — latitude and day of year, no
measurement at all.

Hargreaves is good enough for an *anomaly*: every number it feeds there is
standardised against the same point's own history, so a method biased at a point
cancels, and only a between-year bias would distort the result.

It is **not** good enough for a water balance, which is why `penman_monteith_et0`
exists alongside it. A balance asks an absolute question — how many millimetres are
left in this soil today — and Hargreaves infers radiation from the daily temperature
range, which cannot distinguish a calm day from a windy one. Measured on a hot dry
Marchfeld July day (16/32 °C, 45 % RH, 26 MJ m-2): Hargreaves 6.34 mm, Penman-Monteith
6.59 mm at 2.5 m s-1 wind and **8.53 mm at 6 m s-1**. The 35 % spread between those two
wind speeds is invisible to Hargreaves, and it falls on exactly the days that empty a
soil fastest.

The inputs the full method needs are available after all — not from SPARTACUS, which
indeed carries neither wind nor humidity, but from GeoSphere's INCA analysis
(`RH2M`, `UU`, `VV`) and apolis' measured global radiation. Use Penman-Monteith where
they can be fetched, Hargreaves where they cannot.
"""

from __future__ import annotations

import math

import numpy as np

#: Solar constant, MJ m-2 min-1 (FAO-56 eq. 28).
SOLAR_CONSTANT = 0.0820

#: Latent heat of vaporisation, MJ kg-1. Divides MJ m-2 d-1 into mm of water per day.
LATENT_HEAT = 2.45


def extraterrestrial_radiation(latitude_deg: float, day_of_year: int) -> float:
    """Ra in MJ m-2 d-1, from FAO-56 equations 21, 23, 24 and 25.

    Radiation at the top of the atmosphere: what the site would receive with no air
    above it. It is a function of geometry alone, which is what makes a
    temperature-only ET0 method possible.
    """
    phi = math.radians(latitude_deg)
    inverse_distance = 1 + 0.033 * math.cos(2 * math.pi * day_of_year / 365)
    declination = 0.409 * math.sin(2 * math.pi * day_of_year / 365 - 1.39)

    # Sunset hour angle. The clamp covers polar day and polar night, where the
    # unclamped argument leaves [-1, 1] and arccos is undefined.
    argument = -math.tan(phi) * math.tan(declination)
    sunset_hour_angle = math.acos(min(1.0, max(-1.0, argument)))

    return (
        (24 * 60 / math.pi)
        * SOLAR_CONSTANT
        * inverse_distance
        * (
            sunset_hour_angle * math.sin(phi) * math.sin(declination)
            + math.cos(phi) * math.cos(declination) * math.sin(sunset_hour_angle)
        )
    )


def hargreaves_et0(
    t_min: np.ndarray,
    t_max: np.ndarray,
    t_mean: np.ndarray,
    latitude_deg: float,
    day_of_year: np.ndarray,
) -> np.ndarray:
    """Daily reference evapotranspiration in mm, Hargreaves-Samani (FAO-56 eq. 52).

    Temperatures in °C. Returns NaN where any input is missing, so a gap stays a gap
    rather than becoming a zero — a zero-ET0 day would read as a wet day.
    """
    radiation = np.array(
        [extraterrestrial_radiation(latitude_deg, int(doy)) for doy in np.nan_to_num(day_of_year)]
    )
    # A negative range is a data error, not a physical value; sqrt of it would be NaN
    # anyway, but clipping says so deliberately.
    spread = np.clip(np.asarray(t_max, dtype=float) - np.asarray(t_min, dtype=float), 0.0, None)
    et0 = (
        0.0023
        * (np.asarray(t_mean, dtype=float) + 17.8)
        * np.sqrt(spread)
        * (radiation / LATENT_HEAT)
    )
    # ET0 is a rate of water loss and cannot be negative; below about -17.8 °C the
    # formula turns negative, which is an artefact of its linear temperature term.
    clipped: np.ndarray = np.clip(et0, 0.0, None)
    return clipped


def saturation_vapour_pressure(t_celsius: np.ndarray) -> np.ndarray:
    """e°(T) in kPa, FAO-56 eq. 11."""
    t = np.asarray(t_celsius, dtype=float)
    result: np.ndarray = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return result


def vapour_pressure_deficit(
    t_min: np.ndarray, t_max: np.ndarray, relative_humidity: np.ndarray
) -> np.ndarray:
    """VPD in kPa, from daily temperature extremes and mean relative humidity.

    Saturation pressure is the mean of e°(Tmin) and e°(Tmax) rather than e° of the
    mean temperature (FAO-56 eq. 12): the curve is convex, so taking it at the mean
    understates the true daily saturation by several percent on a day with a wide
    range — which is exactly the hot, dry day the number is wanted for.
    """
    saturation = (saturation_vapour_pressure(t_min) + saturation_vapour_pressure(t_max)) / 2.0
    actual = saturation * np.asarray(relative_humidity, dtype=float) / 100.0
    deficit: np.ndarray = np.clip(saturation - actual, 0.0, None)
    return deficit


def wind_at_2m(wind_speed: np.ndarray, measured_height_m: float = 10.0) -> np.ndarray:
    """Wind adjusted to the 2 m reference height, FAO-56 eq. 47.

    Needed because Penman-Monteith is defined over a 2 m grass reference surface and
    almost every wind product is published at 10 m. The correction is not small: at
    10 m it scales by 0.75, so feeding raw 10 m wind into ET0 overstates evaporative
    demand by about a third.

    The height is an argument rather than a constant because GeoSphere's INCA metadata
    does **not** state it — `T2M` and `RH2M` carry their height in the name, `UU` and
    `VV` do not. Ten metres is the WMO standard and INCA's documented wind level, so
    it is the default; it is recorded here as an assumption rather than silently
    baked into the formula.
    """
    return np.asarray(wind_speed, dtype=float) * 4.87 / math.log(67.8 * measured_height_m - 5.42)


def penman_monteith_et0(
    t_min: np.ndarray,
    t_max: np.ndarray,
    t_mean: np.ndarray,
    relative_humidity: np.ndarray,
    wind_2m: np.ndarray,
    solar_radiation: np.ndarray,
    latitude_deg: float,
    day_of_year: np.ndarray,
    elevation_m: float = 400.0,
) -> np.ndarray:
    """Daily reference evapotranspiration in mm, full FAO-56 Penman-Monteith (eq. 6).

    The method this module's docstring says it cannot use — because SPARTACUS carries
    neither wind nor humidity. GeoSphere's INCA analysis does (`RH2M`, `UU`, `VV`),
    and apolis carries measured global radiation, so all four missing inputs are now
    available at 1 km or better. Hargreaves stays for the case where they are not.

    Why it matters here rather than being a refinement: Hargreaves infers radiation
    from the daily temperature range, which conflates a clear day with a windy one.
    For a water-balance model whose whole job is to say when a stand runs out of
    water, an ET0 that ignores wind will misprice exactly the dry, windy spells that
    empty the soil fastest.

    `solar_radiation` in MJ m-2 d-1 (measured, from apolis), wind at 2 m in m s-1,
    humidity in percent. `elevation_m` only enters atmospheric pressure, which is a
    weak term; the Austrian default is a reasonable stand-in when it is unknown.
    Returns NaN where inputs are missing, never zero.
    """
    t_min = np.asarray(t_min, dtype=float)
    t_max = np.asarray(t_max, dtype=float)
    t_mean = np.asarray(t_mean, dtype=float)
    radiation = np.asarray(solar_radiation, dtype=float)
    wind = np.clip(np.asarray(wind_2m, dtype=float), 0.0, None)

    # Atmospheric pressure and psychrometric constant, FAO-56 eq. 7 and 8.
    pressure = 101.3 * ((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26
    gamma = 0.000665 * pressure

    saturation = (saturation_vapour_pressure(t_min) + saturation_vapour_pressure(t_max)) / 2.0
    actual = saturation * np.asarray(relative_humidity, dtype=float) / 100.0
    # Slope of the saturation curve at mean temperature, FAO-56 eq. 13.
    delta = 4098.0 * saturation_vapour_pressure(t_mean) / (t_mean + 237.3) ** 2

    extraterrestrial = np.array(
        [extraterrestrial_radiation(latitude_deg, int(doy)) for doy in np.nan_to_num(day_of_year)]
    )
    # Clear-sky radiation for the cloudiness term, FAO-56 eq. 37.
    clear_sky = (0.75 + 2e-5 * elevation_m) * extraterrestrial
    net_shortwave = (1 - 0.23) * radiation  # albedo 0.23, the grass reference surface

    stefan = 4.903e-9  # MJ K-4 m-2 d-1
    with np.errstate(divide="ignore", invalid="ignore"):
        cloudiness = np.clip(radiation / clear_sky, 0.0, 1.0)
    net_longwave = (
        stefan
        * (((t_max + 273.16) ** 4 + (t_min + 273.16) ** 4) / 2.0)
        * (0.34 - 0.14 * np.sqrt(np.clip(actual, 0.0, None)))
        * (1.35 * cloudiness - 0.35)
    )
    net_radiation = net_shortwave - net_longwave

    numerator = 0.408 * delta * net_radiation + gamma * (900.0 / (t_mean + 273.0)) * wind * (
        saturation - actual
    )
    denominator = delta + gamma * (1.0 + 0.34 * wind)
    et0: np.ndarray = np.clip(numerator / denominator, 0.0, None)
    return et0


def standardised_anomaly(values: np.ndarray, baseline: np.ndarray) -> float:
    """z of the last value against a baseline, NaN if the baseline cannot support one.

    Two or fewer baseline years cannot express a spread, and a zero spread makes the
    z infinite; both return NaN rather than a number that looks like a finding.
    """
    finite = np.asarray(baseline, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 3:
        return float("nan")
    spread = float(finite.std(ddof=1))
    if spread == 0.0:
        return float("nan")
    return float((values - finite.mean()) / spread)


__all__ = [
    "LATENT_HEAT",
    "SOLAR_CONSTANT",
    "extraterrestrial_radiation",
    "hargreaves_et0",
    "penman_monteith_et0",
    "saturation_vapour_pressure",
    "standardised_anomaly",
    "vapour_pressure_deficit",
    "wind_at_2m",
]
