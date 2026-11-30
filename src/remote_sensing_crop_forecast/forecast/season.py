"""The season-forecast experiment's definition: when we forecast, and from what.

Two scripts need to agree on this exactly — `scripts/season_backtest.py` scores it and
`scripts/season_finetune.py` trains on it — and a fine-tune whose task differs from
the task it is judged on measures nothing. So the dates and the covariate blocks live
here rather than in either script.

Pure data and one dict lookup; no I/O, same as the rest of `forecast/` below
`evaluate`.
"""

from __future__ import annotations

from remote_sensing_crop_forecast.forecast.features import (
    CROP_GROUP_COVARIATES,
    DEFAULT_FUTURE_COVARIATES,
    DEFAULT_PAST_COVARIATES,
    SITE_COVARIATES,
    WATER_BALANCE_COVARIATES,
)

#: The forecast dates, as (month, day). Mid-month rather than the first: a farmer's
#: decision points sit inside the month, and the 15th is far enough from a cloud gap
#: at either end that the grid step lands on real data more often than not.
DEFAULT_ORIGINS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("apr15", (4, 15)),
    ("may15", (5, 15)),
    ("jun15", (6, 15)),
)

#: Where every horizon ends. Winter wheat in Austria is harvested through July, so the
#: end of the month is past the harvest of almost every stand — the horizon therefore
#: covers the whole remaining cycle, senescence and harvest included.
DEFAULT_HORIZON_END: tuple[int, int] = (7, 31)

#: The canopy variables that are *not* being predicted. Kept apart from the weather
#: block because they are the same instrument as the target: if only this arm helps,
#: the answer is "more Sentinel-2", not "more covariates".
INDEX_COVARIATES = ("ndmi", "ndwi", "gcvi", "fapar")

#: Weather, as collected. `observed` rides along with every non-univariate arm: it
#: marks which steps are a real acquisition rather than an interpolated one, and
#: without it a gappy context looks the same as a dense one.
WEATHER_COVARIATES = (
    "geosphere_TX",
    "geosphere_TN",
    "geosphere_RR",
    "geosphere_SA",
    "open_meteo_et0_fao_evapotranspiration",
    "open_meteo_vapour_pressure_deficit_max",
    "open_meteo_soil_moisture_0_to_7cm_mean",
    "open_meteo_soil_moisture_28_to_100cm_mean",
)

#: `name -> (past covariates, future covariates)`. Each block arm (`indices`,
#: `weather`, `soil`) is **calendar plus one block** — `observed` and the day-of-year
#: terms ride along with each. So a block arm's gain over `univariate` is the
#: calendar's gain plus the block's, and what a block itself is worth is its gain over
#: `calendar`. Reading the weather arm against `univariate` credits the weather with
#: the calendar's work: on 123 site-years the weather arm's whole gain over `calendar`
#: is within ±1 %.
ARMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # The target and nothing else. TiRex-2 is a foundation model, so the shape of the
    # curve itself already carries most of the seasonality — this is the number every
    # other arm has to beat to justify its data collection.
    "univariate": ((), ()),
    # The observation mask alone, so the calendar arm's gain can be split between its
    # two parts: telling the model which steps are real, and telling it the date.
    "observed": (("observed",), ()),
    # Calendar terms only. Genuinely known over the horizon, free, and the cheapest
    # possible way to tell the model where in the year it is.
    "calendar": (("observed",), DEFAULT_FUTURE_COVARIATES),
    "indices": (("observed", *INDEX_COVARIATES), DEFAULT_FUTURE_COVARIATES),
    "weather": (("observed", *WEATHER_COVARIATES), DEFAULT_FUTURE_COVARIATES),
    "soil": (
        ("observed", *WATER_BALANCE_COVARIATES),
        DEFAULT_FUTURE_COVARIATES + SITE_COVARIATES,
    ),
    "all": (
        DEFAULT_PAST_COVARIATES + WATER_BALANCE_COVARIATES,
        DEFAULT_FUTURE_COVARIATES + SITE_COVARIATES + CROP_GROUP_COVARIATES,
    ),
}


def build_arms(names: list[str]) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """The requested arms, in the order asked for, or a clear failure."""
    unknown = [name for name in names if name not in ARMS]
    if unknown:
        raise KeyError(f"unknown arm(s) {unknown}; known: {sorted(ARMS)}")
    return {name: ARMS[name] for name in names}


__all__ = [
    "ARMS",
    "DEFAULT_HORIZON_END",
    "DEFAULT_ORIGINS",
    "INDEX_COVARIATES",
    "WEATHER_COVARIATES",
    "build_arms",
]
