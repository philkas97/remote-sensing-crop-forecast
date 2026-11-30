"""What the model sees and what it predicts.

`FeatureSpec` is the single object an experiment varies. Swapping targets, adding a
covariate group or changing the horizon is a constructor argument, not a code change,
because during exploration the question "does this variable help?" gets asked far
more often than anything else.

The three roles are not interchangeable, and mixing them up is the classic way to
leak the future into a forecast:

* **targets** — what we predict. Known in the context, unknown in the horizon.
* **past covariates** — known in the context only. Anything measured, including the
  other vegetation indices we are not currently predicting.
* **future covariates** — known for the whole window, context *and* horizon. Only
  two honest kinds exist: calendar features, and genuine weather forecasts. Putting
  a historical weather observation here silently tells the model tomorrow's weather.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from remote_sensing_crop_forecast.sampling import DROUGHT_CROP_GROUPS

#: Vegetation and canopy variables we can forecast. LAI and CIre lead because they
#: retain sensitivity in dense canopy; NDVI is kept because the literature and every
#: published benchmark use it, so dropping it would make us incomparable.
CANOPY_TARGETS = ("lai", "cire", "ndvi")

#: One-hot crop-group columns, constant across a window (the crop does not change
#: mid-season). Fits the future-covariate role even though it carries no real "future
#: knowledge" — it is simply known for the whole window. Built off `DROUGHT_CROP_GROUPS`
#: (the six main arable groups plus grassland/forage/alpine pasture) rather than the
#: full `CROP_GROUPS` taxonomy, matching what sampling.py actually draws points from —
#: an unmapped or unsampled crop group leaves every column zero, `build_feature_frame`
#: does not raise. Opt-in via `spec.variant(future_covariates=DEFAULT_FUTURE_COVARIATES
#: + CROP_GROUP_COVARIATES)`, so it stays ablatable like every other covariate here.
CROP_GROUP_COVARIATES = tuple(f"crop_is_{group}" for group in DROUGHT_CROP_GROUPS)

#: Additional covariates aimed at the green_up phase (see docs/research/forecasting.md
#: "Green-up gezielt adressieren"): accumulated heat drives phenology more directly
#: than elapsed days, and soil temperature is what actually triggers germination/
#: emergence, ahead of canopy temperature. `gdd`/`gdd_cumulative` are computed in
#: `forecast/dataset.py::build_feature_frame` from `growing_degree_days()`
#: (`sources/weather.py`) with a crop-specific base temperature; soil temperature is
#: already fetched (`open_meteo_soil_temperature_0_to_7cm_mean`) but was not previously
#: selected into any `FeatureSpec`. Opt-in, same pattern as `CROP_GROUP_COVARIATES`.
GREEN_UP_COVARIATES = (
    "gdd",
    "gdd_cumulative",
    "open_meteo_soil_temperature_0_to_7cm_mean",
)

#: Measured variables that inform the forecast without being predicted.
DEFAULT_PAST_COVARIATES = (
    "observed",  # 1 where a real cloud-free acquisition backs the value
    "ndmi",  # canopy water — drought stress shows here first
    "ndwi",
    "gcvi",
    "fapar",
    "geosphere_TX",
    "geosphere_TN",
    "geosphere_RR",
    "geosphere_SA",
    "open_meteo_et0_fao_evapotranspiration",
    "open_meteo_vapour_pressure_deficit_max",
    "open_meteo_soil_moisture_0_to_7cm_mean",
    "open_meteo_soil_moisture_28_to_100cm_mean",
)

#: Sentinel-1 radar, opt-in. Its reason for existing is the measured hole in the
#: optical record: no usable Sentinel-2 observation before mid-December at three
#: probed winter-cereal points, none at all in November, and the whole of 2022 absent
#: from the Collection-1 catalogue. Radar sees through all of it.
#: `s1_ratio_db` leads because it is the least sensitive to viewing geometry — see
#: `dataset._radar_frame`.
RADAR_COVARIATES = ("s1_ratio_db", "s1_vh_db", "s1_vv_db", "s1_observed")

#: Static site properties — the field itself, constant over the whole series.
#:
#: They enter as *future* covariates, which is not a loophole: a soil property is
#: known over the horizon because it does not change. The rule
#: `DEFAULT_FUTURE_COVARIATES` protects — never put a measured weather value here —
#: is about things that vary in time and would leak tomorrow's weather. An Ackerwert
#: cannot leak anything.
#:
#: eBOD first, SoilGrids as the fallback for points the Austrian survey does not map.
#: `ebod_*` values are **ordinal classes**, not measurements (CONTEXT.md): 1 to 5,
#: where 5 is the top. They are passed through as their class number, which a model
#: can use as a monotone ordering, and must never be averaged as if they were
#: quantities. `bodenart` is deliberately absent: it is a categorical string
#: ("lS", "sL"), and the sand/clay/silt fractions already carry the texture it names.
SITE_COVARIATES = (
    "ebod_ackerwert",
    "ebod_nutzbare_feldkapazitaet",
    "ebod_gruendigkeit",
    "ebod_durchlaessigkeit",
    "ebod_wasserverhaeltnisse",
    "soil_clay_0_30cm",
    "soil_sand_0_30cm",
    "soil_silt_0_30cm",
    "soil_soc_0_30cm",
    "soil_awc_0_30cm_mm",
    "soil_water_capacity_mm",
)

#: The soil-water bucket, as past covariates. This is where soil and weather stop
#: being two separate blocks — see `remote_sensing_crop_forecast.water_balance`. Past, not
#: future: the store depends on rain that has not fallen yet.
WATER_BALANCE_COVARIATES = (
    "soil_water_mm",
    "soil_water_relative",
    "water_deficit_mm",
    "stress_days",
)

#: Genuinely known ahead of time. Calendar terms are known by definition; the weather
#: entries are only legitimate when supplied by a forecast (GeoSphere `nwp-v1`), which
#: is why they are off by default rather than silently included.
DEFAULT_FUTURE_COVARIATES = ("doy_sin", "doy_cos")


@dataclass(frozen=True)
class FeatureSpec:
    """One experiment configuration.

    `context_length` and `horizon` are counted in grid steps, not days, so their
    meaning follows `freq`: at the 5-day default, a 36-step context is half a year
    and a 12-step horizon is two months.
    """

    targets: tuple[str, ...] = CANOPY_TARGETS
    past_covariates: tuple[str, ...] = DEFAULT_PAST_COVARIATES
    future_covariates: tuple[str, ...] = DEFAULT_FUTURE_COVARIATES

    freq: str = "5D"
    context_length: int = 36
    horizon: int = 12

    #: Fill gaps in the target *context* before forecasting. On by default because it
    #: measurably wins: over 131 windows it cuts LAI MAE from 0.640 to 0.580 and CRPS
    #: from 0.539 to 0.503, and it is the only setting under which NDVI beats
    #: persistence. TiRex-2 accepts NaN directly, so this is not a requirement — the
    #: model simply does better on a dense context than a gappy one.
    #:
    #: The cost is calibration: 80% interval coverage falls from 0.81 to 0.65, so the
    #: model becomes sharper than it is entitled to be. CRPS improves anyway, meaning
    #: the sharpness gain outweighs the calibration loss on a proper score — but turn
    #: this off if honest intervals matter more than point accuracy.
    #:
    #: The horizon is never interpolated under any setting: it is the ground truth,
    #: and filling it would measure the smoother rather than the forecast.
    interpolate_targets: bool = True

    #: Carry the last cloud-free value forward to the forecast date when the context
    #: ends in a gap. Off, because that fill is a statement about the present that
    #: nothing observed. Over 123 winter-wheat site-years it cost MAE at every origin,
    #: most at 15 June (1.425 filled against 1.232 honest, zero-shot univariate); see
    #: `_interpolate_rows`. Kept as a flag so the measurement can be repeated.
    extrapolate_context_tail: bool = False

    #: Require this share of the context window to be real observations. Below it the
    #: window is mostly invention and teaches the model very little.
    min_observed_fraction: float = 0.4

    #: Normalise per window, using context statistics only. Off by default because
    #: TiRex-2 scales internally and measurement showed our extra pass makes no
    #: difference at best (see docs/research/forecasting.md).
    normalise: bool = False

    #: Reject spikes the SCL cloud mask let through, before windowing.
    despike: bool = True
    despike_n_sigma: float = 2.0

    #: Season bounds for window generation.
    season: tuple[int, int] = field(default=(3, 10))

    #: Shortest context a window may have. `None` keeps the fixed-length behaviour:
    #: every window carries exactly `context_length` steps, which means the first
    #: forecastable horizon sits `context_length` steps into the series — late June
    #: for a season opening in March, so emergence is never forecast. Set it to allow
    #: shorter contexts, padded with NaN (which TiRex-2 handles natively), so a stand
    #: can be forecast from its first weeks. Below roughly 4 steps there is nothing
    #: for the model to extrapolate from.
    min_context_length: int | None = None

    def variant(self, **changes: object) -> FeatureSpec:
        """A copy with fields replaced — the idiom for sweeping one factor."""
        return replace(self, **changes)  # type: ignore[arg-type]

    @property
    def window_length(self) -> int:
        return self.context_length + self.horizon

    def describe(self) -> str:
        return (
            f"{len(self.targets)} targets {self.targets} | "
            f"{len(self.past_covariates)} past cov | "
            f"{len(self.future_covariates)} future cov | "
            f"ctx {self.context_length} x {self.freq} -> h {self.horizon}"
        )


#: A minimal univariate configuration, for comparing against published NDVI results.
NDVI_ONLY = FeatureSpec(
    targets=("ndvi",),
    past_covariates=(),
    future_covariates=(),
    context_length=24,
    horizon=6,
)

__all__ = [
    "CANOPY_TARGETS",
    "CROP_GROUP_COVARIATES",
    "DEFAULT_FUTURE_COVARIATES",
    "DEFAULT_PAST_COVARIATES",
    "GREEN_UP_COVARIATES",
    "NDVI_ONLY",
    "SITE_COVARIATES",
    "WATER_BALANCE_COVARIATES",
    "FeatureSpec",
]
