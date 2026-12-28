"""Turning collected point bundles into supervised forecast windows.

A `ForecastWindow` is one training or evaluation example: a context block the model
sees, a horizon block it must predict, and the covariates that accompany both. The
awkward part is that our series are irregular and gappy, so this module is where the
messiness of optical remote sensing gets converted into fixed-shape arrays without
quietly inventing data.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.collect import observations_to_frame, weather_to_frame
from remote_sensing_crop_forecast.drought import hargreaves_et0, penman_monteith_et0, wind_at_2m
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.quality import (
    AS_OF_SUFFIX,
    DEFAULT_MIN_DEVIATION,
    as_of,
    despike_frame,
    known_at_step_end,
)
from remote_sensing_crop_forecast.models import PointBundle
from remote_sensing_crop_forecast.sampling import DROUGHT_CROP_GROUPS
from remote_sensing_crop_forecast.sources.crop import crop_group
from remote_sensing_crop_forecast.sources.weather import growing_degree_days
from remote_sensing_crop_forecast.water_balance import (
    WaterCapacity,
    run_balance,
    soil_water_capacity,
)

#: GDD base temperature by crop group (see `growing_degree_days()` docstring: 5 degC
#: for cereals/most crops, 10 degC for C4 summer crops). 5.0 for every group not
#: listed here, including an unmapped or missing crop.
_GDD_BASE_C: dict[str, float] = {"maize": 10.0}
_DEFAULT_GDD_BASE_C = 5.0


@dataclass(frozen=True)
class ForecastWindow:
    """One supervised example.

    Arrays follow TiRex-2's layout: channels first, time second.

    * `target_context`  `(n_targets, context_length)`
    * `target_horizon`  `(n_targets, horizon)` — the ground truth, NaN where cloudy
    * `past_context`    `(n_past, context_length)`
    * `future_full`     `(n_future, context_length + horizon)`

    `past_covariate_names`/`future_covariate_names` are the row labels for
    `past_context`/`future_full`, in the same order — empty when the corresponding
    array is `None`. Nothing in the core pipeline needs them (TiRex-2 sees plain
    tensors), but a baseline that wants a specific covariate by name — e.g. a
    GDD-driven growth curve looking for `gdd_cumulative` — has no other way to find
    its row in a generic `ForecastWindow`.
    """

    target_context: np.ndarray
    target_horizon: np.ndarray
    past_context: np.ndarray | None
    future_full: np.ndarray | None

    target_names: tuple[str, ...]
    timestamps: pd.DatetimeIndex
    observed_context: np.ndarray
    observed_horizon: np.ndarray

    latitude: float
    longitude: float
    crop_name: str | None = None
    snar_code: str | None = None
    past_covariate_names: tuple[str, ...] = ()
    future_covariate_names: tuple[str, ...] = ()

    #: Which of `crop_cycle`'s regimes this window forecasts: the standing crop, a
    #: field the crop has already left, a multi-cut stand, or an undecidable case.
    #: Never average across these — measured on 703 held-out windows, mean absolute
    #: error was 0.41 after harvest against 0.75 in the standing crop, so a mixed
    #: aggregate mostly reports how many stubble fields it happened to contain.
    regime: str = "unknown"
    #: Where the canopy of the declared crop ended, when it could be measured.
    collapse: pd.Timestamp | None = None
    #: Where it started growing — the other end of the span a horizon may target.
    #: `None` when the cycle was not readable; see `crop_cycle.vegetation_span`.
    emergence: pd.Timestamp | None = None

    #: AMA crop code of the field by harvest year, where known. Lets a season
    #: forecast compare the field's earlier seasons with *their* crops' calendars
    #: (`correction.field_memory`) — a rotation field's maize year says nothing
    #: against the wheat calendar.
    crop_history: Mapping[int, str] | None = None

    #: The first target over context and horizon, not interpolated, `(2, context_length +
    #: horizon)`: judged with every scene of the record, and as known at each step's end
    #: (`quality.as_of` reads the two as of any step). `None` for a frame without as-of
    #: columns. For replaying what was known on later dates; never a model input.
    record: np.ndarray | None = None

    #: Free-form tag carried through to the score rows. Empty for a sliding window,
    #: which has nothing to say about itself beyond its start date; set by
    #: `windows_at_origins` to name the forecast date a window was made on, so a
    #: report can separate "predicted from mid-April" from "predicted from mid-June"
    #: instead of averaging two different questions together.
    label: str = ""

    @property
    def phase(self) -> str:
        """Which part of the growth curve this window's horizon falls in.

        Aggregate error hides a large effect: a horizon sitting in a stable canopy or
        in senescence is far more predictable than one crossing green-up or the
        seasonal peak. Reporting a single mean across all of them answers no useful
        question, so every window carries the label needed to stratify.

        Classified from the *context's* recent trend and the horizon truth, using
        relative change so the same rule works for LAI and NDVI alike.
        """
        recent = self.target_context[0]
        finite = recent[np.isfinite(recent)]
        if finite.size < 3:
            return "unknown"

        level = float(np.nanmax(np.abs(finite))) or 1.0
        tail = finite[-min(4, finite.size) :]
        slope = float(tail[-1] - tail[0]) / level

        truth = self.target_horizon[0]
        observed = truth[np.isfinite(truth)]
        if observed.size == 0:
            return "unobserved"
        change = float(observed[-1] - finite[-1]) / level

        if change > 0.25 or slope > 0.25:
            return "green_up"
        if change < -0.25 or slope < -0.25:
            return "senescence"
        return "stable"

    @property
    def context_phase(self) -> str:
        """The same label, decided from the context alone.

        `phase` reads the horizon truth as well, which makes it right but useless for
        deciding anything at forecast time — a router built on it knows the answer it
        is routing towards. This one sees only what a forecaster sees. The gap between
        the two is the price of not knowing, and it is measurable: score a phase-routed
        ensemble under both and the difference is what the router costs.
        """
        recent = self.target_context[0]
        finite = recent[np.isfinite(recent)]
        if finite.size < 3:
            return "unknown"

        level = float(np.nanmax(np.abs(finite))) or 1.0
        tail = finite[-min(4, finite.size) :]
        slope = float(tail[-1] - tail[0]) / level

        if slope > 0.25:
            return "green_up"
        if slope < -0.25:
            return "senescence"
        return "stable"

    @property
    def crop_group(self) -> str | None:
        """Coarse crop group of the declared crop, or `None` when unmapped.

        The window already carries `snar_code`; this is the grouping every
        crop-conditional decision is actually made on — the one-hot covariate in
        `build_feature_frame`, the GDD base temperature, and the per-crop fine-tune
        split. Derived rather than stored so it cannot drift from `sources.crop`.
        """
        return crop_group(self.snar_code)

    @property
    def horizon(self) -> int:
        return int(self.target_horizon.shape[1])

    @property
    def context_length(self) -> int:
        return int(self.target_context.shape[1])

    @property
    def observed_fraction(self) -> float:
        return float(np.mean(self.observed_context))

    @property
    def scorable(self) -> bool:
        """Whether the horizon contains any real observation to score against."""
        return bool(np.isfinite(self.target_horizon).any())

    def start_date(self) -> date:
        first: date = self.timestamps[0].date()
        return first


def _radar_frame(bundle: PointBundle, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Sentinel-1 backscatter binned onto the target grid, in decibels.

    Three columns, and the choice between them matters. `s1_ratio_db` (VH/VV) is the
    one to reach for: backscatter depends on viewing geometry, and at one Marchfeld
    point in May 2024 raw VV spanned 6.2 dB across relative orbits within days while
    the ratio spanned 2.0 dB, because both polarisations shift together and the ratio
    largely divides the geometry out. The raw bands are kept because they carry
    information the ratio discards — VV responds to surface roughness and soil
    moisture, which is what a bare or just-sown field mostly is — and `s1_orbit` is
    carried so a model can account for what the ratio only suppresses.

    Averaging happens in linear power and is converted afterwards: the decibel of a
    mean is not the mean of decibels.

    No orbit normalisation is applied, deliberately. Estimating a per-orbit offset
    from the season would use observations from after the forecast date, which is the
    leak this pipeline exists to avoid.
    """
    rows = []
    for observation in bundle.radar:
        vv = observation.backscatter.get("vv")
        vh = observation.backscatter.get("vh")
        rows.append(
            {
                "timestamp": pd.Timestamp(observation.date),
                "vv": vv,
                "vh": vh,
                "ratio": observation.ratio,
                "s1_orbit": observation.relative_orbit,
            }
        )
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()

    binned = _aggregate_onto_grid(
        frame,
        index,
        {"vv": "mean", "vh": "mean", "ratio": "mean", "s1_orbit": "last"},
    )
    out = pd.DataFrame(index=index)
    for name, column in (("s1_vv_db", "vv"), ("s1_vh_db", "vh"), ("s1_ratio_db", "ratio")):
        values = binned[column].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where(values > 0, 10.0 * np.log10(values), np.nan)
    out["s1_orbit"] = binned["s1_orbit"].to_numpy(dtype=float)
    out["s1_observed"] = out["s1_ratio_db"].notna().astype(float)
    return out


def _site_columns(bundle: PointBundle) -> dict[str, float]:
    """Static soil properties, flattened to one number each.

    Reads from `bundle.soil`, which `collect.py` fills from eBOD and SoilGrids and
    which nothing downstream has ever used — the frame carried no soil column at all
    until this function existed, while the data sat in the cache. Prefixed by source
    so `ebod_ackerwert` cannot be mistaken for a measurement: it is an ordinal class.

    Missing sources produce missing keys rather than zeros. Zero Ackerwert is not
    "unknown site", it is a nonsense value on a 1-to-5 scale, and `_select` turns an
    absent column into NaN, which TiRex-2 reads as absent.
    """
    columns: dict[str, float] = {}
    for profile in bundle.soil:
        for key, value in profile.site.items():
            if not isinstance(value, int | float):
                continue  # class labels are strings; the numeric class carries them
            if profile.source == "ebod":
                columns[f"ebod_{key}"] = float(value)
            elif profile.source == "soilgrids":
                columns[f"soil_{key}"] = float(value)

    capacity = _water_capacity(bundle)
    if capacity is not None:
        columns["soil_water_capacity_mm"] = capacity.millimetres
    return columns


def _water_capacity(bundle: PointBundle) -> WaterCapacity | None:
    """The bucket size for this point, or None when no soil source answered."""
    ebod = next((p.site for p in bundle.soil if p.source == "ebod"), None)
    soilgrids = next((p.site for p in bundle.soil if p.source == "soilgrids"), None)
    if not ebod and not soilgrids:
        return None
    return soil_water_capacity(ebod, soilgrids)


def build_feature_frame(
    bundle: PointBundle, spec: FeatureSpec, until: date | None = None
) -> pd.DataFrame:
    """One regular frame per point: canopy variables, weather, calendar terms.

    Canopy variables are binned onto the grid and weather is aggregated onto the same
    bins, mirroring `collect.build_growth_series` but keeping every column rather
    than a single index, because which column is a target is the caller's choice.

    The canopy variables are despiked over the whole record, which is what a truth is
    read from. Beside each stands its `*_as_of` twin, the step's value as known at its
    end (`quality.known_at_step_end`), and `observed_as_of`: a context takes its last
    scene from there (`context_as_of`).

    With `until` nothing of a later day is read, as in `site_covariates`: no scene, not
    even to judge a haze spike by, and no weather.
    """
    if until is not None:
        bundle = bundle.model_copy(
            update={
                "observations": [o for o in bundle.observations if o.datetime.date() <= until],
                "radar": [o for o in bundle.radar if o.datetime.date() <= until],
            }
        )
    observations = observations_to_frame(bundle, usable_only=True)
    if observations.empty:
        return pd.DataFrame()

    numeric = observations.select_dtypes(include=[np.number])
    numeric.index = pd.DatetimeIndex(numeric.index).tz_localize(None)

    raw = numeric
    if spec.despike:
        # Before binning: at native acquisition spacing a spike sits between two good
        # observations, whereas after binning it can be the only value in its bin and
        # then has no neighbours to be judged against.
        numeric, _ = despike_frame(
            numeric,
            columns=[c for c in DEFAULT_MIN_DEVIATION if c in numeric.columns],
            n_sigma=spec.despike_n_sigma,
            min_absolute_deviation=DEFAULT_MIN_DEVIATION,
        )

    binned = numeric.resample(spec.freq).mean()
    if until is not None:
        # A record cut at a date reaches to it, not to the last scene before it: the
        # cloudy steps in between are unobserved, and still have their weather.
        binned = binned.reindex(pd.date_range(binned.index[0], pd.Timestamp(until), freq=spec.freq))
    # `observed` is derived before any interpolation, so it always records where a
    # real cloud-free acquisition existed rather than where a value happens to be.
    reference = spec.targets[0] if spec.targets[0] in binned else binned.columns[0]
    binned["observed"] = binned[reference].notna().astype(float)
    if spec.despike:
        steps = binned.index.searchsorted(raw.index, side="right")
        known = numeric.copy()
        for column in (c for c in DEFAULT_MIN_DEVIATION if c in numeric.columns):
            known[column] = known_at_step_end(
                raw[column].to_numpy(float), numeric[column].to_numpy(float), steps
            )
            binned[f"{column}{AS_OF_SUFFIX}"] = known[column].resample(spec.freq).mean()
        seen = known[reference].resample(spec.freq).mean()
        binned[f"observed{AS_OF_SUFFIX}"] = seen.notna().astype(float)

    crop = bundle.crops[-1] if bundle.crops else None
    crop_grp = crop_group(crop.snar_code) if crop else None

    if bundle.radar:
        binned = binned.join(_radar_frame(bundle, binned.index), how="left")

    binned = _add_weather_and_soil(binned, bundle, crop_grp, until)

    # One-hot crop group **per timestep**, not per frame. Over a single season these
    # columns are constant and this is the old behaviour; over a multi-year series
    # they change with the rotation, which is the point — a context that reaches back
    # three years contains three different crops, and without this the model would see
    # a saw-tooth of alternating phenologies with nothing to explain it.
    #
    # A year the point was not declared in (fallow, or outside INVEKOS) leaves every
    # column zero for that stretch, which is the honest encoding of "no crop declared"
    # rather than a guess carried over from the neighbouring year.
    crop_by_year = {parcel.year: crop_group(parcel.snar_code) for parcel in bundle.crops}
    if not crop_by_year and crop_grp is not None:
        crop_by_year = dict.fromkeys(binned.index.year.unique().tolist(), crop_grp)
    frame_years = binned.index.year.to_numpy()
    for group in DROUGHT_CROP_GROUPS:
        binned[f"crop_is_{group}"] = np.array(
            [1.0 if crop_by_year.get(int(y)) == group else 0.0 for y in frame_years]
        )

    # Day-of-year as a sine/cosine pair rather than a raw number: the model must see
    # that 31 December and 1 January are adjacent, which an integer does not convey.
    day_of_year = binned.index.dayofyear.to_numpy(dtype=float)
    binned["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    binned["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    return binned


def frame_as_of(bundle: PointBundle, spec: FeatureSpec, on: date, end: date) -> pd.DataFrame:
    """The frame of a forecast made on `on`, reaching past `end` for its horizon.

    The steps up to `on` hold what that day knew; the step `on` lies in holds the days
    up to it. The later steps hold what the whole record says, the truth a past forecast
    is set against. Empty when no scene was seen by `on`.
    """
    known = build_feature_frame(bundle, spec, until=on)
    if known.empty:
        return known
    step = pd.Timedelta(spec.freq)
    grid = pd.date_range(known.index[0], pd.Timestamp(end) + step, freq=spec.freq)
    seen = build_feature_frame(bundle, spec).reindex(grid)
    past = grid <= pd.Timestamp(on)
    return pd.concat([known.reindex(grid[past], columns=seen.columns), seen[~past]])


def site_covariates(
    bundle: PointBundle, index: pd.DatetimeIndex, until: date | None = None
) -> pd.DataFrame:
    """The weather and soil columns of `build_feature_frame`, on a given grid.

    For callers whose canopy series comes from elsewhere — the web app's field mean,
    with the point's weather and soil fetched separately — so the season forecaster's
    correction (`correction.SITE_COVARIATES`) sees the same columns, computed the same
    way, as it was trained on. No weather of a day after `until` is read: the step
    `until` lies in then holds the days up to it, as it did on that day.
    """
    crop = bundle.crops[-1] if bundle.crops else None
    crop_grp = crop_group(crop.snar_code) if crop else None
    return _add_weather_and_soil(pd.DataFrame(index=index), bundle, crop_grp, until)


def _add_weather_and_soil(
    binned: pd.DataFrame, bundle: PointBundle, crop_grp: str | None, until: date | None = None
) -> pd.DataFrame:
    """Weather aggregated onto `binned`'s grid, GDD, static soil and the water balance."""
    weather = weather_to_frame(bundle)
    if not weather.empty:
        weather.index = pd.DatetimeIndex(weather.index).tz_localize(None)
        if until is not None:
            weather = weather[weather.index < pd.Timestamp(until) + pd.Timedelta(days=1)]
        if "geosphere_TN" in weather.columns and "geosphere_TX" in weather.columns:
            # Daily GDD from daily TN/TX, before binning onto the (usually coarser)
            # spec.freq grid — averaging TN/TX over several days first and computing
            # GDD from the averages would understate real accumulated heat.
            base_temp = (
                _GDD_BASE_C.get(crop_grp, _DEFAULT_GDD_BASE_C) if crop_grp else _DEFAULT_GDD_BASE_C
            )
            weather["gdd"] = growing_degree_days(
                weather["geosphere_TN"].tolist(), weather["geosphere_TX"].tolist(), base=base_temp
            )
        # Reference evapotranspiration, daily and before binning — same reasoning as
        # GDD: ET0 is a strongly non-linear function of its inputs, so computing it
        # from five-day averages is not the five-day average of it.
        weather["et0_penman_monteith"] = _reference_et0(weather, bundle.query.lat)

        aggregations: dict[str, Any] = {
            column: ("sum" if _is_accumulating(column) else "mean") for column in weather.columns
        }
        if "et0_penman_monteith" in aggregations:
            # A rate in mm/day that accumulates over the bin, like precipitation —
            # and with the same min_count=1 guard, so an unobserved bin stays NaN
            # rather than reading as a day on which nothing evaporated.
            aggregations["et0_penman_monteith"] = lambda values: values.sum(min_count=1)
        if "gdd" in aggregations:
            # Accumulating like precipitation/radiation, but summed with `min_count=1`
            # so a bin whose days are all missing stays NaN instead of reading as a
            # bin with no heat. A plain "sum" returns 0.0 for an all-NaN group, which
            # would undo `growing_degree_days`' own None-for-missing contract and hide
            # a data gap from `GDDLogisticGrowth`'s `np.isfinite` guard.
            aggregations["gdd"] = lambda values: values.sum(min_count=1)
        binned = binned.join(_aggregate_onto_grid(weather, binned.index, aggregations), how="left")

    if "gdd" in binned.columns:
        # Missing days contribute 0 rather than breaking the running sum with NaN;
        # this slightly understates heat accumulated during a data gap.
        binned["gdd_cumulative"] = binned["gdd"].fillna(0.0).cumsum()

    # Static site properties, repeated down every row. Constant by nature, so the
    # repetition is the honest encoding rather than padding — see SITE_COVARIATES.
    for name, value in _site_columns(bundle).items():
        binned[name] = value

    # The soil-water bucket. Runs on the binned grid rather than on daily weather
    # because that is the resolution everything else here lives at; the cost is that
    # a heavy rain and the dry week around it net out inside one bin, which
    # understates both. Needs precipitation and an ET0 estimate, so it is silently
    # skipped when the weather source failed — a balance from half its inputs would
    # be a fabricated drought.
    capacity = _water_capacity(bundle)
    et0_column = next(
        (
            c
            for c in ("et0_penman_monteith", "open_meteo_et0_fao_evapotranspiration")
            if c in binned
        ),
        None,
    )
    if capacity is not None and "geosphere_RR" in binned and et0_column:
        step_days = (
            float((binned.index[1] - binned.index[0]).days) if len(binned.index) > 1 else 1.0
        )
        balance = run_balance(
            binned["geosphere_RR"].to_numpy(dtype=float),
            binned[et0_column].to_numpy(dtype=float),
            capacity,
            step_days=step_days,
        )
        binned["soil_water_mm"] = balance.soil_water_mm
        binned["soil_water_relative"] = balance.relative_available
        binned["water_deficit_mm"] = balance.water_deficit_mm
        binned["stress_days"] = balance.stress_days
    return binned


def _reference_et0(weather: pd.DataFrame, latitude: float) -> np.ndarray:
    """Daily ET0 in mm: Penman-Monteith where the inputs exist, Hargreaves otherwise.

    The full method needs humidity, wind and measured radiation — INCA and apolis,
    both opt-in at collection time. A point collected without them still gets an ET0
    rather than a hole, because a water balance with a gap in its demand term is
    worse than one computed from temperature alone; which method produced a given
    day is recoverable from whether the INCA columns are present.

    Returns all-NaN when even the temperatures are missing. That is a real gap and
    `run_balance` carries it rather than inventing a dry day.
    """
    needed = ("geosphere_TN", "geosphere_TX", "geosphere_TM")
    if not all(column in weather.columns for column in needed):
        return np.full(len(weather), np.nan)

    t_min = weather["geosphere_TN"].to_numpy(dtype=float)
    t_max = weather["geosphere_TX"].to_numpy(dtype=float)
    t_mean = weather["geosphere_TM"].to_numpy(dtype=float)
    day_of_year = pd.DatetimeIndex(weather.index).dayofyear.to_numpy(dtype=float)

    full = ("inca_rh_mean", "inca_wind_mean", "apolis_global_radiation")
    if all(column in weather.columns for column in full):
        return penman_monteith_et0(
            t_min=t_min,
            t_max=t_max,
            t_mean=t_mean,
            relative_humidity=weather["inca_rh_mean"].to_numpy(dtype=float),
            wind_2m=wind_at_2m(weather["inca_wind_mean"].to_numpy(dtype=float)),
            solar_radiation=weather["apolis_global_radiation"].to_numpy(dtype=float),
            latitude_deg=latitude,
            day_of_year=day_of_year,
        )
    return hargreaves_et0(t_min, t_max, t_mean, latitude, day_of_year)


def _calendar_terms(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Same formula as `build_feature_frame`, reusable for dates outside the frame."""
    day_of_year = index.dayofyear.to_numpy(dtype=float)
    return (
        np.sin(2 * np.pi * day_of_year / 365.25),
        np.cos(2 * np.pi * day_of_year / 365.25),
    )


def _block_with_partial_context(
    frame: pd.DataFrame, start: int, window_length: int
) -> pd.DataFrame:
    """One window's rows, where `start` may sit before the series begins.

    A negative start is how an early-season forecast is expressed: the crop has only
    three weeks of history, so the rest of the context is *absent*, not cloudy. The
    missing steps come back as NaN, which TiRex-2 consumes natively (verified — cloud
    gaps are the normal case here), and `observed` is 0 there because nothing was
    seen. The calendar terms are the exception: a date's day-of-year is known whether
    or not a satellite flew, so leaving them NaN would withhold something the model
    legitimately has.
    """
    if start >= 0:
        return frame.iloc[start : start + window_length]

    pad = -start
    step = frame.index[1] - frame.index[0]
    head = pd.DatetimeIndex([frame.index[0] - step * (pad - offset) for offset in range(pad)])
    index = head.append(pd.DatetimeIndex(frame.index[: window_length - pad]))

    block = frame.reindex(index).copy()
    block["observed"] = block["observed"].fillna(0.0)
    if "doy_sin" in block.columns:
        block["doy_sin"], block["doy_cos"] = _calendar_terms(index)
    return block


def context_as_of(context: pd.DataFrame) -> pd.DataFrame:
    """A context block as it was known at the end of its last step.

    Every column with an `*_as_of` twin takes its last scene's step from the twin: a
    despiked record has judged that scene by the one after it, which lies in the
    horizon. A frame without twins (one that was never despiked) is returned as it is.
    """
    twins = [c for c in context.columns if f"{c}{AS_OF_SUFFIX}" in context.columns]
    if not twins:
        return context
    out = context.copy()
    for column in twins:
        known = context[f"{column}{AS_OF_SUFFIX}"].to_numpy(dtype=float)
        if column == "observed":  # a flag: the last *seen* step, not the last step
            known = np.where(known > 0, known, np.nan)
        out[column] = as_of(context[column].to_numpy(dtype=float), known)
    return out


def _clip_to_cycle(series: pd.Series, crop_group: str | None, snar_code: str | None) -> pd.Series:
    """Drop the part of an autumn-sown series that belongs to the previous crop.

    A window opening in the previous August opens on somebody else's field; dormancy
    is the one point belonging to neither. See `crop_cycle.winter_trough`.
    """
    from remote_sensing_crop_forecast.forecast.crop_cycle import is_autumn_sown, winter_trough

    if not is_autumn_sown(crop_group, snar_code):
        return series
    trough = winter_trough(series)
    return series if trough is None else series[series.index >= trough]


def build_windows(
    bundle: PointBundle,
    spec: FeatureSpec,
    stride: int = 1,
    require_scorable: bool = True,
    green_up_focus_days: int | None = None,
    restrict_to_cycle: bool = False,
    require_vegetation_horizon: bool = False,
) -> list[ForecastWindow]:
    """Sliding windows over one point's series.

    Windows overlap by default. That inflates the apparent sample count without
    adding independent information, so evaluation splits must be made by point and
    by season rather than by window — see `split_by_season`.

    `green_up_focus_days`, when set, additionally slides stride=1 window starts
    within the first N days of the season, on top of the regular `stride` sweep, and
    de-duplicates against it. Most strided sweeps land mostly after canopy closure —
    see docs/research/forecasting.md "Green-up gezielt adressieren" — so this is an
    explicit, opt-in way to draw more windows from the part of the season where the
    model measurably struggles most (MASE ~9 vs ~0.7 in `stable`), without waiting on
    a wider point sample.

    `require_vegetation_horizon` is the sharper successor to `restrict_to_cycle`, and
    the difference is which end it constrains. `restrict_to_cycle` checks only where
    the *horizon starts*, so a window could forecast the standing crop from a context
    that reached back into bare ground or the previous crop — which is what every
    window did, because at a 90-day median cycle and a 150-day window nothing else
    fits. This one requires the **whole horizon** to lie inside emergence-to-collapse,
    and deliberately leaves the **context** unconstrained: history before emergence is
    the site memory the model is supposed to have, not contamination.
    """
    frame = build_feature_frame(bundle, spec)
    crop = bundle.crops[-1] if bundle.crops else None
    return windows_from_frame(
        frame,
        spec,
        latitude=bundle.query.lat,
        longitude=bundle.query.lon,
        crop_name=crop.crop_name if crop else None,
        snar_code=crop.snar_code if crop else None,
        stride=stride,
        require_scorable=require_scorable,
        green_up_focus_days=green_up_focus_days,
        restrict_to_cycle=restrict_to_cycle,
        require_vegetation_horizon=require_vegetation_horizon,
    )


def windows_from_frame(
    frame: pd.DataFrame,
    spec: FeatureSpec,
    *,
    latitude: float,
    longitude: float,
    crop_name: str | None = None,
    snar_code: str | None = None,
    stride: int = 1,
    require_scorable: bool = True,
    green_up_focus_days: int | None = None,
    restrict_to_cycle: bool = False,
    require_vegetation_horizon: bool = False,
) -> list[ForecastWindow]:
    """Slice an already-built feature frame into windows.

    Split out of `build_windows` because the v3 site series arrive as *frames* on
    disk, not as bundles: `scripts/build_sites.py` runs `build_feature_frame` once
    per site over its whole span and writes the result. Rebuilding a bundle just to
    get windows back would refetch what is already on disk — and, more to the point,
    a site frame carries a crop *rotation*, so the caller has to be able to say which
    year's crop a given slice belongs to. `build_windows` keeps the bundle-shaped
    entry point the v2 path uses.
    """
    if frame.empty or len(frame) < spec.window_length:
        return []

    missing = [t for t in spec.targets if t not in frame.columns]
    if missing:
        return []

    # The cycle of the declared crop, measured on this very series. Past its collapse
    # the signal belongs to stubble, bare soil or a catch crop — not to the crop the
    # window claims to forecast.
    from remote_sensing_crop_forecast.forecast.crop_cycle import (
        MULTI_CUT_GROUPS,
        detect_canopy_collapse,
        vegetation_span,
    )
    from remote_sensing_crop_forecast.sources.crop import crop_group as crop_group_of

    group = crop_group_of(snar_code) if snar_code else None
    snar = snar_code
    collapse: pd.Timestamp | None = None
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if group not in MULTI_CUT_GROUPS:
        clipped = _clip_to_cycle(frame[spec.targets[0]], group, snar)
        collapse = detect_canopy_collapse(clipped)
        span = vegetation_span(clipped)
    if require_vegetation_horizon and span is None:
        # No readable cycle means no defensible horizon bound. Dropping the point is
        # the honest response: admitting its windows under a guessed span would let
        # the model be scored on somebody else's crop, which is the whole failure
        # this flag exists to stop.
        return []

    max_start = len(frame) - spec.window_length
    starts = set(range(0, max_start + 1, stride))
    if spec.min_context_length is not None:
        # Negative starts reach back before the series, so a forecast can be made
        # from the first weeks of a stand instead of waiting for a full 120-day
        # context. Without this the earliest horizon in an eight-month season falls
        # in late June, and emergence is never forecast at all.
        earliest = spec.min_context_length - spec.context_length
        starts.update(range(earliest, 0, stride))
    if green_up_focus_days is not None:
        focus_cutoff = frame.index[0] + pd.Timedelta(days=green_up_focus_days)
        focus_max_start = int(frame.index.searchsorted(focus_cutoff, side="right")) - 1
        starts.update(range(0, min(focus_max_start, max_start) + 1))

    windows: list[ForecastWindow] = []
    for start in sorted(starts):
        if start + spec.window_length > len(frame):
            continue
        window = _assemble_window(
            frame,
            start,
            spec,
            latitude=latitude,
            longitude=longitude,
            crop_name=crop_name,
            snar_code=snar_code,
            group=group,
            collapse=collapse,
            span=span,
            require_scorable=require_scorable,
            restrict_to_cycle=restrict_to_cycle,
            require_vegetation_horizon=require_vegetation_horizon,
        )
        if window is not None:
            windows.append(window)

    return windows


def windows_over_history(
    history: pd.DataFrame,
    spec: FeatureSpec,
    *,
    latitude: float,
    longitude: float,
    cycle_frame: pd.DataFrame,
    crop_name: str | None = None,
    snar_code: str | None = None,
    stride: int = 1,
    require_scorable: bool = True,
    restrict_to_cycle: bool = False,
    require_vegetation_horizon: bool = False,
) -> list[ForecastWindow]:
    """Windows whose horizon sits in one season but whose context runs back years.

    `windows_from_frame` slides a fixed-length block over one season, so the context
    can never be longer than the season minus the horizon — about 15 months on a v3
    cut, and 6 months at the context length used so far. That is the wrong bound for
    this dataset: the whole reason sites are collected over seven continuous years is
    that a field's previous cycles are the strongest available statement about what
    it does next. A winter barley that senesced in mid-June for six years running is
    the evidence that it will not stay green into July, and a six-month context
    cannot contain it.

    So the two ends are bounded separately. The **horizon** is still confined to
    `cycle_frame` — the declared crop's own season — because that is what decides
    which crop the window claims to forecast and how it is filtered. The **context**
    is drawn from `history`, the site's entire series, and simply reaches as far back
    as `spec.context_length` asks and the record allows. Where the record runs out,
    `_block_with_partial_context` pads with NaN, which is the honest encoding of
    absence and which TiRex-2 consumes natively.

    Cycle detection stays on `cycle_frame` for the same reason it always did: canopy
    collapse and emergence are properties of one cycle, and measuring them over seven
    years of rotation would return nonsense.

    Note the interaction with `spec.min_observed_fraction`: a long context spans more
    cloud, and this dataset's observed fraction is around 0.4 overall, so a gate at
    0.4 rejects roughly half of the long windows. Lower the gate deliberately when
    lengthening the context, rather than being surprised by the window count.
    """
    if history.empty or cycle_frame.empty:
        return []
    missing = [t for t in spec.targets if t not in history.columns]
    if missing:
        return []

    from remote_sensing_crop_forecast.forecast.crop_cycle import (
        MULTI_CUT_GROUPS,
        detect_canopy_collapse,
        vegetation_span,
    )
    from remote_sensing_crop_forecast.sources.crop import crop_group as crop_group_of

    group = crop_group_of(snar_code) if snar_code else None
    collapse: pd.Timestamp | None = None
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if group not in MULTI_CUT_GROUPS:
        clipped = _clip_to_cycle(cycle_frame[spec.targets[0]], group, snar_code)
        collapse = detect_canopy_collapse(clipped)
        span = vegetation_span(clipped)
    if require_vegetation_horizon and span is None:
        return []

    # Horizon starts: every step of `history` that falls inside the season, walked at
    # `stride`. The horizon must fit inside the record; the context need not.
    lo = int(history.index.searchsorted(cycle_frame.index[0], side="left"))
    hi = int(history.index.searchsorted(cycle_frame.index[-1], side="right"))
    windows: list[ForecastWindow] = []
    for origin in range(lo, hi, stride):
        if origin + spec.horizon > len(history):
            continue
        window = _assemble_window(
            history,
            origin - spec.context_length,
            spec,
            latitude=latitude,
            longitude=longitude,
            crop_name=crop_name,
            snar_code=snar_code,
            group=group,
            collapse=collapse,
            span=span,
            require_scorable=require_scorable,
            restrict_to_cycle=restrict_to_cycle,
            require_vegetation_horizon=require_vegetation_horizon,
        )
        if window is not None:
            windows.append(window)

    return windows


def windows_at_origins(
    history: pd.DataFrame,
    spec: FeatureSpec,
    *,
    origins: Sequence[tuple[str, date]],
    horizon_end: date,
    latitude: float,
    longitude: float,
    crop_name: str | None = None,
    snar_code: str | None = None,
    require_scorable: bool = True,
    every_step: bool = False,
) -> list[ForecastWindow]:
    """One window per named forecast date, each predicting through `horizon_end`.

    With `every_step` (v3, a forecast from any day), one window per grid step from
    the first named origin to the last step before `horizon_end` instead; the named
    origins are among them, unchanged, and the rest are labelled by their days after
    the named origin before them (`_grid_origins`).

    The sliding windows every other entry point builds answer "how well does the
    model do on average over the season". That is not the question a farmer asks,
    and it is not the question this dataset was collected for: the forecast is made
    on a date somebody actually stands in the field — mid-April, mid-May, mid-June —
    and it runs to the end of the season. So the *origin* is fixed by the calendar
    and the **horizon length varies**: a forecast made in April has twice as far to
    run as one made in June, which is the whole point of comparing them.

    Because the horizon length is decided here, `spec.horizon` is ignored and a
    per-origin variant is used instead. `spec.context_length` still governs the
    other end, and a start before the record simply pads with NaN, so a context that
    asks for six years of history gets whatever the site has.

    A window is dropped when the record does not reach `horizon_end` — scoring a
    forecast to the end of July against a series that stops in June would report the
    fraction we happened to have, per site, as if it were the whole horizon.

    Deliberately unfiltered by the crop cycle, unlike the sliding entry points. A
    forecast to the end of July *is* a forecast across senescence and harvest for a
    winter cereal, and that is the hard part of it, not contamination to be excluded.
    The window still carries `regime` and `collapse`, so a report can stratify.
    """
    if history.empty:
        return []
    if any(target not in history.columns for target in spec.targets):
        return []

    from remote_sensing_crop_forecast.forecast.crop_cycle import (
        MULTI_CUT_GROUPS,
        detect_canopy_collapse,
        vegetation_span,
    )
    from remote_sensing_crop_forecast.sources.crop import crop_group as crop_group_of

    group = crop_group_of(snar_code) if snar_code else None
    collapse: pd.Timestamp | None = None
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if group not in MULTI_CUT_GROUPS:
        # Measured on the season the horizon lies in, not on the whole multi-year
        # record: emergence and canopy collapse are properties of one cycle. The cut
        # opens on 1 August of the previous year — the same bound `load_site_windows`
        # uses — so an autumn-sown stand's establishment is inside it and the
        # *previous* crop's cycle is not. Slicing whole calendar years instead put
        # two collapses in the window and `detect_canopy_collapse` returned the
        # earlier one, which labelled a standing April stand `post_harvest`.
        season = history.loc[f"{horizon_end.year - 1}-08-01" : f"{horizon_end.year}-12-31"]
        clipped = _clip_to_cycle(season[spec.targets[0]], group, snar_code)
        collapse = detect_canopy_collapse(clipped)
        span = vegetation_span(clipped)

    end = pd.Timestamp(horizon_end)
    step = history.index[1] - history.index[0] if len(history) > 1 else pd.Timedelta(days=1)
    if history.index[-1] + step <= end:
        # The record stops before the season does. `searchsorted` would silently
        # clamp to the last row and hand back a short horizon, so a site whose
        # series ends in June would be scored on six weeks and averaged in beside
        # sites scored on fifteen.
        return []

    end_index = int(history.index.searchsorted(end, side="right"))
    windows: list[ForecastWindow] = []
    named = [
        (label, int(history.index.searchsorted(pd.Timestamp(origin), side="left")))
        for label, origin in origins
    ]

    for label, origin_index in _grid_origins(named, end_index, step) if every_step else named:
        horizon = end_index - origin_index
        if horizon < 1:
            continue
        window = _assemble_window(
            history,
            origin_index - spec.context_length,
            spec.variant(horizon=horizon),
            latitude=latitude,
            longitude=longitude,
            crop_name=crop_name,
            snar_code=snar_code,
            group=group,
            collapse=collapse,
            span=span,
            require_scorable=require_scorable,
            restrict_to_cycle=False,
            require_vegetation_horizon=False,
        )
        if window is not None:
            windows.append(dataclasses.replace(window, label=label))

    return windows


def _grid_origins(
    named: Sequence[tuple[str, int]], end_index: int, step: pd.Timedelta
) -> list[tuple[str, int]]:
    """Every grid step from the first named origin to the last before `end_index`.

    A named origin keeps its label, so its window is the one `every_step=False`
    builds; the steps after it are labelled by their distance from it ("apr15+5",
    "apr15+10", ...), which names the same step in every season whatever weekday the
    grid falls on.
    """
    if not named:
        return []
    ordered = sorted(named, key=lambda item: item[1])
    out: list[tuple[str, int]] = []
    for position, (label, start) in enumerate(ordered):
        stop = ordered[position + 1][1] if position + 1 < len(ordered) else end_index
        for offset, index in enumerate(range(start, min(stop, end_index))):
            days = offset * step.days
            out.append((label if offset == 0 else f"{label}{GRID_LABEL_SEPARATOR}{days}", index))
    return out


#: Joins a named origin and the days after it in a grid origin's label ("apr15+10").
GRID_LABEL_SEPARATOR = "+"


def is_named_origin(label: str) -> bool:
    """Whether a window's label is one of the crop's named origins, not a grid step."""
    return GRID_LABEL_SEPARATOR not in label


def _assemble_window(
    frame: pd.DataFrame,
    start: int,
    spec: FeatureSpec,
    *,
    latitude: float,
    longitude: float,
    crop_name: str | None,
    snar_code: str | None,
    group: str | None,
    collapse: pd.Timestamp | None,
    span: tuple[pd.Timestamp, pd.Timestamp] | None,
    require_scorable: bool,
    restrict_to_cycle: bool,
    require_vegetation_horizon: bool,
) -> ForecastWindow | None:
    """One window from `frame` at `start`, or None if it fails a gate.

    Shared by `windows_from_frame`, which slides `start` over one season, and
    `windows_over_history`, which fixes the horizon and lets `start` run far
    negative so the context reaches into earlier years. Both need the same
    assembly, the same observed-fraction gate and the same cycle filters; only the
    choice of `start` differs.
    """
    from remote_sensing_crop_forecast.forecast.crop_cycle import STANDING, classify_window

    block = _block_with_partial_context(frame, start, spec.window_length)
    if len(block) < spec.window_length:
        return None
    context = context_as_of(block.iloc[: spec.context_length])
    horizon = block.iloc[spec.context_length :]

    observed_context = context["observed"].to_numpy(dtype=float)
    # Measured over the steps that exist. Padding is absence, not cloud, so
    # counting it as unobserved would reject every early window for being mostly
    # empty — which is exactly the window we added negative starts to reach.
    real_steps = observed_context[max(0, -start) :]
    if real_steps.size == 0 or real_steps.mean() < spec.min_observed_fraction:
        return None

    target_context = _select(context, spec.targets)
    # The horizon is never interpolated. It is the ground truth, and scoring
    # against filled-in values measures how smooth our filler is, not how good
    # the forecast is. Metrics skip NaN, so cloudy horizon steps simply go
    # unscored.
    target_horizon = _select(horizon, spec.targets)

    if spec.interpolate_targets:
        target_context = _interpolate_rows(target_context, spec.extrapolate_context_tail)
        if start < 0:
            # The back-fill above is meant for a cloudy start, not for steps before
            # the record exists. Left to it, a 460-step context for a 2020 forecast is
            # ~375 steps of the first observation repeated, i.e. 80 % invented; a
            # 2026 forecast has none. Training on the first and scoring on the second
            # is a mismatch the head learns from. TiRex-2 reads NaN natively, so
            # absence stays absence, same as the observed-fraction gate treats it.
            target_context[:, :-start] = np.nan

    window = ForecastWindow(
        target_context=target_context,
        target_horizon=target_horizon,
        past_context=_select(context, spec.past_covariates) if spec.past_covariates else None,
        future_full=_select(block, spec.future_covariates) if spec.future_covariates else None,
        target_names=spec.targets,
        timestamps=pd.DatetimeIndex(block.index),
        observed_context=observed_context,
        observed_horizon=horizon["observed"].to_numpy(dtype=float),
        latitude=latitude,
        longitude=longitude,
        crop_name=crop_name,
        snar_code=snar_code,
        past_covariate_names=spec.past_covariates,
        future_covariate_names=spec.future_covariates,
        record=_record(block, spec.targets[0]),
    )

    horizon_start = block.index[spec.context_length]
    horizon_end = block.index[-1]
    window = dataclasses.replace(
        window,
        regime=classify_window(horizon_start, group, collapse),
        collapse=collapse,
        emergence=span[0] if span else None,
    )

    if require_scorable and not window.scorable:
        return None
    if restrict_to_cycle and window.regime != STANDING:
        return None
    # Both ends, not just the start: a horizon that opens three weeks before the
    # collapse and runs a fortnight past it is half a forecast of stubble, and
    # averaging that in is how the post-harvest windows flattered every model in
    # docs/research/forecasting.md.
    if require_vegetation_horizon and (
        span is None or horizon_start < span[0] or horizon_end > span[1]
    ):
        return None
    return window


def _record(block: pd.DataFrame, target: str) -> np.ndarray | None:
    """`ForecastWindow.record` of one window's rows."""
    if f"{target}{AS_OF_SUFFIX}" not in block.columns:
        return None
    record: np.ndarray = block[[target, f"{target}{AS_OF_SUFFIX}"]].to_numpy(dtype=float).T
    return record


def split_by_season(
    windows: list[ForecastWindow], test_years: set[int]
) -> tuple[list[ForecastWindow], list[ForecastWindow]]:
    """Split into train and test by the year a window starts in.

    Splitting by year rather than at random is the only defensible option here.
    Sliding windows overlap, and neighbouring points share weather and phenology, so
    a random split puts near-duplicates on both sides and reports a score that will
    not survive contact with a new season.
    """
    train: list[ForecastWindow] = []
    test: list[ForecastWindow] = []
    for window in windows:
        (test if window.start_date().year in test_years else train).append(window)
    return train, test


def split_by_point(
    windows: list[ForecastWindow],
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    universe: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[ForecastWindow], list[ForecastWindow], list[ForecastWindow]]:
    """Split into train/val/test by point, never by window — for fine-tuning.

    Sliding windows from the same point overlap and are highly correlated, so a
    model fine-tuned and evaluated with windows from the same point on both sides of
    the split looks better than it is — the same reasoning as `split_by_season`,
    applied to the axis that matters for training rather than for a single backtest
    year. `(latitude, longitude)` identifies a point; two `ForecastWindow`s from the
    same `PointBundle` always carry the same pair.

    `universe` is what makes two runs comparable. Drawn from the windows alone, the
    split depends on which points happen to have produced a window, so excluding a
    year or tightening the window rule reshuffles *every* point — and a model trained
    before the change is then evaluated on points it was trained on. Passing the full
    sampled point list instead fixes each point's side once and for all, and a later
    filter only removes points from their existing bucket.
    """
    points = sorted(set(universe) if universe else {(w.latitude, w.longitude) for w in windows})
    rng = random.Random(seed)
    rng.shuffle(points)

    n_train = round(len(points) * train_fraction)
    n_val = round(len(points) * val_fraction)
    train_points = set(points[:n_train])
    val_points = set(points[n_train : n_train + n_val])

    train: list[ForecastWindow] = []
    val: list[ForecastWindow] = []
    test: list[ForecastWindow] = []
    for window in windows:
        point = (window.latitude, window.longitude)
        bucket = train if point in train_points else val if point in val_points else test
        bucket.append(window)
    return train, val, test


def group_windows_by_crop(
    windows: Sequence[ForecastWindow], include_unmapped: bool = False
) -> dict[str, list[ForecastWindow]]:
    """Bucket windows by crop group, for training one model per Kulturart.

    Deliberately *not* a splitter: it must be applied **after** `split_by_point`, to
    each side separately. Grouping first and splitting inside each group would draw a
    fresh point split per crop, and a point that carries maize in 2021 and winter
    cereal in 2023 could then land in the maize training set and the winter-cereal
    test set — the same near-duplicate leak `split_by_point` exists to prevent, let
    in through the back door. Splitting first and filtering after keeps every point
    on the side it was assigned once, whichever crop it grew.

    Windows whose crop is unmapped or missing are dropped unless `include_unmapped`,
    in which case they collect under `"unknown"`. They are never silently merged into
    a real group: a per-crop model is only meaningful for windows whose crop is known.
    """
    grouped: dict[str, list[ForecastWindow]] = {}
    for window in windows:
        group = window.crop_group
        if group is None:
            if not include_unmapped:
                continue
            group = "unknown"
        grouped.setdefault(group, []).append(window)
    return grouped


def _interpolate_rows(block: np.ndarray, extrapolate_tail: bool = False) -> np.ndarray:
    """Fill gaps within a context block, using only that block.

    Interpolating the whole series before windowing is a leak twice over: gaps in the
    context get filled from observations that lie in the horizon, and the horizon
    itself stops being ground truth. Restricting interpolation to the sliced context
    keeps the future out of it.

    Leading gaps are back-filled from the first observation, which uses no future
    information beyond the context the model already sees.

    **The trailing gap is different, and left NaN by default.** `np.interp` clamps
    outside its range, so filling it carries the last cloud-free value forward to the
    forecast date — telling the model the stand has been static for however long the
    cloud sat there. That fabrication lands on the steps the model weights most.
    Measured on all 123 winter-wheat site-years (zero-shot, univariate,
    `data/experiments/wheat_season` against `wheat_season_v2`): leaving the tail NaN
    lowers MAE at every origin — 1.556 -> 1.515 in April, 0.975 -> 0.963 in May and
    1.425 -> 1.232 in June, the origin where the last clear scene is furthest from
    the forecast date. The flag stays so that the comparison can be rerun.
    """
    filled = np.array(block, dtype=float, copy=True)
    for row in filled:
        finite = np.flatnonzero(np.isfinite(row))
        if finite.size == 0:
            continue
        positions = np.arange(row.size, dtype=float)
        interpolated = np.interp(positions, positions[finite], row[finite])
        if not extrapolate_tail:
            interpolated[finite[-1] + 1 :] = np.nan
        row[:] = interpolated
    return filled


def _select(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """Channels-first array for the requested columns, missing ones as NaN."""
    if not columns:
        return np.empty((0, len(frame)), dtype=float)
    rows = [
        frame[name].to_numpy(dtype=float) if name in frame.columns else np.full(len(frame), np.nan)
        for name in columns
    ]
    return np.vstack(rows)


def _aggregate_onto_grid(
    frame: pd.DataFrame, grid: pd.DatetimeIndex, aggregations: dict[str, Any]
) -> pd.DataFrame:
    """Bin `frame` onto `grid` — same reasoning as in `collect._aggregate_onto_grid`."""
    if frame.empty or len(grid) == 0:
        return pd.DataFrame(index=grid)

    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=1)
    edges = grid.append(pd.DatetimeIndex([grid[-1] + step]))
    positions = edges.searchsorted(frame.index, side="right") - 1
    inside = (positions >= 0) & (positions < len(grid))

    binned = frame.loc[inside].copy()
    binned["_bin"] = grid[positions[inside]]
    aggregated = binned.groupby("_bin").agg(aggregations)
    aggregated.index.name = None
    return aggregated.reindex(grid)


def _is_accumulating(column: str) -> bool:
    return any(
        token in column
        for token in ("RR", "precipitation", "radiation", "evapotranspiration", "duration")
    )


__all__ = [
    "ForecastWindow",
    "build_feature_frame",
    "build_windows",
    "context_as_of",
    "group_windows_by_crop",
    "is_named_origin",
    "split_by_point",
    "split_by_season",
    "windows_at_origins",
    "windows_from_frame",
    "windows_over_history",
]
