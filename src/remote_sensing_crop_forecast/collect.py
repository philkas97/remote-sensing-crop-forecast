"""Orchestration: a point query in, a `PointBundle` out.

This layer composes sources. It performs no HTTP and knows no provider field names —
if a provider's vocabulary appears here, it belongs in `sources/` instead.

Partial results are the design: a bundle whose soil lookup failed but whose satellite
time series succeeded is still useful, so source failures are recorded in
`PointBundle.errors` rather than raised.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Set
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.models import PointBundle, PointQuery, WeatherSeries
from remote_sensing_crop_forecast.sources import (
    EbodSource,
    GeoSphereSource,
    InvekosSource,
    OpenMeteoSource,
    Sentinel1Source,
    Sentinel2Source,
    SoilGridsSource,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Cache namespace of the assembled site bundles (`PointCollector.collect_site`).
SITE_NAMESPACE = "site"


class PointCollector:
    """Fetches every domain for a point and assembles the bundle."""

    def __init__(
        self, settings: Settings | None = None, clock: Callable[[], float] = time.time
    ) -> None:
        self.settings = settings or default_settings
        self.cache = JsonCache(self.settings, clock=clock)
        self.sentinel2 = Sentinel2Source(self.settings)
        self.sentinel1 = Sentinel1Source(self.settings)
        self.geosphere = GeoSphereSource(self.settings)
        self.open_meteo = OpenMeteoSource(self.settings)
        self.soilgrids = SoilGridsSource(self.settings)
        self.ebod = EbodSource(self.settings)
        self.invekos = InvekosSource(self.settings)

    def collect(
        self,
        query: PointQuery,
        include_satellite: bool = True,
        include_radar: bool = False,
        include_weather: bool = True,
        include_soil: bool = True,
        include_radiation: bool = False,
        include_hourly: bool = False,
        include_crop: bool = True,
        bands: list[str] | None = None,
        max_scenes: int | None = None,
    ) -> PointBundle:
        """Assemble a bundle, fetching the four domains concurrently.

        The domains are independent and each is dominated by network latency, so they
        run in parallel. Within the satellite domain the COG reads are sequential per
        scene — parallelising those too would multiply our request rate against a
        public endpoint for little wall-clock gain on a single point.
        """
        bundle = PointBundle(query=query)

        tasks: dict[str, Callable[[], Any]] = {}
        if include_satellite:
            tasks["sentinel2"] = lambda: self.sentinel2.fetch(
                query, bands=bands, max_scenes=max_scenes
            )
        if include_radar:
            tasks["sentinel1"] = lambda: self.sentinel1.fetch(query, max_scenes=max_scenes)
        if include_weather:
            tasks["geosphere"] = lambda: self.geosphere.fetch_daily(query)
            tasks["open_meteo"] = lambda: self.open_meteo.fetch_daily(query)
        if include_radiation:
            # apolis, 100 m. Replaces Open-Meteo's shortwave sum, which is the
            # variable a 10 000-point collection ran out of quota on.
            tasks["apolis"] = lambda: self.geosphere.fetch_radiation(query)
        if include_hourly:
            # INCA, for the humidity and wind that Penman-Monteith needs and
            # SPARTACUS does not carry. Costs ~50 s per seven-year point against
            # ~2 s for the daily resources, which is why it is opt-in.
            tasks["inca"] = lambda: self.geosphere.fetch_hourly(query)
        if include_soil:
            tasks["soilgrids"] = lambda: self.soilgrids.fetch(query)
            tasks["ebod"] = lambda: self.ebod.fetch(query)
        if include_crop:
            tasks["invekos"] = lambda: self.invekos.fetch(query)

        results: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=len(tasks) or 1) as pool:
            futures = {name: pool.submit(fn) for name, fn in tasks.items()}
            for name, future in futures.items():
                try:
                    results[name] = future.result()
                except Exception as exc:
                    logger.warning("source %s failed: %s", name, exc)
                    bundle.errors[name] = f"{type(exc).__name__}: {exc}"

        if "sentinel2" in results:
            bundle.observations = results["sentinel2"]
        if "sentinel1" in results:
            bundle.radar = results["sentinel1"]
        for name in ("geosphere", "open_meteo", "apolis"):
            if name in results:
                bundle.weather.append(results[name])
        if "inca" in results:
            # Aggregated here rather than stored hourly: everything downstream works
            # on a daily grid, and carrying 61 000 hourly rows per point into a
            # PointBundle would multiply its cached size for no gain.
            bundle.weather.append(daily_from_hourly(results["inca"]))
        for name in ("soilgrids", "ebod"):
            if name in results:
                bundle.soil.append(results[name])
        if "invekos" in results:
            bundle.crops = results["invekos"]

        return bundle

    def collect_site(self, query: PointQuery, needed: Set[str]) -> PointBundle:
        """Weather, soil and crop rotation at the point (no satellite), kept on disk.

        Each response is cached by its source already; this keeps the assembled bundle
        too, per point and date range, so a repeat request in any process neither
        decodes the eBOD tiles again nor repeats a request that was refused. A range
        still open (`JsonCache.get_range`) is assembled again after a few hours. A
        bundle short of one of the `needed` sources is returned but not kept: the
        next request tries that source again.
        """
        params = {
            "lat": query.lat,
            "lon": query.lon,
            "start": query.start.isoformat(),
            "end": query.end.isoformat(),
            "sources": ["weather", "soil", "crop"],
        }
        cached = self.cache.get_range(SITE_NAMESPACE, params, query.end)
        if cached is not None:
            return PointBundle.model_validate(cached)
        bundle = self.collect(query, include_satellite=False, include_soil=True)
        if not set(bundle.errors) & set(needed):
            self.cache.set_range(SITE_NAMESPACE, params, query.end, bundle.model_dump(mode="json"))
        return bundle

    def close(self) -> None:
        for source in (
            self.geosphere,
            self.open_meteo,
            self.soilgrids,
            self.ebod,
            self.invekos,
        ):
            source.close()

    def __enter__(self) -> PointCollector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def observations_to_frame(bundle: PointBundle, usable_only: bool = True) -> pd.DataFrame:
    """Satellite observations as a time-indexed frame of bands and indices.

    Rows are acquisitions, columns are `B*` reflectances and index names. The
    `usable` column records the SCL verdict, so callers that keep cloudy rows can
    still tell them apart.
    """
    source = bundle.usable_observations if usable_only else bundle.observations
    rows: list[dict[str, Any]] = []
    for observation in source:
        row: dict[str, Any] = {
            "datetime": observation.datetime,
            "item_id": observation.item_id,
            "usable": observation.is_usable,
            "scene_class": observation.scene_class.name if observation.scene_class else None,
        }
        row.update(observation.reflectance)
        row.update(observation.indices)
        row.update(observation.biophysical)
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.set_index("datetime").sort_index()


def daily_from_hourly(series: WeatherSeries) -> WeatherSeries:
    """INCA hourly reduced to the daily quantities FAO-56 needs.

    Three reductions, each chosen by what the variable is used for rather than by
    convenience:

    * **Humidity** — daily mean. It enters the vapour-pressure deficit, which FAO-56
      builds from a daily mean actual vapour pressure.
    * **Wind** — daily mean of the *speed*, computed per hour as `sqrt(UU^2 + VV^2)`
      before averaging. Averaging the components first would let a day that blows
      east all morning and west all afternoon come out calm, which is the opposite of
      its evaporative demand.
    * **Temperature and precipitation** — min/max/mean and sum, kept because they let
      a point be complete from INCA alone when SPARTACUS is unavailable.

    The source is renamed to `inca` so `weather_to_frame`'s per-source column prefix
    keeps these apart from SPARTACUS' `geosphere_TX` and friends.
    """
    frame = pd.DataFrame(series.variables, index=_naive_utc_index(series.timestamps))
    daily: dict[str, list[float | None]] = {}

    if "RH2M" in frame:
        daily["rh_mean"] = frame["RH2M"].resample("1D").mean().tolist()
    if "UU" in frame and "VV" in frame:
        speed = np.hypot(frame["UU"].to_numpy(dtype=float), frame["VV"].to_numpy(dtype=float))
        daily["wind_mean"] = pd.Series(speed, index=frame.index).resample("1D").mean().tolist()
    if "T2M" in frame:
        resampled = frame["T2M"].resample("1D")
        daily["t_min"] = resampled.min().tolist()
        daily["t_max"] = resampled.max().tolist()
        daily["t_mean"] = resampled.mean().tolist()
    if "RR" in frame:
        daily["precipitation"] = frame["RR"].resample("1D").sum(min_count=1).tolist()

    index = frame.resample("1D").mean().index
    return WeatherSeries(
        source="inca",
        resource=series.resource,
        timestamps=[stamp.to_pydatetime() for stamp in index],
        variables=daily,
        units={
            "rh_mean": "percent",
            "wind_mean": "m s-1",
            "t_min": "degC",
            "t_max": "degC",
            "t_mean": "degC",
            "precipitation": "mm",
        },
    )


def weather_to_frame(bundle: PointBundle, source: str | None = None) -> pd.DataFrame:
    """Weather series as one time-indexed frame, columns prefixed by source."""
    frames: list[pd.DataFrame] = []
    for series in bundle.weather:
        if source is not None and series.source != source:
            continue
        if not series.timestamps:
            continue
        # GeoSphere timestamps carry a UTC offset, Open-Meteo's do not. Concatenating
        # the two raises rather than misaligning, so normalise every index to naive
        # UTC here — the one place that sees series from more than one provider.
        frame = pd.DataFrame(series.variables, index=_naive_utc_index(series.timestamps))
        frame.columns = [f"{series.source}_{c}" for c in frame.columns]
        frames.append(frame)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


def build_growth_series(
    bundle: PointBundle,
    index: str = "ndvi",
    freq: str = "5D",
    interpolate: bool = True,
) -> pd.DataFrame:
    """A regularly spaced vegetation-index series, ready for TiRex-2.

    Sentinel-2 observations are irregular and cloud-gapped; TiRex-2 expects an even
    cadence. This resamples onto `freq` and interpolates the gaps, while keeping an
    `observed` mask column so the model can distinguish a real measurement from an
    interpolated one. Feeding interpolated values without that mask teaches the model
    that smooth stretches are real signal.

    Returns columns: `<index>` (the target), `observed` (1/0), and any weather
    variables aligned onto the same grid as candidate covariates.
    """
    frame = observations_to_frame(bundle, usable_only=True)
    if frame.empty or index not in frame.columns:
        return pd.DataFrame()

    series = frame[index].dropna()
    if series.empty:
        return pd.DataFrame()

    # tz-naive UTC so satellite timestamps and daily weather dates align.
    series.index = _naive_utc_index(series.index)

    # `resample` rather than manual binning: it keeps empty bins (which become the
    # gaps the mask records) and is left-closed, so an observation landing exactly on
    # a grid boundary is counted rather than dropped. Several acquisitions can fall
    # in one bin, and their mean beats picking one arbitrarily.
    binned = series.resample(freq).mean()

    out = pd.DataFrame({index: binned})
    out["observed"] = out[index].notna().astype(int)
    if interpolate:
        out[index] = out[index].interpolate(method="time", limit_direction="both")

    weather = weather_to_frame(bundle)
    if not weather.empty:
        # Sums accumulate over the bin, states are averaged. Averaging a
        # precipitation sum would silently understate rainfall by the bin width.
        aggregations = {
            column: ("sum" if _is_accumulating(column) else "mean") for column in weather.columns
        }
        resampled = _aggregate_onto_grid(weather, out.index, aggregations)
        out = out.join(resampled, how="left")

    return out


def date_range_for_season(
    year: int, start_month: int = 1, end_month: int = 12
) -> tuple[date, date]:
    """Inclusive date bounds for a growing season."""
    start = date(year, start_month, 1)
    if end_month == 12:
        end = date(year, 12, 31)
    else:
        end = date(year, end_month + 1, 1) - timedelta(days=1)
    return start, end


def _aggregate_onto_grid(
    frame: pd.DataFrame, grid: pd.DatetimeIndex, aggregations: dict[str, str]
) -> pd.DataFrame:
    """Aggregate `frame` into the bins defined by `grid`.

    Resampling the weather independently is not enough: pandas anchors each resample
    to its own origin, so weather bins land between the observation bins and the
    join yields nothing but NaN. (`resample(origin=...)` does not help — it is
    ignored for day-and-longer frequencies.) Assigning rows to the observation grid
    directly makes alignment true by construction, for any cadence.

    Bin `i` covers `[grid[i], grid[i + 1])`, and the final bin extends by the same
    step so the last observation's weather is not silently dropped.
    """
    if frame.empty or len(grid) == 0:
        return pd.DataFrame(index=grid)

    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(days=1)
    edges = grid.append(pd.DatetimeIndex([grid[-1] + step]))

    # searchsorted with side="right" gives the 1-based bin, so subtract one; rows
    # before the first edge get -1 and are dropped along with rows past the last.
    positions = edges.searchsorted(frame.index, side="right") - 1
    inside = (positions >= 0) & (positions < len(grid))

    binned = frame.loc[inside].copy()
    binned["_bin"] = grid[positions[inside]]

    aggregated = binned.groupby("_bin").agg(aggregations)
    aggregated.index.name = None
    return aggregated.reindex(grid)


def _naive_utc_index(timestamps: Any) -> pd.DatetimeIndex:
    """A tz-naive UTC DatetimeIndex, whatever mix of offsets went in.

    Sources disagree about timezone awareness, and pandas refuses to compare aware
    with naive timestamps rather than silently misaligning them. Converting to UTC
    before dropping the offset keeps the instants correct.
    """
    index = pd.DatetimeIndex(timestamps)
    if index.tz is not None:
        return index.tz_convert("UTC").tz_localize(None)
    return index


def _is_accumulating(column: str) -> bool:
    """Whether a weather column is a flux to be summed rather than a state."""
    return any(
        token in column
        for token in ("RR", "precipitation", "radiation", "evapotranspiration", "duration")
    )


__all__ = [
    "PointCollector",
    "build_growth_series",
    "date_range_for_season",
    "observations_to_frame",
    "weather_to_frame",
]
