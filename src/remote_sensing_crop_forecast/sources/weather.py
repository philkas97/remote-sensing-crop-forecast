"""Weather at a point, from GeoSphere Austria (primary) and Open-Meteo (secondary).

GeoSphere's gridded analyses are 1 km — roughly 25x finer than ERA5 — and cover
Austria from 1961 onward, which makes them the right primary source here. Open-Meteo
fills two gaps GeoSphere does not serve: derived agronomic variables (reference
evapotranspiration, vapour pressure deficit, modelled soil moisture) and coverage
outside Austria.

Both are free and keyless, and both document rate limits without numbers, so every
call goes through the cache.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from remote_sensing_crop_forecast.models import PointQuery, WeatherSeries
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

#: SPARTACUS daily variables. RR is documented as `kg m-2`, numerically identical to mm.
GEOSPHERE_DAILY_PARAMETERS = ["TN", "TX", "TM", "RR", "SA"]

#: INCA hourly variables: temperature, relative humidity, wind, precip, global radiation.
GEOSPHERE_HOURLY_PARAMETERS = ["T2M", "RH2M", "UU", "VV", "RR", "GL"]

#: apolis daily radiation. Global horizontal irradiance is not published directly in
#: `apolis-v2`; it is the sum of the diffuse and the direct-on-horizontal components,
#: which is why both are requested and added rather than one being taken as "the"
#: radiation.
GEOSPHERE_RADIATION_PARAMETERS = ["DIF", "DIR_hori"]

#: kWh m-2 to MJ m-2. apolis publishes kWh; every downstream formula here (FAO-56,
#: the Monteith productivity integral) is in MJ, so the conversion happens once, at
#: the source boundary, per the units rule in AGENTS.md.
KWH_TO_MJ = 3.6

#: Open-Meteo daily variables chosen for agronomic value rather than completeness.
OPEN_METEO_DAILY = [
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "daylight_duration",
    "vapour_pressure_deficit_max",
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
    "soil_moisture_28_to_100cm_mean",
    "soil_temperature_0_to_7cm_mean",
]


class GeoSphereSource(HttpSource):
    """GeoSphere Austria DataHub gridded analyses, sampled at a point."""

    namespace = "geosphere"

    def fetch_daily(
        self,
        query: PointQuery,
        parameters: list[str] | None = None,
        resource: str | None = None,
    ) -> WeatherSeries:
        """SPARTACUS daily series (1 km, 1961-present)."""
        return self._fetch_timeseries(
            query,
            resource or self.settings.geosphere_daily_resource,
            parameters or GEOSPHERE_DAILY_PARAMETERS,
            mode="historical",
        )

    def fetch_hourly(
        self,
        query: PointQuery,
        parameters: list[str] | None = None,
        resource: str | None = None,
    ) -> WeatherSeries:
        """INCA hourly series (1 km, 2011-present)."""
        return self._fetch_timeseries(
            query,
            resource or self.settings.geosphere_hourly_resource,
            parameters or GEOSPHERE_HOURLY_PARAMETERS,
            mode="historical",
        )

    def fetch_forecast(
        self, query: PointQuery, parameters: list[str] | None = None
    ) -> WeatherSeries:
        """AROME numerical forecast at the point, hourly, ~60 h ahead.

        This is the source of *future* covariates: TiRex-2 accepts known-future
        inputs, and a real weather forecast is exactly that.

        Parameters are `nwp-v2`'s. `tp` is the precipitation of the hour up to its
        stamp, not a running total, and `ssrd` a flux in W m-2. A resource GeoSphere no
        longer issues still answers HTTP 200, without hours: that is an error here, so a
        retired feed is noticed instead of read as "no forecast for these dates".
        """
        resource = self.settings.geosphere_forecast_resource
        series = self._fetch_timeseries(
            query,
            resource,
            parameters or ["2t", "tp", "ssrd"],
            mode="forecast",
            with_dates=False,
        )
        if not series.timestamps:
            raise SourceError(f"GeoSphere returned no forecast hours for {resource}")
        return series

    def fetch_radiation(self, query: PointQuery) -> WeatherSeries:
        """Daily global horizontal irradiance at 100 m, in MJ m-2.

        Global radiation is the sum of the diffuse and direct-on-horizontal
        components, which apolis publishes separately; both are fetched and added
        here rather than downstream, so nothing above this layer has to know that
        `GLO` is a derived quantity in this dataset.

        Returned as `global_radiation` in MJ m-2 day-1, converted from apolis' kWh at
        the source boundary. Both source parameters are kept alongside it: the split
        between diffuse and direct matters for canopy light interception, and
        discarding it would be a one-way door.
        """
        series = self._fetch_timeseries(
            query,
            self.settings.geosphere_radiation_resource,
            GEOSPHERE_RADIATION_PARAMETERS,
            mode="historical",
        )
        diffuse = series.variables.get("DIF") or []
        direct = series.variables.get("DIR_hori") or []
        if not diffuse or not direct:
            raise SourceError(
                f"apolis returned no DIF/DIR_hori for {query.lat},{query.lon} — "
                f"got {sorted(series.variables)}"
            )

        total = [
            None if d is None or r is None else (d + r) * KWH_TO_MJ
            for d, r in zip(diffuse, direct, strict=True)
        ]
        # Renamed from the generic "geosphere": `weather_to_frame` prefixes columns
        # by source, and SPARTACUS is already using that prefix. Two series sharing it
        # collide the moment apolis and SPARTACUS ever publish the same parameter name
        # — today they do not, which is exactly when the fence is cheap to build.
        return series.model_copy(
            update={
                "source": "apolis",
                "variables": {**series.variables, "global_radiation": total},
                "units": {**series.units, "global_radiation": "MJ m-2"},
            }
        )

    def available_parameters(self, resource: str, mode: str = "historical") -> dict[str, str]:
        """Parameter name -> long name, from the resource's own metadata endpoint."""
        url = f"{self.settings.geosphere_url}/timeseries/{mode}/{resource}/metadata"
        payload = self.get_json(url)
        return {p["name"]: p.get("long_name", "") for p in payload.get("parameters", [])}

    def _fetch_timeseries(
        self,
        query: PointQuery,
        resource: str,
        parameters: list[str],
        mode: str,
        with_dates: bool = True,
    ) -> WeatherSeries:
        url = f"{self.settings.geosphere_url}/timeseries/{mode}/{resource}"
        params: dict[str, str] = {
            "parameters": ",".join(parameters),
            # The API wants "lat,lon" in that order — swapping it silently returns
            # a point outside the grid rather than an error.
            "lat_lon": f"{query.lat},{query.lon}",
            "output_format": "geojson",
        }
        cache_key: dict[str, Any] | None = None
        if with_dates:
            params["start"] = f"{query.start.isoformat()}T00:00"
            params["end"] = f"{query.end.isoformat()}T23:59"
        else:
            # A forecast call has no start/end, so without this its cache key would
            # be identical across AROME's 3-hourly reissue cycle — the default 30-day
            # TTL would then silently keep serving a forecast hours out of date.
            # Bucketing the reftime into the key forces a refetch once a new cycle
            # begins.
            cache_key = {"url": url, **params, "reftime_bucket": _forecast_reftime_bucket()}

        payload = self.get_json(url, params, cache_key=cache_key)
        return self._parse(payload, resource)

    @staticmethod
    def _parse(payload: dict[str, Any], resource: str) -> WeatherSeries:
        features = payload.get("features") or []
        if not features:
            raise SourceError(f"GeoSphere returned no feature for {resource}")

        raw_parameters = features[0].get("properties", {}).get("parameters", {})
        variables: dict[str, list[float | None]] = {}
        units: dict[str, str] = {}
        for name, entry in raw_parameters.items():
            # The API emits float noise (14.200000211596487 for 14.2); rounding here
            # keeps cached payloads and downstream features readable.
            variables[name] = [
                None if v is None else round(float(v), 4) for v in entry.get("data", [])
            ]
            units[name] = _normalise_unit(entry.get("unit", ""))

        return WeatherSeries(
            source="geosphere",
            resource=resource,
            timestamps=[_parse_timestamp(t) for t in payload.get("timestamps", [])],
            variables=variables,
            units=units,
        )


class OpenMeteoSource(HttpSource):
    """Open-Meteo ERA5 archive and forecast, for derived agronomic variables."""

    namespace = "open_meteo"

    def fetch_daily(self, query: PointQuery, variables: list[str] | None = None) -> WeatherSeries:
        """Daily archive series. Note the ~5 day latency of the ERA5 backend."""
        variables = variables or OPEN_METEO_DAILY
        payload = self.get_json(
            self.settings.open_meteo_archive_url,
            {
                "latitude": query.lat,
                "longitude": query.lon,
                "start_date": query.start.isoformat(),
                "end_date": query.end.isoformat(),
                "daily": ",".join(variables),
                "timezone": "UTC",
            },
        )
        return self._parse(payload, "archive", "daily")

    def fetch_forecast(
        self, query: PointQuery, variables: list[str] | None = None, days: int = 16
    ) -> WeatherSeries:
        """Daily forecast series, for known-future covariates outside Austria."""
        variables = variables or OPEN_METEO_DAILY
        payload = self.get_json(
            self.settings.open_meteo_forecast_url,
            {
                "latitude": query.lat,
                "longitude": query.lon,
                "daily": ",".join(variables),
                "forecast_days": days,
                "timezone": "UTC",
            },
        )
        return self._parse(payload, "forecast", "daily")

    @staticmethod
    def _parse(payload: dict[str, Any], resource: str, block: str) -> WeatherSeries:
        data = payload.get(block)
        if not data:
            raise SourceError(f"Open-Meteo response has no '{block}' block")

        times = data.pop("time", [])
        units = {
            k.removeprefix(f"{block}_"): v for k, v in (payload.get(f"{block}_units") or {}).items()
        }
        variables = {
            name: [None if v is None else float(v) for v in values] for name, values in data.items()
        }
        return WeatherSeries(
            source="open_meteo",
            resource=resource,
            timestamps=[_parse_timestamp(t) for t in times],
            variables=variables,
            units={k: _normalise_unit(v) for k, v in units.items()},
        )


def growing_degree_days(
    tmin: list[float | None],
    tmax: list[float | None],
    base: float = 5.0,
    cap: float | None = 30.0,
) -> list[float | None]:
    """Daily growing degree days from min/max temperature.

    The single most predictive weather feature for crop phenology: development is
    driven by accumulated heat, not elapsed days. `base` is crop-specific (5 degC
    for cereals, 10 degC for maize); `cap` truncates tmax because development does
    not keep accelerating above roughly 30 degC.

    A missing day yields None, and NaN counts as missing. Testing for None alone is
    not enough: callers reading a pandas column get `float('nan')` rather than None
    for a gap, and NaN would survive the arithmetic only to be swallowed by the final
    `max(0.0, ...)` — Python returns 0.0 there, because every comparison against NaN
    is False. A day with no measurement would then be indistinguishable from a
    genuinely cold one, which is the difference between "no heat" and "no data".
    """
    if len(tmin) != len(tmax):
        raise ValueError("tmin and tmax must have equal length")

    out: list[float | None] = []
    for lo, hi in zip(tmin, tmax, strict=True):
        if lo is None or hi is None or not math.isfinite(lo) or not math.isfinite(hi):
            out.append(None)
            continue
        capped_hi = min(hi, cap) if cap is not None else hi
        out.append(max(0.0, (capped_hi + max(lo, base)) / 2.0 - base))
    return out


def _normalise_unit(unit: str) -> str:
    """Map provider unit spellings onto one vocabulary.

    SPARTACUS/INCA spell it "degC"; AROME (`nwp-v2`) spells the same unit "degree
    Celsius" — verified live, see docs/research/data-sources.md #2.1.
    """
    return {
        "kg m-2": "mm",
        "degC": "degC",
        "°C": "degC",
        "degree Celsius": "degC",
    }.get(unit, unit)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _forecast_reftime_bucket() -> str:
    """Current UTC time floored to AROME's 3-hourly reissue cycle (00/03/.../21)."""
    now = datetime.now(UTC)
    return now.replace(hour=(now.hour // 3) * 3, minute=0, second=0, microsecond=0).isoformat()


__all__ = [
    "GEOSPHERE_DAILY_PARAMETERS",
    "GEOSPHERE_HOURLY_PARAMETERS",
    "OPEN_METEO_DAILY",
    "GeoSphereSource",
    "OpenMeteoSource",
    "growing_degree_days",
]
