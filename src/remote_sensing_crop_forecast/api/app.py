"""FastAPI application for the field explorer.

Thin by design. Every endpoint validates, delegates to the library, and shapes the
response; none of them contain remote-sensing logic. That keeps the API from becoming
a second, divergent implementation of what the package already does.

Two endpoints do real work and are slow on a cold cache: parcel lookup is a live
INVEKOS query, and grid extraction reads Sentinel-2. Both are cached on disk, so the
second request for the same field is fast. The frontend is expected to show that
waiting honestly rather than pretending it is instant.
"""

from __future__ import annotations

import functools
import logging
import math
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from shapely.errors import ShapelyError

from remote_sensing_crop_forecast import __version__
from remote_sensing_crop_forecast.api.precomputed import (
    Lookup,
    OutlookEntry,
    cached_outlooks,
    fresh_entry,
    model_fingerprint,
)
from remote_sensing_crop_forecast.api.schemas import (
    MAX_HORIZON,
    AlertResponse,
    CellResponse,
    ContextResponse,
    CropDateResponse,
    CropYear,
    EventResponse,
    Fan,
    ForecastMapRequest,
    ForecastMapResult,
    ForecastRequest,
    ForecastResponse,
    GridRequest,
    GridResponse,
    HealthResponse,
    HistoryResponse,
    MapFailure,
    MapPixel,
    MapProgress,
    ParcelProperties,
    SoilLayerResponse,
    SoilResponse,
    WeatherSeriesResponse,
)
from remote_sensing_crop_forecast.cache import JsonCache
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.field import DEFAULT_EDGE_BUFFER_M, FieldExtractor
from remote_sensing_crop_forecast.forecast.departure import (
    SHIPPED_SKILL,
    AlertRule,
    DepartureAlert,
)
from remote_sensing_crop_forecast.models import PointBundle, PointQuery, SoilProfile, WeatherSeries
from remote_sensing_crop_forecast.sources import (
    EbodSource,
    GeoSphereSource,
    InvekosSource,
    OpenMeteoSource,
    SoilGridsSource,
)
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.crop import crop_group, has_single_growth_curve

if TYPE_CHECKING:
    from remote_sensing_crop_forecast.forecast.crops import CropCalendar
    from remote_sensing_crop_forecast.forecast.field_outlook import FieldOutlook, FieldSeries
    from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel
    from remote_sensing_crop_forecast.pixels import SeasonParcel
from remote_sensing_crop_forecast.sources.weather import growing_degree_days

logger = logging.getLogger(__name__)

#: Licence notices that must accompany anything shown to a user.
ATTRIBUTIONS = [
    "Contains modified Copernicus Sentinel data",
    "Crop parcels: Agrarmarkt Austria (AMA), CC BY 4.0",
    "Basemap: basemap.at, CC BY 4.0",
]

#: The largest bbox we will hand to INVEKOS, in square degrees. A whole-country
#: request would return hundreds of thousands of polygons and help nobody.
MAX_BBOX_AREA = 0.05


def create_app() -> FastAPI:
    app = FastAPI(
        title="remote-sensing-crop-forecast field explorer",
        description="Sentinel-2, weather, soil and crop data for Austrian fields.",
        version=__version__,
    )

    # The frontend is served from a different origin in development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    extractor = FieldExtractor()
    invekos = InvekosSource()

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            collection=settings.s2_collection,
            cache_dir=str(settings.cache_dir),
            forecasting_available=_forecasting_available(),
        )

    @app.get("/api/parcels")
    def parcels(
        min_lon: float = Query(..., ge=-180, le=180),
        min_lat: float = Query(..., ge=-90, le=90),
        max_lon: float = Query(..., ge=-180, le=180),
        max_lat: float = Query(..., ge=-90, le=90),
        year: int = Query(default=2024, ge=2015, le=2026),
        limit: int = Query(default=300, ge=1, le=2000),
    ) -> dict[str, Any]:
        """INVEKOS parcels intersecting a bbox, as GeoJSON.

        Proxied rather than called from the browser: the LFRZ service sends no CORS
        headers, and going through here also means the response is cached once for
        every user instead of once per browser.
        """
        if max_lon <= min_lon or max_lat <= min_lat:
            raise HTTPException(400, "max_lon/max_lat must exceed min_lon/min_lat")

        area = (max_lon - min_lon) * (max_lat - min_lat)
        if area > MAX_BBOX_AREA:
            raise HTTPException(
                400,
                f"bbox covers {area:.3f} square degrees, limit is {MAX_BBOX_AREA}. "
                "Zoom in — a wider view would return more parcels than can be drawn.",
            )

        collection_keys = invekos.collection_keys(year)
        for key in collection_keys:
            collection = settings.invekos_collection_template.format(key=key)
            try:
                payload = invekos.get_json(
                    f"{settings.invekos_url}/collections/{collection}/items",
                    {
                        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
                        "limit": limit,
                        "f": "application/geo+json",
                    },
                )
            except SourceError as exc:
                logger.info("INVEKOS %s unavailable: %s", key, exc)
                continue

            features = [_to_feature(feature) for feature in (payload.get("features") or [])]
            if features:
                return {
                    "type": "FeatureCollection",
                    "features": features,
                    "year": year,
                    "release": key,
                    "attributions": ATTRIBUTIONS,
                }

        return {
            "type": "FeatureCollection",
            "features": [],
            "year": year,
            "release": collection_keys[0],
            "attributions": ATTRIBUTIONS,
        }

    @app.post("/api/grid", response_model=GridResponse)
    def grid(request: GridRequest) -> GridResponse:
        """Evaluate one field on a grid.

        Slow on a cold cache — tens of seconds for a season — because it reads one
        window per band per scene from Sentinel-2. Warm it is under a second.
        """
        if request.end < request.start:
            raise HTTPException(400, "end must not precede start")
        if (request.end - request.start).days > 400:
            raise HTTPException(400, "date range is limited to 400 days per request")

        unknown = [m for m in request.metrics if m not in _known_metrics()]
        if unknown:
            raise HTTPException(400, f"unknown metrics: {unknown}")

        try:
            result = extractor.extract(
                request.geometry,
                request.start,
                request.end,
                cell_size_m=request.cell_size_m,
                metrics=request.metrics,
                max_scenes=request.max_scenes,
                edge_buffer_m=request.edge_buffer_m,
            )
        except (ShapelyError, ValueError, AttributeError, KeyError, TypeError) as exc:
            # ShapelyError is the one that is easy to miss: a bad `type` field raises
            # GeometryTypeError, which is none of the builtin exception types, so
            # without it a malformed geometry becomes a 500 instead of a clear 400.
            raise HTTPException(400, f"invalid geometry: {exc}") from exc

        return GridResponse(
            rows=result.rows,
            cols=result.cols,
            cell_size_m=request.cell_size_m,
            bounds=result.bounds,
            dates=result.dates,
            metrics=result.metrics,
            cells=[
                CellResponse(
                    row=cell.row,
                    col=cell.col,
                    bounds=cell.bounds,
                    polygon=cell.polygon,
                    coverage=round(cell.coverage, 3),
                    pixels=cell.pixel_count,
                    extrapolated=cell.extrapolated,
                    metrics=cell.metrics,
                )
                for cell in result.cells
            ],
            field_mean={m: result.field_mean(m) for m in result.metrics},
            scene_count=result.scene_count,
            usable_scene_count=result.usable_scene_count,
            edge_buffer_m=result.edge_buffer_m,
            extrapolated_cells=sum(1 for cell in result.cells if cell.extrapolated),
            attributions=ATTRIBUTIONS,
        )

    @app.post("/api/forecast", response_model=ForecastResponse)
    def forecast(request: ForecastRequest) -> ForecastResponse:
        """Forecast a series forward with TiRex-2.

        Takes the series the client already has rather than recomputing it, so the
        user can forecast a single cell or the field mean without another extraction.
        """
        if len(request.dates) != len(request.values):
            raise HTTPException(400, "dates and values must have equal length")

        observed = [v for v in request.values if v is not None]
        if len(observed) < 4:
            raise HTTPException(
                400,
                f"only {len(observed)} observed values — need at least 4 to forecast. "
                "Widen the date range or pick a less cloudy period.",
            )

        try:
            season = _run_season_forecast(request)
            if season is not None:
                return season
            return _run_forecast(request)
        except ImportError as exc:
            raise HTTPException(
                503,
                "forecasting is not installed — run `uv sync --all-extras` to add "
                "TiRex-2 and torch",
            ) from exc

    @app.get("/api/context", response_model=ContextResponse)
    def context(
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
        year: int = Query(default=2024, ge=1961, le=2026),
        history_years: int = Query(
            default=10, ge=1, le=12, description="How far back the crop rotation goes"
        ),
    ) -> ContextResponse:
        """Weather, soil and crop rotation for one point.

        Everything that explains a growth curve but is not the curve itself. Failures
        are reported per source rather than raised: a missing soil profile should not
        cost the user their weather.
        """
        query = PointQuery(lat=lat, lon=lon, start=date(year, 1, 1), end=date(year, 12, 31))
        errors: dict[str, str] = {}

        weather: list[WeatherSeriesResponse] = []
        daily: WeatherSeries | None = None
        weather_sources: list[tuple[str, Callable[[], WeatherSeries]]] = [
            ("geosphere", lambda: GeoSphereSource().fetch_daily(query)),
            ("open_meteo", lambda: OpenMeteoSource().fetch_daily(query)),
        ]
        for label, fetch_weather in weather_sources:
            try:
                series = fetch_weather()
            except (SourceError, ValueError) as exc:
                errors[label] = str(exc)
                continue
            if label == "geosphere":
                daily = series
            weather.append(
                WeatherSeriesResponse(
                    source=series.source,
                    resource=series.resource,
                    dates=[stamp.date() for stamp in series.timestamps],
                    variables=series.variables,
                    units=series.units,
                )
            )

        soil: list[SoilResponse] = []
        soil_sources: list[tuple[str, Callable[[], SoilProfile]]] = [
            ("soilgrids", lambda: SoilGridsSource().fetch(query)),
            ("ebod", lambda: EbodSource().fetch(query)),
        ]
        for label, fetch_soil in soil_sources:
            try:
                profile = fetch_soil()
            except (SourceError, ValueError) as exc:
                errors[label] = str(exc)
                continue
            soil.append(
                SoilResponse(
                    source=profile.source,
                    layers=[
                        SoilLayerResponse(
                            top_cm=layer.top_cm,
                            bottom_cm=layer.bottom_cm,
                            properties=layer.properties,
                        )
                        for layer in profile.layers
                    ],
                    site=profile.site,
                    units=profile.units,
                )
            )

        crops: list[CropYear] = []
        try:
            history = PointQuery(
                lat=lat,
                lon=lon,
                start=date(year - history_years + 1, 1, 1),
                end=date(year, 12, 31),
            )
            for parcel in InvekosSource().fetch(history):
                crops.append(
                    CropYear(
                        year=parcel.year,
                        snar_code=parcel.snar_code,
                        crop_name=parcel.crop_name,
                        crop_group=crop_group(parcel.snar_code),
                        area_ha=parcel.area_ha,
                        organic=parcel.organic,
                    )
                )
        except (SourceError, ValueError) as exc:
            errors["invekos"] = str(exc)

        return ContextResponse(
            lat=lat,
            lon=lon,
            weather=weather,
            soil=soil,
            crops=crops,
            derived=_derived_weather(daily),
            errors=errors,
            attributions=ATTRIBUTIONS,
        )

    @app.get("/api/history", response_model=HistoryResponse)
    def history(
        start: Annotated[date, Query(description="Start of the range being forecast")],
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
        end: Annotated[date | None, Query(description="End of that range")] = None,
        years: int = Query(default=DEFAULT_HISTORY_YEARS, ge=1, le=6),
        metric: str = "lai",
    ) -> HistoryResponse:
        """The field centre's earlier seasons, for a season forecast to use.

        Slow on a cold cache — minutes for several years of Sentinel-2 at one point —
        which is why the web app calls it in the background as soon as a field is open
        and asks for a forecast with `history_years` only once it has answered. It warms
        exactly the caches that forecast reads.
        """
        from remote_sensing_crop_forecast.forecast.correction import field_memory
        from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow

        errors: dict[str, str] = {}
        dates: list[date] = []
        values: list[float | None] = []
        try:
            dates, values = _point_history(round(lat, 5), round(lon, 5), start.year, years, metric)
        except (SourceError, ValueError) as exc:
            errors["sentinel2"] = str(exc)
        crops: dict[int, str] = {}
        attributions: list[str] = []
        try:
            bundle = _site_bundle(
                round(lat, 5), round(lon, 5), start.year - years, (end or start).year
            )
            crops = {p.year: p.snar_code for p in bundle.crops if p.snar_code}
            errors.update(bundle.errors)
            attributions = bundle.attributions()
        except (SourceError, ValueError) as exc:
            errors["site"] = str(exc)

        seasons = 0
        model = _season_model()
        if dates and model is not None:
            import numpy as np
            import pandas as pd

            stamps = pd.DatetimeIndex([pd.Timestamp(d) for d in dates] + [pd.Timestamp(start)])
            window = ForecastWindow(
                target_context=np.asarray([[np.nan if v is None else v for v in values]]),
                target_horizon=np.full((1, 1), np.nan),
                past_context=None,
                future_full=None,
                target_names=(metric,),
                timestamps=stamps,
                observed_context=np.ones(len(dates)),
                observed_horizon=np.zeros(1),
                latitude=lat,
                longitude=lon,
            )
            seasons = field_memory(window, crops, model.climatologies(), metric)[1]
        if dates:
            attributions = ["Contains modified Copernicus Sentinel data", *attributions]
        return HistoryResponse(
            lat=lat,
            lon=lon,
            metric=metric,
            dates=dates,
            values=[None if v is None else round(v, 4) for v in values],
            crops=crops,
            seasons=seasons,
            errors=errors,
            attributions=list(dict.fromkeys(attributions)),
        )

    @app.post(
        "/api/forecast-map",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "Newline-delimited JSON: `MapProgress` lines while the "
                "map is computed, then one `ForecastMapResult` or `MapFailure` line.",
                "content": {"application/x-ndjson": {}},
            }
        },
    )
    def forecast_map(request: ForecastMapRequest) -> StreamingResponse:
        """A season forecast for every interior pixel of a field (ADR-0017).

        Reads the field's 10 m grid from the first pixel season to the forecast date in
        one go, forecasts the field mean with the season model, then every interior
        pixel with the same model on its own curve. Minutes on a cold cache, so it
        streams its progress: one JSON object per line, the last one the map or the
        reason there is none. Edge pixels, and pixels with too little history, are
        returned without a forecast. A finished map is kept on disk.
        """
        plan = _map_plan(request)
        return StreamingResponse(
            _stream(lambda emit: _run_forecast_map(plan, emit)),
            media_type="application/x-ndjson",
        )

    return app


def _derived_weather(series: WeatherSeries | None) -> dict[str, list[float | None]]:
    """Growing degree days and their running total.

    Phenology follows accumulated warmth rather than elapsed days, so the cumulative
    curve is the one that lines up with what the crop is actually doing — far more
    than a calendar axis does.
    """
    if series is None:
        return {}

    tn = series.variables.get("TN")
    tx = series.variables.get("TX")
    if tn is None or tx is None:
        return {}

    daily = growing_degree_days(tn, tx, base=5.0)
    cumulative: list[float | None] = []
    running = 0.0
    for value in daily:
        if value is not None:
            running += value
        cumulative.append(round(running, 1))

    return {
        "gdd": [None if v is None else round(v, 2) for v in daily],
        "gdd_cumulative": cumulative,
    }


#: Horizon in steps when the client asks for "to the end of the season" (0) and the
#: crop has no calendar to say where that is.
DEFAULT_AUTO_HORIZON = 18


@functools.cache
def _season_model() -> Any:
    """The crop-calendar model shipped with the package, loaded once."""
    from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel

    return CropSeasonModel.load_default()


@functools.cache
def _tirex() -> Any:
    """One TiRex-2 instance per process: loading 82.5M parameters per request would
    dominate every forecast. Raises ImportError without the `forecast` extra."""
    import tirex2  # noqa: F401  — fail here, not inside the first prediction

    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    return TiRexForecaster()


def _run_season_forecast(request: ForecastRequest) -> ForecastResponse | None:
    """Forecast in the crop's calendar, or `None` when the crop or metric has none.

    The model measured best on held-out seasons for every crop
    (`scripts/crop_backtest.py`, `docs/results/`): the climatology anchored at the
    last clear scene, shifted by a correction learned from TiRex-2's forecasts and the
    field's earlier seasons. Without TiRex-2 installed it is the anchored climatology
    alone, which is still the strongest baseline measured — so a forecast is
    available without torch.

    A field the weekly precompute covered is answered from its file when the outlook
    there is fresh for this request (`precomputed.fresh_entry`); the response is the
    same, with `precomputed_at` set.
    """
    from remote_sensing_crop_forecast.forecast.season_model import CORRECTION_TARGET

    model = _season_model()
    profile = None if model is None else model.profile_for(request.snar_code)
    if profile is None or request.metric not in profile.climatology.tables:
        return None

    inputs = _season_inputs(request, profile)
    entry = _fresh_precomputed(inputs, model)
    if entry is None:
        outlook, field_errors, tirex_installed = _live_outlook(inputs, model, profile)
        precomputed_at = None
    else:
        outlook, field_errors = entry.outlook, entry.field_errors
        # Uncorrected LAI from a model with a correction: TiRex-2 was missing then.
        tirex_installed = (
            outlook.corrected or request.metric != CORRECTION_TARGET or model.correction is None
        )
        precomputed_at = entry.computed_at
    return _season_response(inputs, profile, outlook, field_errors, tirex_installed, precomputed_at)


@dataclass(frozen=True)
class _SeasonInputs:
    """A season request on its grid: cut at the hindcast date when the season was
    over, haze spikes struck with the scenes up to then, binned to `freq_days`.

    `grid_known` is each step's value as known at its own end (`quality.as_of`), for the
    outlooks of earlier steps the alert compares with."""

    request: ForecastRequest
    hindcast_from: date | None
    grid_dates: list[date]
    grid_values: list[float | None]
    grid_known: list[float | None]

    @property
    def last_observation(self) -> tuple[date, float] | None:
        """The latest grid step with a clear observation, and its value."""
        return next(
            (
                (day, value)
                for day, value in zip(
                    reversed(self.grid_dates), reversed(self.grid_values), strict=True
                )
                if value is not None and math.isfinite(value)
            ),
            None,
        )


def _season_inputs(request: ForecastRequest, profile: Any) -> _SeasonInputs:
    step = timedelta(days=request.freq_days)
    hindcast_from = None
    if not request.horizon:
        hindcast_from = _hindcast_origin(request, profile.calendar)
        if hindcast_from is not None:
            keep = [i for i, day in enumerate(request.dates) if day <= hindcast_from]
            request = request.model_copy(
                update={
                    "dates": [request.dates[i] for i in keep],
                    "values": [request.values[i] for i in keep],
                }
            )
    cleaned, known = _despiked(request.dates, request.values, request.metric, step)
    grid_dates, grid_values = _to_regular_grid(request.dates, cleaned, step)
    _, grid_known = _to_regular_grid(request.dates, known, step)
    return _SeasonInputs(request, hindcast_from, grid_dates, grid_values, grid_known)


def _despiked(
    dates: list[date], values: list[float | None], metric: str, step: timedelta
) -> tuple[list[float | None], list[float | None]]:
    """The scenes with haze spikes struck, and as known at the end of each grid step.

    The rule the season model's contexts were fitted and scored under (ADR-0005,
    `quality.as_of`): the scenes given are all a forecaster has on the as-of date, so
    the last one has no successor and stays.
    """
    import numpy as np

    from remote_sensing_crop_forecast.forecast.quality import (
        DEFAULT_MIN_DEVIATION,
        despike,
        known_at_step_end,
    )

    if metric not in DEFAULT_MIN_DEVIATION or not dates:
        return list(values), list(values)
    order = sorted(range(len(dates)), key=lambda i: dates[i])
    scenes = np.array(
        [np.nan if values[i] is None else values[i] for i in order],
        dtype=float,
    )
    steps = np.array([(dates[i] - dates[order[0]]).days // step.days for i in order])
    cleaned = despike(scenes, min_absolute_deviation=DEFAULT_MIN_DEVIATION[metric])
    known = known_at_step_end(scenes, cleaned, steps)

    def back(series: np.ndarray) -> list[float | None]:
        out: list[float | None] = [None] * len(values)
        for position, value in zip(order, series.tolist(), strict=True):
            out[position] = value if math.isfinite(value) else None
        return out

    return back(cleaned), back(known)


def _live_outlook(
    inputs: _SeasonInputs, model: Any, profile: Any
) -> tuple[FieldOutlook, dict[str, str], bool]:
    """The field outlook of the request, computed now: the outlook, the field data
    that could not be fetched, and whether TiRex-2 is installed."""
    from remote_sensing_crop_forecast.forecast.correction import window_covariates
    from remote_sensing_crop_forecast.forecast.field_outlook import (
        OffSeasonError,
        OutlookSettings,
        field_outlook,
    )

    request = inputs.request
    step = timedelta(days=request.freq_days)
    # The site covariates plus whatever the model's feature groups read (ADR-0010).
    groups = model.correction.groups if model.correction is not None else ()
    covariate_names = window_covariates(groups)
    series, crop_history, field_errors = _field_context(inputs, profile.crop, step, covariate_names)

    try:
        tirex = _tirex()
    except ImportError:
        tirex = None
    try:
        outlook = field_outlook(
            series,
            request.snar_code,
            model,
            as_of=inputs.grid_dates[-1],
            crop_history=crop_history,
            settings=OutlookSettings(
                metric=request.metric,
                step_days=request.freq_days,
                horizon=request.horizon or None,
                max_horizon=MAX_HORIZON,
                departure_alert=settings.departure_alert,
            ),
            tirex=tirex,
        )
    except OffSeasonError as exc:
        # The calendar has no value on these dates at all — deep in the off-season.
        # Not "no calendar": handing over to the raw path would claim exactly that.
        label = profile.calendar.label.lower()
        raise HTTPException(
            status_code=422,
            detail=(
                f"The forecast dates lie outside the {label} season, where its calendar "
                f"has no data. End the date range inside the season (it ends on "
                f"{date(2001, *profile.calendar.horizon_end):%d %B})."
            ),
        ) from exc
    return outlook, field_errors, tirex is not None


def _fresh_precomputed(inputs: _SeasonInputs, model: Any) -> OutlookEntry | None:
    """The weekly precompute's outlook for this request, if it is fresh for it.

    Only "to the end of the season" (horizon 0) is answered from it: that is what the
    precompute computes and what the explorer asks for."""
    request = inputs.request
    last = inputs.last_observation
    if request.horizon or last is None:
        return None
    entries = cached_outlooks(settings.outlook_file)
    if not entries:
        return None
    return fresh_entry(
        entries,
        Lookup(
            lat=request.lat,
            lon=request.lon,
            parcel_id=request.parcel_id,
            snar_code=request.snar_code,
            metric=request.metric,
            step_days=request.freq_days,
            as_of=inputs.grid_dates[-1],
            hindcast_from=inputs.hindcast_from,
            last_observed=last[0],
            last_value=last[1],
            model=model_fingerprint(model),
        ),
    )


def precompute_entry(
    request: ForecastRequest, *, name: str | None = None, now: datetime | None = None
) -> OutlookEntry | None:
    """The field outlook the forecast endpoint would compute live for `request`, as an
    entry of the weekly precompute; `None` when the crop has no season calendar.

    Raises `HTTPException` (422) where the live path does, and `ValueError` for a
    series without a clear observation."""
    model = _season_model()
    profile = None if model is None else model.profile_for(request.snar_code)
    if profile is None or request.metric not in profile.climatology.tables:
        return None
    inputs = _season_inputs(request, profile)
    last = inputs.last_observation
    if last is None:
        raise ValueError("no clear observation in the series")
    outlook, field_errors, _ = _live_outlook(inputs, model, profile)
    return OutlookEntry(
        name=name,
        parcel_id=request.parcel_id,
        lat=request.lat if request.lat is not None else 0.0,
        lon=request.lon if request.lon is not None else 0.0,
        snar_code=str(request.snar_code),
        metric=request.metric,
        step_days=request.freq_days,
        last_observed=last[0],
        last_value=last[1],
        hindcast_from=inputs.hindcast_from,
        outlook=outlook,
        computed_at=now or datetime.now(UTC),
        model=model_fingerprint(model),
        field_errors=field_errors,
    )


def _season_response(
    inputs: _SeasonInputs,
    profile: Any,
    outlook: FieldOutlook,
    field_errors: dict[str, str],
    tirex_installed: bool,
    precomputed_at: datetime | None,
) -> ForecastResponse:
    import numpy as np

    from remote_sensing_crop_forecast.forecast.season_model import CORRECTION_TARGET

    request, hindcast_from = inputs.request, inputs.hindcast_from
    grid_dates, grid_values = inputs.grid_dates, inputs.grid_values
    horizon = len(outlook.dates)
    capped = not request.horizon and horizon == MAX_HORIZON

    last_observed = next(
        (v for v in reversed(grid_values) if v is not None and np.isfinite(v)), 0.0
    )
    label = profile.calendar.label
    corrected = outlook.corrected
    memory_seasons = outlook.memory_seasons
    kind: Literal["crop_season", "crop_calendar"] = "crop_season" if corrected else "crop_calendar"
    if corrected:
        note = (
            f"{label} season forecast: the {label.lower()} calendar anchored at the last "
            f"clear scene, corrected by what TiRex-2 makes of this field's departure "
            f"from it"
            + (
                f" and by how this field ran in {memory_seasons} earlier "
                f"season{'s' if memory_seasons != 1 else ''}."
                if memory_seasons
                else ". No earlier season of this field is in the series, so how it "
                "ran before is not used (on test seasons the correction gained 11 % "
                "without that history, 13 % with it)."
            )
            + " The correction was learned on earlier seasons only."
        )
    else:
        note = (
            f"{label} calendar anchored at the last clear scene: this field's departure "
            f"from what {label.lower()} usually does fades over "
            f"{profile.timescale_days:.0f} days."
            + (
                " TiRex-2 is not installed, so the learned correction is off."
                if not tirex_installed
                else f" The learned correction is trained on LAI only, not on "
                f"{request.metric.upper()}."
                if request.metric != CORRECTION_TARGET
                else " This model has no learned correction."
            )
        )
    note += (
        f" Calendar from {profile.n_curves} {label.lower()} site-years "
        f"({min(profile.fit_years)}-{max(profile.fit_years)})."
    )
    if profile.calendar.multi_cut:
        note += " Cutting dates are farm decisions; the calendar is their average."
    if corrected and field_errors:
        note += (
            f" Some field data could not be fetched ({', '.join(sorted(field_errors))}); "
            "the correction ran without it."
        )
    if capped:
        note += (
            f" The forecast stops after {MAX_HORIZON} steps of {request.freq_days} days, "
            f"before the season end; a longer step reaches it."
        )
    if precomputed_at is not None:
        note += (
            f" Computed by the weekly precompute on {precomputed_at:%d %B %Y}, from the "
            f"same latest scene as this series."
        )
    if outlook.scored_from is not None:
        note += _early_note(label, outlook.scored_from)
        if request.metric == CORRECTION_TARGET and settings.departure_alert:
            note += " There is no hint whether the field runs below its forecast until then."
    note += _event_note(outlook)
    season_end = profile.calendar.season_ends(grid_dates[-1], since=_first_scene(inputs.request))
    harvest = next((event for event in outlook.events if event.reaction == "end"), None)
    if harvest is not None:
        note = (
            f"The harvest on {_day(harvest.occurred)} was detected on "
            f"{_day(harvest.detected)}: the {label.lower()} season has ended, so there is "
            f"nothing left to forecast. The events and crop dates describe the season."
            + _event_note(outlook)
        )
    elif hindcast_from is not None:
        note = (
            f"The {label.lower()} season in this range ended on {season_end:%d %B}, so "
            f"this is the forecast as it would have been made on "
            f"{hindcast_from:%d %B %Y}, from the observations up to then; the crosses "
            f"are what happened after. " + note
        )
    elif grid_dates[-1] >= season_end:
        note = (
            f"The {label.lower()} season ended on {season_end:%d %B}: this forecasts the "
            f"field after harvest, which the calendar knows little about. Move the end "
            f"of the date range into the season for a real season forecast. " + note
        )

    return ForecastResponse(
        dates=list(outlook.dates),
        context_dates=grid_dates,
        context=[None if v is None else round(v, 4) for v in grid_values],
        median=[round(float(v), 4) for v in outlook.median],
        lower=[round(float(v), 4) for v in outlook.lower],
        upper=[round(float(v), 4) for v in outlook.upper],
        baseline=[round(float(last_observed), 4)] * horizon,
        model=kind,
        crop_calendar=profile.crop,
        crop_label=label,
        calendar_median=[
            None if not np.isfinite(v) else round(float(v), 4) for v in outlook.calendar_median
        ],
        memory_seasons=memory_seasons if corrected else None,
        hindcast_from=hindcast_from,
        precomputed_at=precomputed_at,
        events=[
            EventResponse(
                type=event.type,
                occurred=event.occurred,
                detected=event.detected,
                reaction=event.reaction,
            )
            for event in outlook.events
        ],
        crop_dates=[
            CropDateResponse(
                name=crop_date.name,  # type: ignore[arg-type]
                expected=crop_date.expected,
                earliest=crop_date.earliest,
                latest=crop_date.latest,
            )
            for crop_date in outlook.crop_dates
        ],
        # Off unless switched on (`settings.departure_alert`), also for an outlook the
        # weekly precompute computed while it was on.
        alert=(
            _alert_response(outlook.alert)
            if outlook.alert is not None and settings.departure_alert
            else None
        ),
        season_ended=None if harvest is None else harvest.occurred,
        scored_from=outlook.scored_from,
        note=note,
    )


def _day(day: date) -> str:
    """`4 July 2024`: no zero padding, on every platform."""
    return f"{day.day} {day:%B %Y}"


def _event_note(outlook: FieldOutlook) -> str:
    """What the note says about the events the forecast restarted on or flagged."""
    parts = []
    for event in outlook.events:
        if event.type == "cut":
            parts.append(f" The forecast restarted from the cut seen on {_day(event.occurred)}.")
        elif event.type == "unexplained_drop":
            parts.append(
                f" Flagged: an unexplained drop on {_day(event.occurred)} (confirmed "
                f"{_day(event.detected)}). The data cannot say why the canopy fell; the "
                f"forecast does not act on it. Check the field."
            )
        elif event.type == "resowing":
            parts.append(
                f" Flagged: a possible re-sowing or bare field from "
                f"{_day(event.occurred)}. The forecast keeps the crop's usual calendar; "
                f"check the field."
            )
    return "".join(parts)


def _alert_response(alert: DepartureAlert) -> AlertResponse:
    """The alert as a hint, with the shipped rule's test-season skill in a plain note."""
    skill = SHIPPED_SKILL
    worth = (
        f"On the test seasons {skill.seasons}, {skill.precision:.1%} of the fields with "
        f"this alert ended the season in the lowest tenth of their crop (its precision), "
        f"{skill.lift:g} times as many as among fields picked at random. It caught "
        f"{skill.recall:.1%} of such fields (its recall), on median {skill.lead_days} days "
        f"before the season end."
    )
    if alert.active and alert.since is not None and alert.below_edge is not None:
        gap = "less than 0.1" if alert.below_edge < 0.1 else f"{alert.below_edge:.1f}"
        note = (
            f"A hint, not a finding: since {_day(alert.since)} the field has run below "
            f"the band the forecast gave it before; the last clear scene lies "
            f"{gap} LAI below its {AlertRule().edge:.0%} edge. " + worth
        )
    else:
        note = "The field runs inside its band. The alert is only a hint: " + (
            worth[0].lower() + worth[1:]
        )
    return AlertResponse(
        active=alert.active,
        since=alert.since,
        below_edge=None if alert.below_edge is None else round(alert.below_edge, 3),
        precision=skill.precision,
        recall=skill.recall,
        lead_days=skill.lead_days,
        lift=skill.lift,
        note=note,
    )


#: Context the hindcast keeps before its forecast date, at the least.
MIN_HINDCAST_CONTEXT = timedelta(days=60)


def _first_scene(request: ForecastRequest) -> date | None:
    """The series' first date with a value: how far back it says anything about the
    field, which the season rule asks (`crops.season_end`). A cloudy date says nothing."""
    return min(
        (
            day
            for day, value in zip(request.dates, request.values, strict=True)
            if value is not None
        ),
        default=None,
    )


def _hindcast_origin(request: ForecastRequest, calendar: CropCalendar) -> date | None:
    """The calendar forecast date to hindcast from, when the season is already over.

    With a range that runs past the crop's season end (the web app's default ends in
    late October, after every harvest), "forecast to the end of the season" has no
    future left to forecast. The useful answer is the forecast the field would have
    had on one of the crop's own forecast dates. The middle one is tried first (it
    has the most typical horizon), then the earlier and the later ones; one needs
    `MIN_HINDCAST_CONTEXT` of observations before it.
    """
    observed = [
        day for day, value in zip(request.dates, request.values, strict=True) if value is not None
    ]
    if not observed:
        return None
    last = max(observed)
    season_end = calendar.season_ends(last, since=_first_scene(request))
    if last < season_end:
        return None
    origins = calendar.origins
    middle = len(origins) // 2
    order = [middle, *range(middle - 1, -1, -1), *range(middle + 1, len(origins))]
    for index in order:
        origin = date(season_end.year, *origins[index][1])
        before = [day for day in observed if day <= origin]
        if len(before) >= 3 and origin - min(observed) >= MIN_HINDCAST_CONTEXT:
            return origin
    return None


def _run_forecast(request: ForecastRequest) -> ForecastResponse:
    import numpy as np

    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    if request.horizon == 0:
        request = request.model_copy(update={"horizon": DEFAULT_AUTO_HORIZON})

    # Resample onto the regular grid TiRex-2 expects. The client's dates are actual
    # acquisition dates, which are irregular, so a fixed step is imposed here and the
    # gaps are filled from within the context only.
    step = timedelta(days=request.freq_days)
    grid_dates, grid_values = _to_regular_grid(request.dates, request.values, step)
    context = _interpolate(grid_values)

    past, covariate_names = _weather_covariates(request, grid_dates, step)
    calendar = _calendar_covariates(grid_dates, request.horizon, step)
    forecast_weather, forecast_names = _forecast_weather_covariates(
        request, grid_dates, request.horizon, step
    )
    future = calendar if forecast_weather is None else np.vstack([calendar, forecast_weather])

    forecaster = _tirex()
    quantiles = forecaster.predict_batch(
        [_window(context, request.horizon, grid_dates, step, past, future)]
    )[0]

    median = [round(float(v), 4) for v in quantiles[0][MEDIAN_INDEX]]
    lower = [round(float(v), 4) for v in quantiles[0][0]]
    upper = [round(float(v), 4) for v in quantiles[0][8]]

    last_observed = next(
        (v for v in reversed(grid_values) if v is not None and np.isfinite(v)), 0.0
    )
    future_dates = [grid_dates[-1] + step * (i + 1) for i in range(request.horizon)]

    forecast_note = (
        f" The first steps additionally use a real AROME weather forecast "
        f"({', '.join(forecast_names)}); it only reaches ~60h ahead, so later steps "
        f"fall back to calendar-only future covariates."
        if forecast_names
        else " Future covariates are calendar-only: a real weather forecast reaches "
        "a few days out, not the full horizon, so inventing the rest would be "
        "dishonest."
    )

    return ForecastResponse(
        dates=future_dates,
        context_dates=grid_dates,
        context=[None if v is None else round(v, 4) for v in grid_values],
        median=median,
        lower=lower,
        upper=upper,
        baseline=[round(float(last_observed), 4)] * request.horizon,
        covariates=covariate_names,
        forecast_covariates=list(forecast_names),
        note=(
            "TiRex-2 zero-shot on the raw curve — this crop has no calendar in the "
            "shipped season model, so the stronger crop-calendar forecast is not "
            "available here"
            + (
                f", conditioned on {len(covariate_names)} weather covariates"
                if covariate_names
                else ", on the index history alone"
            )
            + ". Measured on 2638 Austrian windows it is level with persistence on "
            "point accuracy and ahead on calibrated uncertainty; the 10-90% band is "
            "the honest part of this forecast." + forecast_note
        ),
    )


def _window(
    context: list[float],
    horizon: int,
    dates: list[date],
    step: timedelta,
    past: Any = None,
    future: Any = None,
) -> Any:
    """Build the single-target ForecastWindow the adapter expects."""
    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow

    array = np.asarray([context], dtype=float)
    return ForecastWindow(
        target_context=array,
        target_horizon=np.full((1, horizon), np.nan),
        past_context=past,
        future_full=future,
        target_names=("value",),
        timestamps=pd.DatetimeIndex(
            [pd.Timestamp(d) for d in dates]
            + [pd.Timestamp(dates[-1] + step * (i + 1)) for i in range(horizon)]
        ),
        observed_context=np.isfinite(array[0]).astype(float),
        observed_horizon=np.zeros(horizon),
        latitude=0.0,
        longitude=0.0,
    )


#: Weather variables fed to the forecast as past covariates. Temperature drives
#: development, rain and evapotranspiration drive water supply and demand, and
#: sunshine drives assimilation — between them they are most of what makes a canopy
#: grow or stop growing.
FORECAST_COVARIATES = ("TN", "TX", "RR", "SA")


def _weather_covariates(
    request: ForecastRequest, grid_dates: list[date], step: timedelta
) -> tuple[Any, list[str]]:
    """Weather on the forecast's own grid, as past covariates.

    Returns `(None, [])` when the caller gave no location, asked to skip weather, or
    the weather service is unavailable — a forecast without covariates is worse but
    still valid, so this degrades rather than failing.
    """
    import numpy as np

    if not request.use_weather or request.lat is None or request.lon is None:
        return None, []

    try:
        with GeoSphereSource() as source:
            series = source.fetch_daily(
                PointQuery(
                    lat=request.lat,
                    lon=request.lon,
                    start=grid_dates[0],
                    end=grid_dates[-1] + step,
                ),
                parameters=list(FORECAST_COVARIATES),
            )
    except (SourceError, ValueError) as exc:
        logger.warning("weather covariates unavailable: %s", exc)
        return None, []

    # Daily weather onto the (coarser) forecast grid: sums accumulate, states average.
    # The request's last date is its forecast date: the last step reads no day after it.
    as_of = max(request.dates)
    by_day = {
        stamp.date(): index
        for index, stamp in enumerate(series.timestamps)
        if stamp.date() <= as_of
    }
    rows: list[list[float]] = []
    names: list[str] = []

    for name in FORECAST_COVARIATES:
        values = series.variables.get(name)
        if values is None:
            continue
        accumulating = name in ("RR", "SA")
        row: list[float] = []
        for start_of_bin in grid_dates:
            bucket: list[float] = []
            for offset in range(step.days):
                index = by_day.get(start_of_bin + timedelta(days=offset))
                if index is None:
                    continue
                value = values[index]
                if value is not None:
                    bucket.append(float(value))
            if not bucket:
                row.append(float("nan"))
            else:
                row.append(sum(bucket) if accumulating else sum(bucket) / len(bucket))
        rows.append(row)
        names.append(name)

    if not rows:
        return None, []
    return np.asarray(rows, dtype=float), names


def _calendar_covariates(grid_dates: list[date], horizon: int, step: timedelta) -> Any:
    """Day-of-year as a sine/cosine pair, over context and horizon.

    The only future covariate that is honestly known: the calendar. Real weather
    forecasts reach a few days, not the thirty this horizon spans, so putting weather
    here would be telling the model something nobody knows.
    """
    import numpy as np

    all_dates = grid_dates + [grid_dates[-1] + step * (i + 1) for i in range(horizon)]
    day_of_year = np.asarray([d.timetuple().tm_yday for d in all_dates], dtype=float)
    angle = 2 * np.pi * day_of_year / 365.25
    return np.vstack([np.sin(angle), np.cos(angle)])


#: AROME parameters (`nwp-v2`) used as real future covariates, and the name each goes out
#: under. Kept small and cheap: temperature and precipitation are the two variables most
#: directly tied to near-term canopy development. The names are those of `nwp-v1`, whose
#: covariates meant the same: the bin's mean temperature in degC and its rain in mm.
FORECAST_WEATHER_PARAMETERS = {"2t": "forecast_t2m", "tp": "forecast_rr_acc"}

#: Those of the above that are an amount over the hour up to their time stamp, and so add
#: up; the others are readings of that instant and average.
HOURLY_AMOUNT_PARAMETERS = frozenset({"tp"})


#: How far AROME reaches: about 60 hours (`docs/research/data-sources.md` #2.1), two
#: whole days.
AROME_REACH = timedelta(days=2)


def forecast_per_bin(
    series: WeatherSeries, bin_starts: list[date], step: timedelta
) -> dict[str, list[float]]:
    """AROME's hours on the forecast grid, by covariate name; NaN where none reach a bin.

    `tp` is the precipitation of the last forecast interval, one hour, so a bin's rain is
    the plain sum of its hours (`nwp-v1` published `rr_acc`, a running total that had to
    be differenced). Its stamp ends the hour: the one of 00:00 fell on the day before.
    """
    rows: dict[str, list[float]] = {}
    for parameter, name in FORECAST_WEATHER_PARAMETERS.items():
        values = series.variables.get(parameter)
        if values is None:
            continue
        amount = parameter in HOURLY_AMOUNT_PARAMETERS
        by_day: dict[date, list[float]] = {}
        for stamp, value in zip(series.timestamps, values, strict=True):
            if value is not None:
                day = (stamp - timedelta(hours=1) if amount else stamp).date()
                by_day.setdefault(day, []).append(value)
        row: list[float] = []
        for start in bin_starts:
            hours = [
                value
                for offset in range(step.days)
                for value in by_day.get(start + timedelta(days=offset), [])
            ]
            if not hours:
                row.append(float("nan"))
            else:
                row.append(sum(hours) if amount else sum(hours) / len(hours))
        rows[name] = row
    return rows


def _forecast_weather_covariates(
    request: ForecastRequest, grid_dates: list[date], horizon: int, step: timedelta
) -> tuple[Any, list[str]]:
    """Real AROME forecast values as future covariates, where the forecast reaches.

    AROME (`nwp-v2`) covers only ~60h ahead, refreshed every 3h — far short of a
    multi-week horizon. This is therefore the one place in the pipeline that puts a
    real future weather value into a future covariate, and only for grid steps the
    forecast actually spans; every other step (all of context, and horizon steps
    beyond ~60h) stays NaN, which TiRex-2 handles natively. See
    docs/research/data-sources.md #2.1 for the verified horizon and
    docs/research/forecasting.md for why this cannot be offline-backtested — GeoSphere
    keeps no archive of past forecast issuances, only the current one.
    """
    import numpy as np

    if not request.use_weather or request.lat is None or request.lon is None:
        return None, []

    # AROME is today's run. A request dated within the run's reach is dated now; in one
    # dated further back the run is weather from after that date. That also keeps replays
    # of past seasons from asking a keyless, rate-limited service at all.
    if date.today() - max(request.dates) > AROME_REACH:
        return None, []

    try:
        with GeoSphereSource() as source:
            series = source.fetch_forecast(
                PointQuery(
                    lat=request.lat,
                    lon=request.lon,
                    start=grid_dates[0],
                    end=grid_dates[-1] + step,
                ),
                parameters=list(FORECAST_WEATHER_PARAMETERS),
            )
    except (SourceError, ValueError) as exc:
        logger.warning("forecast weather covariates unavailable: %s", exc)
        return None, []

    future_dates = [grid_dates[-1] + step * (i + 1) for i in range(horizon)]
    rows = forecast_per_bin(series, grid_dates + future_dates, step)
    if not any(np.isfinite(v) for row in rows.values() for v in row):
        return None, []
    return np.asarray(list(rows.values()), dtype=float), list(rows)


#: Seasons of the field centre's history `/api/history` fetches by default.
DEFAULT_HISTORY_YEARS = 4

#: Sources whose failure leaves the correction short of features: GeoSphere weather
#: (heat, rain, water balance), eBod soil, INVEKOS rotation.
SITE_SOURCES = frozenset({"geosphere", "ebod", "invekos"})


def _field_context(
    inputs: _SeasonInputs,
    crop: str,
    step: timedelta,
    covariate_names: tuple[str, ...],
) -> tuple[FieldSeries, dict[int, str] | None, dict[str, str]]:
    """The season forecast's context: the request's series, reaching back further.

    With `lat`/`lon` the grid starts at the crop's season start at the latest — the
    correction sums weather from there — and, with `history_years`, at the field
    centre's earliest Sentinel-2 scene in those seasons. Weather and soil come for the
    same grid (`dataset.site_covariates`), the crop rotation from INVEKOS. Without a
    location it is the request's own grid, as before. Steps before the first
    observation stay empty: training windows had the same leading gap where a series
    began, and holding the first value flat would invent a canopy.
    """
    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.correction import season_start
    from remote_sensing_crop_forecast.forecast.dataset import site_covariates
    from remote_sensing_crop_forecast.forecast.field_outlook import FieldSeries

    request, grid_dates = inputs.request, inputs.grid_dates
    crop_history = dict(request.crop_history or {}) or None
    errors: dict[str, str] = {}
    if request.lat is None or request.lon is None:
        own = FieldSeries(
            grid_dates, inputs.grid_values, known=inputs.grid_known, since=_first_scene(request)
        )
        return own, crop_history, errors

    first = min(grid_dates[0], season_start(crop, pd.Timestamp(grid_dates[-1] + step)).date())
    history: tuple[list[date], list[float | None]] = ([], [])
    if request.history_years:
        try:
            found = _point_history(
                round(request.lat, 5),
                round(request.lon, 5),
                grid_dates[0].year,
                request.history_years,
                request.metric,
            )
            keep = [i for i, day in enumerate(found[0]) if day < grid_dates[0]]
            history = ([found[0][i] for i in keep], [found[1][i] for i in keep])
        except (SourceError, ValueError) as exc:
            errors["sentinel2"] = str(exc)
        if history[0]:
            first = min(first, history[0][0])
    back = -(-(grid_dates[0] - first).days // step.days)
    # The history ends a step before the request's grid begins, on the same grid.
    head = [grid_dates[0] - step * (back - i) for i in range(back)]
    _, earlier = (
        _to_regular_grid(
            [*history[0], *head[-1:]], [*history[1], *[None] * len(head[-1:])], step, start=head[0]
        )
        if head
        else ([], [])
    )
    dates = [*head, *grid_dates]
    values = [*earlier, *inputs.grid_values]
    known = [*earlier, *inputs.grid_known]

    covariates = None
    try:
        # Whole years, the same span `/api/history` fetches for this range, so its
        # background call has already warmed this one — with or without history.
        years = (
            min(
                dates[0].year,
                grid_dates[0].year - (request.history_years or DEFAULT_HISTORY_YEARS),
            ),
            dates[-1].year,
        )
        bundle = _site_bundle(round(request.lat, 5), round(request.lon, 5), *years)
        frame = site_covariates(
            bundle, pd.DatetimeIndex(dates), until=inputs.hindcast_from or max(request.dates)
        )
        covariates = np.vstack(
            [
                frame[name].to_numpy(dtype=float) if name in frame else np.full(len(dates), np.nan)
                for name in covariate_names
            ]
        )
        rotation = {parcel.year: parcel.snar_code for parcel in bundle.crops if parcel.snar_code}
        crop_history = {**rotation, **(crop_history or {})} or None
        # Only the sources the correction reads: SoilGrids, say, is not one of them.
        errors.update({k: v for k, v in bundle.errors.items() if k in SITE_SOURCES})
    except (SourceError, ValueError) as exc:
        errors["site"] = str(exc)
    series = FieldSeries(
        dates=dates,
        values=values,
        covariates=covariates,
        covariate_names=covariate_names,
        latitude=request.lat,
        longitude=request.lon,
        known=known,
        since=_first_scene(request),
    )
    return series, crop_history, errors


@functools.lru_cache(maxsize=64)
def _point_history(
    lat: float, lon: float, before_year: int, years: int, metric: str
) -> tuple[list[date], list[float | None]]:
    """Clear Sentinel-2 scenes of `metric` at a point, over the `years` whole years
    before `before_year`, despiked as the training series were. Cached on disk by the
    source and here per process, keyed on whole years so `/api/history` warms exactly
    what a forecast will ask for."""
    import pandas as pd

    from remote_sensing_crop_forecast.collect import PointCollector, observations_to_frame
    from remote_sensing_crop_forecast.forecast.quality import DEFAULT_MIN_DEVIATION, despike_frame

    query = PointQuery(
        lat=lat, lon=lon, start=date(before_year - years, 1, 1), end=date(before_year - 1, 12, 31)
    )
    with PointCollector() as collector:
        bundle = collector.collect(
            query, include_weather=False, include_soil=False, include_crop=False
        )
    if "sentinel2" in bundle.errors and not bundle.observations:
        raise SourceError(bundle.errors["sentinel2"])
    frame = observations_to_frame(bundle, usable_only=True)
    if frame.empty or metric not in frame:
        return [], []
    numeric = frame.select_dtypes(include="number")
    numeric.index = pd.DatetimeIndex(numeric.index).tz_localize(None)
    numeric, _ = despike_frame(
        numeric,
        columns=[c for c in DEFAULT_MIN_DEVIATION if c in numeric.columns],
        min_absolute_deviation=DEFAULT_MIN_DEVIATION,
    )
    series = numeric[metric].dropna()
    return [stamp.date() for stamp in series.index], [float(v) for v in series]


def _site_bundle(lat: float, lon: float, first_year: int, last_year: int) -> Any:
    """Weather, soil and crop rotation at a point over whole years, for the correction.

    Kept on disk across requests and processes (`PointCollector.collect_site`), and
    not per process as well: a season still running is assembled again after a few
    hours, which a process-lifetime cache would hide.
    """
    from remote_sensing_crop_forecast.collect import PointCollector

    query = PointQuery(lat=lat, lon=lon, start=date(first_year, 1, 1), end=date(last_year, 12, 31))
    with PointCollector() as collector:
        return collector.collect_site(query, SITE_SOURCES)


# -- the forecast map --------------------------------------------------------------

#: The first season of the pixel store (ADR-0013): the map reads every season from it,
#: so a pixel has as many earlier seasons as in the backtest.
FIRST_MAP_SEASON = 2019
#: The 2022 fill and the long tile timeout of `scripts/build_pixels.py`: the map reads
#: a field as the pixel store was read.
MAP_FILL_COLLECTION = "sentinel-2-l2a"
MAP_READ_TIMEOUT_S = 300
#: Finished maps on disk. Raise the version whenever a map's content or shape changes,
#: or the old ones are served on.
MAP_NAMESPACE = "forecast_map"
MAP_VERSION = 4


class _MapPlan(BaseModel):
    """A validated forecast-map request."""

    request: ForecastMapRequest
    #: None until the crop has been looked up in INVEKOS.
    season: int | None
    lat: float
    lon: float


def _map_plan(request: ForecastMapRequest) -> _MapPlan:
    """Reject what cannot be mapped before the stream starts, with a status code."""
    from shapely.geometry import shape

    from remote_sensing_crop_forecast.forecast.crops import calendar_for

    try:
        outline = shape(request.geometry)
    except (ShapelyError, ValueError, AttributeError, KeyError, TypeError) as exc:
        raise HTTPException(400, f"invalid geometry: {exc}") from exc
    if outline.geom_type not in ("Polygon", "MultiPolygon") or outline.is_empty:
        raise HTTPException(400, "geometry must be a non-empty Polygon or MultiPolygon")
    if request.forecast_date.year < FIRST_MAP_SEASON:
        raise HTTPException(
            400, f"the pixel seasons start in {FIRST_MAP_SEASON}; pick a later forecast date"
        )
    if request.forecast_date > date.today():
        raise HTTPException(400, "the forecast date lies in the future: no scenes yet")
    calendar = calendar_for(request.snar_code)
    if request.snar_code is not None and calendar is None:
        raise HTTPException(422, f"crop {request.snar_code!r} has no crop calendar")
    if _season_model() is None:
        raise HTTPException(503, "no season model is installed")
    if request.lat is not None and request.lon is not None:
        lat, lon = request.lat, request.lon
    else:
        inside = outline.representative_point()
        lat, lon = inside.y, inside.x
    season = None if calendar is None else calendar.season_ends(request.forecast_date).year
    return _MapPlan(request=request, season=season, lat=round(lat, 6), lon=round(lon, 6))


class _ClientGone(Exception):
    """Nobody is left to send the map to."""


#: How often a stream without news checks whether its client is still there, in seconds.
STREAM_POLL_S = 1.0


async def _stream(run: Callable[[Callable[[BaseModel], None]], BaseModel]) -> AsyncIterator[str]:
    """Run `run(emit)` in a thread; yield each event it emits, then its result.

    When the client hangs up the server closes this generator, and the next `emit` raises
    in the worker: it stops at its next step instead of reading on for minutes. What it
    has read so far is in the cache for the next request.
    """
    events: queue.Queue[BaseModel | None] = queue.Queue()
    gone = threading.Event()

    def emit(event: BaseModel) -> None:
        if gone.is_set():
            raise _ClientGone
        events.put(event)

    def work() -> None:
        try:
            events.put(run(emit))
        except _ClientGone:
            logger.info("forecast map stopped: the client has gone")
        except (SourceError, ValueError, ShapelyError) as exc:
            events.put(MapFailure(status=422, detail=str(exc)))
        except Exception as exc:  # the stream has started: a 500 can only be a line
            logger.exception("forecast map failed")
            events.put(MapFailure(status=500, detail=f"{type(exc).__name__}: {exc}"))
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            try:
                event = await run_in_threadpool(events.get, timeout=STREAM_POLL_S)
            except queue.Empty:
                continue
            if event is None:
                return
            yield event.model_dump_json() + "\n"
    finally:
        gone.set()


def _run_forecast_map(plan: _MapPlan, emit: Callable[[BaseModel], None]) -> ForecastMapResult:
    import dataclasses

    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.correction import window_covariates
    from remote_sensing_crop_forecast.forecast.crops import calendar_for
    from remote_sensing_crop_forecast.forecast.dataset import site_covariates
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
    from remote_sensing_crop_forecast.forecast.pixel_map import MapError, forecast_map, map_grid
    from remote_sensing_crop_forecast.forecast.pixel_series import season_of
    from remote_sensing_crop_forecast.pixels import (
        SeasonParcel,
        pixel_field_from_grid,
        union_geometry,
    )

    request = plan.request
    timings: dict[str, float] = {}
    clock = time.monotonic()

    def lap(stage: str) -> None:
        nonlocal clock
        now = time.monotonic()
        timings[stage] = round(timings.get(stage, 0.0) + now - clock, 3)
        clock = now

    years = tuple(range(FIRST_MAP_SEASON, (plan.season or request.forecast_date.year) + 1))
    emit(MapProgress(stage="parcels", done=0, total=len(years), message="parcels per season"))
    parcels = dict(_season_parcels(plan.lat, plan.lon, years))
    season = plan.season or _season_by_parcel(plan, parcels)
    current = parcels.get(season)
    snar_code = request.snar_code or (current.snar_code if current is not None else None)
    calendar = calendar_for(snar_code)
    if calendar is None:
        raise MapError(f"crop {snar_code!r} of the {season} season has no crop calendar")
    season_end = date(season, *calendar.horizon_end)
    # A winter crop past its end, before the next season begins: the curve is read for the
    # harvest, to name its day (`forecast_map` refuses).
    stubble = calendar.autumn_sown and calendar.season_ends(request.forecast_date).year == season
    if request.forecast_date >= season_end and not stubble:  # before minutes of reading
        raise MapError(
            f"the {calendar.label.lower()} season ends on {season_end:%d %B %Y}; "
            "pick a forecast date before it"
        )
    # The field this season is the one asked about, whatever INVEKOS has at the point.
    parcels[season] = asked = SeasonParcel(
        year=season,
        snar_code=snar_code,
        crop_name=current.crop_name if current is not None else None,
        geometry=request.geometry,
    )
    if season_of(request.forecast_date, parcels) > season:
        # Scenes after the season's end count to the next one (`reading_seasons`); they
        # may be what confirms this season's harvest.
        parcels[season + 1] = dataclasses.replace(asked, year=season + 1)
    lap("parcels")

    model = _season_model()
    try:
        tirex = _tirex()
    except ImportError:
        tirex = None
    cache = _map_cache()
    key = {
        "version": MAP_VERSION,
        "geometry": request.geometry,
        "point": [plan.lat, plan.lon],
        "snar_code": snar_code,
        "forecast_date": request.forecast_date.isoformat(),
        "model": model_fingerprint(model),
        "residual_model": getattr(tirex, "checkpoint", None),
    }
    # Like a scene search: a map made a week after its forecast date is final, one made
    # on the day may lack scenes that are still to come.
    stored = cache.get_range(MAP_NAMESPACE, key, request.forecast_date)
    kept = None if stored is None else ForecastMapResult.model_validate(stored)
    lap("cache")
    if kept is not None:
        return kept.model_copy(update={"cached": True, "timings_s": timings})

    start = date(FIRST_MAP_SEASON - 1, 8, 1)

    def search_progress(done: int, total: int) -> None:
        emit(MapProgress(stage="search", done=done, total=total, message="scene search, by year"))
        if done == total:
            lap("search")  # the read follows on this thread

    def read_progress(done: int, total: int) -> None:
        emit(MapProgress(stage="read", done=done, total=total, message="Sentinel-2 scenes"))

    # One grid over every season's parcel, so a pixel is the same place in each season
    # (`pixels.py`); nothing after the forecast date is read.
    grid = _map_extractor().extract(
        union_geometry(parcels),
        start,
        request.forecast_date,
        cell_size_m=10.0,
        metrics=["lai"],
        edge_buffer_m=DEFAULT_EDGE_BUFFER_M,
        progress=read_progress,
        search_progress=search_progress,
    )
    field = pixel_field_from_grid("map", plan.lat, plan.lon, grid, parcels, DEFAULT_EDGE_BUFFER_M)
    lap("read")

    emit(MapProgress(stage="site", done=0, total=1, message="weather and soil"))
    groups = model.correction.groups if model.correction is not None else ()
    index = map_grid(start, request.forecast_date, date(season, *calendar.horizon_end))
    errors: dict[str, str] = {}
    try:
        bundle = _site_bundle(round(plan.lat, 5), round(plan.lon, 5), start.year, season)
        covariates = site_covariates(bundle, index)
        errors.update({k: v for k, v in bundle.errors.items() if k in SITE_SOURCES})
    except (SourceError, ValueError) as exc:
        covariates = pd.DataFrame(index=index)
        errors["site"] = str(exc)
        bundle = None
    covariates = covariates.reindex(columns=list(window_covariates(groups)))
    lap("site")

    emit(MapProgress(stage="forecast", done=0, total=1, message="field forecast"))

    def forecast_progress(done: int, total: int) -> None:
        if done == 0:
            lap("field_forecast")  # the pixels follow on this thread
        emit(MapProgress(stage="forecast", done=done, total=total, message="pixel forecasts"))

    result = forecast_map(
        field, covariates, season, request.forecast_date, model, tirex, progress=forecast_progress
    )
    lap("pixel_forecasts")

    pixels = _map_pixels(request.geometry, grid, field, result)
    calendar_median, usual_peak = _usual_curve(model, snar_code, season, result.dates)

    n_interior = sum(1 for p in pixels if p.interior)
    n_forecast = sum(1 for p in pixels if p.fan is not None)
    label = result.calendar.label
    note = (
        f"Each interior pixel's own {label.lower()} season forecast, from its own curve "
        "since 2018, "
        + ("with the learned correction." if result.corrected else "the anchored calendar alone.")
        + " The field forecast is the same model on the mean of the interior pixels; its "
        "level can differ from the mean of the pixel forecasts."
    )
    if n_forecast < n_interior:
        short = n_interior - n_forecast
        note += (
            f" {short} pixel{'s have' if short != 1 else ' has'} too little history for a "
            "forecast and none is shown."
        )
    scored_from = calendar.not_scored_before(request.forecast_date + timedelta(days=1))
    if scored_from is not None:
        note += _early_note(label, scored_from)
    if grid.lost_reads:
        note += " Some Sentinel-2 scenes could not be read; ask again for the full map."
    if errors:
        note += f" Some field data could not be fetched ({', '.join(sorted(errors))})."

    def rounded(values: Any) -> list[float]:
        return [round(float(v), 4) for v in np.asarray(values)]

    finished = ForecastMapResult(
        forecast_date=request.forecast_date,
        season=season,
        snar_code=snar_code,
        crop_calendar=result.calendar.key,
        crop_label=label,
        dates=result.dates,
        field=_fan(result.field),
        pixel_mean=rounded(np.nanmean(result.fans[:, MEDIAN_INDEX], axis=0)),
        calendar_median=rounded(calendar_median),
        usual_peak=usual_peak,
        rows=grid.rows,
        cols=grid.cols,
        cell_size_m=10.0,
        bounds=grid.bounds,
        edge_buffer_m=grid.edge_buffer_m,
        n_interior=n_interior,
        n_forecast=n_forecast,
        n_edge=len(pixels) - n_interior,
        pixels=pixels,
        scene_count=grid.usable_scene_count,
        seasons_read=[year for year, p in sorted(parcels.items()) if p is not None],
        timings_s=timings,
        note=note,
        attributions=_map_attributions(bundle),
        scored_from=scored_from,
    )
    # A map that lacks data is not kept: a later request may get it.
    if not errors and not grid.lost_reads:
        cache.set_range(MAP_NAMESPACE, key, request.forecast_date, finished.model_dump(mode="json"))
    lap("response")
    return finished.model_copy(update={"timings_s": timings})


def _season_by_parcel(plan: _MapPlan, parcels: dict[int, SeasonParcel | None]) -> int:
    """The season a forecast date lies in when the client did not name the crop: this
    year's, unless its crop is off the field and a winter crop's season has begun since.
    The next year's parcel is then added to `parcels`."""
    from remote_sensing_crop_forecast.forecast.crops import calendar_for, season_start
    from remote_sensing_crop_forecast.forecast.pixel_series import season_of

    day = plan.request.forecast_date
    year = day.year
    begun = season_start(day, autumn_sown=True).year == year
    if not begun or season_of(day, parcels) == year:
        return year
    following = _season_parcels(plan.lat, plan.lon, (year + 1,)).get(year + 1)
    calendar = None if following is None else calendar_for(following.snar_code)
    if calendar is None or not calendar.autumn_sown:
        return year
    parcels[year + 1] = following
    return year + 1


def _map_attributions(bundle: PointBundle | None) -> list[str]:
    """The map's own sources and those the correction read at the site."""
    site = bundle.attributions() if bundle is not None else []
    return list(dict.fromkeys([*ATTRIBUTIONS, *site]))


def _early_note(label: str, scored_from: date) -> str:
    """What a forecast made before the first scored date of its season must say."""
    return (
        f" This forecast was made earlier in the season than any that was tested: "
        f"{label.lower()} forecasts were scored from {_day(scored_from)} on, so how well "
        f"it does is not known."
    )


def _map_cache() -> JsonCache:
    return JsonCache()


def _fan(quantiles: Any) -> Fan:
    """The 10-90 % fan of `(n_quantiles, n_dates)`."""
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    return Fan(
        median=[round(float(v), 4) for v in quantiles[MEDIAN_INDEX]],
        lower=[round(float(v), 4) for v in quantiles[0]],
        upper=[round(float(v), 4) for v in quantiles[-1]],
    )


def _usual_curve(
    model: CropSeasonModel, snar_code: str | None, season: int, dates: list[date]
) -> tuple[Any, date]:
    """The crop calendar's median LAI on `dates`, and the day it peaks in `season`."""
    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.climatology import climatology_curve

    profile = model.profile_for(snar_code)
    if profile is None:  # forecast_map has refused such a crop already
        raise ValueError(f"crop {snar_code!r} has no crop calendar in the season model")
    calendar = profile.calendar
    first_year = season - 1 if calendar.season_start_previous_year else season
    days = pd.date_range(
        date(first_year, *calendar.season_start), date(season, *calendar.horizon_end), freq="D"
    )
    season_curve = climatology_curve(profile.climatology, "lai", days)
    peak = days[int(np.nanargmax(season_curve))].date()
    on_dates = climatology_curve(profile.climatology, "lai", pd.DatetimeIndex(dates))
    return on_dates, peak


def _map_pixels(geometry: dict[str, Any], grid: Any, field: Any, result: Any) -> list[MapPixel]:
    """Every grid pixel whose centre lies in the field, clipped to its boundary."""
    import numpy as np
    import shapely
    from shapely.geometry import box, shape

    outline = shape(geometry)
    position = {int(p): i for i, p in enumerate(result.pixels)}
    pixel_of = {
        (int(r), int(c)): i for i, (r, c) in enumerate(zip(field.rows, field.cols, strict=True))
    }
    bounds = np.array([cell.bounds for cell in grid.cells], dtype=float).reshape(-1, 4)
    inside = shapely.contains_xy(
        outline, 0.5 * (bounds[:, 0] + bounds[:, 2]), 0.5 * (bounds[:, 1] + bounds[:, 3])
    )
    pixels: list[MapPixel] = []
    for cell, within in zip(grid.cells, inside, strict=True):
        if not within:
            continue
        clipped = box(*cell.bounds).intersection(outline)
        if clipped.is_empty:
            continue
        if clipped.geom_type != "Polygon":
            clipped = max(getattr(clipped, "geoms", [clipped]), key=lambda g: g.area)
        ring = [[round(x, 7), round(y, 7)] for x, y in clipped.exterior.coords]
        at = position.get(pixel_of.get((cell.row, cell.col), -1))
        own = None if at is None else result.fans[at]
        pixels.append(
            MapPixel(
                row=cell.row,
                col=cell.col,
                polygon=[ring],
                interior=at is not None,
                fan=None if own is None or not np.isfinite(own).all() else _fan(own),
            )
        )
    return pixels


def _season_parcels(
    lat: float, lon: float, years: tuple[int, ...]
) -> dict[int, SeasonParcel | None]:
    """The INVEKOS parcel at the point in every season (`pixels.season_parcels`)."""
    from remote_sensing_crop_forecast.pixels import season_parcels

    return season_parcels(InvekosSource(), lat, lon, years)


@functools.cache
def _map_extractor() -> FieldExtractor:
    """The field reader, set up as `scripts/build_pixels.py` reads the pixel store."""
    from remote_sensing_crop_forecast.config import Settings
    from remote_sensing_crop_forecast.sources.mirror import PlanetaryMirror

    return FieldExtractor(
        Settings(s2_fill_collection=MAP_FILL_COLLECTION, s2_read_timeout_s=MAP_READ_TIMEOUT_S),
        mirror=PlanetaryMirror(),
    )


def _interpolate_interior(values: list[float | None]) -> list[float]:
    """Fill gaps between observations linearly; leave the steps before the first and
    after the last observation empty, as the training windows had them. The field
    outlook does this to every season forecast's context."""
    import numpy as np

    from remote_sensing_crop_forecast.forecast.field_outlook import interpolate_interior

    array = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    return [float(v) for v in interpolate_interior(array)]


def _to_regular_grid(
    dates: list[date], values: list[float | None], step: timedelta, start: date | None = None
) -> tuple[list[date], list[float | None]]:
    """Bin irregular observations onto a fixed step, averaging collisions.

    The grid begins at `start` when given (on or before the first date), else at the
    first date.
    """
    if not dates:
        return [], []

    start, end = (min(dates) if start is None else start), max(dates)
    grid: list[date] = []
    moment = start
    while moment <= end:
        grid.append(moment)
        moment = moment + step

    buckets: list[list[float]] = [[] for _ in grid]
    for observed_date, value in zip(dates, values, strict=True):
        if value is None:
            continue
        index = min(len(grid) - 1, (observed_date - start).days // step.days)
        buckets[index].append(value)

    binned: list[float | None] = [
        (sum(bucket) / len(bucket)) if bucket else None for bucket in buckets
    ]
    return grid, binned


def _interpolate(values: list[float | None]) -> list[float]:
    """Fill gaps linearly using only the values present.

    TiRex-2 accepts NaN, but measurement showed a dense context does better — LAI MAE
    0.640 to 0.580 over 131 windows. See docs/research/forecasting.md.
    """
    import numpy as np

    array = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    finite = np.flatnonzero(np.isfinite(array))
    if finite.size == 0:
        return [0.0] * len(values)
    positions = np.arange(array.size, dtype=float)
    return [float(v) for v in np.interp(positions, positions[finite], array[finite])]


def _to_feature(feature: dict[str, Any]) -> dict[str, Any]:
    """Reshape an INVEKOS feature into what the map needs, dropping the rest.

    The raw features carry GML blobs and internal keys that would triple the payload
    without telling the user anything.
    """
    properties = feature.get("properties") or {}
    snar = _as_str(properties.get("snar_code"))

    return {
        "type": "Feature",
        "geometry": feature.get("geometry"),
        "properties": ParcelProperties(
            parcel_id=_as_str(properties.get("geo_id")),
            field_block_id=_as_str(properties.get("fs_kennung")),
            snar_code=snar,
            crop_name=properties.get("snar_bezeichnung"),
            crop_group=crop_group(snar),
            area_ha=_as_float(properties.get("sl_flaeche_brutto_ha")),
            organic=(
                None
                if properties.get("kz_bio_oepul_jn") is None
                else str(properties["kz_bio_oepul_jn"]).upper() == "J"
            ),
            single_growth_curve=has_single_growth_curve(snar),
        ).model_dump(),
    }


def _known_metrics() -> set[str]:
    from remote_sensing_crop_forecast.biophysical import VARIABLES
    from remote_sensing_crop_forecast.indices import INDEX_FUNCTIONS

    return set(INDEX_FUNCTIONS) | set(VARIABLES)


def _forecasting_available() -> bool:
    try:
        import tirex2  # noqa: F401
    except ImportError:
        return False
    return True


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _as_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


app = create_app()

__all__ = ["ATTRIBUTIONS", "app", "create_app", "precompute_entry"]
