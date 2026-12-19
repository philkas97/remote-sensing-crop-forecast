"""Request and response shapes for the field explorer API.

Kept separate from `models.py`: those are domain types shared by the whole package,
these are the wire format, and letting the two drift apart is the point — the frontend
should not be able to force a change in the domain model.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from remote_sensing_crop_forecast.field import DEFAULT_EDGE_BUFFER_M, DEFAULT_FIELD_METRICS

#: The longest forecast, in steps, a client may ask for — and the cap on the
#: automatic "to the end of the season" horizon.
MAX_HORIZON = 48


class ParcelProperties(BaseModel):
    """The INVEKOS attributes the map needs to label a parcel."""

    parcel_id: str | None = None
    field_block_id: str | None = None
    snar_code: str | None = None
    crop_name: str | None = None
    crop_group: str | None = None
    area_ha: float | None = None
    organic: bool | None = None
    single_growth_curve: bool | None = Field(
        default=None,
        description="False for multi-cut grassland, forage and permanent crops, whose "
        "traces are saw-teeth rather than one seasonal curve. The frontend warns on it "
        "rather than hiding them.",
    )


class GridRequest(BaseModel):
    geometry: dict[str, Any] = Field(description="GeoJSON Polygon in WGS84")
    start: date
    end: date
    cell_size_m: float = Field(
        default=10.0,
        ge=10.0,
        le=200.0,
        description="Edge length of a display cell. 10 m is Sentinel-2's own "
        "resolution, so one cell is one pixel and nothing is averaged.",
    )
    edge_buffer_m: float = Field(
        default=DEFAULT_EDGE_BUFFER_M,
        ge=0.0,
        le=50.0,
        description="Width of the boundary strip excluded from measurement. The parcel "
        "edge is a legal line, not the edge of the crop: the first pixels inside it "
        "routinely contain the headland, a track, or the shadow of a hedge. Measured on "
        "a Marchfeld field, that strip read 39% higher than the interior with three "
        "times the scatter. Cells in the strip are still drawn, filled from the nearest "
        "interior cell and flagged.",
    )
    metrics: list[str] = Field(default_factory=lambda: list(DEFAULT_FIELD_METRICS))
    max_scenes: int | None = Field(default=None, ge=1, le=200)


class CellResponse(BaseModel):
    row: int
    col: int
    bounds: tuple[float, float, float, float]
    polygon: list[list[list[float]]] = Field(
        description="The cell rectangle clipped to the field boundary, as GeoJSON "
        "Polygon ring coordinates. Empty when the intersection is degenerate."
    )
    coverage: float
    pixels: int
    extrapolated: bool = Field(
        default=False,
        description="True when the values were carried over from the nearest interior "
        "cell rather than measured, because this cell lies in the discarded edge strip.",
    )
    metrics: dict[str, list[float | None]]


class GridResponse(BaseModel):
    rows: int
    cols: int
    cell_size_m: float
    bounds: tuple[float, float, float, float]
    dates: list[date]
    metrics: list[str]
    cells: list[CellResponse]
    field_mean: dict[str, list[float | None]]
    scene_count: int
    usable_scene_count: int
    edge_buffer_m: float
    extrapolated_cells: int
    attributions: list[str]


class ForecastRequest(BaseModel):
    dates: list[date]
    values: list[float | None]
    horizon: int = Field(
        default=6,
        ge=0,
        le=MAX_HORIZON,
        description="Steps of `freq_days` to forecast. 0 means to the end of the crop's "
        "season (its calendar's horizon end), capped at the maximum and said so in the "
        "note; when that season was over by the end of `dates`, from one of the crop's "
        "forecast dates instead (see `hindcast_from`). 18 steps when the crop has no "
        "calendar.",
    )
    freq_days: int = Field(default=5, ge=1, le=30)
    metric: str = "lai"
    snar_code: str | None = Field(
        default=None,
        description="AMA crop code of the parcel. With it, the forecast runs in the "
        "crop's calendar (`forecast.season_model`); without it, TiRex-2 sees the raw "
        "curve only.",
    )
    crop_history: dict[int, str] | None = Field(
        default=None,
        description="AMA crop code of the parcel by harvest year (the `crops` of "
        "`/api/context`). Where `dates` reach back into those seasons, the season "
        "forecast compares this field with each season's own crop calendar — a field "
        "that ran ahead of its crops before tends to again.",
    )
    history_years: int = Field(
        default=0,
        ge=0,
        le=6,
        description="Seasons of Sentinel-2 at the field centre (`lat`/`lon`) to add before "
        "`dates`, for the season forecast. The correction then compares this field's "
        "earlier seasons with their crops' calendars — 13 % better than the anchored "
        "calendar on test seasons with that history, 11 % without. Slow on a cold cache; "
        "`/api/history` warms it.",
    )
    lat: float | None = Field(
        default=None,
        ge=-90,
        le=90,
        description="Field location: weather covariates on the raw path; weather, soil, "
        "crop rotation and history for the season forecast's correction",
    )
    lon: float | None = Field(default=None, ge=-180, le=180)
    parcel_id: str | None = Field(
        default=None,
        description="INVEKOS parcel id (`geo_id`), if the client knows it. Used only to "
        "find this field's precomputed outlook; `lat`/`lon` find it too.",
    )
    use_weather: bool = Field(
        default=False,
        description="Feed weather as past covariates when lat/lon are supplied. Only on "
        "the raw-curve path: measured on 123 winter-wheat site-years, weather is worth "
        "-1 to +0.3 % over the calendar terms, inside the noise.",
    )


class EventResponse(BaseModel):
    """A management event or unexplained drop the field outlook read in the series."""

    type: Literal["cut", "harvest", "resowing", "unexplained_drop"]
    occurred: date = Field(description="The first clear scene that shows it.")
    detected: date = Field(
        description="The clear scene that confirmed it: the earliest date the outlook "
        "could know. The gap to `occurred` is mostly cloud."
    )
    reaction: Literal["restart", "end", "flag"] = Field(
        description="What the forecast did: restarted from the new level (a cut), ended "
        "(a harvest), or nothing but the flag (a re-sowing or bare field, an "
        "unexplained drop: check the field)."
    )


class CropDateResponse(BaseModel):
    """An expected crop date with its 10-90 % range."""

    name: Literal["peak", "maturity", "harvest"]
    expected: date
    earliest: date
    latest: date


class AlertResponse(BaseModel):
    """The departure alert: a hint where to look first, with what it is worth."""

    active: bool
    since: date | None = Field(
        default=None, description="The first clear scene of the run below the band."
    )
    below_edge: float | None = Field(
        default=None, description="How far the last clear scene lies below the band edge."
    )
    precision: float = Field(
        description="On the test seasons, the share of alerted field-seasons that ended "
        "in the lowest tenth of their crop."
    )
    recall: float = Field(
        description="On the test seasons, the share of those seasons that were alerted."
    )
    lead_days: int = Field(
        description="Median days from the first alert to the season end, test seasons."
    )
    lift: float = Field(
        description="Precision over the share of all field-seasons that ended in the "
        "lowest tenth: 1 is as good as picking fields at random."
    )
    note: str


class ForecastResponse(BaseModel):
    dates: list[date]
    context_dates: list[date]
    context: list[float | None]
    median: list[float]
    lower: list[float]
    upper: list[float]
    baseline: list[float]
    model: Literal["tirex2", "crop_season", "crop_calendar"] = "tirex2"
    crop_calendar: str | None = Field(
        default=None, description="Key of the crop calendar used, e.g. `winter_wheat`."
    )
    crop_label: str | None = None
    calendar_median: list[float | None] | None = Field(
        default=None,
        description="What this crop usually does on the forecast dates — the "
        "climatological median, for drawing next to the forecast.",
    )
    memory_seasons: int | None = Field(
        default=None,
        description="Earlier seasons of this field the season forecast compared with "
        "their crops' calendars; 0 when `dates` and `crop_history` held none.",
    )
    hindcast_from: date | None = Field(
        default=None,
        description="Set when the crop's season had ended by the end of the context: "
        "the forecast was then made from this calendar forecast date, with only the "
        "observations up to it — what the forecast would have said then. The "
        "observations after it are the truth to compare against.",
    )
    precomputed_at: datetime | None = Field(
        default=None,
        description="Set when the season forecast came from the weekly precompute "
        "(`scripts/precompute_outlooks.py`) rather than live: when it was computed. "
        "Served only when it saw the same latest scene as the request.",
    )
    events: list[EventResponse] | None = Field(
        default=None,
        description="Management events and unexplained drops of the current crop "
        "season up to the forecast date (season forecast of LAI); `null` on the raw path.",
    )
    crop_dates: list[CropDateResponse] | None = Field(
        default=None,
        description="Peak, maturity and harvest with their 10-90 % range, as far as the "
        "crop has them (grassland none, sugar beet and potato the peak); `null` on the "
        "raw path.",
    )
    alert: AlertResponse | None = Field(
        default=None,
        description="The departure alert (season forecast of LAI): a hint that the field "
        "runs below its forecast, not a warning to act on. Comes with its precision, "
        "recall and lift on the test seasons; `null` where there is none.",
    )
    season_ended: date | None = Field(
        default=None,
        description="Set when a harvest was detected: the date the crop came off the "
        "field. There is then nothing to forecast, so `dates` and the fan are empty; "
        "events, crop dates and the note still describe the season.",
    )
    covariates: list[str] = Field(
        default_factory=list,
        description="Past covariates actually fed to the model. Empty means the "
        "forecast saw nothing but its own history.",
    )
    forecast_covariates: list[str] = Field(
        default_factory=list,
        description="Real AROME weather-forecast future covariates, where the ~60h "
        "forecast horizon actually reaches; NaN elsewhere. Empty means calendar-only, "
        "either because use_weather=False or the forecast service was unavailable.",
    )
    note: str


class HistoryResponse(BaseModel):
    """The field centre's earlier seasons, as the season forecast would use them."""

    lat: float
    lon: float
    metric: str
    dates: list[date] = Field(description="Clear Sentinel-2 scenes before `start`")
    values: list[float | None]
    crops: dict[int, str] = Field(
        default_factory=dict, description="AMA crop code by harvest year, from INVEKOS"
    )
    seasons: int = Field(
        description="Earlier seasons with a crop calendar and enough clear scenes to "
        "be compared — what `memory_seasons` of a forecast will report"
    )
    errors: dict[str, str] = Field(default_factory=dict)
    attributions: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    collection: str
    cache_dir: str
    forecasting_available: bool


class WeatherSeriesResponse(BaseModel):
    source: str
    resource: str
    dates: list[date]
    variables: dict[str, list[float | None]]
    units: dict[str, str]


class SoilLayerResponse(BaseModel):
    top_cm: int
    bottom_cm: int
    properties: dict[str, float]


class SoilResponse(BaseModel):
    source: str
    layers: list[SoilLayerResponse]
    site: dict[str, float | str]
    units: dict[str, str]


class CropYear(BaseModel):
    year: int
    snar_code: str | None
    crop_name: str | None
    crop_group: str | None
    area_ha: float | None
    organic: bool | None


class ContextResponse(BaseModel):
    """Everything about a location that is not the satellite time series.

    Weather, soil and the crop rotation are what explain a growth curve, so the
    explorer shows them beside it rather than leaving the curve to speak for itself.
    """

    lat: float
    lon: float
    weather: list[WeatherSeriesResponse]
    soil: list[SoilResponse]
    crops: list[CropYear]
    derived: dict[str, list[float | None]] = Field(
        default_factory=dict,
        description="Series computed from the weather rather than fetched: growing "
        "degree days and their cumulative sum.",
    )
    errors: dict[str, str] = Field(default_factory=dict)
    attributions: list[str] = Field(default_factory=list)
