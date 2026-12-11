"""Domain types shared by every layer.

These are the contract between `sources/*` (which speak HTTP to one external API
each) and everything above them. A source converts provider-specific field names
and units into these types; nothing above a source may reference a provider's
vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import IntEnum
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Austria's bounding box in WGS84, generously padded. Used to reject typos early —
# a swapped lat/lon is the most common caller mistake and produces silently empty
# results from every source otherwise.
AUSTRIA_BBOX = (9.30, 46.30, 17.30, 49.10)


class SceneClass(IntEnum):
    """Sentinel-2 Scene Classification Layer (SCL) values."""

    NO_DATA = 0
    SATURATED = 1
    CAST_SHADOW = 2
    CLOUD_SHADOW = 3
    VEGETATION = 4
    NOT_VEGETATED = 5
    WATER = 6
    UNCLASSIFIED = 7
    CLOUD_MEDIUM_PROB = 8
    CLOUD_HIGH_PROB = 9
    THIN_CIRRUS = 10
    SNOW = 11

    @property
    def is_usable(self) -> bool:
        """Whether a pixel with this class carries valid surface reflectance."""
        return self in _USABLE_SCENE_CLASSES


_USABLE_SCENE_CLASSES = frozenset(
    {
        SceneClass.VEGETATION,
        SceneClass.NOT_VEGETATED,
        SceneClass.WATER,
        SceneClass.UNCLASSIFIED,
    }
)


class PointQuery(BaseModel):
    """One coordinate plus a closed date interval. The atomic request."""

    model_config = ConfigDict(frozen=True)

    lat: float = Field(ge=-90, le=90, description="Latitude, WGS84 (EPSG:4326)")
    lon: float = Field(ge=-180, le=180, description="Longitude, WGS84 (EPSG:4326)")
    start: date
    end: date

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, end: date, info: object) -> date:
        data = getattr(info, "data", {})
        start = data.get("start")
        if start is not None and end < start:
            raise ValueError(f"end ({end}) precedes start ({start})")
        return end

    @property
    def in_austria(self) -> bool:
        min_lon, min_lat, max_lon, max_lat = AUSTRIA_BBOX
        return min_lon <= self.lon <= max_lon and min_lat <= self.lat <= max_lat

    def bbox(self, buffer_deg: float = 1e-4) -> tuple[float, float, float, float]:
        """A small bbox around the point, for APIs that take bbox but not point."""
        return (
            self.lon - buffer_deg,
            self.lat - buffer_deg,
            self.lon + buffer_deg,
            self.lat + buffer_deg,
        )


class Observation(BaseModel):
    """One satellite acquisition reduced to a single pixel at the query point.

    Reflectance values are unitless surface reflectance in [0, 1] — the source has
    already applied the provider's scaling and offset.
    """

    model_config = ConfigDict(frozen=True)

    datetime: datetime
    collection: str
    item_id: str
    reflectance: dict[str, float]
    scene_class: SceneClass | None = None
    scene_cloud_cover: float | None = Field(
        default=None,
        description="Cloud cover of the whole tile (%), NOT of this pixel.",
    )
    indices: dict[str, float] = Field(default_factory=dict)
    biophysical: dict[str, float] = Field(
        default_factory=dict,
        description="Physical canopy variables (lai, fapar, fcover) retrieved by "
        "inverting PROSAIL. Empty when the 20 m bands or the viewing geometry are "
        "unavailable, or when inputs fall outside the retrieval's training domain.",
    )

    @property
    def is_usable(self) -> bool:
        """True when the pixel itself is cloud/shadow/snow free."""
        if self.scene_class is None:
            return False
        return self.scene_class.is_usable


class RadarObservation(BaseModel):
    """One Sentinel-1 acquisition reduced to a single point.

    `backscatter` holds terrain-corrected gamma0 in **linear** units per polarisation
    (`vv`, `vh`), not decibels. Linear is what the product stores and what averages
    correctly; the log transform belongs where the modelling happens, because a mean of
    decibels is not the decibel of a mean.

    `relative_orbit` is not bookkeeping. Backscatter depends on the viewing geometry,
    so the same field seen from two orbits differs by several dB with nothing having
    happened on the ground — measured at one Marchfeld point in May 2024, VV ranged
    from -9.35 dB to -15.55 dB across orbits within days. A series that ignores this
    carries variance no crop produced.
    """

    model_config = ConfigDict(frozen=True)

    datetime: datetime
    item_id: str
    backscatter: dict[str, float] = Field(description="Linear gamma0 per polarisation.")
    relative_orbit: int | None = None
    orbit_state: str | None = Field(
        default=None, description="ascending or descending — part of the viewing geometry."
    )

    @property
    def date(self) -> date:
        return self.datetime.date()

    @property
    def ratio(self) -> float | None:
        """VH/VV, the polarisation ratio that tracks canopy structure.

        Cross-polarised return comes from volume scattering in the canopy while
        co-polarised is dominated by the surface, so their ratio rises as a stand
        builds and falls when it is cut or harvested — the published basis for reading
        phenological stage out of radar.
        """
        vv, vh = self.backscatter.get("vv"), self.backscatter.get("vh")
        if not vv or not vh or vv <= 0 or vh <= 0:
            return None
        return vh / vv


class WeatherSeries(BaseModel):
    """A regular weather time series at the query point.

    Units are normalised at the source boundary: temperatures in degC, precipitation
    in mm, radiation in J/m^2 or W/m^2 as documented per variable.
    """

    model_config = ConfigDict(frozen=True)

    source: str
    resource: str
    timestamps: list[datetime]
    variables: dict[str, list[float | None]]
    units: dict[str, str] = Field(default_factory=dict)


class SoilLayer(BaseModel):
    """One depth interval of a soil profile. Values are in SI / percent."""

    model_config = ConfigDict(frozen=True)

    top_cm: int
    bottom_cm: int
    properties: dict[str, float]


class SoilProfile(BaseModel):
    """Soil description at the query point."""

    model_config = ConfigDict(frozen=True)

    source: str
    layers: list[SoilLayer] = Field(default_factory=list)
    site: dict[str, float | str] = Field(
        default_factory=dict,
        description="Non-depth-resolved site attributes, e.g. eBOD ackerwert/bodentyp.",
    )
    units: dict[str, str] = Field(default_factory=dict)


class CropParcel(BaseModel):
    """A Schlag (single-crop parcel) covering the query point in one year."""

    model_config = ConfigDict(frozen=True)

    year: int
    version: Literal["1", "2"] = Field(
        default="1", description="AMA release within the year: 1 = spring, 2 = winter."
    )
    snar_code: str | None = None
    crop_name: str | None = None
    field_block_id: str | None = None
    parcel_id: str | None = None
    area_ha: float | None = None
    organic: bool | None = None
    distance_to_edge_m: float | None = Field(
        default=None,
        description="Distance from the query point to the parcel boundary. Points "
        "closer than ~20 m to an edge have spectrally mixed 10 m pixels.",
    )


class PointBundle(BaseModel):
    """Everything the system knows about one point over one date range."""

    query: PointQuery
    observations: list[Observation] = Field(default_factory=list)
    radar: list[RadarObservation] = Field(
        default_factory=list,
        description="Sentinel-1 backscatter — present where the optical series is not.",
    )
    weather: list[WeatherSeries] = Field(default_factory=list)
    soil: list[SoilProfile] = Field(default_factory=list)
    crops: list[CropParcel] = Field(default_factory=list)
    errors: dict[str, str] = Field(
        default_factory=dict,
        description="Source name -> error message, for sources that failed. A partial "
        "bundle is more useful than an exception, so failures are data, not control flow.",
    )

    @property
    def usable_observations(self) -> list[Observation]:
        return [o for o in self.observations if o.is_usable]

    def attributions(self) -> list[str]:
        """Licence attributions that must accompany any user-facing output."""
        out: list[str] = []
        if self.observations:
            out.append("Contains modified Copernicus Sentinel data")
        if self.weather:
            out.append("Weather data: GeoSphere Austria / Open-Meteo")
        if any(s.source == "ebod" for s in self.soil):
            out.append("Soil map: BFW (bodenkarte.at), CC BY 3.0")
        if any(s.source == "soilgrids" for s in self.soil):
            out.append("Soil data: ISRIC SoilGrids")
        if self.crops:
            out.append("Crop data: Agrarmarkt Austria (AMA), CC BY 4.0")
        return out


class RegionLabel(BaseModel):
    """Where a point sits in the Austrian administrative hierarchy.

    NUTS-3 is the finest level at which regional agricultural statistics are
    published, and NUTS-2 is exactly the Bundesland — which is the level Statistik
    Austria reports hectare yields at. Carrying both means a point-level result can
    be aggregated to whichever level a reference statistic exists for.
    """

    nuts3: str
    nuts3_name: str
    nuts2: str
    bundesland: str


# -- ensemble weather forecasts ------------------------------------------------------
# Plain dataclasses, not Pydantic: they carry numpy arrays of tens of thousands of
# ensemble values, which validation would copy element by element.


@dataclass(frozen=True)
class EC46Run:
    """One EC46 run at one point: daily members and weekly ensemble-mean anomalies."""

    fetched: date
    days: list[date]
    members: dict[str, np.ndarray]  # variable -> (51, n_days), member 0 = control
    weeks: list[date]  # Monday of each week
    anomalies: dict[str, np.ndarray]  # variable -> (n_weeks,)


@dataclass(frozen=True)
class EnsembleDaily:
    """Ensemble runs on a grid as daily values: (init, member, day, lat, lon).

    Temperature in degC, precipitation in mm per day. For reforecasts `inits` are the
    hindcast dates and `model_dates` the real-time runs they were made for.
    """

    inits: list[date]
    latitude: np.ndarray
    longitude: np.ndarray
    values: np.ndarray
    model_dates: list[date] | None = None
