"""Crop type at a point and time, from AMA INVEKOS via the LFRZ OGC API Features service.

This answers the project's "which crop stood on this point in year X" question.
Because every subsidised parcel in Austria is declared annually, INVEKOS is close to
a complete crop-type ground truth from 2015 onward — which is what makes supervised
work on Austrian fields possible at all.

We query the OGC API Features service rather than downloading the annual
country-wide GeoPackages. For single points that is orders of magnitude cheaper; for
bulk training-set construction, switch to the GeoPackage downloads documented in
`docs/research/data-sources.md`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from remote_sensing_crop_forecast.models import CropParcel, PointQuery
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError, SourceNotFound

logger = logging.getLogger(__name__)

_Answer = TypeVar("_Answer")

#: Years published as a single collection, before AMA split into two yearly releases.
_SINGLE_RELEASE_YEARS = range(2015, 2022)

#: Coarse crop groups over SNAR codes, for stratified sampling and for conditioning
#: the forecasting model. Every code here was observed in the live service; the codes
#: are NOT prefix-structured, so this is an explicit mapping rather than a rule.
#: Incomplete by construction — AMA publishes several hundred codes and this covers the
#: common arable and grassland ones. Extended in 2026-08 from a frequency count over
#: ~7000 cached bbox responses: the mapping was missing the field peas and field beans
#: that carry the legume group (201, 202), five spring-cereal codes including spring
#: wheat, and the two alpine-pasture codes that are the largest land use in the file.
#: Since 2023 INVEKOS splits peas and field beans by sowing season: 211
#: WINTERACKERBOHNEN, 212 SOMMERACKERBOHNEN, 213 WINTERKÖRNERERBSEN, 214
#: SOMMERKÖRNERERBSEN (201 and 202 end in 2022); all four are `legume` (v3, T17).
#: `crop_group()` returns None for anything unmapped, which callers must handle. The
#: authoritative label is always `snar_code` itself.
CROP_GROUPS: dict[str, tuple[str, ...]] = {
    # Winter cereals: sown autumn, senesce early summer. Two green-up phases in the
    # NDVI trace (autumn establishment, spring resumption) with a winter dip between.
    "winter_cereal": ("110", "112", "113", "116", "138", "142", "145", "165", "181"),
    # Spring cereals: single green-up, sown Mar-Apr, harvested Jul-Aug.
    "spring_cereal": ("111", "114", "137", "141", "146", "155", "157", "166"),
    # C4 summer crops: latest green-up (May-Jun), peak Aug, very steep senescence.
    "maize": ("105", "106", "109", "173"),
    "millet_sorghum": ("117", "118"),
    "oilseed": ("301", "302", "307", "308", "506", "751"),
    "legume": ("201", "202", "208", "211", "212", "213", "214", "622", "625"),
    "root_crop": ("513", "519", "524", "525", "651"),
    # Multi-cut forage: repeated saw-tooth NDVI within one season, not a single curve.
    "forage_legume_grass": ("115", "633", "634", "635", "636", "637", "638", "642", "679"),
    "grassland": ("701", "704", "707", "708", "710", "715", "716", "717"),
    # Alpine summer pasture. Its own group rather than grassland: it lies above
    # 1000 m, greens up six weeks later, and is grazed rather than cut — so it
    # neither looks nor behaves like a valley meadow. Together the two codes are the
    # single largest land use in the INVEKOS data, and in a dry year the west of
    # Austria is felt here first.
    "alpine_pasture": ("990", "992"),
    "fallow": ("721", "771", "773"),
    "vegetable": ("696", "697"),
    "permanent_crop": ("817", "831", "855", "861", "901"),
    # Landscape elements (GLOEZ) and woody biomass: present in the data, but not crops.
    # Worth excluding explicitly rather than silently treating as fields.
    "landscape_element": (
        "350",
        "351",
        "352",
        "353",
        "355",
        "359",
        "360",
        "361",
        "362",
        "863",
    ),
    "other_arable": ("661",),
}

#: Groups whose NDVI trace is not a single-peaked growth curve. A forecaster trained on
#: one growth curve per season must not be fed these without special handling:
#: multi-cut forage has several peaks per year, permanent crops carry over between
#: years, and landscape elements are not managed as crops at all.
NON_SINGLE_CURVE_GROUPS = frozenset(
    {
        "alpine_pasture",
        "forage_legume_grass",
        "grassland",
        "landscape_element",
        "permanent_crop",
    }
)


class InvekosSource(HttpSource):
    """AMA INVEKOS Schläge (single-crop parcels) at a point, per year."""

    namespace = "invekos"

    def collection_keys(self, year: int) -> list[str]:
        """Collection keys for a year, newest release first.

        AMA publishes two releases per year from 2022 on: `_1` in spring (the
        declaration as filed) and `_2` in winter (corrected, and the only one with
        the organic-farming flag populated). We prefer the corrected release.
        """
        if year in _SINGLE_RELEASE_YEARS:
            return [str(year)]
        return [f"{year}_2", f"{year}_1"]

    def available_collections(self) -> list[str]:
        """Collection ids the service currently offers."""
        payload = self.get_json(f"{self.settings.invekos_url}/collections", {"f": "json"})
        return [c["id"] for c in payload.get("collections", [])]

    def is_published(self, year: int) -> bool:
        """Whether AMA has published a release of the year's declaration."""
        offered = set(self.available_collections())
        template = self.settings.invekos_collection_template
        return any(template.format(key=key) in offered for key in self.collection_keys(year))

    def fetch_year(
        self, query: PointQuery, year: int, buffer_deg: float = 1e-4
    ) -> CropParcel | None:
        """The parcel covering the point in one year, or None if there is none.

        A missing result is normal, not an error: the point may be forest, urban,
        water, or land whose holder claims no subsidy. An outage is one, and is raised
        as in `list_parcels`.
        """
        for _, parcel in self._releases(
            year, lambda key: self._fetch_collection(query, year, key, buffer_deg)
        ):
            if parcel is not None:
                return parcel
        return None

    def _releases(self, year: int, ask: Callable[[str], _Answer]) -> Iterator[tuple[str, _Answer]]:
        """Each release of a year that answers `ask`, with its answer, the newest first.

        A release can be absent (the current year's winter update, say), and the next
        one is asked. No answer at all is one only if none of them exists; a failure
        other than a 404 is then raised.
        """
        answered, outage = False, None
        for key in self.collection_keys(year):
            try:
                answer = ask(key)
            except SourceError as exc:
                logger.debug("INVEKOS %s unavailable: %s", key, exc)
                if not isinstance(exc, SourceNotFound):
                    outage = exc
                continue
            answered = True
            yield key, answer
        if outage is not None and not answered:
            raise outage

    def fetch(self, query: PointQuery, buffer_deg: float = 1e-4) -> list[CropParcel]:
        """One parcel per year spanned by the query's date range, oldest first.

        This is the crop-rotation history of the point, which matters because the
        previous crop constrains what grows next and how the season starts.
        """
        parcels: list[CropParcel] = []
        for year in range(query.start.year, query.end.year + 1):
            parcel = self.fetch_year(query, year, buffer_deg=buffer_deg)
            if parcel is not None:
                parcels.append(parcel)
        return parcels

    def list_parcels(
        self,
        bbox: tuple[float, float, float, float],
        year: int,
        *,
        limit: int = 100,
        start_index: int = 0,
    ) -> list[tuple[CropParcel, BaseGeometry]]:
        """Every parcel intersecting a bbox, with its boundary.

        `fetch_year` answers "what grows on this point"; this answers "which parcels
        are here", which is what building a sample of points needs. The geometry
        comes back because the caller has to place a point inside the parcel and
        away from its edge, and that cannot be done from attributes.

        Service limits, verified live: `limit` is capped at 100 whatever is asked
        for, the OGC `offset` parameter is ignored, and attribute filters such as
        `snar_code=105` are ignored too. Paging is `startIndex`, taken from the
        `next` link. So a crop-specific query is impossible — callers filter client
        side, which is why they should keep every parcel a page returns rather than
        one per request.

        No parcel is an answer only if a release gave it, or if none exists for the
        year. Otherwise the failure is raised: a caller must not keep "no parcel here"
        for what was an outage.
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        params: dict[str, Any] = {
            "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "limit": min(limit, 100),
            "f": "application/geo+json",
        }
        if start_index:
            params["startIndex"] = start_index

        def ask(key: str) -> Any:
            collection = self.settings.invekos_collection_template.format(key=key)
            return self.get_json(
                f"{self.settings.invekos_url}/collections/{collection}/items", params
            )

        for key, payload in self._releases(year, ask):
            parcels: list[tuple[CropParcel, BaseGeometry]] = []
            for feature in payload.get("features") or []:
                geometry_json = feature.get("geometry")
                if not geometry_json:
                    continue
                try:
                    geometry = shape(geometry_json)
                except (AttributeError, ValueError):
                    continue
                parcels.append((self._to_parcel(feature, year, key, None), geometry))
            if parcels:
                return parcels
        return []

    # -- internals -----------------------------------------------------------------

    def _fetch_collection(
        self, query: PointQuery, year: int, key: str, buffer_deg: float
    ) -> CropParcel | None:
        collection = self.settings.invekos_collection_template.format(key=key)
        min_lon, min_lat, max_lon, max_lat = query.bbox(buffer_deg)

        # bbox is CRS84 (lon/lat) by default. Passing an explicit `bbox-crs` made the
        # service return zero features in testing, so we rely on the default.
        payload = self.get_json(
            f"{self.settings.invekos_url}/collections/{collection}/items",
            {
                "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
                "limit": 20,
                "f": "application/geo+json",
            },
        )

        features = payload.get("features") or []
        if not features:
            return None

        # The bbox has area, so it can catch neighbouring parcels. Only a polygon
        # that actually contains the point describes the crop at the point.
        match = self._containing_feature(features, query)
        if match is None:
            return None

        feature, distance_m = match
        return self._to_parcel(feature, year, key, distance_m)

    @staticmethod
    def _containing_feature(
        features: list[dict[str, Any]], query: PointQuery
    ) -> tuple[dict[str, Any], float | None] | None:
        from shapely.geometry import Point

        point = Point(query.lon, query.lat)
        for feature in features:
            geometry_json = feature.get("geometry")
            if not geometry_json:
                continue
            try:
                geometry = shape(geometry_json)
            except (AttributeError, ValueError):
                continue
            if not geometry.covers(point):
                continue
            return feature, distance_to_boundary_m(geometry, point, query.lat)
        return None

    @staticmethod
    def _to_parcel(
        feature: dict[str, Any], year: int, key: str, distance_m: float | None
    ) -> CropParcel:
        props = feature.get("properties") or {}
        organic_flag = props.get("kz_bio_oepul_jn")

        return CropParcel(
            year=year,
            version="2" if key.endswith("_2") else "1",
            snar_code=_as_str(props.get("snar_code")),
            crop_name=_as_str(props.get("snar_bezeichnung")),
            field_block_id=_as_str(props.get("fs_kennung")),
            parcel_id=_as_str(props.get("geo_id")),
            area_ha=_as_float(props.get("sl_flaeche_brutto_ha")),
            organic=None if organic_flag is None else str(organic_flag).upper() == "J",
            distance_to_edge_m=distance_m,
        )


def crop_group(snar_code: str | None) -> str | None:
    """Coarse crop group for a SNAR code, or None if unmapped."""
    if not snar_code:
        return None
    for group, codes in CROP_GROUPS.items():
        if snar_code in codes:
            return group
    return None


def has_single_growth_curve(snar_code: str | None) -> bool:
    """Whether this crop produces one green-up/senescence cycle per season.

    False for multi-cut grassland and forage (several peaks a year), permanent crops
    (canopy persists across years), and landscape elements. Use it to filter training
    data: a single-curve forecaster silently degrades if fed saw-tooth grassland.
    """
    group = crop_group(snar_code)
    if group is None:
        return False
    return group not in NON_SINGLE_CURVE_GROUPS


def distance_to_boundary_m(geometry: Any, point: Any, latitude: float) -> float | None:
    """Approximate metres from the point to the parcel boundary.

    Used to reject training points whose 10 m Sentinel-2 pixel straddles two crops.
    A local equirectangular approximation is plenty here — we only need to know
    whether the point is nearer than ~20 m to an edge, not the exact distance.
    """
    import math

    try:
        degrees = geometry.exterior.distance(point)
    except AttributeError:
        try:
            degrees = geometry.boundary.distance(point)
        except (AttributeError, ValueError):
            return None

    metres_per_degree_lat = 111_132.0
    scale = math.cos(math.radians(latitude))
    # The boundary distance mixes lat and lon degrees; using the (smaller) longitude
    # scale keeps the estimate conservative, which is what a rejection filter wants.
    return round(float(degrees) * metres_per_degree_lat * scale, 1)


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    # Several id fields come back as floats (115529469.0) despite being integers.
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "CROP_GROUPS",
    "NON_SINGLE_CURVE_GROUPS",
    "InvekosSource",
    "crop_group",
    "has_single_growth_curve",
]
