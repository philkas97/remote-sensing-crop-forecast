"""Soil at a point, from ISRIC SoilGrids (global) and BFW eBOD (Austria).

SoilGrids gives depth-resolved physical properties everywhere at 250 m. eBOD is the
Austrian official soil survey, much finer, and carries the site classifications the
Austrian soil survey works in — Ackerwert, rooting depth, permeability, water regime.

A trap worth naming: eBOD's public vector tiles encode those as small **ordinal class
codes**, not as the underlying measurement. `ackerwert = 5` is the top of a five-class
scale, not five points out of a hundred, and reading it as a score inverts the meaning
at the low end. `ebod_legends` carries the published labels, and every code is
returned with its label beside it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mercantile

from remote_sensing_crop_forecast.ebod_legends import ORDERED_SCALES, describe
from remote_sensing_crop_forecast.models import PointQuery, SoilLayer, SoilProfile
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

#: SoilGrids properties. `wv0033`/`wv1500` are water content at field capacity and
#: wilting point — their difference is plant-available water, a direct drought input.
SOILGRIDS_PROPERTIES = [
    "bdod",
    "cec",
    "cfvo",
    "clay",
    "sand",
    "silt",
    "nitrogen",
    "phh2o",
    "soc",
    "wv0033",
    "wv1500",
]

SOILGRIDS_DEPTHS = ["0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm"]

#: eBOD vector-tile attributes worth carrying forward.
#:
#: Most of these are *ordinal class codes*, not measurements — see `ebod_legends`.
#: `ackerwert = 5` is the top of a five-class scale ("hochwertig"), not five points
#: out of a hundred.
EBOD_FIELDS = [
    "ackerwert",
    "gruenlandwert",
    "bodenart",
    "bodentyp",
    "ausgangsmaterial",
    "gruendigkeit",
    "durchlaessigkeit",
    "bodenreaktion",
    "nutzbare_feldkapazitaet",
    "humuswert",
    "kalkgehalt",
    "wasserverhaeltnisse",
    "bofo_id",
]


class SoilGridsSource(HttpSource):
    """ISRIC SoilGrids v2.0 point query."""

    namespace = "soilgrids"

    def fetch(
        self,
        query: PointQuery,
        properties: list[str] | None = None,
        depths: list[str] | None = None,
    ) -> SoilProfile:
        payload = self.get_json(
            self.settings.soilgrids_url,
            {
                "lon": query.lon,
                "lat": query.lat,
                "property": properties or SOILGRIDS_PROPERTIES,
                "depth": depths or SOILGRIDS_DEPTHS,
                "value": "mean",
            },
        )
        return self._parse(payload)

    @staticmethod
    def _parse(payload: dict[str, Any]) -> SoilProfile:
        layers_in = payload.get("properties", {}).get("layers")
        if layers_in is None:
            raise SourceError("SoilGrids response has no properties.layers")

        # Values arrive as integers scaled by a per-property factor, e.g. clay=252
        # with d_factor=10 means 25.2 %. Dividing by a hardcoded 10 is wrong for
        # several properties, so we read the factor out of the response.
        by_depth: dict[tuple[int, int], dict[str, float]] = {}
        units: dict[str, str] = {}

        for layer in layers_in:
            name = layer["name"]
            measure = layer.get("unit_measure") or {}
            factor = float(measure.get("d_factor") or 1)
            units[name] = measure.get("target_units") or measure.get("mapped_units", "")

            for depth in layer.get("depths", []):
                rng = depth.get("range", {})
                key = (int(rng.get("top_depth", 0)), int(rng.get("bottom_depth", 0)))
                value = (depth.get("values") or {}).get("mean")
                if value is None:
                    continue
                by_depth.setdefault(key, {})[name] = float(value) / factor

        layers = [
            SoilLayer(top_cm=top, bottom_cm=bottom, properties=props)
            for (top, bottom), props in sorted(by_depth.items())
        ]
        profile = SoilProfile(source="soilgrids", layers=layers, units=units)
        return profile.model_copy(update={"site": _derive_site(layers)})


class EbodSource(HttpSource):
    """BFW eBOD Austrian soil map, read from its public vector tiles.

    There is no point-query API, so we fetch the tile containing the point at max
    zoom, decode the MVT, and find the polygon that contains it. That is more work
    than a REST call but keeps us on the free, CC BY licensed tile set.
    """

    namespace = "ebod"

    def fetch(self, query: PointQuery) -> SoilProfile:
        if not query.in_austria:
            raise SourceError("eBOD covers Austria only")

        properties = self._lookup(query)
        if properties is None:
            raise SourceError(
                f"no eBOD soil polygon at ({query.lat}, {query.lon}) — "
                "the point may be non-agricultural (forest, urban, water)"
            )

        site: dict[str, float | str] = {}
        for field in EBOD_FIELDS:
            value = properties.get(field)
            if value is None:
                continue
            site[field] = float(value) if isinstance(value, (int, float)) else str(value)
            # Carry the published label beside the code. The code alone reads like a
            # measurement and is not one.
            label = describe(field, value) if isinstance(value, (int, float)) else None
            if label is not None:
                site[f"{field}_class"] = label

        return SoilProfile(
            source="ebod",
            layers=[],
            site=site,
            units={field: "ordinal class" for field in ORDERED_SCALES if field in site},
        )

    def _lookup(self, query: PointQuery) -> dict[str, Any] | None:
        tile = mercantile.tile(query.lon, query.lat, self.settings.ebod_zoom)
        features = self._tile_features(tile)
        if not features:
            return None

        from shapely.geometry import Point, shape

        point = Point(query.lon, query.lat)
        for feature in features:
            try:
                geometry = shape(feature["geometry"])
            except (AttributeError, KeyError, ValueError):
                continue
            if geometry.covers(point):
                return dict(feature.get("properties") or {})
        return None

    def _tile_features(self, tile: mercantile.Tile) -> list[dict[str, Any]]:
        """Decoded features of one eBOD tile, cached like any other response."""
        import mapbox_vector_tile

        cache_key = {"z": tile.z, "x": tile.x, "y": tile.y}
        cached = self.cache.get(self.namespace, cache_key)
        if cached is not None:
            return list(cached)

        url = self.settings.ebod_tile_url.format(z=tile.z, x=tile.x, y=tile.y)
        response = self.client.get(url)
        if response.status_code == 404:
            self.cache.set(self.namespace, cache_key, [])
            return []
        if response.status_code >= 400:
            raise SourceError(f"{response.status_code} from eBOD tile {url}")

        # `default_options` with the tile's geographic bounds makes the decoder emit
        # lon/lat coordinates instead of tile-local integers, so the containment test
        # below can use the query point directly.
        bounds = mercantile.bounds(tile)
        decoded = mapbox_vector_tile.decode(
            response.content,
            default_options={
                "y_coord_down": False,
                "transformer": _tile_to_wgs84(bounds),
            },
        )

        features: list[dict[str, Any]] = []
        for layer in decoded.values():
            features.extend(layer.get("features", []))

        self.cache.set(self.namespace, cache_key, features)
        return features


def _tile_to_wgs84(
    bounds: mercantile.LngLatBbox, extent: int = 4096
) -> Callable[[float, float], tuple[float, float]]:
    """Build a tile-local -> WGS84 coordinate transformer for MVT decoding."""

    def transform(x: float, y: float) -> tuple[float, float]:
        lon = bounds.west + (x / extent) * (bounds.east - bounds.west)
        lat = bounds.south + (y / extent) * (bounds.north - bounds.south)
        return lon, lat

    return transform


def _derive_site(layers: list[SoilLayer]) -> dict[str, float | str]:
    """Topsoil aggregates worth having as scalar features.

    Plant-available water capacity (field capacity minus wilting point) is the
    single most useful derived soil number for drought-limited growth.
    """
    topsoil = [layer for layer in layers if layer.top_cm < 30]
    if not topsoil:
        return {}

    site: dict[str, float | str] = {}

    def weighted(name: str) -> float | None:
        total_depth = 0.0
        total = 0.0
        for layer in topsoil:
            value = layer.properties.get(name)
            if value is None:
                continue
            depth = min(layer.bottom_cm, 30) - layer.top_cm
            total += value * depth
            total_depth += depth
        return total / total_depth if total_depth else None

    for name in ("clay", "sand", "silt", "soc", "phh2o", "nitrogen", "bdod"):
        value = weighted(name)
        if value is not None:
            site[f"{name}_0_30cm"] = round(value, 3)

    fc, wp = weighted("wv0033"), weighted("wv1500")
    if fc is not None and wp is not None:
        # 300 mm = 30 cm expressed in mm, so a vol-% difference becomes mm of water.
        site["awc_0_30cm_mm"] = round((fc - wp) / 100.0 * 300.0, 2)

    return site


__all__ = [
    "EBOD_FIELDS",
    "SOILGRIDS_DEPTHS",
    "SOILGRIDS_PROPERTIES",
    "EbodSource",
    "SoilGridsSource",
]
