"""Administrative regions for Austria, from the Eurostat GISCO NUTS boundaries.

Two jobs, both needed by the sampling layer:

* **Stratification** — drawing points uniformly over Austria's bounding box wastes
  most draws on the Alps. Drawing per NUTS-3 region gives a sample that covers the
  country evenly and is balanced by construction, which is what makes a
  region-versus-region comparison (e.g. drought severity) meaningful.
* **Labelling** — every regional agricultural statistic we can validate against is
  published per NUTS region: Eurostat `apro_cpshr` at NUTS-2 and Statistik Austria's
  Feldfruchternte per Bundesland, which *is* NUTS-2. A point without a region label
  cannot be joined to any of them.

GISCO ships one GeoJSON file per level for all of Europe. We download it once, keep
only the Austrian features, and cache that slim file — the full 01M level-3 file is
~28 MB, the Austrian part is under 2 MB.

Unlike the other sources this one returns `NutsRegion`, which carries a shapely
geometry rather than only `models.py` scalars. The geometry is the point of the
module: callers sample inside it. `label()` returns a plain `RegionLabel`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from remote_sensing_crop_forecast.models import RegionLabel
from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

logger = logging.getLogger(__name__)

#: NUTS-2 is exactly the Bundesland for Austria. The codes are part of the NUTS
#: classification and stable across vintages, so mapping them here avoids a second
#: multi-megabyte download just to learn nine names.
BUNDESLAND_BY_NUTS2: dict[str, str] = {
    "AT11": "Burgenland",
    "AT12": "Niederösterreich",
    "AT13": "Wien",
    "AT21": "Kärnten",
    "AT22": "Steiermark",
    "AT31": "Oberösterreich",
    "AT32": "Salzburg",
    "AT33": "Tirol",
    "AT34": "Vorarlberg",
}


@dataclass(frozen=True)
class NutsRegion:
    """One NUTS-3 region with its boundary."""

    nuts3: str
    name: str
    geometry: BaseGeometry

    @property
    def nuts2(self) -> str:
        return self.nuts3[:4]

    @property
    def bundesland(self) -> str:
        return BUNDESLAND_BY_NUTS2.get(self.nuts2, self.nuts2)

    def label(self) -> RegionLabel:
        return RegionLabel(
            nuts3=self.nuts3,
            nuts3_name=self.name,
            nuts2=self.nuts2,
            bundesland=self.bundesland,
        )


class NutsSource(HttpSource):
    """Austrian NUTS-3 boundaries, downloaded once and cached on disk."""

    namespace = "nuts"

    #: Regions that are urban to the point of having no meaningful arable area.
    #: Sampling them only burns requests on rejected draws.
    NON_AGRICULTURAL = frozenset({"AT130"})

    @cached_property
    def regions(self) -> list[NutsRegion]:
        """Every Austrian NUTS-3 region, ordered by code."""
        payload = self._austrian_features()
        regions = [
            NutsRegion(
                nuts3=str(feature["properties"]["NUTS_ID"]),
                name=str(
                    feature["properties"].get("NAME_LATN") or feature["properties"]["NUTS_ID"]
                ),
                geometry=shape(feature["geometry"]),
            )
            for feature in payload["features"]
        ]
        return sorted(regions, key=lambda region: region.nuts3)

    def agricultural_regions(self) -> list[NutsRegion]:
        """Regions worth sampling — every one except the purely urban ones."""
        return [r for r in self.regions if r.nuts3 not in self.NON_AGRICULTURAL]

    def label(self, lat: float, lon: float) -> RegionLabel | None:
        """The region containing a point, or None if it is outside Austria."""
        region = self.region_at(lat, lon)
        return region.label() if region else None

    def region_at(self, lat: float, lon: float) -> NutsRegion | None:
        point = Point(lon, lat)
        for index in self._index.query(point):
            region = self.regions[int(index)]
            if region.geometry.covers(point):
                return region
        return None

    # -- internals ---------------------------------------------------------------

    @cached_property
    def _index(self) -> STRtree:
        return STRtree([region.geometry for region in self.regions])

    @property
    def _cache_path(self) -> Path:
        settings = self.settings
        name = f"nuts3_at_{settings.nuts_year}_{settings.nuts_resolution}.geojson"
        return settings.cache_dir / self.namespace / name

    def _austrian_features(self) -> dict[str, Any]:
        path = self._cache_path
        if path.exists():
            with path.open() as handle:
                loaded: dict[str, Any] = json.load(handle)
                return loaded

        url = self.settings.nuts_geojson_url.format(
            resolution=self.settings.nuts_resolution,
            year=self.settings.nuts_year,
            level=3,
        )
        logger.info("downloading NUTS-3 boundaries from %s", url)
        response = self.client.get(url)
        if response.status_code >= 400:
            raise SourceError(f"{response.status_code} from {url}")

        collection = response.json()
        features = [
            feature
            for feature in collection.get("features", [])
            if (feature.get("properties") or {}).get("CNTR_CODE") == "AT"
        ]
        if not features:
            raise SourceError(f"no Austrian features in {url}")

        slim: dict[str, Any] = {"type": "FeatureCollection", "features": features}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            json.dump(slim, handle)
        return slim


__all__ = ["BUNDESLAND_BY_NUTS2", "NutsRegion", "NutsSource"]
