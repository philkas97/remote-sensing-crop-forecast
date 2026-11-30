"""Regional crop yields from Eurostat `apro_cpshr` — the validation target.

This is the only source in the project that is not an *input*. Everything under
`sources/` else answers "what was happening at this point"; this one answers "how
much was actually harvested in this Bundesland", and exists so a point-level
productivity metric can be checked against something real. See
docs/research/yield-target.md for why that indirection is unavoidable: point-level
yield is not public and will not become public, so the metric is defined physically
at the point and *validated by aggregation* to NUTS-2.

Two traps, both verified live rather than assumed (2026-09-04, AT12/2023):

1. **The yield cell is empty for Austria.** `strucpro` offers `YLD_HUMD_EU_T_HA`,
   and for every Austrian crop it comes back `None`. Area (`AR_THS_HA`) and harvest
   (`HPRD_HUMD_EU_THS_T`) are present, so the yield has to be divided out. Reading
   the published cell would silently produce an empty table.
2. **The response is JSON-stat 2.0, not records.** `value` is a sparse map from a
   flat row-major index into the `size` vector, so a missing cell is an absent key
   rather than a null — `_value` reproduces that arithmetic.

The result is a validation sample of hundreds of rows, not a training set: 9 regions
x ~10 years x ~12 crops. Enough to rank candidate metrics, far too little to fit one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from remote_sensing_crop_forecast.sources.base import HttpSource, SourceError

logger = logging.getLogger(__name__)

#: Eurostat crop codes for the groups this project samples, so a point's
#: `crop_group` can be matched to a published yield. Deliberately partial and
#: deliberately explicit: `winter_cereal` covers several Eurostat codes and there is
#: no single right one, so the mapping names the dominant Austrian crop of each
#: group rather than pretending to a total.
#:
#: `root_crop` maps to sugar beet and `oilseed` to winter rape because those carry
#: the area in Austria; a run that cares about potato or sunflower should pass its
#: own codes rather than have this table guess.
CROP_GROUP_TO_EUROSTAT: dict[str, str] = {
    "winter_cereal": "C1111",  # common winter wheat and spelt
    "spring_cereal": "C1310",  # barley (spring barley dominates the spring sowing)
    "maize": "C1500",  # grain maize and corn-cob mix
    "oilseed": "I1111",  # winter rape
    "root_crop": "R2000",  # sugar beet
    "legume": "C2000",  # dried pulses and protein crops
}

#: The two cells the yield is computed from, and the published cell that is empty.
AREA_CODE = "AR_THS_HA"
HARVEST_CODE = "HPRD_HUMD_EU_THS_T"
PUBLISHED_YIELD_CODE = "YLD_HUMD_EU_T_HA"


class RegionalYield(BaseModel):
    """One published yield: a crop, a NUTS-2 region, a year."""

    nuts2: str = Field(description="NUTS-2 code, e.g. AT12 for Niederösterreich.")
    year: int
    eurostat_crop: str = Field(description="Eurostat crop code, e.g. C1111.")
    crop_group: str | None = Field(
        default=None, description="Our crop group, when the row was requested for one."
    )
    area_kha: float = Field(description="Harvested area, thousand hectares.")
    harvest_kt: float = Field(description="Production at EU standard humidity, thousand tonnes.")

    @property
    def yield_t_ha(self) -> float:
        """Tonnes per hectare, divided out because Eurostat's own cell is empty here."""
        return self.harvest_kt / self.area_kha


class EurostatYieldSource(HttpSource):
    """Published crop yields per NUTS-2 region and year."""

    namespace = "eurostat_yield"

    def fetch(
        self,
        nuts2: str,
        years: Sequence[int],
        crops: Iterable[str] | None = None,
    ) -> list[RegionalYield]:
        """Every available (crop, year) yield for one region.

        One request per region covering all requested years: `time` is passed as a
        list, which httpx encodes as repeated parameters and the API accepts, so nine
        years cost one call rather than nine. The list goes into the cache key too,
        so a run asking for a different span fetches rather than reusing a subset.

        Crops are filtered client-side. The response carries all 79 codes whatever is
        asked for, so filtering server-side would save no bytes and would cost one
        cache entry per crop subset.
        """
        wanted = set(crops) if crops is not None else set(CROP_GROUP_TO_EUROSTAT.values())
        payload = self.get_json(
            self.settings.eurostat_yield_url,
            params={"format": "JSON", "lang": "EN", "geo": nuts2, "time": sorted(years)},
        )
        return list(self._parse(payload, nuts2, wanted))

    def _parse(self, payload: Any, nuts2: str, wanted: set[str]) -> Iterable[RegionalYield]:
        try:
            sizes = payload["size"]
            order = payload["id"]
            dimension = payload["dimension"]
            values = payload["value"]
        except (KeyError, TypeError) as exc:
            raise SourceError(f"unexpected apro_cpshr payload for {nuts2}: {exc}") from exc

        crop_index = dimension["crops"]["category"]["index"]
        struc_index = dimension["strucpro"]["category"]["index"]
        time_index = dimension["time"]["category"]["index"]

        by_group = {code: group for group, code in CROP_GROUP_TO_EUROSTAT.items()}

        for crop in sorted(wanted & set(crop_index)):
            for year_label, year_pos in sorted(time_index.items()):
                positions = {"crops": crop_index[crop], "time": year_pos}
                area = _value(
                    values, sizes, order, positions | {"strucpro": struc_index[AREA_CODE]}
                )
                harvest = _value(
                    values, sizes, order, positions | {"strucpro": struc_index[HARVEST_CODE]}
                )
                if not area or harvest is None:
                    # A zero area is not a zero yield, it is an unreported cell —
                    # dividing by it would invent an infinity and poison the mean
                    # of whatever region-year it lands in.
                    continue
                yield RegionalYield(
                    nuts2=nuts2,
                    year=int(year_label),
                    eurostat_crop=crop,
                    crop_group=by_group.get(crop),
                    area_kha=float(area),
                    harvest_kt=float(harvest),
                )


def _value(
    values: Any,
    sizes: Sequence[int],
    order: Sequence[str],
    positions: dict[str, int],
) -> float | None:
    """One cell out of the sparse JSON-stat `value` map.

    JSON-stat stores a dense row-major index into `size` but serialises only the
    cells that exist — as a dict whose keys may be strings or ints depending on the
    serialiser. Both are tried; an absent key means "not reported", which is a
    different thing from zero and must stay `None`.

    Axes not named in `positions` are taken at 0, which is right only because every
    such axis (`freq`, `geo`) is length 1 in the requests this source makes. Asking
    for several regions in one call would need them named here too.
    """
    flat = 0
    for axis, size in zip(order, sizes, strict=True):
        flat = flat * size + positions.get(axis, 0)
    cell = values.get(str(flat), values.get(flat))
    return float(cell) if cell is not None else None


__all__ = [
    "AREA_CODE",
    "CROP_GROUP_TO_EUROSTAT",
    "HARVEST_CODE",
    "PUBLISHED_YIELD_CODE",
    "EurostatYieldSource",
    "RegionalYield",
]
