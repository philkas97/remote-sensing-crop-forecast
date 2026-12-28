"""Draw a stratified random sample of Austrian field points.

The forecasting work so far ran on a dozen hand-picked points. Anything that claims
to say something about *crops* or about *regions* needs a sample that was drawn, not
chosen: enough points per crop, per year and per region that a difference between
groups is a difference in the data rather than in which fields we happened to like.

The draw is stratified, not uniform. A uniform draw over Austria's bounding box lands
in the Alps most of the time, and a uniform draw over arable land would give
Niederösterreich ten times the weight of Tirol — fine for a national average, useless
for comparing regions. So we draw per NUTS-3 region and per crop group, and record
how many draws each stratum actually yielded, because some combinations (maize in
Tirol) genuinely do not exist.

Layering: this module composes `sources/` and holds no HTTP and no provider field
names, like `collect.py`.

Sampling one point:

1. pick a NUTS-3 region, then a uniformly random point inside its boundary;
2. ask INVEKOS for the parcels in a small bbox around that point;
3. keep the parcels that are large enough, of a wanted crop group, and — unless asked
   otherwise — of a crop whose season is a single growth curve;
4. place a random point inside the chosen parcel, at least `min_edge_m` from its
   boundary so the 10 m pixel is not a mixture of two fields.

Steps 2-3 are the expensive part, so every parcel a request returns goes into a pool
per (region, year) and is drawn from later. Hunting for maize therefore also fills
the wheat pool for free, which matters because the service ignores attribute filters.
"""

from __future__ import annotations

import hashlib
import logging
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import shapely
from pydantic import BaseModel, Field
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.config import settings as default_settings
from remote_sensing_crop_forecast.models import CropParcel, PointQuery
from remote_sensing_crop_forecast.sources import InvekosSource, NutsRegion, NutsSource
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.crop import crop_group, distance_to_boundary_m

logger = logging.getLogger(__name__)

#: Crop groups with one growth curve per season and enough area in Austria to be
#: sampled everywhere they occur. This is the default training population.
MAIN_CROP_GROUPS: tuple[str, ...] = (
    "winter_cereal",
    "spring_cereal",
    "maize",
    "oilseed",
    "root_crop",
    "legume",
)

#: For the drought question the population is different: grassland is the dominant
#: land use in the west and the first thing a dry summer shows up in, so leaving it
#: out would answer "which arable region is worst hit" rather than "which region".
DROUGHT_CROP_GROUPS: tuple[str, ...] = (
    *MAIN_CROP_GROUPS,
    "grassland",
    "forage_legume_grass",
    "alpine_pasture",
)


class SamplePoint(BaseModel):
    """One drawn point: where, when, which crop, and which region."""

    point_id: str = Field(description="Stable hash of coordinates and year.")
    lat: float
    lon: float
    year: int
    stratum: str = Field(description="Which sampling job produced this point.")

    snar_code: str | None = None
    crop_name: str | None = None
    crop_group: str | None = None
    area_ha: float | None = None
    organic: bool | None = None
    distance_to_edge_m: float | None = None
    parcel_id: str | None = None

    nuts3: str | None = None
    nuts3_name: str | None = None
    nuts2: str | None = None
    bundesland: str | None = None


@dataclass
class SamplingReport:
    """What the draw actually produced, per stratum.

    Recorded rather than printed because a shortfall is a finding: "no maize in
    AT332" is information about Austrian agriculture, and a dataset that silently
    contains 40 maize points where 60 were asked for invites a wrong conclusion.
    """

    requested: dict[tuple[str, ...], int] = field(default_factory=lambda: defaultdict(int))
    drawn: dict[tuple[str, ...], int] = field(default_factory=lambda: defaultdict(int))

    def shortfalls(self) -> list[tuple[tuple[str, ...], int, int]]:
        out = []
        for key, want in sorted(self.requested.items()):
            got = self.drawn.get(key, 0)
            if got < want:
                out.append((key, want, got))
        return out


def point_id(lat: float, lon: float, year: int) -> str:
    """Stable short id, so a re-run reuses the same files as the previous one."""
    digest = hashlib.sha1(f"{lat:.6f},{lon:.6f},{year}".encode()).hexdigest()
    return digest[:12]


def site_id(lat: float, lon: float) -> str:
    """Stable short id for a *site* — a coordinate without a year.

    Deliberately separate from `point_id`, which hashes the year in as well. A
    multi-year record is one file covering many seasons, so keying it by year would
    give the same field several ids and defeat the resume.
    """
    digest = hashlib.sha1(f"{lat:.6f},{lon:.6f}".encode()).hexdigest()
    return digest[:12]


class SampleSite(BaseModel):
    """One coordinate observed across many years — the unit of the v3 dataset.

    The predecessor, `SamplePoint`, carried exactly one year, and the whole 10 445
    point sample had 10 445 distinct coordinates with no year appearing twice. That
    layout cannot answer "how has this site behaved in previous years", which is the
    question the dataset now exists for.

    `crop_by_year` is filled from INVEKOS per year rather than assumed constant: a
    site drawn as maize in its reference year carries winter wheat in the year before
    and something else the year after, and that rotation is content, not noise —
    `build_feature_frame` turns it into a crop covariate that changes with the series.

    `reference_year` and `reference_group` record *why* this site was drawn, so a
    stratified sample stays auditable after the rotation has been filled in.
    """

    site_id: str
    lat: float
    lon: float
    stratum: str

    reference_year: int
    reference_group: str | None = None

    #: Year -> SNAR code, from INVEKOS. A year absent from the map is a year the point
    #: carried no declared parcel; it is left out rather than guessed.
    crop_by_year: dict[int, str] = Field(default_factory=dict)
    crop_names: dict[int, str] = Field(default_factory=dict)

    area_ha: float | None = None
    distance_to_edge_m: float | None = None
    parcel_id: str | None = None

    nuts3: str | None = None
    nuts3_name: str | None = None
    nuts2: str | None = None
    bundesland: str | None = None

    @property
    def years(self) -> list[int]:
        """The years this site actually carries a declared crop, oldest first."""
        return sorted(self.crop_by_year)


class ParcelSampler:
    """Random field points from INVEKOS, stratified by region, crop and year."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        seed: int = 42,
        min_area_ha: float = 3.0,
        min_edge_m: float = 30.0,
        bbox_deg: float = 0.03,
        page_size: int = 50,
        exclude: Sequence[tuple[float, float]] = (),
    ) -> None:
        self.settings = settings or default_settings
        # Seeded by default: the draw is then reproducible, and — because every
        # INVEKOS request is cached under its bbox — a re-run costs no requests.
        self.rng = random.Random(seed)
        self.min_area_ha = min_area_ha
        self.min_edge_m = min_edge_m
        self.bbox_deg = bbox_deg
        # Half a page is plenty to draw from and downloads in a fraction of the
        # time: the response is polygon geometry, so its size is the page size.
        self.page_size = page_size
        self.queries = 0

        self.invekos = InvekosSource(self.settings)
        self.nuts = NutsSource(self.settings)
        self._pools: dict[tuple[str, int], dict[str, list[tuple[CropParcel, BaseGeometry]]]] = {}
        self._exhausted: set[tuple[str, int]] = set()
        # (lat, lon) of sites already taken — by earlier datasets, and by this
        # sampler's own draws. A parcel that holds one is that site's field in this
        # year, so drawing it would observe one field twice under two site ids.
        self._taken_lat: list[float] = [lat for lat, _ in exclude]
        self._taken_lon: list[float] = [lon for _, lon in exclude]

    def close(self) -> None:
        self.invekos.close()
        self.nuts.close()

    def __enter__(self) -> ParcelSampler:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def regions(self) -> list[NutsRegion]:
        return self.nuts.agricultural_regions()

    def draw(
        self,
        region: NutsRegion,
        year: int,
        group: str,
        *,
        stratum: str,
        max_queries: int = 12,
        snar_codes: Sequence[str] | None = None,
    ) -> SamplePoint | None:
        """One point of `group` in `region` in `year`, or None if the draw failed.

        Failing is a normal outcome — the crop may not be grown there — so the caller
        gets None and records a shortfall rather than an exception.

        `snar_codes` narrows the draw below the group: `winter_cereal` holds wheat,
        barley, rye and triticale together, and they do not senesce in the same week.
        A study of one Kulturart asks for its codes explicitly rather than accepting
        the group and hoping the mix is dominated by the crop it means.
        """
        wanted = frozenset(snar_codes) if snar_codes else None
        parcel = self._take_matching(region, year, group, wanted)
        queries = 0
        while parcel is None and queries < max_queries:
            queries += 1
            # A bbox that came back empty is the normal case in a region that is
            # mostly forest or rock, so it costs a query, not the draw. Only a
            # region we cannot place a point in at all ends the loop early.
            if not self._fill_pool(region, year):
                break
            parcel = self._take_matching(region, year, group, wanted)
        if parcel is None:
            return None

        record, geometry = parcel
        placed = self._place_point(geometry)
        if placed is None:
            return None
        lat, lon, edge_m = placed
        self._taken_lat.append(lat)
        self._taken_lon.append(lon)

        return SamplePoint(
            point_id=point_id(lat, lon, year),
            lat=round(lat, 6),
            lon=round(lon, 6),
            year=year,
            stratum=stratum,
            snar_code=record.snar_code,
            crop_name=record.crop_name,
            crop_group=group,
            area_ha=record.area_ha,
            organic=record.organic,
            distance_to_edge_m=round(edge_m, 1),
            parcel_id=record.parcel_id,
            nuts3=region.nuts3,
            nuts3_name=region.name,
            nuts2=region.nuts2,
            bundesland=region.bundesland,
        )

    # -- internals ---------------------------------------------------------------

    def _take_matching(
        self,
        region: NutsRegion,
        year: int,
        group: str,
        wanted: frozenset[str] | None,
    ) -> tuple[CropParcel, BaseGeometry] | None:
        """Pop parcels of `group` until one carries a wanted SNAR code.

        Non-matching parcels are discarded rather than put back: the pool is per
        group, and the only draws that will ever read this one are asking for the
        same codes, so a barley parcel kept for later is a barley parcel popped
        again on the next pass.
        """
        while True:
            parcel = self._take_from_pool(region, year, group)
            if parcel is None:
                return None
            if wanted is not None and parcel[0].snar_code not in wanted:
                continue
            if self._holds_taken_site(parcel[1]):
                continue
            return parcel

    def _holds_taken_site(self, geometry: BaseGeometry) -> bool:
        if not self._taken_lat:
            return False
        inside = shapely.contains_xy(
            geometry, np.asarray(self._taken_lon), np.asarray(self._taken_lat)
        )
        return bool(np.any(inside))

    def _take_from_pool(
        self, region: NutsRegion, year: int, group: str
    ) -> tuple[CropParcel, BaseGeometry] | None:
        pool = self._pools.get((region.nuts3, year), {}).get(group)
        if not pool:
            return None
        index = self.rng.randrange(len(pool))
        # Pop rather than sample: two points on the same parcel are near-duplicates,
        # and a dataset full of them overstates how much independent data we have.
        return pool.pop(index)

    def _fill_pool(self, region: NutsRegion, year: int) -> bool:
        """One INVEKOS request at a random spot in the region.

        Returns whether the region is still worth querying — not whether this
        particular request found something.
        """
        key = (region.nuts3, year)
        if key in self._exhausted:
            return False

        anchor = self._random_point_in(region.geometry)
        if anchor is None:
            self._exhausted.add(key)
            return False

        lat, lon = anchor
        half = self.bbox_deg / 2
        bbox = (lon - half, lat - half, lon + half, lat + half)
        started = time.monotonic()
        try:
            parcels = self.invekos.list_parcels(bbox, year, limit=self.page_size)
        except SourceError as exc:  # this draw's loss; a long sampling run goes on
            logger.warning("INVEKOS unavailable for %s %d: %s", region.nuts3, year, exc)
            self.queries += 1
            return True
        elapsed = time.monotonic() - started
        self.queries += 1
        if elapsed > 5.0:
            # Worth surfacing: the service is normally sub-second, and a run that
            # feels stuck is usually a handful of these rather than a hang.
            logger.warning("slow INVEKOS bbox %s %d: %.0fs", region.nuts3, year, elapsed)
        if not parcels:
            return True

        pool = self._pools.setdefault(key, defaultdict(list))
        kept = 0
        for record, geometry in parcels:
            # Every mapped group is pooled, including the multi-cut ones: which
            # groups end up in the dataset is decided by what the caller asks for,
            # not here. `MAIN_CROP_GROUPS` is the single-curve default;
            # `NON_SINGLE_CURVE_GROUPS` names the ones a growth-curve model must not
            # be fed without special handling.
            group = crop_group(record.snar_code)
            if group is None:
                continue
            if (record.area_ha or 0.0) < self.min_area_ha:
                continue
            pool[group].append((record, geometry))
            kept += 1
        logger.debug("%s %d: %d/%d parcels kept", region.nuts3, year, kept, len(parcels))
        return True

    def _random_point_in(
        self, geometry: BaseGeometry, attempts: int = 200
    ) -> tuple[float, float] | None:
        min_lon, min_lat, max_lon, max_lat = geometry.bounds
        for _ in range(attempts):
            lon = self.rng.uniform(min_lon, max_lon)
            lat = self.rng.uniform(min_lat, max_lat)
            if geometry.contains(Point(lon, lat)):
                return lat, lon
        return None

    def _place_point(
        self, geometry: BaseGeometry, attempts: int = 60
    ) -> tuple[float, float, float] | None:
        """A random interior point at least `min_edge_m` from the parcel boundary."""
        min_lon, min_lat, max_lon, max_lat = geometry.bounds
        for _ in range(attempts):
            lon = self.rng.uniform(min_lon, max_lon)
            lat = self.rng.uniform(min_lat, max_lat)
            point = Point(lon, lat)
            if not geometry.contains(point):
                continue
            edge_m = distance_to_boundary_m(geometry, point, lat)
            if edge_m is None or edge_m < self.min_edge_m:
                continue
            return lat, lon, edge_m
        return None


def draw_sample(
    sampler: ParcelSampler,
    *,
    years: list[int],
    groups: tuple[str, ...],
    per_group_year: int,
    stratum: str,
    regions: list[NutsRegion] | None = None,
    report: SamplingReport | None = None,
    snar_codes: Sequence[str] | None = None,
) -> tuple[list[SamplePoint], SamplingReport]:
    """`per_group_year` points for every (crop group, year), spread over regions.

    Regions are visited in a shuffled round robin, so the points of one crop in one
    year are spread over the country instead of piling up in whichever region the
    first request happened to succeed in.

    `snar_codes` restricts every draw to those Kulturarten inside their group — see
    `ParcelSampler.draw`. Expect the quota to fall short far more often with it than
    without: a region that grows winter cereals need not grow winter wheat.
    """
    report = report or SamplingReport()
    pool_regions = regions if regions is not None else sampler.regions
    points: list[SamplePoint] = []
    seen: set[tuple[str | None, int]] = set()

    for year in years:
        for group in groups:
            key = (stratum, group, str(year))
            report.requested[key] += per_group_year
            order = list(pool_regions)
            sampler.rng.shuffle(order)

            taken = 0
            started = time.monotonic()
            before = sampler.queries
            # Round robin over the regions until the quota is met, one point per
            # region per pass so the points spread over the country instead of
            # piling up in whichever region the first request happened to succeed
            # in. A pass that draws nothing at all means the crop's parcels in
            # every region are exhausted, which is the only reason to stop short —
            # a fixed pass count would cap the sample at points-per-pass x passes
            # regardless of how many points were asked for.
            attempt = 0
            while taken < per_group_year:
                attempt += 1
                drawn_this_pass = 0
                for region in order:
                    if taken >= per_group_year:
                        break
                    point = sampler.draw(
                        region, year, group, stratum=stratum, snar_codes=snar_codes
                    )
                    if point is None:
                        continue
                    # A refilled pool re-offers parcels the previous pass already
                    # used, so without this the quota would be met by drawing one
                    # parcel repeatedly — a shortfall silently filled with
                    # duplicates instead of reported. Keyed on the parcel and not
                    # on point_id, because _place_point randomises the interior
                    # point: the same field drawn twice yields two different ids.
                    if (point.parcel_id, point.year) in seen:
                        continue
                    seen.add((point.parcel_id, point.year))
                    points.append(point)
                    report.drawn[key] += 1
                    taken += 1
                    drawn_this_pass += 1
                if drawn_this_pass == 0:
                    logger.debug(
                        "pass %d drew nothing, stopping at %d/%d for %s",
                        attempt,
                        taken,
                        per_group_year,
                        key,
                    )
                    break

            logger.info(
                "%s %d: %d/%d points, %d requests, %.0fs",
                group,
                year,
                taken,
                per_group_year,
                sampler.queries - before,
                time.monotonic() - started,
            )

    return points, report


def draw_regional_sample(
    sampler: ParcelSampler,
    *,
    year: int,
    groups: tuple[str, ...],
    per_region: int,
    stratum: str,
    regions: list[NutsRegion] | None = None,
    report: SamplingReport | None = None,
) -> tuple[list[SamplePoint], SamplingReport]:
    """`per_region` points in every region — the shape a region comparison needs.

    Balanced per region rather than per crop: comparing how hard a drought hit
    Waldviertel versus Südburgenland requires the same number of points in each,
    and requires the crop mix within a region to be whatever that region grows.
    """
    report = report or SamplingReport()
    pool_regions = regions if regions is not None else sampler.regions
    points: list[SamplePoint] = []

    for region in pool_regions:
        key = (stratum, region.nuts3)
        report.requested[key] += per_region
        taken = 0
        started = time.monotonic()
        before = sampler.queries
        # Cycle the crop list so a region's sample mirrors what it grows: a group
        # that is absent simply never yields, and the others fill the quota.
        while taken < per_region:
            progressed = False
            for group in groups:
                if taken >= per_region:
                    break
                point = sampler.draw(region, year, group, stratum=stratum)
                if point is None:
                    continue
                points.append(point)
                report.drawn[key] += 1
                taken += 1
                progressed = True
            if not progressed:
                break

        logger.info(
            "%s %d: %d/%d points, %d requests, %.0fs",
            region.nuts3,
            year,
            taken,
            per_region,
            sampler.queries - before,
            time.monotonic() - started,
        )

    return points, report


def expand_to_sites(
    sampler: ParcelSampler,
    points: Sequence[SamplePoint],
    years: Sequence[int],
    progress_every: int | None = 25,
) -> list[SampleSite]:
    """Turn drawn point-years into sites carrying their full crop rotation.

    One INVEKOS lookup per site and year — the only way to know what actually grew,
    since a rotation cannot be inferred from the reference year. Costs
    `len(points) x len(years)` cached requests, which is the price of the history and
    is paid once: the responses are cached, so a re-draw with different quotas is free.

    Points that resolve to the same coordinate collapse into one site. That is the
    intended behaviour and not deduplication for its own sake — two draws of the same
    field in different years describe one site, and collecting it twice would fetch
    the same seven-year series twice.

    A year with no declared parcel is simply absent from `crop_by_year`. It is a real
    state (fallow, or land out of the subsidy system) and inventing a crop for it
    would put a phenology in the covariates that the satellite record will contradict.
    """
    by_coordinate: dict[tuple[float, float], SampleSite] = {}

    for index, point in enumerate(points):
        key = (round(point.lat, 6), round(point.lon, 6))
        site = by_coordinate.get(key)
        if site is None:
            site = SampleSite(
                site_id=site_id(point.lat, point.lon),
                lat=point.lat,
                lon=point.lon,
                stratum=point.stratum,
                reference_year=point.year,
                reference_group=point.crop_group,
                area_ha=point.area_ha,
                distance_to_edge_m=point.distance_to_edge_m,
                parcel_id=point.parcel_id,
                nuts3=point.nuts3,
                nuts3_name=point.nuts3_name,
                nuts2=point.nuts2,
                bundesland=point.bundesland,
            )
            by_coordinate[key] = site

        for year in years:
            if year in site.crop_by_year:
                continue
            query = PointQuery(
                lat=point.lat, lon=point.lon, start=date(year, 6, 1), end=date(year, 6, 2)
            )
            try:
                parcel = sampler.invekos.fetch_year(query, year)
            except Exception as exc:  # one unavailable year must not end the draw
                logger.warning("INVEKOS %s at %s,%s failed: %s", year, point.lat, point.lon, exc)
                continue
            if parcel is None or parcel.snar_code is None:
                continue
            site.crop_by_year[year] = parcel.snar_code
            if parcel.crop_name:
                site.crop_names[year] = parcel.crop_name

        if progress_every and (index + 1) % progress_every == 0:
            logger.info(
                "expanded %d/%d points into %d sites", index + 1, len(points), len(by_coordinate)
            )

    return list(by_coordinate.values())


__all__ = [
    "DROUGHT_CROP_GROUPS",
    "MAIN_CROP_GROUPS",
    "ParcelSampler",
    "SamplePoint",
    "SampleSite",
    "SamplingReport",
    "draw_regional_sample",
    "draw_sample",
    "expand_to_sites",
    "point_id",
    "site_id",
]
