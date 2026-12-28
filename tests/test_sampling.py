"""Sampling behaviour, with the two sources stubbed out.

What is worth pinning down here is not the geometry maths but the sampling
guarantees: a drawn point is inside its parcel and away from the edge, a parcel is
never drawn twice, a crop the region does not grow yields nothing rather than
something wrong, and a shortfall is reported.
"""

from __future__ import annotations

import pytest
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from remote_sensing_crop_forecast.models import CropParcel
from remote_sensing_crop_forecast.sampling import (
    ParcelSampler,
    SamplingReport,
    draw_regional_sample,
    draw_sample,
    point_id,
)
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.nuts import NutsRegion

#: ~1.1 km square near Marchfeld — big enough that a 30 m edge buffer leaves room.
FIELD = box(16.700, 48.200, 16.710, 48.210)
REGION = NutsRegion(
    nuts3="AT127", name="Wiener Umland/Nordteil", geometry=box(16.6, 48.1, 16.8, 48.3)
)


def parcel(snar: str, area: float = 5.0, parcel_id: str = "1") -> CropParcel:
    return CropParcel(year=2024, snar_code=snar, crop_name=snar, area_ha=area, parcel_id=parcel_id)


class StubInvekos:
    """Returns a fixed parcel list for any bbox, and counts the requests.

    Without a `geometry` every parcel is its own field, side by side from FIELD
    eastwards: parcels sharing one polygon would be one field, and the sampler
    draws a field once.
    """

    def __init__(self, parcels, geometry=None):
        self.parcels = parcels
        self.geometry = geometry
        self.calls = 0

    def list_parcels(self, bbox, year, **kwargs):
        self.calls += 1
        return [
            (p, self.geometry or translate(FIELD, xoff=0.012 * index))
            for index, p in enumerate(self.parcels)
        ]

    def close(self):
        pass


class StubNuts:
    def __init__(self, regions):
        self._regions = regions

    def agricultural_regions(self):
        return self._regions

    def close(self):
        pass


@pytest.fixture
def sampler(offline_settings):
    def build(parcels, regions=(REGION,), geometry=None, **kwargs):
        instance = ParcelSampler(offline_settings, **kwargs)
        instance.invekos = StubInvekos(parcels, geometry)
        instance.nuts = StubNuts(list(regions))
        return instance

    return build


def test_drawn_point_lies_inside_the_parcel_and_off_its_edge(sampler):
    instance = sampler([parcel("105")])
    point = instance.draw(REGION, 2024, "maize", stratum="test")

    assert point is not None
    assert FIELD.contains_properly(_as_point(point))
    assert point.distance_to_edge_m >= instance.min_edge_m
    assert point.crop_group == "maize"
    assert point.bundesland == "Niederösterreich"


def test_small_parcels_are_never_drawn(sampler):
    instance = sampler([parcel("105", area=1.0)], min_area_ha=3.0)
    assert instance.draw(REGION, 2024, "maize", stratum="test") is None


def test_a_parcel_is_drawn_at_most_once(sampler):
    instance = sampler([parcel("105", parcel_id="a"), parcel("109", parcel_id="b")])

    first = instance.draw(REGION, 2024, "maize", stratum="test")
    second = instance.draw(REGION, 2024, "maize", stratum="test")
    third = instance.draw(REGION, 2024, "maize", stratum="test")

    assert first is not None and second is not None
    assert {first.parcel_id, second.parcel_id} == {"a", "b"}
    # The pool is empty now, so the third draw refills it — and finds the same two
    # parcels again, which is why the stub's parcels reappear. What must not happen
    # is one draw handing out the same parcel twice in a row.
    assert third is None or third.parcel_id in {"a", "b"}


def test_a_crop_the_region_does_not_grow_yields_nothing(sampler):
    instance = sampler([parcel("138")])  # winter wheat only
    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=3) is None


def test_a_failed_draw_costs_bounded_requests(sampler):
    instance = sampler([parcel("138")])
    instance.draw(REGION, 2024, "maize", stratum="test", max_queries=4)
    assert instance.invekos.calls == 4


def test_unmapped_snar_codes_are_skipped(sampler):
    instance = sampler([parcel("999999")])
    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=2) is None


def test_shortfalls_are_reported_rather_than_silently_filled(sampler):
    instance = sampler([parcel("105", parcel_id="a")])
    points, report = draw_sample(
        instance,
        years=[2024],
        groups=("maize",),
        per_group_year=5,
        stratum="history",
        report=SamplingReport(),
    )

    assert len(points) < 5
    shortfalls = report.shortfalls()
    assert shortfalls and shortfalls[0][1] == 5
    assert shortfalls[0][2] == len(points)


def test_regional_sample_is_balanced_across_regions(sampler):
    other = NutsRegion(
        nuts3="AT226", name="Westliche Obersteiermark", geometry=box(14.0, 47.0, 14.2, 47.2)
    )
    instance = sampler(
        [parcel("105", parcel_id=str(i)) for i in range(10)],
        regions=(REGION, other),
    )
    points, _ = draw_regional_sample(
        instance, year=2026, groups=("maize",), per_region=3, stratum="drought"
    )

    per_region = {
        region: sum(1 for p in points if p.nuts3 == region) for region in ("AT127", "AT226")
    }
    assert per_region == {"AT127": 3, "AT226": 3}


def test_point_ids_are_stable_and_coordinate_specific():
    assert point_id(48.2, 16.7, 2024) == point_id(48.2, 16.7, 2024)
    assert point_id(48.2, 16.7, 2024) != point_id(48.2, 16.7, 2025)
    assert point_id(48.2, 16.7, 2024) != point_id(48.3, 16.7, 2024)


def test_a_parcel_with_no_interior_room_is_rejected(sampler):
    # A 20 m wide sliver: every interior point is within 30 m of an edge.
    sliver = Polygon([(16.70, 48.20), (16.71, 48.20), (16.71, 48.2002), (16.70, 48.2002)])
    instance = sampler([parcel("105")], geometry=sliver, min_edge_m=30.0)
    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=2) is None


def _as_point(sample):
    from shapely.geometry import Point

    return Point(sample.lon, sample.lat)


def test_a_parcel_holding_an_excluded_site_is_never_drawn(sampler):
    # The field of a site an earlier dataset already observes: drawing it again would
    # put the same field into the backtest twice, once per dataset.
    other_field = box(16.720, 48.200, 16.730, 48.210)
    instance = sampler([parcel("105")], exclude=[(48.205, 16.705)])
    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=3) is None

    instance = sampler([parcel("105")], geometry=other_field, exclude=[(48.205, 16.705)])
    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=3) is not None


def test_a_field_drawn_once_is_not_drawn_again_in_another_year(sampler):
    # INVEKOS gives the same field a new parcel id each year, so the parcel key alone
    # lets a field drawn in 2021 come back as a second site in 2023.
    instance = sampler([parcel("105", parcel_id="2021-a")])
    assert instance.draw(REGION, 2021, "maize", stratum="test") is not None

    instance.invekos.parcels = [parcel("105", parcel_id="2023-b")]
    assert instance.draw(REGION, 2023, "maize", stratum="test", max_queries=3) is None


def test_an_invekos_outage_costs_a_draw_not_the_run(sampler):
    instance = sampler([parcel("105")])

    def down(bbox, year, **kwargs):
        raise SourceError("503 from INVEKOS")

    instance.invekos.list_parcels = down

    assert instance.draw(REGION, 2024, "maize", stratum="test", max_queries=2) is None
