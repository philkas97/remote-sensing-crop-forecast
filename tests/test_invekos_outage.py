"""An INVEKOS that cannot answer is not an INVEKOS with no parcel there.

A release that has not been published answers 404 (checked against the live service,
2026-12-28); anything else that fails is an outage.
"""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.pixels import season_parcels
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.crop import InvekosSource

BBOX = (16.70, 48.21, 16.701, 48.211)
EMPTY = {"type": "FeatureCollection", "features": []}

QUERY = PointQuery(lat=48.21, lon=16.70, start=date(2024, 6, 1), end=date(2024, 6, 2))


class _Down:
    """A source the collection does not need: it fails, which the bundle records."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise SourceError("not part of this test")

        return fail


def _invekos(offline_settings, answer) -> InvekosSource:
    """A source whose release `_2` and `_1` requests are answered by `answer(url)`."""
    client = httpx.Client(transport=httpx.MockTransport(lambda request: answer(str(request.url))))
    return InvekosSource(offline_settings, client=client)


@pytest.mark.parametrize("status", [503, 400])
def test_an_outage_is_raised_not_answered_with_no_parcels(offline_settings, status):
    source = _invekos(offline_settings, lambda url: httpx.Response(status))

    with pytest.raises(SourceError):
        source.list_parcels(BBOX, 2024)


def test_a_release_missing_and_the_other_down_is_an_outage(offline_settings):
    source = _invekos(offline_settings, lambda url: httpx.Response(404 if "2026_2" in url else 503))

    with pytest.raises(SourceError):
        source.list_parcels(BBOX, 2026)


def test_a_year_not_published_yet_has_no_parcels(offline_settings):
    source = _invekos(offline_settings, lambda url: httpx.Response(404))

    assert source.list_parcels(BBOX, 2027) == []


def test_one_release_that_answers_is_enough(offline_settings):
    source = _invekos(
        offline_settings,
        lambda url: httpx.Response(503) if "2024_2" in url else httpx.Response(200, json=EMPTY),
    )

    assert source.list_parcels(BBOX, 2024) == []


def test_a_season_not_published_yet_is_no_parcel_through_the_season_lookup(offline_settings):
    source = _invekos(offline_settings, lambda url: httpx.Response(404))

    assert season_parcels(source, 48.21, 16.70, (2027,)) == {2027: None}


@pytest.mark.parametrize("status", [503, 400])
def test_an_outage_is_raised_not_answered_with_no_crop(offline_settings, status):
    source = _invekos(offline_settings, lambda url: httpx.Response(status))

    with pytest.raises(SourceError):
        source.fetch_year(QUERY, 2024)


def test_a_year_not_published_yet_has_no_crop(offline_settings):
    source = _invekos(offline_settings, lambda url: httpx.Response(404))

    assert source.fetch_year(QUERY, 2027) is None


def test_a_bundle_without_rotation_because_of_an_outage_is_not_kept(offline_settings):
    up = False

    def answer(url: str) -> httpx.Response:
        return httpx.Response(200, json={"features": []}) if up else httpx.Response(503)

    collector = PointCollector(offline_settings)
    collector.invekos = _invekos(offline_settings, answer)
    for name in ("geosphere", "open_meteo"):
        setattr(collector, name, _Down())
    collector.soilgrids = collector.ebod = _Down()

    down = collector.collect_site(QUERY, {"invekos"})
    up = True
    again = collector.collect_site(QUERY, {"invekos"})

    assert "invekos" in down.errors
    assert "invekos" not in again.errors


def test_a_year_is_published_once_one_of_its_releases_is_offered(offline_settings):
    offered = {"collections": [{"id": "i009501:invekos_schlaege_2026_1_polygon"}]}
    source = _invekos(offline_settings, lambda url: httpx.Response(200, json=offered))

    assert (source.is_published(2026), source.is_published(2027)) == (True, False)
