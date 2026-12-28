"""An INVEKOS that cannot answer is not an INVEKOS with no parcel there.

A release that has not been published answers 404 (checked against the live service,
2026-12-28); anything else that fails is an outage.
"""

from __future__ import annotations

import httpx
import pytest

from remote_sensing_crop_forecast.pixels import season_parcels
from remote_sensing_crop_forecast.sources.base import SourceError
from remote_sensing_crop_forecast.sources.crop import InvekosSource

BBOX = (16.70, 48.21, 16.701, 48.211)
EMPTY = {"type": "FeatureCollection", "features": []}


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
