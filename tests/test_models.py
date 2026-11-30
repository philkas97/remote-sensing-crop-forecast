"""Domain type behaviour."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from remote_sensing_crop_forecast.models import (
    CropParcel,
    Observation,
    PointBundle,
    PointQuery,
    SceneClass,
    SoilProfile,
)


def test_point_query_rejects_reversed_date_range():
    with pytest.raises(ValidationError):
        PointQuery(lat=48.2, lon=16.7, start=date(2024, 6, 1), end=date(2024, 5, 1))


def test_point_query_accepts_single_day_range():
    query = PointQuery(lat=48.2, lon=16.7, start=date(2024, 6, 1), end=date(2024, 6, 1))
    assert query.start == query.end


def test_in_austria_detects_swapped_coordinates():
    """The most common caller mistake. Swapping Marchfeld's coordinates lands in Somalia."""
    correct = PointQuery(lat=48.2, lon=16.7, start=date(2024, 1, 1), end=date(2024, 1, 2))
    swapped = PointQuery(lat=16.7, lon=48.2, start=date(2024, 1, 1), end=date(2024, 1, 2))
    assert correct.in_austria
    assert not swapped.in_austria


def test_bbox_brackets_the_point():
    query = PointQuery(lat=48.2, lon=16.7, start=date(2024, 1, 1), end=date(2024, 1, 2))
    min_lon, min_lat, max_lon, max_lat = query.bbox(buffer_deg=0.001)
    assert min_lon < query.lon < max_lon
    assert min_lat < query.lat < max_lat


@pytest.mark.parametrize(
    ("scene_class", "usable"),
    [
        (SceneClass.VEGETATION, True),
        (SceneClass.NOT_VEGETATED, True),
        (SceneClass.WATER, True),
        (SceneClass.UNCLASSIFIED, True),
        (SceneClass.CLOUD_HIGH_PROB, False),
        (SceneClass.CLOUD_MEDIUM_PROB, False),
        (SceneClass.THIN_CIRRUS, False),
        (SceneClass.CLOUD_SHADOW, False),
        (SceneClass.CAST_SHADOW, False),
        (SceneClass.SNOW, False),
        (SceneClass.NO_DATA, False),
        (SceneClass.SATURATED, False),
    ],
)
def test_scene_class_usability(scene_class: SceneClass, usable: bool):
    assert scene_class.is_usable is usable


def _observation(scene_class: SceneClass | None, cloud: float | None = None) -> Observation:
    return Observation(
        datetime=datetime(2024, 6, 15, 9, 57),
        collection="sentinel-2-c1-l2a",
        item_id="test",
        reflectance={"B04": 0.03, "B08": 0.38},
        scene_class=scene_class,
        scene_cloud_cover=cloud,
    )


def test_usability_ignores_tile_cloud_cover():
    """Tile-level cloud says nothing about our pixel; SCL decides.

    A pixel under a 95%-cloudy tile can be perfectly clear, and a pixel under a
    5%-cloudy tile can sit right under the one cloud.
    """
    clear_pixel_cloudy_tile = _observation(SceneClass.VEGETATION, cloud=95.0)
    cloudy_pixel_clear_tile = _observation(SceneClass.CLOUD_HIGH_PROB, cloud=5.0)
    assert clear_pixel_cloudy_tile.is_usable
    assert not cloudy_pixel_clear_tile.is_usable


def test_observation_without_scl_is_not_usable():
    """No SCL means we cannot prove the pixel is clear, so we must not assume it."""
    assert not _observation(None).is_usable


def test_bundle_usable_observations_filters_by_pixel():
    bundle = PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=date(2024, 1, 1), end=date(2024, 12, 31)),
        observations=[
            _observation(SceneClass.VEGETATION),
            _observation(SceneClass.CLOUD_HIGH_PROB),
            _observation(SceneClass.NOT_VEGETATED),
        ],
    )
    assert len(bundle.observations) == 3
    assert len(bundle.usable_observations) == 2


def test_attributions_reflect_the_sources_actually_present():
    query = PointQuery(lat=48.2, lon=16.7, start=date(2024, 1, 1), end=date(2024, 12, 31))

    empty = PointBundle(query=query)
    assert empty.attributions() == []

    with_crop = PointBundle(
        query=query,
        crops=[CropParcel(year=2024, snar_code="105", crop_name="KÖRNERMAIS")],
        soil=[SoilProfile(source="ebod", site={"ackerwert": 62.0})],
    )
    attributions = " ".join(with_crop.attributions())
    assert "Agrarmarkt Austria" in attributions
    assert "BFW" in attributions
    assert "Copernicus" not in attributions  # no observations in this bundle


def test_errors_are_data_not_exceptions():
    """A partial bundle beats a raised exception, so failures are recorded."""
    bundle = PointBundle(
        query=PointQuery(lat=48.2, lon=16.7, start=date(2024, 1, 1), end=date(2024, 1, 2)),
        errors={"soilgrids": "SourceError: 503"},
    )
    assert "soilgrids" in bundle.errors
