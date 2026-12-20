"""Live smoke tests against the real services.

Marked `network` and excluded from the default run. Their job is to catch the
failure this project is most exposed to: a free public API changing its response
shape or disappearing. Each asserts on structure and plausible ranges, never on
exact values, so they stay green as the archives grow.

Run with: uv run pytest -m network
"""

from __future__ import annotations

from datetime import date

import pytest

from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sources import (
    EbodSource,
    GeoSphereSource,
    InvekosSource,
    NutsSource,
    OpenMeteoSource,
    Sentinel2Source,
    SoilGridsSource,
)

pytestmark = pytest.mark.network

MARCHFELD = {"lat": 48.217875, "lon": 16.705794}


@pytest.fixture
def query() -> PointQuery:
    return PointQuery(**MARCHFELD, start=date(2024, 6, 1), end=date(2024, 6, 20))


def test_geosphere_returns_a_daily_series(query):
    series = GeoSphereSource().fetch_daily(query)
    assert len(series.timestamps) == 20
    assert set(series.variables) >= {"TN", "TX", "RR"}
    june_maxima = [v for v in series.variables["TX"] if v is not None]
    assert all(0.0 < v < 45.0 for v in june_maxima), "implausible June temperatures"
    assert series.units["RR"] == "mm"


def test_geosphere_advertises_the_parameters_we_request(query):
    available = GeoSphereSource().available_parameters("spartacus-v3-1d-1km")
    assert {"TN", "TX", "TM", "RR", "SA"} <= set(available)


def test_geosphere_forecast_returns_an_arome_series(query):
    """AROME (nwp-v2): a rolling ~60h horizon, refreshed every 3h, not a historical
    archive — `query.start`/`query.end` are ignored (`with_dates=False`). See
    docs/research/data-sources.md #2.1 for the verified parameter list and horizon."""
    series = GeoSphereSource().fetch_forecast(query)
    assert 1 <= len(series.timestamps) <= 61
    assert set(series.variables) >= {"2t", "tp", "ssrd"}
    temperatures = [v for v in series.variables["2t"] if v is not None]
    assert temperatures, "no forecast temperature values"
    assert all(-40.0 < v < 45.0 for v in temperatures), "implausible forecast temperature"
    assert series.units["2t"] == "degC"
    assert (series.units["tp"], series.units["ssrd"]) == ("mm", "W m-2")


def test_open_meteo_returns_agronomic_variables(query):
    series = OpenMeteoSource().fetch_daily(query)
    assert len(series.timestamps) == 20
    assert "et0_fao_evapotranspiration" in series.variables
    assert "soil_moisture_0_to_7cm_mean" in series.variables


def test_soilgrids_returns_a_plausible_profile(query):
    profile = SoilGridsSource().fetch(query)
    assert profile.layers, "no soil layers returned"
    topsoil = profile.layers[0].properties
    assert 0.0 < topsoil["clay"] < 100.0
    # Marchfeld is a loess/chernozem region: fine-textured, so clay is not trace.
    assert topsoil["clay"] > 5.0
    fractions = topsoil["clay"] + topsoil["sand"] + topsoil["silt"]
    assert fractions == pytest.approx(100.0, abs=5.0), "texture fractions must sum to ~100%"


def test_ebod_returns_an_austrian_site_classification(query):
    profile = EbodSource().fetch(query)
    assert profile.source == "ebod"
    assert profile.site, "no eBOD attributes at a known arable point"
    if "ackerwert" in profile.site:
        assert 0 <= float(profile.site["ackerwert"]) <= 100


def test_invekos_returns_the_known_crop_rotation():
    """This point is under a verified maize / winter-wheat rotation."""
    query = PointQuery(**MARCHFELD, start=date(2019, 1, 1), end=date(2024, 12, 31))
    parcels = InvekosSource().fetch(query)
    assert len(parcels) == 6, "expected one parcel per year"
    codes = {p.snar_code for p in parcels}
    assert codes <= {"138", "173"}, f"unexpected crops in this rotation: {codes}"
    assert all(p.area_ha and p.area_ha > 0 for p in parcels)


def test_the_forecast_map_finds_the_parcel_of_every_season():
    """The forecast map's history: the parcel at the point per season, with geometry."""
    from shapely.geometry import Point, shape

    from remote_sensing_crop_forecast.pixels import season_parcels

    parcels = season_parcels(InvekosSource(), **MARCHFELD, years=(2023, 2024))
    point = Point(MARCHFELD["lon"], MARCHFELD["lat"])
    for year, parcel in parcels.items():
        assert parcel is not None, f"no parcel in {year}"
        assert parcel.snar_code in {"138", "173"}
        assert shape(parcel.geometry).covers(point)


def test_invekos_publishes_the_collections_we_depend_on():
    collections = InvekosSource().available_collections()
    assert "i009501:invekos_schlaege_2024_2_polygon" in collections
    assert "i009501:invekos_schlaege_2015_polygon" in collections


def test_invekos_returns_nothing_outside_agricultural_land():
    """A missing parcel is a normal answer, not an error — Vienna city centre."""
    query = PointQuery(lat=48.2082, lon=16.3738, start=date(2024, 1, 1), end=date(2024, 12, 31))
    assert InvekosSource().fetch(query) == []


def test_invekos_bbox_listing_returns_parcels_with_geometry():
    """The sampling path: parcels in an area, not the crop at one point."""
    parcels = InvekosSource().list_parcels((16.60, 48.15, 16.70, 48.20), 2024)
    assert parcels, "expected parcels in the Marchfeld"
    # Verified service limit: the page size is capped at 100 whatever we ask for.
    assert len(parcels) <= 100
    record, geometry = parcels[0]
    assert record.snar_code and geometry.area > 0


def test_nuts_labels_a_marchfeld_point_as_lower_austria():
    source = NutsSource()
    label = source.label(**MARCHFELD)
    assert label is not None
    assert label.nuts2 == "AT12"
    assert label.bundesland == "Niederösterreich"
    assert len(source.regions) == 35, "Austria has 35 NUTS-3 regions"


def test_nuts_returns_nothing_outside_austria():
    assert NutsSource().label(lat=48.1372, lon=11.5756) is None  # Munich


def test_sentinel2_finds_scenes_and_reads_plausible_reflectance(query):
    observations = Sentinel2Source().fetch(query, bands=["B04", "B08"])
    assert observations, "no Sentinel-2 scenes found"
    assert observations == sorted(observations, key=lambda o: o.datetime)

    usable = [o for o in observations if o.is_usable]
    assert usable, "no cloud-free pixel in a 20-day June window"
    for observation in usable:
        for band, value in observation.reflectance.items():
            assert -0.1 < value < 1.2, f"{band} reflectance {value} is not physical"
        assert -1.0 <= observation.indices["ndvi"] <= 1.0


def test_sentinel2_pixel_decision_is_independent_of_tile_cloud_cover(query):
    """Regression guard for the project's central satellite pitfall: if usability were
    driven by `eo:cloud_cover`, cloudy tiles would lose their clear pixels."""
    observations = Sentinel2Source().fetch(query, bands=["B04", "B08"])
    cloudy_tiles_with_clear_pixels = [
        o for o in observations if o.is_usable and (o.scene_cloud_cover or 0) > 50
    ]
    assert cloudy_tiles_with_clear_pixels, (
        "expected at least one clear pixel under a >50% cloudy tile"
    )


def test_growth_series_end_to_end_shows_a_rising_june_canopy():
    """June is the steep growth phase for this point's crops, so NDVI must climb."""
    from remote_sensing_crop_forecast.collect import PointCollector, build_growth_series

    query = PointQuery(**MARCHFELD, start=date(2024, 5, 1), end=date(2024, 6, 30))
    with PointCollector() as collector:
        bundle = collector.collect(query, include_soil=False, bands=["B04", "B08"])

    series = build_growth_series(bundle, index="ndvi", freq="5D")
    assert not series.empty
    assert series["observed"].sum() >= 3
    first, last = series["ndvi"].iloc[0], series["ndvi"].iloc[-1]
    assert last > first, f"NDVI fell over May-June ({first:.2f} -> {last:.2f})"
