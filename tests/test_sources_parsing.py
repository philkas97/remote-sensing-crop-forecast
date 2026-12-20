"""Response parsing, with real payload shapes captured from the live services.

These are the fixtures that matter most in this project: every source's job is to
turn one provider's idiosyncratic response into normalised domain types, and the
unit/scaling conversions inside them are the likeliest place for a silent bug.
"""

from __future__ import annotations

from datetime import date

import pytest

from remote_sensing_crop_forecast.models import PointQuery, SceneClass
from remote_sensing_crop_forecast.sources.crop import (
    CROP_GROUPS,
    InvekosSource,
    crop_group,
    has_single_growth_curve,
)
from remote_sensing_crop_forecast.sources.soil import SoilGridsSource
from remote_sensing_crop_forecast.sources.weather import (
    GeoSphereSource,
    OpenMeteoSource,
    growing_degree_days,
)

# --- GeoSphere ------------------------------------------------------------------
QUERY = PointQuery(lat=48.2, lon=16.6, start=date(2026, 12, 15), end=date(2026, 12, 20))

# Shape captured from spartacus-v3-1d-1km, including its float noise.
GEOSPHERE_PAYLOAD = {
    "timestamps": ["2024-05-01T00:00+00:00", "2024-05-02T00:00+00:00"],
    "features": [
        {
            "properties": {
                "parameters": {
                    "TN": {"unit": "degC", "data": [14.200000211596487, 14.9000002220273]},
                    "RR": {"unit": "kg m-2", "data": [0.0, 1.5000000223517418]},
                }
            }
        }
    ],
}


def test_geosphere_parses_timestamps_and_variables():
    series = GeoSphereSource._parse(GEOSPHERE_PAYLOAD, "spartacus-v3-1d-1km")
    assert series.source == "geosphere"
    assert len(series.timestamps) == 2
    assert series.variables["TN"] == [14.2, 14.9]


def test_geosphere_rounds_away_float_noise():
    """The API returns 14.200000211596487 for 14.2; unrounded values pollute every
    cached payload and every derived feature downstream."""
    series = GeoSphereSource._parse(GEOSPHERE_PAYLOAD, "r")
    assert series.variables["TN"][0] == 14.2


def test_geosphere_normalises_precipitation_unit_to_mm():
    """`kg m-2` and mm are numerically identical; carrying two spellings for one
    quantity is how unit bugs get introduced later."""
    series = GeoSphereSource._parse(GEOSPHERE_PAYLOAD, "r")
    assert series.units["RR"] == "mm"
    assert series.units["TN"] == "degC"


def test_geosphere_raises_when_no_feature_is_returned():
    from remote_sensing_crop_forecast.sources.base import SourceError

    with pytest.raises(SourceError):
        GeoSphereSource._parse({"timestamps": [], "features": []}, "r")


class _AnsweringGeoSphere(GeoSphereSource):
    """GeoSphere answering every request with one payload, and noting the requests."""

    def __init__(self, payload: dict[str, object]) -> None:
        super().__init__()
        self.payload = payload
        self.requests: list[tuple[str, dict[str, object]]] = []

    def get_json(self, url, params=None, *, cache_key=None):  # type: ignore[override]
        self.requests.append((url, dict(params or {})))
        return self.payload


def _forecast_payload(timestamps: list[str], **data: list[float]) -> dict[str, object]:
    units = {"2t": "degree Celsius", "tp": "kg m-2", "ssrd": "W m-2"}
    parameters = {k: {"name": k, "unit": units[k], "data": v} for k, v in data.items()}
    return {
        "reference_time": "2026-12-20T00:00+00:00",
        "timestamps": timestamps,
        "features": [{"properties": {"parameters": parameters}}],
    }


def test_geosphere_forecast_asks_nwp_v2_and_returns_its_hours():
    stamps = ["2026-12-20T06:00+00:00", "2026-12-20T07:00+00:00"]
    source = _AnsweringGeoSphere(_forecast_payload(stamps, **{"2t": [8.0, 8.1], "tp": [0.0, 0.2]}))

    series = source.fetch_forecast(QUERY)

    ((url, params),) = source.requests
    assert url.endswith("/timeseries/forecast/nwp-v2-1h-1km")
    assert params["parameters"] == "2t,tp,ssrd"
    assert series.variables == {"2t": [8.0, 8.1], "tp": [0.0, 0.2]}
    assert (series.units["2t"], series.units["tp"]) == ("degC", "mm")


def test_geosphere_forecast_without_a_single_hour_is_an_error_not_an_empty_series():
    """What `nwp-v1` has answered since GeoSphere stopped issuing it on 2026-11-04:
    HTTP 200 and no hours. Read as an empty series it went unnoticed for weeks."""
    from remote_sensing_crop_forecast.sources.base import SourceError

    source = _AnsweringGeoSphere(_forecast_payload([], **{"2t": [], "tp": [], "ssrd": []}))

    with pytest.raises(SourceError, match="no forecast hours"):
        source.fetch_forecast(QUERY)


# --- Open-Meteo -----------------------------------------------------------------
OPEN_METEO_PAYLOAD = {
    "daily": {
        "time": ["2024-05-01", "2024-05-02"],
        "temperature_2m_max": [22.1, 22.3],
        "precipitation_sum": [0.0, 1.5],
    },
    "daily_units": {"temperature_2m_max": "°C", "precipitation_sum": "mm"},
}


def test_open_meteo_parses_daily_block():
    series = OpenMeteoSource._parse(dict(OPEN_METEO_PAYLOAD), "archive", "daily")
    assert series.source == "open_meteo"
    assert series.variables["temperature_2m_max"] == [22.1, 22.3]
    assert len(series.timestamps) == 2


def test_open_meteo_normalises_degree_symbol_to_the_same_unit_as_geosphere():
    series = OpenMeteoSource._parse(dict(OPEN_METEO_PAYLOAD), "archive", "daily")
    assert series.units["temperature_2m_max"] == "degC"


def test_open_meteo_raises_on_missing_block():
    from remote_sensing_crop_forecast.sources.base import SourceError

    with pytest.raises(SourceError):
        OpenMeteoSource._parse({}, "archive", "daily")


# --- Growing degree days --------------------------------------------------------


def test_growing_degree_days_basic_case():
    # mean of (20, 10) = 15, minus base 5 => 10
    assert growing_degree_days([10.0], [20.0], base=5.0) == [10.0]


def test_growing_degree_days_never_negative():
    assert growing_degree_days([-8.0], [-2.0], base=5.0) == [0.0]


def test_growing_degree_days_caps_high_temperatures():
    """Development does not keep accelerating above ~30 degC, so an uncapped tmax
    overstates accumulated heat in a heatwave."""
    uncapped = growing_degree_days([20.0], [40.0], base=5.0, cap=None)[0]
    capped = growing_degree_days([20.0], [40.0], base=5.0, cap=30.0)[0]
    assert capped < uncapped


def test_growing_degree_days_propagates_gaps():
    assert growing_degree_days([None, 10.0], [20.0, None]) == [None, None]


def test_growing_degree_days_treats_nan_as_a_gap():
    """A gap read out of a pandas column is NaN, not None.

    Without an explicit finite check NaN survives the arithmetic and is then swallowed
    by the final `max(0.0, ...)` — Python returns 0.0 there, because every comparison
    against NaN is False. A day with no measurement would silently become a day with
    no heat, which is the difference between "cold" and "unknown".
    """
    nan = float("nan")
    assert growing_degree_days([nan, 10.0, nan], [20.0, nan, nan]) == [None, None, None]


def test_growing_degree_days_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        growing_degree_days([1.0], [1.0, 2.0])


# --- SoilGrids ------------------------------------------------------------------
# Shape captured live: values are integers scaled by a per-property d_factor.
SOILGRIDS_PAYLOAD = {
    "properties": {
        "layers": [
            {
                "name": "clay",
                "unit_measure": {"d_factor": 10, "mapped_units": "g/kg", "target_units": "%"},
                "depths": [
                    {"range": {"top_depth": 0, "bottom_depth": 5}, "values": {"mean": 252}},
                    {"range": {"top_depth": 5, "bottom_depth": 15}, "values": {"mean": 255}},
                ],
            },
            {
                "name": "soc",
                "unit_measure": {"d_factor": 10, "mapped_units": "dg/kg", "target_units": "g/kg"},
                "depths": [{"range": {"top_depth": 0, "bottom_depth": 5}, "values": {"mean": 231}}],
            },
            {
                "name": "nitrogen",
                "unit_measure": {"d_factor": 100, "mapped_units": "cg/kg", "target_units": "g/kg"},
                "depths": [{"range": {"top_depth": 0, "bottom_depth": 5}, "values": {"mean": 195}}],
            },
        ]
    }
}


def test_soilgrids_applies_the_per_property_scaling_factor():
    """The single most important conversion in this module: clay 252 with d_factor 10
    is 25.2 %, and nitrogen 195 with d_factor 100 is 1.95 g/kg. Dividing everything
    by a hardcoded 10 would silently inflate nitrogen tenfold."""
    profile = SoilGridsSource._parse(SOILGRIDS_PAYLOAD)
    topsoil = profile.layers[0]
    assert topsoil.properties["clay"] == pytest.approx(25.2)
    assert topsoil.properties["soc"] == pytest.approx(23.1)
    assert topsoil.properties["nitrogen"] == pytest.approx(1.95)


def test_soilgrids_layers_are_depth_ordered():
    profile = SoilGridsSource._parse(SOILGRIDS_PAYLOAD)
    depths = [(layer.top_cm, layer.bottom_cm) for layer in profile.layers]
    assert depths == sorted(depths)


def test_soilgrids_records_target_units():
    profile = SoilGridsSource._parse(SOILGRIDS_PAYLOAD)
    assert profile.units["clay"] == "%"
    assert profile.units["nitrogen"] == "g/kg"


def test_soilgrids_derives_depth_weighted_topsoil_values():
    """0-5 cm and 5-15 cm must be weighted 5:10, not averaged evenly."""
    profile = SoilGridsSource._parse(SOILGRIDS_PAYLOAD)
    expected = (25.2 * 5 + 25.5 * 10) / 15
    assert profile.site["clay_0_30cm"] == pytest.approx(expected, abs=1e-3)


def test_soilgrids_skips_missing_means():
    payload = {
        "properties": {
            "layers": [
                {
                    "name": "clay",
                    "unit_measure": {"d_factor": 10},
                    "depths": [
                        {"range": {"top_depth": 0, "bottom_depth": 5}, "values": {}},
                    ],
                }
            ]
        }
    }
    profile = SoilGridsSource._parse(payload)
    assert profile.layers == []


def test_soilgrids_raises_on_unexpected_shape():
    from remote_sensing_crop_forecast.sources.base import SourceError

    with pytest.raises(SourceError):
        SoilGridsSource._parse({"properties": {}})


def test_available_water_capacity_is_derived_in_mm():
    payload = {
        "properties": {
            "layers": [
                {
                    "name": name,
                    "unit_measure": {"d_factor": 10, "target_units": "vol%"},
                    "depths": [
                        {"range": {"top_depth": 0, "bottom_depth": 30}, "values": {"mean": value}}
                    ],
                }
                # field capacity 38 vol%, wilting point 18 vol% => 20 % of 300 mm = 60 mm
                for name, value in (("wv0033", 380), ("wv1500", 180))
            ]
        }
    }
    profile = SoilGridsSource._parse(payload)
    assert profile.site["awc_0_30cm_mm"] == pytest.approx(60.0)


# --- INVEKOS --------------------------------------------------------------------
# Attribute shape captured live from invekos_schlaege_2025_2_polygon.
INVEKOS_FEATURE = {
    "properties": {
        "fs_kennung": 115529469.0,
        "snar_bezeichnung": "WINTERWEICHWEIZEN",
        "snar_code": "138",
        "sl_flaeche_brutto_ha": 9.87725438,
        "kz_bio_oepul_jn": "N",
        "geo_id": 114097382,
    }
}


def test_invekos_maps_attributes_to_domain_fields():
    parcel = InvekosSource._to_parcel(INVEKOS_FEATURE, 2025, "2025_2", 42.0)
    assert parcel.year == 2025
    assert parcel.version == "2"
    assert parcel.snar_code == "138"
    assert parcel.crop_name == "WINTERWEICHWEIZEN"
    assert parcel.area_ha == pytest.approx(9.87725438)
    assert parcel.distance_to_edge_m == 42.0


def test_invekos_renders_float_ids_as_integers():
    """Ids arrive as floats (115529469.0) though they are integers; string ids with a
    trailing '.0' would not join against anything."""
    parcel = InvekosSource._to_parcel(INVEKOS_FEATURE, 2025, "2025_2", None)
    assert parcel.field_block_id == "115529469"
    assert parcel.parcel_id == "114097382"


@pytest.mark.parametrize(
    ("flag", "expected"), [("J", True), ("N", False), ("j", True), (None, None)]
)
def test_invekos_interprets_the_organic_flag(flag, expected):
    feature = {"properties": {**INVEKOS_FEATURE["properties"], "kz_bio_oepul_jn": flag}}
    assert InvekosSource._to_parcel(feature, 2025, "2025_1", None).organic is expected


def test_invekos_collection_keys_prefer_the_corrected_winter_release():
    source = InvekosSource.__new__(InvekosSource)
    assert source.collection_keys(2025) == ["2025_2", "2025_1"]


def test_invekos_collection_keys_handle_pre_2022_single_releases():
    source = InvekosSource.__new__(InvekosSource)
    assert source.collection_keys(2019) == ["2019"]


# --- Crop grouping --------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "group"),
    [
        ("105", "maize"),
        ("173", "maize"),
        ("138", "winter_cereal"),
        ("111", "spring_cereal"),
        ("651", "root_crop"),
        ("301", "oilseed"),
        ("717", "grassland"),
        ("901", "permanent_crop"),
        ("359", "landscape_element"),
    ],
)
def test_crop_group_maps_verified_codes(code, group):
    assert crop_group(code) == group


def test_crop_group_returns_none_for_unmapped_and_missing_codes():
    """The mapping is deliberately incomplete — AMA publishes hundreds of codes — so
    callers must handle None rather than assume coverage."""
    assert crop_group("99999") is None
    assert crop_group(None) is None


def test_crop_group_codes_are_unique_across_groups():
    all_codes = [code for codes in CROP_GROUPS.values() for code in codes]
    assert len(all_codes) == len(set(all_codes))


@pytest.mark.parametrize(
    ("code", "single"),
    [
        ("105", True),  # maize: one green-up per season
        ("138", True),  # winter wheat
        ("634", False),  # Kleegras: multiple cuts a year
        ("717", False),  # multi-use meadow
        ("901", False),  # vineyard: canopy carries over
        ("360", False),  # hedge: not a crop
        ("99999", False),  # unknown: refuse rather than guess
    ],
)
def test_single_growth_curve_filter(code, single):
    assert has_single_growth_curve(code) is single


# --- SCL usability regression ---------------------------------------------------


def test_scl_value_four_is_vegetation():
    """Guards the numeric mapping: an off-by-one here silently discards every clear
    vegetated pixel, which is exactly the data this project exists to collect."""
    assert SceneClass(4) is SceneClass.VEGETATION
    assert SceneClass(4).is_usable
    assert SceneClass(9) is SceneClass.CLOUD_HIGH_PROB
    assert not SceneClass(9).is_usable
