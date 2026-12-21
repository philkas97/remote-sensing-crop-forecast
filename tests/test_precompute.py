"""The weekly precompute: field outlooks of known fields, written to a file the API serves.

Two seams. The precompute writes a stable, versioned file of field outlooks for a
configured list of fields; the forecast endpoint serves an outlook from that file
when it is fresh for the request and computes it live otherwise. The series here are
synthetic and the season model is the API tests' stub, so nothing touches the network.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import _no_tirex, _season_model_stub

from remote_sensing_crop_forecast.api import app as app_module
from remote_sensing_crop_forecast.api.app import create_app
from remote_sensing_crop_forecast.api.precomputed import (
    FORMAT_VERSION,
    KnownField,
    load_known_fields,
    outlook_from_dict,
    outlook_to_dict,
    read_outlooks,
    run_precompute,
)
from remote_sensing_crop_forecast.api.schemas import ForecastRequest
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.forecast.events import Event
from remote_sensing_crop_forecast.forecast.field_outlook import FieldOutlook
from remote_sensing_crop_forecast.sources.base import SourceError

NOW = datetime(2024, 5, 3, 4, 0, tzinfo=UTC)

#: A field mean as the explorer sends it: scene dates from 1 April, one cloudy.
DATES = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
VALUES = [2.0, 2.4, None, 3.1, 3.5, 3.9]

FIELD = KnownField(name="Marchfeld", parcel_id="AT-1", lat=48.2, lon=16.7, snar_code="138")


def _request_for(field: KnownField) -> ForecastRequest:
    """What the explorer would send for `field`: its field mean, to the season end."""
    return ForecastRequest(
        dates=DATES,
        values=VALUES,
        snar_code=field.snar_code,
        horizon=0,
        lat=field.lat,
        lon=field.lon,
        parcel_id=field.parcel_id,
    )


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """The API tests' wheat model, no TiRex-2, no site data, and a temp outlook file."""
    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    monkeypatch.setattr(app_module, "_site_bundle", _no_site)
    monkeypatch.setattr(settings, "outlook_file", tmp_path / "outlooks.json")
    return tmp_path / "outlooks.json"


def _no_site(lat, lon, first_year, last_year):
    raise ValueError("no site data in tests")


def test_the_precompute_writes_a_versioned_outlook_per_field(stubbed, monkeypatch):
    # The alert is off in v3; switched on, its fields are in the format.
    monkeypatch.setattr(settings, "departure_alert", True)
    entries = run_precompute([FIELD], stubbed, request_for=_request_for, now=NOW)

    raw = json.loads(stubbed.read_text())
    assert raw["format"] == "rscf-field-outlooks"
    assert raw["format_version"] == FORMAT_VERSION == 1
    assert raw["computed_at"] == "2024-05-03T04:00:00+00:00"
    (field,) = raw["fields"]
    assert field["parcel_id"] == "AT-1"
    assert field["snar_code"] == "138"
    outlook = field["outlook"]
    # Events, crop dates and the alert are in the format from the start, so filling
    # them (T4, T8, T9) changes no reader. Wheat gets its three crop dates (T8) and
    # an alert (T9).
    assert outlook["events"] == []
    assert [d["name"] for d in outlook["crop_dates"]] == ["peak", "maturity", "harvest"]
    assert set(outlook["alert"]) == {"active", "since", "below_edge"}
    assert outlook["productivity"] is None
    assert outlook["quantiles"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert len(outlook["fan"]) == 9
    assert len(outlook["fan"][0]) == len(outlook["dates"])
    assert outlook["dates"][-1] >= "2024-07-31"  # to the wheat season's end

    (read,) = read_outlooks(stubbed)
    (written,) = entries
    assert read.outlook.dates == written.outlook.dates
    assert read.outlook.as_of == written.outlook.as_of
    assert read.outlook.crop_dates == written.outlook.crop_dates
    assert read.outlook.alert == written.outlook.alert
    np.testing.assert_allclose(read.outlook.fan, written.outlook.fan, atol=1e-4)
    np.testing.assert_allclose(
        read.outlook.calendar_median, written.outlook.calendar_median, atol=1e-4
    )


def _post(request: ForecastRequest) -> dict:
    client = TestClient(create_app())
    response = client.post("/api/forecast", json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    return response.json()


def test_the_api_serves_a_fresh_precomputed_outlook(stubbed):
    live = _post(_request_for(FIELD))
    assert live["precomputed_at"] is None  # no file yet: computed live

    run_precompute([FIELD], stubbed, request_for=_request_for)
    served = _post(_request_for(FIELD))

    assert served["precomputed_at"] is not None
    assert "weekly precompute" in served["note"]
    # The same answer the live path gives, and the client's own context around it.
    for key in ("dates", "median", "lower", "upper", "calendar_median", "context", "model"):
        assert served[key] == live[key], key


def _newer_scene(request: ForecastRequest) -> ForecastRequest:
    return request.model_copy(
        update={
            "dates": [*request.dates, date(2024, 5, 1)],
            "values": [*request.values, 4.2],
        }
    )


def _one_cell(request: ForecastRequest) -> ForecastRequest:
    return request.model_copy(update={"values": [*request.values[:-1], 3.4]})


def _another_field(request: ForecastRequest) -> ForecastRequest:
    return request.model_copy(update={"lat": 48.25, "parcel_id": None})


def _explicit_horizon(request: ForecastRequest) -> ForecastRequest:
    return request.model_copy(update={"horizon": 6})


@pytest.mark.parametrize(
    "change",
    [_newer_scene, _one_cell, _another_field, _explicit_horizon],
    ids=["a newer scene", "one cell's series", "another field", "an explicit horizon"],
)
def test_a_request_the_precompute_did_not_answer_is_computed_live(stubbed, change):
    run_precompute([FIELD], stubbed, request_for=_request_for)
    assert _post(change(_request_for(FIELD)))["precomputed_at"] is None


def test_the_field_is_found_by_its_centre_without_a_parcel_id(stubbed):
    run_precompute([FIELD], stubbed, request_for=_request_for)
    request = _request_for(FIELD).model_copy(update={"parcel_id": None, "lat": 48.20004})
    assert _post(request)["precomputed_at"] is not None


def test_a_stale_precompute_is_not_served(stubbed):
    nine_days_ago = datetime.now(UTC) - timedelta(days=9)
    run_precompute([FIELD], stubbed, request_for=_request_for, now=nine_days_ago)
    assert _post(_request_for(FIELD))["precomputed_at"] is None


def test_outlooks_of_an_earlier_model_are_not_served(stubbed, monkeypatch):
    run_precompute([FIELD], stubbed, request_for=_request_for)

    def refitted():
        model = _season_model_stub()
        model.band_scales = {"winter_wheat": 1.2}
        return model

    monkeypatch.setattr(app_module, "_season_model", refitted)
    assert _post(_request_for(FIELD))["precomputed_at"] is None


def test_a_field_that_fails_is_left_out_and_the_rest_written(stubbed):
    def request_for(field: KnownField) -> ForecastRequest:
        if field.name == "broken":
            raise SourceError("INVEKOS down")
        return _request_for(field)

    broken = KnownField(name="broken", lat=47.0, lon=15.0, snar_code="138")
    entries = run_precompute([broken, FIELD], stubbed, request_for=request_for)

    assert [entry.name for entry in entries] == ["Marchfeld"]
    assert [entry.name for entry in read_outlooks(stubbed)] == ["Marchfeld"]


def test_the_known_fields_config_lists_coordinates_and_optional_crop(tmp_path):
    path = tmp_path / "fields.json"
    path.write_text(
        json.dumps(
            {
                "fields": [
                    {"name": "a", "lat": 48.2, "lon": 16.7, "snar_code": "138"},
                    {"lat": 47.1, "lon": 15.4, "parcel_id": "123"},
                ]
            }
        )
    )
    first, second = load_known_fields(path)
    assert (first.name, first.snar_code, first.parcel_id) == ("a", "138", None)
    assert (second.lat, second.lon, second.parcel_id, second.snar_code) == (
        47.1,
        15.4,
        "123",
        None,
    )


def test_the_shipped_known_fields_config_loads():
    fields = load_known_fields(settings.known_fields_file)
    assert fields, "the default list is empty"


def test_events_and_an_ended_forecast_survive_the_file():
    # After a harvest the outlook has no forecast left; its events say why.
    outlook = FieldOutlook(
        as_of=date(2024, 8, 28),
        crop="soybean",
        dates=(),
        fan=np.empty((9, 0)),
        calendar_median=np.empty(0),
        corrected=False,
        memory_seasons=0,
        events=(
            Event("unexplained_drop", date(2024, 7, 9), date(2024, 7, 14), "flag"),
            Event("harvest", date(2024, 8, 23), date(2024, 8, 28), "end"),
        ),
    )

    raw = json.loads(json.dumps(outlook_to_dict(outlook)))
    back = outlook_from_dict(raw)

    assert back.events == outlook.events
    assert [event["restarted"] for event in raw["events"]] == [False, False]
    assert back.dates == () and back.fan.shape == (9, 0)
