"""The forecast endpoint carries the field outlook: events, crop dates, the alert.

API contract tests (v3 practical, T12). A soybean field goes in as the explorer sends
it (scene dates and values, the SNAR code, "to the end of the season"), on the
soybean calendar of the field-outlook event tests, whose emergence and harvest
window are known by construction. Nothing touches the network.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient
from test_api import _ZeroTirex
from test_forecast_field_outlook_events import _field, _grid, _soy_model, _soy_shape

from remote_sensing_crop_forecast.api import app as app_module
from remote_sensing_crop_forecast.api.app import create_app
from remote_sensing_crop_forecast.api.precomputed import KnownField, run_precompute
from remote_sensing_crop_forecast.api.schemas import ForecastRequest
from remote_sensing_crop_forecast.config import Settings, settings

SOYBEAN = "308"


@pytest.fixture
def soybean(monkeypatch, tmp_path):
    """The soybean calendar, no TiRex-2, an outlook file that does not exist yet, and the
    departure alert switched on (v3 ships it off; these tests are of the alert itself)."""
    monkeypatch.setattr(app_module, "_season_model", _soy_model)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    monkeypatch.setattr(settings, "outlook_file", tmp_path / "outlooks.json")
    monkeypatch.setattr(settings, "departure_alert", True)
    return tmp_path / "outlooks.json"


def _no_tirex():
    raise ImportError("tirex2")


def _request(end: str, overrides: dict[str, float | None] | None = None) -> ForecastRequest:
    """The explorer's request for a soybean field from 1 March to `end`."""
    series = _field(_soy_shape, "2024-03-01", end, overrides)
    return ForecastRequest(
        dates=list(series.dates),
        values=list(series.values),
        snar_code=SOYBEAN,
        horizon=0,
        parcel_id="AT-308",
        lat=None,
        lon=None,
    )


def _post(request: ForecastRequest) -> dict:
    response = TestClient(create_app()).post("/api/forecast", json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    return response.json()


#: The shipped alert rule's test-season scores, `docs/research/v3-experiments.md`, T16
#: (the shipped fit): precision 0.172, recall 0.494, lead 81 days, 1.17 times as often right
#: as fields picked at random.
PRECISION, RECALL, LEAD_DAYS, LIFT = 0.172, 0.494, 81, 1.17


def test_a_usual_field_gets_its_crop_dates_an_inactive_alert_and_no_events(soybean):
    body = _post(_request("2024-07-09"))

    # The old fields are all still there.
    for key in ("dates", "median", "lower", "upper", "calendar_median", "note", "model"):
        assert body[key], key
    assert body["events"] == []
    assert body["season_ended"] is None
    names = [crop_date["name"] for crop_date in body["crop_dates"]]
    assert names == ["peak", "maturity", "harvest"]
    for crop_date in body["crop_dates"]:
        assert crop_date["earliest"] <= crop_date["expected"] <= crop_date["latest"]
    alert = body["alert"]
    assert alert["active"] is False
    assert alert["since"] is None and alert["below_edge"] is None
    # The alert's known precision travels with it, active or not.
    assert (alert["precision"], alert["recall"], alert["lead_days"], alert["lift"]) == (
        PRECISION,
        RECALL,
        LEAD_DAYS,
        LIFT,
    )
    assert "hint" in alert["note"]


def test_a_field_below_its_band_raises_the_alert_with_since_when(soybean):
    # The canopy stalls at LAI 2.5 from 4 July: three clear scenes below the 30 % edge.
    stall = {"2024-07-04": 2.6, "2024-07-09": 2.5, "2024-07-14": 2.5}
    alert = _post(_request("2024-07-14", stall))["alert"]

    assert alert["active"] is True
    assert alert["since"] == "2024-07-04"
    assert alert["below_edge"] > 0
    assert "4 July" in alert["note"]
    # It reads as a hint first, with what it is worth against chance (user, 2026-12-19).
    assert alert["note"].startswith("A hint, not a finding")
    assert "1.17 times" in alert["note"]


def test_a_field_just_under_the_edge_is_not_said_to_lie_nothing_below_it(soybean):
    stall = {"2024-07-04": 2.6, "2024-07-09": 2.5, "2024-07-14": 2.5}
    gap = _post(_request("2024-07-14", stall))["alert"]["below_edge"]

    stall["2024-07-14"] = round(2.5 + gap - 0.02, 3)
    alert = _post(_request("2024-07-14", stall))["alert"]

    assert alert["active"] is True
    assert 0 < alert["below_edge"] < 0.05
    assert "less than 0.1 LAI below its 30% edge" in alert["note"]


def test_after_a_harvest_the_api_says_the_season_has_ended(soybean):
    harvest = {"2024-08-23": 0.4, "2024-08-28": 0.4}
    body = _post(_request("2024-08-28", harvest))

    assert body["season_ended"] == "2024-08-23"
    assert body["events"] == [
        {
            "type": "harvest",
            "occurred": "2024-08-23",
            "detected": "2024-08-28",
            "reaction": "end",
        }
    ]
    assert body["dates"] == [] and body["median"] == []
    assert "harvest" in body["note"] and "season has ended" in body["note"]
    harvest_date = next(d for d in body["crop_dates"] if d["name"] == "harvest")
    assert harvest_date["expected"] == "2024-08-23"
    assert body["alert"]["active"] is False


def test_an_unexplained_drop_is_a_flag_and_the_forecast_runs_on(soybean):
    drop = {"2024-07-09": 1.8, "2024-07-14": 1.9, "2024-07-19": 2.0}
    body = _post(_request("2024-07-19", drop))

    (event,) = body["events"]
    assert (event["type"], event["reaction"]) == ("unexplained_drop", "flag")
    assert (event["occurred"], event["detected"]) == ("2024-07-09", "2024-07-14")
    assert body["season_ended"] is None
    assert body["dates"][-1] >= "2024-09-30"
    assert "unexplained drop" in body["note"]


def test_a_field_still_bare_in_summer_is_flagged_as_a_resowing(soybean):
    bare = {day.isoformat(): 0.3 for day in _grid("2024-03-01", "2024-07-19")}
    body = _post(_request("2024-07-19", bare))

    (event,) = body["events"]
    assert (event["type"], event["reaction"]) == ("resowing", "flag")
    assert body["season_ended"] is None and body["dates"]
    assert "re-sowing" in body["note"]


def test_a_crop_without_a_calendar_has_no_outlook_fields(soybean, monkeypatch):
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    request = _request("2024-07-09").model_copy(update={"snar_code": "999999", "horizon": 6})
    body = _post(request)

    assert body["model"] == "tirex2"
    assert body["events"] is None
    assert body["crop_dates"] is None
    assert body["alert"] is None
    assert body["season_ended"] is None


def test_the_precompute_serves_the_same_events_dates_and_alert(soybean):
    harvest = {"2024-08-23": 0.4, "2024-08-28": 0.4}
    request = _request("2024-08-28", harvest)
    live = _post(request)
    field = KnownField(name="soy", parcel_id="AT-308", lat=48.2, lon=16.7, snar_code=SOYBEAN)

    run_precompute([field], soybean, request_for=lambda _: request, now=datetime.now(UTC))
    served = _post(request)

    assert served["precomputed_at"] is not None
    for key in ("events", "crop_dates", "alert", "season_ended", "dates"):
        assert served[key] == live[key], key
    raw = json.loads(soybean.read_text())
    assert raw["format_version"] == 1
    assert [e["type"] for e in raw["fields"][0]["outlook"]["events"]] == ["harvest"]
    assert date.fromisoformat(raw["fields"][0]["outlook"]["as_of"]) == date(2024, 8, 28)


def test_a_haze_spike_in_the_running_season_is_struck_as_in_the_backtest(soybean):
    # 29 June reads 0.6 between scenes near 4: haze. The fit and the backtest strike it
    # once the scene after it has come (`quality.as_of`), so the app must too.
    with_spike = _post(_request("2024-07-09", {"2024-06-29": 0.6}))
    cloudy = _post(_request("2024-07-09", {"2024-06-29": None}))

    assert with_spike["context"] == cloudy["context"]
    assert with_spike["median"] == cloudy["median"]


def test_the_last_scene_is_never_called_haze(soybean):
    # The same dip as the latest scene has no successor to judge it by: it stays, and the
    # forecast is anchored at it.
    dipped = _post(_request("2024-07-09", {"2024-07-09": 0.6}))

    assert dipped["context"][-1] == 0.6
    assert dipped["baseline"][0] == 0.6


def test_before_the_first_scored_date_there_is_no_alert_and_the_response_says_why(soybean):
    # Soybean forecasts were scored from 1 June on.
    body = _post(_request("2024-05-10"))

    assert body["dates"] and body["alert"] is None
    assert body["scored_from"] == "2024-06-01"
    assert "scored from 1 June 2024 on" in body["note"]
    assert "no hint" in body["note"]
    assert _post(_request("2024-07-09"))["scored_from"] is None


def test_the_outlook_is_the_same_at_every_display_horizon(soybean):
    stall = {"2024-07-04": 2.6, "2024-07-09": 2.5, "2024-07-14": 2.5}
    request = _request("2024-07-14", stall)
    whole = _post(request)
    short = _post(request.model_copy(update={"horizon": 2}))

    assert len(short["dates"]) == 2 and short["median"] == whole["median"][:2]
    assert whole["alert"]["active"] is True
    assert short["alert"] == whole["alert"]
    assert short["crop_dates"] == whole["crop_dates"]


def test_the_precompute_keeps_the_first_scored_date(soybean):
    request = _request("2024-05-10")
    field = KnownField(name="soy", parcel_id="AT-308", lat=48.2, lon=16.7, snar_code=SOYBEAN)
    run_precompute([field], soybean, request_for=lambda _: request, now=datetime.now(UTC))
    served = _post(request)

    assert served["precomputed_at"] is not None
    assert served["scored_from"] == "2024-06-01" and served["alert"] is None


def test_the_departure_alert_is_off_unless_switched_on(monkeypatch):
    monkeypatch.delenv("RSCF_DEPARTURE_ALERT", raising=False)

    assert Settings(_env_file=None).departure_alert is False


def test_with_the_alert_off_a_field_below_its_band_gets_no_alert_and_no_word_of_one(
    soybean, monkeypatch
):
    stall = {"2024-07-04": 2.6, "2024-07-09": 2.5, "2024-07-14": 2.5}
    request = _request("2024-07-14", stall)
    assert _post(request)["alert"]["active"] is True
    monkeypatch.setattr(settings, "departure_alert", False)

    body = _post(request)

    assert body["alert"] is None
    assert body["crop_dates"]  # the rest of the outlook is served as before
    early = _post(_request("2024-05-10"))
    assert early["scored_from"] == "2024-06-01" and "no hint" not in early["note"]


def test_with_the_alert_off_a_precomputed_alert_is_not_served(soybean, monkeypatch):
    stall = {"2024-07-04": 2.6, "2024-07-09": 2.5, "2024-07-14": 2.5}
    request = _request("2024-07-14", stall)
    field = KnownField(name="soy", parcel_id="AT-308", lat=48.2, lon=16.7, snar_code=SOYBEAN)
    run_precompute([field], soybean, request_for=lambda _: request, now=datetime.now(UTC))
    monkeypatch.setattr(settings, "departure_alert", False)

    served = _post(request)

    assert served["precomputed_at"] is not None
    assert served["alert"] is None
