"""`POST /api/forecast-map`: a season forecast for every interior pixel of a field.

Tested through the HTTP API, with the boundaries stubbed as the other API tests stub
them: the 10 m grid read (`FieldExtractor.extract`), the INVEKOS parcels per season,
the site's weather and soil, the model and TiRex-2.

The fixture is a 60 m square winter-wheat field read at 10 m: its outer ring of cells
lies in the 10 m edge strip, the west half has held 20 % less canopy than the east
half every season. The stub deviation model forecasts -10 % for a pixel that has run
behind its field over the last month and +10 % for one that ran ahead, so the map's
pattern is known in advance.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from remote_sensing_crop_forecast.api import app as app_module
from remote_sensing_crop_forecast.api.app import create_app
from remote_sensing_crop_forecast.field import FieldGrid, GridCell
from remote_sensing_crop_forecast.pixels import SeasonParcel

#: 10 m at 48.2° N.
DLON = 0.0001344
DLAT = 0.00008998
LON0, LAT0 = 16.7, 48.2
SIZE = 6  # cells per side: 60 m

#: The outline reaches 3 m past the outer cells, so the rim's centres lie 8 m inside it
#: (edge strip) and the next ring's 18 m (interior), clear of the strip's boundary.
PAD_LON, PAD_LAT = 0.3 * DLON, 0.3 * DLAT
FIELD = {
    "type": "Polygon",
    "coordinates": [
        [
            [LON0 - PAD_LON, LAT0 - PAD_LAT],
            [LON0 + SIZE * DLON + PAD_LON, LAT0 - PAD_LAT],
            [LON0 + SIZE * DLON + PAD_LON, LAT0 + SIZE * DLAT + PAD_LAT],
            [LON0 - PAD_LON, LAT0 + SIZE * DLAT + PAD_LAT],
            [LON0 - PAD_LON, LAT0 - PAD_LAT],
        ]
    ],
}

FORECAST_DATE = "2025-05-15"


def _wheat_lai(day: date) -> float:
    """A winter-wheat-like curve: low over winter, peak in late May, gone by August."""
    doy = day.timetuple().tm_yday
    return 0.4 + 5.0 * max(0.0, float(np.sin(np.pi * (doy - 60) / 140))) * (60 < doy < 200)


def _rim(row: int, col: int) -> bool:
    return row in (0, SIZE - 1) or col in (0, SIZE - 1)


def _field_grid(start: date, end: date) -> FieldGrid:
    """What the extractor returns for FIELD: scenes every five days in [start, end]."""
    days = [start + timedelta(days=d) for d in range(0, (end - start).days + 1, 5)]
    max_lat = LAT0 + SIZE * DLAT
    cells = []
    for row in range(SIZE):
        for col in range(SIZE):
            factor = 0.8 if col < SIZE // 2 else 1.2
            cells.append(
                GridCell(
                    row=row,
                    col=col,
                    bounds=(
                        LON0 + col * DLON,
                        max_lat - (row + 1) * DLAT,
                        LON0 + (col + 1) * DLON,
                        max_lat - row * DLAT,
                    ),
                    coverage=1.0,
                    pixel_count=1,
                    # The extractor measures only inside the eroded field; the rim is
                    # filled from its neighbours and flagged.
                    extrapolated=_rim(row, col),
                    metrics={"lai": [round(_wheat_lai(d) * factor, 4) for d in days]},
                )
            )
    return FieldGrid(
        rows=SIZE,
        cols=SIZE,
        bounds=(LON0, LAT0, LON0 + SIZE * DLON, max_lat),
        dates=days,
        cells=cells,
        metrics=["lai"],
        scene_count=len(days),
        usable_scene_count=len(days),
        edge_buffer_m=10.0,
    )


def _wheat_model(with_deviation: bool = True) -> Any:
    from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
    from remote_sensing_crop_forecast.forecast.deviation import DEVIATION_FEATURES
    from remote_sensing_crop_forecast.forecast.deviation_model import DeviationModel
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

    curves = []
    for year in (2020, 2021, 2023):
        index = pd.date_range(f"{year - 1}-08-01", f"{year}-08-31", freq="5D")
        for level in (0.9, 1.0, 1.1):
            curves.append(pd.Series([_wheat_lai(d.date()) * level for d in index], index=index))
    profile = CropProfile(
        crop="winter_wheat",
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    deviation = None
    if with_deviation:
        # One split on the departure of the last 30 days: behind -> -10 %, ahead -> +10 %.
        tree = {
            "feature": np.array([DEVIATION_FEATURES.index("dev_recent"), 0, 0]),
            "threshold": np.array([0.0, 0.0, 0.0]),
            "missing_left": np.array([True, True, True]),
            "left": np.array([1, 0, 0]),
            "right": np.array([2, 0, 0]),
            "leaf": np.array([False, True, True]),
            "value": np.array([0.0, -0.1, 0.1]),
        }
        deviation = DeviationModel(TreeEnsemble(0.0, [tree], DEVIATION_FEATURES), 50)
    return CropSeasonModel({"winter_wheat": profile}, deviation=deviation)


def _no_tirex() -> Any:
    raise ImportError("tirex2")


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stub every boundary; returns the grid reads the endpoint asked for."""
    from remote_sensing_crop_forecast.models import CropParcel, PointBundle, PointQuery

    seen: list[dict[str, Any]] = []

    def extract(self: Any, geometry: dict[str, Any], start: date, end: date, **kwargs: Any):
        seen.append({"geometry": geometry, "start": start, "end": end, **kwargs})
        grid = _field_grid(start, end)
        searched = kwargs.get("search_progress")
        if searched is not None:
            years = end.year - start.year + 1
            for done in range(years + 1):
                searched(done, years)
        progress = kwargs.get("progress")
        if progress is not None:
            for done in range(1, grid.scene_count + 1):
                progress(done, grid.scene_count)
        return grid

    def season_parcels(lat: float, lon: float, years: tuple[int, ...]):
        return {
            year: SeasonParcel(year=year, snar_code="138", crop_name="WW", geometry=FIELD)
            for year in years
        }

    def site_bundle(lat: float, lon: float, first_year: int, last_year: int):
        query = PointQuery(lat=lat, lon=lon, start=f"{first_year}-01-01", end=f"{last_year}-12-31")
        return PointBundle(
            query=query,
            crops=[CropParcel(year=y, snar_code="138") for y in range(first_year, last_year + 1)],
        )

    monkeypatch.setattr(app_module.FieldExtractor, "extract", extract)
    monkeypatch.setattr(app_module, "_season_parcels", season_parcels)
    monkeypatch.setattr(app_module, "_site_bundle", site_bundle)
    monkeypatch.setattr(app_module, "_season_model", _wheat_model)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    return seen


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _events(response: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def _result(response: Any) -> dict[str, Any]:
    events = _events(response)
    assert events[-1]["event"] == "result", events[-1]
    result: dict[str, Any] = events[-1]
    return result


def test_every_interior_pixel_gets_a_forecast_and_the_weak_half_falls_behind(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    response = client.post(
        "/api/forecast-map",
        json={"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138"},
    )

    assert response.status_code == 200
    body = _result(response)
    assert body["crop_calendar"] == "winter_wheat"
    assert body["deviation_model"] == "trees"
    # The forecast runs from after the forecast date to the wheat season's end, 31 July.
    assert body["dates"][0] > FORECAST_DATE
    assert "2025-07-26" <= body["dates"][-1] <= "2025-07-31"
    n = len(body["dates"])
    assert len(body["field"]["median"]) == len(body["field"]["lower"]) == n
    for lower, median, upper in zip(
        body["field"]["lower"], body["field"]["median"], body["field"]["upper"], strict=True
    ):
        assert lower <= median <= upper

    pixels = {(p["row"], p["col"]): p for p in body["pixels"]}
    assert len(pixels) == SIZE * SIZE
    interior = [p for p in pixels.values() if p["interior"]]
    # Inside the 10 m edge strip of a 60 m square: the inner 4 x 4.
    assert len(interior) == 16 == body["n_interior"]
    for (row, col), pixel in pixels.items():
        if _rim(row, col):
            assert not pixel["interior"]
            assert pixel["deviation"] is None
        else:
            assert pixel["interior"]
            expected = -0.1 if col < SIZE // 2 else 0.1
            assert pixel["deviation"] == pytest.approx([expected] * n)


def test_without_a_deviation_model_the_zone_map_is_carried_forward(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every v2 model file: the map is then the farm's zone map of earlier seasons, and
    # says so. Every season the west half peaked at 0.8 of the east half's 1.2.
    monkeypatch.setattr(app_module, "_season_model", lambda: _wheat_model(with_deviation=False))
    body = _result(
        client.post(
            "/api/forecast-map",
            json={"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138"},
        )
    )

    assert body["deviation_model"] == "zone_map"
    assert "no deviation part" in body["note"]
    for pixel in body["pixels"]:
        if pixel["interior"]:
            expected = -0.2 if pixel["col"] < SIZE // 2 else 0.2
            assert pixel["standing"] == pytest.approx(expected, abs=1e-3)
            assert pixel["deviation"] == pytest.approx([expected] * len(body["dates"]), abs=1e-3)


def test_progress_streams_before_the_map(client: TestClient, reads: list[dict[str, Any]]) -> None:
    response = client.post(
        "/api/forecast-map",
        json={"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138"},
    )

    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = _events(response)
    assert [e["event"] for e in events[:-1]] == ["progress"] * (len(events) - 1)
    stages = [e["stage"] for e in events[:-1]]
    assert (
        stages.index("parcels")
        < stages.index("search")
        < stages.index("read")
        < stages.index("forecast")
    )
    searches = [e for e in events if e.get("stage") == "search"]
    assert searches[0]["done"] == 0 < searches[-1]["done"] == searches[-1]["total"]
    last_read = [e for e in events if e.get("stage") == "read"][-1]
    assert last_read["done"] == last_read["total"] > 0
    assert set(events[-1]["timings_s"]) >= {"parcels", "search", "read", "site", "forecast"}


def test_the_read_spans_every_pixel_season_and_stops_at_the_forecast_date(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    body = _result(
        client.post(
            "/api/forecast-map",
            json={"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138"},
        )
    )

    (read,) = reads
    assert read["start"] == date(2018, 8, 1)
    assert read["end"] == date(2025, 5, 15)
    assert read["cell_size_m"] == 10.0
    assert body["seasons_read"] == list(range(2019, 2026))


def test_a_season_over_on_the_forecast_date_ends_the_stream_with_a_reason(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    # Winter wheat of the 2024 season ends on 31 July 2024: nothing left to forecast.
    response = client.post(
        "/api/forecast-map",
        json={"geometry": FIELD, "forecast_date": "2024-07-31", "snar_code": "138"},
    )

    assert response.status_code == 200  # the stream had started
    last = _events(response)[-1]
    assert last["event"] == "error"
    assert last["status"] == 422
    assert "season ends on 31 July 2024" in last["detail"]


@pytest.mark.parametrize(
    ("payload", "status", "text"),
    [
        ({"forecast_date": "2099-05-15"}, 400, "future"),
        ({"forecast_date": "2018-05-15"}, 400, "start in 2019"),
        ({"snar_code": "999999"}, 422, "no crop calendar"),
        ({"geometry": {"type": "Polygon", "coordinates": "nonsense"}}, 400, "invalid geometry"),
        ({"geometry": {"type": "Point", "coordinates": [16.7, 48.2]}}, 400, "Polygon"),
    ],
)
def test_what_cannot_be_mapped_is_refused_before_anything_is_read(
    client: TestClient,
    reads: list[dict[str, Any]],
    payload: dict[str, Any],
    status: int,
    text: str,
) -> None:
    request = {"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138", **payload}
    response = client.post("/api/forecast-map", json=request)

    assert response.status_code == status
    assert text in response.json()["detail"]
    assert reads == []


def test_the_map_carries_the_crops_usual_peak_for_the_date_slider(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    # The fixture's wheat calendar peaks on day 130 (10 May 2025). The peak is the
    # calendar's, the frontend's default map date, not the field forecast's maximum.
    body = _result(
        client.post(
            "/api/forecast-map",
            json={"geometry": FIELD, "forecast_date": "2025-04-15", "snar_code": "138"},
        )
    )

    # Within the calendar's pooling of nearby days and 5-day scene steps.
    assert "2025-04-30" <= body["usual_peak"] <= "2025-05-20"
    assert len(body["calendar_median"]) == len(body["dates"])
    # The usual curve falls from the peak to the season end.
    assert body["calendar_median"][-1] < max(body["calendar_median"])
