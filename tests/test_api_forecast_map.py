"""`POST /api/forecast-map`: a season forecast for every interior pixel of a field.

Tested through the HTTP API, with the boundaries stubbed as the other API tests stub
them: the 10 m grid read (`FieldExtractor.extract`), the INVEKOS parcels per season,
the site's weather and soil, the model and TiRex-2.

The fixture is a 60 m square winter-wheat field read at 10 m: its outer ring of cells
lies in the 10 m edge strip, the west half has held 20 % less canopy than the east
half every season. Without TiRex-2 the season model is the wheat calendar anchored at
each pixel's own last reading, so the west half must come out below the east half.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
import uvicorn
from fastapi.testclient import TestClient

from remote_sensing_crop_forecast.api import app as app_module
from remote_sensing_crop_forecast.api.app import create_app
from remote_sensing_crop_forecast.field import FieldGrid, GridCell
from remote_sensing_crop_forecast.pixels import SeasonParcel
from remote_sensing_crop_forecast.sources.base import SourceError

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


def _hump(day: date, start: int, length: int) -> float:
    doy = day.timetuple().tm_yday
    return 0.4 + 5.0 * max(0.0, float(np.sin(np.pi * (doy - start) / length))) * (
        start < doy < start + length
    )


def _crop_model(crop: str, start: int, length: int) -> Any:
    """A model of one crop whose canopy stands from day `start` for `length` days."""
    from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

    curves = []
    for year in (2020, 2021, 2023):
        index = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="5D")
        for level in (0.9, 1.0, 1.1):
            values = [_hump(d.date(), start, length) * level for d in index]
            curves.append(pd.Series(values, index=index))
    profile = CropProfile(
        crop=crop,
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    return CropSeasonModel({crop: profile})


def _wheat_model(timescale_days: float = 20.0) -> Any:
    from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

    curves = []
    for year in (2020, 2021, 2023):
        index = pd.date_range(f"{year - 1}-08-01", f"{year}-08-31", freq="5D")
        for level in (0.9, 1.0, 1.1):
            curves.append(pd.Series([_wheat_lai(d.date()) * level for d in index], index=index))
    profile = CropProfile(
        crop="winter_wheat",
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=timescale_days,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    return CropSeasonModel({"winter_wheat": profile})


def _no_tirex() -> Any:
    raise ImportError("tirex2")


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch, offline_settings: Any) -> list[dict[str, Any]]:
    """Stub every boundary; returns the grid reads the endpoint asked for."""
    from remote_sensing_crop_forecast.cache import JsonCache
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
    monkeypatch.setattr(app_module, "_map_cache", lambda: JsonCache(offline_settings))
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


def _ask(client: TestClient, **change: Any) -> dict[str, Any]:
    payload = {"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138", **change}
    return _result(client.post("/api/forecast-map", json=payload))


def _part(columns: int) -> dict[str, Any]:
    """The western `columns` columns of FIELD, as a parcel of its own."""
    west, south = LON0 - PAD_LON, LAT0 - PAD_LAT
    east, north = LON0 + columns * DLON, LAT0 + SIZE * DLAT + PAD_LAT
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {"type": "Polygon", "coordinates": [ring]}


def test_every_interior_pixel_gets_its_own_fan_and_the_weak_half_falls_behind(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    body = _ask(client)

    assert body["crop_calendar"] == "winter_wheat"
    # The forecast runs from after the forecast date to the wheat season's end, 31 July.
    assert body["dates"][0] > FORECAST_DATE
    assert "2025-07-26" <= body["dates"][-1] <= "2025-07-31"
    n = len(body["dates"])
    assert len(body["pixels"]) == SIZE * SIZE
    # Inside the 10 m edge strip of a 60 m square: the inner 4 x 4.
    assert (body["n_interior"], body["n_forecast"], body["n_edge"]) == (16, 16, 20)
    fans = [body["field"], *(p["fan"] for p in body["pixels"] if p["interior"])]
    assert len(fans) == 17
    for fan in fans:
        assert len(fan["median"]) == n
        for low, mid, high in zip(fan["lower"], fan["median"], fan["upper"], strict=True):
            assert low <= mid <= high
    for pixel in body["pixels"]:
        if _rim(pixel["row"], pixel["col"]):
            assert not pixel["interior"]
            assert pixel["fan"] is None
        else:
            behind = pixel["fan"]["median"][0] < body["pixel_mean"][0]
            assert behind == (pixel["col"] < SIZE // 2)


def test_the_map_carries_the_mean_of_the_pixel_forecasts(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    body = _ask(client)

    medians = [p["fan"]["median"] for p in body["pixels"] if p["fan"] is not None]
    assert body["pixel_mean"] == pytest.approx(np.mean(medians, axis=0).tolist(), abs=1e-3)


def test_a_pixel_new_to_the_field_is_interior_without_a_forecast(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Until this season the parcel was the western four columns; its 10 m edge strip
    # left columns 1 and 2. Columns 3 and 4 have one spring of their own.
    def parcels(lat: float, lon: float, years: tuple[int, ...]) -> dict[int, SeasonParcel]:
        return {y: SeasonParcel(y, "138", "WW", _part(4) if y < 2025 else FIELD) for y in years}

    monkeypatch.setattr(app_module, "_season_parcels", parcels)
    body = _ask(client)

    inner = [p for p in body["pixels"] if p["interior"]]
    assert {p["col"] for p in inner if p["fan"] is None} == {3, 4}
    assert {p["col"] for p in inner if p["fan"] is not None} == {1, 2}
    assert (body["n_interior"], body["n_forecast"]) == (16, 8)
    assert "8 pixels have too little history" in body["note"]


def _same_map(one: dict[str, Any], other: dict[str, Any]) -> bool:
    ignored = ("cached", "timings_s")
    return {k: v for k, v in one.items() if k not in ignored} == {
        k: v for k, v in other.items() if k not in ignored
    }


def test_a_finished_map_is_kept_and_not_computed_again(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    first, second = _ask(client), _ask(client)

    assert len(reads) == 1
    assert (first["cached"], second["cached"]) == (False, True)
    assert _same_map(first, second)


def test_another_date_field_or_model_is_another_map(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _ask(client)
    assert not _ask(client, forecast_date="2025-05-10")["cached"]
    assert not _ask(client, geometry=_part(5))["cached"]
    monkeypatch.setattr(app_module, "_season_model", lambda: _wheat_model(timescale_days=60.0))
    refitted = _ask(client)

    assert not refitted["cached"]
    assert not _same_map(first, refitted)
    assert len(reads) == 4


@pytest.mark.parametrize("failure", ["site", "scene"])
def test_a_map_made_without_some_of_its_data_is_not_kept(
    client: TestClient,
    reads: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    # Kept, it would hide the data that a later request could read.
    if failure == "site":

        def no_site(*_: Any) -> Any:
            raise app_module.SourceError("GeoSphere is down")

        monkeypatch.setattr(app_module, "_site_bundle", no_site)
    else:
        whole = app_module.FieldExtractor.extract

        def with_a_lost_read(self: Any, *args: Any, **kwargs: Any) -> FieldGrid:
            grid = whole(self, *args, **kwargs)
            grid.lost_reads = 1
            return grid

        monkeypatch.setattr(app_module.FieldExtractor, "extract", with_a_lost_read)

    first, second = _ask(client), _ask(client)

    assert len(reads) == 2
    assert not first["cached"]
    assert not second["cached"]
    assert "could not be" in first["note"]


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
    assert set(events[-1]["timings_s"]) >= {
        "parcels",
        "search",
        "read",
        "site",
        "field_forecast",
        "pixel_forecasts",
    }
    forecasts = [e for e in events if e.get("stage") == "forecast"]
    assert forecasts[-1]["done"] == forecasts[-1]["total"] == 16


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
    assert "harvested around" in last["detail"]
    assert "July 2024" in last["detail"]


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


# -- which season a forecast date belongs to ---------------------------------------


@pytest.fixture
def summer_crop(monkeypatch: pytest.MonkeyPatch, reads: list[dict[str, Any]]) -> Any:
    """The same field in a summer crop: its curve, its model, its parcels."""

    def plant(code: str, key: str, start: int = 120, length: int = 170) -> None:
        monkeypatch.setitem(
            globals(), "_wheat_lai", lambda day: _hump(day, start=start, length=length)
        )
        monkeypatch.setattr(app_module, "_season_model", lambda: _crop_model(key, start, length))
        monkeypatch.setattr(
            app_module,
            "_season_parcels",
            lambda lat, lon, years: {y: SeasonParcel(y, code, None, FIELD) for y in years},
        )

    return plant


@pytest.mark.parametrize(
    ("code", "key", "end"),
    [
        ("173", "grain_maize", "2025-09-30"),
        ("308", "soybean", "2025-09-30"),
        ("651", "sugar_beet", "2025-10-15"),
        ("513", "potato", "2025-09-15"),
        ("717", "grassland_forage", "2025-09-30"),
    ],
)
def test_a_summer_crop_is_mapped_in_august_to_its_own_season_end(
    client: TestClient, summer_crop: Any, code: str, key: str, end: str
) -> None:
    summer_crop(code, key)
    for snar_code in (code, None):  # named by the client, or looked up in INVEKOS
        body = _ask(client, forecast_date="2025-08-14", snar_code=snar_code)
        assert (body["season"], body["crop_calendar"]) == (2025, key)
        assert body["dates"][0] > "2025-08-14"
        assert body["dates"][-1] <= end
        assert body["n_forecast"] == 16


def test_a_summer_crop_past_its_season_end_is_refused_in_that_season(
    client: TestClient, summer_crop: Any
) -> None:
    summer_crop("173", "grain_maize")
    payload = {"geometry": FIELD, "forecast_date": "2025-10-10", "snar_code": "173"}
    last = _events(client.post("/api/forecast-map", json=payload))[-1]
    assert (last["event"], last["status"]) == ("error", 422)
    assert "season ends on 30 September 2025" in last["detail"]


@pytest.mark.parametrize("snar_code", ["138", None])
def test_a_winter_crop_sown_in_autumn_belongs_to_the_next_season(
    client: TestClient, reads: list[dict[str, Any]], snar_code: str | None
) -> None:
    body = _ask(client, forecast_date="2024-11-10", snar_code=snar_code)
    assert body["season"] == 2025
    assert body["dates"][-1] <= "2025-07-31"


# -- the same scenes as the field forecast -----------------------------------------


def test_a_scene_on_the_forecast_date_is_used(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture's scenes fall every five days from 1 August 2018, 16 May 2025 included.
    day = date(2025, 5, 16)
    before = _ask(client, forecast_date=str(day - timedelta(days=1)))
    whole = app_module.FieldExtractor.extract

    def thinned(self: Any, *args: Any, **kwargs: Any) -> FieldGrid:
        grid = whole(self, *args, **kwargs)
        assert grid.dates[-1] == day
        for cell in grid.cells:
            cell.metrics["lai"][-1] -= 0.8  # no spike: the last scene has no successor
        return grid

    usual = _ask(client, forecast_date=str(day))
    monkeypatch.setattr(app_module, "_map_cache", lambda: _NoCache())
    monkeypatch.setattr(app_module.FieldExtractor, "extract", thinned)
    lower = _ask(client, forecast_date=str(day))

    assert before["dates"][0] == str(day)  # the step after the forecast date
    assert lower["dates"][0] == str(day + timedelta(days=1))
    assert lower["field"]["median"][0] < usual["field"]["median"][0] - 0.4
    assert lower["pixel_mean"][0] < usual["pixel_mean"][0] - 0.4


class _NoCache:
    def get_range(self, *args: Any) -> None:
        return None

    def set_range(self, *args: Any) -> None:
        return None


def test_the_map_and_the_field_forecast_start_from_the_same_scene(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    day = date(2025, 5, 16)
    body = _ask(client, forecast_date=str(day))
    # What the explorer sends: the season's scenes of the mean of the interior pixels.
    days = [date(2025, 3, 2) + timedelta(days=5 * i) for i in range(16)]
    assert days[-1] == day
    field = client.post(
        "/api/forecast",
        json={
            "dates": [str(d) for d in days],
            "values": [_wheat_lai(d) for d in days],
            "snar_code": "138",
            "horizon": 0,
        },
    ).json()
    last = _wheat_lai(day)
    for median, start in (
        (body["field"]["median"], body["dates"][0]),
        (field["median"], field["dates"][0]),
    ):
        # Anchored at the scene of 16 May: one to five days on, no further off than that.
        assert abs(median[0] - last) < 0.45, start


# -- after a cut or a harvest, and the sources -------------------------------------


def test_a_map_is_refused_after_a_harvest(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        globals(),
        "_wheat_lai",
        lambda day: 0.4 if date(2025, 7, 1) <= day else _hump(day, 60, 140),
    )
    payload = {"geometry": FIELD, "forecast_date": "2025-07-20", "snar_code": "138"}
    last = _events(client.post("/api/forecast-map", json=payload))[-1]
    assert (last["event"], last["status"]) == ("error", 422)
    assert "harvest" in last["detail"]
    assert "July 2025" in last["detail"]


def test_a_map_is_refused_after_a_cut(
    client: TestClient, summer_crop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    summer_crop("717", "grassland_forage", start=60, length=240)
    cut = date(2025, 6, 2)
    monkeypatch.setitem(
        globals(),
        "_wheat_lai",
        lambda day: 1.0 if cut <= day <= date(2025, 6, 20) else _hump(day, 60, 240),
    )
    payload = {"geometry": FIELD, "snar_code": "717"}
    before = _events(
        client.post("/api/forecast-map", json={**payload, "forecast_date": "2025-06-01"})
    )[-1]
    assert before["event"] == "result"
    last = _events(
        client.post("/api/forecast-map", json={**payload, "forecast_date": "2025-06-20"})
    )[-1]
    assert (last["event"], last["status"]) == ("error", 422)
    assert "cut" in last["detail"] and "June 2025" in last["detail"]
    assert "pixel" in last["detail"]


def test_the_map_names_every_source_the_correction_reads(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from remote_sensing_crop_forecast.models import PointBundle, PointQuery, SoilProfile
    from remote_sensing_crop_forecast.models import WeatherSeries as Weather

    def site_bundle(lat: float, lon: float, first_year: int, last_year: int) -> Any:
        query = PointQuery(lat=lat, lon=lon, start=f"{first_year}-01-01", end=f"{last_year}-12-31")
        return PointBundle(
            query=query,
            weather=[
                Weather(
                    source="geosphere",
                    resource="spartacus",
                    timestamps=[datetime(2025, 5, 1), datetime(2025, 5, 2)],
                    variables={"RR": [1.0, 2.0]},
                )
            ],
            soil=[SoilProfile(source="ebod", layers=[])],
        )

    monkeypatch.setattr(app_module, "_site_bundle", site_bundle)
    body = _ask(client)
    named = " | ".join(body["attributions"])
    assert "GeoSphere Austria" in named
    assert "BFW" in named and "CC BY 3.0" in named
    assert "Copernicus Sentinel" in named and "AMA" in named
    assert len(body["attributions"]) == len(set(body["attributions"]))


def test_a_map_made_before_the_first_scored_date_says_so(
    client: TestClient, reads: list[dict[str, Any]]
) -> None:
    early = _ask(client, forecast_date="2025-03-20")
    assert early["scored_from"] == "2025-04-15"
    assert "15 April 2025" in early["note"]
    assert _ask(client, forecast_date="2025-04-20")["scored_from"] is None


# -- a client that goes away -------------------------------------------------------


def test_the_work_stops_when_the_client_has_gone(
    reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over a real server and socket: a test client never hangs up mid-stream."""
    scenes_read: list[int] = []
    ended = threading.Event()

    def slow_extract(self: Any, *args: Any, progress: Any, **kwargs: Any) -> FieldGrid:
        try:
            for done in range(1, 401):  # 20 s
                time.sleep(0.05)
                scenes_read.append(done)
                progress(done, 400)
        finally:
            ended.set()
        raise AssertionError("read to the end")

    monkeypatch.setattr(app_module.FieldExtractor, "extract", slow_extract)
    server = uvicorn.Server(
        uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        payload = {"geometry": FIELD, "forecast_date": FORECAST_DATE, "snar_code": "138"}
        connection.request(
            "POST",
            "/api/forecast-map",
            body=json.dumps(payload),
            headers={"content-type": "application/json"},
        )
        response = connection.getresponse()
        while b'"read"' not in response.readline():
            pass
        response.close()
        connection.close()

        assert ended.wait(5), "still reading five seconds after the client hung up"
        assert len(scenes_read) < 100
    finally:
        server.should_exit = True
        thread.join(5)


def test_an_invekos_outage_at_the_following_season_is_reported_as_one(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A date after this year's wheat harvest, no crop named: the map asks INVEKOS what
    # is sown for the next season, and INVEKOS is down.
    this_year = app_module._season_parcels

    def parcels(lat: float, lon: float, years: tuple[int, ...]) -> Any:
        if years == (2025,):
            raise SourceError("503 from INVEKOS")
        return this_year(lat, lon, years)

    monkeypatch.setattr(app_module, "_season_parcels", parcels)
    response = client.post(
        "/api/forecast-map", json={"geometry": FIELD, "forecast_date": "2024-11-15"}
    )

    last = _events(response)[-1]
    assert last["event"] == "error"
    assert "503 from INVEKOS" in last["message" if "message" in last else "detail"]


# -- stubble before a winter crop's next season ------------------------------------

#: What a refusal for a harvested winter crop adds.
NOT_YET = "a new crop is not recognisable yet"


def _refusal(client: TestClient, day: str, snar_code: str | None = "138") -> str:
    payload = {"geometry": FIELD, "forecast_date": day, "snar_code": snar_code}
    last = _events(client.post("/api/forecast-map", json=payload))[-1]
    assert (last["event"], last.get("status")) == ("error", 422), last
    detail: str = last["detail"]
    return detail


@pytest.mark.parametrize("day", ["2024-08-10", "2024-09-30"])
@pytest.mark.parametrize("snar_code", ["138", None])
def test_stubble_stays_harvested_until_the_next_winter_season_begins(
    client: TestClient, reads: list[dict[str, Any]], day: str, snar_code: str | None
) -> None:
    detail = _refusal(client, day, snar_code)

    assert "the field was harvested around" in detail
    assert "July 2024" in detail
    assert NOT_YET in detail


@pytest.mark.parametrize("day", ["2024-10-01", "2024-10-04", "2024-11-20"])
@pytest.mark.parametrize("snar_code", ["138", None])
def test_from_october_the_map_is_of_the_next_winter_season(
    client: TestClient, reads: list[dict[str, Any]], day: str, snar_code: str | None
) -> None:
    body = _ask(client, forecast_date=day, snar_code=snar_code)

    assert body["season"] == 2025
    assert body["dates"][0] > day


def test_a_harvest_that_only_august_scenes_confirm_still_counts(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Cut on 30 July: the second bare scene that confirms it falls in August.
    monkeypatch.setitem(
        globals(),
        "_wheat_lai",
        lambda day: 0.4 if day >= date(2024, 7, 30) else max(_hump(day, 60, 140), 4.0),
    )

    assert "harvested around" in _refusal(client, "2024-08-10")


def test_without_a_harvest_in_the_curve_the_ended_season_counts(
    client: TestClient, reads: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing clear after mid-June (clouds): the curve never shows the harvest.
    monkeypatch.setitem(
        globals(),
        "_wheat_lai",
        lambda day: float("nan") if date(2024, 6, 15) <= day else _hump(day, 60, 140),
    )

    detail = _refusal(client, "2024-08-10")

    assert "no harvest shows in the curve" in detail
    assert "season ended on 31 July 2024" in detail
    assert NOT_YET in detail


@pytest.mark.parametrize("horizon", [0, 18])
@pytest.mark.parametrize(
    "day", ["2024-08-10", "2024-09-30", "2024-10-01", "2024-10-04", "2024-11-20"]
)
def test_the_field_forecast_and_the_map_agree_on_the_same_day(
    client: TestClient, reads: list[dict[str, Any]], day: str, horizon: int
) -> None:
    last = date.fromisoformat(day)
    # From October on a range starting after the harvest: one that reaches back to it
    # counts as the harvested season's (`crops.season_end`), and the web app then maps the
    # date that forecast is made from.
    steps = (last - date(2024, 8, 1)).days // 5 if day >= "2024-10-01" else 45
    days = [last - timedelta(days=5 * i) for i in range(steps, -1, -1)]
    field = client.post(
        "/api/forecast",
        json={
            "dates": [str(d) for d in days],
            "values": [_wheat_lai(d) for d in days],
            "snar_code": "138",
            "horizon": horizon,
        },
    ).json()
    payload = {"geometry": FIELD, "forecast_date": day, "snar_code": "138"}
    mapped = _events(client.post("/api/forecast-map", json=payload))[-1]["event"] == "result"

    # Over: harvested, or (to the season end, over a range that reaches back into the
    # season) forecast as of a date in it instead.
    over = field["season_ended"] is not None or field["hindcast_from"] is not None
    assert mapped == (not over) == (day >= "2024-10-01"), field["note"]
