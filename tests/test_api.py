"""HTTP API.

Endpoint behaviour and, above all, the guard rails: the API is what a browser talks
to, so its job is to reject nonsense clearly rather than pass it down to the library.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from remote_sensing_crop_forecast.api.app import create_app, forecast_per_bin
from remote_sensing_crop_forecast.api.schemas import MAX_HORIZON
from remote_sensing_crop_forecast.field import FieldGrid, GridCell
from remote_sensing_crop_forecast.models import WeatherSeries


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


SQUARE = {
    "type": "Polygon",
    "coordinates": [
        [[16.70, 48.21], [16.71, 48.21], [16.71, 48.22], [16.70, 48.22], [16.70, 48.21]]
    ],
}


def _grid() -> FieldGrid:
    from datetime import date

    return FieldGrid(
        rows=2,
        cols=1,
        bounds=(16.70, 48.21, 16.71, 48.22),
        dates=[date(2024, 6, 1), date(2024, 6, 6)],
        cells=[
            GridCell(
                row=0,
                col=0,
                bounds=(16.70, 48.215, 16.71, 48.22),
                coverage=1.0,
                pixel_count=9,
                polygon=[[[16.70, 48.215], [16.71, 48.215], [16.71, 48.22], [16.70, 48.215]]],
                metrics={"lai": [1.0, 3.0]},
            ),
            GridCell(
                row=1,
                col=0,
                bounds=(16.70, 48.21, 16.71, 48.215),
                coverage=0.8,
                pixel_count=7,
                polygon=[[[16.70, 48.21], [16.71, 48.21], [16.71, 48.215], [16.70, 48.21]]],
                metrics={"lai": [2.0, None]},
            ),
        ],
        metrics=["lai"],
        scene_count=5,
        usable_scene_count=2,
    )


# --- health ---------------------------------------------------------------------


def test_health_reports_the_collection_in_use(client: TestClient):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["collection"] == "sentinel-2-c1-l2a"
    assert isinstance(body["forecasting_available"], bool)


# --- parcels --------------------------------------------------------------------


def test_parcels_rejects_an_inverted_bbox(client: TestClient):
    response = client.get(
        "/api/parcels",
        params={"min_lon": 16.8, "min_lat": 48.3, "max_lon": 16.7, "max_lat": 48.2},
    )
    assert response.status_code == 400


def test_parcels_rejects_a_bbox_covering_the_country(client: TestClient):
    """A whole-country query would return hundreds of thousands of polygons and help
    nobody, so it is refused with an instruction rather than attempted."""
    response = client.get(
        "/api/parcels",
        params={"min_lon": 9.5, "min_lat": 46.4, "max_lon": 17.0, "max_lat": 49.0},
    )
    assert response.status_code == 400
    assert "zoom in" in response.json()["detail"].lower()


def test_parcels_rejects_coordinates_off_the_globe(client: TestClient):
    response = client.get(
        "/api/parcels",
        params={"min_lon": 999, "min_lat": 48.2, "max_lon": 16.7, "max_lat": 48.3},
    )
    assert response.status_code == 422


def test_parcels_rejects_a_year_before_invekos_existed(client: TestClient):
    response = client.get(
        "/api/parcels",
        params={
            "min_lon": 16.70,
            "min_lat": 48.21,
            "max_lon": 16.71,
            "max_lat": 48.22,
            "year": 1999,
        },
    )
    assert response.status_code == 422


# --- grid -----------------------------------------------------------------------


def test_grid_returns_cells_field_means_and_attributions(client: TestClient):
    with patch("remote_sensing_crop_forecast.api.app.FieldExtractor.extract", return_value=_grid()):
        body = client.post(
            "/api/grid",
            json={
                "geometry": SQUARE,
                "start": "2024-06-01",
                "end": "2024-06-10",
                "metrics": ["lai"],
            },
        ).json()

    assert len(body["cells"]) == 2
    assert body["dates"] == ["2024-06-01", "2024-06-06"]
    # Mean of 1.0 and 2.0, then 3.0 alone because the other cell was cloudy.
    assert body["field_mean"]["lai"] == [1.5, 3.0]
    assert any("Copernicus" in line for line in body["attributions"])


def test_grid_returns_the_clipped_polygon_for_the_map(client: TestClient):
    """The map draws this, not the bounding rectangle — an edge cell painted as a full
    rectangle colours the neighbouring field."""
    with patch("remote_sensing_crop_forecast.api.app.FieldExtractor.extract", return_value=_grid()):
        body = client.post(
            "/api/grid",
            json={"geometry": SQUARE, "start": "2024-06-01", "end": "2024-06-10"},
        ).json()
    assert all(len(cell["polygon"]) > 0 for cell in body["cells"])


def test_grid_rejects_a_reversed_date_range(client: TestClient):
    response = client.post(
        "/api/grid", json={"geometry": SQUARE, "start": "2024-08-01", "end": "2024-06-01"}
    )
    assert response.status_code == 400


def test_grid_rejects_a_range_longer_than_a_year(client: TestClient):
    response = client.post(
        "/api/grid", json={"geometry": SQUARE, "start": "2020-01-01", "end": "2024-01-01"}
    )
    assert response.status_code == 400


def test_grid_rejects_an_unknown_metric(client: TestClient):
    response = client.post(
        "/api/grid",
        json={
            "geometry": SQUARE,
            "start": "2024-06-01",
            "end": "2024-06-10",
            "metrics": ["chlorophyll"],
        },
    )
    assert response.status_code == 400
    assert "chlorophyll" in response.json()["detail"]


def test_grid_rejects_a_cell_finer_than_the_pixels(client: TestClient):
    """Below 10 m there is nothing to resolve — Sentinel-2's own resolution is the
    floor, and a finer grid would just interpolate the same pixel repeatedly."""
    response = client.post(
        "/api/grid",
        json={
            "geometry": SQUARE,
            "start": "2024-06-01",
            "end": "2024-06-10",
            "cell_size_m": 2,
        },
    )
    assert response.status_code == 422


def test_grid_refuses_a_cell_count_that_would_not_fit_in_a_response(client: TestClient):
    """A large field at a fine cell size, with the message naming a size that works."""
    huge = {
        "type": "Polygon",
        "coordinates": [
            [[16.70, 48.21], [16.80, 48.21], [16.80, 48.29], [16.70, 48.29], [16.70, 48.21]]
        ],
    }
    response = client.post(
        "/api/grid",
        json={"geometry": huge, "start": "2024-06-01", "end": "2024-06-10", "cell_size_m": 10},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "cell size" in detail.lower()
    assert "at least" in detail.lower(), "the error should say what size would work"


def test_grid_reports_the_cell_size_it_used(client: TestClient):
    with patch("remote_sensing_crop_forecast.api.app.FieldExtractor.extract", return_value=_grid()):
        body = client.post(
            "/api/grid",
            json={
                "geometry": SQUARE,
                "start": "2024-06-01",
                "end": "2024-06-10",
                "cell_size_m": 20,
            },
        ).json()
    assert body["cell_size_m"] == 20


def test_grid_turns_a_broken_geometry_into_a_clear_error(client: TestClient):
    response = client.post(
        "/api/grid",
        json={"geometry": {"type": "Nonsense"}, "start": "2024-06-01", "end": "2024-06-10"},
    )
    assert response.status_code == 400
    assert "geometry" in response.json()["detail"].lower()


# --- forecast -------------------------------------------------------------------


def test_forecast_rejects_mismatched_dates_and_values(client: TestClient):
    response = client.post(
        "/api/forecast", json={"dates": ["2024-06-01", "2024-06-06"], "values": [1.0]}
    )
    assert response.status_code == 400


def test_forecast_explains_why_a_sparse_series_cannot_be_forecast(client: TestClient):
    """An actionable message: the user can widen the range or pick a clearer period."""
    response = client.post(
        "/api/forecast",
        json={"dates": ["2024-06-01", "2024-06-06"], "values": [1.0, None]},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "at least 4" in detail
    assert "widen" in detail.lower()


def test_forecast_rejects_an_absurd_horizon(client: TestClient):
    response = client.post(
        "/api/forecast",
        json={"dates": ["2024-06-01"] * 6, "values": [1.0] * 6, "horizon": 500},
    )
    assert response.status_code == 422


@pytest.mark.network
def test_forecast_returns_a_calibrated_band(client: TestClient):
    """Runs the real model, so it is marked `network` — it loads weights."""
    dates = [f"2024-06-{day:02d}" for day in range(1, 26, 5)]
    values = [0.5, 1.2, 2.0, 2.9, 3.4]
    body = client.post(
        "/api/forecast", json={"dates": dates, "values": values, "horizon": 4}
    ).json()

    assert len(body["median"]) == 4
    assert len(body["dates"]) == 4
    for lower, median, upper in zip(body["lower"], body["median"], body["upper"], strict=True):
        assert lower <= median <= upper, "quantiles must be ordered"
    assert body["model"] == "tirex2"
    assert body["forecast_covariates"] == [], "no AROME coverage this far in the past"


@pytest.mark.network
def test_forecast_uses_real_arome_values_near_the_present(client: TestClient):
    """AROME only covers ~60h ahead, so this only lights up when the context ends near
    'now' — a backtest-style request over old dates (above) legitimately gets none."""
    from datetime import date, timedelta

    today = date.today()
    dates = [(today - timedelta(days=15 - 5 * i)).isoformat() for i in range(4)]
    body = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": [0.5, 1.2, 2.0, 2.9],
            "horizon": 3,
            "freq_days": 1,
            "lat": 48.217875,
            "lon": 16.705794,
            "use_weather": True,
        },
    ).json()

    assert body["forecast_covariates"], "expected real AROME values near the present"
    assert "forecast_t2m" in body["forecast_covariates"]


def _season_model_stub():
    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

    curves = []
    for year in (2020, 2021, 2023):
        index = pd.date_range(f"{year - 1}-10-01", f"{year}-08-31", freq="5D")
        doy = index.dayofyear.to_numpy(dtype=float)
        shape = np.clip(np.sin(np.pi * (doy - 60) / 140), 0, None) * ((doy > 60) & (doy < 200))
        for level in (4.0, 5.0, 6.0):
            curves.append(pd.Series(0.3 + level * shape, index=index))
    profile = CropProfile(
        crop="winter_wheat",
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    return CropSeasonModel({"winter_wheat": profile})


def _no_tirex():
    raise ImportError("tirex2")


def test_forecast_in_the_crop_calendar_works_without_tirex(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
    body = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": [2.0, 2.4, None, 3.1, 3.5, 3.9],
            "snar_code": "138",
            "horizon": 0,
        },
    ).json()

    assert body["model"] == "crop_calendar"
    assert body["crop_calendar"] == "winter_wheat"
    assert body["memory_seasons"] is None
    # horizon 0 = to the calendar's season end, 31 July
    assert body["dates"][-1] >= "2024-07-31"
    assert body["dates"][-2] < "2024-07-31"
    assert len(body["calendar_median"]) == len(body["median"])
    for lower, median, upper in zip(body["lower"], body["median"], body["upper"], strict=True):
        assert lower <= median <= upper
    assert "not installed" in body["note"]


def test_a_crop_without_a_calendar_takes_the_raw_path(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
    response = client.post(
        "/api/forecast",
        json={"dates": dates, "values": [1.0] * 6, "snar_code": "999999"},
    )
    # The raw path needs TiRex-2, which this test has taken away.
    assert response.status_code == 503


def _summer_only_stub():
    """A winter-wheat calendar with scenes from March to August only, so October and
    November are NaN — the off-season every shipped calendar has somewhere."""
    import numpy as np
    import pandas as pd

    from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
    from remote_sensing_crop_forecast.forecast.season_model import CropProfile, CropSeasonModel

    curves = []
    for year in (2020, 2021, 2023):
        index = pd.date_range(f"{year}-03-01", f"{year}-08-31", freq="5D")
        doy = index.dayofyear.to_numpy(dtype=float)
        shape = np.clip(np.sin(np.pi * (doy - 60) / 140), 0, None) * ((doy > 60) & (doy < 200))
        for level in (4.0, 5.0, 6.0):
            curves.append(pd.Series(0.3 + level * shape, index=index))
    profile = CropProfile(
        crop="winter_wheat",
        climatology=SeasonalClimatology.fit({"lai": curves}),
        timescale_days=20.0,
        fit_years=(2020, 2023),
        n_curves=9,
    )
    return CropSeasonModel({"winter_wheat": profile})


def _march_to_october():
    import pandas as pd

    dates = [d.date().isoformat() for d in pd.date_range("2024-03-01", "2024-10-28", freq="5D")]
    values = [round(0.5 + 0.02 * i, 3) for i in range(len(dates))]
    return dates, values


def test_a_finished_season_is_forecast_from_one_of_its_dates(client: TestClient, monkeypatch):
    # The web app's default range ends on 28 October, after every harvest. "To the end
    # of the season" then means: what the forecast said on 15 May, against what came.
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _summer_only_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates, values = _march_to_october()
    response = client.post(
        "/api/forecast",
        json={"dates": dates, "values": values, "snar_code": "138", "horizon": 0},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["hindcast_from"] == "2024-05-15"
    assert body["context_dates"][-1] <= "2024-05-15"
    assert body["dates"][0] > "2024-05-15"
    assert body["dates"][-1] >= "2024-07-31"
    assert "would have been made on 15 May 2024" in body["note"]


def test_an_off_season_forecast_never_sends_nan(client: TestClient, monkeypatch):
    # An explicit horizon into November, where the calendar has no value: before the
    # fix this was a NaN in the JSON and a 500. Now it is a 422 that says why — not a
    # hand-over to the raw path, whose note would claim the crop has no calendar.
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _summer_only_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates, values = _march_to_october()
    response = client.post(
        "/api/forecast",
        json={"dates": dates, "values": values, "snar_code": "138", "horizon": 6},
    )
    assert response.status_code == 422
    assert "outside the winter wheat season" in response.json()["detail"]


class _ZeroTirex:
    """Stands in for TiRex-2: forecasts zero everywhere, with the right shape."""

    def predict_batch(self, windows):
        import numpy as np

        return [np.zeros((1, 9, w.horizon)) for w in windows]


def test_a_model_without_a_correction_says_so(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _summer_only_stub)
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    dates = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
    body = client.post(
        "/api/forecast",
        json={"dates": dates, "values": [2.0, 2.4, None, 3.1, 3.5, 3.9], "snar_code": "138"},
    ).json()

    assert body["model"] == "crop_calendar"
    assert "no learned correction" in body["note"]


def test_the_correction_runs_and_reports_the_seasons_it_compared(client: TestClient, monkeypatch):
    import pandas as pd

    from remote_sensing_crop_forecast.api import app as app_module
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble

    def corrected():
        model = _season_model_stub()
        model.correction = TreeEnsemble(baseline=0.3, trees=[])
        return model

    monkeypatch.setattr(app_module, "_season_model", corrected)
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    dates = [d.date().isoformat() for d in pd.date_range("2022-10-01", "2024-04-26", freq="5D")]
    values = [2.0] * len(dates)
    request = {"dates": dates, "values": values, "snar_code": "138", "horizon": 6}

    plain = client.post("/api/forecast", json=request).json()
    with_history = client.post(
        "/api/forecast", json={**request, "crop_history": {"2023": "138", "2024": "138"}}
    ).json()

    assert plain["model"] == with_history["model"] == "crop_season"
    assert plain["memory_seasons"] == 0
    assert "No earlier season of this field" in plain["note"]
    assert with_history["memory_seasons"] == 1  # 2023; 2024 is the season forecast
    assert "1 earlier season" in with_history["note"]


def test_the_automatic_horizon_is_capped(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates = [f"2024-01-{day:02d}" for day in range(1, 30, 5)]
    body = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": [0.3] * 6,
            "snar_code": "138",
            "horizon": 0,
            "freq_days": 1,
        },
    ).json()
    assert len(body["dates"]) == MAX_HORIZON
    assert f"stops after {MAX_HORIZON} steps" in body["note"]


class TestForecastPerBin:
    """AROME `nwp-v2` hours onto the forecast grid: temperature averages, rain adds up.

    `tp` is the precipitation *of the last hour*, where `nwp-v1`'s `rr_acc` ran on from
    the reference time. Kept offline because the live AROME test above only asserts that
    covariates are *present*: it cannot tell a rainfall total from a misread one. The
    hours are from a live response for 47.0 N, 13.0 E (reference time 2026-12-20 00 UTC).
    """

    HOURS = (datetime(2026, 12, 20, 18, tzinfo=UTC), 8)
    TEMPERATURE = (-4.4, -4.3, -5.1, -5.8, -6.2, -6.1, -6.0, -6.1)
    RAIN = (0.453, 0.133, 0.117, 0.055, 0.016, 0.055, 0.008, 0.0)

    def _series(self, **variables: list[float | None]) -> WeatherSeries:
        first, n = self.HOURS
        return WeatherSeries(
            source="geosphere",
            resource="nwp-v2-1h-1km",
            timestamps=[first + timedelta(hours=h) for h in range(n)],
            variables=variables or {"2t": list(self.TEMPERATURE), "tp": list(self.RAIN)},
            units={},
        )

    def _rows(
        self, series: WeatherSeries, *days: int, step_days: int = 1
    ) -> dict[str, list[float]]:
        starts = [date(2026, 12, day) for day in days]
        return forecast_per_bin(series, starts, timedelta(days=step_days))

    def test_rain_is_the_sum_of_its_hours_and_temperature_their_mean(self):
        rows = self._rows(self._series(), 20, step_days=5)

        assert rows["forecast_rr_acc"] == pytest.approx([0.837])
        assert rows["forecast_t2m"] == pytest.approx([-5.5])

    def test_the_hour_ending_at_midnight_rained_on_the_day_before(self):
        rows = self._rows(self._series(), 20, 21)

        # 18 to 24 h stamps, the last one 00:00 on the 21st; then the one of 01:00.
        assert rows["forecast_rr_acc"] == pytest.approx([0.837, 0.0])
        # A temperature is of its own instant: 00:00 belongs to the 21st.
        assert rows["forecast_t2m"] == pytest.approx([-5.3166667, -6.05])

    def test_a_day_the_forecast_does_not_reach_is_nan_not_dry(self):
        rows = self._rows(self._series(), 19, 20, 25)

        assert [math.isnan(v) for v in rows["forecast_rr_acc"]] == [True, False, True]
        assert [math.isnan(v) for v in rows["forecast_t2m"]] == [True, False, True]

    def test_a_missing_hour_is_left_out(self):
        rows = self._rows(self._series(tp=[1.0, None, 2.0, 0, 0, 0, 0, 0]), 20)

        assert rows == {"forecast_rr_acc": [3.0]}


# -- the field's history and site, for the correction ------------------------------


def _stub_site(monkeypatch, app_module):
    """History at the field centre: one wheat season in 2023; rotation 2023-2024."""
    import pandas as pd

    from remote_sensing_crop_forecast.models import CropParcel, PointBundle, PointQuery

    calls = {"history": 0, "site": 0}

    def point_history(lat, lon, before_year, years, metric):
        calls["history"] += 1
        days = pd.date_range("2023-04-20", "2023-07-25", freq="10D")
        return [d.date() for d in days], [3.0] * len(days)

    def site_bundle(lat, lon, first_year, last_year):
        calls["site"] += 1
        query = PointQuery(lat=lat, lon=lon, start=f"{first_year}-01-01", end=f"{last_year}-12-31")
        return PointBundle(
            query=query,
            crops=[
                CropParcel(year=2023, snar_code="138"),
                CropParcel(year=2024, snar_code="138"),
            ],
        )

    monkeypatch.setattr(app_module, "_point_history", point_history)
    monkeypatch.setattr(app_module, "_site_bundle", site_bundle)
    return calls


def test_a_located_forecast_reaches_back_to_the_season_and_the_field_history(
    client: TestClient, monkeypatch
):
    from remote_sensing_crop_forecast.api import app as app_module
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble

    def corrected():
        model = _season_model_stub()
        model.correction = TreeEnsemble(baseline=0.0, trees=[])
        return model

    monkeypatch.setattr(app_module, "_season_model", corrected)
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    calls = _stub_site(monkeypatch, app_module)
    dates = [f"2024-04-{day:02d}" for day in range(1, 30, 5)]
    request = {
        "dates": dates,
        "values": [2.0, 2.4, None, 3.1, 3.5, 3.9],
        "snar_code": "138",
        "horizon": 6,
        "lat": 48.2,
        "lon": 16.7,
    }

    without = client.post("/api/forecast", json=request).json()
    with_history = client.post("/api/forecast", json={**request, "history_years": 2}).json()

    assert without["memory_seasons"] == 0  # rotation known, but no 2023 scenes
    assert with_history["memory_seasons"] == 1  # 2023 wheat against the wheat calendar
    assert "1 earlier season" in with_history["note"]
    # The response still describes the requested range only.
    assert with_history["context_dates"][0] >= "2024-04-01"
    assert with_history["dates"] == without["dates"]
    assert calls["history"] == 1 and calls["site"] == 2


def test_history_endpoint_reports_what_the_forecast_will_compare(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    _stub_site(monkeypatch, app_module)
    body = client.get(
        "/api/history",
        params={"lat": 48.2, "lon": 16.7, "start": "2024-03-01", "end": "2024-10-28"},
    ).json()

    assert body["dates"][0] == "2023-04-20"
    assert body["crops"] == {"2023": "138", "2024": "138"}
    assert body["seasons"] == 1
    assert "Contains modified Copernicus Sentinel data" in body["attributions"]


def test_interior_interpolation_leaves_the_edges_empty():
    import math

    from remote_sensing_crop_forecast.api.app import _interpolate_interior

    out = _interpolate_interior([None, 1.0, None, 3.0, None])
    assert math.isnan(out[0]) and math.isnan(out[-1])
    assert out[1:4] == [1.0, 2.0, 3.0]


def test_a_located_forecast_fetches_what_the_models_feature_groups_read(
    client: TestClient, monkeypatch
):
    from remote_sensing_crop_forecast.api import app as app_module
    from remote_sensing_crop_forecast.forecast import season_model
    from remote_sensing_crop_forecast.forecast.correction import SITE_COVARIATES, TreeEnsemble
    from remote_sensing_crop_forecast.forecast.phenology import TEMPERATURE_COLUMNS

    def with_phenology():
        model = _season_model_stub()
        model.correction = TreeEnsemble(baseline=0.0, trees=[], groups=("phenology",))
        return model

    seen = []
    predict = season_model.CropSeasonForecaster.predict

    def spy(self, window):
        seen.append(window.past_covariate_names)
        return predict(self, window)

    monkeypatch.setattr(season_model.CropSeasonForecaster, "predict", spy)
    monkeypatch.setattr(app_module, "_season_model", with_phenology)
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    _stub_site(monkeypatch, app_module)
    request = {
        "dates": [f"2024-04-{day:02d}" for day in range(1, 30, 5)],
        "values": [2.0, 2.4, None, 3.1, 3.5, 3.9],
        "snar_code": "138",
        "horizon": 6,
        "lat": 48.2,
        "lon": 16.7,
    }

    assert client.post("/api/forecast", json=request).status_code == 200
    assert seen[0][: len(SITE_COVARIATES)] == SITE_COVARIATES
    assert set(TEMPERATURE_COLUMNS) <= set(seen[0])


# -- nothing after the forecast date reaches the context ---------------------------


def _stub_wet_after(monkeypatch, app_module, as_of: date):
    """A site with no rain up to `as_of` and 100 mm on every day after it, and a spy on
    the windows the season forecaster is given."""
    import pandas as pd

    from remote_sensing_crop_forecast.forecast import season_model
    from remote_sensing_crop_forecast.models import PointBundle, PointQuery, WeatherSeries

    def site_bundle(lat, lon, first_year, last_year):
        days = pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="D")
        query = PointQuery(lat=lat, lon=lon, start=days[0].date(), end=days[-1].date())
        rain = [100.0 if day.date() > as_of else 0.0 for day in days]
        weather = WeatherSeries(
            source="geosphere",
            resource="spartacus-v2-1d-1km",
            timestamps=[day.to_pydatetime() for day in days],
            variables={"RR": rain, "TN": [5.0] * len(days), "TX": [15.0] * len(days)},
            units={},
        )
        return PointBundle(query=query, weather=[weather])

    windows = []
    predict = season_model.CropSeasonForecaster.predict

    def spy(self, window):
        windows.append(window)
        return predict(self, window)

    monkeypatch.setattr(app_module, "_site_bundle", site_bundle)
    monkeypatch.setattr(season_model.CropSeasonForecaster, "predict", spy)
    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    return windows


def _context_rain(window) -> float:
    import numpy as np

    return float(np.nansum(window.past_context[window.past_covariate_names.index("geosphere_RR")]))


def test_a_hindcast_reads_no_weather_from_after_its_date(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module

    # The 5-day step of 15 May runs from 15 to 19 May; the hindcast is as of the 15th.
    windows = _stub_wet_after(monkeypatch, app_module, date(2024, 5, 15))
    dates, values = _march_to_october()
    body = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": values,
            "snar_code": "138",
            "horizon": 0,
            "lat": 48.2,
            "lon": 16.7,
        },
    ).json()

    assert body["hindcast_from"] == "2024-05-15"
    assert windows and all(_context_rain(window) == 0 for window in windows)


def test_a_past_request_with_a_horizon_reads_no_weather_from_after_its_last_date(
    client: TestClient, monkeypatch
):
    from remote_sensing_crop_forecast.api import app as app_module

    # Steps start on 1, 6, ... April; the request ends on the 27th, inside the step of
    # the 26th.
    windows = _stub_wet_after(monkeypatch, app_module, date(2024, 4, 27))
    dates = ["2024-04-01", "2024-04-06", "2024-04-11", "2024-04-16", "2024-04-21", "2024-04-27"]
    response = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": [2.0, 2.4, 2.8, 3.1, 3.5, 3.9],
            "snar_code": "138",
            "horizon": 6,
            "lat": 48.2,
            "lon": 16.7,
        },
    )

    assert response.status_code == 200, response.text
    assert windows and all(_context_rain(window) == 0 for window in windows)


def test_the_raw_path_reads_no_weather_from_after_the_last_date(client: TestClient, monkeypatch):
    from remote_sensing_crop_forecast.api import app as app_module
    from remote_sensing_crop_forecast.models import WeatherSeries

    class _Wet:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def fetch_daily(self, query, parameters):
            days = [
                query.start + timedelta(days=i) for i in range((query.end - query.start).days + 1)
            ]
            rain = [100.0 if day > date(2024, 4, 27) else 0.0 for day in days]
            return WeatherSeries(
                source="geosphere",
                resource="spartacus-v2-1d-1km",
                timestamps=[datetime(d.year, d.month, d.day) for d in days],
                variables={"RR": rain},
                units={},
            )

    seen = []

    class _Spy(_ZeroTirex):
        def predict_batch(self, windows):
            seen.extend(windows)
            return super().predict_batch(windows)

    monkeypatch.setattr(app_module, "GeoSphereSource", _Wet)
    monkeypatch.setattr(app_module, "_tirex", _Spy)
    response = client.post(
        "/api/forecast",
        json={
            "dates": ["2024-04-01", "2024-04-11", "2024-04-21", "2024-04-27"],
            "values": [1.0, 1.1, 1.2, 1.3],
            "horizon": 6,
            "lat": 48.2,
            "lon": 16.7,
            "use_weather": True,
        },
    )

    assert response.status_code == 200, response.text
    assert float(seen[0].past_context.sum()) == 0


@pytest.mark.parametrize("horizon", [0, 6])
def test_a_just_sown_winter_crop_is_not_taken_for_harvested(
    client: TestClient, monkeypatch, horizon
):
    import pandas as pd

    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    dates = [d.date().isoformat() for d in pd.date_range("2024-10-01", "2024-11-20", freq="5D")]
    body = client.post(
        "/api/forecast",
        json={"dates": dates, "values": [0.3] * len(dates), "snar_code": "138", "horizon": horizon},
    ).json()

    assert body["hindcast_from"] is None
    assert "ended on" not in body["note"]
    if horizon == 0:
        assert body["dates"][-1] > "2025-07-01"  # to next summer, as far as the cap reaches


def test_a_located_just_sown_crop_with_history_is_not_taken_for_harvested(
    client: TestClient, monkeypatch
):
    import pandas as pd

    from remote_sensing_crop_forecast.api import app as app_module

    # The history and the season's start reach back past a harvest; the range asked
    # about does not.
    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    _stub_site(monkeypatch, app_module)
    dates = [d.date().isoformat() for d in pd.date_range("2024-10-11", "2024-11-20", freq="5D")]
    body = client.post(
        "/api/forecast",
        json={
            "dates": dates,
            "values": [0.3] * len(dates),
            "snar_code": "138",
            "horizon": 0,
            "lat": 48.2,
            "lon": 16.7,
            "history_years": 2,
        },
    ).json()

    assert body["hindcast_from"] is None
    assert body["dates"][-1] > "2025-07-01"


@pytest.mark.parametrize(
    ("age_days", "step_days", "used"),
    [(0, 5, True), (2, 5, True), (3, 5, False), (8, 5, False), (8, 30, False), (60, 30, False)],
)
def test_todays_weather_forecast_reaches_only_a_request_it_can_start(
    client: TestClient, monkeypatch, age_days, step_days, used
):
    # AROME is today's run and reaches about 60 hours. A request dated within that reach is
    # dated now; further back, the run is weather from after the request's date.
    from remote_sensing_crop_forecast.api import app as app_module
    from remote_sensing_crop_forecast.models import WeatherSeries
    from remote_sensing_crop_forecast.sources.base import SourceError

    class _Arome:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def fetch_daily(self, query, parameters):
            raise SourceError("no past weather in this test")

        def fetch_forecast(self, query, parameters):
            now = datetime.combine(date.today(), datetime.min.time())
            hours = [now + timedelta(hours=h) for h in range(1, 61)]
            return WeatherSeries(
                source="geosphere",
                resource="nwp-v2-1h-1km",
                timestamps=hours,
                variables={name: [1.0] * len(hours) for name in parameters},
                units={},
            )

    monkeypatch.setattr(app_module, "GeoSphereSource", _Arome)
    monkeypatch.setattr(app_module, "_tirex", _ZeroTirex)
    last = date.today() - timedelta(days=age_days)
    response = client.post(
        "/api/forecast",
        json={
            "dates": [(last - timedelta(days=step_days * i)).isoformat() for i in (3, 2, 1, 0)],
            "freq_days": step_days,
            "values": [1.0, 1.1, 1.2, 1.3],
            "horizon": 18,
            "lat": 48.2,
            "lon": 16.7,
            "use_weather": True,
        },
    )

    assert response.status_code == 200, response.text
    assert bool(response.json()["forecast_covariates"]) is used


@pytest.mark.parametrize("horizon", [0, 6])
def test_a_cloudy_date_before_the_harvest_does_not_make_an_autumn_series_end(
    client: TestClient, monkeypatch, horizon
):
    # The range opens before 31 July with a cloud; the first clear scene is in August.
    # Nothing in it is about the harvest before.
    import pandas as pd

    from remote_sensing_crop_forecast.api import app as app_module

    monkeypatch.setattr(app_module, "_season_model", _season_model_stub)
    monkeypatch.setattr(app_module, "_tirex", _no_tirex)
    clear = [d.date().isoformat() for d in pd.date_range("2024-08-09", "2024-11-17", freq="5D")]
    response = client.post(
        "/api/forecast",
        json={
            "dates": ["2024-07-20", *clear],
            "values": [None] + [0.3] * len(clear),
            "snar_code": "138",
            "horizon": horizon,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "season ended" not in body["note"] and "in this range ended" not in body["note"]
    if horizon == 0:
        assert body["dates"][-1] > "2025-07-01"  # to next summer
