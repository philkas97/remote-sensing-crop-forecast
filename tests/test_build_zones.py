"""`scripts/build_zones.py` under an INVEKOS outage: one site's loss, not the run's."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import box

from remote_sensing_crop_forecast.models import CropParcel
from remote_sensing_crop_forecast.sources.base import SourceError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_zones

DOWN, UP = 48.1, 48.2  # the latitudes of the two sites


class _Invekos:
    """Down around `DOWN`; after `calls_before_outage` answers, down everywhere."""

    calls_before_outage: int | None = None

    def __init__(self):
        self.calls = 0

    def list_parcels(self, bbox, year, **kwargs):
        self.calls += 1
        late = self.calls_before_outage is not None and self.calls > self.calls_before_outage
        if bbox[1] < DOWN + 0.05 or late:
            raise SourceError("503 from INVEKOS")
        return [(CropParcel(year=year, snar_code="138"), box(*bbox))]


DATES = [date(2023, 4, 1) + timedelta(weeks=week) for week in range(16)]


class _Extractor:
    def extract(self, geometry, start, end, *, cell_size_m, metrics):
        lai = {"lai": [4.0] * len(DATES)}
        cell = SimpleNamespace(
            row=0, col=0, coverage=1.0, extrapolated=False, polygon=None, metrics=lai
        )
        return SimpleNamespace(
            cells=[cell],
            dates=DATES,
            rows=1,
            cols=1,
            bounds=(16.0, 48.0, 16.001, 48.001),
            edge_buffer_m=10.0,
            scene_count=len(DATES),
            usable_scene_count=len(DATES),
        )


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(build_zones, "InvekosSource", _Invekos)
    monkeypatch.setattr(build_zones, "FieldExtractor", _Extractor)
    sites = tmp_path / "sites.jsonl"
    records = [
        {
            "site_id": name,
            "lat": lat,
            "lon": 16.0,
            "stratum": "wheat",
            "reference_year": 2024,
            "reference_group": "winter_cereal",
            "bundesland": "Wien",
            "area_ha": 10.0,
            "crop_by_year": {"2024": "138"},
        }
        for name, lat in (("down", DOWN), ("up", UP))
    ]
    sites.write_text("".join(json.dumps(record) + "\n" for record in records))
    return argparse.Namespace(
        out_dir=str(tmp_path),
        sites=str(sites),
        snar_codes=["138"],
        min_area=1.0,
        limit=10,
        screen_year=2023,
        cell_size=20.0,
        min_cells=1,
        fields=2,
        force=False,
        start="2020-01-01",
        end="2024-12-31",
        zoning_years=[2023],
        n_zones=1,
        years=[2023],
    )


def test_the_screen_skips_the_site_and_names_it(run, capsys):
    build_zones.stage_screen(run)

    chosen = json.loads((Path(run.out_dir) / "candidates.json").read_text())
    assert [record["site_id"] for record in chosen] == ["up"]
    assert "INVEKOS: down" in capsys.readouterr().out


def test_collect_and_parcels_skip_what_invekos_could_not_answer(run, monkeypatch, capsys):
    out = Path(run.out_dir)
    (out / "candidates.json").write_text(
        json.dumps([{"site_id": s, "wheat_years": [2024]} for s in ("down", "up")])
    )
    # INVEKOS fails for one site outright, and for the other after its polygon.
    monkeypatch.setattr(_Invekos, "calls_before_outage", 2)

    build_zones.stage_collect(run)

    meta = json.loads((out / "up.json").read_text())
    assert "parcels" not in meta  # left for the `parcels` stage
    assert not (out / "down.json").exists()
    assert "INVEKOS: down, up" in capsys.readouterr().out

    monkeypatch.setattr(_Invekos, "calls_before_outage", 0)
    build_zones.stage_parcels(run)

    assert "parcels" not in json.loads((out / "up.json").read_text())
    assert "INVEKOS: up" in capsys.readouterr().out
