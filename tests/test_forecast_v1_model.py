"""A v1 model file loads and predicts exactly as v1 did.

v2 added feature groups, per-crop corrections and per-lead band scales to the model
format (ADR-0010). A file written before them must keep working unchanged: the
fixture is v1's shipped model (main a2e8971) cut to one crop and five trees, with the
correction and band v1's own code computed from it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from remote_sensing_crop_forecast.forecast.correction import apply_correction
from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel

FIXTURE = Path(__file__).parent / "fixtures" / "v1_model_excerpt.json"


def test_a_v1_model_file_loads_and_predicts_exactly_as_v1_did():
    v1 = json.loads(FIXTURE.read_text())
    model = CropSeasonModel.from_dict(v1["model"])
    rows = np.array(v1["rows"], dtype=float)

    assert model.correction is not None and model.correction.groups == ()
    assert model.correction_for("winter_wheat") is model.correction
    shift = model.correction.predict(rows)
    assert np.array_equal(shift, np.array(v1["correction"]))
    band = apply_correction(np.array(v1["anchored"]), shift, model.band_scales["winter_wheat"])
    assert np.array_equal(band, np.array(v1["band"]))
    assert "groups" not in model.to_dict()["correction"]
