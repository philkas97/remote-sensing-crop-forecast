from datetime import date
from pathlib import Path

import numpy as np
import pytest

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.sources.s2s import (
    GROUPS,
    S2SArchive,
    daily_from_accumulation,
    ecmwf_initialisations,
    read_key,
)


def test_daily_totals_from_an_accumulation_never_go_negative() -> None:
    acc = np.array([0.0, 2.0, 2.0, 1.9999, 5.0])
    assert np.allclose(daily_from_accumulation(acc), [2.0, 0.0, 0.0, 3.0001])


def test_thursdays_come_from_ecmwf_single_level_perturbed_rows_only() -> None:
    rows = [
        {"origin": ["ecmwf"], "level_type": ["single_level"], "variable": ["2_m_temperature"],
         "forecast_type": ["perturbed_forecast"], "year": ["2019"], "month": ["01"],
         "day": ["03", "07", "10", "31"]},
        {"origin": ["ncep"], "level_type": ["single_level"], "variable": ["2_m_temperature"],
         "forecast_type": ["perturbed_forecast"], "year": ["2019"], "month": ["01"], "day": ["17"]},
    ]  # fmt: skip
    assert ecmwf_initialisations(rows) == [date(2019, 1, 3), date(2019, 1, 10), date(2019, 1, 31)]


def test_key_comes_from_env_setting_or_rc_file(tmp_path: Path) -> None:
    rc = tmp_path / ".ecdsapirc"
    assert read_key(Settings(ecds_rc_file=rc)) is None
    rc.write_text("url: https://ecds.ecmwf.int/api\nkey: abc-123\n")
    assert read_key(Settings(ecds_rc_file=rc)) == "abc-123"
    assert read_key(Settings(ecds_rc_file=rc, ecds_key="env")) == "env"


def test_request_matches_the_verified_schema(tmp_path: Path) -> None:
    request = S2SArchive(Settings(s2s_dir=tmp_path)).request("tp", 2019, 1, [10, 3])
    assert request["variable"] == ["total_precipitation"]
    assert request["day"] == ["03", "10"] and request["month"] == ["01"]
    assert request["leadtime_hour"][0] == "0" and request["leadtime_hour"][-1] == "1104"
    assert GROUPS["t2m"]["leadtime_hour"][-1] == "1080_1104"
    assert request["area"] == [49.5, 9.0, 46.5, 18.0]


def test_place_days_handles_late_starts_short_runs_and_missing_step_zero() -> None:
    from remote_sensing_crop_forecast.sources.s2s import DAYS, place_days

    # NCEP: daily means from 24_48, so the first value is day 1
    t = np.arange(3.0).reshape(1, 1, 3, 1, 1)
    out = place_days(t, np.array([48, 72, 96]), "t2m")
    assert out.shape[2] == DAYS and np.isnan(out[0, 0, 0, 0, 0])
    assert np.allclose(out[0, 0, 1:4, 0, 0], [0, 1, 2]) and np.isnan(out[0, 0, 4:]).all()
    # accumulation without step 0: 2 mm by 24 h, 5 mm by 48 h -> days of 2 and 3 mm
    acc = np.array([2.0, 5.0]).reshape(1, 1, 2, 1, 1)
    days = place_days(acc, np.array([24, 48]), "tp")
    assert np.allclose(days[0, 0, :2, 0, 0], [2, 3]) and np.isnan(days[0, 0, 2:]).all()
    # longer than DAYS (CNRM, 61 days) is cut
    long = np.ones((1, 1, 61, 1, 1))
    assert place_days(long, 24 * np.arange(1, 62), "t2m").shape[2] == DAYS


def test_leadtimes_and_hindcast_years_come_from_the_constraints() -> None:
    from datetime import date

    from remote_sensing_crop_forecast.sources.s2s import hindcast_years, leadtimes

    rows = [
        {
            "origin": ["ncep"],
            "level_type": ["single_level"],
            "forecast_type": ["perturbed_forecast"],
            "variable": ["2_m_temperature", "total_precipitation"],
            "leadtime_hour": ["24_48", "48_72", "6", "24", "30", "48"],
            "year": ["2019"],
            "month": ["06"],
            "day": ["06"],
            "hyear": ["1999", "2000"],
        }
    ]
    assert leadtimes(rows, "ncep", "t2m") == ["24_48", "48_72"]
    assert leadtimes(rows, "ncep", "tp") == ["24", "48"]
    assert leadtimes(rows, "ecmwf", "t2m") == []
    assert hindcast_years(rows, "ncep", date(2019, 6, 6)) == ["1999", "2000"]
    assert hindcast_years(rows, "ncep", date(2019, 6, 13)) == []


def test_reforecast_request_pairs_hindcast_days_with_model_days(tmp_path: Path) -> None:
    from remote_sensing_crop_forecast.sources.s2s import BOTH, REFORECASTS

    archive = S2SArchive(Settings(s2s_dir=tmp_path), origin="ecmwf", dataset=REFORECASTS)
    r = archive.request(BOTH, 2019, 6, [13, 6], ["0_24", "0", "24"], ["1999", "2000"])
    assert r["variable"] == ["2_m_temperature", "total_precipitation"]
    assert r["day"] == r["hday"] == ["06", "13"] and r["hmonth"] == ["06"]
    assert r["hyear"] == ["1999", "2000"]
    assert archive.path(BOTH, 2019, 6) == tmp_path / "ecmwf" / "refc-both" / "2019-06.grib"


def test_a_year_in_one_request_names_the_year(tmp_path: Path) -> None:
    from remote_sensing_crop_forecast.sources.s2s import BOTH, REFORECASTS

    archive = S2SArchive(Settings(s2s_dir=tmp_path), origin="cnrm")
    r = archive.request(BOTH, 2019, [1, 2, 12], [3, 7, 31], ["0_24", "0", "24"])
    assert r["month"] == ["01", "02", "12"] and r["day"] == ["03", "07", "31"]
    assert archive.path(BOTH, 2019, [1, 2]) == tmp_path / "cnrm" / "both" / "2019.grib"
    refc = S2SArchive(Settings(s2s_dir=tmp_path), origin="cnrm", dataset=REFORECASTS)
    with pytest.raises(ValueError):
        refc.request(BOTH, 2019, [1, 2], [3], ["0_24", "0", "24"], ["1999"])
