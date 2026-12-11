"""Build the EC46 outlook table the `weather_outlook` feature group reads (ADR-0011).

    uv run --extra s2s python scripts/ec46_outlook_table.py

Reads the S2S archive's real-time EC46 runs (ADR-0009; `s2s_fetch.py`, monthly GRIBs
under data/s2s/ecmwf/{t2m,tp}/ and the combined data/s2s/ecmwf/both/), keeps the runs
started in the crop season's months, and writes per run the ensemble mean of daily
temperature and precipitation and the ensemble spread of temperature on the
1.5 degree grid: data/s2s/ec46_outlook.npz. Decoding a GRIB the first time takes
minutes (cached beside it as .npz); afterwards the build takes seconds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.forecast.outlook import RUN_DAYS, OutlookTable
from remote_sensing_crop_forecast.sources.s2s import load_daily_cached


def _months(root: Path, months: set[int]) -> dict[str, dict[str, Path]]:
    """Month -> {"t2m": path, "tp": path}: single-variable files, else the combined one."""
    found: dict[str, dict[str, Path]] = {}
    for group in ("t2m", "tp"):
        for path in sorted((root / group).glob("*.grib")):
            found.setdefault(path.stem, {})[group] = path
    for path in sorted((root / "both").glob("*.grib")):
        for group in ("t2m", "tp"):
            found.setdefault(path.stem, {}).setdefault(group, path)
    return {m: v for m, v in found.items() if int(m[5:7]) in months and len(v) == 2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=settings.s2s_dir / "ecmwf")
    parser.add_argument("--months", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--out", type=Path, default=settings.s2s_dir / "ec46_outlook.npz")
    args = parser.parse_args()

    inits: list[pd.Timestamp] = []
    tm: list[np.ndarray] = []
    tm_sd: list[np.ndarray] = []
    rr: list[np.ndarray] = []
    grid: tuple[np.ndarray, np.ndarray] | None = None
    for month, paths in sorted(_months(args.root, set(args.months)).items()):
        t = load_daily_cached(paths["t2m"], "t2m")
        p = load_daily_cached(paths["tp"], "tp")
        if t.inits != p.inits:
            raise SystemExit(f"{month}: temperature and rain runs differ")
        if grid is None:
            grid = (t.latitude, t.longitude)
        elif not (np.allclose(grid[0], t.latitude) and np.allclose(grid[1], t.longitude)):
            raise SystemExit(f"{month}: another grid")
        tv, pv = t.values[:, :, :RUN_DAYS], p.values[:, :, :RUN_DAYS]
        for i, init in enumerate(t.inits):
            inits.append(pd.Timestamp(init))
            tm.append(np.nanmean(tv[i], axis=0))
            tm_sd.append(np.nanstd(tv[i], axis=0))
            rr.append(np.nanmean(pv[i], axis=0))
        print(f"{month}: {len(t.inits)} runs", flush=True)
    if grid is None:
        raise SystemExit(f"no runs under {args.root}")
    table = OutlookTable(
        inits=pd.DatetimeIndex(inits),
        latitude=grid[0],
        longitude=grid[1],
        tm=np.stack(tm),
        tm_sd=np.stack(tm_sd),
        rr=np.stack(rr),
    )
    table.save(args.out)
    years = sorted(set(table.inits.year))
    print(f"wrote {args.out}: {len(table.inits)} runs, {years[0]}-{years[-1]}")


if __name__ == "__main__":
    main()
