"""v3: Google's AlphaEarth satellite embeddings at the sites, and whether they help.

    uv run python scripts/experiments/v3_embeddings.py fetch  # hours: 64 x 1 MB blocks/point-year
    uv run python scripts/experiments/v3_embeddings.py score      # on v2_weather_oracle.py's rows

The annual Satellite Embedding (AlphaEarth Foundations, Google and Google DeepMind,
CC BY 4.0) gives every 10 m pixel a 64-dimensional unit vector summarising its year
of Sentinel-1/2, Landsat and more. Anonymous COGs on Source Cooperative
(``tge-labs/aef``), one per UTM zone tile and year; "bottom-up" (positive y
resolution), so the pixel row is computed from the tile's own transform. Each band is
its own 1024-pixel zstd block: a point costs 64 range requests, read in parallel.

A season may only see the embedding of the **previous** year: this year's summarises
the whole season being forecast. Value read: the mean of the 3 x 3 pixels around the
site, de-quantised ((v / 127.5)^2 * sign v), renormalised.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))  # scripts/: crop_backtest
sys.path.insert(0, str(Path(__file__).parent))

import v2_weather_oracle as v2

INDEX = Path("data/experiments/v3_embed/aef_austria.csv")
CACHE = Path("data/experiments/v3_embed/points")
YEARS = (2025, 2024, 2023, 2022, 2020, 2019, 2018)  # the year before each season
BASE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/"
POINTS_AT_ONCE = 1
ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5"}


def _read_point(path: str, x: float, y: float) -> np.ndarray:
    import rasterio
    from rasterio.windows import Window

    url = "/vsicurl/" + path.replace(
        "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/", BASE
    )

    def band(b: int) -> np.ndarray:
        with rasterio.Env(**ENV), rasterio.open(url) as ds:
            t = ds.transform
            col, row = int((x - t.c) / t.a), int((y - t.f) / t.e)
            return ds.read(b, window=Window(col - 1, row - 1, 3, 3))

    with ThreadPoolExecutor(16) as pool:
        raw = np.stack(list(pool.map(band, range(1, 65)))).astype(float)
    raw[raw == -128] = np.nan
    values = np.sign(raw) * (raw / 127.5) ** 2
    mean = np.nanmean(values.reshape(64, -1), axis=1)
    return mean / np.linalg.norm(mean)


def fetch(_: argparse.Namespace) -> None:
    from rasterio.warp import transform

    index = pd.read_csv(INDEX)
    CACHE.mkdir(parents=True, exist_ok=True)
    sites = [json.loads(line) for d in v2.DATASETS for line in (Path(d) / "sites.jsonl").open()]
    todo = [
        # site by site, so a partial download already gives whole sites for every season
        (y, s)
        for s in sites
        for y in YEARS
        if not (CACHE / f"{s['site_id']}_{y}.npy").exists()
    ]
    print(f"{len(todo)} point-years to fetch", flush=True)
    started = time.time()

    def one(job: tuple[int, dict]) -> None:
        year, site = job
        zone = "33N" if site["lon"] >= 12 else "32N"
        xs, ys = transform("EPSG:4326", f"EPSG:326{zone[:2]}", [site["lon"]], [site["lat"]])
        x, y = xs[0], ys[0]
        hit = index[
            (index.year == year)
            & (index.utm_zone == zone)
            & (index.utm_west + 20 <= x)
            & (index.utm_east - 20 > x)
            & (index.utm_south + 20 <= y)
            & (index.utm_north - 20 > y)
        ]
        if hit.empty:
            print(f"  no tile for {site['site_id']} {year}", flush=True)
            return
        try:
            vector = _read_point(hit.path.iloc[0], x, y)
        except Exception as error:
            print(f"  {site['site_id']} {year} failed: {error}", flush=True)
            return
        np.save(CACHE / f"{site['site_id']}_{year}.npy", vector)

    # several points at once: one point's 64 requests are latency-bound, not bandwidth
    with ThreadPoolExecutor(POINTS_AT_ONCE) as pool:
        for i, _ in enumerate(pool.map(one, todo), 1):
            if i % 20 == 0:
                rate = (time.time() - started) / i
                left = rate * (len(todo) - i) / 3600
                print(f"[{i}/{len(todo)}] {rate:.1f} s each, ~{left:.1f} h left", flush=True)


def score(_: argparse.Namespace) -> None:
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    data = dict(np.load(v2.OUT / "rows.npz"))
    sites = {
        (round(s["lat"], 4), round(s["lon"], 4)): s["site_id"]
        for d in v2.DATASETS
        for s in map(json.loads, (Path(d) / "sites.jsonl").open())
    }
    vectors = {p.stem: np.load(p) for p in CACHE.glob("*.npy")}
    # principal components fitted on every vector (unsupervised, no target): 8 of 64
    stacked = np.stack(list(vectors.values()))
    mean = stacked.mean(0)
    _, _, vt = np.linalg.svd(stacked - mean, full_matrices=False)
    n = len(data["target"])
    emb = np.full((n, 8), np.nan)
    keys = [
        sites.get((round(a, 4), round(b, 4))) for a, b in zip(data["lat"], data["lon"], strict=True)
    ]
    for i, (key, season) in enumerate(zip(keys, data["season"], strict=True)):
        v = vectors.get(f"{key}_{int(season) - 1}")
        if v is not None:
            emb[i] = (v - mean) @ vt[:8].T
    print(f"rows with an embedding: {np.isfinite(emb[:, 0]).mean():.0%}")
    pheno = np.load(v2.OUT / "pheno.npy")[:, 1:2]
    base = data["rows"]
    arms = {
        "base": base,
        "embed": np.hstack([base, emb]),
        "dev_anom": np.hstack([base, pheno]),
        "dev_anom+embed": np.hstack([base, pheno, emb]),
    }
    target, seasons = data["target"], data["season"]
    ok = np.isfinite(target)
    median = data["fan"][:, MEDIAN_INDEX]
    errors = {}
    for name, x in arms.items():
        pred = np.full(n, np.nan)
        for season in np.unique(seasons):
            held = seasons == season
            pred[held] = TreeEnsemble.fit(x[~held & ok], target[~held & ok]).predict(x[held])
        errors[name] = np.abs(target + median - (median + pred))
    frame = pd.DataFrame(
        {
            "season": seasons,
            "crop": data["crop"],
            "lead": (v2._ns(data["step"]) - v2._ns(data["origin"])) / 86_400e9,
            "site": [f"{a:.4f},{b:.4f}" for a, b in zip(data["lat"], data["lon"], strict=True)],
            **{f"ae_{k}": v for k, v in errors.items()},
        }
    )[ok & np.isfinite(emb[:, 0])]
    saved, v2.OUT = v2.OUT, INDEX.parent
    v2._report(frame)
    v2.OUT = saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("score")
    args = parser.parse_args()
    {"fetch": fetch, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
