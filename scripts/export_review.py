"""Export held-out forecasts as a review bundle, for judging them against field experience.

The backtest reports aggregates. An aggregate cannot tell you *why* a window failed —
whether the model missed a real signal or whether a farmer cut the grass, which no
reflectance history contains. That judgement needs a person who knows the crop, and a
person needs to see the individual window: the context the model saw, the fan it
predicted, what actually happened, and the weather across both.

So this writes one JSON bundle with every held-out window and every model's forecast
on it, plus enough agronomic context to argue with: crop, region, growth phase, how
much of the context was really observed, and the temperature/rainfall/canopy-water
series over the whole window span.

The split is rebuilt exactly as scripts/finetune.py builds it — same spec, stride and
seed — so the exported windows are the ones the fine-tuned checkpoint was genuinely
held out from. Reviewing windows a model trained on would be worse than useless.

Run (cache-only after `build_dataset.py collect`):
    uv run python scripts/export_review.py --points data/dataset/points.jsonl \\
        --stratum history --checkpoint data/checkpoints/finetuned_head
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast.collect import PointCollector
from remote_sensing_crop_forecast.forecast.baselines import LastValue, LinearTrend
from remote_sensing_crop_forecast.forecast.crop_cycle import season_bounds
from remote_sensing_crop_forecast.forecast.dataset import (
    ForecastWindow,
    build_feature_frame,
    split_by_point,
)
from remote_sensing_crop_forecast.forecast.evaluate import (
    collect_point_year_windows,
    load_site_windows,
)
from remote_sensing_crop_forecast.forecast.features import (
    CROP_GROUP_COVARIATES,
    DEFAULT_FUTURE_COVARIATES,
    DEFAULT_PAST_COVARIATES,
    GREEN_UP_COVARIATES,
    RADAR_COVARIATES,
    FeatureSpec,
)
from remote_sensing_crop_forecast.forecast.metrics import (
    MEDIAN_INDEX,
    QUANTILE_LEVELS,
    evaluate_forecast,
)
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster
from remote_sensing_crop_forecast.models import PointQuery
from remote_sensing_crop_forecast.sampling import SampleSite

logger = logging.getLogger(__name__)

#: Quantiles kept for drawing. The full nine are scored, but a chart needs a median
#: and two bands; carrying all nine would triple the payload for no readable gain.
DRAWN_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)

#: Series exported alongside each window, over the whole context+horizon span. These
#: are what a person needs to tell a management event from a model error: rain and
#: heat drive the curve, NDMI shows water stress before the canopy thins, and
#: `observed` says which points are real acquisitions rather than interpolation.
REVIEW_SERIES = {
    "tmax": "geosphere_TX",
    "tmin": "geosphere_TN",
    "rain": "geosphere_RR",
    "ndmi": "ndmi",
    "observed": "observed",
}


def load_points(
    path: str,
    stratum: str | None,
    min_year: int = 0,
    drop_years: Sequence[int] = (),
) -> tuple[list[tuple[float, float, int]], dict]:
    """Point-years to rebuild the split from, plus the metadata each one carries."""
    point_years: list[tuple[float, float, int]] = []
    metadata: dict[tuple[float, float], dict[str, Any]] = {}
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if stratum is not None and record.get("stratum") != stratum:
                continue
            if record["year"] < min_year or record["year"] in drop_years:
                continue
            point_years.append((record["lat"], record["lon"], record["year"]))
            metadata[record["lat"], record["lon"]] = {
                key: record.get(key)
                for key in ("crop_name", "crop_group", "snar_code", "bundesland", "nuts3_name")
            }
    return point_years, metadata


def _round(values: Any, digits: int = 3) -> list:
    """NaN is not valid JSON; null is, and the viewer draws a gap for it."""
    array = np.asarray(values, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), digits) for v in array.ravel()]


def window_series(windows: list[ForecastWindow], spec: FeatureSpec) -> dict[int, dict[str, list]]:
    """Weather and canopy-water series over each window's full span.

    Rebuilt from the feature frame rather than read off `past_context`, because that
    array stops at the context: the horizon weather is exactly what tells a reviewer
    whether a collapse was drought, rain after drought, or a machine in the field.
    """
    by_point: dict[tuple[float, float, int], list[int]] = {}
    for index, window in enumerate(windows):
        key = (window.latitude, window.longitude, window.timestamps[0].year)
        by_point.setdefault(key, []).append(index)

    series: dict[int, dict[str, list]] = {}
    with PointCollector() as collector:
        for i, ((lat, lon, year), indices) in enumerate(sorted(by_point.items())):
            start, end = season_bounds(year, spec.season)
            bundle = collector.collect(
                PointQuery(lat=lat, lon=lon, start=start, end=end), include_soil=False
            )
            frame = build_feature_frame(bundle, spec)
            for index in indices:
                stamps = windows[index].timestamps
                rows = frame.reindex(stamps)
                series[index] = {
                    name: _round(rows[column].to_numpy(dtype=float), 2)
                    for name, column in REVIEW_SERIES.items()
                    if column in rows.columns
                }
            if (i + 1) % 25 == 0:
                print(f"  weather for {i + 1}/{len(by_point)} point-seasons", flush=True)
    return series


def load_sites(path: str, stratum: str | None) -> tuple[list[SampleSite], dict]:
    """v3 sites to draw windows from, plus the metadata each one carries.

    The point-year counterpart, `load_points`, returns a crop per coordinate because
    a v2 point *is* one season. A site is not: it carries a rotation, so the crop
    belongs to the window rather than to the coordinate and only the region travels
    in this map. `ForecastWindow.crop_name` and `.crop_group` supply the rest, both
    already cut to the window's own harvest year.
    """
    sites: list[SampleSite] = []
    metadata: dict[tuple[float, float], dict[str, Any]] = {}
    with open(path) as handle:
        for line in handle:
            site = SampleSite(**json.loads(line))
            if stratum is not None and site.stratum != stratum:
                continue
            sites.append(site)
            metadata[site.lat, site.lon] = {
                "bundesland": site.bundesland,
                "nuts3_name": site.nuts3_name,
                "site_id": site.site_id,
            }
    return sites, metadata


def site_window_series(
    windows: list[ForecastWindow],
    series_dir: Path | str,
    sites: Sequence[SampleSite],
) -> dict[int, dict[str, list]]:
    """Weather and canopy-water series for site windows, read straight off disk.

    The point-year path refetches each season through the collector to rebuild a
    feature frame. For v3 there is nothing to rebuild: `build_sites.py collect`
    already wrote the assembled frame, covariates and all, so this reindexes that
    file onto the window's timestamps. No cache reads, no HTTP, and it keeps the
    exported context identical to the one the window was actually cut from.
    """
    series_dir = Path(series_dir)
    by_site = {(site.lat, site.lon): site.site_id for site in sites}

    grouped: dict[str, list[int]] = {}
    for index, window in enumerate(windows):
        site_id = by_site.get((window.latitude, window.longitude))
        if site_id is not None:
            grouped.setdefault(site_id, []).append(index)

    series: dict[int, dict[str, list]] = {}
    for site_id, indices in grouped.items():
        path = series_dir / f"{site_id}.csv.gz"
        if not path.exists():
            continue
        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        for index in indices:
            rows = frame.reindex(windows[index].timestamps)
            series[index] = {
                name: _round(rows[column].to_numpy(dtype=float), 2)
                for name, column in REVIEW_SERIES.items()
                if column in rows.columns
            }
    return series


def load_point_universe(path: str, stratum: str | None) -> tuple[list[tuple[float, float]], int]:
    """Every sampled point of the stratum, unfiltered — the split's fixed universe."""
    points: list[tuple[float, float]] = []
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if stratum is not None and record.get("stratum") != stratum:
                continue
            points.append((record["lat"], record["lon"]))
    unique = sorted(set(points))
    return unique, len(unique)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default="data/dataset/points.jsonl")
    parser.add_argument(
        "--no-covariates",
        action="store_true",
        help="Univariate: the target and nothing else, no past or future covariates. "
        "The ablation that asks what the weather, soil and crop blocks are actually "
        "worth — a foundation model may carry more in the target's own shape than the "
        "extra channels add, and the only way to know is to take them away",
    )
    parser.add_argument(
        "--sites",
        default=None,
        metavar="DIR",
        help="Export from the v3 site collection in DIR (expects DIR/sites.jsonl "
        "and DIR/series/*.csv.gz) instead of fetching point-seasons. --points and "
        "--min-year do not apply; --years filters which harvest years are drawn",
    )
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument(
        "--history-context",
        action="store_true",
        help="With --sites: draw the context from the whole multi-year series, so "
        "--context may reach into previous cycles. The horizon stays in season",
    )
    parser.add_argument("--min-observed", type=float, default=None, metavar="FRAC")
    parser.add_argument("--vegetation-horizon", action="store_true")
    parser.add_argument(
        "--no-finetuned",
        action="store_true",
        help="Export zero-shot TiRex-2 and the baselines only. Required for v3: no "
        "checkpoint has been fine-tuned on the site layout, and a v2 head would "
        "carry no held-out guarantee against sites it may have trained on",
    )
    parser.add_argument("--stratum", default="history")
    parser.add_argument(
        "--min-year",
        type=int,
        default=2019,
        help="Drop earlier seasons. 2018 carries half the Sentinel-2 acquisitions of "
        "every later year (median 30 scenes against 60-64) because the 5-day revisit "
        "was still ramping up",
    )
    parser.add_argument(
        "--drop-years",
        type=int,
        nargs="*",
        default=[2022],
        help="Seasons to skip entirely. 2022 is absent from the sentinel-2-c1-l2a "
        "collection we query — a catalogue gap, not a cloudy year",
    )
    parser.add_argument("--checkpoint", default="data/checkpoints/finetuned_head")
    parser.add_argument("--freq", default="5D")
    parser.add_argument("--context", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--targets", nargs="+", default=["lai"])
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Export only the first N windows")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Export a seeded random N of the held-out windows instead of the first "
        "N. At stride 1 consecutive windows overlap in all but one step, so --limit "
        "returns near-duplicates from whichever sites sort first; this spreads the "
        "draw over every held-out site, crop and season",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Mark the bundle as a preview — the page then says so, because a split "
        "built from a subset of points is not the split the checkpoint was held out "
        "from, and its windows may well be ones it trained on",
    )
    parser.add_argument(
        "--standing-crop-only",
        action="store_true",
        help="Keep only windows whose horizon lies inside the declared crop's cycle. "
        "Without it a third of arable windows forecast stubble or a catch crop, which "
        "is easier and flatters every model scored on it",
    )
    parser.add_argument(
        "--green-up-covariates",
        action="store_true",
        help="Add GDD/GDD-cumulative/soil-temperature past covariates. Must match the "
        "flags the --checkpoint was trained with, or the head is fed a different "
        "number of channels than it learned",
    )
    parser.add_argument(
        "--crop-covariate",
        action="store_true",
        help="Add one-hot crop-group future covariates. Must match the checkpoint",
    )
    parser.add_argument(
        "--radar-covariates",
        action="store_true",
        help="Add Sentinel-1 backscatter past covariates. Must match the checkpoint",
    )
    parser.add_argument("--out", default="data/review/review_bundle.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    past_covariates = DEFAULT_PAST_COVARIATES
    if args.green_up_covariates:
        past_covariates = past_covariates + GREEN_UP_COVARIATES
    if args.radar_covariates:
        past_covariates = past_covariates + RADAR_COVARIATES
    future_covariates = DEFAULT_FUTURE_COVARIATES
    if args.crop_covariate:
        future_covariates = future_covariates + CROP_GROUP_COVARIATES

    if args.no_covariates:
        # Emptied here rather than at each assignment above, so the flag also
        # overrides --crop-covariate and friends instead of silently losing to them.
        past_covariates = ()
        future_covariates = ()

    spec = FeatureSpec(
        targets=tuple(args.targets),
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        freq=args.freq,
        context_length=args.context,
        horizon=args.horizon,
        **({} if args.min_observed is None else {"min_observed_fraction": args.min_observed}),
    )
    print(spec.describe())

    sites: list[SampleSite] = []
    if args.sites:
        site_dir = Path(args.sites)
        sites, metadata = load_sites(str(site_dir / "sites.jsonl"), args.stratum)
        print(f"{len(sites)} sites, drawing years {args.years}")
        windows = load_site_windows(
            site_dir / "series",
            sites,
            spec,
            years=args.years,
            stride=args.stride,
            restrict_to_cycle=args.standing_crop_only,
            require_vegetation_horizon=args.vegetation_horizon,
            history_context=args.history_context,
            progress_every=50,
        )
        # Every sampled site, so a site keeps its side of the split when the year
        # or cycle filters change — the same fixed-universe rule as the v2 path.
        universe = sorted({(site.lat, site.lon) for site in sites})
    else:
        point_years, metadata = load_points(
            args.points, args.stratum, args.min_year, tuple(args.drop_years or ())
        )
        print(f"{len(point_years)} point-years (stratum={args.stratum!r})")

        windows = collect_point_year_windows(
            point_years,
            spec,
            stride=args.stride,
            progress_every=50,
            restrict_to_cycle=args.standing_crop_only,
            include_radar=args.radar_covariates,
        )
        # The universe is every sampled point of the stratum, before any year or cycle
        # filter, so a point keeps its side of the split when the filters change.
        universe, _ = load_point_universe(args.points, args.stratum)
    train, val, test = split_by_point(
        windows,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
        universe=universe,
    )
    print(f"split: {len(train)} train / {len(val)} val / {len(test)} test windows (by point)")
    if args.sample and args.sample < len(test):
        # Seeded off the split seed so a re-export draws the same windows: a
        # judgement recorded against a window has to survive rebuilding the bundle.
        rng = random.Random(args.split_seed)
        test = sorted(rng.sample(test, args.sample), key=lambda w: (w.latitude, w.timestamps[0]))
    if args.limit:
        test = test[: args.limit]
    if not test:
        print("no held-out windows to export")
        return

    forecasters: list[tuple[str, Any]] = []
    if not args.no_finetuned:
        forecasters.append(("tirex2_finetuned", TiRexForecaster(checkpoint=args.checkpoint)))
    forecasters += [
        ("tirex2", TiRexForecaster()),
        ("last_value", LastValue()),
        ("linear_trend", LinearTrend()),
    ]

    predictions: dict[str, list[np.ndarray]] = {}
    for name, forecaster in forecasters:
        print(f"predicting {name} on {len(test)} windows", flush=True)
        # Baselines expose only `predict`; TiRex batches, and batching it matters.
        if hasattr(forecaster, "predict_batch"):
            batched: list[np.ndarray] = []
            for start in range(0, len(test), 32):
                batched.extend(forecaster.predict_batch(test[start : start + 32]))
        else:
            batched = [forecaster.predict(window) for window in test]
        predictions[name] = batched

    print("assembling weather context", flush=True)
    if args.sites:
        series = site_window_series(test, Path(args.sites) / "series", sites)
    else:
        series = window_series(test, spec)

    drawn = [int(np.argmin(np.abs(QUANTILE_LEVELS - level))) for level in DRAWN_LEVELS]

    records = []
    for index, window in enumerate(test):
        target = window.target_names[0]
        meta = metadata.get((window.latitude, window.longitude), {})
        record: dict[str, Any] = {
            "id": index,
            # Stable across exports, unlike the positional id: a judgement recorded
            # against a window must still point at that window after the bundle is
            # rebuilt with more points or a new checkpoint.
            "key": (f"{window.latitude:.6f}|{window.longitude:.6f}|{window.timestamps[0].date()}"),
            "lat": round(window.latitude, 6),
            "lon": round(window.longitude, 6),
            "start": window.timestamps[0].date().isoformat(),
            "horizon_start": window.timestamps[window.context_length].date().isoformat(),
            "step_days": int(args.freq.rstrip("D")),
            "target": target,
            "phase": window.phase,
            "observed_fraction": round(float(window.observed_fraction), 3),
            "crop": meta.get("crop_name") or window.crop_name,
            "crop_group": meta.get("crop_group") or window.crop_group,
            "bundesland": meta.get("bundesland"),
            "region": meta.get("nuts3_name"),
            "context": _round(window.target_context[0]),
            "truth": _round(window.target_horizon[0]),
            "series": series.get(index, {}),
            "forecasts": {},
            "metrics": {},
        }
        for name, _ in forecasters:
            quantiles = predictions[name][index]
            if quantiles is None:
                continue
            record["forecasts"][name] = [_round(quantiles[0][level]) for level in drawn]
            scored = evaluate_forecast(
                truth=window.target_horizon[0],
                quantiles=quantiles[0],
                context=window.target_context[0],
            )
            record["metrics"][name] = {
                key: (None if not np.isfinite(scored[key]) else round(float(scored[key]), 4))
                for key in ("mae", "crps", "bias", "mase")
            }
        records.append(record)

    bundle = {
        "generated": date.today().isoformat(),
        "spec": spec.describe(),
        "checkpoint": None if args.no_finetuned else args.checkpoint,
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "drawn_levels": list(DRAWN_LEVELS),
        "median_index": DRAWN_LEVELS.index(QUANTILE_LEVELS[MEDIAN_INDEX]),
        "models": [name for name, _ in forecasters],
        "preview": bool(args.preview),
        "windows": records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")))
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(records)} windows)")


if __name__ == "__main__":
    main()
