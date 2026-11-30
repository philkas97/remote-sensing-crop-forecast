"""Fine-tune TiRex-2 on the season-forecast task itself.

    uv run python scripts/season_finetune.py --arm univariate
    uv run python scripts/season_finetune.py --arm indices

The zero-shot model is asked something no general time-series corpus contains: given
six years of a specific Austrian field, say what its canopy does between a date in
spring and the end of July. `scripts/finetune.py` already trains on *sliding* windows
of one fixed horizon; this trains on the task as it is actually scored — calendar
origins, one fixed season end, and therefore a horizon whose length changes with the
origin.

Two splits, not one, and both are deliberate:

* **By site.** Train, validation and test sites are disjoint, so nothing is scored on
  a field whose other seasons trained the head. The split is written to
  `split.json` and read back by `scripts/season_backtest.py --split`, because a
  fine-tune and the backtest that judges it must agree on the test set exactly.
* **By year.** Training targets 2020-2024, the report scores 2025 and 2026. Sites
  alone would leave the *same* season on both sides, and one season is one weather
  year shared by every field in it.

2022 is absent from the training years by default for the reason it is absent from
every other windowing decision here: it is missing from the `sentinel-2-c1-l2a`
catalogue, so its context is mostly interpolation.

Cost, head only, measured on the M5 Pro at 8 threads: the frozen trunk runs once per
window and is cached (`FinetuneConfig.cache_trunk`) — 0.05 s per window for
`univariate`, 0.36 s for `indices`, whose covariate rows go through the stack as well
— after which an epoch over ~1300 windows takes about a second. Re-running the trunk
every epoch (`--no-cache-trunk`) costs that trunk time again per epoch: ~1.3 min
(univariate) and ~8.5 min (indices) per epoch, so 40+ epochs were out of reach before.
MPS buys nothing here: 2.5x slower than CPU for `univariate`, within 10 % for
`indices`, numerically equal to 1e-5. A full fine-tune is not an option on this
machine — see `FinetuneConfig.trainable_prefixes`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import sys
from datetime import date
from pathlib import Path

import torch

from remote_sensing_crop_forecast.forecast.baselines import SeasonalClimatology
from remote_sensing_crop_forecast.forecast.climatology import ClimatologyResidual
from remote_sensing_crop_forecast.forecast.dataset import ForecastWindow
from remote_sensing_crop_forecast.forecast.evaluate import load_crop_curves, load_origin_windows
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.finetune import (
    CKPT_FILENAME,
    HEAD_ONLY,
    FinetuneConfig,
    finetune,
)
from remote_sensing_crop_forecast.forecast.season import (
    DEFAULT_HORIZON_END,
    DEFAULT_ORIGINS,
    build_arms,
)
from remote_sensing_crop_forecast.sampling import SampleSite

logger = logging.getLogger(__name__)

#: Harvest years the head is trained on. 2025 and 2026 are held back for the report,
#: and 2022 has no usable optical record.
DEFAULT_TRAIN_YEARS = (2020, 2021, 2023, 2024)


def split_sites(
    sites: list[SampleSite], train: float, val: float, seed: int
) -> dict[str, list[str]]:
    """Site ids split three ways, disjoint and reproducible.

    Sites, not site-years and not windows: a field's 2023 season predicts its 2025
    season better than any model does, so putting one of each on either side of the
    split would measure memory rather than skill.
    """
    ids = sorted(site.site_id for site in sites)
    random.Random(seed).shuffle(ids)
    n_train = int(len(ids) * train)
    n_val = int(len(ids) * val)
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def training_origins(
    first: tuple[int, int],
    last: tuple[int, int],
    stride_days: int,
    include: tuple[tuple[str, tuple[int, int]], ...] = DEFAULT_ORIGINS,
) -> list[tuple[str, tuple[int, int]]]:
    """Forecast dates every `stride_days` from `first` to `last`, plus `include`.

    The report asks three questions (15 April, 15 May, 15 June); training on those
    three dates alone would give ~240 windows and teach the head three horizon
    lengths. Sweeping the origin across the same span keeps the *task* identical —
    forecast from here to the end of July — while giving the run an order of
    magnitude more examples and every horizon length in between.

    The report's own dates are added explicitly. A 10-day sweep from 15 March lands
    on 14 April and 13 June, a step beside the dates that are scored, and nothing
    else guarantees the head ever sees the exact horizon lengths it is judged on.
    """
    start = date(2001, first[0], first[1])
    end = date(2001, last[0], last[1])
    days = set()
    day = start
    while day <= end:
        days.add((day.month, day.day))
        day = date.fromordinal(day.toordinal() + stride_days)
    days.update(month_day for _, month_day in include)
    return [(f"o{month:02d}{day_:02d}", (month, day_)) for month, day_ in sorted(days)]


def to_residual(
    windows: list[ForecastWindow],
    site_dir: Path,
    sites: list[SampleSite],
    args: argparse.Namespace,
) -> list[ForecastWindow]:
    """Each window minus the crop climatology, fitted without the window's own year.

    The scored forecasts subtract a climatology of seasons before the one being
    forecast. A training window from 2023 shifted by a climatology that contains 2023
    would see a residual shrunk towards zero by its own season — a head trained on
    that learns that departures are smaller than they are. So each training year gets
    the climatology of the other training years, from the train and val sites only:
    the test sites contribute nothing to training in any form.
    """
    by_year: dict[int, ClimatologyResidual] = {}
    out: list[ForecastWindow] = []
    for window in windows:
        year = window.timestamps[window.context_length].year
        if year not in by_year:
            curves = load_crop_curves(
                site_dir / "series",
                sites,
                years=[y for y in args.train_years if y != year],
                snar_codes=args.snar_codes,
                targets=args.targets,
            )
            by_year[year] = ClimatologyResidual(None, SeasonalClimatology.fit(curves))
        out.append(by_year[year].to_residual(window))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", default="data/wheat")
    parser.add_argument("--snar-codes", nargs="+", default=["138"])
    parser.add_argument("--arm", default="univariate", help="Covariate arm to train, see --help")
    parser.add_argument("--targets", nargs="+", default=["lai"])
    parser.add_argument("--freq", default="5D")
    parser.add_argument("--context", type=int, default=460)
    parser.add_argument("--min-observed", type=float, default=0.15)
    parser.add_argument("--train-years", type=int, nargs="+", default=list(DEFAULT_TRAIN_YEARS))
    parser.add_argument(
        "--origin-stride",
        type=int,
        default=10,
        help="Days between training forecast dates, swept from --origin-first to "
        "--origin-last. The three dates the report asks about are always added",
    )
    parser.add_argument("--origin-first", default="03-15")
    parser.add_argument("--origin-last", default="06-15")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--all-parameters",
        action="store_true",
        help="Train all 82.5M parameters instead of the head. Needs a GPU — on CPU "
        "this is ~14x the time per window and ~7.4 GB of activations per window",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="torch CPU threads. Capped below the core count so a run can share the "
        "machine with an inference job without both thrashing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Initialisation and shuffling seed. The site split has its own "
        "--split-seed, so several seeds train on the same split and their spread is "
        "the run-to-run noise any gain has to clear",
    )
    parser.add_argument(
        "--no-cache-trunk",
        action="store_true",
        help="Re-run the frozen trunk every epoch instead of caching its output once. "
        "Same function either way (tests/test_forecast_finetune.py pins the two "
        "together); this is the reference path, kept for checking",
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Train on the departure from the crop climatology instead of on LAI. Score "
        "the result with scripts/season_backtest.py --checkpoint-resid",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap training windows, for timing")
    parser.add_argument("--out-dir", default=None, help="Default: data/checkpoints/season-<arm>")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a directory that already holds a checkpoint",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("remote_sensing_crop_forecast").setLevel(logging.INFO)
    torch.set_num_threads(args.threads)

    site_dir = Path(args.sites)
    out_dir = Path(args.out_dir or f"data/checkpoints/season-{args.arm}")
    if (out_dir / CKPT_FILENAME).exists() and not args.overwrite:
        # A checkpoint directory is what a backtest was scored against; replacing its
        # weights in place leaves every earlier result pointing at a model that no
        # longer exists. A new run gets a new directory.
        raise SystemExit(f"{out_dir} already holds a checkpoint; pick a new --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    sites = [SampleSite(**json.loads(line)) for line in (site_dir / "sites.jsonl").open()]
    split = split_sites(sites, args.train_fraction, args.val_fraction, args.split_seed)
    split_path = site_dir / "split.json"
    if split_path.exists():
        # Written once and reused: a second arm trained against a different split
        # could not be compared with the first, and the backtest reads this file.
        existing = json.loads(split_path.read_text())
        if existing != split:
            raise SystemExit(f"{split_path} disagrees with this --split-seed; delete it or reuse")
    else:
        split_path.write_text(json.dumps(split, indent=1))
    print(f"sites: {len(split['train'])} train, {len(split['val'])} val, {len(split['test'])} test")

    past, future = build_arms([args.arm])[args.arm]
    spec = FeatureSpec(
        targets=tuple(args.targets),
        past_covariates=past,
        future_covariates=future,
        freq=args.freq,
        context_length=args.context,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=args.min_observed,
    )

    first = tuple(int(p) for p in args.origin_first.split("-"))
    last = tuple(int(p) for p in args.origin_last.split("-"))
    origins = training_origins(first, last, args.origin_stride)
    print(f"arm {args.arm}: {len(past)} past / {len(future)} future covariates")
    print(f"{len(origins)} Prognosetermine je Schlagjahr, {origins[0][1]} .. {origins[-1][1]}")

    by_id = {site.site_id: site for site in sites}

    def windows_for(kind: str) -> list:
        return load_origin_windows(
            site_dir / "series",
            [by_id[i] for i in split[kind]],
            spec,
            years=args.train_years,
            origins=origins,
            horizon_end=DEFAULT_HORIZON_END,
            snar_codes=args.snar_codes,
        )

    train_windows = windows_for("train")
    val_windows = windows_for("val")
    if args.residual:
        fit_sites = [by_id[i] for i in (*split["train"], *split["val"])]
        train_windows = to_residual(train_windows, site_dir, fit_sites, args)
        val_windows = to_residual(val_windows, site_dir, fit_sites, args)
    if args.limit:
        train_windows = train_windows[: args.limit]
        val_windows = val_windows[: max(1, args.limit // 4)]
    print(f"{len(train_windows)} Trainingsfenster, {len(val_windows)} Validierungsfenster")
    if not train_windows or not val_windows:
        raise SystemExit("no windows — check --train-years and --min-observed")

    config = FinetuneConfig(
        device=args.device,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
        trainable_prefixes=None if args.all_parameters else HEAD_ONLY,
        cache_trunk=not (args.all_parameters or args.no_cache_trunk),
    )
    report = finetune(train_windows, val_windows, config, out_dir)

    payload = {
        "arm": args.arm,
        "config": dataclasses.asdict(config),
        "spec": {
            "targets": list(spec.targets),
            "past_covariates": list(past),
            "future_covariates": list(future),
            "context_length": spec.context_length,
            "freq": spec.freq,
            "min_observed_fraction": spec.min_observed_fraction,
        },
        "train_years": list(args.train_years),
        "origins": [o[1] for o in origins],
        "horizon_end": list(DEFAULT_HORIZON_END),
        "report_origins": [o[0] for o in DEFAULT_ORIGINS],
        "split_counts": {k: len(v) for k, v in split.items()},
        "threads": args.threads,
        "residual": args.residual,
        "report": dataclasses.asdict(report),
    }
    (out_dir / "finetune_report.json").write_text(json.dumps(payload, indent=1))

    print(f"\nbest epoch {report.best_epoch + 1}, val pinball {report.best_val_loss:.4f}")
    for i, (t, v) in enumerate(zip(report.train_loss, report.val_loss, strict=True), start=1):
        print(f"  epoch {i}: train {t:.4f}  val {v:.4f}")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
