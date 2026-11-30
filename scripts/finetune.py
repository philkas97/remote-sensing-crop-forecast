"""Fine-tune TiRex-2 on collected points and back-test the result against zero-shot.

See docs/adr/0008-homemade-tirex2-finetuning.md before touching the training internals
this calls into (forecast/finetune.py), and docs/research/forecasting.md for context
on why fine-tuning is the top-ranked "next step" this experiment is testing.

Run (after `scripts/build_dataset.py collect --stratum history` has populated the
cache — everything here is then cache-only, no network):
    uv run python scripts/finetune.py --points data/dataset/points.jsonl --stratum history

Two training modes, and `--per-crop` runs both so they can be compared:

* **global** (default) — one model over every crop, the arrangement measured in
  docs/research/forecasting.md.
* **per crop** (`--per-crop`) — additionally one model per Kulturart into
  `<out-dir>/crop-<group>/`, scored as a routed ensemble that falls back to the
  global model for groups too small to train. Maize and winter cereal have close to
  opposite phenology, so one set of weights carries both curve shapes at once; the
  cost of splitting is that each model sees a fraction of the windows. Which wins is
  what the three rows in the backtest table answer.

Both modes share one point-disjoint split, made before any crop filtering — see
`forecast.dataset.group_windows_by_crop` for why that order is the only safe one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from remote_sensing_crop_forecast.forecast.calibration import (
    STATISTICS,
    BiasCorrected,
    fit_bias_offsets,
)
from remote_sensing_crop_forecast.forecast.dataset import group_windows_by_crop, split_by_point
from remote_sensing_crop_forecast.forecast.evaluate import (
    backtest,
    collect_point_year_windows,
    skill_vs_baseline,
    summarise,
)
from remote_sensing_crop_forecast.forecast.features import (
    CROP_GROUP_COVARIATES,
    DEFAULT_FUTURE_COVARIATES,
    DEFAULT_PAST_COVARIATES,
    GREEN_UP_COVARIATES,
    RADAR_COVARIATES,
    FeatureSpec,
)
from remote_sensing_crop_forecast.forecast.finetune import (
    CKPT_FILENAME,
    HEAD_ONLY,
    FinetuneConfig,
    PerCropReport,
    finetune,
    finetune_per_crop,
)
from remote_sensing_crop_forecast.forecast.routing import CropRoutedForecaster, routed_coverage
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

logger = logging.getLogger(__name__)


def load_point_years(
    path: str,
    stratum: str | None,
    min_year: int = 0,
    drop_years: Sequence[int] = (),
    crop_groups: Sequence[str] | None = None,
) -> list[tuple[float, float, int]]:
    """Each row in points.jsonl already carries its own single sampled year — unlike
    scripts/backtest.py's --points, which is crossed against every requested year."""
    points: list[tuple[float, float, int]] = []
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if stratum is not None and record.get("stratum") != stratum:
                continue
            if record["year"] < min_year or record["year"] in drop_years:
                continue
            if crop_groups is not None and record.get("crop_group") not in crop_groups:
                continue
            points.append((record["lat"], record["lon"], record["year"]))
    return points


def load_crop_by_point_year(
    path: str, stratum: str | None
) -> dict[tuple[float, float, int], tuple[str | None, str | None]]:
    """`(lat, lon, year)` -> `(crop_group, snar_code)`, for `--cycle-bounds`.

    points.jsonl already carries both, so the crop of a point-season is known before
    anything is fetched — which is what lets the fetch use the crop's own cycle
    instead of a calendar season shared by every Kulturart.
    """
    crops: dict[tuple[float, float, int], tuple[str | None, str | None]] = {}
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if stratum is not None and record.get("stratum") != stratum:
                continue
            crops[(record["lat"], record["lon"], record["year"])] = (
                record.get("crop_group"),
                record.get("snar_code"),
            )
    return crops


def load_point_universe(
    path: str, stratum: str | None, crop_groups: Sequence[str] | None = None
) -> tuple[list[tuple[float, float]], int]:
    """Every sampled point of the stratum, unfiltered — the split's fixed universe.

    Unfiltered by *year* and by window rule, which is the point: a point keeps its
    side of the split when those change. `crop_groups` is the one filter that must
    be applied here too, because it is not a filter on which windows survive but on
    which population is being modelled at all — a run restricted to maize should
    split the maize points 70/15/15, not take maize's share of a split drawn over
    every Kulturart, which would leave the fractions off by however unevenly the
    crops happen to fall.
    """
    points: list[tuple[float, float]] = []
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            if stratum is not None and record.get("stratum") != stratum:
                continue
            if crop_groups is not None and record.get("crop_group") not in crop_groups:
                continue
            points.append((record["lat"], record["lon"]))
    unique = sorted(set(points))
    return unique, len(unique)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", required=True, help="points.jsonl from build_dataset.py sample")
    parser.add_argument(
        "--stratum", default="history", help="filter to one stratum, or omit for all"
    )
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
    parser.add_argument("--freq", default="5D")
    parser.add_argument("--context", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--targets", nargs="+", default=["lai"])
    parser.add_argument("--green-up-focus", type=int, default=None, metavar="DAYS")
    parser.add_argument(
        "--min-context",
        type=int,
        default=None,
        metavar="STEPS",
        help="Allow windows with a context shorter than --context, NaN-padded at the "
        "front (TiRex-2 consumes NaN natively). Without it the first forecastable "
        "horizon sits --context steps into the series — late June for a March start — "
        "so emergence is never trained on, which is exactly where MASE is ~9 against "
        "~0.7 in a stable canopy. Below about 4 steps there is nothing to extrapolate "
        "from",
    )
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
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
        help="Add GDD/GDD-cumulative/soil-temperature past covariates, as "
        "scripts/backtest.py does. Without it a fine-tune never sees the heat sum, "
        "which is the covariate the zero-shot ablation found most useful",
    )
    parser.add_argument(
        "--crop-covariate",
        action="store_true",
        help="Add one-hot crop-group future covariates (see docs/research/forecasting.md)",
    )
    parser.add_argument(
        "--radar-covariates",
        action="store_true",
        help="Add Sentinel-1 backscatter as past covariates. Measured wirkungslos "
        "zero-shot (0.01-0.04 %% on 662 windows); the flag exists so the same question "
        "can be asked of a fine-tune rather than assumed",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--freeze-trunk",
        action="store_true",
        help="Train only the output head, freezing the 79.5M-parameter stack. "
        "Measured on an M-series CPU: 0.69 s and 3.2 GB per batch-16 step against "
        "9.6 s and ~120 GB for a full fine-tune (see FinetuneConfig.trainable_prefixes)",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Re-score the checkpoint already in --out-dir instead of training a new "
        "one. Rebuilds the identical split, so the held-out windows are the same ones",
    )
    parser.add_argument(
        "--bias-control",
        action="store_true",
        help="Also score zero-shot TiRex-2 with a constant per-target offset fitted on "
        "the training split — the control for whether a fine-tune learned more than a "
        "level correction (see forecast/calibration.py)",
    )
    parser.add_argument(
        "--bias-statistic",
        default="median",
        choices=STATISTICS,
        help="Reduce per-window bias into one offset with this statistic "
        "(median minimises MAE, mean minimises squared error)",
    )
    parser.add_argument(
        "--keep-epoch-checkpoints",
        action="store_true",
        help="Also write every epoch's weights to <out-dir>/epoch-NN/. --out-dir "
        "itself always holds the lowest-val-loss checkpoint, so this is only needed "
        "to pick by some other criterion after the fact. Costs ~330 MB per epoch",
    )
    parser.add_argument(
        "--crop-groups",
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Restrict the whole run to these crop groups (e.g. winter_cereal maize). "
        "Filters the point sample before anything is fetched, and restricts the "
        "split universe with it, so the fractions are of the modelled population "
        "rather than of every Kulturart. Different from --per-crop: this narrows "
        "what one model is trained on, --per-crop trains one model per group",
    )
    parser.add_argument(
        "--cycle-bounds",
        action="store_true",
        help="Fetch each point over its crop's own cycle instead of a fixed 1 Mar - "
        "31 Oct season — the range `build_dataset.py collect --cycle` collected. "
        "Required to reuse that collection's cache for autumn-sown crops (24 %% of "
        "the sample), whose season bounds are a guaranteed cache miss against it, "
        "and the only way a winter cereal's autumn establishment reaches a window",
    )
    parser.add_argument(
        "--per-crop",
        action="store_true",
        help="Also fine-tune one model per crop group into <out-dir>/crop-<group>/, "
        "and score the routed ensemble against the global fine-tune on the same "
        "held-out windows. Maize and winter cereal have close to opposite phenology, "
        "so one set of weights has to carry both curve shapes; whether splitting the "
        "training data beats that is the question this measures",
    )
    parser.add_argument(
        "--skip-global",
        action="store_true",
        help="With --per-crop, do not train the global model — reuse the checkpoint "
        "already in --out-dir as the router's fallback. Only valid if one is there",
    )
    parser.add_argument(
        "--min-crop-train-windows",
        type=int,
        default=100,
        help="Crop groups with fewer training windows are skipped rather than "
        "trained on a handful of examples, and reported as skipped",
    )
    parser.add_argument(
        "--min-crop-val-windows",
        type=int,
        default=20,
        help="Same floor for the validation split that early stopping reads",
    )
    parser.add_argument(
        "--balance-targets",
        action="store_true",
        help="Divide each target's pinball loss by its context IQR, so a multi-target "
        "run weights them equally. Without it LAI and CIre (IQR ~1.8) dominate NDVI "
        "(~0.58) by a factor of three. No effect on a single-target run",
    )
    parser.add_argument("--out-dir", default="data/checkpoints/finetuned")
    parser.add_argument("--report", default="data/checkpoints/finetune_report.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    past_covariates = DEFAULT_PAST_COVARIATES
    if args.green_up_covariates:
        past_covariates = past_covariates + GREEN_UP_COVARIATES
    if args.radar_covariates:
        past_covariates = past_covariates + RADAR_COVARIATES
    future_covariates = DEFAULT_FUTURE_COVARIATES
    if args.crop_covariate:
        future_covariates = future_covariates + CROP_GROUP_COVARIATES

    spec = FeatureSpec(
        targets=tuple(args.targets),
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        freq=args.freq,
        context_length=args.context,
        horizon=args.horizon,
        min_context_length=args.min_context,
    )
    print(spec.describe())

    point_years = load_point_years(
        args.points,
        args.stratum,
        args.min_year,
        tuple(args.drop_years or ()),
        crop_groups=args.crop_groups,
    )
    print(f"{len(point_years)} sampled point-years (stratum={args.stratum!r})")
    if not point_years:
        print("nothing to collect — check --points/--stratum")
        return

    crop_by_point_year = (
        load_crop_by_point_year(args.points, args.stratum) if args.cycle_bounds else None
    )
    if crop_by_point_year is not None:
        print(
            f"fetching over crop cycles, not the calendar season ({len(crop_by_point_year)} known)"
        )

    windows = collect_point_year_windows(
        point_years,
        spec,
        stride=args.stride,
        green_up_focus_days=args.green_up_focus,
        progress_every=25,
        restrict_to_cycle=args.standing_crop_only,
        include_radar=args.radar_covariates,
        crop_by_point_year=crop_by_point_year,
    )
    print(f"{len(windows)} windows total")

    # The universe is every sampled point of the stratum, before any year or cycle
    # filter, so a point keeps its side of the split when the filters change.
    universe, _ = load_point_universe(args.points, args.stratum, args.crop_groups)
    train, val, test = split_by_point(
        windows,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
        universe=universe,
    )
    print(f"split: {len(train)} train / {len(val)} val / {len(test)} test windows (by point)")
    if not train or not val:
        print("train or val split is empty — widen the point sample or adjust the fractions")
        return

    # Printed for every run, not just --per-crop: it is the number that says whether
    # a per-crop model is even askable of this sample, and whether the global
    # fine-tune is quietly a winter-cereal model with a few other crops attached.
    print("\nwindows per crop group (train / val / test):")
    by_crop_train = group_windows_by_crop(train, include_unmapped=True)
    by_crop_val = group_windows_by_crop(val, include_unmapped=True)
    by_crop_test = group_windows_by_crop(test, include_unmapped=True)
    for group in sorted(set(by_crop_train) | set(by_crop_val) | set(by_crop_test)):
        print(
            f"  {group:<22} {len(by_crop_train.get(group, [])):>5}"
            f" / {len(by_crop_val.get(group, [])):>4}"
            f" / {len(by_crop_test.get(group, [])):>4}"
        )
    report_crop_counts = {
        group: {
            "train": len(by_crop_train.get(group, [])),
            "val": len(by_crop_val.get(group, [])),
            "test": len(by_crop_test.get(group, [])),
        }
        for group in sorted(set(by_crop_train) | set(by_crop_val) | set(by_crop_test))
    }

    config = FinetuneConfig(
        device=args.device,
        trainable_prefixes=HEAD_ONLY if args.freeze_trunk else None,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        keep_every_epoch=args.keep_epoch_checkpoints,
        balance_targets=args.balance_targets,
    )
    out_dir = Path(args.out_dir)
    report_dict: dict[str, object] = {
        "spec": spec.describe(),
        "config": dataclasses.asdict(config),
        "n_train_windows": len(train),
        "n_val_windows": len(val),
        "n_test_windows": len(test),
        "windows_per_crop": report_crop_counts,
    }

    # The global model is the router's fallback as well as a scored model in its own
    # right, so --skip-global still requires one to exist on disk.
    train_global = not args.skip_training and not (args.per_crop and args.skip_global)
    if train_global:
        print(f"\nfine-tuning (global) -> {out_dir}")
        report = finetune(train, val, config, out_dir)
        print(
            f"best epoch {report.best_epoch + 1}/{args.epochs}",
            f"best val loss {report.best_val_loss:.4f}",
        )
        print(f"train loss: {[round(v, 4) for v in report.train_loss]}")
        print(f"val loss:   {[round(v, 4) for v in report.val_loss]}")
        report_dict |= {
            "train_loss": report.train_loss,
            "val_loss": report.val_loss,
            "best_epoch": report.best_epoch,
            "best_val_loss": report.best_val_loss,
            "stopped_early": report.stopped_early,
        }
    else:
        if not (out_dir / CKPT_FILENAME).exists():
            print(f"no checkpoint in {out_dir} — drop --skip-training/--skip-global to train one")
            return
        print(f"\nre-scoring the existing global checkpoint in {out_dir}, not training")

    per_crop_report: PerCropReport | None = None
    if args.per_crop:
        if args.skip_training:
            print("\nre-scoring existing per-crop checkpoints, not training")
        else:
            print(f"\nfine-tuning one model per crop group -> {out_dir}/crop-*")
            per_crop_report = finetune_per_crop(
                train,
                val,
                config,
                out_dir,
                min_train_windows=args.min_crop_train_windows,
                min_val_windows=args.min_crop_val_windows,
            )
            for group, group_report in sorted(per_crop_report.trained.items()):
                print(
                    f"  {group:<22} best epoch {group_report.best_epoch + 1}"
                    f" val {group_report.best_val_loss:.4f}"
                    f"  ({group_report.n_train_windows} train / "
                    f"{group_report.n_val_windows} val)"
                )
            for group, reason in sorted(per_crop_report.skipped.items()):
                print(f"  {group:<22} skipped — {reason}")
            report_dict["per_crop"] = {
                "trained": {
                    group: dataclasses.asdict(r) for group, r in per_crop_report.trained.items()
                },
                "skipped": per_crop_report.skipped,
            }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if test:
        print(f"\nback-testing on {len(test)} held-out test windows (fine-tuned vs zero-shot):")
        finetuned = TiRexForecaster(checkpoint=str(out_dir))
        finetuned.name = "tirex2_finetuned"
        forecasters: list[object] = [TiRexForecaster(), finetuned]

        if args.per_crop:
            # Discovered by globbing rather than from `per_crop_report` or a fixed
            # group list: a --skip-training re-score then picks up exactly the
            # checkpoints a training run wrote, and `crop_group()` maps to the full
            # 15-group taxonomy, which is wider than the nine groups sampling draws.
            per_crop_models = {
                directory.name.removeprefix("crop-"): TiRexForecaster(checkpoint=str(directory))
                for directory in sorted(out_dir.glob("crop-*"))
                if (directory / CKPT_FILENAME).exists()
            }
            for group, model in per_crop_models.items():
                model.name = f"tirex2_{group}"
            if not per_crop_models:
                print(f"no per-crop checkpoints under {out_dir}/crop-* — skipping the routed model")
            else:
                covered, total, counts = routed_coverage(test, per_crop_models)
                print(
                    f"per-crop models: {sorted(per_crop_models)} — "
                    f"routing {covered}/{total} test windows to one of them, "
                    f"the rest to the global fine-tune"
                )
                print(f"  test windows by crop: {counts}")
                # Fallback is the global fine-tune, not zero-shot: that makes the
                # routed model a strict extension of it, so any difference between
                # the two rows below comes only from the groups that got own weights.
                forecasters.append(CropRoutedForecaster(per_crop_models, fallback=finetuned))
                report_dict["per_crop_routing"] = {
                    "models": sorted(per_crop_models),
                    "covered_test_windows": covered,
                    "total_test_windows": total,
                    "test_windows_by_crop": counts,
                }

        if args.bias_control:
            # Fitted on the training split only — the same windows the fine-tune saw,
            # and disjoint by point from the test windows both are scored on.
            print(f"fitting {args.bias_statistic} bias offsets on {len(train)} train windows")
            zero_shot = TiRexForecaster()
            offsets = fit_bias_offsets(zero_shot, train, statistic=args.bias_statistic)
            print(f"  offsets: { {k: round(v, 4) for k, v in offsets.items()} }")
            forecasters.append(BiasCorrected(zero_shot, offsets, name="tirex2_bias_corrected"))
            report_dict["bias_offsets"] = offsets
            report_dict["bias_statistic"] = args.bias_statistic

        results = backtest(test, forecasters)
        summary = summarise(results)
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        skill = skill_vs_baseline(summary)
        if not skill.empty:
            print("\nSkill vs last_value baseline (positive = better):")
            print(skill.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        # Named after --report, not a fixed filename: two runs writing different
        # reports into one directory used to overwrite each other's per-window
        # results silently, and the survivor looks like a complete run.
        results_path = report_path.with_name(f"{report_path.stem}_backtest.csv")
        results.to_csv(results_path, index=False)
        report_dict["backtest_windows_csv"] = str(results_path)
        report_dict["backtest_summary"] = summary.to_dict(orient="records")

    report_path.write_text(json.dumps(report_dict, indent=2, default=str))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
