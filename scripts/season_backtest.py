"""Forecast the rest of the season from fixed calendar dates, with and without covariates.

    uv run python scripts/season_backtest.py --sites data/wheat --years 2025 2026

Every previous evaluation slid a window over the season and averaged the result. That
answers "how well does the model do on a randomly chosen fortnight", which is not a
question anybody asks and which spends most of its windows outside the vegetation
period. This one asks the question that is actually posed in the field:

    standing here on 15 April, what does this stand do until the end of July?

and asks it again on 15 May and 15 June. The origin is fixed by the calendar, so the
horizon shortens as the season goes on — a forecast made in April has 3.5 months to
run and one made in June has six weeks. That is not a nuisance to be normalised away,
it is the comparison: it measures what the extra six weeks of observation buy.

The second axis is the covariate blocks. `--arms` scores the same windows under
several `FeatureSpec`s, from the target alone to everything we collect, so the answer
to "are the weather, soil and crop covariates worth anything" is a column in one
table rather than a sequence of runs that are not quite comparable. The baselines are
scored once and reused across arms, because a covariate a persistence forecast cannot
see cannot change its score.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology, SeasonalClimatology
from remote_sensing_crop_forecast.forecast.climatology import (
    ClimatologyResidual,
    with_climatology_covariate,
)
from remote_sensing_crop_forecast.forecast.evaluate import (
    backtest,
    load_crop_curves,
    load_origin_windows,
    paired_bootstrap,
)
from remote_sensing_crop_forecast.forecast.features import FeatureSpec
from remote_sensing_crop_forecast.forecast.season import (
    DEFAULT_HORIZON_END,
    DEFAULT_ORIGINS,
    build_arms,
)
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster
from remote_sensing_crop_forecast.sampling import SampleSite

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", default="data/wheat", help="DIR/sites.jsonl + DIR/series")
    parser.add_argument("--years", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument(
        "--snar-codes",
        nargs="+",
        default=["138"],
        help="Score only the site-years carrying these Kulturarten (138 = "
        "WINTERWEICHWEIZEN). A rotation site grows something else in its other years",
    )
    parser.add_argument("--targets", nargs="+", default=["lai"])
    parser.add_argument("--freq", default="5D")
    parser.add_argument(
        "--context",
        type=int,
        default=460,
        help="Context steps. At the 5-day default 460 steps is 6.3 years, so a "
        "forecast made in April 2026 sees back to the start of 2020 and one made in "
        "2025 sees the whole record, NaN-padded where it runs out",
    )
    parser.add_argument(
        "--min-observed",
        type=float,
        default=0.15,
        help="Share of the context's real (unpadded) steps that must be a cloud-free "
        "acquisition. A multi-year context spans every winter, when there are few, so "
        "the 0.4 default of a single-season window rejects most sites here",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["univariate", "calendar", "indices", "weather", "soil", "all"],
        help="Covariate configurations to score on identical windows",
    )
    parser.add_argument("--interpolate", action="store_true", default=True)
    parser.add_argument("--no-interpolate", dest="interpolate", action="store_false")
    parser.add_argument("--no-tirex", action="store_true", help="Baselines only — a dry run")
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        default=None,
        metavar="ARM=DIR",
        help="Also score a fine-tuned checkpoint for that arm, e.g. "
        "univariate=data/checkpoints/season-univariate. The fine-tuned model is "
        "scored on the same windows as its zero-shot twin and reported as a separate "
        "model, so the pair is directly comparable",
    )
    parser.add_argument(
        "--checkpoint-resid",
        nargs="+",
        default=None,
        metavar="ARM=DIR",
        help="A checkpoint trained with scripts/season_finetune.py --residual. Scored "
        "as `tirex2-ft-resid`: the climatology is subtracted before and added back "
        "after, exactly as in training",
    )
    parser.add_argument(
        "--split",
        default=None,
        metavar="FILE",
        help="split.json from scripts/season_finetune.py. Scores only the sites in "
        "--split-part, which is what makes a fine-tuned number honest: the head was "
        "trained on other fields",
    )
    parser.add_argument("--split-part", default="test", choices=("train", "val", "test"))
    parser.add_argument(
        "--climatology-years",
        type=int,
        nargs="+",
        default=[2020, 2021, 2023, 2024],
        help="Harvest years the climatology baselines are fitted on, from every site in "
        "--sites (also those outside --split-part: a field's own earlier seasons are "
        "known on the forecast date). Must not overlap --years",
    )
    parser.add_argument("--no-climatology", action="store_true")
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Also score TiRex-2 on the departure from the crop climatology "
        "(`tirex2-resid`): forecast target minus calendar curve, add the curve back",
    )
    parser.add_argument(
        "--climatology-covariate",
        action="store_true",
        help="Also score every arm with the climatology curve appended as a known-future "
        "covariate, as arm '<arm>+clim'",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", default="data/experiments/season")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    site_dir = Path(args.sites)
    sites = [SampleSite(**json.loads(line)) for line in (site_dir / "sites.jsonl").open()]
    all_sites = list(sites)
    if args.split:
        wanted = set(json.loads(Path(args.split).read_text())[args.split_part])
        sites = [site for site in sites if site.site_id in wanted]
        print(f"{args.split_part} split: {len(sites)} sites")
    arms = build_arms(list(args.arms))
    finetuned = dict(pair.split("=", 1) for pair in (args.checkpoint or []))
    finetuned_resid = dict(pair.split("=", 1) for pair in (args.checkpoint_resid or []))
    unknown = [arm for arm in (*finetuned, *finetuned_resid) if arm not in arms]
    if unknown:
        raise SystemExit(f"--checkpoint names arm(s) not in --arms: {unknown}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = FeatureSpec(
        targets=tuple(args.targets),
        past_covariates=(),
        future_covariates=(),
        freq=args.freq,
        context_length=args.context,
        horizon=1,  # overridden per origin by windows_at_origins
        interpolate_targets=args.interpolate,
        min_observed_fraction=args.min_observed,
    )

    eligible = sum(
        1
        for site in sites
        for year, snar in site.crop_by_year.items()
        if year in set(args.years) and snar in set(args.snar_codes)
    )
    print(f"{len(sites)} sites, {eligible} site-years of SNAR {args.snar_codes} in {args.years}")
    print(f"context {args.context} x {args.freq}, min_observed {args.min_observed}")
    print(f"origins {[label for label, _ in DEFAULT_ORIGINS]} -> {DEFAULT_HORIZON_END}\n")

    climatology = [] if args.no_climatology else _fit_climatology(args, site_dir, all_sites, base)

    frames: list[pd.DataFrame] = []
    forecaster = None if args.no_tirex else TiRexForecaster()
    # One loaded model per fine-tuned arm, not one per batch: `TiRexForecaster` loads
    # lazily, and reloading 82.5M parameters for every horizon bucket would dominate
    # the run.
    tuned = {
        arm: TiRexForecaster(checkpoint=path, name="tirex2-ft") for arm, path in finetuned.items()
    }

    for index, (name, (past, future)) in enumerate(arms.items()):
        spec = base.variant(past_covariates=past, future_covariates=future)
        windows = load_origin_windows(
            site_dir / "series",
            sites,
            spec,
            years=args.years,
            origins=DEFAULT_ORIGINS,
            horizon_end=DEFAULT_HORIZON_END,
            snar_codes=args.snar_codes,
        )
        if not windows:
            print(f"{name}: no windows — widen --years or lower --min-observed")
            return

        counts = pd.Series([w.label for w in windows]).value_counts().to_dict()
        # Printed against `eligible` rather than alone: the gap is the site-years the
        # observed-fraction gate threw out, and a run that silently kept a third of
        # the dataset would otherwise report a confident number about that third.
        scored = {(w.latitude, w.longitude, w.timestamps[w.context_length].year) for w in windows}
        kept = len(scored)
        print(
            f"{name}: {len(windows)} windows from {kept}/{eligible} site-years {counts}, "
            f"{len(past)} past / {len(future)} future"
        )

        # Grouped by origin *and* horizon length, because a batch is one
        # `prediction_length`. Two sites forecast from the same 15 April differ by a
        # step or two in how many 5-day steps reach 31 July — their grids start on
        # different dates — so the origin alone does not make a batch uniform. The
        # baselines see no covariates at all, so they are scored once, on the first
        # arm, and reused.
        models: list[object] = [] if forecaster is None else [forecaster]
        if name in tuned:
            models.append(tuned[name])
        if forecaster is not None and args.residual and climatology:
            models.append(ClimatologyResidual(forecaster, climatology[0]))
        if name in finetuned_resid:
            if not climatology:
                raise SystemExit("--checkpoint-resid needs the climatology; drop --no-climatology")
            tuned_resid = TiRexForecaster(checkpoint=finetuned_resid[name], name="tirex2-ft")
            models.append(ClimatologyResidual(tuned_resid, climatology[0]))

        variants = [(name, windows, models)]
        if args.climatology_covariate and climatology and forecaster is not None:
            # The same windows and the same model, with the crop calendar as one more
            # known-future row. A separate arm rather than a replacement, so the
            # paired table can say what the calendar curve added to this arm.
            variants.append(
                (
                    f"{name}+clim",
                    with_climatology_covariate(windows, climatology[0]),
                    [forecaster],
                )
            )

        for variant, variant_windows, variant_models in variants:
            first = index == 0 and variant == name
            scored_models = [*variant_models, *climatology] if first else variant_models
            for key in sorted({(w.label, w.horizon) for w in variant_windows}):
                subset = [w for w in variant_windows if (w.label, w.horizon) == key]
                results = backtest(
                    subset,
                    scored_models,
                    include_baselines=first,
                    batch_size=args.batch_size,
                )
                if results.empty:
                    continue
                results["arm"] = variant
                results.loc[~results["model"].str.startswith("tirex2"), "arm"] = "baseline"
                frames.append(results)

    if not frames:
        print("no results")
        return

    results = pd.concat(frames, ignore_index=True)
    raw_path = out_dir / "windows.csv"
    results.to_csv(raw_path, index=False)

    report = _summarise_by_origin(results)
    print("\nMean error per forecast date and covariate arm:")
    print(report.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    report.to_csv(out_dir / "summary.csv", index=False)

    print("\nGain over the univariate arm (positive = the covariates help):")
    gain = _gain_over_univariate(report)
    if gain.empty:
        print("  (needs the univariate arm — pass it in --arms)")
    else:
        print(gain.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        gain.to_csv(out_dir / "gain.csv", index=False)

    paired = _paired_comparisons(results)
    if not paired.empty:
        print(
            "\nPaired differences, MAE (positive = the first model is better), with a "
            "95 % bootstrap interval over site-years:"
        )
        print(paired.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        paired.to_csv(out_dir / "paired.csv", index=False)

    regimes = _summarise_by_regime(results)
    if not regimes.empty:
        print("\nBy regime — whether the declared crop was still standing at the origin:")
        print(regimes.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        regimes.to_csv(out_dir / "by_regime.csv", index=False)

    print(f"\nwrote {raw_path}, {out_dir / 'summary.csv'}")


def _summarise_by_origin(results: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast date, target, model and arm.

    `summarise` collapses across the origin, which is the one axis this experiment
    exists to separate: the April and June forecasts predict different lengths of
    different parts of the season, and their mean is a number about neither.
    """
    grouped = results.groupby(["label", "target", "model", "arm"]).agg(
        mae=("mae", "mean"),
        mae_median=("mae", "median"),
        rmse=("rmse", "mean"),
        mase=("mase", "mean"),
        crps=("crps", "mean"),
        coverage_80=("coverage_80", "mean"),
        n=("mae", "size"),
    )
    return grouped.sort_values(["target", "label", "mae"]).reset_index()


def _summarise_by_regime(results: pd.DataFrame) -> pd.DataFrame:
    """The same means, split by whether the crop was still standing at the origin.

    A June forecast on a field whose wheat was already off is a forecast of stubble,
    and stubble is flat and easy. Mixing the two would let a table say the June
    forecast is the accurate one when what it really says is that June contains more
    finished fields.
    """
    model = results[results["model"].str.startswith("tirex2")]
    if model.empty:
        return pd.DataFrame()
    grouped = model.groupby(["label", "target", "model", "arm", "regime"]).agg(
        mae=("mae", "mean"),
        crps=("crps", "mean"),
        n=("mae", "size"),
    )
    return grouped.sort_values(["target", "label", "regime", "mae"]).reset_index()


def _gain_over_univariate(report: pd.DataFrame) -> pd.DataFrame:
    """Percent MAE reduction of each arm against the model's own univariate arm.

    Against its own univariate arm, not against a baseline: the question here is
    what the covariates add to *this* model on *these* windows, and comparing to
    persistence instead would mix that up with what the model adds over persistence.
    """
    model = report[report["model"].str.startswith("tirex2")]
    rows = []
    for (label, target, name), group in model.groupby(["label", "target", "model"]):
        reference = group.loc[group["arm"] == "univariate", "mae"]
        if reference.empty or float(reference.iloc[0]) <= 0:
            continue
        base_mae = float(reference.iloc[0])
        for _, row in group.iterrows():
            if row["arm"] == "univariate":
                continue
            rows.append(
                {
                    "label": label,
                    "target": target,
                    "model": name,
                    "arm": row["arm"],
                    "mae": row["mae"],
                    "univariate_mae": base_mae,
                    "gain_pct": 100.0 * (base_mae - row["mae"]) / base_mae,
                    "n": row["n"],
                }
            )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    return frame.sort_values(["target", "label", "gain_pct"], ascending=[True, True, False])


def _fit_climatology(
    args: argparse.Namespace, site_dir: Path, sites: list[SampleSite], spec: FeatureSpec
) -> list[SeasonalClimatology | AnchoredClimatology]:
    """The two climatology baselines, fitted on seasons that are never scored.

    The timescale of the anchored one is chosen on forecasts made in the
    climatology's own seasons, so neither baseline has seen a scored season in
    any form.
    """
    overlap = set(args.climatology_years) & set(args.years)
    if overlap:
        raise SystemExit(f"--climatology-years overlaps the scored --years: {sorted(overlap)}")
    curves = load_crop_curves(
        site_dir / "series",
        sites,
        years=args.climatology_years,
        snar_codes=args.snar_codes,
        targets=args.targets,
    )
    climatology = SeasonalClimatology.fit(curves)
    fit_windows = load_origin_windows(
        site_dir / "series",
        sites,
        spec,
        years=args.climatology_years,
        origins=DEFAULT_ORIGINS,
        horizon_end=DEFAULT_HORIZON_END,
        snar_codes=args.snar_codes,
    )
    anchored = AnchoredClimatology.fit_timescale(climatology, fit_windows)
    print(
        f"climatology: {sum(len(c) for c in curves.values())} site-year curves from "
        f"{args.climatology_years}; anchored timescale {anchored.timescale_days:.0f} d "
        f"(chosen on {len(fit_windows)} windows from those years)\n"
    )
    return [climatology, anchored]


def _paired_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """Each comparison the report draws, as a paired difference with an interval.

    A table of means invites reading a 2 % gap as a finding. On 123 site-years per
    origin most of the gaps between arms are inside the noise, and saying which ones
    are not is the point of this table. Pairs on the window — same site, year and
    origin — so every comparison is between two forecasts of the same thing.

    Rows: every TiRex arm against `univariate` (what the arm adds) and against
    `calendar` (what the block adds beyond the calendar terms every arm carries),
    the fine-tuned model against its zero-shot twin, and the univariate model
    against the anchored climatology.
    """
    keys = ["lat", "lon", "label", "target", "origin"]
    indexed = results.set_index([*keys, "model", "arm"])["mae"]
    if indexed.index.duplicated().any():
        indexed = indexed.groupby(level=list(range(indexed.index.nlevels))).mean()

    def series(model: str, arm: str) -> pd.Series:
        try:
            picked = indexed.xs((model, arm), level=("model", "arm"))
        except KeyError:
            return pd.Series(dtype=float)
        return picked

    present = set(zip(results["model"], results["arm"], strict=True))
    comparisons: list[tuple[str, str, str, str]] = []
    for model, arm in sorted(present):
        if not model.startswith("tirex2"):
            continue
        for reference in ("univariate", "calendar"):
            if arm != reference and (model, reference) in present:
                comparisons.append((model, arm, model, reference))
        if arm.endswith("+clim") and (model, arm.removesuffix("+clim")) in present:
            comparisons.append((model, arm, model, arm.removesuffix("+clim")))
        if ("climatology_anchored", "baseline") in present and model != "tirex2":
            comparisons.append((model, arm, "climatology_anchored", "baseline"))
        if model != "tirex2" and ("tirex2", arm) in present:
            comparisons.append((model, arm, "tirex2", arm))
    for baseline in ("climatology_anchored", "context_mean"):
        if ("tirex2", "univariate") in present and (baseline, "baseline") in present:
            comparisons.append(("tirex2", "univariate", baseline, "baseline"))

    rows = []
    for model, arm, ref_model, ref_arm in comparisons:
        candidate, reference = series(model, arm), series(ref_model, ref_arm)
        joined = pd.concat([candidate, reference], axis=1, keys=["a", "b"]).dropna()
        if joined.empty:
            continue
        for (label, target), group in joined.groupby(level=["label", "target"]):
            mean, low, high = paired_bootstrap((group["b"] - group["a"]).to_numpy())
            reference_mae = float(group["b"].mean())
            rows.append(
                {
                    "label": label,
                    "target": target,
                    "model": f"{model}/{arm}",
                    "vs": f"{ref_model}/{ref_arm}",
                    "mae": float(group["a"].mean()),
                    "vs_mae": reference_mae,
                    "gain_pct": 100.0 * mean / reference_mae,
                    "ci_low_pct": 100.0 * low / reference_mae,
                    "ci_high_pct": 100.0 * high / reference_mae,
                    "n": len(group),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["target", "label", "vs", "gain_pct"])


if __name__ == "__main__":
    sys.exit(main())
