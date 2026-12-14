"""v3 practical T3: a band that holds, chosen on the fit seasons only.

    nice -n 10 uv run --extra train --extra forecast python \
        scripts/experiments/v3_band.py rows --device mps          # TiRex-2, ~2 h on MPS
    uv run --extra train python scripts/experiments/v3_band.py choose
    uv run --extra train python scripts/experiments/v3_band.py score

The base is v2's shipped fit (`crop_season_extra/scored_model.json`), scored on every
grid origin (T2: refitting the trees on all origins failed ADR-0014). Only the band
changes; the median stays v2's.

``rows`` stores, per horizon step, what a band needs: the anchored fan, the
correction and the truth.

* **Fit seasons 2019-2023, every grid origin.** Each season is forecast with
  climatologies fitted without it (as `crop_backtest._out_of_fold`), and its
  correction comes from trees fitted, like v2's, on the *named* origins of the other
  fit seasons. So every step's correction is what v2 would have said on a season it
  never saw.
* **Test seasons 2024-2026, every grid origin**, forecast by v2's scored model
  exactly as `CropSeasonForecaster` does (its profiles, its correction).

``choose`` (fit seasons only): every candidate band method (`CANDIDATES`: per crop,
per crop and lead bucket, each also split at the median; all fitted on every grid
origin, plus v2's own method, per crop on the named origins) is fitted on four fit
seasons and scored on the fifth, in turn. The rule, fixed before the run: the method
with the most crops (with at least 50 held-out forecasts) whose band holds 75-85 % of
the truths wins; ties go to the lower pooled CRPS.

``score`` (test seasons, once): the chosen method fitted on all fit-season steps
against v2's band, paired per window with the bootstrap over field-seasons, on all
origins and on the old (named) origins; band coverage per crop with the 50-forecast
threshold (`evaluate.band_coverage`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))  # scripts/: crop_backtest

DATASETS = [
    "data/sites",
    "data/wheat",
    "data/extra_legume",
    "data/extra_oilseed",
    "data/extra_root_crop",
    "data/extra_spring_cereal",
]
OUT = Path("data/experiments/v3_band")
FIT_YEARS = [2019, 2020, 2021, 2022, 2023]
TEST_YEARS = [2024, 2025, 2026]
V2_MODEL = Path("data/experiments/crop_season_extra/scored_model.json")
BATCH = 16


def rows(args: argparse.Namespace) -> None:
    import crop_backtest as cb

    from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology
    from remote_sensing_crop_forecast.forecast.correction import SITE_COVARIATES
    from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.forecast.season_model import (
        CropProfile,
        CropSeasonModel,
        correction_features,
    )
    from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

    datasets = [(Path(d) / "series", cb._sites(Path(d))) for d in args.sites]
    spec = FeatureSpec(
        targets=("lai",),
        past_covariates=SITE_COVARIATES,
        future_covariates=(),
        freq="5D",
        context_length=460,
        horizon=1,
        interpolate_targets=True,
        min_observed_fraction=0.15,
    )
    tirex = TiRexForecaster(device=args.device)
    out_dir = Path(args.out)
    curves = cb._CurveCache(datasets, "lai")
    out_dir.mkdir(parents=True, exist_ok=True)

    def store(name: str, out: dict[str, list[np.ndarray]], meta: list[dict[str, object]]) -> None:
        stacked = {
            k: np.vstack(v) if k in ("rows", "fan") else np.concatenate(v)
            for k, v in out.items()
            if v
        }
        np.savez(out_dir / f"{name}.npz", **stacked)
        pd.DataFrame(meta).to_csv(out_dir / f"{name}_windows.csv", index=False)
        print(f"wrote {out_dir / name}.npz ({len(stacked['truth'])} steps, {len(meta)} windows)")

    def record(
        out: dict[str, list[np.ndarray]],
        meta: list[dict[str, object]],
        window: object,
        key: str,
        fan: np.ndarray,
    ) -> None:
        w = window
        n, h = w.context_length, w.horizon  # type: ignore[attr-defined]
        stamps = w.timestamps  # type: ignore[attr-defined]
        index = len(meta)
        meta.append(
            {
                "window": index,
                "crop_key": key,
                "label": w.label,  # type: ignore[attr-defined]
                "lat": w.latitude,  # type: ignore[attr-defined]
                "lon": w.longitude,  # type: ignore[attr-defined]
                "origin": stamps[n].date(),
                "horizon_steps": h,
            }
        )
        out["truth"].append(np.asarray(w.target_horizon[0], dtype=float))  # type: ignore[attr-defined]
        out["fan"].append(fan[0].T)
        out["window"].append(np.full(h, index))
        out["crop"].append(np.full(h, key))
        out["lead"].append((stamps[n : n + h] - stamps[n - 1]).days.to_numpy(dtype=float))
        out["season"].append(np.full(h, int(stamps[n].year)))

    fit_windows = {}
    test_windows = {}
    for key in args.crops or CROP_CALENDARS:
        if len(curves.get(key, FIT_YEARS)) < 8:
            continue
        calendar = CROP_CALENDARS[key]
        fit_windows[key] = cb._windows(datasets, calendar, FIT_YEARS, spec, True)
        test_windows[key] = cb._windows(datasets, calendar, TEST_YEARS, spec, True)
        print(f"{key}: {len(fit_windows[key])} fit / {len(test_windows[key])} test", flush=True)

    if not (out_dir / "fit.npz").exists():
        out: dict[str, list[np.ndarray]] = {
            k: [] for k in ("rows", "truth", "fan", "window", "crop", "lead", "season")
        }
        meta: list[dict[str, object]] = []
        for held in FIT_YEARS:
            climatologies = curves.climatologies([y for y in FIT_YEARS if y != held])
            for key, ws in fit_windows.items():
                held_ws = [w for w in ws if cb._season(w) == held]
                if key not in climatologies or not held_ws:
                    continue
                anchored = AnchoredClimatology.fit_timescale(
                    climatologies[key], [w for w in ws if cb._season(w) != held]
                )
                profile = CropProfile(key, climatologies[key], anchored.timescale_days)
                for horizon in sorted({w.horizon for w in held_ws}):
                    group = [w for w in held_ws if w.horizon == horizon]
                    for start in range(0, len(group), BATCH):
                        chunk = group[start : start + BATCH]
                        fans = [anchored.predict(w) for w in chunk]
                        feats = correction_features(profile, chunk, tirex, climatologies, fans)
                        for w, fan, block in zip(chunk, fans, feats, strict=True):
                            record(out, meta, w, key, fan)
                            out["rows"].append(block)
            print(f"  fit {held} done, {sum(len(t) for t in out['truth'])} steps", flush=True)
        store("fit", out, meta)

    model = CropSeasonModel.load(args.model)
    climatologies = model.climatologies()
    out = {k: [] for k in ("truth", "fan", "shift", "window", "crop", "lead", "season")}
    meta = []
    for key, ws in test_windows.items():
        profile = model.profiles.get(key)
        ensemble = model.correction_for(key)
        if profile is None or ensemble is None:
            continue
        anchored = AnchoredClimatology(profile.climatology, profile.timescale_days)
        for horizon in sorted({w.horizon for w in ws}):
            group = [w for w in ws if w.horizon == horizon]
            for start in range(0, len(group), BATCH):
                chunk = group[start : start + BATCH]
                fans = [anchored.predict(w) for w in chunk]
                feats = correction_features(profile, chunk, tirex, climatologies, fans)
                for w, fan, block in zip(chunk, fans, feats, strict=True):
                    record(out, meta, w, key, fan)
                    out["shift"].append(ensemble.predict(block))
        print(f"  test {key} done, {sum(len(t) for t in out['truth'])} steps", flush=True)
    store("test", out, meta)


#: Candidate band methods: name -> (fitted on every grid origin, per lead, split).
CANDIDATES: dict[str, tuple[bool, bool, bool]] = {
    "v2_per_crop_named": (False, False, False),
    "per_crop": (True, False, False),
    "per_crop_lead": (True, True, False),
    "per_crop_split": (True, False, True),
    "per_crop_lead_split": (True, True, True),
}


def _load(out_dir: Path, name: str) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    from remote_sensing_crop_forecast.forecast.dataset import is_named_origin

    data = dict(np.load(out_dir / f"{name}.npz"))
    meta = pd.read_csv(out_dir / f"{name}_windows.csv")
    meta["named"] = meta["label"].map(is_named_origin)
    data["named"] = meta["named"].to_numpy()[data["window"]]
    return data, meta


def _fit_scales(data: dict[str, np.ndarray], shift: np.ndarray, rows: np.ndarray, method: str):
    from remote_sensing_crop_forecast.forecast.correction import fit_band_scales

    every, per_lead, split = CANDIDATES[method]
    use = rows if every else rows & data["named"]
    return fit_band_scales(
        data["crop"][use],
        data["truth"][use],
        data["fan"][use],
        shift[use],
        leads=data["lead"][use] if per_lead else None,
        split=split,
    )


def _scored(
    data: dict[str, np.ndarray],
    meta: pd.DataFrame,
    shift: np.ndarray,
    scales: dict,
    rows: np.ndarray | None = None,
) -> pd.DataFrame:
    """Score rows (one per window, as `score_forecaster`) for the steps in `rows`,
    with `scales` applied as `CropSeasonForecaster` does (floored at zero)."""
    from remote_sensing_crop_forecast.forecast.correction import (
        apply_correction,
        step_band_scale,
    )
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX, QUANTILE_LEVELS

    rows = np.ones(len(data["truth"]), dtype=bool) if rows is None else rows
    index = np.flatnonzero(rows)
    fan = np.full((len(QUANTILE_LEVELS), index.size), np.nan)
    for crop in np.unique(data["crop"][index]):
        mine = index[data["crop"][index] == crop]
        at = np.searchsorted(index, mine)
        scale = step_band_scale(scales.get(str(crop), 1.0), data["lead"][mine])
        fan[:, at] = apply_correction(data["fan"][mine].T, shift[mine], scale)
    fan = np.maximum(fan, 0.0)
    truth = data["truth"][index]
    valid = np.isfinite(truth)
    error = truth[None, :] - fan
    levels = QUANTILE_LEVELS[:, None]
    pinball = np.maximum(levels * error, (levels - 1.0) * error).mean(axis=0)
    steps = pd.DataFrame(
        {
            "window": data["window"][index],
            "valid": valid,
            "abs": np.where(valid, np.abs(error[MEDIAN_INDEX]), 0.0),
            "crps": np.where(valid, 2.0 * pinball, 0.0),
            "inside": valid & (truth >= fan[0]) & (truth <= fan[-1]),
        }
    )
    per = steps.groupby("window").sum()
    per = per[per["valid"] > 0]
    out = meta.set_index("window").loc[per.index].reset_index()
    out["n_scored"] = per["valid"].to_numpy()
    out["mae"] = per["abs"].to_numpy() / out["n_scored"]
    out["crps"] = per["crps"].to_numpy() / out["n_scored"]
    out["coverage_80"] = per["inside"].to_numpy() / out["n_scored"]
    out["season"] = pd.to_datetime(out["origin"]).dt.year
    return out


def _oof_shift(data: dict[str, np.ndarray]) -> np.ndarray:
    """v2's correction for every fit-season step, from trees fitted like v2's (named
    origins, `TREE_PARAMS`) on the other fit seasons."""
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    target = data["truth"] - data["fan"][:, MEDIAN_INDEX]
    shift = np.full(len(target), np.nan)
    for season in np.unique(data["season"]):
        held = data["season"] == season
        train = ~held & data["named"]
        trees = TreeEnsemble.fit(data["rows"][train], target[train])
        shift[held] = trees.predict(data["rows"][held])
        print(f"  trees without {season}: {train.sum()} rows", flush=True)
    return shift


def _summary(scored: pd.DataFrame, name: str) -> dict[str, object]:
    from remote_sensing_crop_forecast.forecast.evaluate import band_coverage

    table = band_coverage(scored)
    judged = table[table["judged"]]
    return {
        "method": name,
        "crops_judged": len(judged),
        "crops_holding": int(judged["holds"].sum()),
        "worst_gap": float((judged["coverage"] - 0.8).abs().max()),
        "coverage": float((scored["coverage_80"] * scored["n_scored"]).sum())
        / float(scored["n_scored"].sum()),
        "crps": float(scored["crps"].mean()),
        "mae": float(scored["mae"].mean()),
    }


def choose(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    data, meta = _load(out_dir, "fit")
    shift_path = out_dir / "fit_shift.npy"
    if shift_path.exists():
        shift = np.load(shift_path)
    else:
        shift = _oof_shift(data)
        np.save(shift_path, shift)
    summaries = []
    per_crop = []
    for method in CANDIDATES:
        frames = []
        for season in FIT_YEARS:
            held = data["season"] == season
            if not held.any():
                continue
            scales = _fit_scales(data, shift, ~held, method)
            frames.append(_scored(data, meta, shift, scales, held))
        scored = pd.concat(frames, ignore_index=True)
        scored.to_csv(out_dir / f"choose_{method}.csv", index=False)
        summaries.append(_summary(scored, method))
        named = scored[scored["named"]]
        summaries[-1]["coverage_named"] = float(
            (named["coverage_80"] * named["n_scored"]).sum() / named["n_scored"].sum()
        )
        from remote_sensing_crop_forecast.forecast.evaluate import band_coverage

        per_crop.append(band_coverage(scored).assign(method=method))
        print(summaries[-1], flush=True)
    table = pd.DataFrame(summaries)
    table = table.sort_values(["crops_holding", "crps"], ascending=[False, True])
    table.to_csv(out_dir / "choose_summary.csv", index=False)
    crops = pd.concat(per_crop).pivot(index="crop_key", columns="method", values="coverage")
    crops["forecasts"] = per_crop[0].set_index("crop_key")["forecasts"]
    crops.to_csv(out_dir / "choose_per_crop.csv")
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n" + crops.to_string(float_format=lambda v: f"{v:.3f}"))
    chosen = str(table.iloc[0]["method"])
    (out_dir / "chosen.txt").write_text(chosen + "\n")
    print(f"\nchosen on the fit seasons: {chosen}")


def score(args: argparse.Namespace) -> None:
    import json

    from remote_sensing_crop_forecast.forecast.evaluate import band_coverage, paired_comparison
    from remote_sensing_crop_forecast.forecast.season_model import CropSeasonModel

    out_dir = Path(args.out)
    chosen = args.method or (out_dir / "chosen.txt").read_text().strip()
    fit, _ = _load(out_dir, "fit")
    fit_shift = np.load(out_dir / "fit_shift.npy")
    scales = _fit_scales(fit, fit_shift, np.ones(len(fit["truth"]), dtype=bool), chosen)
    (out_dir / "scales.json").write_text(json.dumps({"method": chosen, "scales": scales}))
    print(f"{chosen} on all fit-season steps: {scales}")

    test, meta = _load(out_dir, "test")
    v2_scales = CropSeasonModel.load(args.model).band_scales
    main = _scored(test, meta, test["shift"], v2_scales)
    dev = _scored(test, meta, test["shift"], scales)
    main.to_csv(out_dir / "test_v2.csv", index=False)
    dev.to_csv(out_dir / "test_chosen.csv", index=False)
    for name, a, b in (("all", main, dev), ("named", main[main["named"]], dev[dev["named"]])):
        paired = paired_comparison(a, b)
        paired.to_csv(out_dir / f"compare_{name}.csv", index=False)
        cover = band_coverage(a).merge(
            band_coverage(b), on=["crop_key", "forecasts", "truths", "judged"], suffixes=("_v2", "")
        )
        cover.to_csv(out_dir / f"coverage_{name}.csv", index=False)
        print(f"\n{chosen} vs v2's band, {name} origins")
        columns = ["group", "n", "crps_gain_pct", "crps_lo", "crps_hi", "cov80_main", "cov80_dev"]
        print(paired[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(cover.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        for label, frame in (("v2", a), (chosen, b)):
            print(f"  {label}: pooled {_summary(frame, label)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_rows = sub.add_parser("rows")
    p_rows.add_argument("--sites", nargs="+", default=DATASETS)
    p_rows.add_argument("--device", default="cpu")
    p_rows.add_argument("--model", default=str(V2_MODEL))
    p_rows.add_argument("--crops", nargs="*", default=None, help="a subset, for a smoke run")
    parser.add_argument("--out", default=str(OUT), help="where the rows and results go")
    sub.add_parser("choose")
    p_score = sub.add_parser("score")
    p_score.add_argument("--model", default=str(V2_MODEL))
    p_score.add_argument("--method", default="", help="default: the one `choose` wrote")
    args = parser.parse_args()
    {"rows": rows, "choose": choose, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
