"""Step 2: post-processing trained on the EC46 reforecasts, scored on the real-time runs.

    uv run --extra train python scripts/subseasonal_reforecast_eval.py

Reads data/subseasonal/refc_cases.pkl (``subseasonal_reforecast_cases.py``) and, for
the paired references, data/subseasonal/cases_ext.pkl (``subseasonal_cases.py
--fortnights``). Every arm is scored on the real-time Thursday runs 2015-2025 only, the
same rows as ``ec46_cal`` and ``blend40``; what differs is what it is trained on:

    rf_gauss        EC46 against its reforecast M-climate as N(f_ens, f_sd), unfitted
    rf_blend_rt     rf_gauss mixed with the reference (as blend40), the weight fitted on
                    the other years' real-time runs
    rf_blend_hc     the same weight fitted on the hindcasts instead (20 x the cases)
    rf_emos_hc      N(a + b f_ens + c ref, exp(g0 + g1 log f_sd)) fitted on the hindcasts
                    per lead and season
    rf_emos_obs_hc  rf_emos_hc plus what the observations say at the start (persistence,
                    30 days' temperature and rain, 60 days' water balance)
    rf_gbm_hc       gradient boosting on the same predictors plus day of year (``--gbm``)

Training rows for a test year Y are every hindcast and real-time row whose verified year
is not Y (leave one year out, as every other arm in this PoC); ``--past-only`` keeps only
rows verified before Y, which is what an operational system would have had.

Writes docs/research/subseasonal/reforecast.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal_calibration as sc

WEIGHTS = np.linspace(0.0, 1.0, 21)
OBSERVED = ["f_persist", "f_tm30", "f_rr30", "f_cwb60"]
CLIP = 4.0
POINTS = [
    "Marchfeld",
    "Weinviertel",
    "Nordburgenland",
    "Südoststeiermark",
    "Traun-Enns-Platte",
    "Mostviertel",
    "Waldviertel",
    "Innviertel",
    "Klagenfurter Becken",
]


def reference(frame: pd.DataFrame) -> np.ndarray:
    """The better reference of blend40: the 40-year trend for temperature, none for rain."""
    return np.where(frame["target"] == "tm", frame["f_trend40"], 0.0).astype(float)


def observed_categories(frame: pd.DataFrame) -> np.ndarray:
    return frame[[f"c{n}" for n in range(5)]].to_numpy(dtype=float)


def mixture_table(frame: pd.DataFrame, mean: str, spread: str) -> np.ndarray:
    """RPS per row (n, len(WEIGHTS)) of w N(mean, spread) + (1 - w) N(reference, 1)."""
    obs = observed_categories(frame)
    p_ens = sc.gaussian_probabilities(
        frame[mean].to_numpy(dtype=float),
        np.maximum(frame[spread].to_numpy(dtype=float), 0.05),
    )
    p_ref = sc.gaussian_probabilities(reference(frame), np.ones(len(frame)))
    return np.stack([sc.rps_rows(w * p_ens + (1 - w) * p_ref, obs) for w in WEIGHTS], axis=1)


def design(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x = np.column_stack([frame[c].to_numpy(dtype=float) for c in columns])
    x = np.clip(np.nan_to_num(x, nan=0.0), -CLIP, CLIP)
    return np.column_stack([np.ones(len(frame)), x])


def spread_design(frame: pd.DataFrame, column: str) -> np.ndarray:
    s = np.log(np.clip(frame[column].to_numpy(dtype=float), 0.05, None))
    return np.column_stack([np.ones(len(frame)), np.nan_to_num(s, nan=0.0)])


def gbm_predict(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor  # extra `train`

    def features(f: pd.DataFrame) -> np.ndarray:
        angle = 2 * np.pi * f["doy"].to_numpy(dtype=float) / 365.25
        return np.column_stack([design(f, columns)[:, 1:], np.sin(angle), np.cos(angle)])

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=500,
        l2_regularization=1.0,
        random_state=0,
    )
    model.fit(features(train), train["z_obs"].to_numpy(dtype=float))
    return np.asarray(model.predict(features(test)), dtype=float)


def bootstrap(fc: np.ndarray, ref: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(fc), size=(1000, len(fc)))
    scores = 1.0 - fc[idx].sum(axis=1) / ref[idx].sum(axis=1)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("data/subseasonal/refc_cases.pkl"))
    parser.add_argument("--paired", type=Path, default=Path("data/subseasonal/cases_ext.pkl"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/research/subseasonal/reforecast.csv")
    )
    parser.add_argument("--past-only", action="store_true")
    parser.add_argument("--gbm", action="store_true")
    args = parser.parse_args()

    cases = pd.read_pickle(args.cases)
    cases = cases[cases["region"].isin(POINTS)].reset_index(drop=True)
    cases["init"] = pd.to_datetime(cases["init"])
    paired = pd.read_pickle(args.paired)
    paired = paired[paired["region"].isin(POINTS)].copy()
    paired["init"] = pd.to_datetime(paired["init"])
    # blend40 as subseasonal_postprocess.py scores it is rebuilt here from the paired
    # table's own f_ens (EC46 bias-corrected against the other years' real-time runs)
    keep = ["region", "target", "lead", "init", "f_ens_ecmwf", "f_sd_ecmwf", "rps_ec46_cal"]
    realtime_all = cases[cases["kind"] == "realtime"].merge(
        paired[keep], on=["region", "target", "lead", "init"], how="inner"
    )
    hindcasts = cases[cases["kind"] == "hindcast"]
    print(
        f"{len(realtime_all)} real-time rows (paired), {len(hindcasts)} hindcast rows, "
        f"real-time years {sorted(realtime_all['year'].unique())}",
        flush=True,
    )

    scored = []
    for (target, lead), rt in realtime_all.groupby(["target", "lead"]):
        rt = rt.reset_index(drop=True)
        hc = hindcasts[(hindcasts["target"] == target) & (hindcasts["lead"] == lead)]
        hc = hc.reset_index(drop=True)
        obs = observed_categories(rt)
        out = rt[["region", "target", "lead", "init", "year", "season"]].copy()
        for name in ["rps_clim", "rps_trend", "rps_trend40", "rps_ec46_cal"]:
            out[name] = rt[name]
        out["rps_rf_gauss"] = sc.rps_rows(
            sc.gaussian_probabilities(rt["f_ens"], np.maximum(rt["f_sd"], 0.05)), obs
        )
        rt_old = mixture_table(rt, "f_ens_ecmwf", "f_sd_ecmwf")
        rt_new = mixture_table(rt, "f_ens", "f_sd")
        hc_new = mixture_table(hc, "f_ens", "f_sd")
        arms = ["blend40", "rf_blend_rt", "rf_blend_hc", "rf_emos_hc", "rf_emos_obs_hc"]
        arms += ["rf_gbm_hc"] if args.gbm else []
        for arm in arms:
            out[f"rps_{arm}"] = np.nan
        ref_col = "f_trend40" if target == "tm" else None
        emos_cols = ["f_ens", *([ref_col] if ref_col else [])]
        for year in sorted(rt["year"].unique()):
            test = (rt["year"] == year).to_numpy()
            rt_train = ~test & ((rt["year"] < year).to_numpy() if args.past_only else True)
            hc_train = (hc["year"] != year).to_numpy()
            if args.past_only:
                hc_train &= (hc["year"] < year).to_numpy()
            rows = test.nonzero()[0]
            if rt_train.sum():
                for arm, table in (("blend40", rt_old), ("rf_blend_rt", rt_new)):
                    best = int(np.argmin(table[rt_train].sum(axis=0)))
                    out.loc[rows, f"rps_{arm}"] = table[rows, best]
            if hc_train.sum() < 200:
                continue
            best = int(np.argmin(hc_new[hc_train].sum(axis=0)))
            out.loc[rows, "rps_rf_blend_hc"] = rt_new[rows, best]
            for arm, columns in (
                ("rf_emos_hc", emos_cols),
                ("rf_emos_obs_hc", [*emos_cols, *OBSERVED]),
            ):
                for season in rt.loc[test, "season"].unique():
                    tr = hc[hc_train & (hc["season"] == season).to_numpy()]
                    te_mask = test & (rt["season"] == season).to_numpy()
                    te = rt[te_mask]
                    model = sc.GaussianRegression.fit(
                        design(tr, columns),
                        tr["z_obs"].to_numpy(dtype=float),
                        spread_design(tr, "f_sd"),
                        ridge=1.0,
                    )
                    mu, sigma = model.predict(design(te, columns), spread_design(te, "f_sd"))
                    out.loc[te_mask.nonzero()[0], f"rps_{arm}"] = sc.rps_rows(
                        sc.gaussian_probabilities(mu, sigma), obs[te_mask]
                    )
            if args.gbm:
                columns = [*emos_cols, "f_sd", *OBSERVED]
                train = hc[hc_train].reset_index(drop=True)
                mu = gbm_predict(train, rt[test], columns)
                # the spread from out-of-fold residuals: two halves split by year, so
                # the in-sample fit does not shrink it
                half = (train["year"] % 2 == 0).to_numpy()
                resid = np.empty(len(train))
                for part in (half, ~half):
                    resid[part] = train.loc[part, "z_obs"].to_numpy() - gbm_predict(
                        train[~part], train[part], columns
                    )
                sigma = np.full(len(mu), float(np.std(resid)))
                out.loc[rows, "rps_rf_gbm_hc"] = sc.rps_rows(
                    sc.gaussian_probabilities(mu, sigma), obs[test]
                )
        scored.append(out)
        print(f"{target} {lead}: {len(rt)} real-time, {len(hc)} hindcast rows", flush=True)

    scores = pd.concat(scored, ignore_index=True)
    arms = [c.removeprefix("rps_") for c in scores.columns if c.startswith("rps_")]
    arms.remove("clim")
    rng = np.random.default_rng(0)
    rows_out = []
    groups = [
        *scores.groupby(["target", "lead", "season"]),
        *(((t, ld, "all"), g) for (t, ld), g in scores.groupby(["target", "lead"])),
    ]
    for (target, lead, season), group in groups:
        for arm in arms:
            for ref in ("clim", "ec46_cal", "blend40"):
                if arm == ref:
                    continue
                both = group.dropna(subset=[f"rps_{arm}", f"rps_{ref}"])
                if both.empty:
                    continue
                per_init = both.groupby("init")[[f"rps_{arm}", f"rps_{ref}"]].sum()
                fc = per_init[f"rps_{arm}"].to_numpy()
                rf = per_init[f"rps_{ref}"].to_numpy()
                lo, hi = bootstrap(fc, rf, rng)
                rows_out.append(
                    {
                        "target": target,
                        "lead": lead,
                        "season": season,
                        "method": arm,
                        "reference": ref,
                        "n_inits": len(per_init),
                        "rpss": 1.0 - fc.sum() / rf.sum(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    table = pd.DataFrame(rows_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for ref in ("clim", "blend40"):
            for season in ("all", "JJA"):
                show = table[(table.season == season) & (table.reference == ref)]
                pivot = show.pivot_table(index=["target", "lead"], columns="method", values="rpss")
                print(f"\nRPSS vs {ref}, {season}\n" + pivot.round(3).to_string())


if __name__ == "__main__":
    main()
