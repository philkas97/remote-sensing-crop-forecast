"""Fit and score post-processing of the sub-seasonal ensembles, leave one year out.

    uv run --extra s2s --extra train python scripts/subseasonal_postprocess.py

Reads data/subseasonal/cases.pkl (``scripts/subseasonal_cases.py``). For each target,
lead week and test year 2015-2025, every method is fitted on the *other* years, all
nine regions pooled, and scored on the test year (RPSS on quintiles). The fixed arms
come along from the case table, so every comparison is paired on the same rows.

Methods (normal-score space, ``subseasonal_calibration``; regressions per season):
    trend         reference: the trend-shifted climatology
    ec46_cal      reference: EC46 bias-corrected and spread-calibrated
    anchor        step 1: N(a + b f_trend + c f_ens, sigma) - the model's anomaly on
                  top of the trend, shrunk as far as the other years say it should be
    anchor_spread step 1 with log sigma linear in the ensemble's spread (EMOS)
    obs_only      trend + what the observations say at the start: last week, last
                  30 days' temperature and rain, 60 days' water balance (no model)
    linear        anchor + neighbourhood + every observed predictor, spread in sigma
    gbm           gradient boosting on the same predictors plus day of year, all
                  seasons pooled; sigma per season from out-of-fold residuals
    ens_gauss     EC46 as N(f_ens, f_sd): the members on the normal-score scale, unfitted
    blend         w ens_gauss + (1 - w) trend, w on a 0.05 grid per season (one number)
    blend_one     the same with one weight for the whole year
    blend40       blend_one against the better reference: the 40-year trend for
                  temperature (``f_trend40``), plain climatology for rain
    + with more than one model in the table (``subseasonal_cases.py --origins ..``):
    mme_gauss     equal-weight multi-model: mean of the models' f_ens, pooled spread
    mme_blend     mme_gauss mixed with the trend, one weight per season
    mme_blend40   mme_gauss mixed like blend40
    mme_mix       a weight per model and one for the blend40 reference, all fitted
                  together (a grid on the simplex, 0.1 apart for two models, else 0.2);
                  a model without the run hands its weight to the first one
    multi         linear with every model's f_ens/f_nb

Writes docs/research/subseasonal/postprocess.csv.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal_calibration as sc

CLIP = 4.0
BLEND_WEIGHTS = np.linspace(0.0, 1.0, 21)
OBSERVED = ["f_persist", "f_tm30", "f_rr30", "f_cwb60"]


def design(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Intercept plus predictors; a missing predictor is the climatological 0."""
    x = frame[columns].to_numpy(dtype=float) if columns else np.empty((len(frame), 0))
    x = np.clip(np.nan_to_num(x, nan=0.0), -CLIP, CLIP)
    return np.column_stack([np.ones(len(frame)), x])


def spread_design(frame: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if column is None:
        return None
    s = frame[column].to_numpy(dtype=float)
    s = np.log(np.clip(np.nan_to_num(s, nan=np.nanmedian(s)), 0.05, None))
    return np.column_stack([np.ones(len(frame)), s])


def linear_methods(origins: list[str]) -> dict[str, tuple[list[str], str | None]]:
    p = origins[0]
    methods: dict[str, tuple[list[str], str | None]] = {
        "anchor": (["f_trend", f"f_ens_{p}"], None),
        "anchor_spread": (["f_trend", f"f_ens_{p}"], f"f_sd_{p}"),
        "obs_only": (["f_trend", *OBSERVED], None),
        "linear": (["f_trend", f"f_ens_{p}", f"f_nb_{p}", *OBSERVED], f"f_sd_{p}"),
    }
    if len(origins) > 1:
        extra = [c for o in origins for c in (f"f_ens_{o}", f"f_nb_{o}")]
        methods["multi"] = (["f_trend", *extra, *OBSERVED], f"f_sd_{p}")
    return methods


def gbm_predict(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingRegressor  # extra `train`

    def features(f: pd.DataFrame) -> np.ndarray:
        angle = 2 * np.pi * f["doy"].to_numpy() / 365.25
        return np.column_stack([design(f, columns)[:, 1:], np.sin(angle), np.cos(angle)])

    def model() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.04,
            max_leaf_nodes=8,
            min_samples_leaf=200,
            l2_regularization=1.0,
            random_state=0,
        )

    # sigma from out-of-fold residuals by year, per season: training residuals of a
    # boosted model are too small to be trusted
    oof = np.full(len(train), np.nan)
    years = train["year"].to_numpy()
    for fold in np.array_split(np.unique(years), 5):
        inner = np.isin(years, fold)
        m = model().fit(features(train[~inner]), train["z_obs"].to_numpy()[~inner])
        oof[inner] = m.predict(features(train[inner]))
    resid = pd.Series(train["z_obs"].to_numpy() - oof).groupby(train["season"].to_numpy()).std()
    full = model().fit(features(train), train["z_obs"].to_numpy())
    mu = full.predict(features(test))
    sigma = test["season"].map(resid).to_numpy(dtype=float)
    return mu, sigma


def bootstrap(fc: np.ndarray, ref: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(fc), size=(1000, len(fc)))
    scores = 1.0 - fc[idx].sum(axis=1) / ref[idx].sum(axis=1)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("data/subseasonal/cases.pkl"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/research/subseasonal/postprocess.csv")
    )
    parser.add_argument("--no-gbm", action="store_true")
    parser.add_argument("--regions", nargs="+", help="only these regions (fit and score)")
    args = parser.parse_args()

    cases = pd.read_pickle(args.cases)
    if args.regions:
        cases = cases[cases["region"].isin(args.regions)].reset_index(drop=True)
    origins = [c.removeprefix("f_ens_") for c in cases.columns if c.startswith("f_ens_")]
    methods = linear_methods(origins)
    gbm_columns = methods.get("multi", methods["linear"])[0]

    scored = []
    for (target, lead), group in cases.groupby(["target", "lead"]):
        out = group[["region", "target", "lead", "init", "year", "season"]].copy()
        for name in ["rps_clim", "rps_trend", "rps_trend40", "rps_ec46", "rps_ec46_cal"]:
            out[name] = group[name]
        obs = group[[f"c{n}" for n in range(5)]].to_numpy()
        for name in [*methods, *([] if args.no_gbm else ["gbm"])]:
            out[f"rps_{name}"] = np.nan
        # EC46 as a normal distribution (members' mean and spread, nothing fitted), and
        # its mixture with a reference climatology: one weight per season ("blend") or
        # one for the whole year ("blend_one": fewer numbers, steadier). "blend40" mixes
        # with the better reference: the 40-year trend for temperature, for rain the
        # plain climatology (no trend beats every trend there)
        p = origins[0]
        p_ens = sc.gaussian_probabilities(
            group[f"f_ens_{p}"].to_numpy(), np.maximum(group[f"f_sd_{p}"].to_numpy(), 0.05)
        )
        ones = np.ones(len(group))
        p_trend = sc.gaussian_probabilities(group["f_trend"].to_numpy(), ones)
        reference40 = group["f_trend40"].to_numpy() if target == "tm" else np.zeros(len(group))
        p_ref40 = sc.gaussian_probabilities(reference40, ones)
        out["rps_ens_gauss"] = sc.rps_rows(p_ens, obs)
        mixtures = {
            "blend": (p_ens, p_trend, "season"),
            "blend_one": (p_ens, p_trend, "one"),
            "blend40": (p_ens, p_ref40, "one"),
        }
        if len(origins) > 1:
            # Equal-weight multi-model ensemble: the models' corrected means averaged,
            # their spreads pooled with the spread between them. A model without that
            # run or lead week (ECCC before 2016, NCEP and ECCC past day 39) just drops
            # out of the average.
            means = group[[f"f_ens_{o}" for o in origins]].to_numpy()
            sds = group[[f"f_sd_{o}" for o in origins]].to_numpy()
            mu = np.nanmean(means, axis=1)
            within = np.nanmean(sds**2, axis=1)
            between = np.nan_to_num(np.nanvar(means, axis=1))
            p_mme = sc.gaussian_probabilities(mu, np.maximum(np.sqrt(within + between), 0.05))
            out["rps_mme_gauss"] = sc.rps_rows(p_mme, obs)
            mixtures["mme_blend"] = (p_mme, p_trend, "season")
            mixtures["mme_blend40"] = (p_mme, p_ref40, "one")
        tables = {
            name: (
                np.stack([sc.rps_rows(w * pm + (1 - w) * pr, obs) for w in BLEND_WEIGHTS], axis=1),
                key,
            )
            for name, (pm, pr, key) in mixtures.items()
        }
        if len(origins) > 1:
            step = 0.1 if len(origins) == 2 else 0.2
            grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 2)
            combos = [w for w in product(grid, repeat=len(origins)) if sum(w) <= 1.0 + 1e-9]
            p_models = [p_ens]
            for o in origins[1:]:
                p_o = sc.gaussian_probabilities(
                    group[f"f_ens_{o}"].to_numpy(),
                    np.maximum(group[f"f_sd_{o}"].to_numpy(), 0.05),
                )
                missing = ~np.isfinite(p_o).all(axis=1)
                p_models.append(np.where(missing[:, None], p_ens, p_o))
            mix_table = np.stack(
                [
                    sc.rps_rows(
                        sum(wi * pm for wi, pm in zip(w, p_models, strict=True))
                        + (1.0 - sum(w)) * p_ref40,
                        obs,
                    )
                    for w in combos
                ],
                axis=1,
            )
            tables["mme_mix"] = (mix_table, "one")
        for name in tables:
            out[f"rps_{name}"] = np.nan
        for year in sorted(group["year"].unique()):
            test_mask = (group["year"] == year).to_numpy()
            train, test = group[~test_mask], group[test_mask]
            for name, (table, key) in tables.items():
                cells = ["all"] if key == "one" else list(test["season"].unique())
                for cell in cells:
                    inside = (
                        np.ones(len(group), bool)
                        if cell == "all"
                        else (group["season"] == cell).to_numpy()
                    )
                    rows = (test_mask & inside).nonzero()[0]
                    best = int(np.argmin(table[~test_mask & inside].sum(axis=0)))
                    out.iloc[rows, out.columns.get_loc(f"rps_{name}")] = table[rows, best]
            for name, (columns, spread) in methods.items():
                for season in test["season"].unique():
                    tr, te = train[train.season == season], test[test.season == season]
                    model = sc.GaussianRegression.fit(
                        design(tr, columns), tr["z_obs"].to_numpy(), spread_design(tr, spread)
                    )
                    mu, sigma = model.predict(design(te, columns), spread_design(te, spread))
                    probs = sc.gaussian_probabilities(mu, sigma)
                    rows = test_mask.nonzero()[0][(test.season == season).to_numpy()]
                    out.iloc[rows, out.columns.get_loc(f"rps_{name}")] = sc.rps_rows(
                        probs, obs[rows]
                    )
            if not args.no_gbm:
                mu, sigma = gbm_predict(train, test, gbm_columns)
                probs = sc.gaussian_probabilities(mu, sigma)
                rows = test_mask.nonzero()[0]
                out.iloc[rows, out.columns.get_loc("rps_gbm")] = sc.rps_rows(probs, obs[rows])
        scored.append(out)
        print(f"{target} lead {lead} done", flush=True)

    scores = pd.concat(scored, ignore_index=True)
    arms = [c.removeprefix("rps_") for c in scores.columns if c.startswith("rps_")]
    arms.remove("clim")
    rng = np.random.default_rng(0)
    rows = []
    groups = [
        *scores.groupby(["target", "lead", "season"]),
        *(((t, ld, "all"), g) for (t, ld), g in scores.groupby(["target", "lead"])),
    ]
    for (target, lead, season), group in groups:
        per_init = group.groupby("init")[[f"rps_{a}" for a in ["clim", *arms]]].sum()
        for arm in arms:
            for reference in ("clim", "trend", "ec46_cal", "blend40"):
                if arm == reference:
                    continue
                fc = per_init[f"rps_{arm}"].to_numpy()
                ref = per_init[f"rps_{reference}"].to_numpy()
                lo, hi = bootstrap(fc, ref, rng)
                rows.append(
                    {
                        "target": target,
                        "lead": lead,
                        "season": season,
                        "method": arm,
                        "reference": reference,
                        "n_inits": len(per_init),
                        "n": len(group),
                        "rpss": 1.0 - fc.sum() / ref.sum(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for reference in ("clim", "ec46_cal"):
            for season in ("all", "JJA"):
                show = table[(table.season == season) & (table.reference == reference)]
                pivot = show.pivot_table(index=["target", "lead"], columns="method", values="rpss")
                print(f"\nRPSS vs {reference}, {season}\n" + pivot.round(3).to_string())


if __name__ == "__main__":
    main()
