"""Step 5: heat days, frost days and water balance from the weekly forecasts.

    uv run python scripts/subseasonal_impacts.py

The weekly forecasts of ``subseasonal_postprocess.py`` are densities on the
normal-score scale of the 100 climatological weeks the quintiles come from. Each of
those weeks also carries what a farmer counts: its days with TX >= 30 °C, its days with
TN < 0 °C, its climatic water balance (RR - Hargreaves ET0). Reweighting the 100 weeks
by p(z_i) / phi(z_i) - the forecast density over the climatological one at the week's
own normal score - turns the temperature forecast into a forecast of heat and frost
days, and the temperature and rain forecasts together (taken as independent) into one
of the water balance. Nothing is fitted beyond blend40's one weight per lead.

Arms, all reweighting the same 100 weeks:

    clim        equal weights
    trend40     N(f_trend40, 1) for temperature (the 40-year trend)
    ec46        N(f_ens, f_sd) - the bias-corrected EC46 alone
    blend40     w N(f_ens, f_sd) + (1 - w) N(reference, 1), w fitted on the other years
    blend40_rr  (water balance) the rain forecast only, temperature left at climatology

Counts are scored as RPS over 0 / 1-2 / 3-4 / 5-7 days a week (0 / 1-3 / 4-7 / 8-14 a
fortnight) and as the Brier score of "at least one day", on the rows where at least
10 % of the climatological weeks have such a day; the water balance as quintile RPS.
Skill is paired by init with a bootstrap, as everywhere in this PoC.

Writes docs/research/subseasonal/impacts.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from subseasonal_cases import FORTNIGHTS, WEEKS, forward

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast import subseasonal_calibration as sc

PERIODS = {**WEEKS, **FORTNIGHTS}
WEIGHTS = np.linspace(0.0, 1.0, 21)
#: count -> (observed column, threshold, True if the day counts at or above it)
COUNTS = {"hot": ("tx", 30.0, True), "frost": ("tn", 0.0, False)}
MIN_CLIMATE_SHARE = 0.1
SPREAD_FLOOR = 0.05


def loyo_weights(frame: pd.DataFrame, reference: np.ndarray) -> np.ndarray:
    """blend40's weight for each row, fitted on the other years (one per lead)."""
    obs = frame[[f"c{n}" for n in range(5)]].to_numpy(dtype=float)
    p_ens = sc.gaussian_probabilities(
        frame["f_ens_ecmwf"].to_numpy(dtype=float),
        np.maximum(frame["f_sd_ecmwf"].to_numpy(dtype=float), SPREAD_FLOOR),
    )
    p_ref = sc.gaussian_probabilities(reference, np.ones(len(frame)))
    table = np.stack([sc.rps_rows(w * p_ens + (1 - w) * p_ref, obs) for w in WEIGHTS], axis=1)
    years = frame["year"].to_numpy()
    out = np.empty(len(frame))
    for year in np.unique(years):
        out[years == year] = WEIGHTS[np.argmin(table[years != year].sum(axis=0))]
    return out


def forecasts(cases: pd.DataFrame) -> pd.DataFrame:
    """Temperature and rain forecast parameters side by side, per region, lead and init."""
    parts = []
    for (target, _), group in cases.groupby(["target", "lead"]):
        group = group.copy()
        group["ref"] = group["f_trend40"] if target == "tm" else 0.0
        group["w"] = loyo_weights(group, group["ref"].to_numpy(dtype=float))
        parts.append(group)
    both = pd.concat(parts)
    keys = ["region", "lead", "init"]
    params = ["f_ens_ecmwf", "f_sd_ecmwf", "w", "ref"]
    tm = both[both["target"] == "tm"][[*keys, "year", "season", "f_trend40", *params]]
    rr = both[both["target"] == "rr"][[*keys, *params]]
    return tm.merge(rr, on=keys, suffixes=("", "_rr"))


def ratio(z: np.ndarray, mean: float, sd: float, w: float = 1.0, ref: float = 0.0) -> np.ndarray:
    """Forecast density over the climatological one at the normal scores ``z``."""
    sd = max(sd, SPREAD_FLOOR)
    mixture = w * norm.pdf(z, mean, sd) + (1.0 - w) * norm.pdf(z, ref, 1.0)
    return np.asarray(mixture / norm.pdf(z), dtype=float)


def rps(p: np.ndarray, category: int) -> float:
    observed = np.zeros(len(p))
    observed[category] = 1.0
    return float(np.sum((np.cumsum(p) - np.cumsum(observed)) ** 2))


def scored_rows(obs: dict[str, pd.DataFrame], table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, frame in obs.items():
        daily = {
            name: ((frame[col] >= t) if above else (frame[col] < t))
            .astype(float)
            .where(frame[col].notna())
            for name, (col, t, above) in COUNTS.items()
        }
        for lead, (first, length) in PERIODS.items():
            sub = table[(table["region"] == region) & (table["lead"] == lead)]
            if sub.empty:
                continue
            tm = forward(frame["tm"], length, "mean")
            rr = forward(frame["rr"], length, "sum")
            cwb = forward(frame["cwb"], length, "sum")
            counts = {n: forward(s, length, "sum") for n, s in daily.items()}
            edges = [0.5, 2.5, 4.5] if length == 7 else [0.5, 3.5, 7.5]
            for r in sub.itertuples():
                start = pd.Timestamp(r.init) + pd.Timedelta(days=first)
                dates, _ = ss.climatology_dates(start)
                t, p, c = (s.reindex(dates).to_numpy(dtype=float) for s in (tm, rr, cwb))
                if not (np.isfinite(t).all() and np.isfinite(p).all()):
                    continue
                z_t, z_r = sc.pit_z(t, t), sc.pit_z(p, p)
                weights_t = {
                    "clim": np.ones(len(t)),
                    "trend40": ratio(z_t, r.f_trend40, 1.0),
                    "ec46": ratio(z_t, r.f_ens_ecmwf, r.f_sd_ecmwf),
                    "blend40": ratio(z_t, r.f_ens_ecmwf, r.f_sd_ecmwf, r.w, r.ref),
                }
                rain_ec46 = ratio(z_r, r.f_ens_ecmwf_rr, r.f_sd_ecmwf_rr)
                rain_blend = ratio(z_r, r.f_ens_ecmwf_rr, r.f_sd_ecmwf_rr, r.w_rr, 0.0)
                weights_c = {
                    "clim": weights_t["clim"],
                    "trend40": weights_t["trend40"],
                    "ec46": weights_t["ec46"] * rain_ec46,
                    "blend40": weights_t["blend40"] * rain_blend,
                    "blend40_rr": rain_blend,
                }
                base = {
                    "region": region,
                    "lead": lead,
                    "init": r.init,
                    "year": r.year,
                    "season": r.season,
                }
                for name, series in counts.items():
                    h = series.reindex(dates).to_numpy(dtype=float)
                    h_obs = series.get(start, np.nan)
                    share = float((h > 0).mean())
                    if not (np.isfinite(h).all() and np.isfinite(h_obs)):
                        continue
                    if share < MIN_CLIMATE_SHARE:
                        continue
                    category = np.digitize(h, edges)
                    observed = int(np.digitize([h_obs], edges)[0])
                    row = {**base, "quantity": name, "observed": h_obs, "climate_share": share}
                    for arm, wt in weights_t.items():
                        wt = wt / wt.sum()
                        p_cat = np.bincount(category, weights=wt, minlength=4)
                        row[f"rps_{arm}"] = rps(p_cat, observed)
                        row[f"bs_{arm}"] = (p_cat[1:].sum() - float(h_obs > 0)) ** 2
                        row[f"mean_{arm}"] = float(np.dot(wt, h))
                    rows.append(row)
                c_obs = cwb.get(start, np.nan)
                if not (np.isfinite(c).all() and np.isfinite(c_obs)):
                    continue
                q = ss.bounds(c)
                observed_c = ss.categorize(c_obs, q)
                if np.isnan(observed_c).any():
                    continue
                category_c = np.array([int(np.argmax(ss.categorize(x, q))) for x in c])
                row = {**base, "quantity": "cwb", "observed": c_obs}
                for arm, wt in weights_c.items():
                    p_cat = np.bincount(category_c, weights=wt / wt.sum(), minlength=5)
                    row[f"rps_{arm}"] = rps(p_cat, int(np.argmax(observed_c)))
                rows.append(row)
        print(region, len(rows), flush=True)
    return pd.DataFrame(rows)


def skill_table(rows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pairs = [
        ("trend40", "clim"),
        ("ec46", "clim"),
        ("blend40", "clim"),
        ("blend40", "trend40"),
        ("blend40", "ec46"),
        ("blend40", "blend40_rr"),
    ]
    out = []
    for (quantity, lead), group in rows.groupby(["quantity", "lead"]):
        for season in ("all", "JJA", "MAM"):
            g = group if season == "all" else group[group["season"] == season]
            for score in ("rps", "bs"):
                for arm, ref in pairs:
                    cols = [f"{score}_{arm}", f"{score}_{ref}"]
                    if g.empty or not set(cols) <= set(g.columns):
                        continue
                    per = g.dropna(subset=cols).groupby("init")[cols].sum()
                    if len(per) < 20:
                        continue
                    a, b = per[cols[0]].to_numpy(), per[cols[1]].to_numpy()
                    idx = rng.integers(0, len(a), size=(1000, len(a)))
                    boot = 1.0 - a[idx].sum(axis=1) / b[idx].sum(axis=1)
                    out.append(
                        {
                            "quantity": quantity,
                            "lead": lead,
                            "season": season,
                            "score": score,
                            "method": arm,
                            "reference": ref,
                            "n_inits": len(per),
                            "skill": 1.0 - a.sum() / b.sum(),
                            "lo": float(np.percentile(boot, 2.5)),
                            "hi": float(np.percentile(boot, 97.5)),
                        }
                    )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("data/subseasonal/cases_ext.pkl"))
    parser.add_argument("--obs-cache", type=Path, default=Path("data/subseasonal/obs.pkl"))
    parser.add_argument("--out", type=Path, default=Path("docs/research/subseasonal/impacts.csv"))
    args = parser.parse_args()

    obs = pd.read_pickle(args.obs_cache)
    missing = [r for r, f in obs.items() if not {"tx", "tn"} <= set(f.columns)]
    if missing:
        raise SystemExit(f"{args.obs_cache} has no TX/TN; delete it and rerun subseasonal_cases.py")
    cases = pd.read_pickle(args.cases)
    cases = cases[cases["region"].isin(list(ss.REGIONS))].dropna(subset=["f_ens_ecmwf"])
    cases["init"] = pd.to_datetime(cases["init"])
    rows = scored_rows({r: obs[r] for r in ss.REGIONS}, forecasts(cases))
    table = skill_table(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 200):
        for quantity, season in (("hot", "JJA"), ("hot", "all"), ("frost", "MAM"), ("cwb", "all")):
            show = table[
                (table["quantity"] == quantity)
                & (table["season"] == season)
                & (table["score"] == "rps")
            ].copy()
            show["cell"] = show.apply(lambda r: f"{r.skill:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]", axis=1)
            show["pair"] = show["method"] + "/" + show["reference"]
            print(f"\n{quantity} {season} RPSS")
            print(show.pivot(index="lead", columns="pair", values="cell").to_string())


if __name__ == "__main__":
    main()
