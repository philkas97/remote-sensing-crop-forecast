"""v2, step 1: what would knowing the weather of the horizon be worth?

    uv run --extra train --extra forecast python \
        scripts/experiments/v2_weather_oracle.py rows --device mps
    uv run python scripts/experiments/v2_weather_oracle.py score

The ceiling for any weather outlook (docs/research/seasonal-weather.md): the season
forecaster's correction is refitted with the weather that actually happened between
the forecast date and each horizon step. If that buys little, no forecast of it can
buy more; if it buys a lot, the sub-seasonal outlook (blend40, EC46 weeks 1-6) is the
next arm, as the same features shrunk towards their climatology.

``rows`` builds the correction's rows for every season, each forecast with
climatologies fitted without it (as `crop_backtest._out_of_fold` does, over fit and
test seasons alike), and stores them with each step's site, forecast date and step
date. TiRex-2 runs here, once (~30 min on MPS). ``score`` is CPU and minutes: it adds
horizon-weather features from the site series and refits the trees season by season.

Arms, each a tree ensemble cross-fitted by season (a season never trains its own rows):

* ``base``     the shipped feature set
* ``clim``     + what the horizon's weather usually is at this site and date (mean of
               the site's other years): controls for the features merely encoding place
               and calendar
* ``oracle``   + the weather that happened, as departures from that climatology
* ``oracle_wk``  the oracle cut at six weeks after the forecast date, climatology after:
               the most an EC46-range outlook could give
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))  # scripts/: crop_backtest
sys.path.insert(0, str(Path(__file__).parent))

DATASETS = [
    "data/sites",
    "data/wheat",
]
OUT = Path("data/experiments/v2_oracle")
YEARS = [2019, 2020, 2021, 2023, 2024, 2025, 2026]
#: Horizon weather, summed (or last value) from the day after the forecast date to the step.
WEATHER = ("gdd", "geosphere_RR", "geosphere_TX", "water_deficit_mm")
OUTLOOK_DAYS = 42


def rows(args: argparse.Namespace) -> None:
    import crop_backtest as cb

    from remote_sensing_crop_forecast.forecast.baselines import AnchoredClimatology
    from remote_sensing_crop_forecast.forecast.correction import SITE_COVARIATES
    from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS
    from remote_sensing_crop_forecast.forecast.features import FeatureSpec
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX
    from remote_sensing_crop_forecast.forecast.season_model import (
        CropProfile,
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
    curves = cb._CurveCache(datasets, "lai")
    windows = {}
    for key in CROP_CALENDARS:
        if len(curves.get(key, YEARS)) < 8:
            continue
        windows[key] = cb._windows(datasets, CROP_CALENDARS[key], YEARS, spec)
        print(f"{key}: {len(windows[key])} windows", flush=True)

    out: dict[str, list[np.ndarray]] = {
        k: [] for k in ("rows", "target", "season", "crop", "fan", "lat", "lon", "origin", "step")
    }
    for held in YEARS:
        rest = [y for y in YEARS if y != held]
        climatologies = curves.climatologies(rest)
        for key, ws in windows.items():
            held_ws = [w for w in ws if cb._season(w) == held]
            if key not in climatologies or not held_ws:
                continue
            anchored = AnchoredClimatology.fit_timescale(
                climatologies[key], [w for w in ws if cb._season(w) != held]
            )
            profile = CropProfile(key, climatologies[key], anchored.timescale_days)
            for horizon in sorted({w.horizon for w in held_ws}):
                group = [w for w in held_ws if w.horizon == horizon]
                for start in range(0, len(group), 16):
                    chunk = group[start : start + 16]
                    fans = [anchored.predict(w) for w in chunk]
                    feats = correction_features(profile, chunk, tirex, climatologies, fans)
                    for w, fan, block in zip(chunk, fans, feats, strict=True):
                        n, h = w.context_length, w.horizon
                        out["rows"].append(block)
                        out["target"].append(w.target_horizon[0] - fan[0, MEDIAN_INDEX])
                        out["season"].append(np.full(h, held))
                        out["crop"].append(np.full(h, key))
                        out["fan"].append(fan[0].T)
                        out["lat"].append(np.full(h, w.latitude))
                        out["lon"].append(np.full(h, w.longitude))
                        out["origin"].append(np.full(h, w.timestamps[n - 1].value))
                        steps = w.timestamps[n : n + h].as_unit("ns")
                        out["step"].append(np.asarray(steps.asi8))
        print(f"{held} done, {sum(len(t) for t in out['target'])} steps", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "rows.npz",
        **{k: np.vstack(v) if k in ("rows", "fan") else np.concatenate(v) for k, v in out.items()},
    )
    print(f"wrote {OUT / 'rows.npz'}")


def _site_weather(sites_dirs: list[str]) -> dict[tuple[float, float], pd.DataFrame]:
    """Each site's 5-day weather, keyed by rounded (lat, lon)."""
    out = {}
    for d in sites_dirs:
        for line in (Path(d) / "sites.jsonl").open():
            site = json.loads(line)
            path = Path(d) / "series" / f"{site['site_id']}.csv.gz"
            if not path.exists():
                continue
            # older series lack the water balance: a missing column stays NaN
            frame = pd.read_csv(path, usecols=lambda c: c in ("date", *WEATHER))
            frame = frame.set_index(pd.to_datetime(frame.pop("date"))).reindex(columns=WEATHER)
            out[(round(site["lat"], 4), round(site["lon"], 4))] = frame
    return out


def _horizon_weather(
    frame: pd.DataFrame, origin: pd.Timestamp, steps: np.ndarray, cut_days: int | None
) -> np.ndarray:
    """(len(steps), 4): sums of gdd and rain, mean TX, last deficit, origin < date <= step."""
    after = frame[frame.index > origin]
    out = np.full((len(steps), len(WEATHER)), np.nan)
    for i, step in enumerate(pd.to_datetime(steps, unit="ns")):
        end = step if cut_days is None else min(step, origin + pd.Timedelta(days=cut_days))
        part = after[after.index <= end]
        if part.empty:
            continue
        out[i] = (
            part["gdd"].sum(),
            part["geosphere_RR"].sum(),
            part["geosphere_TX"].mean(),
            part["water_deficit_mm"].iloc[-1],
        )
    return out


def _ns(values: np.ndarray) -> np.ndarray:
    """Epoch integers as nanoseconds: pandas 3 indexes may be in microseconds."""
    values = np.asarray(values, dtype=np.int64)
    return values * 1000 if np.abs(values).max() < 10**17 else values


def _weather_features(data: np.lib.npyio.NpzFile, sites_dirs: list[str]) -> dict[str, np.ndarray]:
    """Observed, climatological and outlook-range horizon weather for every row."""
    weather = _site_weather(sites_dirs)
    n = len(data["target"])
    obs, clim, obs_wk, clim_wk = (np.full((n, len(WEATHER)), np.nan) for _ in range(4))
    origins, all_steps = _ns(data["origin"]), _ns(data["step"])
    keys = np.stack([data["lat"].round(4), data["lon"].round(4), origins], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    for idx in groups:
        start = idx[0]
        frame = weather.get((round(float(keys[start, 0]), 4), round(float(keys[start, 1]), 4)))
        if frame is None:
            continue
        origin = pd.Timestamp(int(origins[start]))
        steps = all_steps[idx]
        obs[idx] = _horizon_weather(frame, origin, steps, None)
        obs_wk_now = _horizon_weather(frame, origin, steps, OUTLOOK_DAYS)
        other = []
        other_wk = []
        for year in YEARS:
            shift = pd.DateOffset(years=year - origin.year)
            if year == origin.year:
                continue
            o = origin + shift
            s = (pd.to_datetime(steps, unit="ns") + shift).as_unit("ns").asi8
            if o > frame.index[-1]:
                continue
            other.append(_horizon_weather(frame, o, s, None))
            other_wk.append(_horizon_weather(frame, o, s, OUTLOOK_DAYS))
        if other:
            clim[idx] = np.nanmean(other, axis=0)
            # beyond six weeks the outlook knows nothing: climatology for the rest
            clim_wk[idx] = np.nanmean(other_wk, axis=0)
            obs_wk[idx] = obs_wk_now + (clim[idx] - clim_wk[idx])
            obs_wk[idx, 2] = np.where(np.isfinite(obs_wk_now[:, 2]), obs_wk_now[:, 2], clim[idx, 2])
            obs_wk[idx, 3] = obs_wk_now[:, 3]
    return {"obs": obs, "clim": clim, "obs_wk": obs_wk}


def score(args: argparse.Namespace) -> None:
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    data = np.load(OUT / "rows.npz")
    cache = OUT / "weather.npz"
    if cache.exists():
        w = dict(np.load(cache))
    else:
        w = _weather_features(data, args.sites)
        np.savez_compressed(cache, **w)
    base = data["rows"]
    arms = {
        "base": base,
        "clim": np.hstack([base, w["clim"]]),
        "oracle": np.hstack([base, w["clim"], w["obs"] - w["clim"]]),
        "oracle_wk": np.hstack([base, w["clim"], w["obs_wk"] - w["clim"]]),
    }
    target, seasons, crops = data["target"], data["season"], data["crop"]
    ok = np.isfinite(target)
    truth = target + data["fan"][:, MEDIAN_INDEX]
    errors = {"anchored": np.abs(truth - data["fan"][:, MEDIAN_INDEX])}
    for name, x in arms.items():
        pred = np.full(len(target), np.nan)
        for season in np.unique(seasons):
            held = seasons == season
            fit = ~held & ok
            pred[held] = TreeEnsemble.fit(x[fit], target[fit]).predict(x[held])
        errors[name] = np.abs(truth - (data["fan"][:, MEDIAN_INDEX] + pred))
        print(f"{name} done", flush=True)
    frame = pd.DataFrame(
        {
            "season": seasons,
            "crop": crops,
            "lead": (_ns(data["step"]) - _ns(data["origin"])) / 86_400e9,
            "site": [f"{a:.4f},{b:.4f}" for a, b in zip(data["lat"], data["lon"], strict=True)],
            **{f"ae_{k}": v for k, v in errors.items()},
        }
    )[ok]
    frame.to_csv(OUT / "errors.csv.gz", index=False)
    _report(frame)


def _report(frame: pd.DataFrame, n_boot: int = 1000) -> None:
    """MAE per arm, and the gain over `base` with a bootstrap over site-seasons."""
    rng = np.random.default_rng(0)
    frame = frame.assign(unit=frame["site"] + "/" + frame["season"].astype(str))
    frame["band"] = pd.cut(frame["lead"], [0, 42, 84, 400], labels=["<=6 wk", "6-12 wk", ">12 wk"])
    arms = [c[3:] for c in frame.columns if c.startswith("ae_")]
    rows = []
    for label, part in [("all", frame), *list(frame.groupby("band", observed=True))]:
        units = part.groupby("unit")[[f"ae_{a}" for a in arms]].agg(["sum", "count"])
        for arm in arms:
            if arm == "base":
                continue
            s_arm = units[(f"ae_{arm}", "sum")].to_numpy()
            s_base = units[("ae_base", "sum")].to_numpy()
            draws = rng.integers(0, len(units), (n_boot, len(units)))
            gain = 1 - s_arm[draws].sum(1) / s_base[draws].sum(1)
            rows.append(
                {
                    "horizon": str(label),
                    "arm": arm,
                    "n_steps": len(part),
                    "mae": part[f"ae_{arm}"].mean(),
                    "mae_base": part["ae_base"].mean(),
                    "gain_pct": 100 * (1 - s_arm.sum() / s_base.sum()),
                    "lo": 100 * np.quantile(gain, 0.025),
                    "hi": 100 * np.quantile(gain, 0.975),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "ae_oracle" not in frame:
        return
    by_crop = frame.groupby("crop")[[f"ae_{a}" for a in arms]].mean()
    by_crop["oracle_gain_pct"] = 100 * (1 - by_crop["ae_oracle"] / by_crop["ae_base"])
    print(by_crop.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--device", default="cpu")
    for p in (r, sub.add_parser("score")):
        p.add_argument("--sites", nargs="+", default=DATASETS)
    args = parser.parse_args()
    {"rows": rows, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
