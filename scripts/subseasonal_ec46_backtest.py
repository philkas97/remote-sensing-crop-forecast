"""Score EC46 as issued (ECMWF S2S archive) against SPARTACUS, the AI Weather Quest way.

    uv run --extra s2s python scripts/s2s_fetch.py                 # once, needs a token
    uv run --extra s2s python scripts/subseasonal_ec46_backtest.py

Every Thursday run 2015-2025 found under data/s2s/, at the nine regions of
``subseasonal.REGIONS`` (nearest 1.5 degree cell), lead weeks 1-6. Paired on the same
weeks with the keyless references of ``scripts/subseasonal_backtest.py``.

Methods
    climatology   the 100 SPARTACUS samples of the 20 previous years (RPSS ~ 0)
    trend         the same, carried along the annual-mean trend (``annual_slope``)
    ec46_raw      the members as they come: a 1.5 degree model's climate, bias and all
    ec46          members moved to the observed climate. The model's and the
                  observations' climatological means come from the *other years'*
                  runs within +-21 days of the same date (leave one year out), so a
                  season never corrects itself. Temperature shifts, rain scales.
    ec46_cal      temperature: ec46 with the members' spread widened until it matches
                  the other years' errors; rain: the SPARTACUS climatology scaled to
                  the corrected ensemble mean (``scale_climatology``)

Writes docs/research/subseasonal/ec46.csv.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from remote_sensing_crop_forecast import subseasonal as ss
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.models import EnsembleDaily, PointQuery
from remote_sensing_crop_forecast.sources.s2s import load_daily_cached
from remote_sensing_crop_forecast.sources.weather import GeoSphereSource

#: target -> (S2S group, weekly operation, multiplicative correction)
TARGETS = {"tm": ("t2m", "mean", False), "rr": ("tp", "sum", True)}
METHODS = ("climatology", "trend", "ec46_raw", "ec46", "ec46_cal")
CLIM_WINDOW_DAYS = 21


def spartacus(source: GeoSphereSource, lat: float, lon: float) -> pd.DataFrame:
    end = date.today() - timedelta(days=2)
    query = PointQuery(lat=lat, lon=lon, start=date(1994, 1, 1), end=end)
    series = source.fetch_daily(query, parameters=["TM", "RR"])
    index = pd.DatetimeIndex([t.replace(tzinfo=None) for t in series.timestamps]).normalize()
    data = {k.lower(): pd.to_numeric(v, errors="coerce") for k, v in series.variables.items()}
    return pd.DataFrame(data, index=index)


def point_runs(files: list[EnsembleDaily], lat: float, lon: float) -> dict[date, np.ndarray]:
    """Init date -> (members, 46 days) at the cell nearest the point."""
    out: dict[date, np.ndarray] = {}
    for f in files:
        i, j = ss.nearest_cell(f.latitude, f.longitude, lat, lon)
        for k, init in enumerate(f.inits):
            if init.weekday() == 3:
                out[init] = f.values[k, :, :, i, j]
    return out


def bootstrap(
    fc: np.ndarray, clim: np.ndarray, rng: np.random.Generator, n: int = 1000
) -> tuple[float, float]:
    idx = rng.integers(0, len(fc), size=(n, len(fc)))
    scores = 1.0 - fc[idx].sum(axis=1) / clim[idx].sum(axis=1)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/research/subseasonal/ec46.csv"))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2025, 12, 31))
    args = parser.parse_args()

    root = Path(settings.s2s_dir) / "ecmwf"
    files = {
        g: [load_daily_cached(p, g) for p in sorted((root / g).glob("*.grib"))]
        for g, _, _ in TARGETS.values()
    }
    if not all(files.values()):
        raise SystemExit(f"No S2S files under {root}; run scripts/s2s_fetch.py first (ADR-0009).")
    print({g: sum(len(f.inits) for f in fs) for g, fs in files.items()}, "runs loaded", flush=True)

    records = []
    with GeoSphereSource() as source:
        for region, (lat, lon) in ss.REGIONS.items():
            t0 = time.time()
            frame = spartacus(source, lat, lon)
            for target, (group, operation, multiplicative) in TARGETS.items():
                weeks = ss.weekly(frame[target], operation).rename(target)
                runs = point_runs(files[group], lat, lon)
                inits = [d for d in sorted(runs) if d <= args.last]
                init_ts = pd.DatetimeIndex(inits)
                years = init_ts.year.to_numpy()
                doy = init_ts.dayofyear.to_numpy()
                for lead in ss.LEAD_WEEKS:
                    ens = [ss.member_weeks(runs[d], lead, operation) for d in inits]
                    means = np.array([e.mean() for e in ens])
                    spread = np.array([e.var(ddof=1) for e in ens])
                    starts = [ss.week_start(pd.Timestamp(d), lead) for d in inits]
                    obs = np.array([weeks.get(s, np.nan) for s in starts], dtype=float)
                    for k, d in enumerate(inits):
                        start = starts[k]
                        if not np.isfinite(obs[k]) or not np.isfinite(means[k]):
                            continue
                        gap = np.abs(doy - doy[k])
                        near = (np.minimum(gap, 365 - gap) <= CLIM_WINDOW_DAYS) & (
                            years != years[k]
                        )
                        near &= np.isfinite(obs) & np.isfinite(means)
                        if near.sum() < 20:
                            continue
                        model_mean, obs_mean = float(means[near].mean()), float(obs[near].mean())
                        raw, cyears = ss.climatology(weeks, start)
                        if not np.isfinite(raw).all():
                            continue
                        q = ss.bounds(raw)
                        observed = ss.categorize(obs[k], q)
                        if np.isnan(observed).any():
                            continue
                        shifted = ss.trend_samples(
                            raw, cyears, start.year, ss.annual_slope(weeks, start.year)
                        )
                        corrected = ss.bias_corrected(ens[k], model_mean, obs_mean, multiplicative)
                        if multiplicative:
                            shifted = np.clip(shifted, 0.0, None)
                            ratio = obs_mean / model_mean if model_mean > 0 else 1.0
                            calibrated = ss.scale_climatology(raw, means[k] * ratio - raw.mean())
                        else:
                            errors = obs[near] - (means[near] - model_mean + obs_mean)
                            inflation = float(
                                np.sqrt(np.mean(errors**2) / max(np.mean(spread[near]), 1e-9))
                            )
                            calibrated = ss.bias_corrected(
                                ens[k],
                                model_mean,
                                obs_mean,
                                False,
                                float(np.clip(inflation, 0.5, 3.0)),
                            )
                        probs = {
                            "climatology": ss.probabilities(raw, q),
                            "trend": ss.probabilities(shifted, q),
                            "ec46_raw": ss.probabilities(ens[k], q),
                            "ec46": ss.probabilities(corrected, q),
                            "ec46_cal": ss.probabilities(calibrated, q),
                        }
                        row = {
                            "region": region,
                            "target": target,
                            "lead": lead,
                            "init": d,
                            "season": ss.SEASONS[start.month],
                            "clim": ss.rps(ss.UNIFORM, observed),
                        }
                        row.update({m: ss.rps(p, observed) for m, p in probs.items()})
                        records.append(row)
            print(f"{region}: {time.time() - t0:.0f} s", flush=True)

    scores = pd.DataFrame(records)
    rng = np.random.default_rng(0)
    rows = []
    groups = [
        *scores.groupby(["target", "lead", "season"]),
        *(((t, ld, "all"), g) for (t, ld), g in scores.groupby(["target", "lead"])),
    ]
    for (target, lead, season), group in groups:
        per_init = group.groupby("init")[["clim", *METHODS]].sum()
        # Every arm against the uniform forecast, and the best EC46 arm paired against
        # the trend reference: the gain a weather model has to show over what the
        # observations alone already know.
        pairs = [(m, m, "clim") for m in METHODS] + [("ec46_cal_vs_trend", "ec46_cal", "trend")]
        for name, method, reference in pairs:
            fc, ref = per_init[method].to_numpy(), per_init[reference].to_numpy()
            lo, hi = bootstrap(fc, ref, rng)
            rows.append(
                {
                    "target": target,
                    "lead": lead,
                    "season": season,
                    "method": name,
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
    with pd.option_context("display.width", 160):
        for season in ("all", "JJA"):
            show = table[table.season == season].pivot_table(
                index=["target", "lead"], columns="method", values="rpss"
            )
            print(f"\n{season}\n" + show.round(3).to_string())


if __name__ == "__main__":
    main()
