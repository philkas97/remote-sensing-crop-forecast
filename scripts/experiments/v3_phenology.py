"""v3, first try: does a crop-development model help the season forecaster?

    uv run python scripts/experiments/v3_phenology.py        # needs v2_weather_oracle.py rows first

A Wang-Engel phenology model (Wang & Engel 1998, Agric. Syst. 58: the daily
development rate is r_max * f(T) * f(photoperiod) * f(vernalisation), each a response
with cardinal values) is run per site from the season start to the forecast date on
the site's own SPARTACUS temperature. What the trees get, all known on the forecast
date (no horizon weather — that is v2's oracle):

* ``dev_origin``   development units reached by the forecast date
* ``dev_anom``     the same minus this site's mean over its other years on that date:
                   how far ahead or behind the crop is in its development
* ``vern_origin``  vernalisation fulfilled (0-1), winter crops only
* ``daylen``       day length at each horizon step (deterministic, drives long-day crops)
* ``dev_ahead``    development the site's climatology adds from the forecast date to
                   each step, with the photoperiod of those dates

Arms, cross-fitted by season on the oracle's rows: ``base`` against ``pheno``, and the
control ``gdd_anom`` (only the plain growing-degree-day anomaly at the forecast date),
which says whether the model adds anything beyond "warmer than usual".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))  # scripts/: crop_backtest
sys.path.insert(0, str(Path(__file__).parent))

import v2_weather_oracle as v2

#: Cardinal temperatures for development (Tmin, Topt, Tmax), degC. Wheat from Wang &
#: Engel (1998); the others from crop-model defaults (APSIM/WOFOST/CERES base and
#: optimum temperatures), rounded: a first try, not a calibration.
CARDINAL: dict[str, tuple[float, float, float]] = {
    "winter_wheat": (0.0, 27.5, 40.0),
    "winter_barley": (0.0, 26.0, 38.0),
    "winter_rye_triticale": (0.0, 26.0, 38.0),
    "winter_rapeseed": (0.0, 25.0, 35.0),
    "spring_cereal": (0.0, 27.0, 38.0),
    "grain_maize": (8.0, 30.0, 42.0),
    "silage_maize": (8.0, 30.0, 42.0),
    "soybean": (7.0, 30.0, 40.0),
    "sunflower_pumpkin": (6.0, 28.0, 40.0),
    "sugar_beet": (3.0, 25.0, 35.0),
    "potato": (2.0, 22.0, 32.0),
    "pulses": (1.0, 25.0, 35.0),
    "grassland_forage": (3.0, 25.0, 35.0),
}
#: Long-day crops whose development speeds up with day length (Wang-Engel f(P)).
LONG_DAY = {
    "winter_wheat",
    "winter_barley",
    "winter_rye_triticale",
    "winter_rapeseed",
    "spring_cereal",
    "pulses",
}
WINTER = {"winter_wheat", "winter_barley", "winter_rye_triticale", "winter_rapeseed"}
#: Vernalisation cardinal temperatures (Wang & Engel 1998, winter wheat) and the
#: vernalisation days at which half the requirement is met (saturating at ~50).
VERN = (-1.3, 4.9, 15.7)
VERN_HALF = 22.5
PHOTO_OMEGA = 0.225  # f(P) = 1 - exp(-omega * (P - P_crit)), P_crit = 0 h
STEP_DAYS = 5


def beta(t: np.ndarray, tmin: float, topt: float, tmax: float) -> np.ndarray:
    """Wang-Engel temperature response, 0 outside (tmin, tmax), 1 at topt."""
    alpha = np.log(2.0) / np.log((tmax - tmin) / (topt - tmin))
    x = np.clip(t - tmin, 0.0, None)
    r = (2 * x**alpha * (topt - tmin) ** alpha - x ** (2 * alpha)) / (topt - tmin) ** (2 * alpha)
    return np.where((t > tmin) & (t < tmax), np.clip(r, 0.0, 1.0), 0.0)


def day_length(lat: float, doy: np.ndarray) -> np.ndarray:
    """Hours of daylight including civil twilight (sun 6 degrees below the horizon)."""
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    phi = np.radians(lat)
    cos_h = (np.sin(np.radians(-6.0)) - np.sin(phi) * np.sin(decl)) / (np.cos(phi) * np.cos(decl))
    return 24.0 / np.pi * np.arccos(np.clip(cos_h, -1.0, 1.0))


def development(frame: pd.DataFrame, crop: str, lat: float, start: pd.Timestamp) -> pd.DataFrame:
    """Cumulative development units and vernalisation from `start`, per 5-day row.

    Daily temperature is approximated by the row's TN/TM/TX (5-day means): the
    response is averaged over the three, which keeps some of the curvature a mean
    temperature alone would lose.
    """
    part = frame[frame.index >= start]
    tn, tm, tx = (part[c].to_numpy(float) for c in ("geosphere_TN", "geosphere_TM", "geosphere_TX"))
    f_t = np.nanmean([beta(t, *CARDINAL[crop]) for t in (tn, tm, tx)], axis=0)
    doy = part.index.dayofyear.to_numpy()
    f_p = np.ones_like(f_t)
    if crop in LONG_DAY:
        f_p = np.clip(1 - np.exp(-PHOTO_OMEGA * day_length(lat, doy)), 0.0, 1.0)
    f_v = np.ones_like(f_t)
    vern = np.full_like(f_t, np.nan)
    if crop in WINTER:
        vd = np.cumsum(np.nan_to_num(beta(tm, *VERN)) * STEP_DAYS)
        vern = vd**5 / (VERN_HALF**5 + vd**5)
        f_v = vern
    rate = np.nan_to_num(f_t * f_p * f_v) * STEP_DAYS
    return pd.DataFrame({"dev": np.cumsum(rate), "vern": vern}, index=part.index)


def _season_start(crop: str, origin: pd.Timestamp) -> pd.Timestamp:
    if crop in WINTER:
        return pd.Timestamp(origin.year - 1, 10, 1)
    return pd.Timestamp(origin.year, 3, 1)


def _at(dev: pd.DataFrame, when: pd.Timestamp, column: str = "dev") -> float:
    before = dev[dev.index <= when]
    return float(before[column].iloc[-1]) if len(before) else float("nan")


def features(data: dict[str, np.ndarray]) -> np.ndarray:
    weather = _site_temperature()
    n = len(data["target"])
    out = np.full((n, 6), np.nan)  # dev_origin, dev_anom, vern, daylen, dev_ahead, gdd_anom
    origins, steps_all = v2._ns(data["origin"]), v2._ns(data["step"])
    keys = np.stack([data["lat"].round(4), data["lon"].round(4), origins], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1):
        i0 = idx[0]
        lat, lon = float(keys[i0, 0]), float(keys[i0, 1])
        frame = weather.get((round(lat, 4), round(lon, 4)))
        crop = str(data["crop"][i0])
        if frame is None or crop not in CARDINAL:
            continue
        origin = pd.Timestamp(int(origins[i0]))
        steps = pd.to_datetime(steps_all[idx], unit="ns")
        dev = development(frame, crop, lat, _season_start(crop, origin))
        now = _at(dev, origin)
        gdd_now = frame.loc[_season_start(crop, origin) : origin, "gdd"].sum()
        others, gdd_others, ahead = [], [], []
        for year in v2.YEARS:
            if year == origin.year:
                continue
            shift = pd.DateOffset(years=year - origin.year)
            o = origin + shift
            if (
                o + pd.Timedelta(days=200) > frame.index[-1]
                or o - pd.Timedelta(days=200) < frame.index[0]
            ):
                continue
            d = development(frame, crop, lat, _season_start(crop, o))
            others.append(_at(d, o))
            gdd_others.append(frame.loc[_season_start(crop, o) : o, "gdd"].sum())
            ahead.append([_at(d, s + shift) - _at(d, o) for s in steps])
        out[idx, 0] = now
        out[idx, 2] = _at(dev, origin, "vern")
        out[idx, 3] = day_length(lat, steps.dayofyear.to_numpy())
        if others:
            out[idx, 1] = now - np.nanmean(others)
            out[idx, 4] = np.nanmean(ahead, axis=0)
            out[idx, 5] = gdd_now - np.nanmean(gdd_others)
    return out


def _site_temperature() -> dict[tuple[float, float], pd.DataFrame]:
    import json

    cols = ("geosphere_TN", "geosphere_TM", "geosphere_TX", "gdd")
    out = {}
    for d in v2.DATASETS:
        for line in (Path(d) / "sites.jsonl").open():
            site = json.loads(line)
            path = Path(d) / "series" / f"{site['site_id']}.csv.gz"
            if path.exists():
                frame = pd.read_csv(path, usecols=lambda c: c in ("date", *cols))
                frame = frame.set_index(pd.to_datetime(frame.pop("date"))).reindex(columns=cols)
                out[(round(site["lat"], 4), round(site["lon"], 4))] = frame
    return out


def main() -> None:
    from remote_sensing_crop_forecast.forecast.correction import TreeEnsemble
    from remote_sensing_crop_forecast.forecast.metrics import MEDIAN_INDEX

    data = dict(np.load(v2.OUT / "rows.npz"))
    cache = v2.OUT / "pheno.npy"
    if cache.exists():
        ph = np.load(cache)
    else:
        ph = features(data)
        np.save(cache, ph)
    base = data["rows"]
    arms = {
        "base": base,
        "gdd_anom": np.hstack([base, ph[:, 5:6]]),
        "pheno": np.hstack([base, ph[:, :5]]),
        "pheno+gdd": np.hstack([base, ph]),
    }
    target, seasons = data["target"], data["season"]
    ok = np.isfinite(target)
    median = data["fan"][:, MEDIAN_INDEX]
    truth = target + median
    errors = {}
    for name, x in arms.items():
        pred = np.full(len(target), np.nan)
        for season in np.unique(seasons):
            held = seasons == season
            pred[held] = TreeEnsemble.fit(x[~held & ok], target[~held & ok]).predict(x[held])
        errors[name] = np.abs(truth - (median + pred))
        print(f"{name} done", flush=True)
    frame = pd.DataFrame(
        {
            "season": seasons,
            "crop": data["crop"],
            "lead": (v2._ns(data["step"]) - v2._ns(data["origin"])) / 86_400e9,
            "site": [f"{a:.4f},{b:.4f}" for a, b in zip(data["lat"], data["lon"], strict=True)],
            **{f"ae_{k}": v for k, v in errors.items()},
        }
    )[ok]
    out = v2.OUT.parent / "v3_pheno"
    out.mkdir(exist_ok=True)
    frame.to_csv(out / "errors.csv.gz", index=False)
    v2.OUT, saved = out, v2.OUT
    v2._report(frame)
    v2.OUT = saved
    by_crop = frame.groupby("crop")[[f"ae_{a}" for a in arms]].mean()
    by_crop["pheno_gain_pct"] = 100 * (1 - by_crop["ae_pheno"] / by_crop["ae_base"])
    print(by_crop.round(3).to_string())


if __name__ == "__main__":
    main()
