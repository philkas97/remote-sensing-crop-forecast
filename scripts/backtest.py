"""Backtest TiRex-2 against the baselines on real Austrian growth curves.

Run: uv run python scripts/backtest.py [--years 2023 2024] [--freq 5D] [--horizon 12]
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from remote_sensing_crop_forecast.forecast.baselines import GDDLogisticGrowth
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
from remote_sensing_crop_forecast.forecast.tirex import TiRexForecaster

#: Verified arable points with contrasting rotations. Overridden by --points, which
#: reads the JSON that scripts/sample_points.py writes.
POINTS = [(48.217875, 16.705794), (48.289881, 14.897610)]


def load_point_years(
    path: str | None,
    years: Sequence[int],
    stratum: str | None,
    crop_groups: Sequence[str] | None = None,
    min_year: int = 0,
    drop_years: Sequence[int] = (),
) -> list[tuple[float, float, int]]:
    """Resolve --points/--years/--stratum into the point-seasons to score.

    Two file shapes, because two samplers write them:

    * `.json` — an array of points from scripts/sample_points.py, which carry no year
      of their own, so each is crossed with every `--years` entry.
    * `.jsonl` — points.jsonl from scripts/build_dataset.py, where each record already
      names the single year it was sampled and collected for. Crossing those against
      `--years` would ask for point-seasons nobody ever collected, so the record's own
      year wins and `--years` is ignored (`--stratum` filters, matching finetune.py).
      `min_year` and `drop_years` filter it the way finetune.py does — without them a
      points.jsonl run scored 2018 seasons the fine-tune had excluded.
    """
    if path is None:
        return [(lat, lon, year) for lat, lon in POINTS for year in years]

    import json

    if path.endswith(".jsonl"):
        point_years: list[tuple[float, float, int]] = []
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                if stratum is not None and record.get("stratum") != stratum:
                    continue
                if crop_groups is not None and record.get("crop_group") not in crop_groups:
                    continue
                if record["year"] < min_year or record["year"] in drop_years:
                    continue
                point_years.append((record["lat"], record["lon"], record["year"]))
        return point_years

    with open(path) as handle:
        return [(p["lat"], p["lon"], year) for p in json.load(handle) for year in years]


def load_crop_by_point_year(
    path: str | None, stratum: str | None
) -> dict[tuple[float, float, int], tuple[str | None, str | None]] | None:
    """`(lat, lon, year)` -> `(crop_group, snar_code)` for --cycle-bounds.

    Only a points.jsonl carries the crop; the `.json` shape from sample_points.py does
    not, so there is nothing to key a cycle on and the calendar season stands.
    """
    if path is None or not path.endswith(".jsonl"):
        return None

    import json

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=[2024])
    parser.add_argument(
        "--min-year",
        type=int,
        default=2019,
        help="With a points.jsonl: drop earlier seasons, as finetune.py does. 2018 "
        "carries half the Sentinel-2 acquisitions of every later year",
    )
    parser.add_argument(
        "--drop-years",
        type=int,
        nargs="*",
        default=[2022],
        help="With a points.jsonl: seasons to skip. 2022 is absent from the "
        "sentinel-2-c1-l2a collection",
    )
    parser.add_argument("--freq", default="5D")
    parser.add_argument("--context", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument(
        "--no-covariates",
        action="store_true",
        help="Univariate: the target and nothing else, no past or future covariates. "
        "The ablation that asks what the weather, soil and crop blocks are actually "
        "worth — a foundation model may carry more in the target's own shape than the "
        "extra channels add, and the only way to know is to take them away",
    )
    parser.add_argument("--targets", nargs="+", default=["lai", "cire", "ndvi"])
    parser.add_argument("--no-tirex", action="store_true")
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument(
        "--points",
        default=None,
        help="JSON from sample_points.py (crossed with --years), or the points.jsonl "
        "from build_dataset.py (each record brings its own year, --years ignored)",
    )
    parser.add_argument(
        "--stratum",
        default=None,
        help="With a points.jsonl, score only this stratum (e.g. history)",
    )
    parser.add_argument("--by-phase", action="store_true", help="Also stratify by growth phase")
    parser.add_argument(
        "--crop-covariate",
        action="store_true",
        help="Add one-hot crop-group future covariates (see docs/research/forecasting.md)",
    )
    parser.add_argument(
        "--green-up-covariates",
        action="store_true",
        help="Add GDD/GDD-cumulative/soil-temperature past covariates",
    )
    parser.add_argument(
        "--green-up-focus",
        type=int,
        default=None,
        metavar="DAYS",
        help="Additionally slide stride=1 window starts within the first N days of "
        "each season, to draw more green_up-phase windows",
    )
    parser.add_argument(
        "--gdd-baseline",
        action="store_true",
        help="Score the GDD-driven logistic growth baseline too — needs "
        "--green-up-covariates (or gdd_cumulative in --targets' past covariates "
        "some other way), otherwise it scores unscorable NaN throughout",
    )
    parser.add_argument(
        "--radar-covariates",
        action="store_true",
        help="Add Sentinel-1 backscatter as past covariates. Radar fills the stretches "
        "the optical series has nothing for — whether that helps the forecast or only "
        "fills the table is what this measures",
    )
    parser.add_argument(
        "--standing-crop-only",
        action="store_true",
        help="Keep only windows whose horizon lies inside the declared crop's cycle. "
        "Without it a third of arable windows forecast stubble or a catch crop, which "
        "is easier and flatters every model scored on it",
    )
    parser.add_argument(
        "--min-context",
        type=int,
        default=None,
        metavar="STEPS",
        help="Allow windows with a context shorter than --context, NaN-padded at the "
        "front (TiRex-2 consumes NaN natively). Without it the first forecastable "
        "horizon sits --context steps into the series — late June for a March start — "
        "so emergence is never scored, which is exactly where MASE is ~9 against ~0.7 "
        "in a stable canopy. Same flag as scripts/finetune.py: a fine-tune and the "
        "backtest that judges it must build windows the same way",
    )
    parser.add_argument(
        "--cycle-bounds",
        action="store_true",
        help="Fetch each point over its crop's own cycle instead of a fixed 1 Mar - "
        "31 Oct season — the range `build_dataset.py collect --cycle` collected. "
        "Needs a points.jsonl (the .json shape carries no crop). Required to reuse "
        "that collection's cache for autumn-sown crops (24 %% of the sample), whose "
        "season bounds are a guaranteed cache miss against it",
    )
    parser.add_argument(
        "--crop-groups",
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Restrict scoring to these crop groups (e.g. winter_cereal maize), "
        "with a points.jsonl",
    )
    parser.add_argument(
        "--sites",
        default=None,
        metavar="DIR",
        help="Score the v3 site collection in DIR (expects DIR/sites.jsonl and "
        "DIR/series/*.csv.gz) instead of fetching point-seasons. The series are "
        "already-built feature frames, so nothing is refetched; each site is cut per "
        "year and handed that year's crop. --points/--stratum/--cycle-bounds do not "
        "apply, --years filters which harvest years are scored",
    )
    parser.add_argument(
        "--history-context",
        action="store_true",
        help="With --sites: draw the context from the site's whole multi-year series "
        "instead of only the harvest year's cut, so --context may ask for years of "
        "previous cycles. The horizon stays inside the declared crop's season. Raise "
        "--context to make use of it, and expect --min-observed to matter more, since "
        "a longer context spans more cloud",
    )
    parser.add_argument(
        "--min-observed",
        type=float,
        default=None,
        metavar="FRAC",
        help="Override the share of the context that must be real observations "
        "(default 0.4). A long --context spans more cloud, so the same gate rejects "
        "far more windows",
    )
    parser.add_argument(
        "--vegetation-horizon",
        action="store_true",
        help="Keep only windows whose *whole* horizon lies inside emergence-to-"
        "collapse. Sharper than --standing-crop-only, which constrains only where "
        "the horizon starts",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    future_covariates = DEFAULT_FUTURE_COVARIATES
    if args.crop_covariate:
        future_covariates = future_covariates + CROP_GROUP_COVARIATES
    past_covariates = DEFAULT_PAST_COVARIATES
    if args.green_up_covariates:
        past_covariates = past_covariates + GREEN_UP_COVARIATES
    if args.radar_covariates:
        past_covariates = past_covariates + RADAR_COVARIATES

    if args.no_covariates:
        # Emptied here rather than at each assignment above, so the flag also
        # overrides --crop-covariate and friends instead of silently losing to them.
        past_covariates = ()
        future_covariates = ()

    spec = FeatureSpec(
        targets=tuple(args.targets),
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        freq=args.freq,
        context_length=args.context,
        horizon=args.horizon,
        interpolate_targets=args.interpolate,
        min_context_length=args.min_context,
        **({} if args.min_observed is None else {"min_observed_fraction": args.min_observed}),
    )
    print(spec.describe())
    year_note = "from points.jsonl" if (args.points or "").endswith(".jsonl") else args.years
    print(f"interpolate_targets={spec.interpolate_targets}  years={year_note}\n")

    if args.sites:
        import json as _json

        from remote_sensing_crop_forecast.forecast.evaluate import load_site_windows
        from remote_sensing_crop_forecast.sampling import SampleSite

        site_dir = Path(args.sites)
        sites = [SampleSite(**_json.loads(line)) for line in (site_dir / "sites.jsonl").open()]
        print(f"{len(sites)} sites, scoring years {args.years}")
        windows = load_site_windows(
            site_dir / "series",
            sites,
            spec,
            years=args.years,
            stride=args.stride,
            green_up_focus_days=args.green_up_focus,
            restrict_to_cycle=args.standing_crop_only,
            require_vegetation_horizon=args.vegetation_horizon,
            history_context=args.history_context,
            progress_every=50,
        )
        print(f"{len(windows)} scorable windows\n")
        if not windows:
            print("nothing to score — widen --years or lower min_observed_fraction")
            return
        _run_and_report(windows, args, past_covariates)
        return

    point_years = load_point_years(
        args.points,
        args.years,
        args.stratum,
        args.crop_groups,
        min_year=args.min_year,
        drop_years=tuple(args.drop_years or ()),
    )
    print(f"{len(point_years)} point-seasons")

    crop_by_point_year = None
    if args.cycle_bounds:
        crop_by_point_year = load_crop_by_point_year(args.points, args.stratum)
        if crop_by_point_year is None:
            print("--cycle-bounds needs a points.jsonl — falling back to the calendar season")
        else:
            print(f"fetching over crop cycles ({len(crop_by_point_year)} point-years known)")

    windows = collect_point_year_windows(
        point_years,
        spec,
        stride=args.stride,
        green_up_focus_days=args.green_up_focus,
        progress_every=50,
        restrict_to_cycle=args.standing_crop_only,
        include_radar=args.radar_covariates,
        crop_by_point_year=crop_by_point_year,
    )
    print(f"{len(windows)} scorable windows\n")
    if not windows:
        print("nothing to score — widen the season or lower min_observed_fraction")
        return

    _run_and_report(windows, args, past_covariates)


def _run_and_report(
    windows: list, args: argparse.Namespace, past_covariates: tuple[str, ...]
) -> None:
    """Score, summarise and write out — shared by the point-season and site paths."""
    forecasters = [] if args.no_tirex else [TiRexForecaster()]
    if args.gdd_baseline:
        if "gdd_cumulative" not in past_covariates:
            print(
                "warning: --gdd-baseline without gdd_cumulative in past_covariates "
                "will score NaN throughout — pass --green-up-covariates too"
            )
        forecasters.append(GDDLogisticGrowth())
    results = backtest(windows, forecasters)
    if results.empty:
        print("no results")
        return

    summary = summarise(results)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.by_phase:
        from remote_sensing_crop_forecast.forecast.evaluate import summarise_by_phase

        print("\nBy growth phase:")
        print(summarise_by_phase(results).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    skill = skill_vs_baseline(summary)
    if not skill.empty:
        print("\nSkill vs last_value baseline (positive = better):")
        print(skill.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.out:
        results.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
