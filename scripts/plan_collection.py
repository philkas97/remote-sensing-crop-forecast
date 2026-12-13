"""What data to collect next, and the commands to collect it.

    uv run python scripts/plan_collection.py                       # print the plan
    uv run python scripts/plan_collection.py --target-fit 40 --target-test 20

Offline: reads the `sites.jsonl` of every collected dataset and counts, per crop
calendar, the site-years the backtest can use — fitting seasons (calendar, timescale,
correction) and test seasons (scoring). Where a crop falls short of the targets it
estimates how many new sites to draw, from how many seasons of that crop a site drawn
for it has carried so far, and prints the `build_sites.py` commands for one new
dataset per crop group (`data/extra_<group>`), with the time the run will take at the measured
Sentinel-2 ceiling (~8.5 reads/s, ~2200 reads per site over seven years).

Nothing here downloads. The printed commands do — run them when the plan reads right.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from remote_sensing_crop_forecast.forecast.crops import CROP_CALENDARS, calendar_for
from remote_sensing_crop_forecast.sources.crop import crop_group

FIT_YEARS = (2019, 2020, 2021, 2023)
TEST_YEARS = (2024, 2025, 2026)
#: Seconds of Sentinel-2 reads per site over seven years (build_sites.py docstring).
SECONDS_PER_SITE = 2200 / 8.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["data/sites", "data/wheat"])
    parser.add_argument("--target-fit", type=int, default=40, help="Fitting seasons per crop")
    parser.add_argument("--target-test", type=int, default=20, help="Test seasons per crop")
    parser.add_argument(
        "--with-2022",
        action="store_true",
        help="Count 2022 as a fitting season (after collecting with --fill-2022)",
    )
    parser.add_argument(
        "--out-dir", default="data/extra", help="Prefix of the new datasets, one per group"
    )
    args = parser.parse_args()
    fit_years = (*FIT_YEARS, 2022) if args.with_2022 else FIT_YEARS

    fit: Counter[str] = Counter()
    test: Counter[str] = Counter()
    yield_per_site: dict[str, list[int]] = defaultdict(list)
    for dataset in args.datasets:
        path = Path(dataset) / "sites.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            site = json.loads(line)
            seasons: Counter[str] = Counter()
            for year, code in site.get("crop_by_year", {}).items():
                calendar = calendar_for(code)
                if calendar is None:
                    continue
                if int(year) in fit_years:
                    fit[calendar.key] += 1
                if int(year) in TEST_YEARS:
                    test[calendar.key] += 1
                seasons[calendar.key] += int(year) in (*fit_years, *TEST_YEARS)
            for key, count in seasons.items():
                yield_per_site[key].append(count)

    print(f"{'crop':<22} {'fit':>5} {'test':>5}  short  seasons/site  new sites")
    wanted: dict[str, int] = {}
    for key, calendar in CROP_CALENDARS.items():
        short_fit = max(0, args.target_fit - fit[key])
        short_test = max(0, args.target_test - test[key])
        # A site drawn for a crop carries it in about a third of its years; seasons
        # per site measured on the collected rotation, at least one.
        per_site = max(1.0, sum(yield_per_site[key]) / max(1, len(yield_per_site[key])))
        share_fit = len(fit_years) / (len(fit_years) + len(TEST_YEARS))
        need = max(
            math.ceil(short_fit / (per_site * share_fit)) if short_fit else 0,
            math.ceil(short_test / (per_site * (1 - share_fit))) if short_test else 0,
        )
        if need:
            wanted[key] = need
        print(
            f"{calendar.label:<22} {fit[key]:>5} {test[key]:>5}  "
            f"{'yes' if need else '':<5}  {per_site:>12.1f}  {need:>9}"
        )

    if not wanted:
        print("\nevery crop meets the targets — nothing to collect")
        return

    reference_years = (2021, 2023)
    groups: dict[str, set[str]] = defaultdict(set)
    per_group: dict[str, int] = defaultdict(int)
    for key, need in wanted.items():
        calendar = CROP_CALENDARS[key]
        group = crop_group(calendar.snar_codes[0]) or ""
        groups[group].update(calendar.snar_codes)
        per_group[group] = max(per_group[group], need)

    total = sum(per_group.values())
    hours = total * SECONDS_PER_SITE / 3600
    print(
        f"\n{total} new sites in {len(per_group)} crop groups — about {hours:.0f} h of "
        "Sentinel-2 reads at the measured ceiling, whatever --workers says.\n"
    )
    print("# 1. Check that 2022 can be filled (reads ~20 sites, cached):")
    print("uv run python scripts/check_harmonization.py --sites 20\n")
    print("# 2. Draw the new sites, one dataset per crop group (INVEKOS, minutes).")
    print("#    --per-group counts per reference year, so the need is split over both;")
    print("#    --exclude keeps every new site off the fields already collected:")
    out_dirs = []
    for group in sorted(per_group):
        out_dir = f"{args.out_dir}_{group}"
        out_dirs.append(out_dir)
        print(
            f"uv run python scripts/build_sites.py --out-dir {out_dir} sample \\\n"
            f"    --groups {group} --snar-codes {' '.join(sorted(groups[group]))} \\\n"
            f"    --per-group {math.ceil(per_group[group] / len(reference_years))} "
            f"--reference-years {' '.join(map(str, reference_years))} "
            f"--stratum extra_{group} \\\n"
            "    --years 2019 2020 2021 2022 2023 2024 2025 2026 \\\n"
            f"    --exclude {' '.join([*args.datasets, *out_dirs[:-1]])}"
        )
    print("\n# 3. Collect them, with 2022 (resumable; rerun after an interruption):")
    for out_dir in out_dirs:
        print(
            f"uv run python scripts/build_sites.py --out-dir {out_dir} collect --fill-2022 "
            "--workers 5 --years 2019 2020 2021 2022 2023 2024 2025 2026 --end 2026-11-30"
        )
    print("\n# 4. Add 2022 to the sites already collected (cached reads except 2022).")
    print("#    --refetch rewrites every series: keep a copy until the backtest agrees.")
    for dataset in args.datasets:
        print(f"cp -R {dataset} {dataset}_before_2022")
        print(
            f"uv run python scripts/build_sites.py --out-dir {dataset} collect "
            "--fill-2022 --refetch --workers 5 \\\n"
            "    --years 2019 2020 2021 2022 2023 2024 2025 2026 --end 2026-11-30"
        )
    print("\n# 5. Refit and score with the new data and 2022 as a fitting season:")
    print(
        "uv run --extra train --extra forecast python scripts/crop_backtest.py --device mps \\\n"
        f"    --sites {' '.join([*args.datasets, *out_dirs])} \\\n"
        "    --fit-years 2019 2020 2021 2022 2023"
    )


if __name__ == "__main__":
    sys.exit(main())
