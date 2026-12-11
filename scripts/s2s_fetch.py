"""Fetch sub-seasonal runs as issued (ECMWF S2S archive) over Austria, Thursdays 2015-2025.

    uv run --extra s2s python scripts/s2s_fetch.py                       # EC46, t2m + tp
    uv run --extra s2s python scripts/s2s_fetch.py --origins ncep cnrm eccc --combined
    uv run --extra s2s python scripts/s2s_fetch.py --reforecasts --combined
    uv run --extra s2s python scripts/s2s_fetch.py --first 2024-01-01 --last 2024-01-31

Needs a free ECDS account (ADR-0009): accept the S2S licence on
https://ecds.ecmwf.int/datasets/s2s-forecasts, then put the token in RSCF_ECDS_KEY or
in ~/.ecdsapirc as ``key: <token>``. One request per model, month and variable group
(``--combined``: both variables in one); files that exist are skipped, so an
interrupted run resumes. Leadtimes and hindcast years are read from the catalogue's
constraints, per model: they differ (NCEP starts on day 1, CNRM runs 61 days).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.sources.s2s import (
    BOTH,
    DATASET,
    EXTRA_GROUPS,
    GROUPS,
    REFORECASTS,
    EcdsCatalogue,
    S2SArchive,
    hindcast_years,
    initialisations,
    leadtimes,
    read_key,
)

Job = tuple[S2SArchive, str, int, int | list[int], list[int], list[str], list[str] | None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--origins", nargs="+", default=["ecmwf"])
    parser.add_argument(
        "--groups",
        nargs="+",
        default=list(GROUPS),
        choices=[*GROUPS, *EXTRA_GROUPS],
        help="t2m, tp, or the extra fields for the crop work (tmax, land)",
    )
    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        default=list(range(1, 13)),
        help="only runs started in these months (e.g. 3 4 5 6 7 8 for the crop season)",
    )
    parser.add_argument("--combined", action="store_true", help="t2m and tp in one request")
    parser.add_argument("--reforecasts", action="store_true")
    parser.add_argument(
        "--per-year",
        action="store_true",
        help="one request per year (weekly models: CNRM, ECCC); a job waits in the queue "
        "far longer than it runs, so fewer, larger requests finish sooner",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="list the jobs, fetch nothing")
    args = parser.parse_args()

    if read_key(settings) is None and not args.dry_run:
        raise SystemExit(
            "No ECDS token (ADR-0009). Create a free account at https://ecds.ecmwf.int, accept "
            "the licence at the bottom of the S2S dataset's download form, then set "
            f"RSCF_ECDS_KEY or write 'key: <token>' to {settings.ecds_rc_file}."
        )
    if args.per_year and args.reforecasts:
        raise SystemExit("--per-year is for real-time forecasts; reforecasts go by month")
    dataset = REFORECASTS if args.reforecasts else DATASET
    with EcdsCatalogue() as catalogue:
        constraints = catalogue.constraints(dataset)

    jobs: list[Job] = []
    for origin in args.origins:
        inits = [
            d
            for d in initialisations(constraints, origin)
            if args.first <= d <= args.last and d.month in args.months
        ]
        months: dict[tuple[int, int], list[int]] = defaultdict(list)
        for d in inits:
            months[(d.year, d.month)].append(d.day)
        groups = [BOTH] if args.combined else args.groups
        lead = {g: leadtimes(constraints, origin, g) for g in GROUPS}
        if not all(lead.values()):
            raise SystemExit(f"{origin}: no daily leadtimes in the {dataset} constraints")
        archive = S2SArchive(origin=origin, dataset=dataset)
        todo = 0
        periods: list[tuple[int, int | list[int], list[int]]] = [
            (y, m, days) for (y, m), days in sorted(months.items())
        ]
        if args.per_year:
            periods = []
            for y in sorted({y for y, _ in months}):
                ms = sorted(m for yy, m in months if yy == y)
                periods.append((y, ms, sorted({d for m in ms for d in months[(y, m)]})))
        for y, m, days in periods:
            hyears = None
            if args.reforecasts:
                assert isinstance(m, int)  # --per-year is refused for reforecasts
                hyears = sorted(
                    {
                        h
                        for day in days
                        for h in hindcast_years(constraints, origin, date(y, m, day))
                    }
                )
            for g in groups:
                if g == BOTH:
                    hours = lead["t2m"] + lead["tp"]
                elif g in EXTRA_GROUPS:
                    hours = EXTRA_GROUPS[g]["leadtime_hour"]
                else:
                    hours = lead[g]
                jobs.append((archive, g, y, m, days, hours, hyears))
                todo += not archive.path(g, y, m).exists()
        print(
            f"{origin} {dataset}: {len(inits)} Thursdays in {len(months)} months, groups "
            f"{groups}, t2m {lead['t2m'][0]}..{lead['t2m'][-1]}, tp {lead['tp'][0]}.."
            f"{lead['tp'][-1]}; {todo} files to fetch",
            flush=True,
        )
    if args.dry_run:
        return

    start = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(archive.fetch_month, g, y, m, days, hours, hyears): (
                archive.origin,
                g,
                y,
                m,
            )
            for archive, g, y, m, days, hours, hyears in jobs
        }
        for n, future in enumerate(as_completed(futures), 1):
            origin, group, year, month = futures[future]
            when = f"{year}" if isinstance(month, list) else f"{year}-{month:02d}"
            label = f"[{n}/{len(jobs)}] {origin} {group} {when}"
            try:
                path = future.result()
                print(f"{label} -> {path} ({time.time() - start:.0f} s)", flush=True)
            except Exception as exc:
                failed.append((origin, group, year, month))
                print(f"{label} FAILED: {str(exc)[:200]}", flush=True)
    if failed:
        print(f"{len(failed)} requests failed; rerun to retry them (existing files are kept).")


if __name__ == "__main__":
    main()
