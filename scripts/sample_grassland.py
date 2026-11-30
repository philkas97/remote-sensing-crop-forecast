"""Extend points.jsonl with grassland: nationwide, plus a targeted eastern Mühlviertel draw.

`MAIN_CROP_GROUPS` (and therefore the `history` stratum) never included grassland --
it only entered the sample via the single-year, region-balanced `drought` stratum.
That leaves the `history` population blind to the crop that dominates land use in
the west of the country and in the hillier parts of every region, Mühlviertel
included: every point sampled there so far landed at lon >= 14.18, east of the
grassland-heavy Rohrbach/Urfahr-Umgebung half (AT313's bbox runs 13.73-14.99, so that
whole western third was never visited -- `MAIN_CROP_GROUPS` parcels are just rare
there).

This script does not touch the existing draw (re-running `build_dataset.py sample`
with an extended --crop-groups list would reshuffle the shared RNG stream and orphan
already-collected series -- see AGENTS.md's caching non-negotiable). Instead it
appends new points, deduplicated by point_id, using a separate sampler instance so
the pool cache can't mix with the existing one:

1. A nationwide grassland draw, same shape as `history` (2018-2025, 8 points/year
   nationally, round-robin over all NUTS-3 regions).
2. A targeted draw restricted to Mühlviertel's eastern half (AT313 clipped to
   lon >= 14.42, its bbox midpoint -- there is no Bezirk boundary in the cached NUTS
   data to split on more precisely). Labelled as ordinary Mühlviertel points
   afterwards; the clip only constrains *where* the sampler looks.

Run: uv run python scripts/sample_grassland.py
Then: uv run python scripts/build_dataset.py collect --stratum history
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from shapely.geometry import box

from remote_sensing_crop_forecast.config import Settings
from remote_sensing_crop_forecast.sampling import (
    NutsRegion,
    ParcelSampler,
    SamplePoint,
    draw_sample,
)

OUT_DIR = Path("data/dataset")
YEARS = list(range(2018, 2026))
PER_CROP_YEAR = 8  # national total per year, matches --per-crop-year's default
MUEHLVIERTEL_NUTS3 = "AT313"
EAST_SPLIT_LON = 14.42  # AT313 bbox midpoint: 13.73-14.99
EAST_PER_YEAR = 4


def load_existing(points_path: Path) -> dict[str, dict[str, Any]]:
    if not points_path.exists():
        return {}
    with points_path.open() as handle:
        return {(row := json.loads(line))["point_id"]: row for line in handle}


def draw_east_muehlviertel(sampler: ParcelSampler, base_region: NutsRegion) -> list[SamplePoint]:
    _min_lon, min_lat, max_lon, max_lat = base_region.geometry.bounds
    east_box = box(EAST_SPLIT_LON, min_lat, max_lon, max_lat)
    east_geometry = base_region.geometry.intersection(east_box)
    # Distinct nuts3 code so this doesn't share a pool-cache key with the nationwide
    # draw's full-region AT313 entry; corrected back to AT313 below.
    east_region = NutsRegion(
        nuts3=f"{MUEHLVIERTEL_NUTS3}-east", name=base_region.name, geometry=east_geometry
    )

    points: list[SamplePoint] = []
    for year in YEARS:
        taken = 0
        for _ in range(EAST_PER_YEAR * 3):  # a few spare attempts; draw() already retries
            if taken >= EAST_PER_YEAR:
                break
            point = sampler.draw(east_region, year, "grassland", stratum="history")
            if point is None:
                continue
            points.append(point.model_copy(update={"nuts3": MUEHLVIERTEL_NUTS3}))
            taken += 1
        print(f"  east Mühlviertel {year}: {taken}/{EAST_PER_YEAR} grassland points")
    return points


def main() -> None:
    settings = Settings(http_timeout=15.0, http_retries=2)
    points_path = OUT_DIR / "points.jsonl"
    existing = load_existing(points_path)
    print(f"{len(existing)} points already in {points_path}")

    with ParcelSampler(settings, seed=1001) as sampler:
        regions = sampler.regions
        muehlviertel = next(r for r in regions if r.nuts3 == MUEHLVIERTEL_NUTS3)

        print(f"nationwide grassland draw: {len(regions)} regions x {len(YEARS)} years")
        national_points, report = draw_sample(
            sampler,
            years=YEARS,
            groups=("grassland",),
            per_group_year=PER_CROP_YEAR,
            stratum="history",
            regions=regions,
        )
        print(f"  {len(national_points)} points nationwide")

        print("targeted eastern Mühlviertel grassland draw:")
        east_points = draw_east_muehlviertel(sampler, muehlviertel)
        print(f"  {len(east_points)} points total")

    new_points = national_points + east_points
    added = 0
    for point in new_points:
        if point.point_id not in existing:
            existing[point.point_id] = point.model_dump()
            added += 1

    # Written aside and moved into place: the point_ids in this file are the keys the
    # whole cached collection hangs off, so a half-written file after an interrupt
    # would orphan series that took hours to fetch.
    temp_path = points_path.with_suffix(".jsonl.tmp")
    with temp_path.open("w") as handle:
        for row in existing.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp_path, points_path)

    print(f"added {added} new grassland points ({len(new_points) - added} duplicates skipped)")
    print(f"{len(existing)} total points in {points_path}")

    shortfalls = report.shortfalls()
    if shortfalls:
        print(f"{len(shortfalls)} strata under quota:")
        for key, wanted, got in shortfalls:
            print(f"  {'|'.join(key):<30} {got}/{wanted}")

    muehlviertel_grassland = sum(
        1
        for row in existing.values()
        if row["nuts3"] == MUEHLVIERTEL_NUTS3 and row["crop_group"] == "grassland"
    )
    print(f"grassland points now in Mühlviertel: {muehlviertel_grassland}")


if __name__ == "__main__":
    main()
