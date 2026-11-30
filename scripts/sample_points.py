"""Draw verified arable sample points from INVEKOS.

Picks parcels from several Austrian agricultural regions and returns an interior
point of each, keeping only parcels large enough that a 10 m pixel at the interior
point is not spectrally mixed with the neighbouring field.

Run: uv run python scripts/sample_points.py --per-region 3 > points.json
"""

from __future__ import annotations

import argparse
import json

from shapely.geometry import shape

from remote_sensing_crop_forecast.sources import InvekosSource
from remote_sensing_crop_forecast.sources.crop import crop_group, has_single_growth_curve

#: Bounding boxes over contrasting Austrian arable regions.
REGIONS = {
    "marchfeld": "16.60,48.15,16.85,48.30",
    "weinviertel": "16.20,48.55,16.50,48.75",
    "machland": "14.80,48.20,15.05,48.35",
    "innviertel": "13.20,48.20,13.50,48.40",
    "suedoststeiermark": "15.70,46.80,16.00,47.00",
    "burgenland": "16.50,47.60,16.80,47.80",
}


def sample(per_region: int, year_key: str = "2024_2", min_area_ha: float = 3.0) -> list[dict]:
    source = InvekosSource()
    collection = source.settings.invekos_collection_template.format(key=year_key)
    url = f"{source.settings.invekos_url}/collections/{collection}/items"

    points: list[dict] = []
    for region, bbox in REGIONS.items():
        payload = source.get_json(url, {"bbox": bbox, "limit": 400, "f": "application/geo+json"})
        seen_groups: set[str] = set()

        for feature in payload.get("features") or []:
            properties = feature.get("properties") or {}
            snar = str(properties.get("snar_code") or "")
            area = float(properties.get("sl_flaeche_brutto_ha") or 0.0)

            # Single-curve crops only: grassland and forage are cut several times a
            # year, so their traces are saw-teeth rather than one seasonal curve.
            if area < min_area_ha or not has_single_growth_curve(snar):
                continue
            group = crop_group(snar) or "other"
            if group in seen_groups:
                continue

            geometry = shape(feature["geometry"])
            # A negative buffer moves the sample away from the parcel edge, so the
            # pixel is filled by one crop rather than straddling two.
            interior = geometry.buffer(-0.0003)
            if interior.is_empty:
                continue
            representative = interior.representative_point()

            seen_groups.add(group)
            points.append(
                {
                    "lat": round(representative.y, 6),
                    "lon": round(representative.x, 6),
                    "region": region,
                    "crop": properties.get("snar_bezeichnung"),
                    "snar_code": snar,
                    "group": group,
                    "area_ha": round(area, 2),
                }
            )
            if len([p for p in points if p["region"] == region]) >= per_region:
                break

    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-region", type=int, default=3)
    parser.add_argument("--min-area-ha", type=float, default=3.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    points = sample(args.per_region, min_area_ha=args.min_area_ha)
    text = json.dumps(points, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text)
        print(f"wrote {len(points)} points to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
