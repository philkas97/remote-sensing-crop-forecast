"""Write the field-mean curves of the pixel store as a site directory (ticket P3).

    uv run python scripts/build_field_means.py --pixels data/pixels/sites \
        --sites data/sites --out data/pixel_fields/sites

The output has the layout of every other site directory (`sites.jsonl`, `series/`),
so `crop_backtest.py --sites data/pixel_fields/...` runs the v2 model on field means
without a new code path: that is the field forecast of ADR-0013. A site's crop per
season is the crop of its parcel that season, as the pixel store recorded it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from remote_sensing_crop_forecast.forecast.pixel_series import field_mean_frame
from remote_sensing_crop_forecast.pixels import PixelField


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixels", type=Path, required=True, help="pixel store directory")
    parser.add_argument("--sites", type=Path, required=True, help="the point site directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sites = {
        record["site_id"]: record
        for record in map(json.loads, (args.sites / "sites.jsonl").read_text().splitlines())
    }
    series_out = args.out / "series"
    series_out.mkdir(parents=True, exist_ok=True)
    written = []
    for path in sorted(args.pixels.glob("*.npz")):
        field = PixelField.load(path)
        site = dict(sites[field.site_id])
        point = pd.read_csv(
            args.sites / "series" / f"{field.site_id}.csv.gz", index_col="date", parse_dates=True
        )
        frame = field_mean_frame(field, point.drop(columns=["site_id"], errors="ignore"))
        frame.insert(0, "site_id", field.site_id)
        frame.to_csv(series_out / f"{field.site_id}.csv.gz")

        parcels = {year: p for year, p in field.parcels.items() if p is not None}
        site["crop_by_year"] = {str(y): p.snar_code for y, p in parcels.items() if p.snar_code}
        site["crop_names"] = {str(y): p.crop_name for y, p in parcels.items() if p.crop_name}
        site["stratum"] = f"{site['stratum']}_field_mean"
        written.append(site)

    with (args.out / "sites.jsonl").open("w") as handle:
        for site in written:
            handle.write(json.dumps(site, ensure_ascii=False) + "\n")
    print(f"wrote {len(written)} field-mean sites to {args.out}")


if __name__ == "__main__":
    main()
