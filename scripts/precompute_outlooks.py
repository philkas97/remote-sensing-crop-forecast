"""Weekly precompute: the field outlook of every known field, into the file the API serves.

For each field of the known-fields config (a point inside the parcel, optionally its
parcel id and SNAR code) it finds the INVEKOS parcel, extracts its field mean exactly
as `/api/grid` does for the explorer, and computes the outlook through the forecast
endpoint's own season path. The API then answers that field from the file while the
outlook is fresh for the request (`api/precomputed.py`); every other field, and every
request with a newer scene, is computed live.

Runs at night or at the weekend: on a weekday between 07:30 and 18:00 it refuses
unless `--any-time` is given.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, date, datetime, time
from pathlib import Path

from remote_sensing_crop_forecast.api.precomputed import (
    SEASON_END,
    SEASON_START,
    explorer_request,
    load_known_fields,
    run_precompute,
)
from remote_sensing_crop_forecast.config import settings
from remote_sensing_crop_forecast.field import FieldExtractor
from remote_sensing_crop_forecast.sources import InvekosSource


def working_hours(moment: datetime) -> bool:
    """Mon-Fri 07:30-18:00, when heavy runs wait."""
    return moment.weekday() < 5 and time(7, 30) <= moment.time() < time(18, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, default=settings.known_fields_file)
    parser.add_argument("--out", type=Path, default=settings.outlook_file)
    parser.add_argument(
        "--year", type=int, default=date.today().year, help="season year (default: this year)"
    )
    parser.add_argument("--metric", default="lai")
    parser.add_argument(
        "--history-years",
        type=int,
        default=4,
        help="earlier seasons at the field centre for the correction (the explorer's 4)",
    )
    parser.add_argument("--any-time", action="store_true", help="run during working hours too")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if working_hours(datetime.now()) and not args.any_time:
        sys.exit("weekday working hours: run this at night or at the weekend (or --any-time)")

    fields = load_known_fields(args.fields)
    # The explorer's default range of the season, so the request matches its own.
    start, end = date(args.year, *SEASON_START), date(args.year, *SEASON_END)
    extractor = FieldExtractor()
    with InvekosSource() as invekos:
        entries = run_precompute(
            fields,
            args.out,
            request_for=lambda known: explorer_request(
                known,
                start,
                end,
                metric=args.metric,
                history_years=args.history_years,
                invekos=invekos,
                extractor=extractor,
            ),
            now=datetime.now(UTC),
        )
    print(f"{len(entries)} of {len(fields)} field outlooks written to {args.out}")


if __name__ == "__main__":
    main()
