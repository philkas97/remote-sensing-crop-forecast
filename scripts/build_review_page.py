"""Inject a review bundle into the Prüfstand page template.

The template (tools/pruefstand.template.html) is a self-contained review tool with a
`__REVIEW_DATA__` placeholder where the bundle goes. Keeping the two apart means the
tool is reviewable as code and the data stays regenerable: re-run
scripts/export_review.py after a new checkpoint, rebuild, and the page shows the new
forecasts without a line of markup changing.

Run:
    uv run python scripts/build_review_page.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

PLACEHOLDER = "__REVIEW_DATA__"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default="tools/pruefstand.template.html")
    parser.add_argument("--bundle", default="data/review/review_bundle.json")
    parser.add_argument("--out", default="data/review/pruefstand.html")
    args = parser.parse_args()

    template = Path(args.template).read_text()
    if PLACEHOLDER not in template:
        raise SystemExit(f"{args.template} has no {PLACEHOLDER} placeholder")

    bundle = Path(args.bundle).read_text()
    if "</script" in bundle:
        # Would close the embedding <script> element early and break the page.
        raise SystemExit("bundle contains '</script' — refusing to embed it")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(PLACEHOLDER, bundle))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
