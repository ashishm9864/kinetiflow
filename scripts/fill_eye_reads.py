#!/usr/bin/env python3
"""Fill eye_15min / eye_20min for the NS1 cassettes from the blinded reader's "no line" lists.

    python scripts/fill_eye_reads.py --no-line-15 "KF 35, KF 36" --no-line-20 "KF 35"
    python scripts/auto_batch.py recordings --rebuild-only

Every recombinant NS1 cassette in samples_to_fill.csv gets "no line" if its strip is in the list
for that time, otherwise "line" (the team: every other NS1 cassette had a visible line). Other
groups are left empty. A copy of the sheet as it was is kept next to it
(samples_to_fill.before_eye_reads_<time>.csv). Strip numbers not found among the NS1 cassettes stop
the script before anything is written.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auto_logbook as lb  # noqa: E402


def strips(text: str) -> set[str]:
    return {f"KF {int(n):02d}" for n in re.findall(r"\d+", text or "")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-line-15", required=True, help='strips with no visible test line at 15 min, e.g. "KF 35, KF 41"; "" for none')
    p.add_argument("--no-line-20", required=True, help="strips with no visible test line at 20 min")
    p.add_argument("--sheet", type=Path, default=ROOT / "auto_batch_out" / "samples_to_fill.csv")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    rows = list(csv.DictReader(a.sheet.open()))
    ns1 = {r["strip"] for r in rows if r.get("group") == lb.GROUP_NS1 and r.get("strip")}
    lists = {"eye_15min": strips(a.no_line_15), "eye_20min": strips(a.no_line_20)}
    unknown = sorted((lists["eye_15min"] | lists["eye_20min"]) - ns1)
    if unknown:
        raise SystemExit(f"not NS1 cassettes in the sheet: {', '.join(unknown)} (nothing written)")
    for r in rows:
        if r.get("group") == lb.GROUP_NS1 and r.get("strip"):
            for colname, neg in lists.items():
                r[colname] = "no line" if r["strip"] in neg else "line"
    n = sum(r.get("group") == lb.GROUP_NS1 for r in rows)
    print(f"{n} NS1 rows: no line at 15 min {sorted(lists['eye_15min'])}, at 20 min {sorted(lists['eye_20min'])}")
    if a.dry_run:
        return 0
    backup = a.sheet.with_name(f"samples_to_fill.before_eye_reads_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy2(a.sheet, backup)
    with a.sheet.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"written; previous sheet kept as {backup.name}. Now run: python3 scripts/auto_batch.py recordings --rebuild-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
