#!/usr/bin/env python3
"""Fill auto_batch_out/samples_to_fill.csv from the logbook-style video names (pilot only).

    python scripts/fill_samples_from_names.py recordings/

Rules (team, 20 Nov 2026) are in src/auto_logbook.py: first strip in the name = slot A,
values pair with strips in order, K = thousand ng/mL, "1toN" = positive control 1 in N.
The previous sheet is kept as samples_to_fill.before_names_<time>.csv; the script stops if
that sheet holds anything typed by hand (sample, ng/mL, lot, eye readings), so nothing is lost.
It does not rebuild results.csv or the report.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_batch  # noqa: E402
import auto_logbook as logbook  # noqa: E402
import auto_outputs as outputs  # noqa: E402
import auto_sources as srcinfo  # noqa: E402

LOGBOOK = {logbook.GROUP_PBS: 7, logbook.GROUP_BSA: 10, logbook.GROUP_PC: 13, logbook.GROUP_NS1: 35}
HAND_FIELDS = ("sample", "ng_per_ml", "cassette_lot", "eye_15min", "eye_20min")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    args = p.parse_args(argv)
    folder, out = args.folder.resolve(), args.out.resolve()
    sheet = out / "samples_to_fill.csv"
    if sheet.exists():
        with sheet.open(newline="", encoding="utf-8-sig") as fh:
            old = list(csv.DictReader(fh))
        typed = [r for r in old if any((r.get(k) or "").strip() for k in HAND_FIELDS)]
        if typed:
            print(f"{sheet} already has {len(typed)} row(s) typed by hand; not touching it.")
            return 1

    # latest successful analysis of each video, its detected slots, and its name now
    ledger = outputs.read_jsonl(out / "ledger.jsonl")
    latest = {}
    for e in ledger:
        if not e.get("error"):
            latest[e["video_sha256"]] = e
    cassettes = {}
    for c in outputs.read_jsonl(out / "cassettes.jsonl"):
        if latest.get(c["video_sha256"], {}).get("run_id") == c["run_id"]:
            cassettes.setdefault(c["video_sha256"], []).append(c)
    hashes = auto_batch._hashes(srcinfo.list_videos(folder), out)
    current = {}
    for video, sha in hashes.items():
        current.setdefault(sha, video)

    rows, remarks = [], {}
    for sha, e in sorted(latest.items(), key=lambda kv: str(current.get(kv[0], kv[1]["video"]))):
        video = current.get(sha)
        name = video.name if video else e["video"]
        date = logbook.recording_date(e.get("creation_time", ""))
        base = {"video": e["video"], "video_sha256": sha,
                "current_file": str(video.relative_to(folder)) if video else "(not in the folder now)",
                "series": logbook.series_for(date), "recording_date": date, "phone": e.get("device", ""),
                "cassette_lot": "", "eye_15min": "", "eye_20min": ""}
        found = sorted(cassettes.get(sha, []), key=lambda c: c["slot"])
        new, notes = logbook.sheet_rows(name, [c["slot"] for c in found], base)
        thumbs = {c["slot"]: c.get("thumbnail", "") for c in found}
        for r in new:
            r["thumbnail"] = thumbs.get(r["slot"], "")
            r["notes"] = "; ".join(notes)
        rows += new
        if notes or not found:
            remarks[name] = notes or ["no cassette detected"]

    if sheet.exists():
        backup = out / f"samples_to_fill.before_names_{datetime.now():%Y%m%d_%H%M%S}.csv"
        shutil.copy2(sheet, backup)   # new name every time, never overwritten
        print(f"Previous sheet kept as {backup.name}")
    with sheet.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=outputs.SAMPLE_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {sheet} ({len(rows)} cassettes)")
    summary = {"rows": rows, "remarks": remarks, "logbook": LOGBOOK}
    (out / "samples_from_names_check.json").write_text(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
