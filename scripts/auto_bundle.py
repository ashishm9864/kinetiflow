#!/usr/bin/env python3
"""Zip the automatic-batch results for the team (pilot only). No videos, no location data.

    python scripts/auto_bundle.py --name report_bundle_2026-11-20.zip

Contents: results.csv, samples_to_fill.csv, calibration_report.md + figures/, check_sheet.html
with the pictures it shows, box_check.csv, orientation_checked.csv, setup_corrections.csv, each
analysed cassette's summary.json and trace.csv (latest run), and file_list.csv (SHA-256
fingerprint, recording time, phone make/model, current name of every video). Absolute paths are
made relative to the repository (the home folder is never written). Every text file is checked
for GPS-like content before it goes in; the script stops if it finds any. The zip is never
overwritten: an existing name is refused.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_batch  # noqa: E402

LOCATION_RE = re.compile(r"iso6709|com\.apple\.quicktime\.location|\bgps|latitude|longitude|"
                         r"[+-]\d{1,2}\.\d{3,}[+-]\d{1,3}\.\d{3,}", re.IGNORECASE)
TOP_FILES = ("results.csv", "samples_to_fill.csv", "calibration_report.md", "check_sheet.html",
             "box_check.csv", "orientation_checked.csv", "setup_corrections.csv")


def clean_text(text: str) -> str:
    """Repository-relative paths; never the home folder."""
    text = text.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")
    return text.replace(str(Path.home()), "~")


def file_list(out_dir: Path) -> list[dict]:
    _, latest = auto_batch.latest_records(out_dir)
    rows = []
    for sha, e in sorted(latest.items(), key=lambda kv: kv[1].get("video", "")):
        ct = e.get("creation_time", "")
        local = ""
        if ct:
            local = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone().isoformat(timespec="seconds")
        dev = e.get("device", "")
        meaning = ("end of recording (OnePlus writes the end time)" if "OnePlus" in dev else
                   "start of recording" if "Apple" in dev else "as written by the phone")
        rows.append({"video_sha256": sha, "current_name": "", "name_when_analysed": e.get("video", ""),
                     "recording_time_utc": ct, "recording_time_local": local, "recording_time_is": meaning,
                     "duration_s": e.get("duration_s", ""), "phone_make_model": dev,
                     "cassettes_detected": e.get("n_cassettes_detected", "")})
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    p.add_argument("--folder", type=Path, default=ROOT / "recordings", help="recordings, for the current names (read only)")
    p.add_argument("--name", default=f"report_bundle_{datetime.now():%Y-%m-%d}.zip")
    args = p.parse_args(argv)
    out = args.out.resolve()
    target = out / args.name
    if target.exists():
        print(f"{target} already exists; not overwriting. Choose another --name.")
        return 1
    import auto_sources as srcinfo
    hashes = auto_batch._hashes(srcinfo.list_videos(args.folder.resolve()), out)
    current = {}
    for video, sha in hashes.items():
        current.setdefault(sha, str(video.relative_to(args.folder.resolve())))

    members: dict[str, bytes] = {}
    for name in TOP_FILES:
        if (out / name).exists():
            members[name] = clean_text((out / name).read_text(encoding="utf-8")).encode()
    for png in sorted((out / "figures").glob("*.png")):
        members[f"figures/{png.name}"] = png.read_bytes()
    html = (out / "check_sheet.html").read_text(encoding="utf-8")
    for src in sorted(set(re.findall(r"src='(pictures/[^']+)'", html))):
        if (out / src).exists():
            members[src] = (out / src).read_bytes()
    cassettes, _ = auto_batch.latest_records(out)
    for c in cassettes:
        d = Path(str(c.get("analysis_dir", "")))
        if not d.is_dir():
            continue
        for fn in ("summary.json", "trace.csv"):
            if (d / fn).exists():
                members[f"cassettes/{d.name}/{fn}"] = clean_text((d / fn).read_text(encoding="utf-8")).encode()
    rows = file_list(out)
    for r in rows:
        r["current_name"] = current.get(r["video_sha256"], "(not in the folder now)")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    members["file_list.csv"] = buf.getvalue().encode()
    readme = (
        "KinetiFlow NS1 pilot, automatic batch results. Exploratory; not pre-registered.\n\n"
        "calibration_report.md  the report (open with any Markdown viewer; figures in figures/)\n"
        "check_sheet.html       every cassette with its boxes, traces and the box-on-line check\n"
        "results.csv            one row per cassette; samples_to_fill.csv is the sample sheet\n"
        "cassettes/<name>/      analyze_recording outputs per cassette (summary.json, trace.csv)\n"
        "file_list.csv          every video: SHA-256 fingerprint, recording time, phone, current name\n\n"
        "No videos and no location data. Paths are relative to the repository. iPhone recording times are\n"
        "the start of recording; OnePlus phones write the end time (see recording_time_is).\n"
        f"Made {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by scripts/auto_bundle.py.\n")
    members["README.txt"] = readme.encode()

    for name, data in members.items():
        if name.endswith((".csv", ".json", ".md", ".html", ".txt")):
            hit = LOCATION_RE.search(data.decode("utf-8", "replace"))
            if hit:
                print(f"Stopped: {name} contains location-like text ({hit.group(0)!r}). Nothing written.")
                return 2
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(members.items()):
            z.writestr(name, data)
    tmp.rename(target)
    print(f"{target}  {target.stat().st_size / 1e6:.1f} MB, {len(members)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
