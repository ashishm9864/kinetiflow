#!/usr/bin/env python3
"""Fully automatic batch analysis of phone recordings of Oscar Dengue NS1 cassettes.

    python scripts/auto_batch.py recordings/

Pilot/test recordings only; the pre-registered NS1 study scripts are not used or
changed. For every new video (identified by SHA-256) this finds the setup, each
cassette and its regions, each cassette's own start time, the liquid front and
the clearing time, tracks movement, runs the unchanged analyze_recording() per
cassette, and reports contrast at 2, 4, 6, 7, 10 and 15 min after that
cassette's start. Re-running analyses only new videos.

Outputs (default auto_batch_out/):
  results.csv, check_sheet.html, calibration_report.md  - rebuilt each run from the records below
  october_blanks.csv                                    - October 2026 blanks from saved traces (src/auto_october.py)
  cassettes.jsonl, ledger.jsonl                          - append-only master records
  samples_to_fill.csv                                    - fill in sample info for videos whose
                                                           names do not follow 2026-11-20_A-buffer_B-NS1-1000ng.mov
  runs/<run>/                                            - this run's copies of the rebuilt files
  cassettes/<video>_<slot>_<sha>/                        - analyze_recording outputs (trace, summary, report)
See docs/AUTO_BATCH.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auto_batch_core as core  # noqa: E402
import auto_boxcheck as boxcheck  # noqa: E402
import auto_report as report  # noqa: E402
import auto_october as october_blanks  # noqa: E402
import auto_frames as af  # noqa: E402
import auto_logbook as logbook  # noqa: E402
import auto_outputs as outputs  # noqa: E402
import auto_sources as srcinfo  # noqa: E402

TEMPLATES = ROOT / "templates" / "auto"


def _hashes(videos: list[Path], out_dir: Path) -> dict[Path, str]:
    """SHA-256 per video; a (path, size, mtime) memo avoids re-reading unchanged files."""
    memo_path = out_dir / "hash_memo.json"
    memo = json.loads(memo_path.read_text()) if memo_path.exists() else {}
    out = {}
    for video in videos:
        stat = video.stat()
        key = f"{video.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
        if key not in memo:
            memo[key] = af.file_sha256(video)
        out[video] = memo[key]
    memo_path.write_text(json.dumps(memo, indent=0))
    return out


def load_offsets() -> dict:
    data = json.loads((TEMPLATES / "line_offsets.json").read_text())
    return {k: float(v) for k, v in data.items() if k in ("newcad", "oldcad", "pooled")}


def load_setup_refs() -> dict:
    return {p.stem.replace("setup_", ""): np.load(p) for p in sorted(TEMPLATES.glob("setup_*.npy"))}


def latest_records(out_dir: Path) -> tuple[list[dict], dict]:
    """Cassette records of each video's latest successful run, and the latest ledger entry per video."""
    ledger = outputs.read_jsonl(out_dir / "ledger.jsonl")
    latest_ok, videos_latest = {}, {}
    for entry in ledger:
        if not entry.get("error"):
            latest_ok[entry["video_sha256"]] = entry["run_id"]
        videos_latest[entry["video_sha256"]] = entry
    cassettes = [c for c in outputs.read_jsonl(out_dir / "cassettes.jsonl")
                 if latest_ok.get(c["video_sha256"]) == c["run_id"]]
    return cassettes, videos_latest


def box_check(out_dir: Path, folder_hashes: dict[Path, str], log=print) -> int:
    """Box-on-line check, orientation and position for cassettes not checked yet."""
    cassettes, videos = latest_records(out_dir)
    paths = {}
    for video, sha in folder_hashes.items():
        paths.setdefault(sha, video)
    turns = {sha: e.get("canonical_turns", 0) for sha, e in videos.items()}
    return boxcheck.run(out_dir, cassettes, paths, turns, log=log)


def copy_model_v2_results(out_dir: Path, run_dir: Path) -> None:
    """MODEL_V2_RESULTS.md next to the report (section 12 points to it). A changed copy is kept as
    MODEL_V2_RESULTS.before_<time>.md before it is replaced."""
    src = ROOT / "docs" / "MODEL_V2_RESULTS.md"
    if not src.exists():
        return
    text = src.read_text()
    dest = out_dir / src.name
    if dest.exists() and dest.read_text() != text:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest.rename(out_dir / f"MODEL_V2_RESULTS.before_{stamp}.md")
    dest.write_text(text)
    (run_dir / src.name).write_text(text)


def rebuild(out_dir: Path, run_dir: Path, run_id: str, current: dict | None = None) -> list[dict]:
    """results.csv, check sheet and calibration report from the append-only records."""
    cassettes, videos_latest = latest_records(out_dir)
    rows = outputs.build_rows(cassettes, outputs.read_samples(out_dir), outputs.read_setup_corrections(out_dir),
                              boxcheck.read_checks(out_dir), outputs.read_orientation_checks(out_dir))
    for r in rows:   # files may have been renamed or moved since they were analysed
        r["current_file"] = (current or {}).get(r.get("video_sha256", ""), "(not in the folder now)")
    october, dropped = october_blanks.load(ROOT)          # saved traces only; empty if data/ is absent
    copy_model_v2_results(out_dir, run_dir)
    for name, writer in (("results.csv", lambda p: outputs.write_results(rows, p)),
                         ("october_blanks.csv", lambda p: october_blanks.write_csv(october, p) if october else None),
                         ("check_sheet.html", lambda p: outputs.write_check_sheet(
                             rows, list(videos_latest.values()), out_dir, p, run_id)),
                         ("calibration_report.md", lambda p: report.write_report(
                             rows, p, run_id, october=october, october_dropped=dropped))):
        writer(run_dir / name)
        if name == "check_sheet.html":  # the run copy points at ../../pictures
            text = (run_dir / name).read_text().replace("src='pictures/", "src='../../pictures/")
            (run_dir / name).write_text(text)
        writer(out_dir / name)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder with the recordings (read only)")
    parser.add_argument("--out", type=Path, default=ROOT / "auto_batch_out", help="output folder")
    parser.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                        help="videos analysed in parallel (each needs ~3.5 GB of temporary disk)")
    parser.add_argument("--cache-dir", type=Path, help="temporary decoded frames (default <out>/_cache)")
    parser.add_argument("--keep-cache", action="store_true", help="keep decoded frames after analysis")
    parser.add_argument("--rebuild-only", action="store_true",
                        help="only rebuild results/check sheet/report (e.g. after filling samples_to_fill.csv)")
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"{folder} is not a folder")
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cache_root = (args.cache_dir or out_dir / "_cache").expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    videos = srcinfo.list_videos(folder)
    print(f"{len(videos)} videos in {folder}")
    hashes = _hashes(videos, out_dir)
    done = outputs.done_hashes(out_dir)
    todo, seen, duplicates = [], set(), []
    for video in videos:
        sha = hashes[video]
        if sha in done:
            continue
        if sha in seen:
            duplicates.append(video.name)
            continue
        seen.add(sha)
        todo.append(video)
    if duplicates:
        print("Identical copies skipped (same SHA-256 as another file): " + ", ".join(duplicates))
    print(f"{len(videos) - len(todo) - len(duplicates)} already analysed; {len(todo)} new.")

    if todo and not args.rebuild_only:
        offsets, refs = load_offsets(), load_setup_refs()
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(core.analyse_video, str(v), str(out_dir), str(cache_root), run_id, offsets,
                                   refs, args.keep_cache, hashes[v]): v for v in todo}
            for i, future in enumerate(as_completed(futures), 1):
                video = futures[future]
                result = future.result()
                info = result["video"]
                entry = {"video_sha256": info.get("video_sha256", hashes[video]), "video": video.name,
                         "video_path": str(video), "run_id": run_id, "error": result["error"],
                         "analysed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "n_cassettes": len(result["cassettes"]), **{k: v for k, v in info.items()
                                                                     if k not in ("video", "video_path")}}
                outputs.append_jsonl(out_dir / "ledger.jsonl", [entry])
                outputs.append_jsonl(out_dir / "cassettes.jsonl", result["cassettes"])
                if result.get("traceback"):
                    (run_dir / f"error_{entry['video_sha256'][:12]}.txt").write_text(result["traceback"])
                if srcinfo.parse_filename(video) is None and result["cassettes"]:
                    rel = video.relative_to(folder) if video.is_relative_to(folder) else video
                    date = logbook.recording_date(info.get("creation_time", ""))
                    base = {"video": video.name, "video_sha256": entry["video_sha256"], "current_file": str(rel),
                            "series": logbook.series_for(date), "recording_date": date,
                            "phone": info.get("device", ""), "notes": ""}
                    sheet, remarks = logbook.sheet_rows(video.name, [c["slot"] for c in result["cassettes"]], base)
                    thumbs = {c["slot"]: c.get("thumbnail", "") for c in result["cassettes"]}
                    for row in sheet:
                        row["thumbnail"] = thumbs.get(row["slot"], "")
                        row["notes"] = "; ".join(remarks)
                    outputs.append_sample_rows(out_dir, sheet)
                    if remarks:
                        print(f"    sample sheet, {video.name}: " + "; ".join(remarks), flush=True)
                status = result["error"] or f"{len(result['cassettes'])} cassette(s), setup {info.get('setup')}"
                print(f"[{i}/{len(todo)}] {video.name}: {status}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if not args.keep_cache and cache_root.exists() and not any(cache_root.iterdir()):
        shutil.rmtree(cache_root, ignore_errors=True)
    if not args.rebuild_only:
        n_checked = box_check(out_dir, hashes)
        if n_checked:
            print(f"Box-on-line check done for {n_checked} cassette(s) (box_check.csv).")
    current = {}
    for video, sha in hashes.items():
        current.setdefault(sha, str(video.relative_to(folder)))
    rows = rebuild(out_dir, run_dir, run_id, current)
    flagged = sum(1 for r in rows if outputs.problems(r))
    unfilled = sum(1 for r in rows if r["sample_source"] == "not filled in")
    print(f"\n{len(rows)} cassettes in results ({flagged} with problems, listed first in the check sheet).")
    if unfilled:
        print(f"{unfilled} cassettes need sample info: fill in {out_dir / 'samples_to_fill.csv'} and run again.")
    print(f"Results:      {out_dir / 'results.csv'}\nCheck sheet:  {out_dir / 'check_sheet.html'}\n"
          f"Calibration:  {out_dir / 'calibration_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
