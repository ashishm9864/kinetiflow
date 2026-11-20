#!/usr/bin/env python3
"""Compare automatic regions, start times and contrasts with hand-marked ones.

1. Mark regions by hand (once per validation video) with the existing tool:
     python scripts/batch_regions.py mark "recordings/RECO /IMG_7911.MOV" --name manual_IMG_7911 \
         --slots A B --at-s 1200 --out-dir validation/manual
   Slot rule: turn the picture in your head so the wells point right; A = upper, B = lower.
2. Write validation/manual_starts.csv with columns video,slot,start_s
   (video = the file name as it is now; start_s = video time in seconds when the liquid
   first touches that cassette's well). Automatic rows are matched by SHA-256, so renames are fine.
3. Run:
     python scripts/auto_batch_validate.py --manual-dir validation/manual \
         --starts validation/manual_starts.csv --auto auto_batch_out --out validation/report.md

The hand-marked regions and start are run through the same unchanged
analyze_recording() and the same time-point code, so DN differences come only
from region placement and start time. Tolerances are fixed below and are not
tuned on the data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auto_frames as af  # noqa: E402
import auto_signals as sig  # noqa: E402
import pilot_analysis  # noqa: E402

TOL_PX = 3.0      # box centre, across the lines
TOL_S = 3.0       # start time
TOL_DN = 0.5      # contrast at a time point


def _centre(roi):
    x, y, w, h = roi
    return x + w / 2.0, y + h / 2.0


def _roi(text):
    return tuple(int(v) for v in str(text).split())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manual-dir", type=Path, required=True)
    p.add_argument("--starts", type=Path, required=True)
    p.add_argument("--auto", type=Path, default=ROOT / "auto_batch_out")
    p.add_argument("--recordings", type=Path, default=ROOT / "recordings")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    # matched by the video's SHA-256, so renaming a file after the automatic run does not matter
    auto = {(r["video_sha256"], r["slot"]): r for r in csv.DictReader((args.auto / "results.csv").open())}
    sha_of = {}
    starts = {(r["video"], r["slot"]): float(r["start_s"]) for r in csv.DictReader(args.starts.open())}
    work = args.out.parent / "manual_runs"
    lines = ["# Automatic vs hand-marked: validation", "",
             f"Tolerances (fixed before looking): box centre across the lines ≤ {TOL_PX:g} px, "
             f"start ≤ {TOL_S:g} s, contrast ≤ {TOL_DN:g} DN.", "",
             "| video | slot | C centre Δ across / along (px) | T centre Δ across / along (px) | start Δ (s) | "
             "worst test Δ (DN) | worst control Δ (DN) | within tolerance |", "|---|---|---|---|---|---|---|---|"]
    detail = []
    for path in sorted(args.manual_dir.glob("*.json")):
        template = json.loads(path.read_text())
        source = Path(template["source_video"])
        if not source.exists():
            source = next(args.recordings.rglob(source.name))
        video = source.name
        if source not in sha_of:
            sha_of[source] = af.file_sha256(source)
        for slot, regions in template["slots"].items():
            a = auto.get((sha_of[source], slot))
            if a is None:
                lines.append(f"| {video} | {slot} | no automatic row | | | | | no |")
                continue
            out = {}
            vertical_lines = regions["control"][2] < regions["control"][3]   # tall boxes: lines run up-down
            for name in ("control", "test"):
                (mx, my), (ax, ay) = _centre(regions[name]), _centre(_roi(a[f"roi_{name}_xywh"]))
                across, along = (ax - mx, ay - my) if vertical_lines else (ay - my, ax - mx)
                out[name] = (across, along)
            start_m = starts.get((video, slot), math.nan)
            start_a = float(a["start_s"]) if a["start_s"] not in ("", None) else math.nan
            d_start = start_a - start_m
            # manual regions + manual start through the same analysis
            run_dir = work / f"{Path(video).stem}_{slot}"
            dn_test = dn_control = math.nan
            if math.isfinite(start_m) and not (run_dir / "trace.csv").exists():
                pilot_analysis.analyze_recording(
                    source, run_dir, test_roi=tuple(regions["test"]),
                    control_roi=tuple(regions["control"]), background_roi=tuple(regions["background"]),
                    grey_roi=tuple(regions["grey"]), endpoint_s=900.0, early_window_s=60.0,
                    reaction_start_s=start_m, metadata={"run_id": f"manual_{video}_{slot}"})
            if (run_dir / "trace.csv").exists():
                trace = pd.read_csv(run_dir / "trace.csv")
                cl = sig.clearing(trace)
                tp = sig.time_points(trace, clearing_s=cl["clearing_s"])
                diffs_t, diffs_c = [], []
                for m in sig.TIME_POINTS_MIN:
                    for line, store in (("test", diffs_t), ("control", diffs_c)):
                        mv, av = tp.get(f"{line}_{m}min_dn"), a.get(f"{line}_{m}min_dn")
                        if mv not in ("", None) and av not in ("", None):
                            store.append(float(av) - float(mv))
                            detail.append(f"| {video} | {slot} | {m} min | {line} | {float(mv):.2f} | {float(av):.2f} | {float(av) - float(mv):+.2f} |")
                dn_test = max(diffs_t, key=abs) if diffs_t else math.nan
                dn_control = max(diffs_c, key=abs) if diffs_c else math.nan
            ok = (abs(out["control"][0]) <= TOL_PX and abs(out["test"][0]) <= TOL_PX
                  and (not math.isfinite(d_start) or abs(d_start) <= TOL_S)
                  and math.isfinite(d_start)
                  and all(not math.isfinite(v) or abs(v) <= TOL_DN for v in (dn_test, dn_control)))
            f = lambda v, d=1: "–" if not math.isfinite(v) else f"{v:+.{d}f}"
            lines.append(f"| {video} | {slot} | {f(out['control'][0])} / {f(out['control'][1])} | "
                         f"{f(out['test'][0])} / {f(out['test'][1])} | {f(d_start)} | {f(dn_test, 2)} | "
                         f"{f(dn_control, 2)} | {'yes' if ok else '**no**'} |")
    lines += ["", "Δ = automatic − manual. Across = across the lines (moves a box off its line); along = along the line.",
              "", "## Contrast at each time point", "", "| video | slot | time | line | manual | automatic | Δ |",
              "|---|---|---|---|---|---|---|"] + detail + [""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(args.out.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
