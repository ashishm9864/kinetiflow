"""Mark cassette regions once per holder setup and analyse many recordings with them.

Three steps (run from the project folder):

1. mark  - draw the regions once on one reference video per setup
           (e.g. the new CAD with fixed spots, the old CAD). Saves a template.
2. init  - scan a folder of videos and write manifest.csv: one row per
           cassette, with the best-matching template already filled in.
3. run   - analyse every row with src/pilot_analysis.py, nudging the regions
           for small phone/holder shifts, and write results.csv plus
           check_sheet.html (every video with its boxes drawn on it).

The per-cassette analysis is exactly analyze_recording() from
src/pilot_analysis.py; this script only supplies the regions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data_pipeline as pipeline  # noqa: E402
import pilot_analysis  # noqa: E402

REGIONS = ("test", "control", "background", "grey")
COLOURS = {"test": (0, 0, 255), "control": (0, 160, 0),
           "background": (255, 140, 0), "grey": (160, 160, 160)}
LABELS = {"test": "T", "control": "C", "background": "bg", "grey": "grey"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi"}
MANIFEST_FIELDS = ["video", "template", "match_score", "slot", "run_id",
                   "reaction_start_s", "endpoint_s", "sample", "known_ng_ml", "notes"]
RESULT_FIELDS = [
    "run_id", "needs_review", "video", "slot", "template", "sample", "known_ng_ml",
    "shift_dx_px", "shift_dy_px", "align_score", "batch_notes",
    "reaction_start_s", "endpoint_s", "recording_status", "control_status",
    "sampled_frames", "rejected_frames", "observed_span_s",
    "endpoint_complete", "endpoint_test_dn", "endpoint_test_sd_dn",
    "endpoint_control_dn", "endpoint_control_sd_dn", "early_estimate_dn",
    "max_grey_drift_dn", "n_warnings", "warnings", "error", "output_dir",
]


# ---------------------------------------------------------------- frames ---

def frame_at(video: Path, at_s: float | None) -> tuple[np.ndarray, float]:
    """Return the sampled frame closest to ``at_s`` seconds (last frame if shorter).

    ``at_s=None`` returns the first frame.
    """
    chosen = None
    for sample in pipeline.iter_frames(video, sample_hz=1.0):
        chosen = sample
        if at_s is None or sample.t_ms / 1000.0 >= at_s:
            break
    if chosen is None:
        raise ValueError(f"No frames in {video}")
    return chosen.frame, chosen.t_ms / 1000.0


def _grey_small(frame: np.ndarray, scale: float) -> np.ndarray:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    grey = grey.astype(np.float32)
    if scale != 1.0:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return grey


def estimate_shift(reference: np.ndarray, frame: np.ndarray) -> tuple[float, float, float]:
    """Translation (dx, dy) in pixels that moves reference content onto ``frame``.

    Uses phase correlation on a half-size greyscale image. Returns the
    correlation peak strength as a rough confidence score (0-1).
    """
    if reference.shape[:2] != frame.shape[:2]:
        raise ValueError("Frame size differs from the template")
    scale = 0.5
    a, b = _grey_small(reference, scale), _grey_small(frame, scale)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    return dx / scale, dy / scale, float(response)


def shift_roi(roi, dx: int, dy: int, frame_shape) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in roi)
    x, y = x + dx, y + dy
    height, width = frame_shape[:2]
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("Shifted region falls outside the frame")
    return x, y, w, h


def draw_regions(frame: np.ndarray, slots: dict, label_prefix: str = "") -> np.ndarray:
    out = pipeline._to_uint8_bgr(frame).copy()
    thickness = max(2, out.shape[1] // 600)
    for slot, regions in slots.items():
        for name, roi in regions.items():
            x, y, w, h = roi
            cv2.rectangle(out, (x, y), (x + w, y + h), COLOURS[name], thickness)
            cv2.putText(out, f"{label_prefix}{slot}:{LABELS[name]}", (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thickness, COLOURS[name], thickness)
    return out


# -------------------------------------------------------------- templates ---

def load_template(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    data["_path"] = str(Path(path).resolve())
    ref = Path(path).parent / data["reference_frame"]
    data["_reference"] = cv2.imread(str(ref), cv2.IMREAD_COLOR)
    if data["_reference"] is None:
        raise ValueError(f"Template reference image missing: {ref}")
    return data


def load_templates(folder: Path) -> dict[str, dict]:
    templates = {}
    for path in sorted(Path(folder).glob("*.json")):
        template = load_template(path)
        templates[template["name"]] = template
    if not templates:
        raise ValueError(f"No templates in {folder}; run the 'mark' step first")
    return templates


def cmd_mark(args) -> None:
    frame, used_s = frame_at(args.video, args.at_s)
    print(f"Marking on the frame at {used_s:.0f} s of {args.video.name}.")
    print("For each box: drag, then press ENTER/SPACE. Press C (empty box) on a grey "
          "or background prompt to reuse the previous cassette's box.")
    slots: dict[str, dict] = {}
    previous = None
    for slot in args.slots:
        regions = {}
        for name in REGIONS:
            canvas = draw_regions(frame, {**slots, slot: regions} if regions or slots else {})
            title = f"Cassette {slot}: draw {name.upper()} region"
            x, y, w, h = cv2.selectROI(title, canvas, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(title)
            if w == 0 or h == 0:
                if previous is not None and name in ("grey", "background"):
                    regions[name] = previous[name]
                    print(f"  {slot}:{name} reuses cassette {list(slots)[-1]}'s box")
                    continue
                raise SystemExit(f"No box drawn for {slot}:{name}; nothing saved.")
            regions[name] = (int(x), int(y), int(w), int(h))
        pilot_analysis._validate_distinct_rois(regions)
        slots[slot] = regions
        previous = regions
    args.out_dir.mkdir(parents=True, exist_ok=True)
    image_name = f"{args.name}_reference.png"
    cv2.imwrite(str(args.out_dir / image_name), frame)
    cv2.imwrite(str(args.out_dir / f"{args.name}_regions.png"), draw_regions(frame, slots))
    template = {
        "name": args.name, "source_video": str(args.video.resolve()),
        "reference_frame": image_name, "reference_time_s": used_s,
        "frame_size_wh": [int(frame.shape[1]), int(frame.shape[0])],
        "slots": {slot: {k: list(v) for k, v in regions.items()} for slot, regions in slots.items()},
    }
    path = args.out_dir / f"{args.name}.json"
    path.write_text(json.dumps(template, indent=2) + "\n")
    print(f"Saved {path} and {args.name}_regions.png (check the boxes in that image).")


# --------------------------------------------------------------- manifest ---

def best_template(video: Path, templates: dict[str, dict]) -> tuple[str, float]:
    best, best_score = "", -1.0
    for name, template in templates.items():
        try:
            frame, _ = frame_at(video, template.get("reference_time_s"))
            _, _, score = estimate_shift(template["_reference"], frame)
        except ValueError:
            continue
        if score > best_score:
            best, best_score = name, score
    return best, best_score


def cmd_init(args) -> None:
    templates = load_templates(args.templates)
    videos = sorted(p for p in args.videos.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise SystemExit(f"No videos found in {args.videos}")
    if args.manifest.exists():
        raise SystemExit(f"{args.manifest} exists; delete it or choose another name")
    rows = []
    for video in videos:
        name, score = best_template(video, templates)
        print(f"{video.name}: {name or 'NO MATCH'} (score {score:.2f})")
        slots = list(templates[name]["slots"]) if name else ["A"]
        for slot in slots:
            rows.append({"video": str(video.resolve()), "template": name,
                         "match_score": f"{score:.3f}", "slot": slot,
                         "run_id": f"{video.stem}_{slot}", "reaction_start_s": "",
                         "endpoint_s": "", "sample": "", "known_ng_ml": "", "notes": ""})
    with args.manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} cassette rows to {args.manifest}. Fill in reaction_start_s, "
          "sample and known_ng_ml, delete rows for empty slots, then run the 'run' step.")


# -------------------------------------------------------------------- run ---

def _number(value: str, default: float | None) -> float | None:
    value = (value or "").strip()
    return float(value) if value else default


def analyse_row(row: dict, template_path: str, opts: dict) -> dict:
    """Analyse one cassette. Runs in a worker process; never raises."""
    result = {k: "" for k in RESULT_FIELDS}
    result.update({k: row.get(k, "") for k in ("run_id", "video", "slot", "template",
                                                  "sample", "known_ng_ml")})
    out_root = Path(opts["out_dir"])
    try:
        template = load_template(Path(template_path))
        video = Path(row["video"])
        slot = row["slot"].strip()
        if slot not in template["slots"]:
            raise ValueError(f"Template {template['name']} has no cassette slot {slot!r}")
        start_s = _number(row.get("reaction_start_s"), None)
        notes = []
        if start_s is None:
            start_s = 0.0
            notes.append("reaction start not given; used 0 s")
        endpoint_s = _number(row.get("endpoint_s"), opts["endpoint_s"])
        result.update(reaction_start_s=start_s, endpoint_s=endpoint_s)

        frame, _ = frame_at(video, template.get("reference_time_s"))
        dx = dy = 0
        if opts["align"]:
            fdx, fdy, score = estimate_shift(template["_reference"], frame)
            result["align_score"] = round(score, 3)
            if score < opts["min_align_score"]:
                notes.append("weak alignment match; regions NOT shifted - check overlay")
            elif max(abs(fdx), abs(fdy)) > opts["max_shift_px"]:
                notes.append(f"shift {fdx:.0f},{fdy:.0f} px exceeds limit; NOT shifted - check overlay")
            else:
                dx, dy = int(round(fdx)), int(round(fdy))
        result.update(shift_dx_px=dx, shift_dy_px=dy)
        regions = {name: shift_roi(roi, dx, dy, frame.shape)
                   for name, roi in template["slots"][slot].items()}

        checks = out_root / "_checks"
        checks.mkdir(parents=True, exist_ok=True)
        first, _ = frame_at(video, None)
        early = draw_regions(first, {slot: regions})
        late = draw_regions(frame, {slot: regions})
        sheet = np.hstack([early, late])
        scale = min(1.0, 1400 / sheet.shape[1])
        sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(checks / f"{row['run_id']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

        run_dir = out_root / row["run_id"]
        result["output_dir"] = str(run_dir)
        metadata = {"run_id": row["run_id"], "slot": slot, "template": template["name"],
                    "template_file": template["_path"], "alignment_shift_px": [dx, dy],
                    "batch_notes": notes, "notes": row.get("notes", "")}
        analysed = pilot_analysis.analyze_recording(
            video, run_dir, test_roi=regions["test"], control_roi=regions["control"],
            background_roi=regions["background"], grey_roi=regions["grey"],
            endpoint_s=endpoint_s, early_window_s=opts["early_window_s"],
            reaction_start_s=start_s, metadata=metadata)
        summary = analysed["summary"]
        endpoint = summary.get("endpoint") or {}
        baseline = summary.get("prefix_persistence_baseline") or {}
        warnings = summary.get("warnings", [])
        result.update(
            recording_status=summary["recording_status"],
            control_status=summary["control_status"],
            sampled_frames=summary["sampled_frames"],
            rejected_frames=summary["rejected_frames"],
            observed_span_s="-".join(f"{v:.0f}" for v in summary["reaction_time_observation_span_s"]),
            endpoint_complete=summary["endpoint_window_complete"],
            endpoint_test_dn=endpoint.get("test_contrast_mean_dn", ""),
            endpoint_test_sd_dn=endpoint.get("test_contrast_sd_dn", ""),
            endpoint_control_dn=endpoint.get("control_contrast_mean_dn", ""),
            endpoint_control_sd_dn=endpoint.get("control_contrast_sd_dn", ""),
            early_estimate_dn=baseline.get("endpoint_estimate_test_contrast_dn", ""),
            max_grey_drift_dn=round(summary["max_grey_drift_dn"], 3),
            n_warnings=len(warnings), warnings=" | ".join(warnings),
        )
        result["batch_notes"] = "; ".join(notes)
        not_shifted = any("NOT shifted" in note for note in notes)
        result["needs_review"] = "YES - regions may be off the lines" if not_shifted else ""
    except Exception as exc:  # keep the batch going; the error is reported per row
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["needs_review"] = "YES - analysis failed"
    return result


def write_check_sheet(results: list[dict], out_dir: Path) -> Path:
    parts = ["<!doctype html><meta charset='utf-8'><title>KinetiFlow region check</title>",
             "<style>body{font-family:sans-serif;margin:20px}figure{margin:0 0 28px}"
             "img{max-width:100%;border:1px solid #ccc}.bad{color:#b00;font-weight:bold}"
             "figcaption{margin:4px 0}</style>",
             "<h1>Region check</h1><p>Left: first frame. Right: frame used for alignment. "
             "Red = test, green = control, orange = background, grey = grey patch. "
             "Every box should sit on the same spot in every video.</p>"]
    results = sorted(results, key=lambda r: not r["needs_review"])  # problems first
    for r in results:
        flag = " ".join(str(v) for v in (r["needs_review"], r["error"], r["batch_notes"]) if v)
        caption = (f"<b>{html.escape(r['run_id'])}</b> &middot; template {html.escape(str(r['template']))} "
                   f"&middot; shift {r['shift_dx_px']},{r['shift_dy_px']} px &middot; "
                   f"score {r['align_score']} &middot; {html.escape(str(r['recording_status']))}")
        if flag:
            caption += f"<br><span class='bad'>{html.escape(flag)}</span>"
        img = out_dir / "_checks" / f"{r['run_id']}.jpg"
        parts.append(f"<figure><figcaption>{caption}</figcaption>"
                     + (f"<img src='_checks/{img.name}'>" if img.exists() else "") + "</figure>")
    path = out_dir / "check_sheet.html"
    path.write_text("\n".join(parts))
    return path


def cmd_run(args) -> None:
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if (row.get("video") or "").strip()]
    if not rows:
        raise SystemExit("Manifest has no rows")
    ids = [row["run_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("run_id values must be unique")
    templates = {path.stem: path for path in sorted(args.templates.glob("*.json"))}
    names = {json.loads(p.read_text())["name"]: p for p in templates.values()}
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty; choose a new output folder")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    opts = {"out_dir": str(args.out_dir), "endpoint_s": args.endpoint_s,
            "early_window_s": args.early_window_s, "align": not args.no_align,
            "max_shift_px": args.max_shift_px, "min_align_score": args.min_align_score}
    jobs = []
    for row in rows:
        if row["template"] not in names:
            raise SystemExit(f"{row['run_id']}: unknown template {row['template']!r}")
        jobs.append((row, str(names[row["template"]])))
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(analyse_row, row, tpl, opts): row["run_id"] for row, tpl in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results[result["run_id"]] = result
            status = result["error"] or result["recording_status"]
            print(f"[{done}/{len(jobs)}] {result['run_id']}: {status}")
    ordered = [results[i] for i in ids]
    with (args.out_dir / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    sheet = write_check_sheet(ordered, args.out_dir)
    failed = sum(1 for r in ordered if r["error"])
    review = sum(1 for r in ordered if r["needs_review"])
    print(f"\nDone: {len(ordered)} cassettes, {failed} errors, {review} need review "
          "(listed first in the check sheet).")
    print(f"Results: {args.out_dir / 'results.csv'}\nCheck sheet: {sheet}")


# ------------------------------------------------------------------- main ---

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    mark = sub.add_parser("mark", help="draw regions once for a holder setup")
    mark.add_argument("video", type=Path)
    mark.add_argument("--name", required=True, help="template name, e.g. newcad or oldcad")
    mark.add_argument("--slots", nargs="+", default=["A"],
                      help="cassette positions in this holder, e.g. A B")
    mark.add_argument("--at-s", type=float, default=600.0,
                      help="video time to mark on; pick a time when both lines are visible")
    mark.add_argument("--out-dir", type=Path, default=ROOT / "templates")
    mark.set_defaults(func=cmd_mark)

    init = sub.add_parser("init", help="write a manifest for a folder of videos")
    init.add_argument("videos", type=Path)
    init.add_argument("--templates", type=Path, default=ROOT / "templates")
    init.add_argument("--manifest", type=Path, default=Path("manifest.csv"))
    init.set_defaults(func=cmd_init)

    run = sub.add_parser("run", help="analyse every cassette in the manifest")
    run.add_argument("manifest", type=Path)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--templates", type=Path, default=ROOT / "templates")
    run.add_argument("--endpoint-s", type=float, default=900.0,
                     help="default endpoint (s after reaction start) when the row leaves it blank")
    run.add_argument("--early-window-s", type=float, default=60.0)
    run.add_argument("--no-align", action="store_true", help="use template boxes unshifted")
    run.add_argument("--max-shift-px", type=float, default=60.0)
    run.add_argument("--min-align-score", type=float, default=0.05)
    run.add_argument("--jobs", type=int, default=2, help="videos analysed in parallel")
    run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
