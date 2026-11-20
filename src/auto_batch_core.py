"""Analyse one video end to end: regions, start, movement, analyze_recording, measurements.

Runs inside a worker process. Never modifies the recording; every output goes to
a new folder named after the video's SHA-256, and an existing folder is an error.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import traceback

import cv2
import numpy as np
import pandas as pd

import auto_frames as af
import auto_regions as ar
import auto_signals as sig
import auto_sources as src_info
import pilot_analysis

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"endpoint_s": 900.0, "early_window_s": 60.0, "endpoint_half_window_s": 5.0,
            "sample_hz": 1.0, "max_grey_drift_dn": 3.0}
LOW_CONFIDENCE = 0.3
MODULES = ("auto_frames.py", "auto_regions.py", "auto_signals.py", "auto_sources.py", "auto_batch_core.py")
SETUP_FRAME_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)   # setup is judged on these frames plus the last ones
MAX_CASSETTES = 3   # the run plan put up to three cassettes in a run (slots A, B, C top to bottom)


def software_fingerprint() -> dict:
    return {name: hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() for name in MODULES}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _median_frame(cache: af.FrameCache, idx) -> np.ndarray:
    return np.median(np.stack([cache.gray(i) for i in idx]), axis=0).astype(np.uint8)


# ---------------------------------------------------------- batch fallback ---

def _batch_template_fallback(late_gray: np.ndarray, templates_dir: Path):
    """Regions from the saved batch_regions templates plus their alignment step.

    Returns (template name, align score, {slot: regions}) or None.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import batch_regions as br  # noqa: E402
    best = None
    for path in sorted(Path(templates_dir).glob("*.json")):
        try:
            template = br.load_template(path)
            ref = template["_reference"]
            if ref.shape[:2] != late_gray.shape[:2]:
                continue
            frame = cv2.cvtColor(late_gray, cv2.COLOR_GRAY2BGR)
            dx, dy, score = br.estimate_shift(ref, frame)
            if best is None or score > best[1]:
                best = (template, score, dx, dy)
        except (ValueError, KeyError, OSError):
            continue
    if best is None:
        return None
    template, score, dx, dy = best
    if score < 0.05 or max(abs(dx), abs(dy)) > 60:
        return None
    slots = {}
    for slot, regions in template["slots"].items():
        try:
            slots[slot] = {name: br.shift_roi(roi, int(round(dx)), int(round(dy)), late_gray.shape)
                           for name, roi in regions.items()}
        except ValueError:
            continue
    return template["name"], float(score), slots


# ------------------------------------------------------------- main entry ---

def analyse_video(video: str, out_dir: str, cache_root: str, run_id: str, offsets: dict,
                  setup_refs: dict, keep_cache: bool = False, sha256: str | None = None) -> dict:
    """Returns {'video': {...}, 'cassettes': [ {...}, ... ], 'error': str}."""
    video_path = Path(video)
    out = {"video": {"video": video_path.name, "video_path": str(video_path)}, "cassettes": [], "error": ""}
    cache_dir = None
    try:
        sha = sha256 or af.file_sha256(video_path)
        out["video"]["video_sha256"] = sha
        out["video"].update(src_info.probe(video_path))
        out["video"]["source_kind"] = src_info.source_kind(video_path)
        out["video"]["filename_note"] = src_info.filename_note(video_path)
        cache_dir = Path(cache_root) / sha[:16]
        cache = af.decode_to_cache(video_path, cache_dir, sha256=sha)
        out["video"]["sampled_seconds"] = round(float(cache.t_s[-1]), 1)
        out["cassettes"] = _analyse_cassettes(cache, video_path, sha, Path(out_dir), run_id, offsets,
                                              setup_refs, out["video"])
    except Exception as exc:  # report and keep the batch going
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=6)
    finally:
        if cache_dir is not None and cache_dir.exists() and not keep_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)  # our own temporary decode, never a recording
    return out


def _analyse_cassettes(cache, video_path, sha, out_dir, run_id, offsets, setup_refs, vinfo) -> list[dict]:
    n = len(cache)
    late = _median_frame(cache, range(max(0, n - 5), n))
    early = _median_frame(cache, range(0, min(3, n)))
    templates = ar.load_templates()
    _, layout = ar.load_cassette_template()
    k, cassettes = ar.find_cassettes(late, templates, max_cassettes=MAX_CASSETTES)
    ar.assign_slots(cassettes)
    E = np.ascontiguousarray(ar.canonical(early, k))
    L = np.ascontiguousarray(ar.canonical(late, k))
    orig_shape = late.shape

    # setup: two cassettes can only be the New CAD; otherwise compare surroundings on frames spread
    # through the video (the last frames alone misled it when the lamp went off or exposure changed)
    spread = sorted({min(n - 1, int(n * q)) for q in SETUP_FRAME_FRACTIONS})
    descs = [ar.surround_descriptor(g, cassettes, k) for g in [cache.gray(i) for i in spread] + [late]]
    setup, setup_margin, setup_scores = ar.classify_setup(descs, setup_refs) if setup_refs else ("unknown", 0.0, {})
    if len(cassettes) >= 2:
        setup, setup_conf = "newcad", 1.0
        setup_method = "two cassettes side by side (only the New CAD holds two)"
    else:
        setup_conf = float(np.clip(setup_margin / 0.2, 0, 1))
        setup_method = f"surroundings on {len(descs)} frames compared with reference frames " + json.dumps(
            {k2: round(v, 3) for k2, v in setup_scores.items()})
    vinfo.update(setup=setup, setup_confidence=round(setup_conf, 2), setup_method=setup_method,
                 n_cassettes_detected=len(cassettes), canonical_turns=k)

    offset_px = offsets.get(setup, offsets.get("pooled"))
    if not cassettes:
        return _fallback_rows(cache, video_path, sha, out_dir, run_id, vinfo, late)
    rows = []
    for c in cassettes:
        ar.place_layout(c, layout)
        E_c, c.early_shift = ar.align_early(c, E, L)
        ar.refine_window(c, E_c, L)
        ar.find_control(c, E_c, L, layout)
        c.confidence = ar.confidence(c)
        ar.place_regions(c, offset_px)
    # ---- per-second signals. Pass 1: where is each cassette in every frame (relative to the
    # last frames)? Pass 2: well and upstream-membrane brightness sampled at that position,
    # so a cassette that is bumped while the sample goes in is still watched in the right place.
    h_c, w_c = L.shape
    per = []
    for c in cassettes:
        cx, cy, ri, ro = c.well
        well_visible = (cx - ri >= 0 and cy - ri >= 0 and cx + ri < w_c and cy + ri < h_c)
        rr = int(math.ceil(0.8 * ri))
        dy_, dx_ = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        disk = dy_ ** 2 + dx_ ** 2 <= (0.8 * ri) ** 2
        x, y, w, h = c.window
        up = (x + int(0.85 * w), y + h // 4, max(3, int(0.12 * w)), max(3, h // 2))
        up = (min(up[0], w_c - up[2]), up[1], up[2], up[3])
        gx = int(max(0, c.grey[0] - 30))
        x1 = int(min(w_c, c.well[0] + ro + 10))
        y0 = int(max(0, y + h / 2 - 120 * c.scale)); y1 = int(min(h_c, y + h / 2 + 120 * c.scale))
        crop_box = (gx, y0, x1, y1)
        ref_crop = L[y0:y1, gx:x1]
        per.append({"mask": disk if well_visible else None, "disk": (dy_[disk], dx_[disk]), "well_c": (cx, cy),
                    "well_visible": well_visible, "up": up, "box": crop_box,
                    "ref": ref_crop.astype(np.float32),
                    "win": cv2.createHanningWindow((x1 - gx, y1 - y0), cv2.CV_32F),
                    "well": np.full(n, np.nan), "mem": np.full(n, np.nan), "track": np.zeros((n, 3))})
    for i in range(n):
        G = ar.canonical(cache.gray(i), k)
        for c, p in zip(cassettes, per):
            bx0, by0, bx1, by1 = p["box"]
            crop = np.ascontiguousarray(G[by0:by1, bx0:bx1], dtype=np.float32)
            (dx, dy), r = cv2.phaseCorrelate(p["ref"], crop, p["win"])
            p["track"][i] = (dx, dy, r)
    for p in per:   # smoothed, trusted position per frame (last trusted value carried over)
        ok = p["track"][:, 2] >= sig.MIN_TRACK_RESPONSE
        pos = np.zeros((n, 2))
        if ok.any():
            idx = np.flatnonzero(ok)
            for col in (0, 1):
                sm = sig._median_filter(p["track"][idx, col], 5)
                pos[:, col] = np.interp(np.arange(n), idx, sm)
        p["pos"] = np.round(pos).astype(int)
    for i in range(n):
        G = ar.canonical(cache.gray(i), k)
        for c, p in zip(cassettes, per):
            ox, oy = p["pos"][i]
            if p["mask"] is not None:
                cx, cy = p["well_c"]
                ys = np.clip(int(round(cy)) + oy + p["disk"][0], 0, h_c - 1)
                xs = np.clip(int(round(cx)) + ox + p["disk"][1], 0, w_c - 1)
                p["well"][i] = float(G[ys, xs].mean())
            ux, uy, uw, uh = p["up"]
            ux, uy = int(np.clip(ux + ox, 0, w_c - uw)), int(np.clip(uy + oy, 0, h_c - uh))
            p["mem"][i] = float(G[uy:uy + uh, ux:ux + uw].mean())
    t = cache.t_s
    for c, p in zip(cassettes, per):
        rows.append(_one_cassette(c, p, t, cache, video_path, sha, out_dir, run_id, vinfo, orig_shape,
                                  k, L, offset_px))
    _write_track_file(out_dir, sha, cassettes, per, t)
    return rows


def _fallback_rows(cache, video_path, sha, out_dir, run_id, vinfo, late) -> list[dict]:
    """No cassette found automatically: saved batch_regions templates plus alignment.

    Without the cassette layout there is no well or membrane signal, so no start
    time is detected; the rows are flagged and stay out of the calibration.
    """
    fb = _batch_template_fallback(late, ROOT / "templates")
    if fb is None:
        raise ValueError("no cassette found automatically and no saved template matches this video")
    name, score, slots = fb
    rows = []
    for slot, rois in slots.items():
        row = {"video": video_path.name, "video_sha256": sha, "slot": slot, "run_id": run_id,
               "analysed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "setup": name, "setup_confidence": round(score, 3), "phone": vinfo.get("device", ""),
               "source_kind": vinfo.get("source_kind", ""), "recompressed_suspect": vinfo.get("recompressed_suspect", ""),
               "video_length_s": vinfo.get("sampled_seconds"), "filename_note": vinfo.get("filename_note", ""),
               "region_method": f"batch_regions template '{name}' + alignment", "region_confidence": round(score, 3),
               "start_s": "", "exclusion_reason": "regions from fallback template; no start time detected",
               "flags": "no cassette found automatically; regions from the saved template; start not detected - mark it by hand"}
        row.update({f"roi_{k}_xywh": " ".join(str(v) for v in roi) for k, roi in rois.items()})
        run_dir = out_dir / "cassettes" / f"{Path(video_path).stem[:40].strip().replace(' ', '_')}_{slot}_{sha[:8]}"
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} exists; earlier outputs are never overwritten")
        try:
            result = af.replayed_analyze_recording(
                cache, video_path, run_dir, test_roi=rois["test"], control_roi=rois["control"],
                background_roi=rois["background"], grey_roi=rois["grey"], reaction_start_s=0.0,
                metadata=_jsonable({"run_id": f"{Path(video_path).stem}_{slot}", "video_sha256": sha, "slot": slot,
                                    "auto_batch": {"region_method": row["region_method"], "start": None}}),
                **SETTINGS)
            row.update(analysis_dir=str(run_dir), recording_status=result["summary"]["recording_status"],
                       sampled_frames=result["summary"]["sampled_frames"],
                       rejected_frames=result["summary"]["rejected_frames"])
        except ValueError as exc:
            row["flags"] += f"; analysis failed: {exc}"
        for minute in sig.TIME_POINTS_MIN:
            row[f"test_{minute}min_dn"] = row[f"control_{minute}min_dn"] = ""
            row[f"why_empty_{minute}min"] = "no start time"
        rows.append(row)
    return rows


def _write_track_file(out_dir, sha, cassettes, per, t):
    folder = out_dir / "tracks"
    folder.mkdir(parents=True, exist_ok=True)
    data = {"t_s": t}
    for c, p in zip(cassettes, per):
        data[f"{c.slot}_shift_across_px"] = p["track"][:, 0]
        data[f"{c.slot}_shift_along_px"] = p["track"][:, 1]
        data[f"{c.slot}_track_response"] = p["track"][:, 2]
        data[f"{c.slot}_well_dn"] = p["well"]
        data[f"{c.slot}_upstream_membrane_dn"] = p["mem"]
    path = folder / f"{sha[:16]}.csv"
    if not path.exists():
        pd.DataFrame(data).to_csv(path, index=False)


def _one_cassette(c, p, t, cache, video_path, sha, out_dir, run_id, vinfo, orig_shape, k, L, offset_px) -> dict:
    row = {"video": video_path.name, "video_sha256": sha, "slot": c.slot, "run_id": run_id,
           "analysed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "setup": vinfo.get("setup"), "setup_confidence": vinfo.get("setup_confidence"),
           "phone": vinfo.get("device", ""), "source_kind": vinfo.get("source_kind", ""),
           "recompressed_suspect": vinfo.get("recompressed_suspect", ""),
           "video_length_s": vinfo.get("sampled_seconds"), "filename_note": vinfo.get("filename_note", ""),
           "region_method": "auto", "region_confidence": c.confidence,
           "template_match": round(c.match_score, 3), "control_line_snr": round(c.control_snr, 1),
           "measured_c_to_t_px": round(c.c_to_t_px, 1) if np.isfinite(c.c_to_t_px) and c.test_peak_snr >= 15 else "",
           "c_to_t_used_px": round(offset_px * c.scale, 1), "flags": []}
    flags = row["flags"]
    flags += [n for n in c.notes if n.startswith("cassette partly")]
    if c.confidence < LOW_CONFIDENCE:
        flags.append(f"low region confidence ({c.confidence:.2f})")
    # ---- start
    start = sig.detect_start(t, p["well"] if p["mask"] is not None else None, p["mem"], p["well_visible"])
    row.update({k2: (round(v, 1) if isinstance(v, float) and math.isfinite(v) else ("" if isinstance(v, float) else v))
                for k2, v in start.items()})
    start_s = start["start_s"]
    if start["start_flag"]:
        flags.append(start["start_flag"])
    # ---- movement during this cassette's measurement period (shift relative to the last frames)
    across, along, resp = p["track"][:, 0], p["track"][:, 1], p["track"][:, 2]
    move = sig.classify_movement(t, across, along, resp, start_s)
    for k2 in ("move_type", "move_total_across_px", "move_total_along_px", "move_jump_s", "move_jump_across_px",
               "move_jump_along_px", "move_jump_at_sample", "move_jump_after_start_s", "move_drift_from_s",
               "move_track_frames", "move_flag"):
        v = move[k2]
        row[k2] = (round(v, 2) if isinstance(v, float) and math.isfinite(v) else ("" if isinstance(v, float) else v))
    valid_from, valid_until = -math.inf, math.inf
    shift = (0, 0)
    if move["move_type"] == "unknown":
        flags.append(move["move_flag"])
    elif move["move_type"] != "none" and not math.isfinite(start_s):
        flags.append(move["move_flag"] + " (no start time, so regions left where the cassette ends up)")
    elif move["move_type"] != "none":
        # regions where the cassette sits after its jump, or at its start
        shift = (int(round(move["ref_across"])), int(round(move["ref_along"])))
        if math.isfinite(move["valid_from_video_s"]):
            valid_from = move["valid_from_video_s"] - start_s
        if math.isfinite(move["valid_until_video_s"]):
            valid_until = move["valid_until_video_s"] - start_s
        note = []
        if "jump" in move["move_type"]:
            note.append("regions placed after the jump, earlier frames not used")
        if "drift" in move["move_type"]:
            note.append(f"time points after {move['valid_until_video_s']:.0f} s (video time) left empty")
        flags.append(move["move_flag"] + ": " + "; ".join(note))
    else:
        shift = (int(round(move["ref_across"])), int(round(move["ref_along"]))) if math.isfinite(start_s) else (0, 0)
    row["regions_shift_from_last_frame_px"] = f"{shift[0]} {shift[1]}"
    row["valid_from_s"] = round(valid_from, 1) if math.isfinite(valid_from) else ""
    row["valid_until_s"] = round(valid_until, 1) if math.isfinite(valid_until) else ""
    regions = {name: (x + shift[0], y + shift[1], w, h) for name, (x, y, w, h) in c.regions.items()}
    c.regions = regions
    ar.to_original(c, orig_shape)
    rois = c.regions_original
    # ---- region sanity
    try:
        pilot_analysis._validate_distinct_rois(rois)
        for roi in rois.values():
            x, y, w, h = roi
            if x < 0 or y < 0 or x + w > orig_shape[1] or y + h > orig_shape[0]:
                raise ValueError("a region falls outside the frame")
    except ValueError as exc:
        flags.append(f"regions unusable: {exc}")
        row["exclusion_reason"] = "regions could not be placed"
        row["flags"] = "; ".join(flags)
        return row
    row.update({f"roi_{name}_xywh": " ".join(str(v) for v in roi) for name, roi in rois.items()})
    # ---- streaks (late frame, canonical)
    streak = sig.streakiness(L, c.window, c.control_x, c.test_x)
    row["streak_dn"] = round(streak, 1) if math.isfinite(streak) else ""
    if math.isfinite(streak) and abs(streak) > sig.STREAK_DN:
        flags.append(f"uneven background across the strip ({streak:+.1f} DN, upper vs lower third)")
    # ---- unchanged per-cassette analysis on the cached frames
    run_dir = out_dir / "cassettes" / f"{Path(video_path).stem[:40].strip().replace(' ', '_')}_{c.slot}_{sha[:8]}"
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; earlier outputs are never overwritten")
    start_for_analysis = start_s if math.isfinite(start_s) else 0.0
    metadata = _jsonable({
        "run_id": f"{Path(video_path).stem}_{c.slot}", "video_sha256": sha, "slot": c.slot,
        "setup": vinfo.get("setup"), "phone": vinfo.get("device", ""),
        "auto_batch": {"batch_run": run_id, "region_method": row["region_method"],
                       "region_confidence": c.confidence, "canonical_turns": k,
                       "cassette": c.to_json() | {"regions_original": rois},
                       "start": start, "movement": move, "regions_shift_px": shift,
                       "c_to_t_used_px": offset_px * c.scale,
                       "start_used_for_analysis_s": start_for_analysis,
                       "software_sha256": software_fingerprint()},
    })
    result = af.replayed_analyze_recording(
        cache, video_path, run_dir, test_roi=rois["test"], control_roi=rois["control"],
        background_roi=rois["background"], grey_roi=rois["grey"], reaction_start_s=start_for_analysis,
        metadata=metadata, **SETTINGS)
    summary = result["summary"]
    row["analysis_dir"] = str(run_dir)
    row["recording_status"] = summary["recording_status"]
    row["sampled_frames"] = summary["sampled_frames"]
    row["rejected_frames"] = summary["rejected_frames"]
    trace = pd.read_csv(run_dir / "trace.csv")
    row["grey_max_dn"] = round(float(trace.grey_mean_dn.max()), 1)
    row["grey_min_dn"] = round(float(trace.grey_mean_dn.min()), 1)
    row["grey_clipped_max_fraction"] = round(float(trace.grey_clipped_fraction.max()), 4)
    if row["rejected_frames"]:
        flags.append(f"{row['rejected_frames']} of {row['sampled_frames']} frames failed grey-reference screening (> 3 DN)")
    if row["grey_clipped_max_fraction"] >= 0.05:
        flags.append("grey reference clips (>= 250 DN) in some frames")
    # ---- front, clearing, time points (only with a detected start)
    if math.isfinite(start_s):
        ft = sig.front_times(trace)
        row.update(ft)
        if not ft["front_at_control_s"]:
            flags.append("front never reached the control line (" + ft["front_at_control_note"] + ")")
        cl = sig.clearing(trace)
        row.update({k2: (round(v, 1) if isinstance(v, float) and math.isfinite(v) else ("" if isinstance(v, float) else v))
                    for k2, v in cl.items()})
        if cl["clearing_flag"]:
            flags.append(cl["clearing_flag"])
        tp = sig.time_points(trace, clearing_s=cl["clearing_s"], valid_from_s=valid_from, valid_until_s=valid_until)
        row.update(tp)
    else:
        for minute in sig.TIME_POINTS_MIN:
            row[f"test_{minute}min_dn"] = row[f"control_{minute}min_dn"] = ""
            row[f"why_empty_{minute}min"] = "no start time"
    reached = [m for m in sig.TIME_POINTS_MIN
               if math.isfinite(start_s) and float(trace.t_seconds.iloc[-1]) >= 60 * m + sig.TIME_POINT_HALF_S]
    row["last_time_point_reached_min"] = reached[-1] if reached else ""
    row["flags"] = "; ".join(flags)
    _pictures(c, row, cache, trace, out_dir, start_s, rois, orig_shape, k)
    return row


# ------------------------------------------------------------- pictures ---

COLOURS = {"test": (0, 0, 255), "control": (0, 170, 0), "background": (255, 140, 0), "grey": (200, 0, 200)}


def _cassette_box_original(c, orig_shape, k):
    x0 = int(c.grey[0] - 25)
    x1 = int(c.well[0] + c.well[3] + 10)
    y, h = c.window[1], c.window[3]
    yc = y + h / 2
    half = int(110 * c.scale)
    rect = (x0, int(yc - half), x1 - x0, 2 * half)
    x, y, w, h = ar.rect_to_original(rect, k, orig_shape)
    H, W = orig_shape
    x0, y0 = max(0, x), max(0, y)
    return x0, y0, min(W, x + w) - x0, min(H, y + h) - y0


def _draw(frame, rois, box, k=0):
    """Crop around the cassette, boxes drawn, turned so the wells point right."""
    img = frame.copy()
    for name, (x, y, w, h) in rois.items():
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), COLOURS[name], 2)
    x, y, w, h = box
    crop = np.ascontiguousarray(np.rot90(img[y:y + h, x:x + w], k))
    scale = 420 / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _pictures(c, row, cache, trace, out_dir, start_s, rois, orig_shape, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pics = out_dir / "pictures"
    pics.mkdir(parents=True, exist_ok=True)
    stem = f"{row['video_sha256'][:12]}_{c.slot}"
    box = _cassette_box_original(c, orig_shape, k)
    t_early = (start_s + 60) if math.isfinite(start_s) else 30.0
    te, early = cache.color_near(t_early)
    tl, late = cache.color_near(float(cache.t_s[-1]))
    a, b = _draw(early, rois, box, k), _draw(late, rois, box, k)
    h = max(a.shape[0], b.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    sheet = np.hstack([pad(a), pad(b)])
    cv2.putText(sheet, f"{te:.0f} s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(sheet, f"{tl:.0f} s", (a.shape[1] + 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(str(pics / f"{stem}_regions.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    thumb = cv2.resize(np.ascontiguousarray(np.rot90(late[box[1]:box[1] + box[3], box[0]:box[0] + box[2]], k)), None, fx=0.5, fy=0.5)
    cv2.imwrite(str(pics / f"{stem}_thumb.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    row["picture_regions"] = f"pictures/{stem}_regions.jpg"
    row["thumbnail"] = f"pictures/{stem}_thumb.jpg"
    fig, ax = plt.subplots(figsize=(5.2, 2.4), dpi=90)
    acc = sig.accepted_trace(trace)
    ax.plot(trace.t_seconds, trace.test_contrast_dn, color="#d0d0d0", lw=0.8)
    ax.plot(acc.t_seconds, acc.test_contrast_dn, color="#d62728", lw=1.1, label="test")
    ax.plot(acc.t_seconds, acc.control_contrast_dn, color="#2ca02c", lw=1.1, label="control")
    fp, cl = row.get("front_passage_start_s"), row.get("clearing_s")
    if fp not in ("", None) and cl not in ("", None):
        ax.axvspan(float(fp), float(cl), color="#9467bd", alpha=0.15, lw=0, label="front passing")
    for minute in sig.TIME_POINTS_MIN:
        v = row.get(f"test_{minute}min_dn")
        if v not in ("", None):
            ax.plot(60 * minute, float(v), "o", color="#d62728", ms=3)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("s after this cassette's start" if math.isfinite(start_s) else "video s (no start found)", fontsize=7)
    ax.set_ylabel("contrast, DN", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(pics / f"{stem}_plot.png")
    plt.close(fig)
    row["picture_plot"] = f"pictures/{stem}_plot.png"
