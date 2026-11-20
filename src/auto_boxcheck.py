"""Does every box sit on its line? Plus each cassette's orientation and position in the picture.

Two checks per cassette. (1) Placement: on the last frames of the video (where the detector
found the cassette), with the boxes where the detector put them. (2) As used: at the latest
reported time point (main or all-frames rule), with the boxes exactly as used for that value
(after any movement correction); cassettes with no reported value need no second check.
Each check takes the median of three frames (t - 2, t, t + 2 s, read with OpenCV). Across each
line box, the brightness profile along the flow is taken; the darkest point within +/-15 px of
the box centre finds the line, and the line's centre is the middle of the run darker than half
its depth (lines are often darkest at their upstream edge). The box is "on its line" if that
centre is within 3 px of the box centre (the validation tolerance). A line shallower than
2.5 DN is too faint to check.

Orientation and position come from the boxes themselves: the control-to-test direction points
towards the sample well, so it gives the way the wells point in the picture. Position is the
control line's distance from the picture centre along and across the strip, in % of the
cassette length (template width x scale). For two or three cassettes in one video, the offset
between them along the strip shows a cassette pushed further left/right in its slot.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
from pathlib import Path

import cv2
import numpy as np

TOL_PX = 3.0
SEARCH_PX = 15
MIN_DEPTH_DN = 2.5
TEMPLATE_LENGTH_PX = 760.0      # cassette template width at scale 1
C_TO_T_SCALE1 = 81.9
TIME_POINTS = (15, 10, 7, 6, 4)
FIELDS = ["video_sha256", "slot", "wells_point_in_picture", "position_along_pct", "position_across_pct",
          "offset_to_other_cassettes_pct",
          "end_check_time_s", "end_control_box_check", "end_control_box_offset_px", "end_control_line_depth_dn",
          "end_test_box_check", "end_test_box_offset_px", "end_test_line_depth_dn",
          "check_time_s", "check_time_reason", "control_box_check", "control_box_offset_px", "control_line_depth_dn",
          "test_box_check", "test_box_offset_px", "test_line_depth_dn", "picture_boxcheck", "checked_utc"]
COLOURS = {"test": (0, 0, 255), "control": (0, 170, 0), "background": (255, 140, 0), "grey": (200, 0, 200)}


def _roi(text) -> tuple[int, int, int, int] | None:
    try:
        x, y, w, h = (int(float(v)) for v in str(text).split())
        return x, y, w, h
    except (TypeError, ValueError):
        return None


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def check_time(c: dict) -> tuple[float, str] | None:
    """Video time (s) of the latest reported time point (main or all-frames rule), or None."""
    start = _num(c.get("start_s"))
    if not math.isfinite(start):
        return None
    for m in TIME_POINTS:
        if math.isfinite(_num(c.get(f"test_{m}min_dn"))) or math.isfinite(_num(c.get(f"test_{m}min_dn_all_frames"))):
            return start + 60.0 * m, f"{m}-min time point"
    return None


def _shift_raw(c: dict, k: int, shape) -> tuple[int, int]:
    """The regions' shift from where the detector found the cassette (last frames), in picture pixels."""
    try:
        dx, dy = (int(float(v)) for v in str(c.get("regions_shift_from_last_frame_px", "0 0")).split())
    except ValueError:
        return 0, 0
    a = rect_to_original((200, 200, 10, 10), k, shape)
    b = rect_to_original((200 + dx, 200 + dy, 10, 10), k, shape)
    return b[0] - a[0], b[1] - a[1]


def _shape_before(orig_shape, j):
    h, w = orig_shape[:2]
    return (h, w) if j % 2 == 0 else (w, h)


def rect_to_original(rect, k: int, orig_shape):
    """Same mapping as auto_regions.rect_to_original (canonical view -> picture)."""
    x, y, w, h = (int(v) for v in rect)
    for j in range(k, 0, -1):
        _, width_before = _shape_before(orig_shape, j - 1)
        x, y, w, h = width_before - y - h, x, h, w
    return x, y, w, h


def read_frames(video: Path, times: list[float]) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    frames = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    return np.median(frames, axis=0) if frames else None


def line_check(gray: np.ndarray, box) -> tuple[float, float, str]:
    """(offset px of the darkest point from the box centre, line depth DN, verdict)."""
    x, y, w, h = box
    H, W = gray.shape
    vertical = h >= w                              # line runs up-down, flow is along x
    if vertical:
        c = x + w / 2.0
        lo, hi = int(max(0, c - SEARCH_PX - 12)), int(min(W, c + SEARCH_PX + 12))
        prof = gray[max(0, y):min(H, y + h), lo:hi].mean(axis=0)
    else:
        c = y + h / 2.0
        lo, hi = int(max(0, c - SEARCH_PX - 12)), int(min(H, c + SEARCH_PX + 12))
        prof = gray[lo:hi, max(0, x):min(W, x + w)].mean(axis=1)
    if prof.size < 10:
        return math.nan, math.nan, "box outside the frame"
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    pos = np.arange(lo, hi) + 0.5
    inside = np.abs(pos - c) <= SEARCH_PX
    inside[:2] = inside[-2:] = False
    if not inside.any():
        return math.nan, math.nan, "box outside the frame"
    i = int(np.argmin(np.where(inside, prof, np.inf)))
    edges = np.r_[prof[:4], prof[-4:]]
    depth = float(np.median(edges) - prof[i])
    if depth < MIN_DEPTH_DN:
        return float(pos[i] - c), depth, "no visible line here"
    # centre of the line = middle of the run darker than half its depth (lines are often darkest at
    # their upstream edge, so the single darkest pixel is not the centre)
    half = prof[i] + depth / 2.0
    lo_i = i
    while lo_i > 0 and prof[lo_i - 1] <= half:
        lo_i -= 1
    hi_i = i
    while hi_i < len(prof) - 1 and prof[hi_i + 1] <= half:
        hi_i += 1
    offset = float((pos[lo_i] + pos[hi_i]) / 2.0 - c)
    return offset, depth, "on its line" if abs(offset) <= TOL_PX else f"off its line by {offset:+.0f} px"


def geometry(c: dict, shape) -> dict:
    C, T = _roi(c.get("roi_control_xywh")), _roi(c.get("roi_test_xywh"))
    if not C or not T:
        return {}
    cx, cy = C[0] + C[2] / 2.0, C[1] + C[3] / 2.0
    tx, ty = T[0] + T[2] / 2.0, T[1] + T[3] / 2.0
    d = math.hypot(tx - cx, ty - cy)
    if d < 1:
        return {}
    ux, uy = (tx - cx) / d, (ty - cy) / d          # control -> test: towards the well
    vx, vy = -uy, ux
    scale = _num(c.get("c_to_t_used_px")) / C_TO_T_SCALE1 if math.isfinite(_num(c.get("c_to_t_used_px"))) else d / C_TO_T_SCALE1
    length = TEMPLATE_LENGTH_PX * scale
    H, W = shape
    px, py = cx - W / 2.0, cy - H / 2.0
    if abs(ux) >= abs(uy):
        wells = "right" if ux > 0 else "left"
    else:
        wells = "down" if uy > 0 else "up"
    return {"wells_point_in_picture": wells, "_u": (ux, uy), "_c": (cx, cy), "_len": length,
            "position_along_pct": round(100 * (px * ux + py * uy) / length, 1),
            "position_across_pct": round(100 * (px * vx + py * vy) / length, 1)}


def _draw_crop(gray: np.ndarray, boxes: dict, k: int, caption: str, margin: int = 50) -> np.ndarray:
    img = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    xs = [b[0] for b in boxes.values()] + [b[0] + b[2] for b in boxes.values()]
    ys = [b[1] for b in boxes.values()] + [b[1] + b[3] for b in boxes.values()]
    x0, x1 = max(0, min(xs) - margin), min(img.shape[1], max(xs) + margin)
    y0, y1 = max(0, min(ys) - margin), min(img.shape[0], max(ys) + margin)
    for n, (x, y, w, h) in boxes.items():
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), COLOURS[n], 1)
    crop = np.ascontiguousarray(np.rot90(img[y0:y1, x0:x1], k))
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    bar = np.full((22, crop.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, caption[:95], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return np.vstack([bar, crop])


def picture(panels: list[np.ndarray], path: Path) -> None:
    w = max(p.shape[1] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, 6, 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(panels))


def _fmt(v: float):
    return round(v, 1) if math.isfinite(v) else ""


def read_checks(out_dir: Path) -> dict[tuple[str, str], dict]:
    path = out_dir / "box_check.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return {(r["video_sha256"], r["slot"]): r for r in csv.DictReader(fh)}


def check_cassette(video: Path, c: dict, k: int, stamp: str, out_dir: Path) -> dict | None:
    """Both checks for one cassette: (1) where the detector placed the boxes, on the last frames;
    (2) the boxes as used, at the latest reported time point."""
    rois = {n: _roi(c.get(f"roi_{n}_xywh")) for n in ("test", "control", "background", "grey")}
    rois = {n: b for n, b in rois.items() if b}
    length = _num(c.get("video_length_s"))
    t_end = max(0.0, (length if math.isfinite(length) else 3.0) - 3.0)
    g_end = read_frames(video, [t_end - 2, t_end, t_end + 2])
    if g_end is None:
        return None
    sx, sy = _shift_raw(c, k, g_end.shape)
    at_end = {n: (x - sx, y - sy, w, h) for n, (x, y, w, h) in rois.items()}
    row = {"video_sha256": c["video_sha256"], "slot": c["slot"], "end_check_time_s": round(t_end, 1)}
    g = geometry(dict(c, **{f"roi_{n}_xywh": " ".join(map(str, b)) for n, b in at_end.items()}), g_end.shape)
    row.update({k2: g.get(k2, "") for k2 in ("wells_point_in_picture", "position_along_pct", "position_across_pct")})
    row["_geo"] = g
    co, cd, cv = line_check(g_end, at_end["control"])
    to, td, tv = line_check(g_end, at_end["test"])
    row.update(end_control_box_check=cv, end_control_box_offset_px=_fmt(co), end_control_line_depth_dn=_fmt(cd),
               end_test_box_check=tv, end_test_box_offset_px=_fmt(to), end_test_line_depth_dn=_fmt(td))
    panels = [_draw_crop(g_end, at_end, k, f"{c['slot']} placed on the last frames ({t_end:.0f} s): C {cv}; T {tv}")]
    when = check_time(c)
    if when is None:
        row.update(check_time_reason="no reported time point", control_box_check="not needed (no reported value)",
                   test_box_check="not needed (no reported value)")
    else:
        t, why = when
        gt = read_frames(video, [t - 2, t, t + 2])
        if gt is not None:
            co, cd, cv = line_check(gt, rois["control"])
            to, td, tv = line_check(gt, rois["test"])
            row.update(check_time_s=round(t, 1), check_time_reason=why, control_box_check=cv,
                       control_box_offset_px=_fmt(co), control_line_depth_dn=_fmt(cd), test_box_check=tv,
                       test_box_offset_px=_fmt(to), test_line_depth_dn=_fmt(td))
            panels.append(_draw_crop(gt, rois, k, f"{c['slot']} as used, at the {why} ({t:.0f} s): C {cv}; T {tv}"))
    pic = Path("pictures") / f"{c['video_sha256'][:12]}_{c['slot']}_boxcheck_{stamp}.jpg"   # new name per run
    picture(panels, out_dir / pic)
    row["picture_boxcheck"] = str(pic)
    row["checked_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return row


def run(out_dir: Path, cassettes: list[dict], video_paths: dict[str, Path], turns: dict[str, int],
        redo: bool = False, log=print) -> int:
    """Check every cassette with regions that is not yet in box_check.csv (append-only)."""
    done = {} if redo else read_checks(out_dir)
    todo = [c for c in cassettes if (c["video_sha256"], c["slot"]) not in done
            and _roi(c.get("roi_control_xywh")) and _roi(c.get("roi_test_xywh"))]
    by_video: dict[str, list[dict]] = {}
    for c in todo:
        by_video.setdefault(c["video_sha256"], []).append(c)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    rows = []
    for sha, group in by_video.items():
        video = video_paths.get(sha)
        if video is None or not Path(video).exists():
            log(f"box check: video {group[0].get('video')} not in the folder now; skipped")
            continue
        mine = []
        for c in group:
            r = check_cassette(Path(video), c, int(turns.get(sha, 0) or 0), stamp, out_dir)
            if r is None:
                log(f"box check: could not read {Path(video).name}")
                continue
            mine.append(r)
        for r in mine:   # along-strip offset to the other cassettes of the same video (last frames)
            me, others = r["_geo"], [o["_geo"] for o in mine if o is not r and o["_geo"]]
            if me and others:
                ux, uy = me["_u"]
                offs = [((me["_c"][0] - o["_c"][0]) * ux + (me["_c"][1] - o["_c"][1]) * uy) / me["_len"] * 100
                        for o in others]
                r["offset_to_other_cassettes_pct"] = "; ".join(f"{v:+.1f}" for v in offs)
        rows += mine
    if rows:
        path = out_dir / "box_check.csv"
        new = not path.exists()
        with path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)
    return len(rows)
