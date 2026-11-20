"""Automatic boxes for the phone app: cassettes, regions and start times (branch app-auto).

After an upload is prepared, the Mac runs the automatic batch detector on the video
(`src/auto_batch_core.analyse_video`, unchanged: the same code that made auto_batch_out/results.csv)
and keeps what the phone needs for a check: per cassette the four boxes in video pixels, the start
time (liquid reaching the sample well), how sure the detector is, and pictures with the boxes. The
phone shows them with an OK button. The hand-drawing screens are offered only when the detector is
not sure (rules below, all taken from the batch, nothing tuned here).

The analysis itself does not change: after OK the phone sends the boxes and start times to the same
`pilot_analysis.analyze_recording` call as before. No forecast and no positive/negative call.

Everything is written to a new folder <run>/auto/<detect id>/ ; the video is only read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import uuid

import cv2
import numpy as np

import auto_batch_core as core      # src/ (server.py puts it on sys.path)
import regions                      # phone_capture/regions.py

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "templates" / "auto"
AUTO_DIR = "auto"
LOW_CONFIDENCE = core.LOW_CONFIDENCE          # the batch's own threshold for a low region confidence
PANEL_WIDTH_PX = 360                          # each panel of a cassette picture
OVERVIEW_WIDTH_PX = 960
DETECT_ID_LENGTH = 12


def load_offsets() -> dict:
    data = json.loads((TEMPLATES / "line_offsets.json").read_text())
    return {k: float(v) for k, v in data.items() if k in ("newcad", "oldcad", "pooled")}


def load_setup_refs() -> dict:
    return {p.stem.replace("setup_", ""): np.load(p) for p in sorted(TEMPLATES.glob("setup_*.npy"))}


def _num(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _rect(text) -> list[int] | None:
    try:
        values = [int(v) for v in str(text).split()]
    except ValueError:
        return None
    return values if len(values) == 4 else None


def _used_by_batch(row: dict) -> tuple[dict | None, float | None]:
    """Boxes and start exactly as the batch's analysis used them (its summary.json), else the row's."""
    rois = {n: _rect(row.get(f"roi_{n}_xywh")) for n in regions.REGION_NAMES}
    rois = rois if all(rois.values()) else None
    start = _num(row.get("start_s"))
    folder = row.get("analysis_dir")
    if folder and rois and start is not None:
        try:
            prov = json.loads((Path(folder) / "summary.json").read_text())["provenance"]
            saved = {n: [int(v) for v in prov["rois_xywh"][n]] for n in regions.REGION_NAMES}
            if saved == rois:
                start = float(prov["policy"]["reaction_start_video_s"])   # unrounded
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return rois, start


def proposal_from(result: dict, detect_id: str) -> dict:
    """The proposal stored in recording_settings.json ("auto_regions") from analyse_video's result."""
    out = {"status": "done", "detect_id": detect_id, "cassettes": [], "hand_regions": False,
           "hand_start": [], "setup": result.get("video", {}).get("setup", ""), "message": ""}
    if result.get("error"):
        out.update(status="failed", hand_regions=True,
                   message="The Mac could not find the cassettes automatically "
                           f"({result['error'].split(': ', 1)[-1][:160]}). Draw the boxes by hand.",
                   error=result["error"][:500])
        return out
    for row in sorted(result.get("cassettes", []), key=lambda r: str(r.get("slot"))):
        position = str(row.get("slot", ""))
        rois, start = _used_by_batch(row)
        confidence = _num(row.get("region_confidence"))
        method = str(row.get("region_method", ""))
        hand = []
        if method != "auto":
            hand.append("no cassette found automatically; the boxes come from a saved template")
        elif confidence is None or confidence < LOW_CONFIDENCE:
            hand.append(f"the detector is not sure where the cassette is (confidence "
                        f"{confidence if confidence is not None else 0:.2f}, below {LOW_CONFIDENCE})")
        if rois is None:
            hand.append("the boxes could not be placed" + (f" ({row['exclusion_reason']})" if row.get("exclusion_reason") else ""))
        if position not in regions.POSITIONS:
            hand.append(f"a cassette in slot {position}: the app analyses at most two cassettes per video")
        notes = []
        if row.get("start_flag"):
            notes.append("Start: " + str(row["start_flag"]))
        if row.get("move_type") not in (None, "", "none"):
            notes.append(f"{row.get('move_flag') or 'the cassette moved'}. The boxes are placed where the cassette sits "
                         "for most of the measurement; the analysis uses one box position for the whole video, "
                         "so look at the curve around that time")
        notes += [f for f in str(row.get("flags") or "").split("; ") if f.startswith("cassette partly")]
        out["cassettes"].append({
            "position": position, "rois": rois, "reaction_start_s": start,
            "start_method": {"well": "the sample well getting wet", "membrane": "the membrane getting wet"}.get(
                str(row.get("start_method") or ""), str(row.get("start_method") or "")),
            "region_confidence": confidence, "region_method": method, "hand_reasons": hand, "notes": notes,
            "picture": None})
    if not out["cassettes"]:
        out.update(hand_regions=True, message="No cassette was found automatically. Draw the boxes by hand.")
    out["hand_regions"] = out["hand_regions"] or any(c["hand_reasons"] for c in out["cassettes"])
    out["hand_start"] = [c["position"] for c in out["cassettes"] if c["reaction_start_s"] is None]
    if not out["message"]:
        n = len(out["cassettes"])
        out["message"] = (f"Found {n} cassette{'s' if n != 1 else ''}. " +
                          ("The detector is not sure: draw the boxes by hand." if out["hand_regions"] else
                           f"Set the start by hand for cassette {' and '.join(out['hand_start'])}." if out["hand_start"]
                           else "Check the boxes, then tap OK."))
    return out


def _panel(frame: np.ndarray, rois: dict, box: tuple[int, int, int, int], label: str) -> np.ndarray:
    """A crop around one cassette's boxes, enlarged first so the 2-px outlines do not hide the lines."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    scale = PANEL_WIDTH_PX / w
    img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for name, (rx, ry, rw, rh) in rois.items():
        p0 = (int(round((rx - x) * scale)) - 1, int(round((ry - y) * scale)) - 1)
        p1 = (int(round((rx + rw - x) * scale)), int(round((ry + rh - y) * scale)))
        cv2.rectangle(img, p0, p1, regions.OVERLAY_COLOURS[name], 2)
    if label:
        cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def overview(frame: np.ndarray, cassettes: list[dict]) -> np.ndarray:
    """The whole frame, every box, and the cassette letter beside its boxes (no per-box names: too small)."""
    scale = min(1.0, OVERVIEW_WIDTH_PX / frame.shape[1])
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for c in cassettes:
        for name, (x, y, w, h) in c["rois"].items():
            cv2.rectangle(img, (int(x * scale) - 1, int(y * scale) - 1),
                          (int((x + w) * scale), int((y + h) * scale)), regions.OVERLAY_COLOURS[name], 2)
        x0, y0, _, h0 = cassette_box(c["rois"], frame.shape[1], frame.shape[0])
        org = (int(x0 * scale) + 4, int((y0 + h0 / 2) * scale) + 10)
        cv2.putText(img, c["position"], org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, c["position"], org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def cassette_box(rois: dict, width: int, height: int) -> tuple[int, int, int, int]:
    """The boxes plus a margin of 40% of their extent, kept inside the frame."""
    x0 = min(r[0] for r in rois.values()); y0 = min(r[1] for r in rois.values())
    x1 = max(r[0] + r[2] for r in rois.values()); y1 = max(r[1] + r[3] for r in rois.values())
    pad = int(0.4 * max(x1 - x0, y1 - y0)) + 10
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)
    return x0, y0, x1 - x0, y1 - y0


def pictures(video: Path, work: Path, proposal: dict, duration_s: float | None) -> None:
    """overview.jpg (last frame, every box) and <slot>.jpg per cassette.

    <slot>.jpg: left about 1 min after the start, right the last frame; top row the whole cassette with
    all four boxes, bottom row enlarged on the test, control and background boxes.
    """
    with_boxes = [c for c in proposal["cassettes"] if c["rois"]]
    if not with_boxes:
        return
    late_t = max(0.0, (duration_s or 0) - 2.0)
    late, late_time = regions.frame_at(video, late_t)
    h, w = late.shape[:2]
    cv2.imwrite(str(work / "overview.jpg"), overview(late, with_boxes), [cv2.IMWRITE_JPEG_QUALITY, 85])
    proposal["overview_picture"] = "overview.jpg"
    proposal["overview_time_s"] = round(late_time, 2)
    for c in with_boxes:
        rois = {n: tuple(r) for n, r in c["rois"].items()}
        whole = cassette_box(rois, w, h)
        window = cassette_box({n: rois[n] for n in ("test", "control", "background")}, w, h)
        t_early = (c["reaction_start_s"] + 60.0) if c["reaction_start_s"] is not None else 30.0
        early, early_time = regions.frame_at(video, min(t_early, late_t))
        rows = []
        for box, labels in ((whole, (f"{early_time:.0f} s", f"{late_time:.0f} s (end)")), (window, ("", ""))):
            a = _panel(early, rois, box, labels[0])
            b = _panel(late, rois, box, labels[1])
            rows.append(np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b]))
        sheet = np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
        cv2.imwrite(str(work / f"{c['position']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        c["picture"] = f"{c['position']}.jpg"
        c["picture_times_s"] = [round(early_time, 2), round(late_time, 2)]


def run(video: Path, run_folder: Path) -> dict:
    """Detect cassettes, boxes and starts on `video`; returns the proposal (see proposal_from)."""
    detect_id = uuid.uuid4().hex[:DETECT_ID_LENGTH]
    work = Path(run_folder) / AUTO_DIR / detect_id
    work.mkdir(parents=True)
    result = core.analyse_video(str(video), str(work / "batch"), str(work / "cache"), f"phone-{detect_id}",
                                load_offsets(), load_setup_refs())
    proposal = proposal_from(result, detect_id)
    try:
        pictures(Path(video), work, proposal, result.get("video", {}).get("sampled_seconds"))
    except (ValueError, OSError, cv2.error) as exc:
        proposal["picture_error"] = str(exc)[:300]
    (work / "proposal.json").write_text(json.dumps(proposal, indent=1, allow_nan=False))
    return proposal


def picture_path(run_folder: Path, detect_id: str, name: str) -> Path:
    """A picture of one detection, by name only (overview.jpg, A.jpg, B.jpg)."""
    if not (len(detect_id) == DETECT_ID_LENGTH and all(ch in "0123456789abcdef" for ch in detect_id)):
        raise ValueError("Unknown detection.")
    if name not in {"overview.jpg"} | {f"{p}.jpg" for p in regions.POSITIONS}:
        raise ValueError("Unknown picture.")
    path = Path(run_folder) / AUTO_DIR / detect_id / name
    if not path.is_file():
        raise ValueError("Picture not found.")
    return path
