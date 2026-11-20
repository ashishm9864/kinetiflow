"""Measurement regions for the phone app: video frames as JPEG, region checks and templates.

Coordinates follow the desktop tool exactly: [x, y, width, height] in whole pixels of the video
frame as OpenCV decodes it (OpenCV turns portrait iPhone video upright, e.g. 1080 x 1920). The
same rectangles are used for every frame of the recording.

A template stores the rectangles as fractions of the frame size, so that a stand set up once can
be reused, also at another resolution. There is one template per device + stand.

Frames are read with OpenCV, the same decoder the analysis uses, so the time shown for a frame
is the time the analysis will use.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pilot_analysis import _validate_distinct_rois  # noqa: E402  (the analysis's own overlap rule)

REGION_NAMES = ("test", "control", "background", "grey")
REGION_TEXT = {"test": "Test line", "control": "Control / reference zone",
               "background": "Membrane background", "grey": "Grey reference"}
POSITIONS = ("A", "B")
TEMPLATES_FILE = "templates.json"
_templates_lock = threading.Lock()


# ------------------------------------------------------------------ frames

def frame_at(path: Path, t_s: float | None = None, *, back_s: float = 2.0):
    """The first frame at or after video time `t_s` (None = the first frame), and its time in seconds.

    Seeks a little before the requested time and reads forward, so the frame and its time match
    what sequential reading (as in the analysis) gives. Returns (frame, time_s) or raises ValueError.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("The video cannot be opened.")
    try:
        if t_s is None or t_s <= 0:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("The video has no readable frame.")
            return frame, max(0.0, float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
        target_ms = float(t_s) * 1000.0
        fps, count = float(cap.get(cv2.CAP_PROP_FPS) or 0), float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        seek_ms = min(target_ms, 1000.0 * count / fps) if fps > 0 and count > 0 else target_ms
        back = back_s
        while True:
            start = max(0.0, seek_ms - back * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, start)
            ok, frame = cap.read()
            first_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if start > 0 and (not ok or first_ms > target_ms + 0.5):
                back *= 4                     # the seek overshot (or ran past the end); start further back
                continue
            break
        last = None
        while ok:
            now_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            last = (frame, now_ms)
            if now_ms >= target_ms - 0.5:
                return frame, now_ms / 1000.0
            ok, frame = cap.read()
        if last is None:
            raise ValueError("No frame could be read at that time.")
        return last[0], last[1] / 1000.0      # past the end: the last frame
    finally:
        cap.release()


def jpeg(frame: np.ndarray, *, max_width: int | None = None, crop=None, quality: int = 85) -> bytes:
    """Encode a frame (optionally a crop of it, optionally scaled down) as JPEG for the phone."""
    if crop is not None:
        x, y, w, h = clamp_rect(crop, frame.shape[1], frame.shape[0])
        frame = frame[y:y + h, x:x + w]
    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, max(1, round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("The frame could not be encoded as JPEG.")
    return data.tobytes()


def clamp_rect(rect, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = (int(round(float(v))) for v in rect)
    x = min(max(0, x), width - 1)
    y = min(max(0, y), height - 1)
    return x, y, max(1, min(w, width - x)), max(1, min(h, height - y))


# ------------------------------------------------------------------ regions

def validate_cassette(rois: dict, width: int, height: int, position: str = "A") -> dict[str, tuple]:
    """Check one cassette's four regions: whole pixels, inside the frame, no overlap.

    The overlap rule is the analysis's own (`pilot_analysis._validate_distinct_rois`), so a set
    accepted here is accepted by the analysis. Different cassettes may share a region (for
    example one grey reference patch for both).
    """
    if not isinstance(rois, dict) or set(rois) != set(REGION_NAMES):
        missing = [REGION_TEXT[n] for n in REGION_NAMES if not isinstance(rois, dict) or n not in rois]
        raise ValueError(f"Cassette {position}: mark all four regions (missing: {', '.join(missing) or 'unknown'}).")
    clean = {}
    for name in REGION_NAMES:
        values = rois[name]
        if (not isinstance(values, (list, tuple)) or len(values) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in values)):
            raise ValueError(f"Cassette {position}: {REGION_TEXT[name]} needs four whole-pixel numbers.")
        x, y, w, h = values
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError(f"Cassette {position}: {REGION_TEXT[name]} must lie inside the {width} x {height} frame.")
        clean[name] = (x, y, w, h)
    try:
        _validate_distinct_rois(clean)
    except ValueError as exc:
        raise ValueError(f"Cassette {position}: {exc}.") from None
    return clean


def to_fractions(rois: dict, width: int, height: int) -> dict[str, list[float]]:
    return {name: [x / width, y / height, w / width, h / height] for name, (x, y, w, h) in rois.items()}


def from_fractions(fractions: dict, width: int, height: int) -> dict[str, list[int]]:
    """Fractions of the frame back to whole pixels for a frame of the given size (kept inside it)."""
    out = {}
    for name, (fx, fy, fw, fh) in fractions.items():
        x, y = round(fx * width), round(fy * height)
        w, h = max(1, round(fw * width)), max(1, round(fh * height))
        x, y = min(max(0, x), width - 1), min(max(0, y), height - 1)
        out[name] = [x, y, min(w, width - x), min(h, height - y)]
    return out


def orientation(width: int, height: int) -> str:
    return "portrait" if height > width else "landscape" if width > height else "square"


# BGR, the same colours as the boxes on the phone (static/regions.js REGION_COLOUR)
OVERLAY_COLOURS = {"test": (91, 24, 194), "control": (192, 101, 21), "background": (50, 125, 46), "grey": (0, 108, 239)}


def overlay(frame: np.ndarray, cassettes: dict) -> np.ndarray:
    """The frame with every cassette's regions drawn on it, saved with each run for later checking."""
    colours = OVERLAY_COLOURS
    image = frame.copy()
    thick = max(2, round(image.shape[1] / 500))
    for position, rois in cassettes.items():
        for name, (x, y, w, h) in rois.items():
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), colours[name], thick)
            cv2.putText(image, f"{position} {name}", (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.45, image.shape[1] / 2400), colours[name], max(1, thick // 2), cv2.LINE_AA)
    return image


# ------------------------------------------------------------------ templates (data/phone_app/templates.json)

def _clean_label(text, field: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()[:60]
    if not text:
        raise ValueError(f"Enter a {field} name for the template.")
    return text


def load_templates(state_dir: Path) -> list[dict]:
    path = Path(state_dir) / TEMPLATES_FILE
    if not path.is_file():
        return []
    return json.loads(path.read_text()).get("templates", [])


def save_template(state_dir: Path, *, device: str, stand: str, width: int, height: int, cassettes: dict) -> dict:
    """Save (or replace) the template for this device + stand. Regions are stored as fractions."""
    device, stand = _clean_label(device, "device"), _clean_label(stand, "stand")
    if not isinstance(cassettes, dict) or "A" not in cassettes:
        raise ValueError("A template needs the regions of Cassette A.")
    stored = {}
    for position, rois in cassettes.items():
        if position not in POSITIONS:
            raise ValueError("Unknown cassette position.")
        if rois:
            stored[position] = to_fractions(validate_cassette(rois, width, height, position), width, height)
    template = {"id": uuid.uuid4().hex[:12], "device": device, "stand": stand,
                "orientation": orientation(width, height), "frame_size": [width, height],
                "cassettes": stored, "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    with _templates_lock:
        others = [t for t in load_templates(state_dir)
                  if (t["device"].lower(), t["stand"].lower()) != (device.lower(), stand.lower())]
        path = state_dir / TEMPLATES_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"templates": others + [template]}, indent=2) + "\n")
        os.replace(tmp, path)
    return template


def templates_for_frame(state_dir: Path, width: int, height: int) -> list[dict]:
    """All templates with their regions converted to pixels of a width x height frame.

    Templates saved in the same orientation come first; `matches_orientation` says which.
    """
    here = orientation(width, height)
    out = []
    for template in load_templates(state_dir):
        out.append({**template, "matches_orientation": template["orientation"] == here,
                    "pixels": {position: from_fractions(fractions, width, height)
                               for position, fractions in template["cassettes"].items()}})
    return sorted(out, key=lambda t: (not t["matches_orientation"], t["device"].lower(), t["stand"].lower()))
