"""Video source facts (phone, recompression check) and sample info from filenames."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v"}
# 2026-11-20_A-buffer_B-NS1-1000ng.mov  (B part optional; single-cassette videos use A only)
FILENAME_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_A-(?P<a>[^_]+?)(?:_B-(?P<b>[^_]+?))?$", re.IGNORECASE)
NG_RE = re.compile(r"^(?P<name>.*?)-?(?P<ng>\d+(?:\.\d+)?)\s*ng(?:-?per-?ml|ml)?$", re.IGNORECASE)
BLANK_WORDS = ("buffer", "blank", "pbs", "negative")


def list_videos(folder: Path) -> list[Path]:
    """Videos in ``folder`` and its subfolders (hidden files and folders skipped)."""
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts))


DISCARD_WORDS = ("discarded", "not of use", "wasted", "do not use", "unusable")


def discard_hint(path: Path) -> str:
    """The words in the file name that say the recording was given up, if any."""
    low = Path(path).stem.lower()
    return next((w for w in DISCARD_WORDS if w in low), "")


def parse_sample(token: str) -> dict:
    token = token.strip()
    low = token.lower()
    if low in ("empty", "none", "empty-slot"):
        return {"sample": "", "ng_per_ml": "", "status": "empty_slot"}
    if low in ("discarded", "discard"):
        return {"sample": "", "ng_per_ml": "", "status": "discarded"}
    m = NG_RE.match(token)
    if m:
        return {"sample": m.group("name") or "NS1", "ng_per_ml": m.group("ng"), "status": "use"}
    if any(word in low for word in BLANK_WORDS):
        return {"sample": token, "ng_per_ml": "0", "status": "use"}
    return {"sample": token, "ng_per_ml": "", "status": "use"}


def parse_filename(path: Path) -> dict | None:
    """{'date':..., 'A': {...}, 'B': {...}} or None if the name does not follow the pattern."""
    m = FILENAME_RE.match(Path(path).stem.strip())
    if not m:
        return None
    out = {"date": m.group("date"), "A": parse_sample(m.group("a"))}
    if m.group("b"):
        out["B"] = parse_sample(m.group("b"))
    return out


def filename_note(path: Path) -> str:
    """Text in brackets in the filename, e.g. 'storage full'."""
    notes = re.findall(r"\(([^)]*)\)", Path(path).stem)
    return "; ".join(n.strip() for n in notes if n.strip())


def source_kind(path: Path) -> str:
    name = Path(path).name
    if re.match(r"^IMG_\d+", name, re.IGNORECASE) and name.lower().endswith(".mov"):
        return "iPhone IMG_*.MOV"
    if re.match(r"^VID\d{8}", name, re.IGNORECASE):
        return "other phone VID*.mp4"
    if re.match(r"^KF[\s_-]*\d+", name, re.IGNORECASE):
        return "KF*-named file"
    if FILENAME_RE.match(Path(path).stem.strip()):
        return "renamed (sample pattern)"
    return "other"


def probe(path: Path) -> dict:
    """Container facts via ffprobe. GPS/location tags are deliberately not kept."""
    info = {"device": "", "codec": "", "width": "", "height": "", "fps": "", "duration_s": "",
            "video_kbps": "", "encoder": "", "creation_time": "", "rotation": "",
            "recompressed_suspect": "", "recompression_reason": ""}
    exe = shutil.which("ffprobe")
    if exe is None:
        info["recompression_reason"] = "ffprobe not available; not checked"
        return info
    try:
        raw = subprocess.run([exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                              str(path)], capture_output=True, text=True, timeout=60, check=True).stdout
        data = json.loads(raw)
    except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
        info["recompression_reason"] = f"ffprobe failed: {exc}"
        return info
    fmt = data.get("format", {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    vtags = {k.lower(): v for k, v in (video.get("tags") or {}).items()}
    make = tags.get("com.apple.quicktime.make", "")
    model = (tags.get("com.apple.quicktime.model") or tags.get("com.oplus.product.model")
             or tags.get("com.android.model") or "")
    android = "com.android.version" in tags
    info["device"] = " ".join(v for v in (make, model) if v) or ("Android phone (model not recorded)" if android else "")
    info["codec"] = video.get("codec_name", "")
    info["width"], info["height"] = video.get("width", ""), video.get("height", "")
    try:
        num, den = video.get("avg_frame_rate", "0/1").split("/")
        info["fps"] = round(float(num) / float(den), 3) if float(den) else ""
    except ValueError:
        pass
    info["duration_s"] = round(float(fmt.get("duration", 0) or 0), 1)
    info["video_kbps"] = int(int(video.get("bit_rate", 0) or 0) / 1000)
    info["encoder"] = vtags.get("encoder", "") or tags.get("encoder", "")
    info["creation_time"] = tags.get("creation_time", "")
    rot = [sd.get("rotation") for sd in video.get("side_data_list", []) if "rotation" in sd]
    info["rotation"] = rot[0] if rot else 0
    reasons = []
    if not info["device"]:
        reasons.append("no camera make/model tags")
    encoder = str(info["encoder"]).lower()
    if any(word in encoder for word in ("lavf", "handbrake", "whatsapp", "ffmpeg", "x264", "x265")):
        reasons.append(f"re-encoded by {info['encoder']}")
    if info["video_kbps"] and info["width"] and int(info["width"]) * int(info["height"] or 0) >= 1920 * 1080 \
            and info["video_kbps"] < 6000:
        reasons.append(f"low bitrate for 1080p ({info['video_kbps']} kbps)")
    info["recompressed_suspect"] = "yes" if reasons else "no"
    info["recompression_reason"] = "; ".join(reasons) if reasons else "camera tags present, normal bitrate"
    return info
