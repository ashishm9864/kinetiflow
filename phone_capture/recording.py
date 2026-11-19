"""Recording files for the phone app: save an upload, check it, and prepare it for analysis.

Rules (team decision, 19 Nov 2026):
- The original recording is never changed, moved or deleted. It is saved once, made read-only,
  and its SHA-256, size and duration go into recording_settings.json next to it.
- If OpenCV cannot read the original with valid timestamps, a *copy* is made by remuxing
  (re-packing the same compressed video into a new container, no re-encoding): with ffmpeg if
  it actually runs, otherwise with macOS's avconvert (MP4/MOV only). Only if remuxing fails is
  the video transcoded (re-encoded), which is logged because it changes pixel values slightly.
- ffmpeg/avconvert are used only to repackage files, never for any measurement.

The analysis itself is the unchanged `pilot_analysis.analyze_recording`, run on the prepared
copy if one was needed, otherwise on the original.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".webm", ".mkv"}
APPLE_SUFFIXES = {".mov", ".mp4", ".m4v"}           # what avconvert can read
SETTINGS_FILE = "recording_settings.json"
CHUNK = 1024 * 1024
HEVC_ADVICE = ("This phone recorded in HEVC (High Efficiency), which could not be decoded here. "
               "On iPhone set Settings › Camera › Formats › Most Compatible, record again and upload.")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ saving the upload

def sniff_suffix(head: bytes) -> str | None:
    """Recognise a video container from its first bytes when the file name has no usable suffix."""
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return ".mov" if head[8:12] == b"qt  " else ".mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return None


def save_original(read, length: int, folder: Path, name_suffix: str) -> dict:
    """Stream `length` bytes from `read` into folder/original<suffix>, hashing on the way.

    The file is written once (exclusive create) and then made read-only. Returns its
    name, size and SHA-256. A partial file from a broken upload is removed: the phone
    still holds the recording, so nothing original is lost.
    """
    first = read(min(CHUNK, length))
    if not first:
        raise ValueError("The upload contained no data.")
    suffix = name_suffix if name_suffix in VIDEO_SUFFIXES else sniff_suffix(first)
    if suffix is None:
        raise ValueError("This does not look like a video (MOV, MP4, M4V or WebM).")
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / ("original" + suffix)
    digest = hashlib.sha256()
    written = 0
    try:
        with target.open("xb") as handle:
            chunk = first
            while True:
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if written >= length:
                    break
                chunk = read(min(CHUNK, length - written))
                if not chunk:
                    raise ValueError("The upload stopped before the whole video arrived. Tap Retry.")
        os.chmod(target, 0o444)                     # read-only from now on
    except BaseException:
        target.unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass
        raise
    return {"file": target.name, "bytes": written, "sha256": digest.hexdigest()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ checking a video

def fourcc_text(value: float) -> str:
    code = int(value)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isprintable() and text.strip() else ""


def codec_name(fourcc: str) -> str:
    f = fourcc.lower()
    if f in ("avc1", "h264", "x264", "avc3"):
        return "H.264"
    if f in ("hvc1", "hev1", "hevc", "h265"):
        return "HEVC"
    if f in ("vp80", "vp08"):
        return "VP8"
    if f in ("vp90", "vp09"):
        return "VP9"
    if f in ("av01",):
        return "AV1"
    return fourcc or "unknown"


def check_video(path: Path, frames: int = 90) -> dict:
    """Can OpenCV (the same reader the analysis uses) decode this file with valid timestamps?

    Reads the first `frames` frames the way `data_pipeline._iter_video` does and checks that
    the container timestamps are finite, start at or after zero and strictly increase.
    """
    result = {"opened": False, "decodable": False, "timestamps_ok": False, "reason": ""}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            result["reason"] = "OpenCV could not open the file."
            return result
        result["opened"] = True
        fourcc = fourcc_text(cap.get(cv2.CAP_PROP_FOURCC))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        result.update({"fourcc": fourcc, "codec": codec_name(fourcc),
                       "fps_nominal": round(fps, 3) if np.isfinite(fps) and fps > 0 else None,
                       "frame_count": int(count) if np.isfinite(count) and count > 0 else None})
        stamps, shape = [], None
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            shape = frame.shape
            stamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        cap.release()
    if not stamps:
        result["reason"] = "No frame could be decoded."
        return result
    result.update({"decodable": True, "height": int(shape[0]), "width": int(shape[1])})
    t = np.asarray(stamps)
    steps = np.diff(t)
    if len(t) < 2:
        result["reason"] = "Only one frame could be decoded."
    elif not np.all(np.isfinite(t)) or t[0] < 0:
        result["reason"] = "Frame timestamps are missing."
    elif np.any(steps <= 0):
        result["reason"] = "Frame timestamps do not increase."
    else:
        result.update({"timestamps_ok": True, "first_frame_ms": round(float(t[0]), 3),
                       "median_frame_interval_ms": round(float(np.median(steps)), 3)})
    return result


def media_info(path: Path) -> dict:
    """Duration, data rate and nominal frame rate from macOS avmediainfo (MOV/MP4 only)."""
    tool = shutil.which("avmediainfo")
    if not tool or Path(path).suffix.lower() not in APPLE_SUFFIXES:
        return {}
    try:
        text = subprocess.run([tool, str(path)], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    info = {}
    if m := re.search(r"^Duration: ([\d.]+) seconds", text, re.M):
        info["duration_s"] = float(m.group(1))
    if m := re.search(r"Format: ([^\n']+?) '(\w+)'", text):
        info["format"] = m.group(1).strip()
    if m := re.search(r"Estimated data rate: ([\d.]+) kbit/s", text):
        info["data_rate_mbit_s"] = round(float(m.group(1)) / 1000, 3)
    if m := re.search(r"Nominal frame rate: ([\d.]+) fps", text):
        info["nominal_fps"] = float(m.group(1))
    if m := re.search(r"Presentation Dimensions: (\d+) x (\d+)", text):
        info["dimensions"] = [int(m.group(1)), int(m.group(2))]
    return info


def video_summary(path: Path, check: dict) -> dict:
    """What we know about a video file, for recording_settings.json."""
    info = media_info(path)
    duration = info.get("duration_s")
    method = "avmediainfo"
    if duration is None and check.get("frame_count") and check.get("fps_nominal"):
        duration, method = check["frame_count"] / check["fps_nominal"], "opencv_frame_count_over_fps"
    size = Path(path).stat().st_size
    rate = info.get("data_rate_mbit_s") or (round(size * 8 / duration / 1e6, 3) if duration else None)
    return {"codec": check.get("codec"), "fourcc": check.get("fourcc"),
            "width": check.get("width"), "height": check.get("height"),
            "fps_nominal": info.get("nominal_fps") or check.get("fps_nominal"),
            "frame_count": check.get("frame_count"),
            "duration_s": round(duration, 3) if duration else None, "duration_method": method if duration else None,
            "bitrate_mbit_s": rate}


# ------------------------------------------------------------------ preparing a copy when needed

def find_ffmpeg() -> str | None:
    """Path to ffmpeg if it actually runs on this Mac (an Intel build needs Rosetta), else None."""
    for candidate in (shutil.which("ffmpeg"), str(Path.home() / ".local" / "bin" / "ffmpeg")):
        if candidate and Path(candidate).is_file():
            try:
                if subprocess.run([candidate, "-version"], capture_output=True, timeout=15).returncode == 0:
                    return candidate
            except (OSError, subprocess.SubprocessError):
                pass
    return None


def preparation_plan(suffix: str, ffmpeg: str | None, avconvert: str | None) -> list[tuple[str, list[str], str]]:
    """The ordered list of (step name, command template, output suffix) to try.

    Remux first (ffmpeg if it runs, otherwise avconvert for MP4/MOV), transcode only after
    every remux failed. `{src}` and `{dst}` are filled in later.
    """
    suffix = suffix.lower()
    plan = []
    remux_suffix = ".mkv" if suffix in (".webm", ".mkv") else suffix
    if ffmpeg:
        plan.append(("remux with ffmpeg (stream copy, no re-encoding)",
                     [ffmpeg, "-nostdin", "-v", "error", "-i", "{src}", "-map", "0:v:0", "-c", "copy", "{dst}"],
                     remux_suffix))
    if avconvert and suffix in APPLE_SUFFIXES:
        plan.append(("remux with avconvert (passthrough, no re-encoding)",
                     [avconvert, "--source", "{src}", "--preset", "PresetPassthrough", "--output", "{dst}"],
                     suffix))
    if ffmpeg:
        plan.append(("transcode with ffmpeg to H.264 (re-encoded, CRF 16)",
                     [ffmpeg, "-nostdin", "-v", "error", "-i", "{src}", "-map", "0:v:0", "-c:v", "libx264",
                      "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "{dst}"], ".mp4"))
    if avconvert and suffix in APPLE_SUFFIXES:
        plan.append(("transcode with avconvert to H.264 (re-encoded, highest quality)",
                     [avconvert, "--source", "{src}", "--preset", "PresetHighestQuality", "--output", "{dst}"], ".mov"))
    return plan


def prepare(folder: Path, original_name: str, *, ffmpeg: str | None = None, avconvert: str | None = None,
            runner=subprocess.run) -> dict:
    """Decide which file the analysis should read; make a remuxed copy if the original cannot be read.

    Returns the 'preparation' record for recording_settings.json. Never touches the original.
    """
    folder = Path(folder)
    original = folder / original_name
    steps = []
    check = check_video(original)
    if check["decodable"] and check["timestamps_ok"]:
        steps.append("OpenCV reads the original with valid timestamps; no preparation needed.")
        return {"status": "ready", "analysis_file": original_name, "remuxed": False, "transcoded": False,
                "steps": steps, "original_check": check, "message": "Video ready."}
    steps.append(f"OpenCV check of the original failed: {check['reason']}")
    for name, template, out_suffix in preparation_plan(original.suffix, ffmpeg, avconvert):
        index = sum(1 for p in folder.glob("prepared*")) + 1
        dst = folder / f"prepared-{index}{out_suffix}"
        command = [str(original) if part == "{src}" else str(dst) if part == "{dst}" else part for part in template]
        try:
            completed = runner(command, capture_output=True, text=True, timeout=3600)
            failed = completed.returncode != 0 or not dst.is_file()
            detail = (completed.stderr or "").strip()[-300:]
        except (OSError, subprocess.SubprocessError) as exc:
            failed, detail = True, str(exc)
        if failed:
            steps.append(f"{name}: failed. {detail}".strip())
            continue
        after = check_video(dst)
        if after["decodable"] and after["timestamps_ok"]:
            os.chmod(dst, 0o444)
            transcoded = name.startswith("transcode")
            steps.append(f"{name}: OK, {dst.name} reads with valid timestamps. The original is kept unchanged.")
            return {"status": "ready", "analysis_file": dst.name, "remuxed": not transcoded,
                    "transcoded": transcoded, "steps": steps, "original_check": check,
                    "prepared_sha256": file_sha256(dst), "prepared_bytes": dst.stat().st_size,
                    "message": ("Video ready (re-encoded copy: pixel values differ slightly from the original)."
                                if transcoded else "Video ready (repackaged copy, same video data).")}
        steps.append(f"{name}: produced {dst.name}, but it still cannot be read ({after['reason']}).")
    if check.get("codec") == "HEVC" and not check["decodable"]:
        message = HEVC_ADVICE
    elif original.suffix.lower() in (".webm", ".mkv") and not ffmpeg:
        message = ("This WebM video could not be read and cannot be repackaged on this Mac without ffmpeg. "
                   "Use the 'Use phone camera app' button instead.")
    else:
        message = ("This video could not be prepared for analysis. Record with the phone's camera app "
                   "(on iPhone: Settings › Camera › Formats › Most Compatible) and upload again.")
    steps.append(message)
    return {"status": "failed", "analysis_file": None, "remuxed": False, "transcoded": False,
            "steps": steps, "original_check": check, "message": message}


# ------------------------------------------------------------------ recording_settings.json

def read_settings(folder: Path) -> dict | None:
    path = Path(folder) / SETTINGS_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def write_settings(folder: Path, settings: dict) -> None:
    path = Path(folder) / SETTINGS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def device_from_user_agent(user_agent: str) -> dict:
    """What the browser says about the phone. Note: from iOS 26, Safari reports the OS as 18_6
    in the user agent; the 'Version/' number then tracks the real iOS major version."""
    ios = re.search(r"(?:iPhone|CPU) OS (\d+)_(\d+)(?:_(\d+))?", user_agent)
    safari = re.search(r"Version/(\d+(?:\.\d+)*)", user_agent)
    android = re.search(r"Android (\d+(?:\.\d+)*)", user_agent)
    return {"user_agent": user_agent,
            "platform": "iPhone" if "iPhone" in user_agent else "Android" if android else "other",
            "ios_version_in_user_agent": ".".join(g for g in ios.groups() if g) if ios else None,
            "safari_version": safari.group(1) if safari else None,
            "android_version": android.group(1) if android else None}


# ------------------------------------------------------------------ recording_profile.json

PROFILE_FILE = Path(__file__).resolve().parent / "recording_profile.json"
DEFAULT_PROFILE = {
    "schema": "kinetiflow-recording-profile-1",
    "default_preset": "ns1_study",
    "presets": [
        {"id": "ns1_study", "label": "NS1 study (pre-registered)", "endpoint_s": 900, "early_window_s": 60,
         "sample_hz": 1, "max_grey_drift_dn": 3, "control_min_contrast_dn": None, "record_until_s": 915},
        {"id": "pilot_20min", "label": "Pilot, 20 min endpoint", "endpoint_s": 1200, "early_window_s": 60,
         "sample_hz": 1, "max_grey_drift_dn": 3, "control_min_contrast_dn": None, "record_until_s": 1220},
    ],
    "study_quality": {"min_bitrate_mbit_s": 10, "min_short_side_px": 1080},
    "recorder": {"width": 1920, "height": 1080, "frame_rate": 30, "video_bits_per_second": 15_000_000,
                 "mime_types": ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"],
                 "chunk_s": 5, "settle_s": 3, "torch": False, "zoom": 1},
}


def _number(value, name, low=None, high=None, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError(f"{name} must be a number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def validate_profile(profile: dict) -> dict:
    """Check every field the app uses; raise ValueError naming the first problem."""
    if not isinstance(profile, dict):
        raise ValueError("the profile must be a JSON object")
    presets = profile.get("presets")
    if not isinstance(presets, list) or not presets:
        raise ValueError("presets must be a non-empty list")
    ids = set()
    for preset in presets:
        if not isinstance(preset, dict) or not isinstance(preset.get("id"), str) or not preset["id"]:
            raise ValueError("every preset needs an id")
        if preset["id"] in ids:
            raise ValueError(f"preset id {preset['id']} is used twice")
        ids.add(preset["id"])
        if not isinstance(preset.get("label"), str) or not preset["label"].strip():
            raise ValueError(f"preset {preset['id']} needs a label")
        early = _number(preset.get("early_window_s"), f"{preset['id']}.early_window_s", 1, 3600)
        endpoint = _number(preset.get("endpoint_s"), f"{preset['id']}.endpoint_s", 10, 7200)
        if endpoint - 5 <= early:
            raise ValueError(f"preset {preset['id']}: the endpoint window must begin after the early window")
        _number(preset.get("sample_hz"), f"{preset['id']}.sample_hz", 0.01, 1)
        _number(preset.get("max_grey_drift_dn"), f"{preset['id']}.max_grey_drift_dn", 0, 255)
        _number(preset.get("control_min_contrast_dn"), f"{preset['id']}.control_min_contrast_dn", allow_none=True)
        if _number(preset.get("record_until_s"), f"{preset['id']}.record_until_s", 0, 7200) < endpoint + 5:
            raise ValueError(f"preset {preset['id']}: record_until_s must reach the end of the endpoint window")
    if profile.get("default_preset") not in ids:
        raise ValueError("default_preset must be one of the preset ids")
    quality = profile.get("study_quality")
    if not isinstance(quality, dict):
        raise ValueError("study_quality is missing")
    _number(quality.get("min_bitrate_mbit_s"), "study_quality.min_bitrate_mbit_s", 0, 1000)
    _number(quality.get("min_short_side_px"), "study_quality.min_short_side_px", 0, 10000)
    recorder = profile.get("recorder")
    if not isinstance(recorder, dict):
        raise ValueError("recorder is missing")
    _number(recorder.get("width"), "recorder.width", 160, 7680)
    _number(recorder.get("height"), "recorder.height", 120, 7680)
    _number(recorder.get("frame_rate"), "recorder.frame_rate", 1, 240)
    _number(recorder.get("video_bits_per_second"), "recorder.video_bits_per_second", 100_000, 200_000_000)
    _number(recorder.get("chunk_s"), "recorder.chunk_s", 1, 60)
    _number(recorder.get("settle_s"), "recorder.settle_s", 0, 30)
    _number(recorder.get("zoom"), "recorder.zoom", 0.1, 20)
    if not isinstance(recorder.get("torch"), bool):
        raise ValueError("recorder.torch must be true or false")
    types = recorder.get("mime_types")
    if not isinstance(types, list) or not types or not all(isinstance(t, str) and t.startswith("video/") for t in types):
        raise ValueError("recorder.mime_types must list video types")
    return profile


def load_profile(path: Path = PROFILE_FILE) -> dict:
    """The recording profile, or the built-in defaults (with `profile_warning`) if the file is missing or bad."""
    try:
        return {**validate_profile(json.loads(Path(path).read_text())), "profile_warning": None}
    except (OSError, ValueError) as exc:
        warning = f"{Path(path).name} not used ({exc}); using built-in defaults."
        print("Warning: " + warning, flush=True)
        return {**json.loads(json.dumps(DEFAULT_PROFILE)), "profile_warning": warning}


# ------------------------------------------------------------------ container metadata (MOV/MP4)
# Read only, for recording_settings.json: which device and software wrote the file. This helps tell
# a camera original from a copy the phone re-encoded (for example when picked from the photo library).

_TEXT_KEYS = {b"\xa9too": "encoder", b"\xa9swr": "software", b"\xa9mak": "make", b"\xa9mod": "model",
              b"\xa9day": "creation_date", b"\xa9enc": "encoded_by"}


def _boxes(data: bytes, start: int, end: int):
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack(">I4s", data[i:i + 8])
        header = 8
        if size == 1:
            if i + 16 > end:
                return
            size, header = struct.unpack(">Q", data[i + 8:i + 16])[0], 16
        elif size == 0:
            size = end - i
        if size < header or i + size > end:
            return
        yield kind, i + header, i + size
        i += size


def _data_value(data: bytes, start: int, end: int):
    """Value of an iTunes-style 'data' box (UTF-8 text only)."""
    for kind, s, e in _boxes(data, start, end):
        if kind == b"data" and e - s >= 8 and struct.unpack(">I", data[s:s + 4])[0] & 0xFFFFFF == 1:
            return data[s + 8:e].decode("utf-8", "replace").strip("\x00").strip()
    return None


def _meta(data: bytes, start: int, end: int, out: dict) -> None:
    if end - start >= 12 and data[start:start + 4] == b"\x00\x00\x00\x00" and data[start + 8:start + 12] == b"hdlr":
        start += 4                                    # ISO 'meta' is a full box (version and flags first)
    keys = []
    for kind, s, e in _boxes(data, start, end):
        if kind == b"keys" and e - s >= 8:
            # Entries: size (4 bytes), namespace (4, usually 'mdta'), key name (size - 8).
            keys, i = [], s + 8
            while i + 8 <= e:
                size = struct.unpack(">I", data[i:i + 4])[0]
                if size < 8 or i + size > e:
                    break
                keys.append(data[i + 8:i + size].decode("utf-8", "replace"))
                i += size
        elif kind == b"ilst":
            for item, s2, e2 in _boxes(data, s, e):
                value = _data_value(data, s2, e2)
                if value is None:
                    continue
                index = struct.unpack(">I", item)[0]
                if item in _TEXT_KEYS:
                    out.setdefault(_TEXT_KEYS[item], value)
                elif 1 <= index <= len(keys):
                    out.setdefault(keys[index - 1], value)


def _udta(data: bytes, start: int, end: int, out: dict) -> None:
    for kind, s, e in _boxes(data, start, end):
        if kind == b"meta":
            _meta(data, s, e, out)
        elif kind in _TEXT_KEYS:
            value = _data_value(data, s, e)
            if value is None and e - s > 4:          # QuickTime text atom: length, language, text
                length = struct.unpack(">H", data[s:s + 2])[0]
                value = data[s + 4:s + 4 + length].decode("utf-8", "replace").strip("\x00").strip()
            if value:
                out.setdefault(_TEXT_KEYS[kind], value)


def container_metadata(path: Path, max_moov_bytes: int = 64 * 1024 * 1024) -> dict:
    """Make, model, software, creation date, encoder and compressor name from a MOV/MP4 file."""
    out: dict = {}
    try:
        with Path(path).open("rb") as handle:
            size_total = os.fstat(handle.fileno()).st_size
            offset = 0
            while offset + 8 <= size_total:
                handle.seek(offset)
                header = handle.read(16)
                size, kind = struct.unpack(">I4s", header[:8])
                head = 8
                if size == 1:
                    size, head = struct.unpack(">Q", header[8:16])[0], 16
                elif size == 0:
                    size = size_total - offset
                if size < head:
                    break
                if kind == b"ftyp":
                    handle.seek(offset + head)
                    out["major_brand"] = handle.read(4).decode("latin-1").strip()
                if kind == b"moov" and size <= max_moov_bytes:
                    handle.seek(offset)
                    moov = handle.read(size)
                    for child, s, e in _boxes(moov, head, size):
                        if child == b"meta":
                            _meta(moov, s, e, out)
                        elif child == b"udta":
                            _udta(moov, s, e, out)
                        elif child == b"trak":
                            _compressor(moov, s, e, out)
                    break
                offset += size
    except (OSError, struct.error):
        pass
    return {k: v for k, v in out.items() if isinstance(v, str) and v and len(v) <= 200}


def _compressor(data: bytes, start: int, end: int, out: dict) -> None:
    """Compressor name of the first video track (trak/mdia/minf/stbl/stsd)."""
    path = [b"mdia", b"minf", b"stbl", b"stsd"]
    s, e = start, end
    for name in path:
        found = next(((cs, ce) for kind, cs, ce in _boxes(data, s, e) if kind == name), None)
        if not found:
            return
        s, e = found
    for kind, cs, ce in _boxes(data, s + 8, e):           # skip version/flags and entry count
        if ce - cs >= 42 + 32 and kind in (b"avc1", b"avc3", b"hvc1", b"hev1", b"mp4v", b"vp09", b"av01"):
            length = min(31, data[cs + 42])
            name = data[cs + 43:cs + 43 + length].decode("latin-1").strip("\x00").strip()
            if name:
                out.setdefault("compressor", name)
            return


# ------------------------------------------------------------------ was the video recompressed on the phone?

RECOMPRESSED_TEXT = "Video was recompressed by the phone: fine for demos, not for study data"


def recompression_check(video: dict, metadata: dict, limits: dict) -> dict:
    """Compare the received video with the study-quality limits of the recording profile.

    This is a check of the recording, not an analysis result. Reasons are listed in words.
    """
    reasons = []
    rate, width, height = video.get("bitrate_mbit_s"), video.get("width"), video.get("height")
    if rate is not None and rate < limits["min_bitrate_mbit_s"]:
        reasons.append(f"bitrate {rate:.1f} Mbit/s is under {limits['min_bitrate_mbit_s']:g} Mbit/s")
    if width and height and min(width, height) < limits["min_short_side_px"]:
        reasons.append(f"resolution {width} x {height} is below {limits['min_short_side_px']}p")
    return {"warning": bool(reasons), "message": RECOMPRESSED_TEXT if reasons else None, "reasons": reasons,
            "limits": {k: v for k, v in limits.items() if k != "about"}, "container_metadata": metadata}
