"""Ambient temperature and humidity for a run, from the SHT40 log (scripts/sht40_logger.py).

The video's own recording start (iPhone: `com.apple.quicktime.creationdate`; any MOV/MP4: the
`mvhd` creation time; the two agree on iPhone originals) plus the application time
and the endpoint give the wall-clock window in which the cassette developed. The SHT40 readings
inside that window are summarised (mean, min, max, coverage) and stored in the run's metadata as
`ambient_sensor`. If the operator left temperature or humidity blank and the window is at least
80% covered, `temperature_c` / `relative_humidity_pct` are filled with the window means; values
typed by hand are never replaced.

Clock assumption: the phone and the Mac both set their time automatically (seconds apart).
Read only; nothing here changes `pilot_analysis.analyze_recording`.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import os
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "data" / "env_logs"
MIN_COVERAGE = 0.8
MAX_GAP_S = 5.0          # a gap longer than this between readings counts as uncovered time
_EPOCH_1904 = dt.datetime(1904, 1, 1, tzinfo=dt.timezone.utc)


def _mvhd(path: Path) -> tuple[dt.datetime | None, float | None]:
    """(creation time UTC, duration s) from the top-level moov/mvhd box of a MOV/MP4."""
    try:
        with Path(path).open("rb") as handle:
            total, offset = os.fstat(handle.fileno()).st_size, 0
            while offset + 8 <= total:
                handle.seek(offset)
                size, kind = struct.unpack(">I4s", handle.read(8))
                head = 8
                if size == 1:
                    size, head = struct.unpack(">Q", handle.read(8))[0], 16
                elif size == 0:
                    size = total - offset
                if size < head:
                    break
                if kind == b"moov":
                    handle.seek(offset + head)
                    data = handle.read(min(size - head, 1 << 16))
                    i = data.find(b"mvhd")
                    if i < 4:
                        return None, None
                    version = data[i + 4]
                    if version == 1:
                        created, _, scale, length = struct.unpack(">QQIQ", data[i + 8:i + 36])
                    else:
                        created, _, scale, length = struct.unpack(">IIII", data[i + 8:i + 24])
                    when = _EPOCH_1904 + dt.timedelta(seconds=created) if created else None
                    return when, (length / scale if scale else None)
                offset += size
    except (OSError, struct.error, OverflowError):
        pass
    return None, None


def _parse_iso(text: str) -> dt.datetime | None:
    text = text.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z"):
        try:
            return dt.datetime.strptime(text, fmt).astimezone(dt.timezone.utc)
        except ValueError:
            continue
    try:
        value = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        return value.astimezone(dt.timezone.utc) if value.tzinfo else None
    except ValueError:
        return None


def recording_start(path: Path, container: dict | None = None) -> tuple[dt.datetime | None, str | None]:
    """Wall-clock start of the recording and where it came from."""
    if container is None:
        from recording import container_metadata
        container = container_metadata(path)
    apple = container.get("com.apple.quicktime.creationdate")
    if apple and (when := _parse_iso(apple)):
        return when, "com.apple.quicktime.creationdate"
    when, _ = _mvhd(path)
    if when and when.year >= 2020:                 # 1904/1970 means the field was never set
        return when, "mvhd creation_time"
    return None, None


def read_logs(start: dt.datetime, end: dt.datetime, folder: Path = LOG_DIR) -> tuple[list[tuple], list[str]]:
    """Readings (unix s, °C, %RH) between start and end (UTC), from the daily CSV files."""
    if not folder.is_dir():
        return [], []
    lo, hi = start.timestamp(), end.timestamp()
    days = {(start.astimezone() + dt.timedelta(days=d)).date().isoformat() for d in range(-1, 2)}
    days |= {(end.astimezone() + dt.timedelta(days=d)).date().isoformat() for d in range(-1, 2)}
    rows, used = [], []
    for day in sorted(days):
        path = folder / f"sht40_{day}.csv"
        if not path.is_file():
            continue
        found = False
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    t, temp, rh = float(row["unix_time_s"]), float(row["temperature_c"]), float(row["relative_humidity_pct"])
                except (KeyError, TypeError, ValueError):
                    continue
                if lo <= t <= hi and math.isfinite(temp) and math.isfinite(rh):
                    rows.append((t, temp, rh))
                    found = True
        if found:
            used.append(path.name)
    rows.sort()
    return rows, used


def coverage(times: list[float], lo: float, hi: float) -> float:
    """Fraction of [lo, hi] within MAX_GAP_S / 2 of a reading (gaps over MAX_GAP_S count as missing)."""
    if hi <= lo or not times:
        return 0.0
    half, covered, reach = MAX_GAP_S / 2, 0.0, lo
    for t in times:
        a, b = max(reach, t - half, lo), min(t + half, hi)
        if b > a:
            covered += b - a
            reach = b
    return round(min(1.0, covered / (hi - lo)), 3)


def _stats(values: list[float]) -> dict:
    return {"mean": round(sum(values) / len(values), 2), "min": round(min(values), 2), "max": round(max(values), 2)}


def summarise(video: Path, reaction_start_s: float, endpoint_s: float, *, folder: Path = LOG_DIR,
              container: dict | None = None) -> dict | None:
    """`ambient_sensor` record for one cassette, or None when no SHT40 log exists at all."""
    if not folder.is_dir() or not any(folder.glob("sht40_*.csv")):
        return None
    start, source = recording_start(video, container)
    record = {"sensor": "SHT40 via ESP32 (scripts/sht40_logger.py)",
              "window": "application time to endpoint (video clock + recording start)",
              "min_coverage_to_fill": MIN_COVERAGE}
    if start is None:
        return {**record, "status": "no_recording_start_time",
                "note": "The video has no creation time, so its readings cannot be matched."}
    lo = start + dt.timedelta(seconds=float(reaction_start_s))
    _, duration = _mvhd(video)
    end_s = float(reaction_start_s) + float(endpoint_s) + 5.0
    if duration:
        end_s = min(end_s, duration)
    hi = start + dt.timedelta(seconds=end_s)
    rows, files = read_logs(lo, hi, folder)
    record.update({"recording_start_utc": start.isoformat(timespec="seconds"), "recording_start_from": source,
                   "window_utc": [lo.isoformat(timespec="seconds"), hi.isoformat(timespec="seconds")],
                   "log_files": files, "n_readings": len(rows)})
    if not rows:
        return {**record, "status": "no_readings_in_window"}
    cov = coverage([r[0] for r in rows], lo.timestamp(), hi.timestamp())
    return {**record, "status": "ok" if cov >= MIN_COVERAGE else "partial_coverage", "coverage_fraction": cov,
            "temperature_c": _stats([r[1] for r in rows]),
            "relative_humidity_pct": _stats([r[2] for r in rows])}


def attach(metadata: dict, video: Path, reaction_start_s: float, endpoint_s: float, **kwargs) -> dict:
    """A copy of `metadata` with `ambient_sensor`, and blank temperature/humidity filled when covered."""
    try:
        record = summarise(video, reaction_start_s, endpoint_s, **kwargs)
    except Exception as exc:              # the sensor log must never stop an analysis
        record = {"status": "error", "error": str(exc)[:200]}
    if record is None:
        return metadata
    out = dict(metadata)
    filled = []
    if record.get("status") == "ok":
        for key in ("temperature_c", "relative_humidity_pct"):
            if out.get(key) in (None, ""):
                out[key] = record[key]["mean"]
                filled.append(key)
    record["filled_fields"] = filled
    out["ambient_sensor"] = record
    return out
