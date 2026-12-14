"""SHT40 logger parsing and matching its readings to a recording (phone_capture/ambient.py)."""

import csv
import datetime as dt
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phone_capture"))
sys.path.insert(0, str(ROOT / "scripts"))

import ambient  # noqa: E402
import sht40_logger  # noqa: E402

START = dt.datetime(2026, 11, 21, 5, 0, 0, tzinfo=dt.timezone.utc)


def fake_mov(path: Path, start: dt.datetime, duration_s: float, apple_date: str | None = None) -> Path:
    """ftyp + moov/mvhd (version 0) only: enough for the creation time and duration."""
    created = int((start - ambient._EPOCH_1904).total_seconds())
    mvhd_body = bytes(4) + struct.pack(">IIII", created, created, 600, int(duration_s * 600)) + bytes(80)
    mvhd = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    ftyp = struct.pack(">I4s", 16, b"ftyp") + b"qt  " + bytes(4)
    path.write_bytes(ftyp + moov)
    return path


def write_log(folder: Path, start: dt.datetime, seconds: int, temp=25.0, rh=50.0, skip=range(0)):
    folder.mkdir(parents=True, exist_ok=True)
    day = start.astimezone().date().isoformat()
    with (folder / f"sht40_{day}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(sht40_logger.COLUMNS)
        for i in range(seconds):
            if i in skip:
                continue
            t = start.timestamp() + i
            writer.writerow([f"{t:.3f}", "", i * 1000, f"{temp + (i % 2) * 0.2:.2f}", f"{rh:.2f}"])


def test_parse_line():
    assert sht40_logger.parse_line("28532,28.18,51.62,") == (28532, 28.18, 51.62)
    assert sht40_logger.parse_line("28.18,51.62") == (None, 28.18, 51.62)
    assert sht40_logger.parse_line("SHT40 found") is None
    assert sht40_logger.parse_line("1000,28.1,150") is None          # humidity outside 0–100
    assert sht40_logger.parse_line("") is None


def test_dedupe_drops_repeated_copies():
    d = sht40_logger.Dedupe()
    a, b = (1000, 28.0, 50.0), (2000, 28.1, 50.0)
    assert [d.keep(x, 0.0) for x in (a, a, a, b, b)] == [True, False, False, True, False]
    assert d.dropped == 3


def test_recording_start_prefers_apple_date(tmp_path):
    video = fake_mov(tmp_path / "v.mov", START, 120)
    when, source = ambient.recording_start(video, {"com.apple.quicktime.creationdate": "2026-11-21T10:31:00+0530"})
    assert when == START + dt.timedelta(minutes=1) and source == "com.apple.quicktime.creationdate"
    when, source = ambient.recording_start(video, {})
    assert when == START and source == "mvhd creation_time"


def test_fills_blank_fields_from_window(tmp_path):
    logs = tmp_path / "logs"
    write_log(logs, START - dt.timedelta(seconds=30), 400)
    video = fake_mov(tmp_path / "v.mov", START, 300)
    out = ambient.attach({"run_id": "KF 1", "temperature_c": None, "relative_humidity_pct": "48"},
                         video, 10.0, 200.0, folder=logs, container={})
    record = out["ambient_sensor"]
    assert record["status"] == "ok" and record["coverage_fraction"] == 1.0
    assert record["window_utc"][0] == (START + dt.timedelta(seconds=10)).isoformat()
    assert out["temperature_c"] == record["temperature_c"]["mean"] and 25.0 <= out["temperature_c"] <= 25.2
    assert out["relative_humidity_pct"] == "48"                     # typed by hand: kept
    assert record["filled_fields"] == ["temperature_c"]


def test_partial_coverage_does_not_fill(tmp_path):
    logs = tmp_path / "logs"
    write_log(logs, START, 300, skip=range(20, 200))
    video = fake_mov(tmp_path / "v.mov", START, 300)
    out = ambient.attach({"temperature_c": None}, video, 0.0, 250.0, folder=logs, container={})
    assert out["ambient_sensor"]["status"] == "partial_coverage"
    assert out["temperature_c"] is None and out["ambient_sensor"]["filled_fields"] == []


def test_no_log_folder_changes_nothing(tmp_path):
    video = fake_mov(tmp_path / "v.mov", START, 300)
    meta = {"run_id": "x"}
    assert ambient.attach(meta, video, 0.0, 100.0, folder=tmp_path / "none", container={}) is meta


def test_video_without_start_time(tmp_path):
    logs = tmp_path / "logs"
    write_log(logs, START, 10)
    out = ambient.attach({}, ROOT / "phone_capture" / "software_test_only.avi", 0.0, 5.0, folder=logs)
    assert out["ambient_sensor"]["status"] == "no_recording_start_time"
