"""Log temperature and humidity from the SHT40 on the ESP32 (USB serial) to a CSV on the Mac.

The ESP32 sketch prints one line per second: `<millis>,<temperature °C>,<humidity %RH>,`.
Each line is stamped with the Mac's clock when it arrives and appended to
`data/env_logs/sht40_<YYYY-MM-DD>.csv` (one file per local day):

    unix_time_s,local_time,esp_millis,temperature_c,relative_humidity_pct

The phone app reads these files to fill each run's temperature and humidity for the time the
cassette was developing (phone_capture/ambient.py). Keep the logger running for the whole session.

    .venv/bin/python scripts/sht40_logger.py           # log until Control-C
    .venv/bin/python scripts/sht40_logger.py --check   # print 5 s of readings, write nothing

Standard library only (termios). The port is found automatically (/dev/cu.usbserial*, usbmodem*,
SLAB_USBtoUART*, wchusbserial*); use --port if several are plugged in.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import glob
import os
import re
import select
import sys
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "data" / "env_logs"
COLUMNS = ["unix_time_s", "local_time", "esp_millis", "temperature_c", "relative_humidity_pct"]
PORT_PATTERNS = ["/dev/cu.usbserial*", "/dev/cu.usbmodem*", "/dev/cu.SLAB_USBtoUART*", "/dev/cu.wchusbserial*"]
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def find_ports() -> list[str]:
    return sorted({p for pattern in PORT_PATTERNS for p in glob.glob(pattern)})


def parse_line(line: str) -> tuple[int | None, float, float] | None:
    """(esp_millis, °C, %RH) from one sketch line, or None for start-up text and broken lines.

    Accepts `millis,T,RH` (the current sketch, trailing comma allowed) and `T,RH`.
    The SHT40's range is -40–125 °C and 0–100 %RH; anything outside is rejected.
    """
    values = NUMBER.findall(line)
    if len(values) == 3:
        millis, temp, rh = int(float(values[0])), float(values[1]), float(values[2])
    elif len(values) == 2:
        millis, temp, rh = None, float(values[0]), float(values[1])
    else:
        return None
    if not (-40.0 <= temp <= 125.0 and 0.0 <= rh <= 100.0):
        return None
    return millis, temp, rh


class Dedupe:
    """Drop repeated copies of one reading.

    Some USB-serial adapters hand the same line over thousands of times in a second right after
    the port is opened. Each sketch line carries the ESP32's
    millis(), so a repeat is recognisable: the same millis as the previous kept line. Lines without
    millis are dropped when identical to the previous one within 0.5 s.
    """

    def __init__(self):
        self.last, self.last_time, self.dropped = None, 0.0, 0

    def keep(self, parsed, now: float) -> bool:
        millis = parsed[0]
        repeat = (parsed == self.last) if millis is not None else (parsed == self.last and now - self.last_time < 0.5)
        if repeat:
            self.dropped += 1
            return False
        self.last, self.last_time = parsed, now
        return True


def open_port(path: str, baud: int) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    speed = getattr(termios, f"B{baud}")
    attrs[0] = 0                                                 # iflag: raw input
    attrs[1] = 0                                                 # oflag
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL      # cflag: 8N1, ignore modem lines
    attrs[3] = 0                                                 # lflag: no echo, no line editing
    attrs[4] = attrs[5] = speed
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIFLUSH)                        # drop half-read bytes from before
    return fd


def read_lines(fd: int, timeout_s: float = 2.0):
    """Yield complete text lines; raises OSError when the board is unplugged."""
    buffer = b""
    while True:
        ready, _, _ = select.select([fd], [], [], timeout_s)
        if not ready:
            yield None                                           # nothing for a while: let the caller check
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            raise OSError("serial port closed")
        buffer += chunk
        *lines, buffer = buffer.split(b"\n")
        for raw in lines:
            yield raw.decode("ascii", "replace").strip()


class DailyCsv:
    def __init__(self, folder: Path):
        self.folder, self.day, self.handle, self.writer = folder, None, None, None

    def write(self, now: float, millis, temp: float, rh: float) -> Path:
        local = dt.datetime.fromtimestamp(now).astimezone()
        day = local.date().isoformat()
        if day != self.day:
            self.close()
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"sht40_{day}.csv"
            new = not path.exists() or path.stat().st_size == 0
            self.handle = path.open("a", newline="")
            self.writer = csv.writer(self.handle)
            if new:
                self.writer.writerow(COLUMNS)
            self.day, self.path = day, path
        self.writer.writerow([f"{now:.3f}", local.isoformat(timespec="seconds"),
                              "" if millis is None else millis, f"{temp:.2f}", f"{rh:.2f}"])
        self.handle.flush()
        return self.path

    def close(self):
        if self.handle:
            self.handle.close()
        self.handle = None
        self.day = None


def single_instance(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".logger.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("The SHT40 logger is already running in another window.", flush=True)
        sys.exit(0)
    return lock


def check(port: str, baud: int, seconds: float) -> int:
    fd = open_port(port, baud)
    end, good, dedupe = time.time() + seconds, 0, Dedupe()
    try:
        for line in read_lines(fd, 0.5):
            if time.time() > end:
                break
            if line is None or line == "":
                continue
            parsed = parse_line(line)
            if parsed and not dedupe.keep(parsed, time.time()):
                continue
            print(f"{line!r:40} -> " + (f"{parsed[1]:.2f} °C, {parsed[2]:.2f} %RH" if parsed else "ignored"))
            good += parsed is not None
    finally:
        os.close(fd)
    print(f"{good} readings in {seconds:g} s from {port} at {baud} baud"
          + (f" ({dedupe.dropped} repeated copies dropped)." if dedupe.dropped else "."))
    return 0 if good else 1


def run(port_arg: str | None, baud: int, folder: Path) -> None:
    lock = single_instance(folder)  # noqa: F841 (held until exit)
    out = DailyCsv(folder)
    count, last_note, waiting_said = 0, time.time(), False
    try:
        while True:
            ports = [port_arg] if port_arg else find_ports()
            if not ports or not os.path.exists(ports[0]):
                if not waiting_said:
                    print("Waiting for the ESP32 (plug it in by USB)…", flush=True)
                    waiting_said = True
                time.sleep(2)
                continue
            port = ports[0]
            try:
                fd = open_port(port, baud)
            except OSError as exc:
                print(f"Cannot open {port}: {exc}. Retrying (close the Arduino Serial Monitor if it is open).",
                      flush=True)
                time.sleep(3)
                continue
            print(f"Logging SHT40 from {port} at {baud} baud into {folder}/ (Control-C stops).", flush=True)
            waiting_said, last_reading, dedupe = False, time.time(), Dedupe()
            try:
                for line in read_lines(fd):
                    now = time.time()
                    parsed = parse_line(line) if line else None
                    if parsed and not dedupe.keep(parsed, now):
                        continue
                    if parsed:
                        path = out.write(now, *parsed)
                        count, last_reading = count + 1, now
                        if now - last_note >= 60 or count == 1:
                            print(f"{dt.datetime.now():%H:%M:%S}  {parsed[1]:.2f} °C  {parsed[2]:.2f} %RH  "
                                  f"({count} readings, {path.name})", flush=True)
                            last_note = now
                    elif now - last_reading > 15:
                        print("No readings for 15 s: is the sketch running and the SHT40 connected?", flush=True)
                        last_reading = now
            except OSError:
                print("The ESP32 was disconnected. Waiting for it to come back…", flush=True)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
            time.sleep(2)
    except KeyboardInterrupt:
        print(f"\nSHT40 logger stopped after {count} readings.", flush=True)
    finally:
        out.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="Serial port, e.g. /dev/cu.usbserial-0001 (found automatically)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--out", type=Path, default=LOG_DIR, help="Folder for the daily CSV files")
    parser.add_argument("--check", action="store_true", help="Print 5 s of readings and write nothing")
    args = parser.parse_args(argv)
    if args.check:
        ports = [args.port] if args.port else find_ports()
        if not ports:
            print("No ESP32 serial port found. Plug it in by USB.")
            return 1
        return check(ports[0], args.baud, 5.0)
    run(args.port, args.baud, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
