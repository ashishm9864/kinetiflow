"""Local, offline browser interface for analytical pilot recordings.

The phone records with Apple's Camera app. Python and image analysis run on the
Mac; this server does not make a disease call or invoke an hCG checkpoint.

Default: `server.py --open` serves the Mac page on 127.0.0.1 over HTTP only.
`server.py --lan` also serves the phone app to phones on the same Wi-Fi: it listens
on all addresses, requires the access token on every request, and uses HTTPS when
mkcert is set up (see phone_capture/PHONE_APP.md).
"""
from __future__ import annotations

import argparse
import base64
import csv
import errno
import hmac
import json
import math
import mimetypes
import os
import re
import shutil
import ssl
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import ambient  # noqa: E402  (phone_capture/ambient.py)
import lan  # noqa: E402  (phone_capture/lan.py)
import recording  # noqa: E402  (phone_capture/recording.py)
import regions  # noqa: E402  (phone_capture/regions.py)
import uploads  # noqa: E402  (phone_capture/uploads.py)

RUN_ID = re.compile(r"[0-9a-f]{32}")
RECORDING_METHODS = {"phone_camera_app": "Phone camera app (native)",
                     "existing_video": "Existing video chosen on the phone"}

MAX_UPLOAD_BYTES = 4 * 1024**3
TOKEN_COOKIE = "kf_token"
TOKEN_HEADER = "X-KinetiFlow-Token"
LAN_BIND = "0.0.0.0"         # all addresses in LAN mode (tests replace this with 127.0.0.1)
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


def analysis_settings(values: dict) -> dict:
    """The analysis options from a request, converted exactly as the desktop page's request is."""
    settings = {name: float(values[name]) for name in
                ("endpoint_s", "early_window_s", "reaction_start_s", "sample_hz", "max_grey_drift_dn")}
    control_min = values.get("control_min_contrast_dn")
    settings["control_min_contrast_dn"] = None if control_min in (None, "") else float(control_min)
    return settings


def run_analysis(source: Path, output_root: Path, job_id: str, rois: dict, settings: dict, metadata: dict,
                 extra_files=(), original: Path | None = None) -> dict:
    """Run the unchanged `pilot_analysis.analyze_recording` and bundle its outputs in a ZIP.

    Used by both the desktop page and the phone app, so both write the same files to
    <run folder>/analysis/<job_id>/. The phone app adds `extra_files` (its recording settings
    and region picture) to the ZIP only.
    """
    from pilot_analysis import analyze_recording
    # SHT40 readings for the application-to-endpoint window (only if a log exists; see ambient.py).
    # `original` keeps the phone's creation time when the analysis reads a repackaged copy.
    metadata = ambient.attach(metadata, original or source, settings["reaction_start_s"], settings["endpoint_s"])
    result = analyze_recording(source, source.parent / "analysis" / job_id, metadata=metadata, **rois, **settings)
    # Keep trace and summary neighbours when students transfer the
    # results. Ordinary individual browser downloads rename files.
    safe_run = re.sub(r"[^A-Za-z0-9_-]", "_", str(metadata.get("run_id", "run")))[:64] or "run"
    bundle_name = safe_run + "-" + job_id[:8]
    bundle_path = source.parent / "analysis" / job_id / (bundle_name + ".zip")
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as bundle:
        for filename in result["outputs"].values():
            file_path = Path(filename)
            bundle.write(file_path, bundle_name + "/" + file_path.name)
        for extra in extra_files:
            bundle.write(extra, bundle_name + "/" + Path(extra).name)
    result["outputs"]["run_bundle_zip"] = str(bundle_path)
    outputs = {name: "/outputs/" + Path(filename).relative_to(output_root).as_posix()
               for name, filename in result["outputs"].items()}
    job = {"status": "complete", "summary": result["summary"], "outputs": outputs}
    json.dumps(job, allow_nan=False)
    return job


def auto_sources(auto: dict | None, position: str, rois_xywh: dict, start_s: float) -> dict:
    """Where this cassette's boxes and start time came from, judged on the Mac (not told by the phone).

    "automatic" only when they are exactly what the detector proposed; anything else was set by hand.
    Kept with the analysis in recording_settings.json (also in the result ZIP); the analysis's own
    files stay identical to the desktop page's.
    """
    auto = auto or {}
    proposed = next((c for c in auto.get("cassettes", []) if c.get("position") == position), None) \
        if auto.get("status") == "done" else None
    same_boxes = bool(proposed and proposed.get("rois") and
                      all(list(proposed["rois"][n]) == list(rois_xywh[n]) for n in regions.REGION_NAMES))
    same_start = bool(proposed and proposed.get("reaction_start_s") is not None and
                      abs(float(proposed["reaction_start_s"]) - float(start_s)) < 1e-6)
    out = {"boxes": "automatic, checked on the phone" if same_boxes else "drawn by hand",
           "start": "automatic" if same_start else "set by hand"}
    if proposed:
        out.update(detection=auto.get("detect_id"), region_confidence=proposed.get("region_confidence"),
                   start_found_from=proposed.get("start_method") or None)
    return out


class PilotServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, output_root: Path, *, token: str | None = None,
                 max_upload_bytes: int = MAX_UPLOAD_BYTES, lan_info: dict | None = None):
        super().__init__(address, PilotHandler)
        self.output_root = output_root.resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.uploads: dict[str, Path] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.token = token                  # None = no token needed (default 127.0.0.1 mode)
        self.max_upload_bytes = int(max_upload_bytes)
        self.lan_info = lan_info            # set only in LAN mode
        self.https = False
        self.preparing: set[str] = set()    # phone runs whose video is being checked/prepared
        self.analysing: set[str] = set()    # phone runs with an analysis in progress
        self.detecting: set[str] = set()    # phone runs whose cassettes and boxes are being found
        self.profile = recording.load_profile()
        # Phone-app state that is not a recording (templates, unfinished uploads): data/phone_app/.
        self.state_dir = self.output_root.parent / "phone_app"
        self.chunked = uploads.UploadStore(self.state_dir)   # resumable phone uploads (desktop uses self.uploads)

    # Phone runs

    def run_folder(self, run_id: str) -> Path:
        """Folder of a phone run (data/pilot_recordings/<id>/), checked to be one of ours."""
        if not RUN_ID.fullmatch(run_id or ""):
            raise ValueError("Unknown run.")
        folder = self.output_root / run_id
        if recording.read_settings(folder) is None:
            raise ValueError("Unknown run.")
        return folder

    def analysis_source(self, run_id: str) -> tuple[Path, dict]:
        """The file the analysis reads for this run (the original, or its prepared copy) and its settings."""
        folder = self.run_folder(run_id)
        settings = recording.read_settings(folder)
        name = settings.get("preparation", {}).get("analysis_file")
        if settings.get("preparation", {}).get("status") != "ready" or not name:
            raise ValueError("The video is not ready yet.")
        return folder / name, settings

    def new_phone_run(self, folder: Path, saved: dict, method: str, name: str, user_agent: str,
                      transfer: dict) -> str:
        """Write recording_settings.json for a newly received original and start preparing it."""
        settings = {
            "schema": "kinetiflow-phone-recording-settings-1",
            "run_folder": folder.name,
            "recording_method": method,
            "recording_method_text": RECORDING_METHODS[method],
            "label": None,
            "uploaded_utc": recording.utc_now(),
            "uploaded_file_name": name,
            "original": {**saved, "read_only": True, "duration_s": None},
            "device": recording.device_from_user_agent(user_agent),
            "transfer": transfer,
            "preparation": {"status": "preparing"},
        }
        recording.write_settings(folder, settings)
        self.start_preparation(folder.name)
        return folder.name

    def finish_chunked(self, part: Path, sha256: str, meta: dict, user_agent: str) -> str:
        """Move a completely received upload into a new run folder as its read-only original."""
        with part.open("rb") as handle:
            head = handle.read(16)
        suffix = Path(meta["name"]).suffix.lower()
        suffix = suffix if suffix in recording.VIDEO_SUFFIXES else recording.sniff_suffix(head)
        if suffix is None:
            raise ValueError("This does not look like a video (MOV, MP4, M4V or WebM).")
        folder = self.output_root / uuid.uuid4().hex
        folder.mkdir()
        target = folder / ("original" + suffix)
        try:
            os.replace(part, target)                 # same disk: a rename, no copy
        except OSError:
            shutil.copyfile(part, target)
            part.unlink()
        os.chmod(target, 0o444)
        saved = {"file": target.name, "bytes": target.stat().st_size, "sha256": sha256}
        transfer = {"method": "chunked", "chunk_bytes": meta["chunk_bytes"], "chunks": meta["n_chunks"],
                    "chunks_sent_again": meta["retried_chunks"], "upload_id": meta["upload_id"],
                    "browser_file_type": meta.get("type"), "browser_last_modified": meta.get("last_modified")}
        return self.new_phone_run(folder, saved, meta["method"], meta["name"], user_agent, transfer)

    # Saved analyses (phone and desktop runs)

    def saved_job(self, run_id: str, job_id: str) -> Path:
        """analysis/<job>/ of any run folder (phone or desktop page) that holds a finished analysis."""
        if not RUN_ID.fullmatch(run_id or "") or not RUN_ID.fullmatch(job_id or ""):
            raise ValueError("Unknown analysis.")
        job_dir = self.output_root / run_id / "analysis" / job_id
        if not (job_dir / "summary.json").is_file() or not (job_dir / "trace.csv").is_file():
            raise ValueError("No finished analysis with that id.")
        return job_dir

    def job_video(self, job_dir: Path) -> Path | None:
        """The video file this analysis read, if it is still in its run folder."""
        summary = json.loads((job_dir / "summary.json").read_text())
        name = Path(str(summary.get("provenance", {}).get("source_path", ""))).name
        video = job_dir.parent.parent / name
        return video if name and video.is_file() and video.parent == job_dir.parent.parent else None

    def saved_analyses(self) -> list[dict]:
        """Every finished analysis under the output folder, newest first, for the replay list."""
        found = []
        for summary_path in self.output_root.glob("*/analysis/*/summary.json"):
            job_dir = summary_path.parent
            run_id, job_id = job_dir.parent.parent.name, job_dir.name
            if not RUN_ID.fullmatch(run_id) or not RUN_ID.fullmatch(job_id) or not (job_dir / "trace.csv").is_file():
                continue
            try:
                summary = json.loads(summary_path.read_text())
            except (OSError, ValueError):
                continue
            meta = summary.get("provenance", {}).get("metadata", {})
            found.append({"run_id": run_id, "job_id": job_id, "run_code": meta.get("run_id"),
                          "assay": meta.get("assay"), "analysis_utc": summary.get("provenance", {}).get("analysis_utc"),
                          "recording_status": summary.get("recording_status"),
                          "phone_run": (job_dir.parent.parent / recording.SETTINGS_FILE).is_file(),
                          "has_video": self.job_video(job_dir) is not None})
        return sorted(found, key=lambda a: a["analysis_utc"] or "", reverse=True)

    def start_preparation(self, run_id: str) -> None:
        with self.lock:
            if run_id in self.preparing:
                return
            self.preparing.add(run_id)
        threading.Thread(target=self._prepare, args=(run_id,), daemon=True).start()

    def _prepare(self, run_id: str) -> None:
        folder = self.output_root / run_id
        settings = recording.read_settings(folder)
        try:
            ffmpeg, avconvert = recording.find_ffmpeg(), shutil.which("avconvert")
            prep = recording.prepare(folder, settings["original"]["file"], ffmpeg=ffmpeg, avconvert=avconvert)
            original = recording.video_summary(folder / settings["original"]["file"], prep["original_check"])
            settings["original"]["duration_s"] = original["duration_s"]
            settings["original_video"] = original
            settings["recompression"] = recording.recompression_check(
                original, recording.container_metadata(folder / settings["original"]["file"]),
                self.profile["study_quality"])
            if prep["analysis_file"] and prep["analysis_file"] != settings["original"]["file"]:
                prepared = folder / prep["analysis_file"]
                settings["prepared_video"] = recording.video_summary(prepared, recording.check_video(prepared))
            prep["tools"] = {"ffmpeg": ffmpeg, "avconvert": avconvert}
        except Exception as exc:  # report, never crash the server
            prep = {"status": "failed", "analysis_file": None, "message": f"Preparation failed: {exc}",
                    "steps": [f"Preparation failed: {exc}"]}
        prep["finished_utc"] = recording.utc_now()
        settings["preparation"] = prep
        if prep.get("status") == "ready":   # find the cassettes next (marked here, so no gap in between)
            settings["auto_regions"] = {"status": "detecting", "started_utc": recording.utc_now()}
        recording.write_settings(folder, settings)
        print(f"Phone run {run_id[:8]}: {prep['message']}", flush=True)
        with self.lock:
            self.preparing.discard(run_id)
        if prep.get("status") == "ready":
            self.start_detection(run_id)

    def start_detection(self, run_id: str) -> None:
        """Find the cassettes, their boxes and start times in the background (phone_capture/auto_detect.py)."""
        with self.lock:
            if run_id in self.detecting:
                return
            self.detecting.add(run_id)

        def mark():
            def change(settings):
                if (settings.get("auto_regions") or {}).get("status") != "detecting":
                    settings["auto_regions"] = {"status": "detecting", "started_utc": recording.utc_now()}
            self.update_settings(run_id, change)
        try:
            mark()
        except Exception:
            with self.lock:
                self.detecting.discard(run_id)
            raise
        threading.Thread(target=self._detect, args=(run_id,), daemon=True).start()

    def _detect(self, run_id: str) -> None:
        folder = self.output_root / run_id
        started = time.monotonic()
        try:
            source, settings = self.analysis_source(run_id)
            import auto_detect   # here, not at start-up: the server runs (hand drawing) even if this fails
            proposal = auto_detect.run(source, folder)
        except Exception as exc:  # report, never crash the server; the phone then offers hand drawing
            proposal = {"status": "failed", "cassettes": [], "hand_regions": True, "hand_start": [],
                        "message": f"The Mac could not find the cassettes automatically ({exc}). Draw the boxes by hand.",
                        "error": f"{type(exc).__name__}: {exc}"[:500]}
        proposal.update(started_utc=(recording.read_settings(folder) or {}).get("auto_regions", {}).get("started_utc"),
                        finished_utc=recording.utc_now(), seconds=round(time.monotonic() - started, 1))
        try:
            self.update_settings(run_id, lambda s: s.update(auto_regions=proposal))
            print(f"Phone run {run_id[:8]}: {proposal['message']}", flush=True)
        except Exception as exc:   # the run folder went away meanwhile
            print(f"Phone run {run_id[:8]}: detection result not saved ({exc})", flush=True)
        finally:
            with self.lock:
                self.detecting.discard(run_id)

    def update_settings(self, run_id: str, change) -> dict:
        """Read-modify-write recording_settings.json under the server lock."""
        folder = self.output_root / run_id
        with self.lock:
            settings = recording.read_settings(folder)
            change(settings)
            recording.write_settings(folder, settings)
        return settings

    def start_phone_analysis(self, run_id: str, request: dict) -> dict:
        """Check a phone analysis request and run its cassettes one after the other in the background."""
        source, settings = self.analysis_source(run_id)
        video = settings.get("prepared_video") or settings.get("original_video") or {}
        width, height = int(video.get("width") or 0), int(video.get("height") or 0)
        if width <= 0 or height <= 0:
            raise ValueError("The frame size of this video is unknown.")
        options = request.get("settings")
        if not isinstance(options, dict):
            raise ValueError("Analysis settings are missing.")
        cassettes = request.get("cassettes")
        if not isinstance(cassettes, list) or not 1 <= len(cassettes) <= 2:
            raise ValueError("Send one or two cassettes.")
        positions = [c.get("position") for c in cassettes if isinstance(c, dict)]
        if len(positions) != len(cassettes) or positions[0] != "A" or len(set(positions)) != len(positions) \
                or not set(positions) <= set(regions.POSITIONS):
            raise ValueError("Cassette A is required; Cassette B is optional.")
        planned = []
        for cassette in cassettes:
            position = cassette["position"]
            rois = regions.validate_cassette(cassette.get("rois"), width, height, position)
            metadata = cassette.get("metadata")
            if not isinstance(metadata, dict) or not str(metadata.get("run_id", "")).strip():
                raise ValueError(f"Cassette {position}: enter the run code.")
            json.dumps(metadata, allow_nan=False)
            start = cassette.get("reaction_start_s")
            duration = (settings.get("prepared_video") or settings.get("original_video") or {}).get("duration_s")
            if isinstance(start, bool) or not isinstance(start, (int, float)) or not 0 <= start < (duration or math.inf):
                raise ValueError(f"Cassette {position}: set the application time (a time inside the video).")
            try:
                values = analysis_settings({**options, "reaction_start_s": start})
            except (KeyError, TypeError, ValueError):
                raise ValueError("Analysis settings are incomplete.") from None
            rois_xywh = {name: list(rois[name]) for name in regions.REGION_NAMES}
            source_of = auto_sources(settings.get("auto_regions"), position, rois_xywh, values["reaction_start_s"])
            planned.append({"position": position, "job_id": uuid.uuid4().hex, "status": "queued",
                            "rois_xywh": rois_xywh, "reaction_start_s": values["reaction_start_s"],
                            "metadata": metadata, "settings": values, "regions_from": source_of})
        codes = [str(p["metadata"]["run_id"]).strip() for p in planned]
        if len(set(codes)) != len(codes):
            raise ValueError("Cassette A and Cassette B need different run codes.")
        with self.lock:
            if run_id in self.analysing:
                raise ValueError("An analysis of this video is already running.")
            self.analysing.add(run_id)
        entry = {"request_id": uuid.uuid4().hex[:12], "requested_utc": recording.utc_now(),
                 "preset": str(request.get("preset") or "custom")[:40], "source_file": source.name,
                 "cassettes": planned}
        try:
            # A picture of the regions on the first frame, kept with the run (and in each ZIP).
            frame, _ = regions.frame_at(source, None)
            picture = source.parent / f"regions-{entry['request_id']}.jpg"
            cv2.imwrite(str(picture), regions.overlay(frame, {p["position"]: {n: tuple(r) for n, r in p["rois_xywh"].items()}
                                                              for p in planned}))
            entry["regions_picture"] = picture.name
            self.update_settings(run_id, lambda s: s.setdefault("analyses", []).append(entry))
        except Exception:
            with self.lock:
                self.analysing.discard(run_id)
            raise
        threading.Thread(target=self._analyse, args=(run_id, entry["request_id"]), daemon=True).start()
        return entry

    def _analyse(self, run_id: str, request_id: str) -> None:
        folder = self.output_root / run_id
        try:
            settings_now = recording.read_settings(folder)
            entry = next(a for a in settings_now["analyses"] if a["request_id"] == request_id)
            source = folder / entry["source_file"]
            extras = [folder / recording.SETTINGS_FILE, folder / entry["regions_picture"]]
            for index, cassette in enumerate(entry["cassettes"]):
                def mark(settings, **values):
                    target = next(a for a in settings["analyses"] if a["request_id"] == request_id)
                    target["cassettes"][index].update(values)
                self.update_settings(run_id, lambda s: mark(s, status="running", started_utc=recording.utc_now()))
                rois = {name + "_roi": tuple(cassette["rois_xywh"][name]) for name in regions.REGION_NAMES}
                try:
                    job = run_analysis(source, self.output_root, cassette["job_id"], rois, cassette["settings"],
                                       cassette["metadata"], extra_files=extras,
                                       original=folder / settings_now["original"]["file"])
                    summary = job["summary"]
                    result = {"status": "complete", "outputs": job["outputs"],
                              "recording_status": summary.get("recording_status")}
                except Exception as exc:
                    result = {"status": "failed", "error": str(exc)}
                self.update_settings(run_id, lambda s: mark(s, finished_utc=recording.utc_now(), **result))
                print(f"Phone run {run_id[:8]} cassette {cassette['position']}: {result['status']}", flush=True)
        finally:
            with self.lock:
                self.analysing.discard(run_id)

    def enable_https(self, cert: Path, key: Path) -> None:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(cert), str(key))
        # The handshake runs later in each connection's own thread (PilotHandler.setup),
        # so one slow phone cannot block the others.
        self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)
        self.https = True

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (ssl.SSLError, ConnectionError, TimeoutError)):
            # Typical causes: a phone that does not trust the certificate yet, or a dropped Wi-Fi link.
            print(f"Connection from {client_address[0]} closed: {type(error).__name__}", flush=True)
            return
        super().handle_error(request, client_address)


class PilotHandler(BaseHTTPRequestHandler):
    server: PilotServer
    timeout = 300            # seconds a silent connection may stay open
    _cookie_to_set: str | None = None

    def setup(self):
        self.request.settimeout(self.timeout)
        if isinstance(self.request, ssl.SSLSocket):
            self.request.do_handshake()
        super().setup()

    def log_request(self, code="-", size="-"):
        # The phone asks for progress every second; do not fill the terminal with those lines.
        path = urlsplit(self.path).path
        if str(code) == "200" and (path.startswith(("/api/m/runs/", "/jobs/", "/static/")) or path == "/api/ping"):
            return
        super().log_request(code, size)

    def end_headers(self):
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self._cookie_to_set:
            self.send_header("Set-Cookie", self._cookie_to_set)
            self._cookie_to_set = None
        super().end_headers()

    # Access token (LAN mode)

    def authorized(self) -> bool:
        """In LAN mode every request must carry the token: in the URL (?t=), a header or a cookie."""
        expected = self.server.token
        if expected is None:
            return True
        from_url = parse_qs(urlsplit(self.path).query).get("t", [""])[0]
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        candidates = [from_url, self.headers.get(TOKEN_HEADER, ""),
                      cookie[TOKEN_COOKIE].value if TOKEN_COOKIE in cookie else ""]
        if not any(c and hmac.compare_digest(c.encode(), expected.encode()) for c in candidates):
            return False
        if from_url:
            # Remember the token so later requests from this browser do not need it in the URL.
            secure = "; Secure" if self.server.https else ""
            self._cookie_to_set = (f"{TOKEN_COOKIE}={expected}; Path=/; Max-Age=31536000; "
                                   f"HttpOnly; SameSite=Lax{secure}")
        return True

    def forbidden(self):
        path = urlsplit(self.path).path
        if self.command == "GET" and path in ("/", "/m"):
            self.send_bytes(b"<!doctype html><meta name=viewport content='width=device-width'>"
                            b"<title>KinetiFlow</title><p style='font:16px sans-serif;margin:24px'>"
                            b"Access link missing or out of date. Scan the QR code shown on the Mac again.</p>",
                            "text/html; charset=utf-8", status=403)
        else:
            self.json_response({"error": "Access token missing or wrong. Scan the QR code on the Mac again."}, 403)

    # Responses

    def send_bytes(self, payload: bytes, content_type: str, status=200, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def token_query(self) -> str:
        return f"?t={self.server.token}" if self.server.token else ""

    def phone_page(self):
        html = (STATIC / "mobile.html").read_text().replace("__TOKEN_QUERY__", self.token_query())
        self.send_bytes(html.encode(), "text/html; charset=utf-8")

    def manifest(self):
        # The token is part of every URL here because browsers fetch the manifest and icons
        # without cookies, and a home-screen app starts with its own empty cookie store.
        q = self.token_query()
        manifest = {"name": "KinetiFlow phone reader", "short_name": "KinetiFlow",
                    "start_url": "/m" + q, "scope": "/", "display": "standalone",
                    "orientation": "portrait", "background_color": "#ffffff", "theme_color": "#4e4e4e",
                    "icons": [{"src": f"/static/icon-{size}.png{q}", "sizes": f"{size}x{size}",
                               "type": "image/png"} for size in (192, 512)]}
        self.send_bytes(json.dumps(manifest).encode(), "application/manifest+json")

    def static_file(self, name: str):
        candidate = (STATIC / name).resolve()
        if candidate.parent != STATIC or candidate.suffix not in STATIC_TYPES or not candidate.is_file():
            self.json_response({"error": "Not found"}, 404)
            return
        self.send_bytes(candidate.read_bytes(), STATIC_TYPES[candidate.suffix])

    def ca_certificate(self):
        """Serve mkcert's public CA certificate (rootCA.pem) so a phone can install it. Never the key."""
        path = (self.server.lan_info or {}).get("ca_path")
        if not path:
            self.json_response({"error": "HTTPS is not set up, so there is no certificate to install."}, 404)
            return
        payload = Path(path).read_bytes()
        if b"PRIVATE KEY" in payload:
            self.json_response({"error": "Refusing to serve a file that contains a private key."}, 500)
            return
        self.send_bytes(payload, "application/x-x509-ca-cert",
                        headers={"Content-Disposition": 'attachment; filename="rootCA.pem"'})

    def json_response(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if not self.authorized():
            return self.forbidden()
        path = urlsplit(self.path).path
        if path == "/m":
            return self.phone_page()
        if path == "/api/ping":
            return self.json_response({"ok": True, "https": self.server.https, "lan": self.server.lan_info is not None,
                                       "certificate_available": bool((self.server.lan_info or {}).get("ca_path")),
                                       "upload_chunk_bytes": uploads.CHUNK_BYTES,
                                       "max_upload_bytes": self.server.max_upload_bytes})
        if path.startswith("/api/m/"):
            return self.phone_api_get(path.removeprefix("/api/m/"), parse_qs(urlsplit(self.path).query))
        if path == "/manifest.webmanifest":
            return self.manifest()
        if path.startswith("/static/"):
            return self.static_file(path.removeprefix("/static/"))
        if path == "/lan-info" and self.server.lan_info:
            info = {key: value for key, value in self.server.lan_info.items() if key != "ca_path"}
            return self.json_response({**info, "certificate_available": bool(self.server.lan_info.get("ca_path")),
                                       "network": lan.network_status(self.server.lan_info["address"])})
        if path == "/ca" and self.server.lan_info:
            return self.ca_certificate()
        if path == "/":
            payload = (Path(__file__).parent / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path.startswith("/jobs/"):
            with self.server.lock:
                job = dict(self.server.jobs.get(path.split("/")[-1], {}))
            self.json_response(job or {"error": "Unknown job"}, 200 if job else 404)
            return
        if path.startswith("/outputs/"):
            candidate = (self.server.output_root / unquote(path.removeprefix("/outputs/"))).resolve()
            if not candidate.is_relative_to(self.server.output_root) or not candidate.is_file():
                self.json_response({"error": "Output not found"}, 404)
                return
            payload = candidate.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(candidate.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Content-Disposition", f'attachment; filename="{candidate.name}"')
            self.end_headers()
            self.wfile.write(payload)
            return
        self.json_response({"error": "Not found"}, 404)

    def do_POST(self):
        if not self.authorized():
            return self.forbidden()
        try:
            path = urlsplit(self.path).path
            if path == "/upload":
                return self.upload()
            if path == "/analyze":
                return self.analyze()
            if path == "/api/m/upload":
                return self.phone_upload()
            if path == "/api/m/templates":
                return self.phone_save_template()
            if path == "/api/m/uploads":
                return self.chunked_begin()
            if re.fullmatch(r"/api/m/uploads/[0-9a-f]{32}/finish", path):
                return self.chunked_finish(path.split("/")[4])
            if path.startswith("/api/m/runs/") and path.endswith("/analyze"):
                return self.phone_analyze(path.removeprefix("/api/m/runs/").removesuffix("/analyze"))
            self.json_response({"error": "Not found"}, 404)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.json_response({"error": str(exc)}, 400)

    def do_PUT(self):
        """PUT /api/m/uploads/<id>/chunks/<n>: one chunk of a resumable upload."""
        if not self.authorized():
            return self.forbidden()
        match = re.fullmatch(r"/api/m/uploads/([0-9a-f]{32})/chunks/(\d+)", urlsplit(self.path).path)
        if not match:
            return self.json_response({"error": "Not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= uploads.CHUNK_BYTES:
                raise ValueError("Chunk missing or too large.")
            payload = self.rfile.read(length)
            if len(payload) != length:
                raise ValueError("The chunk did not arrive completely.")
            reply = self.server.chunked.put_chunk(match.group(1), int(match.group(2)), payload,
                                                  self.headers.get("X-Chunk-SHA256", ""))
            self.json_response({"received": len(reply["received"]), "n_chunks": reply["n_chunks"]})
        except (ValueError, OSError) as exc:
            self.json_response({"error": str(exc)}, 400)

    def chunked_begin(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 65536:
            raise ValueError("Upload details missing or too large.")
        info = json.loads(self.rfile.read(length))
        if info.get("method") not in RECORDING_METHODS:
            raise ValueError("Unknown recording method.")
        self.json_response(self.server.chunked.begin(info, self.server.max_upload_bytes))

    def chunked_finish(self, key: str):
        agent = self.headers.get("User-Agent", "")
        try:
            result = self.server.chunked.finish(key, lambda part, sha, meta: self.server.finish_chunked(part, sha, meta, agent))
        except uploads.MissingChunks as exc:
            return self.json_response({"error": str(exc), "missing": exc.missing}, 409)
        self.json_response(result)

    def upload(self):
        length = int(self.headers.get("Content-Length", "0"))
        suffix = Path(unquote(self.headers.get("X-Filename", "recording.mov"))).suffix.lower()
        if suffix not in {".mp4", ".mov", ".m4v", ".avi"}:
            raise ValueError("Choose an original MOV, MP4, M4V or AVI recording.")
        if not 0 < length <= self.server.max_upload_bytes:
            raise ValueError(f"Recording must contain data and be at most "
                             f"{self.server.max_upload_bytes / 1024**3:g} GiB.")
        upload_id = uuid.uuid4().hex
        target_dir = self.server.output_root / upload_id
        target_dir.mkdir()
        target = target_dir / ("original" + suffix)
        try:
            remaining = length
            with target.open("wb") as handle:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Upload ended before the recording was complete.")
                    handle.write(chunk)
                    remaining -= len(chunk)
            cap = cv2.VideoCapture(str(target))
            try:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError("Cannot decode this recording. Export H.264 using QuickTime and retry.")
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Cannot preview the first decoded frame.")
            with self.server.lock:
                self.server.uploads[upload_id] = target
            self.json_response({"upload_id": upload_id, "width": frame.shape[1], "height": frame.shape[0],
                                "duration_s": frames / fps if fps > 0 else None,
                                "preview": "data:image/jpeg;base64," + base64.b64encode(encoded).decode()})
        except Exception:
            target.unlink(missing_ok=True)
            raise

    # Phone app: native-camera upload (feature C)

    def phone_upload(self):
        """Save a video chosen or recorded on the phone as a new run, then prepare it in the background."""
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= self.server.max_upload_bytes:
            raise ValueError(f"The video must contain data and be at most {self.server.max_upload_bytes / 1024**3:g} GiB.")
        method = self.headers.get("X-Recording-Method", "")
        if method not in RECORDING_METHODS:
            raise ValueError("Unknown recording method.")
        name = unquote(self.headers.get("X-Filename", ""))[:200]
        run_id = uuid.uuid4().hex
        folder = self.server.output_root / run_id
        saved = recording.save_original(self.rfile.read, length, folder, Path(name).suffix.lower())
        self.server.new_phone_run(folder, saved, method, name, self.headers.get("User-Agent", ""),
                                  {"method": "single request"})
        self.json_response({"run_id": run_id, "bytes": saved["bytes"], "sha256": saved["sha256"]})

    def phone_api_get(self, path: str, query: dict):
        """GET routes of the phone app below /api/m/."""
        one = lambda name, default=None: query.get(name, [default])[0]
        try:
            parts = path.split("/")
            if path == "runs":
                return self.json_response({"runs": self.server_runs_list()})
            if path == "profile":
                return self.json_response(self.server.profile)
            if path == "saved":
                return self.json_response({"analyses": self.server.saved_analyses()})
            if parts[0] == "runs" and len(parts) == 2:
                return self.phone_run_status(parts[1])
            if parts[0] == "runs" and len(parts) == 4 and parts[2] == "result":
                return self.phone_result(parts[1], parts[3])
            if parts[0] == "runs" and len(parts) == 5 and parts[2] == "auto":
                import auto_detect
                path = auto_detect.picture_path(self.server.run_folder(parts[1]), parts[3], parts[4])
                return self.send_bytes(path.read_bytes(), "image/jpeg")
            if parts[0] == "runs" and len(parts) == 3 and parts[2] == "frame":
                return self.phone_frame(parts[1], one("t"), one("w"), one("crop"), one("q"), one("job"))
            if path == "templates":
                width, height = int(one("width", "0")), int(one("height", "0"))
                if width <= 0 or height <= 0:
                    raise ValueError("Give the frame width and height.")
                return self.json_response({"templates": regions.templates_for_frame(self.server.state_dir, width, height)})
        except ValueError as exc:
            return self.json_response({"error": str(exc)}, 400)
        self.json_response({"error": "Not found"}, 404)

    # Phone app: regions (feature D)

    def phone_frame(self, run_id, t, max_width, crop, quality, job=None):
        """One video frame as JPEG. Header X-Frame-Time gives its time in the video (seconds).

        With `job`, the frame comes from the video that saved analysis read (for Replay).
        """
        if job:
            source = self.server.job_video(self.server.saved_job(run_id, job))
            if source is None:
                raise ValueError("The video of this analysis is no longer on the Mac.")
        else:
            source, _ = self.server.analysis_source(run_id)
        frame, time_s = regions.frame_at(source, None if t in (None, "") else float(t))
        crop_rect = [float(v) for v in crop.split(",")] if crop else None
        if crop_rect is not None and len(crop_rect) != 4:
            raise ValueError("crop needs x,y,width,height.")
        payload = regions.jpeg(frame, max_width=int(max_width) if max_width else None, crop=crop_rect,
                               quality=min(95, max(40, int(quality or 85))))
        self.send_bytes(payload, "image/jpeg", headers={
            "X-Frame-Time": f"{time_s:.6f}", "X-Frame-Size": f"{frame.shape[1]}x{frame.shape[0]}",
            "Access-Control-Expose-Headers": "X-Frame-Time, X-Frame-Size"})

    def phone_save_template(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 65536:
            raise ValueError("Template data missing or too large.")
        body = json.loads(self.rfile.read(length))
        template = regions.save_template(self.server.state_dir, device=body.get("device"), stand=body.get("stand"),
                                         width=int(body["width"]), height=int(body["height"]),
                                         cassettes=body.get("cassettes"))
        self.json_response(template)

    def phone_run_status(self, run_id: str):
        try:
            folder = self.server.run_folder(run_id)
        except ValueError as exc:
            return self.json_response({"error": str(exc)}, 404)
        settings = recording.read_settings(folder)
        if settings["preparation"].get("status") == "preparing":
            self.server.start_preparation(run_id)     # resumes if the server was restarted meanwhile
        elif settings["preparation"].get("status") == "ready" and run_id not in self.server.detecting and \
                (settings.get("auto_regions") or {}).get("status", "detecting") == "detecting":
            # never started, or cut off by a server restart: (re)start it
            self.server.start_detection(run_id)
            settings = recording.read_settings(folder)
        if run_id not in self.server.analysing:
            # An analysis that was running when the server stopped will not finish: say so.
            for entry in settings.get("analyses", []):
                for cassette in entry["cassettes"]:
                    if cassette.get("status") in ("queued", "running"):
                        cassette.update(status="interrupted", error="The Mac's server stopped during the analysis. Start it again.")
        self.json_response(settings)

    def server_runs_list(self) -> list[dict]:
        """Phone runs on this Mac, newest first (folders with recording_settings.json)."""
        runs = []
        for folder in self.server.output_root.iterdir():
            settings = recording.read_settings(folder) if RUN_ID.fullmatch(folder.name) else None
            if not settings:
                continue
            latest = (settings.get("analyses") or [None])[-1]
            runs.append({"run_id": folder.name, "uploaded_utc": settings.get("uploaded_utc"),
                         "file": settings.get("uploaded_file_name"), "method": settings.get("recording_method"),
                         "duration_s": settings.get("original", {}).get("duration_s"),
                         "preparation": settings.get("preparation", {}).get("status"),
                         "codes": [c["metadata"].get("run_id") for c in latest["cassettes"]] if latest else [],
                         "analysis": ([c.get("status") for c in latest["cassettes"]] if latest else [])})
        return sorted(runs, key=lambda r: r["uploaded_utc"] or "", reverse=True)

    def phone_analyze(self, run_id: str):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 65536:
            raise ValueError("Analysis request missing or too large.")
        entry = self.server.start_phone_analysis(run_id, json.loads(self.rfile.read(length)))
        self.json_response(entry, 202)

    def phone_result(self, run_id: str, job_id: str):
        """The saved outputs of one finished analysis: summary.json and trace.csv as JSON columns.

        Works for phone runs and desktop-page runs alike, and only reads saved files (used by the
        result screen and by Replay; nothing is analysed again).
        """
        try:
            job_dir = self.server.saved_job(run_id, job_id)
        except ValueError as exc:
            return self.json_response({"error": str(exc)}, 404)
        summary = json.loads((job_dir / "summary.json").read_text())
        numeric = ("t_seconds", "video_time_s", "test_contrast_dn", "control_contrast_dn")
        columns = {name: [] for name in numeric + ("frame_accepted",)}
        with (job_dir / "trace.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                for name in numeric:
                    value = row.get(name, "").strip()
                    number = float(value) if value else None
                    columns[name].append(number if number is None or math.isfinite(number) else None)
                columns["frame_accepted"].append(row.get("frame_accepted", "").strip().lower() in ("true", "1"))
        zip_file = next(job_dir.glob("*.zip"), None)
        video = self.server.job_video(job_dir)
        frame_size = None
        if video is not None:
            try:
                first, _ = regions.frame_at(video, None)
                frame_size = [first.shape[1], first.shape[0]]
            except ValueError:
                video = None
        self.json_response({"summary": summary, "trace": columns, "video_available": video is not None,
                            "frame_size": frame_size,
                            "zip": ("/outputs/" + zip_file.relative_to(self.server.output_root).as_posix()
                                    if zip_file else None)})

    def analyze(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 65536:
            raise ValueError("Analysis settings are missing or too large.")
        request = json.loads(self.rfile.read(length))
        with self.server.lock:
            source = self.server.uploads.get(request["upload_id"])
        if source is None:
            raise ValueError("Upload a recording before starting analysis.")
        rois = {}
        for name in ("test", "control", "background", "grey"):
            values = request["rois"][name]
            if len(values) != 4 or any(not isinstance(v, int) or isinstance(v, bool) for v in values):
                raise ValueError(f"Draw a valid {name} rectangle.")
            rois[name + "_roi"] = tuple(values)
        settings = analysis_settings(request)
        metadata = request.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Metadata must be an object.")
        job_id = uuid.uuid4().hex
        with self.server.lock:
            self.server.jobs[job_id] = {"status": "running"}

        def work():
            try:
                job = run_analysis(source, self.server.output_root, job_id, rois, settings, metadata)
            except Exception as exc:
                job = {"status": "failed", "error": str(exc)}
            with self.server.lock:
                self.server.jobs[job_id] = job

        threading.Thread(target=work, daemon=True).start()
        self.json_response({"job_id": job_id}, 202)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None,
                        help="Default 127.0.0.1. Use 0.0.0.0 only on your trusted local Wi-Fi for iPhone access "
                             "(prefer --lan, which also requires the access token).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "pilot_recordings")
    parser.add_argument("--open", action="store_true", help="Open the local Mac interface after the server starts")
    parser.add_argument("--lan", action="store_true",
                        help="Serve the phone app on this Wi-Fi: all addresses, access token required, HTTPS if set up")
    parser.add_argument("--http", action="store_true",
                        help="With --lan: plain HTTP (phone camera app only; in-app recording needs HTTPS)")
    parser.add_argument("--lan-ip", help="With --lan: use this address instead of detecting it")
    parser.add_argument("--new-token", action="store_true",
                        help="Replace the access token; old links and home-screen icons stop working")
    parser.add_argument("--demo", type=Path, metavar="RUN_FOLDER",
                        help="Open the Replay of a saved run (its newest analysis, or give .../analysis/<job>) "
                             "in the Mac's browser. Uses saved outputs only.")
    parser.add_argument("--max-upload-gb", type=float, default=MAX_UPLOAD_BYTES / 1024**3,
                        help="Largest recording accepted, in GiB (default 4)")
    args = parser.parse_args(argv)
    if args.lan and args.host is not None:
        parser.error("--lan chooses the address itself; do not combine it with --host")
    if (args.http or args.lan_ip) and not args.lan:
        parser.error("--http and --lan-ip only apply together with --lan")
    if not args.max_upload_gb > 0:
        parser.error("--max-upload-gb must be positive")
    return args


def make_server(args, lan_dir: Path = lan.LAN_DIR):
    """Build the server from the command-line options. Returns (server, phone_url, mac_url).

    Without --lan nothing changes from the original tool: 127.0.0.1, plain HTTP, no token.
    """
    max_bytes = int(args.max_upload_gb * 1024**3)
    if not args.lan:
        server = PilotServer((args.host or "127.0.0.1", args.port), args.output, max_upload_bytes=max_bytes)
        return server, None, f"http://127.0.0.1:{server.server_port}"
    ip = args.lan_ip or lan.detect_lan_ip()
    if not ip or not lan.is_lan_address(ip):
        raise SystemExit("No Wi-Fi address found. Join the phone's hotspot (or the shared Wi-Fi) on this Mac "
                         "and try again, or give the address with --lan-ip.")
    token = lan.load_or_create_token(lan_dir, rotate=args.new_token)
    cert = key = ca = None
    if not args.http:
        try:
            cert, key, ca = lan.ensure_certificate(ip, lan_dir)
        except lan.HttpsNotReady as exc:
            raise SystemExit(f"HTTPS is not ready: {exc}\nEither finish the one-time setup in "
                             "phone_capture/PHONE_APP.md, or run with --lan --http (phone camera app only).")
    scheme = "http" if args.http else "https"
    phone_url = f"{scheme}://{ip}:{args.port}/m?t={token}"
    lan_info = {"phone_url": phone_url, "https": not args.http, "address": ip,
                "max_upload_gb": args.max_upload_gb, "qr_svg": lan.qr_svg(phone_url),
                "ca_path": str(ca) if ca else None}
    server = PilotServer((LAN_BIND, args.port), args.output, token=token,
                         max_upload_bytes=max_bytes, lan_info=lan_info)
    if cert:
        server.enable_https(cert, key)
    return server, phone_url, f"{scheme}://127.0.0.1:{server.server_port}/?t={token}"


def demo_target(path: Path, output_root: Path) -> tuple[str, str]:
    """(run id, job id) for --demo: a run folder (its newest finished analysis) or an analysis folder."""
    path = Path(path).expanduser().resolve()
    if path.parent.name == "analysis":
        run_folder, jobs = path.parent.parent, [path]
    else:
        run_folder = path
        jobs = sorted((p.parent for p in path.glob("analysis/*/summary.json")), key=lambda p: p.stat().st_mtime)
    if run_folder.parent != output_root or not RUN_ID.fullmatch(run_folder.name):
        raise SystemExit(f"--demo needs a run folder inside {output_root}.")
    jobs = [j for j in jobs if (j / "summary.json").is_file() and (j / "trace.csv").is_file()]
    if not jobs:
        raise SystemExit(f"No finished analysis (summary.json + trace.csv) in {path}.")
    return run_folder.name, jobs[-1].name


def watch_network(address: str, every_s: float = 15.0) -> None:
    """LAN mode: say in the terminal when the Mac leaves the network or its address changes."""
    last = "ok"
    while True:
        time.sleep(every_s)
        state = lan.network_status(address)
        if state["status"] != last:
            print(("Network OK again: phones can reach " + address) if state["status"] == "ok"
                  else "WARNING: " + state["message"], flush=True)
            last = state["status"]


def main():
    args = parse_args()
    if args.new_token and not args.lan:
        lan.load_or_create_token(rotate=True)
        print("Access token replaced. Old phone links and home-screen icons no longer work.", flush=True)
    try:
        server, phone_url, mac_url = make_server(args)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(f"Port {args.port} is already in use. Is KinetiFlow already running in another "
                             "Terminal window? Close that one first, or use --port with another number.")
        raise
    if phone_url is None:
        print(f"KinetiFlow analytical pilot: http://{server.server_address[0]}:{server.server_port}", flush=True)
        print("Record in the iPhone Camera app; analysis runs on this Mac. Press Control-C to stop.", flush=True)
    else:
        print("KinetiFlow phone app (LAN mode). Phone and Mac must be on the same Wi-Fi.", flush=True)
        print(f"Phone: scan this QR code, or open {phone_url}", flush=True)
        print(lan.qr_text(phone_url) or "(Install the qrcode package to show a QR code here.)", flush=True)
        if not server.https:
            print("Plain HTTP: use the phone's own camera app. In-app recording needs HTTPS.", flush=True)
        print(f"Mac page: {mac_url}", flush=True)
        print("If the Mac's address changes (another network), restart this and scan the new QR code. "
              "Press Control-C to stop.", flush=True)
    if phone_url is not None:
        threading.Thread(target=watch_network, args=(server.lan_info["address"],), daemon=True).start()
    if args.demo is not None:
        run_id, job_id = demo_target(args.demo, server.output_root)
        base = mac_url.split("?")[0].rstrip("/")
        replay_url = f"{base}/m{'?t=' + server.token if server.token else ''}#replay={run_id}/{job_id}"
        print(f"Replay of {run_id[:8]}/{job_id[:8]}: {replay_url}", flush=True)
        threading.Timer(0.5, lambda: webbrowser.open(replay_url)).start()
    elif args.open:
        threading.Timer(0.5, lambda: webbrowser.open(mac_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
