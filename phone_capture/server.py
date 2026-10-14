"""Local, offline browser interface for analytical pilot recordings.

The phone records with Apple's Camera app. Python and image analysis run on the
Mac; this server does not make a disease call or invoke an hCG checkpoint.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import sys
import threading
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MAX_UPLOAD_BYTES = 4 * 1024**3


class PilotServer(ThreadingHTTPServer):
    def __init__(self, address, output_root: Path):
        super().__init__(address, PilotHandler)
        self.output_root = output_root.resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.uploads: dict[str, Path] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()


class PilotHandler(BaseHTTPRequestHandler):
    server: PilotServer

    def json_response(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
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
        try:
            path = urlsplit(self.path).path
            if path == "/upload":
                return self.upload()
            if path == "/analyze":
                return self.analyze()
            self.json_response({"error": "Not found"}, 404)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.json_response({"error": str(exc)}, 400)

    def upload(self):
        length = int(self.headers.get("Content-Length", "0"))
        suffix = Path(unquote(self.headers.get("X-Filename", "recording.mov"))).suffix.lower()
        if suffix not in {".mp4", ".mov", ".m4v", ".avi"}:
            raise ValueError("Choose an original MOV, MP4, M4V or AVI recording.")
        if not 0 < length <= MAX_UPLOAD_BYTES:
            raise ValueError("Recording must contain data and be at most 4 GiB.")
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
        settings = {name: float(request[name]) for name in
                    ("endpoint_s", "early_window_s", "reaction_start_s", "sample_hz", "max_grey_drift_dn")}
        control_min = request.get("control_min_contrast_dn")
        settings["control_min_contrast_dn"] = None if control_min in (None, "") else float(control_min)
        metadata = request.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Metadata must be an object.")
        job_id = uuid.uuid4().hex
        with self.server.lock:
            self.server.jobs[job_id] = {"status": "running"}

        def work():
            try:
                from pilot_analysis import analyze_recording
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
                result["outputs"]["run_bundle_zip"] = str(bundle_path)
                outputs = {name: "/outputs/" + Path(filename).relative_to(self.server.output_root).as_posix()
                           for name, filename in result["outputs"].items()}
                job = {"status": "complete", "summary": result["summary"], "outputs": outputs}
                json.dumps(job, allow_nan=False)
            except Exception as exc:
                job = {"status": "failed", "error": str(exc)}
            with self.server.lock:
                self.server.jobs[job_id] = job

        threading.Thread(target=work, daemon=True).start()
        self.json_response({"job_id": job_id}, 202)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on your trusted local Wi-Fi for iPhone access.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "pilot_recordings")
    parser.add_argument("--open", action="store_true", help="Open the local Mac interface after the server starts")
    args = parser.parse_args()
    server = PilotServer((args.host, args.port), args.output)
    print(f"KinetiFlow analytical pilot: http://{args.host}:{args.port}", flush=True)
    print("Record in the iPhone Camera app; analysis runs on this Mac. Press Control-C to stop.", flush=True)
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{server.server_port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
