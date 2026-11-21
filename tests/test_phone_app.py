"""Tests for the phone app (phone_capture/server.py LAN mode, lan.py and later phone features).

These never bind to a real network address: LAN behaviour is tested on 127.0.0.1 with a token,
which is exactly what the server does on 0.0.0.0.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("phone_app_server_test", ROOT / "phone_capture" / "server.py")
server_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_module)
lan = server_module.lan

TOKEN = "test-token-0123456789abcdefghij"


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def lan_server(token=TOKEN, **kwargs):
    with tempfile.TemporaryDirectory() as temp:
        info = {"phone_url": f"http://127.0.0.1/m?t={token}", "https": False, "address": "127.0.0.1",
                "max_upload_gb": 4, "qr_svg": "<svg></svg>", "ca_path": None}
        server = server_module.PilotServer(("127.0.0.1", 0), Path(temp) / "runs", token=token,
                                           lan_info=info, **kwargs)
        with running(server):
            yield f"http://127.0.0.1:{server.server_port}", Path(temp)


def status(url, headers=None, data=None, method=None):
    try:
        with urlopen(Request(url, data=data, headers=headers or {}, method=method)) as response:
            return response.status, response.headers, response.read()
    except HTTPError as error:
        return error.code, error.headers, error.read()


# ------------------------------------------------------------------ A: LAN mode and token

def test_lan_mode_rejects_missing_or_wrong_token():
    with lan_server() as (url, _):
        for path in ("/", "/m", "/api/ping", "/lan-info", "/ca", "/manifest.webmanifest",
                     "/static/mobile.js", "/jobs/x", "/outputs/x"):
            assert status(url + path)[0] == 403, path
            assert status(url + path + "?t=wrong-token")[0] == 403, path
            assert status(url + path, headers={"X-KinetiFlow-Token": "wrong"})[0] == 403, path
            assert status(url + path, headers={"Cookie": "kf_token=wrong"})[0] == 403, path
        assert status(url + "/upload", data=b"x", method="POST", headers={"X-Filename": "a.mov"})[0] == 403
        assert status(url + "/analyze", data=b"{}", method="POST")[0] == 403


def test_lan_mode_accepts_token_from_url_header_or_cookie():
    with lan_server() as (url, _):
        code, headers, body = status(url + "/m?t=" + TOKEN)
        assert code == 200 and b"KinetiFlow" in body
        cookie = headers["Set-Cookie"]
        assert cookie.startswith("kf_token=" + TOKEN) and "HttpOnly" in cookie
        # The page links its manifest, icon, style and script with the token.
        assert f"/manifest.webmanifest?t={TOKEN}".encode() in body
        assert b"__TOKEN_QUERY__" not in body
        assert status(url + "/api/ping", headers={"X-KinetiFlow-Token": TOKEN})[0] == 200
        assert status(url + "/api/ping", headers={"Cookie": "kf_token=" + TOKEN})[0] == 200
        code, _, body = status(url + "/lan-info?t=" + TOKEN)
        assert code == 200 and "ca_path" not in json.loads(body)


def test_manifest_starts_with_token_and_is_installable():
    with lan_server() as (url, _):
        code, headers, body = status(url + "/manifest.webmanifest?t=" + TOKEN)
        manifest = json.loads(body)
        assert code == 200 and headers["Content-Type"].startswith("application/manifest+json")
        assert manifest["start_url"] == "/m?t=" + TOKEN and manifest["display"] == "standalone"
        for icon in manifest["icons"]:
            assert status(url + icon["src"])[0] == 200


def test_ca_route_serves_public_certificate_only():
    with tempfile.TemporaryDirectory() as temp:
        pem = Path(temp) / "rootCA.pem"
        pem.write_text("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n")
        info = {"phone_url": "x", "https": True, "ca_path": str(pem), "qr_svg": None}
        server = server_module.PilotServer(("127.0.0.1", 0), Path(temp) / "runs", token=TOKEN, lan_info=info)
        with running(server):
            url = f"http://127.0.0.1:{server.server_port}"
            code, headers, body = status(url + "/ca?t=" + TOKEN)
            assert code == 200 and body == pem.read_bytes()
            assert headers["Content-Type"] == "application/x-x509-ca-cert"
            pem.write_text(pem.read_text() + "-----BEGIN PRIVATE KEY-----\nBBBB\n")
            assert status(url + "/ca?t=" + TOKEN)[0] == 500


def test_default_mode_unchanged_localhost_http_without_token():
    args = server_module.parse_args(["--port", "0"])
    with tempfile.TemporaryDirectory() as temp:
        args.output = Path(temp) / "runs"
        server, phone_url, mac_url = server_module.make_server(args, lan_dir=Path(temp) / "lan")
        with running(server):
            assert server.server_address[0] == "127.0.0.1"
            assert server.token is None and server.https is False and phone_url is None
            url = f"http://127.0.0.1:{server.server_port}"
            assert mac_url == url
            code, headers, body = status(url + "/")
            assert code == 200 and b"KinetiFlow" in body and "Set-Cookie" not in headers
            assert status(url + "/lan-info")[0] == 404          # no QR code outside LAN mode
            assert status(url + "/ca")[0] == 404
        assert not (Path(temp) / "lan").exists()               # no token created


def test_option_combinations():
    assert server_module.parse_args([]).host is None
    assert server_module.parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0"   # existing option kept
    for bad in (["--lan", "--host", "0.0.0.0"], ["--http"], ["--lan-ip", "10.0.0.2"], ["--max-upload-gb", "0"]):
        with pytest.raises(SystemExit):
            server_module.parse_args(bad)


def test_upload_cap_is_configurable():
    with lan_server(max_upload_bytes=1000) as (url, _):
        code, _, body = status(url + "/upload", data=b"x" * 2000, method="POST",
                               headers={"X-Filename": "a.mov", "X-KinetiFlow-Token": TOKEN})
        assert code == 400 and b"at most" in body


def test_token_is_created_once_and_rotated_on_request():
    with tempfile.TemporaryDirectory() as temp:
        first = lan.load_or_create_token(Path(temp))
        assert len(first) >= 32
        assert lan.load_or_create_token(Path(temp)) == first
        assert (Path(temp) / "token").stat().st_mode & 0o077 == 0
        rotated = lan.load_or_create_token(Path(temp), rotate=True)
        assert rotated != first and lan.load_or_create_token(Path(temp)) == rotated


def test_lan_address_filter():
    for good in ("172.20.10.2", "192.168.1.20", "10.0.0.5"):
        assert lan.is_lan_address(good)
    for bad in ("127.0.0.1", "169.254.3.4", "8.8.8.8", "::1", "not-an-ip", "fe80::1"):
        assert not lan.is_lan_address(bad)
    detected = lan.detect_lan_ip()
    assert detected is None or lan.is_lan_address(detected)


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl to make a test certificate")
def test_https_serving_with_a_certificate():
    with tempfile.TemporaryDirectory() as temp:
        cert, key = Path(temp) / "cert.pem", Path(temp) / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
        server = server_module.PilotServer(("127.0.0.1", 0), Path(temp) / "runs", token=TOKEN)
        server.enable_https(cert, key)
        with running(server):
            context = ssl.create_default_context(cafile=str(cert))
            context.check_hostname = False
            url = f"https://127.0.0.1:{server.server_port}"
            with urlopen(url + "/api/ping?t=" + TOKEN, context=context) as response:
                assert json.load(response)["https"] is True
                assert "Secure" in response.headers["Set-Cookie"]
            with pytest.raises((URLError, ConnectionError, OSError)):
                urlopen(f"http://127.0.0.1:{server.server_port}/api/ping?t={TOKEN}", timeout=5).read()
            # The server keeps working after a failed plain-HTTP attempt.
            with urlopen(url + "/api/ping?t=" + TOKEN, context=context) as response:
                assert response.status == 200


# ------------------------------------------------------------------ C: native-camera upload and preparation

recording = server_module.recording


def make_video(path: Path, frames: int = 40, fps: int = 10, size=(160, 120), fourcc="avc1") -> Path:
    import cv2
    import numpy as np
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 200, dtype=np.uint8)
        frame[20:30, 20:60] = max(60, 200 - 3 * i)      # a test line that darkens
        frame[50:60, 20:60] = 90                          # a control line
        frame[80:110, 100:150] = 128                      # a grey patch
        writer.write(frame)
    writer.release()
    return path


def wait_for_preparation(url, run_id, token=TOKEN, timeout=30):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code, _, body = status(f"{url}/api/m/runs/{run_id}", headers={"X-KinetiFlow-Token": token})
        settings = json.loads(body)
        assert code == 200, settings
        if settings["preparation"]["status"] != "preparing":
            return settings
        time.sleep(0.1)
    raise AssertionError("preparation did not finish")


def phone_upload(url, data: bytes, name="IMG_0001.MOV", method="phone_camera_app", token=TOKEN, ua=None):
    headers = {"X-Filename": name, "X-Recording-Method": method, "X-KinetiFlow-Token": token}
    if ua:
        headers["User-Agent"] = ua
    return status(url + "/api/m/upload", data=data, method="POST", headers=headers)


IPHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 "
             "(KHTML, like Gecko) Version/26.1 Mobile/15E148 Safari/604.1")


def test_phone_upload_keeps_original_read_only_with_fingerprint():
    import hashlib
    import os
    with lan_server() as (url, temp):
        video = make_video(temp / "clip.mp4").read_bytes()
        code, _, body = phone_upload(url, video, name="clip.mp4", ua=IPHONE_UA)
        assert code == 200, body
        run_id = json.loads(body)["run_id"]
        settings = wait_for_preparation(url, run_id)
        folder = temp / "runs" / run_id
        original = folder / settings["original"]["file"]
        assert settings["preparation"]["status"] == "ready"
        assert settings["preparation"]["analysis_file"] == "original.mp4"      # no remux needed
        assert settings["preparation"]["remuxed"] is False
        assert settings["original"]["sha256"] == hashlib.sha256(video).hexdigest()
        assert settings["original"]["bytes"] == len(video) == original.stat().st_size
        assert settings["original"]["duration_s"] == pytest.approx(4.0, abs=0.2)
        assert os.stat(original).st_mode & 0o222 == 0                          # read-only
        assert settings["recording_method"] == "phone_camera_app"
        assert settings["device"]["platform"] == "iPhone"
        assert settings["device"]["safari_version"] == "26.1"
        assert settings["original_video"]["width"] == 160


def test_phone_upload_rejects_non_video_and_leaves_nothing_behind():
    with lan_server() as (url, temp):
        code, _, body = phone_upload(url, b"hello, not a video at all", name="notes.txt")
        assert code == 400 and b"does not look like a video" in body
        assert list((temp / "runs").iterdir()) == []
        assert phone_upload(url, b"x" * 100, method="something-else")[0] == 400


def test_interrupted_upload_removes_the_partial_file():
    import socket
    import time
    with lan_server() as (url, temp):
        port = int(url.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port)) as raw:
            raw.sendall((f"POST /api/m/upload HTTP/1.1\r\nHost: x\r\nContent-Length: 5000000\r\n"
                         f"X-Filename: a.mp4\r\nX-Recording-Method: phone_camera_app\r\n"
                         f"X-KinetiFlow-Token: {TOKEN}\r\n\r\n").encode() + b"\x00\x00\x00\x18ftypmp42" + b"0" * 2000)
            raw.shutdown(socket.SHUT_WR)          # the phone lost Wi-Fi mid-upload
            raw.recv(4096)
        time.sleep(0.2)
        assert list((temp / "runs").iterdir()) == []


def test_suffix_is_sniffed_when_the_name_has_none():
    assert recording.sniff_suffix(b"\x00\x00\x00\x18ftypmp42abcd") == ".mp4"
    assert recording.sniff_suffix(b"\x00\x00\x00\x14ftypqt  abcd") == ".mov"
    assert recording.sniff_suffix(b"\x1a\x45\xdf\xa3abcdefgh") == ".webm"
    assert recording.sniff_suffix(b"plain text file") is None


def test_preparation_plan_prefers_remux_and_only_then_transcodes():
    names = lambda plan: [step[0].split(" (")[0] for step in plan]
    assert names(recording.preparation_plan(".mov", "ffmpeg", "avconvert")) == [
        "remux with ffmpeg", "remux with avconvert", "transcode with ffmpeg to H.264", "transcode with avconvert to H.264"]
    assert names(recording.preparation_plan(".mp4", None, "avconvert")) == [
        "remux with avconvert", "transcode with avconvert to H.264"]
    assert recording.preparation_plan(".webm", None, "avconvert") == []          # avconvert cannot read WebM
    assert recording.preparation_plan(".webm", "ffmpeg", None)[0][2] == ".mkv"


def test_prepare_remuxes_a_copy_and_never_touches_the_original():
    import hashlib
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        good = make_video(folder / "good.mp4")
        (folder / "original.mov").write_bytes(b"\x00\x00\x00\x14ftypqt  " + b"broken" * 100)
        before = hashlib.sha256((folder / "original.mov").read_bytes()).hexdigest()
        calls = []

        def fake_runner(command, **kwargs):          # stands in for ffmpeg/avconvert
            calls.append(command[0])
            if command[0] == "avconvert" and "PresetPassthrough" in command:
                shutil.copyfile(good, command[command.index("--output") + 1])
                return subprocess.CompletedProcess(command, 0, "", "")
            return subprocess.CompletedProcess(command, 1, "", "simulated failure")

        prep = recording.prepare(folder, "original.mov", ffmpeg="ffmpeg", avconvert="avconvert", runner=fake_runner)
        assert prep["status"] == "ready" and prep["remuxed"] and not prep["transcoded"]
        assert prep["analysis_file"].startswith("prepared-") and calls == ["ffmpeg", "avconvert"]
        assert hashlib.sha256((folder / "original.mov").read_bytes()).hexdigest() == before
        assert any("failed" in step for step in prep["steps"])                  # the ffmpeg attempt is logged

        nothing_works = recording.prepare(folder, "original.mov", ffmpeg=None, avconvert=None, runner=fake_runner)
        assert nothing_works["status"] == "failed" and nothing_works["message"]


@pytest.mark.skipif(shutil.which("avconvert") is None, reason="macOS avconvert not available")
def test_avconvert_passthrough_copy_is_readable():
    with tempfile.TemporaryDirectory() as temp:
        source = make_video(Path(temp) / "clip.mp4")
        name, template, suffix = recording.preparation_plan(".mp4", None, shutil.which("avconvert"))[0]
        out = Path(temp) / ("copy" + suffix)
        command = [str(source) if p == "{src}" else str(out) if p == "{dst}" else p for p in template]
        subprocess.run(command, check=True, capture_output=True, timeout=120)
        check = recording.check_video(out)
        assert check["decodable"] and check["timestamps_ok"]


def test_user_agent_parsing():
    iphone = recording.device_from_user_agent(IPHONE_UA)
    assert iphone["ios_version_in_user_agent"] == "18.6" and iphone["safari_version"] == "26.1"
    android = recording.device_from_user_agent(
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Mobile Safari/537.36")
    assert android["platform"] == "Android" and android["android_version"] == "14"


# ------------------------------------------------------------------ IRIS step 1: --lan --http supports the camera-app path

def test_lan_http_mode_serves_the_camera_app_path_with_token(monkeypatch):
    monkeypatch.setattr(server_module, "LAN_BIND", "127.0.0.1")       # never bind a real network address in tests
    with tempfile.TemporaryDirectory() as temp:
        args = server_module.parse_args(["--lan", "--http", "--lan-ip", "192.168.1.50", "--port", "0",
                                         "--output", str(Path(temp) / "runs")])
        server, phone_url, mac_url = server_module.make_server(args, lan_dir=Path(temp) / "lan")
        assert phone_url.startswith("http://192.168.1.50:") and "/m?t=" in phone_url
        token = phone_url.split("?t=")[1]
        assert not server.https and server.token == token
        with running(server):
            url = f"http://127.0.0.1:{server.server_port}"
            assert status(url + "/m")[0] == 403                                   # token still required
            assert status(url + "/api/m/upload", data=b"x", method="POST")[0] == 403
            code, headers, body = status(url + "/m?t=" + token)
            assert code == 200 and b"Use phone camera app" in body
            assert "Secure" not in headers["Set-Cookie"]                           # plain HTTP: no Secure flag
            ping = json.loads(status(url + "/api/ping", headers={"X-KinetiFlow-Token": token})[2])
            assert ping == {**ping, "https": False, "lan": True, "certificate_available": False}
            assert status(url + "/ca?t=" + token)[0] == 404                       # nothing to install
            video = make_video(Path(temp) / "clip.mp4").read_bytes()
            code, _, body = phone_upload(url, video, name="VID_20261119.mp4", token=token,
                                         ua="Mozilla/5.0 (Linux; Android 14; Pixel 8) Chrome/130.0 Mobile Safari/537.36")
            assert code == 200, body
            settings = wait_for_preparation(url, json.loads(body)["run_id"], token=token)
            assert settings["preparation"]["status"] == "ready"
            assert settings["device"]["platform"] == "Android"


# ------------------------------------------------------------------ D: regions on the phone

regions = server_module.regions
ROIS_A = {"test": [20, 20, 40, 10], "control": [20, 50, 40, 10], "background": [70, 20, 30, 20], "grey": [100, 80, 50, 30]}


def upload_ready_run(url, temp, token=TOKEN, **video):
    data = make_video(temp / "clip.mp4", **video).read_bytes()
    code, _, body = phone_upload(url, data, name="clip.mp4", token=token)
    assert code == 200, body
    run_id = json.loads(body)["run_id"]
    return run_id, wait_for_preparation(url, run_id, token=token)


def test_frame_route_gives_jpeg_with_the_analysis_timestamp():
    import cv2
    import numpy as np
    with lan_server() as (url, temp):
        run_id, _ = upload_ready_run(url, temp)
        headers = {"X-KinetiFlow-Token": TOKEN}
        code, h, body = status(f"{url}/api/m/runs/{run_id}/frame", headers=headers)
        assert code == 200 and h["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
        assert h["X-Frame-Size"] == "160x120" and float(h["X-Frame-Time"]) == 0.0
        code, h, body = status(f"{url}/api/m/runs/{run_id}/frame?t=1.25&w=80&crop=10,10,100,60", headers=headers)
        assert code == 200 and float(h["X-Frame-Time"]) == pytest.approx(1.3)   # first frame at or after 1.25 s (10 fps)
        image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[:2] == (48, 80)                                        # 100 x 60 crop scaled to 80 wide
        assert status(f"{url}/api/m/runs/{'0' * 32}/frame", headers=headers)[0] == 400
        assert status(f"{url}/api/m/runs/{run_id}/frame")[0] == 403                # token required


def test_frame_at_matches_sequential_reading():
    import cv2
    import numpy as np
    with tempfile.TemporaryDirectory() as temp:
        path = make_video(Path(temp) / "clip.mp4", frames=60)
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame))
        cap.release()
        for wanted in (0.0, 0.05, 2.0, 3.33, 5.9, 99.0):
            frame, t = regions.frame_at(path, wanted)
            index = min(range(len(frames)), key=lambda i: abs(frames[i][0] - t))
            assert frames[index][0] == pytest.approx(t)
            assert np.array_equal(frames[index][1], frame)
            assert t >= min(wanted, frames[-1][0]) - 1e-6


def test_cassette_regions_are_checked_like_the_analysis():
    assert regions.validate_cassette(ROIS_A, 160, 120)["test"] == (20, 20, 40, 10)
    with pytest.raises(ValueError, match="overlap"):
        regions.validate_cassette({**ROIS_A, "control": [30, 25, 10, 10]}, 160, 120)
    with pytest.raises(ValueError, match="inside"):
        regions.validate_cassette({**ROIS_A, "grey": [140, 80, 50, 30]}, 160, 120)
    with pytest.raises(ValueError, match="whole-pixel"):
        regions.validate_cassette({**ROIS_A, "grey": [100, 80, 50.5, 30]}, 160, 120)
    with pytest.raises(ValueError, match="missing"):
        regions.validate_cassette({k: v for k, v in ROIS_A.items() if k != "grey"}, 160, 120)


def test_template_fractions_round_trip_and_rescale():
    rois = {"test": [431, 702, 87, 19], "control": [431, 640, 87, 19], "background": [431, 760, 87, 30],
            "grey": [700, 1500, 120, 120]}
    fractions = regions.to_fractions(rois, 1080, 1920)
    assert regions.from_fractions(fractions, 1080, 1920) == rois                       # same frame size: identical
    half = regions.from_fractions(fractions, 540, 960)                                 # other resolution: scaled
    assert half["grey"] == [350, 750, 60, 60]
    assert all(abs(a - b / 2) <= 0.5 for name in rois for a, b in zip(half[name], rois[name]))
    back = regions.from_fractions(regions.to_fractions(half, 540, 960), 540, 960)
    assert back == half


def test_templates_are_saved_per_device_and_stand():
    with lan_server() as (url, temp):
        headers = {"X-KinetiFlow-Token": TOKEN, "Content-Type": "application/json"}
        body = {"device": "iPhone 17", "stand": "Stand 1", "width": 160, "height": 120,
                "cassettes": {"A": ROIS_A, "B": {**ROIS_A, "test": [20, 90, 40, 10]}}}
        code, _, saved = status(url + "/api/m/templates", data=json.dumps(body).encode(), method="POST", headers=headers)
        assert code == 200, saved
        saved = json.loads(saved)
        assert saved["orientation"] == "landscape" and saved["cassettes"]["A"]["test"] == [0.125, 20 / 120, 0.25, 10 / 120]
        body["cassettes"]["A"] = {**ROIS_A, "test": [21, 20, 40, 10]}                   # same device + stand: replaced
        assert status(url + "/api/m/templates", data=json.dumps(body).encode(), method="POST", headers=headers)[0] == 200
        listing = json.loads(status(url + "/api/m/templates?width=320&height=240", headers=headers)[2])["templates"]
        assert len(listing) == 1 and listing[0]["pixels"]["A"]["test"] == [42, 40, 80, 20]
        assert (temp / "phone_app" / "templates.json").is_file()
        bad = {**body, "cassettes": {"A": {**ROIS_A, "control": [25, 22, 10, 10]}}}
        code, _, error = status(url + "/api/m/templates", data=json.dumps(bad).encode(), method="POST", headers=headers)
        assert code == 400 and b"overlap" in error


# ------------------------------------------------------------------ E: analysis and result on the phone

SETTINGS = {"endpoint_s": 20, "early_window_s": 5, "sample_hz": 1, "max_grey_drift_dn": 3, "control_min_contrast_dn": None}
META = {"platform": "lateral_flow_antigen", "run_id": "KF-T1", "assay": "Synthetic test strip", "lot": "L1",
        "date": "2026-11-19", "notes": "", "sample_code": "S1", "temperature_c": None, "relative_humidity_pct": None}


@contextmanager
def plain_server():
    """Desktop-mode server (127.0.0.1, no token): both the desktop routes and the phone routes."""
    with tempfile.TemporaryDirectory() as temp:
        server = server_module.PilotServer(("127.0.0.1", 0), Path(temp) / "runs")
        with running(server):
            yield f"http://127.0.0.1:{server.server_port}", Path(temp)


def wait_json(url, done, timeout=120, headers=None):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = json.loads(status(url, headers=headers)[2])
        if done(value):
            return value
        time.sleep(0.2)
    raise AssertionError("timed out: " + url)


def phone_analysis(url, run_id, cassettes, headers=None):
    body = json.dumps({"preset": "custom", "settings": SETTINGS, "cassettes": cassettes}).encode()
    code, _, reply = status(f"{url}/api/m/runs/{run_id}/analyze", data=body, method="POST",
                            headers={"Content-Type": "application/json", **(headers or {})})
    assert code == 202, reply
    settled = lambda s: all(c["status"] not in ("queued", "running") for c in s["analyses"][-1]["cassettes"])
    return wait_json(f"{url}/api/m/runs/{run_id}", settled, headers=headers)["analyses"][-1]


def test_phone_and_desktop_paths_give_identical_analysis_outputs():
    with plain_server() as (url, temp):
        video = make_video(temp / "clip.mp4", frames=300, fps=10).read_bytes()
        # Desktop path: /upload then /analyze, exactly as index.html does it.
        code, _, body = status(url + "/upload", data=video, method="POST", headers={"X-Filename": "clip.mp4"})
        assert code == 200, body
        request = {"upload_id": json.loads(body)["upload_id"], "rois": ROIS_A, "metadata": META,
                   "reaction_start_s": 2.0, **{k: v for k, v in SETTINGS.items()}}
        code, _, body = status(url + "/analyze", data=json.dumps(request).encode(), method="POST",
                               headers={"Content-Type": "application/json"})
        assert code == 202, body
        desktop = wait_json(url + "/jobs/" + json.loads(body)["job_id"], lambda j: j["status"] != "running")
        assert desktop["status"] == "complete", desktop
        # Phone path: /api/m/upload then /api/m/runs/<id>/analyze.
        code, _, body = phone_upload(url, video, name="clip.mp4", token="")
        run_id = json.loads(body)["run_id"]
        wait_for_preparation(url, run_id, token="")
        entry = phone_analysis(url, run_id, [{"position": "A", "rois": ROIS_A, "reaction_start_s": 2.0, "metadata": META}])
        phone = entry["cassettes"][0]
        assert phone["status"] == "complete", phone

        def files(outputs):
            folder = temp / "runs" / Path(outputs["summary_json"].removeprefix("/outputs/")).parent
            return (folder / "trace.csv").read_bytes(), json.loads((folder / "summary.json").read_text()), folder
        d_trace, d_summary, d_folder = files(desktop["outputs"])
        p_trace, p_summary, p_folder = files(phone["outputs"])
        assert d_trace == p_trace                                                     # byte-identical trace.csv
        for summary in (d_summary, p_summary):
            del summary["provenance"]["analysis_utc"], summary["provenance"]["source_path"]
        assert d_summary == p_summary                                                  # identical otherwise
        # Same layout: <run folder>/analysis/<job id>/ with the same files, plus the phone's extras in the ZIP only.
        layout = lambda folder: sorted(f.name.replace(folder.name[:8], "JOB") for f in folder.iterdir())
        assert layout(d_folder) == layout(p_folder) == ["KF-T1-JOB.zip", "report.md", "summary.json", "trace.csv"]
        assert d_folder.parent.name == p_folder.parent.name == "analysis"
        import zipfile
        names = zipfile.ZipFile(next(p_folder.glob("*.zip"))).namelist()
        assert any(n.endswith("/recording_settings.json") for n in names) and any(n.endswith(".jpg") for n in names)
        # The phone result route serves exactly the saved outputs.
        result = json.loads(status(f"{url}/api/m/runs/{run_id}/result/{phone['job_id']}")[2])
        assert result["summary"]["provenance"]["trace_sha256"] == p_summary["provenance"]["trace_sha256"]
        assert len(result["trace"]["t_seconds"]) == p_summary["sampled_frames"]
        assert result["zip"].endswith(".zip")


def test_phone_analysis_runs_cassette_a_and_b_and_checks_the_request():
    with lan_server() as (url, temp):
        headers = {"X-KinetiFlow-Token": TOKEN}
        run_id, _ = upload_ready_run(url, temp, frames=300, fps=10)
        rois_b = {**ROIS_A, "test": [20, 90, 40, 10], "control": [70, 50, 30, 10], "background": [70, 90, 25, 20]}
        bad = [
            ([{"position": "B", "rois": ROIS_A, "reaction_start_s": 1, "metadata": META}], "Cassette A is required"),
            ([{"position": "A", "rois": ROIS_A, "reaction_start_s": None, "metadata": META}], "application time"),
            ([{"position": "A", "rois": ROIS_A, "reaction_start_s": 99, "metadata": META}], "inside the video"),
            ([{"position": "A", "rois": {**ROIS_A, "control": [25, 22, 10, 10]}, "reaction_start_s": 1, "metadata": META}], "overlap"),
            ([{"position": "A", "rois": ROIS_A, "reaction_start_s": 1, "metadata": META},
              {"position": "B", "rois": rois_b, "reaction_start_s": 1, "metadata": META}], "different run codes"),
        ]
        for cassettes, message in bad:
            body = json.dumps({"settings": SETTINGS, "cassettes": cassettes}).encode()
            code, _, reply = status(f"{url}/api/m/runs/{run_id}/analyze", data=body, method="POST", headers=headers)
            assert code == 400 and message.encode() in reply, (message, reply)
        entry = phone_analysis(url, run_id, [
            {"position": "A", "rois": ROIS_A, "reaction_start_s": 1.0, "metadata": META},
            {"position": "B", "rois": rois_b, "reaction_start_s": 1.5, "metadata": {**META, "run_id": "KF-T2"}}], headers)
        assert [c["status"] for c in entry["cassettes"]] == ["complete", "complete"]
        assert entry["cassettes"][1]["settings"]["reaction_start_s"] == 1.5
        folder = temp / "runs" / run_id
        assert (folder / entry["regions_picture"]).is_file()
        assert len(list((folder / "analysis").iterdir())) == 2
        runs = json.loads(status(url + "/api/m/runs", headers=headers)[2])["runs"]
        assert runs[0]["run_id"] == run_id and runs[0]["codes"] == ["KF-T1", "KF-T2"]


def test_an_analysis_cut_off_by_a_server_restart_is_reported_as_interrupted():
    with lan_server() as (url, temp):
        run_id, _ = upload_ready_run(url, temp)
        folder = temp / "runs" / run_id
        settings = recording.read_settings(folder)
        settings["analyses"] = [{"request_id": "x", "cassettes": [{"position": "A", "status": "running", "metadata": META}]}]
        recording.write_settings(folder, settings)
        reply = json.loads(status(f"{url}/api/m/runs/{run_id}", headers={"X-KinetiFlow-Token": TOKEN})[2])
        assert reply["analyses"][0]["cassettes"][0]["status"] == "interrupted"


def test_recording_profile_loads_validates_and_falls_back():
    profile = recording.load_profile()
    assert profile["profile_warning"] is None
    ns1 = next(p for p in profile["presets"] if p["id"] == "ns1_study")
    assert (ns1["endpoint_s"], ns1["early_window_s"], ns1["sample_hz"], ns1["max_grey_drift_dn"]) == (900, 60, 1, 3)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "recording_profile.json"
        for content in ("{not json", json.dumps({**profile, "default_preset": "missing"}),
                        json.dumps({**profile, "presets": [{**ns1, "sample_hz": 5}]}),
                        json.dumps({**profile, "recorder": {**profile["recorder"], "torch": "no"}})):
            path.write_text(content)
            fallback = recording.load_profile(path)
            assert fallback["profile_warning"] and fallback["presets"] == recording.DEFAULT_PROFILE["presets"]
        assert recording.load_profile(Path(temp) / "absent.json")["profile_warning"]
    recording.validate_profile(json.loads(json.dumps(recording.DEFAULT_PROFILE)))     # defaults are valid


# ------------------------------------------------------------------ IRIS step 4: chunked, resumable uploads

uploads_module = server_module.uploads


def sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def begin_upload(url, data, chunk, name="IMG_0042.MOV", headers=None):
    n = -(-len(data) // chunk)
    body = {"name": name, "size": len(data), "type": "video/quicktime", "method": "phone_camera_app",
            "first_sha256": sha(data[:chunk]), "last_sha256": sha(data[(n - 1) * chunk:])}
    code, _, reply = status(url + "/api/m/uploads", data=json.dumps(body).encode(), method="POST",
                            headers={"Content-Type": "application/json", **(headers or {"X-KinetiFlow-Token": TOKEN})})
    assert code == 200, reply
    return json.loads(reply)


def put(url, upload_id, index, payload, digest=None):
    return status(f"{url}/api/m/uploads/{upload_id}/chunks/{index}", data=payload, method="PUT",
                  headers={"X-Chunk-SHA256": digest or sha(payload), "X-KinetiFlow-Token": TOKEN})


def test_chunks_out_of_order_and_retried_reassemble_to_the_same_file(monkeypatch):
    with lan_server() as (url, temp):
        video = make_video(temp / "clip.mp4", frames=60).read_bytes()
        chunk = 512
        monkeypatch.setattr(uploads_module, "CHUNK_BYTES", chunk)
        session = begin_upload(url, video, chunk)
        n = session["n_chunks"]
        assert n == -(-len(video) // chunk) > 3 and session["received"] == []
        pieces = [video[i * chunk:(i + 1) * chunk] for i in range(n)]
        order = list(range(n))[::-1]                                 # last chunk first
        for index in order[:-1]:
            assert put(url, session["upload_id"], index, pieces[index])[0] == 200
        assert put(url, session["upload_id"], 3, pieces[3])[0] == 200                     # sent twice
        code, _, reply = status(f"{url}/api/m/uploads/{session['upload_id']}/finish", data=b"", method="POST",
                                headers={"X-KinetiFlow-Token": TOKEN})
        assert code == 409 and json.loads(reply)["missing"] == [0]                         # reported, not skipped
        again = begin_upload(url, video, chunk)                                            # same file chosen again
        assert again["upload_id"] == session["upload_id"] and 0 not in again["received"] and len(again["received"]) == n - 1
        assert put(url, session["upload_id"], 0, pieces[0])[0] == 200
        code, _, reply = status(f"{url}/api/m/uploads/{session['upload_id']}/finish", data=b"", method="POST",
                                headers={"X-KinetiFlow-Token": TOKEN})
        assert code == 200, reply
        result = json.loads(reply)
        assert result["sha256"] == sha(video)
        settings = wait_for_preparation(url, result["run_id"])
        assert settings["original"]["sha256"] == sha(video) and settings["original"]["file"] == "original.mov"
        assert settings["transfer"]["chunks"] == n and settings["transfer"]["chunks_sent_again"] == 1
        assert (temp / "runs" / result["run_id"] / "original.mov").read_bytes() == video
        assert not (temp / "phone_app" / "uploads" / session["upload_id"] / "video.part").exists()  # moved, not copied
        # The finished file is recognised and not uploaded a second time.
        assert begin_upload(url, video, chunk)["run_id"] == result["run_id"]


def test_damaged_or_wrong_chunks_are_rejected(monkeypatch):
    with lan_server() as (url, temp):
        monkeypatch.setattr(uploads_module, "CHUNK_BYTES", 1000)
        data = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 10
        session = begin_upload(url, data, 1000)
        code, _, reply = put(url, session["upload_id"], 0, data[:1000], digest=sha(b"something else"))
        assert code == 400 and b"damaged" in reply
        assert put(url, session["upload_id"], 0, data[:999])[0] == 400                    # wrong length
        assert put(url, session["upload_id"], 99, data[:1000])[0] == 400                  # no such chunk
        assert status(f"{url}/api/m/uploads/{session['upload_id']}/chunks/0", data=data[:1000], method="PUT",
                      headers={"X-Chunk-SHA256": sha(data[:1000])})[0] == 403             # token required
        assert status(url + "/api/m/uploads", data=b"{}", method="POST")[0] == 403


def test_recompression_check_and_container_metadata():
    limits = {"min_bitrate_mbit_s": 10, "min_short_side_px": 1080}
    good = recording.recompression_check({"bitrate_mbit_s": 14.2, "width": 1080, "height": 1920}, {}, limits)
    assert good["warning"] is False and good["reasons"] == []
    low = recording.recompression_check({"bitrate_mbit_s": 3.7, "width": 720, "height": 1280}, {}, limits)
    assert low["warning"] and low["message"] == "Video was recompressed by the phone: fine for demos, not for study data"
    assert len(low["reasons"]) == 2
    # A hand-made QuickTime file with Apple's metadata keys, as the iPhone Camera app writes them.
    import struct

    def box(kind, payload):
        return struct.pack(">I4s", 8 + len(payload), kind) + payload
    names = [b"com.apple.quicktime.make", b"com.apple.quicktime.model", b"com.apple.quicktime.software"]
    keys = box(b"keys", b"\x00" * 4 + struct.pack(">I", len(names)) + b"".join(struct.pack(">I4s", 8 + len(k), b"mdta") + k for k in names))
    item = lambda i, text: box(struct.pack(">I", i), box(b"data", struct.pack(">II", 1, 0) + text))
    meta = box(b"meta", box(b"hdlr", b"\x00" * 8 + b"mdta" + b"\x00" * 13) + keys + box(b"ilst", item(1, b"Apple") + item(2, b"iPhone 17") + item(3, b"26.1")))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "IMG_0001.MOV"
        path.write_bytes(box(b"ftyp", b"qt  " + b"\x00" * 4) + box(b"mdat", b"x" * 100) + box(b"moov", meta))
        found = recording.container_metadata(path)
        assert found["com.apple.quicktime.make"] == "Apple" and found["com.apple.quicktime.model"] == "iPhone 17"
        assert found["major_brand"] == "qt"
        assert recording.container_metadata(Path(temp) / "absent.mov") == {}
        (Path(temp) / "junk.mov").write_bytes(b"\xff" * 50)
        assert recording.container_metadata(Path(temp) / "junk.mov") == {}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_sha256_matches_python():
    import hashlib
    import os
    script = ("const {sha256Js}=require(process.argv[1]);const fs=require('fs');"
              "for(const f of process.argv.slice(2))console.log(sha256Js(new Uint8Array(fs.readFileSync(f))));")
    with tempfile.TemporaryDirectory() as temp:
        files = []
        for n in (0, 55, 56, 64, 1000, 70000):
            path = Path(temp) / f"{n}.bin"
            path.write_bytes(os.urandom(n))
            files.append(path)
        out = subprocess.run(["node", "-e", script, str(ROOT / "phone_capture" / "static" / "sha256.js"), *map(str, files)],
                             capture_output=True, text=True, check=True).stdout.split()
        assert out == [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]


# ------------------------------------------------------------------ IRIS step 5: fair readiness

def test_network_status_says_when_the_qr_address_is_out_of_date():
    assert lan.network_status("172.20.10.2", ["172.20.10.2"])["status"] == "ok"
    changed = lan.network_status("172.20.10.2", ["10.0.0.7"])
    assert changed["status"] == "changed" and "10.0.0.7" in changed["message"] and "scan the new QR code" in changed["message"]
    offline = lan.network_status("172.20.10.2", [])
    assert offline["status"] == "offline" and "not connected" in offline["message"]


def test_lan_info_reports_the_network_state():
    with lan_server() as (url, _):
        info = json.loads(status(url + "/lan-info", headers={"X-KinetiFlow-Token": TOKEN})[2])
        assert info["network"]["status"] in ("ok", "changed", "offline") and "ca_path" not in info


def test_launcher_is_executable_and_valid_shell():
    import os
    launcher = ROOT / "phone_capture" / "Start KinetiFlow Phone.command"
    assert os.access(launcher, os.X_OK)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    text = launcher.read_text()
    assert "caffeinate" in text and "-w" in text and "--lan" in text and "--http" in text


def test_ffmpeg_remux_when_ffmpeg_runs():
    ffmpeg = recording.find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg does not run on this Mac (an Intel build needs Rosetta)")
    with tempfile.TemporaryDirectory() as temp:
        source = make_video(Path(temp) / "clip.mp4")
        name, template, suffix = recording.preparation_plan(".mp4", ffmpeg, None)[0]
        assert name.startswith("remux with ffmpeg")
        out = Path(temp) / ("copy" + suffix)
        subprocess.run([str(source) if p == "{src}" else str(out) if p == "{dst}" else p for p in template],
                       check=True, capture_output=True, timeout=120)
        check = recording.check_video(out)
        assert check["decodable"] and check["timestamps_ok"]


# ------------------------------------------------------------------ IRIS step 6: replay (feature F)

def test_replay_reads_only_saved_outputs_of_desktop_and_phone_runs():
    with plain_server() as (url, temp):
        video = make_video(temp / "clip.mp4", frames=300, fps=10).read_bytes()
        code, _, body = status(url + "/upload", data=video, method="POST", headers={"X-Filename": "clip.mp4"})
        request = {"upload_id": json.loads(body)["upload_id"], "rois": ROIS_A, "metadata": META,
                   "reaction_start_s": 2.0, **SETTINGS}
        code, _, body = status(url + "/analyze", data=json.dumps(request).encode(), method="POST",
                               headers={"Content-Type": "application/json"})
        desktop = wait_json(url + "/jobs/" + json.loads(body)["job_id"], lambda j: j["status"] != "running")
        assert desktop["status"] == "complete", desktop
        code, _, body = phone_upload(url, video, name="clip.mp4", token="")
        run_id = json.loads(body)["run_id"]
        wait_for_preparation(url, run_id, token="")
        phone = phone_analysis(url, run_id, [{"position": "A", "rois": ROIS_A, "reaction_start_s": 2.0, "metadata": META}])["cassettes"][0]
        runs = temp / "runs"
        before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in runs.rglob("*")}

        saved = json.loads(status(url + "/api/m/saved")[2])["analyses"]
        assert len(saved) == 2 and all(a["has_video"] for a in saved)
        assert sorted(a["phone_run"] for a in saved) == [False, True]
        desktop_entry = next(a for a in saved if not a["phone_run"])
        for entry in (desktop_entry, {"run_id": run_id, "job_id": phone["job_id"]}):
            result = json.loads(status(f"{url}/api/m/runs/{entry['run_id']}/result/{entry['job_id']}")[2])
            assert result["video_available"] and result["frame_size"] == [160, 120]
            assert len(result["trace"]["video_time_s"]) == len(result["trace"]["t_seconds"]) == result["summary"]["sampled_frames"]
            # Frames of the video that analysis read, cropped like the replay does.
            code, headers, jpeg = status(f"{url}/api/m/runs/{entry['run_id']}/frame?t=12.5&w=80&crop=10,10,100,80&job={entry['job_id']}")
            assert code == 200 and headers["Content-Type"] == "image/jpeg" and jpeg[:2] == b"\xff\xd8"
            assert abs(float(headers["X-Frame-Time"]) - 12.5) < 0.11
        # Replay wrote nothing.
        assert {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in runs.rglob("*")} == before
        # Unknown or malformed ids are refused.
        assert status(f"{url}/api/m/runs/{run_id}/result/{'0' * 32}")[0] == 404
        assert status(f"{url}/api/m/runs/{run_id}/frame?t=1&job=../../etc")[0] == 400
        # --demo: a run folder gives its newest analysis; an analysis folder gives itself.
        assert server_module.demo_target(runs / run_id, runs.resolve()) == (run_id, phone["job_id"])
        job_dir = runs / desktop_entry["run_id"] / "analysis" / desktop_entry["job_id"]
        assert server_module.demo_target(job_dir, runs.resolve()) == (desktop_entry["run_id"], desktop_entry["job_id"])
        with pytest.raises(SystemExit):
            server_module.demo_target(temp, runs.resolve())


def test_replay_without_the_video_still_serves_the_curve():
    with plain_server() as (url, temp):
        job_dir = temp / "runs" / ("a" * 32) / "analysis" / ("b" * 32)
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({"provenance": {"source_path": "/gone/original.mp4", "metadata": {"run_id": "OLD"}},
                                                          "sampled_frames": 2}))
        (job_dir / "trace.csv").write_text("t_seconds,video_time_s,test_contrast_dn,control_contrast_dn,frame_accepted\n0,1,2.5,,True\n1,2,nan,3,False\n")
        result = json.loads(status(f"{url}/api/m/runs/{'a' * 32}/result/{'b' * 32}")[2])
        assert result["video_available"] is False and result["frame_size"] is None
        assert result["trace"]["test_contrast_dn"] == [2.5, None] and result["trace"]["frame_accepted"] == [True, False]
        code, _, body = status(f"{url}/api/m/runs/{'a' * 32}/frame?t=1&job={'b' * 32}")
        assert code == 400 and b"no longer on the Mac" in body
