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
