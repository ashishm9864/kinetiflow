"""LAN mode helpers: the Mac's Wi-Fi address, the access token, the HTTPS certificate and QR codes.

Everything here is set-up plumbing for `server.py --lan`. Nothing in this file touches a
recording or the analysis. Runtime files live in the git-ignored folder phone_capture/.lan/:

    token                     the access token (created once; `--new-token` replaces it)
    certs/<ip>-<ca>.pem       HTTPS certificate for the Mac's current address, made by mkcert
    certs/<ip>-<ca>-key.pem   its private key (never served)

mkcert's own certificate authority stays in `mkcert -CAROOT` (in the user's Library folder).
Only its public half, rootCA.pem, is ever read by this code; rootCA-key.pem is never opened.
"""
from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import secrets
import shutil
import socket
import subprocess
from pathlib import Path

LAN_DIR = Path(__file__).resolve().parent / ".lan"
TOKEN_BYTES = 24          # 32 URL-safe characters; it only ever travels inside a QR code or link


class HttpsNotReady(RuntimeError):
    """HTTPS cannot be used yet; the message says what to do."""


# ---------------------------------------------------------------- network address

def is_lan_address(address: str) -> bool:
    """True for a private IPv4 address a phone on the same Wi-Fi can reach (not loopback)."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return ip.version == 4 and ip.is_private and not ip.is_loopback and not ip.is_link_local


def detect_lan_ip() -> str | None:
    """The Mac's current Wi-Fi/LAN IPv4 address, or None.

    First ask the operating system which local address it would use to reach the outside
    world (a UDP "connect" sends nothing). On a phone hotspot without mobile data this still
    works because the phone is the default gateway. If there is no default route, fall back
    to the addresses listed by `ifconfig`, preferring the Wi-Fi interface en0.
    """
    for target in ("192.0.2.1", "10.255.255.255"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((target, 9))
                address = probe.getsockname()[0]
            if is_lan_address(address):
                return address
        except OSError:
            pass
    found = interface_addresses()
    found.sort(key=lambda item: item[0] != "en0")
    return found[0][1] if found else None


def interface_addresses() -> list[tuple[str, str]]:
    """(interface, address) for every private IPv4 address this Mac has right now (from ifconfig)."""
    try:
        listing = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found: list[tuple[str, str]] = []
    interface = ""
    for line in listing.splitlines():
        if line and not line[0].isspace():
            interface = line.split(":", 1)[0]
        match = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)", line)
        if match and is_lan_address(match.group(1)):
            found.append((interface, match.group(1)))
    return found


def network_status(qr_address: str, addresses: list[str] | None = None) -> dict:
    """Is the address in the QR code still this Mac's? 'ok', 'changed' (another address now) or 'offline'."""
    if addresses is None:
        addresses = [address for _, address in interface_addresses()]
    if qr_address in addresses:
        return {"status": "ok", "qr_address": qr_address, "addresses": addresses}
    if not addresses:
        return {"status": "offline", "qr_address": qr_address, "addresses": [],
                "message": "This Mac is not connected to any network. Join the phone's hotspot (Wi-Fi menu); "
                           "phones cannot reach the Mac until then."}
    return {"status": "changed", "qr_address": qr_address, "addresses": addresses,
            "message": f"The Mac's address changed from {qr_address} to {', '.join(addresses)} (another network?). "
                       "The QR code and the home-screen icon now point to the old address: stop the server "
                       "(Control-C in its window) and start it again, then scan the new QR code."}


# ---------------------------------------------------------------- access token

def load_or_create_token(lan_dir: Path = LAN_DIR, *, rotate: bool = False) -> str:
    """Return the stored token, creating it once. `rotate=True` replaces it (old links stop working)."""
    path = Path(lan_dir) / "token"
    if path.is_file() and not rotate:
        token = path.read_text().strip()
        if len(token) >= 20:
            return token
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(TOKEN_BYTES)
    path.write_text(token + "\n")
    os.chmod(path, 0o600)
    return token


# ---------------------------------------------------------------- HTTPS via mkcert

def find_mkcert() -> str | None:
    found = shutil.which("mkcert")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "mkcert"
    return str(local) if local.is_file() and os.access(local, os.X_OK) else None


def ca_certificate(mkcert: str) -> Path:
    """Path of mkcert's public CA certificate, rootCA.pem (raises HttpsNotReady if missing)."""
    try:
        caroot = subprocess.run([mkcert, "-CAROOT"], capture_output=True, text=True,
                                timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise HttpsNotReady(f"mkcert did not run ({exc}).") from exc
    pem = Path(caroot) / "rootCA.pem"
    if not pem.is_file():
        raise HttpsNotReady("mkcert's certificate authority does not exist yet. Run `mkcert -install` "
                            "once in Terminal (it asks for the Mac password).")
    text = pem.read_text()
    if "BEGIN CERTIFICATE" not in text or "PRIVATE KEY" in text:
        raise HttpsNotReady(f"{pem} is not a plain CA certificate.")
    return pem


def ensure_certificate(ip: str, lan_dir: Path = LAN_DIR) -> tuple[Path, Path, Path]:
    """Create or reuse an HTTPS certificate for `ip`. Returns (cert, key, rootCA.pem).

    The file name includes the address and a short fingerprint of the CA, so a new address or
    a re-created CA gets a new certificate automatically and old ones are simply left unused.
    """
    mkcert = find_mkcert()
    if mkcert is None:
        raise HttpsNotReady("mkcert is not installed (expected in ~/.local/bin). See phone_capture/PHONE_APP.md.")
    ca = ca_certificate(mkcert)
    ca_id = hashlib.sha256(ca.read_bytes()).hexdigest()[:8]
    certs = Path(lan_dir) / "certs"
    cert, key = certs / f"{ip}-{ca_id}.pem", certs / f"{ip}-{ca_id}-key.pem"
    if cert.is_file() and key.is_file():
        return cert, key, ca
    certs.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([mkcert, "-cert-file", str(cert), "-key-file", str(key),
                        ip, "localhost", "127.0.0.1", "::1"],
                       capture_output=True, text=True, timeout=30, check=True)
    except subprocess.CalledProcessError as exc:
        raise HttpsNotReady(f"mkcert could not create a certificate: {exc.stderr.strip()}") from exc
    os.chmod(key, 0o600)
    return cert, key, ca


# ---------------------------------------------------------------- QR codes

def qr_text(url: str) -> str | None:
    """The QR code as text blocks for the terminal, or None if the qrcode package is missing."""
    try:
        import io
        import qrcode
    except ImportError:
        return None
    code = qrcode.QRCode(border=2)
    code.add_data(url)
    code.make(fit=True)
    out = io.StringIO()
    code.print_ascii(out=out, invert=True)
    return out.getvalue()


def qr_svg(url: str) -> str | None:
    """The QR code as an SVG string for the Mac page, or None if qrcode is missing."""
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        return None
    image = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, border=2)
    return image.to_string(encoding="unicode")
