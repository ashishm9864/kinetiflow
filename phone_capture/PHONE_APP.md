# KinetiFlow phone app

The phone app is a web page served by the Mac. The phone opens it over the shared Wi-Fi (usually
the phone's own hotspot), records the cassette, uploads the video, and shows the result. All
analysis runs on the Mac with the same code as the desktop page. There is no app store, no cloud
and no internet connection at runtime.

> Research prototype. Not a diagnostic test. Forecasting models are validated only on simulated data.

## One-time setup on the Mac

1. **Python packages.** The tested environment is `.venv-review`. The phone app needs one extra
   package, `qrcode` (pinned in `phone_capture/requirements.txt`):
   `uv pip install --python .venv-review/bin/python -r phone_capture/requirements.txt`
2. **Rosetta** (only needed so the Intel-only `ffmpeg` in `~/.local/bin` can run):
   `softwareupdate --install-rosetta --agree-to-license`
3. **mkcert** (makes the HTTPS certificate). The arm64 release binary
   `https://github.com/FiloSottile/mkcert/releases/download/v1.4.4/mkcert-v1.4.4-darwin-arm64`
   is installed as `~/.local/bin/mkcert` (SHA-256
   `c8af0df44bce04359794dad8ea28d750437411d632748049d08644ffb66a60c6`, 5,174,450 bytes).
   Then run once in Terminal, and type the Mac password when asked:
   `~/.local/bin/mkcert -install`
   This creates a private certificate authority that only this Mac and the phones you set up will
   trust. Its secret key stays in `~/Library/Application Support/mkcert/` and is never served or
   copied by the app.

## One-time setup on each phone: trust the certificate

Without this, the phone shows a certificate warning, the home-screen app will not open, and
in-app recording is unavailable.

**iPhone (main route: AirDrop)**
1. On the Mac, run `open "$(~/.local/bin/mkcert -CAROOT)"`, then AirDrop `rootCA.pem` (only that
   file, never `rootCA-key.pem`) to the iPhone. Alternative: open the app's link, accept the
   warning once, expand "Install the certificate" and tap "Download certificate" (route `/ca`).
2. iPhone: Settings › General › VPN & Device Management › tap the mkcert profile › Install.
3. iPhone: Settings › General › About › Certificate Trust Settings › switch on full trust for the
   mkcert certificate.

**Android**
1. Open the app's link, accept the warning once, expand "Install the certificate" and tap
   "Download certificate" (or copy `rootCA.pem` to the phone).
2. Settings › Security (or Security & privacy) › Encryption & credentials › Install a
   certificate › CA certificate › choose `rootCA.pem`. Names differ between makers; search
   Settings for "CA certificate".

## Daily use

1. Turn on the iPhone's Personal Hotspot. Join it from the Mac (Wi-Fi menu).
2. On the Mac, in the project folder:
   `.venv-review/bin/python phone_capture/server.py --lan --open`
   The terminal prints a QR code and the phone link; the Mac page shows the same QR code.
3. On the phone, scan the QR code with the Camera app and open the link.
4. First time only: Share › Add to Home Screen. Afterwards open KinetiFlow from the home screen.

The link contains an access token. Every request without it is refused, so other people on the
same Wi-Fi cannot use the app. The token is kept in `phone_capture/.lan/token` and stays the
same across restarts, so the home-screen icon keeps working. `--new-token` replaces it (old links
and icons then stop working; scan the new QR code and add the icon again).

**If the Mac's address changes** (a different hotspot or network), the old link and icon stop
working: restart the server, scan the new QR code and, if wanted, add the icon again. A new
certificate for the new address is made automatically.

**Without HTTPS** (`mkcert -install` not done, or a phone that cannot trust the certificate):
`server.py --lan --http`. The token is still required. Recording with the phone's own camera app
works; in-app recording does not (browsers allow camera access only over HTTPS).

Other options: `--max-upload-gb N` (largest accepted video, default 4 GiB), `--lan-ip ADDRESS`
(if the detected address is wrong, e.g. the Mac is also on Ethernet), `--port N`.

Without `--lan` nothing changes: `server.py --open` serves only the Mac page on 127.0.0.1 over
plain HTTP, exactly as before.

## Troubleshooting

| Problem | What to do |
|---|---|
| "Access link missing or out of date" | Scan the QR code on the Mac again. The token was changed with `--new-token`, or the link was typed without it. |
| Certificate warning, or the home-screen app does not open | Install and fully trust the certificate (see above). On iPhone the "full trust" switch in Certificate Trust Settings is easy to miss. |
| "HTTPS is not ready" when starting the server | Run `~/.local/bin/mkcert -install` once, or start with `--lan --http`. |
| Phone cannot reach the Mac | Phone and Mac must be on the same Wi-Fi. Check the address in the QR code matches the Mac's Wi-Fi address (System Settings › Wi-Fi › Details). Restart the server after changing networks. |
| Mac firewall prompt "accept incoming network connections?" | Click Allow. If you clicked Deny: System Settings › Network › Firewall › Options, set Python to allow. |
| IP changed | Restart the server and scan the new QR code (see "If the Mac's address changes"). |

## Files

| File | What it does |
|---|---|
| `server.py` | The web server. `--lan` adds the phone app, the token check and HTTPS. |
| `lan.py` | Finds the Mac's Wi-Fi address, keeps the access token, makes the certificate with mkcert, draws QR codes. |
| `static/mobile.html`, `mobile.js`, `mobile.css` | The phone app's page, logic and layout. |
| `static/icon-*.png`, `apple-touch-icon.png` | Home-screen icons. The manifest is generated by `server.py`. |
| `.lan/` (git-ignored) | Token and certificates. Never commit or share it. |
