# How the KinetiFlow phone app works

A plain-English explanation for the team, written so we can answer judges' questions. For setup and
daily use see `phone_capture/PHONE_APP.md`; for the booth see `phone_capture/FAIR_CHECKLIST.md`.

> Research prototype. Not a diagnostic test. Forecasting models are validated only on simulated data.

## The short version

The phone is the camera and the screen. The Mac is the laboratory. The phone films the cassette
(with its own camera app), sends the video to the Mac over the phone's Wi-Fi hotspot, lets you mark
where the test line, control line, background and grey patch are, and shows the result. Every
measurement is made on the Mac by the same Python code we use for our research data.

```
 iPhone (web page from the Mac)                    Mac (Python server)
 ───────────────────────────────                   ──────────────────────────────────
 1. record with the Camera app
 2. send the video in 8 MB pieces   ── Wi-Fi ──▶    keeps the original, read-only, with its
                                                    fingerprint (SHA-256); checks it can be read
 3. mark the 4 regions on a frame   ◀── frames ──   sends frames as pictures (same decoder as
    and the moment of application                   the analysis, so the times match)
 4. tap "Analyse"                   ── request ─▶   runs pilot_analysis.analyze_recording,
                                                    unchanged, once per cassette
 5. result: curve, values, checks   ◀── result ──   trace.csv, summary.json, report.md, ZIP
```

There is no app store app, no cloud and no internet. The "app" is a web page the Mac serves; the
iPhone can put it on the home screen like an app.

## Why the analysis runs on the Mac

- **Same code, same numbers.** Our study is pre-registered (`docs/PREREG_NS1_v1.md`): it fixes the
  analysis in advance. The phone app calls exactly that analysis code
  (`src/pilot_analysis.py`, `src/data_pipeline.py`), which we did not change. So a result made
  with the phone *is* a research result, not an approximation of one.
- **Proven, not just claimed.** An automatic test (`tests/test_phone_app.py`,
  `test_phone_and_desktop_paths_give_identical_analysis_outputs`) sends the same video through
  the desktop page and through the phone app: the measurement files (`trace.csv`) are
  byte-for-byte identical, and the summaries differ only in the analysis time and the file path.
- **One validated version.** Rewriting the analysis for the phone (JavaScript or a native app)
  would create a second version that would need its own validation.
- **The phone stays simple.** It does not need to decode a 2 GB video or run image analysis.

## What the phone does and what the Mac does

| Phone | Mac |
|---|---|
| Records with its own Camera app (the method the pre-registration specifies) | Saves the original video read-only, never moves or deletes it, stores its SHA-256, size and duration |
| Sends the video in 8 MB pieces, each with a fingerprint; resumes after a dropped connection | Checks every piece, puts the file together, checks the whole file's fingerprint |
| | Checks that the video can be read with valid timestamps; makes a repackaged copy only if needed |
| | Warns (amber) if the video looks recompressed (under 10 Mbit/s or below 1080p) |
| Shows frames; you drag the 4 regions with a finger; you pick the frame where the liquid is applied | Sends those frames, read with the same decoder as the analysis; checks the regions with the analysis's own rules; stores templates |
| Lets you choose the protocol (NS1 study: endpoint 900 s; pilot: 1200 s) and enter run codes | Runs the unchanged analysis in the background, once per cassette (two cassettes per video are supported) |
| Draws the contrast curve and shows the values, checks and warnings exactly as the analysis wrote them | Saves everything in the same folder layout as the desktop page, plus `recording_settings.json` and a picture of the regions |

## What each file does

| File | In one sentence |
|---|---|
| `phone_capture/server.py` | The Mac's web server: the desktop page, the phone app's pages and requests, the access token, HTTPS, and starting the analysis (the same function serves both pages). |
| `phone_capture/lan.py` | Finds the Mac's Wi-Fi address, keeps the access token, makes the HTTPS certificate with mkcert, draws the QR code, and notices when the network changes. |
| `phone_capture/uploads.py` | Receives a video in 8 MB pieces, checks each piece's fingerprint, resumes interrupted uploads, and hands the finished file over as the original. |
| `phone_capture/recording.py` | Saves the original read-only with its fingerprint, checks it can be read, repackages a copy if needed, checks for recompression, reads the phone's metadata, loads the recording profile. |
| `phone_capture/regions.py` | Sends video frames as pictures, checks the four regions, saves and loads templates (as fractions of the frame). |
| `phone_capture/recording_profile.json` | The protocol presets (NS1 study, 20-min pilot, live demo) and the study-quality limits. |
| `phone_capture/static/mobile.html`, `mobile.css` | The phone app's screens and their look. |
| `phone_capture/static/mobile.js` | Start screen, what this phone supports, choosing and uploading a video. |
| `phone_capture/static/sha256.js` | Fingerprints (SHA-256) of upload pieces. |
| `phone_capture/static/regions.js` | The region screen (zoom, finger drawing, fine adjust, templates) and the application-time screen. |
| `phone_capture/static/result.js` | Run details, the "analysing" screen, the result screen with the chart, and the list of recent recordings. |
| `phone_capture/static/replay.js` | Replay for demonstrations: the saved curve builds up beside the video at 30× speed, from saved files only. |
| `phone_capture/Start KinetiFlow Phone.command` | Double-click launcher: starts the server in phone mode and keeps the Mac awake. |
| `tests/test_phone_app.py` | Automatic tests of all of the above, including the phone-equals-desktop test. |

## Security

- **Local network only.** The Mac serves the app only on the Wi-Fi it is connected to (normally the
  phone's own hotspot). Nothing goes to the internet; there is no account and no cloud.
- **Access token.** The QR code contains a long random secret (`secrets.token_urlsafe`, 24 bytes).
  Every request without it is refused (HTTP 403), so someone else on the same Wi-Fi cannot see or
  upload anything. `--new-token` replaces it.
- **Encrypted connection (HTTPS).** With mkcert the Mac has its own small certificate authority;
  the phone is told once to trust it. The connection is then encrypted, and the phone can check it
  is talking to our Mac. The authority's secret key never leaves the Mac; the app refuses to serve
  any file containing a private key. Without the certificate the app also works over plain HTTP
  (still with the token).
- **Data safety.** Originals are written once, made read-only, and never moved or deleted by the
  app; every file has a SHA-256 fingerprint, so any change would be detectable.

## Known limits

- **The Mac is required.** Without the Mac (and its server running) the phone cannot analyse.
- **Same Wi-Fi.** Phone and Mac must be on the same network; if the Mac's address changes, the QR
  code must be scanned again (the Mac page and the terminal say so).
- **iPhone camera locks.** Our protocol wants focus and exposure locked. The iPhone's Camera app
  locks them with a long press on the picture (AE/AF Lock); white balance cannot be locked there,
  and a web page cannot control the Camera app's settings. In-app recording (experimental, only if time allows) could request locks,
  but iPhone browsers mostly do not support them.
- **Video quality depends on how the video is chosen.** The Mac warns when a video looks
  recompressed; which picker on the iPhone gives the original file is being tested.
- **No diagnosis.** The app reports optical contrast in camera units. It makes no positive/negative
  call and no concentration estimate; the forecasting models are not connected to it.

## Next steps

- **Analysis on the phone itself**, so the Mac is not needed. It must be validated against this
  version: the same videos through both, with the phone's numbers compared to the Mac's
  `trace.csv` and `summary.json`, before any phone-only result is trusted.
- In-app recording with locked camera settings on phones that support it.
- More phones tested (the "Tested on" table in `phone_capture/PHONE_APP.md`).
