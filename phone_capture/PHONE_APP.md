# KinetiFlow phone app

The phone app is a web page served by the Mac. The phone opens it over the shared Wi-Fi (usually
the phone's own hotspot), records the cassette, uploads the video, and shows the result. All
analysis runs on the Mac with the same code as the desktop page. There is no app store, no cloud
and no internet connection at runtime.

> Research prototype. Not a diagnostic test. Forecasting models are validated only on simulated data.

## One-time setup on the Mac

1. **Python packages.** Create the virtual environment described in the main README, then add the
   phone app's packages: `.venv/bin/python -m pip install -r phone_capture/requirements.txt`
2. **ffmpeg** (optional). Used only to repackage videos OpenCV cannot read; any `ffmpeg` on `PATH`
   works (also `~/.local/bin/ffmpeg`). Without it, macOS `avconvert` handles MP4/MOV.
3. **mkcert** (optional, only for HTTPS). Install it (`brew install mkcert`, or the release binary
   in `PATH` or `~/.local/bin`), then run once and type the Mac password when asked:
   `mkcert -install`
   This creates a private certificate authority that only this Mac and the phones you set up will
   trust. Its secret key stays in `~/Library/Application Support/mkcert/` and is never served or
   copied by the app.

## One-time setup on each phone: trust the certificate

**Not needed for the normal workflow** (record with the phone's camera app, then upload): the
launcher uses plain HTTP. Only in-app recording needs HTTPS.

Without this, the phone shows a certificate warning, the home-screen app will not open, and
in-app recording is unavailable.

**iPhone (main route: AirDrop)**
1. On the Mac, run `open "$(mkcert -CAROOT)"`, then AirDrop `rootCA.pem` (only that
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
2. On the Mac, double-click **`phone_capture/Start KinetiFlow Phone.command`** in Finder. It starts
   the server in LAN mode over **plain HTTP** (record with the phone's camera app, then upload; no
   certificate, so no "connection is not private" warning on the phone), starts the SHT40 logger,
   opens the Mac page, and keeps the Mac awake (`caffeinate`) until the window is closed. The same
   by hand, in the project folder: `.venv/bin/python phone_capture/server.py --lan --http --open`.
   The terminal prints a QR code and the phone link; the Mac page shows the same QR code. If the
   Mac leaves the network or its address changes, the Mac page shows a red warning (checked every
   10 s) and the terminal prints one.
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
plain HTTP.

## Recording with the phone's own camera app (works on every phone)

This is the method the NS1 pre-registration specifies, and it works over plain HTTP too.

1. In the app, tap **Use phone camera app**. The phone opens its camera in video mode. Record,
   then tap "Use Video" (iPhone) or the tick (Android). Or record beforehand in the Camera app and
   tap **Choose existing video**.
2. The video is sent to the Mac in 8 MiB pieces, each checked with its SHA-256, with a progress
   bar, megabytes sent, speed and time left. Keep the screen on until it finishes (where the browser
   cannot keep it on by itself, the screen says so; on iPhone set Auto-Lock to Never during the
   upload). A 20-minute 1080p recording is about 2 GB, a few minutes over a phone hotspot.
   - If the connection drops, each piece is retried (after 1, 2, 4, 8, 15 and 30 s). If it is still
     down, the upload pauses: tap **Resume**, or later choose the same video again. The Mac
     recognises the file (name, size, and the fingerprints of its first and last piece) and only the
     missing pieces are sent. A video that already arrived completely is not sent twice; the app
     opens its run instead.
   - Unfinished uploads wait in `data/phone_app/uploads/`. They are only transfer pieces, not
     recordings; delete that folder's subfolders by hand when no upload is pending.
3. The Mac checks the video and shows what it found (frame size, format, frame rate, length,
   bitrate, fingerprint) and what it did.

What the Mac stores, in `data/pilot_recordings/<run>/`:

- `original.<ext>`: the video exactly as received, made read-only. It is never changed, moved or
  deleted by the app.
- `recording_settings.json`: how the video was made and received: method, device (user agent),
  the original's SHA-256, size and duration, the video's format, and the preparation log.
- `prepared-1.<ext>` (only if needed): if OpenCV cannot read the original with valid timestamps,
  a repackaged copy (same video data, new container) made with ffmpeg if it runs, otherwise with
  macOS avconvert (MP4/MOV only). Only if that fails is a re-encoded copy made, and the result
  screen says so. The analysis then reads the copy; the original stays as it was.

**Back up every recording to a second place (Google Drive or an external drive) the same day.**
The Mac's copy is not a backup.

**Recompressed videos.** The Mac compares every received video with the study-quality limits in
`recording_profile.json` (at least 10 Mbit/s and at least 1080p). Below either limit, the video
screen and the result show, in amber: "Video was recompressed by the phone: fine for demos, not for
study data", with the reason; `recording_settings.json` keeps the check under `recompression`,
together with the container metadata (make, model, software, encoder) the file carries. iPhone
Camera originals are about 14 Mbit/s at 1080p. Picking a video from the photo library can make
iOS recompress it ("Compressing…"); choosing the file from the Files app usually avoids that.

Recording tips:

- iPhone: Settings › Camera › Formats › **Most Compatible** (H.264). HEVC usually works too, but
  if the Mac cannot decode it the app asks for Most Compatible. Record Video: 1080p at 30 fps.
- Turn on Portrait Orientation Lock so the picture does not rotate on the stand.
- Start recording before applying the liquid, and do not touch the phone until the endpoint
  (20:00 after application) plus a margin has passed.

## Checking the automatic boxes

After "Video ready" the Mac looks for the cassettes by itself: up to two cassettes, the four boxes
on each (test line, control line, membrane background, grey reference) and each cassette's start
(the liquid reaching the sample well). It uses the automatic batch detector unchanged
(`src/auto_batch_core.py`, the code behind `auto_batch_out/results.csv`), so the boxes and starts
are the ones the batch would use for the same video. This takes about 25 s for a 3-minute video
and about 1½ minutes for a 20-minute one. The phone shows the progress, then **Next: check the
boxes**.

The check screen shows the last frame with every box, and per cassette a picture about one
minute after the start and at the end of the video (top: the whole cassette; bottom: enlarged on
the test, control and background boxes). It also shows the start time and how it was found, the
detector's confidence and any notes (for example "start from membrane wetting", or "the cassette
moved"). If the boxes sit on their lines, tap **OK: the boxes sit on the lines**. That goes
straight to the run details; nothing is drawn by hand.

If the detector was sure but the boxes look wrong in the pictures, tap **Boxes wrong? Draw by
hand** under the OK button. It opens the hand-drawing screens below with the detector's boxes and
start filled in; move what is wrong. The Mac then records the boxes as "drawn by hand" (if they
were changed).

Hand drawing is the main path, with no OK button, when the detector is not sure. All of these
rules come from the batch; nothing was tuned for the app:

- No cassette is found, or the detector stops with an error.
- A cassette's region confidence is below 0.3 (the batch's own low-confidence limit).
- The boxes could not be placed.
- The boxes come from a saved template instead of the detector.
- A third cassette is found. The app analyses at most two per video.

In these cases the button is **Draw the boxes by hand**. It opens the screens below, with the
boxes the detector did place already filled in. When only the start was not found, the button is
**Set the start time by hand** (the application-time screen only).

The Mac, not the phone, records where each cassette's boxes and start came from. Each analysis
in `recording_settings.json` gets `regions_from`:
- boxes: "automatic, checked on the phone" or "drawn by hand";
- start: "automatic" or "set by hand";
- the detection id and the confidence.

The detector's own files are kept in `<run>/auto/<detection id>/`:
- `proposal.json`;
- the pictures;
- the batch's per-cassette outputs.

The analysis files (`trace.csv`, `summary.json`, `report.md`) are the same as for hand-drawn boxes.
On three real recordings, the app's `trace.csv` was byte-identical to the batch's for the same
cassettes.

## Marking the regions and the application time by hand (fallback)

These screens open only from **Draw the boxes by hand**, **Boxes wrong? Draw by hand** or **Set the
start time by hand** above.
The Mac sends the first frame of the video, read with the same decoder the analysis uses.

1. **Cassette A** (and optionally **Cassette B**: our stand films two cassettes in one video). For
   each cassette mark the same four regions as on the desktop page: test line, control (or
   reference) zone, clear membrane background, grey reference patch. Choose a region chip, then
   drag a box with one finger. Use **Zoom** (drag a box, or tap) to enlarge the cassette first;
   **Whole frame** goes back. "Fine adjust" moves or resizes the selected box by 1, 5 or 20 pixels.
   Boxes of one cassette must not overlap. Cassette B starts with A's grey patch, since one patch
   usually serves both.
2. **Template.** "Save these regions as a template" stores them on the Mac
   (`data/phone_app/templates.json`) as fractions of the frame, one per device + stand (saving
   again with the same names replaces it). Next time, "Use saved template" draws the boxes on the
   new frame; check each box and adjust before going on.
3. **Application time.** Find the first frame where the liquid touches the sample well: the slider
   for the rough place, −1 s / −0.1 s / +0.1 s / +1 s for single steps, and the strip of nearby
   frames (cropped to the current view). Then "Set as application time". Each cassette has its own
   time. The time is the frame's own timestamp from the video, the same one the analysis uses.

Coordinates are whole pixels [x, y, width, height] of the decoded frame, exactly as on the desktop
page, and fixed for the whole recording.

## Analysis and result

After the application time, **Next: run details**:

- **Protocol** fills in the analysis settings from `phone_capture/recording_profile.json`:
  "NS1 study (pre-registered)" (endpoint 900 s, early window 60 s, 1 frame/s, grey drift 3 DN, as
  in `docs/PREREG_NS1_v1.md` step 7), "Pilot, 20 min endpoint" (endpoint 1200 s), or "Live demo
  only: endpoint 40 s" (to show the whole flow with a 1-minute recording; never for study data). Changing a
  value under "Analysis settings" makes it "Custom". If the video ends before the endpoint window,
  the screen says so before you start.
- **Run code** per cassette (the cassette code; it becomes `run_id`, which the NS1 analysis
  matches against its manifest), sample code, and the shared assay, lot, NS1 lot, session, date,
  temperature, humidity and notes. These are the desktop page's fields plus NS1 lot and session.

**Analyse on the Mac** runs the unchanged `pilot_analysis.analyze_recording` in the background,
once per cassette, exactly as the desktop page does (the same function in `server.py` serves both
pages). The phone shows progress; you can leave the screen. The result screen shows, per
cassette, only what the analysis writes: the recording status, early persistence estimate,
measured endpoint and absolute comparison error (same labels as the desktop page), the contrast
curve, the recording checks and warnings in the analysis's own words, the settings used, the
recording details, the disclaimer and **Download ZIP**.

Files on the Mac, in `data/pilot_recordings/<run>/`, the same layout as the desktop page:

```
original.mov                 the video as received (read-only)
recording_settings.json      how it was recorded and received, regions, application times, analyses
regions-<request>.jpg        the first frame with every region drawn on it
analysis/<job>/trace.csv     \
analysis/<job>/summary.json   | written by pilot_analysis.analyze_recording, one folder per cassette
analysis/<job>/report.md     /
analysis/<job>/<run code>-<job>.zip   the three files, plus recording_settings.json and the regions picture
```

"Recent recordings on the Mac" on the start screen reopens any earlier run and its result.

## Replay (for demonstrations)

**Replay** on the result screen, or "Replay a saved analysis" on the start screen (every analysis
on the Mac, from the phone or the desktop page), plays the saved contrast curve building up at 30×
(10×, 60× or 120× selectable; the slider jumps to any time) beside the matching video frames, cut
to the cassette with the regions drawn on them. It reads only saved files: the curve from
`trace.csv` (time after application, and `video_time_s` to pick each frame) and frames from the
video that analysis read. Nothing is analysed again and nothing is written. If the video is no
longer on the Mac, the curve is replayed alone.

On the Mac, to open a replay straight away in the Mac's browser (wide layout, frame beside the curve):

```
.venv/bin/python phone_capture/server.py --demo data/pilot_recordings/<run folder>
```

This takes the run's newest analysis; give `.../analysis/<job>` for a particular one. It combines
with `--lan` so the phone can be used at the same time.

## Temperature and humidity (SHT40 on the ESP32)

The SHT40 is read by the ESP32, which prints one line per second over USB at 115200 baud:
`<millis>,<°C>,<%RH>,`. The Arduino sketch is kept in `firmware/sht40_logger/`.

1. Plug the ESP32 into the Mac by USB before the session. Close the Arduino IDE's Serial Monitor
   (only one program can read the port).
2. **Start KinetiFlow Phone.command** also starts the logger. By hand:
   `.venv/bin/python scripts/sht40_logger.py` (Control-C stops it). Quick check without
   writing anything: `.venv/bin/python scripts/sht40_logger.py --check`.
3. Readings are stamped with the Mac's clock and appended to `data/env_logs/sht40_<date>.csv`
   (`unix_time_s, local_time, esp_millis, temperature_c, relative_humidity_pct`). The terminal
   prints a reading once a minute. Unplugging and replugging the board is handled.

When a cassette is analysed, the Mac takes the video's recording start (the iPhone's creation date,
or the MOV/MP4 creation time) plus the application time and the endpoint, and summarises the SHT40
readings in that window (`phone_capture/ambient.py`). The run's `summary.json` gets
`ambient_sensor` (mean, min, max, number of readings, coverage, the window and the log file). If
temperature or humidity were left blank and at least 80% of the window has readings, they are
filled with the window means; values typed by hand are kept. The result screen shows them under
the settings. Phone and Mac must both set their clocks automatically. Repeated copies of a line
that the USB adapter sometimes delivers just after the port opens are dropped (same `millis`).

## Troubleshooting

| Problem | What to do |
|---|---|
| "Access link missing or out of date" | Scan the QR code on the Mac again. The token was changed with `--new-token`, or the link was typed without it. |
| Certificate warning, or the home-screen app does not open | Install and fully trust the certificate (see above). On iPhone the "full trust" switch in Certificate Trust Settings is easy to miss. |
| "HTTPS is not ready" when starting the server | Run `mkcert -install` once, or start with `--lan --http`. |
| Phone cannot reach the Mac | Phone and Mac must be on the same Wi-Fi. Check the address in the QR code matches the Mac's Wi-Fi address (System Settings › Wi-Fi › Details). Restart the server after changing networks. |
| Mac firewall prompt "accept incoming network connections?" | Click Allow. If you clicked Deny: System Settings › Network › Firewall › Options, set Python to allow. |
| IP changed | Restart the server and scan the new QR code (see "If the Mac's address changes"). |
| "Port 8765 is already in use" | The server already runs in another Terminal window: close that one, or use `--port`. |
| Upload stalled or "interrupted" | Usually the screen locked or Wi-Fi dropped. Tap Retry (the upload starts again from the beginning; a partial file is discarded, the phone still has the video). Keep the phone close to the Mac and the screen on. |
| "This video could not be prepared" | Record with the phone's camera app; on iPhone set Camera › Formats › Most Compatible. For WebM files the Mac needs ffmpeg. |

## Files

| File | What it does |
|---|---|
| `server.py` | The web server. `--lan` adds the phone app, the token check and HTTPS. |
| `Start KinetiFlow Phone.command` | Double-click launcher: LAN mode over HTTP, starts the SHT40 logger, opens the Mac page, keeps the Mac awake. |
| `ambient.py` | Summarises the SHT40 log over each cassette's application-to-endpoint window and attaches it to the analysis metadata. |
| `lan.py` | Finds the Mac's Wi-Fi address, keeps the access token, makes the certificate with mkcert, draws QR codes. |
| `auto_detect.py` | Runs the automatic batch detector (`src/auto_batch_core.py` with `src/auto_*.py` and `templates/`) on the prepared video, decides when hand drawing is needed, and draws the check pictures. |
| `regions.py` | Sends video frames to the phone as JPEG (same decoder and timestamps as the analysis), checks the four regions with the analysis's own overlap rule, and stores templates as fractions of the frame. |
| `recording_profile.json` | Protocol presets (NS1 study, 20-min pilot), the study-quality limits for received videos, and the in-app recorder's settings. Checked at start-up; built-in defaults are used if it is broken. |
| `uploads.py` | Resumable chunked uploads: checks each 8 MiB piece's SHA-256, writes it in place, reports missing pieces, recognises a file chosen again, and moves the finished file into its run folder. |
| `recording.py` | Saves an uploaded video (read-only, fingerprinted), checks that OpenCV reads it with valid timestamps, makes a repackaged copy if not, and writes `recording_settings.json`. |
| `static/mobile.html`, `mobile.js`, `mobile.css` | The phone app's page, upload logic and layout. |
| `static/replay.js` | Replay: the saved curve building up beside the video frames (saved outputs only). |
| `static/result.js` | Run details, the analysing screen, the result screen with the contrast chart, and the list of recent recordings. |
| `static/sha256.js` | SHA-256 of upload pieces: the browser's own on HTTPS, a small standard implementation on plain HTTP. |
| `static/auto.js` | The "Check the boxes" screen with the OK button, and the way into hand drawing (main path when the detector is not sure, "Boxes wrong? Draw by hand" otherwise). |
| `static/regions.js` | The hand-drawing fallback: region and application-time screens, frame viewer with zoom, finger drawing, templates. |
| `static/icon-*.png`, `apple-touch-icon.png` | Home-screen icons. The manifest is generated by `server.py`. |
| `.lan/` (git-ignored) | Token and certificates. Never commit or share it. |
