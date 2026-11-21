# KinetiFlow phone app: complete brief for Claude Code

Read this whole file before doing anything. It replaces all earlier instructions about the phone app; the earlier chat history was cleared.

## 0. Context

- KinetiFlow is our lateral flow assay reader: a smartphone records a dengue NS1 cassette while it runs, and Python code on the Mac measures test-line contrast over time. We are presenting it at the IRIS National Fair (Ahmedabad, 22–24 Nov 2026). We have about 2 days of work time.
- The existing local browser tool is `phone_capture/server.py`. It runs on the Mac at 127.0.0.1 over HTTP; videos are recorded with the iPhone Camera app and uploaded on the Mac.
- Goal: a phone app. The phone and the Mac are on the same Wi-Fi (usually the phone's hotspot; no internet, no Bluetooth). On the phone, the operator opens the app (a web page that can be added to the home screen), records the cassette, either inside the app with recommended camera settings applied automatically or with the phone's own Camera app, and sees the result on the phone. The Mac does all the analysis with the existing code. No native app, no app store, no cloud.
- My teammate and I didn't write this codebase and must explain it to judges. Keep the code simple, and explain what you add in plain English.

## 1. Progress file (do this first, keep it updated)

Create `docs/PHONE_APP_PROGRESS.md` and update it after every step: what's done, the commit hash, what's next, and anything waiting on me. If the session stops or the chat is cleared, I will tell you to read this brief and the progress file and carry on from there.

## 2. Findings from the earlier session (verify quickly; don't redo the full investigation)

- `_iter_video` in `src/data_pipeline.py` reads `cv2.CAP_PROP_POS_MSEC` after each frame (container timestamps). It falls back to frame number ÷ nominal fps only when timestamps are missing or go backwards, and flags that (`timestamp_source = video_fps_fallback`). OpenCV auto-rotates portrait iPhone video to 1080 × 1920.
- Two cassettes per video already work: KF-013/014, 016/017, 018/019 and 020/021 are each two analyses of one video. "Cassette B" needs no analysis change.
- HEVC 60 fps (KF-010) decodes fine with OpenCV on this Mac.
- Typical existing recordings: iPhone Camera app, H.264, 1920 × 1080 (rotated to portrait), ~30 fps variable, 13.5–15.3 Mbit/s, 15–22 min. One recording is 3.62 GB.
- `~/.local/bin/ffmpeg` and `ffprobe` are Intel-only builds; this Mac is Apple silicon with no Rosetta and no Homebrew. I will install Rosetta myself (`softwareupdate --install-rosetta --agree-to-license`). Check whether ffmpeg runs before relying on it.
- mkcert is not installed and there is no Homebrew.
- Baseline before any change: `191 passed, 1 warning, 107 subtests passed`.
- Possible data-entry issue: in 17 existing analyses, endpoint = 1200 + application time and early window = 60 + application time, so the application time may have been counted twice.

## 3. Step-by-step order

### Step 1: Git

1. Run `git status` and `git branch`.
2. If `ns1-series` still has uncommitted NS1 changes (staged or unstaged: `.gitignore`, `docs/PREREG_NS1_v1.md`, `docs/PRIORS_PROVENANCE.md`, `docs/ai_log/claude_code.md`, `docs/hCG_LFA_parameters_report.md`, `scripts/analyze_ns1_series.py`, `scripts/make_ns1_runsheet.py`, `tests/test_ns1_series.py`): show `git diff --stat`, run the full test suite, then commit them all in one commit with the message
   `NS1 study code: secondary H2, first-peak front detection, blinding fixes. Pre-registration still DRAFT, not the frozen commit.`
   Do NOT add `KINETIFLOW RESEARCH PAPER IRIS 2026.pdf`; leave it untracked. If the changes are already committed, skip this. If anything else unexpected is uncommitted, stop and show me.
3. Create `phone-app` from `ns1-series` (or switch to it if it already exists). The committed state of `ns1-series` at that point is the reference for "NS1 code unchanged".

### Step 2: Application-time check (read-only; report, then WAIT for me)

- Find which convention the code and `docs/PREREG_NS1_v1.md` use for endpoint and early-window times (seconds after application vs video seconds).
- List the affected analyses and say whether any feed numbers in the 13 Oct research paper (pilot tables, frame noise, front times).
- Re-run the affected analyses with corrected values into `data/_recheck_apptime/` (never overwrite existing results) and show a before/after table of the summary values that change.
- Fix nothing. Report and wait for my decision.

### Step 3 onwards: features in this order

A → C → D → E → B → timing check → F (details in section 6). After E we must have a complete phone flow that works with the native camera. Start B only once that works end to end. If B or the timing check isn't passing by the evening of 20 Nov, stop B, document what works, and mark it "in progress". F is the first thing to drop.

Don't wait for my OK between features unless you need something from me (passwords, a phone test, a decision) or something in this brief turns out to be wrong. Commit after each feature, update the progress file, and give me a short plain-English summary.

## 4. Hard constraints

1. Do not change any analysis maths. `src/data_pipeline.py`, `src/pilot_analysis.py` and the NS1 study code (pre-registration, `scripts/analyze_ns1_series.py`, `scripts/make_ns1_runsheet.py`, power scripts) must behave exactly as at the Step 1 commit. The app only wraps existing functions. If an analysis change seems necessary, stop and tell me.
2. Default behaviour unchanged: `server.py --open` still serves only 127.0.0.1 over HTTP, and the existing `--host` option is unchanged.
3. No diagnosis or concentration claims. Every result screen shows: "Research prototype. Not a diagnostic test. Forecasting models are validated only on simulated data." Do not wire the forecasting models (`src/evaluate.py`, `src/nested.py`, etc.) into the app.
4. Fully offline at runtime: no CDNs, external fonts or chart libraries. Standard library plus what `phone_capture/requirements.txt` has. `qrcode` is approved: install it into `.venv-review` and pin the exact version in `phone_capture/requirements.txt`. Use ffmpeg/ffprobe/avconvert only for remuxing or transcoding, never for analysis.
5. The pre-registered NS1 study keeps the recording method its protocol specifies (native Camera app). The in-app recorder is for demos and pilot runs only: label in-app runs "Demo / pilot recording" in `recording_settings.json`. Check `docs/PREREG_NS1_v1.md` for anything relevant. Don't edit it; tell me if anything belongs in the amendment log.
6. Never commit certificates, keys, tokens or the paper PDF. Never push.
7. All existing tests must keep passing (`python -m pytest -q`).

## 5. Devices

- Main test phone: iPhone 17 on the latest iOS. Read the exact iOS version from the user agent and store it in `recording_settings.json`.
- The app must work on any reasonably recent iPhone and Android phone, not just this model:
  1. Never hard-code a model, screen size, resolution, camera name or lens. Choose everything at runtime from what the phone reports (getCapabilities, getSettings, enumerateDevices).
  2. Camera choice: prefer the main wide rear camera. On iPhone, pick the single wide "Back Camera", not the dual/triple virtual camera, which can switch lenses mid-recording. Names differ by manufacturer and phone language, and many Android phones have several rear cameras. If the main camera can't be identified, show a simple camera picker with live preview, and remember the choice per device. Last fallback: facingMode "environment".
  3. Resolution and bitrate: try the profile; if the phone can't do it, step down (e.g. 720p) and record what was actually used. Regions are stored as fractions, but keep one saved template per device + stand.
  4. Formats: iPhone browsers (all WebKit) record MP4. Recent Android Chrome records MP4; older Android browsers, Firefox and some others may only record webm. Support webm: check whether our OpenCV reads it directly with correct timestamps. If not, use ffmpeg (if it runs). If both fail, tell the user to use the native-camera button.
  5. Detect support up front (secure context, getUserMedia, MediaRecorder, isTypeSupported, Wake Lock). If in-app recording isn't possible, go straight to the native-camera path (C) with a short explanation, never failing mid-recording.
  6. Responsive, portrait-first layout with touch-friendly controls that work in Safari, Chrome, Samsung Internet and Firefox. No browser-specific API without a feature check and a fallback.
- Testing: full testing on the iPhone 17 first. Then give me a short checklist for testing on one Android phone. `PHONE_APP.md` keeps an honest "Tested on" table (device, OS, browser, in-app recording yes/no, timing check pass/fail). Claim nothing we haven't tested.

## 6. Features

### A. LAN mode + token (HTTPS when available)

- `--lan` binds 0.0.0.0 and detects the Mac's current LAN IP (it changes between networks, e.g. 172.20.10.x on an iPhone hotspot).
- HTTPS via mkcert:
  - Download the arm64 mkcert release binary (no Homebrew), give me the exact URL and verify it. I'll run `mkcert -install` myself; it asks for the Mac password.
  - Create or reuse a certificate for the current IP in the git-ignored `phone_capture/.lan/`. Never copy or serve `rootCA-key.pem`.
- Certificate on the phone: iPhone main route is AirDrop `rootCA.pem` from the Mac, with `/ca` (serves `rootCA.pem` only) as the alternative. Write the trust steps for iPhone (Settings > General > VPN & Device Management, then Settings > General > About > Certificate Trust Settings) and Android. Installing it is required for the home-screen app.
- `--lan --http`: if HTTPS isn't set up, still serve the native-camera path (C) with the token required. In-app recording (B) shows a clear "needs HTTPS" message.
- Token:
  - Create it once with `secrets.token_urlsafe` and store it in the git-ignored folder; `--new-token` rotates it.
  - Accept it from the URL, a header or a cookie; in LAN mode every request without it gets 403.
  - Print `https://<ip>:8765/m?t=<token>` and show it as a QR code in the terminal and on the Mac page (LAN mode only).
- Upload cap: default 4 GiB, changeable with `--max-upload-gb`.
- Web app manifest + icon so the page can be added to the home screen. If the Mac's IP changes, the user re-scans the QR code; document this.

### C. Native-camera path (must work on every phone)

- "Use phone camera app" (`<input type="file" accept="video/*" capture="environment">`) and "Choose existing video".
- Upload with a progress bar, streamed to disk in chunks.
- File preparation:
  - Check whether OpenCV reads the file with valid timestamps.
  - If not, remux: ffmpeg if it actually runs, otherwise macOS `avconvert` passthrough for MP4/MOV (avconvert can't read webm). Transcode only if remuxing fails.
  - If HEVC can't be decoded, tell the user to set Camera > Formats to "Most Compatible".
  - Keep the raw file whenever a remux happens, and log what was done.

### D. Regions on the phone

- Show the first frame and frames around the application time as JPEG. The user drags four rectangles with a finger: test zone, control/reference zone, clear membrane background, grey reference patch. Use the same four regions and coordinate convention as the desktop tool.
- The user confirms or adjusts the application time from frames around it (or around the "Sample applied" tap for in-app recordings).
- "Save as template" / "Use saved template": fractions of frame size, one per device + stand, with an overlay for confirmation. The saved orientation is stored with it.
- "Cassette B": a second set of four regions; the existing analysis runs twice on the same video, as the desktop already does.

### E. Analysis and result

- Run the existing analysis in a background thread; the phone polls a status endpoint.
- The result screen shows:
  - test-line contrast vs time, drawn with `<canvas>` from JSON
  - existing quality warnings in plain words
  - existing endpoint/window outputs
  - the recording settings actually applied
  - the disclaimer
  - "Download ZIP"
- Save to `data/pilot_recordings/<id>/` in exactly the desktop layout, plus a separate `recording_settings.json`, so the run metadata matches the desktop path.

### B. In-app recorder (HTTPS only)

- Live preview with getUserMedia (audio off), choosing the camera as in section 5.
- Profile in `phone_capture/recording_profile.json`; must be editable and validated, with safe defaults:
  - `ideal` 1920 × 1080, 30 fps, `videoBitsPerSecond` 15,000,000, torch off, zoom 1. Use `ideal` constraints, never `exact`.
  - After 3 s of settling, lock focus, exposure and white balance where `getCapabilities()` says they're supported.
  - File type: `video/mp4;codecs=avc1` → `video/mp4` → webm.
  - 5 s chunks.
  - Timing: endpoint 1200 s, early window 60 s, auto-stop at endpoint + 20 s. Check these against the NS1 pre-registration's timepoints (reader at 15:00, human reads at 15:30 and 19:30) and allow per-run presets.
- Settings-check panel: each setting shown as applied or not supported on this phone (confirmed with `getSettings()`), so a judge can try their own phone. iPhone Safari will probably not support the locks; say so plainly.
- Pre-flight checks in JS on downscaled preview frames, inside the alignment box. These are guidance only, not analysis:
  - mean brightness and % clipped pixels
  - sharpness (Laplacian variance)
  - motion between frames
  - green/amber/red display; Start is enabled when all are green, or when the operator overrides.
- Alignment overlay from the saved template.
- Recording:
  - Each chunk is uploaded as it is produced, with a sequence number and SHA-256, and retried on failure.
  - Chunks are kept in IndexedDB only until the server acknowledges them, then deleted, so phone storage doesn't fill.
  - Screen Wake Lock, with a visible warning if it's unsupported.
  - A big "Sample applied" button that stores the time relative to recording start.
  - An elapsed timer with markers at the early-window and endpoint times; motion and brightness warnings continue during recording.
  - Auto-stop.
- On stop: assemble the chunks, verify the hashes, prepare the file as in C, and save the requested and applied settings, user agent and "Demo / pilot recording" label.
- Smaller notes for `PHONE_APP.md`:
  - Turn on Portrait Orientation Lock.
  - The wide camera needs roughly 10–20 cm minimum distance, so the stand must hold the phone further away.
  - The tap and the first frame can differ by a few tenths of a second; reviewing frames around the tap in D covers this.

### Timing check (B is not done until this passes)

- A `/stopwatch` page on the Mac shows large digits plus a machine-readable time strip.
- `scripts/check_recording_timing.py` reads a recording through the pipeline's own frame iterator, decodes the stopwatch, and reports offset, drift and jitter, plus a contact sheet I can check by eye.
- I record 3 minutes in the app on the iPhone 17; tell me when you're ready for that. If the timestamps are wrong, fix it in file preparation, never in `data_pipeline.py`.

### F. Replay (drop first if short on time)

- "Replay" on any saved run, and `--demo <run folder>`: animate the contrast trace building up at ~30× speed beside the matching video frames, using saved outputs only.

## 7. Files (as planned)

- Edit:
  - `phone_capture/server.py`
  - `phone_capture/index.html` (QR code in LAN mode only)
  - `.gitignore` (`phone_capture/.lan/`, `data/phone_app/`, `*.pem`, `*-key.pem`)
  - `README.md` (one link to the guide)
  - `docs/ai_log/claude_code.md`
- Add in `phone_capture/`:
  - `lan.py`
  - `recording.py`
  - `regions.py`
  - `static/` (`mobile.html`, `mobile.js`, `mobile.css`, `manifest.webmanifest`, icons, `stopwatch.html`)
  - `recording_profile.json`
  - `PHONE_APP.md`
- Add elsewhere:
  - `scripts/check_recording_timing.py`
  - `tests/test_phone_app.py`
  - `docs/PHONE_APP_PROGRESS.md`
- Runtime state goes in `phone_capture/.lan/` and `data/phone_app/` (both git-ignored).

## 8. Tests (pytest, `tests/test_phone_app.py`)

- LAN mode: 403 with a missing or wrong token. 127.0.0.1 HTTP mode unchanged.
- Chunk upload: out-of-order and retried chunks reassemble to the same SHA-256; a missing chunk is reported, never silently skipped.
- Equivalence: on a small synthetic video generated in the test, the mobile and desktop paths give a byte-identical `trace.csv`, and a `summary.json` identical except `analysis_utc` and `source_path`.
- Templates: fractional regions round-trip to the same pixel regions at a different resolution.
- Recording profile: loads, validates, and falls back to defaults on a bad file.
- JS checks: describe how you tested them manually.

## 9. Docs and logging

- `phone_capture/PHONE_APP.md`:
  - one-time setup: Rosetta, mkcert, certificate on iPhone and Android
  - daily use: phone hotspot, Mac joins it, `server.py --lan`, scan the QR code, add to home screen
  - recording tips, and what each settings-check result means
  - the timing-check result
  - the "Tested on" table
  - troubleshooting: camera permission denied, certificate not trusted, Mac firewall prompt, upload stalled, IP changed
- Append a session entry to `docs/ai_log/claude_code.md`: what changed, files touched, tests run, timing-check result.

## 10. Start now

Do section 1 (progress file), then Step 1 (git), then Step 2 (application-time check). Report and wait for me after Step 2.
## 11. Update 19 Nov: scope for IRIS

This section updates the brief (added 19 Nov 2026 from the team's message). Where it differs from sections 3 and 6, this section wins.

### Scope decision for IRIS

- Recording uses the phone's own camera app (feature C) for everything, including the NS1 study. This is the supported path.
- In-app recording (B) is a stretch goal only. See step 7 below.

### Do these in order

Commit after each one, update the progress file, give a plain-English summary, and keep going without waiting unless a phone test or a decision is needed.

1. Fix anything test 1 showed. Make sure `--lan --http` fully supports the camera-app path on both iPhone and Android, with the token still required. If the received video was recompressed (iOS "Compressing…", or a lower bitrate or resolution than the phone recorded), see step 4.
2. Feature D: regions on the phone (as in section 6).
   - Show frames as JPEG. The user drags the four regions with a finger: test zone, control/reference zone, clear membrane background, grey reference patch. Same four regions and coordinate convention as the desktop tool.
   - Confirm or adjust the application time from frames around it.
   - Two-cassette workflow first: our stand films two cassettes in one video. Make "Cassette A + Cassette B" the default, with Cassette B optional.
   - "Save as template" / "Use saved template": fractions of the frame, one per device + stand, with an overlay to confirm.
3. Feature E: result on the phone (as in section 6).
   - Run the existing analysis in a background thread; the phone polls for status.
   - Show for each cassette: contrast vs time (canvas), existing quality warnings in plain words, existing endpoint and window outputs, recording details, the disclaimer, Download ZIP.
   - Show only what the existing code outputs. No new calls, thresholds or "positive/negative" labels.
   - Save in exactly the desktop layout plus `recording_settings.json` (SHA-256, size, duration, codec, bitrate, resolution, fps, phone and browser, and which path recorded it).
4. Upload reliability (real files are about 2 GB).
   - Chunked upload with per-chunk retry. If the connection drops, re-selecting the same file resumes from the chunks the Mac already has (file identified by name + size + first/last chunk hash).
   - Show transferred MB, speed and time remaining.
   - Compare the received file with the profile. If bitrate is under 10 Mbit/s, resolution is below 1080p, or it was transcoded on the phone, show an amber warning on the result: "Video was recompressed by the phone: fine for demos, not for study data". Record this in `recording_settings.json`.
   - Find out from the iPhone tests whether "Choose existing video" via Photos recompresses, and whether picking from the Files app avoids it. Document the method that gives the original file.
   - The app never deletes or moves an original recording.
5. Fair readiness.
   - A double-click launcher `phone_capture/Start KinetiFlow Phone.command` that starts LAN mode (HTTPS if the certificate is set up, otherwise HTTP) and keeps the Mac awake while the server runs (e.g. `caffeinate -w <server pid>`).
   - Clear message on the Mac page if the Mac isn't on any network, or if the IP changed since the QR code was made.
   - `phone_capture/FAIR_CHECKLIST.md`: one-page setup and demo script for the booth (charging, hotspot, start the server, connect the phone, the demo run, what to do if something fails, falling back to the desktop flow).
   - `docs/HOW_THE_PHONE_APP_WORKS.md`: plain-English explanation for the team to answer judges: why the analysis runs on the Mac (same validated, pre-registered code, so phone results equal research results); what each file does; what the phone does and what the Mac does; the security measures (token, local network only, certificate); known limits (the Mac is required; iPhone camera locks; no diagnosis); next steps (on-device analysis, validated against this version).
6. Feature F: replay demo. Animate the saved contrast trace at ~30× beside the video frames, using one of the remaining MP4s or a new camera-app recording. Saved outputs only, no re-analysis.
7. Stretch: in-app recording (B). Start only after steps 1–6 are committed and tested; stop at 6 pm IST on 20 Nov regardless.
   - Build it as in section 6 (5 s chunks uploaded during recording, settings check, pre-flight checks, "Sample applied" button, Wake Lock, auto-stop), hidden behind an `--experimental-recorder` flag and labelled "Experimental, demo/pilot only".
   - Requires HTTPS. On Android without the certificate, document the Chrome flag route (chrome://flags, "Insecure origins treated as secure", add `http://<mac-ip>:8765`) as a test-only workaround.
   - It counts as working only after the stopwatch timing check passes on the iPhone 17. If not by the cutoff, leave it behind the flag, write down exactly what works and what doesn't in the progress file and `PHONE_APP.md`, and call it future work.
8. Finish.
   - Run the full test suite.
   - Update the "Tested on" table, README link, `PHONE_APP.md` and `docs/ai_log/claude_code.md`.
   - Final summary: what works, what's tested on which phone, known limits, and the exact commands to start it at the fair.
   - Don't merge into `main` or `ns1-series` and don't push. Ask first.

### Still applies

No analysis maths changes. No diagnosis claims. Offline. Never commit certificates, keys, tokens or the paper PDF. All tests pass. When a phone test is needed, give exact numbered steps and say which phone to use.
