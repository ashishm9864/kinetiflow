# Phone app: progress

Working brief: `docs/PHONE_APP_BRIEF.md`. If a session stops, read the brief, the
decisions below and this file, then carry on from "Next".

## Status

| Step | State | Commit | Notes |
|---|---|---|---|
| 1. Progress file | done | housekeeping commit | this file |
| 1. Git | done | `7fd0b6e` | NS1 changes were already committed with the brief's message; `phone-app` = `ns1-series` = `7fd0b6e` |
| 2. Application-time check | done; decisions applied | housekeeping commit | `docs/recheck_apptime/`, `docs/PAPER_ERRATA_2026-11-19.md`, `docs/DATA_PROVENANCE.md` |
| Housekeeping | done | `065fc59` | brief moved to `docs/`, plan notes to `docs/ai_log/` |
| A. LAN mode + token | done (Mac-side tests); **phone test pending** | `428b833` | HTTPS needs `mkcert -install` (user) |
| C. Native-camera path | done (Mac-side tests); **phone test pending** | see git log ("Phone app C") | avconvert remux path tested; ffmpeg path needs Rosetta |
| IRIS scope update (brief section 11) | added to the brief | step 1 commit | camera-app path for everything; B is a stretch goal |
| IRIS 1. Test 1 fixes, `--lan --http` | done; phone test 1 results not received yet | see git log ("IRIS step 1") | HTTP mode tested end to end on the Mac |
| IRIS 2. D. Regions on the phone | done (Mac + headless Chrome); phone test pending | see git log ("IRIS step 2") | two cassettes by default |
| IRIS 3. E. Analysis and result | done (Mac + headless Chrome); phone test pending | see git log ("IRIS step 3") | equivalence test passes |
| IRIS 4. Upload reliability | done (Mac + headless Chrome); iPhone Photos/Files question open | see git log ("IRIS step 4") | chunked, resumable, recompression warning |
| IRIS 5. Fair readiness | done | see git log ("IRIS step 5") | launcher, checklist, explainer |
| IRIS 6. F. Replay | done (Mac + headless Chrome); phone test pending | see git log ("IRIS step 6") | saved outputs only; `--demo` |
| IRIS 7. B. In-app recorder (stretch) | not started | — | behind `--experimental-recorder`; stop 6 pm IST 20 Nov |
| Timing check | not started | — | only for B |
| IRIS 8. Finish | not started | — | no merge, no push |

## Reference for "NS1 code unchanged"

`7fd0b6e` on `ns1-series` (2026-11-18 21:54 +0530). `src/data_pipeline.py`,
`src/pilot_analysis.py`, `docs/PREREG_NS1_v1.md`, `scripts/analyze_ns1_series.py`,
`scripts/make_ns1_runsheet.py` and `scripts/power_ns1_h2.py` must stay as in that commit.
Check with `git diff 7fd0b6e -- <those files>` before every commit.

## Team decisions (19 Nov 2026)

- Original videos: the team deleted them on 18 Nov to free space (`docs/DATA_PROVENANCE.md`).
  Don't investigate or recover.
- **Phone app rule:** never delete or move an original recording. Keep it read-only next to its
  analysis; store its SHA-256, size and duration in `recording_settings.json`. The upload screen
  and `PHONE_APP.md` remind the user to back up every recording to a second place (Google Drive
  or an external drive) the same day.
- Timing convention: endpoint 20:00 after application, window 1195–1205 s after application;
  early window the first 60 s after application. Paper eq. (3) (t_e = 1205 s) is a paper error.
- "Full recording" = covers the whole corrected endpoint window. KF-007 is included: limit of
  blank 4.9 DN primary, 2.2 DN without KF-007 as a sensitivity number.
- Phone: iPhone 17, latest iOS; must work on any recent iPhone or Android (brief section 5).
  Android phone borrowed later: give the user a short Android checklist.
- Fair network: iPhone hotspot, Mac joined to it, no internet.
- Rosetta: the user installs it when asked; then check that ffmpeg runs.
- mkcert: download the arm64 release binary while there is internet, give the URL and how it was
  verified; the user runs `mkcert -install`. Pause and ask when needed.
- qrcode approved (install into `.venv-review`, pin in `phone_capture/requirements.txt`).
  Upload cap 4 GiB, persistent token with `--new-token`, AirDrop for the certificate: approved.
- Order: A, C, D, E (full native-camera flow) committed first; then B and the timing check
  (stop B by the evening of 20 Nov if not passing, document, mark "in progress"); F last.
- Replay (F) uses one of the remaining MP4s or a new app recording.
- Phone tests and the 3-minute stopwatch recording: give exact step-by-step instructions, then wait.
- One commit per feature, never push, update this file after every step, plain-English summary
  after each feature.

## Log

- 2026-11-18: progress file created. Step 1 verified: `7fd0b6e` contains all eight NS1
  files listed in the brief; `phone-app` already existed at the same commit.
- 2026-11-18: baseline tests at `7fd0b6e`: `191 passed, 1 warning, 107 subtests passed` (matches brief).
- 2026-11-18: Step 2 reported (code and pre-registration count endpoint and early window from
  application; 17 analyses had the application time added).
- 2026-11-19: Step 2 decisions applied. Corrected summaries for 19 analyses (the 17, plus
  DEMO_IMG7704 endpoint 1195 → 1200 and KF-003 early window 45 → 60) in
  `data/_recheck_apptime/corrected_2026-11-19/`; `CORRECTIONS.md` there and in
  `docs/recheck_apptime/`. Six full recordings (KF-004, 006, 007, 008, 009, 010): test −6.63 to
  1.91 DN, control 6.8 to 20.0 DN, limit of blank 4.916 DN; without KF-007 2.174 DN.
  Errata, provenance and AI-log line written.

- 2026-11-19: housekeeping committed (`065fc59`, tests 191 passed).
- 2026-11-19: qrcode 8.2 installed into `.venv-review` with `uv pip` (the venv has no pip).
  mkcert v1.4.4 arm64 downloaded from the official GitHub release over HTTPS and installed as
  `~/.local/bin/mkcert`. No checksum is published for it; checked: size 5,174,450 bytes matches
  the GitHub API, Mach-O arm64, built with Go 1.18 from module `filippo.io/mkcert`, `-version`
  prints v1.4.4; SHA-256 `c8af0df44bce04359794dad8ea28d750437411d632748049d08644ffb66a60c6`.
- 2026-11-19: feature A committed (`428b833`, tests 201 passed). ffmpeg still fails
  ("Bad CPU type"): Rosetta not installed yet.
- 2026-11-19: feature C: `phone_capture/recording.py`, `/api/m/upload`, `/api/m/runs/<id>`,
  phone upload screen. OpenCV here reads VP8/VP9 WebM with timestamps directly (synthetic
  files); a real browser WebM still has to be checked on Android. Real phone MP4 (KF-003's
  video, 65 s) uploaded through the phone route: ready without remux, read-only, duration from
  avmediainfo. Tests 209 passed.
- Brief correction (minor): from iOS 26, Safari's user agent reports the OS as 18_6, so "the
  exact iOS version from the user agent" is not available; `recording_settings.json` stores the
  user agent, the reported OS token and Safari's `Version/` (which tracks the iOS major version).

- 2026-11-19: scope update for IRIS added to the brief as section 11. Step 1: phone test 1
  results not received yet, so nothing to fix from it. `--lan --http` checked end to end
  (token required, phone page, camera-app upload from an Android user agent, preparation);
  the phone page no longer marks plain HTTP as a problem and hides the certificate card when
  there is no certificate. The LAN bind address is a constant tests can replace.

- 2026-11-19: IRIS step 2 (feature D): `phone_capture/regions.py`, `static/regions.js`, routes
  `/api/m/runs/<id>/frame` and `/api/m/templates`. Frames are read with OpenCV by seeking 2 s
  early and reading forward; on the remaining real MP4 a seek gives the same pixels and
  timestamp as sequential reading. Checked in headless Chrome with an iPhone-sized screen (CDP
  script in the session scratchpad): upload, zoom, four regions by touch drag (exact pixels),
  fine adjust, Cassette B copies A's grey patch, template save, application time with slider,
  steps and the nearby-frame strip.

- 2026-11-19: IRIS step 3 (feature E): `run_analysis` in `server.py` now holds the desktop
  page's analysis-and-ZIP code unchanged and serves both pages; phone routes
  `/api/m/runs/<id>/analyze`, `/api/m/runs/<id>/result/<job>`, `/api/m/runs`, `/api/m/profile`;
  `recording_profile.json` with the NS1 (900 s) and pilot (1200 s) presets; `static/result.js`.
  Equivalence test: on a synthetic video the desktop and phone paths give a byte-identical
  `trace.csv` and a `summary.json` identical except `analysis_utc` and `source_path`, in the
  same folder layout. Checked in headless Chrome on the remaining real MP4: run details, analysis,
  result with chart, warnings and ZIP download.

- 2026-11-19: IRIS step 4: `phone_capture/uploads.py` (8 MiB chunks, per-chunk SHA-256,
  written in place in `data/phone_app/uploads/<id>/video.part`, missing chunks reported by
  number, resume by name + size + first/last chunk hash, a finished file is not taken twice),
  `static/sha256.js` (plain-JS SHA-256 for HTTP pages; matches Python's hashlib), retries with
  back-off, MB/speed/time left. Recompression check against `recording_profile.json`
  (10 Mbit/s, 1080p) with the amber warning, plus container metadata (make/model/software/
  encoder) in `recording_settings.json`. Headless Chrome: cancel at 84 % then the same file
  again resumed at chunk 4; the server stopped for 4 s mid-upload and the chunk retry finished
  the upload; the amber warning showed for the 3.7 Mbit/s MP4. Found: the two MP4s left on the
  Mac were written by ffmpeg (Lavf61.7.100) at 3.7 Mbit/s, so they are not camera originals.
  Still open (needs the iPhone): does the Photos picker recompress, does Files avoid it, are
  camera-button recordings saved to Photos; and a "transcoded on the phone" signal from the
  metadata (only bitrate and resolution trigger the warning until a real iPhone file is seen).

- 2026-11-19: found on the Mac: the user has run `mkcert -install` (mkcert CA in the System
  keychain, 09:45) and installed Rosetta: `~/.local/bin/ffmpeg` now runs (9.0.1). The ffmpeg
  remux and transcode paths were checked on synthetic MP4 and VP9 WebM files (all readable with
  valid timestamps). A LAN server was started at 12:07 on 10.55.111.222; no phone results reported.
- 2026-11-19: IRIS step 5: `phone_capture/Start KinetiFlow Phone.command` (HTTPS if mkcert's
  CA exists, else HTTP; `caffeinate -dims -w <server pid>`; checked: server up over HTTPS,
  caffeinate attached and ended with the server). Mac page and terminal warn when the Mac is
  offline or its address no longer matches the QR code (`lan.network_status`). Friendly message
  when port 8765 is taken. `phone_capture/FAIR_CHECKLIST.md`, `docs/HOW_THE_PHONE_APP_WORKS.md`.
  Added a "Live demo only: endpoint 40 s" preset for a 1-minute booth demo.

- 2026-11-19: IRIS step 6 (feature F, Replay): `static/replay.js`, "Replay" on the result
  screen, "Replay a saved analysis" on the start screen (`GET /api/m/saved`: every analysis on
  the Mac, phone or desktop page), `server.py --demo <run folder | analysis folder>`. The result
  route now serves any saved analysis and the frame route takes `job=` (the video that analysis
  read). Tested in headless Chrome on KF-003 (`13a758b6…`, the 65 s MP4, a copy in a scratch
  folder): 66 frames cut to the cassette, 29.9 s of trace per second at 30×, ends with "Play
  again"; the `#replay=` link and the result-screen button open the phone run; Mac-width layout
  puts the frame beside the curve. A test checks that replay writes nothing in the run folders.
  Of the 25 run folders on the Mac, only KF-003 (`13a758b6…`) has both a video and an analysis
  of a real cassette (the other video with an analysis is the synthetic SOFTWARE-TEST-ONLY AVI).

## Next

- Combined phone test (iPhone 17; Android if available), then IRIS step 7 (B, stretch) only
  after that test passes.

## Waiting on you

- **The combined phone test** (steps 1–6 on the iPhone 17): the numbered steps are in the chat
  message of 19 Nov after step 6. Step 7 (B) starts only after it.
