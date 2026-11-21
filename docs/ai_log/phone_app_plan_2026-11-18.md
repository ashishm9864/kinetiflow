# Mobile app: disagreements and open decisions

Written 2026-11-18, before any code was changed. These are the places where the
phone-app brief clashes with the code, the Mac or the existing recordings, plus
the decisions needed before work starts. Nothing in the repository has been
modified apart from this file.

## 1. Git: work stopped as requested

The working tree on `ns1-series` has uncommitted changes:

| State | Files |
|---|---|
| Staged | `.gitignore`, `docs/PREREG_NS1_v1.md`, `docs/PRIORS_PROVENANCE.md` (new), `docs/ai_log/claude_code.md`, `docs/hCG_LFA_parameters_report.md` |
| Unstaged (+489 / −42 lines) | `docs/PREREG_NS1_v1.md`, `docs/ai_log/claude_code.md`, `scripts/analyze_ns1_series.py`, `scripts/make_ns1_runsheet.py`, `tests/test_ns1_series.py` |
| Untracked | `KINETIFLOW RESEARCH PAPER IRIS 2026.pdf` |

You need to commit or otherwise sort these out yourselves. Nothing has been
stashed, committed or discarded.

Some of the unstaged changes are to the NS1 analysis code. The rule that the NS1
code must "behave exactly as now" therefore needs a fixed reference: the
committed state at the moment the `phone-app` branch is created. The app work
will not touch those files.

`ns1-series` is `main` plus one commit, which adds the NS1 files and the AI log.
**Recommendation: create `phone-app` from `ns1-series`.**
`docs/ai_log/claude_code.md` only exists on `ns1-series`, so appending to it
from a `main`-based branch would cause a merge conflict later.

## 2. What the code and recordings show

### How the pipeline reads frame times

`_iter_video` in `src/data_pipeline.py` reads `cv2.CAP_PROP_POS_MSEC` after
each frame. That is the timestamp stored in the video file, not frame number
× fps. It falls back to frame number ÷ nominal fps only when timestamps are
missing or go backwards, and that fallback is flagged in the trace
(`timestamp_source = video_fps_fallback`) and as a warning in the summary.

This was checked on KF-014's original file. OpenCV reads it with its FFmpeg
backend and gives frame gaps of 31.7, 33.3 and 35.0 ms, which are the iPhone's
real variable timing. The 1 Hz sampling also uses these timestamps. OpenCV
rotates portrait iPhone video automatically, so frames come out at 1080 × 1920,
which matches the existing region coordinates.

### Two cassettes per video already work on the desktop

KF-013/014, 016/017, 018/019 and 020/021 are each two separate analyses of the
same video. "Cassette B" therefore needs no analysis change.

### HEVC

The HEVC 60 fps recording (KF-010) decoded fine with OpenCV on this Mac.
Transcoding HEVC will be a safety net, not the normal path.

### The existing recordings

ffprobe does not run on this Mac (see section 3, item 1), so the files were
inspected with macOS's `avmediainfo` and OpenCV. There are 16 unique files
(several runs were uploaded twice):

| Count | Codec | Size | fps | Bitrate | Origin |
|---|---|---|---|---|---|
| 12 | H.264 | 1920 × 1080, rotated to portrait | 29.99, variable | 13.5–15.3 Mbit/s | iPhone Camera app; about 15 to 22 min long |
| 1 | HEVC | 1080 × 1920 | 59.9 | 14.1 Mbit/s | iPhone Camera app |
| 1 | H.264 | 1920 × 1080 | 59.9 | 23.3 Mbit/s | iPhone Camera app; **3.62 GB** |
| 1 | H.264 | 1080 × 1920 (MP4) | 30 | 3.7 Mbit/s | an export |
| 1 | MJPEG (AVI) | 640 × 360 | 2 | — | software test clip |

### Proposed recording profile (`phone_capture/recording_profile.json`)

Based on the 12 typical recordings:

- **Camera:** `ideal` 1920 × 1080 at 30 fps, `videoBitsPerSecond` 15,000,000,
  torch off, zoom 1.
- **Lock after settling:** after 3 s, lock focus, exposure and white balance
  where the phone supports it.
- **File type:** try `video/mp4;codecs=avc1` first, then plain `video/mp4`,
  then webm.
- **Chunks:** 5 s each.
- **Timing:** endpoint 1200 s, early window 60 s, auto-stop at endpoint + 5 s
  half-window + 15 s margin.
- **Size:** about 2.3 GB per 20-minute run.
- **Pre-flight limits:** green/amber/red thresholds for brightness, clipping,
  sharpness and motion.

### Possible data-entry issue in existing analyses (not something the app will change)

In 17 of the existing analyses, endpoint = 1200 + application time and early
window = 60 + application time (for example: start 10 s, endpoint 1210 s,
early window 70 s). Both fields mean "seconds after application", so the
application time may have been counted twice. This is worth checking against the
pre-registration.

The in-app flow removes this risk because the times come from the profile and
the "Sample applied" tap.

## 3. Clashes: decisions needed (proposed default in bold)

1. **ffmpeg cannot run on this Mac.** `~/.local/bin/ffmpeg` and `ffprobe` are
   Intel-only builds, the Mac has Apple silicon, and neither Rosetta nor
   Homebrew is installed.
   - **Proposal:** the server tests that ffmpeg actually runs, not just that it
     exists. If it does not, it falls back to macOS's built-in `avconvert` in
     passthrough mode, which copies MP4/MOV without re-encoding. `avconvert`
     cannot read webm. This does not touch the analysis.
   - **Alternative:** install Rosetta (`softwareupdate --install-rosetta`); the
     existing ffmpeg then works.
   - OpenCV will probably read Safari's MP4 directly anyway. This still has to
     be confirmed on a real phone recording.

2. **mkcert is not installed, and `brew install mkcert` will not work without
   Homebrew.** The setup instructions will give both routes: install Homebrew,
   **or download the arm64 mkcert binary once while there is internet**.
   `mkcert -install` asks for the Mac password, so you run it yourselves.

3. **Upload size cap.** A 3 GB default would reject the existing 3.62 GB
   recording through the upload fallback. The current server allows 4 GiB.
   **Proposal: default 4 GiB, changeable with `--max-upload-gb`.** The
   alternative is 3 GB as the brief specifies.

4. **Access token vs home-screen icon.** A new random token on every server
   start would break the home-screen icon after each restart.
   - **Proposal:** create the token once with `secrets.token_urlsafe`, keep it
     in a git-ignored folder, and add a `--new-token` option to change it.
   - The server accepts the token from the URL, a header or a cookie.
   - If the Mac's IP address changes (for example on a different hotspot), the
     icon also breaks. You re-scan the QR code and add the icon again.

5. **Installing the certificate on the phone.** The phone does not trust the
   certificate yet, so opening `/ca` over HTTPS first shows a warning that has
   to be bypassed once.
   - **Proposal for iPhone: AirDrop `rootCA.pem` from the Mac** (works without
     internet), with `/ca` as the alternative.
   - Home-screen apps refuse untrusted certificates, so installing it is
     required, not optional.

6. **Camera locks on iPhone.** Safari will probably report focus, exposure and
   white-balance locks as "not supported"; Android Chrome supports most of them.
   - The native Camera app's AE/AF lock (long-press) cannot be done from a web
     page, so iPhone in-app videos may show exposure drift.
   - The Settings-check panel and the existing 3 DN grey-drift screen will make
     that drift visible. This is why the native-camera fallback (feature C)
     matters.

7. **Equivalence test.** Two desktop runs on the same file already give
   summaries that differ in `analysis_utc` (time of analysis) and `source_path`.
   - **Proposal:** the test requires `trace.csv` to match byte for byte, and
     `summary.json` to match apart from those two fields.
   - Recording settings go into a separate `recording_settings.json`, so the
     run metadata matches the desktop path.

8. **The timing check needs your phone.** A real in-app recording cannot be made
   from the Mac.
   - **Plan:** a `/stopwatch` page on the Mac shows large digits plus a
     machine-readable time strip. `scripts/check_recording_timing.py` reads a
     recording through the pipeline's own `iter_frames` and decodes the
     stopwatch.
   - **Output:** offset, drift and jitter, plus a contact sheet you can check
     by eye.
   - **Your part:** record 3 minutes of the stopwatch in the app; the script is
     then run on that file.
   - Feature B is not counted as done until this passes.

9. **Smaller notes** (to be documented; no decision needed):
   - Turn on iPhone Portrait Orientation Lock. The alignment overlay stores the
     orientation it was saved in.
   - The single wide "Back Camera" has a minimum focus distance of roughly
     10–20 cm, so the stand must hold the phone further away than that.
   - Camera names depend on the phone's language. If "Back Camera" is not
     found, the app falls back to facingMode "environment".
   - The "Sample applied" tap and the first video frame can differ by a few
     tenths of a second. Reviewing frames around the tap (feature D) covers
     this.

10. **Which phone and iOS version will be used at the fair?** This decides what
    Safari supports.

11. **Is it OK to `pip install qrcode` into `.venv-review` now** (needs
    internet) and pin it in `phone_capture/requirements.txt`?

## 4. Files

### Edit

- `phone_capture/server.py`: add `--lan`, `--demo`, `--max-upload-gb`,
  `--new-token` and the new routes. The default stays 127.0.0.1 over HTTP, and
  the existing `--host` option is unchanged.
- `phone_capture/index.html`: show the QR code on the Mac page in LAN mode only.
- `.gitignore`: add the certificate/token folder, `*.pem` and `*-key.pem`.
- `README.md`: one link to the new guide.
- `docs/ai_log/claude_code.md`: append the session entry.

### Add in `phone_capture/`

- `lan.py`: LAN IP detection, mkcert, token, QR code.
- `recording.py`: profile loading, chunk sessions, rebuilding the video and
  checking hashes, remux/transcode.
- `regions.py`: fractional region templates and frame JPEGs.
- `static/`: `mobile.html`, `mobile.js`, `mobile.css`, `manifest.webmanifest`,
  icons, `stopwatch.html`.
- `recording_profile.json`
- `PHONE_APP.md`

### Add elsewhere

- `scripts/check_recording_timing.py`
- `tests/test_phone_app.py`

### Where things are stored

- Runtime state (certificate, token, templates): the git-ignored
  `phone_capture/.lan/` and `data/phone_app/`.
- Runs: `data/pilot_recordings/<id>/`, in the same layout as now, plus
  `recording_settings.json`.
- If a remux is needed, the raw file from the phone is kept as well.

## 5. Order and risk

**Order:** A (LAN mode) → C (native-camera fallback) → B (in-app recorder) →
timing check → D (regions) → E (analysis and result) → F (replay). One commit
per feature, with a plain-English summary after each.

**Risk:** the slow part is testing on the real phone (B and the timing check),
not the coding. If B's timing or Safari's camera behaviour misbehaves, work
stops and is reported. Feature C plus the existing Mac-only flow remain the
fallback for the fair. F (replay) is the first thing to drop if time runs short.

## 6. Baseline tests

Before any change, against the current working tree including the uncommitted
NS1 changes: `191 passed, 1 warning, 107 subtests passed in 149.60s`. The
warning was already there.

## What is needed to start

1. Commit or otherwise sort out the uncommitted changes listed in section 1.
2. Choose the starting branch (`main` or `ns1-series`; `ns1-series` recommended).
3. Reply "defaults OK", or give changes to section 3, items 1–5, 10 and 11.
