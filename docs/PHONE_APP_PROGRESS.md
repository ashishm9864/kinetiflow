# Phone app: progress

Working brief: `docs/PHONE_APP_BRIEF.md`. If a session stops, read the brief, the
decisions below and this file, then carry on from "Next".

## Status

| Step | State | Commit | Notes |
|---|---|---|---|
| 1. Progress file | done | housekeeping commit | this file |
| 1. Git | done | `7fd0b6e` | NS1 changes were already committed with the brief's message; `phone-app` = `ns1-series` = `7fd0b6e` |
| 2. Application-time check | done; decisions applied | housekeeping commit | `docs/recheck_apptime/`, `docs/PAPER_ERRATA_2026-11-19.md`, `docs/DATA_PROVENANCE.md` |
| Housekeeping | in progress | — | brief moved to `docs/`, plan notes to `docs/ai_log/` |
| A. LAN mode + token | not started | — | |
| C. Native-camera path | not started | — | |
| D. Regions on the phone | not started | — | |
| E. Analysis and result | not started | — | |
| B. In-app recorder | not started | — | stop by the evening of 20 Nov if not passing |
| Timing check | not started | — | |
| F. Replay | not started | — | drop first if short on time |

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

## Next

- Housekeeping commit (tests first), then feature A.

## Waiting on you

- Nothing right now.
