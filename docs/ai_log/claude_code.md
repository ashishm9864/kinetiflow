# Claude Code log

## 2026-11-10: park attempt 1, restart `ns1-series` from the addon zip

**1. State found (read-only).** `main` = `origin/main` = `bb4da40`. Nothing was
committed to `main` (its reflog was last touched on 2026-10-14). The previous
Claude Code session (5–6 Nov) made six commits on `ns1-series` on top of `main`.
It added the NS1 pre-registration draft unchanged, then edited it. It wrote
`src/ns1_series.py` (front detection, H2 helpers),
its own `scripts/make_ns1_runsheet.py` (blinding), `docs/PRIORS_PROVENANCE.md`,
three test files and a `.gitignore` block, and it put a header on the hCG
report. It never used `kinetiflow_ns1_addon.zip`. Uncommitted at the start:
a trailing blank line in `phone_capture/Start KinetiFlow.command`, written
2026-11-10 23:04 and not by a Claude session; the zip, staged; and the
untracked `KINETIFLOW RESEARCH PAPER IRIS 2026.pdf`.

**2. Attempt 1 saved.** `ns1-series` was renamed to `ns1-attempt-1`. The
launcher change was committed there as `7918c21` ("Claude Code attempt 1,
incomplete, kept for reference"). Not committed: the zip (as instructed) and
the PDF (0.46 MB, on disk since 13 Oct, so not attempt-1 work). Both are still
untracked in the working tree. There were no videos and no files over 10 MB.

**3. New `ns1-series`.** Branched from `main` (`bb4da40`). The zip was
unzipped at the repo root. None of its five files existed beforehand:

- `docs/PREREG_NS1_v1.md`, byte-identical to the draft attempt 1 started from
  (SHA-256 `412f06b8…0480805`)
- `scripts/analyze_ns1_series.py`
- `scripts/make_ns1_runsheet.py` (differs from the one attempt 1 wrote)
- `scripts/power_ns1_h2.py`
- `tests/test_ns1_series.py`

**4. Tests.** `.venv-review/bin/python -m pytest` (Python 3.12.14, pytest 9.1.1):
`183 passed, 1 warning in 82.02s`. That is 163 existing tests plus 20 in
`tests/test_ns1_series.py`. No import or path failures. The warning is the
existing torch `UserWarning` in `tests/test_aphynity.py:49`.

**5.** This log and the five unzipped files were committed on `ns1-series`.
The zip was not.

## 2026-11-10: bring over attempt 1's docs, not its code

- Deleted `docs/kinetiflow_ns1_addon.zip` (it was never committed).
- From `ns1-attempt-1`, copied unchanged: `docs/PRIORS_PROVENANCE.md` and the
  "SUPERSEDED" header on `docs/hCG_LFA_parameters_report.md`.
- `.gitignore` copied with its NS1 block. Two lines were added because the
  addon's `make_ns1_runsheet.py` writes the seed into `RANDOMISATION.txt` and
  each code's level into `manifest_template.csv`: `RANDOMISATION.txt` and
  `data/ns1/**/manifest_template.csv`. `KEY_operator_only.csv` was already
  covered by `*_operator_only.*`. Checked by running the script in a scratch
  repo: git would track only the reader sheets, the human-reads template and the
  dilution plan, and none of these holds the seed or a code-to-level mapping.
- `docs/PREREG_NS1_v1.md`: attempt 1's edits applied to the addon's version.
  Section 8 now names `detect_front` in `scripts/analyze_ns1_series.py`. The
  status line and Section 6 describe the addon run sheet (seed passed with
  `--seed`, files in `data/ns1/runsheet_stage*/`, seed and key committed only
  after the data manifest, check by rerunning with the same seed). There is no
  `operator_only/` folder and no `reveal` command. Checked that a rerun with the
  same seed reproduces the key and every fingerprint.
- Not brought over: `src/ns1_series.py`, attempt 1's run sheet, its tests.
- Mismatches still open. The prereg text is ahead of the addon code:
  - `detect_front` in `scripts/analyze_ns1_series.py` takes the highest peak
    within 300 s, not the first qualifying one (Section 8).
  - The H2 secondary analysis at blank mean + 3 SD and its blank false-call
    table are not implemented (Sections 3 and 9).
  - The example seed `20261102` in the run-sheet header is also the bootstrap
    `SEED` in `scripts/analyze_ns1_series.py`.
- Tests: `183 passed, 1 warning in 78.70s`.

## 2026-11-15: run-sheet blinding, first-peak front detection, H2 secondary

**Run sheet (`scripts/make_ns1_runsheet.py`).** The seed was written into
`RANDOMISATION.txt` twice, on the `seed:` line and again as `seed=` inside the
`settings:` line. Now:
- The seed is written only to `SEED_operator_only.json` (seed, settings, codes
  excluded from earlier stages). Git ignores it through `*_operator_only.*`.
- `RANDOMISATION.txt` holds the settings without the seed, fingerprints of the
  committable files (reader sheets, reads template, dilution plan) and a
  fingerprint of the seed file. It no longer fingerprints the key or the
  manifest template. The stage-2 key has only 12!/(3!)^4 = 369,600 possible
  orders, so its fingerprint could be matched by trying them all. The seed-file
  fingerprint pins the key down without that weakness.
- `--seed` is now optional. If it is left out, the script draws a 128-bit seed
  with `secrets`. A typed seed below 2^64 is refused, because a short seed
  (such as the example `20261102`) can be found by trial: regenerate the codes
  for each candidate until they match a reader sheet.
- New `--reveal RUNSHEET_DIR --data-manifest M --dest D`. It refuses to run
  unless the data manifest and `RANDOMISATION.txt` are committed and unchanged.
  It then regenerates every file from the seed, compares the copies, and writes
  `SEED_revealed.json` and `KEY_revealed.csv` to `D`. Anyone can then run
  `--verify RUNSHEET_DIR --revealed D`. The steps are in the script's docstring.
- Tests: the seed (decimal, hex and grouped forms) never appears in any output
  except `*_operator_only.*` or in printed output, for a typed seed and a
  drawn one, at stage 1 and stage 2. Git ignores the seed file, the key and the
  manifest template. A small typed seed is refused. A reveal round trip runs in
  a scratch git repo, and an edited key fails verification. Checked that the
  seed test fails when the seed is put back into `settings:`.
- Not changed, still open: `.gitignore` still ignores `RANDOMISATION.txt`, which
  is now meant to be committed. Prereg Section 6 still describes the old
  behaviour (seed in `RANDOMISATION.txt`, `--seed <seed>`, commit the key).

**Front detection (`detect_front` in `scripts/analyze_ns1_series.py`).** It
now takes the first local maximum within 300 s that lies at least 10 DN above
baseline, as prereg Section 8 says, not the highest point. A local maximum is
at least its left neighbour and higher than its right one. A trace still
rising at 300 s therefore has no front. New tests cover a synthetic
high-concentration trace (40 DN conjugate peak, binding to 120 DN within 300 s)
and a sub-threshold wiggle before the front. The old detector fails the first
test: it puts the peak at 298 s.

Old vs new on the 20 `KF-*` buffer analyses in `data/pilot_recordings`
(19 run IDs; KF-010 was analysed twice): 18 are identical (10 with a front,
8 with no front under both: 5 lack frames in the first 3 s and 3 have no peak).
Two differ:
- KF-009 (`review_recording_quality`): a narrow 24 DN bump at 13 s (one frame
  high, back to 2 DN two frames later) comes before the 81 DN front at 30 s.
  Front 27.8 s → 12.5 s.
- KF-020: a first hump peaks near 12 s, but frames at 11–16 s fail
  grey-reference screening, so the first usable local maximum is at 10 s
  (51 DN). The 85 DN peak is at 24 s. Front 19.1 s → 9.3 s.
So "in blanks the first peak is also the highest" does not hold for these two
recordings. The rule was implemented as asked. Whether to add a width or
gap condition is left to the team.

**H2 secondary (`analyze_ns1_series.py`).** New FROZEN constant
`H2_SECONDARY_K = 3.0`. Reader calls at blank mean + 3 SD (blanks judged
leave-one-out) are given in `reader_positive_3sd` in `runs.csv`. A McNemar
test against the 20-min human majority is reported with an unadjusted p,
marked `in_holm_family: false`. A false-calls-on-blanks table shows the reader
under both thresholds next to the human majority and each human reader at
15:30 and 19:30, in `results.json` and `report.md`. The limit-of-blank analysis
and `supported` are unchanged. On two synthetic studies, every primary result
is identical to the old script's.

**Sample volume (`--sample-ul`, prereg antigen budget).** Not changed. The
request left the volume blank. The default is still 60 µL, which gives the
prereg's 11.4 µg per stage-1 session.

Tests: `191 passed, 1 warning, 107 subtests passed in 150.33s`.

## 2026-11-19: application-time corrections to the pilot analyses

In 17 saved pilot analyses the application time had been added to the endpoint (and in 16 to the early window); corrected summaries were recomputed from the saved traces (videos deleted 18 Nov) with endpoint 1200 s and early window 60 s after application, originals untouched; see `docs/recheck_apptime/CORRECTIONS.md`, `docs/PAPER_ERRATA_2026-11-19.md` and `docs/DATA_PROVENANCE.md` (limit of blank 4.9 DN with KF-007, 2.2 DN without).

## 2026-11-21: app-auto (branch `app-auto` from `phone-app`)

The phone app now finds the cassettes, boxes and starts itself. `phone-app` is unchanged and
stays the fair backup.

- **Detection.** After preparation, `phone_capture/auto_detect.py` runs the automatic batch
  detector (`src/auto_batch_core.analyse_video`, copied unchanged from `auto-batch` with
  `src/auto_*.py`, `scripts/batch_regions.py` and `templates/`).
- **Check screen.** The phone shows the boxes, the start times and the detector notes with an OK
  button (`static/auto.js`).
- **Hand drawing.** Offered only when the detector is not sure:
  - region confidence below the batch's 0.3;
  - no cassette, boxes not placed, a template fallback, or a third cassette.

  "Set the start time by hand" appears when only the start is missing.
- **Provenance.** The Mac records `regions_from` per analysis.
- **Unchanged.** `analyze_recording`, the result screen and the disclaimer are as before. No
  forecasting model is wired in.
- **Tests.** `tests/test_app_auto.py` has 8 tests.
- **End-to-end check** through the phone HTTP API with KF 07, KF 51/52 and KF 05/06:
  - boxes and starts were identical to `auto_batch_out/results.csv`;
  - the app's `trace.csv` was byte-identical to the batch's for all 3 analysed cassettes;
  - KF 05/06 correctly asked for hand drawing (B confidence 0.15, no starts).
