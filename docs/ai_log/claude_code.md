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

## 2026-11-20: automatic batch analysis of pilot recordings (`auto-batch`)

**Safety first.** Tag `ns1-study-safe-2026-11-20` at `7fd0b6e`. A one-line
phone-app change in `docs/PILOT_BATCH.md` was stashed (`stash@{0}`), not
dropped. `recordings/`, `auto_batch_out/` and `phone_capture/.lan/` were added
to `.git/info/exclude`. Branch `auto-batch` was made from `ns1-series`, and every
video was made read-only (`chmod a-w`; newly added ones too). Nothing was
committed. `src/pilot_analysis.py`, `src/data_pipeline.py`,
`scripts/analyze_ns1_series.py` and `docs/PREREG_NS1_v1.md` are unchanged
against the tag.

**What was added (all new files).** `scripts/auto_batch.py` (one command,
incremental by SHA-256, parallel), with `src/auto_frames.py`,
`src/auto_regions.py`, `src/auto_signals.py`, `src/auto_sources.py`,
`src/auto_outputs.py`, `src/auto_batch_core.py`,
`scripts/auto_batch_validate.py`, `templates/auto/*`, `templates/newcad.json`,
`templates/oldcad.json`, `docs/AUTO_BATCH.md` and `tests/test_auto_batch.py`.
`scripts/batch_regions.py`, its test and its doc were copied in unchanged from
the team's incoming folder and serve as the fallback.

**How the study code is reused.** Each video is decoded once at 1 Hz with
the unchanged `data_pipeline.iter_frames`. Each cassette then goes through the
unchanged `pilot_analysis.analyze_recording`, which receives those same frames
(`iter_frames` patched only for that call). A test checks that `trace.csv` and
its provenance hashes are byte-identical to a direct call. `detect_front` is
imported read-only from `scripts/analyze_ns1_series.py`.

**Decisions and findings.**
- Regions come from template matching, not typed coordinates. Three cassette
  pictures are used:
  - the full cassette (IMG_7911);
  - its downstream half, for wells outside the frame (VID20261120101053);
  - the cassette in the black two-slot box, added on 20 Nov after the first
    box videos (`KF 51, 52 100K`) were missed.

  The box picture has no well end, so on its own it cannot tell which way
  round a cassette lies. It is limited to scales 0.9–1.1 and must beat the
  other two pictures by 0.2 in match score.
- The test line sits at a fixed 81.9 template px from the control line. This
  is the median of 7 New CAD cassettes with both lines visible; the Old CAD
  measurements (n=2 at the time, 77.6–79.9) were not used.
- Before the window and control-line search, the first frames are lined up
  with the last ones for each cassette. Several cassettes moved 15–110 px
  between the start and end of a video (e.g. KF 8 & 9 A: −73 px; PBS 01, 02:
  −111 px along), and the early-minus-late comparison failed for them.
- The existing 3 DN grey-reference screening was kept. On the iPhone videos
  the white plastic brightens by 3–7 DN while the purple front passes
  (auto-exposure), so many frames are rejected and many time points are
  empty. This is reported, not tuned. The `*_all_frames` columns are a
  labelled sensitivity version only.
- `KF 020.mp4` (now `KF 20 Positive Control ( discarded) .mp4`) is a complete,
  properly finalised 4.2 s OnePlus clip. It is not the 224 MB recording that
  the 13 Oct KF-020 analysis used, so it is the wrong file, not a cut-short one.

**First full run (20 Nov, 22:20 IST): 42 videos, 61 cassettes.** The
recordings were renamed and moved into `recordings/RECO /` (and
`RECO /ONE PLUS /`) during the day. Videos are identified by SHA-256, so
renames do not trigger re-analysis. `results.csv` gains a `current_file`
column, and a file renamed while a run is in progress is retried on the
next run.

| Measure | Result |
|---|---|
| Start time found | 53 of 61 cassettes (well 28, membrane 25) |
| Contrast values (main rule) at 2 / 4 / 6 / 7 / 10 / 15 min | 0 / 11 / 16 / 15 / 14 / 11 |
| Same, labelled all-frames sensitivity | 0 / 16 / 28 / 28 / 27 / 29 |

- **2 min:** the background had not cleared yet for any cassette.
- **15 min:** empty because of grey screening (18), movement (18), no start
  (7), the video ending (3), and clearing (2).
- **Movement:** 18 of 61 cassettes lose their 15-min value under the
  movement rule; 13 of these are OnePlus/Old CAD.
- **Grey screening:** frames rejected per cassette, median 65 % on the
  iPhone vs 6 % on the OnePlus.
- **C-to-T, measured** (T line clearly visible; template px): New CAD median
  80.2 (n=23), Old CAD 81.4 (n=10). The analysis uses 81.9, which was fixed
  before this run; this is reported, not changed.
- **Slot order:** in 15 of 17 two-cassette videos, B (lower, wells right)
  received its sample first. This matches the file name
  `KF 16, 17 … (sol. added to K17 first)` if A = the first number.
- **IMG_7856 (now `KF 01, 02 - PBS.MOV`):** the plastic grey reference of
  cassette A reaches 252 DN, fully clipped in some frames. It is therefore not
  below 250 DN throughout.

Tests after the last change: `209 passed, 1 warning, 107 subtests passed in
113.31s` (193 before plus 16 new in `tests/test_auto_batch.py`). Nothing
committed.

**Team decisions (20 Nov, evening) and changes before the first commit**

- **Kept unchanged by the team's decision:** the grey screening (3 DN against
  the first frame; all-frames values stay a labelled secondary check), the
  movement rule as applied, and the C-to-T distance of 81.9 px.
- **Setup labels.** KF 07, KF 37 and KF 65 (OnePlus, speckled mat) had been
  labelled New CAD. The classifier had looked only at the last frames, which
  were dark in all three. It now averages the scores over six frames spread
  through the video. On all 40 videos longer than 20 s this gives Old CAD for
  every OnePlus video and New CAD for every iPhone video, which agrees with the
  frames viewed by eye. The three existing rows were corrected through the new
  `auto_batch_out/setup_corrections.csv`; the automatic label is kept in
  `setup_auto`. Both setups use the same C-to-T distance, so no number changes.
- **Validation script.** It now matches hand-marked videos to automatic rows by
  SHA-256, because the files were renamed after the automatic run.
- **Correction to the KF 020 note above.** The 4.2-s file (now
  `KF 20 Positive Control ( discarded) .mp4`, recorded 17 Nov) is strip 20 of
  the November series, a discarded positive control. It is not the October
  KF-020 buffer recording from the paper. The two series are kept apart by a
  `series` column from the recording date.
- Tests at commit time: `211 passed, 1 warning, 107 subtests passed`
  (2 new in `tests/test_auto_batch.py`).

**After the commit (bd0b83f), not yet committed: samples from the file names**

- `src/auto_logbook.py` reads the team's logbook names (rules above), and
  `scripts/fill_samples_from_names.py` fills `samples_to_fill.csv` with them.
  The previous sheet was kept as
  `samples_to_fill.before_names_20261120_232607.csv` (same MD5 as before).
- The sheet now has strip, group, value, unit, series and recording date,
  plus empty `eye_15min` / `eye_20min` columns. It is matched by SHA-256, and
  appends use the file's own header, so older sheets cannot be misaligned.
- Result for 61 detected cassettes: all 59 strip numbers in the names were
  read without a problem. `YYY NOT OF USE` and `wasted` have no strip number
  and are discarded. KF 64 (10K) is named, but no cassette was detected in
  slot B. Strips 10–13 and 27–28 have no video.
- Slot rule: no strip numbers are visible on the cassettes in the frames
  checked. KF 16/17 agrees independently: the pipette is at the lower
  cassette (B) first, matching "sol. added to K17 first".
- No results or report rebuilt yet; that waits for the team's OK.

**21 Nov: additions to Step 2 (committed with the samples-from-names work)**

- **Third cassette.** `find_cassettes(max_cassettes=3)` was run on all 42
  videos. No third cassette was found, and every count matched the
  two-cassette run. The batch now allows three (slot C), and names with three
  strips parse the same way (tests added).
- **Orientation.** Every cassette sits the same way round on its support (the
  holder's recess, or the dark wall on the mat, is downstream). This was
  checked by eye on the frames and recorded in `orientation_checked.csv`.
  Differences in the picture come from how the phone was turned. KF 65's
  "wells up" is a detector error; its regions were not placed.
- **Box check.** `src/auto_boxcheck.py` checks each box on the last frames
  and at the latest reported time point. The first version used the darkest
  pixel as the line centre, which reads strong lines 4–6 px upstream because
  lines are darkest at their upstream edge. It was replaced by the
  half-depth centre. The second version checked cassettes with no reported
  value at a time when their boxes did not apply. Both earlier CSVs were kept
  as `box_check.v1_*.csv`, `v2_*` and `v3_*`. Pictures from those runs were
  overwritten; they are regenerated from the videos. Pictures now get a new
  name per run.
- **Finding, not acted on.** At the latest reported time point, 6 of 25
  cassettes with a visible test line have their test box 3.5–5 px from the
  line centre (KF 18, 31, 41, 42, 59, 61). Their measured C-to-T is 4–5 px
  shorter than 81.9 × scale. A rough estimate from the frames: centring the box
  would raise the test contrast by about 10–23% for these cassettes. The team
  decided to keep 81.9 px, so nothing was changed; this is reported for a
  decision.

**21 Nov: Step 3, the calibration report**

- `src/auto_report.py` writes `calibration_report.md` and five figures
  (dose response at 15 and 10 min, blank spread, positive control, example
  traces). Every number is given under both grey rules, with N. The 20-min
  reader value and early detection are computed from each `trace.csv` the same
  way as the reported time points (a test checks they match). No value in
  `results.csv` changes.
- What it shows, briefly. Under the main rule no PBS + BSA limit of blank can
  be computed (N ≤ 2). Under the all-frames rule it is 2.26 DN at 15 min
  (N = 3). The NS1 dose response is clearly rising (Spearman rho 0.69–0.88)
  but not monotonic, and a 4PL fit sits at its slope bound (step-like).
  Round 2 low levels (KF 57, 58) read far darker than Round 1. No repeated
  pair has values in both cassettes. Nothing above 100K ng/mL has a value,
  because those cassettes drift, so the hook cannot be checked.
- The iPhone exposure finding (local light at each cassette, not automatic
  exposure) is in the report. The one-off scripts are now in
  `scripts/checks/`, with no absolute paths.

**21 Nov: Step 4, the bundle**

- `scripts/auto_bundle.py` made `auto_batch_out/report_bundle_2026-11-20.zip`
  (10.2 MB, 309 files: report, 5 figures, check sheet with 177 pictures,
  results, sample sheet, box/orientation/setup checks, 59 cassettes'
  `summary.json` + `trace.csv`, `file_list.csv`, README). It contains no
  videos and no location data (checked by pattern), and no absolute home
  paths.

**21 Nov: Step 6, model v2 on real traces (branch `model-v2`)**

- `src/model_v2.py`: the binding equation with a steady antigen supply, fitted
  after clearing as plateau − amplitude × e^(−k·t). k starts from a generic NS1
  range (38 kDa); in each fold it is pulled towards the training videos'
  typical k. `scripts/model_v2_cv.py` runs leave-one-video-out with nested
  conformal intervals. Nothing from the held-out video is used for fitting,
  thresholds or intervals; its clearing is re-detected from its prefix alone.
- Fixed before the first run: cut-offs 240/360 s, retest above ±10 DN, and a
  2 DN spread floor (set after looking at six cassettes' fits, before any
  cross-validation). The straight-line baseline was added after the first run
  and is labelled so.
- Result (all frames, 28 cassettes / 18 videos). At 6 min, v2 MAE is 3.3 DN vs
  8.2 for the persistence baseline and 4.9 for the straight-line baseline,
  with 92% coverage, a 14 DN median width and 6 retest flags. At 4 min, v2 is
  not useful: 26 retest flags, and it is no better than the straight-line
  baseline. The main rule (11 cassettes) is too small to calibrate intervals.
  Details in `MODEL_V2_RESULTS.md`.

**21 Nov: app button, labels, October blanks, sensitivity, NS1 constants, poster figures**

- Branch `app-auto`: a "Boxes wrong? Draw by hand" button on the automatic
  boxes screen opens the hand-drawing screen (team decision).
- Positive control relabelled "Oscar NS1 positive control" in the logbook
  rules, `samples_to_fill.csv` (old copy kept), results, report and figures.
- October blanks recomputed from saved traces (`src/auto_october.py`): 19
  cassettes, 7 with a 15-min value; the others are short clips. Blank limits
  for November, October and pooled; the report's lowest-level-above-limit and
  early detection now use the pooled limit (4.12 DN at 15 min, all frames).
- Sensitivity without run 9 (KF 56–58, tips reused): Spearman and model v2,
  labelled as chosen after seeing the data; nothing excluded.
- Model v2 contained no hCG constant, but its k start and bounds had been
  reasoned from on/off rates equal to `priors.py`'s hCG values. Replaced by
  Lebani 2017 NS1 ranges with 38 kDa; the old and new runs are side by side in
  `MODEL_V2_RESULTS.md` (6-min MAE 3.31 → 3.30 DN; 4-min 6.26 → 6.59).
- `scripts/fill_eye_reads.py` is ready for the blinded eye reads (not yet
  given). `scripts/poster_figures.py` draws 300-dpi poster figures in the
  team's palette.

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
