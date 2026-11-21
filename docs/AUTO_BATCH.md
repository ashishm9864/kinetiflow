# Automatic batch analysis of phone recordings (pilot only)

One command analyses every new recording in a folder without typing regions,
start times or settings:

```sh
.venv-review/bin/python scripts/auto_batch.py recordings/   # from the repository folder
```

Subfolders are included (e.g. `recordings/RECO /ONE PLUS /`). Run it again
whenever new videos arrive: videos are recognised by their SHA-256, so only new
ones are analysed and their results are appended. Renaming or moving a video
does not make it "new"; an identical copy is skipped.

This is for pilot/test recordings. It does not use or change the pre-registered
NS1 study analysis (`scripts/analyze_ns1_series.py`, `docs/PREREG_NS1_v1.md`),
`src/pilot_analysis.py` or `src/data_pipeline.py`. Each cassette still goes
through the unchanged `analyze_recording()`.

## What you get (in `auto_batch_out/`)

| file | what it is |
|---|---|
| `results.csv` | one row per cassette: video, slot, setup, phone, sample, ng/mL, region method + confidence, start time, front times, clearing time, movement, test/control contrast at 2, 4, 6, 7, 10, 15 min, QC flags, exclusion reason |
| `check_sheet.html` | every cassette with its boxes on an early and a late frame and a small contrast-vs-time plot; problems first |
| `calibration_report.md`, `figures/*.png` | counts and every exclusion; blanks (PBS and PBS + BSA) with limit of blank per time point and per phone; NS1 dose response (Spearman, descriptive 4PL, hook check, lowest level above the blank limit, T/C); repeated levels; positive control; early detection; reader vs eye; orientation and box checks; limits. Every number under both grey rules with N (`src/auto_report.py`) |
| `samples_to_fill.csv` | one row per detected cassette of videos whose names do not say what was tested; fill it in and run again |
| `box_check.csv`, `pictures/*_boxcheck_*.jpg` | does each box sit on its line; which way the wells point in the picture; position of each cassette (see below) |
| `orientation_checked.csv` | which way round each video's cassettes sit on their holder or mat, checked by eye |
| `cassettes.jsonl`, `ledger.jsonl` | append-only master records (one line per cassette / per video) |
| `cassettes/<video>_<slot>_<sha>/` | the `analyze_recording` outputs: `trace.csv`, `summary.json`, `report.md` |
| `tracks/<sha>.csv` | per-second position, well and membrane signals for each cassette |
| `october_blanks.csv` | the October 2026 PBS + BSA blanks, recomputed from their saved traces (see below) |
| `MODEL_V2_RESULTS.md` | copy of the model v2 write-up (section 12 of the report points to it; a changed copy is kept as `MODEL_V2_RESULTS.before_<time>.md`) |
| `poster_figures/` | 300-dpi poster figures from `python scripts/poster_figures.py` (run it after a rebuild) |
| `runs/<run>/` | this run's copies of results, check sheet and report (earlier versions are never lost) |

`results.csv`, `check_sheet.html` and `calibration_report.md` are rebuilt from
the append-only records at the end of every run, so filling in
`samples_to_fill.csv` and running again updates them without re-analysing
anything (`--rebuild-only` skips even the folder scan).

## Sample information without typing

Logbook names are read automatically (rules from the team, 20 Nov 2026, in
`src/auto_logbook.py`). For example, `KF 31, 32 10K, 50K.MOV` means strip KF 31
(slot A, the upper cassette when the wells point right) at 10 000 ng/mL and
KF 32 (slot B) at 50 000 ng/mL. `K` = thousand ng/mL, and a plain number is
ng/mL (recombinant NS1 in PBS + 1% BSA, nominal). `PBS` and `PBS + BSA` are
blanks. `Positive Control (1to4, …)` is the Oscar NS1 positive control (the
kit's own) at 1 part in N (relative units). Names containing `discarded`, `not of use` or `wasted` get
status `discarded`. Line strength is never used to decide which strip is which.

`samples_to_fill.csv` has one row per detected cassette. It is matched to the
results by the video's SHA-256, so renames are fine. Its columns are:
`current_file, slot, strip, group, value, unit, status, series, recording_date,
phone, eye_15min, eye_20min, cassette_lot, thumbnail, name_notes, notes,
filled_from, video, video_sha256`. `series` comes from the recording date
(e.g. `NS1 pilot 2026-11`), so this series is never confused with the October
KF-0xx recordings. `eye_15min` and `eye_20min` (line / faint / no line) are
for the blinded eye readings. Once the team gives the strips read as "no line",
`python scripts/fill_eye_reads.py --no-line-15 "KF 35, KF 41" --no-line-20 "KF 35"`
marks those "no line" and every other NS1 cassette "line" (`--dry-run` first;
the previous sheet is kept as a dated copy), then `--rebuild-only` fills
section 7 of the report. New videos get their rows filled from the name when
they are first analysed. Anything that cannot be read is printed and left
blank, never guessed. To refill the whole sheet from the current names, run
`python scripts/fill_samples_from_names.py recordings/`. It keeps the previous
sheet as a dated copy and refuses if anything was typed by hand. Names like
`2026-11-20_A-buffer_B-NS1-1000ng.mov` are still understood too. A cassette with
status `discarded` or `empty_slot`, or without a group, stays in `results.csv`
with the reason but never enters the calibration numbers.

## The detectors in two sentences each

- **Which way the cassette points.** We slide a saved picture of one cassette
  over the frame at four quarter-turns and a few sizes; the turn that matches
  best tells us which way the sample wells point. A second picture of just the
  downstream half of the cassette is also tried, for cassettes whose well end
  is cut off by the frame edge. A third picture shows the cassette as it looks
  in the black two-slot box with the camera close; it is only used at the box's
  fixed size and only when it fits clearly better (by 0.2 in match score) than the other two, because without the well end it cannot tell which way round the cassette lies.
- **Setup (New or Old CAD).** Two cassettes side by side can only be the New CAD.
  Otherwise we compare the brightness and texture around the cassette (black
  printed holder vs sparkly grey mat) with one reference frame of each setup, on
  six frames spread through the video, and average the scores, so a dark or
  unusual ending (lamp off, phone picked up) cannot decide it alone.
- **Result window.** The dry membrane is the brightest strip inside the darker
  window recess. Starting from where the saved cassette picture says the window
  is, we look within ±45 px for the strip-sized band with the highest brightness;
  if the cassette moved between the first and last frames, the first frames are
  shifted to line up with the last ones before this and the next step.
- **Control line.** Along the strip we compare the first frames with the last
  ones and take the band that darkened most in the downstream part of the
  window, where the C line sits. We search only there because on strong
  positives the T line can end up darker than the C line.
- **Test line.** It sits at a fixed distance from the control line (81.9 px
  at template scale on New CAD cassettes where both lines were clearly
  visible), scaled to the cassette's size in the picture. Using a fixed
  distance gives buffer-only cassettes, which have no T line, the same placement.
- **Background and grey reference.** Background is clear membrane midway
  between the C and T positions. The grey reference is a patch of plain white
  cassette plastic just downstream of the window, which no liquid reaches.
- **Start time.** We watch the end of the membrane nearest the well; when it
  suddenly darkens and stays dark, liquid has arrived. We then look back up to
  60 s for the moment the well itself darkened in one lasting step (the liquid
  going in); a hovering pipette only makes the signal flicker, so it is ignored.
- **Front at the T and C lines.** This is the study's own `detect_front`
  (first-peak, half-maximum rule), applied to each line's contrast trace from
  the cassette's start. It is imported read-only.
- **Clearing time.** The purple front makes the clear membrane dip and then
  recover. The background has cleared when it has recovered 90 % of the dip and
  changes by less than 0.05 DN per second over 30 s; contrast is reported only
  after that.
- **Movement.** Every second we line up each cassette with its last frames
  (phase correlation) and record how far it has moved across and along the
  lines. A change of more than 2 px within 3 s that is still there 30 s later is
  a jump; after that, moving more than 2 px across the lines is a drift.
- **Uneven flow.** We compare the upper and lower thirds of the clear membrane
  between the lines in the last frame; a difference over 6 DN is flagged.

## Rules applied to every cassette

- Time points are means over accepted frames within ±5 s of 2, 4, 6, 7, 10 and
  15 min after that cassette's own start. A time point is empty (with the reason
  in `why_empty_<t>`) if the video ends first, the background has not cleared,
  too few frames pass grey screening, or the cassette moved. Nothing is
  extrapolated.
- No start found → flagged, no time points (never a silent guess).
- Movement counts only during the measurement period (5 s before the start to
  15 min + 5 s after it); flickers shorter than a few seconds are smoothed out
  (11-s median).
- Moved in one jump (> 2 px within 3 s and still there 30 s later) → regions
  are placed where the cassette sits after the jump and time points before the
  jump are empty.
- Slow drift → regions are placed where the cassette was at its start (or just
  after its jump); time points after it has moved more than 2 px across the
  lines from there are empty.
- Frames are screened by `analyze_recording` (grey reference within 3 DN of the
  first frame). The `*_all_frames` columns repeat each time point using every
  frame, still grey-normalised, so the effect of that screening is visible.
  They never replace the main columns.
- When no cassette is found at all, the saved `templates/newcad.json` /
  `oldcad.json` regions are used with `batch_regions.py`'s alignment; such rows
  have no start time and stay out of the calibration.

## Up to three cassettes, orientation, and boxes on their lines

A run may hold up to three cassettes (`MAX_CASSETTES = 3` in
`src/auto_batch_core.py`). Slots are A, B, C from top to bottom when the wells
point right, and names with three strips (`KF 66, 67, 68 1K, 2K, 3K`) pair the
same way. On 20 Nov no video had a third cassette; the counts were the same as
with two.

After the analysis, each cassette gets a box check (`src/auto_boxcheck.py`,
also run on its own with `python scripts/auto_box_check.py recordings/`):

- **Where placed.** On the last frames, where the detector found the cassette,
  with the boxes as placed. The darkest point across each line box (within
  ±15 px of its centre) finds the line. The line's centre is the middle of the
  run darker than half its depth. "On its line" means within 3 px of the box
  centre. A line shallower than 2.5 DN is "no visible line here" (a buffer's
  test line, for example).
- **As used.** At the latest reported time point, with the boxes exactly as
  used for that value (after any movement correction). A cassette with no
  reported value needs no second check.
- **Orientation and position.** `wells_point_in_picture` (right, down, left,
  up) comes from the control-to-test direction. `position_along_pct` and
  `position_across_pct` give the control line's distance from the picture
  centre in % of the cassette length. `offset_to_other_cassettes_pct` shows a
  cassette pushed further along its slot than its neighbour.
  `orientation_on_support` (from `orientation_checked.csv`) is the by-eye
  check of which way round the cassette sits on its holder or mat.

`results.csv` and the check sheet show all of these, with a picture of both
checks for each cassette. The check is append-only. Re-checking means moving
`box_check.csv` aside under a new name; the pictures get a new name each run.

## October 2026 blanks from saved traces

The October videos were deleted on 18 Nov, but each analysis under
`data/pilot_recordings/*/analysis/` kept `trace.csv` and `summary.json`.
`src/auto_october.py` recomputes each cassette's values at 4, 6, 7, 10, 15 and
20 min from those traces, counting time from the 19 Nov application-time
corrections (`data/_recheck_apptime/corrected_2026-11-19/`), with the same
clearing detection, ±5 s windows and both grey rules as the November
cassettes. There is no video, so the movement check cannot run. One value per
cassette (the latest named analysis); demonstration and software-test runs are
left out. The rows go to `october_blanks.csv` (series `Oct 2026`, strips
`Oct KF-0xx`) and into the report's blank limits (November, October, pooled).
They are not in `results.csv` and not in the model v2 test.

## Sending the results to the team

`python scripts/auto_bundle.py --name report_bundle_<date>.zip` zips results,
the sample sheet, the report with its figures, the check sheet with its
pictures, the box and orientation checks, each cassette's `summary.json` and
`trace.csv`, and `file_list.csv` (SHA-256, recording time, phone make/model,
current name) into `auto_batch_out/`. It never includes videos. Paths are made
relative to the repository. Every text file is checked for GPS-like content
before it goes in, and an existing zip is never overwritten.

## Correcting a setup label by eye

If the check sheet shows the wrong setup, add a row to
`auto_batch_out/setup_corrections.csv` (`video_sha256,file,setup,checked_by,reason`)
and run again. `setup` in `results.csv` then shows the checked label, the
automatic one stays in `setup_auto`, and `setup_checked_note` says who checked it
and why. Both setups use the same C-to-T distance, so no number changes.
On 20 Nov, KF 07, KF 37 and KF 65 (OnePlus, speckled mat) were corrected from
New CAD to Old CAD this way. The automatic label had looked only at the last
frames, which were dark. The several-frame vote now gives Old CAD for all three
and the right setup for every other video.

## Speed

Each video is decoded once at 1 Hz with the unchanged `data_pipeline.iter_frames`.
The greyscale frames are stored temporarily (~3.5 GB per 25-min video) and fed
to `analyze_recording` for both cassettes; the temporary copy is deleted
afterwards (`--keep-cache` keeps it). Videos run in parallel (`--jobs`, default
4). A 22-min 1080p video takes about 10–13 minutes of decoding when 4–5 run
together, so ~30 videos take roughly 1–1.5 hours.

## Files this uses

`templates/auto/cassette_canonical.png` (+ `_left.png`, `.json`): the cassette
pictures and their layout. `templates/auto/line_offsets.json`: the fixed C-to-T
distance and how it was measured. `templates/auto/setup_*.npy`: the setup
reference descriptors. `templates/newcad.json`, `templates/oldcad.json`:
fallback regions in `batch_regions.py` format.

## Checking it against hand marking

See `scripts/auto_batch_validate.py`: mark regions with
`scripts/batch_regions.py mark`, write the hand-read start times into a CSV,
and the script reports automatic minus manual in px, s and DN against fixed
tolerances (3 px, 3 s, 0.5 DN). Videos are matched to the automatic rows by
SHA-256, so use the files' current names.
