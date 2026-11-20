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
| `calibration_report.md` | blank (buffer-only) mean, SD and limit of blank per time point, pooled and per phone; contrast vs ng/mL; what was excluded and why |
| `samples_to_fill.csv` | one row per detected cassette of videos whose names do not say what was tested; fill it in and run again |
| `cassettes.jsonl`, `ledger.jsonl` | append-only master records (one line per cassette / per video) |
| `cassettes/<video>_<slot>_<sha>/` | the `analyze_recording` outputs: `trace.csv`, `summary.json`, `report.md` |
| `tracks/<sha>.csv` | per-second position, well and membrane signals for each cassette |
| `runs/<run>/` | this run's copies of results, check sheet and report (earlier versions are never lost) |

`results.csv`, `check_sheet.html` and `calibration_report.md` are rebuilt from
the append-only records at the end of every run, so filling in
`samples_to_fill.csv` and running again updates them without re-analysing
anything (`--rebuild-only` skips even the folder scan).

## Sample information without typing

Name videos like `2026-11-20_A-buffer_B-NS1-1000ng.mov` (single cassette:
`2026-11-20_A-buffer.mov`; `A-empty` or `A-discarded` are understood). For
other names, fill in `samples_to_fill.csv`: `sample`, `ng_per_ml`, `status`
(`use`, `discarded` or `empty_slot`), `cassette_lot`, `notes`. Rows are only
ever appended, never changed, so your entries are safe. A cassette with status
`discarded` or `empty_slot`, or without a sample, stays in `results.csv` with
the reason but never enters the calibration numbers. The `notes` column starts
with the file's path; if the file name says `discarded`, `not of use` or
`wasted`, `status` is pre-filled as `discarded` (change it if that is wrong).
Names such as `KF 16, 17 PBS + BSA` are not turned into samples automatically:
which cassette is A and which is B, and the units of `100K`, must come from you.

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
