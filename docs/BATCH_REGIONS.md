# Batch analysis with saved regions

Use this when many recordings share the same holder setup. Instead of drawing four boxes on every video, you draw them once per setup, and the script reuses them for every recording.

Files: `scripts/batch_regions.py` and `tests/test_batch_regions.py`. The per-cassette analysis is unchanged: each cassette still goes through `analyze_recording()` in `src/pilot_analysis.py`.

## 1. Mark each setup once

Pick one good video per setup: one from the new CAD (fixed spots) and one from the old CAD. Choose a time when the lines are visible, for example 600 s.

```sh
.venv-review/bin/python scripts/batch_regions.py mark /path/newcad_example.mov --name newcad --slots A B --at-s 600
.venv-review/bin/python scripts/batch_regions.py mark /path/oldcad_example.mov --name oldcad --slots A --at-s 600
```

For each cassette you draw four boxes: test, control, background (clear membrane) and grey patch. Drag a box, then press Enter. If both cassettes share one grey patch or background, press C on that prompt for cassette B to reuse cassette A's box.

On a buffer-only cassette there is no test line, so draw the test box where the T line would be (the "T" mark on the cassette).

This saves `templates/newcad.json` and `templates/newcad_regions.png`. Open the PNG to check the boxes.

If the phone was placed differently between old-CAD sessions, make one template per session (`oldcad_s1`, `oldcad_s2`).

## 2. Build the manifest

Put all recordings in one folder (originals, not WhatsApp copies) and run:

```sh
.venv-review/bin/python scripts/batch_regions.py init /path/recordings --manifest manifest.csv
```

This writes one row per cassette and fills in the best-matching template. Open it in Numbers or Excel and:

- check the `template` column (a `match_score` below about 0.3 is suspicious)
- delete rows for empty slots
- fill `reaction_start_s`: the video time, in seconds, when the sample went into the well. If you leave it blank, 0 is used and the row is flagged
- fill `sample` (for example "buffer" or "NS1") and `known_ng_ml` if known
- leave `endpoint_s` blank to use 900 s (15 min), or type a different value for one row

Save it as CSV again.

## 3. Run everything

```sh
.venv-review/bin/python scripts/batch_regions.py run manifest.csv --out-dir results_batch1 --jobs 2
```

The script measures how far the phone or holder moved compared with the template and shifts the boxes to match (up to 60 px). Every frame of every video is decoded, so long videos take a few minutes each. Start the run and leave it going.

Outputs in `results_batch1/`:

- `check_sheet.html`: every cassette with its boxes drawn on the first frame and on a late frame. Problems are listed first. Scroll through it and check that every box sits on its line.
- `results.csv`: one row per cassette, with endpoint test and control contrast, frame counts, warnings and the shift applied.
- one folder per cassette with `trace.csv`, `summary.json` and `report.md`, the same as a single run.

A row with `needs_review = YES` means the phone moved too far, or the match was too weak, so the boxes were not shifted. Look at its picture. If it really is a different setup, mark a new template for it and re-run that row in a new output folder.

## Blinding

For the pre-registered NS1 study, the person marking templates and checking the sheet must not see the concentration key. Leave `known_ng_ml` empty until the reveal step. Test recordings outside the study are not affected.
