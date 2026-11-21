# Application-time recheck

Why this exists: in 17 saved pilot analyses the application time had been added to the
endpoint and early-window settings, although the code counts both from application
(`reaction_start_s` is in video seconds and `t = video time − reaction_start_s`,
`src/data_pipeline.py`). For example, application at 10 s with endpoint 1210 s puts the
"20-minute" window at 20:05–20:15 after application.

| File | What it is |
|---|---|
| [`CORRECTIONS.md`](CORRECTIONS.md) | For each run: old and new settings and values, and the reason. Pilot blank numbers after correction. |
| [`recheck_apptime.py`](recheck_apptime.py) | Script that produced the corrected summaries and `CORRECTIONS.md`. Reads saved files only. |
| `../PAPER_ERRATA_2026-11-19.md` | Resulting corrections to the 13 Oct paper. |
| `../DATA_PROVENANCE.md` | Why the source videos are no longer available. |

Local result folders (in `data/_recheck_apptime/`, git-ignored like all of `data/`):

| Folder | Made | What it is |
|---|---|---|
| `KF-0xx-<upload>-<job>/` (10 folders) | 18 Nov, 21:54–21:57 | An earlier session re-ran these analyses **from the video** with endpoint 1200 s and early window 60 s. Eight finished; KF-010 and KF-021 are empty because their videos were deleted while it ran. |
| `from_saved_traces_2026-11-18/` | 18 Nov | Step 2 check: the 17 summaries recomputed from saved traces (application time removed once from both settings). Superseded by the next folder. |
| `corrected_2026-11-19/` | 19 Nov | **The corrected summaries.** Every cassette analysis brought to endpoint 1200 s, early window 60 s. |
| `CORRECTIONS.md` | 19 Nov | Same as the copy here. |

## Why recomputing from the saved trace equals re-running the video

`trace.csv` is the per-second record of the four regions. It depends on the video, the
regions, the application time, the sampling rate and the grey-drift limit, and none of these
change. The endpoint and early-window settings are used only afterwards, by
`summarize_trace()` in `src/pilot_analysis.py`. Two checks confirm this:

1. Feeding each saved trace back into `summarize_trace()` with its **original** settings
   reproduces every original `summary.json` exactly (apart from the provenance block).
2. For the eight runs re-analysed from the video on 18 Nov with the corrected settings
   (KF-013 to KF-020), the new `trace.csv` is byte-identical to the original one, and the
   summary equals the one recomputed from the saved trace.

## KF-007: what might explain a test contrast of −6.63 DN

Observations only; nothing was changed because of them.

- **Lighting moved right after the first frame.** The grey reference was 4.3–7.7 DN away from
  its first-frame value during the first minute and only fell below the 3 DN limit about
  7 minutes after application. So 492 of 1,212 sampled frames were rejected, and the first
  accepted frame is at 437 s. No other full recording had any rejected frames. The grey
  normalisation changes the contrast by only about 2% (5 DN in 240), so this cannot by itself
  turn the sign.
- **The test region is lighter than the background box for the whole run.** The test contrast
  falls to about −16.5 DN in minute 1 and climbs slowly to −6.6 DN at 20 minutes. The control
  line behaves normally (trough at the front, then +5 to +11 DN, settling near 8 DN). A background box that
  holds colour which clears slowly (a streak or uneven flow), or a test box sitting partly on
  something whiter than membrane, would both look like this.
- **Weak front at the test box.** With accepted frames only, front detection cannot run (none
  before 437 s). Using all frames, the first front peak is 10.5 DN and the highest point in the
  first minute is 42 DN, against 72–89 DN in KF-004, KF-006 and KF-008.
- **No clipping** in any region (max 0.3% in the grey patch), and all timestamps came from the
  video decoder.
- **Region placement cannot be checked by eye**: the video was deleted and no frame image was
  saved. The boxes have similar sizes to KF-006's, except a taller background box (55 px
  against 41–46 px), whose bottom edge is 6 px above the test box.
