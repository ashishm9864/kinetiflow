# Model v2 on real phone traces: results (21 Nov 2026, updated the same day)

Branch `model-v2`. Exploratory pilot work; not a diagnostic, not pre-registered, and not part of
the IRIS paper's v1 simulation study. Code: `src/model_v2.py`, `scripts/model_v2_cv.py`. Numbers
(not in git), in `auto_batch_out/model_v2/`:
- `ns1_lebani/`: the current run, with NS1 constants for the binding rate (the tables below);
- `cv_summary.json`, `cv_predictions.csv`: the first run, with placeholder constants (kept;
  `placeholder_hcg_rates_rerun/` reproduces it exactly with the current code);
- `ns1_lebani_without_run9/`, `placeholder_hcg_rates_without_run9/`: the sensitivity check
  without run 9.

**Update, 21 Nov afternoon.** The first run's starting value and bounds for the binding rate k
were reasoned from "generic" on- and off-rates (1e5–1e6 per M per s, 1e-4 per s) that are the hCG
values in `src/priors.py`. They were replaced by NS1 values (Lebani et al. 2017; 38 kDa monomer)
and the test was run again. Results moved by at most 0.3 DN; both are shown below.

## The question

From a cassette's first 4 minutes (or first 6 minutes) after its start, can we forecast its
test-line contrast at 15 minutes? The forecast must come with an interval, and with a "retest"
flag when the interval is too wide to be useful.

## What model v2 is

After the background clears, the test line keeps darkening as antibody captures antigen. The
model uses the binding equation of the v1 model with a steady antigen supply, which gives a
curve that rises and levels off: contrast = plateau − amplitude × e^(−k·t). Three numbers are
fitted per cassette, using only frames after clearing and before the cut-off. The binding rate k
is k_on × NS1 concentration + k_off. Its allowed range comes from the Lebani 2017 SPR values for
8 anti-NS1 antibody–serotype pairs (k_on 7.5×10³ to 1.1×10⁵ per M per s, k_off 6.2×10⁻⁵ to
2.1×10⁻³ per s) over the pilot's levels (1 to 1,000,000 ng/mL at 38 kDa): about 6.2×10⁻⁵ to
2.9 per s, starting at 1.1×10⁻³ per s (geometric means at 1,000 ng/mL). In each fold k is pulled
towards the typical k of the *training* videos; with only 1–3 minutes of usable trace, that pull
is what makes the forecast possible.

## How it was tested

- **Leave one video out.** 28 cassettes from 18 videos have a 15-min value under the all-frames
  rule; 11 cassettes from 10 videos have one under the main grey-screening rule. Each video is
  held out in turn, with both its cassettes.
- **Nothing from the held-out video is used for fitting, thresholds or interval calibration.**
  - Its forecast sees only its own frames up to the cut-off. Its clearing time is detected again
    from those frames alone.
  - The pull on k comes from the training videos' full traces.
  - The interval width comes from forecasting each training video with the others (nested leave
    one out): split-conformal at 90%.
- **Fixed before the first run:**
  - cut-offs at 240 and 360 s;
  - retest when there is no forecast or the interval half-width is over 10 DN;
  - a 2 DN model-error floor in v2's spread. This was set after looking at six cassettes' fits,
    before any cross-validation.
- **Comparator.** The existing early-prefix persistence baseline (the mean of the last five early
  frames, held constant, as in `pilot_analysis.py`), on the same folds with the same interval
  method.
- **Extra comparator, added after the first run.** The same baseline put through a straight line
  learned on the training videos. It shows how much of v2's gain is just correcting the
  baseline's known tendency to read low.

## Results: all-frames rule (28 cassettes)

| | v2 | persistence baseline | baseline + straight line |
|---|---|---|---|
| **6 min:** cassettes forecast | 25 | 25 | 25 |
| mean absolute error (DN) | **3.3** | 8.2 | 4.9 |
| median absolute error (DN) | 3.3 | 8.5 | 5.2 |
| 90% interval coverage | 92% | 92% | 88% |
| median interval width (DN) | **14** | 32 | 16 |
| retest flags (of 28) | **6** | 28 | 3 |
| **4 min:** cassettes forecast | 19 | 24 | 24 |
| mean absolute error (DN) | 6.6 | 12.6 | 6.8 |
| median absolute error (DN) | 5.5 | 12.9 | 7.2 |
| 90% interval coverage | 95% | 92% | 92% |
| median interval width (DN) | 28 | 50 | 23 |
| retest flags (of 28) | 27 | 28 | 28 |

Same cassettes, head to head (cassettes both methods could forecast):

- **6 min.** v2 beats the persistence baseline on 21 of 25 cassettes (MAE 3.3 vs 8.2; Wilcoxon
  p < 0.001). It beats the straight-line baseline on 17 of 25 (3.3 vs 4.9; p = 0.02).
- **4 min.** v2 beats the persistence baseline on 15 of 19 (6.6 vs 13.9; p = 0.003). It is **not
  clearly better** than the straight-line baseline (12 of 19; 6.6 vs 7.3; p = 0.47).

## Old and new constants for k, side by side (all frames)

Only v2 changes; the baselines do not use k.

| | placeholder constants (first run) | NS1 constants (current) |
|---|---|---|
| k start / bounds (per s) | 2×10⁻³ / 5×10⁻⁵ to 5×10⁻² | 1.1×10⁻³ / 6.2×10⁻⁵ to 2.9 |
| cassettes with an identified k for the prior | 26 | 25 |
| **6 min:** MAE / median AE (DN) | 3.31 / 3.27 | 3.30 / 3.27 |
| coverage / median width (DN) | 92% / 14.1 | 92% / 14.2 |
| retest flags | 6 | 6 |
| vs baseline / vs straight line (paired) | 21/25, p < 0.001 / 17/25, p = 0.022 | 21/25, p < 0.001 / 17/25, p = 0.019 |
| **4 min:** MAE / median AE (DN) | 6.26 / 5.46 | 6.59 / 5.46 |
| coverage / median width (DN) | 95% / 27.7 | 95% / 27.7 |
| retest flags | 26 | 27 |
| vs baseline / vs straight line (paired) | 15/19, p = 0.002 / 12/19, p = 0.29 | 15/19, p = 0.003 / 12/19, p = 0.47 |
| main rule, 6 min / 4 min MAE (DN) | 2.85 / 4.71 | 2.83 / 4.69 |

The 6-min result is unchanged. At 4 min the error is slightly larger with the NS1 constants and
one more forecast is flagged; neither changes the conclusion.

## Sensitivity check: without run 9 (KF 56, 57, 58)

Chosen after seeing the data, and **not an exclusion**: pipette tips were reused (rinsed) on
20 Nov, and KF 57 and KF 58 read far above other cassettes at similar levels. KF 56 has no 15-min
value, so 2 cassettes and 1 video leave the test. Neither KF 57 nor KF 58 could be forecast (too
few frames after clearing before the cut-off), so they only counted as retest flags and as
training data.

| all frames, NS1 constants | with run 9 (28 cassettes / 18 videos) | without run 9 (26 / 17) |
|---|---|---|
| **6 min:** v2 MAE / coverage / retest flags | 3.30 / 92% / 6 | 3.28 / 92% / 4 |
| baseline MAE / retest flags | 8.21 / 28 | 8.21 / 26 |
| v2 vs baseline (paired) | 21/25, p < 0.001 | 21/25, p < 0.001 |
| v2 vs straight line (paired) | 17/25, p = 0.019 | 17/25, p = 0.020 |
| **4 min:** v2 MAE / coverage / retest flags | 6.59 / 95% / 27 | 6.52 / 95% / 24 |
| v2 vs baseline (paired) | 15/19, p = 0.003 | 14/19, p = 0.004 |
| v2 vs straight line (paired) | 12/19, p = 0.47 | 12/19, p = 0.47 |

Run 9 does not drive any model v2 result.

## No hCG numbers in model v2

Checked on 21 Nov. `src/model_v2.py` and `scripts/model_v2_cv.py` import nothing from
`src/priors.py` or the v1 model and contain no hCG constant (no 37,000 molecular weight, no mIU
conversion, no D_HCG, no hCG rate constant). The only link was indirect: the first run's starting
value and bounds for k were reasoned from on/off rates equal to `priors.py`'s hCG values. They are
now the NS1 values above. The molecular weight in `model_v2.py` is NS1's 38 kDa (monomer, from the
certificate).

## Results: main rule (11 cassettes)

On the 8 cassettes both methods could forecast, v2's errors are smaller too: MAE 2.9 vs 7.1 DN
at 6 min (v2 better on 6 of 8) and 4.7 vs 12.6 at 4 min (4 of 8). Neither difference is
statistically clear. With 10 videos, each fold has fewer than nine calibration scores. A 90%
conformal interval then cannot be calibrated,
so **every forecast under the main rule gets a retest flag**, for v2 and for the baseline alike.

## In plain words

- **At 6 minutes, v2 beats the existing baseline on these folds.** Its error is about 40% of the
  baseline's, its intervals are less than half as wide at the same coverage, and it flags 6
  cassettes for retest where the baseline flags all 28. Part of the gain is only correcting the
  baseline's tendency to read low: a straight-line fix of the baseline gets about two-thirds of
  the way. v2 still does better than that fix (p = 0.02).
- **At 4 minutes, v2 is not useful yet.** Nine of 28 cassettes cannot be forecast at all: seven
  because the background has not cleared by 4 min, two with too few frames after clearing. Almost
  every forecast that can be made has an interval too wide to trust (27 retest flags). On error
  alone, v2 does not beat the simple straight-line fix.
- Of the six 6-min retest flags, three come from too few frames after clearing before 6 min
  (KF 14, 57 and 58: a late clearing, or a jump of the cassette). The other three (KF 19, 23, 38)
  have intervals wider than ±10 DN.
- Two of 25 targets fell outside v2's 6-min interval: KF 35 (2 ng/mL; v2 said 9.2, true 1.6) and
  KF 61 (300 ng/mL; v2 said 11.2, true 18.7). Both are mid-rise cassettes, where the curve's
  bend is hardest to see early.

## Limits

- Only 28 cassettes from 18 videos (11 under the main rule). 25 of the 28 are iPhone / New CAD,
  so the OnePlus / Old CAD setup is hardly tested; most OnePlus cassettes drift before 15 min and
  have no target.
- One kit lot. Concentrations are nominal. The target is the reader's own 15-min contrast, not a
  concentration, so these results say nothing about detection limits.
- The regions were placed from each full video (the detector looks at the last frames). A
  real-time app would place them from early frames, with some extra error.
- The forecast target is a single 10-s mean; two-thirds of the targets use the all-frames rule.
- The model is the binding part of the physics only; flow and depletion cannot be seen in a few
  minutes of trace. k's range comes from free-solution SPR rates (Lebani 2017); capture on a strip
  is also limited by transport, which the training-video prior absorbs.
- The October 2026 blanks (saved traces) are not part of this test.
- One comparator (the straight-line baseline) was added after seeing the first results; it is
  reported because it changes how the 4-min result reads.
