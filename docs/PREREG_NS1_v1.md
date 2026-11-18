# KinetiFlow: analytical validation with recombinant dengue NS1 (pre-registration v1)

**Status.** Frozen at commit `________` (write the hash here after committing). This file, `scripts/analyze_ns1_series.py`, `scripts/make_ns1_runsheet.py` and `scripts/power_ns1_h2.py` are committed and pushed **before the first study cassette is run**. The run-sheet files that hold the seed and the key stay with the operator until data collection ends (Section 6). Only the three-cassette reactivity check in Section 5 may come earlier, and it is excluded from every analysis. After that, nothing in this file changes; every change goes into the amendment log (Section 12) with its date and the reason, before the data it affects are analysed.

**Authors.** ________ and ________ (KinetiFlow team). Supervisor: ________.

## 1. Purpose

Until now the reader has only seen buffer blanks and the forecaster has only seen simulated assays. This study is the first time the reader measures the analyte the kit is designed to detect. It is an analytical study of one reader with one commercial kit. It does not estimate clinical sensitivity or specificity, and no human or patient material is used.

## 2. Relation to the earlier simulation study

The simulation study used frozen kinetic priors taken from the hCG lateral-flow literature (`docs/hCG_LFA_parameters_report.md`) and an hCG-like concentration range of 0–13.4 ng/mL, with a separate hook simulator at 1,000–30,000 ng/mL. Circulating dengue NS1 spans a different range: from several ng/mL to several µg/mL, peaking at 50 µg/mL in one patient (Alcon et al., J Clin Microbiol 2002;40:376–381), with up to 15 µg/mL in secondary DENV-2 infections (Young et al., J Clin Microbiol 2000;38:1053–1057). In dengue, concentrations that the simulation treated as the hook region are therefore clinically ordinary. This study measures the kit's real dose-response across the clinical range. It does not apply the hCG-trained forecaster to real recordings. Any such use would be a new amendment, labelled exploratory.

## 3. Questions and pre-specified hypotheses

All quantities below are computed by `scripts/analyze_ns1_series.py`. Its FROZEN block holds every constant named here.

**H1. Dose-response.** The reader's 15-minute test-line contrast rises with NS1 concentration over the non-hook levels (one-sided Spearman test). A four-parameter logistic (4PL) curve is fitted to the non-hook levels for description and for converting the limit of detection to ng/mL.

**H2. Reader vs unaided human reading (headline).** On cassettes containing NS1, the reader's 15-minute call (contrast above the limit of blank) detects NS1 more often than the majority call of three blinded human readers at 20 minutes, where any visible line, however faint, counts as positive. The test is a two-sided McNemar exact test on paired calls, with ties among readers resolved as positive. Ties resolved this way and the extra five minutes given to the humans are both deliberately conservative against our hypothesis. H2 is called supported only if three conditions all hold. The Holm-adjusted p-value must be below 0.05. Reader-only detections must outnumber human-only detections. The reader's false calls on blank cassettes, each judged against a limit of blank computed without that cassette, must be consistent with the nominal 5% (one-sided exact binomial p ≥ 0.05). If H2 is not supported we will say so, including if the humans do better.

**H2, secondary analysis (outside the Holm family).** The H2 comparison is repeated with the reader's threshold at the blank mean + 3 SD instead of the limit of blank, again judging each blank cassette against a threshold computed without it. Its p-value is reported unadjusted and cannot by itself support H2; the limit-of-blank analysis above stays primary. For both thresholds we report, side by side, the reader's false calls on blank cassettes and the human false calls on the same blanks (a "faint" or "clear" read of a blank), for each human reader and for the majority, at 15:30 and 19:30.

**H3. Time to call (descriptive).** For each cassette we report the earliest time after the conjugate front at which the test line stays above the blank envelope (mean + 3 SD of the blank cassettes at the same front-aligned time, SD floored at 0.5 DN) for 10 s continuously. Blank cassettes are checked against an envelope built without themselves. The first 30 s after the front are ignored. We report call times by level, how many blanks were called, and how many early calls disagree with the reader's own 15-minute call. We will claim an early answer at a level only if at least two of its three stage-1 cassettes are called before 15 minutes, no blank is called, and no early call disagrees with a 15-minute call.

**H4. Hook effect and its kinetic signature.** A hook is declared present if the mean contrast at the highest level is below the highest level-mean by more than the limit of detection (in DN), with a one-sided Welch test p < 0.05 (Holm-adjusted together with H1 and H2). Hook-region levels are all levels above the peak. Secondary and exploratory: the kinetic fraction κ is the blank-subtracted contrast 120 s after the front divided by the blank-subtracted 15-minute contrast, computed for cassettes above the limit of detection. We test whether κ rises with concentration (Spearman), and, if a hook is present, report the AUROC of κ for hook-region cassettes against lower-level positives with an equal or lower endpoint. If no hook appears up to 50 µg/mL, we will report that this kit showed no hook in the clinical range.

**Exploratory, not confirmatory.** These analyses are a leave-one-block-out forecast of the 15-minute contrast from the early front-aligned signal (persistence vs a linear calibration, with cross-conformal 90% intervals), kappa sensitivity at 60, 180 and 300 s, per-reader detection, and the 15-minute human read.

## 4. Materials (fill in before committing)

| Item | Details |
|---|---|
| NS1 cassettes | Brand ________, lot ________, expiry ________ (one lot for the whole study) |
| Sample volume | ________ µL, as stated in the kit insert |
| Kit's claimed detection limit | ________ (from the insert, if stated) |
| Recombinant NS1 | Supplier ________, cat. ________, lot ________, serotype ________, expression system ________, stock ________ mg/mL (supplier's figure), storage ________ |
| Diluent | PBS pH 7.4 + 1% (w/v) BSA, one batch for the whole study |
| Consumables | Low-protein-binding tubes; calibrated P10/P20, P200 and P1000 pipettes |
| Environment | Thermometer/hygrometer read at every run |
| Reader | Phone make and model ________, operating system and version ________, camera app ________; 1080p 30 fps, HDR off, exposure/focus locked, no zoom change; same enclosure, tray and LED lighting as the blank runs |

Antigen choice: prefer NS1 expressed in mammalian or insect cells, supplied as a native-like oligomer and stated by the supplier to work in ELISA or lateral flow. The kit's antibodies were raised against secreted, glycosylated NS1, and *E. coli*-expressed NS1 can react weakly with some kits. Choose a serotype the kit insert claims to detect. On arrival, split the stock into single-use aliquots and store them as the datasheet says, avoiding repeated freeze-thaw.

## 5. Design
x 
**Ladder.** The NS1 levels are 0 (diluent only), 1, 3, 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000 and 50,000 ng/mL. The top level matches the highest reported patient value. If the kit insert states a detection limit, at least two non-zero levels must lie below it; adjust the low end before committing.

**Reactivity check (before committing).** Run three cassettes outside the study: one blank, one at 1,000 ng/mL and one at 50,000 ng/mL, analysed with the phone pilot. This only confirms that the kit recognises this antigen and that the pipeline handles a visible test line and the top of the ladder. The three cassettes are reported in the paper but never pooled with study data. The design is not changed in response, except that the study does not start if the 1,000 ng/mL cassette shows no test line (then a different antigen is ordered and the change is logged). The 50,000 ng/mL cassette is not a pass/fail criterion.

**Stage 1.** Three sessions, one block each. Every session tests each non-zero level once and the blank three times, giving 14 cassettes per session and 42 in total. Each session uses its own randomised order and its own freshly prepared dilution chain. The run sheet comes from `scripts/make_ns1_runsheet.py`, with a random seed that only the operator holds until all data are collected (Section 6).

**Stage 2.** After stage 1, run `python scripts/analyze_ns1_series.py <manifest> --stage2-only`. The rule uses the reader's stage-1 calls only, never the human reads. It returns three consecutive ladder levels centred on the lowest level at which the reader detected every cassette. One further session tests those three levels three times each, plus three blanks: 12 cassettes, in a new random order with new cassette codes. The stage-2 dilution chain omits the 50,000 ng/mL tube.

**Sample size.** The total is 54 cassettes. `scripts/power_ns1_h2.py` simulated whole studies in which the reader really is more sensitive than people. Stage 1 alone met the H2 rule in only 15–39% of simulated studies when humans see a line half the time at 3–4 DN above the blank; adding stage 2 raised this to 79–96%. When humans were as sensitive as the reader (50% at 1 DN), the rule claimed a reader advantage in at most 3% of simulated studies. If cassettes and antigen allow, stage 2 may use five replicates instead of three; that choice must be logged in Section 12 before stage 2 starts.

**Antigen budget.** About 11.4 µg is drawn from a 1 mg/mL stock per stage-1 session and about 5.4 µg for stage 2, so roughly 40 µg plus dead volume in total. The reactivity check's 50,000 ng/mL cassette adds 0.05 µg per µL of sample volume (5 µg at 100 µL), plus dead volume. Order 100 µg. Fifty micrograms leaves no margin for a spill or a repeat.

## 6. Blinding and randomisation

Teammate A (the operator) prepares and applies the samples. Teammate B marks the regions of interest from code-named videos without access to the key. Three human readers from outside the team read each cassette alone, see only the cassette codes, and never see the phone, the tubes, the key or each other's sheets. The operator never speaks to the readers: cassettes reach them without comment, any instruction they need is on a written card, and any breach is recorded in Section 12.

The operator makes each stage's run sheet with `scripts/make_ns1_runsheet.py --seed <seed> --out-dir data/ns1/runsheet_stage1` (stage 2: `data/ns1/runsheet_stage2`, with the options in the script's header). The seed is a random number that the operator chooses and keeps private until all data are collected. It is not one of the example seeds in the script's header or the `SEED` constant in `scripts/analyze_ns1_series.py`. The script writes the concentration key `KEY_operator_only.csv`, `manifest_template.csv`, the dilution plan, one sheet per reader, `human_reads_template.csv` and `RANDOMISATION.txt`, which holds the seed, the generation settings and the SHA-256 fingerprint of every other file. Git ignores the key, the manifest template (it lists each code's level) and `RANDOMISATION.txt`, so they stay with the operator. The reader sheets and the human-reads template show cassette codes only.

**Reveal, after data collection.** When the last cassette is analysed, every trace and summary is listed with its SHA-256 in a data manifest, which is committed first. Only then does the operator commit each stage's `KEY_operator_only.csv` and `RANDOMISATION.txt`. Anyone can then rerun `scripts/make_ns1_runsheet.py` with the committed seed and settings and confirm that it reproduces the key and the fingerprints. The concentration key is joined to the data only when the analysis script runs. Any earlier unblinding, deliberate or accidental, is recorded in Section 12 with what was revealed and to whom.

## 7. Bench procedure for each cassette

1. Equilibrate the cassette pouch to room temperature. Open it just before use and write the cassette code on the housing, outside the reading window.
2. Fix the phone in the enclosure with the settings in Section 4. Start recording at least 10 s before applying the sample.
3. Apply the volume stated in the insert in one smooth dispense into the sample well, saying the code aloud so the moment of application can be marked in the video.
4. Do not touch the phone, tray or cassette until the recording has run at least 15 min 15 s past application. Then stop recording.
5. Give the cassette to the readers. Each reads at 15:30 (±30 s) and 19:30 (±30 s) after application, under the bench light, at arm's length, looking for no more than 10 s, and writes "no line", "faint", "clear" or "invalid" (no control line).
6. Note the temperature, humidity and anything unusual (a bubble, a spill, a moved cassette) in the notebook at the time it happens.
7. Analyse the original video with the phone pilot: endpoint 900 s, early window 60 s, 1 Hz sampling, grey-drift limit 3 DN, run_id equal to the cassette code, with kit lot, NS1 lot, session, temperature and humidity in the metadata.
8. Dispose of the cassette, tips and tubes according to the laboratory's rules.

Two cassettes may be filmed together only if both are applied within 10 s of each other and the tray stays closed until both have passed 15 min 15 s. The endpoint is placed at 15 minutes rather than 20 for three reasons. It matches the start of the kit's reading window and the simulation's 900 s target. It lets the human readers read the same cassette inside the kit's window. And it is conservative, because the people get five more minutes of development than the reader.

## 8. Measurement, validity and inclusion rules

Every rule here is implemented in `scripts/analyze_ns1_series.py`.

**Primary and sensitivity sets.** The primary analysis uses only recordings whose pilot status is `ready_for_optical_pilot_comparison`. A sensitivity analysis also includes recordings whose early and endpoint windows are complete but which carry other quality flags, provided their timestamps did not fall back to nominal frame rate. Frames rejected by grey-reference screening, or with at least 5% clipped pixels in any region, are never used.

**Invalid tests.** A test is invalid, counted and reported, but left out of the analytical metrics, in either of two cases:

- No conjugate front reaches the test line within 300 s. The front counts as arrived at the first local maximum of the contrast within 300 s of application that lies at least 10 DN above the contrast's median over the first 3 s; the front time is the half-maximum crossing on the rise to that peak. The first such peak is used, not the highest, because at high NS1 the bound signal can exceed the conjugate peak within 300 s (`detect_front` in `scripts/analyze_ns1_series.py`).
- At least two of the three human readers mark it invalid at 20 minutes.

**No replacements.** Excluded cassettes are never replaced. The one exception is a failure before the sample touches the cassette, such as the camera not recording. That cassette is then rerun with a new code and the event is logged.

**Concentration uncertainty.** All ng/mL values rest on the supplier's stock concentration. The uncertainty of that figure is reported as a limitation.

## 9. Statistical analysis (frozen)

**Limits of blank and detection.** The limit of blank (LoB) is the mean plus 1.645 SD of the blank-cassette contrasts. The limit of detection (LoD, in DN) is the LoB plus 1.645 times the pooled SD of the two lowest non-zero levels whose mean exceeds the LoB (Armbruster & Pry, Clin Biochem Rev 2008;29:S49–S52). The LoD in ng/mL is found by inverting the 4PL fit. Both limits are preliminary: they rest on 9 stage-1 blank cassettes (12 with stage 2), a few cassettes per low level and one kit lot, whereas Armbruster & Pry recommend 60 replicates to establish a LoB or LoD and 20 to verify one. They describe this reader with this lot in this study, not the kit. Confidence intervals come from 1,000 bootstrap resamples of cassettes within each level, with the hook classification held fixed. We also report the lowest level at which every cassette was detected, separately for the reader, the human majority and any human reader, counting only levels from which every higher non-hook level was also fully detected.

**Multiplicity.** H1, H2 and H4 form one family with Holm's correction at 0.05. The secondary H2 analysis (blank mean + 3 SD) is not in the family. H3 is descriptive, and everything listed as exploratory is reported without confirmatory claims. Agreement between the human readers is reported as Fleiss' κ.

**Reporting.** All analyses are run once on the complete data, writing to a new output folder that the script refuses to overwrite.

## 10. What we will report whatever the outcome

We will report every cassette, including failures and exclusions with their reasons; every hypothesis, including those not supported; both inclusion sets; the stage-2 levels chosen by the rule; and the limitations: buffer instead of serum, one kit lot, one phone, a small number of cassettes per level, and the stock-concentration uncertainty. If people read as well as or better than the reader, that is the result.

## 11. Safety, ethics and approvals

The study uses a purified recombinant protein in buffer: no pathogens, no human or animal participants, no human-derived samples. Work is done under the supervisor's oversight with gloves, a lab coat and eye protection, and waste is handled under the laboratory's rules. Before the first run, the team will confirm with the IRIS organisers and their supervisor whether any further form or approval is needed, and will file that confirmation with this protocol.

## 12. Amendment log

| Date | Change | Reason | Made before which data |
|---|---|---|---|
| | | | |
