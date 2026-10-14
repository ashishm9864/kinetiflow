# Offline batch analysis of the iodate paper pilot

This helper turns recorded optical summaries into a transparent calibration and held-out evaluation. It fits one prespecified straight line to the **calibration devices only**:

`endpoint contrast (DN) = intercept + slope × prepared iodate level (mg/L as-I)`

It freezes that line, converts each usable evaluation endpoint back to a level, and reports RMSE, MAE and signed bias. Evaluation labels and challenge outcomes never fit or select the curve. This chemical pilot supplies no disease diagnosis, clinical accuracy claim, neural-model validation or conformal guarantee.

## Freeze the design before recording

- Calibration: 24 separate devices, three each at **0, 2, 5, 10, 20, 40, 60 and 100 mg/L as-I**.
- Evaluation: eight separate devices, two each at **1, 3.5, 15 and 50 mg/L as-I**. Keep their concentration key separate from recording and ROI selection. Release it for scoring after the calibration procedure is fixed.
- Challenge: list intentionally perturbed devices separately, with their actual prepared levels and handling notes. They do not fit the line and their metrics remain separate from nominal evaluation.
- The current paper protocol uses a **20 s early prefix and 60 s endpoint**, with the endpoint averaged over **55–65 s**. Record sufficiently beyond 65 s for the endpoint window to be complete. Set these values before acquisition. The helper accepts another explicitly prespecified common early/endpoint policy; it does not silently impose a 60 s early prefix.

The level means **iodate expressed as the mass of iodine in the prepared liquid**. It is neither mg/L potassium iodate nor iodine content of salt. Use the recipe and controls in the experiment protocol; this script does not correct a concentration prepared using the wrong conversion.

Every device needs its own recording. Reanalyzing one recording with several rectangles does not create several devices. Multiple videos can still share preparation, day and operator effects; retain those metadata and do not call the device count an independent clinical sample size.

## Collect and inspect the per-run files

Use the phone pilot workflow in `paper_microfluidic_chemical` mode. For each physical device, retain the original video, `trace.csv`, `summary.json`, notes and any failed recording. The helper needs each summary and its neighbouring trace CSV; keep them together.

The summary must contain the explicit background-minus-test normalized contrast definition, its signal polarity, a trace checksum and the original-video checksum. Older summaries lacking these fields need fresh analysis of the retained video. The batch requires compatible platform, unit, signal direction, endpoint, early prefix, extraction rate and QC policy. It verifies the trace checksum against the summary and copies the original-video fingerprint; it does **not** reread every potentially large original video to verify that fingerprint.

Only summaries marked `ready_for_optical_pilot_comparison`, with both observation windows complete, enter either calibration or performance metrics. Incomplete, unreadable and QC-review recordings remain listed with reasons. The chemical reference zone is not treated as a biological control. Review original videos for movement and ROI position before final comparisons; automatic brightness checks cannot establish chemical validity.

## Write an explicit CSV manifest

Required columns are `summary_json,run_id,role,known_level,unit`. Paths can be absolute or relative to the manifest. Run IDs must match their summaries and be unique. The accepted roles are `calibration`, `evaluation` and `challenge`. Use the exact unit `mg/L as-I` on every row.

```csv
summary_json,run_id,role,known_level,unit
recordings/C0-A/summary.json,C0-A,calibration,0,mg/L as-I
recordings/C2-A/summary.json,C2-A,calibration,2,mg/L as-I
recordings/C5-A/summary.json,C5-A,calibration,5,mg/L as-I
recordings/E1-A/summary.json,E1-A,evaluation,1,mg/L as-I
recordings/E3.5-A/summary.json,E3.5-A,evaluation,3.5,mg/L as-I
recordings/X20-A/summary.json,X20-A,challenge,20,mg/L as-I
```

This is a format example, **not the complete 24 + 8 manifest**. Add every planned device and every challenge or failed attempt with an available summary path. If an analysis failed before writing a summary, keep its row and source/run notes; the missing summary is reported as an exclusion. Do not silently replace excluded devices or remove those rows from the final manifest.

## Run once on the Mac

From the project directory:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-review/bin/python scripts/analyze_pilot_batch.py data/pilot_manifest.csv --output-dir results/pilot_batch_001
```

This reads the per-run analyses; it does not train a neural model or modify them. Choose a new output folder when rerunning. Existing batch artifacts are protected from overwriting.

Outputs:

- `batch_summary.json`: the frozen fit, fit-device IDs, complete common policy, every run, per-role metrics, counts and provenance.
- `batch_runs.csv`: every listed device, exclusions, original/summary/trace fingerprints, inverse estimates and errors.
- `batch_report.md`: a concise table suitable for inspection, with all exclusions and limits.

Duplicate original-video hashes anywhere in the manifest reject the batch, including repetitions across calibration and evaluation. Mixed compatible-looking but different endpoint, signal-direction or acquisition policies also reject pooling. An incompatible or damaged individual summary is explicitly excluded and counted. If too few usable calibration devices remain, outputs still record every run and explain that calibration is unavailable; the command exits with a nonzero status.

## Interpret the numbers carefully

The inverse RMSE/MAE has unit **mg/L as-I**. Calibration error describes the fitted devices; held-out evaluation error is the useful estimate of performance for the tested conditions. Challenge error answers a separate robustness question. The helper does not enforce the planned 24/8 counts so partial collection can be inspected; check the reported listed/usable/excluded counts against the frozen plan before claiming a completed study.

The early comparator is the mean of the last five accepted observations within the **prespecified early window**, held constant as an endpoint estimate. Its endpoint error has unit **DN**, and it uses only complete usable recordings. It never reads the later endpoint to form that early estimate. The report gives the average observed endpoint contrast alongside the average prefix estimate. This is a simple persistence comparator, not a validated early chemical result.

Do not clamp negative or out-of-range inverse estimates: these are retained to expose failures. Inspect calibration residuals and replicate spread. A visibly nonlinear or saturated response can invalidate the prespecified straight line. Report that result; choosing a replacement curve using the same evaluation labels requires a new held-out evaluation set.

No confidence interval, limit of detection, universal microfluidic support, independent day/lot generalization or medical diagnostic conclusion follows automatically from this small pilot.
