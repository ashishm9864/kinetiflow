# KinetiFlow phone recording pilot

Use the iPhone's native Camera app to record the test. Transfer the original MOV/MP4 to a Mac and analyze it there. The Mac performs all processing; no Python installation, web camera permission or special recording app is required on the phone.

This workflow measures **optical development and recording quality**. It does not diagnose a disease, estimate antigen concentration, verify clinical sensitivity/specificity, or apply the old hCG-trained model to another assay. A paper microfluidic chemical demonstration is a separate analytical system; it does not demonstrate infectious-disease detection.

## Open the local interface

On the prepared Mac, double-click **Start KinetiFlow.command** in this folder. Leave its terminal window open. The interface is at `http://127.0.0.1:8765`. If the browser opens before the server is ready, reload the page.

Fallback, from the KinetiFlow project folder:

```sh
.venv-review/bin/python phone_capture/server.py
```

The tested environment is `.venv-review`, using Python 3.12. The phone-analysis code needs NumPy, Pandas, SciPy and OpenCV; the browser server uses Python's standard library. PyTorch is required for the older model code, but the phone pilot does not load it. `phone_capture/requirements.txt` records the four direct dependency versions tested here. Preserve that file with the source when sharing the project.

On another Mac with Python 3.12, create the same environment name and install the phone-only dependencies from the project folder:

```sh
python3.12 -m venv .venv-review
.venv-review/bin/python -m pip install -r phone_capture/requirements.txt
```

Then use the launcher or server command above. This installs the phone workflow; the older scientific-model tests need the full project requirements as well.

AirDrop the **original recording** to the Mac, then choose it in the interface. Avoid a messaging app's compressed export, editing, trimming, filters or a converted time-lapse. The interface accepts MOV, MP4, M4V and AVI files up to 4 GiB. Keep originals outside the analysis output directory as your source record.

After analysis, download **Complete run (.zip)** to keep the trace, summary and report in one uniquely named folder. Unzip it before batch analysis. Individual downloads are available too, but keep `trace.csv` and `summary.json` together without browser-added filename suffixes. The server also automatically saves the original and results under `data/pilot_recordings`; each reanalysis has a separate folder. The ZIP does not contain the original video, so retain that separately.

An optional trusted local-network mode is:

```sh
.venv-review/bin/python phone_capture/server.py --host 0.0.0.0
```

Open `http://<Mac-local-IP>:8765` on the same trusted Wi-Fi to upload a phone file. Processing still occurs on the Mac. The server is an unauthenticated research utility: use this mode only on a trusted private network, stop it after the session, and do not expose it on the internet. Local Mac upload is the default and avoids network setup.

## Check the physical camera view first

The printed enclosure was designed for a Raspberry Pi HQ camera. Its assembled CAD does **not** establish that an iPhone can see the assay correctly. Before collecting any study data, obtain a clear stationary image showing the test/reaction zone, the control/reference zone, adjacent uncolored membrane and a physical grey patch in the same illuminated plane.

If the closed hood blocks that view, use a supervised removable/open viewing arrangement with a fixed phone support and the same lighting geometry for every run. Do not hold the phone by hand, shift the cassette, or change distance partway through a recording. Make a short optics-only recording first, check that neither the grey patch nor membrane is clipped to white/black, and verify that focus, line widths and position stay stable. The current software assumes fixed regions; it does not track a moving cassette or repair perspective changes.

Use an ordinary, continuous real-time video at a manageable resolution, such as 1080p/30 fps. Prefer a compatible non-HDR recording if the native camera offers that setting. Fix exposure/focus as far as the camera permits, keep the same lens and zoom, and use steady enclosed illumination. Grey normalization cannot undo changing autofocus, HDR/local tone mapping or automatic exposure processing. Do not use slow motion or time-lapse: their playback times are not the reaction's elapsed time.

## Record and analyze one run

1. Record a run code, exact product/assay, lot, date, coded reference identity and measured temperature/humidity where available. Use only the reference materials and protocol approved by the supervising teacher; this workflow is intended for the nonhuman analytical pilot.
2. Set the endpoint and early-observation window **before** collecting the run. The endpoint must come from the chosen assay's instructions or the approved chemical-demonstration protocol. It is configurable; the old 900-second model setting is not automatically appropriate.
3. Start recording before the marked application/reaction start. Record that event's time in the original video. Continue at least five seconds beyond the selected endpoint so its symmetric measurement window is observed; a little extra recording margin is useful.
4. AirDrop the original file to the Mac. Upload it in the local interface and mark four non-overlapping rectangles: test/reaction zone, control/reference zone, nearby clear membrane background, and grey patch. Mark line interiors tightly and consistently. Regions use decoded video pixels, not phone-screen coordinates.
5. Enter the application-start time in **video seconds**. Endpoint and early-window values are **seconds after that marked start**. Sampling defaults to at most one frame per second and retains actual decoder timestamps. Nominal-FPS fallback is explicitly flagged when necessary.
6. Leave the optional control threshold empty until a compatible optical threshold has been established and prespecified. A dark-looking control line alone does not establish assay validity. For a paper chemical platform, select/record `platform = paper_microfluidic_chemical`; the second zone is an unreacted reference region, not a biological control line, and no T/C ratio is reported.
7. Analyze, download the trace CSV, JSON summary and Markdown report, and inspect the quality flags. Keep rejected observations and unsuccessful runs. A short, shifted, poorly illuminated or incomplete recording is useful failure evidence; do not replace it with simulated data.

The code reports background-minus-zone contrast in camera digital numbers, with grey normalization. The legacy `I_raw` column remains for compatibility, but is the mean test-region brightness, **not** the new line contrast. Do not mix these scales in a dataset. Darker colored lines usually have lower region brightness and higher positive background-subtracted contrast.

## What the report means

- **Observed endpoint:** mean of accepted raw contrast observations in the configured endpoint ±5-second window. Insufficient coverage produces no endpoint result.
- **Early-prefix persistence baseline:** mean of the last five accepted early observations, held constant as an endpoint estimate. It is fixed, uses no future samples or fitted model, and is compared with the later observed endpoint only when both windows are complete. It is a comparator for future research, not an approved early test result.
- **Recording checks:** grey-reference drift, delayed first usable observation, large gaps within windows, decoder-timing fallback, ROI clipping and any supplied optical control threshold. Default maximum accepted-frame gap is `max(2 seconds, 1.5 / sampling Hz)` and is recorded in the policy. Sparse observations at window edges do not establish complete coverage. Decoder-FPS fallback requires recording review.
- **Clipping:** for decoded 8-bit video, the fraction of grayscale pixels at or below 5 DN or at or above 250 DN is measured in all four required regions. At least 5% clipped pixels in a relevant window suppresses its quantitative endpoint or early-prefix estimate. This check does not establish absence of clipping in individual color channels or raw sensor data. Inspect motion and focus manually in the original video; automated tracking is not implemented.
- **T/C ratio:** omitted without a prespecified control threshold, omitted when control contrast is below that threshold, and always omitted for the chemical reference-zone platform.
- **Provenance:** source hash, software hashes frozen when the analysis modules were imported, runtime versions, written-trace hash, region coordinates, time origin, policy and run metadata. Restart the server after source edits so execution and software version agree. The CSV retains rejected frames with reasons. Original timestamps are never replaced with a fake uniform reaction clock.

Compare independently coded runs, repeated blank/reference levels and recording conditions offline. Keep a separate development/calibration group and an untouched evaluation group before fitting any predictor or choosing signal thresholds. One recording is not a diagnostic-performance dataset. Do not silently reuse a model trained on another assay or on simulations.

## Command-line alternative

The local interface is the easier operator workflow. For a scripted run, this command opens four region selectors and then writes an auditable report:

```sh
.venv-review/bin/python src/pilot_analysis.py /absolute/path/original.mov \
  --pick-rois --endpoint-s 900 --early-window-s 60 \
  --reaction-start-s 12 --output-dir /absolute/path/new-run-folder
```

The times above are **format examples**, not a recommended endpoint for every assay. Supply the actual prespecified times and video start mark. Reusing an existing output folder containing run artifacts raises an error instead of overwriting it. Optional `--metadata-json` accepts a JSON object; for a chemical-paper run include `"platform": "paper_microfluidic_chemical"`.

The extraction-only CLI also streams a real video. Simulated extraction is now explicit:

```sh
.venv-review/bin/python src/data_pipeline.py --demo --no-plot --output-csv /absolute/path/demo.csv
```

A missing or mistyped real recording path now fails and does not generate simulated output.

## Verification and remaining checks

Focused tests cover streamed fixture-video analysis, original nonuniform timing, retained rejected observations, missing-input failure, early-prefix causality, incomplete windows, control/chemical-reference interpretation and output provenance. The codec fixture is not an iPhone recording. Before the first full run, transfer a short original iPhone MOV and verify decoding, orientation, times, region placement and report export on the actual Mac. A real 15–20-minute phone recording and physical enclosure optics still require a smoke test; no clinical or real-assay performance is asserted by the software tests.
