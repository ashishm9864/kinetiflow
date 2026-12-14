# KinetiFlow

KinetiFlow reads lateral-flow test cassettes from phone video. Instead of looking at a strip once
at the end, it measures how the test line darkens second by second, checks whether the recording
is good enough to trust, and tries to forecast the final reading from the first few minutes.

It was built for the IRIS National Fair 2026 around Dengue NS1 rapid tests. It is a research
prototype: it does not diagnose disease or estimate antigen concentration, and the forecasting
models have only been validated on simulated data and a small pilot.

## What's in the repository

| Part | What it does |
|---|---|
| **Video analysis** (`src/data_pipeline.py`, `src/pilot_analysis.py`) | Streams a video, measures background-subtracted test and control line contrast over time against a grey reference patch, and writes `trace.csv`, `summary.json` and `report.md` with recording-quality checks (exposure drift, dropped frames, timestamps). |
| **Phone app** (`phone_capture/`) | A local web server on the Mac. A phone on the same Wi-Fi scans a QR code, uploads a video recorded with its own camera app, checks the automatically placed boxes, and sees the result. Nothing leaves the local network. |
| **Automatic batch** (`scripts/auto_batch.py`, `src/auto_*.py`) | Finds up to two cassettes per video, places the four measurement boxes and detects when the liquid reached the sample well, then runs the same analysis for every new video in a folder. Produces a results table, a visual check sheet and a calibration report. |
| **Model v2** (`src/model_v2.py`, `scripts/model_v2_cv.py`) | A three-parameter binding model, `y(t) = c − A·e^(−k·t)`, fitted to the first 4–6 minutes of a real trace to forecast the 15-minute value, with a split-conformal interval and a "retest" flag. Tested by leaving one video out at a time. |
| **Research model v1** (`src/mechanistic_ode.py`, `src/train.py`, `src/evaluate.py`, …) | A physics-guided latent ODE (Washburn wicking plus surface binding) and a matched TCN baseline, trained on a synthetic simulator, with grouped splits and conformal intervals. |
| **Ambient logging** (`scripts/sht40_logger.py`, `phone_capture/ambient.py`) | Logs temperature and humidity from an SHT40 sensor on an ESP32 over USB and attaches each run's readings to its analysis. |

## Setup

Tested with Python 3.12 on macOS. The phone app and launchers use macOS tools (`caffeinate`,
`avconvert`); the analysis code itself is plain Python.

```sh
git clone https://github.com/ashishm9864/kinetiflow.git
cd kinetiflow
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` covers everything, including PyTorch for the research models. If you only need
the video analysis and phone app, `phone_capture/requirements.txt` is enough (no PyTorch).
`requirements-lock.txt` pins the exact versions that the test suite passed with.

Optional: `ffmpeg` on `PATH` (repackages videos OpenCV can't read), and `mkcert` if you want the
phone app over HTTPS.

## Running it

**Analyse one video in the browser (Mac only):**

```sh
.venv/bin/python phone_capture/server.py --open
```

Open `http://127.0.0.1:8765`, upload the original MOV/MP4, mark the test line, control line,
membrane background and grey patch, enter the application time, and download the result ZIP.
Or double-click `phone_capture/Start KinetiFlow.command`.

**Use the phone app:** put the Mac and phone on the same Wi-Fi (the phone's hotspot works), then

```sh
.venv/bin/python phone_capture/server.py --lan --http --open
```

and scan the QR code shown on the Mac. `phone_capture/Start KinetiFlow Phone.command` does the
same and also starts the sensor logger. Full guide: [phone_capture/PHONE_APP.md](phone_capture/PHONE_APP.md).

**Analyse a folder of recordings automatically:**

```sh
.venv/bin/python scripts/auto_batch.py path/to/recordings/
```

Results go to `auto_batch_out/`. Videos are recognised by their SHA-256, so re-running only
processes new ones. See [docs/AUTO_BATCH.md](docs/AUTO_BATCH.md).

**Research models on synthetic data:**

```sh
.venv/bin/python src/synthetic.py     # regenerate data/synthetic/traces.pt (already included)
.venv/bin/python src/evaluate.py      # train and score all models with conformal intervals
.venv/bin/python src/nested.py hybrid_base tcn_base --repeats 0   # nested grouped cross-validation
```

Outputs go to `checkpoints/` and `results/`, which aren't versioned.

## Tests

```sh
.venv/bin/python -m pytest -q
```

The full suite takes about 20 minutes, mostly in the model-training tests.

## How it works

**Measuring the line.** Each frame is converted to greyscale and the mean of each box is taken.
Test and control contrast are the background box minus the line box, scaled by the grey reference,
so a darker line gives a larger number (in digital numbers, DN). The grey reference also tracks
exposure: frames where it drifts by more than a set amount (3 DN by default) are flagged, and the
batch report gives every number both with and without them. All times are counted from the
application time, the first frame where liquid touches the sample well.

**Finding cassettes automatically.** The detector slides a saved picture of one cassette over the
frame at four 90° turns and a few sizes; good matches are cassettes, and the best turn tells which
way the wells point. The control line is the band in the result window that darkens most over the
video, the test line sits at a fixed distance from it (measured on cassettes where both lines
show), and the background box goes on clear membrane between them. When the detector isn't
confident (low match score, a third cassette, boxes from a saved template), the phone app falls
back to drawing the boxes by hand.

**Forecasting.** After the flow front has passed and the background has cleared, capture at the
test line follows `dC_b/dt = k_on·C_f·(B_max − C_b) − k_off·C_b`. With the analyte supply held
roughly constant, that gives the saturating curve model v2 fits. The binding rate `k` is
constrained to the range implied by published NS1 antibody kinetics, and pulled towards the
typical `k` of the training videos, because 1–3 minutes of usable trace can't pin it down alone.
The interval comes from nested leave-one-video-out split-conformal prediction. Results are in
[docs/MODEL_V2_RESULTS.md](docs/MODEL_V2_RESULTS.md).

The v1 research model keeps the same binding physics but adds Lucas–Washburn wicking and a small
neural residual on the binding fluxes only, so it cannot create or destroy analyte. It and the TCN
baseline see only the early trace plus temperature and humidity; splits are grouped by day and
strip lot.

## Layout

```
phone_capture/   local web server, phone app (static/), launchers, phone app guide
src/             analysis, automatic detection, model v2 and the v1 research models
scripts/         batch runs, cross-validation, NS1 study analysis, figures, sensor logger
scripts/checks/  one-off checks of exposure, box placement and strip identity
templates/       cassette templates and box layouts used by the detector
tests/           pytest suite
docs/            batch guides, model v2 results, NS1 pre-registration, parameter sources
firmware/        notes on the ESP32 + SHT40 sensor setup
capture/         Raspberry Pi HQ camera capture (alternative to the phone)
data/synthetic/  synthetic traces used by the tests
```

Recordings, analysis outputs and sensor logs stay local (`data/`, `recordings/`,
`auto_batch_out/` are gitignored). Several scripts, such as the poster figures and model v2
cross-validation, read those outputs, so they only run once you have your own recordings.
