# KinetiFlow

KinetiFlow measures how a lateral-flow / paper-assay test line develops over time from a video recording, and contains a research system for forecasting the assay's endpoint signal from its early kinetics.

The repository has two parts:

1. **Phone recording pilot** — a local browser interface that takes an original phone video of a running assay, extracts background-subtracted test/control contrast over time, and writes an auditable trace, summary and report with recording-quality checks.
2. **Endpoint-forecasting research system** — a physics-guided latent ODE ("gray-box") and a matched causal TCN that forecast the 900 s optical endpoint from the 0–60 s trace plus ambient temperature and humidity, with conformal prediction intervals, trained and evaluated on a synthetic simulator.

The software does not diagnose disease or estimate antigen concentration. The forecasting models are validated on synthetic data only.

## Requirements

Python 3.12 on macOS (tested with 3.12.14).

## Phone recording pilot

### Install

```sh
python3.12 -m venv .venv-review
.venv-review/bin/python -m pip install -r phone_capture/requirements.txt
```

The pilot needs only NumPy, pandas, SciPy and OpenCV; it does not need PyTorch.

### Run

Double-click `phone_capture/Start KinetiFlow.command`, or run:

```sh
.venv-review/bin/python phone_capture/server.py --open
```

Then open `http://127.0.0.1:8765/` on the Mac.

1. Record a continuous video with the phone's camera, starting before liquid is applied, with a fixed camera position and lighting.
2. Transfer the original MOV/MP4 to the Mac and upload it.
3. Mark four regions: test zone, control/reference zone, clear membrane background, and a grey reference patch.
4. Enter the run metadata, the application time (in video seconds), and the endpoint and early-window times.
5. Analyse, review the quality warnings, and download the complete-run ZIP.

Results are also saved under `data/pilot_recordings/`. The server is a local, unauthenticated utility; do not expose it to the internet.

Full operator guide: [phone_capture/README.md](phone_capture/README.md). Phone app (record and see results on the phone over the local Wi-Fi): [phone_capture/PHONE_APP.md](phone_capture/PHONE_APP.md). Batch calibration of recorded runs: [docs/PILOT_BATCH.md](docs/PILOT_BATCH.md).

## Endpoint-forecasting research system

### Install

```sh
.venv-review/bin/python -m pip install -r requirements.txt
```

`requirements-lock.txt` pins the exact versions of the tested environment.

### Model

The physical state is `z = [L, C_f, C_b]`:

- `L` — fluid-front position [mm], following Lucas–Washburn wicking `dL/dt = k_wash / L`.
- `C_f` — free analyte concentration [ng/mL].
- `C_b` — bound analyte amount density at the test line [nmol/m²], bounded by capture capacity `B_max`.

Capture is one net surface flux `J = k_on·C_f·(B_max − C_b) − k_off·C_b`, applied stoichiometrically to `C_b` and, through an explicit capture-area/volume conversion, to `C_f`. A small neural residual may modify only the on/off fluxes; it cannot alter `L`, create or destroy analyte, or change the optical mapping. A recognition encoder infers the unknown initial concentration from the early trace and temperature/humidity, and a linear optical model maps `C_b` to intensity after integration. Physical constants are frozen at literature values in `src/priors.py` (sources: [docs/hCG_LFA_parameters_report.md](docs/hCG_LFA_parameters_report.md)).

Both the gray-box model and the TCN receive only `ForecastInputs(t, I_early, T_ambient, RH)`; true concentration, simulator parameters and day/lot labels are evaluation-only. Splits are grouped by experimental day and strip lot, and interval methods never see test outcomes.

### Run

```sh
.venv-review/bin/python src/synthetic.py          # regenerate data/synthetic/traces.pt (included)
.venv-review/bin/python src/evaluate.py           # train all models on grouped splits and score them with conformal intervals
.venv-review/bin/python src/nested.py hybrid_base tcn_base --repeats 0   # nested grouped cross-validation
```

Model configurations for the nested harness are registered in `src/configs.py`. Most modules also run a self-check with `python src/<module>.py`. Outputs are written to `checkpoints/` and `results/` (not versioned).

## Tests

```sh
.venv-review/bin/python -m pytest -q
```

## Layout

| Path | Purpose |
|---|---|
| `phone_capture/` | Local browser interface, Mac launcher and operator guide |
| `src/data_pipeline.py` | Streamed video extraction, timestamps, contrasts, quality fields |
| `src/pilot_analysis.py` | Optical endpoint/window checks and persistence comparator |
| `scripts/analyze_pilot_batch.py` | Frozen linear calibration and held-out scoring of pilot runs |
| `src/priors.py`, `mechanistic_ode.py`, `synthetic.py` | Physical priors, latent ODE and synthetic simulator |
| `src/dataset.py`, `interfaces.py`, `features.py` | Data roles, grouped splits, deployable inputs and derived channels |
| `src/train.py`, `tcn_baseline.py`, `loss_functions.py` | Forecasting models and training |
| `src/conformal.py`, `evaluate.py` | Conformal prediction and end-to-end evaluation |
| `src/nested.py`, `tuner.py`, `families.py`, `configs.py`, `analysis.py` | Nested grouped cross-validation harness |
| `src/calibration.py`, `identifiability.py`, `mismatch_study.py`, `diagnostics.py`, `refine.py` | Calibration, identifiability, mismatch and diagnostic analyses |
| `capture/record_strip.py` | Raspberry Pi HQ camera capture (alternative to the phone workflow) |
| `docs/` | Parameter sources and pilot batch guide |
| `tests/` | Automated tests |
