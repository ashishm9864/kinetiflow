# Branch Reconciliation Audit — `main` vs `origin/codex/sol-review`

**Date:** 2026-08-07 · **Mode:** READ-ONLY (one file created: this one; nothing merged,
checked out, fixed, or committed). All evidence below is real pasted command output
from non-destructive `git show` / `git grep` / `git ls-tree` / `git diff` inspection.

**Branch at audit time: `main`** (`git branch --show-current` → `main`, HEAD `0fa2835`,
6 ahead of `origin/main`; working tree clean except untracked `docs/STATUS_upgrades.md`).

---

## 0. A premise correction you must read first

Two of the audit's premises are **factually wrong**, and the second one changes the
merge plan's base commit:

1. **`codex/sol-review` does NOT exist only as a remote.** There is a local branch:

   ```
   $ git branch -a -v
     codex/sol-review                84133e2 [ahead 7] docs: add definitive SOL verification report
   * main                            0fa2835 [ahead 6] results: regenerate metrics after the full stretch run
     remotes/origin/codex/sol-review 1a7a731 checkpoint: before identifiability and documentation repair
   ```

   The local `codex/sol-review` is **7 commits ahead of** `origin/codex/sol-review`,
   containing `b2612eb` ("fix: align scientific interfaces and hardware truth"),
   `e891596` (resumable evaluation artifacts + `tests/test_evaluation.py`),
   `fc579a7` (validated 30-split results), and `84133e2` (`docs/SOL_FINAL_REPORT.md`).

2. **The 910 s capture, the [895, 905] s observed endpoint, and `docs/SOL_FINAL_REPORT.md`
   are NOT on `origin/codex/sol-review`.** They exist **only on the local branch**
   (all landed in `b2612eb` or later):

   - `capture/record_strip.py` is the **identical blob** on main and origin
     (`git ls-tree` → `01a018c...` on both; local codex has `9d4ae36...`).
     Origin/main default: `default=900.0`. Local codex:
     `default=910.0 … "Default 910 s covers the complete …"` plus
     `record_strip.py:259: "The prespecified hardware endpoint is the normalized raw
     optical mean over 895-905 s."`
   - `git grep -E "895|905" origin/codex/sol-review -- src/ capture/` → **no hits**
     (only numeric coincidences in a CSV). On local codex:
     `src/data_pipeline.py:25: HARDWARE_ENDPOINT_START_S = 895.0` /
     `:26: HARDWARE_ENDPOINT_END_S = 905.0`.
   - `docs/SOL_FINAL_REPORT.md` appears in `git ls-tree codex/sol-review docs/` but
     **not** in `git ls-tree origin/codex/sol-review docs/`.
   - Tests: origin has `tests/test_science.py` with **20** tests; local has **26** +
     `tests/test_evaluation.py` with **11** (= the "37-test suite" the SOL report cites).

   **Consequence:** basing the merge on `origin/codex/sol-review` (1a7a731) would lose
   exactly the hardware-truth items §6 requires. The correct base is the **local
   `codex/sol-review` (84133e2)** — push it to origin first so the two refs agree.
   Everything below inventories `origin/codex/sol-review` as instructed, with local-only
   items explicitly tagged **[LOCAL-ONLY]**.

Shared history: `git merge-base main origin/codex/sol-review` → `7d51b16`
(tcn_baseline.py, Baseline B). After that point main added 6 commits (the four upgrade
sessions + results), origin/codex added 12 (the scientific refactor), local codex 19.

---

## 1. What exists where

### Inventory — `main` (0fa2835)

| Lines | File | What it does |
|------:|------|--------------|
| 632 | `src/calibration.py` | Dose/concentration-response calibration (arrived in commit `6fe531d` "ChatGPT"; not exercised by the four upgrades — details UNSURE, not deeply audited here) |
| 1504 | `src/conformal.py` | SCP, WR-CP, SCP(recal), CV+, jackknife+, CQR (`build_methods()`); abstention protocol incl. distinct HOOK reason; `predict_equilibrium`; `make_shifted_bundle` |
| 500 | `src/data_pipeline.py` | OpenCV video/ROI pipeline (filled from Phase-1 0-byte stub). **No endpoint concept**: `git grep -iE "endpoint|900" main -- src/data_pipeline.py` → empty |
| 192 | `src/dataset.py` | Union-find day/lot grouping, **3 roles** `(train, cal, test)` at `fracs=(0.6, 0.2, 0.2)` (`dataset.py:116`) |
| 1509 | `src/evaluate.py` | Risk-coverage (AURC/E-AURC) + Mondrian group-conditional coverage w/ Clopper-Pearson; `Predictor` = `predict(bundle) -> (pred, true)` |
| 666 | `src/hook_detector.py` | High-dose hook (false-negative) guard: T/C geometric-derivative rule + test-line fallback; numpy-only core |
| 768 | `src/hybrid.py` | Novelty-arbitrated gray-box/TCN blend + accuracy-robustness frontier |
| 312 | `src/identifiability.py` | Fisher/sensitivity local identifiability + figure |
| 141 | `src/loss_functions.py` | observation + physics-bounds (soft hinge) losses |
| 353 | `src/mechanistic_ode.py` | Gray-box UDE; states `[L mm, C_f ng/mL, C_b ug/cm^2]` (mixed mass/surface units, self-flagged) |
| 1203 | `src/operator_residual.py` | Residual-architecture sweep: MLP vs Fourier-features vs DeepONet |
| 169 | `src/priors.py` | Literature priors; `B_max` in **ug/cm²** (=1.005); admits the unit mix (see §3) |
| 718 | `src/synthetic.py` | TruthODE generator + `generate_hook_panel`/`HookTruthODE` (control-line hook traces) + shifted-set machinery |
| 495 | `src/tcn_baseline.py` | Baseline B 1D-TCN; `predict(bundle) -> (pred_900, true_900)` |
| 464 | `src/train.py` | Gray-box + physics-only training; `make_batch` seeds `z0=[L0, true C_f0, 0]`; ckpt keys `model/meas/cfg/cal_pred_ref` |
| 451 | `capture/record_strip.py` | Raspberry-Pi strip recorder; **default duration 900.0 s** |
| 1334 | `results/metrics.csv` | Committed generated metrics (all six conformal methods × models × conditions) |
| 248 | `results/metrics.md` | Committed generated report |
| 442 | `results/operator_residual_runs.json` | Committed generated sweep cache |
| — | `tests/` | **NOT TRACKED.** `git ls-tree -r main` has no `tests/`; working tree `tests/` contains only `__pycache__` (orphaned bytecode of codex-branch tests) |

### Inventory — `origin/codex/sol-review` (1a7a731)

| Lines | File | What it does |
|------:|------|--------------|
| 632 | `src/calibration.py` | Same lineage as main's (untouched at this ref; the calibration-semantics fix is [LOCAL-ONLY], commit `b2612eb`) |
| 321 | `src/conformal.py` | **Immutable** `SCPCalibrator` + `IWCPCalibrator` only; density ratio fit against an independent unlabeled `wr_reference`; `lock_thresholds`/`abstain`/`selective_accuracy`. No CV+/jackknife+/CQR |
| 524 | `src/data_pipeline.py` | Raw `.npy` camera-frame loader + raw-only causal prefix (commit `30b2c74`). `HARDWARE_ENDPOINT_*` constants are [LOCAL-ONLY] |
| 188 | `src/dataset.py` | **5 disjoint roles** `train .50 / validation .10 / wr_reference .10 / calibration .15 / test .15` (`ROLE_FRACTIONS`, `dataset.py:15-19`) + `grouped_split()` compat wrapper (`:142`) |
| 604 | `src/evaluate.py` | 6-model (`physics_only, residual_only, graybox, graybox_wr, tcn, tcn_wr`) × clean/OOD evaluator; MAE, Clopper-Pearson CI, ESS, abstention rate, **`decision_times()`** (t*), `decided_by_60_rate`, resumable per-split CSVs. **No Mondrian, no risk-coverage/AURC, no hook** |
| 69 | `src/interfaces.py` | `ForecastInputs(t, I_early, T_ambient, RH)` frozen dataclass + `PointForecaster` protocol + `inputs_from_bundle` |
| 312 | `src/identifiability.py` | Same lineage as main's at this ref (unknown-C_f0 / infinite-uncertainty repair is [LOCAL-ONLY], `b2612eb`) |
| 141 | `src/loss_functions.py` | Same as main at this ref (dimensionless-loss repair is [LOCAL-ONLY]) |
| 292 | `src/mechanistic_ode.py` | Conservative rewrite: states `[L_mm, C_f_ng_mL, C_b_nmol_m2]`; chemistry as surface flux `J [nmol/m²/s]` with exact volume/surface mass balance; `B_max = 67.0 nmol/m²` |
| 105 | `src/mismatch_study.py` | Synthetic mismatch-magnitude study (5 in-family scales + isolated supply perturbation) |
| 181 | `src/priors.py` | Coherent amount-density conversions; `prior_signature()` for checkpoint validation |
| 228 | `src/synthetic.py` | 20 assignable day/lot groups, planted effects, exact zero-mismatch null; **deliberately excludes hook sims** (`synthetic.py:8-9`) |
| 235 | `src/tcn_baseline.py` | Capacity-matched TCN on the same 4 deployable channels; `predict(ForecastInputs)` |
| 429 | `src/train.py` | `LatentStateEncoder` (reverse-time GRU(4→16), `train.py:59`) infers C_f0; `predict(inputs, t_end)`; checkpoints carry `schema_version` + `prior_signature` (`:380-381`) validated on load (`:396-398`) |
| 451 | `capture/record_strip.py` | **Identical blob to main** — default 900.0 s (910 s is [LOCAL-ONLY]) |
| 272 | `tests/test_science.py` | 20 unittest guardrails: G1–G7, mass bounds, solver convergence, `test_model_api_excludes_answer_metadata`, `test_test_outcomes_cannot_change_intervals`, `test_uniform_weight_iwcp_equals_scp`, exact zero-mismatch null |
| 1 | `tests/__init__.py` | package marker |
| — | `results/` | **Absent on origin.** The 30-split `results/runs/split_000…029.csv` + manifests, `metrics.csv/md`, `identifiability.json`, `mismatch_ablation.*` are [LOCAL-ONLY] (`fc579a7`, `e891596`) |

### Feature table

| FEATURE | `main` | `origin/codex/sol-review` |
|---|---|---|
| Initial-state recognition encoder | **ABSENT** — `z0=[L0, bundle.C_f0, 0]` with **true** C_f0 (`train.py` `make_batch`); G9 FAIL per STATUS_upgrades | **PRESENT** — `LatentStateEncoder` GRU(4,16) (`train.py:59`), `infer_cf0()` (`:162`) |
| Prediction input contract | `predict(bundle)` / `predict_equilibrium(model, meas, bundle, cfg)`; bundle carries C_f0, day/lot, targets | `ForecastInputs(t, I_early, T_ambient, RH)` frozen dataclass; bundle-passing rejected by construction (`interfaces.py`) |
| Dataset split roles | **3**: `train/cal/test` (0.6/0.2/0.2) | **5**: `train/validation/wr_reference/calibration/test` (.50/.10/.10/.15/.15) |
| Conformal implementation | 1504 L; SCP, WR-CP, SCP(recal), **CV+, jackknife+, CQR** via `build_methods()` | 321 L; immutable **SCP + IW-CP** calibrators only; independent target-reference density ratio |
| Hook detector | `hook_detector.py` 666 L + `generate_hook_panel` in synthetic + `HOOK_REASON` in conformal | **ABSENT** (hook sims deliberately excluded, `synthetic.py:8-9`; only `HOOK_ONSET` prior remains, `priors.py:103`) |
| Risk-coverage + Mondrian | **PRESENT** (`evaluate.py` analyses [1]+[2], AURC/E-AURC, Clopper-Pearson per group) | **ABSENT** (`git grep -iE "mondrian|aurc"` → no hits) |
| Hybrid | `hybrid.py` 768 L | **ABSENT** |
| Operator residual | `operator_residual.py` 1203 L (MLP/Fourier/DeepONet) | **ABSENT** |
| TCN baseline | 495 L, `predict(bundle)->(pred,true)` | 235 L, capacity-matched, `predict(ForecastInputs)` |
| Physics-only baseline + ckpt schema | Trained by `train.py` (`physics_only=True`); loader wants `ckpt["model"]/["meas"]/["cfg"]/["cal_pred_ref"]` (`train.py:377-380`) → **KeyError on the on-disk codex-schema ckpt** | Trained per split by `evaluate._train_models`; schema `schema_version/prior_signature/cfg/state_dict/metrics`, validated on load |
| Automated test suite | **NONE tracked**; pytest not installed (`.venv/bin/python -m pytest` → `No module named pytest`) | `tests/test_science.py`, 20 **unittest** tests (runnable without pytest); 37 total [LOCAL-ONLY] |
| Units: B_max / C_b | **ug/cm²** (B_max=1.005); `priors.py:25-26` admits it "mixes molecular weights" | **nmol/m²** (B_max=67.0); conservative flux formulation |
| Endpoint definition | Modeled: `true_I_900` = noise-free model signal at 900 s (`predict_equilibrium` returns `bundle.true_I_900`); no hardware endpoint | Synthetic truth also modeled `true_I_900` (`synthetic.py:170` `signal[-1]`); **observed raw [895,905] s hardware endpoint is [LOCAL-ONLY]** (`data_pipeline.py:25-26`) |
| Capture duration | **900.0 s** default | **900.0 s** (identical blob); **910.0 s is [LOCAL-ONLY]** |
| Multiple-shooting | **ABSENT** (`git grep -iE "shooting"` → nothing) | **ABSENT** (same grep → nothing) |
| Hard-constrained residual | **ABSENT** — soft hinge penalty only (`loss_functions.physics_bounds_loss`) | **ABSENT** as a hard projection; residual is a bounded conservative *flux* by construction, which is a different (arguably better) safety mechanism |
| Decision time t* | **ABSENT** (only wall-clock `time.time()` timers) | **PRESENT** — `decision_times()` (`evaluate.py:92`), `decision_time_mean_s`, `decided_by_60_rate` (`:268-269, :397`) |

---

## 2. Interface incompatibilities (what will actually break the port)

Legend per dependency: **EXISTS** (same on codex) / **DIFFERS** / **ABSENT**.

### 2.1 `conformal.py` small-n methods (CV+, jackknife+, CQR, SCP(recal))

| Dependency (main) | On origin/codex |
|---|---|
| `train.load_checkpoint(path)` → `(model, meas, cfg_dict, cal_pred_ref)` (`train.py:377-380`, reads `ckpt["model"]`) | **DIFFERS** — schema `schema_version/prior_signature/cfg/state_dict/metrics`; no separate `meas` handle; signature-validated load (`train.py:395-398`) |
| `train.eval_loss(model, meas, bundle, cfg)` → `(loss, parts, I_pred[T,n])` (used by `predict_equilibrium`) | **ABSENT** — replaced by `model.predict(inputs, t_end=900.0)` |
| `predict_equilibrium(model, meas, bundle, cfg)` → `(pred_900, bundle.true_I_900)` | **ABSENT** — the model may not see the bundle; use `inputs_from_bundle(bundle)` + `predict()`; truth read separately from `bundle.true_I_900` (field name **EXISTS**, `dataset.py` TraceBundle) |
| Dataset role name `"cal"` (also reused for early stopping) | **DIFFERS** — role is `"calibration"`, and model selection uses the separate `"validation"` role; `grouped_split()` compat wrapper exists (`dataset.py:142`) |
| `_covariates(bundle)` = `[concentration_level, T_ambient, RH]` for density ratio | **DIFFERS** — `deployable_covariates(inputs)` (`conformal.py:134`); **concentration_level is answer-adjacent metadata and is banned from codex prediction/weighting paths** |
| `wrcp_intervals(..., test_pred, test_scores, ...)` — takes **test outcomes** | **DIFFERS by design** — `IWCPCalibrator.interval(prediction, deployable_features)` takes no targets; guarded by `test_test_outcomes_cannot_change_intervals` |
| `leakage_safe_folds(bundle)` (day/lot folds for CV+/jackknife+) | **ABSENT** — must be rebuilt from calibration-bundle `day/lot/group_id` (fields EXIST) |
| `recal_features(bundle, pred)` (ridge recalibration features) | **ABSENT** — must be re-derived from `ForecastInputs` fields only |
| Unit assumption: intervals in DN on `true_I_900` | **EXISTS** (optical DN target unchanged) |

**Rewrite load: MEDIUM.** The math (CV+/jackknife+/CQR quantile logic) is model-agnostic
and ports nearly verbatim; every wrapper around it must be re-expressed as immutable
calibrators taking `(cal_pred, cal_target, cal_features, folds)` and **never** test outcomes.

### 2.2 `hook_detector.py`

| Dependency (main) | On origin/codex |
|---|---|
| Module core: numpy arrays `(t, I_test, I_ctrl)` → hook flag; **no project imports** at module level | **EXISTS trivially** (self-contained) |
| `synthetic.generate_hook_panel` / `HookTruthODE` / `hook_onset_mIU_per_mL` (self-test + evaluation wiring) | **ABSENT** — codex synthetic deliberately excludes hook (`synthetic.py:8-9`); the whole high-dose panel must be ported as a separate module |
| `conformal` HOOK abstention reason (`HOOK_REASON`, precedence hook > straddle > too-wide) | **ABSENT** — codex `abstain(lo, hi, thresholds)` (`conformal.py:282`) has no hook mask parameter; needs an API extension |
| Unit assumption: doses in **IU/mL**, converted from a prior in **mIU/mL** via `/1000` (`hook_detector.py:499`) | **DIFFERS in exposure** — codex `priors.py:103 HOOK_ONSET` exists; the IU-vs-mIU 1000× conversion is a known trap and must be asserted in the port |
| Timing: rule validated on **120–600 s** windows; 0.000 sensitivity at 60 s | **N/A on codex** — but the codex capture/decision pipeline (60 s forecast, t* machinery) must model the gate as a *later* check (~180 s+ of video), not part of the 60 s forecast |

**Rewrite load: LOW for the detector core, MEDIUM overall** (hook synthetic panel +
abstention-reason wiring + Mondrian hook stratum all move together).

### 2.3 `evaluate.py` risk-coverage + Mondrian

| Dependency (main) | On origin/codex |
|---|---|
| `Predictor` = `predict(bundle) -> (pred, true)` (`evaluate.py:151-189`) | **DIFFERS** — `PointForecaster.predict(inputs)`; truth fetched from bundle separately |
| `C.build_methods()` → 6 `IntervalMethod` objects | **ABSENT** — only `fit_scp`/`fit_iwcp`; grows as §2.1 lands |
| `C.make_shifted_bundle(tag, T_nominal, RH_nominal, seed)` (`conformal.py:463`) | **ABSENT** — `git grep make_shifted_bundle origin/codex/sol-review` → empty; codex uses planted effects/supply perturbations + `_external_sets()` (`evaluate.py:113`) |
| `train.load_checkpoint` / `TCN.load_checkpoint` old schemas | **DIFFERS** (see §2.1); codex evaluator retrains and saves per split |
| `hook_detector` + `synthetic.generate_hook_panel` (hook stratum, `evaluate.py:937-938`) | **ABSENT** until §2.2 lands |
| Roles: calibrate on matched-generator "cal", thresholds locked on cal | **DIFFERS** — role `"calibration"`, thresholds already locked there; the *matched-generator vs traces.pt* workaround main documents becomes unnecessary (codex regenerates per split) |
| Output: monolithic `results/metrics.csv/md` overwrite | **DIFFERS** — resumable per-split CSVs (+ manifest/digest [LOCAL-ONLY]); the ported analyses should become extra columns/analyses in that pipeline |

**Rewrite load: HIGH.** The two analyses (risk-coverage sweep, Mondrian stratification)
are portable math, but the module around them is built on three ABSENT interfaces and
one incompatible persistence model. This is a re-implementation using main as spec.

### 2.4 `hybrid.py`

Depends on main's `conformal` (`build_methods`, density-ratio novelty score), `dataset`,
and `evaluate` (`Predictor`, shifted bundles) — i.e., on **everything in §2.1–2.3 at
once**, all DIFFERS/ABSENT. Additionally its scientific premise (gray-box and TCN errors
are anti-correlated under shift; gray-box wins everywhere) was measured **under main's
leaky true-C_f0 interface**; on codex's honest interface the TCN beats the gray-box on
clean RMSE (SOL report: 4.2069 vs 5.5142 DN, 27/30 splits [LOCAL-ONLY result]), so the
arbitration logic must be **re-validated, not just re-plumbed**. **Rewrite load: HIGH.**

### 2.5 `operator_residual.py`

Depends on `train` `core_factory` hook (main-only), `MechanisticODE` residual with
`in_dim == 5` (asserted at `operator_residual.py:259`), old checkpoint schema, and
`evaluate`/`conformal` mains. Codex's `mechanistic_ode.py` reformulated the residual as
a **conservative surface flux** with different dimensionality and different trainable
structure (`dynamics=("physics_only","residual_only","graybox")` selector in
`evaluate._train_models`). The MLP/Fourier/DeepONet *heads* port; everything they plug
into **DIFFERS**. (Reminder from prior work: FNO-style grid operators don't fit this
pointwise vector field — DeepONet is the valid operator arm.) **Rewrite load: HIGH.**

---

## 3. Scientific delta — which branch is more defensible

| Question | main | codex | More defensible |
|---|---|---|---|
| **Units for B_max/C_b** | `C_b … ug/cm^2` (`mechanistic_ode.py:12`); `priors.py:25-26`: "the ug/cm^2 mass representation mixes molecular" weights (capture antibody 150 kDa vs bound complex) — a self-admitted inconsistency | `[L_mm, C_f_ng_mL, C_b_nmol_m2]`, chemistry as flux `J [nmol/m²/s]` with exact volume/surface mass balance (`mechanistic_ode.py:3-5, 173, 207`); `B_max = 67.0 nmol/m²` | **codex** — amount density is the physically coherent bookkeeping; main's own comments concede the defect |
| **Disjoint data roles / calibration reuse** | 3 roles; training early-stops on the **cal** split (`train.py:55 "patience: early stopping on cal loss"`, `:289-297 best_cal`) and the *same* cal split then feeds conformal quantiles and `lock_thresholds` → model selection contaminates the calibration set | 5 disjoint roles; selection on `validation`, conformal on `calibration`, density-ratio reference on `wr_reference` (`dataset.py:15-19`) | **codex** — main's reuse weakens the exchangeability premise of every coverage number |
| **Can conformal APIs see test outcomes?** | Yes: `wrcp_intervals(cal_scores, cal_X, test_X, test_pred, test_scores, …)` uses `test_scores` (= needs true test targets) to set the Wasserstein-tied weight clip (`conformal.py:259, 279-283`) | No: `IWCPCalibrator.interval(prediction, deployable_features)` (`conformal.py:214-220`); enforced by `test_test_outcomes_cannot_change_intervals` (`tests/test_science.py:215`) | **codex** — main's WR-CP intervals are functions of test labels; that is not a deployable guarantee |
| **Endpoint truth: modeled vs observed** | Modeled `true_I_900` only; `data_pipeline.py` has no endpoint at all | Synthetic truth is also modeled `signal[-1]` (fine for synthetic); the **hardware** truth as a fail-closed observed raw mean over [895,905] s is [LOCAL-ONLY] (`data_pipeline.py:25-26`, `record_strip.py:259`) | **codex (local)** — hardware ground truth must not have a model in the loop; main cannot even record it (900 s capture ends before the window closes) |
| **True C_f0 at inference** | Yes — `make_batch` sets `z0=[L0, bundle.C_f0, 0]`; STATUS_upgrades G9 dump: `z0[:,1] == bundle.C_f0 (TRUE initial free analyte)? True` | No — `LatentStateEncoder` infers C_f0 from the 0–60 s trace + T/RH; interface makes bundle-passing impossible | **codex** — main's headline "gray-box beats TCN everywhere" is partly "the gray-box was told the answer"; the honest result (TCN wins clean RMSE 27/30) is worse-looking but real |

One caveat in codex's favor being honest both ways: the codex evaluation result set
(30 splits, abstain-on-everything in 716/720 rows, "conditional GO for identifiability
pilot only") is **[LOCAL-ONLY]** (`fc579a7`); `origin/codex/sol-review` itself carries
no results at all. UNSURE whether those numbers reproduce on origin's older tree — they
were generated at the local branch's later commits.

---

## 4. MERGE PLAN

### Direction: CONFIRMED, with one amendment

Your intent — codex as base, rebuild main's four upgrades onto it using main's modules
as reference implementations — is **correct**, and the evidence is one-sided:

- **A raw `git merge` is not viable.** `git diff main origin/codex/sol-review --stat`:
  27 files, 2,770 insertions / 9,761 deletions, including `conformal.py` (1705 changed
  lines), `evaluate.py` (2003), `train.py` (795) — the shared files are *rewrites*, not
  edits, so a merge is one giant conflict resolved by hand either way. Worse, the unit
  system changed (ug/cm² → nmol/m², B_max 1.005 → 67.0): any textual merge that kept
  main's constants inside codex's equations would be silently, physically wrong.
- **The opposite direction (port codex fixes onto main) is strictly more work**: you'd
  re-implement ~12 interlocking scientific repairs (units, encoder, 5 roles, immutable
  conformal, checkpoint schema, hardware truth, test suite) into 11.5k lines of main,
  versus porting 4 self-contained *analyses* onto 4k lines of codex.
- **Amendment (from §0): the base must be the local `codex/sol-review` @ `84133e2`,
  not `origin/codex/sol-review` @ `1a7a731`** — otherwise you rebuild on a tree missing
  the 910 s capture, the [895,905] endpoint, the manifest/digest evaluator, 17 tests,
  and the final report. Push local → origin first.

### Ordered port plan (each step = one Claude Code session ending in one commit)

**Step 0 — Freeze and re-base the workspace. LOW risk.**
Files: none moved. Actions: commit/keep `docs/STATUS_upgrades.md` and this file on main;
tag `main` (e.g. `archive/main-upgrades-2026-08`) so the reference implementations are
permanently addressable; push local `codex/sol-review` to origin (fast-forward
1a7a731 → 84133e2); create integration branch `reconcile/sol-base` from `84133e2`.
Also: back up `checkpoints/` and `data/synthetic/traces.pt` out of the repo first —
they are gitignored, non-reproducible, and several tools (notably `synthetic.py`)
clobber them. Could break: nothing (no code changes).
**Proof:** `git merge-base --is-ancestor origin/codex/sol-review codex/sol-review`;
`python -m unittest discover tests -v` on the new branch → 37 tests pass (they are
`unittest`, so **no pytest install is required**; installing pytest is optional).

**Step 1 — Port small-n conformal methods into `src/conformal.py`. MED risk.**
Files: main `src/conformal.py` (reference) → extend codex `src/conformal.py`.
Rewrite: CV+/jackknife+/CQR/SCP(recal) as immutable calibrator classes in codex style:
inputs = calibration predictions/targets/deployable features + day/lot folds built from
the **calibration** role; **no `test_scores` parameter anywhere** (drop main's
Wasserstein-tied clip or refit it from calibration + `wr_reference` only);
`recal_features` re-derived from `ForecastInputs` fields. Could break: fold construction
(only ~2 leakage-safe folds may exist — main already documents CV+ collapsing toward
split conformal; keep that honesty), quantile edge cases at small n.
**Proof:** module self-test model-free coverage PASS for every method;
`test_test_outcomes_cannot_change_intervals` extended to sweep **all** methods;
`test_uniform_weight_iwcp_equals_scp` still passes; full unittest suite green.

**Step 2 — Port the hook layer. MED risk.**
Files: main `src/hook_detector.py` + hook parts of main `src/synthetic.py`
(`HookTruthODE`, `generate_hook_panel`) → new `src/hook_detector.py` + new
`src/hook_panel.py` (kept **separate** from codex `synthetic.py`, honoring its
documented exclusion of hook regimes from the main generator). Wire a distinct HOOK
abstention reason into codex `abstain()` (add an optional `hook_mask`, precedence
hook > straddle > too-wide). Rewrite: unit plumbing — assert the mIU/mL ↔ IU/mL 1000×
conversion (`hook_detector.py:499` in the reference) with an explicit test; re-express
any C_b bookkeeping in nmol/m². Could break: silent unit error in the ported truth ODE
(the classic 1000× trap); pretending the gate works at 60 s — it needs ~120–600 s of
trace (sens 1.000 there, **0.000 at 60 s**), so the detector must be wired as a
**separate later gate (~180 s+)**, and `decided_by_60_rate` semantics must say so.
**Proof:** ported self-test reproduces sens 1.000 / spec 1.000 on 120–600 s and
*prints* the 60 s sensitivity 0.000 caveat; 12/12 frank-hook false negatives caught by
the HOOK reason and 0/12 by width/straddle; new unit-conversion test; suite green.

**Step 3 — Port risk-coverage + Mondrian into codex `src/evaluate.py`. HIGH risk.**
Files: main `src/evaluate.py` (reference) → codex `src/evaluate.py` (+ its per-split
artifact schema). Rewrite: both analyses re-expressed over `PointForecaster` +
calibrator objects; abstention-threshold sweep gridded on **calibration**-role
quantiles (never test); Mondrian strata from evaluation-only metadata
(`concentration_level`, hook flag once Step 2 lands, planted-effect/OOD condition);
extend the per-split CSV schema + aggregation (and the [LOCAL-ONLY] manifest/digest
validation — bump its schema version deliberately). Could break: resumability (schema
change invalidates old manifests — that is correct behavior, but `--resume` semantics
must fail closed); threshold-locking discipline (port main's
`assert_thresholds_locked` idea as a test).
**Proof:** `tests/test_evaluation.py` extended for the new columns/failure phases;
a ≥3-split smoke run emits AURC/E-AURC + per-stratum Clopper-Pearson tables with
E-AURC ≥ 0 asserted; thresholds-locked assertion passes; suite green.

**Step 4 — Re-validate and port `hybrid.py`. HIGH risk (scientifically).**
Files: main `src/hybrid.py` (reference) → new codex `src/hybrid.py`. Rewrite: novelty
score from **deployable** covariates only; arbitration between codex graybox and TCN
predictors. Gate: first re-measure the error-correlation structure under the honest
encoder interface — if the anti-correlation that justified the blend does not survive
(the clean-RMSE ordering already flipped: TCN 4.21 < gray-box 5.51 DN), **stop and
report instead of porting** — the module's premise, not its plumbing, is what's at
stake. Could break: importing main's conclusions into a world where they were never
measured. **Proof:** correlation/frontier numbers regenerated from ≥10 codex splits and
written into `results/`; hybrid dominates at least one baseline on the frontier or the
commit records the negative result; suite green.

**Step 5 — Port `operator_residual.py` (optional; last). HIGH risk, LOW urgency.**
Files: main `src/operator_residual.py` (reference) → codex module. Rewrite: MLP /
Fourier-features / DeepONet heads re-fitted to the codex **flux** residual signature
(the `in_dim == 5` assertion dies; derive dims from codex `MechanisticODE`); training
via codex `dynamics`/config machinery; skip FNO-style grid operators (no grid axis in a
pointwise vector field). Could break: architecture sweep quietly changing the frozen
physics or the encoder — add a test asserting frozen `prior_signature` params across
all arms. **Proof:** per-arm checkpoint save→load→predict drift = 0.0; sweep table
regenerated under codex evaluator; suite green. This step is **deferrable** — nothing
in §6 depends on it.

**Step 6 — Results regeneration + docs closure. LOW risk.**
Regenerate the 30-split results with the merged code; update `SOL_FINAL_REPORT.md` /
status docs; delete main-only stale artifacts (`results/metrics.csv` in old schema,
orphaned `tests/__pycache__`, `docs/damkohler_regime_map.png` orphan, stray dup PNGs);
decide the committed-artifact policy (keep codex's manifest'd `results/runs/`, drop
opaque one-shot CSVs). **Proof:** clean `git status`, full suite green, fresh
`results/` regenerated end-to-end from the merged tree, `record_strip.py --help`
shows 910 s default.

---

## 5. Known defects — confirmed/refuted per branch, and where each gets fixed

**(a) physics-only Baseline A fails to load on main (KeyError `'model'`).**
**CONFIRMED on main:** loader reads `ckpt["model"]` (`train.py:379`); the working-tree
`checkpoints/physics_only_best.pt` is dated Jul 13 (codex-era) and carries the codex
schema (`schema_version, prior_signature, cfg, state_dict, metrics`); STATUS_upgrades
pasted the live failure: `SKIPPED : physics-only — KeyError: 'model'`. Nothing on main
regenerates it (`train.py.__main__` saves only `graybox_best.pt`).
**REFUTED on codex:** evaluator retrains Baseline A per split and saves/validates the
schema (`evaluate.py:156, 172`; `train.py:396-398`). **Fixed by:** adopting the codex
base (Step 0) — the defect ceases to exist; do not port main's loader.

**(b) multiple-shooting and hard-constrained residual were never built anywhere.**
**CONFIRMED on BOTH:** `git grep -iE "shooting|hard.?constrain"` → empty on main and on
origin/codex (main's sole hit is an unrelated `in_dim` assertion). Main's constraint is
a soft hinge penalty; codex's residual is a conservative flux (a structural bound, but
not the promised hard projection, and no shooting segmentation exists). **Fixed by:**
nobody yet — carry as explicit post-merge backlog; not a §6 blocker.

**(c) decision time t\* is unimplemented.**
**CONFIRMED on main** (grep shows only wall-clock timers).
**REFUTED on codex:** `decision_times()` (`evaluate.py:92`), `decision_time_mean_s`,
`decision_time_median_s`, `decided_by_60_rate` (`:268-269, :397`). **Fixed by:** base
adoption (Step 0); Step 3 must preserve these columns. Caveat carried honestly: the
[LOCAL-ONLY] 30-split results say the system *never decides by 60 s* in 713/720 rows —
t\* being implemented is not t\* being good.

**(d) hook detector: sensitivity 1.000 over 120–600 s but 0.000 at 60 s.**
**CONFIRMED on main** (STATUS_upgrades §D.5, from live runs: sens/spec 1.000/1.000 on
120–600 s; "at **60 s** … sensitivity is **0.000** — a hook trace is still rising";
spec decays to 0.875 by 900 s). **N/A on codex** (no detector exists). **Fixed by:**
Step 2 — and "fixed" means *disclosed and gated at ≥120–600 s (plan for ~180 s+ of
video)*, because the 60 s blind spot is physics, not a bug.

**(e) pytest not installed; main has no tracked tests (only orphaned `__pycache__`).**
**CONFIRMED on main:** `.venv/bin/python -m pytest --version` → `No module named
pytest`; `git ls-tree -r main` contains no `tests/` sources; working-tree `tests/`
holds only `__pycache__` (bytecode of codex-branch tests that never had sources on
main). **PARTIALLY REFUTED on codex:** origin tracks `tests/test_science.py` (20
tests), local adds 17 more — and they are **`unittest`-based, so they run today with
`python -m unittest` without installing anything**. **Fixed by:** Step 0 (base gives
you the suite; delete main's orphaned `__pycache__` in Step 6; pytest install optional).

**(f) committed generated artifacts / repo hygiene.**
**CONFIRMED on main:** tracked `results/metrics.csv` (1334 L), `results/metrics.md`,
`results/operator_residual_runs.json`, five result figures, `src/data_pipeline_output.csv`,
a duplicate-but-different `docs/identifiability_gate.png`, and the provenance-orphan
`docs/damkohler_regime_map.png`. **PARTIALLY CONFIRMED on codex:** origin is cleaner
(no `results/`, extra `.bak` ignore absent but no `.bak` tracked) yet still tracks
`src/data_pipeline_output.csv`; the local branch deliberately commits 60
`results/runs/` files **with** fingerprint/digest manifests — heavyweight but
defensible as validated evidence, unlike main's opaque one-shot CSVs. **Fixed by:**
Step 6 policy commit (keep manifest'd runs or gitignore them — decide once, apply once).

---

## 6. What must be true before a single hardware strip is recorded

1. **The merged tree contains local-codex `b2612eb`'s hardware truth** — i.e. the base
   is `84133e2`, not `1a7a731`: `capture/record_strip.py` default **910 s** (origin and
   main both stop at 900 s, which physically cannot observe the endpoint window) and
   `data_pipeline.py` `HARDWARE_ENDPOINT_START_S/END_S = 895/905` with the fail-closed
   observed raw mean. **Neither exists on main or on origin/codex/sol-review today.**
2. **Endpoint truth is observed, not modeled**: the recorded ground truth for every
   strip is the raw [895,905] s mean from the raw-frame pipeline (centered smoothing
   visualization-only), never a model's 900 s forecast.
3. **One codebase**: Steps 0–3 landed (base adopted; small-n conformal, hook layer,
   risk-coverage+Mondrian ported or *explicitly deferred in writing*). No dual
   conformal implementations, no `ckpt["model"]`-schema loaders anywhere.
4. **The full test suite is green from a clean checkout** (`python -m unittest
   discover tests`), including the hardware guardrails, the answer-metadata exclusion
   test, and the test-outcome-immutability test.
5. **Hook protocol fixed in the capture SOP**: capture length and gating acknowledge
   the detector needs ~120–600 s (plan ~180 s minimum before any hook-clear call);
   dose units audited once for the mIU/mL vs IU/mL 1000× trap in any ported hook code.
6. **Baseline A loads** (schema-validated physics-only checkpoint per split) so the
   hardware comparison includes the pure-physics floor.
7. **Artifact safety**: gitignored `checkpoints/` + `data/synthetic/traces.pt` backed
   up before any script runs (`synthetic.py` clobbers `traces.pt`; several trainers
   overwrite checkpoints irreversibly).
8. **Scope honesty per the SOL report**: the [LOCAL-ONLY] validated results are a
   conditional GO **only for a small preregistered identifiability pilot** — not full
   Phase-2 recording and not a diagnostic claim. Record strips under that scope.

---

## RECONCILIATION AUDIT COMPLETE

- **Keep from codex (the base — use LOCAL `84133e2`):** the scientific skeleton —
  nmol/m² conservative ODE, `LatentStateEncoder` + `ForecastInputs` (no true C_f0),
  5 disjoint roles, immutable leak-proof conformal, schema-validated checkpoints, t\*
  metrics, the 37-test suite, and the [LOCAL-ONLY] 910 s / [895,905] s hardware truth.
- **Keep from main (as reference implementations to re-port):** the four upgrade
  analyses — small-n conformal methods (CV+/jackknife+/CQR), the hook
  detector + distinct HOOK abstention reason, risk-coverage + Mondrian evaluation —
  plus `hybrid.py`/`operator_residual.py` only after their premises re-validate under
  the honest interface.
- **Discard:** main's WR-CP-with-`test_scores` interval path, the `ckpt["model"]`
  schema, the 3-role/cal-reuse split, mixed ug/cm² units, and main's committed one-shot
  results artifacts; also stop treating `origin/codex/sol-review` as current — push the
  local branch first.
- **Biggest premise correction:** the "gray-box wins everywhere" headline was measured
  with the answer (true C_f0) in the model's hand; the honest-interface result flips
  clean RMSE to the TCN (4.21 vs 5.51 DN, 27/30 splits) — port main's *analyses*, never
  its *conclusions*.
- **Single riskiest step:** Step 3, rebuilding risk-coverage + Mondrian inside codex's
  resumable evaluator — every one of its three load-bearing dependencies
  (`build_methods`, `make_shifted_bundle`, `predict(bundle)`) is ABSENT or incompatible
  on the base, it must modify the digest-validated artifact schema without breaking
  fail-closed resume, and every number it emits feeds the hardware go/no-go decision.
