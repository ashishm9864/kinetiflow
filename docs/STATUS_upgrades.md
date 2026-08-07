# KinetiFlow-CP v2 — Upgrade Audit (four post-Phase-1 sessions)

**Date:** 2026-07-25 · **Mode:** READ-ONLY audit (nothing fixed). One file created:
this one. · **Env:** `.venv` Python 3.14.4, torch 2.13.0, torchdiffeq 0.2.5, numpy
2.5.1, scipy 1.18.0, matplotlib 3.11.0. **`pytest` is NOT installed.**

> **Honesty / reproducibility note.** Every PASS/FAIL below was produced by *running*
> the code; real terminal output is pasted, trimmed only for length. Runs that
> overwrite artifacts (`evaluate.py`, `hybrid.py`, `operator_residual.py`,
> `hook_detector.py`) were executed and then the tracked outputs were restored with
> `git checkout`; **all `checkpoints/*.pt` and `data/synthetic/*.pt` are gitignored**
> (not restorable by git), so they were backed up to scratchpad first and verified
> byte-identical afterward. `git status` is **clean** at hand-off. I did **not** run
> `train.py`/`tcn_baseline.py`/`operator_residual.py --retrain` (they irreversibly
> overwrite the non-reproducible gitignored checkpoints — out of read-only scope);
> the one place that costs a verdict is flagged **UNSURE**.

---

## C. THE DECISIVE QUESTION (answered first)

**YES, the accuracy advantage is preserved — emphatically — and NO, the project's
central claim is not invalidated. But there is one honest asymmetry you must not
gloss over, and it is NOT the one the question feared.**

From a **fresh run of the current code** (`evaluate.py`, matched-generator
calibration, SCP, 90% target):

| metric (SCP) | gray-box | TCN | read |
|---|---|---|---|
| clean endpoint RMSE (DN) | **7.799** | 22.612 | gray-box ~2.9× more accurate |
| mild-shift RMSE | **8.216** | 21.876 | gray-box wins |
| strong-shift RMSE | **10.699** | 18.391 | gray-box wins |
| mean interval width (DN) | **29.01** | 93.70 | gray-box 3.2× narrower |
| marginal coverage, clean | 0.920 | 0.895 | both ≈ target |
| marginal coverage, strong shift | **0.800** | 0.990 | see below |
| OOD coverage drop clean→strong | **−0.120** | **+0.095** | gray-box dips, TCN rises |
| selective clinical AURC, clean | **0.017** | 0.052 | lower = better |
| selective clinical AURC, strong | **0.045** | 0.052 | gray-box better |

**What this says.** The gray-box beats the TCN on RMSE at *every* condition and on
selective clinical risk at *every* condition, with intervals 3× narrower. The
accuracy upgrade did not cost the robustness advantage — in accuracy-under-shift
terms the gray-box's lead is large and intact.

**The one real asymmetry.** The gray-box's *marginal coverage* falls to **0.800**
under strong shift (below the 90% target), while the TCN's does not (it rises to
0.990). That is **not** a physics failure and **not** an invalidation: the TCN only
"holds coverage" because its intervals are 3.2× wider (93.7 vs 29.0 DN) — wide enough
to stay valid even as its point forecast drifts. The gray-box buys 3× accuracy and 3×
narrower intervals and pays for it with some coverage stability under the *strong*
(generator-revision) shift. The project already discloses this and routes around it
with abstention + Mondrian diagnosis.

**"Before vs after" is not recoverable.** Phase 1 had `conformal.py` at **0 bytes** and
no TCN, so there are **no pre-upgrade coverage/RMSE numbers to regress against** — the
whole comparison is new. Nothing got worse relative to a prior measurement because
there was no prior measurement.

**The threat that IS real (flagged loudly):** part of the gray-box's edge is an
**information asymmetry, not physics** — it is seeded at inference with the *true*
initial dose `C_f0` (corr 0.999 with the target), while the TCN sees only the 0–60 s
window. See **B/G9**. This is disclosed in the code and metrics, but it means "the
gray-box is more accurate" is partly "the gray-box was told the answer." A fair
head-to-head would remove it (an encoder that infers `C_f0` from the window — which
was described as an upgrade and **was not built**).

---

## A. Upgrade inventory

| # | Upgrade | Verdict | Evidence |
|---|---|---|---|
| 1 | Small-n conformal: jackknife+/CV+ and CQR; SCP & WR-CP intact | **LANDED** | `conformal.py` `build_methods()` returns `SCP, WR-CP, SCP(recal), CV+, jackknife+, CQR`; fresh run "[2] CONFORMAL VARIANTS FITTED … SCP, WR-CP, SCP(recal), CV+, jackknife+, CQR"; model-free coverage self-tests PASS |
| 2 | **Multiple-shooting** training + **hard-constrained** residual output | **MISSING** | No shooting/segment/continuity code anywhere (`grep` empty); training loop `train.py:274-307` is a **single** `odeint_adjoint` solve over the full grid. Residual constraint is **soft** (`loss_functions.physics_bounds_loss` hinge penalty, +`residual_scale`), not a hard projection/clamp. What actually landed in `train.py` is the *Phase-1 normalization wiring* (commit `5f45da7`), a different change. |
| 3 | Hook detector + control-line traces + **distinct** hook abstention reason | **LANDED** | `hook_detector.py` (T/C geometric-derivative rule + test-line fallback); `synthetic.py` `generate_hook_panel`/`HookTruthODE` emit `I_test`,`I_ctrl`,`is_hook`; `conformal.py:377` `HOOK_REASON` with precedence hook > straddle > too-wide (`abstention_reasons`) |
| 4 | Risk-coverage curve + Mondrian group-conditional coverage | **LANDED** | `evaluate.py` produces both; fresh run emits risk-coverage (AURC/E-AURC) and per-regime Clopper-Pearson coverage tables; `metrics.csv` analyses = `risk_coverage, mondrian, mondrian_hook, mondrian_hook_dose` |

**Files changed that were NOT in the four-item request** (from `git show --stat`):

* `src/hybrid.py` (768 L, commit `3bd9175`) — novelty-arbitrated gray-box/TCN blend. **Bonus, not requested.** LANDED & reproduces (§D).
* `src/operator_residual.py` (1203 L, `cf6aa54`) — MLP vs Fourier vs DeepONet residual sweep; also edited `train.py` (+21 L, the `core_factory` hook). **Bonus, not requested.** LANDED & reproduces (§D).
* `src/tcn_baseline.py` (495 L, `7d51b16`) — Baseline B (1D-TCN). Not one of the four, but is the *comparator* the risk-coverage analysis needs.
* `src/calibration.py` (632 L), `src/data_pipeline.py` (filled from the Phase-1 0-byte stub, 500 L), `src/data_pipeline_output.csv`, `capture/record_strip.py` (451 L) — arrived in commits `6fe531d` ("ChatGPT") and `746f548`. **Not requested; not exercised by the four upgrades.**
* `docs/STATUS_phase1.md` — the prior audit, committed. `checkpoints/*.schema_v2.bak`, `results/operator_residual_runs.json`, 5 new figures — generated artifacts.
* **Cleanup (good):** `5f45da7` deleted `main.py`, `src/_probe2.py`, `src/_probe3.py` and untracked the two regenerable binaries — exactly what Phase 1 flagged.

---

## B. Constraint re-verification (runtime proof)

The multiple-shooting work did **not** land, so the training path is unchanged
single-shooting — but every guardrail was still re-checked at runtime.

| ID | Constraint | Verdict | Proof |
|---|---|---|---|
| G1 | `odeint_adjoint` in training | **PASS** | `train.py:153` `solver = odeint_adjoint if use_adjoint else odeint`; training loop `train.py:277` calls `integrate_batch(..., use_adjoint=True)`; `eval_loss` uses `use_adjoint=False` (no-grad, correct). `mechanistic_ode.py` self-test → **GRADIENT FLOW: PASS** |
| G2 | Washburn 1/L (not sqrt) | **PASS** | `mechanistic_ode.py:197` `dL = self.k_wash / L_safe`; sqrt appears only in NOTE 1 as the rejected form |
| G3 | L0 > 0 (~5 mm) | **PASS** | `TrainConfig.L0=5.0`; probe `z0[:,0]` unique = `[5.0]`; `L_safe = L.clamp_min(eps=1e-6)` guards 1/L |
| G4 | Residual touches **only** C_f, C_b | **PASS** | `residual_out_dim=2`; probe: `model.forward` `dL == k_wash/L` exactly (residual does not enter L); `train.py:121-123` also passes `dL` through untouched |
| G5 | Optics separate from the ODE | **PASS** | `MeasurementModel` is its own `nn.Module`, applied to solved `C_b` *after* integration (`train.py:155`), not in the vector field |
| G6 | k_on/k_off/B_max **frozen** | **PASS** | runtime dump below |
| G7 | Zero day/lot overlap; thresholds locked on cal only | **PASS** | `dataset.py` → **NO DAY OR LOT LEAKAGE: PASS**; thresholds locked on calibration (`conformal.py` §4, `evaluate.py` `assert_thresholds_locked` → PASS on every sweep) |
| G8 | No test deleted/weakened/skipped/loosened | **PASS (with a caveat)** | see below — no *committed* test on main was ever deleted or loosened; the acceptance gates are unchanged. Caveat: a real guardrail pytest suite exists **only on `codex/sol-review`**, never on main. |
| G9 | Encoder infers z0; never receives true C_f0 | **FAILS AS STATED** | **there is no encoder**; z0 is seeded with the *true* `C_f0`. Proof below. |

### G6 — frozen-kinetics runtime dump (real output)
```
G6 — identifiable() physics params (frozen?)
  log_k_wash   requires_grad=False  value(exp)=2.0000e+00
  log_k_on     requires_grad=False  value(exp)=2.7027e-05
  log_k_off    requires_grad=False  value(exp)=1.0000e-04
  log_B_max    requires_grad=False  value(exp)=1.0050e+00
G6 — gray-box train() trainable vs frozen set
  TRAINABLE: core.residual.0/2/4 weight+bias, meas.alpha, meas.beta   (= 4676 params)
  FROZEN:    core.log_k_wash, core.log_k_on, core.log_k_off, core.log_B_max
G6 — physics_only baseline trainable set
  TRAINABLE: ['meas.alpha', 'meas.beta']
```
Frozen values equal the `priors.py` values (k_on=2.703e-5, k_off=1e-4, B_max=1.005,
k_wash=2.0). Nothing in the upgrades unfroze them.

### G9 — the initial state IS the true dose (real output)
```
G9 — z0 initial-state tensor from make_batch (does it use TRUE C_f0?)
  z0[:6] = [[5.0, 0.0000, 0.0], [5.0, 0.0000, 0.0], [5.0, 0.0000, 0.0],
            [5.0, 1.3441, 0.0], [5.0, 1.3441, 0.0], [5.0, 1.3441, 0.0]]
  cal_bundle.C_f0[:6] = [0.0000, 0.0000, 0.0000, 1.3441, 1.3441, 1.3441]
  z0[:,1] == bundle.C_f0 (TRUE initial free analyte)? True
  --> No encoder anywhere infers C_f0 from the 0-60 s window; it is handed in.
```
`make_batch` (`train.py:134-138`) sets `z0 = [L0, bundle.C_f0, 0]`, and
`predict_equilibrium` (`conformal.py:442`) routes inference through the same
`train.eval_loss`/`make_batch`. So the gray-box receives the ground-truth initial
dose at **both training and inference**. This is the "documented asymmetry" the code
and `metrics.md` disclose — but it is directly contrary to G9 as written, and it is
the single biggest threat to the fairness of the gray-box-vs-TCN comparison (§C).

---

## D. Full results (fresh run, current code)

### D.1 Head-to-head — what actually exists vs what was asked

The requested single table (every model × every conformal method × {RMSE, MAE,
coverage+CI, width, OOD drop, abstention, selective accuracy, t\*}) **does not exist as
one artifact.** What the current code produces, and the gaps:

* **`physics-only` is SKIPPED** — fresh run prints `SKIPPED : physics-only —
  KeyError: 'model'`. Its checkpoint carries the *codex/SOL* schema
  (`schema_version, prior_signature, cfg, state_dict, metrics`) while `main`'s loader
  wants `ckpt["model"]`; nothing on main regenerates it. **Baseline A is absent from
  the head-to-head.** (Regression/gap.)
* **Risk-coverage** is computed for gray-box + TCN under **SCP only** (not all six
  methods).
* **Mondrian coverage** *is* computed for all six methods × 2 models × 3 conditions
  (the "7 of 36 cells" check = 2×6×3); the printed tables show SCP, the rest are in
  `metrics.csv`.
* **MAE**, a **per-method abstention-rate** column, a **per-method selective-accuracy**
  column, and **decision time t\*** are **not** in the crossed output. `grep` for
  `t_star`/`decision.time` → nothing but wall-clock timers: **t\* is not implemented
  anywhere.** MAE exists only inside the `tcn_baseline`/`operator_residual` self-tests.

### D.2 Selective prediction (risk-coverage), fresh, SCP, decision-margin score
```
model        condition     AURC  E-AURC  @100%   @80%    @50%   (cov@80/50)   RMSE@100%
gray-box     clean        0.017   0.009  0.120  0.000   0.000  (0.79/0.55)     7.799
gray-box     strong shift 0.045   0.022  0.200  0.101   0.008  (0.80/0.61)    10.699
TCN          clean        0.052   0.031  0.195  0.124   0.000  (0.77/0.49)    22.612
TCN          strong shift 0.052   0.040  0.135  0.070   0.013  (0.71/0.40)    18.391
```
Honest negative result (kept in `metrics.md`): the **width** score is *degenerate*
under SCP (single `q` ⇒ constant width ⇒ no ranking); only the margin score or an
adaptive method (CQR) can drive selective prediction.

### D.3 Small-n width at equal coverage (n_cal=40, clean, target 90%) — real output
```
· wraps RAW gray-box forecast
  SCP         cov=0.920 [0.890,0.950]  width=29.01 DN   <== narrowest in RAW tier
  WR-CP       cov=0.930 [0.900,0.960]  width=29.09 DN
· wraps RECALIBRATED forecast
  CQR         cov=0.900 [0.865,0.935]  width= 6.43 DN   <== narrowest in RECAL tier
  jackknife+  cov=0.945 [0.915,0.970]  width= 7.22 DN
  CV+         cov=0.975 [0.955,0.990]  width= 9.35 DN
  SCP(recal)  cov=0.970 [0.950,0.990]  width= 9.64 DN
```
**Narrowest at ≥90% coverage: CQR at 6.43 DN** (among the matched recalibrated
methods; cross-tier width comparison is *not* meaningful because the recalibrated tier
wraps a better base predictor — raw UDE 7.80 DN vs ridge-recal 2.62 DN RMSE, disclosed
in-module). Small-n rule test: jackknife+ −25% width vs SCP(recal); CV+ only −3% (only
2 leakage-safe folds exist, so CV+ collapses toward split conformal — an honest, real
limitation the module states).

### D.4 Mondrian per-group coverage (SCP) — groups below the 90% target flagged
```
gray-box:  clean high 0.800*  med 1.000  low 1.000  MARGINAL 0.920
           mild  high 0.762*                          MARGINAL 0.905
           strong high 0.500* med 1.000               MARGINAL 0.800*
TCN:       clean high 0.738*  med 1.000               MARGINAL 0.895
           mild  high 0.775*                          MARGINAL 0.910
           strong high 0.975  med 1.000               MARGINAL 0.990
  (* = significantly below 0.90; gray-box width 29.01 DN, TCN width 93.70 DN)
```
The finding the module is built to show: **7 of 36 cells post a marginal coverage ≥90%
while a stratum sits significantly below it** — the failure a marginal-only report
hides. Note the `med` band (sitting *on* the clinical cutoff) has coverage 1.000 yet
clinical error 0.6–1.0: valid intervals, undecidable calls.

### D.5 Hook detector + the distinct hook reason
* Detector **sensitivity 1.000, specificity 1.000** on the 120–600 s window (fresh run
  and `hook_detector.py` self-test both). **Honest caveat, pasted:** at **60 s** (the
  window the forecaster uses) sensitivity is **0.000** — a hook trace is still rising;
  specificity also decays to 0.875 by 900 s. The gate runs on a longer window than the
  forecast it guards.
* Frank-hook false negatives: **12/12 caught by the kinetic HOOK reason, 0/12 by the
  width rule, 0/12 by the straddle rule** — their mean interval (4.76 DN) is *well
  inside* tolerance (9.18 DN). The forecast is "confidently wrong," which is exactly
  why hook is a **separate reason**, not more width. Emitted string:
  `ABSTAIN / RETEST — possible high-dose hook (false-negative risk)`. **The distinct
  reason fires correctly.**
* Hook stratum (oracle forecaster): **interval coverage 0.875 (meets target) while
  clinical error is 0.500** — conformal validity is blind to the diagnosis flip. At
  frank hook (≥500 IU/mL): clinical error **1.000**, coverage still **0.800**.

### D.6 Risk-coverage AUC + error at 100/80/50% coverage
See D.2. gray-box AURC(clinical) rises 0.017 (clean) → 0.045 (strong); clinical error
falls to 0 by 80% retention on clean and to 0.008 at 50% on strong. E-AURC ≥ 0 always
(never beats the oracle) — an asserted sanity check that PASSES.

### D.7 `metrics.md` reproduces
The fresh `evaluate.py` run reproduced the committed `results/metrics.md` **byte-for-
byte except the timestamp line** (and figures regenerated byte-identically). `hybrid.py`
(11.0 s) and `operator_residual.py` (cached, 10.8 s) likewise reproduced their sections;
`operator_residual`'s checkpoint-reload check PASSES (worst |Δpred| = 0.0e+00).
Figures generated by the pipeline: `risk_coverage.png`, `per_group_coverage.png`
(evaluate), `hook_effect.png` (hook_detector), `hybrid_frontier.png` (hybrid),
`residual_architecture.png` (operator_residual).

**Hybrid as a third arm (SCP):** clean RMSE 9.053 / cov 0.900 / width 29.92; strong
10.882 / 0.815. It **dominates the TCN** (+37% acc, +53% robustness) but **trades vs the
gray-box** (+31% acc for −9.5% robustness) — the module says so in those words and does
not overclaim.

---

## E. Regressions, shortcuts, stubs

**"Full test suite" run.** On `main` there is **no runnable automated suite**:
`python -m pytest` → **`No module named pytest`**, and `tests/` contains **only
`__pycache__`** (no tracked sources). The de-facto suite is per-module `__main__`
self-tests. All read-only self-tests were run and **PASS**:

```
mechanistic_ode.py : GRADIENT FLOW: PASS
dataset.py         : NO DAY OR LOT LEAKAGE: PASS
priors.py          : Damkohler=41.9, k_on=2.703e-5, B_max=1.005  (OK)
loss_functions.py  : penalty on violating state = 7.0  -> PASS
conformal.py       : model-free coverage (SCP/WR-CP/CV+/jackknife+/CQR) PASS
hook_detector.py   : SELF-TEST PASS  (sens 1.000, spec 1.000)
evaluate.py        : all acceptance checks PASS  (wall 20.7s)
hybrid.py          : all acceptance checks PASS  (wall 11.0s)
operator_residual  : all acceptance checks PASS, checkpoints reload 0.0e+00 (cached)
```
`py_compile` on every module → **OK**; import-smoke on all nine large modules → **all
import clean, no tracebacks.**

**Errors / gaps / shortcuts found:**

1. **`physics-only` baseline is broken in the head-to-head** — `KeyError: 'model'` on a
   stale codex-schema checkpoint; nothing on main regenerates it (`train.py.__main__`
   saves only `graybox_best.pt`). Baseline A silently absent. *(Regression/gap.)*
2. **The "multiple-shooting + hard constraint" upgrade did not land** — no such code;
   training is single-shooting, residual constraint is soft. *(Missing feature.)*
3. **No initial-state encoder (G9)** — true `C_f0` is fed in; the fair-comparison fix
   described for the gray-box/TCN head-to-head does not exist. *(Missing; and it's the
   confound that partly explains the gray-box's win.)*
4. **`decision time t\*` is not implemented** anywhere; **MAE / per-method abstention
   rate / per-method selective accuracy are not in the crossed output.** *(Requested-
   but-absent columns.)*
5. **Orphaned test bytecode.** `tests/__pycache__/` holds compiled
   `test_science.cpython-314.pyc` (a `GuardrailTests` class with tests literally named
   `test_g1_..adjoint` … `test_g7_..overlap`, plus mass-bounds/solver-convergence),
   `test_evaluation.pyc`, `test_restored_selftests.pyc` — whose sources live on
   **`codex/sol-review`**, were **never committed to main**, and cannot run here
   (pytest absent). `test_restored_selftests`' own docstring: *"Restored executable
   checks removed during the SOL refactor."* So a substantive guardrail suite exists in
   the parallel rewrite and **main has none of it.** *(Traceability smell; not a
   weakening of any main test, because main never had them.)*
6. **`train.py`'s acceptance gate is UNVERIFIED this session.** The Phase-1 blocker
   (cal-loss drop −21.7% vs the >50% gate) has its fix **now wired** — `_set_residual_norm`
   is called (`train.py:250`) and the `ReduceLROnPlateau` scheduler is built
   (`train.py:258`), commit `5f45da7`. The gate itself is **unchanged** (`>50%`,
   `train.py:455`) — not loosened. But I did **not** re-run `train.py` (it irreversibly
   overwrites the gitignored, non-reproducible checkpoint). The Phase-1 probe that
   proved the fix reached only **50.3%** (barely over) means this should be confirmed,
   not assumed. **UNSURE.**
7. **Committed non-source artifacts** remain versioned (`data_pipeline_output.csv`,
   `operator_residual_runs.json`, five PNGs, a `.bak` checkpoint) and two unrequested
   large subsystems (`calibration.py`, `data_pipeline.py`) were added without being part
   of any of the four upgrades. *(Hygiene / scope creep.)*

**Anything now WORSE than before?** No *measured* result regressed (no prior
measurements existed for the conformal/eval numbers). The only outright break vs a
plausible prior-working state is the **physics-only checkpoint schema drift** (item 1).

---

## F. Where things stand

**Genuinely finished & verified by running it:**
* Small-n conformal layer (SCP, WR-CP, SCP(recal), CV+, jackknife+, CQR) — model-free
  coverage guarantees pass; CQR narrowest at equal coverage.
* Hook detector + control-line synthetic + **distinct** kinetic hook abstention reason —
  1.000/1.000 on its window; catches 12/12 frank-hook false negatives that width/straddle
  miss.
* Risk-coverage + Mondrian evaluation — reproduces `metrics.md`; correctly surfaces the
  marginal-hides-a-group failure and the coverage-vs-clinical-validity split.
* Bonus (unrequested) `hybrid.py` and `operator_residual.py` — both land, both reproduce,
  both refuse to overclaim (hybrid "trades vs gray-box"; operator "the two axes disagree").
* All non-negotiable scientific constraints G1–G7 hold at runtime; frozen kinetics
  proven by dump.

**Half-done / not started:**
* Multiple-shooting training and hard-constrained residual output — **not built.**
* Initial-state encoder (the fair-comparison fix for G9) — **not built.**
* `physics-only` Baseline A — present as code but **unloadable** (stale schema).
* A single crossed head-to-head table with MAE / abstention / selective-accuracy / t\* —
  **partially** realized; t\* and MAE-in-the-crossed-table missing.

**Single most important remaining software issue:** the **G9 information asymmetry**.
The gray-box is handed the true `C_f0` at inference while the TCN is not, and the
promised encoder that would remove this was not built. It is the one thing that could
be argued to inflate the headline gray-box win, and it is a *software* gap (an encoder
inferring `C_f0` from the 0–60 s window) with a clean place to slot in
(`train.make_batch`). Everything else is hygiene or a bonus. (The `physics-only` schema
break is the runner-up — a one-checkpoint regeneration.)

---

## UPGRADE AUDIT COMPLETE

* **Central claim survives:** the gray-box beats the TCN on RMSE and selective clinical
  risk at *every* condition with 3× narrower intervals — the accuracy upgrade did **not**
  cost the robustness edge. The only asymmetry is a marginal-coverage dip to 0.80 under
  strong shift, and that is the price of narrow intervals, not a physics failure.
* **Two of the four requested upgrades landed cleanly (small-n conformal; hook
  detector+reason); one landed (risk-coverage+Mondrian); one is MISSING** — there is no
  multiple-shooting and no hard-constrained residual (training is single-shooting, the
  constraint is a soft penalty).
* **Biggest honest caveat = G9:** there is **no encoder**; the gray-box is seeded with
  the *true* `C_f0` at train and inference (proven by dump), so part of its win is an
  information advantage, not physics. Disclosed in-code, but it undercuts "same
  information."
* **Real regression:** `physics-only` (Baseline A) is silently dropped from the
  head-to-head via a stale codex-schema checkpoint (`KeyError: 'model'`), and a genuine
  guardrail pytest suite (test_g1…g7) exists **only on `codex/sol-review`**, never on
  main — main has no automated tests and pytest isn't installed.
* **Constraints G1–G7 all PASS at runtime; G8 clean on main (no committed test was ever
  weakened, gates unchanged); the wired train.py fix is UNSURE** (not re-run — it would
  overwrite the non-reproducible checkpoint) and **t\*/MAE/per-method
  abstention/selective-accuracy are not in the crossed output as requested.**
