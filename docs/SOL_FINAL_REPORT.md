# KinetiFlow-CP v2 — definitive SOL verification report

Generated from the current repository on 2026-07-13 (Asia/Kolkata). The inspected branch is `codex/sol-review`. The last commit before this report was written was `bb042fa`; the latest substantive code/result commits were `e891596` and `fc579a7`. The pre-review baseline is `7d51b16`; the formal audit checkpoint `850a6c5` has the identical tree.

This is a verification record, not a promotional summary.

**Headline verdict:** the deployable gray-box does **not** receive true `C_f0`; it infers an initial free concentration from the observed 0–60 s trace and measured T/RH. G1–G7 pass their implementation guardrails. G8 is a **qualified FAIL** because dedicated guardrail tests were only strengthened, but several older module-level self-tests were deleted or simplified. The 37-test current suite passes. The central efficacy result is bad for the scientific story: under the same SCP layer, the TCN beats the gray-box on clean RMSE in 27 of 30 assignments and has a lower mean RMSE (4.2069 versus 5.5142 DN). The system abstains on all traces in 716/720 result rows and never decides by 60 s in 713/720 rows. This is a **conditional GO only for a small, preregistered hardware identifiability pilot** and a **NO-GO for full Phase 2, a diagnostic claim, or a gray-box-superiority claim**.

## 1. CHANGELOG (what changed and why)

### Baseline proof

Actual terminal output:

```text
$ git merge-base main HEAD
7d51b1630d5ce84e57a45838c53ae513e3cce8ac

$ git rev-parse 7d51b16^{tree} 850a6c5^{tree}
7175dc31b477460d40f9c56a3d9356d1e831630b
7175dc31b477460d40f9c56a3d9356d1e831630b
```

### File-by-file changes

| File(s) | Tag | Before → after behavior and reason | Commit(s) |
| --- | --- | --- | --- |
| `src/mechanistic_ode.py` | [FIX = necessary] | Mixed free/bound units, nonconservative chemistry, trainable physics defaults, and optics entanglement → `C_f` in ng/mL, `C_b/B_max` in nmol/m², exact volume/surface mass balance, residual flux only in chemistry, separate optics, public `L0>0` rejection, frozen signed priors, adjoint-safe internal numerical floor. | `7d072d0`, `6102932`, `369a996`, `9866fb0`, `30b2c74` |
| `src/priors.py` | [FIX = necessary] | Incompatible conversions/priors → coherent amount-density conversion, explicit geometry, `k_wash=0.25 mm²/s`, frozen production values, and a stable prior signature. | `7d072d0` |
| `src/interfaces.py` | [FIX = necessary] | Models could be handed a full bundle containing answers → sole prediction contract `ForecastInputs(t, I_early, T_ambient, RH)`. | `6102932` |
| `src/train.py` | [FIX = necessary] | Gray-box initialized with true synthetic `C_f0` → reverse-time 4-channel GRU recognition model infers `C_f0`; validation is separate from calibration; metadata/late-window invariance is measured. WR-reference training was also added. | `6102932`, `369a996`, `9866fb0`, `b2612eb` |
| `src/tcn_baseline.py` | [FIX = necessary] | Bundle-oriented baseline → capacity-matched TCN using the same four deployable channels and no concentration/day/lot/target fields. | `6102932`, `9866fb0` |
| `src/dataset.py` | [FIX = necessary] | Three roles and calibration/model-selection reuse risk → five disjoint roles assigned by connected day/lot components: train, validation, WR reference, calibration, and test. | `369a996` |
| `src/conformal.py` | [FIX = necessary] | Mutable/leaky API and mislabeled unconditional claims → immutable SCP/IW-CP calibrators, no test outcomes in interval APIs, independent unlabeled target-reference density ratio, exact finite-sample infinity edge, and explicit exchangeability limitation. | `369a996` |
| `src/synthetic.py` | [FIX = necessary] | Hard-coded split blocks and ambiguous mismatch → 20 assignable day/lot groups, explicit planted effects, exact zero-mismatch null, and supply-only perturbation separated from the in-family binding mismatch. | `369a996`, `e891596` |
| `data/synthetic/config.json`, `data/synthetic/metadata.csv` | [FIX = necessary] | Old layout → 20-group synthetic design with `group_id` and planted-effect metadata. | `369a996` |
| `src/evaluate.py` | [IMPROVEMENT = optional] then [FIX = necessary] | No common evaluator → six-model clean/OOD evaluator; then lossy monolithic persistence → schema/fingerprint/digest-validated, manifest-last, fsynced per-split artifacts; `--resume`; 24 rows even on failures; timing, CI, coverage, infinity, ESS, abstention, decision-time, and OOD-drop fields; output isolation and semantic cache validation. | `9866fb0`, `2f47baf`, `e891596` |
| `src/mismatch_study.py` | [IMPROVEMENT = optional] | No mismatch magnitude study → five in-family scales plus an isolated supply perturbation; one seed, group effects off, 18 unfiltered rows, and structured failure preservation. | `299eac7`, `e891596` |
| `tests/__init__.py`, `tests/test_science.py` | [IMPROVEMENT = optional] | No repository unittest suite → 26 scientific/interface/hardware guardrails, including G1–G7, exact metadata invariance, calibration gating, endpoint validation, and infinite identifiability uncertainty. | `9b31a21`, `30b2c74`, `b2612eb` |
| `tests/test_evaluation.py` | [FIX = necessary] | Resume and failure semantics were untested → 11 tests for valid skip, changed configuration, missing/corrupt manifest, digest/role mismatch, mid-commit crash, output isolation, all failure phases, flags, semantic corruption, mismatch seeds/failures, and supply isolation. | `e891596` |
| `src/data_pipeline.py` | [FIX = necessary] | Raw capture arrays could not enter analysis and smoothed values could be confused with deployable data → raw `.npy` loader, raw-only causal prefix, and fail-closed observed endpoint mean over `[895,905] s`; centered smoothing is visualization only. | `30b2c74`, `b2612eb` |
| `capture/record_strip.py` | [FIX = necessary] | Default stopped at 900 s → 910 s capture so the symmetric endpoint window can be observed. | `b2612eb` |
| `src/calibration.py` | [FIX = necessary] | Concentration-response fit could expose optics parameters → endpoint concentration is explicitly an endpoint-response curve; only measured bound density can expose `MeasurementModel` kwargs. | `b2612eb` |
| `src/identifiability.py` | [FIX = necessary] | Known `C_f0`, stale units, and pseudoinverse-implied finite certainty → four early traces with unknown per-trace `C_f0`, `1e-8` rank threshold, every practical null direction, and infinite uncertainty. | `b2612eb` |
| `src/loss_functions.py` | [FIX = necessary] | Dimensioned squared terms → dimensionless losses with explicit positive intensity, free-concentration, and bound-density scales. | `b2612eb` |
| `src/CLAUDE.md`, `docs/CLAUDE final check.md` | [FIX = necessary] | Equilibrium, known-`C_f0`, unconditional conformal, and direct-optics-calibration claims → endpoint, inferred latent state, conditional guarantee, hook false negatives, and hardware-observable truth. | `b2612eb` |
| `docs/STATUS_phase1.md` | [FIX = necessary] | Historical claims could be read as current → explicit archive/staleness banner. Some stale historical text remains below that banner and must not be used as current evidence. | `b2612eb` |
| `docs/hCG_LFA_parameters_report.md`, `docs/parameters.csv` | [FIX = necessary] | Stale `B_max`/calibration/inference language → coherent site density, frozen/confounded parameter policy, bound-density-only optics semantics, and hook caveats. | `b2612eb` |
| `results/identifiability.json`, `results/metrics.csv`, `results/metrics.md`, `results/mismatch_ablation.csv`, `results/mismatch_ablation.md` | [IMPROVEMENT = optional] | One-split smoke artifacts → fresh current-code 30-assignment aggregates, 18-row mismatch matrix, and corrected identifiability output. | `fc579a7` |
| `results/runs/split_000…029.csv` and matching manifests | [FIX = necessary] | Interrupted work was not recoverable → 30 immutable CSV/manifest pairs, each with 24 unique keys, source/data/runtime fingerprint, grouped-role manifest, digest, schema, columns, and status counts. | `fc579a7` |

The empty process checkpoints are `850a6c5`, `b0f7557`, `f8ce8d0`, `139e5a6`, `5283370`, `e0b6911`, `640101e`, `bcdbe11`, `1a7a731`, `81f7ed6`, `2c65d2b`, and `bb042fa`.

### `git log --oneline` since the audit

Actual terminal output before this report’s substantive commit:

```text
bb042fa checkpoint: before final verification report
fc579a7 results: add validated 30-split evaluation
2c65d2b checkpoint: before final result generation
e891596 fix: make evaluation artifacts semantically resumable
81f7ed6 checkpoint: before evaluator artifact integrity repair
b2612eb fix: align scientific interfaces and hardware truth
1a7a731 checkpoint: before identifiability and documentation repair
2f47baf feat: persist and resume every evaluation split
bcdbe11 checkpoint: before resumable evaluation
299eac7 feat: add synthetic mismatch magnitude study
640101e checkpoint: before mismatch-magnitude study
30b2c74 fix: connect raw camera frames to the analysis pipeline
e0b6911 checkpoint: before hardware-pipeline integration repair
9b31a21 test: enforce scientific guardrails and leakage closure
5283370 checkpoint: before scientific regression suite
9866fb0 feat: add full ablation and robust conformal evaluator
139e5a6 checkpoint: before full ablation evaluator
369a996 fix: isolate validation and conformal data roles
f8ce8d0 checkpoint: before leakage-safe split and conformal rebuild
6102932 fix: infer initial concentration from the kinetic prefix
b0f7557 checkpoint: before deployable latent encoder
7d072d0 fix: make latent chemistry dimensionally conservative
850a6c5 checkpoint: before scientific repair
```

### Code/results `git diff --stat` versus pre-review `7d51b16`

Actual terminal output captured at `bb042fa`, before adding this self-referential report (the 60 per-split files are repetitive but intentionally shown):

```text
 capture/record_strip.py              |    8 +-
 data/synthetic/config.json           |   29 +
 data/synthetic/metadata.csv          |  502 +++++++------
 docs/CLAUDE final check.md           |  175 +++--
 docs/STATUS_phase1.md                |    6 +
 docs/hCG_LFA_parameters_report.md    |   21 +-
 docs/parameters.csv                  |    4 +-
 results/identifiability.json         |  166 +++++
 results/metrics.csv                  |  769 ++++++++++++++++++++
 results/metrics.md                   |   43 ++
 results/mismatch_ablation.csv        |   19 +
 results/mismatch_ablation.md         |   18 +
 results/runs/split_000.csv           |   25 +
 results/runs/split_000_manifest.json |  653 +++++++++++++++++
 results/runs/split_001.csv           |   25 +
 results/runs/split_001_manifest.json |  653 +++++++++++++++++
 results/runs/split_002.csv           |   25 +
 results/runs/split_002_manifest.json |  653 +++++++++++++++++
 results/runs/split_003.csv           |   25 +
 results/runs/split_003_manifest.json |  653 +++++++++++++++++
 results/runs/split_004.csv           |   25 +
 results/runs/split_004_manifest.json |  653 +++++++++++++++++
 results/runs/split_005.csv           |   25 +
 results/runs/split_005_manifest.json |  653 +++++++++++++++++
 results/runs/split_006.csv           |   25 +
 results/runs/split_006_manifest.json |  653 +++++++++++++++++
 results/runs/split_007.csv           |   25 +
 results/runs/split_007_manifest.json |  653 +++++++++++++++++
 results/runs/split_008.csv           |   25 +
 results/runs/split_008_manifest.json |  653 +++++++++++++++++
 results/runs/split_009.csv           |   25 +
 results/runs/split_009_manifest.json |  653 +++++++++++++++++
 results/runs/split_010.csv           |   25 +
 results/runs/split_010_manifest.json |  653 +++++++++++++++++
 results/runs/split_011.csv           |   25 +
 results/runs/split_011_manifest.json |  653 +++++++++++++++++
 results/runs/split_012.csv           |   25 +
 results/runs/split_012_manifest.json |  653 +++++++++++++++++
 results/runs/split_013.csv           |   25 +
 results/runs/split_013_manifest.json |  653 +++++++++++++++++
 results/runs/split_014.csv           |   25 +
 results/runs/split_014_manifest.json |  653 +++++++++++++++++
 results/runs/split_015.csv           |   25 +
 results/runs/split_015_manifest.json |  653 +++++++++++++++++
 results/runs/split_016.csv           |   25 +
 results/runs/split_016_manifest.json |  653 +++++++++++++++++
 results/runs/split_017.csv           |   25 +
 results/runs/split_017_manifest.json |  653 +++++++++++++++++
 results/runs/split_018.csv           |   25 +
 results/runs/split_018_manifest.json |  653 +++++++++++++++++
 results/runs/split_019.csv           |   25 +
 results/runs/split_019_manifest.json |  653 +++++++++++++++++
 results/runs/split_020.csv           |   25 +
 results/runs/split_020_manifest.json |  653 +++++++++++++++++
 results/runs/split_021.csv           |   25 +
 results/runs/split_021_manifest.json |  653 +++++++++++++++++
 results/runs/split_022.csv           |   25 +
 results/runs/split_022_manifest.json |  653 +++++++++++++++++
 results/runs/split_023.csv           |   25 +
 results/runs/split_023_manifest.json |  653 +++++++++++++++++
 results/runs/split_024.csv           |   25 +
 results/runs/split_024_manifest.json |  653 +++++++++++++++++
 results/runs/split_025.csv           |   25 +
 results/runs/split_025_manifest.json |  653 +++++++++++++++++
 results/runs/split_026.csv           |   25 +
 results/runs/split_026_manifest.json |  653 +++++++++++++++++
 results/runs/split_027.csv           |   25 +
 results/runs/split_027_manifest.json |  653 +++++++++++++++++
 results/runs/split_028.csv           |   25 +
 results/runs/split_028_manifest.json |  653 +++++++++++++++++
 results/runs/split_029.csv           |   25 +
 results/runs/split_029_manifest.json |  653 +++++++++++++++++
 src/CLAUDE.md                        |  109 ++-
 src/calibration.py                   |  216 ++++--
 src/conformal.py                     |  790 +++++++-------------
 src/data_pipeline.py                 |  197 ++++-
 src/dataset.py                       |  260 ++++---
 src/evaluate.py                      | 1307 ++++++++++++++++++++++++++++++++++
 src/identifiability.py               |  503 ++++++-------
 src/interfaces.py                    |   69 ++
 src/loss_functions.py                |   79 +-
 src/mechanistic_ode.py               |  425 +++++------
 src/mismatch_study.py                |  177 +++++
 src/priors.py                        |  242 ++++---
 src/synthetic.py                     |  465 +++++-------
 src/tcn_baseline.py                  |  576 ++++-----------
 src/train.py                         |  798 ++++++++++-----------
 tests/__init__.py                    |    1 +
 tests/test_evaluation.py             |  410 +++++++++++
 tests/test_science.py                |  393 ++++++++++
 90 files changed, 26298 insertions(+), 2819 deletions(-)
```

## 2. THE PREMISE-CHECK RESULT (headline — answer first)

**PASS: the gray-box infers the initial latent state. It does not receive true `C_f0` at inference. The TCN also never receives `C_f0`.**

The gray-box recognition model reverses the 0–60 s sequence and feeds four channels—normalized intensity, normalized time, measured T, measured RH—to a one-layer GRU with hidden size 16. A linear head plus softplus produces inferred `C_f0`; `L0=5 mm` and `C_b0=0` are then assembled into the initial latent state. The TCN receives the same four channels through three causal residual temporal blocks (22 channels, kernel 2, dilations 1/2/4) and a 20-hidden-unit head. Neither API accepts a dataset bundle.

Actual runtime proof from the current seed-0 checkpoints:

```text
ForecastInputs fields: ['t', 'I_early', 'T_ambient', 'RH']
gray predict signature: (self, inputs: 'ForecastInputs', t_end: 'float' = 900.0) -> 'np.ndarray'
TCN predict signature: (self, inputs: 'ForecastInputs', t_end: 'float' = 900.0) -> 'np.ndarray'
inference tensors: {'t': (7,), 'I_early': (45, 7), 'T_ambient': (45,), 'RH': (45,)}
evaluation-only tensors: {'C_f0': (45,), 'concentration_level': (45,), 'day': (45,), 'lot': (45,), 'target': (45,)}
gray encoder: LatentStateEncoder(
  (gru): GRU(4, 16, batch_first=True)
  (head): Linear(in_features=16, out_features=1, bias=True)
)
inferred initial state first row: [5.0, 0.4294573962688446, 0.0]
true C_f0 first row (evaluation only): 0.0
graybox metadata+late max prediction delta: 0.0
tcn metadata+late max prediction delta: 0.0
gray information invariance: {'metadata_delta': 0.0, 'late_window_delta': 0.0, 'early_window_delta': 50.94635009765625}
```

The inferred 0.4295 versus true 0.0 in the first row is also evidence that the model is not copying the answer; it is simultaneously evidence that latent concentration recovery is imperfect.

## 3. CONSTRAINT RE-VERIFICATION G1–G8

| Gate | Verdict | Current evidence |
| --- | --- | --- |
| G1 continuous adjoint in training | PASS | Training spy observed one `odeint_adjoint` call; all gradients finite. Direct/adjoint relative error `7.60e-06 < 1%`; cosine `1.0 > .999`. |
| G2 Washburn `dL/dt=k/L` | PASS | `L*dL=0.25=k_wash`; analytic `L²` maximum absolute numerical error `0.0019836` on values reaching ~475, within the test’s `rtol=2e-5`. |
| G3 `L0>0` | PASS | `L0=0` raises `ValueError: L0 must be strictly positive`. |
| G4 residual touches only chemistry | PASS | Physics and gray-box `dL` delta is exactly 0; only `dC_f,dC_b` change; mass rates are ~0. `I_obs` is absent from the vector-field API. |
| G5 optics separate | PASS | A 100× optics mutation changes measurement 225→20125 DN but vector-field maximum delta remains 0. |
| G6 `k_on,k_off,B_max` frozen | PASS | All four log physics parameters, including `k_wash`, have `requires_grad=False`; encoder/residual/optics are trainable; checkpoint tamper test passes. |
| G7 grouped roles and locked calibration | PASS for implementation; **no unconditional theorem** | Ten pairwise role checks have zero day and lot overlap. Thresholds and conformal scores use calibration only. Immutable interval signatures accept no outcomes. |
| G8 no test weakened/deleted | **QUALIFIED FAIL** | No dedicated unittest assertion was loosened after `9b31a21`, but several legacy `__main__` tests/demos were removed or simplified. |

Actual G1–G6 runtime excerpt:

```text
odeint_adjoint call_count: 1 grads_all_finite: True
direct/adjoint relative_error=7.599944183e-06 cosine=1
Washburn max_abs_L2_error: 0.001983642578125
L*dL: 0.25 k_wash: 0.25
L0=0 rejection: ValueError L0 must be strictly positive
physics derivative: [0.05000000074505806, -0.03260001540184021, 0.008243247866630554]
gray derivative: [0.05000000074505806, -0.055604733526706696, 0.014460738748311996]
dL_abs_delta: 0.0
physics mass_rate_ng_s: 1.1641532182693481e-10
graybox mass_rate_ng_s: 0.0
vector_field_max_delta_after_optics_mutation: 0.0 measurement_before_after: 225.0 20125.0
mass_drift_ng: 1.3113021850585938e-06 Cf_min: 0.2546304166316986 Cb_min: 0.0 Cb_max_observed: 3.5557565689086914 B_max: 67.00001525878906
```

Actual trainable/frozen dump:

```text
encoder.gru.weight_ih_l0: requires_grad=True shape=(48, 4)
encoder.gru.weight_hh_l0: requires_grad=True shape=(48, 16)
encoder.gru.bias_ih_l0: requires_grad=True shape=(48,)
encoder.gru.bias_hh_l0: requires_grad=True shape=(48,)
encoder.head.weight: requires_grad=True shape=(1, 16)
encoder.head.bias: requires_grad=True shape=(1,)
core.log_k_wash: requires_grad=False shape=()
core.log_k_on: requires_grad=False shape=()
core.log_k_off: requires_grad=False shape=()
core.log_B_max: requires_grad=False shape=()
core.residual.0.weight: requires_grad=True shape=(64, 5)
core.residual.0.bias: requires_grad=True shape=(64,)
core.residual.2.weight: requires_grad=True shape=(64, 64)
core.residual.2.bias: requires_grad=True shape=(64,)
core.residual.4.weight: requires_grad=True shape=(2, 64)
core.residual.4.bias: requires_grad=True shape=(2,)
measurement.alpha: requires_grad=True shape=()
measurement.beta: requires_grad=True shape=()
validate_science: PASS
```

G6 was touched, but **`k_on` was not unfrozen**. It was changed from a trainable default to fail-closed frozen production behavior. The corrected identifiability result supports that policy:

```text
early_unknown_cf0: rank=9/10 condition=infinite
correlations={'B_max<->alpha': 0.9984324808693963, 'k_on<->B_max': 0.9999960956555312}
infinite uncertainty=['k_on', 'B_max', 'alpha', 'C_f0[1]', 'C_f0[2]', 'C_f0[3]']
```

`k_on↔B_max` rounds to `+1.00`. This justifies not fitting them jointly; it does **not** validate the frozen numerical values on a commercial strip.

Actual G7 split/API proof:

```text
train n=150 days=[2,3,4,6,8,10,11,13,16,19] lots=[2,3,4,6,8,10,11,13,16,19]
validation n=30 days=[0,12] lots=[0,12]
wr_reference n=30 days=[5,7] lots=[5,7]
calibration n=45 days=[14,17,18] lots=[14,17,18]
test n=45 days=[1,9,15] lots=[1,9,15]
train vs validation day_overlap=[] lot_overlap=[]
train vs wr_reference day_overlap=[] lot_overlap=[]
train vs calibration day_overlap=[] lot_overlap=[]
train vs test day_overlap=[] lot_overlap=[]
validation vs wr_reference day_overlap=[] lot_overlap=[]
validation vs calibration day_overlap=[] lot_overlap=[]
validation vs test day_overlap=[] lot_overlap=[]
wr_reference vs calibration day_overlap=[] lot_overlap=[]
wr_reference vs test day_overlap=[] lot_overlap=[]
calibration vs test day_overlap=[] lot_overlap=[]
locked thresholds: AbstentionThresholds(theta_clinical=35.54521465301514, w_max=7.12440511915419, provenance='calibration')
SCPCalibrator.interval: (self, prediction)
IWCPCalibrator.interval: (self, prediction, deployable_features)
n=8 q90: inf n=9 q90: 8.0
iid_normal_seed=20260713 n_rep=5000 n_cal=45 empirical_coverage=0.9122 nominal=0.9000 finite_sample_expected=0.9130
```

The IID simulation validates the implementation only under exchangeability. Group-held-out day/lot deployment does not inherit that guarantee.

### G8 test-history audit

Actual terminal output:

```text
$ git diff --numstat 7d51b16..HEAD -- tests
1       0       tests/__init__.py
410     0       tests/test_evaluation.py
393     0       tests/test_science.py

$ git diff --numstat 9b31a21..HEAD -- tests
410     0       tests/test_evaluation.py
143     0       tests/test_science.py
```

No dedicated unittest line was deleted. The existing invariance test gained a stricter metadata assertion. However, the literal claim “no test/self-test was deleted or simplified” is false:

- `src/conformal.py`: old Monte Carlo Normal/Laplace/Cauchy coverage, target-monotonicity, concentrated-weight, and clean-test sanity checks were removed. The new suite covers exact finite-sample edges, invalid arrays, uniform weights, and test-outcome invariance, but not every old simulation.
- `src/tcn_baseline.py`: its old in-module training/checkpoint/SCP demo and explicit checkpoint-reload error check were removed. Capacity and metadata invariance were restored in unittests; TCN checkpoint reproduction is not separately asserted.
- `src/train.py`: the old long acceptance demo was removed and replaced by focused tests/evaluation.
- `src/mechanistic_ode.py`: the per-parameter nonzero-gradient loop and literal `GRADIENT FLOW: PASS` string were removed. Strong direct/adjoint tests exist, but the stdout contract is gone.
- `src/dataset.py`: verbose overlap/total-row assertions were simplified in the module; equivalent properties are hard unittests.
- `src/synthetic.py`: the old `SEPARATION: PASS/FAIL` label was removed; `ratio>3` is now a hard unittest.

**Did any refactor weaken G1–G8?** G1–G7’s current hard assertions are not weaker and most are stronger. G8 itself fails under its literal historical scope because legacy executable checks were removed/simplified. Intent—whether removal was “to make tests pass”—cannot be proven from git history; there is no threshold-loosening evidence, so that narrow intent question is **UNSURE**.

## 4. REGRESSION CHECK

### Full current test suite

Actual terminal output:

```text
test_changed_effective_training_configuration_invalidates_pair ... ok
test_csv_digest_or_role_manifest_mismatch_is_not_a_resume_hit ... ok
test_every_expected_failure_phase_preserves_the_24_row_matrix ... ok
test_infinity_coverage_and_ess_flags_are_explicit ... ok
test_mid_commit_crash_leaves_no_completion_marker ... ok
test_mismatch_failures_are_preserved_without_filtering ... ok
test_mismatch_matrix_uses_one_seed_and_disables_group_effects ... ok
test_missing_or_corrupt_manifest_is_not_a_resume_hit ... ok
test_semantically_corrupt_success_rows_are_rejected ... ok
test_supply_perturbation_does_not_include_combined_binding_mismatch ... ok
test_valid_pair_skips_and_output_directory_is_isolated ... ok
test_g1_adjoint_gradient_matches_direct ... ok
test_g1_training_dispatches_continuous_adjoint ... ok
test_g2_washburn_is_inverse_L_and_analytic ... ok
test_g3_positive_L0_enforced ... ok
test_g4_residual_only_changes_conservative_chemistry_flux ... UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior. ... ok
test_g5_optics_separate_from_vector_field ... ok
test_g6_frozen_priors_and_tamper_rejection ... ok
test_g7_roles_have_zero_day_and_lot_overlap ... ok
test_mass_bounds_over_operating_extremes ... ok
test_solver_tolerance_convergence ... ok
test_both_point_models_are_exactly_invariant_to_answer_metadata ... ok
test_capture_raw_npy_frames_enter_analysis_loader ... ok
test_conformal_fails_closed_on_bad_arrays ... ok
test_current_early_trace_has_recoverable_signal ... ok
test_finite_sample_quantile_edge ... ok
test_model_api_excludes_answer_metadata ... ok
test_synthetic_zero_mismatch_is_exact_null ... ok
test_tcn_capacity_is_matched ... ok
test_test_outcomes_cannot_change_intervals ... ok
test_trained_forecast_ignores_late_window_and_uses_early_trace ... ok
test_uniform_weight_iwcp_equals_scp ... ok
test_bound_density_calibration_exposes_measurement_model_only ... ok
test_endpoint_response_cannot_parameterize_measurement_model ... ok
test_hardware_endpoint_and_prefix_are_observed_and_causal ... ok
test_identifiability_reports_all_practical_null_directions_as_infinite ... ok
test_loss_terms_are_dimensionless_and_scales_fail_closed ... ok

----------------------------------------------------------------------
Ran 37 tests in 2.612s

OK
```

No currently tracked unittest that previously passed is failing now. The tensor conversion warning is real and nonfatal. Earlier during development, importing identifiability changed the global torch dtype and broke four tests; that regression was repaired before `b2612eb` by using local float64 tensors. It is not present in the current output.

Final post-report validator output (the complete per-test listing was the same as above):

```text
----------------------------------------------------------------------
Ran 37 tests in 2.780s

OK
ARTIFACT_VALIDATION: PASS
split_pairs=30 run_rows=720 means=24 sds=24 mismatch_rows=18
failed=0 below_target=235 infinite=318 low_ess=174
```

`py_compile` over `src/*.py`, `tests/*.py`, and `capture/record_strip.py` exited 0. `git diff --check` exited 0 and printed no output.

### Module self-tests

Actual terminal output:

```text
===== loss_functions exit=0 =====
components : {'obs': 1.8001898527145386, 'physics': 0.9313719868659973, 'total': 2.7315618991851807}
physics >= 0 : True
grad on z    : True
grad on I_pred: True
penalty on violating state (expect 5+2=7): 7.0
loss_functions.py self-test: PASS

===== calibration exit=0 =====
Wrote synthetic calibration CSV: /tmp/kinetiflow-calibration.csv
Calibration x-axis: endpoint_concentration (known_concentration)
Selected model: sigmoidal
alpha=179.14567, beta=25.135743
k=0.10416891  (MeasurementModel kwarg: k_sig)
R2=0.999448, RMSE=1.499172, AIC=19.769168
Nonlinearity test: detected=True, p=6.18296e-08, reason=significant saturation-like curvature with shifted high-concentration linear residuals
Scope: endpoint-response curve only; MeasurementModel kwargs were not exposed because bound density was not measured.

===== mechanistic_ode exit=0 =====
I900=96.1151 DN
mass drift=1.311e-06 ng
G1-G6 CORE RUNTIME: PASS

===== conformal exit=0 =====
FINITE-SAMPLE SCP + LEAKAGE-CLOSED API: PASS

===== identifiability exit=0 =====
early_unknown_cf0: rank=9/10 condition=infinite
  correlations={'B_max<->alpha': 0.9984324808693963, 'k_on<->B_max': 0.9999960956555312}
  infinite uncertainty=['k_on', 'B_max', 'alpha', 'C_f0[1]', 'C_f0[2]', 'C_f0[3]']
early_unknown_cf0_two_compartment: rank=9/11 condition=infinite
  correlations={'B_max<->alpha': 0.9999969813973665, 'k_on<->B_max': 0.9999953700311293, 'k_on<->k_m': 0.9999999999999998}
  infinite uncertainty=['k_on', 'k_m', 'alpha', 'C_f0[1]', 'C_f0[2]', 'C_f0[3]']
IDENTIFIABILITY: freeze policy preserved; unknown C_f0 included

===== priors exit=0 =====
== production priors ==
k_wash                   0.25
k_on                     2.7027027e-05
k_off                    0.0001
B_max                    67
capture_area_m2          5e-06
volume_at_L0_mL          0.05
pore_cross_section_mm2   0.35
L0                       5
Damkohler             41.875
prior signature       44f5a67a6b99883b6cd37383e549e4bd0ff26a99c200f2555375406c41897a1c

===== dataset exit=0 =====
train        n=150 groups=[2, 3, 4, 6, 8, 10, 11, 13, 16, 19]
validation   n= 30 groups=[0, 12]
wr_reference n= 30 groups=[5, 7]
calibration n= 45 groups=[14, 17, 18]
test         n= 45 groups=[1, 9, 15]
G7 ZERO DAY/LOT OVERLAP: PASS

===== tcn_baseline exit=0 =====
TCN trainable=5739 gray-box trainable=5749
Both accept only ForecastInputs(t, I_early, T, RH).

===== train exit=0 =====
latent-ODE trainable parameters: 5749
Input contract: ForecastInputs(t, I_early, T_ambient, RH); no concentration metadata.

===== data_pipeline exit=0 =====
Synthetic self-test wrote 60 rows to /tmp/kinetiflow-data-pipeline.csv using test_roi=(118, 82, 86, 14), grey_roi=(24, 24, 42, 30)

===== synthetic non-mutating surrogate exit=0 (exact module entry point NOT RUN) =====
generated 300 traces in 20 day/lot blocks
early separation: between=4.970, within=1.163, ratio=4.27
SYNTHETIC PIPELINE ONLY — no real-assay scientific claim
```

`synthetic.py`’s exact entry point was **NOT RUN / UNSURE as an entry-point test** because it overwrites the dataset whose SHA-256 fingerprints all 30 result pairs. Its generation and separation logic ran in memory; the save side effect did not run after result freeze. `capture/record_strip.py` is a Raspberry Pi camera command, not a self-test; actual Picamera2 capture is **UNSURE** because the hardware is unavailable. Retained evaluator and mismatch CLI tails appear in Section 6.

The requested literal `GRADIENT FLOW: PASS` is absent. The current module prints `G1-G6 CORE RUNTIME: PASS`; numerical adjoint proof is supplied above. The conformal module also does not print “coverage ~ target”; the independent IID run printed `0.9122` versus finite-sample expectation `0.9130`, with no grouped-deployment guarantee.

### Verification-tool errors (not repository regressions)

Two ad hoc read-only extraction scripts errored and were corrected. They changed no file. Full tracebacks:

```text
Traceback (most recent call last):
  File "<stdin>", line 25, in <module>
  File ".../torch/nn/modules/module.py", line 1967, in __getattr__
    raise AttributeError(
AttributeError: 'TCNForecaster' object has no attribute 'network'
```

The class actually exposes `tcn` and `head`; the corrected proof ran to completion.

```text
Traceback (most recent call last):
  File "<stdin>", line 10, in <module>
  File ".../pandas/core/indexing.py", line 1200, in __getitem__
    return self._getitem_tuple(key)
  File ".../pandas/core/indexing.py", line 1395, in _getitem_tuple
    return self._getitem_tuple_same_dim(tup)
  File ".../pandas/core/indexing.py", line 1422, in _getitem_tuple_same_dim
    retval = getattr(retval, self.name)._getitem_axis(key, axis=i)
  File ".../pandas/core/indexing.py", line 1453, in _getitem_axis
    return self._getbool_axis(key, axis=axis)
  File ".../pandas/core/indexing.py", line 1225, in _getbool_axis
    key = check_bool_indexer(labels, key)
pandas.errors.IndexingError: Unalignable boolean Series provided as indexer
```

The corrected script used separate masks for mean and SD frames and produced the tables in Section 6.

## 5. RED-TEAM FINDINGS (by severity, current state)

### CRITICAL

1. **OPEN — no real strip evidence.** `src/synthetic.py:1-10`, `results/mismatch_ablation.md:14`. All efficacy evidence is synthetic. There is no physical strip, camera, matrix, lot, donor/specimen, hook, or external-lab result. Software cannot establish diagnostic validity.
2. **OPEN — the decisive comparison does not support gray-box superiority.** `results/metrics.md:7-14`. TCN+SCP mean RMSE/MAE are 4.2069/3.4024 DN; gray-box+SCP are 5.5142/4.6423 DN. Gray-box wins RMSE on only 3/30 paired assignments.
3. **OPEN — the decision/abstention product is operationally unusable.** `src/evaluate.py:373-407`, `results/metrics.csv:2`, `results/metrics.md:7-14`. Direct aggregation of the 720 CSV run rows gives 716 rows that abstain on every trace and 713 rows with zero decisions by 60 s. Primary SCP selective accuracy is undefined because nothing is retained.

### MAJOR

4. **FIXED in claims/API (`369a996`), OPEN in deployment evidence — exchangeability.** `src/conformal.py:8-13`, `src/evaluate.py:902`, `results/metrics.md:35`. The code no longer claims an unconditional grouped-SCP theorem and prevents test-outcome leakage. What is guaranteed now: standard split-conformal marginal coverage only if calibration/test examples are exchangeable and point-model fitting is independent of calibration outcomes. Group-held-out day/lot deployment does not establish that premise. The trace-level Clopper–Pearson intervals are descriptive under clustering; 30 assignments reuse 20 groups and the same OOD cohort.
5. **OPEN — severe TCN OOD failure.** `results/metrics.md:18-31`. TCN+SCP OOD coverage averages 0.4089 with clean-to-OOD drop 0.5237; weighted TCN SCP is worse at 0.3444/drop 0.5859.
6. **OPEN — WR/IW weight stability and informativeness.** `src/evaluate.py:46`, `src/evaluate.py:411`, `results/metrics.md:7-31`. With `n_cal=45`, clean ESS fraction has minimum 0.1404 and median 0.4239; 21/30 clean runs are below the prespecified 0.5 threshold and 23/30 have an infinite interval. All 30 weighted OOD runs are infinite-width. Coverage 1.0 there is vacuous, not success.
7. **OPEN — practical nonidentifiability and unvalidated frozen priors.** `src/identifiability.py:151-188`, `results/identifiability.json`. Rank is 9/10 (or 9/11 with transport), and confounded parameters have infinite uncertainty. Freezing is the correct software policy; the prior values still require hardware measurement.
8. **FIXED in scope (`299eac7`) and supply isolation (`e891596`), OPEN experimentally — synthetic-data tautology.** `src/mismatch_study.py:1-7`, `src/mismatch_study.py:154`, `results/mismatch_ablation.md:14`. The study asks whether learners respond to a mechanism planted by the simulator author. It proves only pipeline behavior. It does not prove that real strips contain that residual mechanism, that the residual is causal, or that gray-box gains transfer. Worse, RMSE barely changes from mismatch scale 0 to 2.
9. **FIXED in hardware/calibration contract (`b2612eb`), OPEN on hardware and distinct from the synthetic benchmark — endpoint and calibration semantics.** `src/data_pipeline.py:25-28`, `src/data_pipeline.py:211-280`, `src/calibration.py:406-410`, `src/evaluate.py:368`, `src/synthetic.py:156-169`. Hardware truth is a prespecified observed raw `[895,905] s` mean, not an equilibrium value. However, the reported 30-split synthetic benchmark still scores against the simulator’s noise-free 900 s signal (`true_I_900`); it is not hardware-observed truth. Concentration-to-intensity is an endpoint-response curve, not direct `C_b→I`; optics parameters require measured bound density.
10. **OPEN — hook false negatives are untested.** `src/synthetic.py:8-10`, `src/CLAUDE.md:61`. 900 s is an endpoint, not equilibrium. High-dose hook can produce weak/absent signal and false negatives; the current synthetic range excludes the documented hook bracket.
11. **OPEN — a clean checkout cannot validate the committed fingerprints without recreating an untracked dataset binary.** `.gitignore:9`, `src/evaluate.py:216`. Every manifest hashes `data/synthetic/traces.pt`, but that file is ignored and not committed. Source/config/metadata can regenerate the tensors; exact byte-for-byte post-freeze regeneration was not demonstrated because the destructive entry point was not rerun. Clean-checkout fingerprint reproduction is **UNSURE**.

### MINOR

12. **OPEN — timing is not a clean benchmark.** `results/runs/split_007.csv:23`. Seed 7 was interrupted/backgrounded and recorded total model times up to 965.6 s; its split took 2024.2 s. Results are valid, but wall-clock timing aggregates are contaminated by scheduling delay.
13. **OPEN — aggregate presentation omissions.** `src/evaluate.py:779-785`. Exact CP bounds exist per run, but aggregate rows leave CI fields blank; aggregate decision-time median is also blank. A pooled exact interval would be scientifically inappropriate under reused clustered assignments, but the Markdown should explain the blank fields more directly.
14. **OPEN — hardware capture execution.** `capture/record_strip.py:338`. Static/default validation exists; real Pi camera, illumination, thermal drift, ROI stability, and 910 s acquisition are **UNSURE**.

### Twelve adversarial judge questions and answers

1. **Where is the real strip data?** Nowhere. Current efficacy evidence is synthetic only.
2. **Why use a gray-box when the TCN wins?** Current results provide no performance reason; the gray-box is scientifically interesting but not empirically superior.
3. **Did you leak `C_f0`?** Runtime tensor/signature and mutation proofs say no for both point-model families.
4. **What conformal guarantee survives grouped deployment?** Only the conditional standard theorem under exchangeability; grouped day/lot results are empirical sensitivity analysis.
5. **Are the exact 95% intervals cluster-robust?** No. They are exact for each trace-level binomial count, descriptive under group dependence.
6. **Does WR-CP solve OOD shift?** Not usefully here. It produces 100% OOD coverage through infinite intervals in all 30 assignments.
7. **Did the residual discover biology?** No. It learned/evaluated simulator-authored mismatch; scale response is weak.
8. **Why are physical rates frozen?** Joint fitting is practically singular (`k_on↔B_max≈1`). Hardware must validate the fixed values.
9. **Is 900 s equilibrium?** No. It is an endpoint; hardware truth is the observed `[895,905] s` raw mean.
10. **What about the hook effect?** Excluded. High-dose false negatives require a dedicated dilution series.
11. **Does a concentration curve calibrate optics?** No. It is an endpoint-response curve unless bound density is independently measured.
12. **How independent was the work?** Git records the code changes, but student intellectual ownership, mentor contribution, AI assistance, and hardware execution must be documented honestly for judges; software cannot prove authorship.

## 6. RESULTS (fresh current-code run)

### Artifact validation

Actual terminal output:

```text
VALID_SPLIT_PAIRS 30
RUN_ROWS 720 UNIQUE_KEYS_PER_SPLIT [24]
STATUSES {'success': 720}
FINGERPRINTS [1]
METRICS_ROWS 768 RUN 720 MEAN 24 SD 24
BELOW_TARGET 235
INFINITE_INTERVAL_ROWS 318
LOW_ESS_ROWS 174
FAILED_ROWS 0
MANIFESTS 30 CSVS 30
```

“FINGERPRINTS [1]” means one fingerprint within each split; fingerprints differ appropriately by split seed. All source/data/runtime/config digests validated through `load_validated_split`.

Reproducibility limitation: this validation used the present workspace’s `data/synthetic/traces.pt`. That exact hashed binary is ignored/untracked, so a clean checkout cannot validate the manifests until regenerating it; whether regeneration produces the identical serialized SHA-256 is **UNSURE**.

Retained actual evaluator CLI tail:

```text
split 30/30: persisted in 91.0s (total 86.6 min)
        model  rmse_dn   mae_dn  coverage  mean_width_dn
      graybox 5.514240 4.642324  0.923704      20.304452
 physics_only 7.007913 5.604418  0.914815      26.072671
residual_only 5.774532 4.887327  0.923704      21.835560
          tcn 4.206905 3.402385  0.932593      17.582884
wrote results/metrics.csv
wrote results/metrics.md
```

### Full requested primary metrics

Means over 30 assignments; SDs follow in parentheses. `∞`/undefined are real, not filtered.

| Model + interval | RMSE DN | MAE DN | Coverage | Width DN | Abstention | Full accuracy | Selective accuracy | Mean decision `t*` | Decided by 60 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Physics-only + SCP | 7.0079 (4.1655) | 5.6044 (3.1229) | .9148 (.0686) | 26.0727 (19.0759) | 1.0000 | .8585 | undefined | ∞ | 0 |
| Residual-only + SCP | 5.7745 (.9502) | 4.8873 (.7106) | .9237 (.0869) | 21.8356 (6.0732) | 1.0000 | .8422 | undefined | ∞ | 0 |
| Gray-box + SCP | 5.5142 (1.1100) | 4.6423 (.7211) | .9237 (.0845) | 20.3045 (7.0855) | 1.0000 | .8215 | undefined | ∞ | 0 |
| TCN + SCP | **4.2069 (2.3005)** | **3.4024 (2.0245)** | .9326 (.1075) | **17.5829 (6.1492)** | 1.0000 | **.9156** | undefined | ∞ | 0 |
| Gray-box WR + WR-CP | 5.6339 (1.1019) | 4.7089 (.7277) | .9252 (.0694) | ∞ | 1.0000 | .8222 | undefined | ∞ | 0 |
| TCN WR + WR-CP | 3.8157 (2.0144) | 3.0981 (1.8755) | .9244 (.0896) | ∞ | .9689 | .9363 | 1.0000 on the tiny retained subset | ∞ | .0385 |

The decisive paired clean SCP comparison is gray-box minus TCN:

```text
rmse mean_delta=1.3073355 median_delta=1.8012924 graybox_better_count=3 ties=0 n=30
mae mean_delta=1.2399388 median_delta=1.6319696 graybox_better_count=3 ties=0 n=30
coverage mean_delta=-0.0088889 median_delta=0 graybox_better_count=14 ties=5 n=30
mean_width mean_delta=2.7215678 median_delta=2.6416759 graybox_better_count=10 ties=0 n=30
```

Run-level exact CP95 bounds are stored for every success. Across primary clean rows, lower bounds range as low as 0.4878–0.6291 depending on model/run and upper bounds range up to 1.0. No pooled exact CI is claimed because assignments reuse groups.

### OOD coverage/drop and WR stability

| Model | Method | OOD coverage | Clean→OOD drop | OOD width | OOD infinite rows |
| --- | --- | ---: | ---: | ---: | ---: |
| Gray-box | SCP | .8637 | .0600 | 20.3045 | 0/30 |
| TCN | SCP | .4089 | .5237 | 17.5829 | 0/30 |
| Gray-box WR | SCP | .8744 | .0411 | 20.2616 | 0/30 |
| TCN WR | SCP | .3444 | .5859 | 16.4413 | 0/30 |
| Gray-box | IW-CP | 1.0000 | -.0681 | ∞ | 30/30 |
| TCN | IW-CP | 1.0000 | -.0837 | ∞ | 30/30 |
| Gray-box WR | WR-CP | 1.0000 | -.0748 | ∞ | 30/30 |
| TCN WR | WR-CP | 1.0000 | -.0756 | ∞ | 30/30 |

The negative weighted “drop” is not an improvement claim: clean weighted coverage is lower while OOD intervals are always infinite.

Actual ESS diagnostic output:

```text
clean: ESS min=6.3181, median=19.0741, mean=19.5078;
       ESS fraction min=.1404, median=.4239; low-ESS 21/30; infinite 23/30
OOD:   ESS min=16.8176, median=26.4542, mean=26.5078;
       ESS fraction min=.3737, median=.5879; low-ESS 8/30; infinite 30/30
```

### Exact `results/metrics.md`

```markdown
# KinetiFlow-CP evaluation metrics

Results aggregate 30 randomized, leakage-safe day/lot assignments. Values are means; see `metrics.csv` for every run and standard deviations.

## Primary clean-test comparison

| model | conformal | rmse_dn | mae_dn | coverage | mean_width_dn | abstention_rate | selective_diagnostic_accuracy | decided_by_60_rate | n_runs | n_success | n_failed | n_below_target | n_low_ess_warning | n_infinite_interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graybox | SCP | 5.5142 | 4.6423 | 0.9237 | 20.3045 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| physics_only | SCP | 7.0079 | 5.6044 | 0.9148 | 26.0727 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 13.0000 | 0.0000 | 0.0000 |
| residual_only | SCP | 5.7745 | 4.8873 | 0.9237 | 21.8356 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 10.0000 | 0.0000 | 0.0000 |
| tcn | SCP | 4.2069 | 3.4024 | 0.9326 | 17.5829 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| graybox_wr | WR-CP | 5.6339 | 4.7089 | 0.9252 | inf | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 11.0000 | 21.0000 | 23.0000 |
| tcn_wr | WR-CP | 3.8157 | 3.0981 | 0.9244 | inf | 0.9689 | 1.0000 | 0.0385 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 21.0000 | 23.0000 |

## Clean-to-OOD coverage drop

| model | conformal | coverage_drop_mean | coverage_drop_sd | n_paired | n_failed | n_missing |
| --- | --- | --- | --- | --- | --- | --- |
| graybox | IW-CP | -0.0681 | 0.0680 | 30 | 0 | 0 |
| graybox | SCP | 0.0600 | 0.1233 | 30 | 0 | 0 |
| graybox_wr | SCP | 0.0411 | 0.1150 | 30 | 0 | 0 |
| graybox_wr | WR-CP | -0.0748 | 0.0694 | 30 | 0 | 0 |
| physics_only | IW-CP | -0.1074 | 0.0805 | 30 | 0 | 0 |
| physics_only | SCP | 0.0837 | 0.1111 | 30 | 0 | 0 |
| residual_only | IW-CP | -0.0859 | 0.0942 | 30 | 0 | 0 |
| residual_only | SCP | 0.0467 | 0.1264 | 30 | 0 | 0 |
| tcn | IW-CP | -0.0837 | 0.0967 | 30 | 0 | 0 |
| tcn | SCP | 0.5237 | 0.3323 | 30 | 0 | 0 |
| tcn_wr | SCP | 0.5859 | 0.3422 | 30 | 0 | 0 |
| tcn_wr | WR-CP | -0.0756 | 0.0896 | 30 | 0 | 0 |

## Validity note

Clopper-Pearson intervals here are exact for trace-level binomial counts but are descriptive, not cluster-robust inference: held-out traces come from only three day/lot groups, the 30 assignments reuse the same 20 groups, and the OOD cohort is reused. SCP's theorem requires exchangeability; grouped day/lot effects do not establish it. WR-CP uses an independent unlabeled target-reference pool and never reads final test outcomes; its claim is limited to its overlap assumptions, and ESS is reported for every run.

## Failure rows (unfiltered)

No failed rows.

## Evaluation-only concentration diagnostic failures

No concentration diagnostic failures.
```

### Mismatch matrix

Retained actual mismatch CLI progress/tail:

```text
mismatch combined scale=0.00: 38.3s
mismatch combined scale=0.25: 37.6s
mismatch combined scale=0.50: 37.7s
mismatch combined scale=1.00: 38.0s
mismatch combined scale=2.00: 39.6s
mismatch supply   scale=1.00: 44.6s
wrote results/mismatch_ablation.csv
```

Actual `results/mismatch_ablation.md` table:

```markdown
| mechanism | mismatch_scale | graybox | physics_only | residual_only |
| --- | --- | --- | --- | --- |
| combined | 0.0000 | 6.9138 | 13.2905 | 7.5316 |
| combined | 0.2500 | 6.9198 | 13.3109 | 7.5397 |
| combined | 0.5000 | 6.9274 | 13.3314 | 7.5486 |
| combined | 1.0000 | 6.9875 | 13.3784 | 7.5987 |
| combined | 2.0000 | 7.0140 | 13.4604 | 7.6308 |
| supply | 1.0000 | 11.0815 | 18.7797 | 11.6438 |
```

Actual validation:

```text
MISMATCH_ROWS 18
STATUSES {'success': 18}
CASES [('combined', 0.0), ('combined', 0.25), ('combined', 0.5), ('combined', 1.0), ('combined', 2.0), ('supply', 1.0)]
MODELS ['graybox', 'physics_only', 'residual_only']
SEEDS [70000] GROUP_EFFECTS [0.0]
REQUESTED [80] [20]
```

What it proves: the code trains and evaluates all three dynamics variants under controlled perturbations and degrades under the supply shift. What it does not prove: real mechanism, gray-box superiority, biological discovery, clinical performance, or transfer. The near-flat in-family scale response is weak evidence even for sensitivity to the planted magnitude.

## 7. GO / NO-GO FOR PHASE 2 (hardware + real data)

**Verdict: conditional GO for a small hardware identifiability pilot only. NO-GO for full Phase 2, diagnostic claims, or fair/prize claims based on performance until the pilot passes.**

**Software readiness:** research software is ready enough for a controlled pilot: current tests pass; inputs are causal; raw endpoint truth is specified; results are resumable; leakage and conformal APIs fail closed. It is not production software. Real camera capture, sensor synchronization, illumination stability, and strip-reader repeatability are **UNSURE**.

**Project readiness:** not ready. There is no real evidence and the synthetic decisive comparison favors the TCN.

Before recording a single strip, all of these must be checkably true:

1. Freeze a dated protocol: strip SKU/lot, sample matrix/source, concentration preparation, 910 s capture, frame rate, raw ROI policy, T/RH instruments, `[895,905] s` endpoint, exclusion/failure rules, and no post-hoc smoothing for prediction.
2. Obtain written SRC/ethics/safety determination before any human-derived sample or prototype-on-person work. The cited IRIS PDF does not resolve every deidentified-specimen case; mark approval **UNSURE** until written.
3. Name the adult/mentor and, where applicable, Qualified Scientist; document student versus mentor versus AI contributions. A signed mentor is useful provenance but is not a general requirement stated in the cited IRIS PDF.
4. Bench-test camera locking, illumination, grey reference, timestamps, T/RH synchronization, 910 s duration, raw frame persistence, and endpoint-window completeness using nonbiological standards.
5. Measure or justify geometry/flow/optical priors independently; do not fit `k_on`, `B_max`, and optics from one trace.
6. Preregister day/lot grouping, calibration size, independent WR reference, untouched test cohort, external OOD cohort, and success thresholds. Do not reuse the same groups to make a confirmatory claim.
7. Include blanks, negative/positive controls, randomized run order, blinding, repeats, multiple days and lots, and an independent held-out lot.
8. Include a prespecified high-dose dilution series for hook false negatives; do not extrapolate from 0–125 mIU/mL synthetic data.
9. Require the pilot to show recoverable early information, finite stable intervals, usable abstention/decision rates, raw endpoint reproducibility, and a reason to retain the gray-box relative to the same TCN comparator.

Pilot stop conditions: endpoint CV or ROI drift outside preregistered limits; incomplete endpoint window; latent/prior nonidentifiability; calibration/test leakage; ESS fraction below 0.5 without a corrective design; infinite intervals or all-abstention at an operationally unacceptable rate; or no gray-box value over the TCN.

## 8. IRIS NATIONAL-FAIR 1st-PRIZE WIN PROBABILITY

These are adversarial judgmental estimates, **not empirically calibrated probabilities**. The cited IRIS guideline publishes submission/rule requirements but no numerical judging rubric or first-prize formula. ISEF’s rubric is only a proxy.

### (a) Current state: synthetic only

**1% (range 0.5–3%).** The project has a serious software pipeline and unusually honest uncertainty handling, but lacks the real assay, physical prototype validation, external data, usable decisions, and gray-box advantage that comparable diagnostic projects display. The current TCN result and vacuous weighted intervals are direct negatives.

### (b) After genuinely successful full Phase 2 with real data and a signed mentor

**15% (range 8–25%).** This assumes—not merely promises—a blinded, preregistered, multi-day/multi-lot, independently held-out hardware study; stable finite uncertainty; hook controls; ethics/SRC compliance; clear student ownership; and a substantive finding that survives the TCN comparison. If those do not occur, the probability stays near the current estimate.

The single highest-leverage action is **a preregistered blinded external multi-lot hardware validation, with the same TCN+SCP comparator and a genuinely untouched lot/site cohort**. Mentor signature alone is not the leverage; independent real evidence is.

Official comparison basis:

- [ISEF Grand Award judging criteria](https://www.societyforscience.org/isef/grand-award/criteria/): 100 points—question/problem 10, design/methodology 15, execution 20, creativity/impact 20, presentation 35. Execution rewards systematic data, reproducibility, appropriate statistics, sufficient evidence, or a working prototype tested across conditions. Student understanding, limitations, and independence matter.
- [IRIS 2025–26 guidelines](https://www.irisnationalfair.org/images/Guidelines_IRIS_Submissions.pdf): require a genuine scientific-method project, prescribed written sections, a ≤90 s student-only video, honest acknowledgements, and human-participant safeguards. The PDF has no numerical prize rubric and no general signed-mentor requirement.
- [Regeneron ISEF 2026 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2026-full-awards/): relevant peers include first-award MalariaX (AI-optomechatronic clinically traceable system), second-award “Colorimetric Lateral Flow Assay … Phase II,” third-award POCKET kinetic aptamer test, and fourth-award OncoScan-X low-cost uncertainty-aware hardware. The page gives titles/award levels, not enough protocol detail to infer their sample sizes or clinical accuracy.

## 9. WHAT SOFTWARE CANNOT FIX

- Absence of real strip kinetics, real matrices, biological variability, storage effects, manufacturing drift, and reagent aging.
- Whether frozen `k_wash`, `k_on`, `k_off`, `B_max`, geometry, and optics describe the selected commercial strip.
- Camera illumination, focus, auto-control lock, thermal drift, physical timing, ROI motion, grey-reference stability, and endpoint repeatability.
- Hook-effect onset and false-negative behavior for the exact assay/label chemistry.
- Matrix interference, cross-reactivity, nonspecific binding, clinical sensitivity/specificity, limit of detection, and external validity.
- Ethical/SRC approval, sample provenance, biosafety, informed consent, or whether a licensed/Qualified Scientist is required for the final protocol.
- Student intellectual ownership, mentor scope, and truthful disclosure of AI/software assistance.
- Exchangeability across future lots/sites or a conformal guarantee under unknown clustered shift.
- A scientifically meaningful reason to prefer the gray-box when the current TCN wins.
- Prize probability. No software or published rubric can certify it.

SOL FINAL REPORT COMPLETE

1. Preregister and obtain written safety/ethics/SRC approval for a small, blinded multi-day/multi-lot hardware identifiability pilot before recording a strip.
2. Bench-validate the 910 s raw capture, T/RH synchronization, fixed ROI/illumination, and `[895,905] s` endpoint with nonbiological standards.
3. Run the pilot with an untouched external lot and the same TCN+SCP comparator; stop if intervals remain infinite/all-abstaining or the gray-box adds no value.
4. Add the prespecified high-dose hook dilution series and independently measure the physical/optical quantities that cannot be identified from one trace.
5. Only after those pass, execute full Phase 2 with signed mentor/role documentation, locked analysis, grouped external validation, and no reuse of calibration/test outcomes.
