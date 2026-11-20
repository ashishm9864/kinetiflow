# hCG traces in the code and docs: inventory and proposed plan (21 Nov 2026)

Status: **inventory only. Nothing has been changed, moved or renamed.** The plan in part 3 waits
for the team's OK.

Branches searched: `auto-batch`, `ns1-series`, `phone-app` (search terms `hcg`, `mIU`,
`chorionic`, case-insensitive; `git grep` on each branch). The hCG traces are **identical on all
three branches**. `phone-app` changes only `phone_capture/server.py` and one README line, and adds
two planning documents that mention hCG once each. The study files (`src/pilot_analysis.py`,
`src/data_pipeline.py`, `scripts/analyze_ns1_series.py`, `docs/PREREG_NS1_v1.md`) are identical
to tag `ns1-study-safe-2026-11-20` on `auto-batch`.

## 1. What affects anything presented

| Presented thing | hCG trace in it | Affects a number? |
|---|---|---|
| IRIS paper, 13 Oct 2026 (v1 simulation study) | The whole v1 model: hCG constants in `src/priors.py`, the v1 simulator, `data/synthetic/` in mIU/mL, the v1 parameter report | **Yes, by design.** It is the paper's content and must stay reproducible |
| Pilot outputs (`summary.json`, `report.md` from `pilot_analysis.py`), including the 59 cassettes in `report_bundle_2026-11-20.zip` and the phone app's result ZIP | Field `"legacy_hcg_model_used": false`; sentence "No disease diagnosis or hCG model was used." | **No.** Wording only. The pilot code imports nothing from the model (checked: `pilot_analysis`, `data_pipeline` and all `auto_*` modules import only standard and image libraries) |
| Calibration report and auto-batch results (21 Nov) | None in the report text. The bundled `summary.json` files carry the field above | No |
| Phone app on `phone-app` (fair backup) | Server docstring "does not ... invoke an hCG checkpoint"; result ZIP has the pilot field and sentence. The phone screen shows no hCG text | No |
| README (public repository) | Model section: "Physical constants are frozen at literature values in `src/priors.py` (sources: `docs/hCG_LFA_parameters_report.md`)" | No (describes v1) |
| NS1 pre-registration draft (`docs/PREREG_NS1_v1.md`) | Background sentence on the v1 simulation study | No. Study file, stays unchanged |

**No hCG constant feeds any November pilot number.**

## 2. Every trace, by kind

### Constants and names in code

| File | What | Used by |
|---|---|---|
| `src/priors.py` (16 mentions) | `MW_HCG_G_PER_MOL = 37_000`, `MIU_PER_NG_HCG = 9.3`, `mIU_per_mL_to_ng_per_mL`, `ng_per_mL_to_mIU_per_mL`, `D_HCG` (defined, unused), docstrings "free/bound hCG", "hCG-LFA onset unmeasured", k_on unit conversion with the hCG molar mass in `production_values()` | Everything that imports `priors` |
| `src/mechanistic_ode.py` (5) | `P.MW_HCG_G_PER_MOL` in the surface-to-bulk coupling and mass balance; comment "bound hCG"; demo start `mIU_per_mL_to_ng_per_mL(125.0)` | v1 model, `train.py`, `evaluate.py`, `refine.py` |
| `src/synthetic.py` (8) | v1 simulator: levels in mIU/mL (`nominal_mIU_per_mL = 25`), `MW_HCG` coupling, "clinical range (0–125 mIU/mL)", hCG wording in the docstring | Writes `data/synthetic/` |
| `src/identifiability.py` (3) | `CONC_FACTOR` from `MW_HCG`; `CF0_VALUES` in mIU/mL | Identifiability analysis (paper) |
| `src/diagnostics.py` (3) | `MW_HCG` coupling | Model diagnostics (paper) |
| `src/datasets_registry.py` (1) | `_NG_PER_LEVEL` from `nominal_mIU_per_mL / 9.3` | v1 dataset registry |
| `src/mismatch_study.py` (1) | Caveat text "commercial hCG strips" | Mismatch study (paper) |
| `src/train.py`, `src/evaluate.py`, `src/refine.py` | No hCG word, but import `priors`; `train.py` stores `P.prior_signature()` in checkpoints and refuses a mismatch | v1 training |

### Field and wording in `src/pilot_analysis.py` (study file)

- Line 3, docstring: "This workflow deliberately does not load the legacy hCG-trained checkpoints."
- Line 192: `"legacy_hcg_model_used": False` in every `summary.json`.
- Line 345: report sentence "No disease diagnosis or hCG model was used."
- Read by `scripts/analyze_pilot_batch.py:128`, which refuses a summary unless the field is `False`.
- Asserted in `tests/test_pilot_analysis.py:84`, `tests/test_pilot_batch.py:25`, `tests/test_phone_server.py:70`.

### Comments and other code

- `phone_capture/server.py:4` docstring; `phone_capture/README.md:5` ("the old hCG-trained ...").

### Docs

- `docs/hCG_LFA_parameters_report.md` (46 mentions; already marked superseded in its header, kept for the paper).
- `docs/parameters.csv` (16; 30 rows of v1 hCG parameters).
- `docs/PRIORS_PROVENANCE.md` (23; the v1 → v2 provenance audit; it plans NS1 values for k_on, k_off and molar mass from "the pasted table", and k_w from our own cassettes).
- `README.md:65` (link to the hCG report as the source of the constants).
- `docs/PREREG_NS1_v1.md:13` (study file; background sentence; no change).
- `docs/ai_log/claude_code.md` (2; history, no change).
- `phone-app` only: `docs/PHONE_APP_BRIEF.md`, `docs/ai_log/phone_app_plan_2026-11-18.md` (1 each; file lists).

### Data, checkpoints, outputs

- `data/synthetic/config.json`, `metadata.csv`, `traces.pt` (tracked): v1 simulated traces, levels in mIU/mL. Default path of `src/dataset.py`; written by `src/synthetic.py`.
- **No trained checkpoints exist**: `checkpoints/` is ignored and absent on disk, and no `.pt`/`.ckpt` model file is tracked on any branch.
- `results/nested/datasets/*.pt` (untracked, ignored): v1 simulated benchmark datasets on this computer only.

### Tests

- `tests/test_science.py:116, 161, 173`: `P.MW_HCG_G_PER_MOL`, `P.mIU_per_mL_to_ng_per_mL(125.0)` (physics invariants that hold for any constants).
- The three pilot tests above (the field name).

## 3. Proposed plan (waits for OK)

1. **Generic analyte names with NS1 values and sources.** In `src/priors.py`: `MW_HCG_G_PER_MOL` →
   `MW_ANALYTE_G_PER_MOL`, `D_HCG` → `D_ANALYTE`. The mIU/mL helpers go to the archive (v2 levels are
   in ng/mL). Comments say "analyte". Values, each with its source in the code and in
   `docs/PRIORS_PROVENANCE.md`:
   - molar mass 38 kDa from the antigen certificate. **Needed:** does 38 kDa count the monomer?
     Secreted NS1 is a hexamer, which changes every molar conversion about six-fold.
   - k_on, k_off from Lebani et al. 2017 (SPR). **Needed:** the table rows (antibody, serotype,
     k_on, k_off, K_D). I will not type rate constants from memory.
   - D_ANALYTE from Stokes–Einstein for the stated molar mass and oligomer state.
   - B_max stays the v1 value, labelled virtual (no kit capacity is known).
   All model callers (`mechanistic_ode`, `synthetic`, `identifiability`, `diagnostics`,
   `datasets_registry`, tests) switch to the generic names in the same commit.
2. **Flow constant from our own videos.** `results.csv` already has, per cassette, when the front
   reaches the test line and the control line (seconds after start), and where the lines and the
   well are in the picture (pixels). k_w = L · dL/dt can be measured in px²/s now. Converting it to mm²/s needs ruler measurements
   on one cassette:
   - result-window length (mm);
   - sample-well centre to test line (mm);
   - test line to control line (mm);
   - strip width visible in the window (mm).
   The test-to-control distance also checks the 81.9 px C-to-T used for the regions.
3. **Archive, don't delete.** `git mv` into `archive/v1_simulation/`:
   - the v1 constants, as `priors_v1.py`;
   - `hCG_LFA_parameters_report.md` and `parameters.csv`;
   - `data/synthetic/`;
   - v1 checkpoints: there are none to move. `results/nested/datasets/*.pt` are untracked; they
     stay where they are unless you want them copied in.

   Its `README.md` reads: "Used only for the 13 Oct 2026 paper. Superseded; not used by any current
   analysis." A test fails if any file outside `archive/` imports from it. Because `src/` then uses
   the NS1 values, the paper is reproduced from a git tag, not from `src/`. I propose a lightweight
   tag `paper-iris-2026-10-13` on the commit the paper used (`bb4da40`, "Clean up repository for
   publication", 14 Oct, is the candidate; **please confirm**). A tag rewrites nothing.
4. **Rename as one separate commit** (the single study-file exception):
   - `legacy_hcg_model_used` → `legacy_simulation_model_used` in `pilot_analysis.py`;
   - its docstring becomes "legacy simulation-trained checkpoints";
   - its report sentence becomes "No disease diagnosis or simulation-trained model was used.";
   - `analyze_pilot_batch.py` accepts either key, so earlier outputs still validate; the three
     tests are updated.

   Proof: three videos (one short Old CAD, one two-cassette iPhone, one long OnePlus) are analysed
   before and after with identical regions and start. The run must show byte-identical `trace.csv`
   (SHA-256 listed), and `summary.json` and `report.md` may differ only in the key and that one
   sentence (diff shown). Branch: `auto-batch`. `phone-app` stays untouched (fair backup). `app-auto`
   and `model-v2` get the commit by cherry-pick only if you say so.
5. No history rewrite, no push. The full test suite must pass after each commit.
