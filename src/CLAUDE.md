# KinetiFlow-CP v2

## What this is

KinetiFlow-CP forecasts the observed 900 s optical endpoint of a commercial hCG
lateral-flow assay from the 0–60 s optical trace plus measured ambient
temperature and relative humidity. The 900 s value is a prespecified endpoint,
not a thermodynamic-equilibrium claim. Both the latent gray-box model and the
matched TCN receive only `ForecastInputs(t, I_early, T_ambient, RH)`; true
concentration, synthetic `C_f0`, day, lot, targets, and post-window observations
are evaluation-only.

## Build and run

- Runtime: PyTorch + `torchdiffeq`; training dispatches through the continuous
  adjoint.
- Production solver settings: adaptive `dopri5`, `rtol=1e-5`, `atol=1e-7`, with
  matching adjoint tolerances.
- Install: `pip install -r requirements.txt`.
- Run a module self-test: `python src/<module>.py`.
- Run the guardrails: `python -m unittest discover -s tests -v`.

## Architecture and units

The physical state is `z = [L, C_f, C_b]`:

- `L`: fluid-front position [mm]. Lucas-Washburn is
  `dL/dt = k_wash/L`, equivalently `L(t)^2-L0^2=2*k_wash*t`. It is not a
  square-root derivative. `L0` must be strictly positive.
- `C_f`: free hCG concentration [ng/mL].
- `C_b` and `B_max`: bound hCG and occupied-site amount density [nmol/m^2].

Reversible chemistry is expressed as one net surface flux
`J = J_on-J_off` [nmol m^-2 s^-1]. The same flux drives `dC_b/dt=J` and bulk
depletion after explicit capture-area/effective-volume conversion:
`dC_f/dt=-(dV/dt/V)C_f-(A*MW_hCG/V)J`. This stoichiometric coupling is what
closes the synthetic mass balance. The neural residual may alter only the
on/off flux multipliers; it cannot alter `L`, independently create or destroy
analyte, or touch the optical mapping.

The recognition encoder infers the unknown initial latent concentration from
the deployable early trace and T/RH. The optical measurement model is applied
after integration. A concentration-to-intensity standard curve is only an
endpoint-response diagnostic; it cannot identify `I(C_b)` or initialize
`MeasurementModel`. Measurement-model parameters may be exposed only when the
calibration x-axis is independently measured bound density [nmol/m^2].

## Non-negotiable scientific constraints

- Production freezes `k_wash`, `k_on`, `k_off`, and `B_max` at the signed values
  in `priors.py`; checkpoint loading rejects prior tampering. These literature
  and virtual-geometry values are assumptions, not fitted real-strip kinetics.
- The local identifiability analysis uses early-window observations and unknown
  per-trace initial concentration. Rank-deficient directions are reported with
  infinite uncertainty, not finite pseudoinverse error bars.
- Splits are grouped jointly by experimental day and strip lot. Grouped
  deployment is not ordinary exchangeability, so no unconditional SCP coverage
  guarantee is claimed. WR-CP uses a disjoint multi-source reference role and an
  independent unlabeled target-reference pool; interval APIs never receive test
  outcomes.
- A high-dose hook produces a weak/absent test line at high analyte
  concentration: a high-dose false negative, not a late-reading false positive.
- Hardware truth is observable: the mean normalized raw optical readout over
  the prespecified `[895, 905] s` window from a capture extending through at
  least 910 s. Centered smoothing is for visualization only and must not feed
  either the early input or endpoint target.

## Documentation authority

`docs/STATUS_phase1.md` is a historical pre-repair audit. It must not be used as
the current implementation description. The completed evidence and scientific
verdict belong in `docs/SOL_FINAL_REPORT.md`.

## Style

- Type hints and short docstrings on public functions.
- Prefer small, testable functions and explicit data contracts.
- Never use browser local storage or hidden state.
