"""
synthetic.py
============
Synthetic lateral-flow-assay (LFA) data generator for KinetiFlow-CP v2.

Ground truth is the KNOWN-physics model in mechanistic_ode.py with the neural
residual set to zero (pure Lucas-Washburn + Langmuir), read out through the
separate optical MeasurementModel:

    I_obs(t) = alpha * C_b(t) + beta + Gaussian noise

On top of the known physics we inject a SMALL, KNOWN nonlinear perturbation into
the chemistry channels (C_f, C_b) only — a cooperative binding term, a high-dose
hook-like suppression at high analyte, and a mild temperature modulation of the
on-rate. This is deliberate MODEL MISMATCH: the hook term acts differently across
concentrations, so a pure-physics fit (Baseline A) cannot reproduce it by
rescaling {alpha, beta}, and the neural residual has a real, systematic signal to
learn. Mass is conserved (whatever is added to dC_b is removed from dC_f),
exactly like the true physics.

Experimental structure (needed for leakage-safe grouped splits in dataset.py):
  * 5 concentration levels: 0x, 0.5x, 1x, 2x, 5x of a nominal mIU/mL threshold.
  * days and lots are laid out in three DISJOINT blocks so that no day and no lot
    is shared between the train / calibration / test partitions dataset.py will
    later recover. Each trace carries (concentration_level, day, lot, T_ambient,
    RH, true 900 s equilibrium intensity).

Output (under data/synthetic/):
  * traces.pt  : a dict of tensors (t grid, I_obs, clean signal, metadata).
  * metadata.csv : the same per-trace metadata in tidy tabular form.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import Tensor, nn
from torchdiffeq import odeint

import priors as P
from mechanistic_ode import MechanisticODE, MeasurementModel


# --------------------------------------------------------------------------- #
#  Configuration                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class SyntheticConfig:
    # --- concentrations ---
    nominal_mIU_per_mL: float = 25.0                 # clinical hCG threshold scale
    conc_levels: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0)

    # --- optics (true values the trainer must recover; larger alpha than the
    #     identifiability nominal so the line spans a realistic DN range) ---
    alpha_true: float = 2000.0                       # DN per ug/cm^2
    beta_true: float = 25.0                          # baseline DN
    noise_frac: float = 0.013                        # noise std as frac of dyn. range

    # --- known nonlinear model-mismatch perturbation (chemistry only) ---
    #  extra_bind = base_bind * (temp_fac + coop_gain*C_b - hook_gain*C_f): a
    #  bounded modulation of the physical binding rate. It multiplies base_bind
    #  (which vanishes at C_b -> B_max), so C_b stays admissible. The hook term
    #  -hook_gain*C_f SUPPRESSES binding at high analyte (a high-dose-hook-like
    #  effect); because it acts differently across concentrations, a single
    #  {alpha, beta} rescale of pure physics CANNOT absorb it -> the residual has
    #  a real, non-trivial signal to learn.
    coop_gain: float = 4.0         # cooperative boost, per ug/cm^2 of C_b
    hook_gain: float = 0.06        # high-dose hook suppression, per ng/mL of C_f
    temp_coeff: float = 0.10       # fractional on-rate change per +10 C above 30 C

    # --- environmental covariates (sampled per trace) ---
    T_nominal: float = 30.0
    T_std: float = 2.0
    RH_nominal: float = 55.0
    RH_std: float = 6.0

    # --- integration grid ---
    t_end: float = 900.0
    n_t: int = 91                                    # 10 s resolution
    early_window_s: float = 60.0
    L0: float = 5.0                                  # front at read window (>0!)

    # --- experimental layout: DISJOINT day/lot blocks per intended split ---
    #  (dataset.py rediscovers these blocks from the data; it does not trust them)
    train_days: Tuple[int, ...] = (0, 1, 2, 3)
    cal_days: Tuple[int, ...] = (4, 5)
    test_days: Tuple[int, ...] = (6, 7)
    train_lots: Tuple[int, ...] = (0, 1, 2)
    cal_lots: Tuple[int, ...] = (3,)
    test_lots: Tuple[int, ...] = (4,)
    train_reps: int = 2            # reps per (day, lot, level) in the train block
    cal_reps: int = 4
    test_reps: int = 4

    seed: int = 12345


# --------------------------------------------------------------------------- #
#  Ground-truth dynamics = known physics + known perturbation                 #
# --------------------------------------------------------------------------- #
class TruthODE(nn.Module):
    """Wraps a frozen, residual-free MechanisticODE (the known physics) and adds a
    small KNOWN nonlinear perturbation to the chemistry channels only."""

    def __init__(self, core: MechanisticODE, coop_gain: float, hook_gain: float,
                 temp_coeff: float):
        super().__init__()
        self.core = core
        self.coop_gain = float(coop_gain)
        self.hook_gain = float(hook_gain)
        self.temp_coeff = float(temp_coeff)

    def set_covariates(self, T_ambient: float, RH: float) -> None:
        self.core.set_covariates(T_ambient, RH)

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        d = self.core(t, z)                       # pure physics (residual == 0)
        L, C_f, C_b = z.unbind(dim=-1)

        # Known model-mismatch, applied as extra (de)binding so mass is conserved.
        # Modulates the physical binding rate; vanishes as C_b -> B_max so the
        # trajectory stays admissible.
        base_bind = self.core.k_on * C_f * (self.core.B_max - C_b)
        temp_fac = self.temp_coeff * (self.core.T_ambient - 30.0) / 10.0
        coop = self.coop_gain * C_b               # cooperative acceleration
        hook = self.hook_gain * C_f               # high-dose hook suppression
        extra_bind = base_bind * (temp_fac + coop - hook)

        dL = d[..., 0]
        dC_f = d[..., 1] - extra_bind
        dC_b = d[..., 2] + extra_bind
        return torch.stack([dL, dC_f, dC_b], dim=-1)


def build_truth() -> Tuple[TruthODE, MeasurementModel, SyntheticConfig]:
    """Convenience builder used by tests: (truth dynamics, optics, default cfg)."""
    cfg = SyntheticConfig()
    core = _residual_free_core()
    truth = TruthODE(core, cfg.coop_gain, cfg.hook_gain, cfg.temp_coeff)
    meas = MeasurementModel(alpha=cfg.alpha_true, beta=cfg.beta_true)
    return truth, meas, cfg


def _residual_free_core() -> MechanisticODE:
    """Known-physics core: identifiable-mode model with the residual zeroed out."""
    core = MechanisticODE.identifiable()
    with torch.no_grad():
        for p in core.residual.parameters():
            p.zero_()
    core.freeze_residual(True)
    return core


# --------------------------------------------------------------------------- #
#  Generation                                                                 #
# --------------------------------------------------------------------------- #
def _iter_layout(cfg: SyntheticConfig):
    """Yield (day, lot, reps) for each disjoint block. Days and lots never cross
    blocks, guaranteeing dataset.py can split with zero day/lot leakage."""
    blocks = [
        (cfg.train_days, cfg.train_lots, cfg.train_reps),
        (cfg.cal_days, cfg.cal_lots, cfg.cal_reps),
        (cfg.test_days, cfg.test_lots, cfg.test_reps),
    ]
    for days, lots, reps in blocks:
        for day in days:
            for lot in lots:
                yield day, lot, reps


def generate(cfg: SyntheticConfig | None = None) -> Dict[str, Tensor]:
    """Generate the full synthetic dataset. Returns a dict of tensors."""
    cfg = cfg or SyntheticConfig()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)          # accurate ground-truth solve
    try:
        gen = torch.Generator().manual_seed(cfg.seed)
        core = _residual_free_core()
        truth = TruthODE(core, cfg.coop_gain, cfg.hook_gain, cfg.temp_coeff)
        meas = MeasurementModel(alpha=cfg.alpha_true, beta=cfg.beta_true)
        for p in meas.parameters():
            p.requires_grad_(False)                 # data-gen: no gradients needed

        t = torch.linspace(0.0, cfg.t_end, cfg.n_t)

        # Dynamic range: 0x baseline vs the strongest level at equilibrium.
        dyn_range = _dynamic_range(truth, meas, cfg, t)
        noise_std = cfg.noise_frac * dyn_range

        I_list: List[Tensor] = []
        Iclean_list: List[Tensor] = []
        cf0_list, lvl_list, day_list, lot_list = [], [], [], []
        T_list, RH_list, y900_list = [], [], []

        for day, lot, reps in _iter_layout(cfg):
            for lvl in cfg.conc_levels:
                mIU = lvl * cfg.nominal_mIU_per_mL
                cf0 = P.mIU_per_mL_to_ng_per_mL(mIU)
                for _ in range(reps):
                    T_amb = cfg.T_nominal + cfg.T_std * torch.randn((), generator=gen)
                    RH = cfg.RH_nominal + cfg.RH_std * torch.randn((), generator=gen)
                    T_amb = float(T_amb.clamp(24.0, 36.0))
                    RH = float(RH.clamp(35.0, 75.0))

                    truth.set_covariates(T_amb, RH)
                    z0 = torch.tensor([cfg.L0, cf0, 0.0])
                    z = odeint(truth, z0, t, method="dopri5", rtol=1e-7, atol=1e-9)
                    I_clean = meas(z[..., 2])
                    noise = noise_std * torch.randn(I_clean.shape, generator=gen)
                    I_obs = I_clean + noise

                    I_list.append(I_obs)
                    Iclean_list.append(I_clean)
                    cf0_list.append(cf0)
                    lvl_list.append(lvl)
                    day_list.append(day)
                    lot_list.append(lot)
                    T_list.append(T_amb)
                    RH_list.append(RH)
                    y900_list.append(float(I_clean[-1]))

        data = {
            "t": t.to(torch.float32),
            "I_obs": torch.stack(I_list).to(torch.float32),          # [N, T]
            "I_clean": torch.stack(Iclean_list).to(torch.float32),   # [N, T]
            "C_f0": torch.tensor(cf0_list, dtype=torch.float32),
            "concentration_level": torch.tensor(lvl_list, dtype=torch.float32),
            "day": torch.tensor(day_list, dtype=torch.long),
            "lot": torch.tensor(lot_list, dtype=torch.long),
            "T_ambient": torch.tensor(T_list, dtype=torch.float32),
            "RH": torch.tensor(RH_list, dtype=torch.float32),
            "true_I_900": torch.tensor(y900_list, dtype=torch.float32),
            "noise_std": torch.tensor(float(noise_std), dtype=torch.float32),
            "dyn_range": torch.tensor(float(dyn_range), dtype=torch.float32),
            "alpha_true": torch.tensor(cfg.alpha_true, dtype=torch.float32),
            "beta_true": torch.tensor(cfg.beta_true, dtype=torch.float32),
        }
        return data
    finally:
        torch.set_default_dtype(prev_dtype)


def _dynamic_range(truth: TruthODE, meas: MeasurementModel,
                   cfg: SyntheticConfig, t: Tensor) -> float:
    """Equilibrium DN span between the 0x and the strongest level (nominal covs)."""
    truth.set_covariates(cfg.T_nominal, cfg.RH_nominal)
    top = max(cfg.conc_levels)
    spans = []
    for lvl in (0.0, top):
        cf0 = P.mIU_per_mL_to_ng_per_mL(lvl * cfg.nominal_mIU_per_mL)
        z0 = torch.tensor([cfg.L0, cf0, 0.0])
        z = odeint(truth, z0, t, method="dopri5", rtol=1e-7, atol=1e-9)
        spans.append(float(meas(z[-1, 2])))
    return abs(spans[1] - spans[0])


# --------------------------------------------------------------------------- #
#  Persistence                                                                #
# --------------------------------------------------------------------------- #
def save(data: Dict[str, Tensor], out_dir: str | Path) -> Path:
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    pt_path = out / "traces.pt"
    torch.save(data, pt_path)

    # Tidy per-trace metadata CSV (no trace columns; those live in traces.pt).
    csv_path = out / "metadata.csv"
    cols = ["concentration_level", "day", "lot", "T_ambient", "RH",
            "C_f0", "true_I_900"]
    N = data["I_obs"].shape[0]
    lines = ["idx," + ",".join(cols)]
    for i in range(N):
        row = [str(i)] + [f"{float(data[c][i]):.6g}" for c in cols]
        lines.append(",".join(row))
    csv_path.write_text("\n".join(lines) + "\n")
    return pt_path


# --------------------------------------------------------------------------- #
#  Sanity check: early-window concentration separation                        #
# --------------------------------------------------------------------------- #
def early_window_separation(data: Dict[str, Tensor], early_window_s: float = 60.0):
    """Per-trace mean of I_obs over 0..early_window_s, grouped by concentration.

    Returns (between_level_spread, within_level_noise, ratio, per_level_means).
    between_level_spread = std of the per-level mean early-window intensities.
    within_level_noise   = mean over levels of the within-level std.
    """
    t = data["t"]
    mask = t <= early_window_s
    early_mean = data["I_obs"][:, mask].mean(dim=1)          # [N]
    levels = data["concentration_level"]

    uniq = sorted(set(float(x) for x in levels.tolist()))
    level_means, within_stds = [], []
    for lv in uniq:
        sel = levels == lv
        vals = early_mean[sel]
        level_means.append(float(vals.mean()))
        within_stds.append(float(vals.std(unbiased=False)))

    between = float(torch.tensor(level_means).std(unbiased=False))
    within = float(torch.tensor(within_stds).mean())
    ratio = between / within if within > 0 else float("inf")
    return between, within, ratio, dict(zip(uniq, level_means))


# =========================================================================== #
#  HOOK-REGIME PANEL — test AND control line, spanning into antigen excess    #
# =========================================================================== #
#  WHY THIS EXISTS
#      The high-dose ("hook") effect is the most dangerous failure mode of a
#      sandwich hCG strip: at extreme antigen the test line goes FAINT OR BLANK,
#      so a pregnant sample reads NEGATIVE. Everything above this banner models
#      the reliable dose range only (<= 125 mIU/mL); the generator below extends
#      the same physics into antigen excess and adds the CONTROL line, so
#      hook_detector.py has labelled kinetics to be tested against.
#
#  MECHANISM MODELLED (sandwich failure, two INDEPENDENT saturations)
#      A visible test line needs   capture-Ab -- hCG -- AuNP-detector-Ab.
#      In antigen excess, free hCG saturates BOTH partners separately:
#        (a) detector side  - free hCG occupies the AuNP conjugate's arms, so the
#            conjugate arrives already blocked and cannot bridge;
#        (b) capture side   - free hCG occupies capture sites unaccompanied by a
#            conjugate, so the site is spent without producing colour.
#      Because a sandwich needs BOTH partners free, the efficiency is the PRODUCT
#      of the two Langmuir blocking factors, eta = eta_det * eta_cap, which falls
#      off like 1/C_f^2 in deep excess. Free hCG additionally DISPLACES conjugate
#      out of sandwiches that already formed, which is what makes the test line
#      fall *during* a run rather than merely plateau low.
#
#  TIME MATTERS (this is what the detector keys on)
#      The bulk sample plug floods the lines over tens of seconds, so at extreme
#      dose a test line first FORMS (leading edge, still sub-saturating) and then
#      DECAYS as the excess arrives -- the rise-then-fall that Rey et al. 2017
#      (Anal. Chem. 89:5095) showed separates the hook regime kinetically, via a
#      geometric derivative of T/C below 1 (i.e. T/C falling over time).
#
#  CONTROL LINE (Ross et al. 2020, Anal. Chem., 10.1021/acs.analchem.0c03740)
#      The control line captures surplus conjugate. Antigen-saturated conjugate
#      escapes that capture, so the control line ALSO weakens at very high
#      analyte -- and its loss sets in at a LOWER dose than the test line's
#      ("control-line loss precedes test-line loss", docs/hCG_LFA_parameters_
#      report.md Section 3). Modelled here as a suppressed control BUILD RATE
#      (lower plateau), not as an active decay, so the control line still rises
#      within a run while the test line falls -- preserving the sign of the T/C
#      temporal slope that the primary rule uses.
#
#  HONEST SCOPE
#      These are MODELLED signatures, not measured ones. The ~40 IU/mL onset is
#      STRIP-SPECIFIC (Sathishkumar & Toley 2020, top of the end-point range;
#      frank hook >~500 IU/mL; the repo's own uncertainty note brackets the onset
#      at 40-1000 IU/mL). No control-line kinetics were measured for this strip.
#      Confirm on physical strips before trusting any threshold here.
# --------------------------------------------------------------------------- #
@dataclass
class HookConfig:
    """Antigen-excess + control-line parameters for the hook panel.

    Concentrations are ng/mL internally (the ODE's unit); the literature anchors
    are quoted in IU/mL, converted with the 9.3 mIU/ng constant in priors.py.
    """
    # --- dose ladder, as multiples of SyntheticConfig.nominal_mIU_per_mL (25) ---
    #  0.5x-5x reproduce the reliable panel; 20x-400x walk up to the onset;
    #  1600x = 40 IU/mL (onset), 20000x = 500 IU/mL (frank hook), 40000x = 1000
    #  IU/mL (top of the repo's plausible-onset bracket).
    hook_levels: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 400.0,
                                      1600.0, 4000.0, 20000.0, 40000.0)
    reps_per_level: int = 20

    # --- hook onset (STRIP-SPECIFIC; Sathishkumar & Toley 2020) ---------------
    hook_onset_IU_per_mL: float = 40.0        # >40 IU/mL = top of end-point range
    frank_hook_IU_per_mL: float = 500.0       # frank hook

    # --- sandwich-failure constants (half-blocking doses, in units of the onset)
    #  eta = [K_det/(K_det+C)] * [K_cap/(K_cap+C)]: both partners must be free.
    K_det_rel: float = 1.5        # detector-arm blocking, x onset conc
    K_cap_rel: float = 1.5        # capture-site blocking, x onset conc
    K_disp_rel: float = 1.0       # antigen-driven displacement, x onset conc
    k_disp: float = 0.15          # max displacement rate [1/s] of bound conjugate
    #  Displacement is AVIDITY-gated (Hill n=2): a bridged conjugate is held
    #  bivalently, so free antigen only wins once it is in real excess. This
    #  keeps displacement negligible in the reliable range (<10^-5 of its max at
    #  13 ng/mL) instead of quietly eroding the low-dose traces.
    disp_hill: float = 2.0
    #  The cooperative mismatch term was calibrated over the reliable range only
    #  (C_b ~ 0-0.06). Saturate it there rather than extrapolating a small-signal
    #  term to C_b ~ B_max, where it would become a 5x boost on the binding rate
    #  and paper over the very sandwich failure being modelled.
    coop_C_b_ref: float = 0.06

    # --- control line ---------------------------------------------------------
    #  The control line captures from the FINITE conjugate bolus, so it builds
    #  while the bolus passes and then PLATEAUS -- that stability is what makes
    #  it usable as the kinetic reference denominator in T/C. Because capture is
    #  supply-limited (not capacity-limited), antigen-blocked conjugate lowers
    #  the control PLATEAU rather than merely slowing the fill: that is the
    #  Ross 2020 amplitude loss. Captured gold does not un-capture, so the line
    #  is non-decreasing apart from slow k_off.
    tau_ctrl: float = 40.0        # sets the control amplitude (plateau ~ B_max)
    tau_bolus: float = 60.0       # conjugate bolus duration at the line [s]
    B_max_ctrl: float = 1.0       # control-line capacity (arb. surface units)
    k_off_ctrl: float = 1e-5      # control-line dissociation [1/s]
    K_ctrl_rel: float = 0.5       # control suppression starts BELOW the test-line
                                  #   onset (Ross 2020: control loss precedes)
    u_ctrl: float = 0.6           # max fractional suppression of control build
    alpha_ctrl: float = 220.0     # control-line optics [DN per surface unit]
    beta_ctrl: float = 25.0       # control-line blank baseline [DN]

    # --- transport ceiling (Da ~ 42: capture is mass-transport limited) -------
    v_max_transport: float = 0.05  # max capture rate [surface units / s]

    # --- plug arrival + conjugate depletion -----------------------------------
    tau_arrival_ctrl: float = 30.0  # control line sits downstream -> later
    #  The conjugate is a FINITE bolus released from the conjugate pad; the
    #  sample reservoir is effectively inexhaustible. So the antigen-to-conjugate
    #  ratio AT THE LINE grows through the run as the bolus is consumed and
    #  washed downstream. This is what makes blocking WORSEN with time -- the
    #  reason the hook test line falls during a run instead of merely sitting
    #  low, i.e. the kinetic signature Rey 2017 reports. At reliable-range doses
    #  the ratio never approaches K_det/K_cap, so those traces are unaffected.
    tau_ratio: float = 150.0      # antigen:conjugate ratio grows as 1 + t/tau

    # --- observation grid (video-rate; denser than the 10 s forecast grid) -----
    t_end: float = 900.0
    n_t: int = 181                # 5 s resolution
    noise_frac: float = 0.013     # same fractional noise as the main generator

    seed: int = 4242

    def onset_ng_per_mL(self) -> float:
        """Hook onset expressed in the ODE's concentration unit (ng/mL)."""
        return P.mIU_per_mL_to_ng_per_mL(self.hook_onset_IU_per_mL * 1000.0)


class HookTruthODE(nn.Module):
    """Known physics + antigen-excess sandwich failure + a control-line channel.

    State is z = [L, C_f, C_b, C_c]: the usual front / free analyte / bound
    labelled complex, plus C_c = conjugate captured at the CONTROL line.

    Relation to `TruthODE`: every mismatch term is carried over, but the two that
    were calibrated on the reliable range only are CLAMPED at the top of that
    range instead of being extrapolated:
      * `coop_gain * C_b` -- a <=24% modulation for C_b ~ 0-0.06, but a 5x boost
        on the binding rate if run out to C_b ~ B_max, which would paper over the
        very sandwich failure being modelled;
      * `-hook_gain * C_f` -- a LINEAR small-signal stand-in for antigen excess,
        valid to ~13 ng/mL; extrapolated it drives the binding rate NEGATIVE.
    Clamping both makes this generator a strict SUPERSET of `TruthODE`: below the
    reliable-range ceiling the two agree to solver tolerance, and above it the
    saturating `eta` factor plus displacement -- bounded at any dose -- take over
    as the antigen-excess mechanism.
    """

    def __init__(self, core: MechanisticODE, cfg: SyntheticConfig, hcfg: HookConfig):
        super().__init__()
        self.core = core
        self.coop_gain = float(cfg.coop_gain)
        self.hook_gain = float(cfg.hook_gain)
        self.temp_coeff = float(cfg.temp_coeff)
        self.h = hcfg
        # Ceiling of the range those two terms were calibrated on = the highest
        # dose the main generator produces.
        self.C_f_reliable = P.mIU_per_mL_to_ng_per_mL(
            max(cfg.conc_levels) * cfg.nominal_mIU_per_mL)
        onset = hcfg.onset_ng_per_mL()
        self.K_det = hcfg.K_det_rel * onset
        self.K_cap = hcfg.K_cap_rel * onset
        self.K_disp = hcfg.K_disp_rel * onset
        self.K_ctrl = hcfg.K_ctrl_rel * onset

    def set_covariates(self, T_ambient: float, RH: float) -> None:
        self.core.set_covariates(T_ambient, RH)

    def _arrival(self, t: Tensor, tau: float) -> Tensor:
        """Fraction of the bulk sample plug that has reached a line by time t."""
        return -torch.expm1(-t / tau)               # 1 - exp(-t/tau), stable

    def blocking_conc(self, t: Tensor, C_f: Tensor,
                      tau_arr: float | None = None) -> Tensor:
        """Effective BLOCKING antigen concentration seen at a line at time t.

        Blocking is IMMEDIATE where the analyte already is: t = 0 means the front
        has reached the read window (see CLAUDE.md), so antigen present there
        blocks from the first instant -- the molecules that bind and the
        molecules that block are the same ones, and one cannot lag the other.
        What grows with time is the antigen-to-CONJUGATE ratio, as the finite
        bolus is spent (HookConfig.tau_ratio). `tau_arr` adds a plug-arrival
        delay for a line that sits physically downstream (the control line).
        Monotone in t, so blocking only worsens during a run.
        """
        ramp = 1.0 if tau_arr is None else self._arrival(t, tau_arr)
        return ramp * (1.0 + t / self.h.tau_ratio) * C_f

    def transport_limited(self, rate: Tensor) -> Tensor:
        """Cap a capture rate at the mass-transport ceiling.

        docs/hCG_LFA_parameters_report.md puts this strip at Damkohler ~42 (range
        0.6-630), i.e. capture is MASS-TRANSPORT limited: analyte cannot be
        captured faster than it is delivered, so the bilinear k_on*C_f term of
        the core ODE -- fine over the reliable range it was posed for -- must not
        be extrapolated to hook doses, where it would fill the line in under a
        second. Smooth saturation at `v_max`, which is ~2 orders of magnitude
        above any reliable-range rate and so leaves that range intact.
        """
        return rate / (1.0 + rate.abs() / self.h.v_max_transport)

    def sandwich_efficiency(self, C_eff: Tensor) -> Tensor:
        """eta in [0,1]: probability both sandwich partners are free.

        Product of two independent Langmuir blocking factors -> ~1 in the
        reliable range, ~ (K_det*K_cap)/C^2 in deep antigen excess.
        """
        return (self.K_det / (self.K_det + C_eff)) * (self.K_cap / (self.K_cap + C_eff))

    def control_availability(self, C_eff: Tensor) -> Tensor:
        """Fraction of conjugate still capturable by the control-line antibody."""
        return 1.0 - self.h.u_ctrl * (C_eff / (self.K_ctrl + C_eff))

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        L, C_f, C_b, C_c = z.unbind(dim=-1)
        d3 = self.core(t, torch.stack([L, C_f, C_b], dim=-1))   # pure physics

        # Blocking antigen at the test line: present from t=0, then gaining on
        # the depleting conjugate.
        C_eff = self.blocking_conc(t, C_f)

        # Binding as the core computed it, then modulated. The known mismatch
        # (cooperative + temperature) and the sandwich efficiency both scale the
        # SAME physical binding term, so mass conservation is unaffected.
        base_bind = self.core.k_on * C_f * (self.core.B_max - C_b)
        temp_fac = self.temp_coeff * (self.core.T_ambient - 30.0) / 10.0
        coop = self.coop_gain * C_b.clamp(max=self.h.coop_C_b_ref)   # see cfg note
        hook_lin = self.hook_gain * C_f.clamp(max=self.C_f_reliable)
        eta = self.sandwich_efficiency(C_eff)
        eff_bind = self.transport_limited(
            base_bind * eta * (1.0 + temp_fac + coop - hook_lin))
        extra_bind = eff_bind - base_bind          # correction to the core's rate

        # Antigen-driven displacement: free hCG saturates the detector arm of an
        # ALREADY-BOUND conjugate, breaking the bridge; the AuNP leaves with the
        # flow. This is what makes the test line FALL during a run at high dose.
        r = (C_eff / self.K_disp) ** self.h.disp_hill
        displace = self.h.k_disp * (r / (1.0 + r)) * C_b

        dL = d3[..., 0]
        dC_f = d3[..., 1] - extra_bind + displace  # mass conserved: C_b -> C_f
        dC_b = d3[..., 2] + extra_bind - displace

        # Control line: surplus conjugate captured downstream, from a bolus that
        # arrives and is then spent. Capture is SUPPLY-limited, so the plateau
        # scales with the capturable fraction -> antigen-saturated conjugate
        # lowers the control amplitude (Ross 2020) instead of just delaying it.
        C_eff_c = self.blocking_conc(t, C_f, self.h.tau_arrival_ctrl)
        avail = self.control_availability(C_eff_c)
        flux = self._arrival(t, self.h.tau_arrival_ctrl) * torch.exp(-t / self.h.tau_bolus)
        dC_c = (self.h.B_max_ctrl / self.h.tau_ctrl) * flux * avail \
            - self.h.k_off_ctrl * C_c
        return torch.stack([dL, dC_f, dC_b, dC_c], dim=-1)


def generate_hook_panel(cfg: SyntheticConfig | None = None,
                        hcfg: HookConfig | None = None) -> Dict[str, Tensor]:
    """Generate a dose panel spanning the reliable range INTO antigen excess.

    Returns a dict of tensors with, per trace, both line signals and the ground-
    truth hook label:
      I_test / I_ctrl : [N, T] noisy test- and control-line intensity [DN]
      I_test_clean / I_ctrl_clean : the same without measurement noise
      is_hook         : [N] bool, True iff the simulated dose is at or above the
                        (STRIP-SPECIFIC) hook onset -- the label the detector is
                        scored against, assigned by CONCENTRATION, never by any
                        feature the detector looks at.
      mIU_per_mL / IU_per_mL / C_f0 : the simulated dose in three units.
    """
    cfg = cfg or SyntheticConfig()
    hcfg = hcfg or HookConfig()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        gen = torch.Generator().manual_seed(hcfg.seed)
        core = _residual_free_core()
        truth = HookTruthODE(core, cfg, hcfg)
        meas = MeasurementModel(alpha=cfg.alpha_true, beta=cfg.beta_true)
        for p in meas.parameters():
            p.requires_grad_(False)

        t = torch.linspace(0.0, hcfg.t_end, hcfg.n_t)
        onset_mIU = hcfg.hook_onset_IU_per_mL * 1000.0

        rows: List[Tensor] = []
        crows: List[Tensor] = []
        mIU_list, cf0_list, lvl_list, hook_list = [], [], [], []
        T_list, RH_list = [], []

        for lvl in hcfg.hook_levels:
            mIU = lvl * cfg.nominal_mIU_per_mL
            cf0 = P.mIU_per_mL_to_ng_per_mL(mIU)
            for _ in range(hcfg.reps_per_level):
                T_amb = float((cfg.T_nominal + cfg.T_std
                               * torch.randn((), generator=gen)).clamp(24.0, 36.0))
                RH = float((cfg.RH_nominal + cfg.RH_std
                            * torch.randn((), generator=gen)).clamp(35.0, 75.0))
                truth.set_covariates(T_amb, RH)
                z0 = torch.tensor([cfg.L0, cf0, 0.0, 0.0])
                z = odeint(truth, z0, t, method="dopri5", rtol=1e-7, atol=1e-9)
                rows.append(meas(z[..., 2]))
                crows.append(hcfg.alpha_ctrl * z[..., 3] + hcfg.beta_ctrl)
                mIU_list.append(mIU)
                cf0_list.append(cf0)
                lvl_list.append(lvl)
                hook_list.append(mIU >= onset_mIU)
                T_list.append(T_amb)
                RH_list.append(RH)

        I_test_clean = torch.stack(rows)
        I_ctrl_clean = torch.stack(crows)
        # Reader noise is a property of the INSTRUMENT, not of the dose panel, so
        # it is scaled to the reliable-range span (blank -> top reliable level)
        # exactly as the main generator does. Scaling it to the panel-wide span
        # instead would inflate it ~20x -- enough to bury every reliable-range
        # trace in noise and make blank traces look like decaying lines.
        lvl_t = torch.tensor(lvl_list)
        top_reliable = max(cfg.conc_levels)
        blank_sel, top_sel = lvl_t == 0.0, lvl_t == top_reliable
        if bool(blank_sel.any() and top_sel.any()):
            reliable_span = abs(float(I_test_clean[top_sel][:, -1].mean()
                                      - I_test_clean[blank_sel][:, -1].mean()))
        else:
            reliable_span = float(I_test_clean.max() - I_test_clean.min())
        n_test = hcfg.noise_frac * reliable_span
        n_ctrl = hcfg.noise_frac * float(I_ctrl_clean.max() - I_ctrl_clean.min())
        I_test = I_test_clean + n_test * torch.randn(I_test_clean.shape, generator=gen)
        I_ctrl = I_ctrl_clean + n_ctrl * torch.randn(I_ctrl_clean.shape, generator=gen)

        f32 = torch.float32
        return {
            "t": t.to(f32),
            "I_test": I_test.to(f32),
            "I_ctrl": I_ctrl.to(f32),
            "I_test_clean": I_test_clean.to(f32),
            "I_ctrl_clean": I_ctrl_clean.to(f32),
            "C_f0": torch.tensor(cf0_list, dtype=f32),
            "mIU_per_mL": torch.tensor(mIU_list, dtype=f32),
            "IU_per_mL": torch.tensor([m / 1000.0 for m in mIU_list], dtype=f32),
            "concentration_level": torch.tensor(lvl_list, dtype=f32),
            "is_hook": torch.tensor(hook_list, dtype=torch.bool),
            "T_ambient": torch.tensor(T_list, dtype=f32),
            "RH": torch.tensor(RH_list, dtype=f32),
            "noise_test": torch.tensor(n_test, dtype=f32),
            "noise_ctrl": torch.tensor(n_ctrl, dtype=f32),
            "hook_onset_mIU_per_mL": torch.tensor(onset_mIU, dtype=f32),
        }
    finally:
        torch.set_default_dtype(prev_dtype)


# --------------------------------------------------------------------------- #
#  Main: generate, save, and print the pilot separation criterion             #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    cfg = SyntheticConfig()
    data = generate(cfg)

    out_dir = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    pt_path = save(data, out_dir)

    N = data["I_obs"].shape[0]
    n_days = len(set(data["day"].tolist()))
    n_lots = len(set(data["lot"].tolist()))
    print("== synthetic LFA dataset ==")
    print(f"traces           : {N}")
    print(f"timepoints       : {data['t'].numel()} over 0..{cfg.t_end:.0f} s")
    print(f"days / lots       : {n_days} / {n_lots}")
    print(f"dynamic range    : {float(data['dyn_range']):.2f} DN "
          f"(alpha={cfg.alpha_true:.0f}, beta={cfg.beta_true:.0f})")
    print(f"noise std        : {float(data['noise_std']):.3f} DN "
          f"({cfg.noise_frac*100:.0f}% of dyn. range)")
    print(f"saved            : {pt_path}")

    between, within, ratio, means = early_window_separation(data, cfg.early_window_s)
    print("\n== early-window (0-60 s) concentration separation ==")
    for lv, m in means.items():
        print(f"   level {lv:>4}x : mean early I = {m:8.3f} DN")
    print(f"\nbetween-level spread : {between:.3f} DN")
    print(f"within-level noise   : {within:.3f} DN")
    print(f"ratio (want > 3x)    : {ratio:.2f}x")
    print("SEPARATION:", "PASS" if ratio > 3.0 else "FAIL")

    # --- hook panel smoke check (in memory; NOT saved next to traces.pt) -------
    hcfg = HookConfig(reps_per_level=2)
    hp = generate_hook_panel(cfg, hcfg)
    ht, hc = hp["I_test"], hp["I_ctrl"]
    hook = hp["is_hook"]
    print("\n== hook-regime panel (test + control line) ==")
    print(f"traces           : {ht.shape[0]}  ({int(hook.sum())} hook / "
          f"{int((~hook).sum())} non-hook)")
    print(f"dose span        : {float(hp['IU_per_mL'].min()):.3g} - "
          f"{float(hp['IU_per_mL'].max()):.0f} IU/mL   "
          f"(onset {hcfg.hook_onset_IU_per_mL:.0f} IU/mL, STRIP-SPECIFIC)")
    print(f"{'dose IU/mL':>11s} {'hook':>5s} {'peak T':>8s} {'T(900s)':>8s} "
          f"{'C(900s)':>8s}")
    for lv in hcfg.hook_levels:
        sel = hp["concentration_level"] == lv
        print(f"{float(hp['IU_per_mL'][sel][0]):11.3f} "
              f"{str(bool(hook[sel][0])):>5s} {float(ht[sel].max()):8.1f} "
              f"{float(ht[sel][:, -1].mean()):8.1f} "
              f"{float(hc[sel][:, -1].mean()):8.1f}")
    # The hook is a NON-MONOTONIC dose response: the top dose must read LOWER
    # than the top reliable-range dose, or no false negative is being modelled.
    top_rel = ht[hp["concentration_level"] == max(cfg.conc_levels)][:, -1].mean()
    top_hook = ht[hp["concentration_level"] == max(hcfg.hook_levels)][:, -1].mean()
    print(f"\ntop hook dose reads {float(top_hook):.1f} DN vs "
          f"{float(top_rel):.1f} DN at the top reliable dose")
    print("HOOK NON-MONOTONICITY:", "PASS" if top_hook < top_rel else "FAIL")
