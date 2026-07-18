"""
hook_detector.py
================
HIGH-DOSE (HOOK) EFFECT detector for KinetiFlow-CP v2 — a FALSE-NEGATIVE guard.

WHY THIS MODULE EXISTS
    In a sandwich hCG assay the coloured test line needs a complete bridge:

        capture-Ab  --  hCG  --  AuNP-detector-Ab

    In antigen excess, free hCG saturates the two partners SEPARATELY — it
    occupies the detector conjugate's arms before it arrives, and it occupies
    capture sites unaccompanied by any conjugate. Neither partner is left free to
    bridge, so the sandwich fails to form and the test line goes faint or blank.
    A massively positive sample therefore reads NEGATIVE. That is the single most
    dangerous failure a pregnancy strip can produce, and no amount of calibrated
    uncertainty on the equilibrium forecast will catch it: the forecast is
    confidently, precisely wrong. Interval width does not diagnose antigen
    excess, so this detector is a SEPARATE evidence channel, wired into
    conformal.py as its own abstention reason.

THE KINETIC SIGNATURE (why video beats an end-point read)
    Rey et al. 2017 (Anal. Chem. 89:5095) showed the hook regime is separable
    from the test/control line KINETICS even when the end-point reading is not:
    when the geometric derivative of T/C is < 1 — i.e. the test-to-control ratio
    FALLS over time — the concentration is very high. That is the primary rule
    implemented here.

    The mechanism behind the fall: the conjugate is a finite bolus released from
    the conjugate pad, while the sample reservoir is effectively inexhaustible.
    The antigen-to-conjugate ratio at the line therefore CLIMBS through the run,
    so blocking worsens with time; a hook test line first forms (leading edge,
    still sub-saturating) and then decays. A normal test line only ever grows.

    This is also the only way to tell a frank hook from a true negative. Both
    end at a blank test line; only the hook trace RISES FIRST. An end-point
    reader cannot make that distinction — a kinetic one can, which is the whole
    argument for reading the strip as a video.

CONTROL LINE (Ross et al. 2020, 10.1021/acs.analchem.0c03740)
    The control line captures surplus conjugate, so it also weakens at very high
    analyte, and its loss sets in at a LOWER dose than the test line's. That
    makes a suppressed control line corroborating evidence for hook — but it is
    CONFOUNDED with a plain invalid strip (bad flow, dead conjugate), which is
    why it is reported as its own flag and never used as the sole trigger.

RULES IMPLEMENTED
    primary  (needs both lines) : geometric derivative of T/C < 1 over a window
        in which the control line is developed enough to be a stable reference.
        Made noise-robust by requiring the log-slope to be negative by at least
        `n_sigma` of its own standard error.
    fallback (test line only)   : an anomalously low / decreasing test-line
        trajectory — a significantly falling log-slope, or a fall from an earlier
        peak. Used when the control line is missing, not yet developed, or still
        ramping (a reference has to hold still to be a reference). It is also
        what separates a frank hook from a true negative.

TIMING — THE CHECK IS SLOWER THAN THE FORECAST (see self-test [3])
    Capture on this strip is mass-transport limited (Da ~ 42, docs/hCG_LFA_
    parameters_report.md), so the sandwich failure develops over MINUTES. The
    detector needs ~180 s of video to reach full sensitivity; at the 60 s the
    equilibrium forecaster uses it catches essentially nothing, because a hook
    trace is still rising then and simply looks like a weak positive. So this
    gate runs on a longer window than the forecast it guards — it does not make
    a 60 s forecast hook-safe on its own.

HONEST SCOPE — READ BEFORE TRUSTING A NUMBER
    * Everything here is validated on SYNTHETIC control-line behaviour that WE
      MODELLED (synthetic.HookTruthODE). No control-line kinetics were measured
      for this strip; the conjugate-depletion mechanism that drives the T/C fall
      is a modelling choice consistent with Rey 2017's reported signature, not a
      fitted result. The real hook signature MUST be confirmed on physical strips
      before any of these thresholds are trusted.
    * The ~40 IU/mL onset (Sathishkumar & Toley 2020) is STRIP-SPECIFIC — it is
      the top of that strip's end-point range, with frank hook >~500 IU/mL. The
      repo's own uncertainty note brackets the plausible onset at 40-1000 IU/mL.
      It is NOT a universal constant, and the labels this module is scored
      against inherit that convention.
    * Sensitivity/specificity below are measured against labels assigned BY
      SIMULATED CONCENTRATION, so they measure agreement with a modelled onset,
      not clinical accuracy.

Run the self-test:  python src/hook_detector.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
#  Configuration                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class HookDetectorConfig:
    """Thresholds for the hook rules. All times in seconds, intensities in DN."""

    # --- window for the primary T/C rule ------------------------------------
    #  Starts once the control line is developed enough to be a stable
    #  denominator, and runs to the end of what has been observed.
    t_lo: float = 120.0
    t_hi: float = 600.0

    # --- baseline / detection floors ----------------------------------------
    baseline_t: float = 10.0      # frames below this are the blank pedestal
    min_net_DN: float = 3.0       # net signal below this is "no line"
    log_floor_DN: float = 0.5     # floor before taking logs (keeps ln finite)

    # --- primary rule (geometric derivative of T/C) --------------------------
    geom_deriv_max: float = 1.0   # Rey 2017: < 1 (T/C falling) => hook regime
    n_sigma: float = 2.0          # require the log-slope to be this many SEs
                                  #   below zero, so noise alone cannot fire it

    # --- control-line usability + suppression --------------------------------
    ctrl_min_DN: float = 25.0     # below this the control is not a usable
                                  #   reference -> fall back to test-line only
    ctrl_max_growth: float = 1.5  # ... and neither is a control still ramping:
                                  #   if it grows by more than this factor across
                                  #   the window, the slope of T/C is reporting
                                  #   the CONTROL's rise, not the test line's
                                  #   behaviour. A reference has to hold still.
    ctrl_weak_frac: float = 0.55  # control below this fraction of the expected
                                  #   plateau is flagged weak (Ross 2020) — also
                                  #   the classic "invalid test" signature
    ctrl_ref_DN: float = 220.0    # expected developed control amplitude [DN];
                                  #   INSTRUMENT-SPECIFIC, set from a blank strip

    # --- fallback rule (test line only) --------------------------------------
    peak_drop_frac: float = 0.25  # fall from an earlier peak, as a fraction of
                                  #   that peak, that counts as a hook decay
    min_peak_DN: float = 15.0     # the line must actually have formed for a
                                  #   "fall from peak" to mean anything
    peak_n_sigma: float = 6.0     # ... and must clear this many noise sigma,
                                  #   estimated FROM THE TRACE. Without it, the
                                  #   max of a pure-noise blank looks like a peak
                                  #   that later "falls", and every blank strip
                                  #   gets flagged as a hook.

    # --- risk score shaping ---------------------------------------------------
    risk_flag_at: float = 0.5     # score at/above this <=> is_hook True
    risk_gain: float = 1.2        # logistic steepness in units of sigma


@dataclass
class HookVerdict:
    """Per-trace hook assessment."""
    is_hook: bool                 # flag: treat as possible antigen excess
    risk: float                   # 0-1 hook-risk score (NOT a calibrated prob.)
    rule: str                     # which rule decided: 'T/C', 'test-only', 'none'
    tc_geom_deriv: float          # geometric derivative of T/C, per second
    tc_window_ratio: float        # total multiplicative change of T/C over window
    tc_z: float                   # log-slope of T/C in units of its own SE
    test_geom_deriv: float        # geometric derivative of the test line
    test_z: float                 # log-slope of the test line, in SEs
    peak_drop: float              # (peak - final) / peak on the test line
    test_net: float               # final net test-line signal [DN]
    ctrl_net: float               # final net control-line signal [DN]
    control_usable: bool          # was the control a usable reference?
    control_weak: bool            # control suppressed (hook corroboration OR
                                  #   an invalid strip — see module docstring)

    def reason(self) -> str:
        """One-line human-readable explanation."""
        if not self.is_hook:
            return "no hook evidence"
        if self.rule == "T/C":
            return (f"T/C falling (geometric derivative {self.tc_geom_deriv:.4f} "
                    f"< 1, {abs(self.tc_z):.1f} sigma)")
        bits = []
        if self.test_z <= -1e-9:
            bits.append(f"test line decreasing ({abs(self.test_z):.1f} sigma)")
        if self.peak_drop > 0:
            bits.append(f"fell {self.peak_drop:.0%} from an earlier peak")
        return "test-line-only: " + (", ".join(bits) or "anomalous trajectory")


# --------------------------------------------------------------------------- #
#  Small numeric helpers                                                      #
# --------------------------------------------------------------------------- #
def _asnp(x) -> np.ndarray:
    """Coerce a torch.Tensor / array-like to a float64 numpy array (detached)."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64)
    except ImportError:
        pass
    return np.asarray(x, dtype=np.float64)


def log_slope(t: np.ndarray, y: np.ndarray, floor: float
              ) -> Tuple[float, float]:
    """OLS slope of ln(y) against t, with its standard error.

    Returns (slope [1/s], stderr [1/s]). The slope is the continuous growth rate
    whose exponential is the GEOMETRIC DERIVATIVE; stderr lets the caller demand
    that a decline be larger than the noise before acting on it. Returns
    (0, inf) when there are too few points to fit or the fit is degenerate.
    """
    t, y = _asnp(t), _asnp(y)
    n = t.size
    if n < 3:
        return 0.0, float("inf")
    ly = np.log(np.maximum(y, floor))
    tc = t - t.mean()
    denom = float(np.sum(tc * tc))
    if denom <= 0.0:
        return 0.0, float("inf")
    slope = float(np.sum(tc * (ly - ly.mean())) / denom)
    resid = ly - (ly.mean() + slope * tc)
    dof = n - 2
    if dof <= 0:
        return slope, float("inf")
    s2 = float(np.sum(resid ** 2)) / dof
    se = float(np.sqrt(max(s2, 0.0) / denom))
    return slope, (se if se > 0 else float("inf"))


def geometric_derivative(t, y, floor: float = 0.5) -> float:
    """Geometric (multiplicative) derivative of y over t: exp(d ln y / dt).

    Rey et al. 2017's discriminant. A value < 1 means y is DECREASING; > 1 means
    increasing; == 1 means flat. Per second.
    """
    slope, _ = log_slope(_asnp(t), _asnp(y), floor)
    return float(np.exp(slope))


def _baseline(t: np.ndarray, I: np.ndarray, cfg: HookDetectorConfig) -> float:
    """Blank pedestal: the line intensity before any line has developed.

    Uses the MINIMUM of the early frames, not their median. At hook doses the
    test line can rise by hundreds of DN within a single frame, so a median over
    the same frames absorbs real signal into the "baseline" and drives the net
    trace negative later in the run -- which then clamps at the log floor and
    fabricates a cliff in T/C. A line only ever ADDS intensity to the pedestal,
    so the early minimum is the right estimator; it is biased low by about one
    noise sigma, which is conservative here.
    """
    early = I[t <= cfg.baseline_t]
    return float(np.min(early)) if early.size else float(I[0])


def noise_sigma(I) -> float:
    """Robust per-trace reader-noise estimate [DN], from successive differences.

    Uses the MAD of first differences, so a smooth underlying trajectory of any
    shape contributes almost nothing and the estimate reflects frame-to-frame
    noise alone. Lets the peak gate scale with the actual reader instead of a
    hard-coded DN threshold that is meaningless on an unfamiliar instrument.
    """
    I = _asnp(I)
    if I.size < 3:
        return 0.0
    dif = np.diff(I)
    mad = float(np.median(np.abs(dif - np.median(dif))))
    return 1.4826 * mad / np.sqrt(2.0)


# --------------------------------------------------------------------------- #
#  Kinetic signatures                                                         #
# --------------------------------------------------------------------------- #
def hook_signatures(t, I_test, I_ctrl=None, cfg: Optional[HookDetectorConfig] = None
                    ) -> Dict[str, float]:
    """Compute the test- and control-line kinetic signatures over the window.

    `I_ctrl` may be None (or all-blank), in which case only the test-line
    signatures are populated and `control_usable` is False.

    Both lines are BASELINE-CORRECTED to net signal above the blank pedestal
    before any ratio or logarithm is taken: an additive offset would otherwise
    distort every multiplicative rate. Returns a flat dict of features.
    """
    cfg = cfg or HookDetectorConfig()
    t = _asnp(t)
    I_test = _asnp(I_test)

    win = (t >= cfg.t_lo) & (t <= cfg.t_hi)
    if win.sum() < 3:                      # window too thin -> use all we have
        win = np.ones_like(t, dtype=bool)

    base_t = _baseline(t, I_test, cfg)
    net_test = I_test - base_t

    # Peak-relative drop is measured over EVERYTHING observed up to the window
    # end, not just inside the window: the transient rise that distinguishes a
    # frank hook from a true negative happens early.
    upto = t <= cfg.t_hi
    seg = net_test[upto]
    peak = float(seg.max()) if seg.size else 0.0
    final = float(seg[-1]) if seg.size else 0.0
    sigma = noise_sigma(I_test)
    peak_ok = peak > max(cfg.min_peak_DN, cfg.peak_n_sigma * sigma)
    peak_drop = float((peak - final) / peak) if peak_ok else 0.0
    # Did a test line ever form? A trace that never rose above the detection
    # floor has no sandwich to have failed.
    line_developed = peak > max(cfg.min_net_DN, cfg.peak_n_sigma * sigma)

    ts, tse = log_slope(t[win], net_test[win], cfg.log_floor_DN)
    out = {
        "test_geom_deriv": float(np.exp(ts)),
        "test_slope": ts,
        "test_z": ts / tse if np.isfinite(tse) and tse > 0 else 0.0,
        "test_net": final,
        "test_peak": peak,
        "peak_drop": peak_drop,
        "noise_sigma": sigma,
        "line_developed": bool(line_developed),
        "control_usable": False,
        "control_weak": False,
        "ctrl_net": 0.0,
        "ctrl_growth": float("nan"),
        "tc_geom_deriv": float("nan"),
        "tc_window_ratio": float("nan"),
        "tc_slope": 0.0,
        "tc_z": 0.0,
    }

    if I_ctrl is None:
        return out

    I_ctrl = _asnp(I_ctrl)
    base_c = _baseline(t, I_ctrl, cfg)
    net_ctrl = I_ctrl - base_c
    ctrl_win = net_ctrl[win]
    ctrl_level = float(np.median(ctrl_win)) if ctrl_win.size else 0.0
    out["ctrl_net"] = float(net_ctrl[upto][-1]) if upto.any() else 0.0
    out["control_weak"] = bool(ctrl_level < cfg.ctrl_weak_frac * cfg.ctrl_ref_DN)

    # The control line is only a usable REFERENCE once it has developed AND
    # settled: before that, T/C is a ratio to noise or to a moving denominator.
    cs, _ = log_slope(t[win], np.maximum(ctrl_win, cfg.log_floor_DN), cfg.log_floor_DN)
    ctrl_growth = float(np.exp(cs * (t[win].max() - t[win].min())))
    out["ctrl_growth"] = ctrl_growth
    if ctrl_level < cfg.ctrl_min_DN or ctrl_growth > cfg.ctrl_max_growth:
        return out
    out["control_usable"] = True

    ratio = np.maximum(net_test[win], cfg.log_floor_DN) / np.maximum(
        net_ctrl[win], cfg.log_floor_DN)
    rs, rse = log_slope(t[win], ratio, 1e-9)
    span = float(t[win].max() - t[win].min())
    out["tc_geom_deriv"] = float(np.exp(rs))
    out["tc_window_ratio"] = float(np.exp(rs * span))
    out["tc_slope"] = rs
    out["tc_z"] = rs / rse if np.isfinite(rse) and rse > 0 else 0.0
    return out


# --------------------------------------------------------------------------- #
#  Decision                                                                   #
# --------------------------------------------------------------------------- #
def _logistic(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0))))


def hook_risk(t, I_test, I_ctrl=None, cfg: Optional[HookDetectorConfig] = None
              ) -> HookVerdict:
    """Score one trace for high-dose hook risk.

    PRIMARY  — if the control line is a usable reference: the geometric
    derivative of T/C below 1 (Rey 2017), required to be `n_sigma` standard
    errors below flat so measurement noise alone cannot trigger it.

    FALLBACK — test line only: a significantly DECREASING test line, or a fall
    from an earlier peak. A normal test line is monotonically increasing, so
    either is anomalous; a true negative never rises in the first place.

    Returns a HookVerdict carrying the flag, a 0-1 risk score, which rule fired,
    and the underlying signatures. The score is a monotone ranking, NOT a
    calibrated probability.
    """
    cfg = cfg or HookDetectorConfig()
    s = hook_signatures(t, I_test, I_ctrl, cfg)

    # --- valid-negative gate --------------------------------------------------
    #  No test line ever formed AND the control developed to full amplitude: a
    #  clean negative, and there is no sandwich that could have failed. Without
    #  this, T/C is a ratio of pure noise to a rising control and its slope is
    #  meaningless -- blank strips would get flagged as hooks. The gate is safe
    #  precisely because a hook severe enough to suppress the line from the very
    #  first frame also suppresses the CONTROL line (Ross 2020), which trips
    #  `control_weak` and so is excluded here.
    if (not s["line_developed"]) and s["control_usable"] and not s["control_weak"]:
        return HookVerdict(
            is_hook=False, risk=0.0, rule="none",
            tc_geom_deriv=s["tc_geom_deriv"], tc_window_ratio=s["tc_window_ratio"],
            tc_z=s["tc_z"], test_geom_deriv=s["test_geom_deriv"],
            test_z=s["test_z"], peak_drop=s["peak_drop"], test_net=s["test_net"],
            ctrl_net=s["ctrl_net"], control_usable=True, control_weak=False,
        )

    # --- fallback evidence (always computed; it also covers the early window) --
    falling = -s["test_z"] - cfg.n_sigma            # >0 once significantly down
    dropped = (s["peak_drop"] - cfg.peak_drop_frac) / max(cfg.peak_drop_frac, 1e-9)
    fb_evidence = max(falling, dropped * cfg.n_sigma)
    fb_risk = _logistic(cfg.risk_gain * fb_evidence)
    fb_fires = (s["peak_drop"] > cfg.peak_drop_frac) or (
        s["test_z"] < -cfg.n_sigma and s["test_geom_deriv"] < 1.0)

    # --- primary evidence (T/C), only when the control is a usable reference ---
    pr_risk, pr_fires = 0.0, False
    if s["control_usable"]:
        falling_tc = s["tc_geom_deriv"] < cfg.geom_deriv_max     # Rey 2017: < 1
        # Evidence = how far past `n_sigma` the decline runs; strongly negative
        # (so, low risk) whenever T/C is flat or rising.
        pr_evidence = (-s["tc_z"] - cfg.n_sigma) if falling_tc \
            else -(abs(s["tc_z"]) + cfg.n_sigma)
        pr_risk = _logistic(cfg.risk_gain * pr_evidence)
        pr_fires = falling_tc and (s["tc_z"] < -cfg.n_sigma)

    if s["control_usable"]:
        # Primary rule owns the decision; the fallback can still raise the SCORE
        # (a collapsing test line is evidence either way) but only the primary
        # rule may clear a trace the other flagged, since it is the validated one.
        risk = max(pr_risk, fb_risk if fb_fires else 0.0)
        fires = pr_fires or fb_fires
        rule = "T/C" if pr_fires else ("test-only" if fires else "none")
    else:
        risk, fires = fb_risk, fb_fires
        rule = "test-only" if fires else "none"

    return HookVerdict(
        is_hook=bool(fires and risk >= cfg.risk_flag_at),
        risk=float(risk), rule=rule,
        tc_geom_deriv=s["tc_geom_deriv"], tc_window_ratio=s["tc_window_ratio"],
        tc_z=s["tc_z"], test_geom_deriv=s["test_geom_deriv"], test_z=s["test_z"],
        peak_drop=s["peak_drop"], test_net=s["test_net"], ctrl_net=s["ctrl_net"],
        control_usable=bool(s["control_usable"]),
        control_weak=bool(s["control_weak"]),
    )


def detect_batch(t, I_test, I_ctrl=None, cfg: Optional[HookDetectorConfig] = None
                 ) -> Dict[str, np.ndarray]:
    """Vectorised wrapper: score [N, T] line traces.

    Returns arrays keyed `is_hook`, `risk`, `rule`, `tc_geom_deriv`,
    `peak_drop`, `control_weak`, `control_usable` — one entry per trace.
    """
    cfg = cfg or HookDetectorConfig()
    I_test = _asnp(I_test)
    I_ctrl = None if I_ctrl is None else _asnp(I_ctrl)
    n = I_test.shape[0]
    verdicts = [hook_risk(t, I_test[i], None if I_ctrl is None else I_ctrl[i], cfg)
                for i in range(n)]
    return {
        "is_hook": np.array([v.is_hook for v in verdicts], dtype=bool),
        "risk": np.array([v.risk for v in verdicts], dtype=float),
        "rule": np.array([v.rule for v in verdicts], dtype=object),
        "tc_geom_deriv": np.array([v.tc_geom_deriv for v in verdicts], dtype=float),
        "test_geom_deriv": np.array([v.test_geom_deriv for v in verdicts], dtype=float),
        "peak_drop": np.array([v.peak_drop for v in verdicts], dtype=float),
        "control_weak": np.array([v.control_weak for v in verdicts], dtype=bool),
        "control_usable": np.array([v.control_usable for v in verdicts], dtype=bool),
        "verdicts": np.array(verdicts, dtype=object),
    }


# --------------------------------------------------------------------------- #
#  Scoring helpers                                                            #
# --------------------------------------------------------------------------- #
def sens_spec(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Sensitivity / specificity / predictive values for a boolean detector."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = int(np.sum(pred & truth));  fn = int(np.sum(~pred & truth))
    fp = int(np.sum(pred & ~truth)); tn = int(np.sum(~pred & ~truth))
    d = lambda a, b: float(a / (a + b)) if (a + b) else float("nan")
    return {"sensitivity": d(tp, fn), "specificity": d(tn, fp),
            "ppv": d(tp, fp), "npv": d(tn, fn),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import synthetic as S

    print("=" * 74)
    print("hook_detector.py  —  high-dose (hook) false-negative guard")
    print("   primary: geometric derivative of T/C < 1  (Rey 2017)")
    print("   fallback: decreasing / peaked test line   (control missing)")
    print("=" * 74)

    cfg = HookDetectorConfig()
    hcfg = S.HookConfig()
    print(f"\n[0] Generating hook panel: {len(hcfg.hook_levels)} dose levels x "
          f"{hcfg.reps_per_level} reps ...")
    d = S.generate_hook_panel(hcfg=hcfg)
    t = d["t"].numpy()
    IU = d["IU_per_mL"].numpy()
    truth = d["is_hook"].numpy()
    onset = float(d["hook_onset_mIU_per_mL"]) / 1000.0
    print(f"    {d['I_test'].shape[0]} traces, {d['I_test'].shape[1]} frames over "
          f"0-{t[-1]:.0f}s;  doses {IU.min():.3g}-{IU.max():.0f} IU/mL")
    print(f"    hook label := dose >= {onset:.0f} IU/mL "
          f"(Sathishkumar & Toley 2020; STRIP-SPECIFIC)")
    print(f"    class balance: {truth.sum()} hook / {(~truth).sum()} non-hook")

    # ---- (1) dose-response: the hook is NON-MONOTONIC ------------------------
    print("\n" + "-" * 74)
    print("[1] DOSE-RESPONSE — the end-point read is non-monotonic (the hook)")
    print("-" * 74)
    print(f"    {'dose IU/mL':>11s} {'hook':>5s} {'T@900s':>8s} {'C@900s':>8s} "
          f"{'T/C geom':>9s} {'peak drop':>10s}")
    for lv in hcfg.hook_levels:
        sel = d["concentration_level"].numpy() == lv
        res = detect_batch(t, d["I_test"].numpy()[sel], d["I_ctrl"].numpy()[sel], cfg)
        print(f"    {IU[sel][0]:11.3f} {str(bool(truth[sel][0])):>5s} "
              f"{d['I_test'].numpy()[sel][:, -1].mean():8.1f} "
              f"{d['I_ctrl'].numpy()[sel][:, -1].mean():8.1f} "
              f"{np.nanmean(res['tc_geom_deriv']):9.5f} "
              f"{res['peak_drop'].mean():10.2f}")
    tn = d["I_test"].numpy()[:, -1]
    lo_i = int(np.argmin(np.abs(IU - 0.025)))          # the 25 mIU/mL threshold
    hi_i = int(np.argmax(IU))
    print(f"\n    THE FALSE NEGATIVE: {IU[hi_i]:.0f} IU/mL reads {tn[hi_i]:.1f} DN "
          f"at 900 s;\n    {IU[lo_i]:.3f} IU/mL (the 25 mIU/mL clinical threshold) "
          f"reads {tn[lo_i]:.1f} DN.")
    print(f"    A {IU[hi_i] / max(IU[lo_i], 1e-9):.0f}x dose difference is "
          f"invisible to an END-POINT read.")

    # ---- (2) detector performance, primary rule ------------------------------
    print("\n" + "-" * 74)
    print(f"[2] PRIMARY RULE (T/C, window {cfg.t_lo:.0f}-{cfg.t_hi:.0f}s) — "
          f"sensitivity / specificity")
    print("-" * 74)
    res = detect_batch(t, d["I_test"].numpy(), d["I_ctrl"].numpy(), cfg)
    m = sens_spec(res["is_hook"], truth)
    print(f"    sensitivity {m['sensitivity']:.3f}  ({m['tp']}/{m['tp'] + m['fn']} "
          f"hook traces flagged)")
    print(f"    specificity {m['specificity']:.3f}  ({m['tn']}/{m['tn'] + m['fp']} "
          f"non-hook traces cleared)")
    print(f"    PPV {m['ppv']:.3f}   NPV {m['npv']:.3f}   "
          f"(rules fired: " + ", ".join(
              f"{r}={int(np.sum(res['rule'] == r))}"
              for r in ("T/C", "test-only", "none")) + ")")
    print(f"\n    {'dose IU/mL':>11s} {'label':>6s} {'flagged':>8s} {'mean risk':>10s}")
    for lv in hcfg.hook_levels:
        sel = d["concentration_level"].numpy() == lv
        print(f"    {IU[sel][0]:11.3f} {('HOOK' if truth[sel][0] else '-'):>6s} "
              f"{res['is_hook'][sel].mean():7.0%} {res['risk'][sel].mean():10.3f}")

    fp_lv = sorted({float(x) for x in IU[res["is_hook"] & ~truth]})
    if fp_lv:
        print(f"\n    False positives sit at {fp_lv} IU/mL — just BELOW the "
              f"{onset:.0f} IU/mL\n    onset, where the modelled blocking is "
              f"already partly on. Firing early is\n    the safe direction for a "
              f"false-negative guard, and the onset itself is\n    strip-specific "
              f"to within ~1 order of magnitude (40-1000 IU/mL bracket).")

    # ---- (3) fallback rule + how much video the check actually needs ---------
    print("\n" + "-" * 74)
    print("[3] FALLBACK RULE (test line only) + DETECTION LATENCY")
    print("-" * 74)
    res_fb = detect_batch(t, d["I_test"].numpy(), None, cfg)
    m_fb = sens_spec(res_fb["is_hook"], truth)
    print(f"    With NO control line at all: sensitivity {m_fb['sensitivity']:.3f}"
          f"   specificity {m_fb['specificity']:.3f}")
    print(f"    (A falling test line is anomalous on its own — normal binding is")
    print(f"     monotone — so the fallback stands up without the reference.)\n")

    print(f"    How much video does the check need? Both rules, by window end:")
    print(f"      {'t_hi [s]':>8s} | {'T/C primary':>21s} | {'test-line-only':>21s}")
    print(f"      {'':>8s} | {'sens':>10s} {'spec':>10s} | {'sens':>10s} {'spec':>10s}")
    lat = {}
    for th in (60, 120, 180, 300, 600, 900):
        c = HookDetectorConfig(t_lo=min(cfg.t_lo, th / 2), t_hi=float(th))
        a = sens_spec(detect_batch(t, d["I_test"].numpy(),
                                   d["I_ctrl"].numpy(), c)["is_hook"], truth)
        b = sens_spec(detect_batch(t, d["I_test"].numpy(), None, c)["is_hook"], truth)
        lat[th] = a
        print(f"      {th:8d} | {a['sensitivity']:10.3f} {a['specificity']:10.3f} "
              f"| {b['sensitivity']:10.3f} {b['specificity']:10.3f}")
    print(f"\n    HONEST LIMITATION: the hook check needs ~180 s of video. At the")
    print(f"    60 s the FORECASTER uses it catches {lat[60]['sensitivity']:.0%} — "
          f"under transport-limited\n    capture (Da~42) the sandwich failure "
          f"develops over minutes, not seconds,\n    so at 60 s a hook trace is "
          f"still RISING and looks like a weak positive.\n    The abstention gate "
          f"therefore runs on a longer window than the equilibrium\n    forecast "
          f"does; it does not make the 60 s forecast itself hook-safe.")
    print(f"    Specificity also falls off by 900 s ({lat[900]['specificity']:.3f}): "
          f"the sub-onset\n    10 IU/mL level eventually declines too, since the "
          f"modelled onset is a\n    gradual crossover, not a step.")

    # ---- (4) frank hook vs true negative -------------------------------------
    print("\n" + "-" * 74)
    print("[4] FRANK HOOK vs TRUE NEGATIVE — the case only kinetics can separate")
    print("-" * 74)
    blank = int(np.argmin(IU))
    frank = int(np.argmax(IU))
    for tag, i in (("true negative (0 IU/mL)", blank),
                   (f"frank hook ({IU[frank]:.0f} IU/mL)", frank)):
        v = hook_risk(t, d["I_test"].numpy()[i], d["I_ctrl"].numpy()[i], cfg)
        tr = d["I_test"].numpy()[i]
        print(f"    {tag:26s} peak {tr.max():7.1f} DN -> end {tr[-1]:6.1f} DN   "
              f"risk {v.risk:.3f}  {'HOOK' if v.is_hook else 'clear'}")
    print("    Both END low. Only the hook trace rose first — an end-point reader")
    print("    sees one number and cannot tell them apart.")

    # ---- (5) figure ----------------------------------------------------------
    print("\n" + "-" * 74)
    print("[5] FIGURE — hook vs non-hook T/C curves")
    print("-" * 74)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        show = [0.025, 0.5, 2.5, 40.0, 500.0, 1000.0]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
        for target in show:
            i = int(np.argmin(np.abs(IU - target)))
            IT, IC = d["I_test"].numpy()[i], d["I_ctrl"].numpy()[i]
            # Same baseline estimator the detector uses, so the plotted T/C is
            # the quantity the rule actually sees.
            net_t = np.maximum(IT - _baseline(t, IT, cfg), cfg.log_floor_DN)
            net_c = np.maximum(IC - _baseline(t, IC, cfg), cfg.log_floor_DN)
            hook = bool(truth[i])
            style = dict(lw=2.0, ls="-" if hook else "--",
                         color=plt.cm.coolwarm(0.5 + 0.5 * (np.log10(max(IU[i], 1e-3)) / 3.2)))
            lbl = f"{IU[i]:.3g} IU/mL{' [HOOK]' if hook else ''}"
            ax[0].plot(t, IT, label=lbl, **style)
            ax[1].plot(t, IC, **style)
            ax[2].plot(t, net_t / net_c, **style)
        for a, ttl, yl in ((ax[0], "TEST line", "intensity [DN]"),
                           (ax[1], "CONTROL line (Ross 2020: drops at\nvery high "
                                   "analyte)", "intensity [DN]"),
                           (ax[2], "T/C ratio — hook FALLS (Rey 2017)", "T/C")):
            a.set_title(ttl, fontsize=10)
            a.set_xlabel("time [s]"); a.set_ylabel(yl)
            a.axvspan(cfg.t_lo, cfg.t_hi, color="0.9", zorder=0)
            a.grid(alpha=0.3)
        ax[2].set_yscale("log")
        ax[0].legend(fontsize=7, loc="upper left")
        fig.suptitle("Hook-effect kinetic signature (SYNTHETIC — modelled "
                     "control-line behaviour, not measured)", fontsize=11)
        fig.tight_layout()
        out = Path(__file__).resolve().parents[1] / "figures" / "hook_effect.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140)
        print(f"    saved {out}")
    except ImportError:
        print("    matplotlib unavailable — skipped")

    # ---- gates ---------------------------------------------------------------
    print("\n" + "=" * 74)
    ok_sens = m["sensitivity"] >= 0.95
    ok_spec = m["specificity"] >= 0.75
    ok_fb = m_fb["sensitivity"] >= 0.90
    assert ok_sens, f"primary sensitivity {m['sensitivity']:.3f} < 0.95"
    assert ok_spec, f"primary specificity {m['specificity']:.3f} < 0.75"
    assert ok_fb, f"fallback sensitivity {m_fb['sensitivity']:.3f} < 0.90"
    print(f"SELF-TEST: PASS   sensitivity {m['sensitivity']:.3f} (>=0.95), "
          f"specificity {m['specificity']:.3f} (>=0.75),")
    print(f"                  fallback sensitivity {m_fb['sensitivity']:.3f} (>=0.90)")
    print("HONESTY: synthetic, MODELLED control-line kinetics; the real hook")
    print("         signature must be confirmed on physical strips, and the")
    print("         ~40 IU/mL onset is STRIP-SPECIFIC, not universal.")
    print("=" * 74)
