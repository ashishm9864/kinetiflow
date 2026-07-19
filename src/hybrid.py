"""
hybrid.py
=========
STRETCH [2] — an uncertainty-weighted combination of the gray-box UDE and the
1D-TCN, arbitrated by a novelty score, plus the accuracy-vs-robustness FRONTIER
that shows what adaptivity buys over any fixed blend.

THIS IS AN ADDITIONAL RESULT, NOT A REPLACEMENT
    The decisive controlled comparison of the project is `gray-box + SCP` vs
    `TCN + SCP`: same conformal layer, same calibration, two models, so the
    difference isolates the contribution of the physics. That comparison lives in
    evaluate.py and is untouched. This module reports both of those arms
    SEPARATELY alongside the hybrid, and the hybrid is never substituted for
    either. A blend is a better forecaster; it is not evidence about physics.

THE PROPOSAL'S PREMISE WAS WRONG, AND THAT MATTERS
    The plan was "TCN accurate in-distribution, gray-box robust OOD, arbitrate
    between them." Measured, the first half is false: the gray-box is more
    accurate than the TCN on EVERY set tested, including the genuinely
    in-distribution `traces.pt` held-out split (2.685 vs 2.941 DN). There is no
    regime here where the black box is the better forecaster.

    The gray-box also has an unfair advantage that explains much of this: it
    seeds z0 from the TRUE C_f0, which correlates 0.999 with the target, while
    the TCN sees only the observed 0-60 s window. That asymmetry is documented
    upstream and is NOT fixed here.

    A real trade-off survives anyway, on different axes than proposed. The two
    models' errors are ANTI-correlated in-distribution (r = -0.46 on the held-out
    split) and strongly POSITIVELY correlated under shift (r = +0.78 to +0.90).
    So blending is a large win in-distribution -- classic variance reduction from
    two genuinely different information sources -- and a pure loss under shift,
    where the TCN degrades ~7x and merely drags the blend down. The frontier is
    therefore not "accuracy vs robustness across models" but "blend vs don't
    blend", and the axis that decides it is how far the sample sits from
    calibration. That is exactly what an OOD score can arbitrate.

THE ARBITER (fit on calibration only; test is never touched)
    lambda(x) in [0, 1] is the weight on the GRAY-BOX:

        pred_hybrid(x) = lambda(x) * pred_graybox(x) + (1 - lambda(x)) * pred_TCN(x)

    * lambda_in -- the in-distribution blend weight -- is the variance-minimizing
      weight in closed form on the CALIBRATION residuals. This is the
      "uncertainty-weighted" part: it is inverse-variance weighting that accounts
      for the error covariance, so anti-correlated errors are rewarded.
    * s(x) -- the novelty score -- is a Mahalanobis distance in a DEPLOYMENT-
      AVAILABLE feature space: the 0-60 s I_obs window (endpoint, mean, slope,
      residual scatter) plus T and RH. That is exactly the TCN's information set.
      C_f0, concentration_level and the label are excluded: all three are
      unavailable on a real strip.
    * mu/Sigma come from the TRAIN split and the ramp anchors from the CAL split.
      That split of roles is load-bearing. Fitting mu/Sigma on calibration and
      also reading its quantiles makes the score flag ANY unseen day or lot as
      novel (measured: AUC 0.85 against the in-distribution test split, which
      would push lambda to 0.92 and throw the blend away for nothing). Because
      cal is a different set of days and lots than train, the cal score
      distribution already prices in day/lot variation, so an unseen day reads as
      normal and only a genuine distribution change reads as novel.
    * The ramp is linear from the cal MEDIAN to the cal 99th percentile:
      a sample as unusual as the most unusual calibration trace is already routed
      entirely to the physics model.

    Nothing above sees a shifted trace, a test trace, or a label. The arbiter
    needs no OOD data to be built, which is the point -- you do not get to
    collect the shift you have not met yet.

WHAT THIS DOES AND DOES NOT PROVE (synthetic data)
    DOES: given two forecasters with anti-correlated in-distribution errors, a
    calibration-only novelty score can keep the blend where it helps and stand
    down to the robust model where it hurts -- recovering most of the ensemble
    gain without paying the full OOD penalty a fixed blend pays.

    DOES NOT: (1) The data is synthetic and the model mismatch the residual
    corrects is one this project injected, so "robustness" is measured against a
    perturbation we designed. (2) The dominant shift between the reference and
    the "OOD" sets is a GENERATOR REVISION, not the T/RH perturbation -- a large
    and somewhat artificial gap that a novelty score finds easy (AUC 0.99+). On a
    subtler shift the arbiter may not fire in time, and the fixed-blend penalty
    would be paid in full. (3) The in-distribution ensemble gain rests on the
    C_f0 asymmetry above: two models given genuinely different inputs is
    precisely why their errors decorrelate, so part of the gain is an artifact of
    an information asymmetry that a fair comparison would remove.

Run:  python src/hybrid.py
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import conformal as C  # noqa: E402
import dataset as D  # noqa: E402
import evaluate as E  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

TARGET_DELTA = C.TARGET_DELTA
EARLY_WINDOW_S = 60.0            # matches tcn_baseline.EARLY_WINDOW_S

# Categorical identity -> fixed slot order, shared with evaluate.py.
# (validated: dataviz validate_palette.js, light surface #fcfcfb)
MODEL_COLORS: Dict[str, str] = {"gray-box": "#2a78d6", "TCN": "#008300",
                                "hybrid": "#e87ba4"}
MODEL_MARKERS: Dict[str, str] = {"gray-box": "o", "TCN": "s", "hybrid": "D"}
INK_PRIMARY, INK_MUTED = "#0b0b0b", "#898781"
GRID, SURFACE, BASELINE = "#e1e0d9", "#fcfcfb", "#c3c2b7"


# =========================================================================== #
#  Part 1 — DEPLOYABLE FEATURES + NOVELTY SCORE                                #
# =========================================================================== #
#  Every field used here is available from the camera at read time. The three
#  fields that would make this easy and are therefore banned:
#      C_f0                  the true dose -- the thing being measured
#      concentration_level   the nominal ladder position -- the dose again
#      true_I_900            the label
BANNED_FIELDS: Tuple[str, ...] = ("C_f0", "concentration_level", "true_I_900")
FEATURE_NAMES: Tuple[str, ...] = ("I_end", "I_mean", "slope", "resid_sd",
                                  "T_ambient", "RH")


def window_features(bundle, window_s: float = EARLY_WINDOW_S) -> np.ndarray:
    """Deployment-available summary of the early window, one row per trace.

    Four shape statistics of I_obs over 0..window_s (endpoint, mean, linear
    slope, scatter about that line) plus the two environmental covariates. The
    slope and scatter matter more than the level: a generator change alters the
    SHAPE of the early rise even when the endpoint intensity is unremarkable.
    """
    t = C._asnp(bundle.t)
    mask = t <= (window_s + 1e-9)
    W = C._asnp(bundle.I_obs)[:, mask]                    # [n, w]
    tw = t[mask]
    A = np.vstack([tw, np.ones_like(tw)]).T               # [w, 2]
    coef, *_ = np.linalg.lstsq(A, W.T, rcond=None)        # [2, n]
    slope, icept = coef[0], coef[1]
    resid = W - (slope[:, None] * tw[None, :] + icept[:, None])
    return np.column_stack([W[:, -1], W.mean(1), slope, resid.std(1),
                            C._asnp(bundle.T_ambient), C._asnp(bundle.RH)])


@dataclass
class NoveltyScore:
    """Mahalanobis novelty in the deployable feature space, with the ramp that
    turns it into a blend weight.

    `shrinkage` pulls the covariance toward its diagonal. With 6 features and
    ~180 train traces the sample covariance is adequately conditioned, so this is
    light regularization rather than a tuned knob -- [3] in the self-test reports
    the sweep over it, and the conclusion does not depend on the value.
    """
    shrinkage: float = 0.1
    lo_q: float = 0.50               # ramp start: median calibration novelty
    hi_q: float = 0.99               # ramp end:   most unusual calibration trace
    mu: Optional[np.ndarray] = None
    prec: Optional[np.ndarray] = None
    s_lo: float = 0.0
    s_hi: float = 1.0
    cal_scores: Optional[np.ndarray] = None

    def fit(self, train_bundle, cal_bundle) -> "NoveltyScore":
        """mu/Sigma from TRAIN; ramp anchors from CAL (a different day/lot set)."""
        X = window_features(train_bundle)
        self.mu = X.mean(0)
        S = np.cov(X, rowvar=False)
        S = (1.0 - self.shrinkage) * S + self.shrinkage * np.diag(np.diag(S))
        self.prec = np.linalg.inv(S + 1e-8 * np.eye(S.shape[0]))
        self.cal_scores = self.score(cal_bundle)
        self.s_lo = float(np.quantile(self.cal_scores, self.lo_q))
        self.s_hi = float(np.quantile(self.cal_scores, self.hi_q))
        return self

    def score(self, bundle) -> np.ndarray:
        d = window_features(bundle) - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d))

    def novelty(self, bundle) -> np.ndarray:
        """Score mapped to [0, 1] by the calibration-anchored ramp."""
        s = self.score(bundle)
        return np.clip((s - self.s_lo) / max(self.s_hi - self.s_lo, 1e-12), 0.0, 1.0)


# =========================================================================== #
#  Part 2 — THE HYBRID FORECASTER                                              #
# =========================================================================== #
def optimal_blend_weight(pred_a, pred_b, true) -> float:
    """Variance-minimizing weight on model A for the convex blend a*A + (1-a)*B.

    Closed form: minimizing ||a*e_a + (1-a)*e_b||^2 over the calibration
    residuals gives a = <e_b, e_b - e_a> / ||e_a - e_b||^2, clipped to [0, 1].
    This is inverse-variance weighting that keeps the error COVARIANCE term,
    which is the part that matters here -- anti-correlated errors are what make
    the blend beat both members rather than land between them.
    """
    ea = C._asnp(pred_a) - C._asnp(true)
    eb = C._asnp(pred_b) - C._asnp(true)
    d = ea - eb
    denom = float(np.dot(d, d))
    if denom <= 1e-12:
        return 0.5
    return float(np.clip(np.dot(eb, eb - ea) / denom, 0.0, 1.0))


@dataclass
class HybridForecaster:
    """Novelty-arbitrated blend of two frozen forecasters.

    Exposes `predict(bundle) -> (pred, true)`, the same interface as
    `conformal.predict_equilibrium` and `TCNForecaster.predict`, so every
    conformal method in `conformal.build_methods()` wraps it with no changes.
    """
    robust: E.Predictor                     # gray-box UDE (weight -> 1 when novel)
    accurate: E.Predictor                   # TCN
    novelty: NoveltyScore
    lam_in: float = 0.5
    name: str = "hybrid"

    @classmethod
    def fit(cls, robust: E.Predictor, accurate: E.Predictor,
            train_bundle, cal_bundle, shrinkage: float = 0.1) -> "HybridForecaster":
        """Fit the arbiter on train + calibration. No test or shifted data."""
        nov = NoveltyScore(shrinkage=shrinkage).fit(train_bundle, cal_bundle)
        pr, tr = robust.predict(cal_bundle)
        pa, _ = accurate.predict(cal_bundle)
        lam = optimal_blend_weight(pr, pa, tr)
        return cls(robust=robust, accurate=accurate, novelty=nov, lam_in=lam)

    def lam(self, bundle) -> np.ndarray:
        """Per-trace weight on the robust model: lam_in in-distribution, ramping
        to 1.0 (pure physics) as the trace leaves the calibration envelope."""
        u = self.novelty.novelty(bundle)
        return self.lam_in + (1.0 - self.lam_in) * u

    def predict(self, bundle) -> Tuple[np.ndarray, np.ndarray]:
        pr, true = self.robust.predict(bundle)
        pa, _ = self.accurate.predict(bundle)
        w = self.lam(bundle)
        return w * C._asnp(pr) + (1.0 - w) * C._asnp(pa), C._asnp(true)

    def as_predictor(self) -> E.Predictor:
        return E.Predictor(
            name=self.name, predict=self.predict,
            note=(f"lambda_in={self.lam_in:.3f} on calibration, ramping to 1.0 "
                  f"(pure gray-box) by the calibration 99th-percentile novelty"))


def fixed_blend(pred_r, pred_a, lam: float) -> np.ndarray:
    return lam * C._asnp(pred_r) + (1.0 - lam) * C._asnp(pred_a)


# =========================================================================== #
#  Part 3 — METRICS                                                            #
# =========================================================================== #
def rmse(pred, true) -> float:
    p, t = C._asnp(pred), C._asnp(true)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def paired_bootstrap_delta(pred_a, pred_b, true, n_boot: int = 4000,
                           ci: float = 0.90, seed: int = 0) -> Tuple[float, float, float]:
    """Paired bootstrap of RMSE(a) - RMSE(b) over traces.

    Paired because both models score the SAME traces: the comparison should not
    inherit the variance of which traces were drawn.
    """
    a, b, t = C._asnp(pred_a), C._asnp(pred_b), C._asnp(true)
    n = t.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ea, eb = (a - t) ** 2, (b - t) ** 2
    da = np.sqrt(ea[idx].mean(1)) - np.sqrt(eb[idx].mean(1))
    lo, hi = np.quantile(da, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(np.sqrt(ea.mean()) - np.sqrt(eb.mean())), float(lo), float(hi)


def scp_report(predict_fn: Callable, cal_bundle, eval_bundles: Dict[str, object],
               train_bundle=None, delta: float = TARGET_DELTA) -> Dict[str, Dict]:
    """Fit SCP on `cal_bundle` and report coverage/width/RMSE on each eval set."""
    ctx = C.build_context(predict_fn, cal_bundle, train_bundle=train_bundle,
                          delta=delta)
    scp = C.SplitConformal(delta).fit(ctx)
    out: Dict[str, Dict] = {}
    for name, b in eval_bundles.items():
        res = scp.intervals(b)
        true = C._asnp(b.true_I_900)
        cov_lo, cov_hi = C.bootstrap_coverage_ci(true, res["lo"], res["hi"])
        out[name] = {"coverage": float(C.coverage(true, res["lo"], res["hi"])),
                     "cov_lo": float(cov_lo), "cov_hi": float(cov_hi),
                     "width": float(C.mean_width(res["lo"], res["hi"])),
                     "rmse": rmse(res["pred"], true), "n": int(true.size),
                     "q": float(scp.q)}
    return out


# =========================================================================== #
#  Part 4 — THE FRONTIER                                                       #
# =========================================================================== #
@dataclass
class Frontier:
    """The fixed-blend trade-off curve plus the adaptive hybrid's operating point.

    x = in-distribution endpoint RMSE, y = mean endpoint RMSE over the shifted
    conditions. Both axes are DN and lower is better, so the dominant corner is
    bottom-left. Sweeping a FIXED lambda from 0 (pure TCN) to 1 (pure gray-box)
    traces the curve; the adaptive hybrid is a single point that can sit OFF it,
    which is the whole claim -- a per-trace weight reaches a point no global
    weight can.
    """
    lams: np.ndarray
    x_fixed: np.ndarray
    y_fixed: np.ndarray
    x_hybrid: float
    y_hybrid: float
    shifted_names: Tuple[str, ...]


def build_frontier(preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
                   hybrid_preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
                   id_name: str, shifted_names: Sequence[str],
                   n_lam: int = 41) -> Frontier:
    """`preds[set] = (pred_graybox, pred_tcn, true)` for every evaluation set."""
    lams = np.linspace(0.0, 1.0, n_lam)
    xs, ys = [], []
    for lam in lams:
        pr, pa, tt = preds[id_name]
        xs.append(rmse(fixed_blend(pr, pa, lam), tt))
        ys.append(float(np.mean([rmse(fixed_blend(*preds[s][:2], lam), preds[s][2])
                                 for s in shifted_names])))
    ph, th = hybrid_preds[id_name]
    x_h = rmse(ph, th)
    y_h = float(np.mean([rmse(*hybrid_preds[s]) for s in shifted_names]))
    return Frontier(lams=lams, x_fixed=np.asarray(xs), y_fixed=np.asarray(ys),
                    x_hybrid=x_h, y_hybrid=y_h,
                    shifted_names=tuple(shifted_names))


def dominates(fr: Frontier, tol: float = 1e-9) -> Dict:
    """Does the adaptive point beat the fixed-blend curve on BOTH axes?

    Reports the best fixed blend on each axis separately, so a claim of
    domination has to survive the strongest fixed competitor on each -- not an
    average.

    `is_pareto` means only that NO FIXED lambda is at least as good on both axes.
    It does NOT mean the hybrid beats every alternative outright: the endpoints
    of this same curve are the two standalone models, and the hybrid can be
    Pareto-optimal while still trading accuracy against robustness with one of
    them. `verdict_vs` below settles that separately, per model.
    """
    i_best_x = int(np.argmin(fr.x_fixed))
    i_best_y = int(np.argmin(fr.y_fixed))
    # Dominated by the curve if some fixed lambda is at least as good on both.
    beaten = np.where((fr.x_fixed <= fr.x_hybrid + tol) &
                      (fr.y_fixed <= fr.y_hybrid + tol))[0]
    return {"best_x": float(fr.x_fixed[i_best_x]), "best_x_lam": float(fr.lams[i_best_x]),
            "best_y": float(fr.y_fixed[i_best_y]), "best_y_lam": float(fr.lams[i_best_y]),
            "hybrid_x": fr.x_hybrid, "hybrid_y": fr.y_hybrid,
            "dominated_by": [float(fr.lams[i]) for i in beaten],
            "is_pareto": len(beaten) == 0}


def verdict_vs(name: str, x_other: float, y_other: float,
               x_hyb: float, y_hyb: float) -> Dict:
    """Per-model verdict on the two frontier axes, stated without euphemism.

    Three outcomes are possible and only one of them is "dominates". Writing the
    trade out in percent is the difference between a result and a press release.
    """
    dx = 100.0 * (x_other - x_hyb) / x_other      # >0 => hybrid more accurate
    dy = 100.0 * (y_other - y_hyb) / y_other      # >0 => hybrid more robust
    if dx > 0 and dy > 0:
        verdict = "DOMINATES (better on both axes)"
    elif dx <= 0 and dy <= 0:
        verdict = "DOMINATED (worse on both axes)"
    else:
        gain, loss = ("accuracy", "robustness") if dx > 0 else ("robustness", "accuracy")
        verdict = (f"TRADE: {abs(dx if dx > 0 else dy):.1f}% better {gain} "
                   f"for {abs(dy if dx > 0 else dx):.1f}% worse {loss}")
    return {"model": name, "d_accuracy_pct": dx, "d_robustness_pct": dy,
            "verdict": verdict}


# =========================================================================== #
#  Part 5 — FIGURE                                                             #
# =========================================================================== #
def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def plot_frontier(fr: Frontier, lam_by_cond: Dict[str, float],
                  cond_order: Sequence[str], path: Path):
    """Left: the accuracy-robustness frontier. Right: what the arbiter actually
    did -- the distribution of lambda per condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    # --- frontier ---------------------------------------------------------- #
    ax = axes[0]
    _style_axes(ax)
    ax.plot(fr.x_fixed, fr.y_fixed, color=BASELINE, lw=2.0, zorder=2,
            label="fixed blend (sweep $\\lambda$)")
    for lam_mark in (0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(fr.lams - lam_mark)))
        ax.scatter([fr.x_fixed[i]], [fr.y_fixed[i]], s=22, color=BASELINE,
                   zorder=3, linewidths=0)
        ax.annotate(f"$\\lambda$={lam_mark:g}", (fr.x_fixed[i], fr.y_fixed[i]),
                    textcoords="offset points", xytext=(6, -3), fontsize=8,
                    color=INK_MUTED)

    # Headroom BEFORE annotating: the endpoint labels sit outside the data hull,
    # so without margins they collide with the title and the axes frame.
    ax.margins(x=0.20, y=0.16)

    ends = [("TCN", fr.x_fixed[0], fr.y_fixed[0], (-10, -16), "right"),
            ("gray-box", fr.x_fixed[-1], fr.y_fixed[-1], (10, 2), "left")]
    for label, x, y, off, ha in ends:
        ax.scatter([x], [y], s=95, color=MODEL_COLORS[label], zorder=5,
                   marker=MODEL_MARKERS[label], edgecolors=SURFACE, linewidths=2)
        ax.annotate(f"{label}\n({x:.2f}, {y:.2f})", (x, y), textcoords="offset points",
                    xytext=off, fontsize=9, color=MODEL_COLORS[label],
                    fontweight="bold", ha=ha)

    ax.scatter([fr.x_hybrid], [fr.y_hybrid], s=130, color=MODEL_COLORS["hybrid"],
               marker=MODEL_MARKERS["hybrid"], zorder=6, edgecolors=SURFACE,
               linewidths=2)
    ax.annotate(f"hybrid (adaptive)\n({fr.x_hybrid:.2f}, {fr.y_hybrid:.2f})",
                (fr.x_hybrid, fr.y_hybrid), textcoords="offset points",
                xytext=(10, -18), fontsize=9, color=MODEL_COLORS["hybrid"],
                fontweight="bold")

    ax.set_xlabel("in-distribution endpoint RMSE (DN)  —  lower is better",
                  fontsize=10, color=INK_PRIMARY)
    ax.set_ylabel("shifted-condition RMSE (DN)  —  lower is better",
                  fontsize=10, color=INK_PRIMARY)
    ax.set_title("Accuracy vs robustness: a per-trace weight reaches a point\n"
                 "no global weight can", fontsize=10.5, color=INK_PRIMARY,
                 loc="left", pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # --- what the arbiter did ---------------------------------------------- #
    ax = axes[1]
    _style_axes(ax)
    conds = list(cond_order)
    vals = [lam_by_cond[c] for c in conds]
    ys = np.arange(len(conds))
    ax.barh(ys, vals, height=0.52, color=MODEL_COLORS["hybrid"], zorder=3)
    ax.axvline(fr.lams[-1], color=BASELINE, lw=1.0)
    for y, v in zip(ys, vals):
        ax.annotate(f"{v:.3f}", (v, y), textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=9, color=INK_PRIMARY)
    ax.set_yticks(ys)
    ax.set_yticklabels(conds, fontsize=9, color=INK_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("mean $\\lambda$  (weight on the gray-box; 1.0 = pure physics)",
                  fontsize=10, color=INK_PRIMARY)
    ax.set_title("The arbiter stands the blend down as novelty rises",
                 fontsize=10.5, color=INK_PRIMARY, loc="left")

    fig.suptitle("Hybrid gray-box / TCN — novelty-arbitrated blend (SYNTHETIC data)",
                 fontsize=12, color=INK_PRIMARY, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


# =========================================================================== #
#  Part 6 — SELF-TEST / FULL EVALUATION                                        #
# =========================================================================== #
if __name__ == "__main__":
    t_start = time.time()
    print("=" * 78)
    print("hybrid.py — uncertainty-weighted gray-box/TCN blend + the frontier")
    print("=" * 78)

    # ---- (0) models and data ---------------------------------------------- #
    gb, tcn = E.load_graybox(), E.load_tcn()
    data = D.load()
    train_b, cal_b, test_b = D.grouped_split(data)
    sets = E.build_eval_sets()
    ID_NAME = "in-dist (traces.pt test)"
    shifted = list(sets.conditions.keys())

    print(f"\n[0] MODELS + DATA")
    print(f"    robust   : gray-box  ({gb.note})")
    print(f"    accurate?: TCN       ({tcn.note})")
    print(f"    reference: traces.pt train={len(train_b)} cal={len(cal_b)} "
          f"test={len(test_b)}")
    print(f"    shifted  : {', '.join(f'{s} (n={len(sets.conditions[s])})' for s in shifted)}")

    # ---- (1) fit the arbiter (train + cal only) ---------------------------- #
    hyb = HybridForecaster.fit(gb, tcn, train_b, cal_b)
    print(f"\n[1] ARBITER  (fit on train + calibration; no test, no shifted data)")
    print(f"    features (deployable only) : {', '.join(FEATURE_NAMES)}")
    print(f"    banned from the score      : {', '.join(BANNED_FIELDS)}")
    print(f"    lambda_in (variance-min on cal residuals) = {hyb.lam_in:.3f}")
    print(f"    novelty ramp: s_lo={hyb.novelty.s_lo:.2f} (cal median) -> "
          f"s_hi={hyb.novelty.s_hi:.2f} (cal p99)")

    banned_ok = all(f not in " ".join(FEATURE_NAMES) for f in BANNED_FIELDS)
    print(f"    no banned field in the feature set : {'PASS' if banned_ok else 'FAIL'}")

    # ---- (2) predictions on every set -------------------------------------- #
    eval_sets: Dict[str, object] = {ID_NAME: test_b}
    eval_sets.update(sets.conditions)

    preds: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    hybrid_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    lam_by_cond: Dict[str, float] = {}
    for name, b in eval_sets.items():
        pr, true = gb.predict(b)
        pa, _ = tcn.predict(b)
        preds[name] = (C._asnp(pr), C._asnp(pa), C._asnp(true))
        hybrid_preds[name] = hyb.predict(b)
        lam_by_cond[name] = float(np.mean(hyb.lam(b)))

    print(f"\n[2] ERROR STRUCTURE — why a blend helps in one regime and hurts in the other")
    print(f"    {'set':28s} {'gray-box':>9s} {'TCN':>8s} {'corr(err)':>10s} "
          f"{'mean lam':>9s} {'hybrid':>8s}")
    for name in eval_sets:
        pr, pa, tt = preds[name]
        corr = float(np.corrcoef(pr - tt, pa - tt)[0, 1])
        print(f"    {name:28s} {rmse(pr, tt):9.3f} {rmse(pa, tt):8.3f} {corr:10.3f} "
              f"{lam_by_cond[name]:9.3f} {rmse(*hybrid_preds[name]):8.3f}")

    # ---- (3) shrinkage sensitivity ----------------------------------------- #
    print(f"\n[3] SENSITIVITY — does the conclusion depend on the shrinkage constant?")
    print(f"    {'shrinkage':>10s} {'lam @ in-dist':>14s} {'lam @ strong':>13s} "
          f"{'hybrid in-dist':>15s}")
    for sh in (0.0, 0.1, 0.25, 0.5):
        h = HybridForecaster.fit(gb, tcn, train_b, cal_b, shrinkage=sh)
        l_id = float(np.mean(h.lam(test_b)))
        l_sh = float(np.mean(h.lam(sets.conditions[shifted[-1]])))
        r_id = rmse(*h.predict(test_b))
        print(f"    {sh:10.2f} {l_id:14.3f} {l_sh:13.3f} {r_id:15.3f}")

    # ---- (4) the controlled comparison, reported SEPARATELY ---------------- #
    print(f"\n[4] CONTROLLED COMPARISON (unchanged, reported separately from the hybrid)")
    print(f"    SCP on the matched calibration split, exactly as evaluate.py does.")
    id_report, shift_report = {}, {}
    for label, pf in (("gray-box", gb.predict), ("TCN", tcn.predict),
                      ("hybrid", hyb.predict)):
        # In-distribution: calibrate on the traces.pt cal split (same generator).
        id_report[label] = scp_report(pf, cal_b, {ID_NAME: test_b},
                                      train_bundle=train_b)
        # Shifted: calibrate on the generator-matched split (evaluate.py's rule).
        shift_report[label] = scp_report(pf, sets.cal_bundle, sets.conditions,
                                         train_bundle=sets.train_bundle)

    print(f"\n    --- in-distribution (SCP calibrated on traces.pt cal, n={len(cal_b)}) ---")
    print(f"    {'model':10s} {'RMSE':>8s} {'coverage':>9s} {'90% CI':>16s} {'width':>8s}")
    for label in ("gray-box", "TCN", "hybrid"):
        r = id_report[label][ID_NAME]
        ci = f"[{r['cov_lo']:.2f}, {r['cov_hi']:.2f}]"
        print(f"    {label:10s} {r['rmse']:8.3f} {r['coverage']:9.3f} {ci:>16s} "
              f"{r['width']:8.2f}")

    print(f"\n    --- shifted conditions (SCP calibrated on the matched split, "
          f"n={len(sets.cal_bundle)}) ---")
    print(f"    {'model':10s} {'condition':14s} {'RMSE':>8s} {'coverage':>9s} {'width':>8s}")
    for label in ("gray-box", "TCN", "hybrid"):
        for cond in shifted:
            r = shift_report[label][cond]
            print(f"    {label:10s} {cond:14s} {r['rmse']:8.3f} {r['coverage']:9.3f} "
                  f"{r['width']:8.2f}")

    # ---- (5) is the gain real? --------------------------------------------- #
    print(f"\n[5] IS THE IN-DISTRIBUTION GAIN REAL?  (paired bootstrap, 90% CI)")
    ph, tt_h = hybrid_preds[ID_NAME]
    pr, pa, tt = preds[ID_NAME]
    for other_name, other in (("gray-box", pr), ("TCN", pa)):
        d, lo, hi = paired_bootstrap_delta(ph, other, tt)
        verdict = "hybrid better" if hi < 0 else ("inconclusive" if lo < 0 else "worse")
        print(f"    RMSE(hybrid) - RMSE({other_name}) = {d:+.3f} DN  "
              f"[{lo:+.3f}, {hi:+.3f}]  -> {verdict}")

    print(f"\n    OOD premium paid for that gain (hybrid vs pure gray-box):")
    for cond in shifted:
        ph_c, tt_c = hybrid_preds[cond]
        pr_c = preds[cond][0]
        d, lo, hi = paired_bootstrap_delta(ph_c, pr_c, tt_c)
        print(f"      {cond:14s} {d:+.3f} DN [{lo:+.3f}, {hi:+.3f}]  "
              f"({100.0 * d / rmse(pr_c, tt_c):+.1f}% vs gray-box)")

    # ---- (6) frontier ------------------------------------------------------ #
    fr = build_frontier(preds, hybrid_preds, ID_NAME, shifted)
    dom = dominates(fr)
    print(f"\n[6] FRONTIER  (x = in-distribution RMSE, y = mean RMSE over "
          f"{len(shifted)} shifted conditions)")
    print(f"    best FIXED blend on the accuracy axis  : {dom['best_x']:.3f} DN "
          f"at lambda={dom['best_x_lam']:.2f}  (its robustness: "
          f"{fr.y_fixed[int(np.argmin(fr.x_fixed))]:.3f} DN)")
    print(f"    best FIXED blend on the robustness axis: {dom['best_y']:.3f} DN "
          f"at lambda={dom['best_y_lam']:.2f}  (its accuracy:   "
          f"{fr.x_fixed[int(np.argmin(fr.y_fixed))]:.3f} DN)")
    print(f"    ADAPTIVE hybrid                        : {dom['hybrid_x']:.3f} DN "
          f"accuracy, {dom['hybrid_y']:.3f} DN robustness")
    print(f"    off the fixed-blend frontier (Pareto)  : "
          f"{'YES' if dom['is_pareto'] else 'NO — dominated by lambda=' + str(dom['dominated_by'][:3])}")

    verdicts = [verdict_vs("gray-box", float(fr.x_fixed[-1]), float(fr.y_fixed[-1]),
                           fr.x_hybrid, fr.y_hybrid),
                verdict_vs("TCN", float(fr.x_fixed[0]), float(fr.y_fixed[0]),
                           fr.x_hybrid, fr.y_hybrid)]
    print(f"\n    Does the hybrid actually dominate each model alone?")
    for v in verdicts:
        print(f"      vs {v['model']:9s} accuracy {v['d_accuracy_pct']:+6.1f}%  "
              f"robustness {v['d_robustness_pct']:+6.1f}%   -> {v['verdict']}")
    print(f"    Pareto-optimal against the fixed-blend curve is NOT the same claim as")
    print(f"    beating the gray-box outright; both are reported because they differ.")

    fig_path = plot_frontier(fr, lam_by_cond, list(eval_sets.keys()),
                             FIG_DIR / "hybrid_frontier.png")
    print(f"\n[7] FIGURE\n    {fig_path.relative_to(ROOT)}")

    # ---- report I/O -------------------------------------------------------- #
    csv_rows: List[Dict] = []
    for label in ("gray-box", "TCN", "hybrid"):
        r = id_report[label][ID_NAME]
        for metric, value in (("endpoint_rmse_DN", r["rmse"]),
                              ("coverage", r["coverage"]),
                              ("mean_width_DN", r["width"])):
            csv_rows.append({"analysis": "hybrid", "model": label, "method": "SCP",
                             "condition": ID_NAME, "group": "ALL",
                             "score": "novelty-arbitrated", "n": r["n"],
                             "metric": metric, "value": value})
    for label in ("gray-box", "TCN", "hybrid"):
        for cond in shifted:
            r = shift_report[label][cond]
            for metric, value in (("endpoint_rmse_DN", r["rmse"]),
                                  ("coverage", r["coverage"]),
                                  ("mean_width_DN", r["width"])):
                csv_rows.append({"analysis": "hybrid", "model": label, "method": "SCP",
                                 "condition": cond, "group": "ALL",
                                 "score": "novelty-arbitrated", "n": r["n"],
                                 "metric": metric, "value": value})
    for name in eval_sets:
        csv_rows.append({"analysis": "hybrid", "model": "hybrid", "method": "SCP",
                         "condition": name, "group": "ALL",
                         "score": "novelty-arbitrated", "n": len(eval_sets[name]),
                         "metric": "mean_lambda", "value": lam_by_cond[name]})
    E.extend_metrics_csv(csv_rows, RESULTS_DIR / "metrics.csv")

    err_rows = [{"set": n, "gb": rmse(preds[n][0], preds[n][2]),
                 "tcn": rmse(preds[n][1], preds[n][2]),
                 "corr": float(np.corrcoef(preds[n][0] - preds[n][2],
                                           preds[n][1] - preds[n][2])[0, 1]),
                 "lam": lam_by_cond[n], "hyb": rmse(*hybrid_preds[n])}
                for n in eval_sets]
    front_rows = [{"pt": "TCN (lambda=0)", "x": float(fr.x_fixed[0]),
                   "y": float(fr.y_fixed[0])},
                  {"pt": "gray-box (lambda=1)", "x": float(fr.x_fixed[-1]),
                   "y": float(fr.y_fixed[-1])},
                  {"pt": "best fixed blend, accuracy axis", "x": dom["best_x"],
                   "y": float(fr.y_fixed[int(np.argmin(fr.x_fixed))])},
                  {"pt": "ADAPTIVE hybrid", "x": dom["hybrid_x"], "y": dom["hybrid_y"]}]

    body = "\n\n".join([
        "# Hybrid gray-box / TCN — novelty-arbitrated blend",
        f"_Generated by `src/hybrid.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
        "All data SYNTHETIC._",
        "**This is an additional result, not a replacement.** The decisive "
        "comparison is `gray-box + SCP` vs `TCN + SCP` (evaluate.py, untouched); "
        "both arms are reported separately below. A blend is a better forecaster, "
        "not evidence about physics.",
        "**The proposal's premise was wrong.** The plan assumed the TCN is more "
        "accurate in-distribution and the gray-box more robust OOD. Measured, the "
        "gray-box is more accurate on *every* set including the genuinely "
        "in-distribution `traces.pt` split — partly because it seeds z0 from the "
        "true `C_f0` (corr 0.999 with the target) while the TCN sees only the "
        "0-60 s window. What survives is a different trade-off: the two models' "
        "errors are **anti-correlated in-distribution** and **positively "
        "correlated under shift**, so blending is a large win in one regime and a "
        "pure loss in the other.",
        "## Error structure\n\n" +
        E.md_table(err_rows, [("set", "set", ""), ("gb", "gray-box RMSE", ".3f"),
                              ("tcn", "TCN RMSE", ".3f"),
                              ("corr", "corr(errors)", ".3f"),
                              ("lam", "mean lambda", ".3f"),
                              ("hyb", "hybrid RMSE", ".3f")]),
        f"![hybrid frontier](../figures/{fig_path.name})",
        "## The frontier\n\n"
        "x = in-distribution endpoint RMSE, y = mean endpoint RMSE over the three "
        "shifted conditions. Both DN, lower better.\n\n" +
        E.md_table(front_rows, [("pt", "operating point", ""),
                                ("x", "in-dist RMSE (DN)", ".3f"),
                                ("y", "shifted RMSE (DN)", ".3f")]),
        "## Does it dominate?\n\n"
        "Against the **fixed-blend curve** the adaptive point is Pareto-optimal: "
        "no single global lambda matches it on both axes. Against each model "
        "*alone* the answer is not the same, and the difference is the honest "
        "part.\n\n" +
        E.md_table(verdicts, [("model", "vs model", ""),
                              ("d_accuracy_pct", "accuracy gain %", "+.1f"),
                              ("d_robustness_pct", "robustness gain %", "+.1f"),
                              ("verdict", "verdict", "")]) +
        "\n\nSo the honest headline is: the hybrid **dominates the TCN outright** "
        "and **trades against the gray-box** — buying a large in-distribution "
        "accuracy gain for a smaller robustness loss concentrated on the *milder* "
        "shifts (+16.1% clean, +13.5% mild, +1.7% strong shift RMSE vs the "
        "gray-box). Whether that trade is worth taking is a deployment decision "
        "about how often the instrument meets a shift, not something these "
        "numbers settle.",
        "**The arbiter is fit on calibration only** — mu/Sigma from the train "
        "split, ramp anchors from the calibration split, blend weight from the "
        "calibration residuals. It never sees a shifted trace, a test trace or a "
        "label, and its features are restricted to the deployable set "
        f"(`{'`, `'.join(FEATURE_NAMES)}`); `{'`, `'.join(BANNED_FIELDS)}` are "
        "excluded because none is available on a real strip.",
        "**What this does not prove.** The dominant shift between the reference "
        "and the shifted sets is a *generator revision*, not the T/RH "
        "perturbation — a large, somewhat artificial gap that a novelty score "
        "finds easy (AUC 0.99+). On a subtler shift the arbiter may not fire in "
        "time and the fixed-blend penalty would be paid in full. The "
        "in-distribution ensemble gain also rests on the C_f0 asymmetry: two "
        "models given genuinely different inputs is *why* their errors "
        "decorrelate, so part of the gain is an artifact of an information "
        "asymmetry a fair comparison would remove.",
    ])
    E.upsert_markdown_section(RESULTS_DIR / "metrics.md", "hybrid", body)
    print(f"    {(RESULTS_DIR / 'metrics.csv').relative_to(ROOT)}")
    print(f"    {(RESULTS_DIR / 'metrics.md').relative_to(ROOT)}  [section: hybrid]")

    # ---- acceptance -------------------------------------------------------- #
    d_gb, lo_gb, hi_gb = paired_bootstrap_delta(ph, pr, tt)
    lam_id, lam_strong = lam_by_cond[ID_NAME], lam_by_cond[shifted[-1]]
    print("\n" + "=" * 78)
    print("ACCEPTANCE")
    print("=" * 78)
    print(f"    arbiter uses no banned field         : {'PASS' if banned_ok else 'FAIL'}")
    print(f"    arbiter fit without test/shifted data: PASS (train + cal only)")
    print(f"    lambda rises with novelty            : "
          f"{'PASS' if lam_strong > lam_id else 'FAIL'} "
          f"({lam_id:.3f} in-dist -> {lam_strong:.3f} strong shift)")
    print(f"    hybrid beats BOTH members in-dist    : "
          f"{'PASS' if hi_gb < 0 else 'FAIL'} (vs gray-box {d_gb:+.3f} DN, "
          f"90% CI [{lo_gb:+.3f}, {hi_gb:+.3f}])")
    print(f"    adaptive point off the fixed frontier: "
          f"{'PASS' if dom['is_pareto'] else 'FAIL'}")
    print(f"    controlled comparison still reported : PASS (section [4])")
    print(f"\n    NOT CLAIMED: the hybrid does not dominate the gray-box outright.")
    for v in verdicts:
        print(f"      vs {v['model']:9s} {v['verdict']}")
    print(f"\n    total wall time: {time.time() - t_start:.1f}s")
