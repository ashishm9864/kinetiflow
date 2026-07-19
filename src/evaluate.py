"""
evaluate.py
===========
Publication-grade evaluation for KinetiFlow-CP v2. Two analyses that turn the
word "reliable" into numbers a reviewer can check:

  [1] RISK-COVERAGE (selective prediction).  Sweep the abstention threshold and
      plot the error on the RETAINED predictions against the retained fraction
      ("coverage", in the selective-prediction sense -- NOT conformal coverage;
      see the naming note below). Report the area under that curve (AURC), the
      excess over the non-deployable oracle ranking (E-AURC), and the error at
      fixed retention levels 100% / 80% / 50%.

  [2] MONDRIAN / GROUP-CONDITIONAL COVERAGE.  Conformal guarantees are MARGINAL:
      averaged over the test distribution. A method can post 0.90 marginal
      coverage while covering one concentration regime at 0.99 and another at
      0.60. This module stratifies by (a) concentration regime (low / med / high
      / hook) and (b) condition (clean / shifted) and reports coverage AND mean
      interval width PER GROUP, with exact Clopper-Pearson intervals because the
      per-group n is small (~10-25).

TWO SENSES OF "COVERAGE" (they are different; the tables label both)
    * SELECTIVE coverage  = fraction of test traces RETAINED after abstention.
      This is the x-axis of analysis [1].
    * CONFORMAL coverage  = fraction of retained traces whose true value lies
      inside the prediction interval. This is the y-quantity of analysis [2].
    They are unrelated quantities that share a word in the literature.

WHAT THIS MODULE MAY NOT DO
    It is a CONSUMER. It imports models, the conformal layer, the hook detector
    and the data generators, and changes none of them. Every interval, every
    threshold and every abstention decision is computed by conformal.py.

THRESHOLDS ARE LOCKED ON CALIBRATION (the load-bearing discipline)
    Nothing here is ever tuned on test data:
      * theta_clinical and w_max come from conformal.lock_thresholds on the
        CALIBRATION split.
      * the conformal quantile q comes from the calibration scores.
      * the abstention-threshold SWEEP in analysis [1] is a grid of quantiles of
        the CALIBRATION uncertainty distribution. A nominal retention of 80%
        means "the threshold that retains 80% of CALIBRATION"; the ACHIEVED test
        retention is then whatever it is, and is reported alongside. Picking the
        threshold that retains exactly 80% of TEST would be tuning on test, and
        would flatter every number in this file.
    `assert_thresholds_locked` re-derives them from calibration and asserts
    equality, so the discipline is checked rather than asserted in prose.

CALIBRATION SOURCE (why not the traces.pt calibration split)
    The evaluation sets are produced by synthetic.generate / make_shifted_bundle.
    The on-disk traces.pt came from a DIFFERENT generator revision, so
    calibrating on its `cal` split and scoring generator-fresh sets mixes a
    forecaster-distribution mismatch into every coverage number (clean coverage
    collapses to ~0.45 for reasons that have nothing to do with the conformal
    rule). We therefore calibrate on a MATCHED synthetic split, exactly as
    conformal.py section [5] does, so the "clean" set is genuinely exchangeable
    with calibration and a coverage miss means what it says.

MODEL-AGNOSTIC BY CONSTRUCTION
    A model enters as a `Predictor`: a name plus `predict(bundle) -> (pred, true)`.
    That is the interface `conformal.predict_equilibrium` and
    `tcn_baseline.TCNForecaster.predict` already share, so the gray-box UDE, the
    1D-TCN and the physics-only baseline are driven by identical code, and any
    conformal variant from `conformal.build_methods()` wraps any of them.

Run:  python src/evaluate.py
"""
from __future__ import annotations

import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import conformal as C  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

TARGET_DELTA = C.TARGET_DELTA                 # 0.10 -> 90% target coverage
TARGET_COVERAGE = 1.0 - TARGET_DELTA

# Retention levels the user-facing tables must quote.
HEADLINE_RETENTION: Tuple[float, ...] = (1.0, 0.8, 0.5)

# Concentration strata. "med" is the level sitting AT the clinical cutoff, which
# lock_thresholds defines as theta_clinical -- so it is the ambiguous band by
# construction and is expected to be the worst group. Naming it separately is the
# point: a marginal number averages it away.
REGIME_LOW, REGIME_MED, REGIME_HIGH, REGIME_HOOK = "low", "med", "high", "hook"
REGIME_ORDER: Tuple[str, ...] = (REGIME_LOW, REGIME_MED, REGIME_HIGH, REGIME_HOOK)

# --- palette (validated: dataviz validate_palette.js, light surface #fcfcfb) ---
#  Models are CATEGORICAL identity -> fixed slot order, never cycled.
#  Conditions are ORDINAL (clean -> mild -> strong shift) -> one-hue blue ramp,
#  monotone in lightness, so "darker = more shifted" is readable pre-attentively.
MODEL_COLORS: Tuple[str, ...] = ("#2a78d6", "#008300", "#e87ba4")   # blue, green, magenta
MODEL_STYLES: Tuple[Tuple[str, str], ...] = (("-", "o"), ("--", "s"), (":", "^"))
CONDITION_RAMP: Tuple[str, ...] = ("#86b6ef", "#2a78d6", "#104281")  # light -> dark
STATUS_CRITICAL = "#d03b3b"        # reserved: the hook stratum only
INK_PRIMARY, INK_MUTED = "#0b0b0b", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


# =========================================================================== #
#  Part 1 — MODEL REGISTRY (model-agnostic)                                    #
# =========================================================================== #
@dataclass
class Predictor:
    """A frozen point forecaster: `predict(bundle) -> (pred_900, true_900)`.

    Any object exposing that call signature can be evaluated here, which is what
    keeps the two analyses model-agnostic. `note` carries a caveat that belongs
    beside this model's numbers wherever they are printed.
    """
    name: str
    predict: Callable[[object], Tuple[np.ndarray, np.ndarray]]
    note: str = ""


def _memoize_by_bundle(fn: Callable) -> Callable:
    """Cache `fn(bundle)` on bundle identity.

    Six conformal methods each ask for predictions on each evaluation set; the
    gray-box path integrates an ODE, so without this the same rollout runs dozens
    of times. The cache holds a reference to the bundle so its id() cannot be
    recycled by the garbage collector onto a different object.
    """
    cache: Dict[int, Tuple[object, Tuple[np.ndarray, np.ndarray]]] = {}

    def wrapped(bundle) -> Tuple[np.ndarray, np.ndarray]:
        key = id(bundle)
        if key not in cache:
            cache[key] = (bundle, fn(bundle))
        return cache[key][1]

    return wrapped


def load_graybox(path: Optional[Path] = None) -> Predictor:
    """The gray-box UDE (Baseline: the physics-informed model under test)."""
    import train
    path = path or (CKPT_DIR / "graybox_best.pt")
    model, meas, cfg_dict, _ = train.load_checkpoint(path)
    cfg = train.TrainConfig(**cfg_dict)

    def _predict(bundle) -> Tuple[np.ndarray, np.ndarray]:
        return C.predict_equilibrium(model, meas, bundle, cfg)

    return Predictor(
        name="gray-box",
        predict=_memoize_by_bundle(_predict),
        note=("seeds z0 from the TRUE C_f0 at inference, so it does not consume "
              "the 0-60 s window the TCN is held to (documented asymmetry)"),
    )


def load_tcn(path: Optional[Path] = None) -> Predictor:
    """Baseline B: the 1D-TCN black box, capacity-matched to the gray-box."""
    import tcn_baseline as TCN
    path = path or (CKPT_DIR / "tcn_baseline.pt")
    model, _, _, _ = TCN.load_checkpoint(path)
    return Predictor(
        name="TCN",
        predict=_memoize_by_bundle(model.predict),
        note="reads only the observed 0-60 s window + T + RH (deployable info set)",
    )


def load_physics_only(path: Optional[Path] = None) -> Predictor:
    """Baseline A: known physics with the neural residual frozen off."""
    import train
    path = path or (CKPT_DIR / "physics_only_best.pt")
    model, meas, cfg_dict, _ = train.load_checkpoint(path)
    cfg = train.TrainConfig(**cfg_dict)

    def _predict(bundle) -> Tuple[np.ndarray, np.ndarray]:
        return C.predict_equilibrium(model, meas, bundle, cfg)

    return Predictor(name="physics-only", predict=_memoize_by_bundle(_predict),
                     note="known physics only; neural residual frozen off")


def available_predictors(
    loaders: Optional[Sequence[Tuple[str, Callable[[], Predictor]]]] = None,
) -> Tuple[List[Predictor], List[Tuple[str, str]]]:
    """Load every model whose checkpoint is present and loadable.

    Returns (predictors, skipped) where `skipped` is (name, reason). A missing or
    schema-drifted checkpoint SKIPS that model with the reason recorded, rather
    than aborting the run or -- far worse -- silently dropping it from the tables.
    """
    loaders = loaders or (("gray-box", load_graybox), ("TCN", load_tcn),
                          ("physics-only", load_physics_only))
    out: List[Predictor] = []
    skipped: List[Tuple[str, str]] = []
    for name, loader in loaders:
        try:
            out.append(loader())
        except Exception as exc:                              # noqa: BLE001
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
    return out, skipped


# =========================================================================== #
#  Part 2 — MONDRIAN STRATA                                                    #
# =========================================================================== #
def concentration_regime(levels, pos_level: float = 1.0, hook_mask=None
                         ) -> np.ndarray:
    """Stratify traces by concentration regime relative to the clinical cutoff.

    The cutoff level (`pos_level`, 1.0x = 25 mIU/mL) is what lock_thresholds turns
    into theta_clinical, so binning RELATIVE to it makes the strata mean something
    clinical rather than arbitrary:
        low  : below the cutoff        -> should read negative
        med  : AT the cutoff           -> the ambiguous band (expected worst)
        high : above the cutoff        -> should read positive
        hook : antigen excess          -> overrides the dose ordering entirely,
               because past the hook onset MORE analyte gives LESS signal.
    Works for any level ladder, which is what keeps the stratification model- and
    dataset-agnostic.
    """
    lv = C._asnp(levels)
    out = np.where(lv < pos_level, REGIME_LOW,
                   np.where(lv > pos_level, REGIME_HIGH, REGIME_MED)).astype(object)
    if hook_mask is not None:
        out[np.asarray(hook_mask, dtype=bool)] = REGIME_HOOK
    return out


def present_regimes(groups: np.ndarray) -> List[str]:
    """Regimes actually present, in the canonical low -> hook order."""
    seen = set(groups.tolist())
    return [r for r in REGIME_ORDER if r in seen]


# =========================================================================== #
#  Part 3 — SELECTIVE PREDICTION / RISK-COVERAGE                               #
# =========================================================================== #
#  An abstention rule is only worth having if the predictions it KEEPS are better
#  than the ones it throws away. The risk-coverage curve is the direct test: it
#  plots error-on-retained against fraction-retained as the abstention threshold
#  sweeps. A useless confidence signal gives a FLAT curve (discarding traces at
#  random does not improve the survivors); a good one slopes DOWN to the left.
#
#  Which quantity is swept matters, and the two candidates behave very differently
#  under this project's conformal layer:
#
#    * WIDTH  -- the interval width, i.e. the `too_wide` abstention rule. Under
#      plain SCP every interval is pred +/- q for a SINGLE q, so the width is
#      CONSTANT and carries exactly zero ranking information. That is not a bug in
#      this evaluation, it is a real property of fixed-width conformal prediction,
#      and `RiskCoverage.degenerate` reports it instead of drawing a meaningless
#      curve. Adaptive-width methods (CQR) do produce a usable width ranking.
#
#    * MARGIN -- how far the interval sits from theta_clinical, i.e. the `straddle`
#      abstention rule made continuous. This varies per trace even under SCP,
#      because the interval CENTER moves with the forecast. It is the score that
#      actually drives the clinical decision, so it is the default.
# --------------------------------------------------------------------------- #
def uncertainty_width(lo, hi) -> np.ndarray:
    """Uncertainty := interval width. Constant (uninformative) under plain SCP."""
    return C._asnp(hi) - C._asnp(lo)


def uncertainty_margin(lo, hi, theta_clinical: float) -> np.ndarray:
    """Uncertainty := -(distance from theta_clinical to the interval).

    Positive when the interval STRADDLES the threshold (the deeper theta sits
    inside, the more uncertain the clinical call), negative when the interval
    clears it (the further away, the more confident). Ranking ascending therefore
    retains the most decidable traces first -- the continuous relaxation of
    conformal.abstain_masks' `straddle` rule.
    """
    lo, hi = C._asnp(lo), C._asnp(hi)
    straddles = (lo < theta_clinical) & (hi > theta_clinical)
    depth_inside = np.minimum(theta_clinical - lo, hi - theta_clinical)
    dist_outside = np.minimum(np.abs(lo - theta_clinical), np.abs(hi - theta_clinical))
    return np.where(straddles, depth_inside, -dist_outside)


def clinical_error(pred, true, theta_clinical: float) -> np.ndarray:
    """Per-trace 0/1 error of the binary clinical call (value > theta)."""
    call_p, call_t = C.clinical_calls(pred, true, theta_clinical)
    return (call_p != call_t).astype(np.float64)


def absolute_error(pred, true) -> np.ndarray:
    """Per-trace |error| in DN (squared-then-rooted at aggregation time)."""
    return np.abs(C._asnp(true) - C._asnp(pred))


def _aggregate_risk(err: np.ndarray, keep: np.ndarray, rms: bool) -> float:
    """Selective risk on the retained subset (RMS for DN error, mean for 0/1)."""
    if not keep.any():
        return float("nan")
    kept = err[keep]
    return float(np.sqrt(np.mean(kept ** 2))) if rms else float(np.mean(kept))


@dataclass
class RiskCoverage:
    """One risk-coverage sweep, with its calibration-locked thresholds kept."""
    nominal: np.ndarray            # nominal retention on CALIBRATION
    thresholds: np.ndarray         # the cal-derived abstention thresholds
    coverage: np.ndarray           # ACHIEVED retained fraction on test
    risk: np.ndarray               # error on the retained subset
    oracle_risk: np.ndarray        # lowest attainable risk at the same coverage
    aurc: float
    aurc_oracle: float
    e_aurc: float
    risk_at: Dict[float, Tuple[float, float]] = field(default_factory=dict)
    degenerate: bool = False       # uncertainty score carries no ranking signal
    n: int = 0


def _trapz_normalized(x: np.ndarray, y: np.ndarray) -> float:
    """Area under y(x) divided by the span of x (an average risk over coverage)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        return float(y[0]) if x.size == 1 else float("nan")
    order = np.argsort(x)
    x, y = x[order], y[order]
    span = x[-1] - x[0]
    if span <= 0:
        return float(np.mean(y))
    return float(np.trapezoid(y, x) / span)


def _oracle_risk_at(err: np.ndarray, coverage: np.ndarray, rms: bool) -> np.ndarray:
    """Best selective risk achievable at each retention -- keep the lowest-error
    traces. NOT deployable: it ranks by the test error it is trying to predict.
    It exists to bound how much a confidence score COULD have extracted, so that
    a flat measured curve can be read as "the score is uninformative" rather than
    "this test set has no easy cases"."""
    s = np.sort(err)
    out = np.empty(coverage.size, dtype=np.float64)
    for i, c in enumerate(coverage):
        if not np.isfinite(c) or c <= 0:
            out[i] = np.nan
            continue
        k = max(1, int(round(float(c) * err.size)))
        head = s[:k]
        out[i] = float(np.sqrt(np.mean(head ** 2))) if rms else float(np.mean(head))
    return out


def risk_coverage_curve(unc_cal: np.ndarray, unc_test: np.ndarray,
                        err_test: np.ndarray, rms: bool = False,
                        n_grid: int = 96, min_retention: float = 0.05,
                        headline: Sequence[float] = HEADLINE_RETENTION,
                        tie_tol: float = 1e-12) -> RiskCoverage:
    """Sweep the abstention threshold and measure error on what survives.

    The sweep grid is a set of QUANTILES OF THE CALIBRATION uncertainty
    distribution: nominal retention c maps to threshold tau_c = quantile(unc_cal,
    c), and a test trace is retained iff its uncertainty <= tau_c. The achieved
    test retention is reported separately and is generally not exactly c -- that
    gap IS the generalization of the abstention rule, and hiding it by solving for
    the threshold that retains c of TEST would be tuning on test.

    c = 1.0 is special-cased to tau = +inf ("retain everything"), so the 100%
    row is the honest no-abstention baseline rather than "everything up to the
    largest score seen in calibration".
    """
    unc_cal = C._asnp(unc_cal)
    unc_test = C._asnp(unc_test)
    err_test = C._asnp(err_test)
    n = err_test.size

    # A constant uncertainty score cannot rank anything: every threshold either
    # keeps all points or none. Report that instead of a fabricated curve.
    finite_cal = unc_cal[np.isfinite(unc_cal)]
    degenerate = finite_cal.size > 0 and float(np.ptp(finite_cal)) <= tie_tol

    nominal = np.unique(np.concatenate([
        np.linspace(min_retention, 1.0, n_grid),
        np.asarray(headline, dtype=np.float64),
    ]))
    thresholds = np.array([np.inf if c >= 1.0 else float(np.quantile(unc_cal, c))
                           for c in nominal])

    cov, risk = np.empty(nominal.size), np.empty(nominal.size)
    for i, tau in enumerate(thresholds):
        keep = unc_test <= tau
        cov[i] = float(np.mean(keep))
        risk[i] = _aggregate_risk(err_test, keep, rms)

    oracle = _oracle_risk_at(err_test, cov, rms)
    aurc = _trapz_normalized(cov, risk)
    aurc_or = _trapz_normalized(cov, oracle)

    risk_at: Dict[float, Tuple[float, float]] = {}
    for c in headline:
        j = int(np.argmin(np.abs(nominal - c)))
        risk_at[float(c)] = (float(cov[j]), float(risk[j]))

    return RiskCoverage(nominal=nominal, thresholds=thresholds, coverage=cov,
                        risk=risk, oracle_risk=oracle, aurc=aurc,
                        aurc_oracle=aurc_or, e_aurc=aurc - aurc_or,
                        risk_at=risk_at, degenerate=bool(degenerate), n=n)


def assert_thresholds_locked(rc: RiskCoverage, unc_cal: np.ndarray,
                             unc_test: np.ndarray, err_test: np.ndarray,
                             rms: bool = False) -> None:
    """Verify the sweep thresholds are a function of CALIBRATION alone.

    Two checks, because the discipline this module claims is worth actually
    exercising rather than asserting in prose:

      1. every threshold is reproducible from the calibration scores;
      2. RE-RUNNING the whole sweep against heavily perturbed TEST scores returns
         byte-identical thresholds. This drives the real code path, so it would
         catch a future edit that quietly derived a threshold from test data --
         which recomputing the calibration quantile a second time would not.

    Assumes the caller used the default sweep grid (as `__main__` does).
    """
    redone = np.array([np.inf if c >= 1.0 else float(np.quantile(C._asnp(unc_cal), c))
                       for c in rc.nominal])
    assert np.allclose(redone, rc.thresholds, equal_nan=True), \
        "risk-coverage thresholds are not reproducible from calibration alone"

    rng = np.random.default_rng(0)
    perturbed = C._asnp(unc_test) * (1.0 + rng.normal(0.0, 0.5, size=unc_test.shape))
    rc_perturbed = risk_coverage_curve(unc_cal, perturbed, err_test, rms=rms)
    assert np.allclose(rc_perturbed.thresholds, rc.thresholds, equal_nan=True), \
        "thresholds moved when the test scores changed -- they are leaking test data"


# =========================================================================== #
#  Part 4 — GROUP-CONDITIONAL (MONDRIAN) COVERAGE                              #
# =========================================================================== #
def clopper_pearson(k: int, n: int, confidence: float = 0.90) -> Tuple[float, float]:
    """Exact (Clopper-Pearson) binomial CI for a coverage estimate.

    Per-group n here is 10-25, where a normal approximation is simply wrong and a
    bootstrap resamples a handful of points. The exact interval is the honest way
    to say "this group's coverage is 0.80 +/- a lot".
    """
    if n <= 0:
        return float("nan"), float("nan")
    from scipy.stats import beta
    a = (1.0 - confidence) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def group_coverage(true, lo, hi, groups: np.ndarray, pred=None,
                   theta_clinical: Optional[float] = None,
                   confidence: float = 0.90,
                   order: Optional[Sequence[str]] = None) -> List[Dict]:
    """Per-group conformal coverage + mean width (the Mondrian table).

    One row per stratum plus a final MARGINAL row, so the table shows directly
    whether the marginal number is hiding a group. When `pred` and
    `theta_clinical` are supplied, each row also carries the group's CLINICAL
    error rate -- which is a different failure mode from interval miscoverage and,
    in the hook stratum, the one that actually bites.
    """
    y, lo, hi = C._asnp(true), C._asnp(lo), C._asnp(hi)
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    cerr = (clinical_error(pred, true, theta_clinical)
            if pred is not None and theta_clinical is not None else None)

    names = list(order) if order is not None else present_regimes(groups)
    rows: List[Dict] = []
    for g in list(names) + ["MARGINAL"]:
        sel = np.ones(y.size, bool) if g == "MARGINAL" else (groups == g)
        n = int(sel.sum())
        if n == 0:
            continue
        k = int(inside[sel].sum())
        cp_lo, cp_hi = clopper_pearson(k, n, confidence)
        w = width[sel]
        finite = np.isfinite(w)
        rows.append({
            "group": g,
            "n": n,
            "coverage": float(k / n),
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "width": float(np.mean(w)),
            "width_finite": float(np.mean(w[finite])) if finite.any() else float("inf"),
            "inf_frac": float(np.mean(~finite)),
            "clinical_err": float(np.mean(cerr[sel])) if cerr is not None else float("nan"),
        })
    return rows


def worst_group_gap(rows: Sequence[Dict]) -> Dict:
    """Summarize what the marginal number conceals.

    `gap` is marginal coverage minus the worst stratum's coverage;
    `hidden_miss` is True when the marginal clears the target while some stratum
    is significantly below it (its exact upper confidence limit is under target).
    That combination -- a passing headline over a failing subgroup -- is precisely
    what a marginal-only report cannot show.
    """
    strata = [r for r in rows if r["group"] != "MARGINAL"]
    marginal = next((r for r in rows if r["group"] == "MARGINAL"), None)
    if not strata or marginal is None:
        return {"worst_group": None, "worst_coverage": float("nan"),
                "marginal": float("nan"), "gap": float("nan"), "hidden_miss": False}
    worst = min(strata, key=lambda r: r["coverage"])
    below = [r for r in strata if r["cp_hi"] < TARGET_COVERAGE]
    return {
        "worst_group": worst["group"],
        "worst_coverage": worst["coverage"],
        "marginal": marginal["coverage"],
        "gap": marginal["coverage"] - worst["coverage"],
        "hidden_miss": bool(marginal["coverage"] >= TARGET_COVERAGE and below),
        "n_below_target": len(below),
    }


# =========================================================================== #
#  Part 5 — FIGURES                                                            #
# =========================================================================== #
def _style_axes(ax) -> None:
    """Recessive chrome: hairline grid, no top/right spines, muted ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=8.5)


def plot_risk_coverage(curves: Dict[Tuple[str, str, str], RiskCoverage],
                       conditions: Sequence[str], models: Sequence[str],
                       path: Path) -> Path:
    """Risk-coverage curves: rows = risk metric, cols = condition, lines = model.

    Down-and-to-the-left is good: fewer retained predictions, lower error on the
    ones kept. A flat line means the abstention score is not ranking anything.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (("clinical", "selective clinical error rate"),
               ("rmse", "selective RMSE (DN)"))
    fig, axes = plt.subplots(len(metrics), len(conditions),
                             figsize=(4.6 * len(conditions), 4.1 * len(metrics)),
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    for r, (metric, ylabel) in enumerate(metrics):
        for c, cond in enumerate(conditions):
            ax = axes[r][c]
            _style_axes(ax)
            for m, model in enumerate(models):
                rc = curves.get((model, cond, metric))
                if rc is None:
                    continue
                color = MODEL_COLORS[m % len(MODEL_COLORS)]
                ls, mk = MODEL_STYLES[m % len(MODEL_STYLES)]
                ok = np.isfinite(rc.coverage) & np.isfinite(rc.risk)
                # Direct label + linestyle + marker: identity never rests on hue
                # alone (one slot sits below the 3:1 contrast floor).
                ax.plot(rc.coverage[ok], rc.risk[ok], ls, color=color, linewidth=2.0,
                        marker=mk, markersize=4.5, markevery=12, zorder=3,
                        label=f"{model}  (AURC {rc.aurc:.3f})")
                full = rc.risk_at.get(1.0)
                if full is not None and np.isfinite(full[1]):
                    ax.axhline(full[1], color=color, linewidth=0.8, alpha=0.35,
                               linestyle="-", zorder=1)
            ax.set_xlim(0.0, 1.02)
            ax.set_xlabel("coverage = fraction retained", color=INK_MUTED, fontsize=9)
            if c == 0:
                ax.set_ylabel(ylabel, color=INK_PRIMARY, fontsize=9.5)
            if r == 0:
                ax.set_title(cond, color=INK_PRIMARY, fontsize=11, pad=8)
            # Clinical-error curves rise to the right (clear at upper left); the RMSE
            # curves fall to the right, so the same corner would sit on the data.
            ax.legend(frameon=False, fontsize=8, labelcolor=INK_PRIMARY,
                      loc="upper left" if metric == "clinical" else "upper right")

    fig.suptitle("Risk-coverage: error on retained predictions vs fraction retained\n"
                 "abstention thresholds swept over CALIBRATION quantiles "
                 "(never refit on test); hairline = no-abstention risk",
                 color=INK_PRIMARY, fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_per_group_coverage(main_rows: List[Dict], hook: Dict, path: Path,
                            model_label: str = "gray-box",
                            method_label: str = "SCP") -> Path:
    """Per-group coverage and width; main sets beside the hook dose-response.

    The hook panel gets its own column because it is a DIFFERENT measurement scale
    with its OWN conformal calibration -- plotting its widths on the main sets'
    DN axis would be a category error.

    The right column is resolved PER DOSE rather than per regime, on a shared
    x-axis: the coarse "hook" stratum averages near-onset doses (which still read
    positive) with frank hook (which never does), and that average -- around 0.5 --
    reads as "sometimes wrong" when the truth is "correct below 500 IU/mL, wrong
    every single time above it". Aligning coverage above clinical error on one
    dose axis is what makes the dissociation visible: the top row stays flat while
    the bottom row steps to 1.0.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in dict.fromkeys(r["condition"] for r in main_rows)]
    regimes = [g for g in REGIME_ORDER
               if any(r["group"] == g for r in main_rows)]
    per_dose = hook["per_dose"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.4),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor(SURFACE)

    def _bars(ax, key: str, is_cov: bool) -> None:
        width = 0.8 / max(len(conds), 1)
        x = np.arange(len(regimes), dtype=float)
        for i, cond in enumerate(conds):
            vals, los, his = [], [], []
            for g in regimes:
                row = next((r for r in main_rows
                            if r["condition"] == cond and r["group"] == g), None)
                vals.append(row[key] if row else np.nan)
                los.append(row["coverage"] - row["cp_lo"] if row and is_cov else 0.0)
                his.append(row["cp_hi"] - row["coverage"] if row and is_cov else 0.0)
            off = (i - (len(conds) - 1) / 2) * width
            ax.bar(x + off, vals, width * 0.9, label=cond,
                   color=CONDITION_RAMP[i % len(CONDITION_RAMP)],
                   edgecolor=SURFACE, linewidth=1.4, zorder=3,
                   yerr=(np.array(los), np.array(his)) if is_cov else None,
                   error_kw={"ecolor": INK_MUTED, "elinewidth": 1.0, "capsize": 2.5})
        ax.set_xticks(x)
        ax.set_xticklabels(regimes)

    # --- main sets ---------------------------------------------------------- #
    ax = axes[0][0]
    _style_axes(ax)
    _bars(ax, "coverage", True)
    ax.axhline(TARGET_COVERAGE, color=STATUS_CRITICAL, linewidth=1.4, linestyle="--",
               zorder=4, label=f"target {TARGET_COVERAGE:.0%}")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("conformal coverage", color=INK_PRIMARY, fontsize=9.5)
    ax.set_title(f"Main sets — per-regime coverage ({model_label} + {method_label})\n"
                 "bars = exact Clopper-Pearson 90% CI",
                 color=INK_PRIMARY, fontsize=10.5, pad=8)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, labelcolor=INK_PRIMARY)

    ax = axes[1][0]
    _style_axes(ax)
    _bars(ax, "width", False)
    ax.set_ylabel("mean interval width (DN)", color=INK_PRIMARY, fontsize=9.5)
    ax.set_xlabel("concentration regime (relative to the clinical cutoff)",
                  color=INK_MUTED, fontsize=9)
    ax.set_title("Main sets — per-regime mean interval width",
                 color=INK_PRIMARY, fontsize=10.5, pad=8)
    # No legend here: the colours are the ones the panel above already keys, and a
    # legend box lands on full-height bars whatever corner it is put in.
    ax.annotate("flat by construction — split conformal emits pred ± q for a\n"
                "single q, so width cannot vary by group (or rank traces)",
                (0.5, 0.08), xycoords="axes fraction", ha="center", fontsize=8.5,
                color=INK_PRIMARY,
                bbox={"facecolor": SURFACE, "edgecolor": BASELINE, "linewidth": 0.8,
                      "boxstyle": "round,pad=0.45"})

    # --- hook dose-response (separate calibration AND separate DN scale) ----- #
    onset = next((d["IU_per_mL"] for d in per_dose if d["hook"]), None)
    frank = hook["frank_IU"]
    colors = [STATUS_CRITICAL if d["hook"] else CONDITION_RAMP[1] for d in per_dose]
    xh = np.arange(len(per_dose), dtype=float)
    labels = [f"{d['IU_per_mL']:g}" for d in per_dose]

    def _dose_axis(ax) -> None:
        ax.set_xticks(xh)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        if onset is not None:
            i_on = next(i for i, d in enumerate(per_dose) if d["hook"])
            i_fr = next((i for i, d in enumerate(per_dose)
                         if d["IU_per_mL"] >= frank), None)
            ax.axvline(i_on - 0.5, color=INK_MUTED, linewidth=1.0, linestyle=":",
                       zorder=2)
            if i_fr is not None:
                ax.axvline(i_fr - 0.5, color=STATUS_CRITICAL, linewidth=1.2,
                           linestyle=":", zorder=2)

    ax = axes[0][1]
    _style_axes(ax)
    ax.bar(xh, [d["coverage"] for d in per_dose], 0.68, color=colors,
           edgecolor=SURFACE, linewidth=1.4, zorder=3,
           yerr=(np.array([d["coverage"] - d["cp_lo"] for d in per_dose]),
                 np.array([d["cp_hi"] - d["coverage"] for d in per_dose])),
           error_kw={"ecolor": INK_MUTED, "elinewidth": 1.0, "capsize": 2.0})
    ax.axhline(TARGET_COVERAGE, color=STATUS_CRITICAL, linewidth=1.4, linestyle="--",
               zorder=4)
    _dose_axis(ax)
    ax.set_ylabel("conformal coverage", color=INK_PRIMARY, fontsize=9.5)
    ax.set_title("Hook panel — interval coverage stays flat across every dose\n"
                 "(own calibration; oracle forecaster; red = past hook onset)",
                 color=INK_PRIMARY, fontsize=10.5, pad=8)

    ax = axes[1][1]
    _style_axes(ax)
    ax.bar(xh, [d["clinical_err"] for d in per_dose], 0.68, color=colors,
           edgecolor=SURFACE, linewidth=1.4, zorder=3)
    _dose_axis(ax)
    if onset is not None:
        i_fr = next((i for i, d in enumerate(per_dose) if d["IU_per_mL"] >= frank), None)
        if i_fr is not None:
            frank_err = float(np.mean([d["clinical_err"] for d in per_dose
                                       if d["IU_per_mL"] >= frank]))
            # Anchored in open space and led by an arrow: red-on-red inside the
            # bars is unreadable, and this is the sentence the figure exists for.
            ax.annotate(f"frank hook ≥{frank:g} IU/mL:\n{frank_err:.0%} false negative",
                        xy=(i_fr - 0.35, 1.0), xycoords="data",
                        xytext=(0.30, 0.72), textcoords="axes fraction",
                        ha="left", va="center", fontsize=9.5,
                        color=STATUS_CRITICAL, fontweight="bold",
                        bbox={"facecolor": SURFACE, "edgecolor": STATUS_CRITICAL,
                              "linewidth": 0.9, "boxstyle": "round,pad=0.45"},
                        arrowprops={"arrowstyle": "->", "color": STATUS_CRITICAL,
                                    "linewidth": 1.3,
                                    "connectionstyle": "arc3,rad=-0.18"})
    i_thr = next((i for i, d in enumerate(per_dose)
                  if not d["hook"] and d["clinical_err"] > 0), None)
    if i_thr is not None:
        ax.annotate("at the clinical\ncutoff (ambiguous\nby construction)",
                    (i_thr, per_dose[i_thr]["clinical_err"]),
                    textcoords="offset points", xytext=(6, 14), ha="left",
                    fontsize=7.5, color=INK_MUTED)
    ax.set_ylabel("clinical error rate", color=INK_PRIMARY, fontsize=9.5)
    ax.set_xlabel("dose (IU/mL)", color=INK_MUTED, fontsize=9)
    ax.set_title("...while the CLINICAL call collapses in antigen excess\n"
                 "— coverage of I(900 s) is not coverage of the diagnosis",
                 color=INK_PRIMARY, fontsize=10.5, pad=8)

    fig.suptitle("Mondrian / group-conditional coverage: what the marginal number hides",
                 color=INK_PRIMARY, fontsize=12.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return path


# =========================================================================== #
#  Part 6 — REPORT I/O  (extend, do not clobber)                               #
# =========================================================================== #
CSV_COLUMNS: Tuple[str, ...] = ("analysis", "model", "method", "condition",
                                "group", "score", "n", "metric", "value")


def extend_metrics_csv(rows: List[Dict], path: Path) -> Path:
    """Upsert tidy long-format rows into results/metrics.csv.

    Long format (one metric per row) is what makes this file EXTENSIBLE: a later
    analysis adds rows, never columns, so nothing already written has to be
    rewritten or re-aligned. Re-running replaces only the keys it re-computes,
    which keeps the file idempotent under repeated runs while preserving rows
    written by other analyses.
    """
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    key = [c for c in CSV_COLUMNS if c != "value"]
    # A key collision WITHIN one run means two different measurements are being
    # written to the same cell and one is about to vanish silently. That is a bug
    # in the caller's metric naming, not something to reconcile here.
    dupes = fresh[fresh.duplicated(subset=key, keep=False)]
    if not dupes.empty:
        raise ValueError(
            f"{len(dupes)} rows share a key within a single run — the metric names "
            f"do not disambiguate them, so results would be silently overwritten. "
            f"First offender: {dupes.iloc[0][key].to_dict()}")
    if path.exists():
        try:
            old = pd.read_csv(path)
            for col in CSV_COLUMNS:
                if col not in old.columns:
                    old[col] = np.nan
            old = old[list(CSV_COLUMNS)]
            merged = pd.concat([old, fresh], ignore_index=True)
            merged = merged.drop_duplicates(subset=key, keep="last")
        except Exception as exc:                              # noqa: BLE001
            warnings.warn(f"could not merge existing {path.name} ({exc}); "
                          f"writing fresh rows only", stacklevel=2)
            merged = fresh
    else:
        merged = fresh
    merged.to_csv(path, index=False)
    return path


def upsert_markdown_section(path: Path, key: str, body: str) -> Path:
    """Replace (or append) a delimited section of results/metrics.md.

    Sections are fenced by HTML comments so a re-run rewrites only its own
    section and leaves hand-written notes or other tools' sections intact.
    """
    begin, end = f"<!-- BEGIN evaluate.py:{key} -->", f"<!-- END evaluate.py:{key} -->"
    block = f"{begin}\n{body.rstrip()}\n{end}"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in text and end in text:
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{block}{tail}"
    else:
        text = (text.rstrip() + "\n\n" + block + "\n") if text.strip() else block + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def md_table(rows: Sequence[Dict], columns: Sequence[Tuple[str, str, str]]) -> str:
    """Render rows as a GitHub markdown table.

    `columns` is (key, header, format) -- e.g. ("coverage", "coverage", ".3f").
    Written by hand rather than via DataFrame.to_markdown so the module does not
    acquire a `tabulate` dependency for cosmetics.
    """
    head = "| " + " | ".join(h for _, h, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    out = [head, rule]
    for r in rows:
        cells = []
        for k, _, fmt in columns:
            v = r.get(k, "")
            if isinstance(v, float) and not np.isfinite(v):
                cells.append("—")
            elif fmt and isinstance(v, (int, float)) and not isinstance(v, bool):
                cells.append(format(v, fmt))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# =========================================================================== #
#  Part 7 — EVALUATION DRIVER                                                  #
# =========================================================================== #
@dataclass
class EvalSets:
    """The matched calibration split plus the conditions under test."""
    train_bundle: object
    cal_bundle: object
    conditions: Dict[str, object]
    theta: float
    w_max: float


def build_eval_sets(cal_seed: int = 99020,
                    scenarios: Sequence[Tuple[str, float, float, int]] = (
                        ("clean", 30.0, 55.0, 99001),
                        ("mild shift", 31.5, 50.0, 99002),
                        ("strong shift", 34.0, 44.0, 99003))) -> EvalSets:
    """Matched-generator calibration split + clean / shifted evaluation sets.

    Calibration comes from the SAME generator as the evaluation sets (see the
    module docstring) so that "clean" is exchangeable with calibration and any
    coverage miss is attributable to the conformal rule rather than to a
    forecaster-distribution mismatch. theta_clinical and w_max are locked here,
    on calibration, before a single test trace is scored.
    """
    import dataset as D
    import synthetic
    syn = synthetic.generate(synthetic.SyntheticConfig(seed=cal_seed))
    train_b, cal_b, _ = D.grouped_split(syn)
    conditions = {tag: C.make_shifted_bundle(tag, T_nominal=T, RH_nominal=RH, seed=s)
                  for tag, T, RH, s in scenarios}
    theta, w_max = C.lock_thresholds(cal_b.true_I_900, cal_b.concentration_level)
    return EvalSets(train_bundle=train_b, cal_bundle=cal_b, conditions=conditions,
                    theta=float(theta), w_max=float(w_max))


def fit_methods(predictor: Predictor, sets: EvalSets,
                delta: float = TARGET_DELTA) -> Dict[str, C.IntervalMethod]:
    """Fit every conformal variant for one model on the calibration split."""
    ctx = C.build_context(predictor.predict, sets.cal_bundle,
                          train_bundle=sets.train_bundle, delta=delta)
    fitted: Dict[str, C.IntervalMethod] = {}
    for name, method in C.build_methods(delta).items():
        try:
            fitted[name] = method.fit(ctx)
        except Exception as exc:                              # noqa: BLE001
            warnings.warn(f"{predictor.name}/{name}: fit failed ({exc}); skipped",
                          stacklevel=2)
    return fitted


def hook_panel_evaluation(reps_per_level: int = 10,
                          cal_max_IU: float = 2.5,
                          delta: float = TARGET_DELTA) -> Dict:
    """Group-conditional evaluation on the high-dose (hook) panel.

    Three things make this its own evaluation rather than a fourth condition:

    1. SEPARATE CALIBRATION. The panel is a different measurement scale from the
       main sets, so it is calibrated on its own reliable-range doses. Reusing the
       main q / theta / w_max would compare DN across two scales and mark every
       trace "too wide".
    2. CALIBRATION CANNOT CONTAIN HOOK TRACES. You do not know a sample is in
       antigen excess until something like hook_detector tells you, so the
       calibration set is restricted to the reliable range -- which is exactly why
       hook traces are NOT exchangeable with it and conformal theory says nothing
       about them.
    3. AN ORACLE FORECASTER. `pred` is the observed (noisy) endpoint and `true` is
       the noise-free one, so the forecaster's only error is reader noise and its
       intervals are as tight as calibration can legitimately make them. This is
       deliberate: it shows the hook failure is NOT a weak-model artifact. Even a
       perfect forecaster with valid coverage still calls a hook sample negative.

    The clinical label here is set by DOSE, not by intensity. In the reliable
    range the two agree; past the hook onset they diverge, and that divergence is
    the whole finding -- the interval covers the intensity it promised to cover
    while the diagnosis it implies is wrong.
    """
    import synthetic as S
    import hook_detector as HK

    panel = S.generate_hook_panel(hcfg=S.HookConfig(reps_per_level=reps_per_level))
    IU = C._asnp(panel["IU_per_mL"])
    is_hook = C._asnp(panel["is_hook"]).astype(bool)
    levels = C._asnp(panel["concentration_level"])
    pred = C._asnp(panel["I_test"])[:, -1]          # noisy observed endpoint
    true = C._asnp(panel["I_test_clean"])[:, -1]    # noise-free equilibrium

    # ---- conformal layer, locked on the reliable range ONLY ------------------ #
    cal_sel = ~is_hook & (IU < cal_max_IU)
    q = C.scp_quantile(C.nonconformity_scores(pred[cal_sel], true[cal_sel]), delta)
    theta, w_max = C.lock_thresholds(true[cal_sel], levels[cal_sel])
    lo, hi = C.scp_interval(pred, q)

    # ---- kinetic hook evidence (the third abstention reason) ---------------- #
    det = HK.detect_batch(C._asnp(panel["t"]), panel["I_test"], panel["I_ctrl"],
                          HK.HookDetectorConfig())
    reasons = C.abstention_reasons(lo, hi, theta, w_max, det["is_hook"])
    sens = HK.sens_spec(det["is_hook"], is_hook)

    # ---- clinical truth by DOSE, not by intensity --------------------------- #
    #  A 1000 IU/mL sample is massively positive however faint its test line is.
    dose_positive = levels > 1.0
    call_positive = pred > theta
    cerr = (call_positive != dose_positive).astype(np.float64)

    groups = concentration_regime(levels, hook_mask=is_hook)
    rows = group_coverage(true, lo, hi, groups, confidence=0.90)
    for r in rows:
        sel = np.ones(true.size, bool) if r["group"] == "MARGINAL" else (groups == r["group"])
        truly_pos = sel & dose_positive
        r["clinical_err"] = float(np.mean(cerr[sel]))
        r["false_neg"] = (float(np.mean(~call_positive[truly_pos]))
                          if truly_pos.any() else float("nan"))
        r["abstain_hook"] = float(np.mean(reasons[sel] == C.HOOK_REASON))
        r["width_over_wmax"] = float(np.mean((hi - lo)[sel] > w_max))

    # The hook stratum is NOT uniform, and averaging it hides the structure: near
    # the onset the strip is suppressed but still reads positive, while at frank
    # hook it reads negative every time. Splitting the stratum at the frank-hook
    # dose is what makes the failure legible instead of a mid-range average.
    frank_IU = float(S.HookConfig().frank_hook_IU_per_mL)
    frank = is_hook & (IU >= frank_IU)
    onset = is_hook & (IU < frank_IU)

    per_dose: List[Dict] = []
    for u in sorted(set(IU.tolist())):
        sel = IU == u
        n = int(sel.sum())
        k = int(((true >= lo) & (true <= hi))[sel].sum())
        cp_lo, cp_hi = clopper_pearson(k, n, 0.90)
        per_dose.append({
            "IU_per_mL": float(u), "n": n, "hook": bool(is_hook[sel][0]),
            "coverage": float(k / n), "cp_lo": cp_lo, "cp_hi": cp_hi,
            "width": float(np.mean((hi - lo)[sel])),
            "clinical_err": float(np.mean(cerr[sel])),
            "abstain_hook": float(np.mean(reasons[sel] == C.HOOK_REASON)),
        })

    return {"rows": rows, "per_dose": per_dose, "q": float(q), "theta": float(theta),
            "w_max": float(w_max), "n_cal": int(cal_sel.sum()), "n": int(true.size),
            "sens_spec": sens, "groups": groups, "is_hook": is_hook,
            "frank_IU": frank_IU,
            "frank_clinical_err": float(np.mean(cerr[frank])),
            "frank_coverage": float(np.mean(((true >= lo) & (true <= hi))[frank])),
            "frank_caught": float(np.mean(reasons[frank] == C.HOOK_REASON)),
            "onset_clinical_err": float(np.mean(cerr[onset])),
            "onset_caught": float(np.mean(reasons[onset] == C.HOOK_REASON)),
            "hook_caught": float(np.mean(reasons[is_hook] == C.HOOK_REASON)),
            "hook_caught_by_width": float(np.mean((hi - lo)[is_hook] > w_max)),
            "hook_caught_by_straddle": float(np.mean(
                (lo[is_hook] < theta) & (hi[is_hook] > theta))),
            "summary": worst_group_gap(rows)}


# =========================================================================== #
#  Self-test / full evaluation                                                #
# =========================================================================== #
if __name__ == "__main__":
    t_start = time.time()
    print("=" * 78)
    print("evaluate.py  —  selective prediction (risk-coverage) + Mondrian coverage")
    print("=" * 78)

    csv_rows: List[Dict] = []

    def emit(analysis: str, model: str, method: str, condition: str, group: str,
             score: str, n: int, **metrics: float) -> None:
        """Append tidy long-format rows for results/metrics.csv."""
        for metric, value in metrics.items():
            csv_rows.append({"analysis": analysis, "model": model, "method": method,
                             "condition": condition, "group": group, "score": score,
                             "n": n, "metric": metric, "value": value})

    # ---- (0) models ---------------------------------------------------------- #
    predictors, skipped = available_predictors()
    print(f"\n[0] MODELS  (model-agnostic registry: any predict(bundle) -> "
          f"(pred, true))")
    for p in predictors:
        print(f"    loaded  : {p.name:12s} — {p.note}")
    for name, reason in skipped:
        print(f"    SKIPPED : {name:12s} — {reason}")
    assert predictors, "no model checkpoints could be loaded; nothing to evaluate"

    # ---- (1) data + calibration-locked thresholds ---------------------------- #
    sets = build_eval_sets()
    conditions = list(sets.conditions)
    print(f"\n[1] SETS  (calibration from the MATCHED generator, so 'clean' is "
          f"exchangeable)")
    print(f"    cal   : n={len(sets.cal_bundle):3d}   train (CQR heads): "
          f"n={len(sets.train_bundle):3d}")
    for tag, b in sets.conditions.items():
        print(f"    {tag:13s}: n={len(b):3d}  T~{C._asnp(b.T_ambient).mean():4.1f}C  "
              f"RH~{C._asnp(b.RH).mean():4.1f}%")
    print(f"    LOCKED ON CALIBRATION: theta_clinical={sets.theta:.3f} DN   "
          f"w_max={sets.w_max:.3f} DN")

    # ---- (2) fit every conformal variant for every model --------------------- #
    fitted: Dict[str, Dict[str, C.IntervalMethod]] = {}
    for p in predictors:
        fitted[p.name] = fit_methods(p, sets)
    method_names = list(next(iter(fitted.values())).keys())
    print(f"\n[2] CONFORMAL VARIANTS FITTED (on calibration only): "
          f"{', '.join(method_names)}")

    # ---- (3) ANALYSIS 1 — risk-coverage -------------------------------------- #
    print("\n" + "-" * 78)
    print("[3] RISK-COVERAGE (selective prediction) — same conformal layer (SCP) "
          "on every model")
    print("-" * 78)
    print("    thresholds = quantiles of the CALIBRATION uncertainty distribution;")
    print("    'coverage' here = fraction RETAINED (not conformal coverage).")

    curves: Dict[Tuple[str, str, str], RiskCoverage] = {}
    degenerate_scores: Dict[str, set] = {}      # uncertainty score -> models it cannot rank
    PRIMARY = "SCP"
    for p in predictors:
        scp = fitted[p.name].get(PRIMARY)
        if scp is None:
            continue
        cal_res = scp.intervals(sets.cal_bundle)
        cal_unc = {
            "margin": uncertainty_margin(cal_res["lo"], cal_res["hi"], sets.theta),
            "width": uncertainty_width(cal_res["lo"], cal_res["hi"]),
        }
        for cond in conditions:
            b = sets.conditions[cond]
            res = scp.intervals(b)
            _, true = p.predict(b)
            test_unc = {
                "margin": uncertainty_margin(res["lo"], res["hi"], sets.theta),
                "width": uncertainty_width(res["lo"], res["hi"]),
            }
            errs = {"clinical": clinical_error(res["pred"], true, sets.theta),
                    "rmse": absolute_error(res["pred"], true)}
            for score in ("margin", "width"):
                for metric, err in errs.items():
                    rc = risk_coverage_curve(cal_unc[score], test_unc[score], err,
                                             rms=(metric == "rmse"))
                    assert_thresholds_locked(rc, cal_unc[score], test_unc[score],
                                             err, rms=(metric == "rmse"))
                    if score == "margin":
                        curves[(p.name, cond, metric)] = rc
                    if rc.degenerate:
                        degenerate_scores.setdefault(score, set()).add(p.name)
                    # The risk metric belongs in the metric NAME: a row keyed only
                    # by (model, condition, score) would collide between the
                    # clinical and RMSE sweeps and silently drop one of them.
                    emit("risk_coverage", p.name, PRIMARY, cond, "ALL", score, rc.n,
                         **{f"{metric}.aurc": rc.aurc,
                            f"{metric}.aurc_oracle": rc.aurc_oracle,
                            f"{metric}.e_aurc": rc.e_aurc,
                            f"{metric}.degenerate": float(rc.degenerate)},
                         **{f"{metric}.risk_at_{int(k * 100)}": v[1]
                            for k, v in rc.risk_at.items()},
                         **{f"{metric}.achieved_cov_at_{int(k * 100)}": v[0]
                            for k, v in rc.risk_at.items()})

    for metric in ("clinical", "rmse"):
        label = "clinical error" if metric == "clinical" else "RMSE (DN)"
        print(f"\n    --- selective {label}, ranked by DECISION MARGIN ---")
        print(f"      {'model':12s} {'condition':13s} {'AURC':>7s} {'E-AURC':>7s} "
              f"{'@100%':>8s} {'@80%':>8s} {'@50%':>8s}   (achieved cov at 80/50%)")
        for p in predictors:
            for cond in conditions:
                rc = curves.get((p.name, cond, metric))
                if rc is None:
                    continue
                r100 = rc.risk_at[1.0][1]
                c80, r80 = rc.risk_at[0.8]
                c50, r50 = rc.risk_at[0.5]
                print(f"      {p.name:12s} {cond:13s} {rc.aurc:7.3f} {rc.e_aurc:7.3f} "
                      f"{r100:8.3f} {r80:8.3f} {r50:8.3f}   ({c80:.2f} / {c50:.2f})")

    # The width score under a fixed-width method is a genuine negative result.
    width_degen = degenerate_scores.get("width", set())
    if width_degen:
        print(f"\n    NOTE — the WIDTH score is DEGENERATE under {PRIMARY} for "
              f"{len(width_degen)} model(s) ({', '.join(sorted(width_degen))}):")
        print(f"      plain split conformal emits pred +/- q for a SINGLE q, so every")
        print(f"      interval has identical width and the 'too wide' rule cannot rank")
        print(f"      traces at all. Selective prediction therefore needs either an")
        print(f"      adaptive-width method (CQR) or the decision-margin score used above.")

    # ---- (4) ANALYSIS 2 — Mondrian / group-conditional coverage -------------- #
    print("\n" + "-" * 78)
    print("[4] MONDRIAN / GROUP-CONDITIONAL COVERAGE — per concentration regime "
          "x condition")
    print("-" * 78)
    print(f"    conformal guarantees are MARGINAL; these are the CONDITIONAL numbers "
          f"they average over.")

    # One pass: every (model, method, condition) cell computed once and kept, so
    # the console tables, the markdown and the figure all read the same numbers.
    group_rows: Dict[Tuple[str, str, str], List[Dict]] = {}
    gap_summaries: List[Dict] = []
    for p in predictors:
        for mname, method in fitted[p.name].items():
            for cond in conditions:
                b = sets.conditions[cond]
                res = method.intervals(b)
                _, true = p.predict(b)
                rows = group_coverage(true, res["lo"], res["hi"],
                                      concentration_regime(b.concentration_level),
                                      pred=res["pred"], theta_clinical=sets.theta)
                group_rows[(p.name, mname, cond)] = rows
                gap = worst_group_gap(rows)
                gap.update({"model": p.name, "method": mname, "condition": cond})
                gap_summaries.append(gap)
                for r in rows:
                    emit("mondrian", p.name, mname, cond, r["group"], "-", r["n"],
                         coverage=r["coverage"], cp_lo=r["cp_lo"], cp_hi=r["cp_hi"],
                         width=r["width"], inf_frac=r["inf_frac"],
                         clinical_err=r["clinical_err"])

    for p in predictors:
        print(f"\n    ===== {p.name} + {PRIMARY} =====")
        print(f"      {'condition':13s} {'group':9s} {'n':>4s} {'coverage':>9s} "
              f"{'CP 90% CI':>16s} {'width DN':>9s} {'clin.err':>9s}")
        for cond in conditions:
            for r in group_rows.get((p.name, PRIMARY, cond), []):
                flag = "  <-- below target" if r["cp_hi"] < TARGET_COVERAGE else ""
                ci = f"[{r['cp_lo']:.2f}, {r['cp_hi']:.2f}]"
                print(f"      {cond:13s} {r['group']:9s} {r['n']:4d} "
                      f"{r['coverage']:9.3f} {ci:>16s} {r['width']:9.2f} "
                      f"{r['clinical_err']:9.3f}{flag}")

    # The figure shows one model+method cell; the tables carry all of them.
    main_group_rows: List[Dict] = [
        dict(r, model=predictors[0].name, method=PRIMARY, condition=cond)
        for cond in conditions
        for r in group_rows.get((predictors[0].name, PRIMARY, cond), [])
    ]

    hidden = [g for g in gap_summaries if g["hidden_miss"]]
    print(f"\n    MARGINAL-HIDES-A-GROUP CHECK: {len(hidden)} of {len(gap_summaries)} "
          f"(model, method, condition) cells post a marginal coverage at or above")
    print(f"    {TARGET_COVERAGE:.0%} while at least one stratum is significantly below it.")
    if hidden:
        for g in hidden[:6]:
            print(f"      {g['model']:12s} {g['method']:11s} {g['condition']:13s} "
                  f"marginal={g['marginal']:.3f}  worst({g['worst_group']})="
                  f"{g['worst_coverage']:.3f}  gap={g['gap']:+.3f}")

    # ---- (5) the hook stratum ------------------------------------------------ #
    print("\n" + "-" * 78)
    print("[5] HOOK STRATUM — its own conformal layer, its own DN scale, an ORACLE "
          "forecaster")
    print("-" * 78)
    hook = hook_panel_evaluation()
    print(f"    panel n={hook['n']}   calibrated on the reliable range only "
          f"(n={hook['n_cal']}, doses < 2.5 IU/mL)")
    print(f"    q={hook['q']:.2f} DN   theta={hook['theta']:.1f} DN   "
          f"w_max={hook['w_max']:.2f} DN")
    print(f"    hook detector: sensitivity {hook['sens_spec']['sensitivity']:.3f}   "
          f"specificity {hook['sens_spec']['specificity']:.3f}")
    print(f"\n      {'group':9s} {'n':>4s} {'coverage':>9s} {'CP 90% CI':>16s} "
          f"{'width DN':>9s} {'clin.err':>9s} {'hook-flag':>10s}")
    for r in hook["rows"]:
        ci = f"[{r['cp_lo']:.2f}, {r['cp_hi']:.2f}]"
        print(f"      {r['group']:9s} {r['n']:4d} {r['coverage']:9.3f} {ci:>16s} "
              f"{r['width']:9.2f} {r['clinical_err']:9.3f} {r['abstain_hook']:10.3f}")
        emit("mondrian_hook", "oracle", "SCP", "hook panel", r["group"], "-", r["n"],
             coverage=r["coverage"], cp_lo=r["cp_lo"], cp_hi=r["cp_hi"],
             width=r["width"], clinical_err=r["clinical_err"],
             abstain_hook=r["abstain_hook"])
    for d in hook["per_dose"]:
        emit("mondrian_hook_dose", "oracle", "SCP", "hook panel",
             f"{d['IU_per_mL']:g} IU/mL", "-", d["n"], coverage=d["coverage"],
             width=d["width"], clinical_err=d["clinical_err"],
             abstain_hook=d["abstain_hook"], is_hook=float(d["hook"]))

    hook_row = next(r for r in hook["rows"] if r["group"] == REGIME_HOOK)
    print(f"\n    THE FINDING — interval coverage does not see the failure at all:")
    print(f"      hook stratum interval coverage : {hook_row['coverage']:.3f}  "
          f"(target {TARGET_COVERAGE:.0%} — it PASSES)")
    print(f"      hook stratum clinical error    : {hook_row['clinical_err']:.3f}")
    print(f"    That average is itself hiding structure, so split the stratum at the "
          f"frank-hook")
    print(f"    dose ({hook['frank_IU']:.0f} IU/mL):")
    print(f"      near onset (<{hook['frank_IU']:.0f} IU/mL) clinical error : "
          f"{hook['onset_clinical_err']:.3f}   (suppressed, still reads positive)")
    print(f"      frank hook (>={hook['frank_IU']:.0f} IU/mL) clinical error: "
          f"{hook['frank_clinical_err']:.3f}   (reads NEGATIVE every time)")
    print(f"      frank hook interval coverage      : {hook['frank_coverage']:.3f}   "
          f"(still covers I(900 s))")
    print(f"    The interval covers the intensity it promised to cover; the DIAGNOSIS "
          f"it implies")
    print(f"    is wrong. Past the onset the forecast TARGET stops tracking the "
          f"diagnosis, so no")
    print(f"    amount of conformal validity on I(900 s) can rescue the clinical call.")
    print(f"\n    Which rule catches a frank-hook trace:")
    print(f"      kinetic hook reason : {hook['frank_caught']:.3f}")
    print(f"      interval-width rule : {hook['hook_caught_by_width']:.3f}")
    print(f"      straddle rule       : {hook['hook_caught_by_straddle']:.3f}")
    print(f"    The hook reason also fires on {hook['onset_caught']:.0%} of near-onset "
          f"doses — it warns")
    print(f"    BEFORE the strip starts producing false negatives, which is the useful "
          f"direction.")

    # ---- (6) artifacts ------------------------------------------------------- #
    fig1 = plot_risk_coverage(curves, conditions, [p.name for p in predictors],
                              FIG_DIR / "risk_coverage.png")
    fig2 = plot_per_group_coverage(main_group_rows, hook,
                                   FIG_DIR / "per_group_coverage.png",
                                   model_label=predictors[0].name, method_label=PRIMARY)
    csv_path = extend_metrics_csv(csv_rows, RESULTS_DIR / "metrics.csv")

    # ---- (7) markdown report ------------------------------------------------- #
    stamp = time.strftime("%Y-%m-%d %H:%M")
    md: List[str] = [
        "# KinetiFlow-CP v2 — selective prediction & group-conditional coverage",
        "",
        f"_Generated by `src/evaluate.py` on {stamp}. All data SYNTHETIC._",
        "",
        "## How to read this",
        "",
        "* **Two senses of \"coverage\".** *Selective* coverage is the fraction of "
        "traces **retained** after abstention (the x-axis of the risk-coverage "
        "curves). *Conformal* coverage is the fraction of traces whose true value "
        "falls **inside** the interval (the Mondrian tables). They share a word and "
        "nothing else.",
        "* **Thresholds are locked on calibration.** The abstention sweep uses "
        "quantiles of the *calibration* uncertainty distribution; the achieved test "
        "retention is reported separately and is not forced to match.",
        f"* **Calibration is generator-matched** (n={len(sets.cal_bundle)}), so "
        "\"clean\" is exchangeable with calibration. Calibrating on `traces.pt` "
        "instead would fold a generator mismatch into every coverage number.",
        "* **Width is comparable only within a tier.** `SCP`/`WR-CP` wrap the raw "
        "forecast; `SCP(recal)`/`CV+`/`jackknife+`/`CQR` wrap a ridge recalibration "
        "that is simply a more accurate base predictor. See `conformal.py`.",
        "* **WR-CP peeks slightly.** Its weight clip is tuned by the Wasserstein "
        "distance between calibration and *test* score distributions, so its widths "
        "carry a mild test-label dependence. It is flagged exploratory upstream; do "
        "not read it as a clean held-out number.",
        f"* Model caveats — " + "; ".join(f"**{p.name}**: {p.note}" for p in predictors)
        + ".",
        "",
        f"Target coverage {TARGET_COVERAGE:.0%} (delta = {TARGET_DELTA}). "
        f"theta_clinical = {sets.theta:.3f} DN, w_max = {sets.w_max:.3f} DN, "
        f"both locked on calibration.",
        "",
        "## 1. Risk-coverage (selective prediction)",
        "",
        "Error on retained predictions as the abstention threshold sweeps, ranked by "
        "**decision margin** (how far the interval sits from the clinical threshold "
        "— the continuous form of the `straddle` abstention rule). `AURC` is the "
        "coverage-normalised area under the curve (lower is better); `E-AURC` is the "
        "excess over an oracle that ranks by the true error, so it isolates how much "
        "of the achievable signal the confidence score actually captured.",
        "",
        f"![risk-coverage](../figures/{fig1.name})",
        "",
    ]

    rc_rows: List[Dict] = []
    for metric in ("clinical", "rmse"):
        for p in predictors:
            for cond in conditions:
                rc = curves.get((p.name, cond, metric))
                if rc is None:
                    continue
                rc_rows.append({
                    "metric": "clinical error" if metric == "clinical" else "RMSE (DN)",
                    "model": p.name, "condition": cond, "aurc": rc.aurc,
                    "e_aurc": rc.e_aurc, "r100": rc.risk_at[1.0][1],
                    "r80": rc.risk_at[0.8][1], "c80": rc.risk_at[0.8][0],
                    "r50": rc.risk_at[0.5][1], "c50": rc.risk_at[0.5][0]})
    md += [md_table(rc_rows, [
        ("metric", "risk metric", ""), ("model", "model", ""),
        ("condition", "condition", ""), ("aurc", "AURC", ".4f"),
        ("e_aurc", "E-AURC", ".4f"), ("r100", "risk @100%", ".4f"),
        ("r80", "risk @80%", ".4f"), ("c80", "achieved cov", ".3f"),
        ("r50", "risk @50%", ".4f"), ("c50", "achieved cov", ".3f")]), ""]

    md += [
        "**Negative result worth keeping.** Ranking by interval *width* is degenerate "
        "under split conformal: SCP emits `pred ± q` for a single `q`, so every "
        "interval is the same width and the `too wide` rule cannot order traces at "
        "all. Selective prediction over a fixed-width conformal layer needs either an "
        "adaptive-width method (CQR) or the decision-margin score used here. Both are "
        "recorded in `metrics.csv` under `score`.",
        "",
        "**Abstention lowers clinical risk but *raises* selective RMSE, and that is "
        "correct.** The decision-margin score retains the traces whose interval sits "
        "furthest from the clinical cutoff — which are the high-concentration traces, "
        "where the signal and therefore the absolute DN error are largest. So the "
        "clinical curve falls to zero while the RMSE curve climbs. The lesson is that "
        "selective risk has to be defined to match the decision the system actually "
        "makes: an abstention rule tuned for the clinical call should not be graded on "
        "regression error, and the large E-AURC in the RMSE rows is that mismatch being "
        "measured, not a failure of the rule.",
        "",
        "## 2. Mondrian / group-conditional coverage",
        "",
        "Strata are defined relative to the clinical cutoff that `lock_thresholds` "
        "turns into `theta_clinical`: **low** below it, **med** at it (the ambiguous "
        "band, structurally the hardest), **high** above it, **hook** in antigen "
        "excess. Intervals are exact Clopper-Pearson at 90% — per-group *n* is small "
        "and a point estimate alone would overstate what these numbers pin down.",
        "",
        f"![per-group coverage](../figures/{fig2.name})",
        "",
    ]
    for p in predictors:
        md += [f"### {p.name} + {PRIMARY}", ""]
        rows_md: List[Dict] = [
            dict(r, condition=cond, ci=f"[{r['cp_lo']:.2f}, {r['cp_hi']:.2f}]",
                 flag="below target" if r["cp_hi"] < TARGET_COVERAGE else "")
            for cond in conditions
            for r in group_rows.get((p.name, PRIMARY, cond), [])
        ]
        md += [md_table(rows_md, [
            ("condition", "condition", ""), ("group", "regime", ""),
            ("n", "n", "d"), ("coverage", "coverage", ".3f"),
            ("ci", "CP 90% CI", ""), ("width", "mean width (DN)", ".2f"),
            ("clinical_err", "clinical err", ".3f"), ("flag", "note", "")]), ""]

    md += [
        f"Across all {len(gap_summaries)} (model, method, condition) cells, "
        f"**{len(hidden)}** post a marginal coverage at or above {TARGET_COVERAGE:.0%} "
        f"while at least one stratum sits significantly below it — the failure mode a "
        f"marginal-only report cannot show.",
        "",
        "**Coverage and clinical validity come apart in opposite directions, and "
        "neither stratum is visible marginally.** In the `high` stratum coverage is "
        "the thing that fails (down to 0.50 under strong shift) while the clinical "
        "call stays perfect — those traces sit far above the cutoff, so a badly "
        "mis-centred interval still implies the right diagnosis. In the `med` "
        "stratum the reverse holds: coverage is 1.000 and the clinical error rate is "
        "0.6–1.0, because that band sits *on* `theta_clinical`, where an interval can "
        "be perfectly valid and still not decide anything. The hook stratum below is "
        "the extreme form of the second failure. A single marginal coverage number "
        "reports none of this.",
        "",
        "### The hook stratum",
        "",
        "Evaluated separately, and that separation is not a convenience: the panel is "
        "a different measurement scale (its own conformal calibration), a calibration "
        "set **cannot** contain hook traces (you do not know a sample is in antigen "
        "excess until a detector says so), and the forecaster here is an **oracle** — "
        "handed the observed equilibrium, so its only error is reader noise. That last "
        "choice is deliberate: it proves the failure below is a property of the strip, "
        "not of a weak model.",
        "",
        md_table(hook["rows"], [
            ("group", "regime", ""), ("n", "n", "d"),
            ("coverage", "coverage", ".3f"), ("width", "mean width (DN)", ".2f"),
            ("clinical_err", "clinical err", ".3f"),
            ("abstain_hook", "hook reason fired", ".3f")]),
        "",
        f"**The finding.** Interval coverage in the hook stratum is "
        f"{hook_row['coverage']:.3f} — it *meets* the {TARGET_COVERAGE:.0%} target — "
        f"while the clinical error rate there is {hook_row['clinical_err']:.3f}. "
        f"Conformal coverage is blind to this failure, because the interval covers "
        f"the intensity it promised to cover; it is the *diagnosis* implied by that "
        f"intensity that is wrong.",
        "",
        f"That stratum average hides structure of its own, so split it at the "
        f"frank-hook dose ({hook['frank_IU']:.0f} IU/mL). Near the onset "
        f"(<{hook['frank_IU']:.0f} IU/mL) the strip is suppressed but still reads "
        f"positive: clinical error {hook['onset_clinical_err']:.3f}. At frank hook "
        f"(≥{hook['frank_IU']:.0f} IU/mL) it reads negative *every time* — clinical "
        f"error {hook['frank_clinical_err']:.3f} — while interval coverage there is "
        f"still {hook['frank_coverage']:.3f}. Past the onset the forecast target stops "
        f"tracking the diagnosis, so no amount of conformal validity on I(900 s) can "
        f"rescue the call.",
        "",
        f"Of frank-hook traces, {hook['frank_caught']:.0%} are caught by the kinetic "
        f"hook reason, versus {hook['hook_caught_by_width']:.0%} by the width rule and "
        f"{hook['hook_caught_by_straddle']:.0%} by the straddle rule. The hook reason "
        f"also fires on {hook['onset_caught']:.0%} of near-onset doses — warning "
        f"*before* the strip starts producing false negatives. That asymmetry is the "
        f"quantitative case for the hook being its own abstention reason rather than "
        f"more interval width.",
        "",
        "Per-dose detail:",
        "",
        md_table(hook["per_dose"], [
            ("IU_per_mL", "dose (IU/mL)", "g"), ("n", "n", "d"),
            ("hook", "hook?", ""), ("coverage", "coverage", ".3f"),
            ("width", "width (DN)", ".2f"), ("clinical_err", "clinical err", ".3f"),
            ("abstain_hook", "hook reason fired", ".3f")]),
        "",
        "## Limitations",
        "",
        "* All data is synthetic; the mismatch the gray-box learns is one we planted.",
        "* Conformal guarantees remain marginal. Reporting group-conditional numbers "
        "*diagnoses* the gap; it does not close it. Making them hold by construction "
        "needs Mondrian conformal prediction (a separate quantile per stratum), which "
        "at these per-group n would produce very wide intervals.",
        "* The hook onset is strip-specific (bracket 40–1000 IU/mL); sensitivity and "
        "specificity here measure agreement with a *modelled* onset.",
        "* Per-group n is 10–25. Read the Clopper-Pearson intervals, not the point "
        "estimates.",
    ]
    md_path = upsert_markdown_section(RESULTS_DIR / "metrics.md", "phase2",
                                      "\n".join(md))

    print("\n" + "=" * 78)
    print("ARTIFACTS")
    print("=" * 78)
    for pth in (csv_path, md_path, fig1, fig2):
        print(f"    {pth.relative_to(ROOT)}  ({pth.stat().st_size:,} B)")

    # ---- (8) acceptance ------------------------------------------------------ #
    print("\n" + "=" * 78)
    print("ACCEPTANCE")
    print("=" * 78)
    clean_rc = [curves[(p.name, "clean", "clinical")] for p in predictors
                if (p.name, "clean", "clinical") in curves]
    assert clean_rc, "no risk-coverage curves were produced"
    assert all(rc.e_aurc >= -1e-9 for rc in clean_rc), \
        "E-AURC is negative: a curve beat the oracle, which is impossible"
    assert all(np.isfinite(rc.risk_at[1.0][1]) for rc in clean_rc), \
        "risk at 100% retention must be finite"
    assert all(abs(rc.risk_at[1.0][0] - 1.0) < 1e-9 for rc in clean_rc), \
        "the 100% retention row must actually retain every trace"
    improves = sum(rc.risk_at[0.5][1] <= rc.risk_at[1.0][1] + 1e-12 for rc in clean_rc)
    print(f"    risk-coverage curves produced        : "
          f"{len(curves)} (model x condition x metric)")
    print(f"    E-AURC >= 0 (never beats the oracle) : PASS")
    print(f"    100% retention row retains all traces: PASS")
    print(f"    abstention lowers clean clinical risk: {improves}/{len(clean_rc)} models")
    assert all(0.0 <= r["coverage"] <= 1.0 for r in main_group_rows), \
        "a group coverage fell outside [0, 1]"
    assert any(r["group"] == REGIME_HOOK for r in hook["rows"]), \
        "the hook stratum is missing from the hook-panel table"
    # The load-bearing claim of section [5]: at frank hook the clinical call fails
    # while the interval keeps covering, and only the kinetic reason catches it.
    assert hook["frank_clinical_err"] >= 0.9, \
        (f"frank hook ({hook['frank_IU']:.0f}+ IU/mL) clinical error is "
         f"{hook['frank_clinical_err']:.3f}; expected near-total false negatives")
    assert hook["frank_coverage"] >= TARGET_COVERAGE - 0.15, \
        ("frank-hook interval coverage collapsed; the finding is that coverage "
         "SURVIVES while the diagnosis fails, so check the oracle forecaster")
    assert hook["frank_caught"] >= 0.95, \
        "the kinetic hook reason must fire on frank-hook traces"
    assert hook["hook_caught_by_width"] <= 0.05, \
        ("the width rule is supposed to be blind to the hook; if it now catches "
         "them, the separate hook reason needs re-justifying")
    print(f"    every group coverage within [0, 1]   : PASS")
    print(f"    frank hook: call fails, coverage holds: PASS "
          f"(clinical error {hook['frank_clinical_err']:.3f} at coverage "
          f"{hook['frank_coverage']:.3f})")
    print(f"    only the kinetic reason catches it   : PASS "
          f"(hook {hook['frank_caught']:.2f} vs width "
          f"{hook['hook_caught_by_width']:.2f})")
    print(f"    thresholds re-derived from cal alone : PASS "
          f"(assert_thresholds_locked on every sweep)")
    print(f"\n    total wall time: {time.time() - t_start:.1f}s")
