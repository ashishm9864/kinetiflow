"""KinetiFlow model v2: a reduced physics model fitted to real phone traces (exploratory).

After the background clears, the test-line signal follows the binding equation of the v1 model,

    dC_b/dt = k_on * C_f * (B_max - C_b) - k_off * C_b,

with the analyte supply C_f held constant (the flow keeps replacing what is captured; depletion
and the Washburn front are over by then and cannot be identified from a few minutes of trace).
Its solution, seen through a linear optical gain, is

    y(t) = c - A * exp(-k * t),      k = k_on * C_f + k_off      (t in s after the start)

c is the plateau (DN), A the amplitude (it absorbs the arrival time at the test line), and k the
observed binding rate. The 15-min forecast is y(900 s). The three parameters are fitted by
penalised least squares: the data after clearing up to the cut-off, plus a prior on log k.

Starting value and plausible range of k (NS1 only; nothing from the hCG model or src/priors.py).
k = k_on * C_f + k_off, with the Lebani et al. 2017 SPR ranges for 8 anti-NS1 antibody-serotype
pairs (k_on 7.5e3 to 1.1e5 1/(M s), k_off 6.2e-5 to 2.1e-3 1/s) and C_f from the pilot's nominal
levels, 1 to 1,000,000 ng/mL, at 38 kDa (the monomer mass on the antigen certificate; oligomer state
unknown). Bounds: slowest pair at 1 ng/mL to fastest pair at 1,000,000 ng/mL, about 6.2e-5 to 2.9
1/s. Start: geometric-mean k_on and k_off at the geometric middle level (1,000 ng/mL), about
1.1e-3 1/s. These replaced placeholders set on 21 Nov (start 2e-3, bounds 5e-5 to 5e-2 1/s), whose
"generic" on- and off-rates (1e5-1e6 1/(M s), 1e-4 1/s) were the hCG values of src/priors.py; both
sets are kept so the cross-validation can be shown side by side (use_constants()). Capture on a
strip is also limited by transport, so the observed k can be slower than k_on * C_f + k_off; the
prior actually used for a forecast is learned from the training videos only.

Not a diagnostic. Not used by any pilot analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares

MW_NS1_G_PER_MOL = 38_000.0       # monomer mass on the antigen certificate (oligomer state unknown)
LEBANI_K_ON = (7.5e3, 1.1e5)       # 1/(M s), SPR, 8 anti-NS1 antibody-serotype pairs (Lebani et al. 2017)
LEBANI_K_OFF = (6.2e-5, 2.1e-3)    # 1/s, same pairs
PILOT_NG_PER_ML = (1.0, 1e6)       # lowest and highest nominal NS1 level in the pilot


def molar(ng_per_ml: float) -> float:
    """ng/mL of NS1 monomer to mol/L (1 ng/mL = 1e-6 g/L)."""
    return ng_per_ml * 1e-6 / MW_NS1_G_PER_MOL


def _gmean(a: float, b: float) -> float:
    return math.sqrt(a * b)


CONSTANTS = {
    # NS1 values (team, 21 Nov 2026): used from now on
    "ns1_lebani": {
        "k_start": _gmean(*LEBANI_K_ON) * molar(_gmean(*PILOT_NG_PER_ML)) + _gmean(*LEBANI_K_OFF),
        "k_bounds": (LEBANI_K_OFF[0] + LEBANI_K_ON[0] * molar(PILOT_NG_PER_ML[0]),
                     LEBANI_K_OFF[1] + LEBANI_K_ON[1] * molar(PILOT_NG_PER_ML[1]))},
    # placeholders of the first cross-validation (21 Nov); their on/off rates were priors.py's hCG values
    "placeholder_hcg_rates": {"k_start": 2e-3, "k_bounds": (5e-5, 5e-2)},
}
ACTIVE_CONSTANTS = "ns1_lebani"
K_START = CONSTANTS[ACTIVE_CONSTANTS]["k_start"]       # 1/s, about 1.1e-3
K_BOUNDS = CONSTANTS[ACTIVE_CONSTANTS]["k_bounds"]     # 1/s, about 6.2e-5 to 2.9


def use_constants(name: str) -> None:
    """Switch the starting value and bounds of k (for side-by-side cross-validation only)."""
    global ACTIVE_CONSTANTS, K_START, K_BOUNDS
    ACTIVE_CONSTANTS = name
    K_START = CONSTANTS[name]["k_start"]
    K_BOUNDS = CONSTANTS[name]["k_bounds"]


HORIZON_S = 900.0                  # 15 min after the start
MIN_FIT_FRAMES = 15
MIN_AMPLITUDE_FOR_PRIOR_DN = 3.0   # flat traces (blanks) say nothing about k
TAU_FLOOR = 0.3                    # minimum prior SD of log k
SD_FLOOR_DN = 2.0                  # model-error floor in the forecast SD (about the blank spread);
                                   # fixed before the first cross-validation run


@dataclass
class Fit:
    c: float
    A: float
    k: float
    cov: np.ndarray
    sigma: float
    n: int
    ok: bool
    message: str = ""

    def predict(self, t: float = HORIZON_S) -> float:
        return float(self.c - self.A * math.exp(-self.k * t))

    def predict_sd(self, t: float = HORIZON_S) -> float:
        e = math.exp(-self.k * t)
        g = np.array([1.0, -e, self.A * t * self.k * e])     # d/d(c, A, log k)
        v = float(g @ self.cov @ g)
        return math.sqrt(max(v, 0.0) + (self.sigma ** 2) / 10.0 + SD_FLOOR_DN ** 2)   # + 10-s mean noise + floor


def noise_sd(y: np.ndarray) -> float:
    """Frame-to-frame noise (robust SD of first differences / sqrt 2), at least 0.3 DN."""
    if y.size < 4:
        return 1.0
    d = np.diff(y)
    return max(1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2.0), 0.3)


def fit(t: np.ndarray, y: np.ndarray, prior: tuple[float, float] | None = None, k0: float | None = None) -> Fit:
    """Fit y = c - A exp(-k t). prior = (mean, sd) of log k, or None (bounds only)."""
    k0 = K_START if k0 is None else k0
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if t.size < MIN_FIT_FRAMES:
        return Fit(math.nan, math.nan, math.nan, np.full((3, 3), math.nan), math.nan, int(t.size), False,
                   "too few frames after clearing")
    sigma = noise_sd(y)
    lk0 = math.log(math.exp(prior[0]) if prior else k0)
    lk0 = min(max(lk0, math.log(K_BOUNDS[0]) + 1e-6), math.log(K_BOUNDS[1]) - 1e-6)
    tail = y[-min(10, y.size):].mean()
    c0 = float(tail + 5.0)
    A0 = float((c0 - y[:min(10, y.size)].mean()) * math.exp(math.exp(lk0) * t[:min(10, t.size)].mean()))

    def resid(p):
        c, A, lk = p
        r = (y - (c - A * np.exp(-np.exp(lk) * t))) / sigma
        if prior is not None:
            r = np.append(r, (lk - prior[0]) / prior[1])
        return r

    lo = [-np.inf, -np.inf, math.log(K_BOUNDS[0])]
    hi = [np.inf, np.inf, math.log(K_BOUNDS[1])]
    try:
        res = least_squares(resid, x0=[c0, A0, lk0], bounds=(lo, hi), x_scale="jac", max_nfev=4000)
    except (ValueError, FloatingPointError) as exc:
        return Fit(math.nan, math.nan, math.nan, np.full((3, 3), math.nan), sigma, int(t.size), False, str(exc))
    J = res.jac
    cov = np.linalg.pinv(J.T @ J)
    c, A, lk = res.x
    return Fit(float(c), float(A), float(math.exp(lk)), cov, sigma, int(t.size), bool(res.success), res.message)


def population_prior(log_ks: list[float]) -> tuple[float, float]:
    """Robust mean and SD of log k from training fits; falls back to the starting value."""
    v = np.asarray([x for x in log_ks if np.isfinite(x)], float)
    if v.size < 3:
        return math.log(K_START), 1.5
    med = float(np.median(v))
    tau = max(1.4826 * float(np.median(np.abs(v - med))), TAU_FLOOR)
    return med, tau


def conformal_quantile(scores: list[float], level: float = 0.9) -> float:
    """Split-conformal quantile: the ceil((n + 1) * level)-th smallest score (inf if n is too small)."""
    s = np.sort(np.asarray([x for x in scores if np.isfinite(x)], float))
    n = s.size
    r = math.ceil((n + 1) * level)
    return float(s[r - 1]) if 1 <= r <= n else math.inf
