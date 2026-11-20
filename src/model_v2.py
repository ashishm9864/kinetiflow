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

Starting value and plausible range of k (NS1, 38 kDa from the antigen certificate). Generic
antibody-protein on-rates of 1e5-1e6 1/(M s) and an off-rate near 1e-4 1/s give k from about 1e-4
1/s (low ng/mL) to above 1e-2 1/s (high ng/mL); capture on a strip is also limited by transport.
K_START = 2e-3 1/s (time constant about 8 min) and bounds 5e-5 to 5e-2 1/s. These are placeholders
until the team pastes the Lebani et al. 2017 SPR values (inventory, docs/HCG_INVENTORY_2026-11-21.md);
the prior actually used for a forecast is learned from the training videos only.

Not a diagnostic. Not used by any pilot analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares

MW_NS1_G_PER_MOL = 38_000.0       # antigen certificate (monomer or oligomer still to confirm)
K_START = 2e-3                     # 1/s
K_BOUNDS = (5e-5, 5e-2)            # 1/s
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


def fit(t: np.ndarray, y: np.ndarray, prior: tuple[float, float] | None = None, k0: float = K_START) -> Fit:
    """Fit y = c - A exp(-k t). prior = (mean, sd) of log k, or None (bounds only)."""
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
