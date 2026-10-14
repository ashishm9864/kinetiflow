"""Test-time refinement of the hybrid's initial free concentration C_f(0): all
trained weights stay frozen; per trace, u = log C_f(0) minimises the
noise-scaled prefix misfit used in training,

    m(u) = mean_j ((I_hat_j(u) - I_obs_j) / I_noise)^2,   t_j <= tau,

over u in [ln 1e-3, ln 30] (ng/mL): a 25-point log grid, then bounded L-BFGS-B
from the best grid point and from the encoder's estimate; the lower-misfit
solution is kept.  Only :class:`ForecastInputs` (prefix t <= tau, T, RH) is
ever read.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
from torch import Tensor
from torchdiffeq import odeint

from interfaces import ForecastInputs
import priors as P

CF0_RANGE_NG_ML: Tuple[float, float] = (1e-3, 30.0)
N_GRID = 25
LBFGS_OPTIONS = {"maxiter": 200, "gtol": 1e-7, "ftol": 10 * np.finfo(float).eps}


def _check_model(model) -> None:
    cfg = model.cfg
    if cfg.per_trace_params or cfg.method == "rk4_fixed":
        raise ValueError("E1 refinement is defined for the dopri5 hybrid without per-trace parameters")


def _solve(model, inputs: ForecastInputs, log_cf0: Tensor, t_eval: Tensor) -> Tensor:
    """Optical intensity [len(t_eval), B] with C_f(0) = exp(log_cf0)."""
    cf0 = torch.exp(log_cf0)
    z0 = torch.stack([torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)], dim=-1)
    model.core.set_covariate_tensors(inputs.T_ambient, inputs.RH)
    z = odeint(model.core, z0, t_eval, method=model.cfg.method, rtol=model.cfg.rtol, atol=model.cfg.atol)
    return model.optics(inputs, z[..., 2])


def prefix_misfit(model, inputs: ForecastInputs, log_cf0: Tensor) -> Tensor:
    """Per-trace training reconstruction term m(u) [B] (differentiable in ``log_cf0``)."""
    pred = _solve(model, inputs, log_cf0, inputs.t)
    residual = (pred.transpose(0, 1) - inputs.I_early) / model.encoder.I_noise
    return torch.mean(residual ** 2, dim=1)


def _repeat(inputs: ForecastInputs, k: int) -> ForecastInputs:
    """Each trace repeated k times (trace-major), for batched grid evaluation."""
    return ForecastInputs(t=inputs.t, I_early=inputs.I_early.repeat_interleave(k, 0),
                          T_ambient=inputs.T_ambient.repeat_interleave(k), RH=inputs.RH.repeat_interleave(k))


def _lbfgsb(model, inputs: ForecastInputs, start: np.ndarray, lo: float, hi: float) -> np.ndarray:
    def objective(u: np.ndarray):
        x = torch.tensor(u, dtype=inputs.I_early.dtype, requires_grad=True)
        m = prefix_misfit(model, inputs, x)
        total = m.sum()
        (grad,) = torch.autograd.grad(total, x)
        return float(total.detach()), grad.detach().numpy().astype(np.float64)

    result = minimize(objective, np.clip(start, lo, hi), jac=True, method="L-BFGS-B",
                      bounds=[(lo, hi)] * len(start), options=LBFGS_OPTIONS)
    return np.clip(result.x, lo, hi)


def refine_cf0(model, inputs: ForecastInputs, t_end: float = 900.0) -> Dict[str, np.ndarray]:
    """E1 refinement for one batch of prefixes; returns per-trace arrays.

    Keys: ``log_cf0`` (refined), ``misfit`` (at the refined value), ``pred``
    (900 s forecast with the refined C_f(0)), ``log_cf0_encoder``,
    ``misfit_encoder``, ``pred_encoder`` (the unrefined model), ``misfit_grid``
    (best grid value), ``chosen_start`` (0 = grid start, 1 = encoder start).
    """
    if not isinstance(inputs, ForecastInputs):
        raise TypeError("refine_cf0 accepts ForecastInputs only")
    _check_model(model)
    model.eval()
    lo, hi = (math.log(v) for v in CF0_RANGE_NG_ML)
    n = len(inputs)
    dtype = inputs.I_early.dtype
    endpoint_t = torch.tensor([0.0, float(t_end)], dtype=dtype)
    with torch.no_grad():
        enc = torch.log(model.encoder(inputs).clamp_min(1e-30))
        grid = torch.linspace(lo, hi, N_GRID, dtype=dtype)
        grid_misfit = prefix_misfit(model, _repeat(inputs, N_GRID), grid.repeat(n)).view(n, N_GRID)
        best = grid[grid_misfit.argmin(dim=1)]
    u_grid = _lbfgsb(model, inputs, best.numpy().astype(np.float64), lo, hi)
    u_enc = _lbfgsb(model, inputs, enc.numpy().astype(np.float64), lo, hi)
    with torch.no_grad():
        m_grid = prefix_misfit(model, inputs, torch.tensor(u_grid, dtype=dtype))
        m_enc = prefix_misfit(model, inputs, torch.tensor(u_enc, dtype=dtype))
        take_enc = m_enc < m_grid
        u = torch.where(take_enc, torch.tensor(u_enc, dtype=dtype), torch.tensor(u_grid, dtype=dtype))
        misfit = torch.where(take_enc, m_enc, m_grid)
        pred = _solve(model, inputs, u, endpoint_t)[-1]
        pred_enc = _solve(model, inputs, enc, endpoint_t)[-1]
        misfit_enc = prefix_misfit(model, inputs, enc)
    as_np = lambda x: x.detach().numpy().astype(np.float64)  # noqa: E731
    return {"log_cf0": as_np(u), "misfit": as_np(misfit), "pred": as_np(pred),
            "log_cf0_encoder": as_np(enc), "misfit_encoder": as_np(misfit_enc), "pred_encoder": as_np(pred_enc),
            "misfit_grid": as_np(grid_misfit.min(dim=1).values), "chosen_start": as_np(take_enc.to(dtype))}


def refine_bundle(model, bundle, window_s: float) -> Dict[str, np.ndarray]:
    """E1 on a TraceBundle-like object: only t, I_obs (t <= window_s), T and RH are read."""
    from interfaces import inputs_from_bundle

    return refine_cf0(model, inputs_from_bundle(bundle, window_s))
