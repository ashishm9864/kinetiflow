"""
loss_functions.py
=================
Loss terms for KinetiFlow-CP v2 (latent-state gray-box UDE for LFA kinetics).

    L_total = L_obs + lambda * L_physics

    L_obs     = mean_t [ (I_pred - I_obs) / I_ref ]^2                     (fit)
    L_physics = mean_t [ relu(-C_f)/C_ref
                       + relu(-C_b)/B_max + relu(C_b-B_max)/B_max ]       (bounds)

Design intent
-------------
Both terms are dimensionless: optical residuals are scaled by ``I_ref [DN]``
and latent hinge violations by their matching state scales.  The physics
penalty acts on the *latent* trajectory z = [L, C_f, C_b], NOT on
the optical signal. It enforces three hard physical facts:
    * free analyte concentration C_f >= 0
    * bound complex surface density C_b >= 0
    * bound complex never exceeds available capture sites: C_b <= B_max
This is a dimensionless *soft diagnostic*, not a hard constraint.  Production
dynamics enforce inward boundary fluxes and mass balance structurally; a small
penalty alone must never be cited as proof of admissibility.

All functions are pure and differentiable so they compose with the adjoint
solver in mechanistic_ode.py.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor


def observation_loss(
    I_pred: Tensor,
    I_obs: Tensor,
    I_scale: "Tensor | float" = 1.0,
) -> Tensor:
    """Dimensionless scaled MSE between predicted and observed intensity.

    Shapes are broadcast; typically both are [T] (single strip) or [T, B]
    (batched strips), T = number of observed frames.
    """
    if not torch.is_tensor(I_scale):
        I_scale = torch.as_tensor(I_scale, dtype=I_pred.dtype, device=I_pred.device)
    if bool(torch.any(I_scale <= 0)):
        raise ValueError("I_scale must be positive")
    return torch.mean(((I_pred - I_obs) / I_scale) ** 2)


def physics_bounds_loss(
    z_traj: Tensor,
    B_max: "Tensor | float",
    C_f_scale: "Tensor | float" = 1.0,
) -> Tensor:
    """Soft-constraint penalty on the latent trajectory.

    Parameters
    ----------
    z_traj : Tensor, shape [T, ..., 3]
        Solver output. Channel order is fixed: [..., 0]=L, [..., 1]=C_f,
        [..., 2]=C_b.
    B_max : Tensor or float
        Total occupied-site amount density [nmol/m^2].
    C_f_scale : Tensor or float
        Positive free-concentration reference [ng/mL] used to make the hinge
        penalty dimensionless.

    Returns
    -------
    Tensor (scalar) : mean over all timepoints/batch of the summed hinge
    penalties. Exactly 0.0 when the trajectory is everywhere admissible.
    """
    C_f = z_traj[..., 1]
    C_b = z_traj[..., 2]
    if not torch.is_tensor(B_max):
        B_max = torch.as_tensor(B_max, dtype=z_traj.dtype, device=z_traj.device)
    if not torch.is_tensor(C_f_scale):
        C_f_scale = torch.as_tensor(C_f_scale, dtype=z_traj.dtype, device=z_traj.device)
    if bool(torch.any(B_max <= 0)) or bool(torch.any(C_f_scale <= 0)):
        raise ValueError("B_max and C_f_scale must be positive")

    neg_C_f = torch.relu(-C_f) / C_f_scale
    neg_C_b = torch.relu(-C_b) / B_max
    over_C_b = torch.relu(C_b - B_max) / B_max
    return torch.mean(neg_C_f + neg_C_b + over_C_b)


def kinetiflow_loss(
    I_pred: Tensor,
    I_obs: Tensor,
    z_traj: Tensor,
    B_max: "Tensor | float",
    lam: float = 1.0,
    *,
    I_scale: "Tensor | float" = 1.0,
    C_f_scale: "Tensor | float" = 1.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Total training loss = observation fit + lambda * physics bounds.

    Returns the differentiable scalar loss and a detached dict of components
    for logging.
    """
    L_obs = observation_loss(I_pred, I_obs, I_scale)
    L_phys = physics_bounds_loss(z_traj, B_max, C_f_scale)
    total = L_obs + lam * L_phys
    parts = {
        "obs": float(L_obs.detach()),
        "physics": float(L_phys.detach()),
        "total": float(total.detach()),
    }
    return total, parts


class KinetiFlowLoss(torch.nn.Module):
    """nn.Module wrapper (convenient when you want the loss in a training loop
    alongside an optimizer / lr scheduler)."""

    def __init__(
        self,
        lam: float = 1.0,
        *,
        I_scale: float = 1.0,
        C_f_scale: float = 1.0,
    ):
        super().__init__()
        self.lam = lam
        self.I_scale = I_scale
        self.C_f_scale = C_f_scale

    def forward(
        self,
        I_pred: Tensor,
        I_obs: Tensor,
        z_traj: Tensor,
        B_max: "Tensor | float",
    ) -> Tuple[Tensor, Dict[str, float]]:
        return kinetiflow_loss(
            I_pred,
            I_obs,
            z_traj,
            B_max,
            self.lam,
            I_scale=self.I_scale,
            C_f_scale=self.C_f_scale,
        )


# --------------------------------------------------------------------------- #
#  Self-test: computes losses, checks differentiability, and confirms the      #
#  physics penalty actually fires on an inadmissible state.                    #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    T = 50

    # Dummy differentiable trajectory and prediction.
    z = torch.randn(T, 3, requires_grad=True)
    I_pred = torch.randn(T, requires_grad=True)
    I_obs = torch.randn(T)
    B_max = torch.tensor(1.0)

    total, parts = kinetiflow_loss(I_pred, I_obs, z, B_max, lam=1.0)
    total.backward()

    print("components :", parts)
    print("physics >= 0 :", parts["physics"] >= 0.0)
    print("grad on z    :", z.grad is not None and bool(torch.isfinite(z.grad).all()))
    print("grad on I_pred:", I_pred.grad is not None and bool(torch.isfinite(I_pred.grad).all()))

    # A deliberately illegal state: negative C_f and C_b > B_max -> penalty > 0.
    z_bad = torch.zeros(1, 3)
    z_bad[0, 1] = -5.0   # C_f < 0
    z_bad[0, 2] = 3.0    # C_b > B_max (=1.0)
    penalty = physics_bounds_loss(z_bad, B_max)
    print("penalty on violating state (expect 5+2=7):", float(penalty))

    assert parts["physics"] >= 0.0
    assert abs(float(penalty) - 7.0) < 1e-6
    print("\nloss_functions.py self-test: PASS")
