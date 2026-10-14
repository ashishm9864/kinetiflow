"""Causal derived input channels shared by both families.

Every channel value at sample j depends only on samples 0..j of the observed
prefix, so features are invariant to anything after j (and a fortiori after
the prefix).  Noise scales used for onset detection are fitted on training
data only and passed in by the model.

* ``causal_sg_derivative``: Savitzky-Golay derivative evaluated at the newest
  sample of a trailing window (degree 2, up to 5 samples; shorter windows at
  the start; 0 at the first sample).  Units DN/s.
* ``arrival_channel``: time since the detected front/signal arrival, where
  arrival is the first sample whose causal 3-point mean exceeds the first
  observation by ``3 * noise``; 0 before detection.  Units s.
"""
from __future__ import annotations

import torch
from torch import Tensor

SG_WINDOW = 5
SG_ORDER = 2
ARRIVAL_TIME_SCALE_S = 60.0
ARRIVAL_SIGMAS = 3.0
ARRIVAL_SMOOTH = 3


def causal_sg_weights(t: Tensor, window: int = SG_WINDOW, order: int = SG_ORDER) -> Tensor:
    """Lower-triangular [W, W] matrix M with derivative[:, j] = I @ M[:, j]."""
    t = t.double()
    n_samples = t.numel()
    weights = torch.zeros(n_samples, n_samples, dtype=torch.float64)
    for j in range(1, n_samples):
        start = max(0, j - window + 1)
        offsets = t[start:j + 1] - t[j]
        degree = min(order, offsets.numel() - 1)
        vander = torch.stack([offsets ** p for p in range(degree + 1)], dim=1)
        # Least-squares polynomial; the derivative at offset 0 is coefficient 1.
        pseudo = torch.linalg.pinv(vander)
        weights[start:j + 1, j] = pseudo[1]
    return weights


def causal_sg_derivative(t: Tensor, intensity: Tensor) -> Tensor:
    """[B, W] causal SG derivative of each trace (DN/s)."""
    return (intensity.double() @ causal_sg_weights(t)).to(intensity.dtype)


def arrival_channel(t: Tensor, intensity: Tensor, noise_dn: Tensor) -> Tensor:
    """[B, W] seconds since detected arrival (0 until detection), causal."""
    baseline = intensity[:, :1]
    kernel = torch.ones(1, 1, ARRIVAL_SMOOTH, dtype=intensity.dtype) / ARRIVAL_SMOOTH
    padded = torch.nn.functional.pad(intensity[:, None, :], (ARRIVAL_SMOOTH - 1, 0), mode="replicate")
    smooth = torch.nn.functional.conv1d(padded, kernel)[:, 0, :]          # trailing mean
    crossed = (smooth - baseline) > ARRIVAL_SIGMAS * noise_dn
    detected = torch.cummax(crossed.to(torch.int64), dim=1).values.bool()
    first = torch.where(detected.any(dim=1), detected.to(torch.int64).argmax(dim=1),
                        torch.full((intensity.shape[0],), t.numel(), dtype=torch.int64))
    t_cross = torch.where(first < t.numel(), t[first.clamp_max(t.numel() - 1)],
                          torch.full_like(first, float("inf"), dtype=t.dtype))
    since = t.view(1, -1) - t_cross.view(-1, 1)
    return torch.where(detected, since, torch.zeros_like(since))


def robust_noise(intensity: Tensor) -> Tensor:
    """MAD-based noise SD from first differences (training data only)."""
    difference = intensity[:, 1:] - intensity[:, :-1]
    centered = difference - difference.median()
    return (centered.abs().median() / 0.9538725524).clamp_min(0.1)
