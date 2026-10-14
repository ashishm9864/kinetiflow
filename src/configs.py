"""Registered model configurations.

A configuration is ``(family, spec)``.  ``spec`` keys that match
``train.TrainConfig`` / ``tcn_baseline.TCNConfig`` fields are passed to the
model; harness keys are ``restarts``, ``extra_dims``/``extra_defaults`` (appended
tuner dimensions) and ``reuse_tuning`` (copy another config's per-fold
selection instead of tuning).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

CONFIGS: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "tcn_base": ("tcn", {}),
    "hybrid_base": ("hybrid", {"dynamics": "graybox"}),
    # Sensitivity check: the hybrid under the shorter 120/25 epoch budget.
    "hybrid_base_budget120": ("hybrid", {"dynamics": "graybox", "max_epochs": 120, "patience": 25}),
    # Per-trace amortized parameters; MLP width 64 -> 63 keeps ~5,750 params.
    "hybrid_c1": ("hybrid", {
        "dynamics": "graybox", "per_trace_params": True, "residual_hidden": 63,
        "extra_dims": [{"name": "prior_penalty", "low": 1e-4, "high": 1.0}],
        "extra_defaults": {"prior_penalty": 1e-2},
    }),
    # APHYNITY minimal-norm residual (output residual off).
    "hybrid_c2": ("hybrid", {
        "dynamics": "graybox",
        "extra_dims": [{"name": "aphynity_weight", "low": 1e-4, "high": 1.0}],
        "extra_defaults": {"aphynity_weight": 1e-2},
    }),
    # Heteroscedastic Gaussian NLL head; the TCN gets the same head.
    "hybrid_c3": ("hybrid", {"dynamics": "graybox", "nll_head": True}),
    "tcn_c3": ("tcn", {"nll_head": True}),
    # Arrhenius k_on/k_off(T) with one bounded learnable Ea; viscosity-scaled
    # Washburn k_w; RH evaporation off.  +1 parameter (Ea).
    "hybrid_c4": ("hybrid", {"dynamics": "graybox", "arrhenius": True, "viscosity_wash": True}),
    # Causal SG dI/dt + front-arrival channels for both families.
    "hybrid_c5": ("hybrid", {"dynamics": "graybox", "extra_features": True}),
    "tcn_c5": ("tcn", {"extra_features": True}),
    # Fixed-step RK4 (1 s, direct backprop), 3 restarts, 300->600->900 s
    # horizon curriculum.  Not re-tuned: reuses hybrid_base's per-fold selection.
    "hybrid_c6": ("hybrid", {
        "dynamics": "graybox", "method": "rk4_fixed", "step_size": 1.0, "restarts": 3,
        "horizon_curriculum": True, "reuse_tuning": "hybrid_base",
    }),
}


# Matched comparator for the +-2 % parameter rule: a change given to both
# families is matched pairwise; hybrid-only changes against the TCN baseline.
COMPARATOR: Dict[str, str] = {
    "hybrid_c3": "tcn_c3", "tcn_c3": "hybrid_c3",
    "hybrid_c5": "tcn_c5", "tcn_c5": "hybrid_c5",
}


def comparator(name: str) -> str:
    if name in COMPARATOR:
        return COMPARATOR[name]
    return "tcn_base" if CONFIGS[name][0] == "hybrid" else "hybrid_base"


def get(name: str) -> Tuple[str, Dict[str, Any]]:
    family, spec = CONFIGS[name]
    return family, dict(spec)
