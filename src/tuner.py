"""Shared random-search tuner used identically by every model family.

Budget symmetry is structural: for a given outer fold both families receive
the same number of trials, the same unit-hypercube draws (mapped into each
family's own space), the same inner folds, the same seed, the same epoch-
budget rule and the same wall-clock caps.  Trial 0 is always the repository's
published default for that family so tuning can never be worse in inner CV
than the default.  Nothing here accepts test indices: the caller passes only
the outer-training bundle, and every inner fold must lie inside it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import dataset as D


N_TRIALS = 30
MAX_DIMS = 8
# Same cap for every family (the per-fit cap lives in ``families``).  It is a
# safety limit; runs report whether it ever bound.  Units: summed fit seconds.
TUNING_TIME_CAP_S = 4.0 * 3600.0


@dataclass(frozen=True)
class Dim:
    name: str
    low: float
    high: float
    log: bool = True

    def map(self, u: float) -> float:
        if self.log:
            return float(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        return float(self.low + u * (self.high - self.low))


BASE_SPACES: Dict[str, Tuple[Dim, ...]] = {
    "hybrid": (
        Dim("lr", 3e-4, 1e-2),
        Dim("weight_decay", 1e-7, 1e-3),
        Dim("grad_clip", 0.3, 3.0),
        Dim("reconstruction_weight", 1e-3, 1.0),
    ),
    "tcn": (
        Dim("lr", 3e-4, 1e-2),
        Dim("weight_decay", 1e-7, 1e-3),
        Dim("grad_clip", 0.3, 3.0),
        Dim("dropout", 0.0, 0.3, log=False),
    ),
}
DEFAULTS: Dict[str, Dict[str, float]] = {
    "hybrid": {"lr": 3e-3, "weight_decay": 1e-5, "grad_clip": 1.0, "reconstruction_weight": 0.05},
    "tcn": {"lr": 5e-3, "weight_decay": 1e-5, "grad_clip": 1.0, "dropout": 0.10},
}


def search_space(family: str, spec: Mapping[str, Any]) -> Tuple[Dim, ...]:
    """Family base space plus change-specific dimensions declared by ``spec``."""
    extra = tuple(Dim(**d) if isinstance(d, Mapping) else d for d in spec.get("extra_dims", ()))
    space = BASE_SPACES[family] + extra
    if len(space) > MAX_DIMS:
        raise ValueError("search space exceeds MAX_DIMS")
    return space


def default_point(family: str, spec: Mapping[str, Any]) -> Dict[str, float]:
    point = dict(DEFAULTS[family])
    point.update(spec.get("extra_defaults", {}))
    return point


def tuning_seed(repeat: int, fold: int) -> int:
    """Family-independent seed: both models see identical unit draws."""
    return 10_000 + 100 * int(repeat) + int(fold)


def trials(family: str, spec: Mapping[str, Any], seed: int, n_trials: int = N_TRIALS) -> List[Dict[str, float]]:
    space = search_space(family, spec)
    unit = np.random.default_rng(seed).random((n_trials, MAX_DIMS))
    points = [default_point(family, spec)]
    for row in unit[1:]:
        points.append({dim.name: dim.map(float(u)) for dim, u in zip(space, row)})
    return points[:n_trials]


def choose(scores: Mapping[int, Sequence[float]]) -> int:
    """Lowest mean inner-CV RMSE; ties resolve to the lowest trial index."""
    complete = {t: float(np.mean(v)) for t, v in scores.items() if len(v) and np.all(np.isfinite(v))}
    if not complete:
        raise RuntimeError("no tuning trial completed")
    return min(complete, key=lambda t: (complete[t], t))


def final_epochs(best_epochs: Sequence[int]) -> int:
    """Fixed epoch count for the no-validation final fit (median inner best + 1)."""
    return int(np.median(np.asarray(best_epochs, dtype=float))) + 1


def check_inner_folds(train_bundle: D.TraceBundle, inner_folds: Sequence[Tuple[Sequence[int], Sequence[int]]]) -> None:
    """Fail closed unless every inner fold lies inside the outer-training groups."""
    allowed = train_bundle.groups()
    for inner_train, inner_val in inner_folds:
        if set(inner_train) & set(inner_val):
            raise AssertionError("inner train/validation groups overlap")
        if not set(inner_train) | set(inner_val) <= allowed:
            raise AssertionError("inner fold references groups outside the outer-training set")


def subset(bundle: D.TraceBundle, groups: Sequence[int], name: str) -> D.TraceBundle:
    """Restrict a bundle to whole groups (never splits a group)."""
    import torch

    mask = torch.zeros(len(bundle), dtype=torch.bool)
    for group in groups:
        mask |= bundle.group_id == int(group)
    return D.TraceBundle(
        name=name, idx=bundle.idx[mask], t=bundle.t, I_obs=bundle.I_obs[mask],
        C_f0=bundle.C_f0[mask], T_ambient=bundle.T_ambient[mask], RH=bundle.RH[mask],
        day=bundle.day[mask], lot=bundle.lot[mask], group_id=bundle.group_id[mask],
        concentration_level=bundle.concentration_level[mask], true_I_900=bundle.true_I_900[mask],
    )


def subset_levels(bundle: D.TraceBundle, max_level: float, name: str) -> D.TraceBundle:
    """Keep traces at or below a concentration level (training-design filter only)."""
    mask = bundle.concentration_level <= float(max_level) + 1e-9
    return D.TraceBundle(
        name=name, idx=bundle.idx[mask], t=bundle.t, I_obs=bundle.I_obs[mask],
        C_f0=bundle.C_f0[mask], T_ambient=bundle.T_ambient[mask], RH=bundle.RH[mask],
        day=bundle.day[mask], lot=bundle.lot[mask], group_id=bundle.group_id[mask],
        concentration_level=bundle.concentration_level[mask], true_I_900=bundle.true_I_900[mask],
    )


def tune(
    fit_fn: Callable[..., Any],
    family: str,
    spec: Mapping[str, Any],
    train_bundle: D.TraceBundle,
    inner_folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    seed: int,
    n_trials: int = N_TRIALS,
    time_cap_s: float = TUNING_TIME_CAP_S,
) -> Dict[str, Any]:
    """Sequential reference implementation (the parallel runner mirrors it).

    ``fit_fn(family, spec, train, validation, hp, seed)`` must return an object
    with ``best_val_rmse``, ``best_epoch`` and ``train_seconds``.
    """
    check_inner_folds(train_bundle, inner_folds)
    points = trials(family, spec, seed, n_trials)
    scores: Dict[int, List[float]] = {}
    epochs: Dict[int, List[int]] = {}
    spent, capped = 0.0, False
    for index, hp in enumerate(points):
        if spent >= time_cap_s:
            capped = True
            break
        scores[index], epochs[index] = [], []
        for inner_train, inner_val in inner_folds:
            result = fit_fn(family, spec, subset(train_bundle, inner_train, "inner_train"),
                            subset(train_bundle, inner_val, "inner_val"), hp, 0)
            scores[index].append(float(result.best_val_rmse))
            epochs[index].append(int(result.best_epoch))
            spent += float(result.train_seconds)
    best = choose(scores)
    return {
        "best_trial": best,
        "best_hp": points[best],
        "best_score": float(np.mean(scores[best])),
        "final_epochs": final_epochs(epochs[best]),
        "scores": scores,
        "best_epochs": epochs,
        "n_trials_run": len(scores),
        "time_capped": capped,
        "seconds": spent,
    }
