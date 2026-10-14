"""Uniform fit/predict adapters for the nested evaluation harness.

Both model families expose the same entry points so the shared tuner treats
them symmetrically.  Every adapter reuses the repository's own model classes
and loss functions; only loop control is harness-specific:

* the prefix curriculum covers the sequential decision schedule;
* both families early-stop on the same criterion (validation endpoint RMSE at
  the primary 60 s prefix) when a validation bundle is supplied;
* a final fit without validation runs a fixed epoch count chosen in inner CV;
* standardisation statistics are fitted from the training bundle only.

``legacy=True`` reproduces ``train.train`` / ``tcn_baseline.train_tcn``
exactly; the tests use it to show the harness changes loop control only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

import dataset as D
from interfaces import ForecastInputs, as_numpy, inputs_from_bundle
import tcn_baseline as TCN
import train as GB


PRIMARY_PREFIX = 60.0
DECISION_TIMES: Tuple[float, ...] = (60.0, 90.0, 120.0, 180.0, 300.0)
PREFIX_SCHEDULE: Tuple[float, ...] = (20.0, 30.0, 40.0, 50.0, 60.0, 90.0, 120.0, 180.0, 300.0)
LEGACY_PREFIXES: Tuple[float, ...] = (20.0, 30.0, 40.0, 50.0, 60.0)
# Identical epoch budget for both families.  The shorter 120/25 budget was
# binding for the hybrid in 8/8 checked splits.
EPOCH_BUDGET = {"hybrid": (600, 100), "tcn": (600, 100)}


FIT_TIME_CAP_S = 900.0   # identical for every family


@dataclass
class FitResult:
    model: nn.Module
    best_epoch: int
    epochs_run: int
    best_val_rmse: float
    train_seconds: float
    history: Dict[str, list] = field(default_factory=dict)
    capped: bool = False


def _rmse(prediction: np.ndarray, target) -> float:
    return float(np.sqrt(np.mean((np.asarray(prediction) - as_numpy(target)) ** 2)))


def predict(model: nn.Module, inputs: ForecastInputs) -> np.ndarray:
    """Endpoint forecast [B] from deployable inputs only."""
    return model.predict(inputs)


def predict_scale(model: nn.Module, inputs: ForecastInputs) -> Optional[np.ndarray]:
    """Predictive SD [B] when the model has a variance head, else ``None``."""
    method = getattr(model, "predict_sd", None)
    return None if method is None else method(inputs)


# --------------------------------------------------------------------------- #
#  Hybrid latent ODE                                                           #
# --------------------------------------------------------------------------- #
def hybrid_train_config(spec: Mapping[str, Any], hp: Mapping[str, float], seed: int,
                        epochs: int, patience: int) -> GB.TrainConfig:
    reserved = {"epochs", "patience", "seed", "tag"}
    options = {k: v for k, v in spec.items() if k in GB.TrainConfig.__dataclass_fields__ and k not in reserved}
    options.update({k: v for k, v in hp.items() if k in GB.TrainConfig.__dataclass_fields__ and k not in reserved})
    return GB.TrainConfig(epochs=epochs, patience=patience, seed=seed,
                          tag=str(spec.get("tag", "harness")), **options)


def build_hybrid(spec: Mapping[str, Any], hp: Optional[Mapping[str, float]] = None, seed: int = 0) -> GB.LatentODEForecaster:
    hp = hp or {}
    return GB.LatentODEForecaster(hybrid_train_config(spec, hp, seed, 1, 1))


def fit_hybrid(
    spec: Mapping[str, Any],
    train: D.TraceBundle,
    validation: Optional[D.TraceBundle],
    hp: Mapping[str, float],
    seed: int,
    *,
    epochs: int,
    patience: int,
    prefixes: Sequence[float] = PREFIX_SCHEDULE,
    legacy: bool = False,
) -> FitResult:
    """Train the latent-ODE forecaster with the repository loss/optimiser."""
    started = time.time()
    torch.manual_seed(seed)
    cfg = hybrid_train_config(spec, hp, seed, epochs, patience)
    model = GB.LatentODEForecaster(cfg)
    GB.fit_normalization(model, train, cfg)
    model.validate_science()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10, min_lr=1e-5)
    validation_inputs = inputs_from_bundle(validation, PRIMARY_PREFIX) if validation is not None else None
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    history: Dict[str, list] = {"train": [], "validation": []}
    previous_horizon = GB.curriculum_horizon(cfg, 0)
    for epoch in range(epochs):
        model.train()
        inputs = inputs_from_bundle(train, prefixes[epoch % len(prefixes)])
        horizon = GB.curriculum_horizon(cfg, epoch)        # horizon-curriculum warm-up
        if horizon != previous_horizon:                      # loss scale changes: fresh scheduler
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10, min_lr=1e-5)
            previous_horizon = horizon
        optimizer.zero_grad()
        if horizon is None:
            loss = GB.training_loss(model, train, inputs)
        else:
            loss = GB.trajectory_loss(model, train, inputs, horizon)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
        optimizer.step()
        model.validate_science()
        history["train"].append(float(loss.detach()))
        capped = time.time() - started > FIT_TIME_CAP_S
        if validation is None or horizon is not None:
            scheduler.step(float(loss.detach()))
            if capped:
                break
            continue
        if legacy:
            value = GB.evaluate_loss(model, validation, cfg.window_s)
            scheduler.step(value)
        else:
            value = _rmse(model.predict(validation_inputs), validation.true_I_900)
            scheduler.step(float(loss.detach()))
        history["validation"].append(value)
        if value < best - 1e-8:
            best, best_epoch, stale = value, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
        if capped:
            break
    if validation is not None:
        if best_state is None:
            raise RuntimeError("training did not produce a checkpoint")
        model.load_state_dict(best_state, strict=True)
        best_rmse = best if not legacy else _rmse(model.predict(validation_inputs), validation.true_I_900)
    else:
        best_epoch, best_rmse = epochs - 1, float("nan")
    model.validate_science()
    model.eval()
    return FitResult(model, best_epoch, len(history["train"]), best_rmse, time.time() - started, history,
                     capped=time.time() - started > FIT_TIME_CAP_S)


# --------------------------------------------------------------------------- #
#  Matched causal TCN                                                          #
# --------------------------------------------------------------------------- #
def tcn_config(spec: Mapping[str, Any], hp: Mapping[str, float], seed: int,
               epochs: int, patience: int) -> TCN.TCNConfig:
    reserved = {"epochs", "patience", "seed"}
    options = {k: v for k, v in spec.items() if k in TCN.TCNConfig.__dataclass_fields__ and k not in reserved}
    options.update({k: v for k, v in hp.items() if k in TCN.TCNConfig.__dataclass_fields__ and k not in reserved})
    return TCN.TCNConfig(epochs=epochs, patience=patience, seed=seed, **options)


def build_tcn(spec: Mapping[str, Any], hp: Optional[Mapping[str, float]] = None, seed: int = 0) -> TCN.TCNForecaster:
    return TCN.TCNForecaster(tcn_config(spec, hp or {}, seed, 1, 1))


def fit_tcn(
    spec: Mapping[str, Any],
    train: D.TraceBundle,
    validation: Optional[D.TraceBundle],
    hp: Mapping[str, float],
    seed: int,
    *,
    epochs: int,
    patience: int,
    prefixes: Sequence[float] = PREFIX_SCHEDULE,
    legacy: bool = False,
) -> FitResult:
    """Train the TCN with the repository loss/optimiser (``legacy`` is exact)."""
    del legacy  # the TCN already early-stops on validation endpoint RMSE
    started = time.time()
    torch.manual_seed(seed)
    cfg = tcn_config(spec, hp, seed, epochs, patience)
    model = TCN.TCNForecaster(cfg)
    TCN.fit_normalization(model, train)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    validation_inputs = inputs_from_bundle(validation, PRIMARY_PREFIX) if validation is not None else None
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    history: Dict[str, list] = {"train": [], "validation": []}
    for epoch in range(epochs):
        model.train()
        inputs = inputs_from_bundle(train, prefixes[epoch % len(prefixes)])
        optimizer.zero_grad()
        loss = TCN.training_loss(model, train, inputs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        history["train"].append(float(loss.detach()))
        capped = time.time() - started > FIT_TIME_CAP_S
        if validation is None:
            if capped:
                break
            continue
        value = _rmse(model.predict(validation_inputs), validation.true_I_900)
        history["validation"].append(value)
        if value < best - 1e-8:
            best, best_epoch, stale = value, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
        if capped:
            break
    if validation is not None:
        if best_state is None:
            raise RuntimeError("TCN training did not produce a checkpoint")
        model.load_state_dict(best_state, strict=True)
    else:
        best_epoch, best = epochs - 1, float("nan")
    model.eval()
    return FitResult(model, best_epoch, len(history["train"]), best, time.time() - started, history,
                     capped=time.time() - started > FIT_TIME_CAP_S)


FITTERS = {"hybrid": fit_hybrid, "tcn": fit_tcn}
BUILDERS = {"hybrid": build_hybrid, "tcn": build_tcn}


def fit(family: str, spec: Mapping[str, Any], train: D.TraceBundle, validation: Optional[D.TraceBundle],
        hp: Mapping[str, float], seed: int, *, epochs: Optional[int] = None,
        patience: Optional[int] = None, prefixes: Sequence[float] = PREFIX_SCHEDULE) -> FitResult:
    """Fit one model; ``spec['restarts']>1`` keeps the best restart by the
    validation RMSE (or final training loss when no validation is given)."""
    default_epochs, default_patience = EPOCH_BUDGET[family]
    # ``max_epochs``/``patience`` spec keys exist only for fast tests.
    default_epochs = int(spec.get("max_epochs", default_epochs))
    epochs = default_epochs if epochs is None else int(epochs)
    patience = int(spec.get("patience", default_patience)) if patience is None else int(patience)
    restarts = int(spec.get("restarts", 1))
    best: Optional[FitResult] = None
    total = 0.0
    for restart in range(restarts):
        result = FITTERS[family](spec, train, validation, hp, seed + 1000 * restart,
                                 epochs=epochs, patience=patience, prefixes=prefixes)
        total += result.train_seconds
        score = result.best_val_rmse if validation is not None else result.history["train"][-1]
        if best is None or score < (best.best_val_rmse if validation is not None else best.history["train"][-1]):
            best = result
    assert best is not None
    best.train_seconds = total
    return best


def count_parameters(family: str, spec: Mapping[str, Any]) -> int:
    model = BUILDERS[family](spec)
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
