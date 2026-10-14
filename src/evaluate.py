"""Model-agnostic end-to-end evaluation for KinetiFlow-CP.

This module trains the physics-only, residual-only, gray-box, and capacity-
matched TCN forecasters on identical grouped roles; calibrates every interval on
the untouched conformal-calibration role; and writes machine-readable and
human-readable results.

The primary comparison is ``graybox + SCP`` versus ``TCN + SCP``.  ``WR-CP``
rows combine the Xu-style multi-source Wasserstein training objective implemented
in the trainers with its importance-weighted prediction phase.  A separate
``IW-CP`` row on the unregularized model makes the contribution of training-time
Wasserstein regularization visible.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta as beta_distribution

import conformal as C
import dataset as D
from interfaces import PointForecaster, as_numpy, inputs_from_bundle
import synthetic
import tcn_baseline as TCN
import train as GB


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CHECKPOINT_DIR = ROOT / "checkpoints"
PREFIXES = (20.0, 30.0, 40.0, 50.0, 60.0)
TARGET_COVERAGE = 0.90
LOW_ESS_FRACTION = 0.50
SPLIT_ARTIFACT_SCHEMA_VERSION = 1
EXTERNAL_SET_SPECS = {
    "clean_reference": {
        "n_groups": 6, "group_id_offset": 1_000, "seed": 91_001,
    },
    "ood_reference": {
        "n_groups": 6, "group_id_offset": 2_000, "T_nominal": 38.0,
        "RH_nominal": 75.0, "seed": 91_002,
    },
    "ood_test": {
        "n_groups": 6, "group_id_offset": 3_000, "T_nominal": 38.0,
        "RH_nominal": 75.0, "seed": 91_003,
    },
}
FINGERPRINT_SOURCES = (
    "evaluate.py", "conformal.py", "dataset.py", "interfaces.py",
    "mechanistic_ode.py", "priors.py", "synthetic.py", "train.py",
    "tcn_baseline.py",
)


def _metric_vectors(prediction, target) -> Tuple[np.ndarray, np.ndarray]:
    p, y = as_numpy(prediction), as_numpy(target)
    if p.shape != y.shape:
        raise ValueError(f"metric shape mismatch: prediction={p.shape}, target={y.shape}")
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"metric vectors must be nonempty and one-dimensional: {p.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("metric vectors contain non-finite values")
    return p, y


def _exception_text(exc: Exception) -> str:
    return str(exc).strip() or f"{type(exc).__name__} raised without a message"


def rmse(prediction, target) -> float:
    """Root-mean-square endpoint error in DN, failing closed on invalid arrays."""
    p, y = _metric_vectors(prediction, target)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(prediction, target) -> float:
    """Mean absolute endpoint error in DN, failing closed on invalid arrays."""
    p, y = _metric_vectors(prediction, target)
    return float(np.mean(np.abs(p - y)))


def exact_coverage_interval(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Two-sided Clopper-Pearson interval for an observed coverage proportion."""
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta_distribution.ppf(alpha / 2, successes, n - successes + 1))
    upper = 1.0 if successes == n else float(beta_distribution.ppf(1 - alpha / 2, successes + 1, n - successes))
    return lower, upper


def selective_diagnostic_accuracy(
    prediction,
    true_levels,
    theta_clinical: float,
    abstained,
    positive_level: float = 1.0,
    signal_polarity: int = 1,
) -> Tuple[float, float, float, int]:
    """Clinical-call accuracy using known concentration class as ground truth.

    Thresholding only the prediction (never the optical target) avoids a
    circular metric, and it exposes hook-effect false negatives when high-dose
    data are eventually collected.
    """
    pred, levels = _metric_vectors(prediction, true_levels)
    rejected = np.asarray(abstained, dtype=bool)
    if rejected.shape != pred.shape:
        raise ValueError("abstention/prediction shape mismatch")
    predicted_positive = C.positive_calls(pred, theta_clinical, signal_polarity)
    true_positive = levels >= positive_level
    correct = predicted_positive == true_positive
    kept = ~rejected
    return (
        float(correct.mean()),
        float(correct[kept].mean()) if kept.any() else float("nan"),
        float(rejected.mean()),
        int(kept.sum()),
    )


def decision_times(
    intervals: Mapping[float, Tuple[np.ndarray, np.ndarray]],
    thresholds: C.AbstentionThresholds,
) -> np.ndarray:
    """Earliest prefix whose interval passes the complete abstention rule.

    Width, threshold crossing, and validity all matter.  Returns ``+inf`` for
    traces that never decide at the supplied prefixes.  Prefix-specific
    calibration is descriptive; ordinary SCP does not provide a simultaneous
    optional-stopping guarantee across all prefixes.
    """
    if not intervals:
        raise ValueError("decision intervals are empty")
    windows = sorted(intervals)
    if not all(np.isfinite(window) and window > 0 for window in windows):
        raise ValueError("decision prefixes must be finite positive times")
    first_lo, first_hi = intervals[windows[0]]
    first_rejected = C.abstain(first_lo, first_hi, thresholds)
    n = len(first_rejected)
    result = np.full(n, np.inf, dtype=np.float64)
    for window in windows:
        lo, hi = intervals[window]
        rejected = C.abstain(lo, hi, thresholds)
        if rejected.shape != result.shape:
            raise ValueError("decision interval lengths differ between prefixes")
        eligible = np.isinf(result) & ~rejected
        result[eligible] = window
    return result


def stopped_prefix_metrics(
    predictions: Mapping[float, np.ndarray],
    intervals: Mapping[float, Tuple[np.ndarray, np.ndarray]],
    decision: np.ndarray,
    target,
    true_levels,
    thresholds: C.AbstentionThresholds,
) -> Dict:
    """Empirical performance at each trace's actual first accepted prefix.

    Metrics are conditional on stopping; undecided traces are excluded and the
    count/abstention rate are reported explicitly.  Selected-prefix coverage is
    a measured result, not the fixed-time conformal coverage guarantee.
    """
    if set(predictions) != set(intervals):
        raise ValueError("prediction/interval prefixes differ")
    expected = decision_times(intervals, thresholds)
    chosen = as_numpy(decision)
    endpoint, levels = _metric_vectors(target, true_levels)
    if chosen.shape != endpoint.shape or expected.shape != endpoint.shape:
        raise ValueError("selected-prefix metric shape mismatch")
    if not np.array_equal(chosen, expected):
        raise ValueError("decision times do not match the first accepted intervals")
    selected_prediction = np.full(endpoint.shape, np.nan)
    selected_lo = np.full(endpoint.shape, np.nan)
    selected_hi = np.full(endpoint.shape, np.nan)
    for window in sorted(intervals):
        pred, _ = _metric_vectors(predictions[window], endpoint)
        lo, hi = (as_numpy(value) for value in intervals[window])
        at_window = chosen == window
        selected_prediction[at_window] = pred[at_window]
        selected_lo[at_window] = lo[at_window]
        selected_hi[at_window] = hi[at_window]
    stopped = np.isfinite(chosen)
    n_stopped = int(stopped.sum())
    metrics = {
        "n_stopped": n_stopped,
        "stopped_abstention_rate": float(1.0 - stopped.mean()),
        "stopped_rmse_dn": float("nan"),
        "stopped_mae_dn": float("nan"),
        "stopped_coverage": float("nan"),
        "stopped_coverage_successes": 0,
        "stopped_diagnostic_accuracy": float("nan"),
        "stopped_mean_width_dn": float("nan"),
    }
    if n_stopped:
        p, y = selected_prediction[stopped], endpoint[stopped]
        lo, hi = selected_lo[stopped], selected_hi[stopped]
        covered = (y >= lo) & (y <= hi)
        accuracy, _, _, _ = selective_diagnostic_accuracy(
            p, levels[stopped], thresholds.theta_clinical,
            np.zeros(n_stopped, dtype=bool), signal_polarity=thresholds.signal_polarity,
        )
        metrics.update({
            "stopped_rmse_dn": rmse(p, y),
            "stopped_mae_dn": mae(p, y),
            "stopped_coverage": float(covered.mean()),
            "stopped_coverage_successes": int(covered.sum()),
            "stopped_diagnostic_accuracy": accuracy,
            "stopped_mean_width_dn": C.mean_width(lo, hi),
        })
    return metrics


def _bundle(name: str, data: Dict[str, torch.Tensor]) -> D.TraceBundle:
    return D._make_bundle(name, list(range(len(data["I_obs"]))), data)


def _external_sets() -> Dict[str, D.TraceBundle]:
    """Fresh, disjoint target-reference and held-out OOD sets."""
    clean_reference = synthetic.generate(
        synthetic.SyntheticConfig(**EXTERNAL_SET_SPECS["clean_reference"])
    )
    ood_reference = synthetic.generate(
        synthetic.SyntheticConfig(**EXTERNAL_SET_SPECS["ood_reference"])
    )
    ood_test = synthetic.generate(
        synthetic.SyntheticConfig(**EXTERNAL_SET_SPECS["ood_test"])
    )
    return {
        "clean_reference": _bundle("clean_reference", clean_reference),
        "ood_reference": _bundle("ood_reference", ood_reference),
        "ood_test": _bundle("ood_test", ood_test),
    }


def _gb_config(name: str, epochs: int, patience: int) -> GB.TrainConfig:
    dynamics = name.removesuffix("_wr")
    return GB.TrainConfig(
        dynamics=dynamics,
        tag=name,
        epochs=epochs,
        patience=patience,
        seed=0,
        wr_beta=0.10 if name.endswith("_wr") else 0.0,
    )


def _tcn_config(name: str, epochs: int, patience: int) -> TCN.TCNConfig:
    return TCN.TCNConfig(
        epochs=max(400, epochs * 5),
        patience=max(60, patience * 4),
        seed=0,
        wr_beta=0.10 if name.endswith("_wr") else 0.0,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def evaluation_spec(split_seed: int, epochs: int, patience: int, signal_polarity: int = 1) -> Dict:
    """Canonical per-split configuration used to validate resume artifacts."""
    if signal_polarity not in (-1, 1):
        raise ValueError("signal_polarity must be +1 (rising) or -1 (falling)")
    source_dir = Path(__file__).resolve().parent
    model_configs = {
        name: asdict(_gb_config(name, epochs, patience))
        for name in ("physics_only", "residual_only", "graybox", "graybox_wr")
    }
    model_configs.update({
        name: asdict(_tcn_config(name, epochs, patience))
        for name in ("tcn", "tcn_wr")
    })
    return {
        "artifact_schema_version": SPLIT_ARTIFACT_SCHEMA_VERSION,
        "split_seed": int(split_seed),
        "requested_epochs": int(epochs),
        "requested_patience": int(patience),
        "prefixes_s": list(PREFIXES),
        "target_coverage": TARGET_COVERAGE,
        "signal_polarity": signal_polarity,
        "low_ess_fraction": LOW_ESS_FRACTION,
        "model_configs": model_configs,
        "external_sets": EXTERNAL_SET_SPECS,
        "dataset_sha256": _sha256_file(D.DEFAULT_PATH),
        "source_sha256": {
            name: _sha256_file(source_dir / name) for name in FINGERPRINT_SOURCES
        },
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "torch": str(torch.__version__),
            "torchdiffeq": _package_version("torchdiffeq"),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": _package_version("scipy"),
            "scikit_learn": _package_version("scikit-learn"),
        },
    }


def evaluation_fingerprint(spec: Mapping) -> str:
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _train_models(
    roles: Mapping[str, D.TraceBundle],
    split_seed: int,
    epochs: int,
    patience: int,
) -> Tuple[Dict[str, PointForecaster], Dict[str, Dict[str, str]], Dict[str, float]]:
    models: Dict[str, PointForecaster] = {}
    failures: Dict[str, Dict[str, str]] = {}
    timings: Dict[str, float] = {}

    def capture(name: str, operation) -> Optional[Dict]:
        started = time.time()
        try:
            result = operation()
            timings[name] = time.time() - started
            print(f"    {name:14s} {timings[name]:7.1f}s", flush=True)
            return result
        except Exception as exc:
            timings[name] = time.time() - started
            failures[name] = {
                "failure_type": type(exc).__name__,
                "error": _exception_text(exc),
            }
            print(
                f"    {name:14s} FAILED after {timings[name]:.1f}s: "
                f"{failures[name]['failure_type']}: {failures[name]['error']}",
                flush=True,
            )
            return None

    def register(name: str, result: Optional[Dict], checkpoint: Path, saver) -> None:
        if result is None:
            return
        try:
            model = result["model"]
            if not callable(getattr(model, "predict", None)):
                raise TypeError("training result model does not implement predict")
        except Exception as exc:
            failures[name] = {
                "failure_type": type(exc).__name__, "error": _exception_text(exc),
            }
            print(f"    {name:14s} invalid training result: {failures[name]['error']}", flush=True)
            return
        models[name] = model
        if split_seed == 0:
            try:
                saver(result, checkpoint)
            except Exception as exc:
                # Checkpointing is ancillary to the immutable evaluation rows.
                # Keep the result, but expose the write failure in terminal output.
                print(
                    f"    {name:14s} checkpoint warning: "
                    f"{type(exc).__name__}: {_exception_text(exc)}",
                    flush=True,
                )

    for dynamics in ("physics_only", "residual_only", "graybox"):
        cfg = _gb_config(dynamics, epochs, patience)
        result = capture(
            dynamics,
            lambda cfg=cfg: GB.train(roles["train"], roles["validation"], cfg),
        )
        register(
            dynamics, result, CHECKPOINT_DIR / f"{dynamics}_best.pt", GB.save_checkpoint,
        )

    gray_wr_cfg = _gb_config("graybox_wr", epochs, patience)
    gray_wr = capture(
        "graybox_wr",
        lambda: GB.train(
            roles["train"], roles["validation"], gray_wr_cfg, roles["wr_reference"]
        ),
    )
    register(
        "graybox_wr", gray_wr, CHECKPOINT_DIR / "graybox_wr_best.pt", GB.save_checkpoint,
    )

    tcn_cfg = _tcn_config("tcn", epochs, patience)
    tcn = capture(
        "tcn",
        lambda: TCN.train_tcn(roles["train"], roles["validation"], tcn_cfg),
    )
    register("tcn", tcn, CHECKPOINT_DIR / "tcn_baseline.pt", TCN.save_checkpoint)

    tcn_wr_cfg = _tcn_config("tcn_wr", epochs, patience)
    tcn_wr = capture(
        "tcn_wr",
        lambda: TCN.train_tcn(
            roles["train"], roles["validation"], tcn_wr_cfg, roles["wr_reference"]
        ),
    )
    register("tcn_wr", tcn_wr, CHECKPOINT_DIR / "tcn_wr_best.pt", TCN.save_checkpoint)
    return models, failures, timings


def _predictions(
    model: PointForecaster,
    bundle: D.TraceBundle,
    prefixes: Sequence[float] = PREFIXES,
) -> Dict[float, np.ndarray]:
    return {window: model.predict(inputs_from_bundle(bundle, window)) for window in prefixes}


def _row(
    *,
    split_seed: int,
    model_name: str,
    conformal_method: str,
    scenario: str,
    prediction: np.ndarray,
    bundle: D.TraceBundle,
    lo: np.ndarray,
    hi: np.ndarray,
    thresholds: C.AbstentionThresholds,
    decision: np.ndarray,
    ess: float = float("nan"),
    ess_fraction: float = float("nan"),
    density_auc: float = float("nan"),
    stopped_metrics: Optional[Mapping[str, float]] = None,
) -> Dict:
    target = as_numpy(bundle.true_I_900)
    covered = (target >= lo) & (target <= hi)
    successes = int(covered.sum())
    ci_low, ci_high = exact_coverage_interval(successes, len(target))
    rejected = C.abstain(lo, hi, thresholds)
    full_accuracy, selective, abstention_rate, n_kept = selective_diagnostic_accuracy(
        prediction, bundle.concentration_level, thresholds.theta_clinical, rejected,
        signal_polarity=thresholds.signal_polarity,
    )
    finite_decision = decision[np.isfinite(decision)]
    finite_interval = np.isfinite(lo) & np.isfinite(hi)
    infinite_interval_rate = float(1.0 - finite_interval.mean())
    observed_coverage = successes / len(target)
    return {
        "record_type": "run",
        "status": "success",
        "failure_phase": "",
        "failure_type": "",
        "error": "",
        "split_seed": split_seed,
        "model": model_name,
        "conformal": conformal_method,
        "scenario": scenario,
        "n": len(bundle),
        "rmse_dn": rmse(prediction, target),
        "mae_dn": mae(prediction, target),
        "coverage": observed_coverage,
        "coverage_successes": successes,
        "coverage_ci95_low": ci_low,
        "coverage_ci95_high": ci_high,
        "mean_width_dn": C.mean_width(lo, hi),
        "infinite_interval_rate": infinite_interval_rate,
        "has_infinite_interval": bool(infinite_interval_rate > 0.0),
        "coverage_below_target": bool(observed_coverage < TARGET_COVERAGE),
        "abstention_rate": abstention_rate,
        "full_diagnostic_accuracy": full_accuracy,
        "selective_diagnostic_accuracy": selective,
        "n_non_abstained": n_kept,
        "decision_time_mean_s": float(finite_decision.mean()) if len(finite_decision) else float("inf"),
        "decision_time_median_s": float(np.median(finite_decision)) if len(finite_decision) else float("inf"),
        "decided_by_60_rate": float(np.isfinite(decision).mean()),
        "iw_ess": ess,
        "iw_ess_fraction": ess_fraction,
        "low_ess_warning": bool(
            np.isfinite(ess_fraction) and ess_fraction < LOW_ESS_FRACTION
        ),
        "density_ratio_cv_auc": density_auc,
        "theta_clinical_dn": thresholds.theta_clinical,
        "w_max_dn": thresholds.w_max,
        "signal_polarity": thresholds.signal_polarity,
        "coverage_drop_clean_to_ood": float("nan"),
        "cf0_failure_type": "",
        "cf0_error": "",
        **(dict(stopped_metrics) if stopped_metrics is not None else {}),
    }


def _failure_row(
    split_seed: int,
    model_name: str,
    conformal_method: str,
    scenario: str,
    *,
    failure_phase: str,
    failure_type: str,
    error: str,
    training_time_s: float,
) -> Dict:
    error = str(error).strip() or f"{failure_type} raised without a message"
    return {
        "record_type": "run",
        "status": "failed",
        "failure_phase": failure_phase,
        "failure_type": failure_type,
        "error": error,
        "split_seed": split_seed,
        "model": model_name,
        "conformal": conformal_method,
        "scenario": scenario,
        "training_time_s": training_time_s,
        "evaluation_time_s": float("nan"),
        "total_model_time_s": training_time_s,
        "n": float("nan"),
        "rmse_dn": float("nan"),
        "mae_dn": float("nan"),
        "coverage": float("nan"),
        "coverage_successes": float("nan"),
        "coverage_ci95_low": float("nan"),
        "coverage_ci95_high": float("nan"),
        "mean_width_dn": float("nan"),
        "abstention_rate": float("nan"),
        "full_diagnostic_accuracy": float("nan"),
        "selective_diagnostic_accuracy": float("nan"),
        "n_non_abstained": float("nan"),
        "decision_time_mean_s": float("nan"),
        "decision_time_median_s": float("nan"),
        "decided_by_60_rate": float("nan"),
        "iw_ess": float("nan"),
        "iw_ess_fraction": float("nan"),
        "density_ratio_cv_auc": float("nan"),
        "theta_clinical_dn": float("nan"),
        "w_max_dn": float("nan"),
        "cf0_rmse_ng_ml": float("nan"),
        "cf0_mae_ng_ml": float("nan"),
        "coverage_below_target": False,
        "has_infinite_interval": False,
        "infinite_interval_rate": float("nan"),
        "low_ess_warning": False,
        "coverage_drop_clean_to_ood": float("nan"),
        "cf0_failure_type": "",
        "cf0_error": "",
    }


def _failure_rows(
    split_seed: int,
    model_name: str,
    failure: Mapping[str, str],
    elapsed_s: float,
    *,
    failure_phase: str = "training",
) -> List[Dict]:
    weighted_label = "WR-CP" if model_name.endswith("_wr") else "IW-CP"
    return [
        _failure_row(
            split_seed,
            model_name,
            method,
            scenario,
            failure_phase=failure_phase,
            failure_type=failure["failure_type"],
            error=failure["error"],
            training_time_s=elapsed_s,
        )
        for method in ("SCP", weighted_label)
        for scenario in ("clean", "ood")
    ]


def evaluate_split(
    data: Dict[str, torch.Tensor],
    external: Mapping[str, D.TraceBundle],
    split_seed: int,
    epochs: int,
    patience: int,
    signal_polarity: int = 1,
) -> List[Dict]:
    roles = D.grouped_role_split(data, split_seed)
    models, failures, timings = _train_models(roles, split_seed, epochs, patience)
    rows: List[Dict] = []
    for model_name, failure in failures.items():
        rows.extend(_failure_rows(split_seed, model_name, failure, timings[model_name]))

    try:
        thresholds = C.lock_thresholds(
            roles["calibration"].true_I_900,
            roles["calibration"].concentration_level,
            signal_polarity=signal_polarity,
        )
    except Exception as exc:
        failure = {"failure_type": type(exc).__name__, "error": str(exc)}
        for model_name in models:
            rows.extend(_failure_rows(
                split_seed, model_name, failure, timings[model_name],
                failure_phase="threshold_lock",
            ))
        return rows

    # Density-ratio fitting depends only on deployable covariates, not on the
    # point model. Fit once per scenario/prefix and reuse across all six models.
    ratios: Dict[Tuple[str, float], C.DensityRatioModel] = {}
    ratio_failures: Dict[Tuple[str, float], Dict[str, str]] = {}
    for scenario, reference in (
        ("clean", external["clean_reference"]),
        ("ood", external["ood_reference"]),
    ):
        for window in PREFIXES:
            try:
                cal_features = C.deployable_covariates(
                    inputs_from_bundle(roles["calibration"], window)
                )
                reference_features = C.deployable_covariates(
                    inputs_from_bundle(reference, window)
                )
                ratios[(scenario, window)] = C.fit_density_ratio(
                    cal_features, reference_features, seed=split_seed
                )
            except Exception as exc:
                ratio_failures[(scenario, window)] = {
                    "failure_type": type(exc).__name__, "error": str(exc),
                }

    for model_name, model in models.items():
        model_row_start = len(rows)
        evaluation_started = time.time()
        try:
            cal_pred = _predictions(model, roles["calibration"])
        except Exception as exc:
            rows.extend(_failure_rows(
                split_seed,
                model_name,
                {"failure_type": type(exc).__name__, "error": str(exc)},
                timings[model_name],
                failure_phase="calibration_prediction",
            ))
            evaluation_elapsed = time.time() - evaluation_started
            for row in rows[model_row_start:]:
                row["evaluation_time_s"] = evaluation_elapsed
                row["total_model_time_s"] = timings[model_name] + evaluation_elapsed
            print(f"    {model_name:14s} evaluation FAILED in {evaluation_elapsed:.1f}s", flush=True)
            continue

        scenario_bundles = {
            "clean": roles["test"],
            "ood": external["ood_test"],
        }
        scenario_predictions: Dict[str, Dict[float, np.ndarray]] = {}
        prediction_failures: Dict[str, Dict[str, str]] = {}
        for scenario, bundle in scenario_bundles.items():
            try:
                scenario_predictions[scenario] = _predictions(model, bundle)
            except Exception as exc:
                prediction_failures[scenario] = {
                    "failure_type": type(exc).__name__, "error": str(exc),
                }

        try:
            scp_by_prefix: Dict[float, C.SCPCalibrator] = {
                window: C.fit_scp(
                    cal_pred[window], roles["calibration"].true_I_900,
                    provenance=f"split={split_seed}/calibration/prefix={window}",
                )
                for window in PREFIXES
            }
            scp_failure = None
        except Exception as exc:
            scp_by_prefix = {}
            scp_failure = {"failure_type": type(exc).__name__, "error": str(exc)}

        for scenario, bundle in scenario_bundles.items():
            if scenario in prediction_failures:
                failure = prediction_failures[scenario]
                rows.append(_failure_row(
                    split_seed, model_name, "SCP", scenario,
                    failure_phase="prediction",
                    failure_type=failure["failure_type"], error=failure["error"],
                    training_time_s=timings[model_name],
                ))
                continue
            prediction_by_prefix = scenario_predictions[scenario]
            if scp_failure is not None:
                rows.append(_failure_row(
                    split_seed, model_name, "SCP", scenario,
                    failure_phase="scp_calibration",
                    failure_type=scp_failure["failure_type"],
                    error=scp_failure["error"],
                    training_time_s=timings[model_name],
                ))
                continue
            try:
                intervals: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
                for window in PREFIXES:
                    lo, hi = scp_by_prefix[window].interval(prediction_by_prefix[window])
                    intervals[window] = (lo, hi)
                decision = decision_times(intervals, thresholds)
                lo, hi = intervals[60.0]
            except Exception as exc:
                rows.append(_failure_row(
                    split_seed, model_name, "SCP", scenario,
                    failure_phase="scp_interval",
                    failure_type=type(exc).__name__, error=str(exc),
                    training_time_s=timings[model_name],
                ))
                continue
            try:
                rows.append(_row(
                    split_seed=split_seed, model_name=model_name,
                    conformal_method="SCP", scenario=scenario,
                    prediction=prediction_by_prefix[60.0], bundle=bundle,
                    lo=lo, hi=hi, thresholds=thresholds, decision=decision,
                    stopped_metrics=stopped_prefix_metrics(
                        prediction_by_prefix, intervals, decision,
                        bundle.true_I_900, bundle.concentration_level, thresholds,
                    ),
                ))
                rows[-1]["training_time_s"] = timings[model_name]
            except Exception as exc:
                rows.append(_failure_row(
                    split_seed, model_name, "SCP", scenario,
                    failure_phase="metric",
                    failure_type=type(exc).__name__, error=str(exc),
                    training_time_s=timings[model_name],
                ))

        # Importance weighting uses only calibration outcomes and deployable
        # covariates from an independent unlabeled target-reference pool.
        label = "WR-CP" if model_name.endswith("_wr") else "IW-CP"
        for scenario, bundle in scenario_bundles.items():
            if scenario in prediction_failures:
                failure = prediction_failures[scenario]
                rows.append(_failure_row(
                    split_seed, model_name, label, scenario,
                    failure_phase="prediction",
                    failure_type=failure["failure_type"], error=failure["error"],
                    training_time_s=timings[model_name],
                ))
                continue
            prediction_by_prefix = scenario_predictions[scenario]
            failed_ratio = next(
                (ratio_failures[(scenario, window)] for window in PREFIXES
                 if (scenario, window) in ratio_failures),
                None,
            )
            if failed_ratio is not None:
                rows.append(_failure_row(
                    split_seed, model_name, label, scenario,
                    failure_phase="density_ratio",
                    failure_type=failed_ratio["failure_type"],
                    error=failed_ratio["error"],
                    training_time_s=timings[model_name],
                ))
                continue
            try:
                intervals = {}
                diagnostics = None
                for window in PREFIXES:
                    cal_features = C.deployable_covariates(
                        inputs_from_bundle(roles["calibration"], window)
                    )
                    iw = C.fit_iwcp(
                        cal_pred[window], roles["calibration"].true_I_900,
                        cal_features, ratios[(scenario, window)],
                        provenance=(
                            f"split={split_seed}/calibration+"
                            f"independent-{scenario}-reference"
                        ),
                    )
                    test_features = C.deployable_covariates(
                        inputs_from_bundle(bundle, window)
                    )
                    lo, hi, _ = iw.interval(prediction_by_prefix[window], test_features)
                    intervals[window] = (lo, hi)
                    if window == 60.0:
                        diagnostics = iw
                assert diagnostics is not None
                decision = decision_times(intervals, thresholds)
                lo, hi = intervals[60.0]
            except Exception as exc:
                rows.append(_failure_row(
                    split_seed, model_name, label, scenario,
                    failure_phase="iwcp_interval",
                    failure_type=type(exc).__name__, error=str(exc),
                    training_time_s=timings[model_name],
                ))
                continue
            try:
                rows.append(_row(
                    split_seed=split_seed, model_name=model_name,
                    conformal_method=label, scenario=scenario,
                    prediction=prediction_by_prefix[60.0], bundle=bundle,
                    lo=lo, hi=hi, thresholds=thresholds, decision=decision,
                    ess=diagnostics.ess,
                    ess_fraction=diagnostics.ess_fraction,
                    density_auc=diagnostics.density_ratio.cv_auc,
                    stopped_metrics=stopped_prefix_metrics(
                        prediction_by_prefix, intervals, decision,
                        bundle.true_I_900, bundle.concentration_level, thresholds,
                    ),
                ))
                rows[-1]["training_time_s"] = timings[model_name]
            except Exception as exc:
                rows.append(_failure_row(
                    split_seed, model_name, label, scenario,
                    failure_phase="metric",
                    failure_type=type(exc).__name__, error=str(exc),
                    training_time_s=timings[model_name],
                ))

        if model_name in {"physics_only", "residual_only", "graybox", "graybox_wr"}:
            for scenario, bundle in scenario_bundles.items():
                scenario_rows = [
                    row for row in rows[model_row_start:]
                    if row["scenario"] == scenario and row["status"] == "success"
                ]
                if not scenario_rows:
                    continue
                try:
                    inferred = model.infer_cf0(inputs_from_bundle(bundle, 60.0))
                    cf0_rmse = rmse(inferred, bundle.C_f0)
                    cf0_mae = mae(inferred, bundle.C_f0)
                    for row in scenario_rows:
                        row["cf0_rmse_ng_ml"] = cf0_rmse
                        row["cf0_mae_ng_ml"] = cf0_mae
                except Exception as exc:
                    # Endpoint/conformal rows remain valid; concentration recovery is
                    # an evaluation-only diagnostic, but its failure is still explicit.
                    for row in scenario_rows:
                        row["cf0_failure_type"] = type(exc).__name__
                        row["cf0_error"] = _exception_text(exc)
        evaluation_elapsed = time.time() - evaluation_started
        for row in rows[model_row_start:]:
            row["evaluation_time_s"] = evaluation_elapsed
            row["total_model_time_s"] = timings[model_name] + evaluation_elapsed
        print(f"    {model_name:14s} evaluation {evaluation_elapsed:7.1f}s", flush=True)

    # Record paired clean-to-OOD coverage loss without dropping the source rows.
    for model_name, method in sorted({(row["model"], row["conformal"]) for row in rows}):
        pair = [
            row for row in rows
            if row["model"] == model_name and row["conformal"] == method
            and row["status"] == "success"
        ]
        by_scenario = {row["scenario"]: row for row in pair}
        if {"clean", "ood"}.issubset(by_scenario):
            drop = by_scenario["clean"]["coverage"] - by_scenario["ood"]["coverage"]
            by_scenario["ood"]["coverage_drop_clean_to_ood"] = drop
    return rows


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "rmse_dn", "mae_dn", "coverage", "mean_width_dn", "abstention_rate",
        "full_diagnostic_accuracy", "selective_diagnostic_accuracy",
        "decision_time_mean_s", "decided_by_60_rate", "iw_ess", "iw_ess_fraction",
        "density_ratio_cv_auc", "cf0_rmse_ng_ml", "cf0_mae_ng_ml",
        "infinite_interval_rate", "coverage_drop_clean_to_ood",
        "training_time_s", "evaluation_time_s", "total_model_time_s",
        "n_stopped", "stopped_abstention_rate", "stopped_rmse_dn", "stopped_mae_dn",
        "stopped_coverage", "stopped_diagnostic_accuracy", "stopped_mean_width_dn",
    ]
    present = [column for column in numeric if column in frame]
    grouped = frame.groupby(["model", "conformal", "scenario"], dropna=False)[present]
    mean = grouped.mean().reset_index()
    std = grouped.std().reset_index()
    counts = frame.groupby(
        ["model", "conformal", "scenario"], dropna=False
    ).agg(
        n_runs=("status", "size"),
        n_success=("status", lambda values: int((values == "success").sum())),
        n_failed=("status", lambda values: int((values == "failed").sum())),
        n_below_target=(
            "coverage_below_target", lambda values: int(pd.Series(values).fillna(False).sum())
        ),
        n_low_ess_warning=(
            "low_ess_warning", lambda values: int(pd.Series(values).fillna(False).sum())
        ),
        n_infinite_interval=(
            "has_infinite_interval", lambda values: int(pd.Series(values).fillna(False).sum())
        ),
    ).reset_index()
    mean = mean.merge(counts, on=["model", "conformal", "scenario"], how="left")
    mean["record_type"] = "aggregate_mean"
    std["record_type"] = "aggregate_sd"
    mean["split_seed"] = -1
    std["split_seed"] = -1
    return pd.concat([mean, std], ignore_index=True, sort=False)


def _frame_markdown(frame: pd.DataFrame, float_digits: int = 4) -> str:
    """Render a compact Markdown table without an optional tabulate dependency."""
    if frame.empty:
        return "No rows."
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append("—" if np.isnan(value) else f"{value:.{float_digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _markdown(frame: pd.DataFrame, n_splits: int) -> str:
    aggregate = frame[frame.record_type == "aggregate_mean"].copy()
    primary = aggregate[
        (aggregate.scenario == "clean")
        & (((aggregate.conformal == "SCP") & aggregate.model.isin(["physics_only", "residual_only", "graybox", "tcn"]))
           | ((aggregate.conformal == "WR-CP") & aggregate.model.isin(["graybox_wr", "tcn_wr"])))
    ].copy()
    columns = [
        "model", "conformal", "rmse_dn", "mae_dn", "coverage", "mean_width_dn",
        "abstention_rate", "selective_diagnostic_accuracy", "decided_by_60_rate",
        "n_runs", "n_success", "n_failed", "n_below_target",
        "n_low_ess_warning", "n_infinite_interval",
    ]
    primary = primary[columns].sort_values(["conformal", "model"])
    stopped_columns = [
        "model", "conformal", "n_stopped", "stopped_abstention_rate",
        "stopped_rmse_dn", "stopped_mae_dn", "stopped_coverage",
        "stopped_diagnostic_accuracy", "stopped_mean_width_dn",
    ]
    stopped = aggregate[
        (aggregate.scenario == "clean")
        & (((aggregate.conformal == "SCP") & aggregate.model.isin(["physics_only", "residual_only", "graybox", "tcn"]))
           | ((aggregate.conformal == "WR-CP") & aggregate.model.isin(["graybox_wr", "tcn_wr"])))
    ]
    stopped = stopped[[column for column in stopped_columns if column in stopped.columns]]

    run = frame[frame.record_type == "run"]
    drop_records = []
    method_keys = sorted({(model, method) for model, method, _ in _expected_split_keys()})
    for model, method in method_keys:
        subset = run[(run.model == model) & (run.conformal == method)]
        drops = []
        n_paired = n_failed = n_missing = 0
        for seed in range(n_splits):
            seed_rows = subset[subset.split_seed == seed]
            clean = seed_rows[seed_rows.scenario == "clean"]
            ood = seed_rows[seed_rows.scenario == "ood"]
            if len(clean) != 1 or len(ood) != 1:
                n_missing += 1
            elif clean.iloc[0].status == "failed" or ood.iloc[0].status == "failed":
                n_failed += 1
            else:
                n_paired += 1
                drops.append(float(ood.iloc[0].coverage_drop_clean_to_ood))
        drop_records.append({
            "model": model,
            "conformal": method,
            "coverage_drop_mean": float(np.mean(drops)) if drops else float("nan"),
            "coverage_drop_sd": float(np.std(drops, ddof=1)) if len(drops) > 1 else float("nan"),
            "n_paired": n_paired,
            "n_failed": n_failed,
            "n_missing": n_missing,
        })
    drop_summary = pd.DataFrame(drop_records)
    failures = frame[
        (frame.record_type == "run") & (frame.status == "failed")
    ][["split_seed", "model", "conformal", "scenario", "failure_phase", "failure_type", "error"]]
    cf0_failures = frame[
        (frame.record_type == "run")
        & frame.get("cf0_failure_type", pd.Series(index=frame.index, dtype=object)).notna()
        & (frame.get("cf0_failure_type", "") != "")
    ][["split_seed", "model", "scenario", "cf0_failure_type", "cf0_error"]].drop_duplicates()
    lines = [
        "# KinetiFlow-CP evaluation metrics",
        "",
        f"Results aggregate {n_splits} randomized, leakage-safe day/lot assignments. Values are means; see `metrics.csv` for every run and standard deviations.",
        "",
        "## Primary clean-test comparison",
        "",
        "RMSE, MAE, coverage, and diagnostic accuracy in this table use the fixed 60 s prefix. Decision times use the first interval that passes both the width and threshold rules.",
        "",
        _frame_markdown(primary),
        "",
        "## Actual selected-prefix performance",
        "",
        "These metrics score the prediction and interval available when each trace first stops. They exclude undecided traces and report their proportion separately. Ordinary fixed-time conformal calibration does not guarantee 90% coverage after selecting a stopping time; stopped coverage below is empirical and conditional on stopping.",
        "",
        _frame_markdown(stopped) if "n_stopped" in stopped.columns else "Selected-prefix metrics are unavailable in this artifact.",
        "",
        "## Clean-to-OOD coverage drop",
        "",
        _frame_markdown(drop_summary) if len(drop_summary) else "No paired rows.",
        "",
        "## Validity note",
        "",
        "Clopper-Pearson intervals here are exact for trace-level binomial counts but are descriptive, not cluster-robust inference: held-out traces come from only three day/lot groups, the 30 assignments reuse the same 20 groups, and the OOD cohort is reused. SCP's theorem requires exchangeability; grouped day/lot effects do not establish it. WR-CP uses an independent unlabeled target-reference pool and never reads final test outcomes; its claim is limited to its overlap assumptions, and ESS is reported for every run.",
        "",
        "## Failure rows (unfiltered)",
        "",
        _frame_markdown(failures) if len(failures) else "No failed rows.",
        "",
        "## Evaluation-only concentration diagnostic failures",
        "",
        _frame_markdown(cf0_failures) if len(cf0_failures) else "No concentration diagnostic failures.",
        "",
    ]
    return "\n".join(lines)


def _expected_split_keys() -> set[Tuple[str, str, str]]:
    models = ("physics_only", "residual_only", "graybox", "graybox_wr", "tcn", "tcn_wr")
    keys = set()
    for model in models:
        weighted = "WR-CP" if model.endswith("_wr") else "IW-CP"
        for method in ("SCP", weighted):
            for scenario in ("clean", "ood"):
                keys.add((model, method, scenario))
    return keys


def _complete_split_frame(frame: pd.DataFrame, split_seed: int) -> bool:
    required = {
        "record_type", "status", "split_seed", "model", "conformal", "scenario",
        "failure_phase", "failure_type", "error", "artifact_fingerprint",
        "training_time_s", "evaluation_time_s", "total_model_time_s",
        "coverage_below_target", "has_infinite_interval", "low_ess_warning",
    }
    if not required.issubset(frame.columns) or len(frame) != 24:
        return False
    if set(frame["record_type"]) != {"run"}:
        return False
    if set(frame["split_seed"].astype(int)) != {split_seed}:
        return False
    if not set(frame["status"]).issubset({"success", "failed"}):
        return False
    keys = set(zip(frame["model"], frame["conformal"], frame["scenario"]))
    if keys != _expected_split_keys() or frame.duplicated(
        ["model", "conformal", "scenario"]
    ).any():
        return False
    if frame["artifact_fingerprint"].nunique(dropna=False) != 1:
        return False
    def flag(value) -> Optional[bool]:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        return None

    for _, row in frame.iterrows():
        if not np.isfinite(row["training_time_s"]) or row["training_time_s"] < 0:
            return False
        if not np.isfinite(row["total_model_time_s"]) or row["total_model_time_s"] < 0:
            return False
        if row["status"] == "failed":
            for field in ("failure_phase", "failure_type", "error"):
                if not isinstance(row[field], str) or not row[field].strip():
                    return False
            continue
        success_required = {
            "n", "rmse_dn", "mae_dn", "coverage", "coverage_successes",
            "coverage_ci95_low", "coverage_ci95_high", "mean_width_dn",
            "infinite_interval_rate", "abstention_rate",
            "full_diagnostic_accuracy", "selective_diagnostic_accuracy",
            "n_non_abstained", "decision_time_mean_s", "decision_time_median_s",
            "decided_by_60_rate", "theta_clinical_dn", "w_max_dn",
            "evaluation_time_s", "cf0_failure_type", "cf0_error",
        }
        if not success_required.issubset(frame.columns):
            return False
        if any(
            not np.isfinite(float(row[column])) or float(row[column]) < 0.0
            for column in ("rmse_dn", "mae_dn")
        ):
            return False
        n_value = float(row["n"])
        successes_value = float(row["coverage_successes"])
        if (
            not np.isfinite(n_value) or not n_value.is_integer()
            or not np.isfinite(successes_value) or not successes_value.is_integer()
        ):
            return False
        n = int(n_value)
        successes = int(successes_value)
        if n <= 0 or successes < 0 or successes > n:
            return False
        coverage = float(row["coverage"])
        if not np.isfinite(coverage) or not np.isclose(coverage, successes / n):
            return False
        ci_low = float(row["coverage_ci95_low"])
        ci_high = float(row["coverage_ci95_high"])
        if not 0.0 <= ci_low <= coverage <= ci_high <= 1.0:
            return False
        expected_ci_low, expected_ci_high = exact_coverage_interval(successes, n)
        if not np.isclose(ci_low, expected_ci_low) or not np.isclose(ci_high, expected_ci_high):
            return False
        width = float(row["mean_width_dn"])
        if np.isnan(width) or width < 0.0:
            return False
        infinite_rate = float(row["infinite_interval_rate"])
        if not 0.0 <= infinite_rate <= 1.0:
            return False
        below_flag = flag(row["coverage_below_target"])
        infinite_flag = flag(row["has_infinite_interval"])
        low_ess_flag = flag(row["low_ess_warning"])
        if below_flag is None or below_flag != (coverage < TARGET_COVERAGE):
            return False
        if infinite_flag is None or infinite_flag != (infinite_rate > 0.0):
            return False
        if np.isinf(width) != infinite_flag:
            return False
        if not np.isfinite(row["evaluation_time_s"]) or row["evaluation_time_s"] < 0:
            return False
        expected_total = float(row["training_time_s"]) + float(row["evaluation_time_s"])
        if not np.isclose(float(row["total_model_time_s"]), expected_total):
            return False
        for column in (
            "abstention_rate", "full_diagnostic_accuracy", "decided_by_60_rate",
        ):
            if not 0.0 <= float(row[column]) <= 1.0:
                return False
        n_kept_value = float(row["n_non_abstained"])
        if not np.isfinite(n_kept_value) or not n_kept_value.is_integer():
            return False
        n_kept = int(n_kept_value)
        if n_kept < 0 or n_kept > n:
            return False
        if not np.isclose(float(row["abstention_rate"]), 1.0 - n_kept / n):
            return False
        selective = float(row["selective_diagnostic_accuracy"])
        if n_kept == 0:
            if not np.isnan(selective):
                return False
        elif not 0.0 <= selective <= 1.0:
            return False
        decided_rate = float(row["decided_by_60_rate"])
        decision_mean = float(row["decision_time_mean_s"])
        decision_median = float(row["decision_time_median_s"])
        if decided_rate == 0.0:
            if not np.isinf(decision_mean) or not np.isinf(decision_median):
                return False
        elif (
            not np.isfinite(decision_mean) or not np.isfinite(decision_median)
            or not PREFIXES[0] <= decision_mean <= PREFIXES[-1]
            or not PREFIXES[0] <= decision_median <= PREFIXES[-1]
        ):
            return False
        if not np.isfinite(row["theta_clinical_dn"]):
            return False
        if not np.isfinite(row["w_max_dn"]) or float(row["w_max_dn"]) <= 0.0:
            return False
        if "signal_polarity" in frame.columns and row["signal_polarity"] not in (-1, 1):
            return False
        stopped_fields = {
            "n_stopped", "stopped_abstention_rate", "stopped_rmse_dn", "stopped_mae_dn",
            "stopped_coverage", "stopped_coverage_successes", "stopped_diagnostic_accuracy",
            "stopped_mean_width_dn",
        }
        if stopped_fields.intersection(frame.columns):
            if not stopped_fields.issubset(frame.columns):
                return False
            stopped_value = float(row["n_stopped"])
            covered_value = float(row["stopped_coverage_successes"])
            if (
                not np.isfinite(stopped_value) or not stopped_value.is_integer()
                or not 0 <= stopped_value <= n
                or not np.isfinite(covered_value) or not covered_value.is_integer()
                or not 0 <= covered_value <= stopped_value
            ):
                return False
            if not np.isclose(decided_rate, stopped_value / n):
                return False
            if not np.isclose(float(row["stopped_abstention_rate"]), 1.0 - stopped_value / n):
                return False
            stopped_scalar_fields = (
                "stopped_rmse_dn", "stopped_mae_dn", "stopped_coverage",
                "stopped_diagnostic_accuracy", "stopped_mean_width_dn",
            )
            if stopped_value == 0:
                if not all(np.isnan(float(row[column])) for column in stopped_scalar_fields):
                    return False
            else:
                if not all(np.isfinite(float(row[column])) for column in stopped_scalar_fields):
                    return False
                if any(float(row[column]) < 0 for column in (
                    "stopped_rmse_dn", "stopped_mae_dn", "stopped_mean_width_dn",
                )):
                    return False
                if float(row["stopped_mean_width_dn"]) > float(row["w_max_dn"]) + 1e-9:
                    return False
                if not np.isclose(float(row["stopped_coverage"]), covered_value / stopped_value):
                    return False
                if not 0 <= float(row["stopped_diagnostic_accuracy"]) <= 1:
                    return False
        if row["conformal"] in {"IW-CP", "WR-CP"}:
            if not np.isfinite(row["iw_ess"]) or float(row["iw_ess"]) < 0.0:
                return False
            if (
                not np.isfinite(row["iw_ess_fraction"])
                or not 0.0 <= float(row["iw_ess_fraction"]) <= 1.0 + 1e-9
            ):
                return False
            expected_low_ess = float(row["iw_ess_fraction"]) < LOW_ESS_FRACTION
            if low_ess_flag is None or low_ess_flag != expected_low_ess:
                return False
            density_auc = float(row["density_ratio_cv_auc"])
            if np.isfinite(density_auc) and not 0.0 <= density_auc <= 1.0:
                return False
        elif low_ess_flag is None or low_ess_flag:
            return False

        if row["model"] in {"physics_only", "residual_only", "graybox", "graybox_wr"}:
            cf0_values_finite = all(
                np.isfinite(float(row[column]))
                for column in ("cf0_rmse_ng_ml", "cf0_mae_ng_ml")
            )
            diagnostic_failure = all(
                isinstance(row[column], str) and row[column].strip()
                for column in ("cf0_failure_type", "cf0_error")
            )
            if cf0_values_finite == diagnostic_failure:
                return False

    # A coverage drop exists exactly when the clean and OOD rows both succeeded.
    for model, method in sorted({(row.model, row.conformal) for _, row in frame.iterrows()}):
        pair = frame[(frame.model == model) & (frame.conformal == method)]
        clean = pair[pair.scenario == "clean"].iloc[0]
        ood = pair[pair.scenario == "ood"].iloc[0]
        recorded = float(ood["coverage_drop_clean_to_ood"])
        paired = clean["status"] == "success" and ood["status"] == "success"
        if paired:
            expected = float(clean["coverage"]) - float(ood["coverage"])
            if not np.isfinite(recorded) or not np.isclose(recorded, expected):
                return False
        elif not np.isnan(recorded):
            return False
        if not np.isnan(float(clean["coverage_drop_clean_to_ood"])):
            return False
    return True


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    """Persist a completed rename, not merely the temporary file contents."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _split_paths(runs_dir: Path, split_seed: int) -> Tuple[Path, Path]:
    return (
        runs_dir / f"split_{split_seed:03d}.csv",
        runs_dir / f"split_{split_seed:03d}_manifest.json",
    )


def _write_split_artifacts(
    frame: pd.DataFrame,
    roles: Mapping[str, D.TraceBundle],
    split_seed: int,
    spec: Mapping,
    runs_dir: Path,
) -> None:
    csv_path, manifest_path = _split_paths(runs_dir, split_seed)
    fingerprint = evaluation_fingerprint(spec)
    persisted = frame.copy()
    persisted["artifact_fingerprint"] = fingerprint
    if not _complete_split_frame(persisted, split_seed):
        raise RuntimeError(f"split {split_seed} produced an invalid result matrix")
    _atomic_write_csv(persisted, csv_path)
    status_counts = persisted["status"].value_counts().to_dict()
    manifest = {
        "artifact_schema_version": SPLIT_ARTIFACT_SCHEMA_VERSION,
        "state": "complete",
        "run_fingerprint": fingerprint,
        "spec": spec,
        "roles": D.manifest(roles, split_seed),
        "csv": {
            "filename": csv_path.name,
            "sha256": _sha256_file(csv_path),
            "row_count": len(persisted),
            "columns": list(persisted.columns),
            "status_counts": {str(key): int(value) for key, value in status_counts.items()},
        },
    }
    # The manifest is replaced last and is therefore the completion marker.
    _atomic_write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        manifest_path,
    )


def load_validated_split(
    runs_dir: Path,
    split_seed: int,
    spec: Mapping,
) -> Optional[pd.DataFrame]:
    """Return a validated immutable split pair, or ``None`` for any defect."""
    csv_path, manifest_path = _split_paths(runs_dir, split_seed)
    if not csv_path.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fingerprint = evaluation_fingerprint(spec)
        if manifest.get("artifact_schema_version") != SPLIT_ARTIFACT_SCHEMA_VERSION:
            return None
        if manifest.get("state") != "complete":
            return None
        if manifest.get("run_fingerprint") != fingerprint:
            return None
        if manifest.get("spec") != spec:
            return None
        expected_roles = D.manifest(D.grouped_role_split(D.load(), split_seed), split_seed)
        if manifest.get("roles") != expected_roles:
            return None
        csv_meta = manifest.get("csv", {})
        if csv_meta.get("filename") != csv_path.name:
            return None
        if csv_meta.get("sha256") != _sha256_file(csv_path):
            return None
        frame = pd.read_csv(csv_path)
        if csv_meta.get("row_count") != len(frame):
            return None
        if csv_meta.get("columns") != list(frame.columns):
            return None
        expected_counts = {str(k): int(v) for k, v in frame["status"].value_counts().to_dict().items()}
        if csv_meta.get("status_counts") != expected_counts:
            return None
        if not _complete_split_frame(frame, split_seed):
            return None
        if set(frame["artifact_fingerprint"]) != {fingerprint}:
            return None
        return frame
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def run_evaluation(
    n_splits: int,
    epochs: int,
    patience: int,
    *,
    resume: bool = False,
    output_dir: Path = RESULTS_DIR,
    runs_dir: Optional[Path] = None,
    signal_polarity: int = 1,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    runs_dir = Path(runs_dir) if runs_dir is not None else output_dir / "runs"
    data = D.load()
    external = _external_sets()
    started = time.time()
    for seed in range(n_splits):
        spec = evaluation_spec(seed, epochs, patience, signal_polarity)
        split_path, manifest_path = _split_paths(runs_dir, seed)
        cached = load_validated_split(runs_dir, seed, spec)
        if cached is not None:
            if not resume:
                raise FileExistsError(
                    f"validated split artifact is immutable: {split_path}; use --resume"
                )
            print(f"split {seed + 1:02d}/{n_splits}: resume hit ({split_path.name})", flush=True)
            continue
        if (split_path.exists() or manifest_path.exists()) and not resume:
            raise FileExistsError(
                f"partial/invalid split artifacts exist for seed {seed}; use --resume to recompute"
            )
        if split_path.exists() or manifest_path.exists():
            print(f"split {seed + 1:02d}/{n_splits}: invalid cache; recomputing", flush=True)
        split_started = time.time()
        print(f"split {seed + 1:02d}/{n_splits}: training", flush=True)
        split_rows = pd.DataFrame(evaluate_split(
            data, external, seed, epochs, patience, signal_polarity=signal_polarity,
        ))
        _write_split_artifacts(
            split_rows, D.grouped_role_split(data, seed), seed, spec, runs_dir,
        )
        elapsed = time.time() - split_started
        total = time.time() - started
        print(
            f"split {seed + 1:02d}/{n_splits}: persisted in {elapsed:.1f}s "
            f"(total {total / 60:.1f} min)", flush=True,
        )
    frames = []
    for seed in range(n_splits):
        spec = evaluation_spec(seed, epochs, patience, signal_polarity)
        frame = load_validated_split(runs_dir, seed, spec)
        if frame is None:
            raise RuntimeError(f"missing or invalid completed split artifact for seed {seed}")
        frames.append(frame)
    runs = pd.concat(frames, ignore_index=True, sort=False)
    aggregate = _aggregate(runs)
    frame = pd.concat([runs, aggregate], ignore_index=True, sort=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(frame, output_dir / "metrics.csv")
    _atomic_write_text(_markdown(frame, n_splits), output_dir / "metrics.md")
    return frame


# --------------------------------------------------------------------------- #
#  Nested grouped cross-validation                                             #
# --------------------------------------------------------------------------- #
NESTED_PERMUTATION_SEED = 20261011
NESTED_GROUPS_PER_BLOCK = 4


@dataclass(frozen=True)
class NestedFold:
    """One outer fold: disjoint whole-group train / calibration / test roles.

    ``inner_folds`` lists (inner_train_groups, inner_validation_groups) pairs
    that partition ``train_groups``; tuning never sees calibration or test.
    """

    repeat: int
    fold: int
    train_groups: Tuple[int, ...]
    cal_groups: Tuple[int, ...]
    test_groups: Tuple[int, ...]
    inner_folds: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]


def nested_folds(
    groups: Sequence[int],
    repeats: Sequence[int] = (0, 1, 2),
    n_outer: int = 5,
    seed: int = NESTED_PERMUTATION_SEED,
) -> Dict[Tuple[int, int], NestedFold]:
    """Outer 5 folds x 4 groups per repeat; calibration = next block; 3 inner folds."""
    ordered = sorted(int(g) for g in groups)
    if len(ordered) != n_outer * NESTED_GROUPS_PER_BLOCK or len(set(ordered)) != len(ordered):
        raise ValueError(f"nested design needs {n_outer * NESTED_GROUPS_PER_BLOCK} distinct groups")
    folds: Dict[Tuple[int, int], NestedFold] = {}
    for repeat in repeats:
        permutation = np.random.default_rng(seed + int(repeat)).permutation(len(ordered))
        blocks = [
            tuple(sorted(ordered[i] for i in permutation[b * NESTED_GROUPS_PER_BLOCK:(b + 1) * NESTED_GROUPS_PER_BLOCK]))
            for b in range(n_outer)
        ]
        for fold in range(n_outer):
            cal_block = (fold + 1) % n_outer
            remaining = [b for b in range(n_outer) if b not in (fold, cal_block)]
            train = tuple(sorted(g for b in remaining for g in blocks[b]))
            inner = tuple(
                (tuple(sorted(g for b in remaining if b != held for g in blocks[b])), blocks[held])
                for held in remaining
            )
            folds[(int(repeat), fold)] = NestedFold(
                int(repeat), fold, train, blocks[cal_block], blocks[fold], inner,
            )
    return folds


def assert_disjoint_roles(fold: NestedFold) -> None:
    """Fail closed if any group appears in more than one role of a fold."""
    roles = {"train": set(fold.train_groups), "cal": set(fold.cal_groups), "test": set(fold.test_groups)}
    names = list(roles)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if roles[left] & roles[right]:
                raise AssertionError(f"group leakage {left}<->{right}: {roles[left] & roles[right]}")
    for inner_train, inner_val in fold.inner_folds:
        if set(inner_train) & set(inner_val) or not (set(inner_train) | set(inner_val)) <= roles["train"]:
            raise AssertionError("inner fold leaves the outer-training groups or overlaps itself")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument(
        "--signal-polarity", type=int, choices=(-1, 1), default=1,
        help="+1 for rising binding/contrast signals; -1 for raw darkening pixel intensity",
    )
    args = parser.parse_args()
    if args.splits < 1:
        raise ValueError("--splits must be positive")
    frame = run_evaluation(
        args.splits, args.epochs, args.patience,
        resume=args.resume, output_dir=args.output_dir, runs_dir=args.runs_dir,
        signal_polarity=args.signal_polarity,
    )
    primary = frame[
        (frame.record_type == "aggregate_mean")
        & (frame.scenario == "clean")
        & (frame.conformal == "SCP")
        & frame.model.isin(["physics_only", "residual_only", "graybox", "tcn"])
    ]
    print(primary[["model", "rmse_dn", "mae_dn", "coverage", "mean_width_dn"]].to_string(index=False))
    print(f"wrote {args.output_dir / 'metrics.csv'}")
    print(f"wrote {args.output_dir / 'metrics.md'}")


if __name__ == "__main__":
    main()
