"""Leakage-resistant split and importance-weighted conformal prediction.

Model selection never reuses conformal calibration rows, no routine reads test
residuals, and density ratios never use true concentration: calibrators are
immutable and their interval methods accept predictions and deployable
covariates only.

``SCP`` has the standard finite-sample marginal guarantee only when calibration
and test examples are exchangeable and the fitted point model is independent of
the calibration outcomes.  Group-held-out days/lots with hierarchical effects do
not automatically satisfy that assumption; repeated group assignments are an
empirical sensitivity analysis, not a theorem.

The weighted implementation is correctly labeled ``IW-CP``.  It is the
prediction-phase primitive used by Xu et al. WR-CP, but it is not itself their
training-time Wasserstein representation regularizer.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

from interfaces import ForecastInputs, as_numpy


TARGET_DELTA = 0.10


def _vector(value, name: str, *, finite: bool = True) -> np.ndarray:
    result = as_numpy(value)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {result.shape}")
    if result.size == 0:
        raise ValueError(f"{name} is empty")
    if finite and not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def nonconformity_scores(pred, true) -> np.ndarray:
    prediction = _vector(pred, "pred")
    target = _vector(true, "true")
    if prediction.shape != target.shape:
        raise ValueError("prediction/target shape mismatch")
    return np.abs(target - prediction)


def scp_quantile(scores, delta: float = TARGET_DELTA) -> float:
    """Exact finite-sample split-conformal order statistic.

    ``k = ceil((n+1)(1-delta))``.  If ``k>n``, the only honest interval is
    unbounded; the order is never silently clipped.
    """
    values = np.sort(_vector(scores, "calibration scores"))
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0,1)")
    n = values.size
    k = math.ceil((n + 1) * (1.0 - delta))
    if k > n:
        minimum = math.ceil((1.0 - delta) / delta)
        warnings.warn(
            f"n_cal={n} cannot certify {1-delta:.1%} coverage; need at least "
            f"{minimum}, returning an infinite interval",
            stacklevel=2,
        )
        return math.inf
    return float(values[k - 1])


@dataclass(frozen=True)
class SCPCalibrator:
    q: float
    delta: float
    n_cal: int
    provenance: str

    def interval(self, prediction) -> Tuple[np.ndarray, np.ndarray]:
        pred = _vector(prediction, "prediction")
        return pred - self.q, pred + self.q


def fit_scp(
    calibration_prediction,
    calibration_target,
    delta: float = TARGET_DELTA,
    provenance: str = "calibration",
) -> SCPCalibrator:
    scores = nonconformity_scores(calibration_prediction, calibration_target)
    return SCPCalibrator(scp_quantile(scores, delta), delta, len(scores), provenance)


def scp_interval(prediction, q: float) -> Tuple[np.ndarray, np.ndarray]:
    pred = _vector(prediction, "prediction")
    return pred - q, pred + q


def effective_sample_size(weights) -> float:
    w = _vector(weights, "weights")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative")
    denominator = float(np.dot(w, w))
    return float(w.sum() ** 2 / denominator) if denominator > 0 else 0.0


def weighted_quantiles(cal_scores, cal_weights, test_weights, delta: float = TARGET_DELTA) -> np.ndarray:
    """Tibshirani et al. weighted split-conformal quantiles with +inf atom."""
    scores = _vector(cal_scores, "calibration scores")
    wc = _vector(cal_weights, "calibration weights")
    wt = _vector(test_weights, "test weights")
    if scores.shape != wc.shape:
        raise ValueError("calibration score/weight shape mismatch")
    if np.any(wc < 0) or np.any(wt < 0):
        raise ValueError("importance weights must be nonnegative")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0,1)")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    prefix = np.cumsum(wc[order])
    if prefix[-1] <= 0:
        return np.full(wt.shape, np.inf)
    target_mass = (1.0 - delta) * (prefix[-1] + wt)
    index = np.searchsorted(prefix, target_mass, side="left")
    q = np.full(wt.shape, np.inf, dtype=np.float64)
    valid = index < len(sorted_scores)
    q[valid] = sorted_scores[index[valid]]
    return q


def deployable_covariates(inputs: ForecastInputs) -> np.ndarray:
    """T/RH plus early-trace summaries; no concentration or target metadata."""
    intensity = as_numpy(inputs.I_early)
    t = as_numpy(inputs.t)
    duration = max(float(t[-1] - t[0]), 1e-9)
    slope = (intensity[:, -1] - intensity[:, 0]) / duration
    return np.column_stack([
        as_numpy(inputs.T_ambient),
        as_numpy(inputs.RH),
        intensity[:, 0],
        intensity[:, -1],
        intensity.mean(axis=1),
        intensity.std(axis=1),
        slope,
    ])


@dataclass
class DensityRatioModel:
    """Likelihood-ratio estimator fit on calibration and an independent target-reference pool."""

    scaler: object
    classifier: object
    n_source: int
    n_target_reference: int
    cv_auc: float

    def weights(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        probability = self.classifier.predict_proba(self.scaler.transform(x))[:, 1]
        probability = np.clip(probability, 1e-4, 1.0 - 1e-4)
        return (probability / (1.0 - probability)) * (self.n_source / self.n_target_reference)


def fit_density_ratio(source_features, target_reference_features, seed: int = 0) -> DensityRatioModel:
    """Fit without using final test rows or any outcome."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler

    source = np.asarray(source_features, dtype=np.float64)
    target = np.asarray(target_reference_features, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("density-ratio features must be 2-D with matching columns")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("non-finite density-ratio feature")
    x = np.vstack([source, target])
    y = np.concatenate([np.zeros(len(source)), np.ones(len(target))])
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    classifier = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    smallest = int(min(np.bincount(y.astype(int))))
    folds = min(5, smallest)
    if folds >= 2:
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        probability = cross_val_predict(classifier, xs, y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, probability))
    else:
        auc = float("nan")
    classifier.fit(xs, y)
    return DensityRatioModel(scaler, classifier, len(source), len(target), auc)


@dataclass(frozen=True)
class IWCPCalibrator:
    scores: np.ndarray
    calibration_weights: np.ndarray
    delta: float
    density_ratio: DensityRatioModel
    provenance: str

    @property
    def ess(self) -> float:
        return effective_sample_size(self.calibration_weights)

    @property
    def ess_fraction(self) -> float:
        return self.ess / len(self.calibration_weights)

    def interval(self, prediction, deployable_features) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = _vector(prediction, "prediction")
        test_weights = self.density_ratio.weights(deployable_features)
        if len(test_weights) != len(pred):
            raise ValueError("prediction/test-feature shape mismatch")
        q = weighted_quantiles(self.scores, self.calibration_weights, test_weights, self.delta)
        return pred - q, pred + q, q


def fit_iwcp(
    calibration_prediction,
    calibration_target,
    calibration_features,
    density_ratio: DensityRatioModel,
    delta: float = TARGET_DELTA,
    provenance: str = "calibration + independent target reference",
) -> IWCPCalibrator:
    scores = nonconformity_scores(calibration_prediction, calibration_target)
    features = np.asarray(calibration_features, dtype=np.float64)
    if len(features) != len(scores):
        raise ValueError("calibration feature/score shape mismatch")
    weights = density_ratio.weights(features)
    return IWCPCalibrator(scores.copy(), weights.copy(), delta, density_ratio, provenance)


def coverage(true, lo, hi) -> float:
    target = _vector(true, "true")
    lower = _vector(lo, "lower", finite=False)
    upper = _vector(hi, "upper", finite=False)
    if target.shape != lower.shape or target.shape != upper.shape:
        raise ValueError("coverage shape mismatch")
    return float(np.mean((target >= lower) & (target <= upper)))


def mean_width(lo, hi) -> float:
    lower = _vector(lo, "lower", finite=False)
    upper = _vector(hi, "upper", finite=False)
    if lower.shape != upper.shape:
        raise ValueError("interval shape mismatch")
    return float(np.mean(upper - lower))


@dataclass(frozen=True)
class AbstentionThresholds:
    theta_clinical: float
    w_max: float
    provenance: str = "calibration"
    signal_polarity: int = 1

    def __post_init__(self) -> None:
        if not np.isfinite(self.theta_clinical):
            raise ValueError("theta_clinical must be finite")
        if not np.isfinite(self.w_max) or self.w_max <= 0:
            raise ValueError("w_max must be finite and positive")
        if self.signal_polarity not in (-1, 1):
            raise ValueError("signal_polarity must be +1 (rising) or -1 (falling)")


def positive_calls(prediction, theta_clinical: float, signal_polarity: int = 1) -> np.ndarray:
    """Threshold endpoint signal with an explicitly prespecified direction.

    Legacy simulated binding signals rise with concentration (+1); raw pixel
    intensities can fall as a test line darkens (-1).  Direction must be chosen
    from the signal definition, not optimized against test labels.
    """
    pred = _vector(prediction, "prediction")
    if not np.isfinite(theta_clinical):
        raise ValueError("theta_clinical must be finite")
    if signal_polarity not in (-1, 1):
        raise ValueError("signal_polarity must be +1 (rising) or -1 (falling)")
    return signal_polarity * (pred - theta_clinical) >= 0


def lock_thresholds(
    calibration_target,
    calibration_levels,
    negative_level: float = 0.5,
    positive_level: float = 1.0,
    signal_polarity: int = 1,
) -> AbstentionThresholds:
    target = _vector(calibration_target, "calibration target")
    levels = _vector(calibration_levels, "calibration levels")
    if target.shape != levels.shape:
        raise ValueError("calibration target/level mismatch")
    negative = target[levels == negative_level]
    positive = target[levels == positive_level]
    if not len(negative) or not len(positive):
        raise ValueError("calibration lacks prespecified negative/positive levels")
    if signal_polarity not in (-1, 1):
        raise ValueError("signal_polarity must be +1 (rising) or -1 (falling)")
    separation = float(positive.mean()) - float(negative.mean())
    if signal_polarity * separation <= 0:
        raise ValueError("calibration class means do not match the prespecified signal_polarity")
    theta = 0.5 * (float(negative.mean()) + float(positive.mean()))
    return AbstentionThresholds(theta, abs(separation), signal_polarity=signal_polarity)


def abstain(lo, hi, thresholds: AbstentionThresholds) -> np.ndarray:
    lower = _vector(lo, "lower", finite=False)
    upper = _vector(hi, "upper", finite=False)
    if lower.shape != upper.shape:
        raise ValueError("interval shape mismatch")
    width = upper - lower
    straddles = (lower <= thresholds.theta_clinical) & (upper >= thresholds.theta_clinical)
    invalid = ~np.isfinite(lower) | ~np.isfinite(upper) | (upper < lower)
    return straddles | (width > thresholds.w_max) | invalid


def selective_accuracy(pred, true, thresholds: AbstentionThresholds, abstained) -> Tuple[float, float, float]:
    prediction = _vector(pred, "prediction")
    target = _vector(true, "true")
    rejected = np.asarray(abstained, dtype=bool)
    if prediction.shape != target.shape or rejected.shape != prediction.shape:
        raise ValueError("selective metric shape mismatch")
    correct = positive_calls(prediction, thresholds.theta_clinical, thresholds.signal_polarity) == positive_calls(
        target, thresholds.theta_clinical, thresholds.signal_polarity
    )
    kept = ~rejected
    return (
        float(correct.mean()),
        float(correct[kept].mean()) if kept.any() else float("nan"),
        float(rejected.mean()),
    )


# --------------------------------------------------------------------------- #
#  Small-sample conformal methods                                              #
#                                                                              #
#  Every method below is an immutable calibrator: fit on calibration-role      #
#  outcomes (and, for CQR heads, a role DISJOINT from calibration), then       #
#  interval(prediction, deployable_features).  No fit or interval routine      #
#  accepts test outcomes, targets, or scores.  Covariate shift is handled by   #
#  IW-CP above, whose density ratio is fit against the independent unlabeled   #
#  wr_reference role.                                                          #
#                                                                              #
#  day/lot appear ONLY in fold construction (grouped_folds / the half-split),  #
#  never as prediction or weighting features.                                  #
# --------------------------------------------------------------------------- #


def recalibration_design(prediction, deployable_features) -> np.ndarray:
    """Design matrix [prediction | deployable features] for the recalibrated tier.

    The base model's endpoint forecast is itself deployable (it is computed from
    ``ForecastInputs`` only), and the feature block is expected to come from
    :func:`deployable_covariates`.  Nothing here can carry concentration, day,
    lot, or target metadata.
    """
    pred = _vector(prediction, "prediction")
    feats = np.asarray(deployable_features, dtype=np.float64)
    if feats.ndim != 2 or len(feats) != len(pred):
        raise ValueError("deployable features must be [n, d] matching prediction")
    if not np.isfinite(feats).all():
        raise ValueError("non-finite recalibration feature")
    return np.column_stack([pred, feats])


class RidgeRecalibrator:
    """Closed-form ridge on standardized inputs — the refittable base predictor
    for the recalibrated tier.  Leave-fold-out refits make mu_{-k}(x) vary
    across folds, which is exactly the cross-fitting that separates CV+ from
    split conformal."""

    def __init__(self, l2: float = 1.0):
        self.l2 = float(l2)

    def fit(self, design, target) -> "RidgeRecalibrator":
        x = np.asarray(design, dtype=np.float64)
        y = _vector(target, "target")
        self._mu = x.mean(axis=0)
        self._sd = x.std(axis=0) + 1e-9
        xs = (x - self._mu) / self._sd
        self._ymu = float(y.mean())
        d = xs.shape[1]
        a = xs.T @ xs + self.l2 * np.eye(d)
        self._w = np.linalg.solve(a, xs.T @ (y - self._ymu))
        return self

    def predict(self, design) -> np.ndarray:
        xs = (np.asarray(design, dtype=np.float64) - self._mu) / self._sd
        return xs @ self._w + self._ymu


def grouped_folds(day, lot) -> np.ndarray:
    """Assign each calibration trace to a fold that never splits a day/lot group.

    Uses the atomic day<->lot connected components (dataset.atomic_groups).
    If calibration is one inseparable component, raises: splitting by day
    alone, lot alone, or row would violate the promised day AND lot isolation.

    The calibration role holds few atomic groups (three under the default
    20-group synthetic design), so "K-fold" CV+ here is 3-fold at best and its
    width advantage over split conformal collapses accordingly.  That is a
    property of the data budget, not a bug.
    """
    import dataset as D

    day_t = _vector(day, "day").astype(int)
    lot_t = _vector(lot, "lot").astype(int)
    if day_t.shape != lot_t.shape:
        raise ValueError("day/lot shape mismatch")
    import torch

    components = D.atomic_groups(torch.as_tensor(day_t), torch.as_tensor(lot_t))
    n = day_t.size
    fold = np.full(n, -1, dtype=int)
    if len(components) < 2:
        raise ValueError(
            "calibration requires at least two independent day/lot components; "
            "the observed groups cannot be split without sharing a day or lot"
        )
    for k, members in enumerate(components):
        fold[np.asarray(members, dtype=int)] = k
    return fold


def halfsplit_fit_mask(day, lot) -> np.ndarray:
    """Split calibration into two leakage-safe halves; True marks the FIT half.

    Whole grouped_folds folds are packed largest-first until half the traces are
    claimed, so no day/lot group straddles the halves.  This is the data cost
    split conformal must pay to wrap a refittable recalibrator — the cost
    CV+/jackknife+ avoid by cross-fitting.  Raises when the grouping cannot be
    halved; it never substitutes a row split for independent groups.
    """
    fold = grouped_folds(day, lot)
    n = fold.size
    unique, counts = np.unique(fold, return_counts=True)
    fit = np.zeros(n, dtype=bool)
    n_fit = 0
    for k in unique[np.argsort(-counts)]:
        if n_fit < n / 2.0:
            member = fold == k
            fit[member] = True
            n_fit += int(member.sum())
    if fit.all() or not fit.any():
        raise ValueError("day/lot groups cannot form nonempty independent calibration halves")
    return fit


def _columnwise_plus_quantile(a: np.ndarray, delta: float, upper: bool) -> np.ndarray:
    """Per-column Barber et al. (2021) quantile of an [n, m] array.

    upper=True  -> Q+ : the ceil((1-delta)(n+1))-th smallest of each column
                        (+inf if that index exceeds n — not enough cal points).
    upper=False -> Q- : the floor(delta(n+1))-th smallest of each column
                        (-inf if that index is < 1).
    """
    n, m = a.shape
    if upper:
        k = math.ceil((1.0 - delta) * (n + 1))
        if k > n:
            return np.full(m, np.inf)
    else:
        k = math.floor(delta * (n + 1))
        if k < 1:
            return np.full(m, -np.inf)
    return np.sort(a, axis=0)[k - 1, :]


@dataclass(frozen=True)
class CVPlusCalibrator:
    """CV+ / jackknife+ (Barber et al. 2021) over the calibration role.

    Cross-fitted ridge recalibrators: for each fold k the ridge is refit on the
    other folds, giving leave-fold-out residuals R_i on calibration and
    leave-fold-out centers mu_{-k(i)}(x) on every target point.  The interval is

        [ Q-_{n,delta}{ mu_{-k(i)}(x) - R_i },  Q+_{n,delta}{ mu_{-k(i)}(x) + R_i } ]

    with marginal coverage >= 1 - 2*delta (typically ~1 - delta in practice).
    Jackknife+ is the special case of one calibration point per fold.
    """

    models: tuple
    fold_id: np.ndarray
    residuals: np.ndarray
    delta: float
    provenance: str

    @property
    def n_folds(self) -> int:
        return len(self.models)

    def interval(self, prediction, deployable_features) -> Tuple[np.ndarray, np.ndarray]:
        design = recalibration_design(prediction, deployable_features)
        n = self.residuals.size
        m = len(design)
        center = np.empty((n, m))
        for k, model in enumerate(self.models):
            member = self.fold_id == k
            center[member, :] = model.predict(design)[None, :]
        lo = _columnwise_plus_quantile(center - self.residuals[:, None], self.delta, upper=False)
        hi = _columnwise_plus_quantile(center + self.residuals[:, None], self.delta, upper=True)
        return lo, hi


def _fit_cross_fitted(
    calibration_prediction,
    calibration_target,
    calibration_features,
    fold_id: np.ndarray,
    delta: float,
    l2: float,
    provenance: str,
) -> CVPlusCalibrator:
    design = recalibration_design(calibration_prediction, calibration_features)
    target = _vector(calibration_target, "calibration target")
    if len(design) != target.size or fold_id.size != target.size:
        raise ValueError("calibration design/target/fold shape mismatch")
    unique = np.unique(fold_id)
    dense = np.searchsorted(unique, fold_id)
    models = []
    residuals = np.empty(target.size)
    for k in range(unique.size):
        member = dense == k
        model = RidgeRecalibrator(l2).fit(design[~member], target[~member])
        residuals[member] = np.abs(target[member] - model.predict(design[member]))
        models.append(model)
    return CVPlusCalibrator(tuple(models), dense, residuals, delta, provenance)


def fit_cvplus(
    calibration_prediction,
    calibration_target,
    calibration_features,
    calibration_day,
    calibration_lot,
    delta: float = TARGET_DELTA,
    l2: float = 1.0,
) -> CVPlusCalibrator:
    """CV+ with folds that never split a calibration day/lot group."""
    fold_id = grouped_folds(calibration_day, calibration_lot)
    return _fit_cross_fitted(
        calibration_prediction, calibration_target, calibration_features,
        fold_id, delta, l2, provenance="calibration (grouped K-fold CV+)",
    )


def fit_jackknife_plus(
    calibration_prediction,
    calibration_target,
    calibration_features,
    delta: float = TARGET_DELTA,
    l2: float = 1.0,
) -> CVPlusCalibrator:
    """Jackknife+ = CV+ with one calibration point per fold.

    HONESTY: leave-one-POINT-out residuals can be optimistic when day/lot
    groups induce within-group correlation; CV+ with grouped folds is the
    leakage-safe variant, jackknife+ is retained as the classic comparator.
    """
    n = _vector(calibration_target, "calibration target").size
    return _fit_cross_fitted(
        calibration_prediction, calibration_target, calibration_features,
        np.arange(n), delta, l2, provenance="calibration (leave-one-out jackknife+)",
    )


@dataclass(frozen=True)
class RecalibratedSCPCalibrator:
    """Split conformal over the SAME recalibration layer that CV+ cross-fits.

    The matched-budget comparator that makes the small-n claim testable: the
    ridge is fit on one leakage-safe half of calibration and the threshold is
    set on the other half — same features, same learner, same total budget as
    CV+, so any width gap is attributable to the conformal RULE.
    """

    model: RidgeRecalibrator
    q: float
    delta: float
    n_fit: int
    n_conf: int
    provenance: str

    def interval(self, prediction, deployable_features) -> Tuple[np.ndarray, np.ndarray]:
        mu = self.model.predict(recalibration_design(prediction, deployable_features))
        return mu - self.q, mu + self.q


def fit_scp_recal(
    calibration_prediction,
    calibration_target,
    calibration_features,
    calibration_day,
    calibration_lot,
    delta: float = TARGET_DELTA,
    l2: float = 1.0,
) -> RecalibratedSCPCalibrator:
    design = recalibration_design(calibration_prediction, calibration_features)
    target = _vector(calibration_target, "calibration target")
    fit_mask = halfsplit_fit_mask(calibration_day, calibration_lot)
    if fit_mask.size != target.size:
        raise ValueError("half-split mask/target shape mismatch")
    held = ~fit_mask
    model = RidgeRecalibrator(l2).fit(design[fit_mask], target[fit_mask])
    residuals = np.abs(target[held] - model.predict(design[held]))
    q = scp_quantile(residuals, delta)
    return RecalibratedSCPCalibrator(
        model, float(q), delta, int(fit_mask.sum()), int(held.sum()),
        provenance="calibration (leakage-safe half fit, half conformalize)",
    )


def _fit_quantile_head(design, target, quantile: float, alpha: float):
    """Linear pinball-loss quantile head on standardized features."""
    from sklearn.linear_model import QuantileRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(np.asarray(design, dtype=np.float64))
    model = QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs")
    model.fit(scaler.transform(design), _vector(target, "head target"))
    return scaler, model


def _predict_quantile_head(head, design) -> np.ndarray:
    scaler, model = head
    return model.predict(scaler.transform(np.asarray(design, dtype=np.float64)))


@dataclass(frozen=True)
class CQRCalibrator:
    """Conformalized Quantile Regression (Romano, Patterson & Candes 2019).

    Lower (delta/2) and upper (1 - delta/2) pinball heads are fit on a role
    DISJOINT from calibration (train or validation — their outcomes are
    training data, which conformal prediction permits), then conformalized on
    calibration with the signed CQR score

        E_i = max( qlo(x_i) - y_i,  y_i - qhi(x_i) )

    and E = the finite-sample (1 - delta) quantile of {E_i}.  The calibrated
    interval [qlo(x) - E, qhi(x) + E] has marginal coverage >= 1 - delta; E may
    be negative, tightening over-wide heads.  Local adaptivity is only as good
    as the heads.
    """

    lo_head: tuple
    hi_head: tuple
    e: float
    delta: float
    provenance: str

    def interval(self, prediction, deployable_features) -> Tuple[np.ndarray, np.ndarray]:
        design = recalibration_design(prediction, deployable_features)
        q_lo = _predict_quantile_head(self.lo_head, design)
        q_hi = _predict_quantile_head(self.hi_head, design)
        return q_lo - self.e, q_hi + self.e


def fit_cqr(
    head_prediction,
    head_target,
    head_features,
    calibration_prediction,
    calibration_target,
    calibration_features,
    delta: float = TARGET_DELTA,
    alpha: float = 1e-4,
) -> CQRCalibrator:
    """Heads on a disjoint role's data; conformalization on calibration only."""
    head_design = recalibration_design(head_prediction, head_features)
    lo_head = _fit_quantile_head(head_design, head_target, delta / 2.0, alpha)
    hi_head = _fit_quantile_head(head_design, head_target, 1.0 - delta / 2.0, alpha)
    cal_design = recalibration_design(calibration_prediction, calibration_features)
    target = _vector(calibration_target, "calibration target")
    q_lo = _predict_quantile_head(lo_head, cal_design)
    q_hi = _predict_quantile_head(hi_head, cal_design)
    e_scores = np.maximum(q_lo - target, target - q_hi)
    e = scp_quantile(e_scores, delta)
    return CQRCalibrator(
        lo_head, hi_head, float(e), delta,
        provenance="heads on disjoint role + conformalization on calibration",
    )


# --------------------------------------------------------------------------- #
#  Normalised SCP, Mondrian SCP                                                #
#  binned by the *predicted* endpoint, and a per-time sequential schedule.     #
#  Like every calibrator above they are fit on calibration outcomes only and   #
#  their interval APIs accept predictions / model scales, never outcomes.      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NormalizedSCPCalibrator:
    """Split conformal on |y - yhat| / sigma_hat (Lei et al. 2018 style)."""

    q: float
    floor: float
    delta: float
    n_cal: int

    def interval(self, prediction, scale) -> Tuple[np.ndarray, np.ndarray]:
        pred = _vector(prediction, "prediction")
        sd = np.maximum(_vector(scale, "scale"), self.floor)
        if sd.shape != pred.shape:
            raise ValueError("prediction/scale shape mismatch")
        return pred - self.q * sd, pred + self.q * sd


def fit_normalized_scp(
    calibration_prediction,
    calibration_target,
    calibration_scale,
    delta: float = TARGET_DELTA,
    floor_fraction: float = 0.1,
) -> NormalizedSCPCalibrator:
    """``sigma_hat`` is floored at ``floor_fraction`` x its calibration median."""
    scale = _vector(calibration_scale, "calibration scale")
    if np.any(scale < 0):
        raise ValueError("predictive scales must be nonnegative")
    floor = max(float(floor_fraction * np.median(scale)), 1e-12)
    scores = nonconformity_scores(calibration_prediction, calibration_target) / np.maximum(scale, floor)
    return NormalizedSCPCalibrator(scp_quantile(scores, delta), floor, delta, len(scores))


@dataclass(frozen=True)
class MondrianSCPCalibrator:
    """SCP within bins of the **predicted** endpoint (never true concentration)."""

    edges: Tuple[float, ...]          # interior bin edges on the prediction scale
    q: Tuple[float, ...]              # one quantile per bin
    counts: Tuple[int, ...]
    delta: float

    def bins(self, prediction) -> np.ndarray:
        return np.searchsorted(np.asarray(self.edges), _vector(prediction, "prediction"), side="right")

    def interval(self, prediction) -> Tuple[np.ndarray, np.ndarray]:
        pred = _vector(prediction, "prediction")
        q = np.asarray(self.q)[self.bins(pred)]
        return pred - q, pred + q


def fit_mondrian_scp(
    calibration_prediction,
    calibration_target,
    delta: float = TARGET_DELTA,
    n_bins: int = 2,
    min_per_bin: int = 30,
) -> MondrianSCPCalibrator:
    """Equal-count bins on calibration predictions, merged until each has >= min_per_bin."""
    pred = _vector(calibration_prediction, "calibration prediction")
    scores = nonconformity_scores(pred, calibration_target)
    n_bins = max(1, min(int(n_bins), pred.size // int(min_per_bin)))
    edges = tuple(float(e) for e in np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1]))
    which = np.searchsorted(np.asarray(edges), pred, side="right")
    counts = tuple(int(np.sum(which == b)) for b in range(n_bins))
    if min(counts) < min_per_bin:
        edges, which, counts = (), np.zeros(pred.size, dtype=int), (pred.size,)
    q = tuple(scp_quantile(scores[which == b], delta) for b in range(len(counts)))
    return MondrianSCPCalibrator(edges, q, counts, delta)


def sequential_decision_times(intervals, thresholds: AbstentionThresholds) -> np.ndarray:
    """First decision time whose (per-time calibrated) interval passes the rule.

    ``intervals`` maps decision time -> (lo, hi).  A trace is decided at the
    first time where the interval excludes ``theta_clinical`` and is no wider
    than ``w_max``; ``+inf`` means it abstained through the last time.
    Per-time marginal coverage does not imply coverage at the stopped time.
    """
    if not intervals:
        raise ValueError("no decision times")
    times = sorted(intervals)
    n = len(_vector(intervals[times[0]][0], "lower", finite=False))
    decided = np.full(n, np.inf)
    for time in times:
        lo, hi = intervals[time]
        rejected = abstain(lo, hi, thresholds)
        if rejected.shape != decided.shape:
            raise ValueError("interval lengths differ across decision times")
        decided[np.isinf(decided) & ~rejected] = time
    return decided


RAW_TIER = ("SCP", "IW-CP")
RECAL_TIER = ("SCP(recal)", "CV+", "jackknife+", "CQR")


@dataclass(frozen=True)
class ConformalMethod:
    """Uniform wrapper so an evaluator can iterate every method identically.

    ``interval(prediction, deployable_features)`` dispatches to the wrapped
    immutable calibrator; SCP ignores the features, IW-CP uses them for its
    (pre-fit) density-ratio weights, the recalibrated tier uses them as the
    ridge/quantile-head design.  Widths are only comparable WITHIN a tier: the
    raw tier wraps the model forecast, the recalibrated tier wraps a ridge on
    top of it, and the width gap across tiers is dominated by base-predictor
    accuracy, not by the conformal rule.
    """

    name: str
    tier: str
    calibrator: object

    def interval(self, prediction, deployable_features) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(self.calibrator, SCPCalibrator):
            return self.calibrator.interval(prediction)
        if isinstance(self.calibrator, IWCPCalibrator):
            lo, hi, _ = self.calibrator.interval(prediction, deployable_features)
            return lo, hi
        return self.calibrator.interval(prediction, deployable_features)


def build_methods(
    calibration_prediction,
    calibration_target,
    calibration_features,
    calibration_day,
    calibration_lot,
    *,
    density_ratio: Optional[DensityRatioModel] = None,
    head_prediction=None,
    head_target=None,
    head_features=None,
    delta: float = TARGET_DELTA,
    l2: float = 1.0,
    quantile_alpha: float = 1e-4,
) -> Dict[str, ConformalMethod]:
    """Fit the full comparator suite from calibration-role data only.

    IW-CP is included when a :class:`DensityRatioModel` (fit against the
    independent wr_reference role) is supplied; CQR when a disjoint role's
    prediction/target/features triple is supplied.  No argument carries test
    data, by construction.
    """
    methods: Dict[str, ConformalMethod] = {
        "SCP": ConformalMethod(
            "SCP", "raw",
            fit_scp(calibration_prediction, calibration_target, delta),
        ),
        "SCP(recal)": ConformalMethod(
            "SCP(recal)", "recalibrated",
            fit_scp_recal(calibration_prediction, calibration_target,
                          calibration_features, calibration_day, calibration_lot,
                          delta, l2),
        ),
        "CV+": ConformalMethod(
            "CV+", "recalibrated",
            fit_cvplus(calibration_prediction, calibration_target,
                       calibration_features, calibration_day, calibration_lot,
                       delta, l2),
        ),
        "jackknife+": ConformalMethod(
            "jackknife+", "recalibrated",
            fit_jackknife_plus(calibration_prediction, calibration_target,
                               calibration_features, delta, l2),
        ),
    }
    if density_ratio is not None:
        methods["IW-CP"] = ConformalMethod(
            "IW-CP", "raw",
            fit_iwcp(calibration_prediction, calibration_target,
                     calibration_features, density_ratio, delta),
        )
    if head_prediction is not None:
        if head_target is None or head_features is None:
            raise ValueError("CQR needs head prediction, target, and features together")
        methods["CQR"] = ConformalMethod(
            "CQR", "recalibrated",
            fit_cqr(head_prediction, head_target, head_features,
                    calibration_prediction, calibration_target,
                    calibration_features, delta, quantile_alpha),
        )
    return methods


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert math.isinf(scp_quantile(np.arange(8.0), 0.1))
    assert scp_quantile(np.arange(9.0), 0.1) == 8.0
    scores = np.abs(rng.normal(size=40))
    q = scp_quantile(scores)
    weighted = weighted_quantiles(scores, np.ones(40), np.ones(5))
    assert np.allclose(weighted, q)
    calibrator = fit_scp(np.zeros(40), scores)
    lo, hi = calibrator.interval(np.zeros(10))
    assert np.allclose(hi - lo, 2 * calibrator.q)
    print("FINITE-SAMPLE SCP + LEAKAGE-CLOSED API: PASS")

    # ---------------------------------------------------------------------- #
    # Model-free coverage self-test for EVERY method (target 90%).           #
    # Synthetic residual world: a deterministic biased "model" over          #
    # deployable-style features, heteroscedastic truth noise, day/lot groups #
    # for the fold machinery, an independent reference pool for IW-CP, and a #
    # disjoint "train" set for the CQR heads.  No real model, no real data.  #
    #                                                                        #
    # The conformal guarantee is MARGINAL over calibration draws, so the     #
    # check averages empirical coverage over independent calibration sets    #
    # (a single n_conf=20 draw has per-draw coverage spread wide enough to   #
    # dip below 0.75 legitimately) and reports the across-trial 95% band.    #
    # ---------------------------------------------------------------------- #
    rng = np.random.default_rng(7)

    def make_world(n: int, rng) -> Dict[str, np.ndarray]:
        x = rng.normal(size=(n, 3))
        signal = 40.0 + 6.0 * x[:, 0] - 3.0 * x[:, 1] + 1.5 * x[:, 2]
        noise = (0.8 + 0.6 * np.abs(x[:, 0])) * rng.normal(size=n)
        return {
            "features": x,
            "target": signal + noise,
            "prediction": 0.9 * signal + 5.0,   # deterministic biased forecast
        }

    n_cal, n_groups, n_trials = 40, 8, 20
    cal_day = np.repeat(np.arange(n_groups), n_cal // n_groups)
    cal_lot = cal_day.copy()
    all_names = ("SCP", "IW-CP", "SCP(recal)", "CV+", "jackknife+", "CQR")
    cov_trials = {name: [] for name in all_names}
    width_trials = {name: [] for name in all_names}
    tier_of = {}
    for trial in range(n_trials):
        cal = make_world(n_cal, rng)
        head = make_world(300, rng)
        reference = make_world(60, rng)
        test = make_world(500, rng)
        ratio = fit_density_ratio(cal["features"], reference["features"], seed=trial)
        suite = build_methods(
            cal["prediction"], cal["target"], cal["features"], cal_day, cal_lot,
            density_ratio=ratio,
            head_prediction=head["prediction"], head_target=head["target"],
            head_features=head["features"],
        )
        assert set(suite) == set(all_names)
        assert suite["CV+"].calibrator.n_folds == n_groups
        assert suite["jackknife+"].calibrator.n_folds == n_cal
        for name, method in suite.items():
            tier_of[name] = method.tier
            lo, hi = method.interval(test["prediction"], test["features"])
            covered = (test["target"] >= lo) & (test["target"] <= hi)
            cov_trials[name].append(float(covered.mean()))
            width = np.asarray(hi) - np.asarray(lo)
            finite = np.isfinite(width)
            width_trials[name].append((
                float(width[finite].mean()) if finite.any() else np.inf,
                float(1.0 - finite.mean()),          # infinite-interval rate
            ))

    print(f"\nMODEL-FREE COVERAGE CHECK  (target 0.90, {n_trials} calibration "
          f"draws x 500 test points)")
    print(f"  {'method':<11s} {'tier':<13s} {'coverage':>8s} "
          f"{'across-trial 95% band':>22s} {'width':>8s} {'inf%':>6s}")
    narrowest = {"raw": None, "recalibrated": None}
    for name in all_names:
        cov = float(np.mean(cov_trials[name]))
        band_lo, band_hi = np.percentile(cov_trials[name], [2.5, 97.5])
        width = float(np.mean([w for w, _ in width_trials[name]]))
        inf_rate = float(np.mean([r for _, r in width_trials[name]]))
        print(f"  {name:<11s} {tier_of[name]:<13s} {cov:8.3f} "
              f"{f'[{band_lo:.3f}, {band_hi:.3f}]':>22s} {width:8.2f} "
              f"{100.0 * inf_rate:5.1f}%")
        floor = 0.85 if name in ("CV+", "jackknife+") else 0.875   # 1-2d vs 1-d
        assert cov >= floor, f"{name} mean coverage {cov:.3f} below {floor}"
        assert np.isfinite(width), f"{name} produced no finite widths"
        # IW-CP's +inf atom is the exact finite-sample edge and may fire on a
        # few high-weight points; everywhere else infinity means misuse.
        limit = 0.2 if name == "IW-CP" else 0.0
        assert inf_rate <= limit, f"{name} infinite-interval rate {inf_rate:.3f}"
        best = narrowest[tier_of[name]]
        if cov >= 0.90 and (best is None or width < best[1]):
            narrowest[tier_of[name]] = (name, width)
    for tier, best in narrowest.items():
        if best is not None:
            print(f"  narrowest at >=90% mean coverage in {tier} tier: "
                  f"{best[0]} ({best[1]:.2f})")
    print("SMALL-SAMPLE SUITE (SCP, IW-CP, SCP(recal), CV+, jackknife+, CQR): PASS")
