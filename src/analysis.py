"""Post-hoc analysis of nested-harness outputs.

Two strictly separated entry points:

* :func:`stop_rule_metrics` reads **only** inner-CV payloads (tuning and
  inner-seed refits) and final-fit predictions on the **calibration** groups.
  It never opens test-group or external-set arrays; a test enforces this.
* everything else scores test groups / external sets, once, for reporting.

All conformal calibrators are fitted on the four calibration groups of an
outer fold; CQR heads additionally use out-of-fold predictions for the 12
training groups (never calibration or test).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

import conformal as C

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "nested"
TIMES = (60.0, 90.0, 120.0, 180.0, 300.0)
PRIMARY = 60.0
DELTA = 0.10
SEEDS = (0, 1, 2, 3, 4)
SHIFTS = ("trh", "lot2x", "noise2x", "mismatch2x", "supply", "conjugate")


# --------------------------------------------------------------------------- #
#  Loading                                                                     #
# --------------------------------------------------------------------------- #
def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _current_hash(config: str) -> Optional[str]:
    """Cache key of the config as registered now (None for unregistered test configs)."""
    import configs as CFG
    import nested as N

    if config not in CFG.CONFIGS:
        return None
    return N.spec_hash(*CFG.get(config))


def _checked(payload: dict, config: str, path: Path) -> dict:
    """Refuse outputs produced under a different spec/budget (stale cache)."""
    expected = _current_hash(config)
    if expected is not None and payload.get("spec_hash") not in (None, expected):
        raise RuntimeError(f"stale output {path}: spec_hash {payload.get('spec_hash')} != {expected}")
    return payload


def choices(dataset: str, config: str, out: Path = RESULTS) -> Dict[Tuple[int, int], dict]:
    result = {}
    for path in sorted((out / dataset / config / "choice").glob("r*_f*.json")):
        choice = _checked(_json(path), config, path)
        result[(int(choice["repeat"]), int(choice["fold"]))] = choice
    return result


def _job_path(out: Path, dataset: str, config: str, kind: str, r: int, f: int, t: int, i: int, s: int) -> Path:
    return out / dataset / config / kind / f"r{r}_f{f}_t{t:02d}_i{i}_s{s}"


def inner_payloads(dataset: str, config: str, r: int, f: int, choice: dict, out: Path = RESULTS) -> Dict[Tuple[int, int], dict]:
    """(inner, seed) -> payload for the selected trial: tuning (seed 0) + refits."""
    payloads = {}
    best = int(choice["best_trial"])
    for inner in range(3):
        for seed in SEEDS:
            kind = "tune" if seed == 0 and choice.get("source", "tuned") == "tuned" else "innerseed"
            path = _job_path(out, dataset, config, kind, r, f, best, inner, seed).with_suffix(".json")
            if path.exists():
                payloads[(inner, seed)] = _checked(_json(path), config, path)
    return payloads


def _arrays(path: Path, allowed_prefixes: Sequence[str]) -> Dict[str, np.ndarray]:
    """Load only arrays whose names start with an allowed prefix."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files if any(k.startswith(p) for p in allowed_prefixes)}


def final_arrays(dataset: str, config: str, r: int, f: int, choice: dict, seed: int,
                 prefixes: Sequence[str], out: Path = RESULTS) -> Optional[Dict[str, np.ndarray]]:
    base = _job_path(out, dataset, config, "final", r, f, int(choice["best_trial"]), -1, seed)
    path = base.with_suffix(".npz")
    if not path.exists():
        return None
    meta = base.with_suffix(".json")
    if meta.exists():
        _checked(_json(meta), config, meta)
    return _arrays(path, prefixes)


def final_payload(dataset: str, config: str, r: int, f: int, choice: dict, seed: int, out: Path = RESULTS) -> Optional[dict]:
    path = _job_path(out, dataset, config, "final", r, f, int(choice["best_trial"]), -1, seed).with_suffix(".json")
    return _checked(_json(path), config, path) if path.exists() else None


def oof_arrays(dataset: str, config: str, r: int, f: int, choice: dict, seed: int, out: Path = RESULTS) -> Optional[Dict[str, np.ndarray]]:
    """Out-of-fold predictions on all 12 training groups for one seed."""
    parts = []
    for inner in range(3):
        kind = "tune" if seed == 0 and choice.get("source", "tuned") == "tuned" else "innerseed"
        base = _job_path(out, dataset, config, kind, r, f, int(choice["best_trial"]), inner, seed)
        path = base.with_suffix(".npz")
        if not path.exists():
            return None
        if base.with_suffix(".json").exists():
            _checked(_json(base.with_suffix(".json")), config, base.with_suffix(".json"))
        parts.append(_arrays(path, ["oof__"]))
    merged = {key: np.concatenate([p[key] for p in parts], axis=-1) for key in parts[0]}
    return merged


# --------------------------------------------------------------------------- #
#  Stop rule (reads inner-CV + calibration only)                               #
# --------------------------------------------------------------------------- #
def logo_coverage(prediction: np.ndarray, target: np.ndarray, groups: np.ndarray, delta: float = DELTA) -> float:
    """Leave-one-calibration-group-out SCP coverage (mean over held-out groups)."""
    covered = []
    for group in np.unique(groups):
        held = groups == group
        scores = np.abs(target[~held] - prediction[~held])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = C.scp_quantile(scores, delta)
        covered.append(float(np.mean(np.abs(target[held] - prediction[held]) <= q)))
    return float(np.mean(covered))


def stop_rule_metrics(dataset: str, config: str, repeats: Sequence[int] = (0,), out: Path = RESULTS) -> Dict:
    """R (inner-CV RMSE at 60 s, mean over folds x 3 inner x 5 seeds) and Cov."""
    import datasets_registry as DR

    bundle = DR.load(dataset)["bundle"]
    group_of = bundle.group_id.numpy()
    rmses, covs, missing = [], [], []
    per_fold = {}
    for (r, f), choice in sorted(choices(dataset, config, out).items()):
        if r not in repeats:
            continue
        payloads = inner_payloads(dataset, config, r, f, choice, out)
        fold_rmse = [p["best_val_rmse"] for p in payloads.values()]
        if len(payloads) < 15:
            missing.append((r, f, "inner", 15 - len(payloads)))
        fold_cov = []
        for seed in SEEDS:
            arrays = final_arrays(dataset, config, r, f, choice, seed, ["cal__"], out)
            if arrays is None:
                missing.append((r, f, "final", seed))
                continue
            k = TIMES.index(PRIMARY)
            fold_cov.append(logo_coverage(arrays["cal__mean"][k], arrays["cal__target"],
                                          group_of[arrays["cal__idx"]]))
        rmses.extend(fold_rmse)
        covs.extend(fold_cov)
        per_fold[f"r{r}_f{f}"] = {"inner_rmse_mean": float(np.nanmean(fold_rmse)) if fold_rmse else float("nan"),
                                  "cal_logo_coverage": float(np.mean(fold_cov)) if fold_cov else float("nan"),
                                  "n_inner": len(fold_rmse), "n_final": len(fold_cov)}
    return {"config": config, "dataset": dataset, "repeats": list(repeats),
            "R_inner_rmse": float(np.nanmean(rmses)) if rmses else float("nan"),
            "n_inner_fits": len(rmses), "n_failed_inner": int(np.sum(~np.isfinite(rmses))) if rmses else 0,
            "Cov_cal_logo": float(np.mean(covs)) if covs else float("nan"),
            "n_final_fits": len(covs), "missing": missing, "per_fold": per_fold}


def stop_rule_decision(candidate: Mapping, stack: Mapping, improvement: float = 0.05, floor: float = 0.88) -> Dict:
    """Pre-registered rule: R(S+k) <= 0.95 R(S) and Cov(S+k) >= 0.88."""
    ratio = candidate["R_inner_rmse"] / stack["R_inner_rmse"]
    accept_rmse = ratio <= 1.0 - improvement
    accept_cov = candidate["Cov_cal_logo"] >= floor
    return {"candidate": candidate["config"], "stack": stack["config"],
            "R_candidate": candidate["R_inner_rmse"], "R_stack": stack["R_inner_rmse"],
            "relative_change": ratio - 1.0, "Cov_candidate": candidate["Cov_cal_logo"],
            "accept_rmse": bool(accept_rmse), "accept_coverage": bool(accept_cov),
            "accepted": bool(accept_rmse and accept_cov)}


# --------------------------------------------------------------------------- #
#  Test-time scoring                                                           #
# --------------------------------------------------------------------------- #
def _prefix_features(bundle, idx: np.ndarray, window: float) -> np.ndarray:
    """Deployable early-trace summaries for CQR heads (prefix only)."""
    t = bundle.t.numpy()
    mask = t <= window + 1e-6
    y = bundle.I_obs.numpy()[idx][:, mask]
    tt = t[mask]
    tail = tt >= tt[-1] - 20.0 - 1e-6
    slope = np.polyfit(tt[tail], y[:, tail].T, 1)[0] if tail.sum() >= 2 else np.zeros(len(idx))
    return np.column_stack([y[:, 0], y[:, -1] - y[:, 0], slope])


@dataclass
class FoldPredictions:
    """Calibration / test / external predictions for one (repeat, fold, member)."""

    cal: Dict[str, np.ndarray]
    test: Dict[str, np.ndarray]
    external: Dict[str, Dict[str, np.ndarray]]
    oof: Optional[Dict[str, np.ndarray]]


def _split_sets(arrays: Dict[str, np.ndarray]) -> Tuple[Dict, Dict, Dict]:
    sets: Dict[str, Dict[str, np.ndarray]] = {}
    for key, value in arrays.items():
        name, field = key.split("__", 1)
        sets.setdefault(name, {})[field] = value
    cal, test = sets.pop("cal"), sets.pop("test")
    sets.pop("train", None)
    return cal, test, sets


def member_predictions(dataset: str, config: str, r: int, f: int, choice: dict, out: Path = RESULTS) -> Dict[str, FoldPredictions]:
    """Per-seed members plus the 5-seed ensemble ('ens')."""
    members: Dict[str, FoldPredictions] = {}
    for seed in SEEDS:
        arrays = final_arrays(dataset, config, r, f, choice, seed, ["cal__", "test__"] + [f"{s}__" for s in
                                                                                          ("trh", "lot2x", "noise2x", "mismatch2x", "supply", "conjugate", "highconc", "hook")], out)
        if arrays is None:
            continue
        cal, test, external = _split_sets(arrays)
        members[str(seed)] = FoldPredictions(cal, test, external, oof_arrays(dataset, config, r, f, choice, seed, out))
    if len(members) == len(SEEDS):
        members["ens"] = _ensemble(list(members.values()))
    return members


def _ensemble(parts: List[FoldPredictions]) -> FoldPredictions:
    def combine(dicts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        stack = np.stack([d["mean"] for d in dicts])
        merged = {"mean": stack.mean(axis=0), "idx": dicts[0]["idx"], "target": dicts[0]["target"],
                  "member_sd": stack.std(axis=0, ddof=1)}
        if all("sd" in d for d in dicts):
            # Mixture SD: within-member variance + between-member spread.
            within = np.mean(np.stack([d["sd"] ** 2 for d in dicts]), axis=0)
            merged["sd"] = np.sqrt(within + stack.var(axis=0))
        return merged

    oofs = [p.oof for p in parts]
    oof = None
    if all(o is not None for o in oofs):
        order = [np.argsort(o["oof__idx"]) for o in oofs]
        stack = np.stack([o["oof__mean"][:, k] for o, k in zip(oofs, order)])
        oof = {"oof__mean": stack.mean(axis=0), "oof__idx": oofs[0]["oof__idx"][order[0]],
               "oof__target": oofs[0]["oof__target"][order[0]], "oof__member_sd": stack.std(axis=0, ddof=1)}
        if all("oof__sd" in o for o in oofs):
            within = np.mean(np.stack([o["oof__sd"][:, k] ** 2 for o, k in zip(oofs, order)]), axis=0)
            oof["oof__sd"] = np.sqrt(within + stack.var(axis=0))
    external = {name: combine([p.external[name] for p in parts]) for name in parts[0].external}
    return FoldPredictions(combine([p.cal for p in parts]), combine([p.test for p in parts]), external, oof)


def _sd_for(d: Dict[str, np.ndarray], k: int, member: str) -> Optional[np.ndarray]:
    """Model predictive SD (variance head) or, for ensembles, across-seed SD."""
    if "sd" in d:
        return d["sd"][k]
    if member == "ens" and "member_sd" in d:
        return d["member_sd"][k]
    return None


def _oof_sd(oof: Dict[str, np.ndarray], k: int, member: str) -> Optional[np.ndarray]:
    if "oof__sd" in oof:
        return oof["oof__sd"][k]
    if member == "ens" and "oof__member_sd" in oof:
        return oof["oof__member_sd"][k]
    return None


def conformal_intervals(pred: FoldPredictions, member: str, k: int, window: float,
                        bundles: Mapping) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Fit every applicable variant on the calibration groups; intervals per set."""
    cal = pred.cal
    y_cal, p_cal = cal["target"], cal["mean"][k]
    targets = {"test": pred.test, **pred.external}
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scp = C.fit_scp(p_cal, y_cal, DELTA)
        out["SCP"] = {name: scp.interval(d["mean"][k]) for name, d in targets.items()}
        sd_cal = _sd_for(cal, k, member)
        if sd_cal is not None:
            nscp = C.fit_normalized_scp(p_cal, y_cal, sd_cal, DELTA)
            out["NSCP"] = {name: nscp.interval(d["mean"][k], _sd_for(d, k, member)) for name, d in targets.items()}
        mondrian = C.fit_mondrian_scp(p_cal, y_cal, DELTA, n_bins=2, min_per_bin=30)
        if len(mondrian.counts) == 2:
            out["Mondrian"] = {name: mondrian.interval(d["mean"][k]) for name, d in targets.items()}
        if pred.oof is not None:
            oof = pred.oof
            sd_oof = _oof_sd(oof, k, member)
            use_sd = sd_oof is not None and sd_cal is not None

            def features(sd, bundle, idx):
                summary = _prefix_features(bundle, idx, window)
                return np.column_stack([sd, summary]) if use_sd else summary

            cqr = C.fit_cqr(
                oof["oof__mean"][k], oof["oof__target"], features(sd_oof, bundles["main"], oof["oof__idx"]),
                p_cal, y_cal, features(sd_cal, bundles["main"], cal["idx"]), DELTA,
            )
            out["CQR"] = {name: cqr.interval(d["mean"][k], features(_sd_for(d, k, member), bundles[name], d["idx"]))
                          for name, d in targets.items()}
    return out


def score_config(dataset: str, config: str, repeats: Sequence[int], out: Path = RESULTS) -> Dict[str, pd.DataFrame]:
    """Per-trace forecasts, per-variant interval metrics, and sequential decisions."""
    import datasets_registry as DR

    data = DR.load(dataset)
    bundles = {"main": data["bundle"], "test": data["bundle"], **data["external"]}
    levels = {name: b.concentration_level.numpy() for name, b in bundles.items()}
    groups = {name: b.group_id.numpy() for name, b in bundles.items()}
    trace_rows, interval_rows, decision_rows = [], [], []
    for (r, f), choice in sorted(choices(dataset, config, out).items()):
        if r not in repeats:
            continue
        thresholds = C.lock_thresholds(*_cal_targets_levels(dataset, config, r, f, choice, data, out))
        for member, pred in member_predictions(dataset, config, r, f, choice, out).items():
            sets = {"test": pred.test, **pred.external}
            for name, d in sets.items():
                frame = pd.DataFrame({"repeat": r, "fold": f, "member": member, "set": name, "idx": d["idx"],
                                      "group": groups[name][d["idx"]], "level": levels[name][d["idx"]],
                                      "target": d["target"]})
                for k, window in enumerate(TIMES):
                    frame[f"pred_{int(window)}"] = d["mean"][k]
                    sd = _sd_for(d, k, member)
                    if sd is not None:
                        frame[f"sd_{int(window)}"] = sd
                trace_rows.append(frame)
            per_time = {window: conformal_intervals(pred, member, k, window, bundles)
                        for k, window in enumerate(TIMES)}
            for window, variants in per_time.items():
                for variant, by_set in variants.items():
                    for name, (lo, hi) in by_set.items():
                        y = sets[name]["target"]
                        covered = (y >= lo) & (y <= hi)
                        interval_rows.append({
                            "repeat": r, "fold": f, "member": member, "variant": variant, "time": window,
                            "set": name, "n": len(y), "coverage": float(covered.mean()),
                            "width": float(np.mean(hi - lo)),
                            "covered_by_group": json.dumps(_by_group(covered, groups[name][sets[name]["idx"]]))})
            y = pred.test["target"]
            lv = levels["test"][pred.test["idx"]]
            for variant in per_time[PRIMARY]:
                if not all(variant in per_time[w] for w in TIMES):
                    continue
                intervals = {w: per_time[w][variant]["test"] for w in TIMES}
                decided = C.sequential_decision_times(intervals, thresholds)
                for i in range(len(y)):
                    when = decided[i]
                    at = when if np.isfinite(when) else PRIMARY
                    k = TIMES.index(at)
                    lo, hi = intervals[at]
                    p = pred.test["mean"][k][i]
                    decision_rows.append({
                        "repeat": r, "fold": f, "member": member, "variant": variant,
                        "idx": int(pred.test["idx"][i]), "decision_time": when, "level": float(lv[i]),
                        "covered": bool(lo[i] <= y[i] <= hi[i]) if np.isfinite(when) else np.nan,
                        "call_positive": bool(p >= thresholds.theta_clinical) if np.isfinite(when) else np.nan,
                        "truth_positive": bool(lv[i] >= 1.0), "abs_margin_60": float(
                            abs(pred.test["mean"][0][i] - thresholds.theta_clinical)),
                        "half_width_60": float((intervals[PRIMARY][1][i] - intervals[PRIMARY][0][i]) / 2),
                        "theta": thresholds.theta_clinical, "w_max": thresholds.w_max})
    return {"traces": pd.concat(trace_rows, ignore_index=True) if trace_rows else pd.DataFrame(),
            "intervals": pd.DataFrame(interval_rows), "decisions": pd.DataFrame(decision_rows)}


def _by_group(covered: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    return {str(int(g)): float(covered[groups == g].mean()) for g in np.unique(groups)}


def _cal_targets_levels(dataset, config, r, f, choice, data, out):
    arrays = final_arrays(dataset, config, r, f, choice, 0, ["cal__"], out)
    idx = arrays["cal__idx"]
    return arrays["cal__target"], data["bundle"].concentration_level.numpy()[idx]


# --------------------------------------------------------------------------- #
#  Summaries and paired statistics                                             #
# --------------------------------------------------------------------------- #
def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def accuracy_tables(traces: pd.DataFrame, window: float = PRIMARY, set_name: str = "test") -> Dict[str, pd.DataFrame]:
    col = f"pred_{int(window)}"
    t = traces[traces["set"] == set_name]
    per_run = t.groupby(["repeat", "member"]).apply(
        lambda g: pd.Series({"rmse": rmse(g[col], g.target), "mae": float(np.mean(np.abs(g[col] - g.target))),
                             "n": len(g)}), include_groups=False).reset_index()
    per_group_run = t.groupby(["group", "repeat", "member"]).apply(
        lambda g: rmse(g[col], g.target), include_groups=False).rename("rmse").reset_index()
    per_level = t.groupby(["level", "member"]).apply(lambda g: rmse(g[col], g.target),
                                                     include_groups=False).rename("rmse").reset_index()
    return {"per_run": per_run, "per_group_run": per_group_run, "per_level": per_level}


def per_group_rmse(traces: pd.DataFrame, members: Sequence[str], window: float = PRIMARY,
                   repeats: Optional[Sequence[int]] = None) -> pd.Series:
    """Primary endpoint: per-group RMSE averaged over (repeat, member) runs."""
    t = traces[(traces["set"] == "test") & traces.member.isin(list(members))]
    if repeats is not None:
        t = t[t.repeat.isin(list(repeats))]
    col = f"pred_{int(window)}"
    per = t.groupby(["group", "repeat", "member"]).apply(lambda g: rmse(g[col], g.target), include_groups=False)
    return per.groupby("group").mean()


def per_group_coverage(intervals: pd.DataFrame, members: Sequence[str], variant: str = "SCP",
                       window: float = PRIMARY, repeats: Optional[Sequence[int]] = None) -> pd.Series:
    rows = intervals[(intervals.set == "test") & (intervals.variant == variant) & (intervals.time == window)
                     & intervals.member.isin(list(members))]
    if repeats is not None:
        rows = rows[rows.repeat.isin(list(repeats))]
    values: Dict[int, List[float]] = {}
    for blob in rows.covered_by_group:
        for group, cov in json.loads(blob).items():
            values.setdefault(int(group), []).append(cov)
    return pd.Series({g: float(np.mean(v)) for g, v in values.items()}).sort_index()


def paired_test(a: pd.Series, b: pd.Series, n_boot: int = 10_000, seed: int = 20261011) -> Dict:
    """Wilcoxon signed-rank (two-sided) + group-bootstrap CI of mean(a - b)."""
    from scipy.stats import wilcoxon

    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    diff = (joined.a - joined.b).to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    try:
        p = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = float("nan")
    return {"n_groups": int(len(diff)), "mean_diff": float(diff.mean()), "median_diff": float(np.median(diff)),
            "ci95_low": float(np.percentile(boots, 2.5)), "ci95_high": float(np.percentile(boots, 97.5)),
            "wilcoxon_p": p, "n_a_better": int(np.sum(diff < 0)), "n_b_better": int(np.sum(diff > 0))}


def holm(pvalues: Mapping[str, float]) -> Dict[str, float]:
    """Holm step-down adjusted p-values (NaN entries are left out)."""
    items = sorted(((k, v) for k, v in pvalues.items() if np.isfinite(v)), key=lambda kv: kv[1])
    m, running, adjusted = len(items), 0.0, {}
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    for key, value in pvalues.items():
        adjusted.setdefault(key, float("nan"))
    return adjusted


# --------------------------------------------------------------------------- #
#  Hook detection                                                              #
# --------------------------------------------------------------------------- #
HOOK_MIN_NG_ML = 1_000.0          # positives: C_f(0) >= 2 R0


def load_model(dataset: str, config: str, r: int, f: int, seed: int, out: Path = RESULTS):
    import families as F
    import torch

    saved = torch.load(out / dataset / config / "models" / f"r{r}_f{f}_s{seed}.pt", weights_only=False)
    model = F.BUILDERS[saved["family"]](saved["spec"], saved["hp"])
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    return model


def frontloading_score(bundle, noise_dn: float) -> np.ndarray:
    """(I(10)-I(0)) / max(I(60)-I(0), 3 sigma): ~0.2 for slow binding, ~1 for a hook."""
    t = bundle.t.numpy()
    y = bundle.I_obs.numpy()
    i10, i60 = int(np.argmin(np.abs(t - 10.0))), int(np.argmin(np.abs(t - 60.0)))
    return (y[:, i10] - y[:, 0]) / np.maximum(y[:, i60] - y[:, 0], 3.0 * noise_dn)


def hybrid_misfit_score(model, bundle) -> np.ndarray:
    """RMS standardised residual of the hybrid's reconstructed 0-60 s prefix."""
    import torch
    from interfaces import inputs_from_bundle

    inputs = inputs_from_bundle(bundle, PRIMARY)
    with torch.no_grad():
        _, pred = model.integrate(inputs, inputs.t, use_adjoint=False)
    residual = (pred.transpose(0, 1) - inputs.I_early) / model.encoder.I_noise
    return torch.sqrt(torch.mean(residual ** 2, dim=1)).numpy()


def _detector_metrics(cal: np.ndarray, positives: np.ndarray, negatives: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import roc_auc_score

    threshold = float(np.quantile(cal, 0.95))
    labels = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    scores = np.r_[positives, negatives]
    return {"auroc": float(roc_auc_score(labels, scores)), "threshold": threshold,
            "sensitivity": float(np.mean(positives > threshold)),
            "specificity": float(np.mean(negatives <= threshold))}


def hook_detection(dataset: str, config: str, repeats: Sequence[int] = (0,), out: Path = RESULTS,
                   hook=None, forecasts: Optional[List[dict]] = None) -> pd.DataFrame:
    """Detector metrics on hook-region traces for every final model.

    ``hook`` defaults to the dataset's own hook set; pass the conjugate hook set
    to score main-trained models on it.  Thresholds come from the fold's
    calibration groups only; negatives are the fold's clinical-range test traces.
    When ``forecasts`` is a list, per-trace 60 s forecasts on the hook set and the
    fold's calibration threshold theta are appended to it.
    """
    import datasets_registry as DR
    import evaluate as EV
    import features as FT
    import tuner as TU
    from interfaces import inputs_from_bundle

    data = DR.load(dataset)
    hook = data["external"]["hook"] if hook is None else hook
    positive_mask = hook.C_f0.numpy() >= HOOK_MIN_NG_ML
    hook_pos = TU.subset(hook, sorted(hook.groups()), "hook")
    rows = []
    for (r, f), choice in sorted(choices(dataset, config, out).items()):
        if r not in repeats:
            continue
        fold = EV.nested_folds(data["groups"])[(r, f)]
        train = TU.subset(data["bundle"], fold.train_groups, "train")
        cal = TU.subset(data["bundle"], fold.cal_groups, "cal")
        test = TU.subset(data["bundle"], fold.test_groups, "test")
        noise = float(FT.robust_noise(inputs_from_bundle(train, PRIMARY).I_early))
        detectors = {"kinetic_frontloading": lambda b, m=None: frontloading_score(b, noise)}
        theta = C.lock_thresholds(cal.true_I_900.numpy(), cal.concentration_level.numpy()).theta_clinical
        for seed in SEEDS:
            model = load_model(dataset, config, r, f, seed, out)
            scores = dict(detectors)
            if hasattr(model, "encoder") and hasattr(model, "integrate"):
                scores["hybrid_misfit"] = lambda b, m=model: hybrid_misfit_score(m, b)
            if getattr(model, "predict_sd", None) is not None and model.predict_sd(inputs_from_bundle(cal, PRIMARY)) is not None:
                scores["predictive_sd"] = lambda b, m=model: m.predict_sd(inputs_from_bundle(b, PRIMARY))
            for name, score in scores.items():
                try:
                    metrics = _detector_metrics(score(cal), score(hook_pos)[positive_mask], score(test))
                except Exception as exc:  # reported, never hidden
                    metrics = {"error": f"{type(exc).__name__}: {exc}"}
                rows.append({"config": config, "repeat": r, "fold": f, "seed": seed, "detector": name, **metrics})
            if forecasts is not None:
                try:
                    pred = model.predict(inputs_from_bundle(hook_pos, PRIMARY))
                except Exception as exc:
                    pred = np.full(len(hook_pos), np.nan)
                    print(f"hook forecast failed {config} r{r} f{f} s{seed}: {exc}", flush=True)
                for i in range(len(hook_pos)):
                    forecasts.append({"config": config, "repeat": r, "fold": f, "seed": seed,
                                      "C_f0_ng_ml": float(hook_pos.C_f0[i]), "target": float(hook_pos.true_I_900[i]),
                                      "pred_60": float(pred[i]), "theta": float(theta)})
    return pd.DataFrame(rows)


def hook_forecast_summary(scored: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Forecast error on hook-region traces and the high-dose false-negative rate.

    A hook trace is truly positive (C_f(0) >= 1,000 ng/mL); a forecast below the
    fold's calibration threshold theta would be called negative.
    """
    traces, decisions = scored["traces"], scored["decisions"]
    hook = traces[traces["set"] == "hook"]
    if hook.empty or decisions.empty:
        return pd.DataFrame()
    theta = decisions.groupby(["repeat", "fold"]).theta.first().rename("theta").reset_index()
    hook = hook.merge(theta, on=["repeat", "fold"])
    rows = []
    for (member, level), g in hook.groupby(["member", "level"]):
        rows.append({"member": member, "level": level, "n": len(g),
                     "true_mean": float(g.target.mean()), "pred_mean_60": float(g.pred_60.mean()),
                     "rmse_60": rmse(g.pred_60, g.target),
                     "false_negative_rate_60": float((g.pred_60 < g.theta).mean())})
    return pd.DataFrame(rows)
