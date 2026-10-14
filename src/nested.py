"""Parallel, resumable runner for nested grouped cross-validation.

Per (config, repeat, outer fold):

1. ``tune``      30 trials on inner fold 0 (seed 0); the best 10 by inner-fold-0
                 RMSE continue to inner folds 1 and 2 (successive halving).
                 The selected trial has the lowest mean RMSE over the 3 folds.
2. ``innerseed`` selected trial re-fit on the 3 inner folds with seeds 1–4.
3. ``final``     selected trial fit on all 12 training groups for E* epochs,
                 seeds 0–4; predictions for calibration, test and every external
                 set at each decision time.  Test groups are touched only here.

Each job persists ``<key>.json`` (scalars) and ``<key>.npz`` (arrays)
atomically and is reused only when its spec hash matches.  Workers are
single-threaded so results do not depend on machine load.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "nested"
SEEDS = (0, 1, 2, 3, 4)
REPEATS = (0, 1, 2)
N_OUTER = 5
N_INNER = 3
N_SURVIVORS = 10
DATAEFF_SIZES = (4, 8, 12, 16)
EXTRAPOLATION_CUTOFF_LEVEL = 2.0


@dataclass(frozen=True)
class Job:
    config: str
    kind: str          # tune | innerseed | final
    repeat: int
    fold: int
    trial: int
    inner: int         # -1 for final
    seed: int
    dataset: str = "main"

    @property
    def key(self) -> str:
        return (f"{self.dataset}/{self.config}/{self.kind}/"
                f"r{self.repeat}_f{self.fold}_t{self.trial:02d}_i{self.inner}_s{self.seed}")


def code_commit() -> str:
    """Commit of the source tree executing the jobs (frozen worktree per run)."""
    import subprocess

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def spec_hash(family: str, spec: Mapping[str, Any]) -> str:
    """Cache key: config spec plus the effective epoch budget and curriculum."""
    import families as F

    budget = (int(spec.get("max_epochs", F.EPOCH_BUDGET[family][0])),
              int(spec.get("patience", F.EPOCH_BUDGET[family][1])))
    payload = json.dumps({"family": family, "spec": spec, "budget": budget,
                          "prefixes": list(F.PREFIX_SCHEDULE)}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  Worker side                                                                 #
# --------------------------------------------------------------------------- #
_CACHE: Dict[str, Any] = {}


def _worker_init() -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import torch

    torch.set_num_threads(1)


def _dataset(name: str):
    if name not in _CACHE:
        import datasets_registry as DR

        _CACHE[name] = DR.load(name)
    return _CACHE[name]


def _atomic_json(payload: Mapping, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=float))
    os.replace(tmp, path)


def _atomic_npz(arrays: Mapping[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def predict_bundle(model, bundle, times: Sequence[float]) -> Dict[str, np.ndarray]:
    """Point forecasts (and SDs when available) at each decision time."""
    import families as F
    from interfaces import inputs_from_bundle

    mean, sd = [], []
    for window in times:
        inputs = inputs_from_bundle(bundle, window)
        mean.append(F.predict(model, inputs))
        scale = F.predict_scale(model, inputs)
        if scale is not None:
            sd.append(scale)
    out = {"mean": np.stack(mean), "idx": bundle.idx.numpy(), "target": bundle.true_I_900.numpy()}
    if sd:
        out["sd"] = np.stack(sd)
    return out


def run_job(job: Job, family: str, spec: Mapping[str, Any], hp: Mapping[str, float],
            epochs: Optional[int], out_root: str) -> Dict[str, Any]:
    """Execute one fit in a worker and persist its outputs."""
    import torch

    import evaluate as EV
    import families as F
    import tuner as TU

    out = Path(out_root)
    data = _dataset(job.dataset)
    fold = EV.nested_folds(data["groups"], repeats=REPEATS, n_outer=N_OUTER)[(job.repeat, job.fold)]
    EV.assert_disjoint_roles(fold)
    train = TU.subset(data["bundle"], fold.train_groups, "train")
    started = time.time()
    arrays: Dict[str, np.ndarray] = {}
    inference_seconds, n_inference = float("nan"), 0
    if job.kind in ("tune", "innerseed"):
        TU.check_inner_folds(train, fold.inner_folds)
        inner_train, inner_val = fold.inner_folds[job.inner]
        validation = TU.subset(train, inner_val, "inner_val")
        result = F.fit(family, spec, TU.subset(train, inner_train, "inner_train"), validation, hp, job.seed)
        arrays.update({f"oof__{k}": v for k, v in predict_bundle(result.model, validation, F.DECISION_TIMES).items()})
    elif job.kind in ("dataeff", "extrap"):
        # Fold's selected hp and E*; never tuned on test.
        if job.kind == "dataeff":
            pool_groups = [g for _, block in fold.inner_folds for g in block] + list(fold.cal_groups)
            fit_train = TU.subset(data["bundle"], pool_groups[:job.trial], f"pool{job.trial}")
        else:
            fit_train = TU.subset_levels(train, max_level=EXTRAPOLATION_CUTOFF_LEVEL, name="levels<=cutoff")
        result = F.fit(family, spec, fit_train, None, hp, job.seed, epochs=epochs)
        sets = {"test": TU.subset(data["bundle"], fold.test_groups, "test")}
        if job.kind == "extrap" and "highconc" in data["external"]:
            sets["highconc"] = data["external"]["highconc"]
        for name, bundle in sets.items():
            for key, value in predict_bundle(result.model, bundle, F.DECISION_TIMES).items():
                arrays[f"{name}__{key}"] = value
        arrays["fit_groups"] = np.array(sorted(fit_train.groups()))
        arrays["fit_n_traces"] = np.array(len(fit_train))
    elif job.kind == "final":
        result = F.fit(family, spec, train, None, hp, job.seed, epochs=epochs)
        sets = {"cal": TU.subset(data["bundle"], fold.cal_groups, "cal"),
                "test": TU.subset(data["bundle"], fold.test_groups, "test"),
                "train": train}
        sets.update(data["external"])
        inference_started = time.time()
        for name, bundle in sets.items():
            for key, value in predict_bundle(result.model, bundle, F.DECISION_TIMES).items():
                arrays[f"{name}__{key}"] = value
        inference_seconds = time.time() - inference_started
        n_inference = int(sum(len(b) for b in sets.values())) * len(F.DECISION_TIMES)
        model_dir = out / job.dataset / job.config / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": result.model.state_dict(), "hp": dict(hp), "spec": dict(spec),
                    "family": family}, model_dir / f"r{job.repeat}_f{job.fold}_s{job.seed}.pt")
    else:
        raise ValueError(job.kind)
    payload = {
        "job": asdict(job), "family": family, "spec_hash": spec_hash(family, spec), "hp": dict(hp),
        "best_val_rmse": float(result.best_val_rmse), "best_epoch": int(result.best_epoch),
        "epochs_run": int(result.epochs_run), "train_seconds": float(result.train_seconds),
        "wall_seconds": time.time() - started, "inference_seconds": inference_seconds,
        "n_inference_forecasts": n_inference, "fit_capped": bool(getattr(result, "capped", False)),
        "final_epochs": epochs, "code_commit": _CACHE.setdefault("commit", code_commit()),
        # Written last (after the NPZ, atomically): a job is complete iff this JSON exists.
        "complete": True,
    }
    base = out / job.key
    _atomic_npz(arrays, base.with_name(base.name + ".npz"))
    _atomic_json(payload, base.with_name(base.name + ".json"))
    return payload


# --------------------------------------------------------------------------- #
#  Orchestrator                                                                #
# --------------------------------------------------------------------------- #
def load_cached(job: Job, family: str, spec: Mapping[str, Any], out: Path) -> Optional[Dict[str, Any]]:
    path = out / (job.key + ".json")
    if not path.exists() or not (out / (job.key + ".npz")).exists():
        return None
    payload = json.loads(path.read_text())
    if payload.get("complete") is False:      # older records lack the flag; their JSON was atomic
        return None
    return payload if payload.get("spec_hash") == spec_hash(family, spec) else None


def choice_path(out: Path, dataset: str, config: str, repeat: int, fold: int) -> Path:
    return out / dataset / config / "choice" / f"r{repeat}_f{fold}.json"


class _Group:
    """Tuning state for one (config, repeat, fold)."""

    def __init__(self, config: str, family: str, spec: Dict[str, Any], repeat: int, fold: int,
                 points: List[Dict[str, float]]):
        self.config, self.family, self.spec = config, family, spec
        self.repeat, self.fold, self.points = repeat, fold, points
        self.results: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.survivors: Optional[List[int]] = None
        self.spent = 0.0
        self.capped = False
        self.done = False


def run(configs: Sequence[str], workers: int, *, dataset: str = "main",
        repeats: Sequence[int] = REPEATS, folds: Sequence[int] = tuple(range(N_OUTER)),
        out: Path = RESULTS, n_trials: Optional[int] = None) -> None:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import configs as CFG
    import tuner as TU

    n_trials = TU.N_TRIALS if n_trials is None else int(n_trials)
    n_survivors = min(N_SURVIVORS, n_trials)
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)
    pending: Dict[Future, Job] = {}
    events: Deque[Tuple[Job, Dict[str, Any]]] = deque()
    groups: Dict[Tuple[str, int, int], _Group] = {}
    specs: Dict[str, Tuple[str, Dict[str, Any]]] = {c: CFG.get(c) for c in configs}
    started, new_fits = time.time(), 0

    def submit(job: Job, hp: Mapping[str, float], epochs: Optional[int]) -> None:
        family, spec = specs[job.config]
        cached = load_cached(job, family, spec, out)
        if cached is not None:
            events.append((job, cached))
            return
        pending[pool.submit(run_job, job, family, dict(spec), dict(hp), epochs, str(out))] = job

    def stage_two(config: str, repeat: int, fold: int, choice: Mapping[str, Any]) -> None:
        # Reused selections have no seed-0 tuning fits of their own.
        inner_seeds = SEEDS[1:] if choice.get("source", "tuned") == "tuned" else SEEDS
        for inner in range(N_INNER):
            for seed in inner_seeds:
                submit(Job(config, "innerseed", repeat, fold, choice["best_trial"], inner, seed, dataset),
                       choice["hp"], None)
        for seed in SEEDS:
            submit(Job(config, "final", repeat, fold, choice["best_trial"], -1, seed, dataset),
                   choice["hp"], choice["final_epochs"])

    def write_choice(group: _Group, best: int, scores: Mapping[int, List[float]], epochs: int,
                     source: str) -> Dict[str, Any]:
        choice = {
            "config": group.config, "family": group.family,
            "spec_hash": spec_hash(group.family, group.spec), "repeat": group.repeat,
            "fold": group.fold, "best_trial": best, "hp": group.points[best] if group.points else {},
            "final_epochs": epochs, "best_score": float(np.mean(scores[best])) if scores else float("nan"),
            "n_trials_run": len({t for t, _ in group.results}), "survivors": group.survivors,
            "tuning_seconds": group.spent, "time_capped": group.capped, "source": source,
            "trial_scores": {str(t): v for t, v in sorted(scores.items())},
            "code_commit": code_commit(),
        }
        _atomic_json(choice, choice_path(out, dataset, group.config, group.repeat, group.fold))
        return choice

    def advance(group: _Group) -> None:
        if group.done:
            return
        in_flight = any(j.kind == "tune" and (j.config, j.repeat, j.fold) == (group.config, group.repeat, group.fold)
                        for j in pending.values())
        fold0 = {t: p for (t, i), p in group.results.items() if i == 0}
        expected = len(group.points)
        if group.survivors is None:
            if in_flight or (len(fold0) < expected and not group.capped):
                return
            ranked = sorted(fold0, key=lambda t: (fold0[t]["best_val_rmse"]
                                                  if np.isfinite(fold0[t]["best_val_rmse"]) else np.inf, t))
            group.survivors = sorted(ranked[:n_survivors])
            for trial in group.survivors:
                for inner in range(1, N_INNER):
                    submit(Job(group.config, "tune", group.repeat, group.fold, trial, inner, 0, dataset),
                           group.points[trial], None)
            return
        complete = [t for t in group.survivors if all((t, i) in group.results for i in range(N_INNER))]
        if in_flight or len(complete) < len(group.survivors):
            return
        scores = {t: [group.results[(t, i)]["best_val_rmse"] for i in range(N_INNER)] for t in complete}
        best = TU.choose(scores)
        epochs = TU.final_epochs([group.results[(best, i)]["best_epoch"] for i in range(N_INNER)])
        choice = write_choice(group, best, scores, epochs, "tuned")
        group.done = True
        stage_two(group.config, group.repeat, group.fold, choice)

    # Seed the work queue.
    for config in configs:
        family, spec = specs[config]
        for repeat in repeats:
            for fold in folds:
                path = choice_path(out, dataset, config, repeat, fold)
                if path.exists():
                    choice = json.loads(path.read_text())
                    if choice.get("spec_hash") == spec_hash(family, spec):
                        stage_two(config, repeat, fold, choice)
                        continue
                    path.unlink()
                if "reuse_tuning" in spec:
                    source = choice_path(out, dataset, spec["reuse_tuning"], repeat, fold)
                    if not source.exists():
                        raise RuntimeError(f"{config}: tuning source {source} is missing")
                    reused = json.loads(source.read_text())
                    group = _Group(config, family, spec, repeat, fold, [reused["hp"]])
                    choice = write_choice(group, 0, {}, int(reused["final_epochs"]),
                                          f"reused from {spec['reuse_tuning']}")
                    stage_two(config, repeat, fold, choice)
                    continue
                points = TU.trials(family, spec, TU.tuning_seed(repeat, fold), n_trials)
                group = _Group(config, family, spec, repeat, fold, points)
                groups[(config, repeat, fold)] = group
                for trial, hp in enumerate(points):
                    submit(Job(config, "tune", repeat, fold, trial, 0, 0, dataset), hp, None)

    def drain_events() -> None:
        touched = set()
        while events:
            job, payload = events.popleft()
            if job.kind != "tune":
                continue
            group = groups.get((job.config, job.repeat, job.fold))
            if group is None:
                continue
            group.results[(job.trial, job.inner)] = payload
            group.spent += float(payload.get("train_seconds", 0.0))
            if group.spent > TU.TUNING_TIME_CAP_S and not group.capped:
                group.capped = True
                for future, other in list(pending.items()):
                    if (other.kind == "tune" and (other.config, other.repeat, other.fold) == (job.config, job.repeat, job.fold)
                            and future.cancel()):
                        pending.pop(future)
            touched.add((job.config, job.repeat, job.fold))
        for key in touched:
            advance(groups[key])

    drain_events()
    for group in groups.values():
        advance(group)
    drain_events()
    while pending or events:
        drain_events()
        if not pending:
            continue
        finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for future in finished:
            job = pending.pop(future)
            try:
                payload = future.result()
            except BrokenProcessPool:
                pool.shutdown(cancel_futures=True)
                raise
            except Exception as exc:  # fit failures are recorded, never hidden
                failure = {"job": asdict(job), "error": f"{type(exc).__name__}: {exc}"}
                _atomic_json(failure, out / "failures" / (job.key.replace("/", "__") + ".json"))
                print(f"FAILED {job.key}: {failure['error']}", flush=True)
                payload = {"best_val_rmse": float("nan"), "best_epoch": 0, "train_seconds": 0.0, "failed": True}
            new_fits += 1
            events.append((job, payload))
            if new_fits % 50 == 0:
                print(f"[{time.time() - started:7.0f}s] {new_fits} fits done, {len(pending)} pending", flush=True)
    pool.shutdown()
    print(f"run complete in {time.time() - started:.0f}s ({new_fits} new fits)", flush=True)


def run_secondary(configs: Sequence[str], workers: int, *, dataset: str = "main",
                  repeats: Sequence[int] = (0,), folds: Sequence[int] = tuple(range(N_OUTER)),
                  out: Path = RESULTS, kinds: Sequence[str] = ("dataeff", "extrap")) -> None:
    """Data-efficiency and extrapolation fits from each fold's existing selection."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import configs as CFG

    pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)
    pending: Dict[Future, Job] = {}
    started = time.time()
    for config in configs:
        family, spec = CFG.get(config)
        for repeat in repeats:
            for fold in folds:
                path = choice_path(out, dataset, config, repeat, fold)
                if not path.exists():
                    raise RuntimeError(f"{config} r{repeat} f{fold}: no selection to reuse")
                choice = json.loads(path.read_text())
                jobs = []
                if "dataeff" in kinds:
                    jobs += [Job(config, "dataeff", repeat, fold, n, -1, seed, dataset)
                             for n in DATAEFF_SIZES for seed in SEEDS]
                if "extrap" in kinds:
                    jobs += [Job(config, "extrap", repeat, fold, 0, -1, seed, dataset) for seed in SEEDS]
                for job in jobs:
                    if load_cached(job, family, spec, out) is None:
                        future = pool.submit(run_job, job, family, dict(spec), dict(choice["hp"]),
                                             int(choice["final_epochs"]), str(out))
                        pending[future] = job
    done = 0
    while pending:
        finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for future in finished:
            job = pending.pop(future)
            try:
                future.result()
            except BrokenProcessPool:
                pool.shutdown(cancel_futures=True)
                raise
            except Exception as exc:
                failure = {"job": asdict(job), "error": f"{type(exc).__name__}: {exc}"}
                _atomic_json(failure, out / "failures" / (job.key.replace("/", "__") + ".json"))
                print(f"FAILED {job.key}: {failure['error']}", flush=True)
            done += 1
            if done % 25 == 0:
                print(f"[{time.time() - started:7.0f}s] {done} secondary fits done, {len(pending)} pending", flush=True)
    pool.shutdown()
    print(f"secondary complete in {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dataset", default="main")
    parser.add_argument("--repeats", type=int, nargs="+", default=list(REPEATS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_OUTER)))
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--secondary", nargs="*", default=None,
                        help="run data-efficiency/extrapolation fits (dataeff, extrap) instead of tuning")
    args = parser.parse_args()
    if args.secondary is not None:
        run_secondary(args.configs, args.workers, dataset=args.dataset, repeats=args.repeats,
                      folds=args.folds, out=args.out, kinds=args.secondary or ("dataeff", "extrap"))
        return
    run(args.configs, args.workers, dataset=args.dataset, repeats=args.repeats,
        folds=args.folds, out=args.out, n_trials=args.trials)


if __name__ == "__main__":
    main()
