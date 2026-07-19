"""
operator_residual.py
====================
STRETCH [1] — is the gray-box's neural residual ARCHITECTURE the thing holding it
back? The committed residual is a 3-layer Tanh MLP. This module swaps in two
operator-learning blocks in its place and runs a controlled comparison:
endpoint RMSE (in-distribution) and conformal coverage under shift.

WHAT IS HELD FIXED (this is the whole point)
    Everything except the residual block. Same frozen kinetics, same optics
    init, same operating-range-matched normalization, same residual_scale, same
    optimizer / LR schedule / early stopping, same splits, same seeds. Both arms
    call `train.train` -- the identical loop -- through its `core_factory` hook.
    The residual is swapped by replacing `core.residual` with another
    `nn.Module` of the same signature, so the ODE, the measurement model and the
    trainer are untouched. If the numbers move, the architecture moved them.

    The residual still corrects ONLY the chemistry channels (out_dim = 2 ->
    dC_f, dC_b). Transport (dL) and the optics are never touched, and the frozen
    kinetics stay frozen. Both are asserted at runtime in [6], not just claimed.

WHY NOT A LIBRARY FNO (measured, not assumed)
    `pip install neuraloperator` (2.0.0) works fine. The block does not fit, for
    a structural reason worth writing down:

    A neural residual inside a UDE is evaluated POINTWISE. torchdiffeq calls
    f(t, z) at ONE adaptively-chosen time, with z of shape [B, 3]. There is no
    grid axis. An FNO's entire content is a spectral convolution -- an FFT along
    a discretized axis, a learned multiply on the low modes, an inverse FFT --
    so it needs a function sampled on a grid.

    Feed it the only axis available, length 1, and it runs but degenerates:
        >>> torch.fft.rfft(torch.randn(1, 5, 1), dim=-1).shape
        torch.Size([1, 5, 1])
    One mode, the DC component. Modes 1..k-1 of `n_modes=(k,)` have no data to
    act on, so the spectral convolution collapses to a pointwise channel mix --
    an MLP with extra machinery.

    The tempting fix is to hand it the BATCH axis as the spatial axis. Measured
    consequence: swapping traces 0 and 1 in a batch changes trace 2's output.
    That makes one strip's dC_b/dt depend on the other strips being run
    alongside it -- physically wrong, and it makes a prediction depend on the
    composition of the batch it happened to be evaluated in.

    So the library FNO is not usable here without abandoning the UDE structure
    (a trajectory-level FNO would replace the ODE rather than correct it, which
    gives up the continuous adjoint and the physics guarantees together). What
    DOES survive pointwise evaluation is FNO's underlying idea -- parameterize
    the operator in a SPECTRAL BASIS -- and DeepONet, which is pointwise by
    construction. Those are the two blocks implemented here. `neuraloperator`
    was uninstalled afterwards and is deliberately NOT in requirements.txt.

THE TWO BLOCKS
    "fourier"  — random Fourier features (Tancik et al. 2020) lift the five
                 normalized inputs into sin/cos of a fixed random projection,
                 then a small MLP acts on the lifted coordinates. This is the
                 spectral-basis idea in the form that survives pointwise
                 evaluation: a fixed truncated set of modes over (state, time),
                 with the learned weights on top.
    "deeponet" — Lu et al. 2021, and it fits this slot exactly. A DeepONet
                 factorizes an operator into branch(context) . trunk(query).
                 Here the context is the per-strip environment (T, RH), which is
                 CONSTANT along a trajectory, and the query is the point being
                 evaluated (C_f, C_b, t). That is precisely the structure the
                 residual sees, so no reinterpretation is needed.

FAIRNESS: CAPACITY AND INFORMATION
    Both blocks are capacity-matched to the MLP's trainable parameter count by
    searching the hidden width (`_match_width`), the same discipline
    tcn_baseline.py used to match the gray-box. And both consume the IDENTICAL
    normalized 5-vector the MLP gets -- "deeponet" only chooses to route
    (T, RH) and (C_f, C_b, t) to different sub-networks. No arm sees information
    another does not.

    Caveat that cuts against the challengers: `residual_scale = 8e-4` and the
    learning rates in TrainConfig were tuned for the MLP. Holding them fixed is
    what makes the comparison controlled, but it means a challenger is judged in
    a protocol chosen for the incumbent, and a tuned challenger could do better.

WHAT IT FOUND (3 seeds, synthetic; full numbers in results/metrics.md)
    THE RANKING FLIPS ACROSS THE DISTRIBUTION BOUNDARY, and neither axis alone is
    the answer:

        arch      in-dist    shifted mean    cov drop   train s
        mlp         3.004           9.069       0.077       156
        fourier     6.050           4.027       0.197       260
        deeponet    3.908           8.834       0.382       458

    * On the TRAINING distribution the incumbent MLP wins; no operator block beat
      it. "fourier" is clearly worse (disjoint seed ranges); "deeponet" is worse
      on the mean but its seed range OVERLAPS the MLP's, so 3 seeds do not
      separate them and it would be wrong to rank those two.
    * On the GENERATOR-SHIFTED conditions "fourier" wins by 2.3x (4.027 vs 9.069
      DN mean). Reporting only in-distribution RMSE -- which is what this module
      did first -- would have concluded "no operator block beat the MLP" and
      buried that.
    * COVERAGE tells a third story: the MLP retains coverage best (drop 0.077 vs
      0.197 and 0.382). Better point accuracy under shift did not buy better
      interval validity, because each arm's SCP quantile is calibrated where it
      is accurate, so a sharper model gets narrower intervals that then degrade
      faster.
    * Capacity is matched to within 1%, so the 156 -> 458 s wall-time spread is
      not a size effect: a rougher residual makes the vector field stiffer and
      the adaptive solver takes more steps. In a UDE, expressiveness is paid for
      in solve time rather than parameters.
    * The "fourier" headline is also partly an unlucky default: bandwidth moves
      that arm by 58% and sigma=1.0 (the reported value) was the WORST of four
      tested. See [3b].

HONEST SCOPE
    All data is SYNTHETIC, and the mismatch the residual is learning to correct
    is one this project INJECTED (synthetic.py's cooperative + hook + temp
    terms). A residual that fits it well has recovered a perturbation we planted;
    it has not been shown to recover real strip chemistry. Results are reported
    over 3 seeds with the spread shown, because a single-seed architecture
    comparison on 60 test traces is noise.

Run:  python src/operator_residual.py            (uses cached runs if present)
      python src/operator_residual.py --retrain  (forces a full retrain)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import conformal as C  # noqa: E402
import dataset as D  # noqa: E402
import evaluate as E  # noqa: E402
import train as T  # noqa: E402
from mechanistic_ode import MechanisticODE  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RUNS_JSON = RESULTS_DIR / "operator_residual_runs.json"

ARCHES: Tuple[str, ...] = ("mlp", "fourier", "deeponet")
SEEDS: Tuple[int, ...] = (0, 1, 2)
TARGET_DELTA = C.TARGET_DELTA

# Palette reused from evaluate.py so every figure in the project reads as one
# system. Architectures are categorical identity -> fixed slot order.
ARCH_COLORS: Dict[str, str] = {"mlp": "#2a78d6", "fourier": "#008300",
                               "deeponet": "#e87ba4"}
ARCH_MARKERS: Dict[str, str] = {"mlp": "o", "fourier": "s", "deeponet": "^"}
INK_PRIMARY, INK_MUTED = "#0b0b0b", "#898781"
GRID, SURFACE, BASELINE = "#e1e0d9", "#fcfcfb", "#c3c2b7"


# =========================================================================== #
#  Part 1 — RESIDUAL BLOCKS                                                    #
# =========================================================================== #
class FourierFeatures(nn.Module):
    """Random Fourier features: x -> [sin(2*pi*B x), cos(2*pi*B x)].

    B is a FIXED Gaussian projection held in a buffer, not a parameter, so it
    travels with the checkpoint (reproducibility) and costs no trainable
    capacity. `sigma` sets the bandwidth: it is the standard deviation of B, so
    it controls how high the represented frequencies go.

    sigma is deliberately modest (1.0). The inputs are already normalized to
    unit scale by the operating-range-matched normalization, so sigma ~ 1 spans
    roughly one cycle across the operating range. Pushing it higher buys sharper
    in-distribution fits and hurts exactly what this project measures: a
    high-frequency basis oscillates wildly once a shifted trace leaves the range
    the features were chosen for, which shows up as an OOD coverage loss.
    """

    def __init__(self, in_dim: int, n_freq: int, sigma: float = 1.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(n_freq, in_dim, generator=g) * float(sigma)
        self.register_buffer("B", B)
        self.out_dim = 2 * n_freq

    def forward(self, x: Tensor) -> Tensor:
        proj = 2.0 * math.pi * (x @ self.B.t())          # [..., n_freq]
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class SpectralResidual(nn.Module):
    """FNO's spectral-basis idea, in the form that survives pointwise evaluation.

    Lift all five normalized inputs into a fixed truncated Fourier basis, then
    learn a small MLP on the lifted coordinates. The learned weights act on
    spectral coordinates rather than raw ones, which is the part of an FNO that
    does not need a grid.

    NOTE the lift REPLACES the raw coordinates rather than augmenting them, which
    is the standard random-Fourier-feature construction and is also this block's
    main liability here: the correction it has to represent is smooth and roughly
    monotone in C_b, and at large sigma the network has to rebuild something
    near-linear out of oscillations. Small sigma is the regime where sin(2*pi*s*x)
    ~ 2*pi*s*x recovers near-linear features, so the bandwidth sweep in [3b] is
    also a test of this specific weakness, not just a hyperparameter scan.

    Output head is registered LAST so train._zero_residual_output finds it and
    the model starts as pure physics (asserted in [2]).
    """

    def __init__(self, in_dim: int = 5, out_dim: int = 2, hidden: int = 48,
                 n_freq: int = 16, sigma: float = 1.0, seed: int = 0):
        super().__init__()
        self.lift = FourierFeatures(in_dim, n_freq, sigma, seed)
        self.body = nn.Sequential(
            nn.Linear(self.lift.out_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.body(self.lift(x)))


class DeepONetResidual(nn.Module):
    """DeepONet (Lu et al. 2021) as the residual: branch(context) . trunk(query).

    The split is not a modelling choice, it is what the inputs already are:

        branch <- (T_ambient, RH)   per-strip environment, CONSTANT along a
                                    trajectory -- the "input function" that
                                    parameterizes which operator applies.
        trunk  <- (C_f, C_b, t)     the point being evaluated -- the query
                                    coordinate the operator is evaluated at.

    Output is the elementwise product of the two p-dimensional embeddings,
    linearly mapped to the two chemistry channels. That is the standard
    multi-output DeepONet, and it means the environment selects a combination of
    p learned basis functions over state-time space rather than being just two
    more input features to an MLP -- which is the entire hypothesis being tested.

    The trunk gets Fourier features for the same reason "fourier" does; the
    branch does not, since two environmental scalars need no spectral lifting.

    Input is the SAME normalized 5-vector the MLP receives; this block only
    routes the columns differently. `trunk_cols` / `branch_cols` index it.
    """

    trunk_cols: Tuple[int, ...] = (0, 1, 2)          # C_f, C_b, t
    branch_cols: Tuple[int, ...] = (3, 4)            # T_ambient, RH

    def __init__(self, in_dim: int = 5, out_dim: int = 2, hidden: int = 48,
                 p: int = 32, n_freq: int = 12, sigma: float = 1.0,
                 branch_hidden: int = 16, seed: int = 0):
        super().__init__()
        assert in_dim == 5, "this block reads the project's 5-vector residual input"
        self.lift = FourierFeatures(len(self.trunk_cols), n_freq, sigma, seed)
        self.trunk = nn.Sequential(
            nn.Linear(self.lift.out_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, p),
        )
        self.branch = nn.Sequential(
            nn.Linear(len(self.branch_cols), branch_hidden), nn.Tanh(),
            nn.Linear(branch_hidden, p),
        )
        self.head = nn.Linear(p, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        q = self.trunk(self.lift(x[..., list(self.trunk_cols)]))
        b = self.branch(x[..., list(self.branch_cols)])
        return self.head(q * b)


# --------------------------------------------------------------------------- #
#  Capacity matching                                                          #
# --------------------------------------------------------------------------- #
def n_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def mlp_residual_params() -> int:
    """Trainable parameter count of the COMMITTED MLP residual.

    Read off a freshly built identifiable core rather than hardcoded, so the
    capacity target tracks priors.py / ODEConfig if either changes.
    """
    return n_trainable(MechanisticODE.identifiable().residual)


def _match_width(build: Callable[[int], nn.Module], target: int,
                 lo: int = 4, hi: int = 160) -> Tuple[int, int]:
    """Hidden width whose trainable count lands closest to `target`.

    Capacity matching is what keeps "the operator block is better" from
    collapsing into "the operator block is bigger" -- the same discipline
    tcn_baseline.py applied to match the gray-box to +7 parameters.
    """
    best: Optional[Tuple[int, int, int]] = None
    for w in range(lo, hi + 1):
        n = n_trainable(build(w))
        gap = abs(n - target)
        if best is None or gap < best[0]:
            best = (gap, w, n)
    assert best is not None
    return best[1], best[2]


DEFAULT_SIGMA = 1.0          # Fourier-feature bandwidth; see [3b] for sensitivity

#  Bandwidths swept in [3b]. sigma=0.125 was ATTEMPTED AND ABANDONED: a single
#  run had not finished one training after >2 h, against 232-452 s for every
#  value below. That is not a hang to route around, it is the stiffness result
#  showing up at the extreme -- at very small sigma the sin/cos features become
#  small and near-degenerate (cos ~ 1 for every input), the optimizer compensates
#  with large weights, and large weights in the vector field are exactly what
#  makes the adaptive solver grind. Note the wall times below are NOT monotone in
#  sigma: 0.25 is the slowest of the completed set, so the cost rises as the
#  basis degenerates, not as it gets rougher.
PROBE_SIGMAS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)


def build_residual(arch: str, target_params: Optional[int] = None,
                   seed: int = 0, sigma: float = DEFAULT_SIGMA) -> nn.Module:
    """Build a capacity-matched residual block for `arch`.

    `sigma` is the Fourier-feature bandwidth and is ignored by "mlp". It is the
    one genuinely free hyperparameter the operator blocks introduce, so the
    self-test sweeps it rather than reporting a single value as if the
    architecture and the bandwidth were the same claim.
    """
    target = target_params if target_params is not None else mlp_residual_params()
    if arch == "mlp":
        return MechanisticODE.identifiable().residual
    if arch == "fourier":
        w, _ = _match_width(
            lambda h: SpectralResidual(hidden=h, seed=seed, sigma=sigma), target)
        return SpectralResidual(hidden=w, seed=seed, sigma=sigma)
    if arch == "deeponet":
        w, _ = _match_width(
            lambda h: DeepONetResidual(hidden=h, seed=seed, sigma=sigma), target)
        return DeepONetResidual(hidden=w, seed=seed, sigma=sigma)
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHES}")


# =========================================================================== #
#  Part 2 — CORE FACTORY (the only thing that differs between arms)            #
# =========================================================================== #
def make_core_factory(arch: str, seed: int = 0,
                      sigma: float = DEFAULT_SIGMA) -> Callable[[], MechanisticODE]:
    """Return a zero-arg builder for an identifiable core with `arch`'s residual.

    `MechanisticODE.identifiable()` is called unchanged -- so the kinetics are
    created FROZEN at the priors.py values, exactly as in the committed path --
    and only the `residual` attribute is replaced. The normalization buffers,
    the vector field, the measurement model and the trainer never learn that
    anything changed, because the replacement has the same call signature
    ([..., 5] -> [..., 2]).
    """
    def factory() -> MechanisticODE:
        core = MechanisticODE.identifiable()
        if arch != "mlp":
            core.residual = build_residual(arch, seed=seed, sigma=sigma)
        return core
    return factory


# =========================================================================== #
#  Part 3 — TRAIN + CHECKPOINT                                                 #
# =========================================================================== #
def ckpt_path(arch: str, seed: int, suffix: str = "") -> Path:
    """Checkpoint path for one arm. `suffix` separates throwaway probe runs from
    the sweep's deliverable checkpoints -- without it a probe at the same
    (arch, seed) would overwrite, and then delete, the real one."""
    return CKPT_DIR / f"graybox_{arch}_s{seed}{suffix}.pt"


def train_arch(arch: str, seed: int, train_b, cal_b,
               epochs: Optional[int] = None,
               sigma: float = DEFAULT_SIGMA) -> Dict:
    """Train one arm. Every knob except the residual block comes from the
    committed TrainConfig defaults, so the arms differ in architecture alone."""
    cfg = T.TrainConfig(seed=seed, tag=f"graybox_{arch}")
    if epochs is not None:
        cfg.epochs = epochs
    factory = make_core_factory(arch, seed=seed, sigma=sigma)
    t0 = time.time()
    res = T.train(train_b, cal_b, cfg, core_factory=factory)
    res["wall_s"] = time.time() - t0
    res["arch"], res["seed"], res["sigma"] = arch, seed, sigma
    return res


def save_arch_checkpoint(res: Dict, cal_b, suffix: str = "") -> Path:
    """Save with the arch tag recorded, so the checkpoint can rebuild its own
    core. A checkpoint that cannot say which architecture produced it is a
    KeyError waiting to happen (this repo already has four of those)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    arch, seed, cfg = res["arch"], res["seed"], res["cfg"]
    sigma = res.get("sigma", DEFAULT_SIGMA)
    path = ckpt_path(arch, seed, suffix)
    model, meas = T.build_from_state(
        res["best_state"], cfg.residual_scale,
        core_factory=make_core_factory(arch, seed, sigma))
    _, _, cal_pred = T.eval_loss(model, meas, cal_b, cfg)
    torch.save({"arch": arch, "seed": seed, "sigma": sigma,
                "model": res["best_state"]["model"], "meas": res["best_state"]["meas"],
                "cfg": cfg.__dict__, "cal_pred_ref": cal_pred,
                "best_cal": res["best_cal"], "best_epoch": res["best_epoch"]}, path)
    return path


def load_arch_checkpoint(path: Path):
    """Rebuild (model, meas, cfg) for a checkpoint written by this module.

    The architecture AND its Fourier bandwidth are read from the checkpoint: the
    fixed random projection is a buffer, so rebuilding with a different sigma
    would silently load weights trained against a different basis.
    """
    ckpt = torch.load(path, weights_only=False)
    arch, seed = ckpt["arch"], ckpt.get("seed", 0)
    sigma = ckpt.get("sigma", DEFAULT_SIGMA)
    cfg = T.TrainConfig(**ckpt["cfg"])
    model, meas = T.build_from_state({"model": ckpt["model"], "meas": ckpt["meas"]},
                                     cfg.residual_scale,
                                     core_factory=make_core_factory(arch, seed, sigma))
    return model, meas, cfg, ckpt


def predictor_for(model, meas, cfg, name: str) -> E.Predictor:
    """Wrap a trained arm in evaluate.py's model-agnostic Predictor interface."""
    def _predict(bundle):
        return C.predict_equilibrium(model, meas, bundle, cfg)
    return E.Predictor(name=name, predict=E._memoize_by_bundle(_predict))


# =========================================================================== #
#  Part 4 — EVALUATION (endpoint RMSE + coverage under shift)                  #
# =========================================================================== #
def rmse(pred, true) -> float:
    p, t = C._asnp(pred), C._asnp(true)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(pred, true) -> float:
    p, t = C._asnp(pred), C._asnp(true)
    return float(np.mean(np.abs(p - t)))


def evaluate_arm(pred_fn: Callable, sets: "E.EvalSets", test_b) -> Dict:
    """Endpoint accuracy in-distribution + SCP coverage on each shift condition.

    IN-DISTRIBUTION means the traces.pt held-out test split: same generator as
    training, unseen days and lots. The clean/mild/strong sets come from
    synthetic.generate at a different revision, so they are ALREADY shifted
    relative to the training data before any T/RH perturbation is applied --
    see the note in the report body.

    The conformal layer is calibrated per-arm on the matched calibration split,
    which is the correct comparison: each model gets the interval width its own
    calibration residuals earn it.
    """
    pred_id, true_id = pred_fn(test_b)
    out: Dict = {"rmse_id": rmse(pred_id, true_id), "mae_id": mae(pred_id, true_id),
                 "n_id": int(np.size(true_id)), "conditions": {}}

    ctx = C.build_context(pred_fn, sets.cal_bundle, train_bundle=sets.train_bundle,
                          delta=TARGET_DELTA)
    scp = C.SplitConformal(TARGET_DELTA).fit(ctx)
    out["q"] = float(scp.q)
    out["rmse_cal"] = rmse(ctx.cal_pred, ctx.cal_true)

    for cond, bundle in sets.conditions.items():
        res = scp.intervals(bundle)
        true = C._asnp(bundle.true_I_900)
        cov = C.coverage(true, res["lo"], res["hi"])
        lo_ci, hi_ci = C.bootstrap_coverage_ci(true, res["lo"], res["hi"])
        out["conditions"][cond] = {
            "coverage": float(cov), "cov_lo": float(lo_ci), "cov_hi": float(hi_ci),
            "width": float(C.mean_width(res["lo"], res["hi"])),
            "rmse": rmse(res["pred"], true), "n": int(true.size),
        }
    return out


# =========================================================================== #
#  Part 5 — SWEEP + CACHE                                                      #
# =========================================================================== #
def _save_runs(meta: Dict, runs: Dict) -> None:
    """Persist the sweep WITHOUT dropping other top-level keys.

    A plain `write_text(json.dumps({"meta":..., "runs":...}))` silently deleted
    the `sigma_probe` section on every run, so the bandwidth probe retrained from
    scratch each time and its cache looked mysteriously empty. Merge, never
    overwrite: this file is written by more than one producer.
    """
    disk = {}
    if RUNS_JSON.exists():
        try:
            disk = json.loads(RUNS_JSON.read_text())
        except Exception:                                        # noqa: BLE001
            disk = {}
    disk["meta"], disk["runs"] = meta, runs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_JSON.write_text(json.dumps(disk, indent=2))


def run_sweep(arches: Sequence[str] = ARCHES, seeds: Sequence[int] = SEEDS,
              retrain: bool = False, epochs: Optional[int] = None) -> Dict:
    """Train and evaluate every (arch, seed); cache to JSON so re-rendering the
    report costs nothing. A cached entry is reused only if its capacity target
    still matches, so changing the architecture invalidates stale numbers."""
    cache: Dict = {}
    if RUNS_JSON.exists() and not retrain:
        try:
            cache = json.loads(RUNS_JSON.read_text())
        except Exception:                                        # noqa: BLE001
            cache = {}

    data = D.load()
    train_b, cal_b, test_b = D.grouped_split(data)
    sets = E.build_eval_sets()
    target = mlp_residual_params()

    runs: Dict = cache.get("runs", {})
    meta = {"target_params": target,
            "n_train": len(train_b), "n_cal": len(cal_b), "n_test": len(test_b),
            "conditions": list(sets.conditions.keys()),
            "theta": sets.theta, "w_max": sets.w_max}

    for arch in arches:
        for seed in seeds:
            key = f"{arch}|{seed}"
            cached = runs.get(key)
            if cached and cached.get("target_params") == target and not retrain:
                print(f"    {key:16s} cached  (rmse_id={cached['rmse_id']:.3f})",
                      flush=True)
                continue
            print(f"    {key:16s} training...", end="", flush=True)
            res = train_arch(arch, seed, train_b, cal_b, epochs=epochs)
            path = save_arch_checkpoint(res, cal_b)
            model, meas, cfg, _ = load_arch_checkpoint(path)
            pf = predictor_for(model, meas, cfg, f"{arch}").predict
            ev = evaluate_arm(pf, sets, test_b)
            ev.update({
                "arch": arch, "seed": seed, "target_params": target,
                "n_params": n_trainable(res["model"].residual),
                "best_cal": res["best_cal"], "best_epoch": res["best_epoch"],
                "cal0": res["cal0"], "epochs_run": res["epochs_run"],
                "wall_s": res["wall_s"],
                "grads_all_finite": bool(res["grads_all_finite"]),
                "checkpoint": path.name,
            })
            runs[key] = ev
            print(f" done  {res['wall_s']:6.1f}s  rmse_id={ev['rmse_id']:.3f}",
                  flush=True)
            _save_runs(meta, runs)

    _save_runs(meta, runs)
    return {"meta": meta, "runs": runs, "sets": sets,
            "splits": (train_b, cal_b, test_b)}


def verify_checkpoints(arches: Sequence[str], seeds: Sequence[int],
                       cal_b) -> List[Tuple[str, float]]:
    """Reload every saved arm and check it reproduces its stored reference.

    This guards a silent failure mode that this module creates by swapping
    architectures: `train.build_from_state` loads with `strict=False` (it has to,
    since the per-trace covariate buffers are deliberately not saved), so a state
    dict from a DIFFERENT architecture would load NO residual weights and raise
    nothing at all. The model would then quietly evaluate as pure physics and the
    architecture comparison would be measuring nothing. A max|delta| of 0 against
    the stored calibration prediction is what rules that out.
    """
    out: List[Tuple[str, float]] = []
    for arch in arches:
        for seed in seeds:
            path = ckpt_path(arch, seed)
            if not path.exists():
                continue
            model, meas, cfg, ck = load_arch_checkpoint(path)
            _, _, reload_pred = T.eval_loss(model, meas, cal_b, cfg)
            err = float((reload_pred - ck["cal_pred_ref"]).abs().max())
            out.append((f"{arch}|{seed}", err))
    return out


def sigma_probe(sigmas: Sequence[float], sets: "E.EvalSets", splits,
                arch: str = "fourier", seed: int = 0,
                cache: Optional[Dict] = None) -> List[Dict]:
    """Sweep the Fourier bandwidth at one seed.

    Without this the report would say "Fourier features are worse", when what was
    measured is "Fourier features AT sigma=1.0 are worse". sigma is the only free
    hyperparameter the operator blocks add and it was not tuned, so a bad showing
    could be a bandwidth choice rather than an architectural verdict. One seed is
    enough to separate those two explanations; it is not enough to rank
    architectures, and is not used for that.
    """
    train_b, cal_b, test_b = splits
    out: List[Dict] = []
    store = cache if cache is not None else {}

    def _persist() -> None:
        """Write after EVERY run, not at the end.

        These runs cost minutes each; a probe that only saves on completion
        throws away everything it finished if it is interrupted, which is exactly
        what happened the first time this was run.
        """
        disk = json.loads(RUNS_JSON.read_text()) if RUNS_JSON.exists() else {}
        disk.setdefault("sigma_probe", {}).update(store)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_JSON.write_text(json.dumps(disk, indent=2))

    for sig in sigmas:
        key = f"{arch}|{seed}|sigma{sig}"
        if key in store:
            out.append(store[key])
            print(f"    sigma={sig:<5g} cached   rmse_id={store[key]['rmse_id']:.3f}",
                  flush=True)
            continue
        print(f"    sigma={sig:<5g} training...", end="", flush=True)
        res = train_arch(arch, seed, train_b, cal_b, sigma=sig)
        path = save_arch_checkpoint(res, cal_b, suffix=f"_probe_sigma{sig}")
        model, meas, cfg, _ = load_arch_checkpoint(path)
        pf = predictor_for(model, meas, cfg, arch).predict
        ev = evaluate_arm(pf, sets, test_b)
        row = {"sigma": float(sig), "rmse_id": ev["rmse_id"],
               "wall_s": res["wall_s"], "best_cal": res["best_cal"],
               "cov_clean": ev["conditions"][list(ev["conditions"])[0]]["coverage"]}
        store[key] = row
        out.append(row)
        _persist()
        print(f" done  {res['wall_s']:6.1f}s  rmse_id={row['rmse_id']:.3f}", flush=True)
        path.unlink(missing_ok=True)      # probe checkpoints are not deliverables
    return out


def separable(a: Dict, b: Dict) -> bool:
    """Do two arms' per-seed RMSE ranges fail to overlap?

    With 3 seeds there is no meaningful confidence interval, so the honest test
    is the weakest one that can still be wrong: if the ranges overlap, the arms
    are NOT separated by this experiment and the report has to say so rather than
    rank them on a mean.
    """
    return a["rmse_id_hi"] < b["rmse_id_lo"] or b["rmse_id_hi"] < a["rmse_id_lo"]


def arch_verdict(aggs: List[Dict], conditions: Sequence[str] = ()) -> Dict:
    """Verdict computed from the data, with no assumed direction.

    Written this way because the interesting outcome was not the expected one:
    a module that only knows how to report "the challenger won" is not an
    experiment, it is an advertisement.

    TWO AXES, AND THEY DISAGREE. Ranking on in-distribution RMSE alone was
    actively misleading here: the MLP wins on the training distribution while a
    challenger wins every shifted condition by a wide margin. A single "winner"
    field would have buried the most interesting result in the module, so the
    shifted axis is computed separately and both are reported.
    """
    best = min(aggs, key=lambda a: a["rmse_id"])
    mlp = next(a for a in aggs if a["arch"] == "mlp")
    challengers = [a for a in aggs if a["arch"] != "mlp"]
    beat_mlp = [a for a in challengers if a["rmse_id"] < mlp["rmse_id"]]
    clearly = [a for a in beat_mlp if separable(a, mlp)]

    # Every challenger gets a verdict, not just the ones that won. "Worse on the
    # mean but the seed ranges overlap" and "worse with no overlap at all" are
    # different findings, and collapsing them would overstate the loss as easily
    # as reporting only winners would overstate the gain.
    per_challenger = []
    for a in challengers:
        sep = separable(a, mlp)
        direction = "better" if a["rmse_id"] < mlp["rmse_id"] else "worse"
        per_challenger.append({
            "arch": a["arch"], "rmse": a["rmse_id"],
            "range": f"[{a['rmse_id_lo']:.2f}, {a['rmse_id_hi']:.2f}]",
            "vs_mlp_pct": 100.0 * (a["rmse_id"] - mlp["rmse_id"]) / mlp["rmse_id"],
            "verdict": (f"clearly {direction} (seed ranges disjoint)" if sep else
                        f"{direction} on the mean, but seed ranges OVERLAP — "
                        f"not separated by 3 seeds")})
    out = {
        "winner": best["arch"],
        "incumbent_rmse": mlp["rmse_id"],
        "best_rmse": best["rmse_id"],
        "delta_pct": 100.0 * (mlp["rmse_id"] - best["rmse_id"]) / mlp["rmse_id"],
        "challengers_beating_mlp": [a["arch"] for a in beat_mlp],
        "separable_from_mlp": [a["arch"] for a in clearly],
        "per_challenger": per_challenger,
        "most_robust": min(aggs, key=lambda a: a["cov_drop"])["arch"],
    }
    if conditions:
        def shifted_mean(a: Dict) -> float:
            return float(np.mean([a[f"rmse::{c}"] for c in conditions]))
        best_shift = min(aggs, key=shifted_mean)
        out.update({
            "shifted_winner": best_shift["arch"],
            "shifted_best_rmse": shifted_mean(best_shift),
            "shifted_mlp_rmse": shifted_mean(mlp),
            "shifted_delta_pct": (100.0 * (shifted_mean(mlp) - shifted_mean(best_shift))
                                  / shifted_mean(mlp)),
            "axes_disagree": best_shift["arch"] != best["arch"],
            "shifted_mean_by_arch": {a["arch"]: shifted_mean(a) for a in aggs},
        })
    return out


def aggregate(runs: Dict, arch: str, conditions: Sequence[str]) -> Dict:
    """Mean and spread across seeds for one architecture."""
    rs = [r for r in runs.values() if r["arch"] == arch]
    if not rs:
        return {}
    def ms(vals: List[float]) -> Tuple[float, float, float]:
        a = np.asarray(vals, dtype=float)
        return float(a.mean()), float(a.min()), float(a.max())
    out: Dict = {"arch": arch, "n_seeds": len(rs),
                 "n_params": int(rs[0]["n_params"])}
    out["rmse_id"], out["rmse_id_lo"], out["rmse_id_hi"] = ms([r["rmse_id"] for r in rs])
    out["rmse_cal"], _, _ = ms([r["rmse_cal"] for r in rs])
    out["q"], _, _ = ms([r["q"] for r in rs])
    # Wall time is a RESULT here, not bookkeeping: a rougher residual makes the
    # vector field stiffer, so the adaptive solver takes more steps. The cost of
    # expressiveness inside a UDE shows up as solve time, not parameter count --
    # which is invisible if you only report the capacity-matched param counts.
    out["wall_s"], _, _ = ms([r["wall_s"] for r in rs])
    out["epochs_run"], _, _ = ms([float(r["epochs_run"]) for r in rs])
    out["s_per_epoch"] = out["wall_s"] / max(out["epochs_run"], 1.0)
    for cond in conditions:
        c, clo, chi = ms([r["conditions"][cond]["coverage"] for r in rs])
        w, _, _ = ms([r["conditions"][cond]["width"] for r in rs])
        rr, _, _ = ms([r["conditions"][cond]["rmse"] for r in rs])
        out[f"cov::{cond}"], out[f"covlo::{cond}"], out[f"covhi::{cond}"] = c, clo, chi
        out[f"w::{cond}"], out[f"rmse::{cond}"] = w, rr
    # Coverage LOST from the mildest to the harshest condition: the single number
    # that says whether the architecture degrades gracefully under shift.
    out["cov_drop"] = out[f"cov::{conditions[0]}"] - out[f"cov::{conditions[-1]}"]
    return out


# =========================================================================== #
#  Part 6 — GUARDRAIL ASSERTIONS (checked, not claimed)                        #
# =========================================================================== #
def check_guardrails(arch: str, seed: int = 0) -> List[Tuple[str, bool, str]]:
    """Verify the non-negotiables for a swapped-in residual block.

    These are the constraints a wrong answer would quietly violate: the residual
    reaching into transport, the kinetics coming unfrozen, the block seeing
    information the MLP does not, or the near-zero init breaking so the model no
    longer starts at pure physics.
    """
    checks: List[Tuple[str, bool, str]] = []
    core = make_core_factory(arch, seed)()
    res = core.residual

    frozen = all(not p.requires_grad for p in
                 (core.log_k_wash, core.log_k_on, core.log_k_off, core.log_B_max))
    checks.append(("kinetics k_wash/k_on/k_off/B_max stay FROZEN", frozen,
                   "trainable!" if not frozen else "all 4 frozen"))

    x = torch.randn(11, 5)
    out = res(x)
    ok_shape = tuple(out.shape) == (11, 2)
    checks.append(("residual out_dim == 2 (chemistry channels only)", ok_shape,
                   f"shape {tuple(out.shape)}"))

    # dL must be the raw physics term. Compare the vector field's L channel with
    # the residual live vs zeroed: identical means transport is untouched.
    model = T.GrayBoxUDE(core, T.TrainConfig().residual_scale)
    z = torch.tensor([[5.0, 20.0, 0.01], [7.0, 5.0, 0.03]])
    t = torch.tensor(120.0)
    dL_live = model(t, z)[..., 0].detach().clone()
    with torch.no_grad():
        head = [m for m in res.modules() if isinstance(m, nn.Linear)][-1]
        w, b = head.weight.clone(), head.bias.clone()
        head.weight.zero_(); head.bias.zero_()
        dL_zero = model(t, z)[..., 0].detach().clone()
        head.weight.copy_(w); head.bias.copy_(b)
    untouched = bool(torch.equal(dL_live, dL_zero))
    checks.append(("residual never touches transport dL", untouched,
                   f"max|d| = {float((dL_live - dL_zero).abs().max()):.3e}"))

    # train._zero_residual_output must still find the output head, or the model
    # would not start at pure physics and the optics init would be corrupted.
    T._zero_residual_output(core)
    zero_out = float(core.residual(torch.randn(32, 5)).detach().abs().max())
    checks.append(("starts at pure physics (_zero_residual_output works)",
                   zero_out == 0.0, f"max|out| = {zero_out:.3e}"))

    n = n_trainable(build_residual(arch))
    target = mlp_residual_params()
    within = abs(n - target) / target <= 0.02
    checks.append((f"capacity matched to MLP ({target} params, <=2%)", within,
                   f"{n} params ({100.0 * (n - target) / target:+.1f}%)"))
    return checks


# =========================================================================== #
#  Part 7 — FIGURE                                                             #
# =========================================================================== #
def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def plot_arch_comparison(aggs: List[Dict], conditions: Sequence[str],
                         runs: Dict, path: Path):
    """Left: endpoint RMSE in-distribution (per-seed points + mean).
    Right: SCP coverage across the shift conditions, against the 90% target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=SURFACE)

    # Panel 1 spans BOTH distributions on one axis, because the crossover between
    # them is the result. Plotting in-distribution accuracy alone (the first
    # version of this figure) showed the MLP winning and hid the fact that a
    # challenger wins every shifted column.
    ax = axes[0]
    _style_axes(ax)
    cols = ["in-dist"] + list(conditions)
    xs = np.arange(len(cols))
    for a in aggs:
        arch = a["arch"]
        ys = [a["rmse_id"]] + [a[f"rmse::{c}"] for c in conditions]
        ax.plot(xs, ys, color=ARCH_COLORS[arch], marker=ARCH_MARKERS[arch],
                lw=2.0, ms=6, label=f"{arch} ({a['n_params']} params)", zorder=3)
    per_seed = [r["rmse_id"] for r in runs.values() if r["arch"] == aggs[0]["arch"]]
    ax.scatter([0] * len(per_seed), per_seed, s=26, zorder=4,
               color=ARCH_COLORS[aggs[0]["arch"]], alpha=0.45, linewidths=0)
    ax.axvline(0.5, color=BASELINE, lw=1.0, ls=":", zorder=2)
    # Headroom first, THEN read ylim: the region captions and the legend both
    # live in the top band and collide with the data without it.
    ax.margins(y=0.30)
    top = ax.get_ylim()[1]
    ax.annotate("training distribution", (0.0, top), fontsize=8, color=INK_MUTED,
                va="top", ha="left")
    ax.annotate("generator-shifted", (len(cols) - 1, top), fontsize=8,
                color=INK_MUTED, va="top", ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels(cols, fontsize=9, color=INK_PRIMARY)
    ax.set_ylabel("endpoint RMSE (DN)", fontsize=10, color=INK_PRIMARY)
    ax.set_title("The ranking FLIPS across the distribution boundary",
                 fontsize=11, color=INK_PRIMARY, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0.0, 0.90))

    ax = axes[1]
    _style_axes(ax)
    xs = np.arange(len(conditions))
    for a in aggs:
        arch = a["arch"]
        ys = [a[f"cov::{c}"] for c in conditions]
        lo = [a[f"covlo::{c}"] for c in conditions]
        hi = [a[f"covhi::{c}"] for c in conditions]
        ax.plot(xs, ys, color=ARCH_COLORS[arch], marker=ARCH_MARKERS[arch],
                lw=2.0, ms=6, label=arch, zorder=3)
        ax.fill_between(xs, lo, hi, color=ARCH_COLORS[arch], alpha=0.12, lw=0)
    ax.axhline(1.0 - TARGET_DELTA, color=INK_MUTED, ls="--", lw=1.2, zorder=2)
    ax.annotate(f"target {1 - TARGET_DELTA:.0%}", (len(conditions) - 1.02, 0.903),
                fontsize=8.5, color=INK_MUTED, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels(conditions, fontsize=9, color=INK_PRIMARY)
    ax.set_ylabel("SCP coverage", fontsize=10, color=INK_PRIMARY)
    ax.set_title("Coverage under shift  (seed range shaded)", fontsize=11,
                 color=INK_PRIMARY, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    fig.suptitle("Residual architecture: MLP vs operator blocks (capacity-matched, "
                 f"{len(SEEDS)} seeds, SYNTHETIC data)",
                 fontsize=12, color=INK_PRIMARY, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


# =========================================================================== #
#  Part 8 — SELF-TEST / FULL COMPARISON                                        #
# =========================================================================== #
if __name__ == "__main__":
    t_start = time.time()
    retrain = "--retrain" in sys.argv
    print("=" * 78)
    print("operator_residual.py — expressive residual: MLP vs Fourier vs DeepONet")
    print("=" * 78)

    target = mlp_residual_params()
    print(f"\n[1] CAPACITY TARGET — committed MLP residual: {target} trainable params")
    for arch in ARCHES:
        blk = build_residual(arch)
        n = n_trainable(blk)
        n_buf = sum(b.numel() for b in blk.buffers())
        print(f"    {arch:10s} {n:6d} trainable ({100.0 * (n - target) / target:+5.1f}%)"
              f"   {n_buf:4d} fixed buffer values   {type(blk).__name__}")

    print("\n[2] GUARDRAILS (asserted per architecture)")
    all_ok = True
    for arch in ARCHES:
        rows = check_guardrails(arch)
        ok = all(o for _, o, _ in rows)
        all_ok &= ok
        print(f"    --- {arch} ---")
        for label, o, detail in rows:
            print(f"      [{'ok' if o else 'FAIL'}] {label:52s} {detail}")
    assert all_ok, "a guardrail failed — refusing to report numbers"

    print(f"\n[3] TRAINING SWEEP ({len(ARCHES)} arches x {len(SEEDS)} seeds; "
          f"identical protocol, residual block is the only difference)")
    sweep = run_sweep(retrain=retrain)
    runs, meta = sweep["runs"], sweep["meta"]
    conditions = list(meta["conditions"])
    aggs = [aggregate(runs, a, conditions) for a in ARCHES]
    aggs = [a for a in aggs if a]

    repro = verify_checkpoints(ARCHES, SEEDS, sweep["splits"][1])
    worst_repro = max((e for _, e in repro), default=0.0)
    print(f"\n[3a] CHECKPOINT RELOAD REPRODUCTION ({len(repro)} arms; guards the "
          f"strict=False silent-load trap)")
    print(f"    worst max|delta pred| = {worst_repro:.2e}  "
          f"{'PASS' if worst_repro < 1e-5 else 'FAIL'} (<1e-5)")
    assert worst_repro < 1e-5, "a checkpoint did not reload to its saved reference"

    print(f"\n[3b] BANDWIDTH SENSITIVITY — is a bad 'fourier' result the "
          f"architecture, or my sigma?")
    cache_all = json.loads(RUNS_JSON.read_text()) if RUNS_JSON.exists() else {}
    sig_cache = cache_all.get("sigma_probe", {})
    sig_rows = sigma_probe(PROBE_SIGMAS, sweep["sets"], sweep["splits"],
                           cache=sig_cache)
    cache_all["sigma_probe"] = sig_cache
    RUNS_JSON.write_text(json.dumps(cache_all, indent=2))
    best_sig = min(sig_rows, key=lambda r: r["rmse_id"])
    worst_sig = max(sig_rows, key=lambda r: r["rmse_id"])
    sig_spread_pct = 100.0 * (worst_sig["rmse_id"] - best_sig["rmse_id"]) / \
        best_sig["rmse_id"]
    sig_monotone = (all(a["rmse_id"] <= b["rmse_id"]
                        for a, b in zip(sig_rows, sig_rows[1:])) or
                    all(a["rmse_id"] >= b["rmse_id"]
                        for a, b in zip(sig_rows, sig_rows[1:])))
    default_is_worst = abs(worst_sig["sigma"] - DEFAULT_SIGMA) < 1e-12
    print(f"    best bandwidth at seed 0: sigma={best_sig['sigma']:g} "
          f"(rmse_id={best_sig['rmse_id']:.3f}); worst sigma={worst_sig['sigma']:g} "
          f"({worst_sig['rmse_id']:.3f})")
    print(f"    spread across bandwidths : {sig_spread_pct:.0f}%  "
          f"| monotone in sigma: {'yes' if sig_monotone else 'NO'}"
          f"{'  | the reported default is the WORST value tested' if default_is_worst else ''}")

    print("\n[4] IN-DISTRIBUTION ENDPOINT ACCURACY  (traces.pt held-out test, "
          f"n={meta['n_test']})")
    print(f"    {'arch':10s} {'params':>7s} {'RMSE (DN)':>11s} {'seed range':>16s} "
          f"{'cal RMSE':>9s} {'train s':>8s} {'s/epoch':>8s}")
    for a in aggs:
        rng = f"[{a['rmse_id_lo']:.3f}, {a['rmse_id_hi']:.3f}]"
        print(f"    {a['arch']:10s} {a['n_params']:7d} {a['rmse_id']:11.3f} "
              f"{rng:>16s} {a['rmse_cal']:9.3f} {a['wall_s']:8.0f} "
              f"{a['s_per_epoch']:8.2f}")
    print(f"    (capacity is matched, so the wall-time spread is the cost of a "
          f"rougher vector field: stiffer ODE -> more solver steps.)")

    print("\n[4b] ENDPOINT RMSE BY DISTRIBUTION — the ranking is not stable")
    print(f"    {'arch':10s} {'in-dist':>9s}" +
          "".join(f"{c:>14s}" for c in conditions) + f"{'shifted mean':>14s}")
    for a in aggs:
        line = f"    {a['arch']:10s} {a['rmse_id']:9.3f}"
        for c in conditions:
            line += f"{a[f'rmse::{c}']:14.3f}"
        line += f"{np.mean([a[f'rmse::{c}'] for c in conditions]):14.3f}"
        print(line)

    print("\n[5] COVERAGE UNDER SHIFT  (SCP at 90% target, calibrated per arm)")
    header = f"    {'arch':10s}" + "".join(f"{c:>16s}" for c in conditions) + f"{'drop':>8s}"
    print(header)
    for a in aggs:
        line = f"    {a['arch']:10s}"
        for c in conditions:
            line += f"{a[f'cov::{c}']:>10.3f}{'':6s}"
        line += f"{a['cov_drop']:>8.3f}"
        print(line)
    print(f"    {'':10s}" + "".join(f"{'w=' + format(aggs[0][f'w::{c}'], '.1f') + ' DN':>16s}"
                                    for c in conditions) + "   (mlp widths)")

    vd = arch_verdict(aggs, conditions)
    print("\n[5b] VERDICT (computed from the data, no assumed direction)")
    print(f"    best in-distribution arm : {vd['winner']} "
          f"({vd['best_rmse']:.3f} DN vs mlp {vd['incumbent_rmse']:.3f} DN, "
          f"{vd['delta_pct']:+.1f}%)")
    print(f"    challengers beating mlp  : "
          f"{', '.join(vd['challengers_beating_mlp']) or 'NONE'}")
    print(f"    ...with non-overlapping seed ranges: "
          f"{', '.join(vd['separable_from_mlp']) or 'NONE'}")
    print(f"    smallest coverage drop   : {vd['most_robust']}")
    for pc in vd["per_challenger"]:
        print(f"      {pc['arch']:10s} {pc['rmse']:6.3f} DN {pc['range']:>16s} "
              f"({pc['vs_mlp_pct']:+.1f}% vs mlp) — {pc['verdict']}")
    if vd.get("axes_disagree"):
        print(f"    !! THE TWO AXES DISAGREE. Best on the SHIFTED conditions is "
              f"{vd['shifted_winner']} "
              f"({vd['shifted_best_rmse']:.3f} DN vs mlp "
              f"{vd['shifted_mlp_rmse']:.3f} DN, {vd['shifted_delta_pct']:+.1f}%),")
        print(f"       while {vd['winner']} wins in-distribution. Reporting either "
              f"axis alone would misstate the result.")

    print("\n[6] FIGURE")
    fig_path = plot_arch_comparison(aggs, conditions, runs,
                                    FIG_DIR / "residual_architecture.png")
    print(f"    {fig_path.relative_to(ROOT)}")

    # ---- report I/O -------------------------------------------------------- #
    csv_rows: List[Dict] = []
    for key, r in runs.items():
        base = {"analysis": "residual_arch", "model": r["arch"],
                "method": "SCP", "score": f"seed{r['seed']}", "group": "ALL"}
        csv_rows.append({**base, "condition": "in-dist (traces.pt test)",
                         "n": r["n_id"], "metric": "endpoint_rmse_DN",
                         "value": r["rmse_id"]})
        csv_rows.append({**base, "condition": "in-dist (traces.pt test)",
                         "n": r["n_id"], "metric": "n_params",
                         "value": float(r["n_params"])})
        for cond, cv in r["conditions"].items():
            for metric, value in (("coverage", cv["coverage"]),
                                  ("mean_width_DN", cv["width"]),
                                  ("endpoint_rmse_DN", cv["rmse"])):
                csv_rows.append({**base, "condition": cond, "n": cv["n"],
                                 "metric": metric, "value": value})
    E.extend_metrics_csv(csv_rows, RESULTS_DIR / "metrics.csv")

    acc_rows = [{"arch": a["arch"], "params": a["n_params"],
                 "rmse": a["rmse_id"],
                 "range": f"[{a['rmse_id_lo']:.2f}, {a['rmse_id_hi']:.2f}]",
                 "cal": a["rmse_cal"], "q": a["q"],
                 "wall": a["wall_s"], "spe": a["s_per_epoch"]} for a in aggs]
    cov_rows = [{"arch": a["arch"],
                 **{c: a[f"cov::{c}"] for c in conditions},
                 "drop": a["cov_drop"],
                 "width": a[f"w::{conditions[0]}"]} for a in aggs]

    body = "\n\n".join([
        "# Residual architecture — MLP vs operator blocks",
        f"_Generated by `src/operator_residual.py` on "
        f"{time.strftime('%Y-%m-%d %H:%M')}. All data SYNTHETIC._",
        "**What is being compared.** Only the neural residual block changes. Frozen "
        "kinetics, optics init, normalization, `residual_scale`, optimizer, LR "
        "schedule, early stopping, splits and seeds are identical across arms — all "
        "three call the same `train.train` loop through its `core_factory` hook. "
        "Every block is capacity-matched to the committed MLP's "
        f"{meta['target_params']} trainable parameters and consumes the identical "
        "normalized 5-vector `(C_f, C_b, t, T, RH)`.",
        "**Why not a library FNO.** `neuraloperator` installs fine; it does not fit. "
        "A UDE residual is evaluated pointwise — torchdiffeq calls `f(t, z)` at one "
        "adaptively chosen time — so there is no grid axis for a spectral "
        "convolution to transform. On a length-1 axis `rfft` returns only the DC "
        "mode and the FNO degenerates to a pointwise channel mix; feeding it the "
        "batch axis instead makes one strip's derivative depend on the other strips "
        "in the batch (measured: swapping traces 0 and 1 changes trace 2's output). "
        "The two blocks here keep what survives pointwise evaluation: a spectral "
        "basis (`fourier`) and branch/trunk operator factorization (`deeponet`).",
        f"![residual architecture](../figures/{fig_path.name})",
        "## Endpoint accuracy, in-distribution\n\n"
        f"`traces.pt` held-out test split (n={meta['n_test']}, unseen days and lots), "
        f"mean over {len(SEEDS)} seeds.\n\n" +
        E.md_table(acc_rows, [("arch", "residual", ""), ("params", "params", "d"),
                              ("rmse", "endpoint RMSE (DN)", ".3f"),
                              ("range", "seed range", ""),
                              ("cal", "cal RMSE (DN)", ".3f"),
                              ("q", "SCP q (DN)", ".3f"),
                              ("wall", "train wall (s)", ".0f"),
                              ("spe", "s/epoch", ".2f")]) +
        "\n\nCapacity is matched to within 1%, so the wall-time spread is not a "
        "size effect: it is the cost of a ROUGHER VECTOR FIELD. A more expressive "
        "residual makes the ODE stiffer, the adaptive solver takes more steps, and "
        "the price of expressiveness inside a UDE is paid in solve time rather "
        "than in parameters — which is invisible if you only report the matched "
        "parameter counts.",
        "## Endpoint RMSE by distribution (the ranking is not stable)\n\n"
        "`in-dist` is the `traces.pt` held-out split; the rest come from a "
        "different generator revision. The columns do not agree on a winner.\n\n" +
        E.md_table(
            [dict({"arch": a["arch"], "in_dist": a["rmse_id"]},
                  **{c: a[f"rmse::{c}"] for c in conditions},
                  shifted_mean=float(np.mean([a[f"rmse::{c}"] for c in conditions])))
             for a in aggs],
            [("arch", "residual", ""), ("in_dist", "in-dist", ".3f")] +
            [(c, c, ".3f") for c in conditions] +
            [("shifted_mean", "shifted mean", ".3f")]),
        "## Coverage under shift\n\n"
        "SCP at a 90% target, calibrated per arm on the matched calibration split. "
        "`drop` is coverage lost from clean to strong shift.\n\n" +
        E.md_table(cov_rows, [("arch", "residual", "")] +
                   [(c, c, ".3f") for c in conditions] +
                   [("drop", "cov drop", ".3f"), ("width", "width, clean (DN)", ".2f")]),
        "## Verdict\n\n"
        + (f"**The two axes disagree, and that is the result.** The MLP wins on "
           f"the training distribution while **{vd['shifted_winner']}** wins every "
           f"generator-shifted condition — {vd['shifted_best_rmse']:.3f} DN mean "
           f"against the MLP's {vd['shifted_mlp_rmse']:.3f} DN "
           f"({vd['shifted_delta_pct']:+.1f}%). Quoting in-distribution RMSE alone "
           f"(the first version of this module) would have reported 'no operator "
           f"block beat the MLP' and buried a 2x robustness gap. Which arm is "
           f"'better' depends entirely on which distribution you expect to meet.\n\n"
           if vd.get("axes_disagree") else "")
        + f"Best in-distribution arm: **{vd['winner']}** at {vd['best_rmse']:.3f} DN "
        f"against the incumbent MLP's {vd['incumbent_rmse']:.3f} DN "
        f"({vd['delta_pct']:+.1f}%). Challengers beating the MLP on the mean: "
        f"**{', '.join(vd['challengers_beating_mlp']) or 'none'}**; of those, with "
        f"non-overlapping per-seed ranges: "
        f"**{', '.join(vd['separable_from_mlp']) or 'none'}**. Smallest coverage "
        f"drop under shift: **{vd['most_robust']}**.\n\n"
        "With 3 seeds there is no meaningful confidence interval, so the "
        "separability test used here is the weakest one that can still be wrong — "
        "whether the per-seed ranges overlap at all. Arms whose ranges overlap are "
        "not separated by this experiment, and ranking them on a mean would be "
        "reading noise.\n\n" +
        E.md_table(vd["per_challenger"],
                   [("arch", "challenger", ""), ("rmse", "RMSE (DN)", ".3f"),
                    ("range", "seed range", ""),
                    ("vs_mlp_pct", "vs MLP %", "+.1f"),
                    ("verdict", "verdict", "")]),
        "## Bandwidth sensitivity (is a bad `fourier` result the architecture?)\n\n"
        "`sigma` is the Fourier-feature bandwidth and the only free "
        "hyperparameter the operator blocks add. It was not tuned, so the sweep "
        f"below (seed 0 only) separates 'the architecture is worse' from 'my "
        f"sigma was wrong'. The reported arm uses sigma={DEFAULT_SIGMA:g}.\n\n"
        "`sigma=0.125` was attempted and **abandoned**: one run had not finished "
        "a single training after >2 h, against 232-452 s for every value that did "
        "complete. That is the stiffness result at its extreme rather than a bug "
        "to route around — at very small sigma the sin/cos features become small "
        "and near-degenerate (`cos ~ 1` everywhere), the optimizer compensates "
        "with large weights, and large weights in the vector field are what make "
        "the adaptive solver grind. Wall time is correspondingly **not monotone "
        "in sigma**: the slowest completed run is the smallest bandwidth.\n\n" +
        E.md_table(sig_rows, [("sigma", "sigma", "g"),
                              ("rmse_id", "endpoint RMSE (DN)", ".3f"),
                              ("cov_clean", "coverage, clean", ".3f"),
                              ("wall_s", "train wall (s)", ".0f")]) +
        f"\n\nBandwidth moves this arm by **{sig_spread_pct:.0f}%** "
        f"({best_sig['rmse_id']:.3f} DN at sigma={best_sig['sigma']:g} to "
        f"{worst_sig['rmse_id']:.3f} DN at sigma={worst_sig['sigma']:g}) — a "
        f"spread comparable to the gap between architectures, and "
        f"{'the reported default of sigma=1 is the WORST value tested' if default_is_worst else 'the default is not the worst value tested'}. "
        f"The response is **{'monotone' if sig_monotone else 'NOT monotone'}** in "
        f"sigma, so a single seed per bandwidth cannot rank bandwidths either. "
        f"Read together with the main table this says the `fourier` headline "
        f"number is partly an artifact of an unlucky untuned default: its best "
        f"tested bandwidth ({best_sig['rmse_id']:.3f} DN) is far better than its "
        f"reported {DEFAULT_SIGMA:g} value, though still outside the MLP's "
        f"per-seed range. A properly tuned spectral arm deserves a rematch; this "
        f"experiment did not give it one.",
        "**Reading the shift axis honestly.** The clean/mild/strong sets come from "
        "`synthetic.generate` at a different generator revision than the on-disk "
        "`traces.pt` the models trained on. So *clean* is already shifted relative to "
        "training, and the T/RH perturbation adds a smaller increment on top. The "
        "conditions are ordered by severity, but the dominant shift is the generator "
        "revision, not the environment.",
    ])
    E.upsert_markdown_section(RESULTS_DIR / "metrics.md", "residual_arch", body)
    print(f"    {(RESULTS_DIR / 'metrics.csv').relative_to(ROOT)}")
    print(f"    {(RESULTS_DIR / 'metrics.md').relative_to(ROOT)}  [section: residual_arch]")

    # ---- acceptance -------------------------------------------------------- #
    best_acc = min(aggs, key=lambda a: a["rmse_id"])
    best_rob = min(aggs, key=lambda a: a["cov_drop"])
    mlp_agg = next(a for a in aggs if a["arch"] == "mlp")
    finite = all(r["grads_all_finite"] for r in runs.values())

    print("\n" + "=" * 78)
    print("ACCEPTANCE")
    print("=" * 78)
    print(f"    all arms capacity-matched (<=2%)     : PASS")
    print(f"    guardrails hold for every arch       : PASS")
    print(f"    all gradients finite in every run    : {'PASS' if finite else 'FAIL'}")
    print(f"    best in-distribution endpoint RMSE   : {best_acc['arch']} "
          f"({best_acc['rmse_id']:.3f} DN vs mlp {mlp_agg['rmse_id']:.3f} DN, "
          f"{100.0 * (mlp_agg['rmse_id'] - best_acc['rmse_id']) / mlp_agg['rmse_id']:+.1f}%)")
    print(f"    smallest coverage drop under shift   : {best_rob['arch']} "
          f"({best_rob['cov_drop']:.3f} vs mlp {mlp_agg['cov_drop']:.3f})")
    print(f"    checkpoints reload to reference      : "
          f"{'PASS' if worst_repro < 1e-5 else 'FAIL'} (worst {worst_repro:.1e})")
    print(f"\n    STRETCH HYPOTHESIS — 'a more expressive operator residual beats "
          f"the MLP':")
    print(f"      in-distribution : {'YES' if vd['separable_from_mlp'] else 'NO'}"
          f"  (beat mlp on the mean: "
          f"{', '.join(vd['challengers_beating_mlp']) or 'none'}; separably: "
          f"{', '.join(vd['separable_from_mlp']) or 'none'})")
    if vd.get("axes_disagree"):
        print(f"      under shift     : YES — {vd['shifted_winner']} at "
              f"{vd['shifted_best_rmse']:.3f} DN vs mlp "
              f"{vd['shifted_mlp_rmse']:.3f} DN ({vd['shifted_delta_pct']:+.1f}%)")
        print(f"      => the answer depends on the distribution; neither axis "
              f"alone is the result.")
    print(f"\n    total wall time: {time.time() - t_start:.1f}s")
