"""Training for deployable latent-ODE forecasters.

The recognition encoder reads the observed kinetic prefix and infers the
unknown initial free concentration.  True synthetic ``C_f0`` is never accepted
by the model API or used by the primary loss; it is retained only for held-out
diagnostics in the evaluator.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import math

import numpy as np
import torch
from torch import Tensor, nn
from torchdiffeq import odeint, odeint_adjoint

import dataset as D
import features as FT
from interfaces import ForecastInputs, as_numpy, inputs_from_bundle
from mechanistic_ode import MechanisticODE, MeasurementModel, rk4_integrate
import priors as P


ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
FIG_DIR = ROOT / "figures"
SCHEMA_VERSION = 2


@dataclass
class TrainConfig:
    dynamics: str = "graybox"             # physics_only | residual_only | graybox
    epochs: int = 240
    patience: int = 50
    lr: float = 3e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    endpoint_weight: float = 1.0
    reconstruction_weight: float = 0.05
    method: str = "dopri5"
    rtol: float = 1e-5
    atol: float = 1e-7
    adjoint_rtol: float = 1e-5
    adjoint_atol: float = 1e-7
    window_s: float = 60.0
    prefix_min_s: float = 20.0
    seed: int = 0
    encoder_hidden: int = 16
    wr_beta: float = 0.0
    tag: str = "graybox"
    residual_hidden: int = 64
    # Per-trace amortized parameters (off by default).
    per_trace_params: bool = False
    prior_penalty: float = 0.0
    # APHYNITY minimal-norm residual weight (0 = off).
    aphynity_weight: float = 0.0
    # Heteroscedastic Gaussian NLL on the endpoint (log-variance head).
    nll_head: bool = False
    # Arrhenius rates (one bounded Ea) and viscosity-scaled Washburn.
    arrhenius: bool = False
    viscosity_wash: bool = False
    # Causal Savitzky-Golay dI/dt and front-arrival channels.
    extra_features: bool = False
    # method="rk4_fixed" (fixed step, direct backprop), restarts in
    # the harness, and a 300 -> 600 -> 900 s horizon curriculum.
    step_size: float = 1.0
    horizon_curriculum: bool = False
    curriculum_phase_epochs: int = 60

    @property
    def physics_only(self) -> bool:
        return self.dynamics == "physics_only"


class LatentStateEncoder(nn.Module):
    """Reverse-time GRU recognition model for ``C_f(0)``.

    ``L(0)=5 mm`` and ``C_b(0)=0`` are fixed by the experimental definition;
    only the unknown initial free concentration is inferred.
    """

    def __init__(self, hidden: int = 16, n_out: int = 1, extra_features: bool = False):
        super().__init__()
        self.extra_features = bool(extra_features)
        self.gru = nn.GRU(input_size=6 if self.extra_features else 4, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -3.0)
        if n_out > 1:
            with torch.no_grad():
                self.head.bias[1:] = 0.0      # log-deviations start at the prior
        self.register_buffer("I_mean", torch.tensor(0.0))
        self.register_buffer("I_std", torch.tensor(1.0))
        self.register_buffer("I_noise", torch.tensor(1.0))
        self.register_buffer("T_mean", torch.tensor(30.0))
        self.register_buffer("T_std", torch.tensor(1.0))
        self.register_buffer("RH_mean", torch.tensor(55.0))
        self.register_buffer("RH_std", torch.tensor(1.0))
        self.register_buffer("cf_scale", torch.tensor(10.0))
        if self.extra_features:
            # Causal SG dI/dt and arrival-time channel statistics.
            self.register_buffer("dI_mean", torch.tensor(0.0))
            self.register_buffer("dI_std", torch.tensor(1.0))

    @torch.no_grad()
    def fit_normalization(self, inputs: ForecastInputs) -> None:
        self.I_mean.copy_(inputs.I_early.mean())
        self.I_std.copy_(inputs.I_early.std().clamp_min(1e-6))
        difference = inputs.I_early[:, 1:] - inputs.I_early[:, :-1]
        centered = difference - difference.median()
        robust_noise = centered.abs().median() / 0.9538725524
        self.I_noise.copy_(robust_noise.clamp_min(0.1))
        self.T_mean.copy_(inputs.T_ambient.mean())
        self.T_std.copy_(inputs.T_ambient.std().clamp_min(1e-6))
        self.RH_mean.copy_(inputs.RH.mean())
        self.RH_std.copy_(inputs.RH.std().clamp_min(1e-6))
        if self.extra_features:
            derivative = FT.causal_sg_derivative(inputs.t, inputs.I_early)
            self.dI_mean.copy_(derivative.mean())
            self.dI_std.copy_(derivative.std().clamp_min(1e-6))

    def sequence(self, inputs: ForecastInputs) -> Tensor:
        n, w = inputs.I_early.shape
        intensity = (inputs.I_early - self.I_mean) / self.I_std
        t_scale = inputs.t[-1].clamp_min(1.0)
        time = (inputs.t / t_scale).view(1, w).expand(n, -1)
        temp = ((inputs.T_ambient - self.T_mean) / self.T_std).view(n, 1).expand(-1, w)
        rh = ((inputs.RH - self.RH_mean) / self.RH_std).view(n, 1).expand(-1, w)
        channels = [intensity, time, temp, rh]
        if self.extra_features:
            derivative = FT.causal_sg_derivative(inputs.t, inputs.I_early)
            channels.append((derivative - self.dI_mean) / self.dI_std)
            channels.append(FT.arrival_channel(inputs.t, inputs.I_early, self.I_noise) / FT.ARRIVAL_TIME_SCALE_S)
        return torch.stack(channels, dim=-1)

    def raw(self, inputs: ForecastInputs) -> Tensor:
        """Head output [B, n_out]; column 0 parameterises ``C_f(0)``."""
        # Chen-style recognition consumes observations in reverse temporal order.
        seq = torch.flip(self.sequence(inputs), dims=[1])
        _, h = self.gru(seq)
        return self.head(h[-1])

    def forward(self, inputs: ForecastInputs) -> Tensor:
        return torch.nn.functional.softplus(self.raw(inputs)[:, 0]) * self.cf_scale


PER_TRACE_LOG_BOUND = math.log(3.0)   # theta = theta_prior * exp(s*tanh(h)), s = ln 3
LOG_VARIANCE_BOUND = 8.0              # clamp for the standardised log-variance head


def encoder_outputs(cfg: "TrainConfig") -> int:
    """C_f(0) + change-(1) deviations + change-(3) log-variance."""
    return 1 + (3 if cfg.per_trace_params else 0) + (1 if cfg.nll_head else 0)


class LatentODEForecaster(nn.Module):
    """Recognition encoder + conservative latent ODE + separate optics.

    With ``per_trace_params`` (change 1) the encoder also emits bounded
    log-deviations ``h = [h_wash, h_plateau, h_forward]`` for the Washburn
    constant, the optical plateau product alpha*B_max, and the forward-rate
    group k_on*B_max; the optical baseline beta is the observed pre-arrival
    (t=0) intensity of each trace.  Global priors stay frozen.
    """

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = LatentStateEncoder(cfg.encoder_hidden, encoder_outputs(cfg), cfg.extra_features)
        self.core = MechanisticODE.identifiable(
            dynamics=cfg.dynamics, residual_hidden=cfg.residual_hidden,
            arrhenius=cfg.arrhenius, viscosity_wash=cfg.viscosity_wash,
        )
        self.measurement = MeasurementModel(alpha=20.0, beta=25.0)
        if cfg.per_trace_params:
            self.measurement.beta.requires_grad_(False)   # beta comes from the trace
        self.register_buffer("target_mean", torch.tensor(0.0))
        self.register_buffer("target_std", torch.tensor(1.0))
        self.last_h: Optional[Tensor] = None
        self.last_log_variance: Optional[Tensor] = None

    def encode(self, inputs: ForecastInputs) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """``C_f(0)`` [B]; change-(1) logits [B, 3]; change-(3) log-variance [B]."""
        if not (self.cfg.per_trace_params or self.cfg.nll_head):
            return self.encoder(inputs), None, None
        raw = self.encoder.raw(inputs)
        cf0 = torch.nn.functional.softplus(raw[:, 0]) * self.encoder.cf_scale
        h = raw[:, 1:4] if self.cfg.per_trace_params else None
        log_variance = (raw[:, -1].clamp(-LOG_VARIANCE_BOUND, LOG_VARIANCE_BOUND)
                        if self.cfg.nll_head else None)
        return cf0, h, log_variance

    def latents(self, inputs: ForecastInputs) -> Tuple[Tensor, Optional[Tensor]]:
        """``C_f(0)`` [B] and, with per-trace parameters, raw log-deviation logits [B, 3]."""
        cf0, h, _ = self.encode(inputs)
        return cf0, h

    def deviations(self, h: Tensor) -> Tensor:
        """Bounded log-deviations s*tanh(h): [wash, plateau, forward]."""
        return PER_TRACE_LOG_BOUND * torch.tanh(h)

    def initial_state(self, inputs: ForecastInputs) -> Tensor:
        cf0, h = self.latents(inputs)
        columns = [torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)]
        if h is not None:
            dev = self.deviations(h)
            # constant states: [log m_wash, log m_forward, log m_capacity]
            columns += [dev[:, 0], dev[:, 2], dev[:, 1]]
        return torch.stack(columns, dim=-1)

    def optics(self, inputs: ForecastInputs, C_b: Tensor) -> Tensor:
        """Linear optics; per-trace mode uses the observed pre-arrival baseline as beta.

        The optical gain alpha stays global: with per-trace capacity the plateau
        product alpha*B_max varies only through B_max (see ``_forward_per_trace``).
        """
        if not self.cfg.per_trace_params:
            return self.measurement(C_b)
        return self.measurement.alpha * C_b + inputs.I_early[:, 0]

    def integrate(
        self,
        inputs: ForecastInputs,
        t_eval: Tensor,
        *,
        use_adjoint: bool,
    ) -> Tuple[Tensor, Tensor]:
        cf0, h, log_variance = self.encode(inputs)
        columns = [torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)]
        if h is not None:
            dev = self.deviations(h)
            columns += [dev[:, 0], dev[:, 2], dev[:, 1]]
        z0 = torch.stack(columns, dim=-1)
        self.last_h, self.last_log_variance = h, log_variance
        self.core.set_covariate_tensors(inputs.T_ambient, inputs.RH)
        solver = odeint_adjoint if use_adjoint else odeint
        kwargs = dict(
            method=self.cfg.method,
            rtol=self.cfg.rtol,
            atol=self.cfg.atol,
        )
        if use_adjoint:
            kwargs.update(
                adjoint_rtol=self.cfg.adjoint_rtol,
                adjoint_atol=self.cfg.adjoint_atol,
            )
        if self.cfg.method == "rk4_fixed":
            z = rk4_integrate(self.core, z0, t_eval, self.cfg.step_size)
        else:
            z = solver(self.core, z0, t_eval, **kwargs)
        return z, self.optics(inputs, z[..., 2])

    def forward(self, inputs: ForecastInputs, t_eval: Tensor, use_adjoint: bool = True) -> Tensor:
        return self.integrate(inputs, t_eval, use_adjoint=use_adjoint)[1]

    @torch.no_grad()
    def predict(self, inputs: ForecastInputs, t_end: float = 900.0) -> np.ndarray:
        self.eval()
        t_eval = torch.tensor([0.0, float(t_end)], dtype=inputs.t.dtype)
        _, intensity = self.integrate(inputs, t_eval, use_adjoint=False)
        return as_numpy(intensity[-1])

    @torch.no_grad()
    def predict_sd(self, inputs: ForecastInputs) -> Optional[np.ndarray]:
        """Predictive endpoint SD [DN] from the change-(3) variance head (else None)."""
        if not self.cfg.nll_head:
            return None
        self.eval()
        _, _, log_variance = self.encode(inputs)
        return as_numpy(self.target_std * torch.exp(0.5 * log_variance))

    @torch.no_grad()
    def infer_cf0(self, inputs: ForecastInputs) -> np.ndarray:
        self.eval()
        return as_numpy(self.encoder(inputs))

    def validate_science(self) -> None:
        self.core.validate_frozen_priors()
        if self.core.cfg.dynamics == "physics_only":
            if any(p.requires_grad for p in self.core.residual.parameters()):
                raise RuntimeError("physics-only residual is trainable")


def count_trainable(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


@torch.no_grad()
def fit_normalization(model: LatentODEForecaster, train_bundle: D.TraceBundle, cfg: TrainConfig) -> None:
    inputs = inputs_from_bundle(train_bundle, cfg.window_s)
    model.encoder.fit_normalization(inputs)
    target = train_bundle.true_I_900.float()
    model.target_mean.copy_(target.mean())
    model.target_std.copy_(target.std().clamp_min(1e-6))
    model.measurement.beta.copy_(inputs.I_early[:, 0].mean())


def _prefix_for_epoch(bundle: D.TraceBundle, cfg: TrainConfig, epoch: int) -> ForecastInputs:
    choices = [x for x in (20.0, 30.0, 40.0, 50.0, 60.0) if cfg.prefix_min_s <= x <= cfg.window_s]
    window = choices[epoch % len(choices)] if choices else cfg.window_s
    return inputs_from_bundle(bundle, window)


def _loss(
    model: LatentODEForecaster,
    bundle: D.TraceBundle,
    inputs: ForecastInputs,
    *,
    use_adjoint: bool,
) -> Tuple[Tensor, Dict[str, float], Tensor]:
    t_eval = torch.cat([inputs.t, torch.tensor([900.0], dtype=inputs.t.dtype)])
    _, pred = model.integrate(inputs, t_eval, use_adjoint=use_adjoint)
    standardized = (pred[-1] - bundle.true_I_900) / model.target_std
    if model.cfg.nll_head:
        assert model.last_log_variance is not None
        log_variance = model.last_log_variance
        endpoint = torch.mean(0.5 * (log_variance + standardized ** 2 * torch.exp(-log_variance)))
    else:
        endpoint = torch.mean(standardized ** 2)
    reconstruction = torch.mean(
        ((pred[:-1].transpose(0, 1) - inputs.I_early) / model.encoder.I_noise) ** 2
    )
    total = model.cfg.endpoint_weight * endpoint + model.cfg.reconstruction_weight * reconstruction
    parts = {"endpoint": float(endpoint.detach()), "reconstruction": float(reconstruction.detach())}
    if model.cfg.per_trace_params and model.cfg.prior_penalty > 0.0:
        assert model.last_h is not None
        prior = torch.mean(torch.sum(model.last_h ** 2, dim=1))
        total = total + model.cfg.prior_penalty * prior
        parts["prior"] = float(prior.detach())
    if model.cfg.aphynity_weight > 0.0 and model.core.cfg.dynamics == "graybox":
        norm = residual_norm(model, inputs)
        total = total + model.cfg.aphynity_weight * norm
        parts["residual_norm"] = float(norm.detach())
    return total, parts, pred[-1]


APHYNITY_GRID_S = 30.0


def residual_norm(model: LatentODEForecaster, inputs: ForecastInputs) -> Tensor:
    """mean(r_on^2 + r_off^2) along each trace's trajectory (change 2).

    States come from a detached forward solve on a 30 s grid over 0-900 s, so
    the penalty's gradient reaches only the residual network (APHYNITY's
    min ||F_a||^2 with the trajectory held fixed).
    """
    grid = torch.arange(0.0, 900.0 + 1e-6, APHYNITY_GRID_S, dtype=inputs.t.dtype)
    with torch.no_grad():
        z0 = model.initial_state(inputs)
        model.core.set_covariate_tensors(inputs.T_ambient, inputs.RH)
        if model.cfg.method == "rk4_fixed":
            states = rk4_integrate(model.core, z0, grid, model.cfg.step_size)
        else:
            states = odeint(model.core, z0, grid, method=model.cfg.method,
                            rtol=model.cfg.rtol, atol=model.cfg.atol)
    r = model.core.residual_log_multipliers(grid[:, None], states)
    return torch.mean(torch.sum(r ** 2, dim=-1))


def training_loss(model: LatentODEForecaster, bundle: D.TraceBundle, inputs: ForecastInputs) -> Tensor:
    """Differentiable training objective shared by ``train`` and the harness."""
    return _loss(model, bundle, inputs, use_adjoint=model.cfg.method != "rk4_fixed")[0]


CURRICULUM_HORIZONS_S = (300.0, 600.0)


def curriculum_horizon(cfg: TrainConfig, epoch: int) -> Optional[float]:
    """Curriculum warm-up horizon, or ``None`` once the 900 s phase starts."""
    if not cfg.horizon_curriculum:
        return None
    phase = epoch // max(int(cfg.curriculum_phase_epochs), 1)
    return CURRICULUM_HORIZONS_S[phase] if phase < len(CURRICULUM_HORIZONS_S) else None


def trajectory_loss(model: LatentODEForecaster, bundle: D.TraceBundle, inputs: ForecastInputs, horizon_s: float) -> Tensor:
    """Warm-up objective: fit the training traces' observed intensities up to
    ``horizon_s`` from the prefix-only model inputs (labels are training data)."""
    mask = bundle.t <= horizon_s + 1e-6
    t_eval = bundle.t[mask].to(inputs.t.dtype)
    _, pred = model.integrate(inputs, t_eval, use_adjoint=model.cfg.method != "rk4_fixed")
    observed = bundle.I_obs[:, mask]
    total = torch.mean(((pred.transpose(0, 1) - observed) / model.encoder.I_noise) ** 2)
    if model.cfg.per_trace_params and model.cfg.prior_penalty > 0.0:
        total = total + model.cfg.prior_penalty * torch.mean(torch.sum(model.last_h ** 2, dim=1))
    return total


@torch.no_grad()
def evaluate_loss(model: LatentODEForecaster, bundle: D.TraceBundle, window_s: float = 60.0) -> float:
    inputs = inputs_from_bundle(bundle, window_s)
    loss, _, _ = _loss(model, bundle, inputs, use_adjoint=False)
    return float(loss)


def _combine_inputs(left: ForecastInputs, right: ForecastInputs) -> ForecastInputs:
    if not torch.equal(left.t, right.t):
        raise ValueError("WR source/reference prefixes use different time grids")
    return ForecastInputs(
        left.t,
        torch.cat([left.I_early, right.I_early], dim=0),
        torch.cat([left.T_ambient, right.T_ambient], dim=0),
        torch.cat([left.RH, right.RH], dim=0),
    )


def _systematic_indices(weights: np.ndarray, n: int) -> Tensor:
    probability = np.asarray(weights, dtype=np.float64)
    probability = probability / probability.sum()
    cdf = np.cumsum(probability)
    positions = (np.arange(n, dtype=np.float64) + 0.5) / n
    return torch.tensor(np.searchsorted(cdf, positions, side="left"), dtype=torch.long)


def _wr_resamples(train_bundle: D.TraceBundle, reference_bundle: D.TraceBundle, seed: int) -> Dict[int, Tensor]:
    """Algorithm-1 finite-sample approximation of dD_i/dP reweighting."""
    from conformal import deployable_covariates, fit_density_ratio

    reference_inputs = inputs_from_bundle(reference_bundle, 60.0)
    reference_features = deployable_covariates(reference_inputs)
    result: Dict[int, Tensor] = {}
    for group in sorted(train_bundle.groups()):
        mask = train_bundle.group_id == group
        group_inputs = ForecastInputs(
            reference_inputs.t,
            inputs_from_bundle(train_bundle, 60.0).I_early[mask],
            train_bundle.T_ambient[mask],
            train_bundle.RH[mask],
        )
        ratio = fit_density_ratio(reference_features, deployable_covariates(group_inputs), seed + group)
        result[group] = _systematic_indices(ratio.weights(reference_features), int(mask.sum()))
    return result


def _wr_training_loss(
    model: LatentODEForecaster,
    train_bundle: D.TraceBundle,
    reference_bundle: D.TraceBundle,
    train_inputs: ForecastInputs,
    reference_inputs: ForecastInputs,
    resamples: Dict[int, Tensor],
) -> Tuple[Tensor, Dict[str, float]]:
    combined = _combine_inputs(train_inputs, reference_inputs)
    t_eval = torch.cat([combined.t, torch.tensor([900.0], dtype=combined.t.dtype)])
    _, prediction = model.integrate(combined, t_eval, use_adjoint=True)
    n_train = len(train_bundle)
    train_endpoint = prediction[-1, :n_train]
    reference_endpoint = prediction[-1, n_train:]
    endpoint = torch.mean(((train_endpoint - train_bundle.true_I_900) / model.target_std) ** 2)
    reconstruction = torch.mean(
        ((prediction[:-1, :n_train].transpose(0, 1) - train_inputs.I_early) / model.encoder.I_noise) ** 2
    )
    train_scores = torch.abs(train_endpoint - train_bundle.true_I_900) / model.target_std
    reference_scores = torch.abs(reference_endpoint - reference_bundle.true_I_900) / model.target_std
    distances = []
    for group, ref_index in resamples.items():
        source = torch.sort(train_scores[train_bundle.group_id == group]).values
        weighted_reference = torch.sort(reference_scores[ref_index]).values
        distances.append(torch.mean(torch.abs(source - weighted_reference)))
    wasserstein = torch.stack(distances).mean()
    total = (
        model.cfg.endpoint_weight * endpoint
        + model.cfg.reconstruction_weight * reconstruction
        + model.cfg.wr_beta * wasserstein
    )
    return total, {
        "endpoint": float(endpoint.detach()),
        "reconstruction": float(reconstruction.detach()),
        "wasserstein": float(wasserstein.detach()),
    }


def train(
    train_bundle: D.TraceBundle,
    validation_bundle: D.TraceBundle,
    cfg: TrainConfig,
    wr_reference: Optional[D.TraceBundle] = None,
) -> Dict:
    """Fit on ``train`` and select only on a disjoint validation split."""
    torch.manual_seed(cfg.seed)
    model = LatentODEForecaster(cfg)
    fit_normalization(model, train_bundle, cfg)
    model.validate_science()

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10, min_lr=1e-5)
    best_value = float("inf")
    best_state: Optional[Dict[str, Tensor]] = None
    best_epoch = -1
    stale = 0
    history = {"train": [], "validation": [], "grad_norm": []}
    all_finite = True
    resamples = None
    if cfg.wr_beta > 0.0:
        if wr_reference is None:
            raise ValueError("wr_beta>0 requires a disjoint WR-reference bundle")
        resamples = _wr_resamples(train_bundle, wr_reference, cfg.seed)

    for epoch in range(cfg.epochs):
        model.train()
        inputs = _prefix_for_epoch(train_bundle, cfg, epoch)
        optimizer.zero_grad()
        if cfg.wr_beta > 0.0:
            assert wr_reference is not None and resamples is not None
            reference_inputs = _prefix_for_epoch(wr_reference, cfg, epoch)
            loss, _ = _wr_training_loss(
                model, train_bundle, wr_reference, inputs, reference_inputs, resamples
            )
        else:
            loss = training_loss(model, train_bundle, inputs)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
        if not torch.isfinite(norm):
            all_finite = False
            raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
        optimizer.step()
        model.validate_science()

        validation = evaluate_loss(model, validation_bundle, cfg.window_s)
        scheduler.step(validation)
        history["train"].append(float(loss.detach()))
        history["validation"].append(validation)
        history["grad_norm"].append(float(norm.detach()))
        if validation < best_value - 1e-8:
            best_value = validation
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state, strict=True)
    model.validate_science()
    return {
        "model": model,
        "cfg": cfg,
        "history": history,
        "best_validation": best_value,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train"]),
        "grads_all_finite": all_finite,
    }


def save_checkpoint(result: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model: LatentODEForecaster = result["model"]
    model.validate_science()
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "prior_signature": P.prior_signature(),
            "cfg": asdict(result["cfg"]),
            "state_dict": model.state_dict(),
            "metrics": {
                "best_validation": result["best_validation"],
                "best_epoch": result["best_epoch"],
                "epochs_run": result["epochs_run"],
            },
        },
        path,
    )


def load_checkpoint(path: Path) -> Tuple[LatentODEForecaster, TrainConfig, Dict]:
    checkpoint = torch.load(path, weights_only=False)
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("legacy/no-encoder checkpoint rejected")
    if checkpoint.get("prior_signature") != P.prior_signature():
        raise RuntimeError("checkpoint prior signature mismatch")
    cfg = TrainConfig(**checkpoint["cfg"])
    model = LatentODEForecaster(cfg)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.validate_science()
    model.eval()
    return model, cfg, checkpoint.get("metrics", {})


def information_invariance(model: LatentODEForecaster, bundle: D.TraceBundle) -> Dict[str, float]:
    """Runtime proof that metadata/post-window values cannot affect predictions."""
    inputs = inputs_from_bundle(bundle, model.cfg.window_s)
    baseline = model.predict(inputs)
    # The model never receives a bundle, so evaluation-only metadata is
    # structurally absent from the deployable input extractor.
    metadata_mutated = copy.copy(bundle)
    for field, offset in (
        ("C_f0", 10_000.0),
        ("concentration_level", 20_000.0),
        ("day", 30_000),
        ("lot", 40_000),
        ("group_id", 50_000),
        ("true_I_900", 60_000.0),
    ):
        value = getattr(bundle, field)
        setattr(metadata_mutated, field, value.clone() + offset)
    after_metadata = model.predict(
        inputs_from_bundle(metadata_mutated, model.cfg.window_s)
    )
    late_mutated = copy.copy(bundle)
    late_mutated.I_obs = bundle.I_obs.clone()
    late_mutated.I_obs[:, bundle.t > model.cfg.window_s] += 10_000.0
    after_late = model.predict(inputs_from_bundle(late_mutated, model.cfg.window_s))
    early = ForecastInputs(inputs.t, torch.flip(inputs.I_early, dims=[1]), inputs.T_ambient, inputs.RH)
    after_early = model.predict(early)
    return {
        "metadata_delta": float(np.max(np.abs(baseline - after_metadata))),
        "late_window_delta": float(np.max(np.abs(baseline - after_late))),
        "early_window_delta": float(np.max(np.abs(baseline - after_early))),
    }


if __name__ == "__main__":
    model = LatentODEForecaster(TrainConfig())
    model.validate_science()
    print(f"latent-ODE trainable parameters: {count_trainable(model)}")
    print("Input contract: ForecastInputs(t, I_early, T_ambient, RH); no concentration metadata.")
