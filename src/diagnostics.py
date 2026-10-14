"""Evaluation-only diagnostics: oracles, noise floor, circularity.

Nothing in this module trains, tunes, early-stops, standardises or calibrates a
forecaster.  The oracles read planted simulator parameters that are never
available to a deployable model; they bound and decompose error only.

Oracles (all scored against the noise-free ``true_I_900`` of held-out traces)

``A0``  simulator vector field (``synthetic.TruthODE``) with every true
        parameter: a parameter-recovery sanity check (should be ~0 DN).
``A1``  the hybrid model's *physics-only* core with true per-trace
        ``C_f0``, ``k_wash*lot_wash``, ``k_on*lot_on``, optics ``alpha``/``beta``.
``A2``  the *trained* hybrid core (learned residual) with the same true values.
``B``   ``A2`` but ``C_f(0)`` inferred by the trained encoder from the prefix.
``C``   the trained hybrid with its own global parameters but true ``C_f0``.
``M``   the trained hybrid's actual forecast (encoder ``C_f0``, global params).
``P``   prefix-information reference: per-trace MAP fit of the *true simulator
        structure* to the observed 0-60 s prefix under the *true generative
        priors* (lot/optics effects), flat prior on ``C_f0 >= 0``.  It uses
        simulator knowledge no model has, but no hidden per-trace value.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torchdiffeq import odeint

import dataset as D
from interfaces import inputs_from_bundle
from mechanistic_ode import MechanisticODE
import priors as P
import synthetic


ROOT = Path(__file__).resolve().parents[1]
ORACLE_RTOL = 1e-8
ORACLE_ATOL = 1e-10


def load_with_planted_parameters(path: Path = D.DEFAULT_PATH) -> Dict[str, Tensor]:
    """Stored dataset plus planted per-trace parameters, verified bit-exact.

    The simulator is replayed from ``config.json``; the replay must reproduce
    the stored observations exactly or the planted values cannot be trusted.
    """
    stored = D.load(path)
    config = json.loads((Path(path).parent / "config.json").read_text())
    config["conc_levels"] = tuple(config["conc_levels"])
    replay = synthetic.generate(synthetic.SyntheticConfig(**config))
    for key in ("I_obs", "I_clean", "C_f0", "T_ambient", "RH", "true_I_900"):
        if not torch.equal(stored[key], replay[key]):
            raise RuntimeError(f"simulator replay does not reproduce stored {key}")
    merged = dict(stored)
    for key in ("lot_on", "lot_wash", "noise_sd"):
        merged[key] = replay[key]
    return merged


class SimulatorField(nn.Module):
    """Batched ``TruthODE`` vector field with per-trace planted parameters."""

    def __init__(self, lot_on: Tensor, lot_wash: Tensor, T: Tensor, mismatch_scale: float = 1.0):
        super().__init__()
        values = P.production_values()
        self.k_wash, self.k_on = values["k_wash"], values["k_on"]
        self.k_off, self.B_max = values["k_off"], values["B_max"]
        self.area, self.volume0 = values["capture_area_m2"], values["volume_at_L0_mL"]
        self.cross_section = values["pore_cross_section_mm2"]
        self.lot_on, self.lot_wash, self.T = lot_on, lot_wash, T
        self.scale = mismatch_scale

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        L, C_f, C_b = z.unbind(dim=-1)
        dL = (self.k_wash * self.lot_wash) / L
        volume = self.volume0 + self.cross_section * 1e-3 * (L - P.L0_MM).clamp_min(0.0)
        dvolume = self.cross_section * 1e-3 * dL
        cf = C_f.clamp_min(0.0)
        occupancy = (C_b / self.B_max).clamp(0.0, 1.0)
        cb = occupancy * self.B_max
        log_on = self.scale * (0.60 * occupancy + 0.15 * (self.T - 30.0) / 10.0)
        log_off = self.scale * (-0.30 * occupancy)
        flux = (self.k_on * self.lot_on * cf * (self.B_max - cb) * torch.exp(log_on)
                - self.k_off * cb * torch.exp(log_off))
        coupling = self.area * P.MW_HCG_G_PER_MOL / volume
        return torch.stack([dL, -(dvolume / volume) * C_f - coupling * flux, flux], dim=-1)


class PerTraceHybridCore(nn.Module):
    """The hybrid ``MechanisticODE`` equations with per-trace rate multipliers."""

    def __init__(self, core: MechanisticODE, k_wash_mult: Tensor, k_on_mult: Tensor, use_residual: bool):
        super().__init__()
        self.core = core
        self.k_wash_mult, self.k_on_mult = k_wash_mult, k_on_mult
        self.use_residual = use_residual and core.cfg.dynamics == "graybox"

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        c = self.core
        L, C_f, C_b = z.unbind(dim=-1)
        L_safe = L.clamp_min(c.eps_t)
        dL = c.k_wash * self.k_wash_mult / L_safe
        volume = c.volume_mL(L_safe)
        dvolume = c.dvolume_dt_mL_s(L_safe, dL)
        cf = C_f.clamp_min(0.0)
        occupancy = (C_b / c.B_max).clamp(0.0, 1.0)
        cb = occupancy * c.B_max
        if self.use_residual:
            raw = c.residual(c._features(t, cf, cb))
            log_mult = torch.clamp(raw * float(c.cfg.residual_log_scale), min=-4.0, max=4.0)
        else:
            log_mult = torch.zeros(cf.shape + (2,), dtype=cf.dtype)
        j_on = c.k_on * self.k_on_mult * cf * (c.B_max - cb) * torch.exp(log_mult[..., 0])
        j_off = c.k_off * cb * torch.exp(log_mult[..., 1])
        flux = j_on - j_off
        coupling = c.capture_area_m2 * P.MW_HCG_G_PER_MOL / volume
        return torch.stack([dL, -(dvolume / volume) * C_f - coupling * flux, flux], dim=-1)


def _endpoint(field: nn.Module, cf0: Tensor, alpha: Tensor, beta: Tensor, t_end: float = 900.0) -> np.ndarray:
    z0 = torch.stack([torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)], dim=-1)
    t = torch.tensor([0.0, float(t_end)], dtype=cf0.dtype)
    with torch.no_grad():
        z = odeint(field, z0, t, method="dopri5", rtol=ORACLE_RTOL, atol=ORACLE_ATOL)
    return (alpha * z[-1, :, 2] + beta).numpy().astype(np.float64)


def oracle_truth(data: Dict[str, Tensor], index: Tensor) -> np.ndarray:
    """A0: simulator field with all planted values (float64)."""
    d = {k: v[index].double() for k, v in data.items() if k in (
        "lot_on", "lot_wash", "T_ambient", "C_f0", "alpha_group", "beta_group")}
    field = SimulatorField(d["lot_on"], d["lot_wash"], d["T_ambient"])
    return _endpoint(field, d["C_f0"], d["alpha_group"], d["beta_group"])


def oracle_hybrid(
    core: MechanisticODE, data: Dict[str, Tensor], index: Tensor, *,
    use_residual: bool, cf0: Optional[Tensor] = None,
) -> np.ndarray:
    """A1/A2/B: hybrid equations with true per-trace values (float64 copy)."""
    core64 = copy.deepcopy(core).double().eval()
    core64.set_covariate_tensors(data["T_ambient"][index].double(), data["RH"][index].double())
    field = PerTraceHybridCore(
        core64, data["lot_wash"][index].double(), data["lot_on"][index].double(), use_residual,
    )
    initial = data["C_f0"][index].double() if cf0 is None else cf0.double()
    return _endpoint(field, initial, data["alpha_group"][index].double(), data["beta_group"][index].double())


def oracle_true_cf0_global_params(model, data: Dict[str, Tensor], index: Tensor) -> np.ndarray:
    """C: trained hybrid with its own global optics/rates but the true ``C_f0``."""
    core64 = copy.deepcopy(model.core).double().eval()
    core64.set_covariate_tensors(data["T_ambient"][index].double(), data["RH"][index].double())
    cf0 = data["C_f0"][index].double()
    z0 = torch.stack([torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)], dim=-1)
    with torch.no_grad():
        z = odeint(core64, z0, torch.tensor([0.0, 900.0], dtype=torch.float64),
                   method="dopri5", rtol=ORACLE_RTOL, atol=ORACLE_ATOL)
        alpha = float(model.measurement.alpha.detach())
        beta = float(model.measurement.beta.detach())
    return (alpha * z[-1, :, 2] + beta).numpy().astype(np.float64)


def prefix_map_oracle(
    data: Dict[str, Tensor],
    window_s: float = 60.0,
    cfg: Optional[synthetic.SyntheticConfig] = None,
    iterations: int = 60,
) -> Dict[str, np.ndarray]:
    """P: per-trace MAP fit of the true simulator structure to the prefix.

    Unknowns per trace: ``C_f0>=0`` (flat), ``log lot_on``, ``log lot_wash``,
    ``log alpha_mult`` (Gaussian with the true generative SDs) and ``beta``
    (Gaussian around the nominal baseline).  Observation noise is the nominal
    ``noise_std_dn``.  Only the prefix and measured T are read per trace.
    """
    cfg = cfg or synthetic.SyntheticConfig()
    mask = data["t"] <= window_s + 1e-6
    t_prefix = data["t"][mask].double()
    y = data["I_obs"][:, mask].double()
    T = data["T_ambient"].double()
    n = y.shape[0]
    sd = {"on": 0.10 * cfg.group_effect_scale, "wash": 0.08 * cfg.group_effect_scale,
          "alpha": 0.05 * cfg.group_effect_scale, "beta": 0.8 * cfg.group_effect_scale}
    # Moment initialisation: plateau ~ 3x the 60 s rise in the depletion regime.
    rise = (y[:, -1] - y[:, 0]).clamp_min(1e-3)
    cf0_init = rise * 3.0 / (cfg.alpha_true * P.production_values()["volume_at_L0_mL"]
                             / (P.production_values()["capture_area_m2"] * P.MW_HCG_G_PER_MOL))
    u_cf = torch.log(torch.expm1(cf0_init.clamp_min(1e-3)))
    params = torch.stack([
        u_cf, torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
        torch.zeros(n, dtype=torch.float64), y[:, 0].clone(),
    ], dim=1).requires_grad_(True)

    def unpack(p: Tensor):
        cf0 = torch.nn.functional.softplus(p[:, 0])
        return cf0, torch.exp(p[:, 1]), torch.exp(p[:, 2]), cfg.alpha_true * torch.exp(p[:, 3]), p[:, 4]

    def objective() -> Tensor:
        cf0, lot_on, lot_wash, alpha, beta = unpack(params)
        field = SimulatorField(lot_on, lot_wash, T, cfg.mismatch_scale)
        z0 = torch.stack([torch.full_like(cf0, P.L0_MM), cf0, torch.zeros_like(cf0)], dim=-1)
        z = odeint(field, z0, t_prefix, method="dopri5", rtol=1e-7, atol=1e-9)
        prediction = alpha[:, None] * z[..., 2].transpose(0, 1) + beta[:, None]
        nll = 0.5 * (((prediction - y) / cfg.noise_std_dn) ** 2).sum()
        prior = 0.5 * ((params[:, 1] / sd["on"]) ** 2 + (params[:, 2] / sd["wash"]) ** 2
                       + (params[:, 3] / sd["alpha"]) ** 2
                       + ((params[:, 4] - cfg.beta_true) / sd["beta"]) ** 2).sum()
        return nll + prior

    optimizer = torch.optim.LBFGS([params], lr=1.0, max_iter=iterations, history_size=50,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-10,
                                  tolerance_change=1e-14)

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    for _ in range(10):
        optimizer.step(closure)
    final = closure()
    with torch.no_grad():
        cf0, lot_on, lot_wash, alpha, beta = (v.detach() for v in unpack(params.detach()))
        field = SimulatorField(lot_on, lot_wash, T, cfg.mismatch_scale)
        endpoint = _endpoint(field, cf0, alpha, beta)
    return {"pred": endpoint, "cf0": cf0.numpy(), "lot_on": lot_on.numpy(),
            "lot_wash": lot_wash.numpy(), "alpha": alpha.numpy(), "beta": beta.numpy(),
            "objective": float(final.detach()), "grad_norm": float(params.grad.norm())}


def posterior_mean_oracle(
    data: Dict[str, Tensor],
    window_s: float = 60.0,
    cfg: Optional[synthetic.SyntheticConfig] = None,
    n_draws: int = 4000,
    seed: int = 0,
    chunk: int = 25,
) -> Dict[str, np.ndarray]:
    """P*: approximate posterior-mean endpoint under the true generative model.

    Rao-Blackwellised importance sampling: lot/optics effects are drawn from
    their true priors; given a draw, the prefix is linear in ``C_f0`` (unit
    response at ``C_f0=1``; the planted occupancy terms are <3% even at the top
    level), so ``C_f0>=0`` (flat prior) is integrated analytically as a
    truncated Gaussian.  This approximates the minimum-RMSE predictor given
    the prefix, T and the simulator; it is a reference, not a deployable model.
    """
    from scipy.stats import norm

    cfg = cfg or synthetic.SyntheticConfig()
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randn(n_draws, 4, generator=generator, dtype=torch.float64)
    scale = cfg.group_effect_scale
    lot_on = torch.exp(0.10 * scale * draws[:, 0])
    lot_wash = torch.exp(0.08 * scale * draws[:, 1])
    alpha = cfg.alpha_true * torch.exp(0.05 * scale * draws[:, 2])
    beta = cfg.beta_true + 0.8 * scale * draws[:, 3]
    mask = data["t"] <= window_s + 1e-6
    t_eval = torch.cat([data["t"][mask].double(), torch.tensor([900.0], dtype=torch.float64)])
    y_all = data["I_obs"][:, mask].double()
    sigma = cfg.noise_std_dn
    predictions, ess = [], []
    for start in range(0, y_all.shape[0], chunk):
        stop = min(start + chunk, y_all.shape[0])
        n = stop - start
        T = data["T_ambient"][start:stop].double().repeat_interleave(n_draws)
        field = SimulatorField(lot_on.repeat(n), lot_wash.repeat(n), T, cfg.mismatch_scale)
        z0 = torch.zeros(n * n_draws, 3, dtype=torch.float64)
        z0[:, 0], z0[:, 1] = P.L0_MM, 1.0
        with torch.no_grad():
            z = odeint(field, z0, t_eval, method="dopri5", rtol=1e-7, atol=1e-10)
        unit = z[..., 2].transpose(0, 1).reshape(n, n_draws, -1)          # [n, K, W+1]
        x = alpha[None, :, None] * unit[..., :-1]                           # [n, K, W]
        r = y_all[start:stop, None, :] - beta[None, :, None]               # [n, K, W]
        xx = (x * x).sum(-1).clamp_min(1e-12)
        xr = (x * r).sum(-1)
        mean_c = xr / xx
        sd_c = sigma / torch.sqrt(xx)
        a = (mean_c / sd_c).numpy()
        log_w = (-(r * r).sum(-1) + xr * xr / xx).numpy() / (2 * sigma ** 2)
        log_w += np.log(sd_c.numpy()) + norm.logcdf(a)
        cf_mean = mean_c.numpy() + sd_c.numpy() * np.exp(norm.logpdf(a) - norm.logcdf(a))
        endpoint = beta.numpy()[None, :] + (alpha[None, :] * unit[..., -1]).numpy() * cf_mean
        w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        predictions.append((w * endpoint).sum(axis=1))
        ess.append(1.0 / (w ** 2).sum(axis=1))
    return {"pred": np.concatenate(predictions), "ess": np.concatenate(ess)}


def _split_job(split_seed: int) -> pd.DataFrame:
    """Train the unmodified baseline hybrid for one split and score oracles."""
    torch.set_num_threads(1)
    import evaluate as EV
    import train as GB

    data = load_with_planted_parameters()
    roles = D.grouped_role_split(data, split_seed)
    started = time.time()
    result = GB.train(roles["train"], roles["validation"], EV._gb_config("graybox", 120, 25))
    model = result["model"]
    test = roles["test"]
    index = test.idx
    inputs = inputs_from_bundle(test, 60.0)
    with torch.no_grad():
        encoder_cf0 = model.encoder(inputs).double()
    frame = pd.DataFrame({
        "split_seed": split_seed,
        "idx": index.numpy(),
        "group_id": test.group_id.numpy(),
        "level": test.concentration_level.numpy(),
        "true_I_900": test.true_I_900.double().numpy(),
        "M_model": model.predict(inputs),
        "A1_physics_core_true_params": oracle_hybrid(model.core, data, index, use_residual=False),
        "A2_trained_core_true_params": oracle_hybrid(model.core, data, index, use_residual=True),
        "B_true_params_encoder_cf0": oracle_hybrid(
            model.core, data, index, use_residual=True, cf0=encoder_cf0),
        "C_true_cf0_global_params": oracle_true_cf0_global_params(model, data, index),
        "encoder_cf0": encoder_cf0.numpy(),
        "true_cf0": data["C_f0"][index].double().numpy(),
        "train_seconds": time.time() - started,
    })
    return frame


def circularity_report() -> Dict:
    """Structural comparison of ``synthetic.TruthODE`` and ``MechanisticODE``."""
    values = P.production_values()
    data = load_with_planted_parameters()
    occupancy_max = float((data["I_clean"][:, -1] - data["beta_group"]).max()
                          / data["alpha_group"].min() / values["B_max"])
    T = data["T_ambient"]
    log_on = 0.60 * occupancy_max + 0.15 * (T - 30.0) / 10.0
    return {
        "same_state_and_units": True,
        "shared_equations": [
            "Lucas-Washburn dL/dt = k_wash/L (truth multiplies k_wash by per-group lot_wash)",
            "volume V(L) = V0 + pore_cross_section*(L-L0)",
            "Langmuir flux J = k_on*C_f*(B_max-C_b) - k_off*C_b with identical frozen priors",
            "bulk coupling dC_f/dt = -(dV/V)C_f - (A*MW/V)J (identical mass balance)",
            "linear optics I = alpha*C_b + beta (truth: per-group alpha, beta)",
        ],
        "truth_only_terms": [
            "per-group lot_on multiplier on k_on (lognormal SD 0.10)",
            "per-group lot_wash multiplier on k_wash (lognormal SD 0.08)",
            "in-family log-multipliers log_on=0.60*occupancy+0.15*(T-30)/10, log_off=-0.30*occupancy",
        ],
        "rh_affects_truth": False,
        "mismatch_inputs_subset_of_residual_inputs": True,
        "max_planted_occupancy": occupancy_max,
        "max_abs_log_on_mismatch": float(log_on.abs().max()),
        "frozen_priors_identical": True,
        "verdict": "circular: the simulator is the hybrid's own ODE family with frozen priors; the "
                   "planted mismatch lies inside the residual's input/output space",
    }


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def run(n_splits: int, workers: int, out: Path) -> Dict:
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = load_with_planted_parameters()
    everything = torch.arange(len(data["I_obs"]))
    a0 = oracle_truth(data, everything)
    started = time.time()
    p_oracle = prefix_map_oracle(data, iterations=200)
    p_seconds = time.time() - started
    pm_oracle = posterior_mean_oracle(data)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(_split_job, range(n_splits)))
    per_trace = pd.concat(frames, ignore_index=True)
    per_trace["A0_truth_field"] = a0[per_trace.idx.to_numpy()]
    per_trace["P_prefix_map_true_structure"] = p_oracle["pred"][per_trace.idx.to_numpy()]
    per_trace["Pstar_posterior_mean_true_structure"] = pm_oracle["pred"][per_trace.idx.to_numpy()]
    per_trace.to_csv(out / "oracle_per_trace.csv", index=False)

    columns = [c for c in per_trace.columns if c[:2] in {"A0", "A1", "A2", "B_", "C_", "M_", "P_", "Ps"}]
    by_split = per_trace.groupby("split_seed").apply(
        lambda f: pd.Series({c: _rmse(f[c], f.true_I_900) for c in columns}), include_groups=False)
    by_level = per_trace.groupby("level").apply(
        lambda f: pd.Series({c: _rmse(f[c], f.true_I_900) for c in columns}), include_groups=False)
    noise = data["noise_sd"].double().numpy()
    summary = {
        "n_splits": n_splits,
        "rmse_mean_over_splits": by_split.mean().to_dict(),
        "rmse_sd_over_splits": by_split.std(ddof=1).to_dict(),
        "rmse_by_level_pooled": by_level.to_dict(),
        "cf0_rmse_encoder_ng_ml": _rmse(per_trace.encoder_cf0, per_trace.true_cf0),
        "prefix_map_all_traces_rmse": _rmse(p_oracle["pred"], data["true_I_900"].double().numpy()),
        "prefix_map_seconds": p_seconds,
        "prefix_map_final_grad_norm": p_oracle["grad_norm"],
        "posterior_mean_all_traces_rmse": _rmse(pm_oracle["pred"], data["true_I_900"].double().numpy()),
        "posterior_mean_ess_median": float(np.median(pm_oracle["ess"])),
        "posterior_mean_ess_min": float(np.min(pm_oracle["ess"])),
        "noise_floor": {
            "observation_noise_sd_at_900s_mean": float(noise.mean()),
            "observation_noise_sd_at_900s_min": float(noise.min()),
            "observation_noise_sd_at_900s_max": float(noise.max()),
            "rmse_of_single_noisy_900s_reading": _rmse(
                data["I_obs"][:, -1].double().numpy(), data["true_I_900"].double().numpy()),
            "note": "the scored target true_I_900 is the noise-free simulator endpoint",
        },
        "circularity": circularity_report(),
    }
    (out / "oracle_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    by_split.to_csv(out / "oracle_rmse_by_split.csv")
    by_level.to_csv(out / "oracle_rmse_by_level.csv")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "diagnostics")
    args = parser.parse_args()
    summary = run(args.splits, args.workers, args.out)
    print(json.dumps({k: summary[k] for k in ("rmse_mean_over_splits", "noise_floor")}, indent=2))


if __name__ == "__main__":
    main()
