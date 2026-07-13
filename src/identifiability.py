"""Local practical identifiability for the deployable early-window inverse problem.

Unlike the original analysis, this module does not assume the unknown initial
concentration is supplied.  It analyzes four nonzero 0--60 s optical traces
jointly, with shared physics/optics and one unknown ``C_f0`` per trace, in the
production convention ``C_f [ng/mL]`` and ``C_b``, ``B_max [nmol/m^2]``.

The calculation is local and sensitivity-based.  It justifies conservative
freezing; it does not establish that any frozen literature constant is the true
constant of a commercial strip.  Singular directions receive infinite, not
pseudoinverse-derived finite, uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torchdiffeq import odeint

import priors as P


ANALYSIS_DTYPE = torch.float64
CONC_FACTOR = 1e-6 / P.MW_HCG_G_PER_MOL
LEVELS = (0.5, 1.0, 2.0, 5.0)
CF0_VALUES = tuple(P.mIU_per_mL_to_ng_per_mL(25.0 * level) for level in LEVELS)
SHARED_NAMES = ("k_wash", "k_on", "k_off", "B_max", "alpha", "beta")
PRACTICAL_RANK_RTOL = 1e-8


@dataclass(frozen=True)
class IdentifiabilityResult:
    names: Tuple[str, ...]
    rank: int
    n_parameters: int
    condition_number: float
    practical_rank_rtol: float
    singular_values: Tuple[float, ...]
    null_directions: Tuple[Dict, ...]
    infinite_uncertainty: Tuple[str, ...]
    selected_correlations: Dict[str, float]

    def as_dict(self) -> Dict:
        return {
            "names": list(self.names),
            "rank": self.rank,
            "n_parameters": self.n_parameters,
            "condition_number": (
                self.condition_number if np.isfinite(self.condition_number) else None
            ),
            "condition_number_is_infinite": not np.isfinite(self.condition_number),
            "practical_rank_rtol": self.practical_rank_rtol,
            "singular_values": list(self.singular_values),
            "null_directions": list(self.null_directions),
            "infinite_uncertainty": list(self.infinite_uncertainty),
            "selected_correlations": self.selected_correlations,
        }


def nominal_parameters(two_compartment: bool = False) -> Tuple[Tuple[str, ...], Tensor]:
    values = P.production_values()
    names: List[str] = list(SHARED_NAMES)
    nominal: List[float] = [
        values["k_wash"], values["k_on"], values["k_off"], values["B_max"], 20.0, 25.0,
    ]
    if two_compartment:
        names.insert(2, "k_m")
        nominal.insert(2, P.K_M.central)
    for index, cf0 in enumerate(CF0_VALUES):
        names.append(f"C_f0[{index}]")
        nominal.append(cf0)
    return tuple(names), torch.log(torch.tensor(nominal, dtype=ANALYSIS_DTYPE))


def _effective_k_on(k_on_model: Tensor, B_max_nmol_m2: Tensor, k_m_m_s: Tensor) -> Tensor:
    k_on_M = k_on_model / CONC_FACTOR
    k_on_si = k_on_M * 1e-3
    bmax_mol_m2 = B_max_nmol_m2 * 1e-9
    effective_si = k_on_si * k_m_m_s / (k_on_si * bmax_mol_m2 + k_m_m_s)
    return effective_si * 1e3 * CONC_FACTOR


def simulate(log_theta: Tensor, t_eval: Tensor, names: Sequence[str]) -> Tensor:
    """Return concatenated early optical traces for all unknown concentrations."""
    parameter = {name: torch.exp(log_theta[i]) for i, name in enumerate(names)}
    values = P.production_values()
    k_on = parameter["k_on"]
    if "k_m" in parameter:
        k_on = _effective_k_on(k_on, parameter["B_max"], parameter["k_m"])
    outputs = []
    for trace_index in range(len(CF0_VALUES)):
        z0 = torch.stack([
            torch.as_tensor(P.L0_MM, dtype=log_theta.dtype, device=log_theta.device),
            parameter[f"C_f0[{trace_index}]"],
            torch.as_tensor(0.0, dtype=log_theta.dtype, device=log_theta.device),
        ])

        def field(t: Tensor, z: Tensor) -> Tensor:
            del t
            L, C_f, C_b = z.unbind(dim=-1)
            dL = parameter["k_wash"] / L.clamp_min(1e-9)
            volume = values["volume_at_L0_mL"] + values["pore_cross_section_mm2"] * 1e-3 * (
                L - P.L0_MM
            ).clamp_min(0.0)
            dvolume = values["pore_cross_section_mm2"] * 1e-3 * dL
            flux = k_on * C_f * (parameter["B_max"] - C_b) - parameter["k_off"] * C_b
            coupling = values["capture_area_m2"] * P.MW_HCG_G_PER_MOL / volume
            return torch.stack([
                dL,
                -(dvolume / volume) * C_f - coupling * flux,
                flux,
            ])

        state = odeint(field, z0, t_eval, method="dopri5", rtol=1e-8, atol=1e-10)
        outputs.append(parameter["alpha"] * state[:, 2] + parameter["beta"])
    return torch.cat(outputs)


def sensitivity_matrix(
    t_eval: Tensor,
    *,
    two_compartment: bool = False,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    names, nominal = nominal_parameters(two_compartment)
    nominal.requires_grad_(True)
    output = simulate(nominal, t_eval, names)
    rows = []
    for value in output:
        (gradient,) = torch.autograd.grad(value, nominal, retain_graph=True)
        rows.append(gradient)
    return torch.stack(rows).detach().numpy(), names


def _column_correlation(matrix: np.ndarray, names: Sequence[str], left: str, right: str) -> float:
    a = matrix[:, names.index(left)]
    b = matrix[:, names.index(right)]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def analyze(
    matrix: np.ndarray,
    names: Sequence[str],
    *,
    practical_rank_rtol: float = PRACTICAL_RANK_RTOL,
) -> IdentifiabilityResult:
    if not 0.0 < practical_rank_rtol < 1.0:
        raise ValueError("practical_rank_rtol must lie strictly between zero and one")
    scaled = matrix / np.maximum(np.linalg.norm(matrix, axis=0, keepdims=True), 1e-15)
    _, singular, vh = np.linalg.svd(scaled, full_matrices=False)
    tolerance = singular[0] * practical_rank_rtol
    rank = int(np.sum(singular > tolerance))
    condition = float("inf") if singular[-1] <= tolerance else float(singular[0] / singular[-1])
    null_directions = []
    infinite_names = set()
    for singular_index in range(rank, len(names)):
        direction = vh[singular_index]
        direction = direction / max(np.max(np.abs(direction)), 1e-15)
        affected = tuple(
            name for name, loading in zip(names, direction) if abs(loading) >= 0.10
        )
        infinite_names.update(affected)
        null_directions.append({
            "relative_singular_value": float(singular[singular_index] / singular[0]),
            "loadings": {
                name: float(value) for name, value in zip(names, direction)
            },
            "infinite_uncertainty": list(affected),
        })
    correlations = {
        "B_max<->alpha": _column_correlation(scaled, names, "B_max", "alpha"),
        "k_on<->B_max": _column_correlation(scaled, names, "k_on", "B_max"),
    }
    if "k_m" in names:
        correlations["k_on<->k_m"] = _column_correlation(scaled, names, "k_on", "k_m")
    return IdentifiabilityResult(
        names=tuple(names),
        rank=rank,
        n_parameters=len(names),
        condition_number=condition,
        practical_rank_rtol=practical_rank_rtol,
        singular_values=tuple(map(float, singular)),
        null_directions=tuple(null_directions),
        infinite_uncertainty=tuple(name for name in names if name in infinite_names),
        selected_correlations=correlations,
    )


def run_analysis(output_json: str | Path | None = None) -> Dict[str, Dict]:
    time = torch.linspace(0.0, 60.0, 7, dtype=ANALYSIS_DTYPE)
    single_matrix, single_names = sensitivity_matrix(time, two_compartment=False)
    two_matrix, two_names = sensitivity_matrix(time, two_compartment=True)
    results = {
        "early_unknown_cf0": analyze(single_matrix, single_names).as_dict(),
        "early_unknown_cf0_two_compartment": analyze(two_matrix, two_names).as_dict(),
        "interpretation": {
            "scope": "local practical identifiability of the corrected synthetic decoder",
            "policy": "k_on, k_off, and B_max remain frozen regardless of numerical rank",
            "practical_rank_rtol": PRACTICAL_RANK_RTOL,
            "warning": "this does not validate literature priors on a commercial strip",
        },
    }
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


if __name__ == "__main__":
    result = run_analysis(Path(__file__).resolve().parents[1] / "results" / "identifiability.json")
    for name in ("early_unknown_cf0", "early_unknown_cf0_two_compartment"):
        item = result[name]
        condition = item["condition_number"]
        condition_text = "infinite" if condition is None else f"{condition:.3e}"
        print(f"{name}: rank={item['rank']}/{item['n_parameters']} condition={condition_text}")
        print(f"  correlations={item['selected_correlations']}")
        print(f"  infinite uncertainty={item['infinite_uncertainty']}")
    two_corr = result["early_unknown_cf0_two_compartment"]["selected_correlations"]["k_on<->k_m"]
    assert abs(two_corr) > 0.999999
    assert {"k_on", "k_m"}.issubset(
        result["early_unknown_cf0_two_compartment"]["infinite_uncertainty"]
    )
    print("IDENTIFIABILITY: freeze policy preserved; unknown C_f0 included")
