"""Named datasets for the nested harness.

Each entry yields the primary bundle (all traces), its sorted group ids, and
external sets that are only ever *predicted* by final models (never used for
fitting, tuning, early stopping, standardisation, or calibration).  Generated
sets are cached under ``results/nested/datasets``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import torch

import dataset as D
import synthetic as S


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "nested" / "datasets"
HOOK_NG_ML = (1_000.0, 3_000.0, 10_000.0, 30_000.0)
_NG_PER_LEVEL = S.SyntheticConfig().nominal_mIU_per_mL / 9.3  # ng/mL per concentration level


def _levels(ng_ml) -> tuple:
    return tuple(value / _NG_PER_LEVEL for value in ng_ml)


SHIFT_SPECS: Dict[str, Callable[[], Dict[str, torch.Tensor]]] = {
    "trh": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=3_000, T_nominal=38.0,
                                                RH_nominal=75.0, seed=91_003)),
    "lot2x": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=4_000,
                                                  group_effect_scale=2.0, seed=92_001)),
    "noise2x": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=5_000,
                                                    noise_std_dn=0.8, seed=92_002)),
    "mismatch2x": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=6_000,
                                                       mismatch_scale=2.0, seed=92_003)),
    "supply": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=7_000,
                                                   mismatch_mechanism="supply", seed=92_004)),
    "conjugate": lambda: S.generate_conjugate(S.SyntheticConfig(n_groups=6, group_id_offset=8_000,
                                                                seed=92_005)),
    "highconc": lambda: S.generate(S.SyntheticConfig(n_groups=6, group_id_offset=9_000,
                                                     conc_levels=(10.0, 20.0), seed=93_001)),
}
CONJUGATE_SPECS: Dict[str, Callable[[], Dict[str, torch.Tensor]]] = {
    "hook": lambda: S.generate_conjugate(S.SyntheticConfig(
        n_groups=6, group_id_offset=11_000, conc_levels=_levels(HOOK_NG_ML), seed=94_001)),
}


def _cached(name: str, make: Callable[[], Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    path = CACHE / f"{name}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    data = make()
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)
    return data


def _bundle(name: str, data: Dict[str, torch.Tensor]) -> D.TraceBundle:
    return D._make_bundle(name, list(range(len(data["I_obs"]))), data)


def load(name: str) -> Dict:
    """Return {'bundle', 'groups', 'external', 'raw'} for a registered dataset."""
    if name == "main":
        raw = D.load()
        external = {key: _bundle(key, _cached(f"shift_{key}", make)) for key, make in SHIFT_SPECS.items()}
    elif name == "conjugate":
        raw = _cached("conjugate_main", lambda: S.generate_conjugate(S.SyntheticConfig(seed=94_000)))
        external = {key: _bundle(key, _cached(f"conjugate_{key}", make)) for key, make in CONJUGATE_SPECS.items()}
    else:
        raise KeyError(f"unknown dataset {name}")
    bundle = _bundle("all", raw)
    return {"bundle": bundle, "groups": sorted(bundle.groups()), "external": external, "raw": raw}
