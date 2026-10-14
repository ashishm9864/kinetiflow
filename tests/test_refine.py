"""Test-time C_f(0) refinement."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import evaluate as EV
import families as F
from interfaces import inputs_from_bundle
import refine as R
import train as GB
import tuner as TU

ALLOWED = {"t", "I_obs", "T_ambient", "RH"}


class GuardedBundle:
    """Exposes only deployable fields; any other attribute access fails the test."""

    def __init__(self, bundle):
        object.__setattr__(self, "_bundle", bundle)

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise AssertionError(f"E1 refinement read forbidden field {name!r}")
        return getattr(object.__getattribute__(self, "_bundle"), name)


def _model_and_bundle():
    import datasets_registry as DR

    data = DR.load("main")
    fold = EV.nested_folds(data["groups"])[(0, 0)]
    train = TU.subset(data["bundle"], fold.train_groups, "train")
    test = TU.subset(data["bundle"], fold.test_groups[:1], "test")
    family, spec = CFG.get("hybrid_base")
    model = F.build_hybrid(spec, seed=0)
    GB.fit_normalization(model, train, model.cfg)
    keep = torch.tensor([0, 4, 8, 13])
    small = TU.D.TraceBundle(
        name="small", idx=test.idx[keep], t=test.t, I_obs=test.I_obs[keep].clone(), C_f0=test.C_f0[keep],
        T_ambient=test.T_ambient[keep], RH=test.RH[keep], day=test.day[keep], lot=test.lot[keep],
        group_id=test.group_id[keep], concentration_level=test.concentration_level[keep],
        true_I_900=test.true_I_900[keep])
    return model, small


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model, cls.bundle = _model_and_bundle()

    def test_post_prefix_perturbation_does_not_change_output(self):
        window = 60.0
        reference = R.refine_bundle(self.model, self.bundle, window)
        after = self.bundle.t > window + 1e-6
        self.assertTrue(bool(after.any()))
        perturbed = TU.D.TraceBundle(**{**vars(self.bundle), "I_obs": self.bundle.I_obs.clone()})
        perturbed.I_obs[:, after] += 250.0 * torch.randn_like(perturbed.I_obs[:, after])
        changed = R.refine_bundle(self.model, perturbed, window)
        for key in ("log_cf0", "pred", "misfit"):
            np.testing.assert_array_equal(reference[key], changed[key])

    def test_never_reads_endpoint_concentration_or_simulator_parameters(self):
        out = R.refine_bundle(self.model, GuardedBundle(self.bundle), 60.0)
        self.assertEqual(out["pred"].shape, (len(self.bundle.I_obs),))
        self.assertTrue(np.all(np.isfinite(out["pred"])))
        with self.assertRaises(TypeError):
            R.refine_cf0(self.model, self.bundle)       # a full bundle is refused

    def test_refined_misfit_not_worse_than_encoder_and_in_range(self):
        out = R.refine_bundle(self.model, self.bundle, 60.0)
        lo, hi = np.log(R.CF0_RANGE_NG_ML)
        self.assertTrue(np.all((out["log_cf0"] >= lo - 1e-5) & (out["log_cf0"] <= hi + 1e-5)))
        clipped = np.clip(out["log_cf0_encoder"], lo, hi)
        inputs = inputs_from_bundle(self.bundle, 60.0)
        with torch.no_grad():
            m_clipped = R.prefix_misfit(self.model, inputs, torch.tensor(clipped, dtype=torch.float32)).numpy()
        self.assertTrue(np.all(out["misfit"] <= m_clipped + 1e-5))

    def test_weights_unchanged(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        R.refine_bundle(self.model, self.bundle, 60.0)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)


if __name__ == "__main__":
    unittest.main()
