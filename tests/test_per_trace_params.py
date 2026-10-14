"""Per-trace amortized parameters."""
from __future__ import annotations

import math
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
from mechanistic_ode import MechanisticODE
import train as GB
import tuner as TU


def _bundles(n_train_groups: int = 8):
    import datasets_registry as DR

    data = DR.load("main")
    fold = EV.nested_folds(data["groups"])[(0, 0)]
    inner_train, inner_val = fold.inner_folds[0]
    return (TU.subset(data["bundle"], inner_train[:n_train_groups], "train"),
            TU.subset(data["bundle"], inner_val, "val"))


class PerTraceTests(unittest.TestCase):
    def test_zero_deviation_reproduces_the_baseline_vector_field(self):
        core = MechanisticODE.identifiable(dynamics="graybox")
        torch.manual_seed(0)
        for module in core.residual:
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, std=0.3)
        z3 = torch.tensor([[7.0, 4.0, 1.5], [5.5, 13.0, 0.2]])
        z6 = torch.cat([z3, torch.zeros(2, 3)], dim=1)
        core.set_covariate_tensors(torch.tensor([28.0, 33.0]), torch.tensor([50.0, 60.0]))
        base, augmented = core(torch.tensor(30.0), z3), core(torch.tensor(30.0), z6)
        self.assertTrue(torch.allclose(augmented[:, :3], base, rtol=0, atol=1e-7))
        self.assertTrue(torch.equal(augmented[:, 3:], torch.zeros(2, 3)))

    def test_deviations_are_bounded_by_ln3(self):
        model = GB.LatentODEForecaster(GB.TrainConfig(per_trace_params=True, residual_hidden=63))
        dev = model.deviations(torch.tensor([[-1e6, 0.0, 1e6]]))
        self.assertAlmostEqual(float(dev.abs().max()), math.log(3.0), places=6)
        self.assertEqual(float(dev[0, 1]), 0.0)

    def test_beta_is_the_observed_pre_arrival_baseline(self):
        train, val = _bundles(4)
        model = F.build_hybrid(CFG.get("hybrid_c1")[1])
        GB.fit_normalization(model, train, model.cfg)
        inputs = inputs_from_bundle(val, 60.0)
        with torch.no_grad():
            _, intensity = model.integrate(inputs, inputs.t, use_adjoint=False)
        self.assertTrue(torch.allclose(intensity[0], inputs.I_early[:, 0]))
        self.assertFalse(model.measurement.beta.requires_grad)

    def test_adjoint_gradients_reach_every_deviation_head(self):
        train, _ = _bundles(4)
        grads = {}
        for adjoint in (True, False):
            torch.manual_seed(3)
            model = F.build_hybrid(CFG.get("hybrid_c1")[1], {"prior_penalty": 0.0})
            GB.fit_normalization(model, train, model.cfg)
            with torch.no_grad():
                model.encoder.head.weight.normal_(std=0.05)
            loss, _, _ = GB._loss(model, train, inputs_from_bundle(train, 60.0), use_adjoint=adjoint)
            loss.backward()
            grads[adjoint] = model.encoder.head.weight.grad.clone()
        for row in (1, 2, 3):
            self.assertGreater(float(grads[True][row].abs().max()), 0.0, row)
        cosine = torch.nn.functional.cosine_similarity(grads[True].flatten(), grads[False].flatten(), dim=0)
        self.assertGreater(float(cosine), 0.999)

    def test_capacity_direction_is_locally_unidentifiable(self):
        """Low occupancy: trajectories barely move along the plateau direction."""
        core = MechanisticODE.identifiable(dynamics="physics_only")
        core.set_covariate_tensors(torch.tensor([30.0]), torch.tensor([55.0]))
        t = torch.linspace(0.0, 900.0, 91)

        def endpoint_trace(dev):
            z0 = torch.tensor([[5.0, 13.44, 0.0, *dev]])
            from torchdiffeq import odeint
            return odeint(core, z0, t, method="dopri5", rtol=1e-8, atol=1e-10)[:, 0, 2]

        base = endpoint_trace([0.0, 0.0, 0.0])
        forward = (endpoint_trace([0.0, 0.1, 0.0]) - base).abs().max()
        capacity = (endpoint_trace([0.0, 0.0, 0.1]) - base).abs().max()
        self.assertLess(float(capacity), 0.05 * float(forward))

    def test_unidentifiable_deviation_stays_near_zero_after_training(self):
        """Fresh simulator data with no planted mismatch: the capacity (plateau)
        direction is flat up to saturation, so under the default prior penalty
        its inferred deviation must stay near 0, below the identified ones."""
        import dataset as D
        import synthetic as S

        data = S.generate(S.SyntheticConfig(n_groups=6, mismatch_mechanism="none", seed=4242))
        bundle = D._make_bundle("fresh", list(range(len(data["I_obs"]))), data)
        spec = dict(CFG.get("hybrid_c1")[1])
        model = F.fit("hybrid", spec, bundle, None, TU.default_point("hybrid", spec), 0, epochs=100).model
        with torch.no_grad():
            _, h = model.latents(inputs_from_bundle(bundle, 60.0))
            dev = model.deviations(h).abs()
        wash, capacity, forward = dev.mean(0).tolist()
        self.assertLess(capacity, 0.15)                      # bound is ln 3 = 1.10
        self.assertLess(capacity, min(wash, forward))
        self.assertLess(float(model.deviations(h)[:, 1].std()), 0.10)

    def test_parameter_count_is_matched(self):
        count = F.count_parameters(*CFG.get("hybrid_c1"))
        self.assertEqual(count, 5_663)
        self.assertLessEqual(abs(count - 5_739) / 5_739, 0.02)


if __name__ == "__main__":
    unittest.main()
