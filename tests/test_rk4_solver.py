"""Fixed-step RK4 (discretize-then-optimize), restarts, horizon curriculum."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torchdiffeq import odeint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import dataset as D
import families as F
from interfaces import inputs_from_bundle
from mechanistic_ode import MechanisticODE, rk4_integrate
import train as GB
import tuner as TU


def _perturbed_core(seed=0):
    core = MechanisticODE.identifiable(dynamics="graybox").double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in core.residual:
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(torch.randn(module.weight.shape, generator=generator, dtype=torch.float64) * 0.3)
    core.set_covariate_tensors(torch.tensor([27.0, 33.0, 30.0], dtype=torch.float64),
                               torch.tensor([45.0, 65.0, 55.0], dtype=torch.float64))
    return core


class SolverTests(unittest.TestCase):
    def test_rk4_one_second_agrees_with_dopri5_rtol_1e7(self):
        core = _perturbed_core()
        t = torch.tensor([0.0, 10.0, 60.0, 300.0, 900.0], dtype=torch.float64)
        for z0 in (torch.tensor([[5.0, 13.44, 0.0], [5.0, 1.34, 0.0], [5.0, 5.4, 0.0]], dtype=torch.float64),
                   torch.tensor([[5.0, 13.44, 0.0, 0.3, -0.5, 0.2], [5.0, 1.34, 0.0, -0.2, 0.4, 0.0],
                                 [5.0, 5.4, 0.0, 0.0, 0.0, -0.3]], dtype=torch.float64)):
            with torch.no_grad():
                reference = odeint(core, z0, t, method="dopri5", rtol=1e-7, atol=1e-9)
                fixed = rk4_integrate(core, z0, t, 1.0)
            # 20 DN per nmol/m^2: 5e-5 nmol/m^2 is 1e-3 DN in the optical signal.
            self.assertLess(float((fixed[..., 2] - reference[..., 2]).abs().max()), 5e-5)
            self.assertLess(float((fixed[..., 1] - reference[..., 1]).abs().max()), 1e-4)

    def test_off_grid_times_are_rejected(self):
        core = _perturbed_core()
        with self.assertRaises(ValueError):
            rk4_integrate(core, torch.zeros(3, 3, dtype=torch.float64) + 5.0,
                          torch.tensor([0.0, 2.5], dtype=torch.float64), 1.0)

    def test_gradients_are_exact_derivatives_of_the_discrete_solver(self):
        core = _perturbed_core(1)
        t = torch.tensor([0.0, 30.0, 120.0], dtype=torch.float64)
        z0 = torch.tensor([[5.0, 8.0, 0.0], [5.0, 3.0, 0.0], [5.0, 1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        rk4_integrate(core, z0, t, 1.0)[-1, :, 2].sum().backward()
        eps = 1e-6
        for row in range(3):
            plus, minus = z0.detach().clone(), z0.detach().clone()
            plus[row, 1] += eps
            minus[row, 1] -= eps
            with torch.no_grad():
                numeric = (rk4_integrate(core, plus, t, 1.0)[-1, :, 2].sum()
                           - rk4_integrate(core, minus, t, 1.0)[-1, :, 2].sum()) / (2 * eps)
            self.assertAlmostEqual(float(z0.grad[row, 1]), float(numeric), places=6)


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = D.load()
        cls.train = D._make_bundle("train", list(range(0, 300, 10)), data)
        cls.val = D._make_bundle("val", list(range(5, 300, 10)), data)

    def test_horizon_schedule(self):
        cfg = GB.TrainConfig(horizon_curriculum=True, curriculum_phase_epochs=60)
        self.assertEqual([GB.curriculum_horizon(cfg, e) for e in (0, 59, 60, 119, 120, 500)],
                         [300.0, 300.0, 600.0, 600.0, None, None])
        self.assertIsNone(GB.curriculum_horizon(GB.TrainConfig(), 0))

    def test_warmup_targets_are_training_observations_up_to_the_horizon_only(self):
        model = F.build_hybrid({"dynamics": "graybox", "method": "rk4_fixed", "horizon_curriculum": True})
        GB.fit_normalization(model, self.train, model.cfg)
        inputs = inputs_from_bundle(self.train, 60.0)
        with torch.no_grad():
            before = GB.trajectory_loss(model, self.train, inputs, 300.0)
            later = D._make_bundle("train", list(range(0, 300, 10)), D.load())
            later.I_obs = later.I_obs.clone()
            later.I_obs[:, later.t > 300.0] += 1e4
            after = GB.trajectory_loss(model, later, inputs, 300.0)
        self.assertEqual(float(before), float(after))

    def test_checkpoints_start_after_the_warmup_and_restarts_pick_the_best(self):
        spec = {"dynamics": "graybox", "method": "rk4_fixed", "horizon_curriculum": True,
                "curriculum_phase_epochs": 2, "max_epochs": 7, "patience": 3}
        result = F.fit("hybrid", dict(spec, restarts=2), self.train, self.val, TU.DEFAULTS["hybrid"], 0)
        self.assertGreaterEqual(result.best_epoch, 4)
        singles = [F.fit_hybrid(spec, self.train, self.val, TU.DEFAULTS["hybrid"], seed, epochs=7, patience=3)
                   for seed in (0, 1000)]
        self.assertAlmostEqual(result.best_val_rmse, min(r.best_val_rmse for r in singles), places=10)

    def test_parameter_count_unchanged(self):
        family, spec = CFG.get("hybrid_c6")
        self.assertEqual(F.count_parameters(family, spec), 5_749)


if __name__ == "__main__":
    unittest.main()
