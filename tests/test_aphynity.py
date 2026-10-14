"""APHYNITY minimal-norm residual."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import evaluate as EV
import families as F
from interfaces import inputs_from_bundle
import train as GB
import tuner as TU


def _train_bundle():
    import datasets_registry as DR

    data = DR.load("main")
    fold = EV.nested_folds(data["groups"])[(0, 0)]
    return TU.subset(data["bundle"], fold.inner_folds[0][0][:4], "train")


def _perturb_residual(model, std=0.2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.core.residual:
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(torch.randn(module.weight.shape, generator=generator) * std)


class AphynityTests(unittest.TestCase):
    def setUp(self):
        self.train = _train_bundle()
        self.inputs = inputs_from_bundle(self.train, 60.0)

    def _model(self, weight):
        model = F.build_hybrid(CFG.get("hybrid_c2")[1], {"aphynity_weight": weight})
        GB.fit_normalization(model, self.train, model.cfg)
        return model

    def test_penalty_vanishes_with_zero_residual_and_weight_zero_is_baseline(self):
        model = self._model(0.5)
        self.assertEqual(float(GB.residual_norm(model, self.inputs)), 0.0)
        torch.manual_seed(1)
        base = F.build_hybrid({"dynamics": "graybox"})
        torch.manual_seed(1)
        off = F.build_hybrid(CFG.get("hybrid_c2")[1], {"aphynity_weight": 0.0})
        for m in (base, off):
            GB.fit_normalization(m, self.train, m.cfg)
            _perturb_residual(m)
        a, _, _ = GB._loss(base, self.train, self.inputs, use_adjoint=False)
        b, _, _ = GB._loss(off, self.train, self.inputs, use_adjoint=False)
        self.assertEqual(float(a), float(b))

    def test_penalty_gradient_reaches_only_the_residual_network(self):
        model = self._model(1.0)
        _perturb_residual(model)
        norm = GB.residual_norm(model, self.inputs)
        self.assertGreater(float(norm.detach()), 0.0)
        norm.backward()
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if name.startswith("core.residual"):
                self.assertIsNotNone(grad, name)
            else:
                self.assertTrue(grad is None or float(grad.abs().max()) == 0.0, name)

    def test_residual_outputs_match_the_vector_field(self):
        model = self._model(1.0)
        _perturb_residual(model)
        core = model.core
        core.set_covariate_tensors(self.inputs.T_ambient[:3], self.inputs.RH[:3])
        z = torch.tensor([[6.0, 4.0, 2.0], [7.0, 1.0, 0.5], [5.2, 9.0, 3.0]])
        _, diag = core.reaction_flux(torch.tensor(40.0), z[:, 1], z[:, 2])
        self.assertTrue(torch.allclose(core.residual_log_multipliers(torch.tensor(40.0), z), diag["raw"]))

    def test_training_with_the_penalty_shrinks_the_residual(self):
        norms = {}
        for weight in (0.0, 1.0):
            torch.manual_seed(0)
            model = self._model(weight)
            _perturb_residual(model, std=0.3)
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
            for _ in range(15):
                optimizer.zero_grad()
                GB.training_loss(model, self.train, self.inputs).backward()
                optimizer.step()
            with torch.no_grad():
                norms[weight] = float(GB.residual_norm(model, self.inputs))
        self.assertLess(norms[1.0], 0.5 * norms[0.0])


if __name__ == "__main__":
    unittest.main()
