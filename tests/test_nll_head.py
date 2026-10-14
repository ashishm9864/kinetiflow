"""Heteroscedastic Gaussian NLL heads for both families."""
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
import tcn_baseline as TCN
import train as GB
import tuner as TU


def _bundles():
    import datasets_registry as DR

    data = DR.load("main")
    fold = EV.nested_folds(data["groups"])[(0, 0)]
    inner_train, inner_val = fold.inner_folds[0]
    return TU.subset(data["bundle"], inner_train, "train"), TU.subset(data["bundle"], inner_val, "val")


def _gaussian_nll(mean, log_variance, target):
    return torch.mean(0.5 * (log_variance + (mean - target) ** 2 * torch.exp(-log_variance)))


class NLLHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val = _bundles()
        cls.inputs = inputs_from_bundle(cls.train, 60.0)

    def test_tcn_loss_is_the_gaussian_nll(self):
        torch.manual_seed(0)
        model = F.build_tcn(CFG.get("tcn_c3")[1])
        TCN.fit_normalization(model, self.train)
        with torch.no_grad():
            model.head[-1].bias.copy_(torch.tensor([0.3, -0.7]))
        model.eval()
        mean, log_variance = model.forward_dist(model.standardized(self.inputs))
        target = (self.train.true_I_900 - model.y_mean) / model.y_std
        with torch.no_grad():
            loss = TCN.training_loss(model, self.train, self.inputs)
            expected = _gaussian_nll(mean, log_variance, target)
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_hybrid_endpoint_term_is_the_gaussian_nll(self):
        torch.manual_seed(0)
        model = F.build_hybrid(CFG.get("hybrid_c3")[1], {"reconstruction_weight": 0.0})
        GB.fit_normalization(model, self.train, model.cfg)
        with torch.no_grad():
            model.encoder.head.bias[-1] = -0.4
        loss, parts, prediction = GB._loss(model, self.train, self.inputs, use_adjoint=False)
        standardized = (prediction - self.train.true_I_900) / model.target_std
        expected = _gaussian_nll(standardized, model.last_log_variance, torch.zeros_like(standardized))
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=5)

    def test_predictive_sd_is_positive_and_absent_without_head(self):
        for name, builder, fit_norm in (("hybrid_c3", F.build_hybrid, lambda m: GB.fit_normalization(m, self.train, m.cfg)),
                                        ("tcn_c3", F.build_tcn, lambda m: TCN.fit_normalization(m, self.train))):
            model = builder(CFG.get(name)[1])
            fit_norm(model)
            sd = model.predict_sd(inputs_from_bundle(self.val, 60.0))
            self.assertEqual(sd.shape, (len(self.val),))
            self.assertTrue(np.all(np.isfinite(sd)) and np.all(sd > 0))
        self.assertIsNone(F.build_tcn({}).predict_sd(self.inputs))
        self.assertIsNone(F.build_hybrid({"dynamics": "graybox"}).predict_sd(self.inputs))

    def test_variance_head_learns_level_dependent_uncertainty(self):
        """Endpoint errors grow with concentration; the TCN head should see that."""
        from scipy.stats import spearmanr

        result = F.fit("tcn", CFG.get("tcn_c3")[1], self.train, self.val, TU.DEFAULTS["tcn"], 0)
        sd = result.model.predict_sd(inputs_from_bundle(self.val, 60.0))
        rho = spearmanr(sd, self.val.concentration_level.numpy()).statistic
        self.assertGreater(rho, 0.3)

    def test_parameter_counts_stay_matched(self):
        hybrid = F.count_parameters(*CFG.get("hybrid_c3"))
        tcn = F.count_parameters(*CFG.get("tcn_c3"))
        self.assertEqual((hybrid, tcn), (5_766, 5_760))
        self.assertLessEqual(abs(hybrid - tcn) / tcn, 0.02)


if __name__ == "__main__":
    unittest.main()
