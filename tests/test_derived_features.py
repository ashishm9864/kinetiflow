"""Causal SG dI/dt and front-arrival channels for both families."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import dataset as D
import families as F
import features as FT
from interfaces import ForecastInputs, inputs_from_bundle
import tcn_baseline as TCN
import train as GB


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = D.load()
        cls.bundle = D._make_bundle("all", list(range(len(data["I_obs"]))), data)
        cls.inputs = inputs_from_bundle(cls.bundle, 300.0)

    def test_sg_weights_are_causal_and_exact_for_quadratics(self):
        t = self.inputs.t
        weights = FT.causal_sg_weights(t)
        self.assertTrue(torch.equal(weights, torch.triu(weights)))      # row k > column j is zero
        quadratic = (1.0 + 0.5 * t + 0.003 * t ** 2)[None].double()
        derivative = FT.causal_sg_derivative(t.double(), quadratic)
        self.assertTrue(torch.allclose(derivative[0, 2:], (0.5 + 0.006 * t[2:]).double(), atol=1e-6))
        self.assertEqual(float(derivative[0, 0]), 0.0)

    def test_every_channel_value_depends_only_on_past_samples(self):
        noise = FT.robust_noise(self.inputs.I_early)
        base_d = FT.causal_sg_derivative(self.inputs.t, self.inputs.I_early)
        base_a = FT.arrival_channel(self.inputs.t, self.inputs.I_early, noise)
        for j in (0, 3, 6, 17, 29):
            mutated = self.inputs.I_early.clone()
            mutated[:, j + 1:] += torch.randn_like(mutated[:, j + 1:]) * 50.0
            d = FT.causal_sg_derivative(self.inputs.t, mutated)
            a = FT.arrival_channel(self.inputs.t, mutated, noise)
            self.assertTrue(torch.equal(d[:, :j + 1], base_d[:, :j + 1]), j)
            self.assertTrue(torch.equal(a[:, :j + 1], base_a[:, :j + 1]), j)

    def test_arrival_never_fires_on_blanks_and_fires_earlier_at_higher_levels(self):
        noise = FT.robust_noise(inputs_from_bundle(self.bundle, 60.0).I_early)
        arrival = FT.arrival_channel(self.inputs.t, self.inputs.I_early, noise)
        level = self.bundle.concentration_level
        self.assertFalse(bool((arrival[level == 0] > 0).any()))
        onset = {}
        for value in (0.5, 1.0, 2.0, 5.0):
            fired = arrival[level == value] > 0
            onset[value] = float(fired.float().argmax(dim=1).float().mean())
        self.assertGreater(onset[0.5], onset[1.0])
        self.assertGreater(onset[1.0], onset[5.0])

    def test_both_families_receive_identical_derived_channels(self):
        train = D._make_bundle("train", list(range(150)), D.load())
        hybrid = F.build_hybrid(CFG.get("hybrid_c5")[1])
        GB.fit_normalization(hybrid, train, hybrid.cfg)
        tcn = F.build_tcn(CFG.get("tcn_c5")[1])
        TCN.fit_normalization(tcn, train)
        self.assertAlmostEqual(float(hybrid.encoder.I_noise), float(tcn.noise_dn), places=6)
        inputs = inputs_from_bundle(self.bundle, 120.0)
        raw = tcn.raw_features(inputs)
        self.assertTrue(torch.allclose(raw[:, 4], FT.causal_sg_derivative(inputs.t, inputs.I_early)))
        self.assertTrue(torch.allclose(raw[:, 5], FT.arrival_channel(inputs.t, inputs.I_early, tcn.noise_dn)))
        sequence = hybrid.encoder.sequence(inputs)
        self.assertEqual(sequence.shape[-1], 6)
        expected = FT.arrival_channel(inputs.t, inputs.I_early, hybrid.encoder.I_noise) / FT.ARRIVAL_TIME_SCALE_S
        self.assertTrue(torch.allclose(sequence[..., 5], expected))

    def test_parameter_counts_are_matched(self):
        hybrid = F.count_parameters(*CFG.get("hybrid_c5"))
        tcn = F.count_parameters(*CFG.get("tcn_c5"))
        self.assertEqual((hybrid, tcn), (5_845, 5_871))
        self.assertLessEqual(abs(hybrid - tcn) / tcn, 0.02)


if __name__ == "__main__":
    unittest.main()
