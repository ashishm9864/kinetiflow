"""Model v2 helpers: the fit recovers a known curve, the prior pulls k, conformal quantiles."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import model_v2 as M  # noqa: E402


class ModelV2Test(unittest.TestCase):
    def test_fit_recovers_curve_and_forecast(self):
        rng = np.random.default_rng(0)
        t = np.arange(120, 600, 1.0)
        c, A, k = 70.0, 90.0, 4e-3
        y = c - A * np.exp(-k * t) + rng.normal(0, 0.5, t.size)
        f = M.fit(t, y)
        self.assertTrue(f.ok)
        self.assertAlmostEqual(f.k, k, delta=0.5e-3)
        self.assertAlmostEqual(f.predict(900.0), c - A * math.exp(-k * 900.0), delta=1.5)
        self.assertGreater(f.predict_sd(), M.SD_FLOOR_DN - 1e-9)

    def test_prior_pulls_k_on_a_short_window(self):
        rng = np.random.default_rng(1)
        t = np.arange(200, 240, 1.0)
        y = 60 - 120 * np.exp(-3e-3 * t) + rng.normal(0, 0.5, t.size)
        weak = M.fit(t, y, prior=(math.log(3e-3), 5.0))
        strong = M.fit(t, y, prior=(math.log(3e-3), 0.05))
        self.assertLess(abs(math.log(strong.k) - math.log(3e-3)), abs(math.log(weak.k) - math.log(3e-3)) + 1e-9)
        self.assertLess(strong.predict_sd(), weak.predict_sd() + 1e-9)

    def test_too_few_frames(self):
        f = M.fit(np.arange(5.0), np.zeros(5))
        self.assertFalse(f.ok)
        self.assertTrue(math.isnan(f.predict()))

    def test_conformal_quantile(self):
        self.assertTrue(math.isinf(M.conformal_quantile([1.0] * 8, 0.9)))   # needs n >= 9
        self.assertEqual(M.conformal_quantile(list(range(1, 10)), 0.9), 9.0)
        self.assertEqual(M.conformal_quantile(list(range(1, 20)), 0.9), 18.0)

    def test_population_prior_is_robust(self):
        mu, tau = M.population_prior([math.log(2e-3)] * 6 + [math.log(4e-2)])
        self.assertAlmostEqual(mu, math.log(2e-3), places=6)
        self.assertEqual(tau, M.TAU_FLOOR)
        self.assertEqual(M.population_prior([1.0]), (math.log(M.K_START), 1.5))


if __name__ == "__main__":
    unittest.main()
