"""Harness constants: identical budgets, schedules and tuner settings for both families."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analysis as A
import evaluate as EV
import families as F
import nested as N
import tuner as TU


class HarnessConstantsTests(unittest.TestCase):
    def test_epoch_budget_identical_for_both_families(self):
        self.assertEqual(F.EPOCH_BUDGET["hybrid"], (600, 100))
        self.assertEqual(F.EPOCH_BUDGET["tcn"], (600, 100))

    def test_prefix_curriculum_and_decision_schedule(self):
        self.assertEqual(F.PREFIX_SCHEDULE, (20.0, 30.0, 40.0, 50.0, 60.0, 90.0, 120.0, 180.0, 300.0))
        self.assertEqual(F.DECISION_TIMES, (60.0, 90.0, 120.0, 180.0, 300.0))
        self.assertEqual(A.TIMES, F.DECISION_TIMES)
        self.assertEqual(F.PRIMARY_PREFIX, 60.0)

    def test_tuner_constants(self):
        self.assertEqual(TU.N_TRIALS, 30)
        self.assertEqual(N.N_SURVIVORS, 10)
        self.assertEqual(TU.tuning_seed(2, 3), 10_203)
        self.assertEqual(TU.TUNING_TIME_CAP_S, 4 * 3600)
        self.assertEqual(F.FIT_TIME_CAP_S, 900)
        for family, names in (("hybrid", ("lr", "weight_decay", "grad_clip", "reconstruction_weight")),
                              ("tcn", ("lr", "weight_decay", "grad_clip", "dropout"))):
            space = {d.name: (d.low, d.high, d.log) for d in TU.BASE_SPACES[family]}
            self.assertEqual(tuple(space), names)
            self.assertEqual(space["lr"], (3e-4, 1e-2, True))
            self.assertEqual(space["weight_decay"], (1e-7, 1e-3, True))
            self.assertEqual(space["grad_clip"], (0.3, 3.0, True))
        self.assertEqual({d.name: (d.low, d.high, d.log) for d in TU.BASE_SPACES["tcn"]}["dropout"], (0.0, 0.3, False))

    def test_seeds_and_design(self):
        self.assertEqual(N.SEEDS, (0, 1, 2, 3, 4))
        self.assertEqual(N.REPEATS, (0, 1, 2))
        self.assertEqual(EV.NESTED_PERMUTATION_SEED, 20261011)
        self.assertEqual(A.DELTA, 0.10)
        self.assertEqual(N.DATAEFF_SIZES, (4, 8, 12, 16))
        self.assertEqual(N.EXTRAPOLATION_CUTOFF_LEVEL, 2.0)

    def test_cache_key_changes_with_the_budget(self):
        self.assertNotEqual(N.spec_hash("hybrid", {}), N.spec_hash("hybrid", {"max_epochs": 120, "patience": 25}))


if __name__ == "__main__":
    unittest.main()
