"""Guardrails for the accuracy-ablation conformal variants and the analysis layer.

* normalised SCP / Mondrian SCP reach nominal marginal coverage model-free;
* Mondrian bins use the predicted endpoint only (no concentration argument);
* the sequential schedule decides at the first passing time and matches the
  existing evaluator's rule;
* the stop-rule metrics never read test-group arrays;
* paired statistics and Holm adjustment are correct on known inputs.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analysis as A
import conformal as C
import evaluate as EV


def _world(n, rng):
    x = rng.normal(size=n)
    scale = 0.5 + 1.5 * np.abs(x)
    target = 50.0 + 10.0 * x + scale * rng.normal(size=n)
    return {"prediction": 50.0 + 10.0 * x, "scale": scale, "target": target}


class VariantCoverageTests(unittest.TestCase):
    def test_normalized_and_mondrian_reach_nominal_coverage(self):
        rng = np.random.default_rng(11)
        coverage = {"NSCP": [], "Mondrian": []}
        widths = {"SCP": [], "NSCP": []}
        for _ in range(40):
            cal, test = _world(60, rng), _world(400, rng)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nscp = C.fit_normalized_scp(cal["prediction"], cal["target"], cal["scale"])
                mondrian = C.fit_mondrian_scp(cal["prediction"], cal["target"])
                scp = C.fit_scp(cal["prediction"], cal["target"])
            for name, (lo, hi) in (("NSCP", nscp.interval(test["prediction"], test["scale"])),
                                   ("Mondrian", mondrian.interval(test["prediction"]))):
                coverage[name].append(np.mean((test["target"] >= lo) & (test["target"] <= hi)))
            lo, hi = nscp.interval(test["prediction"], test["scale"])
            widths["NSCP"].append(np.mean(hi - lo))
            lo, hi = scp.interval(test["prediction"])
            widths["SCP"].append(np.mean(hi - lo))
        for name, values in coverage.items():
            self.assertGreaterEqual(np.mean(values), 0.875, name)
        self.assertLess(np.mean(widths["NSCP"]), np.mean(widths["SCP"]) * 1.2)

    def test_mondrian_bins_need_thirty_points_and_use_predictions_only(self):
        rng = np.random.default_rng(2)
        cal = _world(60, rng)
        two = C.fit_mondrian_scp(cal["prediction"], cal["target"], n_bins=2, min_per_bin=30)
        self.assertEqual(len(two.counts), 2)
        self.assertTrue(all(count >= 30 for count in two.counts))
        one = C.fit_mondrian_scp(cal["prediction"][:50], cal["target"][:50], n_bins=2, min_per_bin=30)
        self.assertEqual(one.counts, (50,))
        for fn in (C.fit_mondrian_scp, C.MondrianSCPCalibrator.interval, C.MondrianSCPCalibrator.bins):
            parameters = set(inspect.signature(fn).parameters)
            self.assertFalse(parameters & {"concentration", "level", "true", "C_f0"})

    def test_interval_apis_take_no_outcomes(self):
        for fn in (C.NormalizedSCPCalibrator.interval, C.MondrianSCPCalibrator.interval, C.sequential_decision_times):
            self.assertFalse(set(inspect.signature(fn).parameters) & {"true", "target", "scores", "test_scores"})

    def test_normalized_scale_floor(self):
        calibrator = C.fit_normalized_scp(np.zeros(20), np.arange(20.0), np.full(20, 2.0))
        self.assertAlmostEqual(calibrator.floor, 0.2)
        lo, hi = calibrator.interval(np.zeros(3), np.zeros(3))
        np.testing.assert_allclose(hi - lo, 2 * calibrator.q * 0.2)


class SequentialScheduleTests(unittest.TestCase):
    def test_first_passing_time_and_abstention(self):
        thresholds = C.AbstentionThresholds(10.0, 2.0)
        intervals = {
            60.0: (np.array([9.0, 12.0, 0.0]), np.array([11.0, 13.0, 20.0])),
            90.0: (np.array([11.0, 12.5, 0.0]), np.array([12.0, 13.0, 20.0])),
            300.0: (np.array([11.0, 12.5, 9.5]), np.array([12.0, 13.0, 10.5])),
        }
        decided = C.sequential_decision_times(intervals, thresholds)
        np.testing.assert_array_equal(decided, [90.0, 60.0, np.inf])
        np.testing.assert_array_equal(decided, EV.decision_times(intervals, thresholds))


class StopRuleIsolationTests(unittest.TestCase):
    """The decision metrics must be identical whatever the test arrays contain."""

    def _tree(self, root: Path, test_value: float) -> None:
        import datasets_registry as DR

        data = DR.load("main")
        fold = EV.nested_folds(data["groups"])[(0, 0)]
        bundle = data["bundle"]
        cal_idx = np.concatenate([np.where(bundle.group_id.numpy() == g)[0] for g in fold.cal_groups])
        test_idx = np.concatenate([np.where(bundle.group_id.numpy() == g)[0] for g in fold.test_groups])
        base = root / "main" / "toy"
        (base / "choice").mkdir(parents=True)
        (base / "choice" / "r0_f0.json").write_text(json.dumps(
            {"repeat": 0, "fold": 0, "best_trial": 3, "hp": {}, "final_epochs": 5, "source": "tuned"}))
        rng = np.random.default_rng(0)
        for inner in range(3):
            for seed in range(5):
                kind = "tune" if seed == 0 else "innerseed"
                path = base / kind / f"r0_f0_t03_i{inner}_s{seed}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"best_val_rmse": 3.0 + inner + 0.1 * seed}))
        y = bundle.true_I_900.numpy()
        for seed in range(5):
            path = base / "final" / f"r0_f0_t03_i-1_s{seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, cal__mean=(y[cal_idx] + rng.normal(size=len(cal_idx)))[None].repeat(5, 0),
                     cal__target=y[cal_idx], cal__idx=cal_idx,
                     test__mean=np.full((5, len(test_idx)), test_value), test__target=y[test_idx],
                     test__idx=test_idx)

    def test_test_arrays_cannot_change_stop_rule_metrics(self):
        results = []
        for value in (0.0, 1e9):
            with tempfile.TemporaryDirectory() as directory:
                self._tree(Path(directory), value)
                results.append(A.stop_rule_metrics("main", "toy", (0,), out=Path(directory)))
        self.assertEqual(results[0]["R_inner_rmse"], results[1]["R_inner_rmse"])
        self.assertEqual(results[0]["Cov_cal_logo"], results[1]["Cov_cal_logo"])
        self.assertAlmostEqual(results[0]["R_inner_rmse"], np.mean([3.0 + i + 0.1 * s for i in range(3) for s in range(5)]))

    def test_decision_rule(self):
        stack = {"config": "S", "R_inner_rmse": 4.0, "Cov_cal_logo": 0.9}
        self.assertTrue(A.stop_rule_decision({"config": "k", "R_inner_rmse": 3.8, "Cov_cal_logo": 0.88}, stack)["accepted"])
        self.assertFalse(A.stop_rule_decision({"config": "k", "R_inner_rmse": 3.81, "Cov_cal_logo": 0.95}, stack)["accepted"])
        self.assertFalse(A.stop_rule_decision({"config": "k", "R_inner_rmse": 3.0, "Cov_cal_logo": 0.879}, stack)["accepted"])


class StatisticsTests(unittest.TestCase):
    def test_holm_matches_hand_computation(self):
        adjusted = A.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)
        self.assertTrue(np.isnan(adjusted["d"]))

    def test_paired_test_signs_and_reproducibility(self):
        import pandas as pd

        a = pd.Series(np.arange(20, dtype=float) + 1.0)
        b = pd.Series(np.arange(20, dtype=float))
        first, second = A.paired_test(a, b), A.paired_test(a, b)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["mean_diff"], 1.0)
        self.assertEqual(first["n_b_better"], 20)
        self.assertLess(first["wilcoxon_p"], 1e-4)


if __name__ == "__main__":
    unittest.main()


class HookDetectorTests(unittest.TestCase):
    def test_frontloading_separates_fast_saturation_from_slow_binding(self):
        import dataset as D
        import datasets_registry as DR
        import synthetic as S

        slow = DR.load("main")["bundle"]
        hook = DR.load("conjugate")["external"]["hook"]
        noise = 0.4
        slow_scores = A.frontloading_score(slow, noise)[slow.concentration_level.numpy() > 0]
        hook_scores = A.frontloading_score(hook, noise)[hook.C_f0.numpy() >= 10_000.0]
        self.assertLess(np.median(slow_scores), 0.4)
        self.assertGreater(np.median(hook_scores), 0.8)

    def test_detector_metrics_threshold_from_calibration(self):
        metrics = A._detector_metrics(np.arange(100.0), np.array([200.0, 50.0]), np.array([10.0, 99.0, 120.0]))
        self.assertAlmostEqual(metrics["threshold"], 94.05)
        self.assertEqual(metrics["sensitivity"], 0.5)
        self.assertAlmostEqual(metrics["specificity"], 1 / 3)   # 99 and 120 exceed 94.05
        self.assertGreater(metrics["auroc"], 0.5)


class StaleOutputGuardTests(unittest.TestCase):
    def test_outputs_with_a_foreign_cache_key_are_refused(self):
        import configs as CFG
        import nested as N

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "main" / "hybrid_base" / "choice" / "r0_f0.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"repeat": 0, "fold": 0, "best_trial": 0, "spec_hash": "stale-hash"}))
            with self.assertRaises(RuntimeError):
                A.choices("main", "hybrid_base", out=root)
            path.write_text(json.dumps({"repeat": 0, "fold": 0, "best_trial": 0,
                                        "spec_hash": N.spec_hash(*CFG.get("hybrid_base"))}))
            self.assertIn((0, 0), A.choices("main", "hybrid_base", out=root))
