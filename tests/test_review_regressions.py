"""Regression tests for the review's calibration and early-decision failures."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conformal as C
import evaluate as EV


class _EndpointBundle:
    def __init__(self, endpoint, levels):
        self.true_I_900 = np.asarray(endpoint, dtype=float)
        self.concentration_level = np.asarray(levels, dtype=float)

    def __len__(self):
        return len(self.true_I_900)


class SignalPolarityTests(unittest.TestCase):
    def test_ascending_default_is_preserved(self):
        thresholds = C.lock_thresholds([50.0, 100.0], [0.5, 1.0])
        self.assertEqual(thresholds.signal_polarity, 1)
        accuracy, selective, rejected, kept = EV.selective_diagnostic_accuracy(
            [50.0, 100.0], [0.5, 1.0], thresholds.theta_clinical, [False, False],
        )
        self.assertEqual((accuracy, selective, rejected, kept), (1.0, 1.0, 0.0, 2))

    def test_decreasing_raw_signal_uses_explicit_polarity(self):
        thresholds = C.lock_thresholds([100.0, 50.0], [0.5, 1.0], signal_polarity=-1)
        result = EV.selective_diagnostic_accuracy(
            [100.0, 50.0], [0.5, 1.0], thresholds.theta_clinical, [False, False],
            signal_polarity=thresholds.signal_polarity,
        )
        self.assertEqual(result, (1.0, 1.0, 0.0, 2))

    def test_polarity_is_not_silently_inferred_from_calibration_labels(self):
        with self.assertRaisesRegex(ValueError, "prespecified signal_polarity"):
            C.lock_thresholds([100.0, 50.0], [0.5, 1.0])
        with self.assertRaisesRegex(ValueError, "signal_polarity"):
            C.AbstentionThresholds(75.0, 50.0, signal_polarity=0)

    def test_zero_class_separation_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "class means"):
            C.lock_thresholds([50.0, 50.0], [0.5, 1.0])

    def test_diagnostic_vectors_cannot_broadcast(self):
        with self.assertRaisesRegex(ValueError, "abstention/prediction shape"):
            EV.selective_diagnostic_accuracy([1.0, 2.0], [0.5, 1.0], 1.5, [False])


class SelectedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = C.AbstentionThresholds(10.0, 2.0)

    def test_narrow_threshold_crossing_cannot_decide(self):
        intervals = {
            20.0: (np.array([9.5]), np.array([10.5])),
            60.0: (np.array([11.5]), np.array([12.5])),
        }
        np.testing.assert_array_equal(EV.decision_times(intervals, self.thresholds), [60.0])

    def test_invalid_or_wide_intervals_cannot_decide(self):
        intervals = {
            20.0: (
                np.array([9.5, 12.0, np.nan, 15.0, -np.inf, 12.0]),
                np.array([10.5, 11.0, np.nan, 16.0, np.inf, 15.0]),
            ),
            30.0: (np.full(6, 11.0), np.full(6, 12.0)),
        }
        np.testing.assert_array_equal(
            EV.decision_times(intervals, self.thresholds), [30.0, 30.0, 30.0, 20.0, 30.0, 30.0],
        )

    def test_touching_threshold_abstains_and_never_deciding_remains_infinite(self):
        intervals = {20.0: (np.array([10.0]), np.array([11.0]))}
        self.assertTrue(np.isposinf(EV.decision_times(intervals, self.thresholds)[0]))

    def test_prefix_lengths_and_times_are_checked(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            EV.decision_times({}, self.thresholds)
        with self.assertRaisesRegex(ValueError, "positive times"):
            EV.decision_times({-1.0: ([11.0], [12.0])}, self.thresholds)
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            EV.decision_times({20.0: ([11.0], [12.0]), 30.0: ([11.0, 11.0], [12.0, 12.0])}, self.thresholds)

    def test_stopped_metrics_score_early_prediction_even_if_late_prediction_is_correct(self):
        predictions = {20.0: np.array([12.0]), 60.0: np.array([8.0])}
        intervals = {window: (pred - 0.5, pred + 0.5) for window, pred in predictions.items()}
        decision = EV.decision_times(intervals, self.thresholds)
        stopped = EV.stopped_prefix_metrics(
            predictions, intervals, decision, [8.0], [0.5], self.thresholds,
        )
        self.assertEqual(stopped["n_stopped"], 1)
        self.assertEqual(stopped["stopped_rmse_dn"], 4.0)
        self.assertEqual(stopped["stopped_diagnostic_accuracy"], 0.0)
        self.assertEqual(stopped["stopped_coverage"], 0.0)
        row = EV._row(
            split_seed=0, model_name="graybox", conformal_method="SCP", scenario="clean",
            prediction=predictions[60.0], bundle=_EndpointBundle([8.0], [0.5]),
            lo=intervals[60.0][0], hi=intervals[60.0][1], thresholds=self.thresholds,
            decision=decision, stopped_metrics=stopped,
        )
        self.assertEqual(row["rmse_dn"], 0.0)
        self.assertEqual(row["full_diagnostic_accuracy"], 1.0)
        self.assertEqual(row["stopped_rmse_dn"], 4.0)
        self.assertEqual(row["decision_time_mean_s"], 20.0)

    def test_undecided_traces_are_counted_and_excluded_from_stopped_accuracy(self):
        predictions = {20.0: np.array([12.0, 10.0]), 30.0: np.array([8.0, 10.0])}
        intervals = {window: (pred - 0.5, pred + 0.5) for window, pred in predictions.items()}
        stopped = EV.stopped_prefix_metrics(
            predictions, intervals, EV.decision_times(intervals, self.thresholds),
            [8.0, 10.0], [0.5, 0.5], self.thresholds,
        )
        self.assertEqual(stopped["n_stopped"], 1)
        self.assertEqual(stopped["stopped_abstention_rate"], 0.5)
        self.assertEqual(stopped["stopped_diagnostic_accuracy"], 0.0)

    def test_no_stops_has_no_fabricated_accuracy(self):
        predictions = {20.0: np.array([10.0])}
        intervals = {20.0: (np.array([9.5]), np.array([10.5]))}
        stopped = EV.stopped_prefix_metrics(
            predictions, intervals, EV.decision_times(intervals, self.thresholds),
            [10.0], [0.5], self.thresholds,
        )
        self.assertEqual(stopped["n_stopped"], 0)
        self.assertEqual(stopped["stopped_abstention_rate"], 1.0)
        self.assertTrue(np.isnan(stopped["stopped_diagnostic_accuracy"]))
        self.assertTrue(np.isnan(stopped["stopped_coverage"]))

    def test_stale_width_only_decisions_are_rejected_by_scoring(self):
        with self.assertRaisesRegex(ValueError, "first accepted"):
            EV.stopped_prefix_metrics(
                {20.0: np.array([10.0])}, {20.0: ([9.5], [10.5])}, np.array([20.0]),
                [10.0], [0.5], self.thresholds,
            )


class GroupIsolationTests(unittest.TestCase):
    def test_crossed_day_lot_component_fails_closed(self):
        for operation in (C.grouped_folds, C.halfsplit_fit_mask):
            with self.assertRaisesRegex(ValueError, "independent day/lot components"):
                operation([0, 0, 1, 1], [0, 1, 0, 1])

    def test_same_lot_across_distinct_days_cannot_be_called_lot_held_out(self):
        with self.assertRaisesRegex(ValueError, "independent day/lot components"):
            C.grouped_folds([0, 0, 1, 1], [0, 0, 0, 0])

    def test_independent_components_remain_whole_in_folds_and_halves(self):
        day = np.array([0, 0, 1, 1, 2, 2])
        lot = np.array([10, 10, 11, 11, 12, 12])
        fold = C.grouped_folds(day, lot)
        mask = C.halfsplit_fit_mask(day, lot)
        self.assertEqual(len(np.unique(fold)), 3)
        self.assertTrue(mask.any() and not mask.all())
        for grouping in (fold, mask):
            for value in np.unique(grouping):
                held = grouping == value
                self.assertFalse(set(day[held]) & set(day[~held]))
                self.assertFalse(set(lot[held]) & set(lot[~held]))


if __name__ == "__main__":
    unittest.main()
