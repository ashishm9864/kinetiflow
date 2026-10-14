from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conformal as C
import dataset as D
import evaluate as EV
import mismatch_study as MS


MODEL_NAMES = (
    "physics_only", "residual_only", "graybox", "graybox_wr", "tcn", "tcn_wr",
)


def _all_failure_frame(split_seed: int = 0) -> pd.DataFrame:
    rows = []
    for model in MODEL_NAMES:
        rows.extend(EV._failure_rows(
            split_seed,
            model,
            {"failure_type": "RuntimeError", "error": "injected training failure"},
            0.125,
        ))
    return pd.DataFrame(rows)


class _UniformRatio:
    cv_auc = 0.5

    def weights(self, features):
        return np.ones(len(features), dtype=np.float64)


class _ZeroModel:
    def predict(self, inputs):
        return np.zeros(len(inputs.I_early), dtype=np.float64)

    def infer_cf0(self, inputs):
        return np.zeros(len(inputs.I_early), dtype=np.float64)


class _FailingPredictionModel(_ZeroModel):
    def predict(self, inputs):
        raise RuntimeError("injected solver/prediction failure")


class _CleanOnlyFailureModel(_ZeroModel):
    def __init__(self):
        self.calls = 0

    def predict(self, inputs):
        self.calls += 1
        # Five calibration-prefix calls occur first; fail at the first clean call.
        if self.calls == len(EV.PREFIXES) + 1:
            raise RuntimeError("injected clean-only prediction failure")
        return super().predict(inputs)


class EvaluationIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load()
        cls.roles = D.grouped_role_split(cls.data, seed=0)
        cls.external = {
            "clean_reference": cls.roles["wr_reference"],
            "ood_reference": cls.roles["wr_reference"],
            "ood_test": cls.roles["test"],
        }

    def _write_pair(self, directory: Path, *, epochs: int = 1, patience: int = 1):
        spec = EV.evaluation_spec(0, epochs, patience)
        EV._write_split_artifacts(
            _all_failure_frame(), self.roles, 0, spec, directory,
        )
        return spec

    def test_valid_pair_skips_and_output_directory_is_isolated(self):
        repository_metrics = ROOT / "results" / "metrics.csv"
        before = (
            hashlib.sha256(repository_metrics.read_bytes()).hexdigest()
            if repository_metrics.exists() else None
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "immutable-runs"
            output = root / "isolated-output"
            self._write_pair(runs)
            with mock.patch.object(EV, "_external_sets", return_value={}), mock.patch.object(
                EV, "evaluate_split", side_effect=AssertionError("resume retrained a valid split")
            ):
                frame = EV.run_evaluation(
                    1, 1, 1, resume=True, output_dir=output, runs_dir=runs,
                )
            self.assertEqual(len(frame), 72)
            self.assertTrue((output / "metrics.csv").exists())
            self.assertTrue((output / "metrics.md").exists())
        after = (
            hashlib.sha256(repository_metrics.read_bytes()).hexdigest()
            if repository_metrics.exists() else None
        )
        self.assertEqual(before, after)

    def test_changed_effective_training_configuration_invalidates_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            self._write_pair(runs, epochs=1, patience=1)
            self.assertIsNone(
                EV.load_validated_split(runs, 0, EV.evaluation_spec(0, 2, 1))
            )
            self.assertIsNone(
                EV.load_validated_split(runs, 0, EV.evaluation_spec(0, 1, 2))
            )

    def test_missing_or_corrupt_manifest_is_not_a_resume_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            spec = self._write_pair(runs)
            _, manifest = EV._split_paths(runs, 0)
            manifest.unlink()
            self.assertIsNone(EV.load_validated_split(runs, 0, spec))
            manifest.write_text("{not-json", encoding="utf-8")
            self.assertIsNone(EV.load_validated_split(runs, 0, spec))

    def test_csv_digest_or_role_manifest_mismatch_is_not_a_resume_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            spec = self._write_pair(runs)
            csv_path, manifest_path = EV._split_paths(runs, 0)
            csv_path.write_bytes(csv_path.read_bytes() + b"\n")
            self.assertIsNone(EV.load_validated_split(runs, 0, spec))

            self._write_pair(runs)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["roles"]["roles"]["test"]["days"] = [999_999]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertIsNone(EV.load_validated_split(runs, 0, spec))

    def test_mid_commit_crash_leaves_no_completion_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            spec = EV.evaluation_spec(0, 1, 1)
            with mock.patch.object(
                EV, "_atomic_write_text", side_effect=RuntimeError("injected crash")
            ):
                with self.assertRaisesRegex(RuntimeError, "injected crash"):
                    EV._write_split_artifacts(
                        _all_failure_frame(), self.roles, 0, spec, runs,
                    )
            csv_path, manifest_path = EV._split_paths(runs, 0)
            self.assertTrue(csv_path.exists())
            self.assertFalse(manifest_path.exists())
            self.assertIsNone(EV.load_validated_split(runs, 0, spec))

    def test_infinity_coverage_and_ess_flags_are_explicit(self):
        bundle = self.roles["test"]
        n = len(bundle)
        thresholds = C.AbstentionThresholds(theta_clinical=0.0, w_max=1.0)
        infinite = EV._row(
            split_seed=0,
            model_name="graybox",
            conformal_method="IW-CP",
            scenario="clean",
            prediction=np.zeros(n),
            bundle=bundle,
            lo=np.full(n, -np.inf),
            hi=np.full(n, np.inf),
            thresholds=thresholds,
            decision=np.full(n, np.inf),
            ess=4.0,
            ess_fraction=0.1,
            density_auc=0.5,
        )
        self.assertTrue(infinite["has_infinite_interval"])
        self.assertEqual(infinite["infinite_interval_rate"], 1.0)
        self.assertTrue(infinite["low_ess_warning"])
        self.assertFalse(infinite["coverage_below_target"])

        wrong = EV._row(
            split_seed=0,
            model_name="graybox",
            conformal_method="SCP",
            scenario="clean",
            prediction=np.zeros(n),
            bundle=bundle,
            lo=np.zeros(n),
            hi=np.zeros(n),
            thresholds=thresholds,
            decision=np.full(n, 60.0),
        )
        self.assertTrue(wrong["coverage_below_target"])
        self.assertFalse(wrong["has_infinite_interval"])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            EV.rmse(np.array([np.nan]), np.array([0.0]))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            EV.mae(np.array([np.inf]), np.array([0.0]))

    def test_semantically_corrupt_success_rows_are_rejected(self):
        models = {name: _ZeroModel() for name in MODEL_NAMES}
        timings = {name: 0.0 for name in MODEL_NAMES}
        with mock.patch.object(
            EV, "_train_models", return_value=(models, {}, timings),
        ), mock.patch.object(C, "fit_density_ratio", return_value=_UniformRatio()):
            frame = pd.DataFrame(EV.evaluate_split(self.data, self.external, 0, 1, 1))
        frame["artifact_fingerprint"] = "test-fingerprint"
        self.assertTrue(EV._complete_split_frame(frame, 0))

        corruptions = {
            "negative RMSE": ("rmse_dn", -1.0),
            "NaN MAE": ("mae_dn", np.nan),
            "reversed CI": ("coverage_ci95_low", 1.01),
            "rate above one": ("abstention_rate", 2.0),
            "ESS fraction above one": ("iw_ess_fraction", 2.0),
        }
        for label, (column, value) in corruptions.items():
            with self.subTest(label):
                changed = frame.copy()
                if column == "iw_ess_fraction":
                    index = changed.index[changed.conformal.isin(["IW-CP", "WR-CP"])][0]
                else:
                    index = changed.index[0]
                changed.loc[index, column] = value
                self.assertFalse(EV._complete_split_frame(changed, 0))

    def test_every_expected_failure_phase_preserves_the_24_row_matrix(self):
        training_failures = {
            name: {"failure_type": "RuntimeError", "error": "injected training"}
            for name in MODEL_NAMES if name != "graybox"
        }
        timings = {name: 0.0 for name in MODEL_NAMES}

        def run_with(model, **patches):
            context = [
                mock.patch.object(
                    EV, "_train_models",
                    return_value=({"graybox": model}, training_failures, timings),
                ),
                mock.patch.object(C, "fit_density_ratio", return_value=_UniformRatio()),
            ]
            context.extend(patches.values())
            entered = []
            try:
                for manager in context:
                    entered.append(manager)
                    manager.__enter__()
                rows = EV.evaluate_split(self.data, self.external, 0, 1, 1)
            finally:
                for manager in reversed(entered):
                    manager.__exit__(None, None, None)
            self.assertEqual(len(rows), 24)
            self.assertEqual(
                set((row["model"], row["conformal"], row["scenario"]) for row in rows),
                EV._expected_split_keys(),
            )
            return rows

        prediction_rows = run_with(_FailingPredictionModel())
        self.assertEqual(
            {row["failure_phase"] for row in prediction_rows if row["model"] == "graybox"},
            {"calibration_prediction"},
        )

        local_rows = run_with(_CleanOnlyFailureModel())
        local_gray = [row for row in local_rows if row["model"] == "graybox"]
        self.assertEqual(
            {row["failure_phase"] for row in local_gray if row["scenario"] == "clean"},
            {"prediction"},
        )
        self.assertTrue(all(
            row["status"] == "success" for row in local_gray if row["scenario"] == "ood"
        ))

        threshold_rows = run_with(
            _ZeroModel(),
            threshold=mock.patch.object(C, "lock_thresholds", side_effect=RuntimeError("threshold")),
        )
        self.assertEqual(
            {row["failure_phase"] for row in threshold_rows if row["model"] == "graybox"},
            {"threshold_lock"},
        )

        density_rows = run_with(
            _ZeroModel(),
            density=mock.patch.object(C, "fit_density_ratio", side_effect=RuntimeError("ratio")),
        )
        self.assertEqual(
            {row["failure_phase"] for row in density_rows
             if row["model"] == "graybox" and row["status"] == "failed"},
            {"density_ratio"},
        )

        conformal_rows = run_with(
            _ZeroModel(),
            scp=mock.patch.object(C, "fit_scp", side_effect=RuntimeError("scp")),
        )
        self.assertIn(
            "scp_calibration",
            {row["failure_phase"] for row in conformal_rows if row["model"] == "graybox"},
        )

        iw_rows = run_with(
            _ZeroModel(),
            iw=mock.patch.object(C, "fit_iwcp", side_effect=RuntimeError("iw")),
        )
        self.assertIn(
            "iwcp_interval",
            {row["failure_phase"] for row in iw_rows if row["model"] == "graybox"},
        )

        metric_rows = run_with(
            _ZeroModel(),
            metric=mock.patch.object(EV, "_row", side_effect=RuntimeError("metric")),
        )
        self.assertEqual(
            {row["failure_phase"] for row in metric_rows if row["model"] == "graybox"},
            {"metric"},
        )

    def test_mismatch_matrix_uses_one_seed_and_disables_group_effects(self):
        captured = []
        model = _ZeroModel()

        def fake_generate(config):
            captured.append(config)
            return self.data

        fake_result = {
            "model": model,
            "best_validation": 1.0,
            "epochs_run": 1,
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MS.synthetic, "generate", side_effect=fake_generate,
        ), mock.patch.object(MS.GB, "train", return_value=fake_result):
            frame = MS.run(epochs=3, patience=2, output_dir=Path(directory))
        self.assertEqual(len(frame), 18)
        self.assertEqual(set(frame["data_seed"]), {70_000})
        self.assertEqual(set(frame["group_effect_scale"]), {0.0})
        self.assertEqual(set(frame["requested_epochs"]), {3})
        self.assertEqual(set(frame["requested_patience"]), {2})
        self.assertEqual(
            {(cfg.mismatch_mechanism, cfg.mismatch_scale) for cfg in captured},
            set(MS.CASES),
        )
        self.assertTrue(all(cfg.seed == 70_000 for cfg in captured))
        self.assertTrue(all(cfg.group_effect_scale == 0.0 for cfg in captured))

    def test_mismatch_failures_are_preserved_without_filtering(self):
        calls = 0
        fake_result = {
            "model": _ZeroModel(),
            "best_validation": 1.0,
            "epochs_run": 1,
        }

        def fake_train(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected mismatch training failure")
            return fake_result

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            MS.synthetic, "generate", return_value=self.data,
        ), mock.patch.object(MS.GB, "train", side_effect=fake_train):
            frame = MS.run(epochs=3, patience=2, output_dir=Path(directory))
        self.assertEqual(len(frame), 18)
        failed = frame[frame.status == "failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed.iloc[0].failure_phase, "training")
        self.assertEqual(failed.iloc[0].failure_type, "RuntimeError")
        self.assertIn("injected mismatch", failed.iloc[0].error)

    def test_supply_perturbation_does_not_include_combined_binding_mismatch(self):
        common = dict(group_effect_scale=0.0, mismatch_scale=1.0, seed=11)
        none = MS.synthetic.TruthODE(MS.synthetic.SyntheticConfig(
            mismatch_mechanism="none", **common,
        ))
        supply = MS.synthetic.TruthODE(MS.synthetic.SyntheticConfig(
            mismatch_mechanism="supply", **common,
        ))
        combined = MS.synthetic.TruthODE(MS.synthetic.SyntheticConfig(
            mismatch_mechanism="combined", **common,
        ))
        for core in (none, supply, combined):
            core.set_context(30.0, 55.0, 1.0, 1.0, 6.0)
        # At C_f == feed_cf the open-system supply term is exactly zero, so the
        # supply and null vector fields must match if no binding mismatch leaks in.
        state = torch.tensor([5.0, 6.0, 1.0], dtype=torch.float64)
        time = torch.tensor(20.0, dtype=torch.float64)
        self.assertTrue(torch.equal(none(time, state), supply(time, state)))
        self.assertFalse(torch.equal(none(time, state), combined(time, state)))


if __name__ == "__main__":
    unittest.main()
