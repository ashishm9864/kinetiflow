"""Guardrails for the nested harness.

* no group appears in more than one of {train, calibration, test} in a fold;
* the tuner and every training job never read test (or calibration) groups;
* perturbing observations after the prefix, or evaluation-only metadata,
  changes no model output for any registered configuration;
* normalisation statistics come from the fit's training groups only;
* the harness reproduces the repository's own training loops exactly.
"""
from __future__ import annotations

import collections
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import dataset as D
import evaluate as EV
import families as F
from interfaces import inputs_from_bundle
import nested as N
import tcn_baseline as TCN
import train as GB
import tuner as TU

FAST = {"max_epochs": 3, "patience": 2}


def _main_data():
    import datasets_registry as DR

    return DR.load("main")


def _perturb_groups(data: dict, groups, offset: float = 1_000.0) -> dict:
    """Copy of a registry dataset with whole groups' observations shifted."""
    poisoned = copy.copy(data)
    bundle = copy.copy(data["bundle"])
    mask = torch.zeros(len(bundle), dtype=torch.bool)
    for group in groups:
        mask |= bundle.group_id == int(group)
    bundle.I_obs = bundle.I_obs.clone()
    bundle.I_obs[mask] += offset
    bundle.true_I_900 = bundle.true_I_900.clone()
    bundle.true_I_900[mask] += offset
    bundle.T_ambient = bundle.T_ambient.clone()
    bundle.T_ambient[mask] += 5.0
    poisoned["bundle"] = bundle
    return poisoned


class NestedFoldTests(unittest.TestCase):
    def setUp(self):
        self.folds = EV.nested_folds(range(20))

    def test_roles_are_disjoint_and_cover_all_groups(self):
        self.assertEqual(len(self.folds), 15)
        for fold in self.folds.values():
            EV.assert_disjoint_roles(fold)
            roles = (set(fold.train_groups), set(fold.cal_groups), set(fold.test_groups))
            self.assertEqual(set().union(*roles), set(range(20)))
            self.assertEqual(tuple(map(len, roles)), (12, 4, 4))
            inner_val = [set(v) for _, v in fold.inner_folds]
            self.assertEqual(set().union(*inner_val), set(fold.train_groups))
            self.assertEqual(sum(map(len, inner_val)), 12)

    def test_each_group_tested_and_calibrated_once_per_repeat(self):
        for repeat in range(3):
            tested = collections.Counter(g for (r, _), f in self.folds.items() if r == repeat for g in f.test_groups)
            calibrated = collections.Counter(g for (r, _), f in self.folds.items() if r == repeat for g in f.cal_groups)
            self.assertEqual(set(tested.values()), {1})
            self.assertEqual(set(calibrated.values()), {1})
            self.assertEqual(len(tested), 20)

    def test_design_is_deterministic_and_repeats_differ(self):
        self.assertEqual(self.folds, EV.nested_folds(range(20)))
        self.assertNotEqual(self.folds[(0, 0)].test_groups, self.folds[(1, 0)].test_groups)

    def test_leaky_fold_fails_closed(self):
        fold = self.folds[(0, 0)]
        leaky = EV.NestedFold(0, 0, fold.train_groups + (fold.test_groups[0],), fold.cal_groups,
                              fold.test_groups, fold.inner_folds)
        with self.assertRaises(AssertionError):
            EV.assert_disjoint_roles(leaky)


class TunerTests(unittest.TestCase):
    def test_trial_zero_is_default_and_families_share_unit_draws(self):
        seed = TU.tuning_seed(1, 3)
        hybrid = TU.trials("hybrid", {}, seed)
        tcn = TU.trials("tcn", {}, seed)
        self.assertEqual(len(hybrid), 30)
        self.assertEqual(hybrid[0], TU.DEFAULTS["hybrid"])
        self.assertEqual(tcn[0], TU.DEFAULTS["tcn"])
        for h, t in zip(hybrid[1:], tcn[1:]):
            # lr / weight_decay / grad_clip share ranges, so equal unit draws give equal values.
            for name in ("lr", "weight_decay", "grad_clip"):
                self.assertAlmostEqual(h[name], t[name])

    def test_choice_prefers_lowest_mean_then_lowest_index(self):
        self.assertEqual(TU.choose({0: [2.0, 2.0], 1: [1.0, 3.0], 2: [1.5, 1.5]}), 2)
        self.assertEqual(TU.choose({3: [1.0], 1: [1.0]}), 1)
        self.assertEqual(TU.choose({0: [float("nan")], 1: [5.0]}), 1)
        self.assertEqual(TU.final_epochs([10, 40, 20]), 21)

    def test_tuner_sees_only_training_groups(self):
        data = _main_data()
        fold = EV.nested_folds(data["groups"])[(0, 2)]
        train = TU.subset(data["bundle"], fold.train_groups, "train")
        seen = set()

        def toy_fit(family, spec, fit_train, validation, hp, seed):
            seen.update(fit_train.groups() | validation.groups())
            x = inputs_from_bundle(fit_train, 60.0).I_early.numpy()
            w = np.linalg.lstsq(np.c_[x, np.ones(len(x))], fit_train.true_I_900.numpy(), rcond=None)[0]
            xv = inputs_from_bundle(validation, 60.0).I_early.numpy()
            rmse = float(np.sqrt(np.mean((np.c_[xv, np.ones(len(xv))] @ w - validation.true_I_900.numpy()) ** 2)))
            return type("R", (), {"best_val_rmse": rmse * hp["lr"], "best_epoch": 1, "train_seconds": 0.0})()

        clean = TU.tune(toy_fit, "tcn", {}, train, fold.inner_folds, seed=0, n_trials=4)
        self.assertTrue(seen <= set(fold.train_groups))
        poisoned = _perturb_groups(data, fold.test_groups + fold.cal_groups)
        again = TU.tune(toy_fit, "tcn", {}, TU.subset(poisoned["bundle"], fold.train_groups, "train"),
                        fold.inner_folds, seed=0, n_trials=4)
        self.assertEqual(clean["best_trial"], again["best_trial"])
        self.assertEqual(clean["scores"], again["scores"])
        with self.assertRaises(AssertionError):
            TU.check_inner_folds(train, [((fold.test_groups[0],), fold.inner_folds[0][1])])


class JobLeakageTests(unittest.TestCase):
    """End-to-end: test/calibration perturbations cannot change any fitted model."""

    @classmethod
    def setUpClass(cls):
        cls.data = _main_data()
        cls.fold = EV.nested_folds(cls.data["groups"])[(0, 1)]
        CFG.CONFIGS["_fast_tcn"] = ("tcn", dict(FAST))
        CFG.CONFIGS["_fast_hybrid"] = ("hybrid", dict(FAST, dynamics="graybox"))

    def _run(self, data, config, kind, inner, out):
        N._CACHE["main"] = data
        family, spec = CFG.get(config)
        job = N.Job(config, kind, 0, 1, 0, inner, 0, "main")
        N.run_job(job, family, spec, TU.DEFAULTS[family], 3 if kind == "final" else None, out)
        arrays = dict(np.load(Path(out) / (job.key + ".npz")))
        model = None
        if kind == "final":
            model = torch.load(Path(out) / "main" / config / "models" / "r0_f1_s0.pt", weights_only=False)
        return arrays, model

    def test_tuning_and_final_jobs_ignore_test_and_calibration_groups(self):
        poisoned_tune = _perturb_groups(self.data, self.fold.test_groups + self.fold.cal_groups)
        poisoned_final = _perturb_groups(self.data, self.fold.test_groups)
        try:
            for config in ("_fast_tcn", "_fast_hybrid"):
                with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                    clean, _ = self._run(self.data, config, "tune", 0, a)
                    dirty, _ = self._run(poisoned_tune, config, "tune", 0, b)
                    np.testing.assert_array_equal(clean["oof__mean"], dirty["oof__mean"])
                with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                    clean, model_a = self._run(self.data, config, "final", -1, a)
                    dirty, model_b = self._run(poisoned_final, config, "final", -1, b)
                    for name, tensor in model_a["state_dict"].items():
                        self.assertTrue(torch.equal(tensor, model_b["state_dict"][name]), (config, name))
                    np.testing.assert_array_equal(clean["cal__mean"], dirty["cal__mean"])
                    self.assertFalse(np.array_equal(clean["test__mean"], dirty["test__mean"]))
        finally:
            N._CACHE.pop("main", None)

    def test_normalisation_statistics_come_from_training_groups_only(self):
        train = TU.subset(self.data["bundle"], self.fold.train_groups, "train")
        inputs = inputs_from_bundle(train, 60.0)
        hybrid = F.fit("hybrid", dict(FAST, dynamics="graybox"), train, None, TU.DEFAULTS["hybrid"], 0, epochs=1).model
        self.assertAlmostEqual(float(hybrid.encoder.I_mean), float(inputs.I_early.mean()), places=5)
        self.assertAlmostEqual(float(hybrid.target_mean), float(train.true_I_900.mean()), places=4)
        tcn = F.fit("tcn", dict(FAST), train, None, TU.DEFAULTS["tcn"], 0, epochs=1).model
        raw = tcn.raw_features(inputs)
        self.assertTrue(torch.allclose(tcn.x_mean, raw.mean(dim=(0, 2))))
        self.assertAlmostEqual(float(tcn.y_mean), float(train.true_I_900.mean()), places=4)


class PrefixInvarianceTests(unittest.TestCase):
    """Hard rule 1 for every registered configuration and decision time."""

    @classmethod
    def setUpClass(cls):
        data = _main_data()
        fold = EV.nested_folds(data["groups"])[(0, 0)]
        cls.train = TU.subset(data["bundle"], fold.train_groups, "train")
        cls.test = TU.subset(data["bundle"], fold.test_groups, "test")
        cls.models = {}
        for name, (family, spec) in CFG.CONFIGS.items():
            if name.startswith("_"):
                continue
            spec = dict(spec, max_epochs=2, patience=2)
            spec.pop("reuse_tuning", None)
            cls.models[name] = F.fit(family, spec, cls.train, None, TU.default_point(family, spec), 0, epochs=2).model

    def test_post_prefix_observations_change_no_output(self):
        for name, model in self.models.items():
            for window in F.DECISION_TIMES:
                with self.subTest(config=name, window=window):
                    mutated = copy.copy(self.test)
                    mutated.I_obs = self.test.I_obs.clone()
                    mutated.I_obs[:, self.test.t > window + 1e-6] += 1e4
                    before = F.predict(model, inputs_from_bundle(self.test, window))
                    after = F.predict(model, inputs_from_bundle(mutated, window))
                    np.testing.assert_array_equal(before, after)
                    sd_before = F.predict_scale(model, inputs_from_bundle(self.test, window))
                    if sd_before is not None:
                        np.testing.assert_array_equal(
                            sd_before, F.predict_scale(model, inputs_from_bundle(mutated, window)))

    def test_evaluation_only_metadata_change_no_output(self):
        mutated = copy.copy(self.test)
        for field, offset in (("C_f0", 1e4), ("concentration_level", 7.0), ("day", 99), ("lot", 99),
                              ("group_id", 99), ("true_I_900", 1e4)):
            setattr(mutated, field, getattr(self.test, field).clone() + offset)
        for name, model in self.models.items():
            with self.subTest(config=name):
                np.testing.assert_array_equal(
                    F.predict(model, inputs_from_bundle(self.test, 60.0)),
                    F.predict(model, inputs_from_bundle(mutated, 60.0)))

    def test_early_observations_do_change_outputs(self):
        for name, model in self.models.items():
            with self.subTest(config=name):
                mutated = copy.copy(self.test)
                mutated.I_obs = self.test.I_obs.clone()
                mutated.I_obs[:, self.test.t <= 60.0] *= 1.5
                self.assertFalse(np.array_equal(
                    F.predict(model, inputs_from_bundle(self.test, 60.0)),
                    F.predict(model, inputs_from_bundle(mutated, 60.0))))


class LegacyEquivalenceTests(unittest.TestCase):
    """The harness changes loop control only; with legacy settings it is exact."""

    @classmethod
    def setUpClass(cls):
        roles = D.grouped_role_split(D.load(), seed=0)
        cls.train, cls.validation = roles["train"], roles["validation"]

    def test_hybrid_matches_train_py(self):
        cfg = GB.TrainConfig(epochs=4, patience=4, seed=0)
        reference = GB.train(self.train, self.validation, cfg)["model"].state_dict()
        harness = F.fit_hybrid({"dynamics": "graybox"}, self.train, self.validation, TU.DEFAULTS["hybrid"], 0,
                               epochs=4, patience=4, prefixes=F.LEGACY_PREFIXES, legacy=True).model.state_dict()
        for name, tensor in reference.items():
            self.assertTrue(torch.equal(tensor, harness[name]), name)

    def test_tcn_matches_tcn_baseline_py(self):
        cfg = TCN.TCNConfig(epochs=6, patience=6, seed=0)
        reference = TCN.train_tcn(self.train, self.validation, cfg)["model"].state_dict()
        harness = F.fit_tcn({}, self.train, self.validation, TU.DEFAULTS["tcn"], 0, epochs=6, patience=6,
                            prefixes=F.LEGACY_PREFIXES).model.state_dict()
        for name, tensor in reference.items():
            self.assertTrue(torch.equal(tensor, harness[name]), name)


class CapacityTests(unittest.TestCase):
    def test_registered_parameter_counts(self):
        counts = {name: F.count_parameters(*CFG.get(name)) for name in CFG.CONFIGS if not name.startswith("_")}
        self.assertEqual(counts["hybrid_base"], 5_749)
        self.assertEqual(counts["tcn_base"], 5_739)
        for name, count in counts.items():
            with self.subTest(config=name):
                other = counts[CFG.comparator(name)]
                self.assertLessEqual(abs(count - other) / other, 0.02,
                                     f"{name} has {count} vs comparator {CFG.comparator(name)} {other}")


if __name__ == "__main__":
    unittest.main()


class SecondaryJobTests(unittest.TestCase):
    """Data-efficiency / extrapolation fits."""

    @classmethod
    def setUpClass(cls):
        cls.data = _main_data()
        cls.fold = EV.nested_folds(cls.data["groups"])[(0, 2)]
        CFG.CONFIGS["_fast_tcn"] = ("tcn", dict(FAST))

    def _run(self, kind, n, out):
        N._CACHE["main"] = self.data
        try:
            family, spec = CFG.get("_fast_tcn")
            job = N.Job("_fast_tcn", kind, 0, 2, n, -1, 0, "main")
            N.run_job(job, family, spec, TU.DEFAULTS[family], 3, out)
            return dict(np.load(Path(out) / (job.key + ".npz")))
        finally:
            N._CACHE.pop("main", None)

    def test_data_efficiency_pool_order_never_includes_test_groups(self):
        pool = [g for _, block in self.fold.inner_folds for g in block] + list(self.fold.cal_groups)
        with tempfile.TemporaryDirectory() as out:
            for n in N.DATAEFF_SIZES:
                arrays = self._run("dataeff", n, out)
                self.assertEqual(sorted(arrays["fit_groups"].tolist()), sorted(pool[:n]))
                self.assertFalse(set(arrays["fit_groups"].tolist()) & set(self.fold.test_groups))
                self.assertEqual(sorted(set(arrays["test__idx"].tolist())),
                                 sorted(np.where(np.isin(self.data["bundle"].group_id.numpy(),
                                                         self.fold.test_groups))[0].tolist()))

    def test_extrapolation_fits_only_levels_up_to_the_cutoff(self):
        with tempfile.TemporaryDirectory() as out:
            arrays = self._run("extrap", 0, out)
        self.assertEqual(int(arrays["fit_n_traces"]), 12 * 4 * 3)
        self.assertEqual(sorted(arrays["fit_groups"].tolist()), sorted(self.fold.train_groups))
        self.assertIn("highconc__mean", arrays)


class ResumeTests(unittest.TestCase):
    """Complete jobs are skipped; incomplete ones are re-run."""

    def test_complete_flag_and_cache_reuse(self):
        family, spec = CFG.get("tcn_base")
        job = N.Job("tcn_base", "tune", 0, 0, 0, 0, 0)
        payload = {"spec_hash": N.spec_hash(family, spec), "complete": True}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            base = out / job.key
            base.parent.mkdir(parents=True)
            np.savez(base.with_name(base.name + ".npz"), x=np.zeros(1))
            json_path = base.with_name(base.name + ".json")
            self.assertIsNone(N.load_cached(job, family, spec, out))          # NPZ only: incomplete
            import json
            json_path.write_text(json.dumps(payload))
            self.assertEqual(N.load_cached(job, family, spec, out)["complete"], True)
            json_path.write_text(json.dumps({**payload, "complete": False}))
            self.assertIsNone(N.load_cached(job, family, spec, out))
            json_path.write_text(json.dumps({"spec_hash": "foreign"}))
            self.assertIsNone(N.load_cached(job, family, spec, out))          # other spec/budget: re-run
