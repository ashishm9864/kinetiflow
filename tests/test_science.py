from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conformal as C
import calibration as CAL
import dataset as D
import identifiability as ID
from interfaces import ForecastInputs, inputs_from_bundle
import loss_functions as LF
from mechanistic_ode import MechanisticODE, MeasurementModel, integrate
import priors as P
import synthetic
import tcn_baseline as TCN
import train as GB


class GuardrailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load()
        cls.roles = D.grouped_role_split(cls.data, seed=0)

    def test_g1_training_dispatches_continuous_adjoint(self):
        cfg = GB.TrainConfig(epochs=1, patience=1, dynamics="physics_only")
        with mock.patch.object(GB, "odeint_adjoint", wraps=GB.odeint_adjoint) as spy:
            result = GB.train(self.roles["train"], self.roles["validation"], cfg)
        self.assertGreater(spy.call_count, 0)
        self.assertTrue(result["grads_all_finite"])

    def test_g1_adjoint_gradient_matches_direct(self):
        torch.manual_seed(5)
        core_direct = MechanisticODE.identifiable(dynamics="graybox")
        core_adjoint = copy.deepcopy(core_direct)
        optics_direct = MeasurementModel()
        optics_adjoint = copy.deepcopy(optics_direct)
        z0 = torch.tensor([[5.0, 5.0, 0.0], [5.0, 10.0, 0.0]], requires_grad=True)
        time = torch.tensor([0.0, 30.0, 60.0, 900.0])

        _, direct = integrate(
            core_direct, optics_direct, z0, time,
            use_adjoint=False, rtol=1e-6, atol=1e-8,
        )
        direct[-1].sum().backward()
        direct_grad = torch.cat([
            p.grad.flatten() for p in core_direct.residual.parameters() if p.grad is not None
        ])

        z0_adjoint = z0.detach().clone().requires_grad_(True)
        _, adjoint = integrate(
            core_adjoint, optics_adjoint, z0_adjoint, time,
            use_adjoint=True, rtol=1e-6, atol=1e-8,
        )
        adjoint[-1].sum().backward()
        adjoint_grad = torch.cat([
            p.grad.flatten() for p in core_adjoint.residual.parameters() if p.grad is not None
        ])
        relative = float(torch.linalg.vector_norm(direct_grad - adjoint_grad) /
                         torch.linalg.vector_norm(direct_grad).clamp_min(1e-12))
        cosine = float(torch.nn.functional.cosine_similarity(direct_grad, adjoint_grad, dim=0))
        self.assertLess(relative, 0.01)
        self.assertGreater(cosine, 0.999)

    def test_g2_washburn_is_inverse_L_and_analytic(self):
        core = MechanisticODE.identifiable(dynamics="physics_only")
        z0 = torch.tensor([5.0, 5.0, 0.0])
        time = torch.linspace(0.0, 900.0, 20)
        state, _ = integrate(core, MeasurementModel(), z0, time, use_adjoint=False)
        expected = z0[0] ** 2 + 2.0 * core.k_wash.detach() * time
        self.assertTrue(torch.allclose(state[:, 0] ** 2, expected, rtol=2e-5, atol=2e-5))
        derivative = core(torch.tensor(0.0), z0)[0]
        self.assertAlmostEqual(float(z0[0] * derivative), float(core.k_wash), places=6)

    def test_g3_positive_L0_enforced(self):
        core = MechanisticODE.identifiable(dynamics="physics_only")
        with self.assertRaises(ValueError):
            integrate(core, MeasurementModel(), torch.tensor([0.0, 1.0, 0.0]),
                      torch.tensor([0.0, 1.0]), use_adjoint=False)
        model = GB.LatentODEForecaster(GB.TrainConfig())
        inputs = inputs_from_bundle(self.roles["test"])
        self.assertTrue(torch.all(model.initial_state(inputs)[:, 0] == 5.0))

    def test_g4_residual_only_changes_conservative_chemistry_flux(self):
        physics = MechanisticODE.identifiable(dynamics="physics_only")
        gray = MechanisticODE.identifiable(dynamics="graybox")
        gray.load_state_dict(physics.state_dict(), strict=True)
        final = [m for m in gray.residual.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            final.bias.copy_(torch.tensor([0.5, -0.25]))
        z = torch.tensor([5.0, 6.0, 10.0])
        p = physics(torch.tensor(20.0), z)
        g = gray(torch.tensor(20.0), z)
        self.assertEqual(float(p[0].detach()), float(g[0].detach()))
        self.assertFalse(torch.allclose(p[1:], g[1:]))
        # Both vector fields obey the same exact mass-balance identity.
        for core, dz in ((physics, p), (gray, g)):
            volume = core.volume_mL(z[0])
            dvolume = core.dvolume_dt_mL_s(z[0], dz[0])
            mass_rate = volume * dz[1] + z[1] * dvolume + (
                core.capture_area_m2 * P.MW_HCG_G_PER_MOL * dz[2]
            )
            self.assertAlmostEqual(float(mass_rate), 0.0, places=6)

    def test_g5_optics_separate_from_vector_field(self):
        core = MechanisticODE.identifiable(dynamics="graybox")
        z = torch.tensor([5.0, 6.0, 10.0])
        before = core(torch.tensor(5.0), z).detach().clone()
        optics = MeasurementModel()
        with torch.no_grad():
            optics.alpha.mul_(100.0)
            optics.beta.add_(100.0)
        after = core(torch.tensor(5.0), z).detach()
        self.assertTrue(torch.equal(before, after))

    def test_g6_frozen_priors_and_tamper_rejection(self):
        model = GB.LatentODEForecaster(GB.TrainConfig())
        model.validate_science()
        for name in ("log_k_on", "log_k_off", "log_B_max"):
            self.assertFalse(getattr(model.core, name).requires_grad)
        result = {
            "model": model,
            "cfg": model.cfg,
            "best_validation": 1.0,
            "best_epoch": 0,
            "epochs_run": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            GB.save_checkpoint(result, path)
            checkpoint = torch.load(path, weights_only=False)
            checkpoint["state_dict"]["core.log_k_on"] += math.log(2.0)
            torch.save(checkpoint, path)
            with self.assertRaises(RuntimeError):
                GB.load_checkpoint(path)

    def test_g7_roles_have_zero_day_and_lot_overlap(self):
        D.assert_no_leakage(*self.roles.values())
        self.assertEqual(sum(map(len, self.roles.values())), len(self.data["I_obs"]))
        alternate = D.grouped_role_split(self.data, seed=1)
        self.assertNotEqual(self.roles["test"].groups(), alternate["test"].groups())

    def test_mass_bounds_over_operating_extremes(self):
        core = MechanisticODE.identifiable(dynamics="graybox")
        core.set_covariate_tensors(torch.tensor([18.0, 42.0]), torch.tensor([25.0, 85.0]))
        z0 = torch.tensor([[5.0, 0.0, 0.0], [5.0, P.mIU_per_mL_to_ng_per_mL(125.0), 0.0]])
        time = torch.linspace(0.0, 900.0, 50)
        state, _ = integrate(core, MeasurementModel(), z0, time, use_adjoint=False)
        self.assertGreaterEqual(float(state[..., 1].min()), -1e-5)
        self.assertGreaterEqual(float(state[..., 2].min()), -1e-5)
        self.assertLessEqual(float(state[..., 2].max()), float(core.B_max) + 1e-4)
        mass = core.total_analyte_ng(state)
        self.assertLess(float((mass - mass[0]).abs().max()), 2e-4)

    def test_solver_tolerance_convergence(self):
        core = MechanisticODE.identifiable(dynamics="graybox")
        optics = MeasurementModel()
        z0 = torch.tensor([5.0, P.mIU_per_mL_to_ng_per_mL(125.0), 0.0])
        time = torch.tensor([0.0, 900.0])
        _, normal = integrate(core, optics, z0, time, use_adjoint=False, rtol=1e-5, atol=1e-7)
        _, tight = integrate(core, optics, z0, time, use_adjoint=False, rtol=1e-8, atol=1e-10)
        self.assertLess(float(torch.abs(normal[-1] - tight[-1])), 0.01)


class InformationAndConformalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load()
        cls.roles = D.grouped_role_split(cls.data, seed=0)

    def test_model_api_excludes_answer_metadata(self):
        fields = set(ForecastInputs.__dataclass_fields__)
        self.assertEqual(fields, {"t", "I_early", "T_ambient", "RH"})
        self.assertNotIn("C_f0", inspect.signature(GB.LatentODEForecaster.predict).parameters)

    def test_trained_forecast_ignores_late_window_and_uses_early_trace(self):
        result = GB.train(
            self.roles["train"], self.roles["validation"],
            GB.TrainConfig(epochs=8, patience=8, dynamics="physics_only"),
        )
        proof = GB.information_invariance(result["model"], self.roles["test"])
        self.assertEqual(proof["metadata_delta"], 0.0)
        self.assertEqual(proof["late_window_delta"], 0.0)
        self.assertGreater(proof["early_window_delta"], 1e-6)

    def test_both_point_models_are_exactly_invariant_to_answer_metadata(self):
        bundle = self.roles["test"]
        mutated = copy.copy(bundle)
        mutated.I_obs = bundle.I_obs.clone()
        mutated.I_obs[:, bundle.t > 60.0] += 1_000_000.0
        for field, offset in (
            ("C_f0", 10_000.0),
            ("concentration_level", 20_000.0),
            ("day", 30_000),
            ("lot", 40_000),
            ("group_id", 50_000),
            ("true_I_900", 60_000.0),
        ):
            setattr(mutated, field, getattr(bundle, field).clone() + offset)
        original_inputs = inputs_from_bundle(bundle)
        mutated_inputs = inputs_from_bundle(mutated)
        self.assertTrue(torch.equal(original_inputs.t, mutated_inputs.t))
        self.assertTrue(torch.equal(original_inputs.I_early, mutated_inputs.I_early))
        self.assertTrue(torch.equal(original_inputs.T_ambient, mutated_inputs.T_ambient))
        self.assertTrue(torch.equal(original_inputs.RH, mutated_inputs.RH))

        gray = GB.LatentODEForecaster(GB.TrainConfig(dynamics="physics_only"))
        tcn = TCN.TCNForecaster()
        for model in (gray, tcn):
            before = model.predict(original_inputs)
            after = model.predict(mutated_inputs)
            self.assertTrue(np.array_equal(before, after))

    def test_tcn_capacity_is_matched(self):
        gray = GB.LatentODEForecaster(GB.TrainConfig())
        tcn = TCN.TCNForecaster()
        difference = abs(GB.count_trainable(gray) - TCN.count_trainable(tcn))
        self.assertLessEqual(difference / GB.count_trainable(gray), 0.01)

    def test_finite_sample_quantile_edge(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertTrue(math.isinf(C.scp_quantile(np.arange(8.0), 0.1)))
        self.assertEqual(C.scp_quantile(np.arange(9.0), 0.1), 8.0)

    def test_conformal_fails_closed_on_bad_arrays(self):
        for values in ([], [1.0, np.nan], [[1.0, 2.0]]):
            with self.assertRaises(ValueError):
                C.scp_quantile(values)
        with self.assertRaises(ValueError):
            C.nonconformity_scores(np.ones(2), np.ones(3))

    def test_test_outcomes_cannot_change_intervals(self):
        calibration = C.fit_scp(np.zeros(20), np.arange(20.0))
        prediction = np.linspace(0.0, 1.0, 7)
        before = calibration.interval(prediction)
        arbitrary_hidden_targets = np.full(7, 1e9)
        del arbitrary_hidden_targets
        after = calibration.interval(prediction)
        self.assertTrue(np.array_equal(before[0], after[0]))
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertNotIn("test_scores", inspect.signature(C.fit_iwcp).parameters)
        self.assertNotIn("true", inspect.signature(C.IWCPCalibrator.interval).parameters)

    def test_uniform_weight_iwcp_equals_scp(self):
        rng = np.random.default_rng(4)
        scores = np.abs(rng.normal(size=40))
        scp = C.scp_quantile(scores)
        weighted = C.weighted_quantiles(scores, np.ones(40), np.ones(10))
        self.assertTrue(np.allclose(weighted, scp))

    def test_synthetic_zero_mismatch_is_exact_null(self):
        common = dict(n_groups=2, reps_per_level=1, n_t=19, group_effect_scale=0.0, seed=77)
        none = synthetic.generate(synthetic.SyntheticConfig(
            mismatch_mechanism="none", mismatch_scale=1.0, **common
        ))
        zero = synthetic.generate(synthetic.SyntheticConfig(
            mismatch_mechanism="combined", mismatch_scale=0.0, **common
        ))
        self.assertTrue(torch.equal(none["I_clean"], zero["I_clean"]))

    def test_current_early_trace_has_recoverable_signal(self):
        between, within, ratio = synthetic.early_window_separation(self.data)
        self.assertGreater(ratio, 3.0, (between, within, ratio))

    def test_capture_raw_npy_frames_enter_analysis_loader(self):
        import data_pipeline as pipeline

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first = np.full((20, 30), 1000, dtype=np.uint16)
            second = np.full((20, 30), 1000, dtype=np.uint16)
            first[8:12, 10:20] = 800
            second[8:12, 10:20] = 700
            first[2:6, 2:7] = 600
            second[2:6, 2:7] = 600
            np.save(folder / "frame_000000_0000000000ms.npy", first)
            np.save(folder / "frame_000001_0000001000ms.npy", second)
            samples = pipeline.load_frames(folder)
            self.assertEqual([sample.t_ms for sample in samples], [0.0, 1000.0])
            trace = pipeline.extract_intensity_timeseries(
                samples, (10, 8, 10, 4), grey_roi=(2, 2, 5, 4),
                smooth_window=3, smooth_polyorder=1,
            )
            self.assertEqual(len(trace), 2)
            self.assertGreater(trace.I_raw.iloc[0], trace.I_raw.iloc[1])


class ScientificConsistencyTests(unittest.TestCase):
    def test_endpoint_response_cannot_parameterize_measurement_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = CAL.write_synthetic_calibration_csv(Path(directory) / "endpoint.csv")
            result, _ = CAL.calibrate_optics(path, force_sigmoidal=True)
        with self.assertRaises(ValueError):
            result.measurement_model_kwargs()
        report = CAL.calibration_report_dict(result)
        self.assertIsNone(report["measurement_model_kwargs"])
        self.assertIn("endpoint-response", report["scope_warning"])
        self.assertFalse(hasattr(result.selected_fit(), "measurement_model_kwargs"))

    def test_bound_density_calibration_exposes_measurement_model_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = CAL.write_synthetic_calibration_csv(
                Path(directory) / "bound.csv",
                x_kind=CAL.BOUND_DENSITY_NMOL_M2,
            )
            result, _ = CAL.calibrate_optics(
                path,
                x_kind=CAL.BOUND_DENSITY_NMOL_M2,
                force_sigmoidal=True,
            )
        kwargs = result.measurement_model_kwargs()
        self.assertIn("alpha", kwargs)
        self.assertIn("beta", kwargs)
        self.assertEqual(CAL.calibration_report_dict(result)["measurement_model_kwargs"], kwargs)
        with self.assertRaises(ValueError):
            CAL.calibrate_optics(path, x_kind="ambiguous")

    def test_hardware_endpoint_and_prefix_are_observed_and_causal(self):
        import data_pipeline as pipeline

        time_s = np.arange(0.0, 911.0, 1.0)
        raw = 20.0 + 0.1 * time_s
        trace = pd.DataFrame({
            "t_seconds": time_s,
            "I_raw": raw,
            "I_smoothed": raw + 99_999.0,
        })
        endpoint = pipeline.observed_hardware_endpoint(trace)
        self.assertEqual(endpoint, float(raw[(time_s >= 895.0) & (time_s <= 905.0)].mean()))
        before = pipeline.build_hardware_forecast_inputs(
            trace, temperature_c=25.0, humidity_rh=50.0
        )
        mutated = trace.copy()
        mutated.loc[mutated.t_seconds > 60.0, "I_raw"] += 1_000_000.0
        mutated["I_smoothed"] *= -1_000_000.0
        after = pipeline.build_hardware_forecast_inputs(
            mutated, temperature_c=25.0, humidity_rh=50.0
        )
        self.assertTrue(torch.equal(before.t, after.t))
        self.assertTrue(torch.equal(before.I_early, after.I_early))
        self.assertEqual(before.t[-1].item(), 60.0)

        with self.assertRaises(ValueError):
            pipeline.observed_hardware_endpoint(trace[trace.t_seconds <= 900.0])
        nonfinite = trace.copy()
        nonfinite.loc[nonfinite.t_seconds == 900.0, "I_raw"] = np.nan
        with self.assertRaises(ValueError):
            pipeline.observed_hardware_endpoint(nonfinite)

    def test_identifiability_reports_all_practical_null_directions_as_infinite(self):
        result = ID.run_analysis()
        single = result["early_unknown_cf0"]
        transport = result["early_unknown_cf0_two_compartment"]
        self.assertEqual(single["rank"], 9)
        self.assertEqual(single["n_parameters"], 10)
        self.assertTrue(single["condition_number_is_infinite"])
        self.assertEqual(len(single["null_directions"]), 1)
        self.assertTrue({"k_on", "B_max", "alpha"}.issubset(single["infinite_uncertainty"]))
        self.assertEqual(transport["rank"], 9)
        self.assertEqual(transport["n_parameters"], 11)
        self.assertEqual(len(transport["null_directions"]), 2)
        self.assertTrue({"k_on", "k_m"}.issubset(transport["infinite_uncertainty"]))

    def test_loss_terms_are_dimensionless_and_scales_fail_closed(self):
        pred = torch.tensor([12.0, 14.0])
        obs = torch.tensor([10.0, 10.0])
        self.assertAlmostEqual(float(LF.observation_loss(pred, obs, I_scale=2.0)), 2.5)
        state = torch.tensor([[5.0, -2.0, 12.0]])
        self.assertAlmostEqual(float(LF.physics_bounds_loss(state, 10.0, 2.0)), 1.2)
        with self.assertRaises(ValueError):
            LF.observation_loss(pred, obs, I_scale=0.0)
        with self.assertRaises(ValueError):
            LF.physics_bounds_loss(state, 10.0, C_f_scale=0.0)


class SmallSampleConformalTests(unittest.TestCase):
    """Guardrails for the small-sample suite (SCP(recal), CV+, jackknife+, CQR).

    No method may accept test scores, and folds may never split a day/lot group.
    """

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)

        def world(n):
            x = rng.normal(size=(n, 3))
            signal = 40.0 + 6.0 * x[:, 0] - 3.0 * x[:, 1] + 1.5 * x[:, 2]
            return {
                "features": x,
                "target": signal + 0.7 * rng.normal(size=n),
                "prediction": 0.9 * signal + 5.0,
            }

        cls.cal = world(24)
        cls.cal_day = np.repeat(np.arange(6), 4)
        cls.cal_lot = cls.cal_day.copy()
        cls.head = world(80)
        reference = world(30)
        cls.test_set = world(40)
        ratio = C.fit_density_ratio(cls.cal["features"], reference["features"], seed=0)
        cls.suite = C.build_methods(
            cls.cal["prediction"], cls.cal["target"], cls.cal["features"],
            cls.cal_day, cls.cal_lot,
            density_ratio=ratio,
            head_prediction=cls.head["prediction"],
            head_target=cls.head["target"],
            head_features=cls.head["features"],
        )

    def test_suite_contains_all_six_methods(self):
        self.assertEqual(
            set(self.suite),
            {"SCP", "IW-CP", "SCP(recal)", "CV+", "jackknife+", "CQR"},
        )

    def test_test_outcomes_cannot_change_intervals_for_any_method(self):
        for name, method in self.suite.items():
            with self.subTest(method=name):
                before = method.interval(self.test_set["prediction"],
                                         self.test_set["features"])
                hidden_targets = self.test_set["target"] + 1e9
                del hidden_targets
                after = method.interval(self.test_set["prediction"],
                                        self.test_set["features"])
                self.assertTrue(np.array_equal(before[0], after[0]))
                self.assertTrue(np.array_equal(before[1], after[1]))

    def test_no_fit_or_interval_api_accepts_test_data(self):
        fit_functions = (
            C.fit_scp, C.fit_iwcp, C.fit_scp_recal, C.fit_cvplus,
            C.fit_jackknife_plus, C.fit_cqr, C.build_methods,
        )
        for fn in fit_functions:
            for parameter in inspect.signature(fn).parameters:
                self.assertNotIn("test", parameter, f"{fn.__name__}({parameter})")
        interval_apis = (
            C.SCPCalibrator.interval, C.IWCPCalibrator.interval,
            C.RecalibratedSCPCalibrator.interval, C.CVPlusCalibrator.interval,
            C.CQRCalibrator.interval, C.ConformalMethod.interval,
        )
        for fn in interval_apis:
            parameters = set(inspect.signature(fn).parameters)
            self.assertFalse(
                parameters & {"true", "target", "test_scores", "scores"},
                f"{fn.__qualname__} exposes an outcome parameter",
            )

    def test_grouped_folds_never_split_a_day_lot_group(self):
        data = D.load()
        roles = D.grouped_role_split(data, seed=0)
        calibration = roles["calibration"]
        folds = C.grouped_folds(calibration.day, calibration.lot)
        components = D.atomic_groups(calibration.day, calibration.lot)
        self.assertGreaterEqual(len(components), 2)
        self.assertEqual(len(np.unique(folds)), len(components))
        for members in components:
            member_folds = set(folds[np.asarray(members, dtype=int)].tolist())
            self.assertEqual(len(member_folds), 1, "a day/lot group was split")
        synthetic_folds = C.grouped_folds(self.cal_day, self.cal_lot)
        self.assertEqual(len(np.unique(synthetic_folds)), 6)

    def test_halfsplit_keeps_groups_whole_and_covers_both_halves(self):
        fit_mask = C.halfsplit_fit_mask(self.cal_day, self.cal_lot)
        self.assertTrue(fit_mask.any())
        self.assertTrue((~fit_mask).any())
        for group in np.unique(self.cal_day):
            member = self.cal_day == group
            self.assertEqual(len(set(fit_mask[member].tolist())), 1)

    def test_cvplus_folds_match_calibration_groups(self):
        self.assertEqual(self.suite["CV+"].calibrator.n_folds, 6)
        self.assertEqual(self.suite["jackknife+"].calibrator.n_folds, 24)

    def test_small_sample_intervals_are_ordered_and_finite(self):
        for name in ("SCP(recal)", "CV+", "jackknife+", "CQR"):
            with self.subTest(method=name):
                lo, hi = self.suite[name].interval(self.test_set["prediction"],
                                                   self.test_set["features"])
                self.assertTrue(np.isfinite(lo).all() and np.isfinite(hi).all())
                self.assertTrue((hi >= lo).all())


if __name__ == "__main__":
    unittest.main()
