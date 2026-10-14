"""Arrhenius rates and viscosity-scaled Washburn wicking."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import configs as CFG
import families as F
from mechanistic_ode import GAS_CONSTANT, MechanisticODE, MeasurementModel, integrate, water_viscosity_pa_s
import priors as P


def _core(**flags):
    return MechanisticODE.identifiable(dynamics="physics_only", **flags)


class TemperaturePhysicsTests(unittest.TestCase):
    def test_flags_off_reproduce_the_baseline_field(self):
        base, off = _core(), _core(arrhenius=False, viscosity_wash=False)
        z = torch.tensor([[6.0, 4.0, 1.0]])
        for core in (base, off):
            core.set_covariate_tensors(torch.tensor([36.0]), torch.tensor([50.0]))
        self.assertTrue(torch.equal(base(torch.tensor(10.0), z), off(torch.tensor(10.0), z)))

    def test_arrhenius_factor_closed_form_and_bounds(self):
        core = _core(arrhenius=True)
        core.set_covariate_tensors(torch.tensor([30.0, 40.0, 20.0]), torch.tensor([55.0] * 3))
        factor = core.arrhenius_factor().detach()
        ea = float(core.activation_energy_kj_mol.detach()) * 1e3
        expected = [math.exp(-ea / GAS_CONSTANT * (1 / (T + 273.15) - 1 / 303.15)) for T in (30.0, 40.0, 20.0)]
        for got, want in zip(factor.tolist(), expected):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(float(factor[0]), 1.0, places=6)
        for logit in (-1e3, 1e3):
            with torch.no_grad():
                core.ea_logit.fill_(logit)
            self.assertTrue(0.0 <= float(core.activation_energy_kj_mol.detach()) <= core.cfg.ea_max_kj_mol)

    def test_viscosity_matches_reference_values_and_speeds_wicking_when_warm(self):
        self.assertAlmostEqual(float(water_viscosity_pa_s(20.0)) * 1e3, 1.002, places=2)
        self.assertAlmostEqual(float(water_viscosity_pa_s(30.0)) * 1e3, 0.797, places=2)
        core = _core(viscosity_wash=True)
        core.set_covariate_tensors(torch.tensor([36.0]), torch.tensor([55.0]))
        ratio = float(water_viscosity_pa_s(30.0) / water_viscosity_pa_s(36.0))
        self.assertGreater(ratio, 1.0)
        t = torch.linspace(0.0, 900.0, 10)
        z, _ = integrate(core, MeasurementModel(), torch.tensor([[5.0, 2.0, 0.0]]), t, use_adjoint=False)
        expected = 25.0 + 2.0 * P.K_WASH.central * ratio * t
        self.assertTrue(torch.allclose(z[:, 0, 0] ** 2, expected, rtol=1e-4))

    def test_mass_balance_holds_with_temperature_physics(self):
        core = MechanisticODE.identifiable(dynamics="graybox", arrhenius=True, viscosity_wash=True)
        core.set_covariate_tensors(torch.tensor([24.0, 38.0]), torch.tensor([40.0, 70.0]))
        z0 = torch.tensor([[5.0, 13.4, 0.0], [5.0, 1.3, 0.0]])
        z, _ = integrate(core, MeasurementModel(), z0, torch.linspace(0.0, 900.0, 30), use_adjoint=False)
        mass = core.total_analyte_ng(z)
        self.assertLess(float((mass - mass[0]).abs().max()), 2e-4)

    def test_activation_energy_receives_adjoint_gradient(self):
        core = MechanisticODE.identifiable(dynamics="graybox", arrhenius=True)
        core.set_covariate_tensors(torch.tensor([26.0, 35.0]), torch.tensor([50.0, 50.0]))
        _, intensity = integrate(core, MeasurementModel(), torch.tensor([[5.0, 10.0, 0.0], [5.0, 10.0, 0.0]]),
                                 torch.tensor([0.0, 60.0, 900.0]), use_adjoint=True)
        intensity[1].sum().backward()
        self.assertIsNotNone(core.ea_logit.grad)
        self.assertGreater(float(core.ea_logit.grad.abs()), 0.0)
        core.validate_frozen_priors()

    def test_parameter_count(self):
        self.assertEqual(F.count_parameters(*CFG.get("hybrid_c4")), 5_750)


if __name__ == "__main__":
    unittest.main()
