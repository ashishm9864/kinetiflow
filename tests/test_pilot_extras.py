"""21 Nov additions: October blanks from saved traces, eye reads, model v2's NS1 constants."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_logbook as lb  # noqa: E402
import auto_october as oc  # noqa: E402
import auto_report as rep  # noqa: E402
import auto_signals as sig  # noqa: E402
import model_v2 as M  # noqa: E402


def _trace():
    t = np.arange(-20, 1300, 1.0)
    y = np.where(t > 200, 10.0 * (1 - np.exp(-(t - 200) / 120.0)), -1.0)
    acc = (t.astype(int) % 7) != 0
    return pd.DataFrame({"t_seconds": t, "test_contrast_dn": y, "control_contrast_dn": y + 20,
                         "frame_accepted": acc})


class OctoberTest(unittest.TestCase):
    def test_point_matches_the_november_time_points(self):
        tr = _trace()
        tp = sig.time_points(tr, clearing_s=150.0)
        for m in (4, 6, 7, 10, 15):
            self.assertAlmostEqual(oc._point(tr, m, 150.0, "main")[0], tp[f"test_{m}min_dn"], places=3)
            self.assertAlmostEqual(oc._point(tr, m, 150.0, "all")[0], tp[f"test_{m}min_dn_all_frames"], places=3)
        v20, why = oc._point(tr, 20, 150.0, "main")
        self.assertTrue(np.isfinite(v20) and why == "")
        self.assertEqual(oc._point(tr.iloc[:500], 15, 150.0, "all")[1], "video ends before this time")
        self.assertEqual(oc._point(tr, 4, 300.0, "all")[1], "background not yet cleared")

    def test_one_value_per_cassette(self):
        a = {"run": "KF-010", "job": "cf1f934d", "analysis_utc": "2026-10-13T06:19"}
        b = {"run": "KF-010", "job": "f374fe36", "analysis_utc": "2026-10-13T06:23"}
        demo = {"run": "DEMO_IMG7704", "job": "7f7a7731", "analysis_utc": "2026-10-13T07:30"}
        kept, dropped = oc._keep([b, demo, a])
        self.assertEqual([k["job"] for k in kept], ["f374fe36"])
        self.assertEqual(len(dropped), 2)

    def test_blank_values_pool_november_and_october(self):
        d = pd.DataFrame({"used": [True, True], "group": [lb.GROUP_BSA, lb.GROUP_NS1],
                          **{rep.col(r, m): [1.0, 50.0] for r in ("main", "all") for m in rep.TPS}})
        octo = [{f"test_{m}min_dn" + s: v for m in oc.MINUTES for s in ("", "_all_frames")} for v in (2.0, 3.0)]
        bv = rep.blank_values(d, octo)
        self.assertEqual(bv[("pooled", "all", 15)], [1.0, 2.0, 3.0])
        self.assertEqual(rep.stats(bv[("pooled", "all", 15)])[0], 3)


class EyeTest(unittest.TestCase):
    def test_eye_calls(self):
        self.assertEqual(rep.eye_call("no line"), "no line")
        self.assertEqual(rep.eye_call(" Line "), "line")
        self.assertEqual(rep.eye_call("faint"), "line")
        self.assertEqual(rep.eye_call(""), "")

    def test_fill_script_marks_listed_strips_and_keeps_a_copy(self):
        import fill_eye_reads as fe
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "samples_to_fill.csv"
            rows = [{"strip": "KF 35", "group": lb.GROUP_NS1, "eye_15min": "", "eye_20min": ""},
                    {"strip": "KF 41", "group": lb.GROUP_NS1, "eye_15min": "", "eye_20min": ""},
                    {"strip": "KF 14", "group": lb.GROUP_BSA, "eye_15min": "", "eye_20min": ""}]
            with sheet.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            fe.main(["--no-line-15", "KF 35", "--no-line-20", "", "--sheet", str(sheet)])
            out = {r["strip"]: r for r in csv.DictReader(sheet.open())}
            self.assertEqual((out["KF 35"]["eye_15min"], out["KF 35"]["eye_20min"]), ("no line", "line"))
            self.assertEqual(out["KF 41"]["eye_15min"], "line")
            self.assertEqual(out["KF 14"]["eye_15min"], "")
            self.assertEqual(len(list(Path(tmp).glob("samples_to_fill.before_eye_reads_*.csv"))), 1)
            with self.assertRaises(SystemExit):
                fe.main(["--no-line-15", "KF 14", "--no-line-20", "", "--sheet", str(sheet)])


class ModelV2ConstantsTest(unittest.TestCase):
    def tearDown(self):
        M.use_constants("ns1_lebani")

    def test_ns1_constants_come_from_lebani(self):
        self.assertAlmostEqual(M.molar(1.0), 1e-6 / 38_000.0)
        lo, hi = M.CONSTANTS["ns1_lebani"]["k_bounds"]
        self.assertAlmostEqual(lo, 6.2e-5 + 7.5e3 * M.molar(1.0))
        self.assertAlmostEqual(hi, 2.1e-3 + 1.1e5 * M.molar(1e6))
        self.assertEqual(M.ACTIVE_CONSTANTS, "ns1_lebani")
        self.assertAlmostEqual(M.K_START, 1.1167e-3, delta=1e-6)

    def test_switching_constants_reaches_the_fit(self):
        M.use_constants("placeholder_hcg_rates")
        self.assertEqual(M.K_BOUNDS, (5e-5, 5e-2))
        self.assertEqual(M.population_prior([]), (math.log(2e-3), 1.5))
        t = np.arange(100, 360, 1.0)
        f = M.fit(t, 30 - 40 * np.exp(-0.2 * t))          # k far above 0.05: must stop at the bound
        self.assertLessEqual(f.k, 5e-2 + 1e-9)

    def test_no_hcg_numbers(self):
        for path in (ROOT / "src" / "model_v2.py", ROOT / "scripts" / "model_v2_cv.py"):
            text = path.read_text()
            self.assertNotIn("import priors", text)
            self.assertNotIn("from priors", text)
            for s in ("37_000", "37000", "D_HCG", "MW_HCG", "mIU"):
                self.assertNotIn(s, text)


if __name__ == "__main__":
    unittest.main()
