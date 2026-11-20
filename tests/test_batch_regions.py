"""Tests for scripts/batch_regions.py: template reuse, shift correction and flagging."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import batch_regions as br  # noqa: E402

W, H, FPS, DURATION_S = 320, 240, 2, 50
CASSETTES = {"A": (40, 20), "B": (180, 20)}


def _scene(t: float, shift=(0, 0), levels=(1.0, 0.5)) -> np.ndarray:
    img = np.full((H, W, 3), 40, np.uint8)
    for i, (cx, cy) in enumerate(CASSETTES.values()):
        cx, cy = cx + shift[0], cy + shift[1]
        cv2.rectangle(img, (cx, cy), (cx + 100, cy + 200), (200, 200, 200), -1)
        cv2.rectangle(img, (cx + 25, cy + 20), (cx + 75, cy + 160), (235, 235, 235), -1)
        frac = min(1.0, t / 20)
        control = int(235 - 60 * frac)
        test = int(235 - 60 * frac * levels[i])
        cv2.rectangle(img, (cx + 30, cy + 50), (cx + 70, cy + 56), (control,) * 3, -1)
        cv2.rectangle(img, (cx + 30, cy + 90), (cx + 70, cy + 96), (test,) * 3, -1)
        cv2.rectangle(img, (cx + 5, cy + 170), (cx + 30, cy + 190), (128, 128, 128), -1)
        cv2.putText(img, "KF", (cx + 5, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def _video(path: Path, **kwargs) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(DURATION_S * FPS):
        writer.write(_scene(i / FPS, **kwargs))
    writer.release()


class BatchRegionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "videos").mkdir()
        _video(self.dir / "videos" / "ref.avi")
        _video(self.dir / "videos" / "shifted.avi", shift=(9, -6), levels=(0.0, 0.5))
        _video(self.dir / "videos" / "moved.avi", shift=(70, 0))
        frame, t = br.frame_at(self.dir / "videos" / "ref.avi", 30)
        templates = self.dir / "templates"
        templates.mkdir()
        cv2.imwrite(str(templates / "fixed_reference.png"), frame)
        slots = {s: {"test": [cx + 35, cy + 91, 30, 4], "control": [cx + 35, cy + 51, 30, 4],
                     "background": [cx + 35, cy + 120, 30, 15], "grey": [cx + 8, cy + 173, 18, 14]}
                 for s, (cx, cy) in CASSETTES.items()}
        (templates / "fixed.json").write_text(json.dumps({
            "name": "fixed", "reference_frame": "fixed_reference.png",
            "reference_time_s": t, "frame_size_wh": [W, H], "slots": slots}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_shift_is_recovered(self):
        reference, _ = br.frame_at(self.dir / "videos" / "ref.avi", 30)
        moved, _ = br.frame_at(self.dir / "videos" / "shifted.avi", 30)
        dx, dy, score = br.estimate_shift(reference, moved)
        self.assertAlmostEqual(dx, 9, delta=1)
        self.assertAlmostEqual(dy, -6, delta=1)
        self.assertGreater(score, 0.3)

    def test_init_and_run_end_to_end(self):
        manifest = self.dir / "manifest.csv"
        br.main(["init", str(self.dir / "videos"), "--templates", str(self.dir / "templates"),
                 "--manifest", str(manifest)])
        rows = list(csv.DictReader(manifest.open()))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["template"] == "fixed" for r in rows))
        out = self.dir / "out"
        br.main(["run", str(manifest), "--templates", str(self.dir / "templates"),
                 "--out-dir", str(out), "--endpoint-s", "35", "--early-window-s", "10",
                 "--max-shift-px", "40", "--jobs", "1"])
        results = {r["run_id"]: r for r in csv.DictReader((out / "results.csv").open())}
        shifted_a, shifted_b = results["shifted_A"], results["shifted_B"]
        self.assertEqual((shifted_a["shift_dx_px"], shifted_a["shift_dy_px"]), ("9", "-6"))
        self.assertLess(abs(float(shifted_a["endpoint_test_dn"])), 3)        # no test line
        self.assertAlmostEqual(float(shifted_b["endpoint_test_dn"]), 30, delta=4)  # half line
        self.assertEqual(results["ref_A"]["needs_review"], "")
        self.assertTrue(results["moved_A"]["needs_review"].startswith("YES"))
        self.assertTrue((out / "check_sheet.html").exists())
        self.assertTrue((out / "_checks" / "shifted_B.jpg").exists())


if __name__ == "__main__":
    unittest.main()
