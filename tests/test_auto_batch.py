"""Tests for scripts/auto_batch.py with synthetic two-cassette videos.

The synthetic cassettes are drawn from the saved cassette picture
(templates/auto/cassette_canonical.png), so the real detectors are exercised:
sample start per cassette (B 45 s after A), a purple front passing over the
lines, an 8-minute video, a small camera shift, a cassette that jumps, a
cassette with no sample/front, rotation back to original coordinates, frame
replay equivalence with analyze_recording, and incremental re-runs.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_batch  # noqa: E402
import auto_batch_core as core  # noqa: E402
import auto_frames as af  # noqa: E402
import auto_outputs as outputs  # noqa: E402
import auto_regions as ar  # noqa: E402
import auto_signals as sig  # noqa: E402
import auto_sources as srcinfo  # noqa: E402
import pilot_analysis  # noqa: E402

TEMPLATE = cv2.imread(str(ROOT / "templates" / "auto" / "cassette_canonical.png"), cv2.IMREAD_GRAYSCALE)
LAYOUT = json.loads((ROOT / "templates" / "auto" / "cassette_canonical.json").read_text())
OFFSET = json.loads((ROOT / "templates" / "auto" / "line_offsets.json").read_text())["newcad"]
CANVAS_HW = (820, 1000)
POSITIONS = {"A": (120, 40), "B": (120, 460)}   # template top-left of each cassette (canonical view)
WX, WY, WW, WH = LAYOUT["window_membrane_xywh"]
C_REL = 60                                      # control line, px from the downstream (left) window end
T_REL = C_REL + int(round(OFFSET))


def _cassette_state(t, start, positive, front_speed=10.0):
    """Membrane image (WH x WW) of one cassette at time t (s)."""
    strip = np.full((WH, WW), 243.0)
    if start is None or t < start:
        return strip, 225.0
    x = np.arange(WW, dtype=float)
    t_arrive = start + 8 + (WW - x) / front_speed          # front enters at the well end (right)
    wet = t >= t_arrive
    age = np.where(wet, t - t_arrive, 0.0)
    value = np.where(wet, 222.0 - 75.0 * np.exp(-age / 40.0), 243.0)
    for rel, depth in ((C_REL, 60.0), (T_REL, 40.0 if positive else 0.0)):
        a = t - t_arrive[rel]
        if a > 0:
            value[rel - 5:rel + 5] -= depth * (1 - math.exp(-a / 60.0))
    strip[:] = value
    return strip, 190.0


def render(t, starts, positives, shift=(0, 0), jumps=None, k=0, rng=None):
    canvas = np.full(CANVAS_HW, 60.0)
    for slot, (x0, y0) in POSITIONS.items():
        dx, dy = shift
        for when, (jx, jy), who in (jumps or []):
            if who == slot and t >= when:
                dx, dy = dx + jx, dy + jy
        x0, y0 = x0 + dx, y0 + dy
        canvas[y0:y0 + TEMPLATE.shape[0], x0:x0 + TEMPLATE.shape[1]] = TEMPLATE
        strip, well = _cassette_state(t, starts.get(slot), positives.get(slot, False))
        canvas[y0 + WY:y0 + WY + WH, x0 + WX:x0 + WX + WW] = strip
        cx, cy = LAYOUT["well_center_xy"]
        yy, xx = np.mgrid[-32:33, -32:33]
        disk = xx ** 2 + yy ** 2 <= 30 ** 2
        patch = canvas[y0 + cy - 32:y0 + cy + 33, x0 + cx - 32:x0 + cx + 33]
        patch[disk] = well
    if rng is not None:
        canvas += rng.normal(0, 0.8, canvas.shape)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(np.rot90(img, -k))        # original frame; canonical = rot90(frame, k)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def write_video(path, duration_s, **kwargs):
    rng = np.random.default_rng(1)
    first = render(0, rng=rng, **kwargs)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1, (first.shape[1], first.shape[0]))
    for t in range(int(duration_s)):
        writer.write(render(float(t), rng=rng, **kwargs))
    writer.release()


def _offsets():
    return auto_batch.load_offsets()


def _refs():
    return auto_batch.load_setup_refs()


class RotationTest(unittest.TestCase):
    def test_rectangles_map_back_exactly(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (37, 53), dtype=np.uint8)
        for k in range(4):
            canon = np.rot90(frame, k)
            rect = (5, 7, 11, 4)
            x, y, w, h = rect
            ox, oy, ow, oh = ar.rect_to_original(rect, k, frame.shape)
            self.assertEqual(sorted(canon[y:y + h, x:x + w].ravel().tolist()),
                             sorted(frame[oy:oy + oh, ox:ox + ow].ravel().tolist()))
            self.assertEqual(ar.rect_to_canonical((ox, oy, ow, oh), k, frame.shape), rect)


class SetupVoteTest(unittest.TestCase):
    def test_last_frames_alone_do_not_decide_the_setup(self):
        refs = {"newcad": np.array([1.0, 0, 0, 1.0]), "oldcad": np.array([0, 1.0, 1.0, 0])}
        dark_end = np.array([0.9, 0.1, 0.1, 0.9])     # e.g. lamp off in the last frames
        mat = np.array([0.05, 0.95, 0.9, 0.1])
        self.assertEqual(ar.classify_setup(dark_end, refs)[0], "newcad")
        name, margin, scores = ar.classify_setup([mat] * 5 + [dark_end], refs)
        self.assertEqual(name, "oldcad")
        self.assertGreater(margin, 0.3)

    def test_checked_setup_overrides_label_but_keeps_the_automatic_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "setup_corrections.csv").write_text(
                "video_sha256,file,setup,checked_by,reason\nabc,x.mp4,oldcad,eye,speckled mat\n")
            fixes = outputs.read_setup_corrections(out)
            rows = outputs.build_rows([{"video": "x.mp4", "slot": "A", "video_sha256": "abc", "setup": "newcad"}], {}, fixes)
            self.assertEqual((rows[0]["setup"], rows[0]["setup_auto"]), ("oldcad", "newcad"))
            self.assertIn("speckled mat", rows[0]["setup_checked_note"])


class ThreeCassetteTest(unittest.TestCase):
    def test_three_cassettes_get_slots_a_b_c_top_to_bottom(self):
        canvas = np.full((1240, 1000), 60, np.uint8)
        for y0 in (40, 460, 880):
            canvas[y0:y0 + TEMPLATE.shape[0], 120:120 + TEMPLATE.shape[1]] = TEMPLATE
        for k in (0, 1):
            frame = np.ascontiguousarray(np.rot90(canvas, -k))
            got_k, found = ar.find_cassettes(frame, ar.load_templates(), max_cassettes=core.MAX_CASSETTES)
            ar.assign_slots(found)
            self.assertEqual(got_k, k)
            self.assertEqual([c.slot for c in found], ["A", "B", "C"])
            self.assertEqual([round(c.y) for c in sorted(found, key=lambda c: c.slot)], [40, 460, 880])

    def test_three_strip_names(self):
        import auto_logbook as lb
        p = lb.parse_logbook_name("KF 66, 67, 68 1K, 2K, 3K.MOV")
        self.assertEqual((p["strips"], p["values"]), ([66, 67, 68], [1000.0, 2000.0, 3000.0]))
        rows, remarks = lb.sheet_rows("KF 66, 67, 68 1K, 2K, 3K.MOV", ["A", "C"], {})
        self.assertEqual([r["strip"] for r in rows], ["KF 66", "KF 68"])
        self.assertIn("KF 67 (slot B)", remarks[0])


class BoxCheckTest(unittest.TestCase):
    def _frame(self, line_x=None):
        g = np.full((120, 300), 200.0)
        if line_x is not None:
            g[:, line_x - 4:line_x + 4] -= 30.0       # 8 px wide vertical line
        return g

    def test_box_on_off_and_no_line(self):
        import auto_boxcheck as bc
        box = (94, 30, 12, 60)                       # centred on x = 100
        off, depth, verdict = bc.line_check(self._frame(100), box)
        self.assertEqual(verdict, "on its line")
        self.assertLess(abs(off), 1.0)
        self.assertGreater(depth, 20)
        off, _, verdict = bc.line_check(self._frame(106), box)
        self.assertAlmostEqual(off, 6.0, delta=1.0)
        self.assertTrue(verdict.startswith("off its line"))
        self.assertEqual(bc.line_check(self._frame(None), box)[2], "no visible line here")

    def test_wells_direction_from_boxes(self):
        import auto_boxcheck as bc
        c = {"roi_control_xywh": "100 50 12 60", "roi_test_xywh": "182 50 12 60", "c_to_t_used_px": "81.9"}
        self.assertEqual(bc.geometry(c, (400, 600))["wells_point_in_picture"], "right")
        c = {"roi_control_xywh": "100 182 60 12", "roi_test_xywh": "100 100 60 12", "c_to_t_used_px": "81.9"}
        self.assertEqual(bc.geometry(c, (400, 600))["wells_point_in_picture"], "up")


class ReportHelpersTest(unittest.TestCase):
    def _trace(self, tmp):
        import pandas as pd
        t = np.arange(-20, 1300, 1.0)
        y = np.where(t > 200, 10.0 * (1 - np.exp(-(t - 200) / 120.0)), -1.0)
        acc = (t.astype(int) % 7) != 0
        tr = pd.DataFrame({"t_seconds": t, "test_contrast_dn": y, "control_contrast_dn": y + 20,
                           "frame_accepted": acc})
        tr.to_csv(Path(tmp) / "trace.csv", index=False)
        return tr

    def test_value_at_matches_time_points(self):
        import auto_report as rep
        import auto_signals as sig
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._trace(tmp)
            tp = sig.time_points(tr, clearing_s=150.0)
            row = {"analysis_dir": tmp, "clearing_s": 150.0, "valid_from_s": float("nan"), "valid_until_s": float("nan")}
            for m in (4, 10, 15):
                self.assertAlmostEqual(rep.value_at(row, m, "main"), tp[f"test_{m}min_dn"], places=3)
                self.assertAlmostEqual(rep.value_at(row, m, "all"), tp[f"test_{m}min_dn_all_frames"], places=3)
            self.assertTrue(math.isnan(rep.value_at(dict(row, valid_until_s=500.0), 15, "all")))

    def test_early_detection_needs_ten_seconds_above(self):
        import auto_report as rep
        with tempfile.TemporaryDirectory() as tmp:
            self._trace(tmp)
            row = {"analysis_dir": tmp, "clearing_s": 150.0, "valid_from_s": float("nan"), "valid_until_s": float("nan")}
            t = rep.early_detection(row, 2.0, "all")
            expected = 200 - 120 * math.log(1 - 0.2)          # first second with 10*(1-exp) > 2
            self.assertAlmostEqual(t, math.ceil(expected), delta=1.0)
            self.assertTrue(math.isnan(rep.early_detection(row, 50.0, "all")))


class BundleTest(unittest.TestCase):
    def test_paths_made_relative_and_location_caught(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import auto_bundle as ab
        text = f"{ab.ROOT}/auto_batch_out/cassettes/x/trace.csv and {Path.home()}/elsewhere"
        clean = ab.clean_text(text)
        self.assertNotIn(str(Path.home()), clean)
        self.assertTrue(clean.startswith("auto_batch_out/cassettes/x/trace.csv"))
        self.assertTrue(ab.LOCATION_RE.search("com.apple.quicktime.location.ISO6709: +12.9716+077.5946+920.000/"))
        self.assertIsNone(ab.LOCATION_RE.search("t_seconds,test_contrast_dn\n-38.006,0.312,-0.065"))


class LogbookNameTest(unittest.TestCase):
    def test_names_from_the_november_logbook(self):
        import auto_logbook as lb
        p = lb.parse_logbook_name("KF 31, 32 10K, 50K.MOV")
        self.assertEqual((p["strips"], p["group"], p["values"]), ([31, 32], lb.GROUP_NS1, [10000.0, 50000.0]))
        p = lb.parse_logbook_name("KF 18, 19 (1to 4, 1 to 16) Positive Control.MOV")
        self.assertEqual((p["group"], p["values"], p["unit"]), (lb.GROUP_PC, [4.0, 16.0], lb.UNIT_DILUTION))
        p = lb.parse_logbook_name("KF 16, 17 PBS + BSA ( sol. added to K17 first) .MOV")
        self.assertEqual((p["group"], p["values"]), (lb.GROUP_BSA, [0.0, 0.0]))
        self.assertEqual(lb.parse_logbook_name("KF 07 - PBS 3 min video.mp4")["values"], [0.0])
        self.assertEqual(lb.parse_logbook_name("KF 8 & KF 9- PBS + BSA.MOV")["strips"], [8, 9])
        self.assertEqual(lb.parse_logbook_name("KF 20 Positive Control ( discarded) .mp4")["status"], "discarded")
        self.assertTrue(lb.parse_logbook_name("wasted.MOV")["problems"])
        rows, remarks = lb.sheet_rows("KF 63, 64 2K, 10K.MOV", ["A"], {})
        self.assertEqual((rows[0]["strip"], rows[0]["value"]), ("KF 63", "2000"))
        self.assertIn("KF 64", remarks[0])

    def test_appended_rows_follow_the_existing_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "samples_to_fill.csv").write_text("video,slot,status,notes\nold.mov,A,use,x\n")
            outputs.append_sample_rows(out, [{"video": "new.mov", "slot": "B", "status": "discarded", "group": "PBS"}])
            rows = list(csv.DictReader((out / "samples_to_fill.csv").open()))
            self.assertEqual(rows[1], {"video": "new.mov", "slot": "B", "status": "discarded", "notes": ""})


class SignalTest(unittest.TestCase):
    def test_start_ignores_hovering_pipette(self):
        t = np.arange(0, 120.0)
        well = np.where(t < 10, 222.0, 212.0)          # pipette hovering from 10 s ...
        well[(t >= 42)] = 185.0                        # ... liquid in at 42 s
        membrane = np.where(t < 50, 243.0, 150.0)
        res = sig.detect_start(t, well, membrane)
        self.assertEqual(res["start_method"], "well")
        self.assertAlmostEqual(res["start_s"], 42, delta=1)

    def test_no_front_is_flagged_not_guessed(self):
        t = np.arange(0, 200.0)
        res = sig.detect_start(t, np.full_like(t, 222.0), np.full_like(t, 243.0))
        self.assertTrue(math.isnan(res["start_s"]))
        self.assertIn("no start", res["start_flag"])

    def test_wet_before_recording(self):
        t = np.arange(0, 200.0)
        membrane = np.full_like(t, 150.0)
        res = sig.detect_start(t, np.full_like(t, 190.0), membrane)
        self.assertTrue(math.isnan(res["start_s"]))

    def test_movement_jump_vs_drift(self):
        t = np.arange(0, 1200.0)
        resp = np.full_like(t, 0.9)
        zero = np.zeros_like(t)
        # one lasting jump at 300 s: regions go after it, earlier frames are dropped
        res = sig.classify_movement(t, np.where(t < 300, -5.0, 0.0), zero, resp, start_s=20)
        self.assertEqual(res["move_type"], "jump")
        self.assertAlmostEqual(res["move_jump_s"], 300, delta=3)
        self.assertEqual(res["move_jump_at_sample"], "no")
        self.assertAlmostEqual(res["valid_from_video_s"], 300, delta=3)
        self.assertTrue(math.isinf(res["valid_until_video_s"]))
        self.assertAlmostEqual(res["ref_across"], 0.0, delta=0.2)
        # a bump just after pipetting counts as "at sample addition"
        res = sig.classify_movement(t, np.where(t < 45, 7.0, 0.0), zero, resp, start_s=20)
        self.assertEqual((res["move_type"], res["move_jump_at_sample"]), ("jump", "yes"))
        # slow drift: time points after it is > 2 px from the start position are dropped
        drift = -3.0 + t / 200.0
        res = sig.classify_movement(t, drift, zero, resp, start_s=0)
        self.assertEqual(res["move_type"], "drift")
        self.assertAlmostEqual(res["valid_until_video_s"], 400 + 10, delta=8)
        self.assertAlmostEqual(res["ref_across"], -3.0 + 10 / 200.0, delta=0.2)
        # a brief flicker (hand, refocus) and movement after 15 min do not count
        wobble = np.where((t > 500) & (t < 503), 9.0, 0.0) + np.where(t > 1000, 6.0, 0.0)
        res = sig.classify_movement(t, wobble, zero, resp, start_s=20)
        self.assertEqual(res["move_type"], "none")

    def test_filename_parsing(self):
        parsed = srcinfo.parse_filename(Path("2026-11-20_A-buffer_B-NS1-1000ng.mov"))
        self.assertEqual(parsed["A"], {"sample": "buffer", "ng_per_ml": "0", "status": "use"})
        self.assertEqual(parsed["B"]["sample"], "NS1")
        self.assertEqual(parsed["B"]["ng_per_ml"], "1000")
        self.assertIsNone(srcinfo.parse_filename(Path("IMG_7911.MOV")))
        self.assertEqual(srcinfo.filename_note(Path("IMG_7862 (storage full).MOV")), "storage full")


class SourceListingTest(unittest.TestCase):
    def test_subfolders_hidden_files_and_discard_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "RECO " / "ONE PLUS ").mkdir(parents=True)
            (tmp / ".hidden").mkdir()
            for rel in ("a.MOV", "RECO /KF 20 Positive Control ( discarded) .mp4", "RECO /ONE PLUS /VID1.mp4",
                        ".hidden/x.mov", "RECO /._y.mov", "RECO /notes.txt"):
                (tmp / rel).write_bytes(b"0")
            names = [p.name for p in srcinfo.list_videos(tmp)]
            self.assertEqual(sorted(names), sorted(["a.MOV", "KF 20 Positive Control ( discarded) .mp4", "VID1.mp4"]))
            self.assertEqual(srcinfo.discard_hint(Path("YYY NOT OF USE.mov")), "not of use")
            self.assertEqual(srcinfo.discard_hint(Path("KF 20 Positive Control ( discarded) .mp4")), "discarded")
            self.assertEqual(srcinfo.discard_hint(Path("KF 18, 19 Positive Control.MOV")), "")


class SyntheticVideoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        (cls.dir / "videos").mkdir()
        # 1) B started 45 s after A, front passes over both, whole camera shifted a little
        write_video(cls.dir / "videos" / "two_late_b.avi", 1000, starts={"A": 20, "B": 65},
                    positives={"A": True, "B": False}, shift=(7, -5))
        # 2) 8-minute video, rotated (wells at the bottom), B never gets a sample
        write_video(cls.dir / "videos" / "short_no_front.avi", 480, starts={"A": 20}, positives={"A": True}, k=1)
        # 3) cassette A jumps 6 px across the lines at 300 s
        write_video(cls.dir / "videos" / "jump.avi", 600, starts={"A": 20, "B": 20},
                    positives={"A": True, "B": True}, jumps=[(300, (6, 0), "A")])
        cls.out = cls.dir / "out"
        cls.results = {}
        for name in ("two_late_b", "short_no_front", "jump"):
            res = core.analyse_video(str(cls.dir / "videos" / f"{name}.avi"), str(cls.out), str(cls.dir / "cache"),
                                     "test", _offsets(), _refs(), keep_cache=False)
            cls.results[name] = res

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, name):
        res = self.results[name]
        self.assertEqual(res["error"], "", res.get("traceback"))
        return {c["slot"]: c for c in res["cassettes"]}

    def test_each_cassette_gets_its_own_start(self):
        rows = self.rows("two_late_b")
        self.assertEqual(set(rows), {"A", "B"})
        self.assertAlmostEqual(rows["A"]["start_s"], 20, delta=3)
        self.assertAlmostEqual(rows["B"]["start_s"], 65, delta=3)
        self.assertEqual(rows["A"]["start_method"], "well")

    def test_regions_follow_the_shifted_camera(self):
        rows = self.rows("two_late_b")
        for slot, (x0, y0) in POSITIONS.items():
            cx = x0 + 7 + WX + C_REL                          # true control-line centre (canonical = original, k=0)
            x, y, w, h = (int(v) for v in rows[slot]["roi_control_xywh"].split())
            self.assertLessEqual(abs(x + w / 2 - cx), 2.0, slot)
            tx, _, tw, _ = (int(v) for v in rows[slot]["roi_test_xywh"].split())
            self.assertLessEqual(abs(tx + tw / 2 - (x0 + 7 + WX + T_REL)), 2.0, slot)

    def test_front_passage_clearing_and_time_points(self):
        rows = self.rows("two_late_b")
        for slot in "AB":
            r = rows[slot]
            self.assertNotEqual(r["front_at_control_s"], "", r["flags"])
            self.assertNotEqual(r["clearing_s"], "")
            self.assertGreater(float(r["clearing_s"]), float(r["front_at_control_s"]))
            for minute in sig.TIME_POINTS_MIN:
                if 60 * minute - 5 >= float(r["clearing_s"]):
                    self.assertNotEqual(r[f"control_{minute}min_dn"], "", (slot, minute, r[f"why_empty_{minute}min"]))
            self.assertEqual(r["why_empty_2min"], "background not yet cleared")
        self.assertGreater(rows["A"]["test_15min_dn"], 25)       # positive test line
        self.assertLess(abs(rows["B"]["test_15min_dn"]), 3)     # buffer: no test line
        self.assertEqual(rows["A"]["move_type"], "none")

    def test_short_video_never_extrapolates(self):
        rows = self.rows("short_no_front")
        a = rows["A"]
        self.assertNotEqual(a["test_6min_dn"], "")
        self.assertEqual(a["test_10min_dn"], "")
        self.assertEqual(a["why_empty_10min"], "video ends before this time")
        self.assertEqual(a["last_time_point_reached_min"], 7)

    def test_no_front_is_flagged(self):
        b = self.rows("short_no_front")["B"]
        self.assertEqual(b["start_s"], "")
        self.assertIn("no start", b["flags"])
        self.assertTrue(all(b[f"test_{m}min_dn"] == "" for m in sig.TIME_POINTS_MIN))

    def test_rotation_maps_regions_into_the_original_frame(self):
        a = self.rows("short_no_front")["A"]
        # wells at the bottom: canonical x runs down the original frame, lines are horizontal bands
        x, y, w, h = (int(v) for v in a["roi_control_xywh"].split())
        self.assertGreater(w, h)

    def test_moved_cassette(self):
        rows = self.rows("jump")
        a, b = rows["A"], rows["B"]
        self.assertEqual(a["move_type"], "jump")
        self.assertAlmostEqual(a["move_jump_s"], 300, delta=4)
        self.assertAlmostEqual(abs(a["move_jump_across_px"]), 6, delta=1)
        self.assertEqual(a["why_empty_4min"], "before the cassette's jump")
        self.assertNotEqual(a["test_7min_dn"], "")
        self.assertEqual(b["move_type"], "none")
        self.assertIn("moved in one jump", a["flags"])


class ReplayTest(unittest.TestCase):
    def test_replayed_trace_is_identical_to_a_direct_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video = tmp / "v.avi"
            write_video(video, 40, starts={"A": 5, "B": 10}, positives={"A": True})
            rois = dict(test_roi=(120 + WX + T_REL - 6, 40 + WY + 10, 12, 30),
                        control_roi=(120 + WX + C_REL - 6, 40 + WY + 10, 12, 30),
                        background_roi=(120 + WX + 100, 40 + WY + 10, 20, 30),
                        grey_roi=(150, 180, 60, 40))
            kwargs = dict(endpoint_s=30.0, early_window_s=10.0, reaction_start_s=5.0, **rois)
            pilot_analysis.analyze_recording(video, tmp / "direct", **kwargs)
            cache = af.decode_to_cache(video, tmp / "cache")
            af.replayed_analyze_recording(cache, video, tmp / "replay", **kwargs)
            self.assertEqual((tmp / "direct" / "trace.csv").read_bytes(), (tmp / "replay" / "trace.csv").read_bytes())
            direct = json.loads((tmp / "direct" / "summary.json").read_text())
            replay = json.loads((tmp / "replay" / "summary.json").read_text())
            self.assertEqual(direct["provenance"]["source_sha256"], replay["provenance"]["source_sha256"])
            self.assertEqual(direct["provenance"]["trace_sha256"], replay["provenance"]["trace_sha256"])


class IncrementalTest(unittest.TestCase):
    def test_rerun_only_analyses_new_videos_and_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            folder = tmp / "rec"
            folder.mkdir()
            write_video(folder / "first.avi", 150, starts={"A": 20, "B": 30}, positives={})
            out = tmp / "out"
            args = [str(folder), "--out", str(out), "--jobs", "1"]
            auto_batch.srcinfo.VIDEO_EXTENSIONS.add(".avi")
            try:
                auto_batch.main(args)
                ledger1 = outputs.read_jsonl(out / "ledger.jsonl")
                cassettes1 = (out / "cassettes.jsonl").read_text()
                self.assertEqual(len(ledger1), 1)
                samples = list(csv.DictReader((out / "samples_to_fill.csv").open()))
                self.assertEqual([r["slot"] for r in samples], ["A", "B"])
                # fill in one sample, re-run: nothing re-analysed, the sample appears in results
                with (out / "samples_to_fill.csv").open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    header, filled = reader.fieldnames, list(reader)
                filled[0].update(group="PBS + 1% BSA", value="0", unit="ng/mL", status="use")
                with (out / "samples_to_fill.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=header)
                    writer.writeheader()
                    writer.writerows(filled)
                auto_batch.main(args)
                self.assertEqual(len(outputs.read_jsonl(out / "ledger.jsonl")), 1)
                self.assertEqual((out / "cassettes.jsonl").read_text(), cassettes1)
                results = {r["slot"]: r for r in csv.DictReader((out / "results.csv").open())}
                self.assertEqual((results["A"]["sample"], results["A"]["ng_per_ml"]), ("PBS + 1% BSA", "0"))
                # a new video: only it is analysed, records are appended
                write_video(folder / "second.avi", 150, starts={"A": 20}, positives={})
                auto_batch.main(args)
                ledger3 = outputs.read_jsonl(out / "ledger.jsonl")
                self.assertEqual([e["video"] for e in ledger3], ["first.avi", "second.avi"])
                self.assertTrue((out / "cassettes.jsonl").read_text().startswith(cassettes1))
                self.assertEqual(len(list((out / "runs").iterdir())), 3)
                self.assertTrue((out / "check_sheet.html").exists())
                self.assertTrue((out / "calibration_report.md").exists())
            finally:
                auto_batch.srcinfo.VIDEO_EXTENSIONS.discard(".avi")


if __name__ == "__main__":
    unittest.main()
