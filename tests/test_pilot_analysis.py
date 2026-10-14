"""Focused tests of recording provenance, streaming and causal pilot summaries."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data_pipeline as pipeline
import pilot_analysis as pilot

ROIS = {"test_roi": (10, 10, 20, 8), "control_roi": (10, 30, 20, 8),
        "background_roi": (45, 10, 15, 8), "grey_roi": (70, 10, 15, 15)}


def trace_fixture():
    t = np.arange(0., 23., 1.)
    trace = pd.DataFrame({"t_seconds": t, "I_raw": 210. - t,
                         "test_contrast_dn": 10. + t,
                         "control_contrast_dn": np.full(len(t), 40.),
                         "frame_accepted": True, "grey_drift_dn": 0.,
                         "timestamp_source": "video_decoder"})
    for name in ("test", "control", "background", "grey"):
        trace[f"{name}_clipped_fraction"] = 0.0
    return trace


class PilotAnalysisTests(unittest.TestCase):
    def test_sparse_windows_never_appear_complete(self):
        trace = trace_fixture().iloc[[0, 1]].copy()
        sparse = pd.concat([trace, trace.iloc[[0]].assign(t_seconds=60.),
                            trace.iloc[[0]].assign(t_seconds=895.),
                            trace.iloc[[0]].assign(t_seconds=896.),
                            trace.iloc[[0]].assign(t_seconds=905.)], ignore_index=True)
        summary = pilot.summarize_trace(sparse, endpoint_s=900., early_window_s=60.)
        self.assertFalse(summary["early_window_complete"])
        self.assertFalse(summary["endpoint_window_complete"])
        self.assertIsNone(summary["endpoint"])
        self.assertIsNone(summary["prefix_persistence_baseline"])

    def test_timestamp_fallback_requires_recording_review(self):
        trace = trace_fixture()
        trace.loc[3, "timestamp_source"] = "video_fps_fallback"
        summary = pilot.summarize_trace(trace, endpoint_s=20., early_window_s=5.,
                                         endpoint_half_window_s=2.)
        self.assertEqual(summary["recording_status"], "review_recording_quality")
        self.assertTrue(summary["timestamp_fallback_present"])

    def test_clipping_suppresses_affected_quantitative_windows(self):
        for zone in ("test", "control", "background", "grey"):
            with self.subTest(zone=zone):
                trace = trace_fixture()
                trace.loc[20, f"{zone}_clipped_fraction"] = .05
                summary = pilot.summarize_trace(trace, endpoint_s=20., early_window_s=5.,
                                                 endpoint_half_window_s=2.)
                self.assertIsNone(summary["endpoint"])
                self.assertTrue(summary["early_window_complete"])
                trace.loc[3, f"{zone}_clipped_fraction"] = .10
                summary = pilot.summarize_trace(trace, endpoint_s=20., early_window_s=5.,
                                                 endpoint_half_window_s=2.)
                self.assertIsNone(summary["prefix_persistence_baseline"])

    def test_constant_prefix_baseline_never_uses_late_frames_or_smoothing(self):
        trace = trace_fixture()
        before = pilot.summarize_trace(trace, endpoint_s=20., early_window_s=5.,
                                       endpoint_half_window_s=2.)
        trace.loc[trace.t_seconds > 5, "test_contrast_dn"] += 1_000.
        trace["I_smoothed"] = -99_999.
        after = pilot.summarize_trace(trace, endpoint_s=20., early_window_s=5.,
                                      endpoint_half_window_s=2.)
        self.assertEqual(before["prefix_persistence_baseline"]["endpoint_estimate_test_contrast_dn"],
                         after["prefix_persistence_baseline"]["endpoint_estimate_test_contrast_dn"])
        self.assertNotEqual(before["endpoint"]["test_contrast_mean_dn"],
                            after["endpoint"]["test_contrast_mean_dn"])
        self.assertFalse(before["legacy_hcg_model_used"])

    def test_missing_endpoint_or_delayed_start_cannot_report_complete(self):
        missing = pilot.summarize_trace(trace_fixture().iloc[:-2], endpoint_s=20.,
                                        early_window_s=5., endpoint_half_window_s=2.)
        self.assertIsNone(missing["endpoint"])
        delayed = pilot.summarize_trace(trace_fixture().iloc[4:], endpoint_s=20.,
                                        early_window_s=5., endpoint_half_window_s=2.)
        self.assertFalse(delayed["early_window_complete"])
        self.assertIsNone(delayed["prefix_persistence_baseline"])

    def test_ratio_is_not_assessed_without_prespecified_control_threshold(self):
        summary = pilot.summarize_trace(trace_fixture(), endpoint_s=20.,
                                         early_window_s=5., endpoint_half_window_s=2.)
        self.assertIsNone(summary["endpoint"]["test_control_contrast_ratio"])
        weak = pilot.summarize_trace(trace_fixture(), endpoint_s=20., early_window_s=5.,
                                      endpoint_half_window_s=2., control_min_contrast_dn=45.)
        self.assertEqual(weak["control_status"], "below_prespecified_optical_threshold")
        self.assertIsNone(weak["endpoint"]["test_control_contrast_ratio"])

    def test_chemical_reference_is_never_treated_as_biological_control(self):
        summary = pilot.summarize_trace(trace_fixture(), endpoint_s=20., early_window_s=5.,
                                         endpoint_half_window_s=2., reference_kind="unreacted_reference_zone")
        self.assertEqual(summary["control_status"], "not_applicable_chemical_reference_zone")
        self.assertIsNone(summary["endpoint"]["test_control_contrast_ratio"])
        with self.assertRaises(ValueError):
            pilot.summarize_trace(trace_fixture(), endpoint_s=20., early_window_s=5.,
                                  endpoint_half_window_s=2., reference_kind="unreacted_reference_zone",
                                  control_min_contrast_dn=5.)

    def test_missing_real_source_never_creates_simulated_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with self.assertRaises(FileNotFoundError):
                pilot.analyze_recording(Path(directory) / "typo.mov", output,
                                        **ROIS, endpoint_s=900.)
            self.assertFalse(output.exists())

    def test_nonuniform_timestamps_and_rejected_frames_are_preserved(self):
        samples = []
        for t_ms, grey_dn in [(0., 128), (1120., 128), (2450., 150), (3680., 128)]:
            frame = np.full((60, 100, 3), 220, dtype=np.uint8)
            for name, dn in [("test_roi", 200), ("control_roi", 180), ("grey_roi", grey_dn)]:
                x, y, w, h = ROIS[name]
                frame[y:y+h, x:x+w] = dn
            samples.append(pipeline.FrameSample(t_ms, frame))
        result = pipeline.extract_intensity_timeseries(
            iter(samples), ROIS["test_roi"], grey_roi=ROIS["grey_roi"],
            control_roi=ROIS["control_roi"], background_roi=ROIS["background_roi"],
            include_rejected=True, reaction_start_s=1.)
        np.testing.assert_allclose(result.t_seconds, [-1., .12, 1.45, 2.68])
        self.assertFalse(result.frame_accepted.iloc[2])
        self.assertEqual(result.attrs["qc"]["rejected_frames"], 1)
        self.assertAlmostEqual(result.test_contrast_dn.iloc[0], 20.)
        self.assertAlmostEqual(result.control_contrast_dn.iloc[0], 40.)
        self.assertEqual(result.test_clipped_fraction.iloc[0], 0.)
        self.assertEqual(result.grey_clipped_fraction.iloc[0], 0.)

    def test_decoded_roi_clipping_fraction_is_measured(self):
        frame = np.full((60, 100, 3), 220, dtype=np.uint8)
        x, y, w, h = ROIS["grey_roi"]
        frame[y:y+h, x:x+w] = 128
        x, y, w, h = ROIS["test_roi"]
        frame[y:y+h, x:x+2] = 255
        result = pipeline.extract_intensity_timeseries(
            [pipeline.FrameSample(0., frame)], ROIS["test_roi"], grey_roi=ROIS["grey_roi"],
            control_roi=ROIS["control_roi"], background_roi=ROIS["background_roi"],
            include_rejected=True)
        self.assertAlmostEqual(result.test_clipped_fraction.iloc[0], .10)

    def test_end_to_end_streaming_video_has_metadata_and_never_uses_eager_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10., (100, 60))
            self.assertTrue(writer.isOpened())
            for idx in range(221):
                frame = np.full((60, 100, 3), 220, dtype=np.uint8)
                for name, dn in [("test_roi", 210 - idx // 10),
                                 ("control_roi", 180), ("grey_roi", 128)]:
                    x, y, w, h = ROIS[name]
                    frame[y:y+h, x:x+w] = dn
                writer.write(frame)
            writer.release()
            with mock.patch.object(pipeline, "load_frames", side_effect=AssertionError("eager load")):
                result = pilot.analyze_recording(path, Path(directory) / "run", **ROIS,
                                                 endpoint_s=20., early_window_s=5.,
                                                 endpoint_half_window_s=2.,
                                                 metadata={"run_id": "fixture", "sample_context": "simulated_video"})
            summary = result["summary"]
            self.assertTrue(summary["endpoint_window_complete"])
            self.assertTrue(summary["early_window_complete"])
            self.assertLessEqual(summary["sampled_frames"], 23)
            self.assertEqual(len(summary["provenance"]["source_sha256"]), 64)
            self.assertEqual(summary["provenance"]["trace_sha256"], hashlib.sha256(
                Path(result["outputs"]["trace_csv"]).read_bytes()).hexdigest())
            self.assertEqual(summary["provenance"]["software_sha256"]["pilot_analysis.py"],
                             pilot.SOURCE_SHA256)
            self.assertEqual(summary["provenance"]["software_sha256"]["data_pipeline.py"],
                             pipeline.SOURCE_SHA256)
            self.assertIn("python", summary["provenance"]["runtime"])
            self.assertIn("opencv-python", summary["provenance"]["runtime"])
            with Path(result["outputs"]["summary_json"]).open() as source:
                self.assertEqual(json.load(source)["scope"], "optical_pilot_only_no_disease_diagnosis")
            with self.assertRaises(FileExistsError):
                pilot.analyze_recording(path, Path(directory) / "run", **ROIS, endpoint_s=20.,
                                        early_window_s=5., endpoint_half_window_s=2.)


if __name__ == "__main__":
    unittest.main()
