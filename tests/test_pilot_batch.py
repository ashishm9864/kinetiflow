"""Train/held-out separation and provenance tests using generated summaries."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_batch_test", ROOT / "scripts" / "analyze_pilot_batch.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


def make_summary(tmp_path, run_id, level, *, contrast=None, status="ready_for_optical_pilot_comparison",
                 endpoint_s=60.0, early_window_s=20.0, source_hash=None, polarity=1):
    directory = tmp_path / run_id
    directory.mkdir()
    trace = directory / "trace.csv"
    trace.write_text("t_seconds,test_contrast_dn\n0,1\n20,2\n60,3\n")
    contrast = 5.0 + 2.0 * level if contrast is None else contrast
    summary = {
        "scope": "optical_pilot_only_no_disease_diagnosis", "legacy_hcg_model_used": False,
        "recording_status": status, "early_window_complete": True, "endpoint_window_complete": True,
        "reference_kind": "unreacted_reference_zone", "warnings": [],
        "endpoint": {"test_contrast_mean_dn": contrast, "window_start_s": endpoint_s - 5,
                     "window_end_s": endpoint_s + 5},
        "prefix_persistence_baseline": {"method": batch.BASELINE_METHOD,
                                        "early_window_s": early_window_s,
                                        "endpoint_estimate_test_contrast_dn": contrast - 1},
        "provenance": {
            "source_sha256": source_hash or hashlib.sha256(run_id.encode()).hexdigest(),
            "trace_sha256": batch.digest(trace),
            "metadata": {"run_id": run_id, "platform": batch.PLATFORM},
            "policy": {"endpoint_s": endpoint_s, "endpoint_half_window_s": 5.0,
                       "early_window_s": early_window_s, "sample_hz": 1.0,
                       "max_grey_drift_dn": 3.0, "max_accepted_gap_s": 2.0,
                       "signal_polarity": polarity, "signal_definition": batch.SIGNAL_DEFINITION},
        },
    }
    path = directory / "summary.json"
    path.write_text(json.dumps(summary))
    return path


def write_manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["summary_json", "run_id", "role", "known_level", "unit"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_rows(tmp_path):
    rows = []
    for run_id, role, level in [("C0", "calibration", 0), ("C10", "calibration", 10),
                                ("C100", "calibration", 100), ("E3", "evaluation", 3.5),
                                ("E15", "evaluation", 15), ("X10", "challenge", 10)]:
        path = make_summary(tmp_path, run_id, level)
        rows.append({"summary_json": str(path.relative_to(tmp_path)), "run_id": run_id,
                     "role": role, "known_level": level, "unit": batch.UNIT})
    return rows


def edit_summary(tmp_path, row, mutate):
    path = tmp_path / row["summary_json"]
    summary = json.loads(path.read_text())
    mutate(summary)
    path.write_text(json.dumps(summary))


def test_endpoint_60_early_20_policy_and_frozen_linear_fit(tmp_path):
    report = batch.analyze_batch(write_manifest(tmp_path, make_rows(tmp_path)))
    assert report["status"] == "complete"
    assert report["model"]["intercept_dn"] == pytest.approx(5)
    assert report["model"]["slope_dn_per_unit"] == pytest.approx(2)
    assert report["model"]["fit_run_ids"] == ["C0", "C10", "C100"]
    assert report["metrics_by_role"]["evaluation"]["inverse_level"]["rmse"] == pytest.approx(0, abs=1e-12)
    optical = report["metrics_by_role"]["evaluation"]["fixed_prefix_persistence"]
    assert optical["early_window_s"] == 20
    assert optical["endpoint_mae"] == pytest.approx(1)
    assert report["policy"]["endpoint_s"] == 60


def test_evaluation_label_invariance_of_coefficients_and_predictions(tmp_path):
    rows = make_rows(tmp_path)
    path = write_manifest(tmp_path, rows)
    before = batch.analyze_batch(path)
    for row in rows:
        if row["role"] == "evaluation":
            row["known_level"] = 999
    after = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert after["model"] == before["model"]
    for left, right in zip(before["runs"], after["runs"]):
        assert left["estimated_level"] == right["estimated_level"]
    assert before["metrics_by_role"]["evaluation"] != after["metrics_by_role"]["evaluation"]


def test_challenge_outcomes_never_fit_the_curve(tmp_path):
    rows = make_rows(tmp_path)
    before = batch.analyze_batch(write_manifest(tmp_path, rows))
    edit_summary(tmp_path, rows[-1], lambda s: s["endpoint"].update(test_contrast_mean_dn=100_000))
    after = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert before["model"] == after["model"]
    assert before["metrics_by_role"]["evaluation"] == after["metrics_by_role"]["evaluation"]
    assert after["metrics_by_role"]["challenge"]["inverse_level"]["rmse"] > 1000


def test_qc_review_outlier_is_logged_and_not_fit(tmp_path):
    rows = make_rows(tmp_path)
    path = make_summary(tmp_path, "BAD", 10, contrast=99999, status="review_recording_quality")
    rows.append({"summary_json": str(path), "run_id": "BAD", "role": "calibration", "known_level": 10, "unit": batch.UNIT})
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["counts"]["calibration"] == {"listed": 4, "usable": 3, "excluded": 1}
    assert report["model"]["slope_dn_per_unit"] == pytest.approx(2)
    assert report["runs"][-1]["estimated_level"] is None
    assert "review_recording_quality" in report["runs"][-1]["exclusion_reason"]


def test_insufficient_usable_calibration_still_writes_all_failures(tmp_path):
    rows = make_rows(tmp_path)
    for row in rows:
        if row["role"] == "calibration":
            edit_summary(tmp_path, row, lambda s: s.update(recording_status="incomplete_recording_windows"))
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["status"] == "calibration_unavailable"
    assert report["model"] is None
    assert len(report["runs"]) == len(rows)
    assert report["metrics_by_role"]["evaluation"]["inverse_level"]["n"] == 0
    assert report["metrics_by_role"]["evaluation"]["fixed_prefix_persistence"]["n_complete_usable_devices"] == 2
    batch.write_report(report, tmp_path / "outputs")
    assert json.loads((tmp_path / "outputs" / "batch_summary.json").read_text())["fit_error"]


@pytest.mark.parametrize("duplicate_index", [1, 3])
def test_same_video_repeated_within_or_across_roles_is_rejected(tmp_path, duplicate_index):
    rows = make_rows(tmp_path)
    first = json.loads((tmp_path / rows[0]["summary_json"]).read_text())["provenance"]["source_sha256"]
    edit_summary(tmp_path, rows[duplicate_index], lambda s: s["provenance"].update(source_sha256=first))
    with pytest.raises(ValueError, match="Pseudoreplication"):
        batch.analyze_batch(write_manifest(tmp_path, rows))


def test_units_cannot_be_silently_pooled(tmp_path):
    rows = make_rows(tmp_path)
    rows[3]["unit"] = "mg/L KIO3"
    with pytest.raises(ValueError, match="common unit"):
        batch.analyze_batch(write_manifest(tmp_path, rows))


@pytest.mark.parametrize("change", [{"endpoint_s": 120}, {"signal_polarity": -1}, {"early_window_s": 30}])
def test_different_analysis_policies_cannot_be_pooled(tmp_path, change):
    rows = make_rows(tmp_path)
    edit_summary(tmp_path, rows[3], lambda s: s["provenance"]["policy"].update(change))
    # Endpoint/baseline may become internally inconsistent, so policy failures
    # must either reject pooling or explicitly exclude that unusable summary.
    report = None
    try:
        report = batch.analyze_batch(write_manifest(tmp_path, rows))
    except ValueError as exc:
        assert "differs within the batch" in str(exc)
    if report is not None:
        assert report["runs"][3]["status"] == "excluded"


def test_changed_trace_cannot_be_scored_from_old_summary(tmp_path):
    rows = make_rows(tmp_path)
    (tmp_path / "E3" / "trace.csv").write_text("modified trace\n")
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["runs"][3]["status"] == "excluded"
    assert "changed" in report["runs"][3]["exclusion_reason"]
    assert report["counts"]["evaluation"]["excluded"] == 1


def test_incompatible_platform_is_visible_exclusion(tmp_path):
    rows = make_rows(tmp_path)
    edit_summary(tmp_path, rows[3], lambda s: s["provenance"]["metadata"].update(platform="lateral_flow_antigen"))
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["runs"][3]["status"] == "excluded"
    assert "paper_microfluidic_chemical" in report["runs"][3]["exclusion_reason"]


def test_negative_inverse_estimates_are_retained_not_clipped(tmp_path):
    rows = make_rows(tmp_path)
    edit_summary(tmp_path, rows[3], lambda s: s["endpoint"].update(test_contrast_mean_dn=-5))
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["runs"][3]["estimated_level"] == pytest.approx(-5)


def test_output_fingerprints_and_inputs_are_immutable(tmp_path):
    manifest = write_manifest(tmp_path, make_rows(tmp_path))
    before = {path: batch.digest(path) for path in tmp_path.rglob("*") if path.is_file()}
    report = batch.analyze_batch(manifest)
    output = tmp_path / "outputs"
    batch.write_report(report, output)
    saved = json.loads((output / "batch_summary.json").read_text())
    assert saved["provenance"]["manifest_sha256"] == before[manifest]
    assert saved["provenance"]["batch_runs_csv_sha256"] == batch.digest(output / "batch_runs.csv")
    assert all(batch.digest(path) == original for path, original in before.items())
    with pytest.raises(FileExistsError):
        batch.write_report(report, output)


def test_missing_summary_is_a_counted_exclusion(tmp_path):
    rows = make_rows(tmp_path)
    (tmp_path / rows[3]["summary_json"]).unlink()
    report = batch.analyze_batch(write_manifest(tmp_path, rows))
    assert report["counts"]["evaluation"] == {"listed": 2, "usable": 1, "excluded": 1}
    assert "FileNotFoundError" in report["runs"][3]["exclusion_reason"]
