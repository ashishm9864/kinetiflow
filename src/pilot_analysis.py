"""Offline optical pilot analysis for phone recordings; no disease classifier.

This workflow deliberately does not load the legacy hCG-trained checkpoints.
It reports observed T/C/background contrasts and a fixed persistence baseline,
with recording QC and reproducible metadata. It cannot diagnose infection.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Mapping

import numpy as np
import pandas as pd

import data_pipeline as pipeline

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _positive_number(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def summarize_trace(
    trace: pd.DataFrame,
    *,
    endpoint_s: float,
    early_window_s: float = 60.0,
    endpoint_half_window_s: float = 5.0,
    max_first_observation_s: float = 2.0,
    control_min_contrast_dn: float | None = None,
    reference_kind: str = "assay_control",
    max_accepted_gap_s: float = 2.0,
) -> dict:
    """Summarize a trace without training, threshold fitting or clinical labels."""
    endpoint_s = _positive_number(endpoint_s, "endpoint_s")
    early_window_s = _positive_number(early_window_s, "early_window_s")
    half_window = _positive_number(endpoint_half_window_s, "endpoint_half_window_s")
    max_accepted_gap_s = _positive_number(max_accepted_gap_s, "max_accepted_gap_s")
    max_first_observation_s = float(max_first_observation_s)
    if not np.isfinite(max_first_observation_s) or max_first_observation_s < 0:
        raise ValueError("max_first_observation_s must be finite and non-negative")
    if early_window_s >= endpoint_s - half_window:
        raise ValueError("The early window must end before the endpoint window begins")
    if endpoint_s <= half_window:
        raise ValueError("The endpoint window must begin after time zero")
    if control_min_contrast_dn is not None:
        control_min_contrast_dn = _positive_number(control_min_contrast_dn,
                                                  "control_min_contrast_dn")
    if reference_kind not in {"assay_control", "unreacted_reference_zone"}:
        raise ValueError("Unsupported reference_kind")
    if reference_kind == "unreacted_reference_zone" and control_min_contrast_dn is not None:
        raise ValueError("A chemical reference zone must not use an assay-control threshold")
    required = {"t_seconds", "I_raw", "test_contrast_dn", "control_contrast_dn",
                "frame_accepted", "grey_drift_dn"}
    if missing := required.difference(trace.columns):
        raise ValueError(f"Trace is missing columns: {sorted(missing)}")
    if trace.empty:
        raise ValueError("Trace is empty")
    t = trace.t_seconds.to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Trace timestamps must be finite and strictly increasing")
    accepted = trace.frame_accepted.to_numpy(dtype=bool)
    for name in ("I_raw", "test_contrast_dn", "control_contrast_dn", "grey_drift_dn"):
        if not np.isfinite(trace.loc[accepted, name].to_numpy(dtype=float)).all():
            raise ValueError(f"Accepted frames contain non-finite {name}")
    warnings: list[str] = []
    after_start = accepted & (t >= 0)
    first_accepted = float(t[after_start][0]) if after_start.any() else None
    if first_accepted is None:
        warnings.append("No usable observations at or after the marked reaction start.")
    elif first_accepted > max_first_observation_s:
        warnings.append("The first usable observation is later than the prespecified limit.")
    n_rejected = int((~accepted).sum())
    if n_rejected:
        warnings.append(f"{n_rejected} sampled frames failed grey-reference screening; kept in CSV.")
    timestamp_fallback = bool("timestamp_source" in trace and
                              trace.timestamp_source.str.contains("fallback").any())
    if timestamp_fallback:
        warnings.append("Some timestamps use nominal-FPS fallback; verify the original video's timing.")
    clip_columns = [f"{name}_clipped_fraction" for name in ("test", "control", "background", "grey")]
    clipping_assessed = all(name in trace for name in clip_columns)
    if clipping_assessed:
        clip_values = trace[clip_columns].to_numpy(dtype=float)
        clipping_assessed = bool(np.isfinite(clip_values).all())
    if clipping_assessed:
        if np.any((clip_values < 0) | (clip_values > 1)):
            raise ValueError("Clipped fractions must be in [0, 1]")
        clipped = np.any(clip_values >= 0.05, axis=1)
        reference_clipped = bool(trace.grey_clipped_fraction.iloc[0] >= 0.05)
        clipping_frames = int(clipped.sum())
        if clipping_frames:
            warnings.append(f"{clipping_frames} sampled frames have at least 5% clipped grayscale pixels in a required region.")
    else:
        clipped = np.zeros(len(trace), dtype=bool)
        reference_clipped = False
        clipping_frames = 0
        warnings.append("ROI clipping was not assessed for this trace; quantitative recording checks are incomplete.")
    early = trace.loc[accepted & (t >= 0) & (t <= early_window_s)]
    early_has_clipping = bool(reference_clipped or np.any(clipped & (t >= 0) & (t <= early_window_s)))
    early_complete = bool(len(early) >= 3 and first_accepted is not None
                          and first_accepted <= max_first_observation_s
                          and early.t_seconds.iloc[-1] >= early_window_s - max_accepted_gap_s
                          and np.max(np.diff(early.t_seconds)) <= max_accepted_gap_s
                          and not early_has_clipping)
    if not early_complete:
        warnings.append("The prespecified early observation window is incomplete.")
    start_s, end_s = endpoint_s - half_window, endpoint_s + half_window
    late = trace.loc[accepted & (t >= start_s) & (t <= end_s)]
    endpoint_has_clipping = bool(reference_clipped or np.any(clipped & (t >= start_s) & (t <= end_s)))
    endpoint_complete = bool(
        t[0] <= start_s and t[-1] >= end_s and len(late) >= 3
        and float(late.t_seconds.iloc[0]) <= start_s + max_accepted_gap_s
        and float(late.t_seconds.iloc[-1]) >= end_s - max_accepted_gap_s
        and np.max(np.diff(late.t_seconds)) <= max_accepted_gap_s
        and not endpoint_has_clipping
    )
    if not endpoint_complete:
        warnings.append("The endpoint window is incomplete or lacks usable observations at both edges.")
    if early_has_clipping:
        warnings.append("Clipping invalidates the early-prefix comparison; its estimate is suppressed.")
    if endpoint_has_clipping:
        warnings.append("Clipping invalidates the quantitative endpoint; its value is suppressed.")
    endpoint = None
    control_status = ("not_applicable_chemical_reference_zone" if reference_kind == "unreacted_reference_zone"
                      else "not_assessed_no_prespecified_threshold")
    if endpoint_complete:
        test = float(late.test_contrast_dn.mean())
        control = float(late.control_contrast_dn.mean())
        endpoint = {
            "window_start_s": start_s,
            "window_end_s": end_s,
            "n_accepted_frames": int(len(late)),
            "test_contrast_mean_dn": test,
            "test_contrast_sd_dn": float(late.test_contrast_dn.std(ddof=1)),
            "control_contrast_mean_dn": control,
            "control_contrast_sd_dn": float(late.control_contrast_dn.std(ddof=1)),
            "legacy_test_roi_mean_dn": float(late.I_raw.mean()),
            "test_control_contrast_ratio": None,
        }
        if control_min_contrast_dn is not None:
            above = control >= control_min_contrast_dn
            control_status = ("above_prespecified_optical_threshold" if above
                              else "below_prespecified_optical_threshold")
            if above:
                endpoint["test_control_contrast_ratio"] = test / control
            else:
                warnings.append("Control contrast is below the prespecified optical threshold.")
    elif reference_kind == "assay_control":
        control_status = "not_assessed_incomplete_endpoint"
    if reference_kind == "assay_control" and control_min_contrast_dn is None:
        warnings.append("No assay-specific control threshold was supplied; assay validity is not established.")
    if reference_kind == "unreacted_reference_zone":
        warnings.append("The second zone is a chemical reference, not a biological assay control; no T/C ratio is computed.")
    baseline = None
    if early_complete:
        # The policy is fixed before any endpoint is read: last five accepted
        # early observations, no centered smooth, optimization or learned model.
        prefix_tail = early.tail(5)
        estimate = float(prefix_tail.test_contrast_dn.mean())
        baseline = {
            "method": "mean_of_last_five_accepted_early_observations_held_constant",
            "early_window_s": early_window_s,
            "last_observation_s": float(prefix_tail.t_seconds.iloc[-1]),
            "n_observations": int(len(prefix_tail)),
            "endpoint_estimate_test_contrast_dn": estimate,
            "signed_error_dn": None,
            "absolute_error_dn": None,
        }
        if endpoint is not None:
            error = estimate - endpoint["test_contrast_mean_dn"]
            baseline["signed_error_dn"] = error
            baseline["absolute_error_dn"] = abs(error)
    # Acquisition checks and a threshold comparison are not clinical validity.
    state = "ready_for_optical_pilot_comparison"
    if not endpoint_complete or not early_complete:
        state = "incomplete_recording_windows"
    elif n_rejected or timestamp_fallback or clipping_frames or not clipping_assessed or (control_min_contrast_dn is not None and
                       control_status == "below_prespecified_optical_threshold"):
        state = "review_recording_quality"
    return {
        "scope": "optical_pilot_only_no_disease_diagnosis",
        "legacy_hcg_model_used": False,
        "recording_status": state,
        "sampled_frames": int(len(trace)),
        "accepted_frames": int(accepted.sum()),
        "rejected_frames": n_rejected,
        "reaction_time_observation_span_s": [float(t[0]), float(t[-1])],
        "video_observation_span_s": ([float(trace.video_time_s.iloc[0]), float(trace.video_time_s.iloc[-1])]
                                     if "video_time_s" in trace else None),
        "first_accepted_after_start_s": first_accepted,
        "max_grey_drift_dn": float(trace.grey_drift_dn.max()),
        "max_accepted_gap_s": max_accepted_gap_s,
        "timestamp_fallback_present": timestamp_fallback,
        "roi_clipping_assessed": clipping_assessed,
        "clipping_flagged_frames": clipping_frames,
        "early_window_complete": early_complete,
        "endpoint_window_complete": endpoint_complete,
        "endpoint": endpoint,
        "control_status": control_status,
        "reference_kind": reference_kind,
        "reference_label": ("chemical reference zone" if reference_kind == "unreacted_reference_zone"
                            else "assay control-line region"),
        "prefix_persistence_baseline": baseline,
        "warnings": warnings,
        "limitations": [
            "Optical contrast is not antigen concentration, clinical sensitivity or disease status.",
            "The constant-prefix baseline is a comparator; it is not a validated early result.",
            "Grey normalization does not correct motion, autofocus, local tone mapping or HDR.",
            "Frame screening is not a guarantee that assay chemistry or control function is valid.",
        ],
    }


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_distinct_rois(rois: Mapping[str, pipeline.ROI]) -> None:
    items = list(rois.items())
    for i, (name, roi) in enumerate(items):
        if len(roi) != 4 or any(isinstance(v, bool) or int(v) != v for v in roi):
            raise ValueError(f"{name} ROI must have four integer coordinates")
        x, y, w, h = roi
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"{name} ROI has invalid dimensions")
        for other_name, other in items[i+1:]:
            ox, oy, ow, oh = other
            if x < ox + ow and ox < x + w and y < oy + oh and oy < y + h:
                raise ValueError(f"{name} and {other_name} ROIs overlap")


def analyze_recording(
    source: str | Path,
    output_dir: str | Path,
    *,
    test_roi: pipeline.ROI,
    control_roi: pipeline.ROI,
    background_roi: pipeline.ROI,
    grey_roi: pipeline.ROI,
    endpoint_s: float,
    early_window_s: float = 60.0,
    reaction_start_s: float = 0.0,
    endpoint_half_window_s: float = 5.0,
    sample_hz: float = 1.0,
    max_grey_drift_dn: float = 3.0,
    max_first_observation_s: float = 2.0,
    control_min_contrast_dn: float | None = None,
    metadata: Mapping | None = None,
    max_accepted_gap_s: float | None = None,
) -> dict:
    """Analyze one recording and save auditable CSV, JSON and Markdown outputs.

    ``reaction_start_s`` marks the sample/application start in video seconds.
    Endpoint and early windows are relative to that mark, and must be fixed
    according to the chosen assay/protocol before collecting a run.
    """
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Recording file does not exist: {source}")
    sample_hz = _positive_number(sample_hz, "sample_hz")
    if sample_hz > 1.0:
        raise ValueError("Phone pilot sampling is limited to at most 1 Hz")
    max_accepted_gap_s = (max(2.0, 1.5 / sample_hz) if max_accepted_gap_s is None
                          else _positive_number(max_accepted_gap_s, "max_accepted_gap_s"))
    rois = {"test": test_roi, "control": control_roi,
            "background": background_roi, "grey": grey_roi}
    _validate_distinct_rois(rois)
    metadata = dict(metadata or {})
    json.dumps(metadata, allow_nan=False)  # Reject invalid metadata before writing artifacts.
    reference_kind = ("unreacted_reference_zone" if metadata.get("platform") == "paper_microfluidic_chemical"
                      else "assay_control")
    # Validate analysis policy before spending time on a long recording.
    summarize_trace(pd.DataFrame({
        "t_seconds": [0.0], "I_raw": [0.0], "test_contrast_dn": [0.0],
        "control_contrast_dn": [0.0], "frame_accepted": [True], "grey_drift_dn": [0.0],
    }), endpoint_s=endpoint_s, early_window_s=early_window_s,
        endpoint_half_window_s=endpoint_half_window_s,
        max_first_observation_s=max_first_observation_s,
        control_min_contrast_dn=control_min_contrast_dn, reference_kind=reference_kind,
        max_accepted_gap_s=max_accepted_gap_s)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"trace_csv": output_dir / "trace.csv", "summary_json": output_dir / "summary.json",
             "report_md": output_dir / "report.md"}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("This output folder already contains run artifacts; choose a new folder")
    trace = pipeline.extract_intensity_timeseries(
        pipeline.iter_frames(source, sample_hz=sample_hz), test_roi,
        grey_roi=grey_roi, control_roi=control_roi, background_roi=background_roi,
        reaction_start_s=reaction_start_s, max_grey_drift_dn=max_grey_drift_dn,
        include_rejected=True,
    )
    summary = summarize_trace(
        trace, endpoint_s=endpoint_s, early_window_s=early_window_s,
        endpoint_half_window_s=endpoint_half_window_s,
        max_first_observation_s=max_first_observation_s,
        control_min_contrast_dn=control_min_contrast_dn,
        reference_kind=reference_kind,
        max_accepted_gap_s=max_accepted_gap_s,
    )
    summary["provenance"] = {
        "analysis_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source), "source_sha256": _file_digest(source),
        "source_bytes": source.stat().st_size,
        "metadata": metadata,
        "rois_xywh": {key: list(value) for key, value in rois.items()},
        "policy": {"endpoint_s": endpoint_s, "early_window_s": early_window_s,
                   "signal_polarity": 1,
                   "signal_definition": "background_minus_test_grey_normalized",
                   "reaction_start_video_s": reaction_start_s,
                   "endpoint_half_window_s": endpoint_half_window_s,
                   "sample_hz": sample_hz, "max_grey_drift_dn": max_grey_drift_dn,
                   "max_first_observation_s": max_first_observation_s,
                   "max_accepted_gap_s": max_accepted_gap_s,
                   "control_min_contrast_dn": control_min_contrast_dn},
        "software_sha256": {"pilot_analysis.py": SOURCE_SHA256,
                            "data_pipeline.py": pipeline.SOURCE_SHA256},
        "runtime": {"python": platform.python_version(),
                    **{name: importlib.metadata.version(name)
                       for name in ("opencv-python", "numpy", "pandas", "scipy")}},
    }
    pipeline.save_timeseries_csv(trace, paths["trace_csv"])
    summary["provenance"]["trace_sha256"] = _file_digest(paths["trace_csv"])
    paths["summary_json"].write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    paths["report_md"].write_text(_report(summary))
    return {"summary": summary, "outputs": {key: str(path) for key, path in paths.items()}}


def _report(summary: dict) -> str:
    lines = ["# KinetiFlow phone pilot — optical recording report", "",
             "This is an analytical pilot report. No disease diagnosis or hCG model was used.", "",
             f"Recording status: **{summary['recording_status']}**",
             f"Frames: {summary['sampled_frames']} sampled; {summary['rejected_frames']} screened out.",
             f"Control assessment: {summary['control_status']}", ""]
    if endpoint := summary["endpoint"]:
        lines += [f"Observed endpoint reaction/test-zone contrast: {endpoint['test_contrast_mean_dn']:.3f} DN.",
                  f"Observed endpoint {summary['reference_label']} contrast: {endpoint['control_contrast_mean_dn']:.3f} DN.", ""]
    if baseline := summary["prefix_persistence_baseline"]:
        error = baseline["absolute_error_dn"]
        lines += [f"Fixed early-prefix persistence estimate: {baseline['endpoint_estimate_test_contrast_dn']:.3f} DN.",
                  f"Absolute error against observed endpoint: {error:.3f} DN." if error is not None
                  else "No complete endpoint available for baseline comparison.", ""]
    lines += ["## Recording checks", ""] + [f"- {warning}" for warning in summary["warnings"]]
    lines += ["", "## Limits", ""] + [f"- {limit}" for limit in summary["limitations"]]
    lines += ["", "The JSON contains source and software fingerprints, ROI coordinates, marked start,",
              "analysis policy and run metadata. Rejected observations remain in the CSV.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline phone-video optical pilot; no diagnosis")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("test", "control", "background", "grey"):
        parser.add_argument(f"--{name}-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--pick-rois", action="store_true")
    parser.add_argument("--endpoint-s", type=float, required=True)
    parser.add_argument("--early-window-s", type=float, default=60.0)
    parser.add_argument("--reaction-start-s", type=float, default=0.0)
    parser.add_argument("--endpoint-half-window-s", type=float, default=5.0)
    parser.add_argument("--sample-hz", type=float, default=1.0)
    parser.add_argument("--max-grey-drift-dn", type=float, default=3.0)
    parser.add_argument("--max-first-observation-s", type=float, default=2.0)
    parser.add_argument("--max-accepted-gap-s", type=float,
                        help="Maximum usable-observation gap; default max(2, 1.5/sample_hz).")
    parser.add_argument("--control-min-contrast-dn", type=float)
    parser.add_argument("--metadata-json", type=Path)
    args = parser.parse_args()
    rois = {name: getattr(args, f"{name}_roi") for name in ("test", "control", "background", "grey")}
    if args.pick_rois:
        stream = pipeline.iter_frames(args.source)
        try:
            frame = next(stream).frame
        finally:
            stream.close()
        for name in rois:
            rois[name] = pipeline.pick_roi_interactive(frame, f"Select {name} region")
    if any(roi is None for roi in rois.values()):
        parser.error("Provide all four ROIs, or select them with --pick-rois")
    metadata = json.loads(args.metadata_json.read_text()) if args.metadata_json else {}
    if not isinstance(metadata, dict):
        parser.error("Metadata JSON must contain an object")
    result = analyze_recording(
        args.source, args.output_dir, **{f"{key}_roi": tuple(value) for key, value in rois.items()},
        endpoint_s=args.endpoint_s, early_window_s=args.early_window_s,
        reaction_start_s=args.reaction_start_s, endpoint_half_window_s=args.endpoint_half_window_s,
        sample_hz=args.sample_hz, max_grey_drift_dn=args.max_grey_drift_dn,
        max_first_observation_s=args.max_first_observation_s,
        control_min_contrast_dn=args.control_min_contrast_dn, metadata=metadata,
        max_accepted_gap_s=args.max_accepted_gap_s,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
