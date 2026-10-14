"""Frozen linear calibration and held-out scoring for the iodate optical pilot.

Reads recorded summaries only. It does not run an antigen model, choose a
calibration curve using evaluation outcomes, or make a disease diagnosis.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np

UNIT = "mg/L as-I"
PLATFORM = "paper_microfluidic_chemical"
SIGNAL_DEFINITION = "background_minus_test_grey_normalized"
BASELINE_METHOD = "mean_of_last_five_accepted_early_observations_held_constant"
ROLES = ("calibration", "evaluation", "challenge")
REQUIRED_COLUMNS = {"summary_json", "run_id", "role", "known_level", "unit"}
SHA256 = re.compile(r"[0-9a-f]{64}")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def finite_number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires summary_json, run_id, role, known_level, unit")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest contains no runs")
    seen: set[str] = set()
    for row in rows:
        row["run_id"] = row["run_id"].strip()
        row["role"] = row["role"].strip()
        row["unit"] = row["unit"].strip()
        if not row["run_id"] or row["run_id"] in seen:
            raise ValueError("Every physical-device run_id must be nonempty and unique")
        seen.add(row["run_id"])
        if row["role"] not in ROLES:
            raise ValueError(f"{row['run_id']}: unsupported role {row['role']!r}")
        if row["unit"] != UNIT:
            raise ValueError(f"{row['run_id']}: use the explicit common unit {UNIT!r}")
        row["known_level"] = finite_number(row["known_level"], "known_level")
        if row["known_level"] < 0:
            raise ValueError("Known iodate levels as iodine must be nonnegative")
        if not row["summary_json"] or not row["summary_json"].strip():
            raise ValueError(f"{row['run_id']}: summary_json path is missing")
        summary_path = Path(row["summary_json"]).expanduser()
        row["summary_json"] = str((path.parent / summary_path).resolve())
    return rows


def policy_from_summary(summary: dict, unit: str) -> dict:
    provenance = summary["provenance"]
    policy = provenance["policy"]
    metadata = provenance["metadata"]
    if metadata.get("platform") != PLATFORM:
        raise ValueError("This batch helper requires paper_microfluidic_chemical summaries")
    if summary.get("reference_kind") != "unreacted_reference_zone":
        raise ValueError("Chemical reference must not be treated as an assay control")
    if policy.get("signal_definition") != SIGNAL_DEFINITION:
        raise ValueError("Summary lacks the explicit compatible optical signal definition; reanalyze it")
    polarity = finite_number(policy["signal_polarity"], "signal_polarity")
    if polarity not in (-1, 1):
        raise ValueError("signal_polarity must be +1 or -1")
    result = {"platform": PLATFORM, "unit": unit,
              "signal_definition": SIGNAL_DEFINITION, "signal_polarity": int(polarity)}
    for key in ("endpoint_s", "endpoint_half_window_s", "early_window_s", "sample_hz",
                "max_grey_drift_dn", "max_accepted_gap_s"):
        result[key] = finite_number(policy[key], key)
    if result["early_window_s"] <= 0 or result["endpoint_s"] <= result["early_window_s"] + result["endpoint_half_window_s"]:
        raise ValueError("Endpoint window must begin after the prespecified early prefix")
    if any(result[key] <= 0 for key in (
        "endpoint_half_window_s", "sample_hz", "max_accepted_gap_s",
    )) or result["max_grey_drift_dn"] < 0:
        raise ValueError("Summary contains an invalid acquisition policy")
    return result


def load_run(row: dict) -> tuple[dict, dict | None]:
    record = {
        **row, "status": "excluded", "exclusion_reason": "", "recording_status": "unreadable",
        "summary_json_sha256": None, "source_sha256": None, "trace_sha256": None,
        "endpoint_contrast_dn": None, "early_prefix_persistence_dn": None,
        "persistence_signed_error_dn": None, "estimated_level": None,
        "level_signed_error": None, "summary_warnings": [],
    }
    path = Path(row["summary_json"])
    try:
        record["summary_json_sha256"] = digest(path)
        summary = json.loads(path.read_text())
        if not isinstance(summary, dict):
            raise ValueError("Summary must be a JSON object")
        record["recording_status"] = summary.get("recording_status", "missing")
        record["summary_warnings"] = summary.get("warnings", [])
        provenance = summary["provenance"]
        source_hash = provenance["source_sha256"]
        if not isinstance(source_hash, str) or not SHA256.fullmatch(source_hash):
            raise ValueError("Summary requires an original-recording SHA-256")
        record["source_sha256"] = source_hash
        declared_run = provenance["metadata"].get("run_id")
        if declared_run != row["run_id"]:
            raise ValueError("Manifest run_id does not match the recording summary")
        policy = policy_from_summary(summary, row["unit"])
        if summary.get("scope") != "optical_pilot_only_no_disease_diagnosis" or summary.get("legacy_hcg_model_used") is not False:
            raise ValueError("Summary is not from the optical pilot workflow")
        trace_path = path.parent / "trace.csv"
        declared_trace_hash = provenance["trace_sha256"]
        if not isinstance(declared_trace_hash, str) or not SHA256.fullmatch(declared_trace_hash):
            raise ValueError("Summary requires a trace CSV fingerprint")
        record["trace_sha256"] = digest(trace_path)
        if record["trace_sha256"] != declared_trace_hash:
            raise ValueError("Trace CSV has changed since this summary was recorded")
        if record["recording_status"] != "ready_for_optical_pilot_comparison":
            record["exclusion_reason"] = "recording QC: " + str(record["recording_status"])
            return record, policy
        if summary.get("early_window_complete") is not True or summary.get("endpoint_window_complete") is not True:
            raise ValueError("Both prespecified observation windows must be complete")
        endpoint = summary["endpoint"]
        baseline = summary["prefix_persistence_baseline"]
        if not isinstance(endpoint, dict) or not isinstance(baseline, dict):
            raise ValueError("Complete endpoint and early-prefix baseline are missing")
        if baseline.get("method") != BASELINE_METHOD or finite_number(baseline["early_window_s"], "baseline early window") != policy["early_window_s"]:
            raise ValueError("Summary baseline does not match the frozen early-prefix persistence policy")
        expected_start = policy["endpoint_s"] - policy["endpoint_half_window_s"]
        expected_end = policy["endpoint_s"] + policy["endpoint_half_window_s"]
        if not np.isclose(finite_number(endpoint["window_start_s"], "endpoint window start"), expected_start) or not np.isclose(
            finite_number(endpoint["window_end_s"], "endpoint window end"), expected_end
        ):
            raise ValueError("Observed endpoint does not match the declared policy")
        record["endpoint_contrast_dn"] = finite_number(endpoint["test_contrast_mean_dn"], "endpoint contrast")
        record["early_prefix_persistence_dn"] = finite_number(baseline["endpoint_estimate_test_contrast_dn"], "early persistence contrast")
        record["persistence_signed_error_dn"] = record["early_prefix_persistence_dn"] - record["endpoint_contrast_dn"]
        record["status"] = "usable"
        return record, policy
    except (OSError, ValueError, TypeError, KeyError) as exc:
        record["exclusion_reason"] = f"{type(exc).__name__}: {exc}"
        return record, None


def level_metrics(rows: list[dict]) -> dict:
    usable = [row for row in rows if row["estimated_level"] is not None]
    error = np.asarray([row["level_signed_error"] for row in usable], dtype=float)
    return {"n": len(usable), "unit": UNIT,
            "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else None,
            "mae": float(np.mean(np.abs(error))) if len(error) else None,
            "bias": float(error.mean()) if len(error) else None}


def analyze_batch(manifest_path: str | Path) -> dict:
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = read_manifest(manifest_path)
    records, policies = [], []
    seen_source: dict[str, str] = {}
    for row in manifest:
        record, policy = load_run(row)
        original = record["source_sha256"]
        if original is not None:
            if original in seen_source:
                raise ValueError(
                    f"Pseudoreplication: {record['run_id']} and {seen_source[original]} share "
                    "the same original recording. Retain one analysis per physical-device run."
                )
            seen_source[original] = record["run_id"]
        records.append(record)
        if policy is not None:
            policies.append((record["run_id"], policy))
    policy = policies[0][1] if policies else None
    for run_id, other_policy in policies[1:]:
        if other_policy != policy:
            raise ValueError(f"{run_id}: endpoint, polarity, platform or acquisition policy differs within the batch")
    counts = {role: {"listed": 0, "usable": 0, "excluded": 0} for role in ROLES}
    for row in records:
        counts[row["role"]]["listed"] += 1
        counts[row["role"]][row["status"]] += 1
    calibration = [row for row in records if row["role"] == "calibration" and row["status"] == "usable"]
    model, fit_error = None, None
    x = np.asarray([row["known_level"] for row in calibration], dtype=float)
    y = np.asarray([row["endpoint_contrast_dn"] for row in calibration], dtype=float)
    if len(calibration) < 3 or len(np.unique(x)) < 2:
        fit_error = "Need at least three usable calibration devices spanning at least two known levels"
    else:
        intercept, slope = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        if not np.isfinite([intercept, slope]).all() or policy["signal_polarity"] * slope <= 1e-12:
            fit_error = "Calibration slope is zero or conflicts with the prespecified optical polarity"
        else:
            residual = y - (intercept + slope * x)
            model = {"type": "ordinary_least_squares_linear_endpoint_contrast",
                     "equation": "endpoint_contrast_dn = intercept_dn + slope_dn_per_unit * known_level",
                     "intercept_dn": float(intercept), "slope_dn_per_unit": float(slope), "unit": UNIT,
                     "n_calibration_devices": len(calibration), "known_levels": sorted(np.unique(x).tolist()),
                     "fit_run_ids": [row["run_id"] for row in calibration],
                     "calibration_endpoint_rmse_dn": float(np.sqrt(np.mean(residual**2))),
                     "calibration_endpoint_mae_dn": float(np.mean(np.abs(residual))),
                     "evaluation_labels_used_for_fit": False}
            for row in records:
                if row["status"] == "usable":
                    row["estimated_level"] = float((row["endpoint_contrast_dn"] - intercept) / slope)
                    row["level_signed_error"] = row["estimated_level"] - row["known_level"]
    role_metrics = {}
    for role in ROLES:
        group = [row for row in records if row["role"] == role]
        usable = [row for row in group if row["status"] == "usable"]
        optical_error = np.asarray([row["persistence_signed_error_dn"] for row in usable], dtype=float)
        role_metrics[role] = {
            "inverse_level": level_metrics(group),
            "fixed_prefix_persistence": {
                "n_complete_usable_devices": len(usable), "unit": "DN",
                "early_window_s": policy["early_window_s"] if policy is not None else None,
                "endpoint_mae": float(np.mean(np.abs(optical_error))) if len(optical_error) else None,
                "endpoint_rmse": float(np.sqrt(np.mean(optical_error**2))) if len(optical_error) else None,
                "mean_early_prefix_persistence_dn": float(np.mean([row["early_prefix_persistence_dn"] for row in usable])) if usable else None,
                "mean_observed_endpoint_dn": float(np.mean([row["endpoint_contrast_dn"] for row in usable])) if usable else None,
            },
        }
    return {
        "scope": "iodate_paper_optical_pilot_no_disease_diagnosis",
        "status": "complete" if model is not None else "calibration_unavailable",
        "fit_error": fit_error, "policy": policy, "counts": counts,
        "model": model, "metrics_by_role": role_metrics, "runs": records,
        "provenance": {
            "analysis_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(manifest_path), "manifest_sha256": digest(manifest_path),
            "batch_software_sha256": digest(Path(__file__)),
            "runtime": {"python": platform.python_version(), "numpy": np.__version__},
            "original_hashes_are_recorded_summary_provenance_not_reread_videos": True,
        },
        "limitations": [
            "Evaluation and challenge labels are scored only after fitting on calibration devices.",
            "Challenge results are separate from nominal evaluation performance.",
            "No excluded or QC-review run contributes to calibration or performance metrics; every run is listed.",
            "The prespecified linear curve may be inadequate if chemistry or camera response is nonlinear.",
            "Negative and out-of-range estimates are retained; predictions are not clipped to look accurate.",
            "Concentration units are iodate expressed as iodine in prepared liquid, not iodine content of salt.",
            "Different videos can still share preparation/day effects; no patient or independent clinical validation is implied.",
            "The fixed early-prefix persistence comparator is not a validated early chemical or clinical result.",
        ],
    }


def write_report(report: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir).expanduser().resolve()
    outputs = [output_dir / name for name in ("batch_summary.json", "batch_runs.csv", "batch_report.md")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output artifacts already exist; choose a new batch output folder")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = report["runs"]
    with outputs[1].open("w", newline="") as stream:
        fields = list(records[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["summary_warnings"] = json.dumps(row["summary_warnings"])
            writer.writerow(row)
    report["provenance"]["batch_runs_csv_sha256"] = digest(outputs[1])
    outputs[0].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Iodate paper optical pilot batch", "",
             "Calibration uses only calibration-role devices. The fixed linear curve is frozen before evaluation labels are scored.",
             "This is chemical/optical pilot evidence; no disease diagnosis, neural forecast or conformal guarantee is claimed.", "",
             f"Status: **{report['status']}**", f"Unit: **{UNIT}**", "",
             "| Role | Listed | Usable | Excluded / QC review | Inverse RMSE | Inverse MAE | Prefix persistence endpoint MAE (DN) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for role in ROLES:
        count, metrics = report["counts"][role], report["metrics_by_role"][role]
        values = [metrics["inverse_level"]["rmse"], metrics["inverse_level"]["mae"], metrics["fixed_prefix_persistence"]["endpoint_mae"]]
        formatted = ["unavailable" if value is None else f"{value:.4g}" for value in values]
        lines.append(f"| {role} | {count['listed']} | {count['usable']} | {count['excluded']} | " + " | ".join(formatted) + " |")
    if report["model"] is not None:
        model = report["model"]
        lines += ["", f"Endpoint contrast = {model['intercept_dn']:.6g} + {model['slope_dn_per_unit']:.6g} × known level.",
                  f"Fit devices: {', '.join(model['fit_run_ids'])}."]
    else:
        lines += ["", "Calibration unavailable: " + str(report["fit_error"])]
    lines += ["", "## Exclusions retained", ""]
    excluded = [row for row in records if row["status"] == "excluded"]
    lines += [f"- {row['run_id']} ({row['role']}): {row['exclusion_reason']}" for row in excluded] or ["No excluded runs."]
    lines += ["", "## Limits", ""] + ["- " + value for value in report["limitations"]]
    lines += ["", "The CSV lists every run and source fingerprint. The JSON includes the frozen fit, complete policies, counts, source/manifest hashes and per-role results.", ""]
    outputs[2].write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = analyze_batch(args.manifest)
        write_report(report, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Batch rejected: {exc}\n")
    print(f"Wrote auditable batch outputs to {args.output_dir}")
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "evaluation": report["metrics_by_role"]["evaluation"]}, indent=2, allow_nan=False))
    if report["model"] is None:
        sys.exit(2)


if __name__ == "__main__":
    main()
