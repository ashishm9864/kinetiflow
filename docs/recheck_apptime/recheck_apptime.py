"""Apply the agreed timing convention to the saved pilot analyses (read-only on originals).

Convention (team decision, 19 Nov 2026): every time is counted from liquid application.
The endpoint is 20:00 after application, with its +-5 s window centred on it
(1195-1205 s after application); the early window is the first 60 s after application.
So every cassette analysis should have endpoint_s = 1200 and early_window_s = 60.

For each saved analysis that deviates, the summary is recomputed from its saved
trace.csv with the unchanged summarize_trace() from src/pilot_analysis.py. This is
equivalent to re-running the video because trace.csv does not depend on endpoint_s or
early_window_s (checked below). The original videos were deleted on 18 Nov 2026
(docs/DATA_PROVENANCE.md), so re-decoding is not possible.

Checks printed and written to CORRECTIONS.md:
  1. saved trace + ORIGINAL values reproduces every original summary exactly;
  2. where an earlier session re-ran from video on 18 Nov (data/_recheck_apptime/KF-*),
     its trace.csv is byte-identical to the original and its summary equals ours.

Writes only new files: data/_recheck_apptime/corrected_2026-11-19/ and CORRECTIONS.md
(in data/_recheck_apptime/ and docs/recheck_apptime/). Refuses to overwrite.

    .venv-review/bin/python docs/recheck_apptime/recheck_apptime.py
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pilot_analysis import summarize_trace  # noqa: E402

_spec = importlib.util.spec_from_file_location("ns1", ROOT / "scripts" / "analyze_ns1_series.py")
ns1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns1)

ENDPOINT_S, EARLY_S, HALF_S = 1200.0, 60.0, 5.0
RECHECK = ROOT / "data" / "_recheck_apptime"
OUT = RECHECK / "corrected_2026-11-19"
CORRECTIONS = [RECHECK / "CORRECTIONS.md", ROOT / "docs" / "recheck_apptime" / "CORRECTIONS.md"]
FIG6C = ("KF-004", "KF-006", "KF-008", "KF-009")   # cassettes in the paper's Figure 6c


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k != "provenance"}


def summarize(trace: pd.DataFrame, pol: dict, platform: str | None, endpoint_s: float, early_s: float) -> dict:
    ref = "unreacted_reference_zone" if platform == "paper_microfluidic_chemical" else "assay_control"
    return summarize_trace(trace, endpoint_s=endpoint_s, early_window_s=early_s,
                           endpoint_half_window_s=pol["endpoint_half_window_s"],
                           max_first_observation_s=pol["max_first_observation_s"],
                           control_min_contrast_dn=pol["control_min_contrast_dn"],
                           reference_kind=ref, max_accepted_gap_s=pol["max_accepted_gap_s"])


def reason(start: float, ep: float, ew: float) -> str:
    if start > 0 and np.isclose(ep, ENDPOINT_S + start) and np.isclose(ew, EARLY_S + start):
        return "application time counted twice (endpoint = 1200 + application, early = 60 + application)"
    if start > 0 and np.isclose(ep, ENDPOINT_S + start):
        return (f"application time counted twice in the endpoint (1200 + {start:g}); early window "
                f"{ew:g} s matches neither convention, set to 60 s")
    parts = []
    if not np.isclose(ep, ENDPOINT_S):
        parts.append(f"endpoint {ep:g} s is not 20:00 after application")
    if not np.isclose(ew, EARLY_S):
        parts.append(f"early window {ew:g} s is not 60 s")
    return "; ".join(parts) + " (not the double-count pattern)"


def num(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def main() -> None:
    for path in CORRECTIONS:
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=False)
    runs, unchanged = [], []
    for summ_path in sorted(glob.glob(str(ROOT / "data/pilot_recordings/*/analysis/*/summary.json"))):
        summ_path = Path(summ_path)
        orig = json.loads(summ_path.read_text())
        pv = orig["provenance"]
        pol, meta = pv["policy"], pv["metadata"]
        if meta.get("platform") != "lateral_flow_antigen":
            continue                         # software test clip, not a cassette
        run, up, job = meta.get("run_id"), summ_path.parts[-4][:8], summ_path.parts[-2][:8]
        trace_path = summ_path.with_name("trace.csv")
        if sha(trace_path) != pv["trace_sha256"]:
            raise SystemExit(f"{run}: trace.csv does not match its summary fingerprint")
        trace = pd.read_csv(trace_path, float_precision="round_trip")
        start, ep, ew = pol["reaction_start_video_s"], pol["endpoint_s"], pol["early_window_s"]
        t = trace.t_seconds.to_numpy(float)
        row = {"run": run, "upload": up, "job": job, "analysis_utc": pv["analysis_utc"],
               "app_s": start, "old_endpoint_s": ep, "old_early_s": ew,
               "covers_corrected_window": bool(t[0] <= ENDPOINT_S - HALF_S and t[-1] >= ENDPOINT_S + HALF_S),
               "last_t_s": float(t[-1]), "trace": trace, "orig": orig}
        if np.isclose(ep, ENDPOINT_S) and np.isclose(ew, EARLY_S):
            row["new"] = orig
            unchanged.append(row)
            runs.append(row)
            continue
        # Check 1: the saved trace with the original values reproduces the original summary.
        row["control_ok"] = strip(summarize(trace, pol, meta.get("platform"), ep, ew)) == strip(orig)
        new = summarize(trace, pol, meta.get("platform"), ENDPOINT_S, EARLY_S)
        new["provenance"] = {
            "correction": "Recomputed from the saved trace.csv with endpoint_s = 1200 and early_window_s = 60 "
                          "(seconds after application). Source video deleted 18 Nov 2026; see docs/DATA_PROVENANCE.md.",
            "reason": reason(start, ep, ew),
            "original_summary": str(summ_path.relative_to(ROOT)),
            "trace_sha256": pv["trace_sha256"], "source_sha256": pv["source_sha256"],
            "source_bytes": pv["source_bytes"], "metadata": meta, "rois_xywh": pv["rois_xywh"],
            "policy": {**pol, "endpoint_s": ENDPOINT_S, "early_window_s": EARLY_S},
            "original_policy": pol,
            "software_sha256": pv["software_sha256"],
        }
        folder = OUT / f"{run}-{up}-{job}"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(new, indent=2, allow_nan=False) + "\n")
        # Check 2: agreement with the earlier session's video-based re-runs (same 1200/60 values).
        earlier = RECHECK / f"{run}-{up}-{job}"
        if (earlier / "summary.json").exists():
            e = json.loads((earlier / "summary.json").read_text())
            row["video_rerun"] = ("trace identical" if sha(earlier / "trace.csv") == sha(trace_path) else "TRACE DIFFERS") \
                + ", " + ("summary identical" if strip(e) == strip(new) else "SUMMARY DIFFERS")
        else:
            row["video_rerun"] = "not re-run from video"
        row["new"] = new
        row["reason"] = reason(start, ep, ew)
        runs.append(row)

    changed = [r for r in runs if "reason" in r]
    assert all(r["control_ok"] for r in changed), "a control recomputation did not reproduce its original"
    assert not any("DIFFERS" in r["video_rerun"] for r in changed), "video re-run disagrees"

    # Primary set: latest analysis of each run whose recording covers 1195-1205 s after
    # application and that has an endpoint value (team decision on "full recording").
    latest: dict[str, dict] = {}
    for r in runs:
        if r["covers_corrected_window"] and (r["run"] not in latest or r["analysis_utc"] > latest[r["run"]]["analysis_utc"]):
            latest[r["run"]] = r
    primary = sorted(latest.values(), key=lambda r: r["run"])
    no_value = [r["run"] for r in primary if r["new"]["endpoint"] is None]
    primary = [r for r in primary if r["new"]["endpoint"] is not None]
    test = [r["new"]["endpoint"]["test_contrast_mean_dn"] for r in primary]
    control = [r["new"]["endpoint"]["control_contrast_mean_dn"] for r in primary]
    sens = [r for r in primary if r["run"] != "KF-007"]
    sens_test = [r["new"]["endpoint"]["test_contrast_mean_dn"] for r in sens]

    def old_value(run: str, key: str):
        e = latest[run]["orig"]["endpoint"]
        return None if e is None else e[key]

    # The five "full recordings" behind the paper's 2.2 DN, as originally analysed.
    paper_runs = ["KF-004", "KF-006", "KF-008", "KF-009", "KF-010"]
    paper5 = [old_value(run, "test_contrast_mean_dn") for run in paper_runs]
    paper5_control = [old_value(run, "control_contrast_mean_dn") for run in paper_runs]

    ratios = []
    for run in FIG6C:
        r = latest[run]
        tr = r["trace"]
        early = tr[tr.frame_accepted & (tr.t_seconds >= 0) & (tr.t_seconds <= 300)]
        peak = float(early.test_contrast_dn.max())
        old = r["orig"]["endpoint"]["test_contrast_mean_dn"]
        new = r["new"]["endpoint"]["test_contrast_mean_dn"]
        ratios.append((run, peak, old, new, peak / old, peak / new))

    results = {
        "primary_runs": [f"{r['run']} ({r['job']})" for r in primary],
        "covers_window_but_no_endpoint_value": no_value,
        "primary_test_range_dn": [min(test), max(test)], "primary_control_range_dn": [min(control), max(control)],
        "primary_lob_dn": ns1.limit_of_blank(test),
        "sensitivity_without_kf007_test_range_dn": [min(sens_test), max(sens_test)],
        "sensitivity_without_kf007_lob_dn": ns1.limit_of_blank(sens_test),
        "paper_as_published": {"runs": paper_runs, "test": paper5, "control": paper5_control,
                               "lob_dn": ns1.limit_of_blank(paper5)},
        "fig6c_peak_ratios": [{"run": r, "peak_dn": p, "old_20min_dn": o, "new_20min_dn": n,
                               "old_ratio": ro, "new_ratio": rn} for r, p, o, n, ro, rn in ratios],
    }
    table = [{k: v for k, v in r.items() if k not in ("trace", "orig", "new")} for r in runs]
    (OUT / "corrections.json").write_text(json.dumps({"runs": table, "results": results}, indent=2, default=float) + "\n")

    # ---- CORRECTIONS.md -------------------------------------------------------------
    def endpoint_cells(s: dict) -> tuple[str, str]:
        e = s["endpoint"]
        return (num(e["test_contrast_mean_dn"]) if e else "—", num(e["control_contrast_mean_dn"]) if e else "—")

    def early_cells(s: dict) -> tuple[str, str]:
        b = s["prefix_persistence_baseline"]
        return (num(b["endpoint_estimate_test_contrast_dn"]) if b else "—", num(b["absolute_error_dn"]) if b and b["absolute_error_dn"] is not None else "—")

    lines = [
        "# Application-time corrections to the saved pilot analyses",
        "",
        "Generated by `docs/recheck_apptime/recheck_apptime.py`. The original analyses in",
        "`data/pilot_recordings/` were not changed. Corrected summaries are in",
        "`data/_recheck_apptime/corrected_2026-11-19/` (git-ignored, like all of `data/`).",
        "",
        "**Convention (team decision, 19 Nov 2026).** All times are counted from liquid application.",
        "The endpoint is 20:00 after application, with its ±5 s window centred on it (1195–1205 s after",
        "application). The early window is the first 60 s after application. So every cassette analysis",
        "uses `endpoint_s = 1200` and `early_window_s = 60`; the application time itself is entered",
        "separately, in video seconds. Equation (3) of the 13 Oct paper (t_e = 1205 s) is an error;",
        "see `docs/PAPER_ERRATA_2026-11-19.md`.",
        "",
        "**How the corrections were computed.** The source videos were deleted on 18 Nov 2026",
        "(`docs/DATA_PROVENANCE.md`), so each summary was recomputed from its saved `trace.csv`",
        "(fingerprint checked against the summary) with the unchanged `summarize_trace()`. The trace",
        "does not depend on the endpoint or early-window settings, so this equals a full re-run:",
        f"- saved trace + original values reproduces all {len(changed)} original summaries exactly;",
        f"- the {sum('identical' in r['video_rerun'] for r in changed)} runs re-analysed from video on 18 Nov "
        "have byte-identical traces and identical corrected summaries.",
        "",
        "## Per-run corrections",
        "",
        "Times are seconds after application. DN = camera grey levels. \"Early est.\" is the fixed early-prefix",
        "persistence estimate; \"Abs. err.\" is its distance from the measured endpoint.",
        "",
        "| Run (analysis) | App. (video s) | Endpoint / early: old → new | Endpoint window: old → new | 20-min test DN | 20-min control DN | Early est. DN | Abs. err. DN | Endpoint complete | Status | Reason | Video re-run check |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(changed, key=lambda r: (r["run"], r["job"])):
        o, n = r["orig"], r["new"]
        ot, oc = endpoint_cells(o)
        nt, nc = endpoint_cells(n)
        oe, oa = early_cells(o)
        ne, na = early_cells(n)
        ch = lambda a, b: a if a == b else f"{a} → {b}"
        lines.append(
            f"| {r['run']} ({r['job']}) | {r['app_s']:g} | {r['old_endpoint_s']:g} / {r['old_early_s']:g} → 1200 / 60 "
            f"| {r['old_endpoint_s'] - HALF_S:g}–{r['old_endpoint_s'] + HALF_S:g} → 1195–1205 "
            f"| {ch(ot, nt)} | {ch(oc, nc)} | {ch(oe, ne)} | {ch(oa, na)} "
            f"| {ch('yes' if o['endpoint_window_complete'] else 'no', 'yes' if n['endpoint_window_complete'] else 'no')} "
            f"| {ch(o['recording_status'], n['recording_status'])} | {r['reason']} | {r['video_rerun']} |")
    lines += ["", "Already on the convention, not changed: " + ", ".join(
        f"{r['run']} ({r['job']})" for r in sorted(unchanged, key=lambda r: r["run"])) + ".",
              "The software test clip (SOFTWARE-TEST-ONLY) is not a cassette and is not included.", ""]
    res = results
    lines += [
        "## Pilot blank numbers after correction",
        "",
        "**Full recording** (team decision): the recording covers the whole corrected endpoint window,",
        "1195–1205 s after application. Where a run was analysed more than once, its latest analysis is",
        "used (for KF-010 that is `f374fe36`, the analysis the paper used).",
        "",
        f"- Full recordings (primary set): {', '.join(res['primary_runs'])}.",
        f"- 20-min test-line contrast: {num(res['primary_test_range_dn'][0])} to {num(res['primary_test_range_dn'][1])} DN; "
        f"control line {num(res['primary_control_range_dn'][0], 1)} to {num(res['primary_control_range_dn'][1], 1)} DN.",
        f"- Preliminary limit of blank (mean + 1.645 SD): **{num(res['primary_lob_dn'], 1)} DN** "
        f"({num(res['primary_lob_dn'], 3)}).",
        f"- Sensitivity, without KF-007: test {num(res['sensitivity_without_kf007_test_range_dn'][0])} to "
        f"{num(res['sensitivity_without_kf007_test_range_dn'][1])} DN, limit of blank "
        f"{num(res['sensitivity_without_kf007_lob_dn'], 1)} DN ({num(res['sensitivity_without_kf007_lob_dn'], 3)}).",
        f"- As published (old windows, five runs): limit of blank {num(res['paper_as_published']['lob_dn'], 3)} DN.",
        "",
        "Front peak ÷ 20-min test contrast for the four cassettes in the paper's Figure 6c (peak = highest",
        "accepted test contrast within 300 s of application, unchanged by the correction):",
        "",
        "| Run | Front peak DN | 20-min test DN: old → new | Ratio: old → new |",
        "|---|---|---|---|",
    ]
    for f in res["fig6c_peak_ratios"]:
        lines.append(f"| {f['run']} | {f['peak_dn']:.1f} | {f['old_20min_dn']:.3f} → {f['new_20min_dn']:.3f} "
                     f"| {f['old_ratio']:.0f} → {f['new_ratio']:.0f} |")
    lines.append("")
    text = "\n".join(lines)
    for path in CORRECTIONS:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(text)
    print(json.dumps({k: v for k, v in results.items() if k != "fig6c_peak_ratios"}, indent=1, default=float))


if __name__ == "__main__":
    main()
