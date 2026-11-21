"""October 2026 buffer blanks, recomputed from their saved traces (exploratory).

    rows = load(root)          # one row per cassette, same time-point columns as results.csv

The October videos were deleted on 18 Nov 2026 (docs/DATA_PROVENANCE.md on phone-app), but each
analysis folder under data/pilot_recordings/<upload>/analysis/<job>/ kept trace.csv and
summary.json. Times are counted from the application time of the 19 Nov corrections
(data/_recheck_apptime/corrected_2026-11-19/corrections.json; the two runs already on the
convention, KF-009 and KF-011, use their own). From there everything is computed exactly as for
the November cassettes: clearing from the background region (auto_signals.clearing), then the mean
test and control contrast over +/- 5 s around each minute, after clearing, under the main rule
(frames that pass the 3 DN grey screening) and all frames. One difference cannot be avoided: there
is no video, so the November movement check (regions valid only while the cassette sits still)
cannot be run, and every October time point is used as if the cassette did not move.

One row per cassette: a cassette analysed twice keeps its latest named analysis (KF-010:
f374fe36, the one the paper used); the demonstration rerun of KF-015's video (DEMO_IMG7704) and
the software test clip are left out. Strip labels are "Oct KF-004" etc. so they never clash with
the November strip numbers. Nothing here changes a saved file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import auto_logbook as lb
import auto_signals as sig

SERIES = "Oct 2026"
MINUTES = (4, 6, 7, 10, 15, 20)
GROUP = lb.GROUP_BSA        # team: the October runs were buffer blanks (PBS + 1% BSA unless told otherwise)


def _corrections(root: Path) -> dict:
    p = root / "data" / "_recheck_apptime" / "corrected_2026-11-19" / "corrections.json"
    if not p.exists():
        return {}
    return {r["job"]: r for r in json.loads(p.read_text())["runs"]}


def analyses(root: Path) -> list[dict]:
    """Every saved October cassette analysis with a trace (duplicates still in)."""
    corr = _corrections(root)
    out = []
    for s in sorted((root / "data" / "pilot_recordings").glob("*/analysis/*/summary.json")):
        trace = s.parent / "trace.csv"
        if not trace.exists():
            continue
        summ = json.loads(s.read_text())
        prov = summ.get("provenance", {})
        meta = prov.get("metadata", {}) or {}
        job = s.parent.name[:8]
        c = corr.get(job, {})
        app = c.get("app_s", prov.get("policy", {}).get("reaction_start_video_s"))
        out.append({"run": meta.get("run_id", ""), "job": job, "upload": s.parent.parent.parent.name[:8],
                    "date": meta.get("date", ""), "analysis_utc": prov.get("analysis_utc", ""),
                    "video_sha256": prov.get("source_sha256", ""), "app_s": float(app),
                    "app_s_in_analysis": float(prov.get("policy", {}).get("reaction_start_video_s", math.nan)),
                    "app_source": "19 Nov correction" if c else "analysis (already on the convention)",
                    "notes": meta.get("notes", ""), "sample_code": meta.get("sample_code", ""),
                    "rois": prov.get("rois_xywh", {}), "trace_path": str(trace)})
    return out


def _keep(items: list[dict]) -> tuple[list[dict], list[str]]:
    kept, dropped = {}, []
    for a in items:
        if not a["run"].startswith("KF-"):
            dropped.append(f"{a['run'] or '?'} ({a['job']}): not a named cassette run")
            continue
        old = kept.get(a["run"])
        if old is None or a["analysis_utc"] > old["analysis_utc"]:
            if old is not None:
                dropped.append(f"{old['run']} ({old['job']}): analysed again later as {a['job']}")
            kept[a["run"]] = a
        else:
            dropped.append(f"{a['run']} ({a['job']}): analysed again later as {old['job']}")
    return [kept[k] for k in sorted(kept)], dropped


def _point(trace: pd.DataFrame, minute: float, clearing_s: float, rule: str) -> tuple[float, str]:
    """auto_signals.time_points for one minute (any minute, also 20), without a movement window."""
    lo, hi = 60.0 * minute - sig.TIME_POINT_HALF_S, 60.0 * minute + sig.TIME_POINT_HALF_S
    t_all = trace.t_seconds.to_numpy(float)
    if t_all.size == 0 or t_all[-1] < hi:
        return math.nan, "video ends before this time"
    if not np.isfinite(clearing_s):
        return math.nan, "background never cleared"
    if lo < clearing_s:
        return math.nan, "background not yet cleared"
    use = trace if rule == "all" else sig.accepted_trace(trace)
    t = use.t_seconds.to_numpy(float)
    sel = (t >= lo) & (t <= hi)
    if sel.sum() < sig.MIN_POINT_FRAMES:
        return math.nan, "too few usable frames (grey reference screening)"
    return float(use.test_contrast_dn.to_numpy(float)[sel].mean()), ""


def _control(trace: pd.DataFrame, minute: float, rule: str) -> float:
    lo, hi = 60.0 * minute - sig.TIME_POINT_HALF_S, 60.0 * minute + sig.TIME_POINT_HALF_S
    use = trace if rule == "all" else sig.accepted_trace(trace)
    t = use.t_seconds.to_numpy(float)
    sel = (t >= lo) & (t <= hi)
    return float(use.control_contrast_dn.to_numpy(float)[sel].mean()) if sel.sum() >= sig.MIN_POINT_FRAMES else math.nan


def row_for(a: dict) -> dict:
    tr = pd.read_csv(a["trace_path"])
    tr = tr.assign(t_seconds=tr.video_time_s.astype(float) - a["app_s"])    # seconds after application
    with np.errstate(divide="ignore", invalid="ignore"):     # some October grey regions read 0 DN
        cl = sig.clearing(tr)
    r = {"strip": f"Oct {a['run']}", "run": a["run"], "analysis_job": a["job"], "upload": a["upload"],
         "series": SERIES, "recording_date": a["date"], "group": GROUP, "value": 0.0, "unit": "ng/mL",
         "used": True, "app_s": a["app_s"], "app_source": a["app_source"],
         "last_s_after_application": round(float(tr.t_seconds.iloc[-1]), 1),
         "clearing_s": cl["clearing_s"], "clearing_flag": cl["clearing_flag"],
         "sampled_frames": int(len(tr)), "rejected_frames": int((~tr.frame_accepted.astype(str).str.lower()
                                                                  .isin(["true", "1"])).sum()),
         "video_sha256": a["video_sha256"], "trace_path": a["trace_path"],
         "movement_checked": "no (video deleted)"}
    for m in MINUTES:
        for rule, suffix in (("main", ""), ("all", "_all_frames")):
            v, why = _point(tr, m, cl["clearing_s"], rule)
            r[f"test_{m}min_dn{suffix}"] = v
            r[f"control_{m}min_dn{suffix}"] = _control(tr, m, rule) if np.isfinite(v) else math.nan
            if rule == "main":
                r[f"why_empty_{m}min"] = why
    return r


def load(root: Path) -> tuple[list[dict], list[str]]:
    """One row per October cassette and the list of analyses left out (with the reason)."""
    kept, dropped = _keep(analyses(root))
    same_video = {}
    for a in kept:
        same_video.setdefault(a["video_sha256"], []).append(a["run"])
    rows = []
    for a in kept:
        r = row_for(a)
        others = [x for x in same_video[a["video_sha256"]] if x != a["run"]]
        r["same_video_as"] = ", ".join(others)
        rows.append(r)
    return rows, dropped


def write_csv(rows: list[dict], path: Path) -> None:
    cols = (["strip", "run", "series", "recording_date", "group", "app_s", "app_source", "last_s_after_application",
             "clearing_s", "clearing_flag", "sampled_frames", "rejected_frames", "movement_checked", "same_video_as"]
            + [f"test_{m}min_dn" for m in MINUTES] + [f"test_{m}min_dn_all_frames" for m in MINUTES]
            + [f"control_{m}min_dn" for m in MINUTES] + [f"control_{m}min_dn_all_frames" for m in MINUTES]
            + [f"why_empty_{m}min" for m in MINUTES] + ["analysis_job", "upload", "video_sha256", "trace_path"])
    df = pd.DataFrame(rows)
    df[cols].to_csv(path, index=False, float_format="%.3f")
