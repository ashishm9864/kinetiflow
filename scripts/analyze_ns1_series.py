#!/usr/bin/env python3
"""Pre-registered analysis of the recombinant NS1 dilution series.

Protocol: docs/PREREG_NS1_v1.md. Commit that file (and this script) before the
first antigen run. Every constant in the FROZEN block is copied from it; changing
one after data exist is a deviation that must be logged as a dated amendment.

Inputs
    manifest.csv     summary_json,run_id,known_level,unit,block  (one row per cassette)
    human_reads.csv  run_id,reader_id,read_time_min,call         (call: neg|faint|pos|invalid)

Run
    python scripts/analyze_ns1_series.py data/ns1/manifest.csv data/ns1/human_reads.csv \
        --output-dir results/ns1_series_001
    python scripts/analyze_ns1_series.py data/ns1/manifest.csv --stage2-only

The reader's decision threshold comes from blank cassettes only. Human reads,
positive-sample outcomes and the dose-response fit never set a threshold.
Nothing here is a diagnosis or a clinical accuracy estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

# ------------------------------------------------------------------ FROZEN
UNIT = "ng/mL NS1"
SIGNAL_DEFINITION = "background_minus_test_grey_normalized"
PREREG_POLICY = {"endpoint_s": 900.0, "endpoint_half_window_s": 5.0, "early_window_s": 60.0,
                 "sample_hz": 1.0, "max_grey_drift_dn": 3.0}
READY = "ready_for_optical_pilot_comparison"
Z95 = 1.645                    # one-sided 95% normal quantile (Armbruster & Pry 2008)
CLIP_LIMIT = 0.05              # frames with >=5% clipped pixels in any region are not used
FRONT_BASELINE_S = 3.0         # pre-front baseline: first 3 s after the application mark
FRONT_SEARCH_S = 300.0         # the conjugate front must reach the test line within 5 min
FRONT_MIN_AMPLITUDE_DN = 10.0  # a smaller peak means no detectable front: flow check fails
MAX_INTERP_GAP_S = 2.0
GRID_S = np.arange(-10.0, 901.0, 1.0)   # seconds after front arrival
WINDOW_HALF_S = 5.0
CALL_K = 3.0                   # early call: above blank mean + 3 SD ...
CALL_SD_FLOOR_DN = 0.5         # ... with the blank SD floored at 0.5 DN,
CALL_START_S = 30.0            # ignoring the first 30 s after the front,
CALL_PERSIST_S = 10.0          # and needing 10 s of continuous exceedance
KINETIC_TAU_S = 120.0
KINETIC_SENSITIVITY_TAUS_S = (60.0, 180.0, 300.0)
FORECAST_TAUS_S = (60.0, 120.0, 180.0, 300.0)
CONFORMAL_ALPHA = 0.10
HUMAN_PRIMARY_READ_MIN = 20
HUMAN_SECONDARY_READ_MIN = 15
HUMAN_CALLS = ("neg", "faint", "pos", "invalid")
HUMAN_POSITIVE = ("faint", "pos")       # any visible test line counts as positive
HOOK_ALPHA = 0.05
BLANK_FP_NOMINAL = 0.05       # false-call rate the LoB is designed to allow on blanks
H2_SECONDARY_K = 3.0           # secondary H2: reader threshold at blank mean + 3 SD (not in the Holm family)
FAMILY_ALPHA = 0.05            # Holm across the confirmatory tests H1, H2, H4
N_BOOT = 1000
SEED = 20261102
# --------------------------------------------------------------------------

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------- loading
def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(lambda column: column.astype(str).str.strip())


def read_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path).expanduser().resolve()
    frame = _clean(pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig"))
    required = {"summary_json", "run_id", "known_level", "unit", "block"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Manifest lists no cassettes")
    if (frame.run_id == "").any() or frame.run_id.duplicated().any():
        raise ValueError("Every cassette needs a nonempty, unique run_id")
    if (frame.unit != UNIT).any():
        raise ValueError(f"Use the common unit {UNIT!r} on every row")
    if (frame.block == "").any() or (frame.summary_json == "").any():
        raise ValueError("Every row needs a block and a summary_json path")
    level = pd.to_numeric(frame.known_level, errors="coerce")
    if level.isna().any() or not np.isfinite(level.to_numpy(float)).all() or (level < 0).any():
        raise ValueError("known_level must be a finite, nonnegative number")
    frame["known_level"] = level.astype(float)
    frame["summary_json"] = [str((path.parent / Path(p).expanduser()).resolve()) for p in frame.summary_json]
    return frame


def read_human_reads(path: str | Path) -> pd.DataFrame:
    frame = _clean(pd.read_csv(Path(path).expanduser(), dtype=str, keep_default_na=False,
                               encoding="utf-8-sig"))
    required = {"run_id", "reader_id", "read_time_min", "call"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Human-read file is missing columns: {sorted(missing)}")
    frame = frame.loc[frame.call != ""].copy()      # unfilled template rows count as missing reads
    frame["call"] = frame.call.str.lower()
    if bad := sorted(set(frame.call) - set(HUMAN_CALLS)):
        raise ValueError(f"Unknown human calls {bad}; use {HUMAN_CALLS}")
    minutes = pd.to_numeric(frame.read_time_min, errors="coerce")
    if minutes.isna().any() or not minutes.isin([HUMAN_SECONDARY_READ_MIN, HUMAN_PRIMARY_READ_MIN]).all():
        raise ValueError("read_time_min must be 15 or 20")
    frame["read_time_min"] = minutes.astype(int)
    if (frame.reader_id == "").any() or frame.duplicated(["run_id", "reader_id", "read_time_min"]).any():
        raise ValueError("Each reader reads each cassette at most once per read time")
    return frame


def _usable_frames(trace: pd.DataFrame) -> np.ndarray:
    usable = trace.frame_accepted.astype(str).str.strip().str.lower().isin(["true", "1"]).to_numpy(copy=True)
    for region in ("test", "control", "background", "grey"):
        name = f"{region}_clipped_fraction"
        if name in trace:
            fraction = pd.to_numeric(trace[name], errors="coerce").to_numpy(float)
            usable &= ~(fraction >= CLIP_LIMIT)
    usable &= np.isfinite(pd.to_numeric(trace.test_contrast_dn, errors="coerce").to_numpy(float))
    return usable


def load_run(row: Mapping) -> dict:
    record = {"run_id": row["run_id"], "known_level": float(row["known_level"]), "block": row["block"],
              "loaded": False, "exclusion_reason": "", "recording_status": None,
              "eligible_strict": False, "eligible_lenient": False,
              "endpoint_dn": math.nan, "control_endpoint_dn": math.nan,
              "source_sha256": None, "test_roi": None, "policy": None}
    try:
        summary_path = Path(row["summary_json"])
        summary = json.loads(summary_path.read_text())
        if not isinstance(summary, dict):
            raise ValueError("summary.json must hold a JSON object")
        provenance = summary["provenance"]
        if provenance["metadata"].get("run_id") != row["run_id"]:
            raise ValueError("Manifest run_id does not match the summary's metadata run_id")
        policy = provenance["policy"]
        if policy.get("signal_definition") != SIGNAL_DEFINITION or int(policy.get("signal_polarity", 0)) != 1:
            raise ValueError("Summary lacks the background-minus-test signal definition; reanalyse the video")
        trace_path = summary_path.parent / "trace.csv"
        if digest(trace_path) != provenance["trace_sha256"]:
            raise ValueError("trace.csv has changed since its summary was written")
        record["policy"] = {key: float(policy[key]) for key in PREREG_POLICY}
        record["source_sha256"] = str(provenance["source_sha256"])
        record["test_roi"] = tuple(int(v) for v in provenance.get("rois_xywh", {}).get("test", ()))
        record["recording_status"] = summary.get("recording_status")
        trace = pd.read_csv(trace_path)
        required = {"t_seconds", "test_contrast_dn", "control_contrast_dn", "frame_accepted"}
        if missing := required - set(trace.columns):
            raise ValueError(f"trace.csv is missing {sorted(missing)}")
        t = trace.t_seconds.to_numpy(float)
        if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("trace times must be finite and strictly increasing")
        usable = _usable_frames(trace)
        record["t"] = t[usable]
        record["s_test"] = trace.test_contrast_dn.to_numpy(float)[usable]
        endpoint = summary.get("endpoint")
        windows = (summary.get("early_window_complete") is True
                   and summary.get("endpoint_window_complete") is True and isinstance(endpoint, dict))
        record["eligible_strict"] = bool(windows and record["recording_status"] == READY)
        record["eligible_lenient"] = bool(windows and summary.get("timestamp_fallback_present") is not True)
        if windows:
            record["endpoint_dn"] = float(endpoint["test_contrast_mean_dn"])
            record["control_endpoint_dn"] = float(endpoint["control_contrast_mean_dn"])
        record["loaded"] = True
    except (OSError, ValueError, TypeError, KeyError) as exc:
        record["exclusion_reason"] = f"{type(exc).__name__}: {exc}"
    return record


def common_policy(records: Sequence[dict]) -> tuple[dict, list[str]]:
    policies = {json.dumps(r["policy"], sort_keys=True) for r in records if r["loaded"]}
    if not policies:
        raise ValueError("No cassette recording could be loaded")
    if len(policies) > 1:
        raise ValueError("Endpoint or acquisition policy differs between runs; "
                         "analyse every video with the pre-registered settings")
    policy = json.loads(policies.pop())
    deviations = [f"{key}: pre-registered {PREREG_POLICY[key]:g}, data {policy[key]:g}"
                  for key in PREREG_POLICY if not math.isclose(policy[key], PREREG_POLICY[key])]
    return policy, deviations


def check_pseudoreplication(records: Sequence[dict]) -> None:
    seen: dict = {}
    for record in records:
        if not record["loaded"]:
            continue
        key = (record["source_sha256"], record["test_roi"])
        if key in seen:
            raise ValueError(f"Pseudoreplication: {record['run_id']} and {seen[key]} use the same "
                             "recording and test region. One cassette = one analysis.")
        seen[key] = record["run_id"]


# ------------------------------------------------------- signal processing
def detect_front(t: np.ndarray, s: np.ndarray) -> dict:
    """Half-maximum rise of the conjugate-front peak on the test-line contrast.

    Baseline: median contrast over the first FRONT_BASELINE_S after the mark.
    The peak is the FIRST local maximum within FRONT_SEARCH_S that lies at least
    FRONT_MIN_AMPLITUDE_DN above baseline, not the highest point: at high NS1 the
    bound signal can climb above the conjugate peak within the search window.
    A local maximum is at least its left neighbour and higher than its right one
    (so a flat top counts once, at its last frame); neighbours may lie outside
    the window. The front time is the first upward crossing of
    baseline + amplitude/2 before that peak, linearly interpolated. No such peak
    means the flow check fails.
    """
    t, s = np.asarray(t, float), np.asarray(s, float)
    base = (t >= 0) & (t <= FRONT_BASELINE_S)
    if base.sum() < 2:
        return {"ok": False, "reason": "too few usable frames before the front"}
    baseline = float(np.median(s[base]))
    idx = np.flatnonzero((t >= 0) & (t <= FRONT_SEARCH_S))
    inner = idx[(idx > 0) & (idx < len(s) - 1)]
    peaks = inner[(s[inner] >= s[inner - 1]) & (s[inner] > s[inner + 1])
                  & (s[inner] - baseline >= FRONT_MIN_AMPLITUDE_DN)]
    if not peaks.size:
        highest = float(s[idx].max() - baseline)
        return {"ok": False, "reason": f"no conjugate front within {FRONT_SEARCH_S:.0f} s "
                                       f"(highest point {highest:.1f} DN above baseline, no peak "
                                       f"of {FRONT_MIN_AMPLITUDE_DN:.0f} DN)"}
    j = int(peaks[0])
    amplitude = float(s[j] - baseline)
    half = baseline + 0.5 * amplitude
    k = j
    while k > idx[0] and s[k - 1] >= half:
        k -= 1
    if k == idx[0]:
        return {"ok": False, "reason": "contrast already above half-maximum at the start mark"}
    t0, t1, s0, s1 = t[k - 1], t[k], s[k - 1], s[k]
    return {"ok": True, "reason": "", "t_front_s": float(t0 + (half - s0) * (t1 - t0) / (s1 - s0)),
            "t_peak_s": float(t[j]), "baseline_dn": baseline, "peak_dn": float(s[j]),
            "amplitude_dn": amplitude}


def on_grid(t: np.ndarray, s: np.ndarray, t_front: float, grid: np.ndarray = GRID_S) -> np.ndarray:
    """Front-aligned 1 Hz curve; points bracketed by a gap > MAX_INTERP_GAP_S are NaN."""
    tau = np.asarray(t, float) - t_front
    out = np.interp(grid, tau, s, left=np.nan, right=np.nan)
    pos = np.searchsorted(tau, grid)
    inside = (pos > 0) & (pos < len(tau))
    gap = np.full(grid.shape, np.inf)
    gap[inside] = tau[pos[inside]] - tau[pos[inside] - 1]
    exact = (pos < len(tau)) & np.isclose(tau[np.minimum(pos, len(tau) - 1)], grid)
    out[(gap > MAX_INTERP_GAP_S) & ~exact] = np.nan
    return out


def grid_window_mean(curve: np.ndarray, center: float, half: float = WINDOW_HALF_S,
                     grid: np.ndarray = GRID_S) -> float:
    values = curve[np.abs(grid - center) <= half]
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) >= 3 else math.nan


def blank_envelope(curves: np.ndarray, exclude: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    curves = np.asarray(curves, float)
    if exclude is not None:
        curves = np.delete(curves, exclude, axis=0)
    finite = np.isfinite(curves)
    count = finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(finite, curves, 0.0).sum(axis=0) / count
        squares = np.where(finite, (curves - mean) ** 2, 0.0).sum(axis=0)
        sd = np.sqrt(squares / (count - 1))
    ok = count >= 3
    return np.where(ok, mean, np.nan), np.where(ok, np.maximum(sd, CALL_SD_FLOOR_DN), np.nan)


def time_to_call(curve: np.ndarray, mean: np.ndarray, sd: np.ndarray, *, t_end: float,
                 grid: np.ndarray = GRID_S) -> float:
    """First front-aligned time at which the test line has stayed above the blank
    envelope for CALL_PERSIST_S. Uses no data after the returned time (causal)."""
    with np.errstate(invalid="ignore"):
        above = np.asarray(curve > mean + CALL_K * sd)
    width = int(round(CALL_PERSIST_S / float(grid[1] - grid[0]))) + 1
    if len(grid) < width:
        return math.nan
    run = np.convolve(above.astype(int), np.ones(width, dtype=int), mode="valid")
    start = grid[: len(run)]
    hits = np.flatnonzero((run == width) & (start >= CALL_START_S) & (start + CALL_PERSIST_S <= t_end))
    return float(start[hits[0]] + CALL_PERSIST_S) if hits.size else math.nan


# ------------------------------------------------------------- statistics
def limit_of_blank(values: Sequence[float]) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("At least three usable blank cassettes are needed for a limit of blank")
    return float(values.mean() + Z95 * values.std(ddof=1))


def blank_mean_k_sd(values: Sequence[float], k: float = H2_SECONDARY_K) -> float:
    """Secondary H2 threshold: blank mean + k SD (k = 3)."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("At least three usable blank cassettes are needed for a blank mean + 3 SD threshold")
    return float(values.mean() + k * values.std(ddof=1))


def reader_calls(included: pd.DataFrame, blanks: pd.DataFrame, threshold) -> pd.Series:
    """Reader call per included cassette: endpoint above threshold(blank endpoints).
    A blank is judged against a threshold computed without it (None if fewer than
    three other blanks remain), so a blank never sets its own threshold."""
    everyone = threshold(blanks.endpoint_dn)
    calls = {}
    for index, row in included.iterrows():
        if row.known_level == 0:
            others = blanks.endpoint_dn.drop(index)
            calls[index] = bool(row.endpoint_dn > threshold(others)) if len(others) >= 3 else None
        else:
            calls[index] = bool(row.endpoint_dn > everyone)
    return pd.Series(calls, dtype=object)


def blank_false_calls(blanks: pd.DataFrame, reads: pd.DataFrame | None, human_tables: Mapping[int, dict]) -> list[dict]:
    """False calls on the included blank cassettes: the reader under both thresholds,
    then the humans (majority and each reader) at each read time, on the same blanks."""
    def row(caller, basis, calls):
        calls = [bool(v) for v in calls if v is not None and pd.notna(v)]
        return {"caller": caller, "basis": basis, "false_calls": int(sum(calls)), "n_blanks": len(calls)}

    rows = [row("reader", "limit of blank, leave-one-out", blanks.reader_positive),
            row("reader", f"blank mean + {H2_SECONDARY_K:g} SD, leave-one-out", blanks.reader_positive_3sd)]
    ids = list(blanks.run_id)
    for minute, label in ((HUMAN_SECONDARY_READ_MIN, "15:30 read"), (HUMAN_PRIMARY_READ_MIN, "19:30 read")):
        table = human_tables[minute]
        rows.append(row("human majority", label,
                        [table[rid]["majority_positive"] for rid in ids if rid in table and not table[rid]["invalid"]]))
        if reads is None:
            continue
        subset = reads.loc[(reads.read_time_min == minute) & reads.run_id.isin(ids) & (reads.call != "invalid")]
        for reader in sorted(reads.reader_id.unique()):
            rows.append(row(f"human {reader}", label, subset.loc[subset.reader_id == reader, "call"].isin(HUMAN_POSITIVE)))
    return rows


def pooled_sd(groups: Sequence[np.ndarray]) -> float:
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    df = sum(len(g) - 1 for g in groups)
    if df == 0:
        return math.nan
    return float(math.sqrt(sum((len(g) - 1) * np.var(g, ddof=1) for g in groups) / df))


def limit_of_detection(lob: float, level_values: Mapping[float, np.ndarray]) -> tuple[float, list[float]]:
    """LoD (DN) = LoB + 1.645 x SD_low, SD_low pooled over the lowest two nonzero
    levels whose mean exceeds the LoB (pre-registered rule)."""
    chosen = sorted(level for level, values in level_values.items()
                    if level > 0 and len(values) >= 2 and float(np.mean(values)) > lob)[:2]
    if not chosen:
        return math.nan, []
    return float(lob + Z95 * pooled_sd([level_values[level] for level in chosen])), chosen


def four_pl(x, a, b, c, d):
    x = np.clip(np.asarray(x, float), 0.0, None)
    return d + (a - d) / (1.0 + (x / c) ** b)


def fit_four_pl(x: Sequence[float], y: Sequence[float]) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    positive = np.unique(x[x > 0])
    if len(positive) < 3 or len(x) < 5:
        raise ValueError("A 4PL fit needs at least three positive levels and five cassettes")
    means = {level: float(y[x == level].mean()) for level in np.unique(x)}
    a0, d0 = means[min(means)], max(means.values())
    c0 = float(min(positive, key=lambda level: abs(means[level] - (a0 + d0) / 2)))
    lower = [-np.inf, 0.2, positive.min() / 100.0, -np.inf]
    upper = [np.inf, 5.0, positive.max() * 100.0, np.inf]
    popt, _ = optimize.curve_fit(four_pl, x, y, p0=[a0, 1.0, c0, max(d0, a0 + 1.0)],
                                 bounds=(lower, upper), maxfev=20000)
    residual = y - four_pl(x, *popt)
    total = float(np.sum((y - y.mean()) ** 2))
    return {"a": float(popt[0]), "b": float(popt[1]), "c": float(popt[2]), "d": float(popt[3]),
            "residual_sd_dn": float(np.std(residual, ddof=4)) if len(x) > 4 else math.nan,
            "r2": float(1 - np.sum(residual ** 2) / total) if total > 0 else math.nan}


def inverse_four_pl(y: float, params: Mapping | None) -> float:
    if params is None or not np.isfinite(y):
        return math.nan
    a, b, c, d = params["a"], params["b"], params["c"], params["d"]
    if not (min(a, d) < y < max(a, d)):
        return math.nan
    ratio = (a - d) / (y - d) - 1.0
    return float(c * ratio ** (1.0 / b)) if ratio > 0 else math.nan


def mcnemar_exact(reader: Sequence[bool], human: Sequence[bool]) -> dict:
    reader, human = np.asarray(reader, bool), np.asarray(human, bool)
    b, c = int(np.sum(reader & ~human)), int(np.sum(~reader & human))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"n": int(len(reader)), "reader_only": b, "human_only": c,
            "both": int(np.sum(reader & human)), "neither": int(np.sum(~reader & ~human)),
            "p_two_sided": p}


def fleiss_kappa(counts: np.ndarray) -> float:
    """counts[i, j]: raters placing item i in category j (same rater count per item)."""
    counts = np.asarray(counts, float)
    if counts.ndim != 2 or len(counts) < 2:
        return math.nan
    raters = counts.sum(axis=1)
    if not np.all(raters == raters[0]) or raters[0] < 2:
        return math.nan
    m = raters[0]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = (np.sum(counts ** 2, axis=1) - m) / (m * (m - 1))
    p_e = float(np.sum(p_j ** 2))
    return float((p_i.mean() - p_e) / (1 - p_e)) if p_e < 1 else math.nan


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    positives = np.asarray(positives, float)[np.isfinite(positives)]
    negatives = np.asarray(negatives, float)[np.isfinite(negatives)]
    if not len(positives) or not len(negatives):
        return math.nan
    ranks = stats.rankdata(np.r_[positives, negatives])
    u = ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2
    return float(u / (len(positives) * len(negatives)))


def holm(pvalues: Mapping[str, float | None]) -> dict:
    items = sorted(((k, p) for k, p in pvalues.items() if p is not None and np.isfinite(p)),
                   key=lambda kv: kv[1])
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        adjusted[key] = running
    return {key: adjusted.get(key) for key in pvalues}


def hook_test(level_values: Mapping[float, np.ndarray], lod_dn: float) -> dict:
    """Hook present if the top level's mean endpoint falls below the highest level
    mean by more than the LoD (DN) and a one-sided Welch test gives p < 0.05."""
    levels = sorted(level for level, values in level_values.items() if level > 0 and len(values) >= 2)
    if len(levels) < 2:
        return {"hook_present": False, "hook_levels": [], "peak_level": None, "p_one_sided": None,
                "drop_dn": None, "reason": "fewer than two positive levels with replicates"}
    means = {level: float(np.mean(level_values[level])) for level in levels}
    peak, top = max(levels, key=means.get), max(levels)
    if peak == top:
        return {"hook_present": False, "hook_levels": [], "peak_level": peak, "p_one_sided": None,
                "drop_dn": 0.0, "reason": "the highest level gives the highest mean signal"}
    drop = means[peak] - means[top]
    p = float(stats.ttest_ind(level_values[top], level_values[peak], equal_var=False,
                              alternative="less").pvalue)
    present = bool(np.isfinite(lod_dn) and drop > lod_dn and p < HOOK_ALPHA)
    return {"hook_present": present, "peak_level": peak, "drop_dn": drop, "p_one_sided": p,
            "hook_levels": [level for level in levels if level > peak] if present else [],
            "reason": "" if present else "drop not larger than the LoD with p < 0.05"}


def lowest_full_detection(levels: pd.DataFrame, detected: str, total: str,
                          exclude: Sequence[float] = ()) -> float | None:
    rows = levels.loc[(levels.known_level > 0) & ~levels.known_level.isin(list(exclude))]
    lowest = None
    for level, hit, n in sorted(zip(rows.known_level, rows[detected], rows[total]), reverse=True):
        if n > 0 and hit == n:
            lowest = float(level)
        else:
            break
    return lowest


def stage2_levels(rates: Mapping[float, float], exclude: Sequence[float] = ()) -> list[float]:
    """Pre-registered stage-2 rule, using the reader's stage-1 detection rates only.

    L* = the lowest non-hook level at which the reader detected every cassette, with
    every higher non-hook level also fully detected (if none: the level with the
    highest rate, ties to the lower level). Stage 2 uses three consecutive ladder
    levels centred on L*: the one below, L*, the one above, shifted to stay inside
    the ladder. Human reads play no part in the choice.
    """
    levels = sorted(level for level in rates if level > 0 and level not in exclude)
    if not levels:
        return []
    full = [level for level in levels if all(rates[m] == 1 for m in levels if m >= level)]
    anchor = min(full) if full else max(levels, key=lambda level: (rates[level], -level))
    i = levels.index(anchor)
    start = min(max(i - 1, 0), max(len(levels) - 3, 0))
    return levels[start:start + 3]


def human_calls(reads: pd.DataFrame | None, minute: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if reads is None:
        return out
    for run_id, group in reads.loc[reads.read_time_min == minute].groupby("run_id"):
        calls = group.call.tolist()
        valid = group.loc[group.call != "invalid"]
        if 2 * (len(calls) - len(valid)) > len(calls) or valid.empty:
            out[run_id] = {"invalid": True, "n_reads": len(calls)}
            continue
        positive = valid.call.isin(HUMAN_POSITIVE)
        out[run_id] = {"invalid": False, "n_reads": len(valid), "n_positive": int(positive.sum()),
                       # ties count as positive: conservative against "reader beats humans"
                       "majority_positive": bool(2 * positive.sum() >= len(valid)),
                       "any_positive": bool(positive.any()),
                       "by_reader": dict(zip(valid.reader_id, positive.astype(bool)))}
    return out


def human_agreement(reads: pd.DataFrame | None, minute: int, run_ids: Sequence[str]) -> dict:
    if reads is None:
        return {"readers": [], "n_items": 0, "fleiss_kappa": None}
    subset = reads.loc[(reads.read_time_min == minute) & reads.run_id.isin(list(run_ids))
                       & (reads.call != "invalid")]
    readers = sorted(subset.reader_id.unique())
    counts = []
    for _, group in subset.groupby("run_id"):
        if sorted(group.reader_id) == readers:
            positive = int(group.call.isin(HUMAN_POSITIVE).sum())
            counts.append([len(group) - positive, positive])
    kappa = fleiss_kappa(np.array(counts)) if len(counts) >= 2 and len(readers) >= 2 else math.nan
    return {"readers": readers, "n_items": len(counts), "fleiss_kappa": kappa}


def bootstrap_lod(included: pd.DataFrame, fit_levels: Sequence[float], n_boot: int, seed: int) -> dict:
    """Cassettes resampled within each level; the hook classification stays fixed."""
    rng = np.random.default_rng(seed)
    groups = {level: g.endpoint_dn.to_numpy(float) for level, g in included.groupby("known_level")}
    draws: dict[str, list] = {"lob_dn": [], "lod_dn": [], "lod_ng_per_ml": [], "ec50_ng_per_ml": []}
    failed = 0
    for _ in range(n_boot):
        sample = {level: rng.choice(v, size=len(v), replace=True) for level, v in groups.items()}
        try:
            lob = limit_of_blank(sample[0.0])
            lod, _ = limit_of_detection(lob, sample)
            x = np.concatenate([np.full(len(sample[level]), level) for level in fit_levels])
            y = np.concatenate([sample[level] for level in fit_levels])
            params = fit_four_pl(x, y)
        except (RuntimeError, ValueError, KeyError):
            failed += 1
            continue
        draws["lob_dn"].append(lob)
        draws["lod_dn"].append(lod)
        draws["lod_ng_per_ml"].append(inverse_four_pl(lod, params))
        draws["ec50_ng_per_ml"].append(params["c"])
    out: dict = {"n_boot": n_boot, "failed_refits": failed}
    for key, values in draws.items():
        values = np.asarray(values, float)
        values = values[np.isfinite(values)]
        out[key] = ([float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
                    if len(values) >= 20 else None)
    return out


def forecast_exploratory(frame: pd.DataFrame) -> list[dict]:
    """EXPLORATORY. Leave-one-block-out persistence vs linear forecast of the
    15-minute endpoint from the front-aligned early signal, with cross-conformal
    90% intervals from inner leave-one-block-out residuals."""
    results = []
    for tau in FORECAST_TAUS_S:
        column = f"early_{int(tau)}s_dn"
        data = frame.loc[np.isfinite(frame[column]) & np.isfinite(frame.endpoint_dn)]
        blocks = sorted(data.block.unique())
        if len(blocks) < 3 or len(data) < 9:
            results.append({"tau_s_after_front": tau, "status": "not enough blocks or cassettes"})
            continue
        err_persist, err_linear, covered, widths = [], [], [], []
        for block in blocks:
            train, test = data.loc[data.block != block], data.loc[data.block == block]
            slope, intercept = np.polyfit(train[column], train.endpoint_dn, 1)
            prediction = intercept + slope * test[column].to_numpy()
            residuals = []
            for inner in train.block.unique():
                fit, held = train.loc[train.block != inner], train.loc[train.block == inner]
                if len(fit) >= 3:
                    s2, i2 = np.polyfit(fit[column], fit.endpoint_dn, 1)
                    residuals.extend(np.abs(held.endpoint_dn.to_numpy() - (i2 + s2 * held[column].to_numpy())))
            k = math.ceil((len(residuals) + 1) * (1 - CONFORMAL_ALPHA))
            q = float(np.sort(residuals)[k - 1]) if 0 < k <= len(residuals) else math.inf
            truth = test.endpoint_dn.to_numpy()
            err_persist.extend(np.abs(test[column].to_numpy() - truth))
            err_linear.extend(np.abs(prediction - truth))
            covered.extend(np.abs(prediction - truth) <= q)
            widths.extend([2 * q] * len(truth))
        hits, n = int(np.sum(covered)), len(covered)
        ci = stats.binomtest(hits, n).proportion_ci(method="exact")
        results.append({"tau_s_after_front": tau, "status": "ok", "n": n,
                        "mae_persistence_dn": float(np.mean(err_persist)),
                        "mae_linear_dn": float(np.mean(err_linear)),
                        "coverage_90": hits / n, "coverage_ci95": [float(ci.low), float(ci.high)],
                        "median_interval_width_dn": float(np.median(widths))})
    return results


# ---------------------------------------------------------------- analysis
def analyze_series(manifest: pd.DataFrame, reads: pd.DataFrame | None, *, inclusion: str = "strict",
                   n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    if inclusion not in ("strict", "lenient"):
        raise ValueError("inclusion must be 'strict' or 'lenient'")
    records = [load_run(row) for row in manifest.to_dict("records")]
    policy, deviations = common_policy(records)
    check_pseudoreplication(records)
    if reads is not None and (unknown := sorted(set(reads.run_id) - set(manifest.run_id))):
        raise ValueError(f"Human reads refer to cassettes missing from the manifest: {unknown[:5]}")
    h20, h15 = human_calls(reads, HUMAN_PRIMARY_READ_MIN), human_calls(reads, HUMAN_SECONDARY_READ_MIN)

    rows, curves = [], {}
    for record in records:
        row = {key: record[key] for key in ("run_id", "block", "known_level", "recording_status",
                                            "endpoint_dn", "control_endpoint_dn")}
        row.update(included=False, reason=record["exclusion_reason"], front_ok=None,
                   t_front_s=math.nan, front_amplitude_dn=math.nan)
        if record["loaded"]:
            front = detect_front(record["t"], record["s_test"])
            row["front_ok"] = front["ok"]
            if front["ok"]:
                row["t_front_s"], row["front_amplitude_dn"] = front["t_front_s"], front["amplitude_dn"]
                curves[record["run_id"]] = on_grid(record["t"], record["s_test"], front["t_front_s"])
            human = h20.get(record["run_id"])
            if not record[f"eligible_{inclusion}"]:
                row["reason"] = f"recording QC ({inclusion}): {record['recording_status']}"
            elif not front["ok"]:
                row["reason"] = "invalid test (flow check): " + front["reason"]
            elif human and human["invalid"]:
                row["reason"] = "invalid test: no control line (human majority)"
            elif not np.isfinite(record["endpoint_dn"]):
                row["reason"] = "no endpoint"
            else:
                row["included"], row["reason"] = True, ""
        for tag, table in (("h20", h20), ("h15", h15)):
            human = table.get(record["run_id"])
            usable = bool(human) and not human["invalid"]
            row[f"{tag}_majority"] = human["majority_positive"] if usable else None
            row[f"{tag}_any"] = human["any_positive"] if usable else None
            row[f"{tag}_n_positive"] = human["n_positive"] if usable else None
        rows.append(row)
    runs = pd.DataFrame(rows)
    inc = runs.loc[runs.included].copy()

    blanks = inc.loc[inc.known_level == 0]
    lob = limit_of_blank(blanks.endpoint_dn)
    blank_mean_endpoint = float(blanks.endpoint_dn.mean())
    level_values = {level: g.endpoint_dn.to_numpy(float) for level, g in inc.groupby("known_level")}
    lod_dn, lod_levels = limit_of_detection(lob, level_values)
    hook = hook_test(level_values, lod_dn)
    hook_levels = hook["hook_levels"]

    inc["reader_positive"] = reader_calls(inc, blanks, limit_of_blank)            # primary
    inc["reader_positive_3sd"] = reader_calls(inc, blanks, blank_mean_k_sd)       # secondary H2
    blanks = inc.loc[inc.known_level == 0]

    level_rows = []
    for level, group in inc.groupby("known_level"):
        reader = [v for v in group.reader_positive if v is not None]
        majority = [v for v in group.h20_majority if v is not None]
        anyone = [v for v in group.h20_any if v is not None]
        level_rows.append({
            "known_level": float(level), "n": int(len(group)),
            "endpoint_mean_dn": float(group.endpoint_dn.mean()),
            "endpoint_sd_dn": float(group.endpoint_dn.std(ddof=1)) if len(group) > 1 else math.nan,
            "reader_detected": int(sum(reader)), "reader_n": len(reader),
            "human_majority_detected": int(sum(majority)), "human_majority_n": len(majority),
            "human_any_detected": int(sum(anyone)), "human_any_n": len(anyone),
            "hook_region": bool(level in hook_levels)})
    levels = pd.DataFrame(level_rows)
    rates = {row.known_level: row.reader_detected / row.reader_n
             for row in levels.itertuples() if row.reader_n > 0}

    fit_levels = [level for level in level_values if level not in hook_levels]
    fit_rows = inc.loc[inc.known_level.isin(fit_levels)]
    try:
        params = fit_four_pl(fit_rows.known_level, fit_rows.endpoint_dn)
    except (RuntimeError, ValueError) as exc:
        params = {"error": str(exc)}
    fitted = params if "error" not in params else None
    lod_conc = inverse_four_pl(lod_dn, fitted)
    boot = bootstrap_lod(inc, fit_levels, n_boot, seed) if n_boot > 0 else None

    nonhook = inc.loc[~inc.known_level.isin(hook_levels)]
    h1 = stats.spearmanr(nonhook.known_level, nonhook.endpoint_dn, alternative="greater")
    positives = inc.loc[inc.known_level > 0]
    paired = positives.loc[positives.h20_majority.notna()]
    mc_primary = mcnemar_exact(paired.reader_positive.astype(bool), paired.h20_majority.astype(bool))
    paired_any = positives.loc[positives.h20_any.notna()]
    mc_any = mcnemar_exact(paired_any.reader_positive.astype(bool), paired_any.h20_any.astype(bool))
    paired_15 = positives.loc[positives.h15_majority.notna()]
    mc_15 = mcnemar_exact(paired_15.reader_positive.astype(bool), paired_15.h15_majority.astype(bool))
    reader_blank_calls = [v for v in blanks.index.map(inc.reader_positive) if v is not None]
    human_blank_calls = [v for v in blanks.h20_majority if v is not None]
    blank_fp = {"reader_loo": [int(sum(reader_blank_calls)), len(reader_blank_calls)],
                "human_majority": [int(sum(human_blank_calls)), len(human_blank_calls)]}
    # The LoB is built to allow ~5% false calls on blanks; the reader fails this
    # check only if its blank false-positive count is significantly above 5%.
    blank_fp["reader_binomial_p_vs_5pct"] = (
        float(stats.binomtest(blank_fp["reader_loo"][0], blank_fp["reader_loo"][1], BLANK_FP_NOMINAL,
                              alternative="greater").pvalue) if blank_fp["reader_loo"][1] else None)
    blank_fp_ok = blank_fp["reader_binomial_p_vs_5pct"] is not None and \
        blank_fp["reader_binomial_p_vs_5pct"] >= FAMILY_ALPHA
    adjusted = holm({"H1_spearman": float(h1.pvalue), "H2_mcnemar": mc_primary["p_two_sided"],
                     "H4_hook": hook["p_one_sided"]})
    h2_supported = bool(adjusted["H2_mcnemar"] is not None and adjusted["H2_mcnemar"] < FAMILY_ALPHA
                        and mc_primary["reader_only"] > mc_primary["human_only"] and blank_fp_ok)
    # Secondary H2 (outside the Holm family; cannot support H2 by itself)
    mc_3sd = mcnemar_exact(paired.reader_positive_3sd.astype(bool), paired.h20_majority.astype(bool))
    h2_secondary = {"threshold": f"blank mean + {H2_SECONDARY_K:g} SD",
                    "threshold_dn": blank_mean_k_sd(blanks.endpoint_dn),
                    "mcnemar_20min_majority": {**{k: v for k, v in mc_3sd.items() if k != "p_two_sided"},
                                               "p_unadjusted": mc_3sd["p_two_sided"]},
                    "in_holm_family": False}
    false_calls_on_blanks = blank_false_calls(blanks, reads, {HUMAN_PRIMARY_READ_MIN: h20,
                                                              HUMAN_SECONDARY_READ_MIN: h15})

    blank_ids = [rid for rid in blanks.run_id if rid in curves]
    blank_curves = np.array([curves[rid] for rid in blank_ids]) if blank_ids else np.empty((0, len(GRID_S)))
    envelope = blank_envelope(blank_curves) if len(blank_ids) >= 3 else (None, None)
    calls = {}
    if len(blank_ids) >= 4:
        for row in inc.itertuples():
            if row.run_id not in curves:
                continue
            if row.known_level == 0:
                mean, sd = blank_envelope(blank_curves, exclude=blank_ids.index(row.run_id))
            else:
                mean, sd = envelope
            calls[row.run_id] = time_to_call(curves[row.run_id], mean, sd,
                                             t_end=policy["endpoint_s"] - row.t_front_s)
    inc["call_s_after_front"] = inc.run_id.map(calls).astype(float)
    inc["call_s_after_application"] = inc.call_s_after_front + inc.t_front_s
    call_rows = []
    for level, group in inc.groupby("known_level"):
        called = group.call_s_after_application.dropna()
        call_rows.append({"known_level": float(level), "n": int(len(group)), "n_called": int(len(called)),
                          "median_call_min_after_application": float(called.median() / 60) if len(called) else None,
                          "n_called_before_5_min": int((called < 300).sum()),
                          "n_called_before_10_min": int((called < 600).sum())})
    early_false = inc.loc[(inc.known_level > 0) & inc.call_s_after_front.notna()
                          & (inc.reader_positive == False)]  # noqa: E712  (object column)

    blank_curve_mean = envelope[0]
    kinetic_columns = {}
    for tau in (KINETIC_TAU_S, *KINETIC_SENSITIVITY_TAUS_S):
        values = {}
        for row in inc.itertuples():
            if (row.known_level > 0 and row.run_id in curves and blank_curve_mean is not None
                    and np.isfinite(lod_dn) and row.endpoint_dn > lod_dn
                    and tau + WINDOW_HALF_S <= policy["endpoint_s"] - row.t_front_s):
                numerator = grid_window_mean(curves[row.run_id] - blank_curve_mean, tau)
                denominator = row.endpoint_dn - blank_mean_endpoint
                values[row.run_id] = numerator / denominator if denominator > 0 else math.nan
        kinetic_columns[tau] = f"kinetic_fraction_{int(tau)}s"
        inc[kinetic_columns[tau]] = inc.run_id.map(values).astype(float)
    primary_kappa = inc[kinetic_columns[KINETIC_TAU_S]]
    have = inc.loc[primary_kappa.notna()]
    kinetic = {"tau_s_after_front": KINETIC_TAU_S, "n": int(len(have)),
               "spearman_vs_level": None, "p_one_sided": None, "hook_auroc": None}
    if len(have) >= 5 and have.known_level.nunique() >= 3:
        rho = stats.spearmanr(have.known_level, have[kinetic_columns[KINETIC_TAU_S]], alternative="greater")
        kinetic.update(spearman_vs_level=float(rho.statistic), p_one_sided=float(rho.pvalue))
    if hook_levels:
        hooked = have.loc[have.known_level.isin(hook_levels)]
        ceiling = hooked.endpoint_dn.max() if len(hooked) else -np.inf
        matched = have.loc[~have.known_level.isin(hook_levels) & (have.endpoint_dn <= ceiling)]
        kinetic["hook_auroc"] = auroc(hooked[kinetic_columns[KINETIC_TAU_S]],
                                      matched[kinetic_columns[KINETIC_TAU_S]])
        kinetic["hook_n"], kinetic["matched_low_positive_n"] = int(len(hooked)), int(len(matched))

    for tau in FORECAST_TAUS_S:
        inc[f"early_{int(tau)}s_dn"] = [
            grid_window_mean(curves[row.run_id], tau)
            if row.run_id in curves and tau + WINDOW_HALF_S <= policy["endpoint_s"] - row.t_front_s
            else math.nan for row in inc.itertuples()]

    runs = runs.merge(inc[["run_id", "reader_positive", "reader_positive_3sd", "call_s_after_front",
                           "call_s_after_application",
                           *kinetic_columns.values(), *[f"early_{int(t)}s_dn" for t in FORECAST_TAUS_S]]],
                      on="run_id", how="left")
    results = {
        "inclusion": inclusion, "policy": policy, "deviations_from_prereg": deviations,
        "counts": {"listed": int(len(runs)), "included": int(len(inc)),
                   "blanks_included": int(len(blanks)),
                   "excluded": runs.loc[~runs.included, ["run_id", "known_level", "reason"]].to_dict("records")},
        "limit_of_blank_dn": lob, "blank_mean_endpoint_dn": blank_mean_endpoint,
        "limit_of_detection_dn": lod_dn, "lod_sd_levels": lod_levels,
        "limit_of_detection_ng_per_ml": lod_conc, "bootstrap_ci95": boot,
        "four_pl": params, "four_pl_levels": sorted(fit_levels),
        "lowest_fully_detected_level": {
            "reader": lowest_full_detection(levels, "reader_detected", "reader_n", hook_levels),
            "human_majority": lowest_full_detection(levels, "human_majority_detected", "human_majority_n", hook_levels),
            "human_any": lowest_full_detection(levels, "human_any_detected", "human_any_n", hook_levels)},
        "H1_dose_response": {"spearman_rho": float(h1.statistic), "p_one_sided": float(h1.pvalue),
                             "p_holm": adjusted["H1_spearman"]},
        "H2_reader_vs_human": {"primary_20min_majority": {**mc_primary, "p_holm": adjusted["H2_mcnemar"]},
                               "secondary_20min_any_reader": mc_any, "secondary_15min_majority": mc_15,
                               "blank_false_positives": blank_fp, "supported": h2_supported,
                               "secondary_blank_mean_3sd": h2_secondary,
                               "false_calls_on_blanks": false_calls_on_blanks},
        "human_agreement_20min": human_agreement(reads, HUMAN_PRIMARY_READ_MIN, list(inc.run_id)),
        "H3_time_to_call": {"by_level": call_rows, "blanks_called_loo": int(inc.loc[inc.known_level == 0,
                            "call_s_after_front"].notna().sum()),
                            "early_calls_on_reader_negative_cassettes": int(len(early_false))},
        "H4_hook": {**hook, "p_holm": adjusted["H4_hook"]},
        "kinetic_fraction": kinetic,
        "stage2_levels": stage2_levels(rates, hook_levels),
        "exploratory_forecast": forecast_exploratory(inc),
    }
    return {"results": results, "runs": runs, "levels": levels, "curves": curves,
            "blank_envelope": envelope}


# ------------------------------------------------------------------ output
def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _fmt(value, digits: int = 2, unit: str = "") -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}{unit}" if isinstance(value, (float, np.floating)) else f"{value}{unit}"


def write_report(results: dict, levels: pd.DataFrame, path: Path) -> None:
    r = results["strict"]
    lines = ["# NS1 dilution series: pre-registered analysis", "",
             "Protocol: `docs/PREREG_NS1_v1.md`. Recombinant NS1 in buffer, one kit lot, one phone.",
             "Analytical performance only: no clinical sensitivity, specificity or diagnosis.", ""]
    if "error" in r:
        lines += [f"**Primary (strict) analysis could not run:** {r['error']}", ""]
        path.write_text("\n".join(lines) + "\n")
        return
    lines += [f"Cassettes listed {r['counts']['listed']}, included {r['counts']['included']} "
              f"(blanks {r['counts']['blanks_included']}).", ""]
    if r["deviations_from_prereg"]:
        lines += ["**Deviations from the pre-registration:**"] + [f"- {d}" for d in r["deviations_from_prereg"]] + [""]
    lines += ["| NS1 (ng/mL) | n | endpoint mean ± SD (DN) | reader | humans (majority) | humans (any) |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in levels.itertuples():
        flag = " (hook)" if row.hook_region else ""
        lines.append(f"| {row.known_level:g}{flag} | {row.n} | {row.endpoint_mean_dn:.2f} ± "
                     f"{_fmt(row.endpoint_sd_dn)} | {row.reader_detected}/{row.reader_n} | "
                     f"{row.human_majority_detected}/{row.human_majority_n} | "
                     f"{row.human_any_detected}/{row.human_any_n} |")
    boot = r["bootstrap_ci95"] or {}
    ci = boot.get("lod_ng_per_ml")
    lines += ["", f"- Limit of blank: {_fmt(r['limit_of_blank_dn'])} DN; limit of detection: "
              f"{_fmt(r['limit_of_detection_dn'])} DN = {_fmt(r['limit_of_detection_ng_per_ml'], 1)} ng/mL"
              + (f" (bootstrap 95% CI {ci[0]:.1f}–{ci[1]:.1f})" if ci else ""),
              f"- Lowest level detected in every cassette (and above): reader "
              f"{_fmt(r['lowest_fully_detected_level']['reader'])}, human majority "
              f"{_fmt(r['lowest_fully_detected_level']['human_majority'])}, any human "
              f"{_fmt(r['lowest_fully_detected_level']['human_any'])} ng/mL"]
    h1, h2, h4 = r["H1_dose_response"], r["H2_reader_vs_human"], r["H4_hook"]
    mc = h2["primary_20min_majority"]
    lines += [f"- H1 dose-response: Spearman ρ = {_fmt(h1['spearman_rho'])}, Holm p = {_fmt(h1['p_holm'], 4)}",
              f"- H2 reader vs humans (McNemar, 20-min majority): reader-only {mc['reader_only']}, "
              f"human-only {mc['human_only']}, Holm p = {_fmt(mc['p_holm'], 4)}; blank false positives "
              f"reader {h2['blank_false_positives']['reader_loo']} (binomial p vs 5% = "
              f"{_fmt(h2['blank_false_positives']['reader_binomial_p_vs_5pct'], 3)}), humans "
              f"{h2['blank_false_positives']['human_majority']} → **{'supported' if h2['supported'] else 'not supported'}**",
              f"- H4 hook effect: {'present' if h4['hook_present'] else 'not shown'} (peak at "
              f"{_fmt(h4['peak_level'])} ng/mL, drop {_fmt(h4['drop_dn'])} DN, Holm p = {_fmt(h4['p_holm'], 4)})",
              f"- Human agreement (Fleiss κ, 20 min): {_fmt(r['human_agreement_20min']['fleiss_kappa'])}",
              f"- Kinetic fraction at {r['kinetic_fraction']['tau_s_after_front']:.0f} s vs level: Spearman "
              f"{_fmt(r['kinetic_fraction']['spearman_vs_level'])}; hook AUROC "
              f"{_fmt(r['kinetic_fraction']['hook_auroc'])} (exploratory)",
              f"- Stage-2 levels by the pre-registered rule: {r['stage2_levels']}", ""]
    secondary = h2["secondary_blank_mean_3sd"]
    mc3 = secondary["mcnemar_20min_majority"]
    lines += ["## H2 secondary: reader threshold at blank mean + 3 SD (outside the Holm family)", "",
              f"Threshold {_fmt(secondary['threshold_dn'])} DN (limit of blank {_fmt(r['limit_of_blank_dn'])} DN). "
              f"McNemar vs the 20-min human majority: reader-only {mc3['reader_only']}, human-only "
              f"{mc3['human_only']}, unadjusted p = {_fmt(mc3['p_unadjusted'], 4)}. This analysis cannot "
              "support H2 by itself; the limit-of-blank analysis is primary.", "",
              "### False calls on blank cassettes", "",
              "| caller | threshold or read | false calls / blanks |", "|---|---|---:|"]
    lines += [f"| {row['caller']} | {row['basis']} | {row['false_calls']}/{row['n_blanks']} |"
              for row in h2["false_calls_on_blanks"]]
    lines += ["", "## Time to call (reader, early)", "",
              "| NS1 (ng/mL) | called / n | median (min after application) | < 5 min | < 10 min |",
              "|---:|---:|---:|---:|---:|"]
    for row in r["H3_time_to_call"]["by_level"]:
        lines.append(f"| {row['known_level']:g} | {row['n_called']}/{row['n']} | "
                     f"{_fmt(row['median_call_min_after_application'], 1)} | {row['n_called_before_5_min']} | "
                     f"{row['n_called_before_10_min']} |")
    lines += ["", f"Blanks called (leave-one-out): {r['H3_time_to_call']['blanks_called_loo']}; early calls on "
              f"cassettes the reader later called negative: "
              f"{r['H3_time_to_call']['early_calls_on_reader_negative_cassettes']}.", "",
              "## Exploratory: early forecast of the 15-minute endpoint (leave-one-block-out)", "",
              "| τ after front (s) | n | MAE persistence | MAE linear | 90% coverage (95% CI) | width |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in r["exploratory_forecast"]:
        if row.get("status") != "ok":
            lines.append(f"| {row['tau_s_after_front']:.0f} | – | – | – | {row['status']} | – |")
            continue
        lines.append(f"| {row['tau_s_after_front']:.0f} | {row['n']} | {row['mae_persistence_dn']:.2f} | "
                     f"{row['mae_linear_dn']:.2f} | {row['coverage_90']:.2f} ({row['coverage_ci95'][0]:.2f}–"
                     f"{row['coverage_ci95'][1]:.2f}) | {row['median_interval_width_dn']:.2f} |")
    lenient = results.get("lenient", {})
    if "error" not in lenient and lenient:
        lines += ["", "## Sensitivity analysis (lenient recording QC)", "",
                  f"Included {lenient['counts']['included']}; LoB {_fmt(lenient['limit_of_blank_dn'])} DN; "
                  f"LoD {_fmt(lenient['limit_of_detection_ng_per_ml'], 1)} ng/mL; H2 "
                  f"{'supported' if lenient['H2_reader_vs_human']['supported'] else 'not supported'}."]
    lines += ["", "## Excluded or invalid cassettes", ""]
    lines += [f"- {row['run_id']} ({row['known_level']:g} ng/mL): {row['reason']}"
              for row in r["counts"]["excluded"]] or ["- none"]
    lines += ["", "Limits: recombinant antigen in buffer is not patient serum; the stock concentration is the "
              "supplier's estimate; one kit lot and one phone; small n per level. These results describe "
              "analytical behaviour of this reader with this kit only.", ""]
    path.write_text("\n".join(lines) + "\n")


def make_figures(analysis: dict, out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, runs, levels = analysis["results"], analysis["runs"], analysis["levels"]
    inc = runs.loc[runs.included]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    positive_levels = sorted(level for level in inc.known_level.unique() if level > 0)
    zero_x = positive_levels[0] / 3 if positive_levels else 0.1
    xplot = lambda values: np.where(np.asarray(values, float) == 0, zero_x, values)  # noqa: E731
    hook = set(r["H4_hook"]["hook_levels"])

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    is_hook = inc.known_level.isin(hook)
    ax.scatter(xplot(inc.known_level[~is_hook]), inc.endpoint_dn[~is_hook], s=22, label="cassette")
    if is_hook.any():
        ax.scatter(xplot(inc.known_level[is_hook]), inc.endpoint_dn[is_hook], s=30, marker="x",
                   label="hook region")
    if "error" not in r["four_pl"] and positive_levels:
        grid = np.logspace(np.log10(positive_levels[0] / 3), np.log10(max(r["four_pl_levels"])), 200)
        p = r["four_pl"]
        ax.plot(grid, four_pl(grid, p["a"], p["b"], p["c"], p["d"]), lw=1.5, label="4PL fit")
    ax.axhline(r["limit_of_blank_dn"], ls="--", lw=1, label="LoB")
    if np.isfinite(r["limit_of_detection_dn"]):
        ax.axhline(r["limit_of_detection_dn"], ls=":", lw=1, label="LoD")
    ax.set_xscale("log")
    ax.set_xlabel("NS1 (ng/mL; blanks plotted at left)")
    ax.set_ylabel("15-min test-line contrast (DN)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dose_response.png", dpi=200)
    plt.close(fig)
    written.append("dose_response.png")

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    lv = levels.loc[levels.known_level > 0]
    for detected, total, label in (("reader_detected", "reader_n", "reader"),
                                   ("human_majority_detected", "human_majority_n", "humans (majority)"),
                                   ("human_any_detected", "human_any_n", "humans (any reader)")):
        rate = np.where(lv[total] > 0, lv[detected] / lv[total].replace(0, np.nan), np.nan)
        ax.plot(lv.known_level, rate, marker="o", label=label)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("NS1 (ng/mL)")
    ax.set_ylabel("fraction of cassettes called positive")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "detection.png", dpi=200)
    plt.close(fig)
    written.append("detection.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    cmap = plt.get_cmap("viridis")
    span = np.log10([min(positive_levels or [1]), max(positive_levels or [10])])
    for row in inc.itertuples():
        curve = analysis["curves"].get(row.run_id)
        if curve is None:
            continue
        if row.known_level == 0:
            ax.plot(GRID_S, curve, color="0.6", lw=0.8)
        else:
            frac = (np.log10(row.known_level) - span[0]) / max(span[1] - span[0], 1e-9)
            ax.plot(GRID_S, curve, color=cmap(frac), lw=0.8)
    mean, sd = analysis["blank_envelope"]
    if mean is not None:
        ax.fill_between(GRID_S, mean - CALL_K * sd, mean + CALL_K * sd, color="0.8", alpha=0.6,
                        label="blank envelope (±3 SD)")
        ax.legend(fontsize=8)
    ax.set_xlabel("time after front arrival (s)")
    ax.set_ylabel("test-line contrast (DN)")
    fig.tight_layout()
    fig.savefig(out_dir / "traces.png", dpi=200)
    plt.close(fig)
    written.append("traces.png")

    called = inc.loc[(inc.known_level > 0) & inc.call_s_after_application.notna()]
    if len(called):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.scatter(called.known_level, called.call_s_after_application / 60, s=22)
        ax.axhline(15, ls="--", lw=1, label="kit's earliest read (15 min)")
        ax.set_xscale("log")
        ax.set_xlabel("NS1 (ng/mL)")
        ax.set_ylabel("reader call time (min after application)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "time_to_call.png", dpi=200)
        plt.close(fig)
        written.append("time_to_call.png")

    column = f"kinetic_fraction_{int(KINETIC_TAU_S)}s"
    have = inc.loc[inc[column].notna()]
    if len(have):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.8))
        left.scatter(have.known_level, have[column], s=22)
        left.set_xscale("log")
        left.set_xlabel("NS1 (ng/mL)")
        left.set_ylabel(f"kinetic fraction at {KINETIC_TAU_S:.0f} s")
        colours = np.log10(have.known_level)
        points = right.scatter(have[column], have.endpoint_dn, c=colours, cmap="viridis", s=24)
        fig.colorbar(points, ax=right, label="log10 NS1 (ng/mL)")
        right.set_xlabel(f"kinetic fraction at {KINETIC_TAU_S:.0f} s")
        right.set_ylabel("15-min contrast (DN)")
        fig.tight_layout()
        fig.savefig(out_dir / "kinetic_fraction.png", dpi=200)
        plt.close(fig)
        written.append("kinetic_fraction.png")
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registered NS1 dilution-series analysis")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("human_reads", type=Path, nargs="?")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage2-only", action="store_true",
                        help="Print the pre-registered stage-2 levels from stage-1 reader data only")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args(argv)
    manifest = read_manifest(args.manifest)
    if args.stage2_only:
        analysis = analyze_series(manifest, None, inclusion="strict", n_boot=0)
        print(json.dumps(_jsonable({"limit_of_blank_dn": analysis["results"]["limit_of_blank_dn"],
                                    "reader_detection_by_level": analysis["levels"][
                                        ["known_level", "reader_detected", "reader_n"]].to_dict("records"),
                                    "stage2_levels": analysis["results"]["stage2_levels"]}), indent=2))
        return 0
    if args.human_reads is None or args.output_dir is None:
        parser.error("human_reads and --output-dir are required unless --stage2-only is used")
    reads = read_human_reads(args.human_reads)
    out_dir = args.output_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error("The output folder already contains files; choose a new one")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"protocol": "docs/PREREG_NS1_v1.md",
                    "analysis_utc": datetime.now(timezone.utc).isoformat(),
                    "inputs": {"manifest_sha256": digest(args.manifest),
                               "human_reads_sha256": digest(args.human_reads)},
                    "software": {"analyze_ns1_series.py": SOURCE_SHA256, "python": platform.python_version(),
                                 **{name: importlib.metadata.version(name)
                                    for name in ("numpy", "pandas", "scipy", "matplotlib")}}}
    primary = None
    for inclusion in ("strict", "lenient"):
        try:
            analysis = analyze_series(manifest, reads, inclusion=inclusion, n_boot=args.n_boot)
            report[inclusion] = analysis["results"]
            if inclusion == "strict":
                primary = analysis
        except ValueError as exc:
            report[inclusion] = {"error": str(exc)}
    report = _jsonable(report)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if primary is not None:
        primary["runs"].to_csv(out_dir / "runs.csv", index=False)
        primary["levels"].to_csv(out_dir / "levels.csv", index=False)
        report["figures"] = make_figures(primary, out_dir / "figures")
    write_report(report, primary["levels"] if primary else pd.DataFrame(), out_dir / "report.md")
    print(f"Wrote {out_dir}")
    return 0 if primary is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
