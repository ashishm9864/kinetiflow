"""Per-second signals for one cassette: start time, movement, clearing, time points.

All functions work on plain arrays so they can be tested with synthetic data.
Plain-language descriptions are in docs/AUTO_BATCH.md.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# --- start time -------------------------------------------------------------
MEMBRANE_DROP_DN = 15.0     # upstream membrane must darken this much ...
MEMBRANE_HOLD_S = 5.0       # ... and stay dark this long to count as wet
WELL_DROP_DN = 6.0          # sample in the well: a lasting change of at least this much
WELL_LOOKBACK_S = 60.0      # the well must get wet at most this long before the membrane
BASELINE_S = 5.0

# --- movement ---------------------------------------------------------------
MOVE_LIMIT_PX = 2.0         # shift across the lines that counts as "moved"
JUMP_MAX_S = 3.0            # a jump completes within this many seconds
STABLE_PX = 1.0             # before/after a jump the position varies less than this
MIN_TRACK_RESPONSE = 0.15   # phase-correlation peak below this: frame not trusted (hand, glare)

# --- clearing and time points -----------------------------------------------
TIME_POINTS_MIN = (2, 4, 6, 7, 10, 15)
TIME_POINT_HALF_S = 5.0
MIN_POINT_FRAMES = 3
CLEAR_RECOVERY = 0.9        # background recovered 90 % of its dip ...
CLEAR_FLAT_DN_PER_S = 0.05  # ... and changes by less than this per second (30 s window)
CLEAR_FLAT_WINDOW_S = 30.0
FRONT_DIP_DN = 10.0         # a front is a background dip of at least this much
STREAK_DN = 6.0             # upper vs lower third of the clear membrane differ by more than this


def _ns1_module():
    """The study script's detect_front, imported read-only (never modified)."""
    path = ROOT / "scripts" / "analyze_ns1_series.py"
    spec = importlib.util.spec_from_file_location("analyze_ns1_series_readonly", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_NS1 = None


def detect_front(t, s) -> dict:
    global _NS1
    if _NS1 is None:
        _NS1 = _ns1_module()
    return _NS1.detect_front(np.asarray(t, float), np.asarray(s, float))


# ------------------------------------------------------------- start time ---

def _first_sustained(t, mask, hold_s):
    """First time from which ``mask`` stays True for at least ``hold_s`` seconds."""
    t = np.asarray(t, float)
    idx = np.flatnonzero(mask)
    for i in idx:
        end = t[i] + hold_s
        window = (t >= t[i]) & (t <= end)
        if t[-1] >= end and mask[window].all():
            return i
    return None


def detect_start(t, well, membrane, well_visible: bool = True) -> dict:
    """Sample start for one cassette.

    1. The upstream end of the membrane (nearest the well) gets wet: it darkens by
       MEMBRANE_DROP_DN and stays dark. This is unmistakable but comes some
       seconds after the sample goes in.
    2. Looking back up to 60 s from that moment, the well darkens in one main step
       when the liquid goes in. The start is the onset of that step: the signal
       crosses half-way between its dry level and its lowest level, stays below
       until the membrane is wet, and we step back to where the fall began.
       (A pipette hovering over the well only flickers the signal; it does not
       make this lasting half-way drop.)
    """
    t = np.asarray(t, float)
    membrane = np.asarray(membrane, float)
    out = {"start_s": math.nan, "start_method": "", "membrane_wet_s": math.nan,
           "well_wet_s": math.nan, "start_flag": ""}
    base_mask = t <= t[0] + BASELINE_S
    if base_mask.sum() < 2:
        out["start_flag"] = "no start: too few frames"
        return out
    m0 = float(np.median(membrane[base_mask]))
    wet = membrane < m0 - MEMBRANE_DROP_DN
    i_mem = _first_sustained(t, wet, MEMBRANE_HOLD_S)
    if i_mem is None:
        late = membrane[t >= t[-1] - 10]
        out["start_flag"] = ("no start: membrane never got wet in this video"
                             if late.size and abs(float(np.median(late)) - m0) < MEMBRANE_DROP_DN else
                             "no start: membrane change not sustained")
        return out
    if i_mem == 0 or t[i_mem] - t[0] < 2:
        out["start_flag"] = "no start: membrane already wet when the recording began"
        return out
    # back up to the first frame of the drop (half-way crossing)
    half = m0 - 0.5 * (m0 - float(np.min(membrane[i_mem:i_mem + 10])))
    j = i_mem
    while j > 0 and membrane[j - 1] < half:
        j -= 1
    t_mem = float(t[j])
    out["membrane_wet_s"] = t_mem
    if well_visible and well is not None:
        well = np.asarray(well, float)
        look = (t >= t_mem - WELL_LOOKBACK_S) & (t <= t_mem)
        after = (t >= t_mem - WELL_LOOKBACK_S) & (t <= t_mem + 10)
        if look.sum() >= 5:
            dry = float(np.percentile(well[look], 90))
            low = float(well[after].min())
            if dry - low >= WELL_DROP_DN:
                half = dry - 0.5 * (dry - low)
                idx = np.flatnonzero(look)
                below = well < half
                # last crossing below half-way that stays below until the membrane gets wet
                i = None
                for j in idx[::-1]:
                    if not below[j]:
                        break
                    i = j
                if i is not None and i > idx[0]:
                    # step back to the onset of this drop (while the signal is still falling)
                    j = i
                    while j - 1 >= idx[0] and well[j - 1] - well[j] > 0.5:
                        j -= 1
                    out["well_wet_s"] = float(t[j])
                    out["start_s"] = float(t[j])
                    out["start_method"] = "well"
                    return out
                if i is not None:
                    out["start_flag"] = "well already wet at the start of the look-back window; start uncertain"
    out["start_s"] = t_mem
    out["start_method"] = "membrane"
    out["start_flag"] = ("start from membrane wetting: well not usable"
                         + ("" if well_visible else " (outside the frame)")
                         + "; the true start is a few seconds earlier")
    return out


# --------------------------------------------------------------- movement ---

def track_shifts(frames_crops, reference_crop) -> np.ndarray:
    """(n, 3) array of dx, dy, response: shift of each crop relative to the reference."""
    ref = reference_crop.astype(np.float32)
    window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    out = np.zeros((len(frames_crops), 3))
    for i, crop in enumerate(frames_crops):
        (dx, dy), r = cv2.phaseCorrelate(ref, crop.astype(np.float32), window)
        out[i] = (dx, dy, r)
    return out


def _median_filter(x, width=5):
    half = width // 2
    padded = np.pad(x, half, mode="edge")
    return np.array([np.median(padded[i:i + width]) for i in range(len(x))])


MOVE_SMOOTH_S = 11           # median filter on the position track (removes flickers of a few seconds)
JUMP_HOLD_S = 30             # a jump must leave the cassette in its new place for this long
REF_WINDOW_S = 20            # reference position: median over this long from the start (or after a jump)
MEASURE_END_S = 60 * 15 + 5  # movement matters only until the last time point (15 min + 5 s)


def _window_median(tt, x, lo, hi):
    m = (tt >= lo) & (tt <= hi)
    return float(np.median(x[m])) if m.any() else math.nan


def classify_movement(t, across, along, response, start_s=math.nan) -> dict:
    """Movement of one cassette during its measurement period, and what it means for the time points.

    ``across``/``along`` are the tracked shifts (px) of every frame relative to the
    last frames: across = across the lines (along the flow), along = along the lines.

    Only the measurement period counts: from 5 s before this cassette's start to
    15 min + 5 s after it (the whole video if there is no start). Rules:
    - jump: the largest change within 3 s is > 2 px and the cassette stays in its
      new place (the medians over 30 s before and after differ by > 2 px). Regions
      go where the cassette sits after the jump; earlier frames are not used.
    - drift: after the start (or after the jump), the 11-s median position moves
      > 2 px across the lines from where it was then; later time points are empty.
    - none: neither.
    Returns the summary plus ``ref_across``/``ref_along`` (position, relative to the
    last frames, where the regions belong), ``valid_from_video_s`` and
    ``valid_until_video_s``.
    """
    t = np.asarray(t, float)
    ok = np.asarray(response) >= MIN_TRACK_RESPONSE
    out = {"move_type": "none", "move_total_across_px": 0.0, "move_total_along_px": 0.0,
           "move_jump_s": math.nan, "move_jump_across_px": math.nan, "move_jump_along_px": math.nan,
           "move_jump_at_sample": "", "move_jump_after_start_s": math.nan, "move_drift_from_s": math.nan,
           "move_track_frames": int(ok.sum()), "move_flag": "",
           "ref_across": 0.0, "ref_along": 0.0, "valid_from_video_s": -math.inf, "valid_until_video_s": math.inf}
    if ok.sum() < 10:
        out["move_type"] = "unknown"
        out["move_flag"] = "movement could not be tracked"
        return out
    width = max(3, int(round(MOVE_SMOOTH_S)) | 1)
    tt = t[ok]
    a = _median_filter(np.asarray(across, float)[ok], width)
    b = _median_filter(np.asarray(along, float)[ok], width)
    has_start = np.isfinite(start_s)
    lo = start_s - 5 if has_start else tt[0]
    hi = start_s + MEASURE_END_S if has_start else tt[-1]
    period = (tt >= lo) & (tt <= hi)
    if period.sum() < 3:
        period = np.ones_like(tt, bool)
    pa, pb, pt = a[period], b[period], tt[period]
    out["move_total_across_px"] = float(round(np.ptp(pa), 2))
    out["move_total_along_px"] = float(round(np.ptp(pb), 2))
    # --- jump: largest 3-s change that holds
    best = (0.0, None)
    for i in range(len(pt)):
        j = np.searchsorted(pt, pt[i] + JUMP_MAX_S, side="right") - 1
        if j <= i:
            continue
        step = math.hypot(pa[j] - pa[i], pb[j] - pb[i])
        if step > best[0]:
            best = (step, (i, j))
    ref_t = start_s if has_start else float(pt[0])
    step, pair = best
    if pair is not None and step > MOVE_LIMIT_PX:
        i, j = pair
        before_a = _window_median(tt, a, pt[i] - JUMP_HOLD_S, pt[i])
        before_b = _window_median(tt, b, pt[i] - JUMP_HOLD_S, pt[i])
        after_a = _window_median(tt, a, pt[j], pt[j] + JUMP_HOLD_S)
        after_b = _window_median(tt, b, pt[j], pt[j] + JUMP_HOLD_S)
        held = math.hypot(after_a - before_a, after_b - before_b)
        if np.isfinite(held) and held > MOVE_LIMIT_PX:
            out["move_type"] = "jump"
            out["move_jump_s"] = float(pt[j])
            out["move_jump_across_px"] = float(round(after_a - before_a, 2))
            out["move_jump_along_px"] = float(round(after_b - before_b, 2))
            if has_start:
                out["move_jump_after_start_s"] = float(round(pt[j] - start_s, 1))
                out["move_jump_at_sample"] = "yes" if -5 <= pt[j] - start_s <= 60 else "no"
            out["move_flag"] = f"moved in one jump at {pt[j]:.0f} s"
            out["valid_from_video_s"] = float(pt[j])
            ref_t = float(pt[j])
    # --- reference position and drift after it
    ref_a = _window_median(tt, a, ref_t, ref_t + REF_WINDOW_S)
    ref_b = _window_median(tt, b, ref_t, ref_t + REF_WINDOW_S)
    if not np.isfinite(ref_a):
        ref_a, ref_b = float(a[-1]), float(b[-1])
    out["ref_across"], out["ref_along"] = ref_a, ref_b
    later = (tt > ref_t) & (tt <= hi) & (np.abs(a - ref_a) > MOVE_LIMIT_PX)
    idx = np.flatnonzero(later)
    if idx.size:
        cut = float(tt[idx[0]])
        out["move_drift_from_s"] = cut
        out["valid_until_video_s"] = cut
        out["move_type"] = "jump + drift" if out["move_type"] == "jump" else "drift"
        out["move_flag"] = (out["move_flag"] + "; " if out["move_flag"] else "") + \
            f"moved > {MOVE_LIMIT_PX:g} px across the lines from {cut:.0f} s"
    return out


# ------------------------------------------------- trace-based measurements ---

def accepted_trace(trace: pd.DataFrame) -> pd.DataFrame:
    acc = trace.frame_accepted.astype(str).str.lower().isin(["true", "1"])
    return trace.loc[acc].copy()


def normalised_background(trace: pd.DataFrame) -> np.ndarray:
    ref = float(trace.grey_mean_dn.iloc[0])
    return trace.background_mean_dn.to_numpy(float) * ref / trace.grey_mean_dn.to_numpy(float)


def clearing(trace: pd.DataFrame) -> dict:
    """Front passage and clearing time from the background region (t relative to start)."""
    out = {"front_passage_start_s": math.nan, "clearing_s": math.nan, "clearing_flag": ""}
    # Timing uses every frame (grey-normalised): screening rejects frames for exposure
    # drift, which the normalisation corrects, and the shape of the dip is what matters.
    tr = trace[trace.t_seconds >= 0]
    if len(tr) < 20:
        out["clearing_flag"] = "too few usable frames after the start to judge clearing"
        return out
    t = tr.t_seconds.to_numpy(float)
    bg = _median_filter(normalised_background(tr), 5)
    pre = float(np.median(bg[t <= 3])) if (t <= 3).sum() >= 2 else float(bg[0])
    i_min = int(np.argmin(bg))
    depth = pre - bg[i_min]
    if depth < FRONT_DIP_DN:
        out["clearing_flag"] = "no front seen in the background region"
        return out
    dropping = np.flatnonzero(bg[:i_min + 1] < pre - FRONT_DIP_DN)
    out["front_passage_start_s"] = float(t[dropping[0]]) if dropping.size else math.nan
    final = float(np.median(bg[t >= t[-1] - 60]))
    target = bg[i_min] + CLEAR_RECOVERY * (final - bg[i_min])
    for i in range(i_min, len(t)):
        if bg[i] < target:
            continue
        w = (t >= t[i]) & (t <= t[i] + CLEAR_FLAT_WINDOW_S)
        if t[-1] < t[i] + CLEAR_FLAT_WINDOW_S or w.sum() < 5:
            break
        slope = np.polyfit(t[w], bg[w], 1)[0]
        if abs(slope) <= CLEAR_FLAT_DN_PER_S:
            out["clearing_s"] = float(t[i])
            break
    if not np.isfinite(out["clearing_s"]):
        out["clearing_flag"] = "background never settled in this video"
    else:
        tail = t >= t[-1] - 120
        if tail.sum() >= 10 and abs(np.polyfit(t[tail], bg[tail], 1)[0]) > CLEAR_FLAT_DN_PER_S:
            out["clearing_flag"] = "background still drifting at the end of the video"
    return out


def time_points(trace: pd.DataFrame, *, clearing_s: float, valid_from_s: float = -math.inf,
                valid_until_s: float = math.inf) -> dict:
    """Test and control contrast at each time point (+/- 5 s after the cassette's own start).

    Main columns use only frames that pass analyze_recording's grey-reference
    screening. The *_all_frames columns repeat the calculation on every frame
    (still grey-normalised, screening ignored) so the effect of the screening
    can be seen; they are labelled and never replace the main columns.
    """
    out = {}
    t_all = trace.t_seconds.to_numpy(float)
    tr = accepted_trace(trace)
    t = tr.t_seconds.to_numpy(float)
    for minute in TIME_POINTS_MIN:
        lo, hi = 60.0 * minute - TIME_POINT_HALF_S, 60.0 * minute + TIME_POINT_HALF_S
        ok = (t_all.size and t_all[-1] >= hi and np.isfinite(clearing_s) and lo >= clearing_s
              and lo >= valid_from_s and hi <= valid_until_s)
        sel = (t_all >= lo) & (t_all <= hi)
        for line in ("test", "control"):
            out[f"{line}_{minute}min_dn_all_frames"] = (
                round(float(trace[f"{line}_contrast_dn"].to_numpy(float)[sel].mean()), 3)
                if ok and sel.sum() >= MIN_POINT_FRAMES else "")
    for minute in TIME_POINTS_MIN:
        centre = 60.0 * minute
        lo, hi = centre - TIME_POINT_HALF_S, centre + TIME_POINT_HALF_S
        key = f"{minute}min"
        reason = ""
        if t_all.size == 0 or t_all[-1] < hi:
            reason = "video ends before this time"
        elif np.isfinite(clearing_s) and lo < clearing_s:
            reason = "background not yet cleared"
        elif not np.isfinite(clearing_s):
            reason = "background never cleared"
        elif lo < valid_from_s:
            reason = "before the cassette's jump"
        elif hi > valid_until_s:
            reason = "after the cassette drifted"
        sel = (t >= lo) & (t <= hi)
        if not reason and sel.sum() < MIN_POINT_FRAMES:
            reason = "too few usable frames (grey reference screening)"
        out[f"test_{key}_dn"] = "" if reason else round(float(tr.test_contrast_dn.to_numpy(float)[sel].mean()), 3)
        out[f"control_{key}_dn"] = "" if reason else round(float(tr.control_contrast_dn.to_numpy(float)[sel].mean()), 3)
        out[f"why_empty_{key}"] = reason
    return out


def front_times(trace: pd.DataFrame) -> dict:
    tr = accepted_trace(trace)
    out = {}
    for line in ("test", "control"):
        res = detect_front(tr.t_seconds.to_numpy(float), tr[f"{line}_contrast_dn"].to_numpy(float))
        out[f"front_at_{line}_s"] = round(res["t_front_s"], 1) if res.get("ok") else ""
        out[f"front_at_{line}_note"] = "" if res.get("ok") else res.get("reason", "")
    return out


def streakiness(canon_late: np.ndarray, window, control_x: float, test_x: float) -> float:
    """Upper-third minus lower-third brightness of the clear membrane between the lines (DN)."""
    x, y, w, h = window
    lo, hi = int(min(control_x, test_x)) + 8, int(max(control_x, test_x)) - 8
    if hi - lo < 6:
        return math.nan
    band = canon_late[max(0, y + 3):max(0, y + h - 3), max(0, lo):max(0, hi)].astype(float)
    if band.size == 0 or band.shape[0] < 3:
        return math.nan
    third = max(1, band.shape[0] // 3)
    return float(band[:third].mean() - band[-third:].mean())
