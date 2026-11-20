"""Ledger, sample sheet, results.csv, check sheet and calibration report for auto_batch.

Append-only records:
- ledger.jsonl     one line per analysed video (SHA-256 identifies a video)
- cassettes.jsonl  one line per analysed cassette (the master results)
- samples_to_fill.csv  rows are only ever appended; the user fills them in
Rebuilt every run from those records (the previous copies are kept in runs/<run>/):
- results.csv, check_sheet.html, calibration_report.md
"""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path

import numpy as np

import auto_signals as sig
import auto_sources as srcinfo

SAMPLE_FIELDS = ["current_file", "slot", "strip", "group", "value", "unit", "status", "series", "recording_date",
                 "phone", "eye_15min", "eye_20min", "cassette_lot", "thumbnail", "name_notes", "notes", "filled_from",
                 "video", "video_sha256"]
STATUSES = {"use", "discarded", "empty_slot"}
SHEET_EXTRA = ("strip", "group", "value", "unit", "series", "recording_date", "eye_15min", "eye_20min")
Z_LOB = 1.645


# ------------------------------------------------------------------ ledger ---

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a") as stream:
        for record in records:
            stream.write(json.dumps(record, default=str) + "\n")


def done_hashes(out_dir: Path) -> set[str]:
    """Videos already analysed successfully (their latest ledger entry has no error)."""
    latest = {}
    for entry in read_jsonl(out_dir / "ledger.jsonl"):
        latest[entry["video_sha256"]] = entry
    return {sha for sha, e in latest.items() if not e.get("error")}


# ----------------------------------------------------------------- samples ---

def read_samples(out_dir: Path) -> dict[tuple[str, str], dict]:
    path = out_dir / "samples_to_fill.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for row in rows:  # a later row for the same cassette wins; found by SHA-256 or by the analysed name
        clean = {k: (v or "").strip() for k, v in row.items() if k is not None}
        out[(clean.get("video", ""), clean.get("slot", ""))] = clean
        if clean.get("video_sha256"):
            out[("sha256:" + clean["video_sha256"], clean.get("slot", ""))] = clean
    return out


def append_sample_rows(out_dir: Path, rows: list[dict]) -> int:
    path = out_dir / "samples_to_fill.csv"
    existing = read_samples(out_dir)
    new = [r for r in rows if (r["video"], r["slot"]) not in existing
           and ("sha256:" + r.get("video_sha256", ""), r["slot"]) not in existing]
    if not new:
        return 0
    write_header = not path.exists()
    fields = SAMPLE_FIELDS
    if not write_header:   # append in the file's own column order, whatever version wrote it
        with path.open(newline="", encoding="utf-8-sig") as stream:
            fields = next(csv.reader(stream), None) or SAMPLE_FIELDS
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(new)
    return len(new)


def sample_for(cassette: dict, samples: dict) -> dict:
    """Sample info from the filename pattern, else from samples_to_fill.csv."""
    parsed = srcinfo.parse_filename(Path(cassette["video"]))
    if parsed and cassette["slot"] in parsed:
        info = dict(parsed[cassette["slot"]])
        info.update(source="filename", cassette_lot="", notes="")
        return info
    row = (samples.get(("sha256:" + cassette.get("video_sha256", ""), cassette["slot"]))
           or samples.get((cassette["video"], cassette["slot"])))
    if row:
        status = row.get("status", "").lower()
        # current sheet: group / value / unit; older sheets: sample / ng_per_ml
        ng = row.get("ng_per_ml", "") or (row.get("value", "") if row.get("unit", "") == "ng/mL" else "")
        info = {"sample": row.get("sample", "") or row.get("group", ""), "ng_per_ml": ng,
                "status": status, "cassette_lot": row.get("cassette_lot", ""),
                "notes": row.get("notes", ""), "source": "samples_to_fill.csv"}
        info.update({k: row.get(k, "") for k in SHEET_EXTRA})
        return info
    return {"sample": "", "ng_per_ml": "", "status": "", "cassette_lot": "", "notes": "", "source": "not filled in"}


def is_blank(info: dict) -> bool:
    text = info.get("sample", "").lower()
    if any(word in text for word in srcinfo.BLANK_WORDS):
        try:
            return float(info.get("ng_per_ml") or 0) == 0
        except ValueError:
            return False
    return False


# ----------------------------------------------------------------- results ---

TP = [f"{m}min" for m in sig.TIME_POINTS_MIN]
BOX_FIELDS = ["wells_point_in_picture", "orientation_on_support", "position_along_pct", "position_across_pct",
              "offset_to_other_cassettes_pct", "end_control_box_check", "end_test_box_check", "check_time_s",
              "control_box_check", "control_box_offset_px", "test_box_check", "test_box_offset_px", "picture_boxcheck"]
RESULT_FIELDS = (
    ["video", "current_file", "slot", "setup", "phone", "source_kind", "recompressed_suspect", "sample", "ng_per_ml", "status",
     "strip", "group", "value", "unit", "series", "recording_date", "eye_15min", "eye_20min",
     "cassette_lot", "sample_source", "included_in_calibration", "exclusion_reason",
     "region_method", "region_confidence", "setup_confidence", "setup_auto", "setup_checked_note", "template_match", "control_line_snr",
     "start_s", "start_method", "membrane_wet_s", "front_at_test_s", "front_at_control_s",
     "front_passage_start_s", "clearing_s", "move_type", "move_total_across_px", "move_total_along_px",
     "move_jump_s", "move_jump_across_px", "move_jump_along_px", "move_jump_after_start_s", "move_jump_at_sample",
     "move_drift_from_s", "regions_shift_from_last_frame_px", "valid_from_s", "valid_until_s", "video_length_s",
     "last_time_point_reached_min"]
    + [f"{line}_{tp}_dn" for tp in TP for line in ("test", "control")]
    + [f"why_empty_{tp}" for tp in TP]
    + [f"{line}_{tp}_dn_all_frames" for tp in TP for line in ("test", "control")]
    + ["rejected_frames", "sampled_frames", "grey_min_dn", "grey_max_dn", "grey_clipped_max_fraction",
       "streak_dn", "measured_c_to_t_px", "c_to_t_used_px", "flags", "filename_note", "notes",
       "roi_test_xywh", "roi_control_xywh", "roi_background_xywh", "roi_grey_xywh",
       "picture_regions", "picture_plot", "thumbnail", "analysis_dir", "video_sha256", "run_id", "analysed_utc"]
    + BOX_FIELDS)


def exclusion(c: dict, info: dict) -> str:
    """Why a cassette must not enter the calibration numbers ('' = it may)."""
    status = info.get("status", "")
    if status == "discarded":
        return "discarded by the team"
    if status == "empty_slot":
        return "empty slot"
    if c.get("exclusion_reason"):
        return c["exclusion_reason"]
    if c.get("error"):
        return "analysis failed: " + c["error"]
    if c.get("start_s") in ("", None):
        return "no start time found"
    if float(c.get("region_confidence") or 0) < 0.3:
        return "region detection unsure (confidence < 0.3)"
    if not info.get("sample"):
        return "sample not filled in yet"
    return ""


SETUP_CORRECTION_FIELDS = ["video_sha256", "file", "setup", "checked_by", "reason"]


def read_setup_corrections(out_dir: Path) -> dict[str, dict]:
    """setup_corrections.csv: setups checked by eye on the frames. A later row for a video wins.

    Only the setup label changes; the automatic label stays in `setup_auto`. Both setups use the same
    C-to-T distance, so no number depends on this label."""
    path = out_dir / "setup_corrections.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {r["video_sha256"].strip(): {k: (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(stream) if (r.get("video_sha256") or "").strip() and (r.get("setup") or "").strip()}


ORIENTATION_FIELDS = ["video_sha256", "file", "orientation_on_support", "checked_by", "note"]


def read_orientation_checks(out_dir: Path) -> dict[str, dict]:
    """orientation_checked.csv: which way round each video's cassettes sit on their holder or mat, by eye."""
    path = out_dir / "orientation_checked.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {r["video_sha256"].strip(): r for r in csv.DictReader(stream) if (r.get("video_sha256") or "").strip()}


def build_rows(cassettes: list[dict], samples: dict, setup_corrections: dict | None = None,
               box_checks: dict | None = None, orientation_checks: dict | None = None) -> list[dict]:
    rows = []
    for c in cassettes:
        info = sample_for(c, samples)
        row = {k: c.get(k, "") for k in RESULT_FIELDS}
        box = (box_checks or {}).get((c.get("video_sha256", ""), c.get("slot", "")), {})
        row.update({k: box.get(k, "") for k in BOX_FIELDS})
        row["orientation_on_support"] = (orientation_checks or {}).get(c.get("video_sha256", ""), {}).get(
            "orientation_on_support", "")
        row["setup_auto"] = c.get("setup", "")
        fix = (setup_corrections or {}).get(c.get("video_sha256", ""))
        if fix:
            row["setup"] = fix["setup"]
            row["setup_checked_note"] = f"checked by eye ({fix.get('checked_by', '')}): {fix.get('reason', '')}"
        row.update(sample=info["sample"], ng_per_ml=info["ng_per_ml"], status=info["status"],
                   cassette_lot=info["cassette_lot"], notes=info["notes"], sample_source=info["source"])
        row.update({k: info.get(k, "") for k in SHEET_EXTRA})
        reason = exclusion(c, info)
        row["exclusion_reason"] = reason
        row["included_in_calibration"] = "no" if reason else "yes"
        rows.append(row)
    rows.sort(key=lambda r: (r["video"], r["slot"]))
    return rows


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------- check sheet ---

def problems(row: dict) -> list[str]:
    out = []
    if row["exclusion_reason"] and row["exclusion_reason"] != "sample not filled in yet":
        out.append(row["exclusion_reason"])
    out += [f for f in str(row.get("flags", "")).split("; ") if f]
    return out


def write_check_sheet(rows: list[dict], videos: list[dict], out_dir: Path, path: Path, run_id: str) -> None:
    ordered = sorted(rows, key=lambda r: (-len(problems(r)), r["video"], r["slot"]))
    css = ("body{font:14px -apple-system,system-ui,sans-serif;margin:16px;color:#222;background:#fff}"
           "h1{font-size:20px}h2{font-size:16px;margin-top:28px}.card{border:1px solid #ddd;border-radius:8px;"
           "padding:10px;margin:0 0 14px;display:flex;flex-wrap:wrap;gap:10px}.card.bad{border-color:#c33}"
           ".meta{flex:1 1 320px;min-width:280px}.flags{color:#b00}.ok{color:#080}img{max-width:100%;height:auto}"
           "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:2px 6px;text-align:right}"
           "th{background:#f4f4f4}.legend span{display:inline-block;width:12px;height:12px;margin:0 4px 0 10px;"
           "vertical-align:middle}")
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>Auto batch check</title><style>{css}</style></head><body>",
             "<h1>KinetiFlow automatic batch: region and trace check</h1>",
             f"<p>Run {html.escape(run_id)}. {len(rows)} cassettes from {len(videos)} videos. Cassettes with "
             "problems come first. Box check: each box on its line on the last frames and, where a value is "
             "reported, at that time point (top/bottom panels). Left picture: about 1 min after this cassette's "
             "start; right: last frame. "
             "Pictures are turned so the sample well points right (liquid flows right to left; C is the left "
             "line).</p>",
             "<p class='legend'>Boxes:<span style='background:#f00'></span>test<span style='background:#0a0'></span>"
             "control<span style='background:#08f'></span>background<span style='background:#c0c'></span>grey "
             "(plastic). Plot: red test, green control (accepted frames), grey = frames that failed screening, "
             "purple band = front passing, dots = reported time points.</p>"]
    failed = [v for v in videos if v.get("error")]
    if failed:
        parts.append("<h2>Videos that could not be analysed</h2><ul>")
        parts += [f"<li class='flags'>{html.escape(v['video'])}: {html.escape(v['error'])}</li>" for v in failed]
        parts.append("</ul>")
    for r in ordered:
        probs = problems(r)
        tp = "".join(f"<td>{_fmt(r.get(f'test_{t}_dn'))}</td>" for t in TP)
        cp = "".join(f"<td>{_fmt(r.get(f'control_{t}_dn'))}</td>" for t in TP)
        flags = ("<ul class='flags'>" + "".join(f"<li>{html.escape(p)}</li>" for p in probs) + "</ul>") if probs \
            else "<p class='ok'>No problems found.</p>"
        parts.append(
            f"<div class='card{' bad' if probs else ''}'><div class='meta'><b>{html.escape(r['video'])}</b> "
            + (f"(now <i>{html.escape(str(r['current_file']))}</i>) " if r.get('current_file') and
               Path(str(r['current_file'])).name != r['video'] else "")
            + f"slot <b>{html.escape(r['slot'])}</b> &middot; {html.escape(str(r['setup']))} &middot; "
            f"{html.escape(str(r['phone']))}<br>{html.escape(str(r.get('strip') or ''))} "
            f"{html.escape(r['sample'] or '(sample not filled in)')} "
            f"{html.escape(str(r.get('value') or r['ng_per_ml']))} {html.escape(str(r.get('unit') or ''))} "
            f"&middot; status {html.escape(r['status'] or '-')} &middot; {html.escape(str(r.get('series') or ''))}<br>"
            f"regions: {html.escape(str(r['region_method']))}, confidence {r['region_confidence']} &middot; "
            f"start {r['start_s']} s ({html.escape(str(r['start_method']))}) &middot; front at T/C "
            f"{r['front_at_test_s']}/{r['front_at_control_s']} s &middot; cleared {r['clearing_s']} s "
            f"&middot; moved: {html.escape(str(r['move_type']))}{flags}"
            f"<table><tr><th></th>{''.join(f'<th>{t}</th>' for t in TP)}</tr><tr><th>T</th>{tp}</tr>"
            f"<tr><th>C</th>{cp}</tr></table></div>"
            + _box_html(r)
            + (f"<img src='{html.escape(r['picture_regions'])}' width='420' loading='lazy' alt='regions'>" if r.get("picture_regions") else "")
            + (f"<img src='{html.escape(r['picture_plot'])}' width='468' loading='lazy' alt='trace'>" if r.get("picture_plot") else "")
            + "</div>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts))


def _verdict(text) -> str:
    t = str(text or "")
    if not t:
        return "<span>not checked</span>"
    good = t == "on its line" or t.startswith("not needed")
    return f"<span class='{'ok' if good else 'flags'}'>{html.escape(t)}</span>"


def _box_html(r: dict) -> str:
    """Box-on-line check and orientation, from box_check.csv / orientation_checked.csv."""
    if not r.get("end_control_box_check") and not r.get("picture_boxcheck"):
        return "<div class='meta'><b>Boxes on lines:</b> not checked (no regions)</div>"
    as_used = ("" if str(r.get("control_box_check", "")).startswith("not needed")
               else f"<br>As used at {r.get('check_time_s')} s: control {_verdict(r.get('control_box_check'))}, "
                    f"test {_verdict(r.get('test_box_check'))}")
    return (f"<div class='meta'><b>Boxes on lines</b> (3 px tolerance). Where placed (last frames): control "
            f"{_verdict(r.get('end_control_box_check'))}, test {_verdict(r.get('end_test_box_check'))}{as_used}<br>"
            f"Wells point {html.escape(str(r.get('wells_point_in_picture') or '?'))} in the picture; on its support: "
            f"{html.escape(str(r.get('orientation_on_support') or 'not checked'))}; position along/across "
            f"{r.get('position_along_pct')}/{r.get('position_across_pct')} % of the cassette length"
            + (f"; offset to the other cassette(s) {html.escape(str(r.get('offset_to_other_cassettes_pct')))} %"
               if r.get("offset_to_other_cassettes_pct") else "")
            + (f"<br><img src='{html.escape(r['picture_boxcheck'])}' width='420' loading='lazy' alt='boxes on lines'>"
               if r.get("picture_boxcheck") else "") + "</div>")


def _fmt(v):
    if v in ("", None):
        return "&ndash;"
    try:
        return f"{float(v):.1f}"
    except ValueError:
        return html.escape(str(v))


# ------------------------------------------------------ calibration report ---

def _stats(values):
    v = np.asarray([float(x) for x in values], float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return v.size, math.nan, math.nan, math.nan
    sd = float(v.std(ddof=1)) if v.size >= 2 else math.nan
    lob = float(v.mean() + Z_LOB * sd) if v.size >= 3 else math.nan
    return v.size, float(v.mean()), sd, lob


def _n(x, digits=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{digits}f}"


def write_calibration_report(rows: list[dict], path: Path, run_id: str) -> None:
    from scipy import stats as st
    included = [r for r in rows if r["included_in_calibration"] == "yes"]
    blanks = [r for r in included if is_blank({"sample": r["sample"], "ng_per_ml": r["ng_per_ml"]})]
    lines = ["# Calibration report (pilot recordings, automatic batch)", "",
             f"Run {run_id}. Pilot/test recordings only: this is not the pre-registered NS1 study analysis.", "",
             "Contrast = background minus line, grey-reference normalised, in DN (from `analyze_recording`). "
             "Each time point is the mean over accepted frames within ±5 s of that many minutes after the "
             "cassette's own start. Values are never extrapolated: a time point the video does not reach is empty.", "",
             f"Cassettes listed: {len(rows)}; included: {len(included)}; buffer-only (blank) included: {len(blanks)}.", ""]
    reach = [r for r in rows if r.get("last_time_point_reached_min") not in ("", None)]
    if rows:
        allrec = [r.get("last_time_point_reached_min") for r in rows]
        every = None if any(v in ("", None) for v in allrec) else min(int(v) for v in allrec)
        inc = [r.get("last_time_point_reached_min") for r in included]
        every_inc = None if not inc or any(v in ("", None) for v in inc) else min(int(v) for v in inc)
        lines += ["## Common time window", "",
                  f"- Latest time point every listed cassette reaches: **{f'{every} min' if every else 'none'}** "
                  "(cassettes without a start or with very short videos reach none).",
                  f"- Latest time point every included cassette reaches: **{f'{every_inc} min' if every_inc else 'none'}**.", ""]
    lines += ["## Buffer-only cassettes: limit of blank", "",
              "Limit of blank (LoB) = mean + 1.645 × SD of the test-line contrast of buffer-only cassettes "
              "(needs at least 3).", ""]
    phones = sorted({r["phone"] for r in blanks})
    header = "| time point | group | n | mean (DN) | SD (DN) | LoB (DN) |"
    lines += [header, "|---|---|---|---|---|---|"]
    warnings = []
    for tp in TP:
        key = f"test_{tp}_dn"
        groups = [("pooled", [r[key] for r in blanks if r[key] not in ("", None)])]
        groups += [(p or "unknown phone", [r[key] for r in blanks if r["phone"] == p and r[key] not in ("", None)]) for p in phones]
        for name, vals in groups:
            n, mean, sd, lob = _stats(vals)
            lines.append(f"| {tp} | {name} | {n} | {_n(mean)} | {_n(sd)} | {_n(lob)} |")
        if len(phones) == 2:
            a = [float(r[key]) for r in blanks if r["phone"] == phones[0] and r[key] not in ("", None)]
            b = [float(r[key]) for r in blanks if r["phone"] == phones[1] and r[key] not in ("", None)]
            if len(a) >= 2 and len(b) >= 2:
                p = float(st.ttest_ind(a, b, equal_var=False).pvalue)
                if p < 0.05:
                    warnings.append(f"{tp}: blanks differ between {phones[0]} (mean {np.mean(a):.2f}) and "
                                    f"{phones[1]} (mean {np.mean(b):.2f}); Welch p = {p:.3f}")
    lines.append("")
    if len(phones) >= 2:
        lines += ["### Phones", ""]
        lines += ([f"- **Warning:** {w}" for w in warnings] if warnings else
                  ["- No time point shows a difference between phones at p < 0.05 (Welch t-test). With few blanks "
                   "this is weak evidence that they agree."])
        setups = {r["phone"]: sorted({x["setup"] for x in blanks if x["phone"] == r["phone"]}) for r in blanks}
        if all(len(v) == 1 for v in setups.values()) and len({v[0] for v in setups.values()}) == len(setups):
            lines.append("- **Note:** in these recordings each phone was used with only one setup "
                         + ", ".join(f"{p} → {s[0]}" for p, s in setups.items())
                         + ", so a phone difference cannot be told apart from a setup difference.")
        lines.append("")
    elif not blanks:
        lines += ["No buffer-only cassettes are included yet. Fill in `sample` (e.g. `buffer`) and `status` in "
                  "`samples_to_fill.csv`, then run the same command again (nothing is re-analysed).", ""]
    # contrast vs concentration
    levels = sorted({r["ng_per_ml"] for r in included if r["ng_per_ml"] not in ("", None)}, key=lambda v: float(v))
    lines += ["## Test contrast vs NS1 concentration", ""]
    if levels:
        lines += ["| ng/mL | " + " | ".join(TP) + " |", "|---|" + "---|" * len(TP)]
        for level in levels:
            cells = []
            for tp in TP:
                vals = [r[f"test_{tp}_dn"] for r in included if r["ng_per_ml"] == level and r[f"test_{tp}_dn"] not in ("", None)]
                n, mean, sd, _ = _stats(vals)
                cells.append("–" if n == 0 else f"{mean:.2f} ± {_n(sd)} (n={n})")
            lines.append(f"| {level} | " + " | ".join(cells) + " |")
    else:
        lines.append("No cassette with a known ng/mL is included yet.")
    lines += ["", "## Excluded cassettes and why", ""]
    excluded = [r for r in rows if r["included_in_calibration"] != "yes"]
    if excluded:
        lines += ["| video | slot | reason |", "|---|---|---|"]
        lines += [f"| {r['video']} | {r['slot']} | {r['exclusion_reason']} |" for r in excluded]
    else:
        lines.append("None.")
    lines += ["", "## Empty time points among included cassettes", ""]
    counts = {}
    for r in included:
        for tp in TP:
            why = r.get(f"why_empty_{tp}")
            if why:
                counts[(tp, why)] = counts.get((tp, why), 0) + 1
    lines += [f"- {tp}: {n} × {why}" for (tp, why), n in sorted(counts.items())] or ["None."]
    lines += [""] + movement_section(rows) + [""] + screening_section(rows) + [""]
    path.write_text("\n".join(lines))


MOVE_REASONS = ("before the cassette's jump", "after the cassette drifted")


def _f(v, fmt="{:.1f}"):
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return "–"


def movement_section(rows: list[dict]) -> list[str]:
    """Per-cassette movement table and how many 15-min values the movement rule removes."""
    lines = ["## Movement of each cassette", "",
             "Tracked every second against the last frames (phase correlation on the cassette). Across = across "
             "the lines (along the flow), along = along the lines. Only the measurement period counts: from 5 s "
             "before the cassette's start to 15 min + 5 s after it. Totals are max − min of the 11-s median track "
             "in that period. Rule: a lasting jump (> 2 px within 3 s, still there 30 s later) → regions placed "
             "after it, earlier frames not used; then any move > 2 px across the lines from where the regions were "
             "placed → that and all later time points empty. \"At sample addition\" = jump between 5 s before and "
             "60 s after the start.", "",
             "| video | slot | total across (px) | total along (px) | type | jump at (video s) | jump − start (s) "
             "| jump across/along (px) | at sample addition | drift > 2 px from (video s) | 15-min value |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lost = 0
    for r in rows:
        why15 = r.get("why_empty_15min", "")
        if why15 in MOVE_REASONS:
            v15 = "**lost to movement**"
            lost += 1
        elif r.get("test_15min_dn") not in ("", None):
            v15 = "kept"
        else:
            v15 = f"empty ({why15})" if why15 else "empty"
        lines.append(
            f"| {r['video']} | {r['slot']} | {_f(r.get('move_total_across_px'))} | {_f(r.get('move_total_along_px'))} "
            f"| {r.get('move_type', '')} | {_f(r.get('move_jump_s'), '{:.0f}')} | {_f(r.get('move_jump_after_start_s'), '{:.0f}')} "
            f"| {_f(r.get('move_jump_across_px'))} / {_f(r.get('move_jump_along_px'))} | {r.get('move_jump_at_sample', '') or '–'} "
            f"| {_f(r.get('move_drift_from_s'), '{:.0f}')} | {v15} |")
    n_types = {}
    for r in rows:
        n_types[r.get("move_type", "")] = n_types.get(r.get("move_type", ""), 0) + 1
    lines += ["", "Movement types: " + ", ".join(f"{k or 'not tracked'} {v}" for k, v in sorted(n_types.items())) + ".",
              f"**{lost} of {len(rows)} cassettes lose their 15-min value under the movement rule.**"]
    return lines


def screening_section(rows: list[dict]) -> list[str]:
    """Effect of the existing grey-reference frame screening (analyze_recording, 3 DN) on the time points."""
    lines = ["## Grey-reference frame screening (existing QC, unchanged)", "",
             "`analyze_recording` rejects frames whose grey reference (white cassette plastic) differs from the "
             "first frame by more than 3 DN. On the iPhone videos the plastic brightens by several DN as the "
             "purple front darkens the scene (auto-exposure), so many frames are rejected. The rule is kept. The "
             "`*_all_frames` columns repeat each time point with every frame (still grey-normalised) as a "
             "labelled sensitivity check only.", "",
             "| video | slot | frames rejected / sampled | grey min–max (DN) | time points empty only because of screening "
             "| largest |main − all-frames| difference (DN) |", "|---|---|---|---|---|---|"]
    for r in rows:
        n_screen = sum(1 for tp in TP if r.get(f"why_empty_{tp}") == "too few usable frames (grey reference screening)")
        diffs = []
        for tp in TP:
            for line in ("test", "control"):
                a, b = r.get(f"{line}_{tp}_dn"), r.get(f"{line}_{tp}_dn_all_frames")
                if a not in ("", None) and b not in ("", None):
                    diffs.append(abs(float(a) - float(b)))
        lines.append(f"| {r['video']} | {r['slot']} | {r.get('rejected_frames', '–')} / {r.get('sampled_frames', '–')} "
                     f"| {_f(r.get('grey_min_dn'))}–{_f(r.get('grey_max_dn'))} | {n_screen} "
                     f"| {_f(max(diffs) if diffs else None, '{:.2f}')} |")
    return lines
