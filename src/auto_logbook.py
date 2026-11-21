"""Sample information from logbook-style video names (pilot recordings only).

    KF 31, 32 10K, 50K.MOV                          strips KF 31 (slot A) 10 000 ng/mL, KF 32 (slot B) 50 000 ng/mL
    KF 18, 19 (1to 4, 1 to 16) Positive Control.MOV Oscar NS1 positive control, 1 in 4 and 1 in 16 (relative units)
    KF 16, 17 PBS + BSA ( sol. added to K17 first)  PBS + 1% BSA blanks
    KF 01, 02 - PBS.MOV                             plain PBS blanks

Rules given by the team on 20 Nov 2026:
- the first strip number in the name is slot A (upper cassette when the wells point right), the second B,
  the third C (runs with three cassettes);
- values pair with strips in the same order;
- "K" = thousand ng/mL; a plain number is ng/mL; recombinant NS1 is in PBS + 1% BSA; values are nominal;
- "1toN" / "1 to N" = Oscar NS1 positive control (the kit's own control) at 1 part in N total (relative units, never ng/mL);
- names containing "discarded", "not of use" or "wasted" mean status = discarded.
Line strength is never used to decide which strip is which.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import auto_sources as srcinfo

GROUP_PBS = "PBS"
GROUP_BSA = "PBS + 1% BSA"
GROUP_PC = "Oscar NS1 positive control"
GROUP_NS1 = "recombinant NS1"
UNIT_NG = "ng/mL"
UNIT_DILUTION = "1 in N (relative)"
RULES = "file name, team rules of 20 Nov 2026 (first strip = slot A)"

STRIPS_RE = re.compile(r"^\s*KF\s*(\d+)(?:\s*(?:,|&)\s*(?:KF\s*)?(\d+))?(?:\s*(?:,|&)\s*(?:KF\s*)?(\d+))?",
                       re.IGNORECASE)
DILUTION_RE = re.compile(r"\b1\s*to\s*(\d+)\b", re.IGNORECASE)
VALUE_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(K)?(?![\w.])", re.IGNORECASE)


def parse_logbook_name(name: str | Path) -> dict:
    """{'strips': [31, 32], 'group': ..., 'values': [...], 'unit': ..., 'status': 'use'|'discarded',
    'notes': [...], 'problems': [...]} for one video name. Never guesses: anything unclear goes to problems."""
    stem = Path(name).stem.strip()
    out = {"strips": [], "group": "", "values": [], "unit": "", "status": "use", "notes": [], "problems": []}
    hint = srcinfo.discard_hint(Path(name))
    if hint:
        out["status"] = "discarded"
        out["notes"].append(f"file name says '{hint}'")
    m = STRIPS_RE.match(stem)
    if not m:
        out["problems"].append("no strip number (KF nn) in the name")
        return out
    out["strips"] = [int(g) for g in m.groups() if g]
    rest = stem[m.end():]
    low = rest.lower()
    brackets = [b.strip() for b in re.findall(r"\(([^)]*)\)", rest) if b.strip()]
    if "positive control" in low:
        out["group"], out["unit"] = GROUP_PC, UNIT_DILUTION
        out["values"] = [float(v) for v in DILUTION_RE.findall(rest)]
        out["notes"] += [b for b in brackets if not DILUTION_RE.search(b) and srcinfo.discard_hint(Path(b)) == ""]
    elif "bsa" in low or "pbs" in low:
        out["group"] = GROUP_BSA if "bsa" in low else GROUP_PBS
        out["unit"] = UNIT_NG
        out["values"] = [0.0] * len(out["strips"])
        extra = re.sub(r"\([^)]*\)", " ", rest)
        extra = re.sub(r"pbs|\+|bsa|-", " ", extra, flags=re.IGNORECASE).strip()
        out["notes"] += [b for b in brackets if srcinfo.discard_hint(Path(b)) == ""] + ([extra] if extra else [])
    else:
        values = [float(v) * (1000.0 if k else 1.0) for v, k in VALUE_RE.findall(rest)]
        if values:
            out["group"], out["unit"], out["values"] = GROUP_NS1, UNIT_NG, values
        else:
            out["problems"].append("no group or value in the name")
    if out["group"] and len(out["values"]) != len(out["strips"]):
        if out["status"] == "discarded" and not out["values"]:
            out["values"] = [float("nan")] * len(out["strips"])
        else:
            out["problems"].append(f"{len(out['strips'])} strip(s) but {len(out['values'])} value(s)")
    return out


def recording_date(creation_time: str) -> str:
    """Local calendar date of the recording from the container's creation_time tag (UTC)."""
    if not creation_time:
        return ""
    t = datetime.fromisoformat(creation_time.replace("Z", "+00:00"))
    return t.astimezone().date().isoformat()


def series_for(date: str) -> str:
    """Recording series from the recording month, e.g. 'NS1 pilot 2026-11' (keeps it apart from the
    October 2026 KF-0xx buffer recordings in the paper)."""
    return f"NS1 pilot {date[:7]}" if date else ""


def _fmt(v: float) -> str:
    if v != v:
        return ""
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def sheet_rows(video_name: str, slots: list[str], base: dict) -> tuple[list[dict], list[str]]:
    """samples_to_fill rows for the detected slots of one video, filled from its name, and a list of
    remarks (things not parsed or not matching the detected cassettes)."""
    parsed = parse_logbook_name(video_name)
    remarks = list(parsed["problems"])
    rows = []
    for slot in slots:
        row = dict(base, slot=slot, status=parsed["status"], filled_from="")
        i = "ABC".index(slot) if slot in "ABC" else -1
        if parsed["strips"] and 0 <= i < len(parsed["strips"]) and not parsed["problems"]:
            v = parsed["values"][i] if i < len(parsed["values"]) else float("nan")
            row.update(strip=f"KF {parsed['strips'][i]:02d}", group=parsed["group"], value=_fmt(v),
                       unit=parsed["unit"] if v == v else "", filled_from=RULES)
        elif parsed["strips"] and not 0 <= i < len(parsed["strips"]):
            remarks.append(f"slot {slot} detected but the name lists only {len(parsed['strips'])} strip(s)")
        if parsed["notes"]:
            row["name_notes"] = "; ".join(parsed["notes"])
        rows.append(row)
    for j, strip in enumerate(parsed["strips"]):
        if "ABC"[j] not in slots:
            remarks.append(f"KF {strip:02d} (slot {'ABC'[j]}) is in the name but no cassette was detected in that slot; "
                           "check by eye that the detected cassettes are the strips assigned to them")
    return rows, remarks
