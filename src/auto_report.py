"""Calibration report for the November 2026 NS1 pilot recordings (exploratory, not pre-registered).

    write_report(rows, path, run_id)   rows = results.csv rows (auto_outputs.build_rows)

Writes calibration_report.md and PNG figures in figures/ next to it. Every number is given under
both grey rules: the main rule (frames that pass analyze_recording's 3 DN grey-reference
screening) and the all-frames secondary check (screening ignored, still grey-normalised).
Nothing here changes a value in results.csv; 20-min values and early detection are computed from
each cassette's trace.csv the same way as the reported time points. The October 2026 buffer blanks
(src/auto_october.py, saved traces only) join the November PBS + 1% BSA blanks in a pooled limit of
blank, which is the limit used for "lowest concentration above the blank", early detection and the
reader-vs-eye comparison.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import auto_logbook as lb
import auto_signals as sig

TPS = (4, 6, 7, 10, 15)
RULES = {"main": ("test_{m}min_dn", "control_{m}min_dn", "main rule (3 DN grey screening)"),
         "all": ("test_{m}min_dn_all_frames", "control_{m}min_dn_all_frames", "all frames (secondary check)")}
Z_LOB = 1.645
LOGBOOK = {lb.GROUP_PBS: 7, lb.GROUP_BSA: 10, lb.GROUP_PC: 13, lb.GROUP_NS1: 35}
ROUND2_LEVELS = [1, 50, 100, 200, 300, 500, 1e3, 2e3, 1e4, 5e4, 1e5, 2e5, 3e5, 5e5, 1e6]   # team's list, 21 Nov
PERSIST_S = 10.0
RUN9 = ("KF 56", "KF 57", "KF 58")        # sensitivity check only (chosen after seeing the data), never an exclusion
LOST = {lb.GROUP_BSA: ["KF 10", "KF 11", "KF 12", "KF 13"], lb.GROUP_PC: ["KF 27", "KF 28"]}   # team, 21 Nov
LOB_TPS = (4, 6, 7, 10, 15, 20)
PERSIST_MIN_FRAMES = 8
PHONE_LABEL = {"Apple": "iPhone 15 / New CAD", "OnePlus": "OnePlus Nord CE4 / Old CAD"}
# reference palette (validated: first three categorical slots, light surface)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
PHONE_COLOUR = {"iPhone 15 / New CAD": BLUE, "OnePlus Nord CE4 / Old CAD": ORANGE}
PHONE_MARKER = {"iPhone 15 / New CAD": "o", "OnePlus Nord CE4 / Old CAD": "s"}


# ------------------------------------------------------------------ data ---

def frame(rows: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(rows).copy()
    num = ["value", "start_s", "clearing_s", "valid_from_s", "valid_until_s", "video_length_s", "region_confidence",
           "rejected_frames", "sampled_frames", "control_box_offset_px", "test_box_offset_px",
           "position_along_pct", "position_across_pct"]
    for m in TPS:
        for rule in RULES.values():
            num += [rule[0].format(m=m), rule[1].format(m=m)]
    for c in num:
        d[c] = pd.to_numeric(d.get(c, pd.Series(index=d.index, dtype=float)), errors="coerce")
    d["strip_n"] = pd.to_numeric(d["strip"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    d["phone_setup"] = d["phone"].astype(str).map(lambda p: next((v for k, v in PHONE_LABEL.items() if k in p), p))
    d["used"] = d["included_in_calibration"].eq("yes")
    return d.sort_values(["strip_n", "slot"], na_position="last").reset_index(drop=True)


def col(rule: str, m: int, line: str = "test") -> str:
    return RULES[rule][0 if line == "test" else 1].format(m=m)


def _trace(row) -> pd.DataFrame | None:
    p = Path(str(row.get("analysis_dir", ""))) / "trace.csv"
    return pd.read_csv(p) if p.exists() else None


def value_at(row, minute: float, rule: str, trace: pd.DataFrame | None = None) -> float:
    """Test contrast at any minute, computed exactly like auto_signals.time_points."""
    tr = _trace(row) if trace is None else trace
    if tr is None:
        return math.nan
    lo, hi = 60.0 * minute - sig.TIME_POINT_HALF_S, 60.0 * minute + sig.TIME_POINT_HALF_S
    clearing = row.get("clearing_s", math.nan)
    vf = row.get("valid_from_s", math.nan)
    vu = row.get("valid_until_s", math.nan)
    vf = -math.inf if not np.isfinite(vf) else vf
    vu = math.inf if not np.isfinite(vu) else vu
    t_all = tr.t_seconds.to_numpy(float)
    if not (t_all.size and t_all[-1] >= hi and np.isfinite(clearing) and lo >= clearing and lo >= vf and hi <= vu):
        return math.nan
    use = tr if rule == "all" else sig.accepted_trace(tr)
    t = use.t_seconds.to_numpy(float)
    sel = (t >= lo) & (t <= hi)
    if sel.sum() < sig.MIN_POINT_FRAMES:
        return math.nan
    return float(use.test_contrast_dn.to_numpy(float)[sel].mean())


def early_detection(row, limit: float, rule: str) -> float:
    """Earliest time (s after start, after clearing, while the regions apply) from which the test
    contrast stays above `limit` for 10 s (at least 8 frames in the 10 s, every one above)."""
    if not np.isfinite(limit):
        return math.nan
    tr = _trace(row)
    if tr is None or not np.isfinite(row.get("clearing_s", math.nan)):
        return math.nan
    use = tr if rule == "all" else sig.accepted_trace(tr)
    t = use.t_seconds.to_numpy(float)
    y = use.test_contrast_dn.to_numpy(float)
    vf = row.get("valid_from_s", math.nan)
    vu = row.get("valid_until_s", math.nan)
    lo = max(row["clearing_s"], vf if np.isfinite(vf) else -math.inf)
    hi = vu if np.isfinite(vu) else math.inf
    keep = (t >= lo) & (t <= hi) & np.isfinite(y)
    t, y = t[keep], y[keep]
    for i in range(t.size):
        w = (t >= t[i]) & (t <= t[i] + PERSIST_S)
        if t[i] + PERSIST_S > t[-1]:
            break
        if w.sum() >= PERSIST_MIN_FRAMES and (y[w] > limit).all():
            return float(t[i])
    return math.nan


def stats(values) -> tuple[int, float, float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    n = v.size
    mean = float(v.mean()) if n else math.nan
    sd = float(v.std(ddof=1)) if n >= 2 else math.nan
    lob = mean + Z_LOB * sd if n >= 3 else math.nan
    return n, mean, sd, lob


def f1(x, d=1) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def who(r) -> str:
    """Strip number, or file and slot for cassettes without one."""
    st = r.get("strip") if hasattr(r, "get") else getattr(r, "strip", "")
    if isinstance(st, str) and st:
        return st
    return f"{str(r.get('current_file', '')).split('/')[-1]} {r.get('slot', '')}"


def conc_label(v: float) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"


def _md_table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# --------------------------------------------------------------- figures ---

def _style(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def _fig(w=7.0, h=4.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return plt, fig, ax


def fig_dose(d: pd.DataFrame, m: int, lob: float, path: Path, lob_label: str = "PBS + BSA, all frames") -> None:
    plt, fig, ax = _fig()
    ns1 = d[d.used & d.group.eq(lb.GROUP_NS1)]
    bsa = d[d.used & d.group.eq(lb.GROUP_BSA)]
    blank_x = 0.3
    for ph, colour in PHONE_COLOUR.items():
        mk = PHONE_MARKER[ph]
        for sub, xs in ((ns1[ns1.phone_setup.eq(ph)], None), (bsa[bsa.phone_setup.eq(ph)], blank_x)):
            x = sub.value.to_numpy(float) if xs is None else np.full(len(sub), xs)
            a, mn = sub[col("all", m)].to_numpy(float), sub[col("main", m)].to_numpy(float)
            ax.scatter(x, a, s=46, facecolors="none", edgecolors=colour, linewidths=1.5, marker=mk, zorder=3)
            ax.scatter(x, mn, s=46, color=colour, edgecolors=SURFACE, linewidths=1.0, marker=mk, zorder=4)
    if np.isfinite(lob):
        ax.axhline(lob, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
        ax.text(0.22, lob, f"LoB {lob:.1f} DN ({lob_label})", color=INK2, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ticks = [blank_x, 1, 10, 100, 1e3, 1e4, 1e5, 1e6]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["blank", "1", "10", "100", "1K", "10K", "100K", "1000K"])
    ax.set_xlim(0.2, 2.5e6)
    _style(ax, "recombinant NS1, nominal ng/mL (log scale)", f"test-line contrast at {m} min (DN)")
    ax.set_title(f"Test-line contrast vs NS1 concentration, {m} min after start", color=INK, fontsize=11, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=PHONE_MARKER[p], color=c, linestyle="", markersize=7, label=p) for p, c in PHONE_COLOUR.items()]
    handles += [Line2D([], [], marker="o", color=INK2, linestyle="", markersize=7, label="filled: main rule"),
                Line2D([], [], marker="o", markerfacecolor="none", color=INK2, linestyle="", markersize=7,
                       label="hollow: all frames (secondary)")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_blanks(d: pd.DataFrame, path: Path) -> None:
    plt, fig, ax = _fig()
    groups = [(lb.GROUP_PBS, BLUE, -0.18), (lb.GROUP_BSA, ORANGE, 0.18)]
    for gname, colour, dx in groups:
        sub = d[d.used & d.group.eq(gname)]
        for i, m in enumerate(TPS):
            a, mn = sub[col("all", m)].to_numpy(float), sub[col("main", m)].to_numpy(float)
            x = np.full(len(sub), i + dx)
            ax.scatter(x, a, s=46, facecolors="none", edgecolors=colour, linewidths=1.5, zorder=3)
            ax.scatter(x, mn, s=46, color=colour, edgecolors=SURFACE, linewidths=1.0, zorder=4)
            for rule, ls in (("all", (0, (2, 2))), ("main", "-")):
                lob = stats(sub[col(rule, m)])[3]
                if np.isfinite(lob):
                    ax.plot([i + dx - 0.13, i + dx + 0.13], [lob, lob], color=colour, linewidth=2, linestyle=ls, zorder=5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(TPS)))
    ax.set_xticklabels([f"{m} min" for m in TPS])
    _style(ax, "time after start", "test-line contrast (DN)")
    ax.set_title("Blank cassettes: test-line contrast and limit of blank", color=INK, fontsize=11, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=c, linestyle="", markersize=7, label=g) for g, c, _ in groups]
    handles += [Line2D([], [], marker="o", color=INK2, linestyle="", markersize=7, label="filled: main rule"),
                Line2D([], [], marker="o", markerfacecolor="none", color=INK2, linestyle="", markersize=7,
                       label="hollow: all frames"),
                Line2D([], [], color=INK2, linewidth=2, linestyle=(0, (2, 2)), label="dash: LoB, all frames (n ≥ 3)")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_pc(d: pd.DataFrame, path: Path) -> None:
    plt, fig, ax = _fig()
    pc = d[d.used & d.group.eq(lb.GROUP_PC)]
    for ph, colour in PHONE_COLOUR.items():
        sub = pc[pc.phone_setup.eq(ph)]
        for m, mk in ((10, "^"), (15, PHONE_MARKER[ph])):
            ax.scatter(sub.value, sub[col("all", m)], s=46, facecolors="none", edgecolors=colour, linewidths=1.5,
                       marker=mk, zorder=3)
            ax.scatter(sub.value, sub[col("main", m)], s=46, color=colour, edgecolors=SURFACE, marker=mk, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1 in 2", "1 in 4", "1 in 8", "1 in 16", "1 in 32", "1 in 64"])
    _style(ax, "Oscar NS1 positive control dilution (relative units, log scale)", "test-line contrast (DN)")
    ax.set_title("Oscar NS1 positive control: test-line contrast vs dilution", color=INK, fontsize=11, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=c, linestyle="", markersize=7, label=p) for p, c in PHONE_COLOUR.items()]
    handles += [Line2D([], [], marker="^", color=INK2, linestyle="", markersize=7, label="triangle: 10 min"),
                Line2D([], [], marker="o", color=INK2, linestyle="", markersize=7, label="circle/square: 15 min"),
                Line2D([], [], marker="o", markerfacecolor="none", color=INK2, linestyle="", markersize=7,
                       label="hollow: all frames; filled: main")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_traces(d: pd.DataFrame, picks: list[tuple[str, str]], lob: float, path: Path,
               lob_label: str = "PBS + BSA, 15 min, all frames") -> None:
    plt, fig, ax = _fig(7.4, 4.4)
    colours = [BLUE, ORANGE, AQUA]
    ends = []
    for (strip, label), colour in zip(picks, colours + [MUTED]):
        row = d[d.strip.eq(strip)]
        if row.empty:
            continue
        row = row.iloc[0]
        tr = _trace(row)
        if tr is None:
            continue
        c = MUTED if label.startswith("blank") else colour
        t = tr.t_seconds.to_numpy(float) / 60.0
        y = tr.test_contrast_dn.rolling(5, center=True, min_periods=1).mean().to_numpy(float)
        ok = (t >= 0) & (t <= 22)
        ax.plot(t[ok], y[ok], color=c, linewidth=1.6, zorder=3)
        if np.isfinite(row.clearing_s):
            ax.axvline(row.clearing_s / 60.0, color=c, linewidth=0.8, linestyle=(0, (1, 2)), zorder=2)
        end = np.where(ok)[0][-1]
        ends.append([float(y[end]), float(t[end]), label])
        for m in TPS:
            v = row[col("main", m)]
            if np.isfinite(v):
                ax.scatter([m], [v], s=40, color=c, edgecolors=SURFACE, zorder=4)
    ends.sort()
    for i in range(1, len(ends)):          # keep end labels at least 5 DN apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5.0)
    for yv, tv, label in ends:
        ax.text(23.0, yv, label, color=INK2, fontsize=8, va="center")
    if np.isfinite(lob):
        ax.axhline(lob, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), xmax=0.83)
        ax.text(6, lob + 2.5, f"LoB {lob:.1f} DN ({lob_label})", color=INK2, fontsize=8)
    ax.set_xlim(-0.5, 28.5)
    _style(ax, "minutes after start", "test-line contrast (DN), 5-s mean, all frames")
    ax.set_title("Example traces (dotted: background cleared; dots: main-rule time points)", color=INK,
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _figure(lines: list, fn, *args, alt: str, name: str) -> None:
    """Draw one figure; if there is nothing to draw, say so instead of failing the report."""
    import matplotlib.pyplot as plt
    try:
        fn(*args)
        lines += [f"![{alt}](figures/{name})", ""]
    except (ValueError, KeyError, IndexError) as exc:
        plt.close("all")
        lines += [f"(Figure {name} not drawn: {type(exc).__name__}, probably no values yet.)", ""]


# ---------------------------------------------------------------- report ---

EXPOSURE_NOTE = (
    "Check of 20 Nov 2026 (`scripts/checks/exposure_*.py`, 38 videos). The steps are **local lighting at each "
    "cassette, not the iPhone's automatic exposure**. On 17 iPhone cassettes the grey reference brightens by a "
    "median +2.9 DN (+1.3%) within 60 s of that cassette's own start (median 35 s, IQR 28–48 s). At that moment "
    "other white plastic away from the cassettes changes by +0.45%, mid tones by +0.23%, the dark holder by "
    "−0.38% and the whole frame by +0.19%, so the frame as a whole does not brighten. In 9 two-cassette videos "
    "the A and B steps happen at different times, each following its own start (e.g. KF 41/42: A at 93 s, B at "
    "35 s; starts 65 s and 6 s). This fits a hand or pipette near the cassette at loading, not exposure. Two "
    "rare whole-frame events were seen (KF 01/02 at about 786 s, whole frame +31%; KF 38/39 at 750 s, −2.7%). "
    "In KF 06, KF 47 and KF 61 the first frame itself is 2–6 DN off, and the grey is steady after it; because "
    "screening compares with the first frame, this rejects 78–99.9% of their frames. Four OnePlus cassettes "
    "(KF 23, 30, 53, 56) drift 3–5 DN darker over the recording. The main rule was kept as decided; the "
    "all-frames values show what screening removes.")


def blank_values(d: pd.DataFrame, october: list[dict] | None) -> dict:
    """{(series, rule, minute): [values]} for the PBS + 1% BSA blanks; series 'Nov', 'Oct', 'pooled'."""
    out = {}
    bsa = d[d.used & d.group.eq(lb.GROUP_BSA)]
    oc = pd.DataFrame(october or [])
    for rule in ("main", "all"):
        for m in LOB_TPS:
            if m in TPS:
                nov = list(bsa[col(rule, m)].to_numpy(float))
            else:
                nov = [value_at(s, m, rule) for _, s in bsa.iterrows()]
            key = f"test_{m}min_dn" + ("_all_frames" if rule == "all" else "")
            octv = list(pd.to_numeric(oc[key], errors="coerce").to_numpy(float)) if len(oc) else []
            out[("Nov", rule, m)] = nov
            out[("Oct", rule, m)] = octv
            out[("pooled", rule, m)] = nov + octv
    return out


def eye_call(v) -> str:
    """'line', 'no line' or '' from a filled eye_15min / eye_20min cell."""
    e = str(v or "").strip().lower()
    if e in ("no line", "none", "no", "negative", "-"):
        return "no line"
    if e in ("line", "faint", "visible", "yes", "positive", "+"):
        return "line"
    return ""


def reader_vs_eye(d: pd.DataFrame, lob_p: dict) -> pd.DataFrame:
    """Usable NS1 cassettes with an eye read: reader value and call at 15 and 20 min, both rules."""
    ns1 = d[d.used & d.group.eq(lb.GROUP_NS1)]
    out = []
    for _, s in ns1.iterrows():
        r = {"strip": s.strip, "value": s.value, "eye_15": eye_call(s.get("eye_15min")),
             "eye_20": eye_call(s.get("eye_20min"))}
        if not (r["eye_15"] or r["eye_20"]):
            continue
        for rule in ("main", "all"):
            for m in (15, 20):
                v = s[col(rule, m)] if m in TPS else value_at(s, m, rule)
                lob = lob_p.get((rule, m), math.nan)
                r[f"dn_{rule}_{m}"] = v if np.isfinite(v) else math.nan
                r[f"call_{rule}_{m}"] = ("–" if not (np.isfinite(v) and np.isfinite(lob))
                                         else ("line" if v > lob else "no line"))
        out.append(r)
    return pd.DataFrame(out)


def _p(p: float) -> str:
    return "p –" if not np.isfinite(p) else ("p < 0.001" if p < 0.001 else f"p = {p:.3f}")


def _cv(folder: Path) -> dict | None:
    import json
    p = folder / "cv_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def model_v2_section(base: Path) -> list[str]:
    """Short summary of the leave-one-video-out test (full write-up: MODEL_V2_RESULTS.md)."""
    runs = [("NS1 constants (current)", _cv(base / "ns1_lebani")),
            ("placeholder constants (first run, 21 Nov)", _cv(base)),
            ("NS1 constants, without run 9 (sensitivity)", _cv(base / "ns1_lebani_without_run9"))]
    if runs[0][1] is None:
        return []
    L = ["## 12. Model v2: 15-min forecast from the first 4 or 6 minutes", "",
         "Leave-one-video-out test against the early-prefix persistence baseline (all frames; full write-up in "
         "`MODEL_V2_RESULTS.md`, a copy is next to this report). Mean absolute error of the 15-min forecast "
         "(DN), coverage of the 90% interval, and the number of retest flags. Exploratory, not a diagnostic.", ""]
    rows = []
    for name, s in runs:
        if s is None:
            continue
        for cut in ("360s", "240s"):
            x = s.get(f"all_{cut}")
            if not x:
                continue
            rows.append([name, f"{int(cut[:-1]) // 60} min", f"{x['cassettes']} / {x['videos']}",
                         f"{x['v2']['n_forecast']}", f1(x["v2"]["mae"]), f"{x['v2']['coverage']:.0%}", x["v2"]["retest"],
                         f1(x["baseline"]["mae"]), f"{x['baseline']['coverage']:.0%}", x["baseline"]["retest"],
                         f"{x['paired']['v2_better']}/{x['paired']['n']}, " + _p(x['paired'].get('wilcoxon_p', math.nan))])
    L += _md_table(["run", "cut-off", "cassettes / videos", "v2 forecasts", "v2 MAE", "v2 coverage", "v2 retests",
                    "baseline MAE", "baseline coverage", "baseline retests", "v2 closer (paired)"], rows)
    L += ["", "The NS1 constants (Lebani 2017 rate ranges, 38 kDa monomer) replaced placeholder bounds for the "
          "binding rate whose on/off rates were the hCG values of `src/priors.py`. The October blanks are not "
          "part of this test. Without run 9 is a sensitivity check chosen after seeing the data, not an exclusion.",
          ""]
    if (base.parent / "poster_figures").is_dir():
        L += ["Poster figures (300 dpi, from the same numbers): `poster_figures/` next to this report, drawn by "
              "`scripts/poster_figures.py`. The reader-vs-eye figure is drawn only once the eye reads are filled.", ""]
    return L


def write_report(rows: list[dict], path: Path, run_id: str, exposure_note: str | None = EXPOSURE_NOTE,
                 october: list[dict] | None = None, october_dropped: list[str] | None = None) -> None:
    from scipy import stats as st
    from scipy.optimize import curve_fit
    d = frame(rows)
    figdir = path.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    L = ["# Calibration report: NS1 pilot recordings, November 2026", "",
         f"Run `{run_id}`. **Exploratory pilot, not pre-registered.** One cassette per concentration (two for "
         "repeated levels), nominal concentrations (vial label only), one kit lot, phone and setup confounded. "
         "No number here is a diagnostic claim.", "",
         "Every number is given under two grey rules: **main** (only frames that pass `analyze_recording`'s "
         "3 DN grey-reference screening) and **all frames** (the same calculation with screening ignored; a labelled "
         "secondary check that never replaces the main value). *N* is always the number of cassettes. Test-line "
         "contrast is in grey levels (DN, 0–255), background minus line, so a darker line is a larger number. "
         "Time points are means over ±5 s around the minute after each cassette's own start.", ""]

    # ---- 1 counts
    L += ["## 1. Cassettes per group", ""]
    named = d[d.group.notna() & d.group.astype(str).ne("")]
    rows_c = []
    for g in (lb.GROUP_PBS, lb.GROUP_BSA, lb.GROUP_PC, lb.GROUP_NS1):
        s = d[d.group.eq(g)]
        u = s[s.used]
        any_main = u[[col("main", m) for m in TPS]].notna().any(axis=1).sum()
        any_all = u[[col("all", m) for m in TPS]].notna().any(axis=1).sum()
        lost = LOST.get(g, [])
        rows_c.append([g, LOGBOOK[g], f"{len(lost)} ({', '.join(lost)})" if lost else 0, len(s),
                       int(s.status.eq("discarded").sum()), len(u), int(any_main), int(any_all),
                       int(u[col("main", 15)].notna().sum()), int(u[col("all", 15)].notna().sum())])
    L += _md_table(["group", "logbook", "recording lost", "cassettes found", "discarded", "usable", "≥1 value (main)",
                    "≥1 value (all frames)", "15 min (main)", "15 min (all frames)"], rows_c)
    nostrip = d[~d.index.isin(named.index)]
    L += ["", f"Plus {len(nostrip)} cassette(s) in videos with no strip number (`YYY NOT OF USE`, `wasted`), "
          "discarded by the team. \"Usable\" means not excluded; a usable cassette can still lack a value at a "
          "time point (reasons in 1b).", ""]
    found = set(d.strip_n.dropna().astype(int))
    missing = [n for n in range(1, 66) if n not in found]
    lost_all = {int(s.split()[1]) for v in LOST.values() for s in v}
    L += [f"Strip numbers 1–65 with no analysed cassette: {', '.join(f'KF {n:02d}' for n in missing) or 'none'}. "
          f"Recording lost (team, 21 Nov): {', '.join(f'KF {n:02d}' for n in sorted(lost_all))}. "
          "KF 64 is named in `KF 63, 64 2K, 10K.MOV`, but only one cassette was detected in that video. "
          "KF 56 is 1,000,000 ng/mL (1000K), confirmed by the team on 21 Nov.", ""]
    if october:
        oc = pd.DataFrame(october)
        L += [f"Plus the **October 2026 buffer blanks** (series \"Oct 2026\", section 2): {len(oc)} cassettes from "
              f"saved traces (videos deleted 18 Nov), {int(pd.to_numeric(oc.test_15min_dn_all_frames, errors='coerce').notna().sum())} "
              "with a 15-min value. They count only in the blank limit.", ""]
    L += ["### 1a. Excluded cassettes and why", ""]
    ex = d[~d.used]
    L += _md_table(["strip", "file", "slot", "group", "reason"],
                   [[s.strip if isinstance(s.strip, str) else "–", str(s.current_file).split("/")[-1], s.slot,
                     s.group if isinstance(s.group, str) else "–", s.exclusion_reason] for s in ex.itertuples()])
    L += ["", "### 1b. Why usable cassettes have no value at 15 min", ""]
    why = d[d.used & d[col("main", 15)].isna()]
    reasons = {}
    for _, s in why.iterrows():
        reasons.setdefault(str(s.get("why_empty_15min") or "–"), []).append(
            f"{s.strip}" + ("*" if np.isfinite(s[col("all", 15)]) else ""))
    L += _md_table(["reason (main rule)", "N", "strips (* = has an all-frames value)"],
                   [[k, len(v), ", ".join(v)] for k, v in sorted(reasons.items(), key=lambda kv: -len(kv[1]))])
    L += ["", "\"After the cassette drifted\" applies the confirmed movement rule (regions are not moved to follow a "
          "drifting cassette; later time points are left empty). Most OnePlus single-cassette videos drift slowly "
          "after the first minutes, so they lose their later time points.", ""]

    # ---- 2 blanks
    L += ["## 2. Blanks: plain PBS and PBS + 1% BSA", "",
          "Limit of blank LoB = mean + 1.645 × SD of the blank cassettes (needs N ≥ 3; otherwise –). "
          "PBS + 1% BSA is the zero for recombinant NS1 (the antigen is diluted in it).", ""]
    lob_tab = {}
    for g in (lb.GROUP_PBS, lb.GROUP_BSA):
        sub = d[d.used & d.group.eq(g)]
        L += [f"### {g}", ""]
        trs = []
        for m in TPS:
            cells = [f"{m} min"]
            for rule in ("main", "all"):
                n, mean, sd, lob = stats(sub[col(rule, m)])
                lob_tab[(g, rule, m)] = lob
                cells += [n, f1(mean, 2), f1(sd, 2), f1(lob, 2)]
            trs.append(cells)
        L += _md_table(["time", "N main", "mean", "SD", "LoB", "N all", "mean", "SD", "LoB"], trs)
        L += ["", "Per phone / setup (all frames; the main rule has too few values to split):", ""]
        pr = []
        for ph, s2 in sub.groupby("phone_setup"):
            cells = [ph]
            for m in TPS:
                n, mean, sd, _ = stats(s2[col("all", m)])
                cells.append(f"{f1(mean, 2)} ± {f1(sd, 2)} (N {n})")
            pr.append(cells)
        L += _md_table(["phone / setup"] + [f"{m} min" for m in TPS], pr)
        L += ["", "Each blank cassette (DN; main / all frames):", ""]
        L += _md_table(["strip", "phone / setup", "picture orientation"] + [f"{m} min" for m in TPS],
                       [[s.strip, s.phone_setup, s.wells_point_in_picture or "–"]
                        + [f"{f1(s[col('main', m)], 2)} / {f1(s[col('all', m)], 2)}" for m in TPS]
                        for _, s in sub.iterrows()])
        L += [""]
    _figure(L, fig_blanks, d, figdir / "blank_spread.png", alt="Blank spread (November)", name="blank_spread.png")

    # ---- October blanks and the pooled limit
    oc = pd.DataFrame(october or [])
    if len(oc):
        L += ["### October 2026 buffer blanks (series \"Oct 2026\", from saved traces)", "",
              "The October videos were deleted on 18 Nov 2026; their `trace.csv` and `summary.json` were kept "
              "(`data/pilot_recordings/*/analysis/`). Times are counted from the application time of the 19 Nov "
              "corrections (`data/_recheck_apptime/`), and each value is computed exactly as for the November "
              "cassettes (clearing from the background region, ±5 s means after clearing, main rule and all "
              "frames; `src/auto_october.py`). The one difference: with no video, the movement check cannot be "
              "run. One value per cassette: "
              + ("; ".join(october_dropped or []) or "no duplicates") + ". They are treated as PBS + 1% BSA "
              "(the team's description); the saved metadata has no sample code.", ""]
        L += _md_table(["cassette", "same video as", "recording after application (s)", "cleared (min)"]
                       + [f"{m} min" for m in LOB_TPS],
                       [[r.strip, r.same_video_as or "–", f1(r.last_s_after_application, 0),
                         f1(r.clearing_s / 60.0) if np.isfinite(r.clearing_s) else "–"]
                        + [f"{f1(getattr(r, f'test_{m}min_dn'), 2)} / {f1(getattr(r, f'test_{m}min_dn_all_frames'), 2)}"
                           for m in LOB_TPS] for r in oc.itertuples()])
        short = oc[pd.to_numeric(oc.test_15min_dn_all_frames, errors="coerce").isna()]
        L += ["", "DN, main / all frames. Clips that cannot give a 15-min value (recording too short): "
              + "; ".join(f"{r.strip} ({f1(r.last_s_after_application, 0)} s after application)"
                          for r in short.itertuples()) + ". "
              + "No 20-min value: " + ", ".join(oc[pd.to_numeric(oc.test_20min_dn_all_frames, errors="coerce").isna()
                                                 & pd.to_numeric(oc.test_15min_dn_all_frames, errors="coerce").notna()]
                                              .strip) + " (recording ends before 20:05)." , ""]
    bv = blank_values(d, october)
    lob_p = {(rule, m): stats(bv[("pooled", rule, m)])[3] for rule in ("main", "all") for m in LOB_TPS}
    L += ["### Limit of blank: November, October and pooled (PBS + 1% BSA)", "",
          "LoB = mean + 1.645 × SD (N ≥ 3). The **pooled** limit (November + October) is the one used from here "
          "on: lowest concentration above the blank (3e), early detection (6) and reader vs eye (7).", ""]
    lt = []
    for m in LOB_TPS:
        for rule in ("main", "all"):
            cells = [f"{m} min", RULES[rule][2].split(" (")[0]]
            for series in ("Nov", "Oct", "pooled"):
                n, mean, sd, lob = stats(bv[(series, rule, m)])
                cells += [n, f"{f1(mean, 2)} ± {f1(sd, 2)}", f1(lob, 2)]
            lt.append(cells)
    L += _md_table(["time", "rule", "N Nov", "Nov mean ± SD", "LoB Nov", "N Oct", "Oct mean ± SD", "LoB Oct",
                    "N pooled", "pooled mean ± SD", "LoB pooled"], lt)
    if len(oc) and (oc.run == "KF-007").any():
        no7 = [v for v, s in zip(bv[("pooled", "all", 15)], [None] * len(bv[("Nov", "all", 15)]) + list(oc.run))
               if s != "KF-007"]
        L += ["", f"Oct KF-007's test region reads {f1(float(oc.loc[oc.run.eq('KF-007'), 'test_15min_dn_all_frames'].iloc[0]), 1)} DN "
              "at 15 min (lighter than the membrane background; noted in the 19 Nov corrections). It is kept, as "
              f"the team decided for the paper. Without it the pooled 15-min LoB (all frames) would be "
              f"{f1(stats(no7)[3], 2)} DN (sensitivity number only)."]
    L += [""]
    lob15 = lob_p[("all", 15)]
    lob_main = {m: lob_p[("main", m)] for m in TPS}
    lob_all = {m: lob_p[("all", m)] for m in TPS}

    # ---- 3 NS1
    ns1 = d[d.used & d.group.eq(lb.GROUP_NS1)].copy()
    L += ["## 3. Recombinant NS1 (pentavalent, in PBS + 1% BSA)", "",
          "### 3a. Spearman rank correlation of test contrast with log10 concentration", ""]
    tr_rows = []
    for m in TPS:
        cells = [f"{m} min"]
        for rule in ("main", "all"):
            s = ns1[[col(rule, m), "value"]].dropna()
            if len(s) >= 3:
                rho = st.spearmanr(np.log10(s.value), s[col(rule, m)]).statistic
                cells += [len(s), f1(rho, 2)]
            else:
                cells += [len(s), "–"]
        tr_rows.append(cells)
    L += _md_table(["time", "N main", "rho main", "N all frames", "rho all frames"], tr_rows)
    sens = []
    no9 = ns1[~ns1.strip.isin(RUN9)]
    for m in TPS:
        cells = [f"{m} min"]
        for rule in ("main", "all"):
            for sub in (ns1, no9):
                s = sub[[col(rule, m), "value"]].dropna()
                rho = st.spearmanr(np.log10(s.value), s[col(rule, m)]).statistic if len(s) >= 3 else math.nan
                cells += [len(s), f1(rho, 2)]
        sens.append(cells)
    in9 = ", ".join(f"{s} ({conc_label(v)})" for s, v in ns1[ns1.strip.isin(RUN9)][["strip", "value"]].itertuples(index=False))
    L += ["", "**Sensitivity check, not an exclusion: without run 9 (KF 56, 57, 58).** Chosen after seeing the "
          "data: pipette tips were reused (rinsed) on 20 Nov, and KF 57 and KF 58 read far above other "
          "cassettes at similar levels. Every other number in this report keeps run 9. "
          f"Run 9 cassettes among the usable NS1 cassettes: {in9 or 'none'}.", ""]
    L += _md_table(["time", "N main", "rho main", "N main without run 9", "rho main without run 9",
                    "N all", "rho all", "N all without run 9", "rho all without run 9"], sens)
    L += ["", "### 3b. Each NS1 cassette (test contrast, DN; main / all frames)", ""]
    L += _md_table(["strip", "ng/mL", "phone / setup"] + [f"{m} min" for m in TPS],
                   [[s.strip, conc_label(s.value), s.phone_setup]
                    + [f"{f1(s[col('main', m)])} / {f1(s[col('all', m)])}" for m in TPS] for _, s in ns1.iterrows()])
    inv = []
    for sha, s2 in d[d.used & d.group.eq(lb.GROUP_NS1)].groupby("video_sha256"):
        if len(s2) != 2:
            continue
        a, b = s2.sort_values("slot").iloc[0], s2.sort_values("slot").iloc[1]
        va, vb = a[col("all", 15)], b[col("all", 15)]
        if np.isfinite(va) and np.isfinite(vb):
            lo_, hi_ = (a, b) if a.value < b.value else (b, a)
            diff = lo_[col("all", 15)] - hi_[col("all", 15)]
            inv.append(("darker" if diff > 3 else ("within 3 DN" if diff > -3 else "lighter"), f"{a.strip}/{b.strip}"))
    if inv:
        L += ["", f"Within the same video (two NS1 cassettes, both with a 15-min all-frames value), the lower "
              f"concentration gave a test line more than 3 DN darker than the higher one in "
              f"{sum(x == 'darker' for x, _ in inv)} of {len(inv)} videos "
              f"({', '.join(n for x, n in inv if x == 'darker') or 'none'}); within 3 DN in "
              f"{', '.join(n for x, n in inv if x == 'within 3 DN') or 'none'}. Reported as observed; strip identity is as "
              "named (strip order checked by the team, 21 Nov). Round 2 cassettes at low concentrations (e.g. KF 57 at 1 ng/mL, "
              "KF 58 at 50 ng/mL) read far darker than Round 1 cassettes at similar or higher concentrations."]
    L += [""]
    for m in (15, 10):
        _figure(L, fig_dose, d, m, lob_all[m], figdir / f"dose_response_{m}min.png",
                "pooled Nov + Oct PBS + BSA, all frames", alt=f"Dose response {m} min", name=f"dose_response_{m}min.png")

    L += ["### 3c. Four-parameter logistic fit (descriptive)", "",
          "Fitted only when at least 8 cassettes and 6 different concentrations have a value. "
          "y = d + (a − d) / (1 + (x / c)^b), x in ng/mL. With one cassette per level and nominal concentrations "
          "this is a description of these points, not a calibration curve.", ""]
    def fourpl(x, a, b, c, dd):
        return dd + (a - dd) / (1.0 + (x / c) ** b)
    fit_rows = []
    bound_note = False
    for m in (15, 10):
        for rule in ("main", "all"):
            s = ns1[[col(rule, m), "value"]].dropna()
            if len(s) < 8 or s.value.nunique() < 6:
                fit_rows.append([f"{m} min", RULES[rule][2], len(s), "too few points", "", "", "", ""])
                continue
            x, y = s.value.to_numpy(float), s[col(rule, m)].to_numpy(float)
            try:
                p, _ = curve_fit(fourpl, x, y, p0=[min(y), 1.0, float(np.median(x)), max(y)],
                                 bounds=([-20, 0.2, 0.1, 0], [20, 5, 1e7, 150]), maxfev=20000)
                res = y - fourpl(x, *p)
                r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
                at_bound = p[1] >= 4.99 or p[1] <= 0.21
                fit_rows.append([f"{m} min", RULES[rule][2], len(s), f1(p[0]), f1(p[1], 2) + (" (at bound)" if at_bound else ""),
                                 f"{p[2]:.3g} ng/mL", f1(p[3]), f1(r2, 2)])
                if at_bound:
                    bound_note = True
            except (RuntimeError, ValueError) as exc:
                fit_rows.append([f"{m} min", RULES[rule][2], len(s), f"fit failed ({type(exc).__name__})", "", "", "", ""])
    L += _md_table(["time", "rule", "N", "a (low end, DN)", "b (slope)", "c (mid-point)", "d (top, DN)", "R²"], fit_rows)
    if bound_note:
        L += ["", "A slope at its bound (allowed 0.2–5) means the points look more like a step than a smooth curve; "
              "the fitted parameters are then not reliable, and R² mostly reflects low vs high groups."]

    L += ["", "### 3d. Hook (high-dose) check", ""]
    for m in (15, 10):
        for rule in ("main", "all"):
            s = ns1[[col(rule, m), "value", "strip"]].dropna().sort_values("value")
            if len(s) < 3:
                L.append(f"- {m} min, {RULES[rule][2]}: too few values.")
                continue
            top = s.loc[s[col(rule, m)].idxmax()]
            above = s[s.value > top.value]
            txt = ", ".join(f"{conc_label(r.value)} {f1(r[col(rule, m)])}" for _, r in above.iterrows()) or "none"
            L.append(f"- {m} min, {RULES[rule][2]}: highest contrast {f1(top[col(rule, m)])} DN at "
                     f"{conc_label(top.value)} ng/mL ({top.strip}); higher concentrations with a value: {txt}. "
                     f"Highest concentration with any value: {conc_label(s.value.max())} ng/mL.")
    top_v = ns1[[col("all", m) for m in (10, 15)]].notna().any(axis=1)
    top_c = ns1[top_v].value.max() if top_v.any() else math.nan
    lost = d[d.group.eq(lb.GROUP_NS1) & (d.value > top_c)]
    L += ["", f"No NS1 cassette above {conc_label(top_c)} ng/mL has a value at 10 or 15 min under either rule: "
          + "; ".join(f"{r.strip} {conc_label(r.value)} ({r.exclusion_reason or r.why_empty_15min or '–'})"
                      for _, r in lost.iterrows())
          + f". A hook above {conc_label(top_c)} ng/mL therefore cannot be checked. A single low point below that "
          "is not a hook pattern on its own.", ""]

    L += ["### 3e. Lowest concentration above the blank limit (single cassettes, descriptive)", ""]
    low_rows = []
    for m in TPS:
        for rule, lobs in (("main", lob_main), ("all", lob_all)):
            lob = lobs[m]
            s = ns1[[col(rule, m), "value", "strip"]].dropna()
            if not np.isfinite(lob):
                low_rows.append([f"{m} min", RULES[rule][2], "–", len(s), "LoB not computable (pooled N < 3)", ""])
                continue
            above = s[s[col(rule, m)] > lob]
            below = s[s[col(rule, m)] <= lob]
            low_rows.append([f"{m} min", RULES[rule][2], f1(lob, 2), len(s),
                             (f"{conc_label(above.value.min())} ng/mL ({above.loc[above.value.idxmin(), 'strip']})"
                              if len(above) else "none above"),
                             ", ".join(f"{r.strip} ({conc_label(r.value)})" for r in below.itertuples()) or "none"])
    L += _md_table(["time", "rule", "LoB (pooled PBS + BSA)", "N", "lowest above LoB", "at or below LoB"], low_rows)
    for rule, lim, name in (("main", lob_main, "main rule"), ("all", lob_all, "all frames")):
        s15 = ns1[[col(rule, 15), "value", "strip"]].dropna()
        s15 = s15[s15[col(rule, 15)] > lim[15]] if np.isfinite(lim[15]) else s15.iloc[0:0]
        if len(s15) and s15.loc[s15.value.idxmin(), "strip"] in RUN9:
            rest = s15[~s15.strip.isin(RUN9)]
            L += ["", f"At 15 min ({name}) the lowest level above the limit is a run 9 cassette "
                  f"({s15.loc[s15.value.idxmin(), 'strip']}). Sensitivity check without run 9: "
                  + (f"{conc_label(rest.value.min())} ng/mL ({rest.loc[rest.value.idxmin(), 'strip']})."
                     if len(rest) else "none above.")]
    L += ["", "Limit: the pooled November + October PBS + 1% BSA limit for that time and rule (section 2). With one "
          "cassette per level, a single cassette above or below the limit cannot be separated from "
          "cassette-to-cassette or phone/setup differences.", ""]

    L += ["### 3f. T/C ratio (secondary)", ""]
    tc_rows = []
    for m in TPS:
        cells = [f"{m} min"]
        for rule in ("main", "all"):
            s = ns1[[col(rule, m), col(rule, m, "control"), "value"]].dropna()
            s = s[s[col(rule, m, "control")] > 5]
            if len(s) >= 3:
                ratio = s[col(rule, m)] / s[col(rule, m, "control")]
                cells += [len(s), f1(st.spearmanr(np.log10(s.value), ratio).statistic, 2)]
            else:
                cells += [len(s), "–"]
        tc_rows.append(cells)
    L += _md_table(["time", "N main", "rho main", "N all", "rho all"], tc_rows)
    L += ["", "Ratio = test contrast / control contrast, only where the control contrast is above 5 DN.", ""]

    # ---- 4 round 2 repeats
    L += ["## 4. Repeated concentrations (Round 2)", ""]
    rep_rows, comparable = [], 0
    for v, s2 in ns1.groupby("value"):
        if len(s2) < 2:
            continue
        s2 = s2.sort_values("strip_n")
        a, b = s2.iloc[0], s2.iloc[1]
        for rule in ("main", "all"):
            cells = [conc_label(v), f"{a.strip} ({a.phone_setup.split(' /')[0]})", f"{b.strip} ({b.phone_setup.split(' /')[0]})",
                     RULES[rule][2].split(" (")[0]]
            any_both = False
            for m in TPS:
                va, vb = a[col(rule, m)], b[col(rule, m)]
                both = np.isfinite(va) and np.isfinite(vb)
                any_both |= both
                cells.append(f"{f1(va)} / {f1(vb)}" + (f" (Δ {vb - va:+.1f})" if both else ""))
            comparable += int(any_both and rule == "all")
            rep_rows.append(cells)
    L += ["Both cassettes of each repeated level (first / repeat, DN):", ""]
    L += _md_table(["ng/mL", "first", "repeat", "rule"] + [f"{m} min" for m in TPS], rep_rows)
    allns1 = d[d.group.eq(lb.GROUP_NS1)]
    counts = allns1.groupby("value").strip.apply(list)
    single = [conc_label(v) for v in ROUND2_LEVELS if len(counts.get(v, [])) < 2]
    extra = [conc_label(v) for v, s in counts.items() if len(s) >= 2 and v not in ROUND2_LEVELS]
    L += ["", f"Levels on the team's Round 2 list with fewer than two analysed cassettes: {', '.join(single)}. "
          f"Levels with two cassettes that are not on the list: {', '.join(extra) or 'none'}. "
          f"10K has KF 31 only: KF 64 is named but was not detected. Pairs with a value in both cassettes at any "
          f"time point: {comparable}. Most pairs lose one member to drift, screening or a short video, so how "
          "closely the repeats agree cannot be judged from these recordings.", ""]

    # ---- 5 positive control
    pc = d[d.used & d.group.eq(lb.GROUP_PC)]
    L += ["## 5. Oscar NS1 positive control (relative units, never ng/mL)", ""]
    L += _md_table(["strip", "dilution", "phone / setup"] + [f"{m} min" for m in TPS],
                   [[s.strip, f"1 in {s.value:g}", s.phone_setup]
                    + [f"{f1(s[col('main', m)])} / {f1(s[col('all', m)])}" for m in TPS] for _, s in pc.iterrows()])
    pcr = []
    for m in TPS:
        cells = [f"{m} min"]
        for rule in ("main", "all"):
            s = pc[[col(rule, m), "value"]].dropna()
            cells += [len(s), f1(st.spearmanr(np.log2(s.value), s[col(rule, m)]).statistic, 2) if len(s) >= 3 else "–"]
        pcr.append(cells)
    L += ["", "Spearman rho of contrast with log2 dilution factor (expected negative):", ""]
    L += _md_table(["time", "N main", "rho main", "N all", "rho all"], pcr)
    L += [""]
    _figure(L, fig_pc, d, figdir / "positive_control.png", alt="Oscar NS1 positive control", name="positive_control.png")

    # ---- 6 early detection
    L += ["## 6. Early detection", "",
          f"Earliest time after the background clears (and while the regions apply) from which the test "
          f"contrast stays above the blank limit for {PERSIST_S:.0f} s (at least {PERSIST_MIN_FRAMES} frames, "
          f"every one above). Limit: the pooled November + October PBS + 1% BSA LoB at 15 min for the same rule: "
          f"{f1(lob_p[('main', 15)], 2)} DN (main, N {stats(bv[('pooled', 'main', 15)])[0]}) and "
          f"{f1(lob_p[('all', 15)], 2)} DN (all frames, N {stats(bv[('pooled', 'all', 15)])[0]}).", ""]
    ed_rows = []
    for _, s in d[d.used & d.group.isin([lb.GROUP_NS1, lb.GROUP_PC])].iterrows():
        em, ea = early_detection(s, lob_p[("main", 15)], "main"), early_detection(s, lob_p[("all", 15)], "all")
        ed_rows.append([s.strip, s.group, conc_label(s.value) if s.group == lb.GROUP_NS1 else f"1 in {s.value:g}",
                        s.phone_setup, f1(s.clearing_s / 60.0, 1) if np.isfinite(s.clearing_s) else "–",
                        f1(em / 60.0, 1) if np.isfinite(em) else "never", f1(ea / 60.0, 1) if np.isfinite(ea) else "never"])
    L += _md_table(["strip", "group", "level", "phone / setup", "cleared (min)", "detected, main (min)",
                    "detected, all frames (min)"], ed_rows)
    L += ["", "\"Never\" includes cassettes whose usable period ends early (drift, short video) and cassettes that "
          "stay below the limit. Detection cannot be earlier than clearing, which is 2–6 min for most cassettes.", ""]
    picks = [("KF 09", "blank KF 09"), ("KF 35", "2 ng/mL KF 35"), ("KF 59", "100 ng/mL KF 59"),
             ("KF 52", "100K ng/mL KF 52")]
    _figure(L, fig_traces, d, [p for p in picks if p[0] != "KF 09"] + [picks[0]], lob15, figdir / "example_traces.png",
            "pooled PBS + BSA, 15 min, all frames", alt="Example traces", name="example_traces.png")

    # ---- 7 reader vs eye
    L += ["## 7. Reader vs eye", ""]
    rve = reader_vs_eye(d, lob_p)
    if rve.empty:
        L += ["Not filled yet: `eye_15min` and `eye_20min` in `samples_to_fill.csv` are empty. The team's blinded "
              "reader recorded which NS1 cassettes showed no test line at 15 and 20 min; once those strip lists "
              "are entered (`scripts/fill_eye_reads.py`), this section compares them with the reader's call "
              "(test contrast above the pooled PBS + BSA limit of blank, section 2) at 15 and 20 min. The "
              "reader's 20-min value is computed from trace.csv exactly like the other time points.", ""]
    else:
        L += ["Eye: the team's blinded reader (\"no line\" for the listed strips, a visible line on every other NS1 "
              "cassette). Reader: test contrast above the pooled PBS + 1% BSA limit of blank for the same time and "
              "rule (section 2) = line. \"–\" = no reader value at that time (reasons in section 1b).", ""]
        summ = []
        for m in (15, 20):
            for rule in ("main", "all"):
                k = f"{rule}_{m}"
                neg = rve[rve[f"eye_{m}"].eq("no line")]
                pos = rve[rve[f"eye_{m}"].eq("line")]
                negv, posv = neg[neg[f"dn_{k}"].notna()], pos[pos[f"dn_{k}"].notna()]
                above = negv[negv[f"call_{k}"].eq("line")]
                below = posv[posv[f"call_{k}"].eq("no line")]
                summ.append([f"{m} min", RULES[rule][2].split(" (")[0], f1(lob_p[(rule, m)], 2),
                             f"{len(neg)} ({len(negv)} with a value)",
                             f"{len(above)}: " + (", ".join(f"{r.strip} {r[f'dn_{k}']:.1f} DN" for _, r in above.iterrows()) or "none"),
                             f"{len(pos)} ({len(posv)} with a value)",
                             f"{len(below)}: " + (", ".join(f"{r.strip} {r[f'dn_{k}']:.1f} DN" for _, r in below.iterrows()) or "none")])
        L += _md_table(["time", "rule", "pooled LoB (DN)", "eye: no line", "of those, reader above LoB",
                        "eye: line", "of those, reader at or below LoB"], summ)
        L += ["", "Each NS1 cassette (reader DN → call; main / all frames):", ""]
        L += _md_table(["strip", "ng/mL", "eye 15 min", "reader 15 min", "eye 20 min", "reader 20 min"],
                       [[r.strip, conc_label(r.value), r.eye_15 or "–",
                         " / ".join(f"{f1(r[f'dn_{ru}_15'])} → {r[f'call_{ru}_15']}" for ru in ("main", "all")),
                         r.eye_20 or "–",
                         " / ".join(f"{f1(r[f'dn_{ru}_20'])} → {r[f'call_{ru}_20']}" for ru in ("main", "all"))]
                        for _, r in rve.iterrows()])
        L += [""]

    # ---- 8 grey rules
    L += ["## 8. Main rule vs all frames", ""]
    gr = []
    for m in TPS:
        both = d[d.used & d[col("main", m)].notna() & d[col("all", m)].notna()]
        diff = (both[col("main", m)] - both[col("all", m)]).abs()
        gr.append([f"{m} min", int(d[d.used][col('main', m)].notna().sum()),
                   int(d[d.used][col('all', m)].notna().sum()), len(both),
                   f1(diff.max(), 2) if len(both) else "–", f1(diff.median(), 2) if len(both) else "–"])
    L += _md_table(["time", "N main", "N all frames", "N with both", "max |difference| (DN)", "median"], gr)
    L += ["", "Where both rules give a value they agree closely. The all-frames rule mainly adds values where "
          "screening removed too many frames.", ""]

    # ---- 9 orientation, position, boxes
    L += ["## 9. Orientation, position and boxes on their lines", ""]
    has = d[d.wells_point_in_picture.fillna("").ne("")]
    has = has.assign(who=[who(r) for _, r in has.iterrows()])
    tab = has.groupby(["phone_setup", "wells_point_in_picture"]).who.apply(lambda s: ", ".join(s)).reset_index()
    L += ["On its support every cassette sits the same way round (the holder's recess, or the dark wall on the "
          "mat, is on the downstream side), checked by eye on the frames (`orientation_checked.csv`). Differences "
          "in the picture come from how the phone was turned:", ""]
    L += _md_table(["phone / setup", "wells point (picture)", "N", "strips"],
                   [[r.phone_setup, r.wells_point_in_picture, len(r.who.split(", ")), r.who] for r in tab.itertuples()])
    usual = has.groupby("phone_setup").wells_point_in_picture.agg(lambda s: s.value_counts().idxmax())
    odd = has[has.apply(lambda r: r.wells_point_in_picture != usual[r.phone_setup], axis=1)]
    L += ["", f"{len(odd)} of {len(has)} cassettes with regions are turned differently in the picture from the usual "
          f"for their setup ({', '.join(odd.who)}). KF 65's video was read as \"wells up\" by the detector; that is a detector error (the "
          "cassette sits like the others) and its regions were not placed.", ""]
    off = has[has.offset_to_other_cassettes_pct.fillna("").astype(str).str.contains(r"\d")]
    shifted = []
    for r in off.itertuples():
        vals = [float(v) for v in str(r.offset_to_other_cassettes_pct).split(";")]
        if max(abs(v) for v in vals) >= 5:
            shifted.append(f"{r.who} {r.offset_to_other_cassettes_pct} %")
    one = has[has.offset_to_other_cassettes_pct.fillna("").astype(str).eq("")]
    med_along = one.groupby("phone_setup").position_along_pct.median()
    far = one[one.apply(lambda r: abs(r.position_along_pct - med_along[r.phone_setup]) >= 8
                        or abs(r.position_across_pct - one[one.phone_setup.eq(r.phone_setup)].position_across_pct.median()) >= 15,
                        axis=1)]
    L += [f"Shifted along the slot by ≥ 5% of the cassette length relative to the other cassette in the same "
          f"video: {len(shifted)} ({'; '.join(shifted) or 'none'}). Single cassettes sitting away from the usual "
          f"place in the picture (≥ 8% along or ≥ 15% across from the median for their setup): "
          f"{', '.join(far.who) or 'none'}. Position in the picture depends on where the phone "
          "was, so this is not proof that the cassette moved on its support.", ""]
    L += ["Blank cassettes by picture orientation (all frames, DN):", ""]
    bl = d[d.used & d.group.isin([lb.GROUP_PBS, lb.GROUP_BSA])]
    ob = []
    for (g, w), s in bl.groupby(["group", "wells_point_in_picture"]):
        cells = [g, w]
        for m in (10, 15):
            n, mean, sd, _ = stats(s[col("all", m)])
            cells.append(f"{f1(mean, 2)} ± {f1(sd, 2)} (N {n})")
        cells.append(", ".join(s.strip))
        ob.append(cells)
    L += _md_table(["group", "wells point", "10 min", "15 min", "strips"], ob)
    L += ["", "Orientation in the picture is confounded with phone and setup, and most blanks have no value; no "
          "orientation effect can be separated.", ""]
    L += ["Boxes on their lines (3 px tolerance; details and pictures in the check sheet):", ""]
    bx = []
    for label, c in (("control, where placed (last frames)", "end_control_box_check"),
                     ("test, where placed (last frames)", "end_test_box_check"),
                     ("control, as used (latest reported time point)", "control_box_check"),
                     ("test, as used (latest reported time point)", "test_box_check")):
        vc = d[c].fillna("not checked").map(lambda v: "off its line" if str(v).startswith("off its line") else v).value_counts()
        bx.append([label] + [int(vc.get(k, 0)) for k in ("on its line", "off its line", "no visible line here",
                                                          "not needed (no reported value)", "not checked")])
    L += _md_table(["box", "on its line", "off", "no visible line", "no value to check", "not checked"], bx)
    offs = d[d.test_box_check.fillna("").str.startswith("off")]
    L += ["", "Test boxes off their line at the time used: "
          + ("; ".join(f"{r.strip} {r.test_box_offset_px:+.1f} px" for r in offs.itertuples()) or "none")
          + ". Most of these have a measured C-to-T distance 4–5 px shorter than the fixed 81.9 px × scale. "
          "The box is 12 px wide, so it still covers most of the line, but the test contrast of these cassettes "
          "is likely underestimated (roughly 10–25% from the frames; `scripts/checks/box_offset_effect.py`). "
          "Kept at the fixed 81.9 px (team decision, 21 Nov); listed as a limitation in section 11.", ""]
    nol = d[d.end_control_box_check.fillna("").eq("no visible line here")]
    L += ["No visible control line under the box on the last frames: "
          + "; ".join(f"{who(r)} ({r.exclusion_reason or 'used'})" for _, r in nol.iterrows()) + ".", ""]

    # ---- 10 exposure
    if exposure_note:
        L += ["## 10. Grey-reference steps: phone exposure or local light?", "", exposure_note, ""]

    # ---- 11 limits
    L += ["## 11. Limits", "",
          "- Exploratory pilot. Not pre-registered; the NS1 pre-registration is still a draft and these recordings "
          "are not its study data.",
          "- One cassette per concentration (two for a few repeated levels), so no within-level spread and no "
          "limit of detection in the usual sense. \"Lowest above LoB\" is descriptive.",
          "- Concentrations are nominal (stock concentration from the vial label, serial dilution, no independent "
          "check). Recombinant pentavalent NS1 is not patient serum.",
          "- One kit lot (Oscar dengue NS1).",
          "- Phone and setup are fully confounded (all iPhone recordings on the New CAD holder, all OnePlus on the "
          "Old CAD mat), so phone and setup effects cannot be separated. Picture orientation is confounded with both.",
          f"- No 2-min point: {int(pd.to_numeric(d[d.used].test_2min_dn, errors='coerce').notna().sum())} usable "
          "cassettes have a 2-min value, because the background has not cleared by then.",
          f"- The pooled blank limit at 15 min rests on {stats(bv[('pooled', 'all', 15)])[0]} PBS + 1% BSA cassettes "
          f"(all frames; {stats(bv[('Nov', 'all', 15)])[0]} November, {stats(bv[('Oct', 'all', 15)])[0]} October) and "
          f"{stats(bv[('pooled', 'main', 15)])[0]} under the main rule; at 4 min there are too few blanks for a limit.",
          "- Many cassettes lose time points to slow drift (OnePlus) or grey-reference screening (iPhone); the "
          "movement and screening rules were fixed before these results and were not tuned.",
          "- Round 2 repeats were recorded on different phones/setups from Round 1 for most levels.",
          "- The automatic regions and starts were checked by eye on the pictures (check sheet); no cassette was "
          "marked by hand.",
          "- Test boxes off their line at the time used (kept at the fixed 81.9 px C-to-T distance, team decision): "
          + ("; ".join(f"{r.strip} ({r.test_box_offset_px:+.1f} px)" for r in offs.itertuples()) or "none")
          + ". Their test contrast is probably underestimated by roughly 10–25%.",
          "- Strip identity is as named (first strip = slot A); the team checked the strip order on 21 Nov.",
          "- The October 2026 blanks come from saved traces only (videos deleted 18 Nov): no movement check, "
          "and their blank type (PBS + 1% BSA) is the team's description, not in the saved metadata. "
          "Most October clips are too short for a 15-min value.",
          "- Run 9 (KF 56, 57, 58; tips reused and rinsed on 20 Nov) is kept in every number; section 3a and "
          "section 12 show the sensitivity check without it.", ""]

    # ---- 12 model v2
    L += model_v2_section(path.parent / "model_v2")
    path.write_text("\n".join(str(x) for x in L))
