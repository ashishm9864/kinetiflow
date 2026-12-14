#!/usr/bin/env python3
"""KinetiFlow poster figures, final labels: one style for every figure (read only).

    python scripts/poster_figures_final.py        # writes auto_batch_out/poster_figures_final/

Reads only what already exists:
  auto_batch_out/results.csv, each cassette's trace.csv, auto_batch_out/october_blanks.csv,
  auto_batch_out/model_v2/ns1_lebani/cv_predictions.csv and cv_summary.json,
  auto_batch_out/calibration_report.md (section 6, early-detection times),
  auto_batch_out/samples_to_fill.csv (eye reads, F9), and single frames of recordings/ (F8).
Changes no analysis code, result, recording or earlier figure.

F7 re-runs only the fit of each shown cassette's own leave-one-video-out fold: the fold's prior on
log k is saved in cv_predictions.csv, the frames come from scripts/model_v2_cv.py's own prefix
(frames up to 6 min, clearing re-detected from those frames), and the 15-min forecast has to equal
the saved one or the script stops. No frame after 6 min enters any fit.

Writes F1-F11 as PNG (300 dpi) and PDF, MANIFEST.md (data used, n, every number shown, anything
skipped and why) and contact_sheet.png. F9 needs eye reads (scripts/fill_eye_reads.py) and F11
needs ESP32/SHT40 logs; each is skipped, with the reason in the manifest, when its data do not exist.

Style: matplotlib, DejaVu Sans, black text on white, light grey y-grid only; navy #1F3A5F,
sky #4F93C4, gold #C2A46E, grey #9E9E9E for blanks, crimson #8E2433 for at most one highlight per
figure; axis labels 18 pt, ticks 15 pt, title 20 pt bold, legend 14 pt; blank limit 4.12 DN as a
dashed black line wherever test-line darkness is plotted; no captions or credits on the images.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_logbook as lb  # noqa: E402
import auto_report as rep  # noqa: E402

LOB = 4.12                        # pooled Nov + Oct PBS + 1% BSA blank limit, 15 min, all frames (DN)
NAVY, SKY, GOLD, GREY, CRIMSON = "#1F3A5F", "#4F93C4", "#C2A46E", "#9E9E9E", "#8E2433"
GRID, BAND, FADED = "#E3E3E3", "#ECECEC", "#D4D4D4"
FS_LABEL, FS_TICK, FS_TITLE, FS_LEGEND = 18, 15, 20, 14
SIZE = (7.3, 6.0)
NS1, PC, BSA = lb.GROUP_NS1, lb.GROUP_PC, lb.GROUP_BSA
RUN9 = tuple(rep.RUN9)
C15 = "test_15min_dn_all_frames"
CUTOFF_S = 360.0
SETUP = {"newcad": ("o", "holder"), "oldcad": ("s", "mat")}
LINEUP_NG = (0, 2, 5, 10, 30, 200, 300, 3000, 10000, 50000, 100000)
CROP_ALONG_PX, CROP_ACROSS_PX = 240, 64      # same crop for every cassette in F8 (native pixels)

MANIFEST: list[str] = []
plt = None


# Style

def _mpl():
    global plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": "black", "axes.labelcolor": "black",
        "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND, "legend.frameon": False, "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold", "axes.linewidth": 1.1, "xtick.major.width": 1.1, "ytick.major.width": 1.1,
        "axes.grid": False, "pdf.fonttype": 42, "lines.solid_capstyle": "round"})
    plt = _plt


def _style(ax, xlabel: str | None = None, ylabel: str | None = None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.9)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def _title(obj, text: str):
    if hasattr(obj, "suptitle"):
        obj.suptitle(text, x=0.01, ha="left", fontsize=FS_TITLE, fontweight="bold")
    else:
        obj.set_title(text, loc="left", fontsize=FS_TITLE, fontweight="bold", pad=12)


def _lob(ax, label: bool = True):
    ax.axhline(LOB, color="black", linestyle=(0, (5, 3)), linewidth=1.6, zorder=2,
               label=f"blank limit {LOB:.2f} DN" if label else None)


def _lob_handle():
    from matplotlib.lines import Line2D
    return Line2D([], [], color="black", linestyle=(0, (5, 3)), linewidth=1.6, label=f"blank limit {LOB:.2f} DN")


def _text_handle(label: str):
    from matplotlib.lines import Line2D
    return Line2D([], [], linestyle="", marker="", label=label)


def _gold_line():
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=3.8, foreground="#5C4A2A"), pe.Normal()]


def _save(fig, dest: Path, name: str) -> list[Path]:
    paths = [dest / f"{name}.png", dest / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


# Data

def _rel(p) -> str:
    p = Path(str(p))
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def load(out: Path) -> pd.DataFrame:
    rows = pd.read_csv(out / "results.csv", dtype=str, keep_default_na=False).to_dict("records")
    return rep.frame(rows)          # same typing and 'used' rule as calibration_report.md


def row(d: pd.DataFrame, strip: str) -> pd.Series:
    r = d[d.strip.eq(strip)]
    if len(r) != 1:
        raise SystemExit(f"{strip}: expected one row in results.csv, found {len(r)}")
    return r.iloc[0]


def trace(r) -> pd.DataFrame:
    p = Path(str(r["analysis_dir"]))
    return pd.read_csv((p if p.is_absolute() else ROOT / p) / "trace.csv")


def valid_mask(t: np.ndarray, r) -> np.ndarray:
    vf, vu = r.get("valid_from_s", math.nan), r.get("valid_until_s", math.nan)
    m = np.ones(t.size, bool)
    if np.isfinite(vf):
        m &= t >= vf
    if np.isfinite(vu):
        m &= t <= vu
    return m


def mean5(y: np.ndarray) -> np.ndarray:
    """5-s centred moving mean (traces are sampled at 1 Hz)."""
    return pd.Series(y).rolling(5, center=True, min_periods=1).mean().to_numpy(float)


def smoothed(r) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(t min, 5-s mean of every frame, valid mask, 5-s mean of the valid frames only)."""
    tr = trace(r)
    t = tr.t_seconds.to_numpy(float)
    y = tr.test_contrast_dn.to_numpy(float)
    ok = valid_mask(t, r)
    yv = np.full(y.size, np.nan)
    yv[ok] = mean5(y[ok])
    return t / 60.0, mean5(y), ok, yv


def conc(r, short: bool = False) -> str:
    if r["group"] == PC:
        return f"1:{int(r['value'])}"
    if r["group"] in (BSA, lb.GROUP_PBS) or r["value"] == 0:
        return "blank"
    v = float(r["value"])
    s = f"{v:,.0f}" if v >= 1 else f"{v:g}"
    return s if short else f"{s} ng/mL"


def kf(r) -> str:
    return str(r["strip"])


def setup_label(r_or_setup, phone: str | None = None) -> str:
    s = r_or_setup if isinstance(r_or_setup, str) else r_or_setup["setup"]
    ph = phone if phone is not None else ("iPhone 15" if s == "newcad" else "OnePlus Nord CE4")
    return f"{ph}, {SETUP[s][1]}"


def cassettes_24(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.used & d.group.isin([NS1, PC]) & d[C15].notna()].copy()


def blank_limit_check(d: pd.DataFrame, out: Path) -> tuple[int, float]:
    october = pd.read_csv(out / "october_blanks.csv").to_dict("records") if (out / "october_blanks.csv").exists() else []
    bv = rep.blank_values(d, october)
    n, _mean, _sd, lob = rep.stats(bv[("pooled", "all", 15)])
    return n, lob


def M(*lines: str):
    MANIFEST.extend(lines)


def fmt(x, nd=1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


# Figures

def f1_principle_traces(d, out, dest):
    picks = [("KF 52", NAVY), ("KF 48", SKY), ("KF 41", GOLD), ("KF 09", GREY)]
    fig, ax = plt.subplots(figsize=(10.9, 5.2), layout="constrained")
    ax.axvspan(15, 20, color=BAND, zorder=0, linewidth=0, label="kit reading window (15–20 min)")
    rows = []
    for strip, colour in picks:
        r = row(d, strip)
        t, _all, ok, yv = smoothed(r)
        sel = ok & (t >= 0) & (t <= 21)
        label = f"{conc(r)} ({kf(r)})" if r["group"] == NS1 else f"blank, PBS + 1% BSA ({kf(r)})"
        ax.plot(t[sel], yv[sel], color=colour, linewidth=2.6, label=label, zorder=3,
                path_effects=_gold_line() if colour == GOLD else None)
        rows.append([kf(r), conc(r), setup_label(r), fmt(r[C15], 2), fmt(r["valid_from_s"]), fmt(r["valid_until_s"]),
                     f"{t[sel][0]:.2f}–{t[sel][-1]:.2f}"])
    _lob(ax)
    ax.axvline(6, color="black", linestyle=":", linewidth=2.0, label="KinetiFlow forecast (6 min)", zorder=2)
    ax.set_xlim(0, 21)
    ax.set_xticks(range(0, 22, 3))
    _style(ax, "minutes since sample", "test-line darkness (DN)")
    _title(ax, "The test line over 20 minutes (n = 4 cassettes)")
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in lab if not x.startswith(("blank limit", "KinetiFlow forecast", "kit reading"))]
    order += [lab.index(x) for x in lab if x.startswith("blank limit")]
    order += [lab.index(x) for x in lab if x.startswith("KinetiFlow forecast")]
    order += [lab.index(x) for x in lab if x.startswith("kit reading")]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    paths = _save(fig, dest, "F1_principle_traces")
    M("## F1_principle_traces (10.9 x 5.2 in)", "",
      "- Data: `results.csv` rows and each cassette's `trace.csv` (test contrast, every frame, 1 Hz), "
      "5-s centred moving mean, only inside the cassette's valid window (regions apply), 0–21 min.",
      "- n = 4 cassettes. Legend: the four cassettes, blank limit 4.12 DN, dotted line at 6 min "
      "(model v2 forecast), shaded 15–20 min (kit reading window). Nothing else on the image.", "",
      *rep._md_table(["strip", "level", "phone, support", "15-min DN (all frames, results.csv)", "valid from (s)",
                      "valid until (s)", "plotted (min)"], rows), "")
    return paths


def f2_all_traces_grid(d, out, dest):
    s = cassettes_24(d)
    ns1 = s[s.group.eq(NS1)].sort_values(["value", "strip"])
    pc = s[s.group.eq(PC)].sort_values(["value", "strip"], ascending=[False, True])   # 1:32 ... 1:2
    order = pd.concat([ns1, pc])
    n = len(order)
    ncol = 6
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(22, 9), sharex=True, sharey=True, layout="constrained")
    axes = np.atleast_2d(axes)
    lo, hi = math.inf, -math.inf
    table = []
    for i, (_, r) in enumerate(order.iterrows()):
        ax = axes[i // ncol, i % ncol]
        t, yall, ok, yv = smoothed(r)
        sel = (t >= 0) & (t <= 21)
        colour = NAVY if r["group"] == NS1 else SKY
        ax.plot(t[sel], yall[sel], color=FADED, linewidth=1.6, zorder=2)
        ax.plot(t[sel & ok], yv[sel & ok], color=colour, linewidth=2.0, zorder=3)
        _lob(ax, label=False)
        lo, hi = min(lo, np.nanmin(yall[sel])), max(hi, np.nanmax(yall[sel]))
        title = f"{conc(r)} · {kf(r)}" + (" · run 9" if kf(r) in RUN9 else "")
        ax.set_title(title, fontsize=FS_TICK, fontweight="normal", loc="left", pad=4)
        _style(ax)
        table.append([i + 1, kf(r), conc(r), "NS1" if r["group"] == NS1 else "positive control", setup_label(r),
                      fmt(r[C15], 2), fmt(r["valid_from_s"]), fmt(r["valid_until_s"]),
                      "yes" if kf(r) in RUN9 else ""])
    for j in range(n, nrow * ncol):
        axes[j // ncol, j % ncol].axis("off")
    axes[0, 0].set_xlim(0, 21)
    axes[0, 0].set_xticks([0, 5, 10, 15, 20])
    pad = 0.06 * (hi - lo)
    axes[0, 0].set_ylim(math.floor((lo - pad) / 10) * 10, math.ceil((hi + pad) / 10) * 10)
    fig.supxlabel("minutes since sample", fontsize=FS_LABEL)
    fig.supylabel("test-line darkness (DN)", fontsize=FS_LABEL)
    _title(fig, f"Every cassette with a 15-min value (n = {n}: {len(ns1)} NS1, {len(pc)} positive control)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=NAVY, linewidth=2.4, label=f"recombinant NS1 (n = {len(ns1)})"),
               Line2D([], [], color=SKY, linewidth=2.4, label=f"Oscar NS1 positive control (n = {len(pc)})"),
               Line2D([], [], color=FADED, linewidth=2.4, label="outside the valid window (cassette moved)"),
               _lob_handle()]
    fig.legend(handles=handles, loc="outside upper right", ncol=2)
    paths = _save(fig, dest, "F2_all_traces_grid")
    late = []
    for _, r in order.iterrows():          # a sudden fall after 15 min (does not touch any reported value)
        t, yall, ok, yv = smoothed(r)
        after = (t > 15) & (t <= 21) & ok
        if after.sum() > 12:
            yy, tt = yv[after], t[after]
            drop = yy[10:] - yy[:-10]
            i = int(np.argmin(drop))
            if drop[i] < -10:
                late.append(f"{kf(r)} falls by {-drop[i]:.0f} DN within 10 s at {tt[i]:.1f} min "
                            f"(video time {float(r['start_s']) + 60 * tt[i]:.0f} s)")
    M("## F2_all_traces_grid (22 x 9 in)", "",
      f"- Data: every usable NS1 and Oscar NS1 positive-control cassette with a 15-min value under the all-frames "
      f"rule in `results.csv` (n = {n}: {len(ns1)} NS1 + {len(pc)} positive control; KF 36 has a value but is "
      "excluded from calibration, region detection unsure). Each panel: `trace.csv` test contrast, 5-s moving "
      "mean; coloured inside the cassette's valid window, light grey outside it (before a movement); dashed "
      "line = blank limit 4.12 DN. Shared axes, 0–21 min.",
      "- Order: NS1 by concentration (1 to 100,000 ng/mL), then the positive control from the most dilute "
      "(1:32) to the least (1:2). Panel titles: level · strip (· run 9 for KF 57, KF 58).",
      "- Seen in the traces, after 15 min only (no reported value is affected; the movement check did not "
      "flag it): " + ("; ".join(late) if late else "none") + ". The spike in the first minute is the dye front.",
      "",
      *rep._md_table(["panel", "strip", "level", "group", "phone, support", "15-min DN", "valid from (s)",
                      "valid until (s)", "run 9"], table), "")
    return paths


def f3_dose_response(d, out, dest):
    s = cassettes_24(d)
    ns1 = s[s.group.eq(NS1)]
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.log10(ns1.value.astype(float)), ns1[C15]).statistic)
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    from matplotlib.lines import Line2D
    handles = []
    for st in ("newcad", "oldcad"):
        sub = ns1[ns1.setup.eq(st)]
        if sub.empty:
            continue
        mk = SETUP[st][0]
        solid, hollow = sub[~sub.strip.isin(RUN9)], sub[sub.strip.isin(RUN9)]
        ax.scatter(solid.value, solid[C15], marker=mk, s=95, color=NAVY, edgecolors="white", linewidths=1.0, zorder=4)
        ax.scatter(hollow.value, hollow[C15], marker=mk, s=95, facecolors="white", edgecolors=NAVY, linewidths=2.0,
                   zorder=4)
        short = "iPhone 15, holder" if st == "newcad" else "OnePlus, mat"
        handles.append(Line2D([], [], marker=mk, color=NAVY, linestyle="", markersize=10,
                              label=f"{short} (n = {len(sub)})"))
    n9 = int(ns1.strip.isin(RUN9).sum())
    handles.append(Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=NAVY, markeredgewidth=2.0,
                          linestyle="", markersize=10, label=f"run 9, tips reused (n = {n9})"))
    nov = d[d.used & d.group.eq(BSA) & d[C15].notna()]
    octo = pd.read_csv(out / "october_blanks.csv")
    octo = octo[octo[C15].notna()]
    rng = np.random.default_rng(7)
    xn = 0.075 * 10 ** rng.uniform(-0.06, 0.06, len(nov))
    xo = 0.13 * 10 ** rng.uniform(-0.06, 0.06, len(octo))
    ax.scatter(xn, nov[C15], marker="D", s=70, color=GREY, edgecolors="black", linewidths=0.8, zorder=4)
    ax.scatter(xo, octo[C15], marker="^", s=85, color=GREY, edgecolors="black", linewidths=0.8, zorder=4)
    handles.append(Line2D([], [], marker="D", color=GREY, markeredgecolor="black", linestyle="", markersize=8,
                          label=f"blank, Nov (n = {len(nov)})"))
    handles.append(Line2D([], [], marker="^", color=GREY, markeredgecolor="black", linestyle="", markersize=10,
                          label=f"blank, Oct (n = {len(octo)})"))
    _lob(ax, label=False)
    handles += [_lob_handle(), _text_handle(f"Spearman ρ = {rho:.2f} (n = {len(ns1)})")]
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100, 1e3, 1e4, 1e5])
    ax.set_xticklabels(["blank", "1", "10", "100", "1K", "10K", "100K"])
    ax.minorticks_off()
    ax.set_xlim(0.05, 3e5)
    _style(ax, "recombinant NS1 (ng/mL, log scale)", "test-line darkness at 15 min (DN)")
    _title(ax, f"NS1 dose response at 15 min (n = {len(ns1)})")
    fig.legend(handles=handles, loc="outside lower center", ncol=2, columnspacing=1.4, handletextpad=0.4)
    paths = _save(fig, dest, "F3_dose_response_15min")
    rows = [[kf(r), conc(r), setup_label(r), fmt(r[C15], 2), "hollow" if kf(r) in RUN9 else ""]
            for _, r in ns1.sort_values("value").iterrows()]
    brow = [[kf(r), "Nov", setup_label(r), fmt(r[C15], 2)] for _, r in nov.iterrows()]
    brow += [[r["strip"], "Oct", "not recorded", fmt(r[C15], 2)] for _, r in octo.iterrows()]
    n_lob, lob_exact = blank_limit_check(d, out)
    M("## F3_dose_response_15min (7.3 x 6.0 in)", "",
      "- Data: 15-min test contrast, all frames (`results.csv` `test_15min_dn_all_frames`), usable NS1 "
      f"cassettes (n = {len(ns1)}). Marker shape = phone and support (circle iPhone 15 in the holder, square "
      "OnePlus Nord CE4 on the mat). Run 9 (KF 57, KF 58) hollow, kept in every number. PBS + 1% BSA blanks at "
      f"the left: November from `results.csv` (n = {len(nov)}, diamonds), October from `october_blanks.csv` "
      f"(n = {len(octo)}, triangles); their x positions are placed and jittered for display (no concentration). "
      "Plain PBS (KF 04, −0.83 DN) is not a PBS + BSA blank and is not shown.",
      f"- Numbers on the image: Spearman ρ = {rho:.2f} (log10 concentration vs DN, n = {len(ns1)}, run 9 "
      f"included; without run 9 it is 0.81, n = 15, report section 3a); blank limit {LOB:.2f} DN (recomputed "
      f"here from the same {n_lob} blanks: {lob_exact:.3f}); legend counts.", "",
      *rep._md_table(["strip", "ng/mL", "phone, support", "15-min DN", "run 9"], rows), "",
      *rep._md_table(["blank", "series", "phone, support", "15-min DN"], brow), "")
    return paths


def early_times(out: Path) -> dict:
    txt = (out / "calibration_report.md").read_text()
    sec = txt[txt.index("## 6. Early detection"):]
    sec = sec[:sec.index("\n## 7")]
    lines = [x for x in sec.splitlines() if x.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    res = {}
    for x in lines[2:]:
        cells = dict(zip(head, [c.strip() for c in x.strip("|").split("|")]))

        def num(v):
            return math.inf if v == "never" else (math.nan if v in ("–", "") else float(v))
        res[cells["strip"]] = {"cleared": num(cells["cleared (min)"]), "main": num(cells["detected, main (min)"]),
                               "all": num(cells["detected, all frames (min)"])}
    m = re.search(r"([\d.]+) DN \(all frames, N (\d+)\)", sec)
    return res, (float(m.group(1)), int(m.group(2))) if m else (math.nan, 0)


def _swarm(y: np.ndarray, width: float = 0.11, gap: float = 0.55) -> np.ndarray:
    """Small horizontal offsets so dots closer than `gap` min do not overlap (deterministic)."""
    xs = np.zeros(y.size)
    placed = []
    for i in np.argsort(y):
        for cand in (0, -1, 1, -2, 2, -3, 3):
            x = cand * width
            if all(abs(y[i] - yy) >= gap or abs(x - xx) >= width * 0.95 for xx, yy in placed):
                break
        xs[i] = x
        placed.append((x, y[i]))
    return xs


def f4_early_detection(d, out, dest):
    times, (lob_report, n_lob_report) = early_times(out)
    s = cassettes_24(d)
    s["t_all"] = [times.get(k, {}).get("all", math.nan) for k in s.strip]
    groups = [(f"NS1 ≥ 1,000\nng/mL", s[s.group.eq(NS1) & (s.value >= 1000)], NAVY),
              (f"NS1 {s[s.group.eq(NS1) & (s.value < 1000)].value.min():g}–"
               f"{s[s.group.eq(NS1) & (s.value < 1000)].value.max():g}\nng/mL", s[s.group.eq(NS1) & (s.value < 1000)],
               NAVY),
              ("Oscar NS1\npositive control", s[s.group.eq(PC)], SKY)]
    finite = s.t_all[np.isfinite(s.t_all)]
    top = math.ceil(max(20.0, finite.max()) + 1.5)
    never_y = top + 1.5
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    ax.axhspan(15, 20, color=BAND, zorder=0, linewidth=0)
    from matplotlib.lines import Line2D
    rows, med_rows = [], []
    for gi, (name, g, colour) in enumerate(groups):
        y = g.t_all.to_numpy(float)
        yplot = np.where(np.isinf(y), never_y, y)
        xs = gi + _swarm(yplot)
        hollow = g.strip.isin(RUN9).to_numpy()
        ax.scatter(xs[~hollow], yplot[~hollow], s=80, color=colour, edgecolors="white", linewidths=1.0, zorder=4)
        ax.scatter(xs[hollow], yplot[hollow], s=80, facecolors="white", edgecolors=colour, linewidths=2.0, zorder=4)
        med = float(np.median(y))   # 'never' counts as later than every time (np.inf)
        if np.isfinite(med):
            ax.plot([gi - 0.32, gi + 0.32], [med, med], color="black", linewidth=2.6, zorder=5)
        med_rows.append([name.replace("\n", " "), len(g), fmt(med), int(np.isinf(y).sum())])
        for (_, r), v in zip(g.iterrows(), y):
            rows.append([name.replace("\n", " "), kf(r), conc(r), setup_label(r),
                         "never" if np.isinf(v) else fmt(v), "hollow" if kf(r) in RUN9 else ""])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{name}\n(n = {len(g)})" for name, g, _ in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ticks = list(range(0, top + 1, 5))
    ax.set_yticks(ticks + [never_y])
    ax.set_yticklabels([str(t) for t in ticks] + ["never"])
    ax.set_ylim(0, never_y + 1.2)
    _style(ax, None, "minutes since sample")
    _title(ax, f"Time to detection (n = {len(s)} cassettes)")
    handles = [Line2D([], [], color="black", linewidth=2.6, label="median"),
               Line2D([], [], marker="s", color=BAND, linestyle="", markersize=14, label="kit window 15–20 min"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=NAVY, markeredgewidth=2.0,
                      linestyle="", markersize=9, label="run 9 (hollow)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.2, handletextpad=0.4)
    paths = _save(fig, dest, "F4_early_detection")
    # cross-check against the report's own function with the exact pooled limit
    n_lob, lob_exact = blank_limit_check(d, out)
    mism = []
    for _, r in s.iterrows():
        t = rep.early_detection(r.to_dict(), lob_exact, "all")
        tm = math.inf if not np.isfinite(t) else round(t / 60.0, 1)
        rv = times.get(kf(r), {}).get("all", math.nan)
        if not ((np.isinf(tm) and np.isinf(rv)) or (np.isfinite(tm) and np.isfinite(rv) and abs(tm - rv) < 0.051)):
            mism.append(f"{kf(r)}: report {rv}, recomputed {tm}")
    M("## F4_early_detection (7.3 x 6.0 in)", "",
      "- Data: `calibration_report.md` section 6, column \"detected, all frames (min)\": earliest minute after "
      "the sample from which the test contrast stays above the pooled blank limit for 10 s (at least 8 frames, "
      f"every one above), after clearing and while the regions apply. Limit used by the report: {lob_report:.2f} DN "
      f"(all frames, N {n_lob_report}). Same 24 cassettes as F2. Times recomputed here with "
      "`auto_report.early_detection` and the exact pooled limit: "
      + ("all 24 match." if not mism else "MISMATCH: " + "; ".join(mism)),
      "- Groups: NS1 ≥ 1,000 ng/mL; NS1 below 1,000 ng/mL; Oscar NS1 positive control. The request said "
      "\"NS1 5–300\", but two of the 24 cassettes are below 5 ng/mL (KF 57 at 1, KF 35 at 2), so that group is "
      "labelled with its real range (1–300) to keep one dot per cassette. \"never\" = not above the limit for "
      "10 s anywhere in the valid record; it is drawn in its own row and counts as later than every time in "
      "the median. Dots are spread sideways only to avoid overlap. Black bar = group median. Shaded 15–20 min "
      "= kit reading window.", "",
      *rep._md_table(["group", "n", "median (min)", "never"], med_rows), "",
      *rep._md_table(["group", "strip", "level", "phone, support", "minutes (all frames)", "run 9"], rows), "")
    return paths


def _cv(out: Path) -> tuple[pd.DataFrame, dict]:
    import json
    base = out / "model_v2" / "ns1_lebani"
    pr = pd.read_csv(base / "cv_predictions.csv")
    pr = pr[(pr.rule == "all") & (pr.cutoff_s == CUTOFF_S)].copy()
    summ = json.loads((base / "cv_summary.json").read_text())["all_360s"]
    return pr, summ


def f5_forecast_vs_actual(d, out, dest):
    pr, summ = _cv(out)
    both = pr[pr.v2_forecast_dn.notna() & pr.base_forecast_dn.notna()]
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharex=True, sharey=True, layout="constrained")
    lim = (-10, 95)
    from matplotlib.lines import Line2D
    rows = []
    stats = {}
    for ax, who, colour, mk, title in ((axes[0], "v2", NAVY, "o", "KinetiFlow model"),
                                       (axes[1], "base", SKY, "s", "Last value held")):
        x = both.target_dn.to_numpy(float)
        y = both[f"{who}_forecast_dn"].to_numpy(float)
        lo, hi = both[f"{who}_lo"].to_numpy(float), both[f"{who}_hi"].to_numpy(float)
        inside = (x >= lo) & (x <= hi)
        mae = float(np.mean(np.abs(y - x)))
        cov = float(inside.mean())
        stats[who] = (mae, cov, int((~inside).sum()))
        ax.plot(lim, lim, color="black", linewidth=1.2, linestyle=(0, (2, 2)), zorder=1)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=colour, elinewidth=1.4, alpha=0.45, zorder=2)
        ax.scatter(x[inside], y[inside], s=46, marker=mk, color=colour, edgecolors="white", linewidths=0.8, zorder=3)
        ax.scatter(x[~inside], y[~inside], s=58, marker=mk, color=CRIMSON, edgecolors="white", linewidths=0.8, zorder=4)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_title(title, loc="left", fontsize=FS_LABEL, fontweight="normal")
        _style(ax, "true 15-min value (DN)", "6-min forecast (DN)" if who == "v2" else None)
        handles = [Line2D([], [], marker=mk, color=colour, linestyle="", markersize=8, label=f"n = {len(x)}"),
                   _text_handle(f"MAE {mae:.1f} DN"), _text_handle(f"90% interval covers {cov:.0%}"),
                   Line2D([], [], marker=mk, color=CRIMSON, linestyle="", markersize=8,
                          label=f"outside interval ({int((~inside).sum())})"),
                   Line2D([], [], color="black", linewidth=1.2, linestyle=(0, (2, 2)), label="y = x")]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handletextpad=0.3,
                  borderaxespad=0.0, labelspacing=0.25, handlelength=1.4)
    _title(fig, f"6-min forecast vs true 15-min value (n = {len(both)})")
    paths = _save(fig, dest, "F5_forecast_vs_actual")
    for _, r in both.sort_values("target_dn").iterrows():
        rows.append([r.strip, fmt(r.target_dn, 2), fmt(r.v2_forecast_dn, 2), f"{r.v2_lo:.1f} to {r.v2_hi:.1f}",
                     fmt(r.base_forecast_dn, 2), f"{r.base_lo:.1f} to {r.base_hi:.1f}"])
    M("## F5_forecast_vs_actual (7.3 x 6.0 in)", "",
      "- Data: `model_v2/ns1_lebani/cv_predictions.csv`, all-frames rule, cut-off 360 s (6 min): every held-out "
      f"cassette with both a model v2 and a persistence forecast (n = {len(both)} of {summ['cassettes']} cassettes, "
      f"{summ['videos']} videos; leave one video out). Bars: split-conformal 90% intervals. Crimson = true value "
      "outside the cassette's own interval (the one highlight). Dashed line y = x. Axes −10 to 95 DN; no point is "
      "outside.",
      f"- Numbers on the image: model v2 MAE {stats['v2'][0]:.1f} DN, coverage {stats['v2'][1]:.0%}, "
      f"{stats['v2'][2]} outside; persistence MAE {stats['base'][0]:.1f} DN, coverage {stats['base'][1]:.0%}, "
      f"{stats['base'][2]} outside; n = {len(both)} in each panel. `cv_summary.json` says MAE "
      f"{summ['v2']['mae']:.2f} / {summ['baseline']['mae']:.2f} DN and coverage {summ['v2']['coverage']:.0%} / "
      f"{summ['baseline']['coverage']:.0%} (same).",
      "- The 25 are every calibration cassette with a 15-min value and a 6-min forecast, by group: "
      + ", ".join(f"{g} {n}" for g, n in both.group.value_counts().items())
      + " (blanks included, as in the cross-validation; KF 04 is plain PBS).", "",
      *rep._md_table(["strip", "true 15-min DN", "v2 forecast", "v2 90% interval", "persistence", "persistence 90% "
                      "interval"], rows), "")
    return paths


def f6_error_paired(d, out, dest):
    pr, summ = _cv(out)
    both = pr[pr.v2_forecast_dn.notna() & pr.base_forecast_dn.notna()].copy()
    both["ae_v2"] = (both.v2_forecast_dn - both.target_dn).abs()
    both["ae_base"] = (both.base_forecast_dn - both.target_dn).abs()
    closer = int((both.ae_v2 < both.ae_base).sum())
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    for _, r in both.iterrows():
        worse = r.ae_v2 > r.ae_base
        ax.plot([0, 1], [r.ae_base, r.ae_v2], color=CRIMSON if worse else "#BDBDBD", linewidth=1.8 if worse else 1.3,
                zorder=3 if worse else 2)
    ax.scatter(np.zeros(len(both)), both.ae_base, s=48, marker="s", color=SKY, edgecolors="white", linewidths=0.8,
               zorder=4)
    ax.scatter(np.ones(len(both)), both.ae_v2, s=52, marker="o", color=NAVY, edgecolors="white", linewidths=0.8,
               zorder=4)
    med_b, med_v = float(both.ae_base.median()), float(both.ae_v2.median())
    for x, m in ((0, med_b), (1, med_v)):
        ax.plot([x - 0.16, x + 0.16], [m, m], color="black", linewidth=3.0, zorder=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["last value held", "KinetiFlow model"], fontsize=FS_LABEL)
    ax.set_xlim(-0.45, 1.45)
    top = math.ceil(max(both.ae_base.max(), both.ae_v2.max()) / 5) * 5
    ax.set_ylim(0, top + 1)
    ax.set_yticks(range(0, top + 1, 5))
    _style(ax, None, "absolute error at 15 min (DN)")
    _title(ax, f"Error of the 6-min forecast (n = {len(both)})")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#BDBDBD", linewidth=1.6, label=f"KinetiFlow closer on {closer} of {len(both)}"),
               Line2D([], [], color=CRIMSON, linewidth=1.8, label=f"last value closer ({len(both) - closer})"),
               Line2D([], [], color="black", linewidth=3.0, label=f"median ({med_b:.1f} → {med_v:.1f} DN)")]
    ax.legend(handles=handles, loc="upper right")
    paths = _save(fig, dest, "F6_error_paired")
    rows = [[r.strip, fmt(r.ae_base, 2), fmt(r.ae_v2, 2), "persistence" if r.ae_base < r.ae_v2 else "model v2"]
            for _, r in both.sort_values("ae_base", ascending=False).iterrows()]
    M("## F6_error_paired (7.3 x 6.0 in)", "",
      "- Data: as F5 (same 25 cassettes); absolute error = |forecast − true 15-min value|. One line per cassette; "
      "crimson lines = persistence was closer (the one highlight). Black bars = medians.",
      f"- Numbers on the image: v2 closer on {closer} of {len(both)} (cv_summary.json: "
      f"{summ['paired']['v2_better']} of {summ['paired']['n']}); persistence closer on {len(both) - closer}; median "
      f"absolute error {med_b:.1f} DN (persistence) and {med_v:.1f} DN (model v2). Means, not shown: "
      f"{both.ae_base.mean():.2f} and {both.ae_v2.mean():.2f} DN; Wilcoxon p = "
      f"{summ['paired'].get('wilcoxon_p', math.nan):.1e} (not on the image).", "",
      *rep._md_table(["strip", "abs. error, persistence", "abs. error, v2", "closer"], rows), "")
    return paths


def f7_forecast_examples(d, out, dest):
    import model_v2 as MV
    import model_v2_cv as CV

    class PrefixOnly(CV.Cassette):
        """model_v2_cv's cassette without its full-trace training fit: only the prefix is ever fitted."""
        def _full_fit(self) -> float:
            return math.nan

    MV.use_constants("ns1_lebani")
    pr, _ = _cv(out)
    pr = pr[pr.v2_forecast_dn.notna()].sort_values("target_dn").reset_index(drop=True)
    thirds = np.array_split(np.arange(len(pr)), 3)
    picks = []
    for name, idx in zip(("low", "mid", "high"), thirds):
        part = pr.iloc[idx]
        med = float(part.target_dn.median())
        picks.append((name, part.iloc[int(np.argmin(np.abs(part.target_dn.to_numpy() - med)))], med, part))
    picks = picks[::-1]                                   # high, mid, low from left to right
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 4.5), layout="constrained")
    rows = []
    for ax, (name, p, med, part) in zip(axes, picks):
        r = row(d, p.strip)
        rr = r.copy()
        c = PrefixOnly(pd.Series(rr), "all")
        pre = c.prefix(CUTOFF_S)
        assert pre["t"].size == 0 or pre["t"].max() <= CUTOFF_S
        f = MV.fit(pre["t"], pre["y"], prior=(float(p.prior_logk_mean), float(p.prior_logk_sd)))
        if not f.ok or abs(f.predict() - float(p.v2_forecast_dn)) > 1e-6:
            raise SystemExit(f"{p.strip}: re-run fold forecast {f.predict()} != saved {p.v2_forecast_dn}")
        tr = trace(r)
        t = tr.t_seconds.to_numpy(float)
        y = tr.test_contrast_dn.to_numpy(float)
        sel = (t >= 0) & (t <= 20 * 60)
        ax.plot(t[sel] / 60, y[sel], color=FADED, linewidth=1.2, zorder=2)
        tc = np.linspace(pre["clearing"], 900.0, 300)
        curve = f.c - f.A * np.exp(-f.k * tc)
        ax.plot(tc / 60, curve, color=CRIMSON, linewidth=1.8, zorder=4)
        ax.scatter(pre["t"] / 60, pre["y"], s=7, color=NAVY, linewidths=0, zorder=5)
        after = sel & (t >= pre["clearing"])           # y range: from clearing on (the dye-front spike is cut)
        y_lo = min(-5.0, float(np.nanmin(y[after])), float(p.v2_lo)) - 2
        y_hi = max(float(np.nanmax(y[after])), float(p.v2_hi), float(p.target_dn), LOB) + 4
        ax.set_ylim(y_lo, y_hi)
        ax.errorbar([15], [p.v2_forecast_dn], yerr=[[p.v2_forecast_dn - p.v2_lo], [p.v2_hi - p.v2_forecast_dn]],
                    fmt="none", ecolor=CRIMSON, elinewidth=2.2, capsize=6, capthick=2.0, zorder=4)
        ax.scatter([15], [p.target_dn], s=90, color=GOLD, edgecolors="black", linewidths=1.0, zorder=6)
        _lob(ax, label=False)
        ax.axvline(6, color="black", linestyle=":", linewidth=1.8, zorder=1)
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_title(f"{conc(r)} · {kf(r)}", loc="left", fontsize=FS_TICK + 1, fontweight="normal")
        _style(ax, "minutes since sample", "test-line darkness (DN)" if ax is axes[0] else None)
        rows.append([name, kf(r), conc(r), fmt(pre["clearing"] / 60, 2), int(pre["t"].size),
                     f"{pre['t'].min():.0f}–{pre['t'].max():.0f}" if pre["t"].size else "–",
                     f"{p.prior_logk_mean:.3f} / {p.prior_logk_sd:.3f}", f"{f.c:.2f}", f"{f.A:.2f}", f"{f.k:.3e}",
                     fmt(p.v2_forecast_dn, 2), f"{p.v2_lo:.1f} to {p.v2_hi:.1f}", fmt(p.target_dn, 2),
                     "yes" if p.v2_lo <= p.target_dn <= p.v2_hi else "no", "yes" if bool(p.v2_retest) else "no",
                     f"{len(part)} (median target {med:.1f})"])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=FADED, linewidth=2.0, label="full trace"),
               Line2D([], [], color=NAVY, marker="o", linestyle="", markersize=5, label="frames used (to 6 min)"),
               Line2D([], [], color=CRIMSON, linewidth=2.0, label="KinetiFlow forecast, 90% range at 15"),
               Line2D([], [], marker="o", color=GOLD, markeredgecolor="black", linestyle="", markersize=9,
                      label="true 15-min value"),
               _lob_handle(), Line2D([], [], color="black", linestyle=":", linewidth=1.8, label="6 min")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.5, handletextpad=0.4)
    _title(fig, "KinetiFlow forecasts from the first 6 minutes (3 of 25 cassettes)")
    paths = _save(fig, dest, "F7_forecast_examples")
    M("## F7_forecast_examples (10.9 x 4.5 in)", "",
      "- Selection (a fixed rule, set in the script before any panel was drawn): the 25 cassettes with a 6-min v2 forecast "
      "(all frames) sorted by true 15-min value and split into thirds (9, 8, 8); from each third the cassette "
      "closest to that third's median. Shown high, mid, low.",
      "- Fit: each cassette's own leave-one-video-out fold, re-run here. Frames: `model_v2_cv.Cassette.prefix(360)` "
      "(clearing re-detected from frames up to 6 min, valid window applied, nothing after 6 min); prior on log k: "
      "the fold's saved `prior_logk_mean` / `prior_logk_sd` (from the training videos only); `model_v2.fit` with the "
      "NS1 constants. The re-run 15-min forecast equals the saved one to 1e-6 DN for all three (the script stops "
      "otherwise). Interval: the saved conformal interval. Grey = every frame, raw 1 Hz (no smoothing, as the "
      "model sees it); navy dots = frames used; crimson curve = c − A·exp(−k·t) from the prefix clearing to 15 min "
      "and the 90% interval bar at 15 min (the one highlight); gold dot = true 15-min value; dashed = blank limit "
      "4.12 DN; dotted = 6 min. Each panel's y-axis covers the trace from clearing on, so the dye-front spike of "
      "the first minutes runs off the top.", "",
      *rep._md_table(["third", "strip", "level", "clearing (min)", "frames used", "t used (s)",
                      "prior log k mean / sd", "c (DN)", "A (DN)", "k (1/s)", "15-min forecast", "90% interval",
                      "true 15-min", "inside", "retest flag", "third size"], rows), "")
    return paths


def f8_cassette_lineup(d, out, dest):
    import cv2
    picks = []
    for ng in LINEUP_NG:
        if ng == 0:
            picks.append(row(d, "KF 09"))
            continue
        c = d[d.used & d.group.eq(NS1) & (d.value == ng) & d.setup.eq("newcad")
              & d.phone.str.contains("iPhone", na=False) & d[C15].notna()]
        if len(c) != 1:
            raise SystemExit(f"F8: {ng} ng/mL has {len(c)} New CAD iPhone cassettes with a 15-min value")
        picks.append(c.iloc[0])
    crops, rows = [], []
    for r in picks:
        if r["setup"] != "newcad" or "iPhone" not in str(r["phone"]):
            raise SystemExit(f"F8: {kf(r)} is not a New CAD iPhone cassette")
        video = ROOT / "recordings" / str(r["current_file"])
        cap = cv2.VideoCapture(str(video))
        t_want = float(r["start_s"]) + 900.0
        cap.set(cv2.CAP_PROP_POS_MSEC, t_want * 1000.0)
        ok, frame = cap.read()
        t_got = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        cap.release()
        if not ok:
            raise SystemExit(f"F8: could not read {video.name} at {t_want:.1f} s")
        C = [int(float(v)) for v in str(r["roi_control_xywh"]).split()]
        T = [int(float(v)) for v in str(r["roi_test_xywh"]).split()]
        cx, cy = C[0] + C[2] / 2, C[1] + C[3] / 2
        tx, ty = T[0] + T[2] / 2, T[1] + T[3] / 2
        mx, my = int(round((cx + tx) / 2)), int(round((cy + ty) / 2))
        along_x = abs(tx - cx) >= abs(ty - cy)
        hw, hh = (CROP_ALONG_PX // 2, CROP_ACROSS_PX // 2) if along_x else (CROP_ACROSS_PX // 2, CROP_ALONG_PX // 2)
        crop = frame[my - hh:my + hh, mx - hw:mx + hw]
        if crop.shape[:2] != (2 * hh, 2 * hw):
            raise SystemExit(f"F8: {kf(r)} crop leaves the frame")
        # turn by quarter turns only (no flip, no resampling) so control is on top and test below it
        if along_x:
            k = -1 if tx > cx else 1
        else:
            k = 0 if ty > cy else 2
        rgb = np.ascontiguousarray(np.rot90(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), k))
        crops.append(rgb)
        rows.append([kf(r), conc(r), _rel(video), f"{float(r['start_s']):.1f}", f"{t_want:.1f}", f"{t_got:.3f}",
                     f"{mx}, {my}", f"{2 * hw} x {2 * hh}", {-1: "90° clockwise", 1: "90° anticlockwise", 0: "none",
                                                             2: "180°"}[k], fmt(r[C15], 2)])
    n = len(crops)
    fig, axes = plt.subplots(1, n, figsize=(10.9, 3.6), layout="constrained")
    for ax, img, r in zip(axes, crops, picks):
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        top = conc(r, short=True)
        unit = "ng/mL" if top != "blank" else "PBS+BSA"
        dn = f"{r[C15]:.1f}".replace("-", "−")
        ax.set_xlabel(f"{top}\n{unit}\n{dn} DN", fontsize=FS_LEGEND - 1, labelpad=6, linespacing=1.15)
    _title(fig, f"The read window at 15 min, iPhone 15 in the holder (n = {n})")
    paths = _save(fig, dest, "F8_cassette_lineup_15min")
    M("## F8_cassette_lineup_15min (10.9 x 3.6 in)", "",
      "- Data: one video frame per cassette from `recordings/` (read with OpenCV, as the analysis reads them), "
      "the frame at the cassette's detected start (`results.csv` `start_s`) + 900 s. New CAD iPhone 15 videos "
      "only. Crop: the same 240 x 64 native pixels for every cassette, centred midway between the control and "
      "test boxes (`roi_control_xywh`, `roi_test_xywh`, as used for the time points), turned by quarter turns "
      "so the control line is on top and the test line below (no flip). No colour correction, no resampling "
      "beyond the display; boxes are not drawn.",
      "- Under each crop: level and the 15-min test-line darkness (all frames, `results.csv`). n = 11.", "",
      *rep._md_table(["strip", "level", "video", "start (s)", "frame wanted (s)", "frame read (s)",
                      "crop centre (x, y)", "crop (w x h, before turning)", "turned", "15-min DN"], rows), "")
    return paths


def f9_reader_vs_eye(d, out, dest):
    sheet = out / "samples_to_fill.csv"
    s = pd.read_csv(sheet, dtype=str, keep_default_na=False) if sheet.exists() else pd.DataFrame()
    filled = s[(s.get("eye_15min", pd.Series(dtype=str)).str.strip() != "")] if len(s) else s
    if not len(filled):
        M("## F9_reader_vs_eye: skipped", "",
          "- `samples_to_fill.csv` has no eye reads (eye_15min and eye_20min are empty for every cassette): the "
          "blinded reader's \"no line\" lists have not been entered with `scripts/fill_eye_reads.py`. Nothing drawn.", "")
        return None
    ns1 = cassettes_24(d)
    ns1 = ns1[ns1.group.eq(NS1) & (ns1.value < 1000)].sort_values(["value", "strip"])
    eye = {r.strip: rep.eye_call(r.eye_15min) for _, r in s.iterrows()}
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    x = np.arange(len(ns1))
    vals = ns1[C15].to_numpy(float)
    calls = [eye.get(k, "") for k in ns1.strip]
    ax.bar(x, vals, color=[NAVY if c == "line" else SKY for c in calls], width=0.7, zorder=3)
    for xi, v, c in zip(x, vals, calls):
        ax.text(xi, max(v, 0) + 0.8, c or "–", ha="center", va="bottom", fontsize=FS_LEGEND - 2, rotation=90)
    _lob(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{conc(r, short=True)}\n{kf(r)}" for _, r in ns1.iterrows()], fontsize=FS_TICK - 3)
    _style(ax, "NS1 (ng/mL)", "test-line darkness at 15 min (DN)")
    _title(ax, f"Reader vs eye at 15 min (n = {len(ns1)})")
    ax.legend(loc="upper left")
    paths = _save(fig, dest, "F9_reader_vs_eye")
    M("## F9_reader_vs_eye (7.3 x 6.0 in)", "", "- Data: 15-min DN (all frames) of NS1 cassettes below 1,000 ng/mL "
      "and the eye call at 15 min from `samples_to_fill.csv`.", "",
      *rep._md_table(["strip", "ng/mL", "15-min DN", "eye at 15 min"],
                     [[kf(r), conc(r), fmt(r[C15], 2), c] for (_, r), c in zip(ns1.iterrows(), calls)]), "")
    return paths


def _sensor_logs() -> list[Path]:
    skip = {".venv-review", ".venv", "node_modules", ".git", "cassettes", "tracks", "runs", "pictures"}
    found = []
    for p in ROOT.rglob("*"):
        if any(part in skip for part in p.parts) or not p.is_file():
            continue
        name = p.name.lower()
        if p.suffix.lower() in (".csv", ".txt", ".log", ".jsonl") and re.search(r"sht|esp32|envlog|env_log|ambient", name):
            found.append(p)
    return found


def f11_sht40_log(d, out, dest):
    logs = _sensor_logs()
    if not logs:
        M("## F11_sht40_log: skipped", "",
          "- No ESP32/SHT40 log exists in the repository (searched every .csv, .txt, .log and .jsonl file name for "
          "sht, esp32, envlog, env_log, ambient, outside virtual environments and per-cassette outputs). The only "
          "temperature and humidity fields found are the October runs' per-run metadata `temperature_c` and "
          "`relative_humidity_pct`, which are empty (None), and `capture/record_strip.py`'s manual entry. Nothing "
          "drawn.", "")
        return None
    log = logs[0]
    df = pd.read_csv(log)
    tcol = next((c for c in df.columns if re.search(r"time|ts|sec", c, re.I)), df.columns[0])
    temp = next((c for c in df.columns if re.search(r"temp", c, re.I)), None)
    hum = next((c for c in df.columns if re.search(r"hum|rh", c, re.I)), None)
    if temp is None or hum is None:
        M("## F11_sht40_log: skipped", "", f"- `{_rel(log)}` has no recognisable temperature and humidity columns.", "")
        return None
    fig, axes = plt.subplots(2, 1, figsize=(5, 3), sharex=True, layout="constrained")
    axes[0].plot(df[tcol], df[temp], color=NAVY, linewidth=1.6)
    axes[1].plot(df[tcol], df[hum], color=SKY, linewidth=1.6)
    for ax, lab in zip(axes, ("°C", "% RH")):
        _style(ax, None, lab)
    axes[1].set_xlabel(tcol)
    paths = _save(fig, dest, "F11_sht40_log")
    M("## F11_sht40_log (5 x 3 in)", "", f"- Data: `{_rel(log)}`, columns {tcol}, {temp}, {hum}; n = {len(df)} rows.", "")
    return paths


def f10_positive_control(d, out, dest):
    s = cassettes_24(d)
    pc = s[s.group.eq(PC)].sort_values("value")
    n_used = int((d.used & d.group.eq(PC)).sum())
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.log2(pc.value.astype(float)), pc[C15]).statistic)
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    from matplotlib.lines import Line2D
    handles = []
    for st in ("newcad", "oldcad"):
        sub = pc[pc.setup.eq(st)]
        if sub.empty:
            continue
        ax.scatter(sub.value, sub[C15], marker=SETUP[st][0], s=110, color=SKY, edgecolors="white", linewidths=1.0,
                   zorder=4)
        short = "iPhone 15, holder" if st == "newcad" else "OnePlus, mat"
        handles.append(Line2D([], [], marker=SETUP[st][0], color=SKY, linestyle="", markersize=10,
                              label=f"{short} (n = {len(sub)})"))
    _lob(ax, label=False)
    handles += [_lob_handle(), _text_handle(f"Spearman ρ = {rho:.2f} (n = {len(pc)})".replace("-", "−"))]
    ax.set_xscale("log", base=2)
    ticks = [2 ** i for i in range(1, 7) if 2 ** i <= pc.value.max() * 1.01]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"1:{int(t)}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.4, ticks[-1] * 1.4)
    ax.set_ylim(0, math.ceil((pc[C15].max() + 8) / 10) * 10)
    _style(ax, "dilution of the kit's positive control", "test-line darkness at 15 min (DN)")
    _title(ax, f"Oscar NS1 positive control (n = {len(pc)})")
    fig.legend(handles=handles, loc="outside lower center", ncol=2, columnspacing=1.4, handletextpad=0.4)
    paths = _save(fig, dest, "F10_positive_control")
    rows = [[kf(r), conc(r), setup_label(r), fmt(r[C15], 2)] for _, r in pc.iterrows()]
    missing = d[d.used & d.group.eq(PC) & d[C15].isna()]
    M("## F10_positive_control (7.3 x 6.0 in)", "",
      f"- Data: Oscar NS1 positive control (the kit's own control, relative units, never ng/mL), 15-min test "
      f"contrast, all frames; {len(pc)} of {n_used} usable cassettes have a value (no 15-min value: "
      + ", ".join(f"{kf(r)} {conc(r)}" for _, r in missing.iterrows()) + "). Marker shape = phone and support.",
      f"- Numbers on the image: Spearman ρ = {rho:.2f} between log2 dilution and DN (n = {len(pc)}; negative = "
      "darker when less diluted); blank limit 4.12 DN; legend counts.", "",
      *rep._md_table(["strip", "dilution", "phone, support", "15-min DN"], rows), "")
    return paths


# Contact

def contact_sheet(paths: list[Path], dest: Path) -> Path:
    from PIL import Image
    pngs = [p for p in paths if p.suffix == ".png"]
    cols = 3
    rows_n = math.ceil(len(pngs) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 6.0, rows_n * 4.4), layout="constrained")
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), pngs):
        im = Image.open(p)
        w, h = im.size
        ax.imshow(np.asarray(im.convert("RGB").resize((max(1, w // 3), max(1, h // 3)))))
        ax.set_title(f"{p.stem}  ({w / 300:.1f} x {h / 300:.1f} in)", fontsize=12, loc="left", fontweight="normal")
        for s in ax.spines.values():
            s.set_visible(True)
    out = dest / "contact_sheet.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    a = p.parse_args(argv)
    out = a.out.resolve()
    dest = out / "poster_figures_final"
    dest.mkdir(parents=True, exist_ok=True)
    _mpl()
    d = load(out)
    s24 = cassettes_24(d)
    n_lob, lob_exact = blank_limit_check(d, out)
    inputs = [out / "results.csv", out / "october_blanks.csv", out / "calibration_report.md",
              out / "samples_to_fill.csv", out / "model_v2" / "ns1_lebani" / "cv_predictions.csv",
              out / "model_v2" / "ns1_lebani" / "cv_summary.json", ROOT / "src" / "model_v2.py",
              ROOT / "scripts" / "model_v2_cv.py"]
    MANIFEST.extend([
        "# Poster figures: manifest", "",
        "Made by `scripts/poster_figures_final.py` (read only: no analysis code, result, recording or earlier "
        "figure changed). Each figure is a PNG at 300 dpi plus a PDF. One style: DejaVu Sans, black text on white, "
        "light grey y-grid only; navy #1F3A5F, sky #4F93C4, gold #C2A46E, grey #9E9E9E for blanks, crimson #8E2433 "
        "for at most one highlight per figure; axis labels 18 pt, ticks 15 pt, titles 20 pt bold, legends 14 pt "
        "(F2 and F7 panel titles 15–16 pt, F8 labels 13 pt); n in every title or legend; no captions or "
        "credits on the images. Gold lines carry a thin dark edge and gold or grey markers a black edge, because "
        "both colours are light on white.", "",
        f"Blank limit everywhere: {LOB:.2f} DN, dashed black (pooled November + October PBS + 1% BSA blanks, "
        f"15 min, all frames, mean + 1.645 SD; recomputed here from the same {n_lob} blanks: {lob_exact:.4f} DN). "
        "Every darkness value is the all-frames rule (the 4.12 limit is the all-frames limit).", "",
        f"Cassettes with a 15-min value (all frames, usable): {len(s24)} = "
        f"{int(s24.group.eq(NS1).sum())} recombinant NS1 + {int(s24.group.eq(PC).sum())} Oscar NS1 positive control.",
        "", "Inputs (SHA-256, first 12 hex):", ""] +
        [f"- `{_rel(x)}` {_sha(x)}" for x in inputs if x.exists()] +
        ["- `auto_batch_out/cassettes/*/trace.csv` (per figure below); `recordings/` (F8 only, single frames)", ""])
    made, skipped = [], []
    for fn in (f1_principle_traces, f2_all_traces_grid, f3_dose_response, f4_early_detection, f5_forecast_vs_actual,
               f6_error_paired, f7_forecast_examples, f8_cassette_lineup, f9_reader_vs_eye, f10_positive_control,
               f11_sht40_log):
        paths = fn(d, out, dest)
        if paths:
            made += paths
            print(f"{fn.__name__}: " + ", ".join(x.name for x in paths))
        else:
            skipped.append(fn.__name__)
            print(f"{fn.__name__}: skipped (see MANIFEST.md)")
    sheet = contact_sheet(made, dest)
    M("## Contact sheet", "", f"- `{sheet.name}`: every PNG above, reduced, for review only (not a poster figure).", "")
    (dest / "MANIFEST.md").write_text("\n".join(MANIFEST) + "\n")
    print(f"manifest: {dest / 'MANIFEST.md'}\ncontact sheet: {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
