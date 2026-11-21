#!/usr/bin/env python3
"""Poster figures for IRIS (22 Nov 2026), 300 dpi, from the batch outputs.

    python scripts/poster_figures.py            # reads auto_batch_out/, writes auto_batch_out/poster_figures/

Figures (PNG at 300 dpi plus PDF; 10 x 7.5 in, text 18-26 pt so it reads at 1 m when printed at
100% or larger):
  1. dose_response_15min    NS1 dose response at 15 min (all frames), pooled blank limit, run 9 hollow
  2. positive_control       Oscar NS1 positive control dilution series at 15 min
  3. example_traces         blank, low and high NS1 traces
  4. model_v2_forecast      6-min forecast vs actual 15-min value with 90% intervals, v2 beside persistence
  5. reader_vs_eye          only once eye_15min / eye_20min are filled (scripts/fill_eye_reads.py)

Every number comes from the same code as calibration_report.md (src/auto_report.py) and the model v2
cross-validation (auto_batch_out/model_v2/ns1_lebani/). Palette: crimson #8E2433, sky #4F93C4,
gold #C2A46E. Gold is light on white (contrast 2.3:1), so it is used only for filled marks with a
dark edge, never for text or thin lines; every series also has its own marker shape and a label.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auto_logbook as lb  # noqa: E402
import auto_report as rep  # noqa: E402

CRIMSON, SKY, GOLD = "#8E2433", "#4F93C4", "#C2A46E"
INK, INK2, GRID, SURFACE = "#1a1a1a", "#4a4a4a", "#dcdcdc", "#ffffff"
CAPTION = "Graph created by finalists"
SIZE = (10.0, 8.0)
FS = {"tick": 19, "label": 22, "title": 25, "legend": 18, "note": 17, "caption": 15}
PHONE = {"iPhone 15 / New CAD": (CRIMSON, "o"), "OnePlus Nord CE4 / Old CAD": (SKY, "s")}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.4, "xtick.major.width": 1.4,
                         "ytick.major.width": 1.4, "xtick.major.size": 7, "ytick.major.size": 7})
    return plt


def _style(ax, xlabel, ylabel):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK, labelsize=FS["tick"])
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK, fontsize=FS["label"], labelpad=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=FS["label"], labelpad=10)


def _save(fig, out: Path, name: str, note: str = "") -> list[Path]:
    if note:
        fig.text(0.012, 0.185, note, fontsize=FS["note"], color=INK2, ha="left", va="top", wrap=True)
    fig.text(0.012, 0.018, CAPTION, fontsize=FS["caption"], color=INK2, ha="left", va="bottom", style="italic")
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=300, facecolor=SURFACE)
    fig.savefig(paths[1], facecolor=SURFACE)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def _lob_line(ax, lob: float, label: str, x_text: float):
    ax.axhline(lob, color=INK, linewidth=2.2, linestyle=(0, (6, 4)), zorder=2)
    ax.text(x_text, lob + 1.2, label, color=INK, fontsize=FS["legend"], va="bottom", ha="left",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5, alpha=0.85))


# ------------------------------------------------------------------ data ---

def load(out: Path) -> tuple[pd.DataFrame, list[dict], dict, dict]:
    rows = pd.read_csv(out / "results.csv", dtype=str, keep_default_na=False).to_dict("records")
    d = rep.frame(rows)
    p = out / "october_blanks.csv"
    october = pd.read_csv(p).to_dict("records") if p.exists() else []
    bv = rep.blank_values(d, october)
    lob_p = {(rule, m): rep.stats(bv[("pooled", rule, m)])[3] for rule in ("main", "all") for m in rep.LOB_TPS}
    return d, october, bv, lob_p


# --------------------------------------------------------------- figures ---

def fig_dose(d, october, bv, lob_p, out: Path) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.30)
    m, c = 15, rep.col("all", 15)
    ns1 = d[d.used & d.group.eq(lb.GROUP_NS1) & d[c].notna()]
    blank_x = 0.25
    for ph, (colour, mk) in PHONE.items():
        sub = ns1[ns1.phone_setup.eq(ph)]
        solid, hollow = sub[~sub.strip.isin(rep.RUN9)], sub[sub.strip.isin(rep.RUN9)]
        ax.scatter(solid.value, solid[c], s=170, color=colour, edgecolors=SURFACE, linewidths=1.5, marker=mk, zorder=4)
        ax.scatter(hollow.value, hollow[c], s=170, facecolors=SURFACE, edgecolors=colour, linewidths=2.6, marker=mk,
                   zorder=4)
    nov = [v for v in bv[("Nov", "all", m)] if np.isfinite(v)]
    octv = [v for v in bv[("Oct", "all", m)] if np.isfinite(v)]
    rng = np.random.default_rng(3)
    for vals, mk, dx in ((nov, "D", -0.09), (octv, "^", 0.09)):
        x = blank_x * 10 ** (dx + rng.uniform(-0.05, 0.05, len(vals)))
        ax.scatter(x, vals, s=150, color=GOLD, edgecolors=INK, linewidths=1.2, marker=mk, zorder=4)
    lob = lob_p[("all", m)]
    n_lob = rep.stats(bv[("pooled", "all", m)])[0]
    _lob_line(ax, lob, f"blank limit {lob:.1f} DN", 2.2e4)
    ax.set_xscale("log")
    ax.set_xticks([blank_x, 1, 10, 100, 1e3, 1e4, 1e5, 1e6])
    ax.set_xticklabels(["blank", "1", "10", "100", "1K", "10K", "100K", "1M"])
    ax.set_xlim(0.12, 3e6)
    _style(ax, "recombinant NS1 (ng/mL, nominal, log scale)", "test-line darkness at 15 min (DN)")
    fig.suptitle("Test line darkens with NS1 concentration (15 min)", x=0.012, ha="left", fontsize=FS["title"],
                 color=INK, fontweight="bold")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=CRIMSON, ls="", ms=13, label="iPhone 15"),
         Line2D([], [], marker="s", color=SKY, ls="", ms=13, label="OnePlus Nord CE4"),
         Line2D([], [], marker="D", color=GOLD, mec=INK, ls="", ms=12, label="blank, Nov"),
         Line2D([], [], marker="^", color=GOLD, mec=INK, ls="", ms=13, label="blank, Oct"),
         Line2D([], [], marker="o", mfc=SURFACE, mec=INK2, mew=2.4, ls="", ms=13, label="run 9 (hollow)")]
    ax.legend(handles=h, frameon=False, fontsize=FS["legend"], loc="upper left", labelcolor=INK, handletextpad=0.3)
    rho = _rho(ns1, c)
    note = (f"{len(ns1)} NS1 cassettes, one per point, all frames; Spearman rho = {rho:.2f}. Blank limit = mean + "
            f"1.645 SD of {n_lob} PBS + 1% BSA blanks (Nov + Oct). Hollow: run 9 (KF 57, 58), tips reused on "
            "20 Nov; kept in all numbers.")
    return _save(fig, out, "dose_response_15min", note)


def _rho(sub, c) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(np.log10(sub.value), sub[c]).statistic)


def fig_pc(d, october, bv, lob_p, out: Path) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.30)
    c = rep.col("all", 15)
    pc = d[d.used & d.group.eq(lb.GROUP_PC) & d[c].notna()].sort_values("value")
    for ph, (colour, mk) in PHONE.items():
        sub = pc[pc.phone_setup.eq(ph)]
        ax.scatter(sub.value, sub[c], s=190, color=colour, edgecolors=SURFACE, linewidths=1.5, marker=mk, zorder=4)
    lob = lob_p[("all", 15)]
    _lob_line(ax, lob, f"blank limit {lob:.1f} DN", 2.3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1:2", "1:4", "1:8", "1:16", "1:32", "1:64"])
    ax.set_xlim(1.6, 80)
    ax.set_ylim(0, max(70, float(pc[c].max()) + 8))
    _style(ax, "Oscar NS1 positive control, dilution", "test-line darkness at 15 min (DN)")
    fig.suptitle("Oscar NS1 positive control, diluted", x=0.012, ha="left",
                 fontsize=FS["title"], color=INK, fontweight="bold")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=CRIMSON, ls="", ms=13, label="iPhone 15"),
         Line2D([], [], marker="s", color=SKY, ls="", ms=13, label="OnePlus Nord CE4")]
    ax.legend(handles=h, frameon=False, fontsize=FS["legend"], loc="upper right", labelcolor=INK)
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.log2(pc.value), pc[c]).statistic)
    n_pc = int((d.used & d.group.eq(lb.GROUP_PC)).sum())
    note = (f"The kit's own positive control, diluted 1 in N (relative units, not ng/mL). {len(pc)} of {n_pc} "
            f"cassettes have a 15-min value (all frames). Spearman rho with dilution = {rho:.2f}: less diluted, "
            "darker line.")
    return _save(fig, out, "positive_control", note)


def fig_traces(d, october, bv, lob_p, out: Path) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.12, right=0.80, top=0.88, bottom=0.30)
    picks = [("KF 52", "100K ng/mL", CRIMSON, "-"), ("KF 35", "2 ng/mL", SKY, "-"),
             ("KF 09", "blank", GOLD, "-")]
    ends = []
    for strip, label, colour, ls in picks:
        row = d[d.strip.eq(strip)]
        if row.empty:
            continue
        row = row.iloc[0]
        tr = rep._trace(row)
        t = tr.t_seconds.to_numpy(float) / 60.0
        y = tr.test_contrast_dn.rolling(5, center=True, min_periods=1).mean().to_numpy(float)
        ok = (t >= 0) & (t <= 21)
        if colour == GOLD:   # light colour: a dark outline under the line
            ax.plot(t[ok], y[ok], color=INK, linewidth=5.2, zorder=3, solid_capstyle="round")
        ax.plot(t[ok], y[ok], color=colour, linewidth=3.4, zorder=3, linestyle=ls)
        ends.append([float(y[np.where(ok)[0][-1]]), label])
    ends.sort(key=lambda e: -e[0])
    for i in range(1, len(ends)):                       # keep end labels at least 8 DN apart
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 8.0)
    for yv, label in ends:
        ax.text(21.4, yv, label, color=INK, fontsize=FS["legend"], va="center")
    ax.axvline(15, color=INK2, linewidth=1.6, linestyle=(0, (2, 3)), zorder=2)
    ax.text(15.2, ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] > 0 else 1, "15 min", color=INK2,
            fontsize=FS["legend"], va="top")
    lob = lob_p[("all", 15)]
    _lob_line(ax, lob, f"blank limit {lob:.1f} DN", 9.0)
    ax.set_xlim(0, 21)
    _style(ax, "minutes after the sample was added", "test-line darkness (DN)")
    fig.suptitle("Test line darkening over time", x=0.012, ha="left", fontsize=FS["title"], color=INK,
                 fontweight="bold")
    note = ("Three cassettes filmed with the iPhone 15 (KF 52, KF 35, KF 09 blank in PBS + 1% BSA); 5-s moving "
            "mean of every frame. The dip and rise in the first minutes is the purple dye front passing.")
    return _save(fig, out, "example_traces", note)


def fig_model(d, october, bv, lob_p, out: Path) -> list[Path] | None:
    base = out.parent / "model_v2" / "ns1_lebani"     # out = <batch output>/poster_figures
    if not (base / "cv_predictions.csv").exists():
        return None
    pr = pd.read_csv(base / "cv_predictions.csv")
    summ = json.loads((base / "cv_summary.json").read_text())["all_360s"]
    pr = pr[(pr.rule == "all") & (pr.cutoff_s == 360)]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.80, bottom=0.30, wspace=0.08)
    lim = (-8, 92)
    for ax, who, colour, mk, title, key in ((axes[0], "v2", CRIMSON, "o", "Model v2", "v2"),
                                            (axes[1], "base", SKY, "s", "Persistence (current)", "baseline")):
        sub = pr[pr[f"{who}_forecast_dn"].notna()]
        x, yv = sub.target_dn.to_numpy(float), sub[f"{who}_forecast_dn"].to_numpy(float)
        lo, hi = sub[f"{who}_lo"].to_numpy(float), sub[f"{who}_hi"].to_numpy(float)
        ax.plot(lim, lim, color=INK2, linewidth=1.6, linestyle=(0, (5, 4)), zorder=1)
        ax.errorbar(x, yv, yerr=[yv - lo, hi - yv], fmt="none", ecolor=colour, elinewidth=2.0, alpha=0.55, capsize=0,
                    zorder=2)
        ax.scatter(x, yv, s=120, color=colour, edgecolors=SURFACE, linewidths=1.2, marker=mk, zorder=3)
        s = summ[key]
        ax.set_title(f"{title}\nerror {s['mae']:.1f} DN · {s['coverage']:.0%} inside", fontsize=FS["label"],
                     color=INK, loc="left")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        _style(ax, "actual at 15 min (DN)", "forecast from 6 min (DN)" if ax is axes[0] else "")
    axes[0].text(-5, 86, "dashed line =\nperfect forecast", color=INK2, fontsize=FS["note"], ha="left", va="top")
    fig.suptitle("Forecasting the 15-min result at 6 minutes", x=0.012, ha="left", fontsize=FS["title"], color=INK,
                 fontweight="bold")
    p = summ["paired"]
    note = (f"One point per cassette ({s['n_forecast']} of {summ['cassettes']} cassettes, {summ['videos']} videos), "
            "each forecast with its video left out. Bars: 90% intervals. "
            f"Model v2 was closer on {p['v2_better']} of {p['n']} cassettes. Exploratory, not a diagnostic.")
    return _save(fig, out, "model_v2_forecast", note)


def fig_eye(d, october, bv, lob_p, out: Path) -> list[Path] | None:
    rve = rep.reader_vs_eye(d, lob_p)
    if rve.empty:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.82, bottom=0.30, wspace=0.08)
    for ax, m in zip(axes, (15, 20)):
        sub = rve[rve[f"dn_all_{m}"].notna() & rve[f"eye_{m}"].ne("")]
        for eye, colour, mk, fill in (("line", CRIMSON, "o", True), ("no line", SKY, "X", True)):
            s2 = sub[sub[f"eye_{m}"].eq(eye)]
            ax.scatter(s2.value, s2[f"dn_all_{m}"], s=170, color=colour, edgecolors=SURFACE, linewidths=1.2,
                       marker=mk, zorder=4)
        lob = lob_p[("all", m)]
        _lob_line(ax, lob, f"blank limit {lob:.1f} DN", 1.2)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6])
        ax.set_xticklabels(["1", "10", "100", "1K", "10K", "100K", "1M"])
        ax.set_title(f"{m} min", fontsize=FS["label"], color=INK, loc="left")
        _style(ax, "NS1 (ng/mL, log)", "reader: test-line darkness (DN)" if m == 15 else "")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=CRIMSON, ls="", ms=13, label="eye: line seen"),
         Line2D([], [], marker="X", color=SKY, ls="", ms=14, label="eye: no line")]
    axes[0].legend(handles=h, frameon=False, fontsize=FS["legend"], loc="upper left", labelcolor=INK)
    fig.suptitle("Reader vs the human eye", x=0.012, ha="left", fontsize=FS["title"], color=INK, fontweight="bold")
    note = ("Blinded human reader (line / no line) against the reader's darkness, all frames. Above the blank "
            "limit = the reader calls a line.")
    return _save(fig, out, "reader_vs_eye", note)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    a = p.parse_args(argv)
    dest = a.out / "poster_figures"
    dest.mkdir(parents=True, exist_ok=True)
    data = load(a.out)
    for fn in (fig_dose, fig_pc, fig_traces, fig_model, fig_eye):
        paths = fn(*data, dest)
        print(f"{fn.__name__}: " + (", ".join(x.name for x in paths) if paths else "not drawn (no data yet)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
