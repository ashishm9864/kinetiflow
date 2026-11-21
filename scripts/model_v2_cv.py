#!/usr/bin/env python3
"""Leave-one-video-out test of model v2 against the early-prefix persistence baseline.

    python scripts/model_v2_cv.py            # reads auto_batch_out/, writes auto_batch_out/model_v2/<tag>/
    python scripts/model_v2_cv.py --exclude-strips "KF 56,KF 57,KF 58" --tag ns1_lebani_without_run9

The first run (21 Nov, placeholder k constants) is in auto_batch_out/model_v2/cv_*.{csv,json}.

Task: forecast each cassette's 15-min test contrast from the first 4 min (240 s) and the first
6 min (360 s) after its start, with a 90% interval and a retest flag.

Honesty rules (fixed before the first run, 21 Nov 2026):
- The unit held out is a video (both cassettes of a two-cassette video go together).
- Nothing from the held-out video is used to fit the prior, to set a threshold or to calibrate the
  interval. Its own forecast uses only its frames up to the cut-off; its clearing time is detected
  again from those frames alone.
- The prior on log k comes from full-trace fits of the training videos. The interval scale comes
  from nested leave-one-video-out forecasts inside the training videos (split-conformal on
  |error| / predicted SD for v2, on |error| for the baseline).
- Retest flag: no forecast possible, or 90% interval half-width above 10 DN (fixed).
- Baseline: as in pilot_analysis.py, the mean of the last five early observations, held constant.
- Extra comparator (not asked for; added to see where v2's gain comes from): the same baseline
  value put through a straight line (a + b x baseline) fitted on the training videos, with the
  same nested interval. If v2 does no better than this, its gain is calibration, not physics.
Both rules are run: all frames (more cassettes) and the main 3 DN grey-screening rule.
Not a diagnostic.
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
import auto_signals as sig  # noqa: E402
import model_v2 as M  # noqa: E402

CUTOFFS_S = (240.0, 360.0)
LEVEL = 0.9
RETEST_HALF_WIDTH_DN = 10.0
RULES = {"all": ("test_15min_dn_all_frames", "all frames"), "main": ("test_15min_dn", "main rule (3 DN screening)")}


def _num(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


class Cassette:
    def __init__(self, row: pd.Series, rule: str):
        self.row = row
        self.rule = rule
        self.video = row.video_sha256
        self.target = _num(row[RULES[rule][0]])
        tr = pd.read_csv(Path(str(row.analysis_dir)) / "trace.csv")
        self.trace_all = tr
        self.trace = tr if rule == "all" else sig.accepted_trace(tr)
        self.vf = _num(row.valid_from_s)
        self.vu = _num(row.valid_until_s)
        self.clearing_full = _num(row.clearing_s)
        self._prefix = {}
        self.full_logk = self._full_fit()

    def _window(self, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        t = self.trace.t_seconds.to_numpy(float)
        y = self.trace.test_contrast_dn.to_numpy(float)
        lo = max(lo, self.vf if math.isfinite(self.vf) else -math.inf)
        hi = min(hi, self.vu if math.isfinite(self.vu) else math.inf)
        m = (t >= lo) & (t <= hi)
        return t[m], y[m]

    def _full_fit(self) -> float:
        """Training use only: the whole trace from clearing to 15 min, no prior."""
        if not math.isfinite(self.clearing_full):
            return math.nan
        f = M.fit(*self._window(self.clearing_full, M.HORIZON_S + 5.0), prior=None)
        if not f.ok or abs(f.A) < M.MIN_AMPLITUDE_FOR_PRIOR_DN:
            return math.nan
        lk = math.log(f.k)
        if abs(lk - math.log(M.K_BOUNDS[0])) < 0.05 or abs(lk - math.log(M.K_BOUNDS[1])) < 0.05:
            return math.nan   # at a bound: k not identified
        return lk

    def prefix(self, cutoff: float) -> dict:
        """Everything a forecast at the cut-off may use: frames up to the cut-off only."""
        if cutoff not in self._prefix:
            self._prefix[cutoff] = self._make_prefix(cutoff)
        return self._prefix[cutoff]

    def _make_prefix(self, cutoff: float) -> dict:
        early_all = self.trace_all[self.trace_all.t_seconds <= cutoff]
        cl = _num(sig.clearing(early_all)["clearing_s"]) if len(early_all) else math.nan
        t, y = self._window(0.0, cutoff)
        base = float(y[-5:].mean()) if y.size >= 5 else math.nan
        if math.isfinite(cl):
            tf, yf = self._window(cl, cutoff)
        else:
            tf, yf = np.array([]), np.array([])
        return {"clearing": cl, "t": tf, "y": yf, "baseline": base}


def forecast_v2(c: Cassette, cutoff: float, prior) -> tuple[float, float, str]:
    p = c.prefix(cutoff)
    if not math.isfinite(p["clearing"]):
        return math.nan, math.nan, "background not cleared by the cut-off"
    f = M.fit(p["t"], p["y"], prior=prior)
    if not f.ok or not math.isfinite(f.c):
        return math.nan, math.nan, f.message or "fit failed"
    return f.predict(), f.predict_sd(), ""


def run(cass: list[Cassette], cutoff: float) -> pd.DataFrame:
    videos = sorted({c.video for c in cass})
    by_video = {v: [c for c in cass if c.video == v] for v in videos}
    cache_prefix = {}

    def fv2(c, prior):
        key = (id(c), round(prior[0], 6), round(prior[1], 6))
        if key not in cache_prefix:
            cache_prefix[key] = forecast_v2(c, cutoff, prior)
        return cache_prefix[key]

    def line(cs):
        pts = [(c.prefix(cutoff)["baseline"], c.target) for c in cs]
        pts = np.array([p for p in pts if math.isfinite(p[0])], float)
        if len(pts) < 3:
            return None
        b, a = np.polyfit(pts[:, 0], pts[:, 1], 1)
        return a, b

    rows = []
    for v in videos:
        train = [u for u in videos if u != v]
        prior_out = M.population_prior([c.full_logk for u in train for c in by_video[u]])
        s_v2, s_b, s_l = [], [], []
        line_out = line([c for u in train for c in by_video[u]])
        for u in train:   # nested: interval scale from training videos only
            rest = [w for w in train if w != u]
            prior_in = M.population_prior([c.full_logk for w in rest for c in by_video[w]])
            line_in = line([c for w in rest for c in by_video[w]])
            for c in by_video[u]:
                pred, sd, _ = fv2(c, prior_in)
                if math.isfinite(pred) and sd > 0:
                    s_v2.append(abs(c.target - pred) / sd)
                b = c.prefix(cutoff)["baseline"]
                if math.isfinite(b):
                    s_b.append(abs(c.target - b))
                    if line_in:
                        s_l.append(abs(c.target - (line_in[0] + line_in[1] * b)))
        q_v2, q_b = M.conformal_quantile(s_v2, LEVEL), M.conformal_quantile(s_b, LEVEL)
        q_l = M.conformal_quantile(s_l, LEVEL)
        for c in by_video[v]:
            pred, sd, why = fv2(c, prior_out)
            b = c.prefix(cutoff)["baseline"]
            hw_v2 = q_v2 * sd if math.isfinite(pred) else math.nan
            hw_b = q_b if math.isfinite(b) else math.nan
            lf = line_out[0] + line_out[1] * b if (line_out and math.isfinite(b)) else math.nan
            hw_l = q_l if math.isfinite(lf) else math.nan
            r = c.row
            rows.append({
                "strip": r.strip, "group": r.group, "value": r.value, "phone": r.phone, "video_sha256": v,
                "slot": r.slot, "cutoff_s": cutoff, "target_dn": c.target,
                "v2_forecast_dn": pred, "v2_sd_dn": sd, "v2_lo": pred - hw_v2, "v2_hi": pred + hw_v2,
                "v2_retest": (not math.isfinite(pred)) or not (hw_v2 <= RETEST_HALF_WIDTH_DN),
                "v2_note": why, "v2_q": q_v2, "prior_logk_mean": prior_out[0], "prior_logk_sd": prior_out[1],
                "base_forecast_dn": b, "base_lo": b - hw_b, "base_hi": b + hw_b,
                "base_retest": (not math.isfinite(b)) or not (hw_b <= RETEST_HALF_WIDTH_DN), "base_q": q_b,
                "line_forecast_dn": lf, "line_lo": lf - hw_l, "line_hi": lf + hw_l,
                "line_retest": (not math.isfinite(lf)) or not (hw_l <= RETEST_HALF_WIDTH_DN), "line_q": q_l,
                "n_calibration_v2": len(s_v2), "n_calibration_base": len(s_b)})
    return pd.DataFrame(rows)


def metrics(d: pd.DataFrame, who: str) -> dict:
    pred, lo, hi = d[f"{who}_forecast_dn"], d[f"{who}_lo"], d[f"{who}_hi"]
    ok = pred.notna()
    err = (pred - d.target_dn)[ok]
    cover = ((d.target_dn >= lo) & (d.target_dn <= hi))[ok]
    kept = ok & ~d[f"{who}_retest"]
    return {"n": int(len(d)), "n_forecast": int(ok.sum()),
            "mae": float(err.abs().mean()) if ok.any() else math.nan,
            "median_ae": float(err.abs().median()) if ok.any() else math.nan,
            "rmse": float(np.sqrt((err ** 2).mean())) if ok.any() else math.nan,
            "coverage": float(cover.mean()) if ok.any() else math.nan,
            "median_width": float((hi - lo)[ok].median()) if ok.any() else math.nan,
            "retest": int(d[f"{who}_retest"].sum()),
            "mae_not_flagged": float((pred - d.target_dn)[kept].abs().mean()) if kept.any() else math.nan,
            "n_not_flagged": int(kept.sum())}


def _paired(d: pd.DataFrame, other: str) -> dict:
    both = d[d.v2_forecast_dn.notna() & d[f"{other}_forecast_dn"].notna()]
    a = (both.v2_forecast_dn - both.target_dn).abs()
    b = (both[f"{other}_forecast_dn"] - both.target_dn).abs()
    out = {"n": int(len(both)), "mae_v2": float(a.mean()) if len(both) else math.nan,
           f"mae_{other}": float(b.mean()) if len(both) else math.nan,
           "v2_better": int((a < b).sum()), f"{other}_better": int((b < a).sum())}
    if len(both) >= 6:
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    p.add_argument("--constants", choices=sorted(M.CONSTANTS), default=M.ACTIVE_CONSTANTS,
                   help="starting value and bounds of k (default: the NS1 values)")
    p.add_argument("--exclude-strips", default="",
                   help="comma-separated strips left out entirely, e.g. 'KF 56,KF 57,KF 58' (sensitivity checks)")
    p.add_argument("--tag", default="",
                   help="write to model_v2/<tag>/ (earlier results are never overwritten)")
    args = p.parse_args(argv)
    M.use_constants(args.constants)
    res = pd.read_csv(args.out / "results.csv")
    res = res[res.included_in_calibration.eq("yes")]
    excluded = [s.strip() for s in args.exclude_strips.split(",") if s.strip()]
    res = res[~res.strip.isin(excluded)]
    dest = args.out / "model_v2" / (args.tag or args.constants)
    if (dest / "cv_summary.json").exists():
        raise SystemExit(f"{dest} already has results; choose another --tag (earlier results are kept)")
    dest.mkdir(parents=True, exist_ok=True)
    summary, all_rows = {}, []
    for rule in RULES:
        rows = res[pd.to_numeric(res[RULES[rule][0]], errors="coerce").notna()]
        cass = [Cassette(r, rule) for _, r in rows.iterrows()]
        n_prior = sum(math.isfinite(c.full_logk) for c in cass)
        for cutoff in CUTOFFS_S:
            d = run(cass, cutoff)
            d["rule"] = rule
            all_rows.append(d)
            both = d[d.v2_forecast_dn.notna() & d.base_forecast_dn.notna()]
            ae_v2 = (both.v2_forecast_dn - both.target_dn).abs()
            ae_b = (both.base_forecast_dn - both.target_dn).abs()
            paired = {"n": int(len(both)), "mae_v2": float(ae_v2.mean()) if len(both) else math.nan,
                      "mae_base": float(ae_b.mean()) if len(both) else math.nan,
                      "v2_better": int((ae_v2 < ae_b).sum()), "base_better": int((ae_b < ae_v2).sum())}
            if len(both) >= 6:
                from scipy.stats import wilcoxon
                paired["wilcoxon_p"] = float(wilcoxon(ae_v2, ae_b).pvalue)
            summary[f"{rule}_{int(cutoff)}s"] = {
                "cassettes": int(len(d)), "videos": int(d.video_sha256.nunique()),
                "cassettes_with_identified_k_for_prior": n_prior,
                "v2": metrics(d, "v2"), "baseline": metrics(d, "base"),
                "rescaled_baseline": metrics(d, "line"), "paired": paired,
                "paired_v2_vs_rescaled": _paired(d, "line")}
    summary["settings"] = {"constants": args.constants, "k_start": M.K_START, "k_bounds": list(M.K_BOUNDS),
                           "excluded_strips": excluded}
    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(dest / "cv_predictions.csv", index=False)
    (dest / "cv_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
