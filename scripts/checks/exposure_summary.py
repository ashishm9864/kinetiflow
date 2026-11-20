#!/usr/bin/env python3
"""Per cassette: how the grey box moves together with the far regions (correlations, rejected frames).

One-off check of 20 Nov 2026 (iPhone exposure vs local lighting), kept so the numbers in the
calibration report can be reproduced. Not used by the pipeline. Reads auto_batch_out/ (read only).
Usage: python scripts/checks/exposure_summary.py <out folder with exposure/*.csv>
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import glob, json, sys, sys
import numpy as np, pandas as pd
S = sys.argv[1].rstrip('/') + '/'
r = pd.read_csv(ROOT / 'auto_batch_out' / 'results.csv')
cur = dict(zip(r.video_sha256, r.current_file.astype(str)))
out = []
for f in sorted(glob.glob(S + 'exposure/*.csv')):
    sha12 = f.split('/')[-1][:12]
    e = pd.read_csv(f)
    for row in r[r.video_sha256.str.startswith(sha12) & r.roi_grey_xywh.notna()].itertuples():
        tr = pd.read_csv(glob.glob(str(ROOT / 'auto_batch_out' / 'cassettes' / f'*_{row.slot}_{sha12[:8]}' / 'trace.csv'))[0])
        acc = e.t.map(tr.set_index(tr.video_time_s.round().astype(int)).frame_accepted).fillna(True).astype(bool)
        g = e[f'grey_{row.slot}']
        sm = lambda x: x.rolling(5, center=True, min_periods=1).median()
        base = e.iloc[:3].median()
        rel = lambda c: (sm(e[c]) / base[c] - 1) * 100       # % change from the first 3 s
        dG, dB, dM, dD, dW = rel(f'grey_{row.slot}'), rel('bright_other'), rel('mid'), rel('dark'), rel('whole')
        rej = ~acc
        def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
        # steps: seconds where grey changes by > 1 DN within 2 s; do the other regions step the same second?
        dg = sm(g).diff(2); db = sm(e.bright_other).diff(2); dd = sm(e.dark).diff(2)
        steps = dg.abs() > 1.0
        same_dir_b = float(((np.sign(db[steps]) == np.sign(dg[steps])) & (db[steps].abs() > 0.3)).mean()) if steps.any() else np.nan
        out.append(dict(file=cur.get(next(s for s in cur if s.startswith(sha12)), sha12).replace('RECO /', '')[:26], slot=row.slot,
                        phone=row.phone[:7], rej_pct=100 * rej.mean(),
                        grey_pct_rej=dG[rej].mean() if rej.any() else np.nan,
                        bright_pct_rej=dB[rej].mean() if rej.any() else np.nan,
                        mid_pct_rej=dM[rej].mean() if rej.any() else np.nan,
                        dark_pct_rej=dD[rej].mean() if rej.any() else np.nan,
                        r_grey_bright=corr(dG, dB), r_grey_mid=corr(dG, dM), r_grey_dark=corr(dG, dD), r_grey_whole=corr(dG, dW),
                        n_steps=int(steps.sum()), steps_shared_bright=same_dir_b))
o = pd.DataFrame(out)
pd.set_option('display.width', 250)
print(o.round(2).to_string())
o.to_csv(S + 'exposure_summary.csv', index=False)
