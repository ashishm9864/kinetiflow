#!/usr/bin/env python3
"""Per cassette: the largest step in the grey box (30-s medians before/after) and what the far regions
did at the same moment: whole frame, grey patch only, or mixed.

One-off check of 20 Nov 2026 (iPhone exposure vs local lighting), kept so the numbers in the
calibration report can be reproduced. Not used by the pipeline. Reads auto_batch_out/ (read only).
Usage: python scripts/checks/exposure_events.py <out folder with exposure/*.csv>
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import glob, json, sys
import numpy as np, pandas as pd
S = sys.argv[1].rstrip('/') + '/'
r = pd.read_csv(ROOT / 'auto_batch_out' / 'results.csv')
cur = dict(zip(r.video_sha256, r.current_file.astype(str)))
H = 30
out = []
for f in sorted(glob.glob(S + 'exposure/*.csv')):
    sha12 = f.split('/')[-1][:12]
    e = pd.read_csv(f)
    sm = e.rolling(5, center=True, min_periods=1).median()
    for row in r[r.video_sha256.str.startswith(sha12) & r.roi_grey_xywh.notna()].itertuples():
        g = sm[f'grey_{row.slot}'].to_numpy(); n = len(g)
        if n < 3 * H: continue
        best, tb = 0, None
        for t in range(H, n - H):
            s = np.median(g[t:t + H]) - np.median(g[t - H:t])
            if abs(s) > abs(best): best, tb = s, t
        def step(col):
            x = sm[col].to_numpy(); lvl = np.median(x[tb - H:tb])
            return 100 * (np.median(x[tb:tb + H]) - lvl) / lvl
        first = 100 * (np.median(g[3:]) - g[0]) / g[0]
        rec = dict(file=cur[next(s for s in cur if s.startswith(sha12))].replace('RECO /', '')[:24], slot=row.slot, phone=row.phone[:3],
                   rej=round(100 * row.rejected_frames / row.sampled_frames), step_dn=best, t_video=tb,
                   t_from_start=tb - row.start_s if row.start_s == row.start_s else np.nan,
                   grey_pct=100 * best / np.median(g[tb - H:tb]), bright_pct=step('bright_other'), mid_pct=step('mid'),
                   dark_pct=step('dark'), whole_pct=step('whole'),
                   first_frame_to_median_dn=np.median(g[3:]) - g[0])
        others = [rec['bright_pct'], rec['mid_pct']]
        if abs(best) < 2:
            rec['kind'] = 'no step >= 2 DN'
        elif all(np.sign(o) == np.sign(rec['grey_pct']) and abs(o) >= 0.4 * abs(rec['grey_pct']) for o in others):
            rec['kind'] = 'whole frame'
        elif all(abs(o) < 0.25 * abs(rec['grey_pct']) for o in others):
            rec['kind'] = 'grey patch only'
        else:
            rec['kind'] = 'mixed'
        out.append(rec)
o = pd.DataFrame(out)
pd.set_option('display.width', 250)
print(o.round(1).to_string())
print(o.groupby(['phone', 'kind']).size())
o.to_csv(S + 'exposure_events.csv', index=False)
