#!/usr/bin/env python3
"""How much would the test-line contrast change if the test box were centred on its line?

One-off check of 21 Nov 2026 for the calibration report (not used by the pipeline). For each cassette
whose test line is visible at the latest reported time point, compares background-minus-box under the
box as used with the same box moved to the line centre found by auto_boxcheck. Rough: raw grey levels,
median of three frames. Reads auto_batch_out/ and the recordings (read only).
Usage: python scripts/checks/box_offset_effect.py <out folder>
"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import auto_boxcheck as bc, auto_batch, auto_sources as srcinfo
out = ROOT / 'auto_batch_out'
b = pd.read_csv(out / 'box_check.csv')
cas, _ = auto_batch.latest_records(out)
cas = {(c['video_sha256'], c['slot']): c for c in cas}
hashes = auto_batch._hashes(srcinfo.list_videos((ROOT / 'recordings').resolve()), out)
paths = {}
for v, s in hashes.items(): paths.setdefault(s, v)
rows = []
for r in b.itertuples():
    if r.test_box_check in ('no visible line here', 'not needed (no reported value)') or not math.isfinite(r.test_box_offset_px):
        continue
    c = cas[(r.video_sha256, r.slot)]
    g = bc.read_frames(paths[r.video_sha256], [r.check_time_s - 2, r.check_time_s, r.check_time_s + 2])
    def box_mean(box):
        x, y, w, h = box
        return float(g[y:y + h, x:x + w].mean())
    T = bc._roi(c['roi_test_xywh']); B = bc._roi(c['roi_background_xywh'])
    vertical = T[3] >= T[2]
    off = int(round(r.test_box_offset_px))
    Tc = (T[0] + off, T[1], T[2], T[3]) if vertical else (T[0], T[1] + off, T[2], T[3])
    bg = box_mean(B)
    used, centred = bg - box_mean(T), bg - box_mean(Tc)
    rows.append({'video': c['video'][:24], 'slot': r.slot, 'offset_px': r.test_box_offset_px, 'box_width_px': T[2] if vertical else T[3],
                 'contrast_used_dn': round(used, 1), 'contrast_centred_dn': round(centred, 1),
                 'change_pct': round(100 * (centred - used) / used, 1) if abs(used) > 1 else None})
d = pd.DataFrame(rows)
print(d.to_string())
d.to_csv(Path(sys.argv[1]) / 'box_sensitivity.csv', index=False)
