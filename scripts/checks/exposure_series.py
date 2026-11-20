#!/usr/bin/env python3
"""Per-second brightness of each grey reference box and of regions far from the cassettes (dark holder,
other bright plastic, mid tones, whole frame), decoded with ffmpeg at 1 Hz like the pipeline.

One-off check of 20 Nov 2026 (iPhone exposure vs local lighting), kept so the numbers in the
calibration report can be reproduced. Not used by the pipeline. Reads auto_batch_out/ (read only).
Usage: python scripts/checks/exposure_series.py <video> <sha256> <out folder>
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

video, sha, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
rows = pd.read_csv(ROOT / 'auto_batch_out' / 'results.csv')
rows = rows[(rows.video_sha256 == sha) & rows.roi_grey_xywh.notna()]
probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height:stream_side_data=rotation:stream_tags=rotate', '-of', 'json', video],
                                  capture_output=True, text=True).stdout)
st = probe['streams'][0]; W, H = st['width'], st['height']
rot = 0
for sd in st.get('side_data_list', []):
    rot = int(sd.get('rotation', 0))
if abs(rot) == 90: W, H = H, W
cmd = ['ffmpeg', '-v', 'error', '-hwaccel', 'videotoolbox', '-i', video, '-vf', 'fps=1', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
n = W * H * 3
def roi(s):
    x, y, w, h = (int(v) for v in s.split()); return x, y, w, h
greys = {r.slot: roi(r.roi_grey_xywh) for r in rows.itertuples()}
excl = np.zeros((H, W), bool); grey_zone = np.zeros((H, W), bool)
for r in rows.itertuples():
    xs, ys = [], []
    for col in ('roi_test_xywh', 'roi_control_xywh', 'roi_background_xywh', 'roi_grey_xywh'):
        x, y, w, h = roi(getattr(r, col)); xs += [x, x + w]; ys += [y, y + h]
    m = 40
    excl[max(0, min(ys) - m):max(ys) + m, max(0, min(xs) - m):max(xs) + m] = True   # membrane + grey patch
    gx, gy, gw, gh = greys[r.slot]
    grey_zone[max(0, gy - 60):gy + gh + 60, max(0, gx - 60):gx + gw + 60] = True
out_rows, masks = [], None
i = 0
while True:
    buf = p.stdout.read(n)
    if len(buf) < n: break
    g = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if masks is None:
        small = g[::4, ::4]
        lo, mlo, mhi, hi = np.percentile(small, [12, 40, 60, 88])
        k = np.ones((15, 15), np.uint8)
        dark = cv2.erode((g < lo).astype(np.uint8), k).astype(bool) & ~excl
        mid = cv2.erode(((g > mlo) & (g < mhi)).astype(np.uint8), k).astype(bool) & ~excl
        bright = cv2.erode((g > hi).astype(np.uint8), k).astype(bool) & ~excl & ~grey_zone
        masks = {'dark': dark, 'mid': mid, 'bright_other': bright}
        info = {k2: int(v.sum()) for k2, v in masks.items()}
        info.update(W=W, H=H, levels=[float(lo), float(hi)])
    rec = {'t': i, 'whole': float(g[::4, ::4].mean())}
    for k2, m in masks.items():
        rec[k2] = float(g[m].mean()) if m.any() else np.nan
    for slot, (x, y, w, h) in greys.items():
        rec[f'grey_{slot}'] = float(g[y:y + h, x:x + w].mean())
    out_rows.append(rec); i += 1
p.wait()
pd.DataFrame(out_rows).to_csv(out / f'{sha[:12]}.csv', index=False)
(out / f'{sha[:12]}.json').write_text(json.dumps(info))
print(sha[:12], i, info)
