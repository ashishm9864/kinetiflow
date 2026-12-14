"""Pictures for the strip-identity check (21 Nov 2026): is the first-named strip in slot A?

For every two-cassette video: one frame before the first start (cassettes untouched) and one
near the end, each cassette cropped as a band along its strip at full resolution, so any number
written on the plastic can be read by eye. Line strength is not used anywhere. Videos are only
read. Output: auto_batch_out/strip_identity/<video>_<when>_<slot>.jpg and <video>_<when>_full.jpg.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "auto_batch_out" / "strip_identity"


def xywh(s: str) -> tuple[int, int, int, int]:
    return tuple(int(float(v)) for v in str(s).split())


def frame(video: Path, t_s: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"no frame at {t_s} s in {video.name}")
    return f


def band(f: np.ndarray, r) -> np.ndarray:
    """The whole strip direction of the frame, ±2.5 C-to-T distances across it."""
    t, c = xywh(r.roi_test_xywh), xywh(r.roi_control_xywh)
    ct = float(np.hypot(t[0] - c[0], t[1] - c[1]))
    cx, cy = (t[0] + c[0] + t[2]) / 2, (t[1] + c[1] + t[3]) / 2
    H, W = f.shape[:2]
    half = int(2.5 * ct)
    if abs(t[0] - c[0]) >= abs(t[1] - c[1]):          # strip runs across the picture
        return f[max(0, int(cy) - half):min(H, int(cy) + half), :]
    return np.rot90(f[:, max(0, int(cx) - half):min(W, int(cx) + half)])


def main(argv=None) -> int:
    d = pd.read_csv(ROOT / "auto_batch_out" / "results.csv", dtype=str)
    rec = ROOT / "recordings" / "RECO "
    OUT.mkdir(parents=True, exist_ok=True)
    for sha, s in d.groupby("video_sha256"):
        if len(s) != 2 or s.roi_test_xywh.isna().any():
            continue
        s = s.sort_values("slot")
        video = rec / s.current_file.iloc[0].split("/", 1)[-1]
        starts = pd.to_numeric(s.start_s, errors="coerce")
        first = float(np.nanmin(starts)) if starts.notna().any() else 10.0
        length = float(s.video_length_s.iloc[0])
        stem = video.stem.strip().replace(" ", "_").replace(",", "")
        for when, t in (("before", max(0.5, first - 3.0)), ("end", length - 10.0)):
            f = frame(video, t)
            small = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / f"{stem}_{when}_full.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            for r in s.itertuples():
                cv2.imwrite(str(OUT / f"{stem}_{when}_{r.slot}.jpg"), band(f, r), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(video.name, "done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
