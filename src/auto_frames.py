"""Decode a recording once at 1 Hz and replay the same frames to analyze_recording().

Why: a two-cassette video would otherwise be decoded once per cassette, and the
region/start detectors need the frames too. The decode uses the unchanged
``data_pipeline.iter_frames`` (same frame selection, timestamps and timestamp
source as ``analyze_recording`` would use), converts each frame to greyscale
with the same OpenCV call that ``data_pipeline._to_gray`` uses, and stores it.

``replayed_analyze_recording`` then runs the unchanged
``pilot_analysis.analyze_recording`` while its call to ``iter_frames`` is
served from this cache. ``analyze_recording`` only ever reads the greyscale
values inside the four regions, so the trace is identical to a direct call;
tests/test_auto_batch.py checks that trace.csv is byte-identical.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
from typing import Iterator
from unittest import mock

import cv2
import numpy as np

import data_pipeline as pipeline
import pilot_analysis

CACHE_VERSION = 1
SAMPLE_HZ = 1.0
COLOR_EVERY_S = 30.0


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrameCache:
    """Greyscale 1 Hz frames of one video (memory-mapped) plus a few colour frames."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        n, h, w = self.meta["n_frames"], self.meta["height"], self.meta["width"]
        self.frames = np.memmap(self.folder / "frames.u8", dtype=np.uint8, mode="r", shape=(n, h, w))
        self.t_ms = np.asarray(self.meta["t_ms"], dtype=float)
        self.t_s = self.t_ms / 1000.0
        self.timestamp_source = self.meta["timestamp_source"]

    def __len__(self) -> int:
        return len(self.t_ms)

    @property
    def shape(self) -> tuple[int, int]:
        return self.meta["height"], self.meta["width"]

    def index_at(self, t_s: float) -> int:
        """Index of the sampled frame nearest to video time ``t_s``."""
        return int(np.argmin(np.abs(self.t_s - t_s)))

    def gray(self, i: int) -> np.ndarray:
        return np.asarray(self.frames[i])

    def color_frames(self) -> list[tuple[float, Path]]:
        return [(float(t), self.folder / name) for t, name in self.meta["color"]]

    def color_near(self, t_s: float) -> tuple[float, np.ndarray]:
        options = self.color_frames()
        t, path = min(options, key=lambda item: abs(item[0] - t_s))
        return t, cv2.imread(str(path), cv2.IMREAD_COLOR)


def decode_to_cache(video: str | Path, folder: str | Path, *, sha256: str | None = None) -> FrameCache:
    """Decode ``video`` once (1 Hz) into ``folder``; reuse a complete cache if present."""
    video = Path(video).expanduser().resolve()
    folder = Path(folder)
    meta_path = folder / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("version") == CACHE_VERSION and meta.get("source_bytes") == video.stat().st_size:
            return FrameCache(folder)
    if folder.exists():
        shutil.rmtree(folder)  # an incomplete cache from an interrupted run (our own temporary data)
    folder.mkdir(parents=True)
    sha256 = sha256 or file_sha256(video)
    t_ms: list[float] = []
    sources: list[str] = []
    color: list[tuple[float, str]] = []
    shape = None
    last_color = None
    with (folder / "frames.u8").open("wb") as raw:
        for sample in pipeline.iter_frames(video, sample_hz=SAMPLE_HZ):
            frame = sample.frame
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if gray.dtype != np.uint8:
                raise ValueError("Only 8-bit phone video is supported by the automatic batch")
            if shape is None:
                shape = gray.shape
            elif gray.shape != shape:
                raise ValueError("Frame size changes inside the video")
            raw.write(np.ascontiguousarray(gray).tobytes())
            t_ms.append(float(sample.t_ms))
            sources.append(sample.timestamp_source)
            t_s = sample.t_ms / 1000.0
            if last_color is None or t_s - last_color >= COLOR_EVERY_S - 1e-6:
                name = f"color_{len(color):03d}.jpg"
                cv2.imwrite(str(folder / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                color.append((t_s, name))
                last_color = t_s
            last_frame = frame
    if shape is None:
        raise ValueError(f"No frames decoded from {video}")
    if color[-1][0] != t_ms[-1] / 1000.0:  # always keep the very last frame in colour
        name = f"color_{len(color):03d}.jpg"
        cv2.imwrite(str(folder / name), last_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        color.append((t_ms[-1] / 1000.0, name))
    meta = {"version": CACHE_VERSION, "video": str(video), "sha256": sha256,
            "source_bytes": video.stat().st_size, "sample_hz": SAMPLE_HZ,
            "n_frames": len(t_ms), "height": int(shape[0]), "width": int(shape[1]),
            "t_ms": t_ms, "timestamp_source": sources, "color": color}
    tmp = folder / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(meta_path)  # meta.json appears only when the cache is complete
    return FrameCache(folder)


@contextmanager
def _serve_frames_from(cache: FrameCache, video: Path) -> Iterator[None]:
    expected = Path(video).expanduser().resolve()

    def cached_iter_frames(source, *, folder_fps: float = 30.0, sample_hz: float | None = 1.0):
        if Path(source).expanduser().resolve() != expected:
            raise ValueError("Frame cache belongs to a different recording")
        if sample_hz is None or not np.isclose(sample_hz, cache.meta["sample_hz"]):
            raise ValueError("Frame cache was decoded at a different sampling rate")
        for i in range(len(cache)):
            yield pipeline.FrameSample(t_ms=float(cache.t_ms[i]), frame=cache.gray(i),
                                       source=str(source), timestamp_source=cache.timestamp_source[i])

    with mock.patch.object(pilot_analysis.pipeline, "iter_frames", cached_iter_frames):
        yield


def replayed_analyze_recording(cache: FrameCache, video: str | Path, output_dir: str | Path, **kwargs) -> dict:
    """Run the unchanged ``analyze_recording`` on frames already decoded into ``cache``."""
    if kwargs.get("sample_hz", 1.0) != cache.meta["sample_hz"]:
        raise ValueError("sample_hz must match the cache")
    with _serve_frames_from(cache, Path(video)):
        return pilot_analysis.analyze_recording(video, output_dir, **kwargs)
