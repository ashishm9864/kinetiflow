"""Convert lateral-flow strip videos or frame folders into intensity traces."""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TYPE_CHECKING

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

if TYPE_CHECKING:
    from interfaces import ForecastInputs

ROI = tuple[int, int, int, int]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
RAW_ARRAY_EXTENSIONS = {".npy"}
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

FORECAST_WINDOW_S = 60.0
HARDWARE_ENDPOINT_START_S = 895.0
HARDWARE_ENDPOINT_END_S = 905.0
MIN_HARDWARE_ENDPOINT_FRAMES = 3
MAX_HARDWARE_ENDPOINT_EDGE_GAP_S = 2.0


@dataclass(frozen=True)
class FrameSample:
    """One OpenCV frame with a millisecond timestamp."""

    t_ms: float
    frame: np.ndarray
    source: str | None = None
    timestamp_source: str = "provided"


def load_frames(source: str | Path, folder_fps: float = 30.0) -> list[FrameSample]:
    """Legacy eager loader for short fixtures, not the phone analysis path.

    Video timestamps come from OpenCV's ``CAP_PROP_POS_MSEC`` with an FPS-based
    fallback. Frame-folder timestamps are parsed from filenames containing
    ``...ms`` or ``...s``; otherwise they are assigned from ``folder_fps``.
    """

    return list(iter_frames(source, folder_fps=folder_fps, sample_hz=None))


def iter_frames(
    source: str | Path,
    *,
    folder_fps: float = 30.0,
    sample_hz: float | None = 1.0,
) -> Iterator[FrameSample]:
    """Stream bounded-memory frames at their original timestamps.

    The pilot path defaults to at most one selected frame per second. ``None``
    retains all frames for legacy callers; it does not change frame timestamps.
    Phone variable-frame-rate videos use decoder timestamps when available.
    Nominal-FPS fallback is marked explicitly on each selected frame.
    """
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if not np.isfinite(folder_fps) or folder_fps <= 0:
        raise ValueError("folder_fps must be positive")
    if sample_hz is not None and (not np.isfinite(sample_hz) or sample_hz <= 0):
        raise ValueError("sample_hz must be positive or None")

    if path.is_dir():
        stream = _iter_frame_folder(path, folder_fps)
    elif path.suffix.lower() in IMAGE_EXTENSIONS:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"OpenCV could not read image: {path}")
        stream = iter([FrameSample(t_ms=0.0, frame=frame, source=str(path),
                                   timestamp_source="single_image")])
    else:
        stream = _iter_video(path)

    interval_ms = 0.0 if sample_hz is None else 1000.0 / sample_hz
    last_selected_ms: float | None = None
    try:
        for sample in stream:
            if last_selected_ms is None or sample.t_ms - last_selected_ms >= interval_ms - 1e-6:
                last_selected_ms = sample.t_ms
                yield sample
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def pick_roi_interactive(frame: np.ndarray, window_name: str = "Select ROI") -> ROI:
    """Let the user draw a rectangular ROI with OpenCV's interactive selector."""

    x, y, w, h = cv2.selectROI(
        window_name,
        frame,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyWindow(window_name)
    roi = (int(x), int(y), int(w), int(h))
    _validate_roi(frame, roi)
    return roi


def detect_munsell_n5_patch_roi(
    frame: np.ndarray,
    *,
    target_dn: float = 128.0,
    min_area_px: int = 100,
    max_area_fraction: float = 0.20,
) -> ROI:
    """Detect a neutral, mid-gray Munsell N5-like reference patch ROI.

    The detector favors low-saturation, medium-brightness rectangular regions
    whose grayscale mean is near ``target_dn``. Pass ``grey_roi`` explicitly to
    the pipeline when the patch geometry is known.
    """

    _require_nonempty_frame(frame)
    detection_frame = _to_uint8_bgr(frame)
    hsv = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2GRAY).astype(float)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = (
        (saturation <= 45)
        & (value >= max(0, int(target_dn) - 50))
        & (value <= min(255, int(target_dn) + 50))
    ).astype(np.uint8)
    mask *= 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_roi: ROI | None = None
    best_score = -np.inf
    max_area_px = float(frame.shape[0] * frame.shape[1]) * max_area_fraction
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area_px or area > max_area_px:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue
        rect_area = float(w * h)
        fill = area / rect_area
        if fill < 0.45:
            continue
        roi_gray = gray[y : y + h, x : x + w]
        roi_sat = saturation[y : y + h, x : x + w]
        mean_dn = float(np.mean(roi_gray))
        mean_sat = float(np.mean(roi_sat))
        aspect_penalty = abs(np.log(max(w / h, h / w)))
        score = (0.25 * np.sqrt(area)) + (100.0 * fill)
        score -= 2.0 * abs(mean_dn - target_dn)
        score -= 0.45 * mean_sat + 12.0 * aspect_penalty
        if score > best_score:
            best_score = score
            best_roi = (int(x), int(y), int(w), int(h))

    if best_roi is None:
        raise ValueError(
            "Could not detect a Munsell N5 grey patch. Pass grey_roi=(x, y, w, h)."
        )
    _validate_roi(frame, best_roi)
    return best_roi


def extract_intensity_timeseries(
    samples: Iterable[FrameSample],
    test_roi: ROI,
    *,
    grey_roi: ROI | None = None,
    max_grey_drift_dn: float = 3.0,
    smooth_window: int = 15,
    smooth_polyorder: int = 3,
    control_roi: ROI | None = None,
    background_roi: ROI | None = None,
    reaction_start_s: float = 0.0,
    include_rejected: bool = False,
) -> pd.DataFrame:
    """Extract illumination-normalized raw intensity and a display-only smooth.

    ``test_roi`` and ``grey_roi`` use OpenCV coordinates ``(x, y, width, height)``.
    If ``grey_roi`` is omitted, the first frame is searched for a Munsell N5-like
    patch. Any frame whose grey-patch mean differs by more than
    ``max_grey_drift_dn`` from the first frame is rejected.

    ``I_raw`` is the grey-reference-normalized measurement used for forecasting
    and hardware endpoint evaluation. ``I_smoothed`` is produced by a centered
    Savitzky-Golay filter and is strictly visualization-only: centered filtering
    reads future observations and therefore must not enter a causal forecast or
    a prespecified endpoint readout.
    """

    if not np.isfinite(max_grey_drift_dn) or max_grey_drift_dn < 0:
        raise ValueError("max_grey_drift_dn must be finite and non-negative")
    if not np.isfinite(reaction_start_s) or reaction_start_s < 0:
        raise ValueError("reaction_start_s must be finite and non-negative")
    iterator = iter(samples)
    first_sample = next(iterator, None)
    if first_sample is None:
        raise ValueError("No frames were provided")
    first_frame = first_sample.frame
    _validate_roi(first_frame, test_roi)
    if grey_roi is None:
        grey_roi = detect_munsell_n5_patch_roi(first_frame)
    _validate_roi(first_frame, grey_roi)
    for roi in (control_roi, background_roi):
        if roi is not None:
            _validate_roi(first_frame, roi)

    reference_grey = mean_roi_intensity(first_frame, grey_roi)
    if reference_grey <= 0:
        raise ValueError("Grey reference intensity must be positive")

    rows: list[dict] = []
    sampled_count = rejected_count = 0
    previous_timestamp = -np.inf
    for sample in chain([first_sample], iterator):
        if not np.isfinite(sample.t_ms) or sample.t_ms <= previous_timestamp:
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        previous_timestamp = sample.t_ms
        sampled_count += 1
        gray = _to_gray(sample.frame)

        def roi_mean(roi: ROI) -> float:
            _validate_roi(sample.frame, roi)
            x, y, w, h = roi
            return float(np.mean(gray[y:y+h, x:x+w]))

        grey_mean = roi_mean(grey_roi)
        test_mean = roi_mean(test_roi)
        drift = abs(grey_mean - reference_grey)
        accepted = bool(grey_mean > 0 and drift <= max_grey_drift_dn)
        if not accepted:
            rejected_count += 1
            if not include_rejected:
                continue
        scale = reference_grey / grey_mean if grey_mean > 0 else np.nan
        row = {
            "t_seconds": sample.t_ms / 1000.0 - reaction_start_s,
            "video_time_s": sample.t_ms / 1000.0,
            "I_raw": test_mean * scale,
            "test_mean_dn": test_mean,
            "grey_mean_dn": grey_mean,
            "grey_drift_dn": drift,
            "frame_accepted": accepted,
            "qc_reason": "" if accepted else "grey_reference_drift_or_zero",
            "timestamp_source": sample.timestamp_source,
        }
        # Thresholds apply to decoded 8-bit phone video. Raw sensor arrays need
        # their own bit-depth/black-level policy and are explicitly unassessed.
        for name, roi in (("test", test_roi), ("control", control_roi),
                          ("background", background_roi), ("grey", grey_roi)):
            if roi is not None:
                x, y, w, h = roi
                region = gray[y:y+h, x:x+w]
                row[f"{name}_clipped_fraction"] = (
                    float(np.mean((region <= 5) | (region >= 250)))
                    if sample.frame.dtype == np.uint8 else np.nan
                )
        if background_roi is not None:
            background_mean = roi_mean(background_roi)
            row["background_mean_dn"] = background_mean
            row["test_contrast_dn"] = (background_mean - test_mean) * scale
        if control_roi is not None:
            control_mean = roi_mean(control_roi)
            row["control_mean_dn"] = control_mean
            if background_roi is not None:
                row["control_contrast_dn"] = (background_mean - control_mean) * scale
        rows.append(row)

    if not rows:
        raise ValueError("All frames were rejected by grey-patch drift screening")
    df = pd.DataFrame(rows)
    # Rejected data remain visible for audit; do not smooth across their gaps.
    valid_raw = df["I_raw"].to_numpy(dtype=float).copy()
    valid_raw[~df["frame_accepted"].to_numpy(dtype=bool)] = np.nan
    df["I_smoothed"] = smooth_intensity(
        valid_raw,
        window_length=smooth_window,
        polyorder=smooth_polyorder,
    )
    df.attrs["qc"] = {"sampled_frames": sampled_count, "rejected_frames": rejected_count}
    return df


def build_hardware_forecast_inputs(
    trace: pd.DataFrame,
    *,
    temperature_c: float,
    humidity_rh: float,
    window_s: float = FORECAST_WINDOW_S,
) -> ForecastInputs:
    """Build one deployment-safe forecast batch from a hardware trace.

    Only the illumination-normalized ``I_raw`` observations from ``0 <= t <=
    window_s`` and the measured ambient temperature/humidity are exposed.  In
    particular, this adapter never reads ``I_smoothed``, concentration, strip
    identity, or any endpoint/target column.
    """

    import torch
    from interfaces import ForecastInputs

    if not np.isfinite(window_s) or window_s <= 0.0:
        raise ValueError("window_s must be finite and positive")
    if not np.isfinite(temperature_c):
        raise ValueError("temperature_c must be finite")
    if not np.isfinite(humidity_rh) or not 0.0 <= humidity_rh <= 100.0:
        raise ValueError("humidity_rh must be finite and in [0, 100]")

    t, raw = _validated_raw_trace(trace)
    mask = (t >= 0.0) & (t <= float(window_s) + 1e-9)
    if int(np.count_nonzero(mask)) < 2:
        raise ValueError(
            f"hardware forecast window [0, {window_s:g}] s contains fewer "
            "than two raw observations"
        )

    t_early = t[mask]
    raw_early = raw[mask]
    if not np.isfinite(raw_early).all():
        raise ValueError("hardware forecast window contains non-finite I_raw values")

    return ForecastInputs(
        t=torch.as_tensor(t_early, dtype=torch.float32),
        I_early=torch.as_tensor(raw_early[None, :], dtype=torch.float32),
        T_ambient=torch.tensor([float(temperature_c)], dtype=torch.float32),
        RH=torch.tensor([float(humidity_rh)], dtype=torch.float32),
    )


def observed_hardware_endpoint(
    trace: pd.DataFrame,
    *,
    window_start_s: float = HARDWARE_ENDPOINT_START_S,
    window_end_s: float = HARDWARE_ENDPOINT_END_S,
    min_frames: int = MIN_HARDWARE_ENDPOINT_FRAMES,
    max_edge_gap_s: float = MAX_HARDWARE_ENDPOINT_EDGE_GAP_S,
) -> float:
    """Return the prespecified late-window *observed* optical endpoint.

    Hardware truth is the arithmetic mean of finite, illumination-normalized
    ``I_raw`` measurements in ``[window_start_s, window_end_s]``.  This function
    fails closed if the recording does not cover the complete window, has too
    few in-window frames, lacks observations near either window edge, or
    contains a non-finite in-window value.  It deliberately never reads the
    centered ``I_smoothed`` visualization column or simulator state.
    """

    if (
        not np.isfinite(window_start_s)
        or not np.isfinite(window_end_s)
        or window_start_s < 0.0
        or window_end_s <= window_start_s
    ):
        raise ValueError("endpoint window must satisfy 0 <= start < end")
    if isinstance(min_frames, bool) or int(min_frames) != min_frames or min_frames < 1:
        raise ValueError("min_frames must be a positive integer")
    if not np.isfinite(max_edge_gap_s) or max_edge_gap_s < 0.0:
        raise ValueError("max_edge_gap_s must be finite and non-negative")

    t, raw = _validated_raw_trace(trace)
    if t[0] > window_start_s or t[-1] < window_end_s:
        raise ValueError(
            "hardware recording does not cover the complete endpoint window "
            f"[{window_start_s:g}, {window_end_s:g}] s"
        )

    mask = (t >= window_start_s) & (t <= window_end_s)
    t_window = t[mask]
    raw_window = raw[mask]
    if t_window.size < int(min_frames):
        raise ValueError(
            f"endpoint window contains {t_window.size} frames; "
            f"at least {int(min_frames)} are required"
        )
    if not np.isfinite(raw_window).all():
        raise ValueError("endpoint window contains non-finite I_raw values")
    if (
        t_window[0] - window_start_s > max_edge_gap_s
        or window_end_s - t_window[-1] > max_edge_gap_s
    ):
        raise ValueError(
            "endpoint observations do not reach both window edges within "
            f"{max_edge_gap_s:g} s"
        )
    return float(np.mean(raw_window))


def process_lateral_flow_source(
    source: str | Path,
    test_roi: ROI,
    output_csv: str | Path,
    *,
    grey_roi: ROI | None = None,
    folder_fps: float = 30.0,
    max_grey_drift_dn: float = 3.0,
    smooth_window: int = 15,
    smooth_polyorder: int = 3,
    sample_hz: float = 1.0,
    control_roi: ROI | None = None,
    background_roi: ROI | None = None,
    reaction_start_s: float = 0.0,
    include_rejected: bool = False,
) -> pd.DataFrame:
    """Load a source, extract ``I_obs(t)``, save CSV, and return the DataFrame."""

    samples = iter_frames(source, folder_fps=folder_fps, sample_hz=sample_hz)
    df = extract_intensity_timeseries(
        samples,
        test_roi,
        grey_roi=grey_roi,
        max_grey_drift_dn=max_grey_drift_dn,
        smooth_window=smooth_window,
        smooth_polyorder=smooth_polyorder,
        control_roi=control_roi,
        background_roi=background_roi,
        reaction_start_s=reaction_start_s,
        include_rejected=include_rejected,
    )
    save_timeseries_csv(df, output_csv)
    return df


def mean_roi_intensity(frame: np.ndarray, roi: ROI) -> float:
    """Return the mean grayscale digital number inside an ROI."""

    _validate_roi(frame, roi)
    x, y, w, h = roi
    roi_gray = _to_gray(frame)[y : y + h, x : x + w]
    return float(np.mean(roi_gray))


def smooth_intensity(
    intensities: Sequence[float],
    *,
    window_length: int = 15,
    polyorder: int = 3,
) -> np.ndarray:
    """Create a visualization-only centered Savitzky-Golay smooth.

    The default ``window_length=15`` and ``polyorder=3`` preserve local curvature
    and inflection points better than a moving average. For short traces, the
    window is reduced to the largest valid odd length.  Because this centered
    filter reads future samples, its output must never be used as a causal model
    input or as the hardware endpoint target.
    """

    values = np.asarray(intensities, dtype=float)
    if values.ndim != 1:
        raise ValueError("intensities must be one-dimensional")
    if values.size == 0:
        return values.copy()
    if window_length % 2 == 0:
        raise ValueError("Savitzky-Golay window_length must be odd")
    if polyorder < 0:
        raise ValueError("polyorder must be non-negative")
    if window_length <= polyorder:
        raise ValueError("window_length must be greater than polyorder")

    min_window = polyorder + 2
    if min_window % 2 == 0:
        min_window += 1

    def _smooth_segment(segment: np.ndarray) -> np.ndarray:
        effective_window = min(window_length, segment.size)
        if effective_window % 2 == 0:
            effective_window -= 1
        if effective_window < min_window:
            return segment.copy()
        return savgol_filter(
            segment,
            window_length=effective_window,
            polyorder=polyorder,
            mode="interp",
        )

    finite = np.isfinite(values)
    if finite.all():
        return _smooth_segment(values)
    # Rejected/missing observations are NaN. Smooth each contiguous run of
    # finite observations separately so the display never bridges a gap,
    # and keep NaN at rejected positions.
    smoothed = np.full_like(values, np.nan)
    index = 0
    while index < values.size:
        if not finite[index]:
            index += 1
            continue
        end = index
        while end < values.size and finite[end]:
            end += 1
        smoothed[index:end] = _smooth_segment(values[index:end])
        index = end
    return smoothed


def save_timeseries_csv(df: pd.DataFrame, output_csv: str | Path) -> None:
    """Save the intensity DataFrame as CSV."""

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def plot_timeseries(df: pd.DataFrame) -> None:
    """Plot raw intensity and the visualization-only centered smooth."""

    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["t_seconds"], df["I_raw"], "o", ms=3, alpha=0.55, label="raw")
    ax.plot(
        df["t_seconds"],
        df["I_smoothed"],
        "-",
        lw=2,
        label="centered smooth (visualization only)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Intensity (DN)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()


def _validated_raw_trace(trace: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ordered ``t_seconds``/``I_raw`` arrays."""

    if not isinstance(trace, pd.DataFrame):
        raise TypeError("trace must be a pandas DataFrame")
    missing = {"t_seconds", "I_raw"}.difference(trace.columns)
    if missing:
        raise ValueError(f"hardware trace is missing required columns: {sorted(missing)}")
    if trace.empty:
        raise ValueError("hardware trace is empty")

    try:
        t = trace["t_seconds"].to_numpy(dtype=float, copy=True)
        raw = trace["I_raw"].to_numpy(dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("t_seconds and I_raw must be numeric") from exc
    if t.ndim != 1 or raw.ndim != 1 or t.shape != raw.shape:
        raise ValueError("t_seconds and I_raw must be aligned one-dimensional columns")
    if not np.isfinite(t).all():
        raise ValueError("hardware trace contains non-finite timestamps")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("hardware timestamps must be strictly increasing")
    return t, raw


def _load_frame_folder(path: Path, folder_fps: float) -> list[FrameSample]:
    """Legacy list wrapper; new recording paths stream with ``iter_frames``."""
    return list(_iter_frame_folder(path, folder_fps))


def _iter_frame_folder(path: Path, folder_fps: float) -> Iterator[FrameSample]:
    frame_paths = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS | RAW_ARRAY_EXTENSIONS
    )
    if not frame_paths:
        raise ValueError(f"No image or raw .npy frames found in folder: {path}")

    yielded = False
    for idx, frame_path in enumerate(frame_paths):
        if frame_path.suffix.lower() in RAW_ARRAY_EXTENSIONS:
            frame = np.load(frame_path, allow_pickle=False)
            if frame.ndim not in (2, 3) or not np.issubdtype(frame.dtype, np.number):
                raise ValueError(f"Unsupported raw frame array {frame_path}: {frame.shape} {frame.dtype}")
        else:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
        t_ms = _timestamp_ms_from_name(frame_path)
        timestamp_source = "filename"
        if t_ms is None:
            t_ms = 1000.0 * idx / folder_fps
            timestamp_source = "folder_fps_fallback"
        yielded = True
        yield FrameSample(t_ms=float(t_ms), frame=frame, source=str(frame_path),
                          timestamp_source=timestamp_source)
    if not yielded:
        raise ValueError(f"OpenCV could not read any frames in folder: {path}")


def _load_video(path: Path) -> list[FrameSample]:
    """Legacy list wrapper; new recording paths stream with ``iter_frames``."""
    return list(_iter_video(path))


def _iter_video(path: Path) -> Iterator[FrameSample]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    idx = 0
    previous_ms = -np.inf
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            timestamp_source = "video_decoder"
            if not np.isfinite(t_ms) or t_ms < 0 or t_ms <= previous_ms:
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError("Video lacks usable timestamps and nominal frame rate")
                t_ms = 1000.0 * idx / fps
                timestamp_source = "video_fps_fallback"
            if t_ms <= previous_ms:
                raise ValueError("Video timestamps are nonmonotonic even after FPS fallback")
            previous_ms = t_ms
            idx += 1
            yield FrameSample(t_ms=t_ms, frame=frame, source=str(path),
                              timestamp_source=timestamp_source)
    finally:
        cap.release()
    if idx == 0:
        raise ValueError(f"No frames were read from video: {path}")


def _timestamp_ms_from_name(path: Path) -> float | None:
    stem = path.stem.lower()
    ms_match = re.search(r"(\d+(?:\.\d+)?)\s*ms\b", stem)
    if ms_match:
        return float(ms_match.group(1))
    s_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:secs|sec|s)\b", stem)
    if s_match:
        return 1000.0 * float(s_match.group(1))
    return None


def _parse_roi(values: Sequence[int] | None) -> ROI | None:
    if values is None:
        return None
    if len(values) != 4:
        raise ValueError("ROI must contain four values: x y width height")
    x, y, w, h = (int(v) for v in values)
    return (x, y, w, h)


def _to_gray(frame: np.ndarray) -> np.ndarray:
    _require_nonempty_frame(frame)
    if frame.ndim == 2:
        return frame.astype(float, copy=False)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float, copy=False)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY).astype(float, copy=False)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    _require_nonempty_frame(frame)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def _to_uint8_bgr(frame: np.ndarray) -> np.ndarray:
    """Scale uint10/12/16 raw arrays to uint8 for ROI detection only.

    Quantitative ROI intensities continue to use the original sensor values.
    """
    bgr = _as_bgr(frame)
    if bgr.dtype == np.uint8:
        return bgr
    values = bgr.astype(np.float32)
    low, high = np.percentile(values, [1.0, 99.0])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("Raw frame has no usable dynamic range")
    scaled = np.clip((values - low) * (255.0 / (high - low)), 0.0, 255.0)
    return scaled.astype(np.uint8)


def _validate_roi(frame: np.ndarray, roi: ROI) -> None:
    _require_nonempty_frame(frame)
    x, y, w, h = roi
    height, width = frame.shape[:2]
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"Invalid ROI {roi}; expected x>=0, y>=0, w>0, h>0")
    if x + w > width or y + h > height:
        raise ValueError(f"ROI {roi} exceeds frame bounds {(width, height)}")


def _require_nonempty_frame(frame: np.ndarray) -> None:
    if frame is None or frame.size == 0:
        raise ValueError("Frame is empty")


def _make_synthetic_samples(num_frames: int = 60) -> tuple[list[FrameSample], ROI, ROI]:
    rng = np.random.default_rng(7)
    height, width = 180, 320
    test_roi: ROI = (118, 82, 86, 14)
    grey_roi: ROI = (24, 24, 42, 30)
    samples: list[FrameSample] = []

    for idx in range(num_frames):
        frame = np.full((height, width, 3), 232, dtype=np.uint8)
        t_s = idx / 2.0
        grey_dn = 128 + 1.4 * np.sin(idx / 11.0)
        line_dn = 218 - 74 * (1.0 - np.exp(-t_s / 10.0))
        line_dn += 3.0 * np.sin(t_s / 3.3)

        gx, gy, gw, gh = grey_roi
        tx, ty, tw, th = test_roi
        frame[gy : gy + gh, gx : gx + gw] = np.clip(grey_dn, 0, 255)
        frame[ty : ty + th, tx : tx + tw] = np.clip(line_dn, 0, 255)

        noise = rng.normal(0.0, 1.2, size=frame.shape)
        noisy = np.clip(frame.astype(float) + noise, 0, 255).astype(np.uint8)
        samples.append(FrameSample(t_ms=1000.0 * t_s, frame=noisy, source="synthetic"))

    return samples, test_roi, grey_roi


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a lateral-flow test-line intensity time-series.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="Real video, single image, or folder of frames. Missing paths are errors.",
    )
    parser.add_argument(
        "--test-roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Test-line ROI in OpenCV coordinates.",
    )
    parser.add_argument(
        "--grey-roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Grey reference patch ROI. If omitted, the first frame is searched.",
    )
    parser.add_argument(
        "--pick-test-roi",
        action="store_true",
        help="Interactively draw the test-line ROI on the first frame.",
    )
    parser.add_argument(
        "--pick-grey-roi",
        action="store_true",
        help="Interactively draw the grey reference ROI on the first frame.",
    )
    parser.add_argument(
        "--output-csv",
        default="data_pipeline_output.csv",
        help="CSV output path.",
    )
    parser.add_argument("--folder-fps", type=float, default=30.0)
    parser.add_argument("--sample-hz", type=float, default=1.0,
                        help="Maximum selected frame frequency; default 1 Hz.")
    parser.add_argument("--demo", action="store_true",
                        help="Explicitly create simulated self-test data, without a real source.")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib plot.")
    return parser


def main() -> None:
    """Run the pipeline from the command line."""

    args = _build_arg_parser().parse_args()
    source = Path(args.source) if args.source else None
    output_csv = Path(args.output_csv)

    if args.demo:
        if source is not None:
            raise SystemExit("--demo cannot be combined with a source path")
        samples, test_roi, grey_roi = _make_synthetic_samples()
        df = extract_intensity_timeseries(samples, test_roi, grey_roi=grey_roi)
        save_timeseries_csv(df, output_csv)
        print(
            f"Synthetic self-test wrote {len(df)} rows to {output_csv} "
            f"using test_roi={test_roi}, grey_roi={grey_roi}"
        )
    else:
        if source is None or not source.exists():
            raise SystemExit("Provide an existing recording path, or use --demo for simulated data")
        samples = iter_frames(source, folder_fps=args.folder_fps, sample_hz=args.sample_hz)
        first_sample = next(samples)
        first_frame = first_sample.frame
        test_roi = _parse_roi(args.test_roi)
        grey_roi = _parse_roi(args.grey_roi)
        if args.pick_test_roi:
            test_roi = pick_roi_interactive(first_frame, "Select test-line ROI")
        if test_roi is None:
            raise SystemExit(
                "Provide --test-roi X Y W H or use --pick-test-roi for a real source."
            )
        if args.pick_grey_roi:
            grey_roi = pick_roi_interactive(first_frame, "Select grey-reference ROI")
        df = extract_intensity_timeseries(chain([first_sample], samples), test_roi, grey_roi=grey_roi)
        save_timeseries_csv(df, output_csv)
        print(f"Wrote {len(df)} rows to {output_csv}")

    if not args.no_plot:
        plot_timeseries(df)


if __name__ == "__main__":
    main()
