"""Automatic cassette regions for phone recordings of Oscar Dengue NS1 cassettes.

Everything is done in a *canonical* view: the frame is turned in 90-degree steps
until the sample wells point RIGHT (liquid flows right to left). Regions found
there are turned back into the original frame's coordinates, exactly.

Detectors (plain-language versions are in docs/AUTO_BATCH.md):
- cassette finder: the saved picture of one cassette is slid over the frame at
  four turns and a few sizes; good matches are cassettes, and the turn that
  matches best tells which way the wells point.
- setup: the surroundings of the cassettes (black printed holder vs sparkly grey
  mat) are compared with one reference frame of each setup.
- control line: along the result window, the band that darkens most between the
  first and last frames, searched only in the downstream part of the window
  where the C line sits (on strong positives the T line can be darker than C).
- test line: placed at a fixed C-to-T distance measured on cassettes where both
  lines show, so buffer-only cassettes get the same placement.
- background: clear membrane midway between the C and T positions.
- grey reference: plain white cassette plastic just downstream of the window.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / "templates" / "auto"
ROI = tuple[int, int, int, int]

COARSE = 0.25
SCALES = tuple(np.round(np.arange(0.65, 1.2501, 0.05), 3))
MIN_MATCH = 0.35            # template correlation below this is not a cassette
SECOND_MIN_MATCH = 0.45
SECOND_RATIO = 0.7      # a second cassette must match at least 70 % as well as the first
MIN_CONTROL_SNR = 4.0       # control-line darkening must stand this far above the strip noise
LINE_WIDTH_PX = 12          # region width across a line (at template scale 1)
BACKGROUND_WIDTH_PX = 20
ACROSS_FRACTION = 0.6       # regions cover the central 60 % of the strip width


# ----------------------------------------------------------- rotations ---

def canonical(gray: np.ndarray, k: int) -> np.ndarray:
    """Turn the frame k quarter-turns counter-clockwise (np.rot90)."""
    return np.rot90(gray, k)


def _shape_before(orig_shape: tuple[int, int], j: int) -> tuple[int, int]:
    h, w = orig_shape[:2]
    return (h, w) if j % 2 == 0 else (w, h)


def rect_to_original(rect, k: int, orig_shape) -> ROI:
    """Map an (x, y, w, h) rectangle from the canonical view back to the original frame."""
    x, y, w, h = (int(v) for v in rect)
    for j in range(k, 0, -1):
        _, width_before = _shape_before(orig_shape, j - 1)
        x, y, w, h = width_before - y - h, x, h, w
    return int(x), int(y), int(w), int(h)


def point_to_original(pt, k: int, orig_shape) -> tuple[float, float]:
    x, y = float(pt[0]), float(pt[1])
    for j in range(k, 0, -1):
        _, width_before = _shape_before(orig_shape, j - 1)
        x, y = width_before - 1 - y, x
    return x, y


def rect_to_canonical(rect, k: int, orig_shape) -> ROI:
    """Inverse of rect_to_original."""
    x, y, w, h = (int(v) for v in rect)
    for j in range(k):
        _, width_before = _shape_before(orig_shape, j)
        x, y, w, h = y, width_before - x - w, h, w
    return int(x), int(y), int(w), int(h)


# ------------------------------------------------------------ template ---

def load_cassette_template(folder: Path = TEMPLATE_DIR) -> tuple[np.ndarray, dict]:
    image = cv2.imread(str(folder / "cassette_canonical.png"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Missing cassette template in {folder}")
    layout = json.loads((folder / "cassette_canonical.json").read_text())
    return image, layout


def load_templates(folder: Path = TEMPLATE_DIR) -> list[tuple[str, np.ndarray, float]]:
    """(name, image, x offset of the main template origin inside this image)."""
    main, layout = load_cassette_template(folder)
    out = [("full", main, 0.0)]
    left = layout.get("left_template")
    if left:
        image = cv2.imread(str(folder / left["file"]), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            out.append(("downstream_half", image, -float(left["origin_offset_x"])))
    for extra in layout.get("extra_templates", []):
        image = cv2.imread(str(folder / extra["file"]), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            out.append((extra["name"], image, -float(extra["origin_offset_x"])))
            if "scale_range" in extra:
                TEMPLATE_SCALE_RANGE[extra["name"]] = tuple(extra["scale_range"])
            if "handicap" in extra:
                TEMPLATE_HANDICAP[extra["name"]] = float(extra["handicap"])
    return out


TEMPLATE_SCALE_RANGE: dict[str, tuple[float, float]] = {}   # templates tied to one camera geometry
TEMPLATE_HANDICAP: dict[str, float] = {}   # subtracted when choosing between templates (raw score is kept)


@dataclass
class Cassette:
    """One detected cassette, in canonical coordinates unless stated."""
    k: int                       # quarter-turns that make the wells point right
    x: float                     # template top-left in the canonical frame
    y: float
    scale: float
    match_score: float
    slot: str = ""
    window: ROI = (0, 0, 0, 0)   # membrane strip, canonical
    well: tuple = (0.0, 0.0, 0.0, 0.0)   # cx, cy, inner r, outer r (canonical)
    grey: ROI = (0, 0, 0, 0)
    control_x: float = float("nan")
    control_snr: float = 0.0
    test_x: float = float("nan")
    test_peak_snr: float = 0.0   # darkening at the expected T position (diagnostic only)
    c_to_t_px: float = float("nan")
    regions: dict = field(default_factory=dict)          # canonical ROIs
    regions_original: dict = field(default_factory=dict)  # original-frame ROIs
    method: str = "auto"
    template: str = ""           # which template picture matched
    confidence: float = 0.0
    notes: list = field(default_factory=list)

    def to_json(self) -> dict:
        data = asdict(self)
        return json.loads(json.dumps(data, default=float))


EDGE_PAD = 0.35  # a cassette may hang off the frame edge by up to this share of the template


def _pad(img: np.ndarray, template_shape) -> tuple[np.ndarray, int, int]:
    py, px = int(template_shape[0] * EDGE_PAD), int(template_shape[1] * EDGE_PAD)
    fill = float(np.median(img))
    return cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=fill), px, py


def _match_all(canon: np.ndarray, template: np.ndarray, scales=SCALES, factor: float = COARSE):
    small = cv2.resize(canon, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    small, _, _ = _pad(small, (template.shape[0] * factor, template.shape[1] * factor))
    out = []
    for s in scales:
        t = cv2.resize(template, None, fx=factor * s, fy=factor * s, interpolation=cv2.INTER_AREA)
        if t.shape[0] >= small.shape[0] or t.shape[1] >= small.shape[1]:
            continue
        res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
        out.append((float(s), res, t.shape))
    return out


def _suppress(maps, x, y, s, full_h, canon):
    """Blank a found (or rejected) cassette position in every template's score map."""
    for name2, image2, offset2, s2, res2 in maps:
        _, px2, py2 = _pad(canon[:1, :1], image2.shape)
        cpx2, cpy2 = int(round(px2 * COARSE)), int(round(py2 * COARSE))
        tx = x - offset2 * s2                    # this template's own origin
        cy0 = int((y - 0.7 * full_h * s) * COARSE) + cpy2
        cy1 = int((y + 0.7 * full_h * s) * COARSE) + cpy2 + 1
        cx0 = int((tx - 0.7 * image2.shape[1] * s2) * COARSE) + cpx2
        cx1 = int((tx + 0.7 * image2.shape[1] * s2) * COARSE) + cpx2 + 1
        res2[max(0, cy0):max(0, cy1), max(0, cx0):max(0, cx1)] = -1.0


def find_cassettes(gray: np.ndarray, templates=None, max_cassettes: int = 2):
    """Find cassettes and the turn k that points their wells right.

    Several templates are tried: the full cassette face (C/T, window, "Sample", well),
    its downstream half (for cassettes whose well end is outside the frame), and
    the same cassette as seen in the black two-slot box (closer camera, different
    lighting). All are in the same canonical coordinates.
    Returns (k, [Cassette, ...]) sorted top to bottom in the canonical view;
    Cassette.x/.y are always the full template's origin.
    """
    if templates is None:
        templates = load_templates()
    elif isinstance(templates, np.ndarray):
        templates = [("full", templates, 0.0)]
    best_k, best_score = 0, -1.0
    per_k = {}
    for k in range(4):
        canon = np.ascontiguousarray(canonical(gray, k))
        entries = []
        for name, image, offset in templates:
            lo, hi = TEMPLATE_SCALE_RANGE.get(name, (0.0, 9.0))
            scales = [x for x in SCALES if lo <= x <= hi]
            for s, res, shp in _match_all(canon, image, scales=scales):
                entries.append((name, image, offset, s, res - TEMPLATE_HANDICAP.get(name, 0.0)))
        per_k[k] = entries
        score = max((float(e[4].max()) for e in entries), default=-1.0)
        if score > best_score:
            best_k, best_score = k, score
    canon = np.ascontiguousarray(canonical(gray, best_k))
    full_h, full_w = templates[0][1].shape
    found: list[Cassette] = []
    maps = [(name, image, offset, s, res.copy()) for name, image, offset, s, res in per_k[best_k]]
    for _ in range(12 * max_cassettes):
        if len(found) >= max_cassettes:
            break
        name, image, offset, s, res = max(maps, key=lambda item: item[4].max())
        score = float(res.max())
        first_eff = (found[0].match_score - TEMPLATE_HANDICAP.get(found[0].template, 0.0)) if found else 0.0
        if score < MIN_MATCH or (found and score < max(SECOND_MIN_MATCH, 0.6 * first_eff)):
            break
        if found and abs(s - found[0].scale) > 0.1:   # cassettes in one holder are the same size
            res[:] = -1.0
            continue
        if found and score < SECOND_RATIO * first_eff:
            break
        padded, px, py = _pad(canon, image.shape)
        cpx, cpy = int(round(px * COARSE)), int(round(py * COARSE))
        yy, xx = np.unravel_index(int(np.argmax(res)), res.shape)
        x, y, s, score = _refine(padded, image, (xx - cpx) / COARSE + px, (yy - cpy) / COARSE + py, s)
        if found and score - TEMPLATE_HANDICAP.get(name, 0.0) < SECOND_RATIO * first_eff:
            _suppress(maps, x - px + offset * s, y - py, s, full_h, canon)
            continue
        x, y = x - px + offset * s, y - py          # -> full-template origin
        if found:
            first = found[0]
            # the slots of a holder sit side by side: same position along the strip,
            # at least one cassette height apart across it
            if (abs(x - first.x) > 0.25 * full_w * first.scale
                    or abs(y - first.y) < 0.9 * full_h * first.scale):
                _suppress(maps, x, y, s, full_h, canon)
                continue
        cassette = Cassette(k=best_k, x=x, y=y, scale=s, match_score=score, template=name)
        cassette.notes.append(f"matched with the {name} template")
        if x < 0 or y < 0 or x + full_w * s > canon.shape[1] or y + full_h * s > canon.shape[0]:
            cassette.notes.append("cassette partly outside the frame")
        found.append(cassette)
        _suppress(maps, x, y, s, full_h, canon)
    found.sort(key=lambda c: c.y)
    return best_k, found


def _refine(canon, template, x0, y0, s0):
    """Full-resolution refinement of a coarse match (+/- 10 px, +/- 0.03 scale)."""
    best = (x0, y0, s0, -1.0)
    for s in (s0 - 0.03, s0 - 0.015, s0, s0 + 0.015, s0 + 0.03):
        t = cv2.resize(template, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        th, tw = t.shape
        pad = 12
        ys, xs = int(round(y0)) - pad, int(round(x0)) - pad
        ys, xs = max(0, ys), max(0, xs)
        ye, xe = min(canon.shape[0], ys + th + 2 * pad), min(canon.shape[1], xs + tw + 2 * pad)
        sub = canon[ys:ye, xs:xe]
        if sub.shape[0] < th or sub.shape[1] < tw:
            continue
        res = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best[3]:
            best = (float(xs + loc[0]), float(ys + loc[1]), float(s), float(score))
    return best


# ------------------------------------------------------------- layout ---

def _profile(img: np.ndarray, rows: tuple[int, int], cols: tuple[int, int], axis: int) -> np.ndarray:
    sub = img[rows[0]:rows[1], cols[0]:cols[1]].astype(float)
    return sub.mean(axis=axis)


def _running_median(values: np.ndarray, width: int) -> np.ndarray:
    half = width // 2
    padded = np.pad(values, half, mode="edge")
    return np.array([np.median(padded[i:i + width]) for i in range(len(values))])


def place_layout(c: Cassette, layout: dict) -> None:
    """Window, well and grey patch from the template layout (canonical coordinates)."""
    s = c.scale
    wx, wy, ww, wh = layout["window_membrane_xywh"]
    c.window = (int(round(c.x + wx * s)), int(round(c.y + wy * s)), int(round(ww * s)), int(round(wh * s)))
    cx, cy = layout["well_center_xy"]
    c.well = (c.x + cx * s, c.y + cy * s, layout["well_inner_radius"] * s, layout["well_outer_radius"] * s)
    gx, gy, gw, gh = layout["grey_plastic_xywh"]
    c.grey = (int(round(c.x + gx * s)), int(round(c.y + gy * s)), int(round(gw * s)), int(round(gh * s)))


def _best_interval(profile: np.ndarray, length: int) -> int:
    """Start index of the run of ``length`` values with the highest mean."""
    length = max(1, min(length, len(profile)))
    cs = np.concatenate([[0.0], np.cumsum(profile)])
    means = (cs[length:] - cs[:-length]) / length
    return int(np.argmax(means))


def align_early(c: Cassette, early: np.ndarray, late: np.ndarray, full_shape=(320, 760)) -> tuple[np.ndarray, tuple]:
    """Shift the early frame so this cassette sits where it is in the late frame.

    Regions are placed on the late frame; if the cassette or phone moved between
    the first and last frames, comparing them pixel by pixel would mix up the
    window and the lines. Phase correlation on the cassette area gives the shift.
    """
    H, W = late.shape
    th, tw = full_shape
    x0, y0 = int(max(0, c.x - 0.1 * tw * c.scale)), int(max(0, c.y - 0.1 * th * c.scale))
    x1, y1 = int(min(W, c.x + 1.1 * tw * c.scale)), int(min(H, c.y + 1.1 * th * c.scale))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return early, (0.0, 0.0)
    a = late[y0:y1, x0:x1].astype(np.float32)
    b = early[y0:y1, x0:x1].astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F))
    if response < 0.1 or max(abs(dx), abs(dy)) < 0.5:
        return early, (0.0, 0.0)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    moved = cv2.warpAffine(early, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if max(abs(dx), abs(dy)) > 2:
        c.notes.append(f"cassette moved {dx:+.0f}/{dy:+.0f} px (across/along) between the first and last frames; "
                       "first frames shifted to match before placing regions")
    return moved, (float(dx), float(dy))


def refine_window(c: Cassette, early: np.ndarray, late: np.ndarray | None = None) -> None:
    """Find the membrane strip near the template's estimate.

    The dry membrane is the brightest strip inside the darker window recess, so
    we look within +/- 45 px for the strip-sized band with the highest mean
    brightness, first across the strip and then along it, on the brighter of the
    (aligned) first frames and the last frames.
    """
    x, y, w, h = c.window
    H, W = early.shape
    img = early if late is None else np.maximum(early, late)
    search = int(round(45 * c.scale))
    xs0, xs1 = max(0, x + int(0.2 * w)), min(W, x + int(0.8 * w))
    r0, r1 = max(0, y - search), min(H, y + h + search)
    if xs1 - xs0 < 5 or r1 - r0 < h:
        c.notes.append("window near the frame edge; template window used")
        return
    rows = img[r0:r1, xs0:xs1].astype(float).mean(axis=1)
    top = r0 + _best_interval(rows, h)
    c0, c1 = max(0, x - search), min(W, x + w + search)
    cols = img[top + h // 4: top + 3 * h // 4, c0:c1].astype(float).mean(axis=0)
    if c1 - c0 < w:
        left = x
        c.notes.append("window partly outside the frame; along-strip position from the template")
    else:
        left = c0 + _best_interval(cols, w)
    shift = (left - x, top - y)
    if max(abs(shift[0]), abs(shift[1])) >= search:
        c.notes.append(f"window search hit its +/-{search} px limit; check the regions")
    c.window = (int(left), int(top), int(w), int(h))
    c.window_shift_from_template = shift


def line_profile(c: Cassette, early: np.ndarray, late: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Darkening (early - late) along the strip, detrended, with its x coordinates."""
    x, y, w, h = c.window
    H, W = late.shape
    across = int(round(h * ACROSS_FRACTION))
    y0 = max(0, y + (h - across) // 2)
    y1 = min(H, y0 + across)
    x0, x1 = max(0, x), min(W, x + w)        # the window may hang off the frame edge
    if y1 - y0 < 1 or x1 - x0 < 5:
        return np.zeros(0), np.zeros(0)
    e = _profile(early, (y0, y1), (x0, x1), axis=0)
    l = _profile(late, (y0, y1), (x0, x1), axis=0)
    d = e - l
    d = d - _running_median(d, max(21, int(41 * c.scale) | 1))
    return np.arange(x0, x1, dtype=float), d


def _peak_snr(xs, d, lo, hi, exclude_px):
    zone = (xs >= lo) & (xs <= hi)
    if zone.sum() < 5:
        return float("nan"), 0.0
    idx = np.flatnonzero(zone)
    j = idx[int(np.argmax(d[idx]))]
    rest = idx[np.abs(xs[idx] - xs[j]) > exclude_px]
    noise = 1.4826 * np.median(np.abs(d[rest] - np.median(d[rest]))) if rest.size > 5 else 1.0
    noise = max(noise, 0.5)
    return float(xs[j]), float(d[j] / noise)


def _band_centre(xs, d, peak_x):
    """Centre of the darkening band around ``peak_x``: the middle of the run of
    positions whose darkening is at least half the peak (sub-pixel by interpolation)."""
    if not np.isfinite(peak_x):
        return peak_x
    j = int(np.argmin(np.abs(xs - peak_x)))
    half = d[j] / 2.0
    if half <= 0:
        return float(peak_x)
    lo = j
    while lo > 0 and d[lo - 1] >= half:
        lo -= 1
    hi = j
    while hi < len(d) - 1 and d[hi + 1] >= half:
        hi += 1
    def edge(i_in, i_out):
        if i_out < 0 or i_out >= len(d) or d[i_in] == d[i_out]:
            return float(xs[i_in])
        return float(xs[i_out] + (half - d[i_out]) * (xs[i_in] - xs[i_out]) / (d[i_in] - d[i_out]))
    return (edge(lo, lo - 1) + edge(hi, hi + 1)) / 2.0


def find_control(c: Cassette, early: np.ndarray, late: np.ndarray, layout: dict) -> None:
    xs, d = line_profile(c, early, late)
    x, _, w, _ = c.window
    lo_f, hi_f = layout["control_search_fraction"]   # measured from the downstream (left) end
    cx, snr = _peak_snr(xs, d, x + lo_f * w, x + hi_f * w, 8 * c.scale)
    cx = _band_centre(xs, d, cx)
    c.control_x, c.control_snr = cx, snr
    # Diagnostic: is there a separate darkening band upstream of C (a visible T line)?
    tx, tsnr = _peak_snr(xs, d, cx + 0.2 * w, x + 0.85 * w, 8 * c.scale) if np.isfinite(cx) else (float("nan"), 0.0)
    tx = _band_centre(xs, d, tx)
    c.test_peak_snr = tsnr
    c.c_to_t_px = float(tx - cx) if np.isfinite(tx) else float("nan")
    c._profile = (xs, d)  # kept for plots/debug only


def place_regions(c: Cassette, c_to_t_px_at_scale1: float) -> None:
    """Final ROIs (canonical) from the control position and the fixed C-to-T distance.

    The distance is stored in template pixels (scale 1) and multiplied by this
    cassette's template scale, so it follows the camera distance.
    """
    x, y, w, h = c.window
    across = max(4, int(round(h * ACROSS_FRACTION)))
    y0 = y + (h - across) // 2
    lw = max(4, int(round(LINE_WIDTH_PX * c.scale)))
    bw = max(4, int(round(BACKGROUND_WIDTH_PX * c.scale)))
    c.test_x = c.control_x + c_to_t_px_at_scale1 * c.scale
    def band(center, width):
        return (int(round(center - width / 2)), y0, width, across)
    c.regions = {"control": band(c.control_x, lw), "test": band(c.test_x, lw),
                 "background": band((c.control_x + c.test_x) / 2, bw), "grey": tuple(c.grey)}


def to_original(c: Cassette, orig_shape) -> None:
    c.regions_original = {k: rect_to_original(v, c.k, orig_shape) for k, v in c.regions.items()}


def assign_slots(cassettes: list[Cassette]) -> None:
    """Wells pointing right: A is the upper cassette, B the lower."""
    for c, slot in zip(sorted(cassettes, key=lambda c: c.y), "ABCD"):
        c.slot = slot


def confidence(c: Cassette) -> float:
    match = np.clip((c.match_score - MIN_MATCH) / (0.75 - MIN_MATCH), 0, 1)
    line = np.clip(c.control_snr / (2 * MIN_CONTROL_SNR), 0, 1)
    return float(round(min(match, line), 3))


# --------------------------------------------------------------- setup ---

def surround_descriptor(gray: np.ndarray, cassettes: list[Cassette], k: int) -> np.ndarray:
    """Histogram of local texture and brightness outside the cassettes (canonical view)."""
    canon = np.ascontiguousarray(canonical(gray, k)).astype(np.float32)
    mask = np.ones(canon.shape, bool)
    template_h, template_w = 320, 760
    for c in cassettes:
        y0 = int(c.y - 0.3 * template_h * c.scale); y1 = int(c.y + 1.3 * template_h * c.scale)
        mask[max(0, y0):max(0, y1), :] = False
    small = cv2.resize(canon, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    mean = cv2.blur(small, (5, 5)); sq = cv2.blur(small * small, (5, 5))
    local_sd = np.sqrt(np.clip(sq - mean * mean, 0, None))
    if m.sum() < 50:
        m = np.ones_like(m)
    h1, _ = np.histogram(small[m], bins=16, range=(0, 256))
    h2, _ = np.histogram(local_sd[m], bins=16, range=(0, 64))
    v = np.concatenate([h1 / max(1, h1.sum()), h2 / max(1, h2.sum())])
    return v


def classify_setup(desc, references: dict[str, np.ndarray]) -> tuple[str, float, dict]:
    """Histogram intersection with each reference; confidence = margin to the runner-up.

    `desc` may be one descriptor or a list of descriptors from frames spread through the video; the
    scores are then averaged, so a few unrepresentative frames (lamp switched off, phone picked up,
    exposure change at the end) cannot decide the setup on their own."""
    descs = desc if isinstance(desc, (list, tuple)) else [desc]
    scores = {name: float(np.mean([np.minimum(d, ref).sum() / 2.0 for d in descs])) for name, ref in references.items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, s1 = ranked[0]
    s2 = ranked[1][1] if len(ranked) > 1 else 0.0
    return best, float(round(s1 - s2, 3)), scores
