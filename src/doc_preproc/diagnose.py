"""Document image quality diagnosis metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from ._fast import numpy_blur_score
from .models import GrayImage, PreprocessConfig, QualityReport

_HIST_BINS = 1021  # 0..1020 -> exact 0.25 intensity steps covering [0.0, 255.0]


@dataclass(frozen=True)
class _ImageStats:
    mean: float
    std: float
    min_val: float
    max_val: float
    p005: float
    p01: float
    p05: float
    p85: float
    p95: float
    p995: float


def _histogram_quantiles(hist: list[int], total: int, qs: Sequence[float]) -> list[float]:
    """Compute linear-interpolated quantiles from a 1021-bin intensity histogram in O(1)."""
    if total <= 0:
        return [0.0 for _ in qs]
    if total == 1:
        for idx, count in enumerate(hist):
            if count > 0:
                val = idx * 0.25
                return [val for _ in qs]
        return [0.0 for _ in qs]

    # Pre-sort requested targets so a single pass over the 1021 bins resolves all quantiles.
    targets: list[tuple[int, int, float, int]] = []
    for out_idx, q in enumerate(qs):
        pos = q * (total - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, total - 1)
        frac = pos - lo
        targets.append((lo, hi, frac, out_idx))

    lo_vals: dict[int, float] = {}
    hi_vals: dict[int, float] = {}
    cum = 0
    for bin_idx, count in enumerate(hist):
        if count <= 0:
            continue
        prev = cum
        cum += count
        val = bin_idx * 0.25
        for lo, hi, _, out_idx in targets:
            if out_idx not in lo_vals and prev <= lo < cum:
                lo_vals[out_idx] = val
            if out_idx not in hi_vals and prev <= hi < cum:
                hi_vals[out_idx] = val

    out = [0.0] * len(qs)
    for _, _, frac, out_idx in targets:
        lo_v = lo_vals.get(out_idx, 0.0)
        hi_v = hi_vals.get(out_idx, lo_v)
        out[out_idx] = lo_v * (1.0 - frac) + hi_v * frac
    return out


def _compute_image_stats(gray: GrayImage) -> _ImageStats:
    """Compute summary statistics and quantiles in a single O(N) pass (no sorting)."""
    hist = [0] * _HIST_BINS
    sum_v = 0.0
    sum_v2 = 0.0
    min_v = 255.0
    max_v = 0.0
    total = gray.width * gray.height

    for row in gray.pixels:
        for v in row:
            sum_v += v
            sum_v2 += v * v
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
            b = int(v * 4.0 + 0.5)
            if b < 0:
                b = 0
            elif b >= _HIST_BINS:
                b = _HIST_BINS - 1
            hist[b] += 1

    mean = sum_v / total
    var = max(0.0, (sum_v2 / total) - (mean * mean))
    std = math.sqrt(var)
    p005, p01, p05, p85, p95, p995 = _histogram_quantiles(
        hist,
        total,
        (0.005, 0.01, 0.05, 0.85, 0.95, 0.995),
    )
    return _ImageStats(
        mean=mean,
        std=std,
        min_val=min_v,
        max_val=max_v,
        p005=p005,
        p01=p01,
        p05=p05,
        p85=p85,
        p95=p95,
        p995=p995,
    )


def _block_percentile_p85(
    pixels: list[list[float]],
    x0: int,
    x1: int,
    y0: int,
    y1: int,
) -> float:
    """Compute the 85th percentile of a rectangular block in O(block_area) without sorting."""
    hist = [0] * _HIST_BINS
    count = 0
    for y in range(y0, y1):
        row = pixels[y]
        for x in range(x0, x1):
            v = row[x]
            b = int(v * 4.0 + 0.5)
            if b < 0:
                b = 0
            elif b >= _HIST_BINS:
                b = _HIST_BINS - 1
            hist[b] += 1
            count += 1
    return _histogram_quantiles(hist, count, (0.85,))[0]


def compute_blur_score(image: GrayImage | Any) -> float:
    """Estimate sharpness via variance of the discrete 2D Laplacian.

    Higher values indicate sharper edges; values near zero indicate
    severe blur or flat/featureless content.
    """
    gray = GrayImage.from_any(image)
    w, h = gray.width, gray.height
    if w < 3 or h < 3:
        return 0.0

    fast_score = numpy_blur_score(gray.pixels)
    if fast_score is not None:
        return fast_score

    pixels = gray.pixels
    count = (w - 2) * (h - 2)
    sum_l = 0.0
    sum_l2 = 0.0
    for y in range(1, h - 1):
        row_prev = pixels[y - 1]
        row_curr = pixels[y]
        row_next = pixels[y + 1]
        for x in range(1, w - 1):
            lap = (
                row_prev[x]
                + row_next[x]
                + row_curr[x - 1]
                + row_curr[x + 1]
                - 4.0 * row_curr[x]
            )
            sum_l += lap
            sum_l2 += lap * lap

    mean_l = sum_l / count
    var_l = (sum_l2 / count) - (mean_l * mean_l)
    return max(0.0, var_l)


def compute_contrast_score(image: GrayImage | Any) -> float:
    """Compute contrast as the standard deviation of grayscale intensities."""
    gray = GrayImage.from_any(image)
    return _compute_image_stats(gray).std


def compute_illumination_unevenness(
    image: GrayImage | Any,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> float:
    """Measure spatial illumination gradient across a grid of blocks.

    Uses the 85th percentile inside each block as a robust local background
    estimate so that text density differences do not masquerade as shadows.
    Returns ``max(block_bg) - min(block_bg)``.
    """
    gray = GrayImage.from_any(image)
    w, h = gray.width, gray.height
    rows = min(grid_rows, h)
    cols = min(grid_cols, w)
    if rows <= 1 and cols <= 1:
        return 0.0

    block_bgs: list[float] = []
    pixels = gray.pixels
    for r in range(rows):
        y0 = (r * h) // rows
        y1 = ((r + 1) * h) // rows
        if y1 <= y0:
            continue
        for c in range(cols):
            x0 = (c * w) // cols
            x1 = ((c + 1) * w) // cols
            if x1 <= x0:
                continue
            block_bgs.append(_block_percentile_p85(pixels, x0, x1, y0, y1))

    if len(block_bgs) < 2:
        return 0.0
    return max(block_bgs) - min(block_bgs)


def _box_blur_mean(grid: list[list[float]], radius: int) -> list[list[float]]:
    """Compute a separable 2D box-filter local mean in O(H * W)."""
    sh = len(grid)
    sw = len(grid[0])

    # Horizontal pass via prefix sums
    horiz: list[list[float]] = []
    for y in range(sh):
        row = grid[y]
        prefix = [0.0] * (sw + 1)
        acc = 0.0
        for x in range(sw):
            acc += row[x]
            prefix[x + 1] = acc
        h_row = [0.0] * sw
        for x in range(sw):
            x0 = max(0, x - radius)
            x1 = min(sw, x + radius + 1)
            h_row[x] = (prefix[x1] - prefix[x0]) / float(x1 - x0)
        horiz.append(h_row)

    # Vertical pass via prefix sums
    out = [[0.0] * sw for _ in range(sh)]
    col_prefix = [0.0] * (sh + 1)
    for x in range(sw):
        acc = 0.0
        col_prefix[0] = 0.0
        for y in range(sh):
            acc += horiz[y][x]
            col_prefix[y + 1] = acc
        for y in range(sh):
            y0 = max(0, y - radius)
            y1 = min(sh, y + radius + 1)
            out[y][x] = (col_prefix[y1] - col_prefix[y0]) / float(y1 - y0)
    return out


def estimate_skew_angle(
    image: GrayImage | Any,
    max_angle_deg: float = 10.0,
    step_deg: float = 0.5,
    _stats: _ImageStats | None = None,
) -> float:
    """Estimate document micro-skew angle in degrees via shadow-invariant projection variance.

    Uses local-mean background subtraction before projection so smooth diagonal
    shadows do not bias the skew angle estimate. Positive angle means horizontal
    text lines slope downward to the right (clockwise tilt in top-left coordinates).
    Deskewing rotates by ``-skew_angle_deg``.
    """
    gray = GrayImage.from_any(image)
    w, h = gray.width, gray.height
    if w < 8 or h < 8:
        return 0.0

    stats = _stats if _stats is not None else _compute_image_stats(gray)
    if stats.std < 1.0:
        return 0.0

    stride = max(1, max(w, h) // 200)
    pixels = gray.pixels
    grid = [
        [pixels[y][x] for x in range(0, w, stride)]
        for y in range(0, h, stride)
    ]
    sh = len(grid)
    sw = len(grid[0])
    if sw < 4 or sh < 4:
        return 0.0

    radius = max(5, min(sw, sh) // 10)
    local_bg = _box_blur_mean(grid, radius)

    # Extract strokes darker than their local neighborhood.
    strokes: list[tuple[float, float, float]] = []
    cx = (sw - 1) / 2.0
    cy = (sh - 1) / 2.0
    max_stroke = 0.0
    raw_strokes: list[tuple[float, float, float]] = []
    for sy in range(sh):
        g_row = grid[sy]
        bg_row = local_bg[sy]
        dy = sy - cy
        for sx in range(sw):
            diff = bg_row[sx] - g_row[sx]
            if diff > 2.5:
                raw_strokes.append((sx - cx, dy, diff))
                if diff > max_stroke:
                    max_stroke = diff

    if max_stroke < 3.0 or len(raw_strokes) < 10:
        return 0.0

    thresh = max(3.0, 0.2 * max_stroke)
    strokes = [pt for pt in raw_strokes if pt[2] >= thresh]
    if len(strokes) < 10:
        strokes = raw_strokes

    half_diag = int(math.ceil(math.hypot(sw, sh) / 2.0)) + 2
    num_bins = 2 * half_diag + 4

    def _projection_energy(angle_deg: float) -> float:
        rad = math.radians(angle_deg)
        sin_a = math.sin(rad)
        cos_a = math.cos(rad)
        bins = [0.0] * num_bins
        offset = float(half_diag + 1)
        for dx, dy, weight in strokes:
            y_rot = -dx * sin_a + dy * cos_a + offset
            idx = int(math.floor(y_rot))
            if 0 <= idx < num_bins - 1:
                frac = y_rot - idx
                bins[idx] += weight * (1.0 - frac)
                bins[idx + 1] += weight * frac
        return sum(b * b for b in bins)

    step = max(0.1, float(step_deg))
    num_steps = int(round((2.0 * max_angle_deg) / step))
    best_angle = 0.0
    best_energy = _projection_energy(0.0)
    zero_energy = best_energy

    for i in range(num_steps + 1):
        angle = -max_angle_deg + i * step
        energy = _projection_energy(angle)
        if energy > best_energy:
            best_energy = energy
            best_angle = angle

    fine_step = min(0.1, step / 4.0)
    fine_start = max(-max_angle_deg, best_angle - step)
    fine_end = min(max_angle_deg, best_angle + step)
    fine_steps = int(round((fine_end - fine_start) / fine_step))
    for i in range(fine_steps + 1):
        angle = fine_start + i * fine_step
        energy = _projection_energy(angle)
        if energy > best_energy:
            best_energy = energy
            best_angle = angle

    if best_energy <= zero_energy * 1.001:
        return 0.0

    return round(best_angle, 3)


def estimate_char_height_px(
    image: GrayImage | Any,
    _stats: _ImageStats | None = None,
) -> float:
    """Estimate typical character/line stroke height in pixels from horizontal runs."""
    gray = GrayImage.from_any(image)
    w, h = gray.width, gray.height
    if w < 4 or h < 4:
        return 0.0

    stats = _stats if _stats is not None else _compute_image_stats(gray)
    if stats.std < 2.0:
        return 0.0

    ink_thresh = stats.p85 - max(15.0, 0.5 * stats.std)
    min_ink_per_row = max(2, int(0.02 * w))

    runs: list[int] = []
    current_run = 0
    for row in gray.pixels:
        ink_count = 0
        for v in row:
            if v < ink_thresh:
                ink_count += 1
        if ink_count >= min_ink_per_row:
            current_run += 1
        elif current_run > 0:
            runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)

    if not runs:
        return 0.0

    runs.sort()
    mid = len(runs) // 2
    if len(runs) % 2 == 1:
        return float(runs[mid])
    return 0.5 * (runs[mid - 1] + runs[mid])


def diagnose(
    image: GrayImage | Any,
    config: PreprocessConfig | None = None,
) -> QualityReport:
    """Run all lightweight quality diagnostics on a document image.

    Unreadable flags are strictly advisory and never reject an image.
    """
    gray = GrayImage.from_any(image)
    cfg = config if config is not None else PreprocessConfig()

    stats = _compute_image_stats(gray)
    blur_score = compute_blur_score(gray)
    contrast_score = stats.std
    illumination_unevenness = compute_illumination_unevenness(gray)
    skew_angle_deg = estimate_skew_angle(
        gray,
        max_angle_deg=cfg.max_skew_search_deg,
        step_deg=cfg.skew_step_deg,
        _stats=stats,
    )
    estimated_char_height_px = estimate_char_height_px(gray, _stats=stats)
    aspect_ratio = gray.height / float(gray.width)

    reasons: list[str] = []
    if stats.mean < 15.0 and stats.p95 < 30.0:
        reasons.append("crushed_blacks")
    # Guard against false positives on crisp sparse-text scans (e.g. 2% dark ink on bright white paper).
    if (
        stats.mean > 245.0
        and stats.p05 > 235.0
        and stats.p01 > 210.0
        and (stats.min_val > 180.0 or blur_score < 20.0)
    ):
        reasons.append("blown_highlights")
    if contrast_score < 2.0 or (stats.max_val - stats.min_val) < cfg.min_dynamic_range:
        reasons.append("flat_image")
    if blur_score < cfg.blur_unreadable_threshold:
        reasons.append("extreme_blur")

    return QualityReport(
        width=gray.width,
        height=gray.height,
        skew_angle_deg=skew_angle_deg,
        blur_score=blur_score,
        contrast_score=contrast_score,
        illumination_unevenness=illumination_unevenness,
        estimated_char_height_px=estimated_char_height_px,
        aspect_ratio=aspect_ratio,
        unreadable_flag=bool(reasons),
        unreadable_reasons=tuple(reasons),
    )
