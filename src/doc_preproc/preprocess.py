"""Adaptive, non-destructive document preprocessing and local crop planning."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from ._fast import numpy_warp_bilinear
from .diagnose import (
    _block_percentile_p85,
    _compute_image_stats,
    compute_contrast_score,
    diagnose,
)
from .geometry import AffineTransform2D, _require_finite
from .models import (
    CropPlan,
    GrayImage,
    PreprocessConfig,
    PreprocessResult,
    ProfileName,
    _clamp_pixel,
    validate_profile,
)


def _warp_bilinear(
    gray: GrayImage,
    out_w: int,
    out_h: int,
    transform: AffineTransform2D,
    fill_value: float,
    *,
    clamp_edges: bool = False,
) -> GrayImage:
    inv = transform.invert()
    fast_rows = numpy_warp_bilinear(
        gray.pixels,
        out_w,
        out_h,
        inv.a,
        inv.b,
        inv.tx,
        inv.c,
        inv.d,
        inv.ty,
        fill_value,
        clamp_edges,
    )
    if fast_rows is not None:
        return GrayImage._from_rows_unchecked(fast_rows, out_w, out_h)

    out_rows: list[list[float]] = []
    for y_out in range(out_h):
        row: list[float] = []
        base_x = inv.b * y_out + inv.tx
        base_y = inv.d * y_out + inv.ty
        for x_out in range(out_w):
            src_x = inv.a * x_out + base_x
            src_y = inv.c * x_out + base_y
            row.append(
                gray.sample_bilinear(
                    src_x,
                    src_y,
                    fill=fill_value,
                    clamp_edges=clamp_edges,
                )
            )
        out_rows.append(row)

    return GrayImage._from_rows_unchecked(out_rows, out_w, out_h)


def deskew_image(
    image: GrayImage | Any,
    angle_deg: float,
    fill_value: float | None = None,
    expand: bool = True,
) -> tuple[GrayImage, AffineTransform2D]:
    """Deskew an image by rotating ``-angle_deg`` using bilinear interpolation.

    When ``expand=True`` (default), the output canvas expands to bound all rotated
    pixels without clipping corners on tall receipts, and the translation offset is
    reflected in the returned ``AffineTransform2D``. When ``fill_value is None``,
    the 85th-percentile paper background intensity is used to avoid bright corner
    artifacts on low-contrast scans.
    """
    gray = GrayImage.from_any(image)
    ang = _require_finite(angle_deg, "angle_deg")
    bg_fill = (
        _clamp_pixel(fill_value)
        if fill_value is not None
        else _compute_image_stats(gray).p85
    )

    w, h = gray.width, gray.height
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    rot = AffineTransform2D.rotation(-ang, cx, cy)

    if expand:
        corners = [
            rot.forward(0.0, 0.0),
            rot.forward(float(w - 1), 0.0),
            rot.forward(0.0, float(h - 1)),
            rot.forward(float(w - 1), float(h - 1)),
        ]
        xs = [pt[0] for pt in corners]
        ys = [pt[1] for pt in corners]
        out_w = max(w, int(math.ceil(max(xs) - min(xs) + 1.0)))
        out_h = max(h, int(math.ceil(max(ys) - min(ys) + 1.0)))
        new_cx = (out_w - 1) / 2.0
        new_cy = (out_h - 1) / 2.0
        transform = rot.compose(AffineTransform2D.translation(new_cx - cx, new_cy - cy))
    else:
        out_w, out_h = w, h
        transform = rot

    warped = _warp_bilinear(gray, out_w, out_h, transform, bg_fill, clamp_edges=False)
    return warped, transform


def normalize_illumination(
    image: GrayImage | Any,
    grid_rows: int = 6,
    grid_cols: int = 6,
    target_background: float = 245.0,
) -> GrayImage:
    """Remove uneven lighting/shadows via smooth local background division.

    Non-destructive: preserves continuous grayscale tone without binarization.
    """
    gray = GrayImage.from_any(image)
    target_bg = _clamp_pixel(target_background)
    w, h = gray.width, gray.height
    if w < 4 or h < 4:
        return gray.copy()

    rows = max(2, min(grid_rows, max(2, h // 8)))
    cols = max(2, min(grid_cols, max(2, w // 8)))
    pixels = gray.pixels
    bg_grid: list[list[float]] = []
    row_centers: list[float] = []
    col_centers: list[float] = []

    for r in range(rows):
        y0 = (r * h) // rows
        y1 = max(y0 + 1, ((r + 1) * h) // rows)
        row_centers.append(0.5 * (y0 + y1 - 1))
        grid_row: list[float] = []
        for c in range(cols):
            x0 = (c * w) // cols
            x1 = max(x0 + 1, ((c + 1) * w) // cols)
            if r == 0:
                col_centers.append(0.5 * (x0 + x1 - 1))
            bg_est = _block_percentile_p85(pixels, x0, x1, y0, y1)
            grid_row.append(max(1.0, bg_est))
        bg_grid.append(grid_row)

    def _interp_1d(coord: float, centers: list[float]) -> tuple[int, int, float]:
        if coord <= centers[0]:
            return 0, 0, 0.0
        if coord >= centers[-1]:
            last = len(centers) - 1
            return last, last, 0.0
        for idx in range(len(centers) - 1):
            c0 = centers[idx]
            c1 = centers[idx + 1]
            if c0 <= coord <= c1:
                span = c1 - c0
                frac = (coord - c0) / span if span > 1e-9 else 0.0
                return idx, idx + 1, frac
        last = len(centers) - 1
        return last, last, 0.0

    x_interp = [_interp_1d(float(x), col_centers) for x in range(w)]
    out_rows: list[list[float]] = []

    for y in range(h):
        r0, r1, fy = _interp_1d(float(y), row_centers)
        bg_r0 = bg_grid[r0]
        bg_r1 = bg_grid[r1]
        src_row = pixels[y]
        out_row: list[float] = []
        for x in range(w):
            c0, c1, fx = x_interp[x]
            top = bg_r0[c0] * (1.0 - fx) + bg_r0[c1] * fx
            bottom = bg_r1[c0] * (1.0 - fx) + bg_r1[c1] * fx
            local_bg = max(1.0, top * (1.0 - fy) + bottom * fy)
            val = src_row[x] * (target_bg / local_bg)
            out_row.append(255.0 if val > 255.0 else (0.0 if val < 0.0 else val))
        out_rows.append(out_row)

    return GrayImage._from_rows_unchecked(out_rows, w, h)


def _stretch_contrast_with_flag(
    gray: GrayImage,
    low_quantile: float,
    high_quantile: float,
    out_low: float,
    out_high: float,
    min_span: float,
) -> tuple[GrayImage, bool]:
    """Apply contrast stretch if quantile span meets ``min_span``."""
    low_q = _require_finite(low_quantile, "low_quantile")
    high_q = _require_finite(high_quantile, "high_quantile")
    o_low = _clamp_pixel(out_low)
    o_high = _clamp_pixel(out_high)
    span_thresh = _require_finite(min_span, "min_span")
    if not (0.0 <= low_q < high_q <= 1.0):
        raise ValueError("Quantiles must satisfy 0.0 <= low_quantile < high_quantile <= 1.0.")
    if span_thresh < 0.0:
        raise ValueError("min_span must be non-negative.")

    stats = _compute_image_stats(gray)
    if low_q == 0.005 and high_q == 0.995:
        p_low, p_high = stats.p005, stats.p995
    else:
        from .diagnose import _HIST_BINS, _histogram_quantiles

        hist = [0] * _HIST_BINS
        for row in gray.pixels:
            for v in row:
                b = min(_HIST_BINS - 1, max(0, int(v * 4.0 + 0.5)))
                hist[b] += 1
        p_low, p_high = _histogram_quantiles(hist, gray.width * gray.height, (low_q, high_q))

    span = p_high - p_low
    if span < max(1e-6, span_thresh):
        return gray.copy(), False

    scale = (o_high - o_low) / span
    out_rows: list[list[float]] = []
    for row in gray.pixels:
        out_row: list[float] = []
        for v in row:
            nv = (v - p_low) * scale + o_low
            out_row.append(255.0 if nv > 255.0 else (0.0 if nv < 0.0 else nv))
        out_rows.append(out_row)
    return GrayImage._from_rows_unchecked(out_rows, gray.width, gray.height), True


def stretch_contrast(
    image: GrayImage | Any,
    low_quantile: float = 0.005,
    high_quantile: float = 0.995,
    out_low: float = 10.0,
    out_high: float = 250.0,
    min_span: float = 10.0,
) -> GrayImage:
    """Apply non-destructive linear percentile contrast stretching."""
    gray = GrayImage.from_any(image)
    stretched, _ = _stretch_contrast_with_flag(
        gray,
        low_quantile=low_quantile,
        high_quantile=high_quantile,
        out_low=out_low,
        out_high=out_high,
        min_span=min_span,
    )
    return stretched


def preprocess(
    image: GrayImage | Any,
    profile: ProfileName | str = "receipt",
    config: PreprocessConfig | None = None,
) -> PreprocessResult:
    """Run quality diagnosis and adaptive, non-destructive preprocessing.

    - Never mutates the input image.
    - Clean or degenerate (<4x4, flat) images return ``is_noop=True``.
    - Illumination and contrast normalization run before deskew so rotated
      border fill never distorts image statistics.
    - Post-deskew ``estimated_char_height_px`` is updated in ``result.report``
      (and ``result.post_report``) for direct ``compute_crop_plan()`` chaining.
    """
    validate_profile(profile)
    gray = GrayImage.from_any(image)
    cfg = config if config is not None else PreprocessConfig.for_profile(profile)
    pre_report = diagnose(gray, config=cfg)

    is_flat = "flat_image" in pre_report.unreadable_reasons
    can_illum = gray.width >= 4 and gray.height >= 4
    can_deskew = gray.width >= 8 and gray.height >= 8
    need_illum = (not is_flat) and can_illum and (
        pre_report.illumination_unevenness > cfg.illumination_threshold
    )
    need_contrast = (not is_flat) and (pre_report.contrast_score < cfg.contrast_threshold)
    need_deskew = (not is_flat) and can_deskew and (
        abs(pre_report.skew_angle_deg) > cfg.skew_threshold_deg
    )

    if not (need_deskew or need_illum or need_contrast):
        return PreprocessResult(
            image=gray.copy(),
            report=pre_report,
            transform=AffineTransform2D.identity(),
            applied_transforms=(),
            is_noop=True,
            pre_report=pre_report,
            post_report=pre_report,
        )

    current = gray.copy()
    total_transform = AffineTransform2D.identity()
    applied: list[str] = []

    if need_illum:
        current = normalize_illumination(current)
        applied.append("illumination_normalization")
        if not need_contrast:
            need_contrast = compute_contrast_score(current) < cfg.contrast_threshold

    if need_contrast:
        stretched, did_stretch = _stretch_contrast_with_flag(
            current,
            low_quantile=0.005,
            high_quantile=0.995,
            out_low=10.0,
            out_high=250.0,
            min_span=10.0,
        )
        if did_stretch:
            current = stretched
            applied.append("contrast_normalization")

    if need_deskew:
        current, deskew_tf = deskew_image(
            current,
            pre_report.skew_angle_deg,
            fill_value=cfg.fill_value,
            expand=cfg.expand_deskew,
        )
        total_transform = total_transform.compose(deskew_tf)
        applied.append("deskew")

    if not applied:
        return PreprocessResult(
            image=gray.copy(),
            report=pre_report,
            transform=AffineTransform2D.identity(),
            applied_transforms=(),
            is_noop=True,
            pre_report=pre_report,
            post_report=pre_report,
        )

    post_report = diagnose(current, config=cfg)
    effective_report = replace(
        pre_report,
        estimated_char_height_px=post_report.estimated_char_height_px,
    )
    return PreprocessResult(
        image=current,
        report=effective_report,
        transform=total_transform,
        applied_transforms=tuple(applied),
        is_noop=False,
        pre_report=pre_report,
        post_report=post_report,
    )


def compute_crop_plan(
    bbox: tuple[float, float, float, float],
    image_size: tuple[int, int],
    estimated_char_height_px: float,
    target_char_height_px: float = 28.0,
    padding_ratio: float = 0.15,
    min_scale: float = 0.5,
    max_scale: float = 4.0,
    min_padding_px: float = 0.0,
) -> CropPlan:
    """Compute an optimal padded crop box, scale factor, and exact coordinate transform.

    Coordinate convention:
    ``bbox`` and ``image_size`` use the continuous image domain ``[0, width] x [0, height]``
    where integer pixel centers lie at ``[0, width - 1] x [0, height - 1]`` and
    ``apply_crop_plan`` edge-clamps within ``[0, width] x [0, height]`` so edge-touching
    boxes do not synthesize border fill stripes when upscaled.
    """
    x0, y0, x1, y1 = (_require_finite(v, "bbox") for v in bbox)
    width, height = int(image_size[0]), int(image_size[1])
    est_h = _require_finite(estimated_char_height_px, "estimated_char_height_px")
    tgt_h = _require_finite(target_char_height_px, "target_char_height_px")
    pad_ratio = _require_finite(padding_ratio, "padding_ratio")
    min_sc = _require_finite(min_scale, "min_scale")
    max_sc = _require_finite(max_scale, "max_scale")
    min_pad = _require_finite(min_padding_px, "min_padding_px")

    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive.")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox must satisfy x1 > x0 and y1 > y0.")
    if tgt_h <= 0.0:
        raise ValueError("target_char_height_px must be positive.")
    if pad_ratio < 0.0 or min_pad < 0.0:
        raise ValueError("padding_ratio and min_padding_px must be non-negative.")
    if min_sc <= 0.0 or max_sc < min_sc:
        raise ValueError("Scale bounds must satisfy 0 < min_scale <= max_scale.")

    bw = x1 - x0
    bh = y1 - y0
    pad_x = max(min_pad, bw * pad_ratio)
    pad_y = max(min_pad, bh * pad_ratio)

    px0 = max(0.0, x0 - pad_x)
    py0 = max(0.0, y0 - pad_y)
    px1 = min(float(width), x1 + pad_x)
    py1 = min(float(height), y1 + pad_y)

    if px1 <= px0 or py1 <= py0:
        raise ValueError("Clamped crop bounding box is empty.")

    raw_scale = (tgt_h / est_h) if est_h > 0.0 else 1.0
    scale = max(min_sc, min(max_sc, raw_scale))

    out_w = max(1, int(math.ceil((px1 - px0) * scale)))
    out_h = max(1, int(math.ceil((py1 - py0) * scale)))

    transform = AffineTransform2D.translation(-px0, -py0).compose(
        AffineTransform2D.scale(scale, scale)
    )

    return CropPlan(
        bbox=(px0, py0, px1, py1),
        scale_factor=scale,
        output_size=(out_w, out_h),
        transform=transform,
    )


def apply_crop_plan(
    image: GrayImage | Any,
    plan: CropPlan,
    fill_value: float = 255.0,
) -> GrayImage:
    """Render a ``CropPlan`` using bilinear interpolation with edge clamping on ``[0, W] x [0, H]``."""
    gray = GrayImage.from_any(image)
    fv = _require_finite(fill_value, "fill_value")
    out_w, out_h = plan.output_size
    return _warp_bilinear(gray, out_w, out_h, plan.transform, fv, clamp_edges=True)
