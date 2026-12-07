"""Optional vectorized backend using numpy/Pillow when installed.

All functions safely return ``None`` when optional dependencies are absent so
the pure-Python core remains zero-dependency.
"""

from __future__ import annotations

from typing import Any, cast

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - tested via fallback toggle
    _np = None  # type: ignore[assignment]

try:
    from PIL import Image as _PilImage  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _PilImage = None  # type: ignore[assignment]


def has_numpy() -> bool:
    """Return True if numpy is available for accelerated operations."""
    return _np is not None


def _arr_to_luma_2d(arr: Any) -> Any:
    """Convert a validated 2D/3D numeric numpy array into clamped float64 2D."""
    assert _np is not None
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"Expected numeric array dtype, got {arr.dtype!r}.")
    if arr.ndim == 2:
        out = arr.astype(_np.float64, copy=False)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            out = arr[:, :, 0].astype(_np.float64, copy=False)
        elif channels >= 3:
            rgb = arr[:, :, :3].astype(_np.float64, copy=False)
            out = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(
            f"Expected a 2D grayscale or 3D RGB array, got shape {arr.shape!r}."
        )

    if out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError("Image width and height must be positive.")
    if not _np.isfinite(out).all():
        raise ValueError("Image pixels must be finite (no NaN or inf).")
    return _np.clip(out, 0.0, 255.0)


def try_numpy_to_gray_rows(obj: Any) -> tuple[list[list[float]], int, int] | None:
    """Convert a numpy ``ndarray`` directly to 2D float rows without 3D list bloat."""
    if _np is None or not isinstance(obj, _np.ndarray):
        return None
    luma = _arr_to_luma_2d(obj)
    h, w = int(luma.shape[0]), int(luma.shape[1])
    return luma.tolist(), w, h


def try_pil_to_gray_rows(obj: Any) -> tuple[list[list[float]], int, int] | None:
    """Convert a ``PIL.Image.Image`` to 2D float rows if Pillow is installed."""
    if _PilImage is None or not isinstance(obj, _PilImage.Image):
        return None
    gray_img = obj.convert("L") if obj.mode != "L" else obj
    w, h = gray_img.size
    if w <= 0 or h <= 0:
        raise ValueError("Image width and height must be positive.")
    if _np is not None:
        arr = _np.asarray(gray_img, dtype=_np.float64)
        return arr.tolist(), w, h
    raw = list(gray_img.getdata())
    rows = [[float(raw[y * w + x]) for x in range(w)] for y in range(h)]
    return rows, w, h


def numpy_blur_score(pixels: list[list[float]]) -> float | None:
    """Vectorized 2D Laplacian variance using numpy."""
    if _np is None:
        return None
    arr = _np.asarray(pixels, dtype=_np.float64)
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return max(0.0, float(_np.var(lap)))


def numpy_warp_bilinear(
    pixels: list[list[float]],
    out_w: int,
    out_h: int,
    inv_a: float,
    inv_b: float,
    inv_tx: float,
    inv_c: float,
    inv_d: float,
    inv_ty: float,
    fill_value: float,
    clamp_edges: bool,
) -> list[list[float]] | None:
    """Vectorized bilinear warp using numpy."""
    if _np is None:
        return None
    src = _np.asarray(pixels, dtype=_np.float64)
    h, w = src.shape
    xs = _np.arange(out_w, dtype=_np.float64)
    ys = _np.arange(out_h, dtype=_np.float64)[:, None]
    src_x = inv_a * xs[None, :] + inv_b * ys + inv_tx
    src_y = inv_c * xs[None, :] + inv_d * ys + inv_ty

    if clamp_edges:
        in_bounds = (
            (src_x >= 0.0) & (src_x <= float(w)) & (src_y >= 0.0) & (src_y <= float(h))
        )
        sx = _np.clip(src_x, 0.0, float(w - 1))
        sy = _np.clip(src_y, 0.0, float(h - 1))
    else:
        in_bounds = (
            (src_x >= 0.0)
            & (src_x <= float(w - 1))
            & (src_y >= 0.0)
            & (src_y <= float(h - 1))
        )
        sx = _np.clip(src_x, 0.0, float(w - 1))
        sy = _np.clip(src_y, 0.0, float(h - 1))

    x0 = _np.floor(sx).astype(_np.intp)
    y0 = _np.floor(sy).astype(_np.intp)
    x1 = _np.minimum(x0 + 1, w - 1)
    y1 = _np.minimum(y0 + 1, h - 1)

    fx = sx - x0
    fy = sy - y0

    top = src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx
    bottom = src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx
    sampled = top * (1.0 - fy) + bottom * fy
    result = _np.where(in_bounds, sampled, float(fill_value))
    return cast(list[list[float]], _np.clip(result, 0.0, 255.0).tolist())
