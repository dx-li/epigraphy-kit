"""Illumination-compensated ink extraction, normalization, and framed woodblock segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from scipy import ndimage

ImageInput = Union[str, PathLike[str], Image.Image, np.ndarray]


@dataclass(frozen=True)
class ArtifactExtractConfig:
    """Parameters for extracting dark ink strokes from unevenly lit artifact photos.

    Designed for curved porcelain, bronze inscriptions, stone rubbings, and macro
    photographs where global thresholding fails due to strong illumination gradients.
    """

    bg_sigma_frac: float = 0.18
    border_frac: float = 0.04
    percentile: float = 99.2
    threshold_min: float = 18.0
    threshold_frac: float = 0.28
    min_area_px: int = 12
    min_area_frac: float = 0.0012
    dilation_iters: int = 2
    filter_edge_components: bool = True
    edge_y_max_frac: float = 0.85
    edge_y_min_frac: float = 0.10
    edge_x_max_frac: float = 0.90
    edge_x_min_frac: float = 0.10


@dataclass(frozen=True)
class PageExtractConfig:
    """Parameters for extracting continuous ink intensity from aged woodblock scans."""

    bg_sigma: float = 16.0
    noise_floor: float = 10.0
    contrast_scale: float = 55.0
    margin_top: int = 20
    margin_bottom: int = 20
    margin_left: int = 12
    margin_right: int = 12


@dataclass
class SegmentedGlyph:
    """A candidate glyph segmented from a ruled/framed woodblock dictionary page."""

    page: str | int
    half: int
    col: int
    bbox: tuple[int, int, int, int]
    aspect: float
    normalized: np.ndarray


def load_grayscale(image: ImageInput) -> np.ndarray:
    """Load an image path, PIL Image, or numpy array as a 2D float32 grayscale array [0..255]."""
    if isinstance(image, (str, PathLike)):
        with Image.open(Path(image)) as im:
            return np.asarray(im.convert("L"), dtype=np.float32)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("L"), dtype=np.float32)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        # Standard Rec. 601 luma weights for RGB/RGBA arrays
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")
    return arr.astype(np.float32, copy=False)


def _compute_artifact_diff_and_mask(
    arr: np.ndarray,
    config: ArtifactExtractConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = arr.shape
    sigma = max(1.0, max(h, w) * config.bg_sigma_frac)
    bg = ndimage.gaussian_filter(arr, sigma=sigma)
    diff = bg - arr

    by = max(1, int(h * config.border_frac)) if config.border_frac > 0 else 0
    bx = max(1, int(w * config.border_frac)) if config.border_frac > 0 else 0
    valid = np.zeros_like(diff, dtype=bool)
    y_end = max(by + 1, h - by)
    x_end = max(bx + 1, w - bx)
    valid[by:y_end, bx:x_end] = True

    vals = diff[valid]
    if vals.size == 0:
        return diff, np.zeros_like(diff, dtype=bool), 0.0

    hi = float(np.percentile(vals, config.percentile))
    thr = max(config.threshold_min, hi * config.threshold_frac)
    mask = (diff > thr) & valid

    lbl, n = ndimage.label(mask)
    min_area = max(config.min_area_px, int(h * w * config.min_area_frac))
    clean = np.zeros_like(mask)
    for i in range(1, n + 1):
        comp = lbl == i
        if int(comp.sum()) < min_area:
            continue
        if config.filter_edge_components:
            ys, xs = np.where(comp)
            if ys.min() > h * config.edge_y_max_frac or ys.max() < h * config.edge_y_min_frac:
                continue
            if xs.min() > w * config.edge_x_max_frac or xs.max() < w * config.edge_x_min_frac:
                continue
            if ys.mean() > h * 0.88 and ys.max() >= h - by - 2:
                continue
        clean |= comp
    return diff, clean, hi


def extract_artifact_mask(
    image: ImageInput,
    config: ArtifactExtractConfig | None = None,
) -> np.ndarray:
    """Extract a cleaned boolean foreground ink mask from an unevenly lit artifact photo.

    Subtracts a broad local Gaussian background estimate to cancel curved illumination
    gradients, applies an adaptive percentile threshold, and removes dust specks and
    border-hugging shadow components.
    """
    cfg = config or ArtifactExtractConfig()
    arr = load_grayscale(image)
    _, clean, _ = _compute_artifact_diff_and_mask(arr, cfg)
    return clean


def extract_artifact_ink(
    image: ImageInput,
    config: ArtifactExtractConfig | None = None,
) -> np.ndarray:
    """Extract a tightly cropped continuous float32 [0, 1] soft ink map from an artifact photo.

    Raises:
        ValueError: If no foreground ink strokes are detected in the image.
    """
    cfg = config or ArtifactExtractConfig()
    arr = load_grayscale(image)
    diff, clean, hi = _compute_artifact_diff_and_mask(arr, cfg)
    if not clean.any():
        raise ValueError("No foreground ink strokes detected in artifact image.")
    ys, xs = np.where(clean)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    soft_mask = (
        ndimage.binary_dilation(clean, iterations=cfg.dilation_iters)
        if cfg.dilation_iters > 0
        else clean
    )
    ink = np.clip(diff / (hi + 1e-6), 0.0, 1.0) * soft_mask.astype(np.float32)
    return ink[y0:y1, x0:x1].astype(np.float32, copy=False)


def extract_woodblock_page_ink(
    image: ImageInput,
    config: PageExtractConfig | None = None,
) -> np.ndarray:
    """Extract a continuous float32 [0, 1] ink map from a scanned woodblock page.

    Compensates for aged-paper yellowing, foxing, and scanner falloff using a local
    Gaussian background estimate and masks outer page margins where binding shadows
    and running page headers typically sit.
    """
    cfg = config or PageExtractConfig()
    arr = load_grayscale(image)
    bg = ndimage.gaussian_filter(arr, sigma=cfg.bg_sigma)
    ink = np.clip((bg - arr - cfg.noise_floor) / cfg.contrast_scale, 0.0, 1.0).astype(np.float32)
    h, w = ink.shape
    if cfg.margin_top > 0:
        ink[: min(cfg.margin_top, h), :] = 0.0
    if cfg.margin_bottom > 0:
        ink[max(0, h - cfg.margin_bottom) :, :] = 0.0
    if cfg.margin_left > 0:
        ink[:, : min(cfg.margin_left, w)] = 0.0
    if cfg.margin_right > 0:
        ink[:, max(0, w - cfg.margin_right) :] = 0.0
    return ink


def normalize_square(
    mask_or_ink: np.ndarray,
    size: int = 48,
    pad_frac: float = 0.08,
    min_pixels: int = 10,
    binarize_threshold: float | None = None,
) -> tuple[np.ndarray | None, float]:
    """Tightly crop foreground ink, center onto a padded square canvas, and resize.

    Args:
        mask_or_ink: 2D boolean mask or float ink array in [0, 1].
        size: Output square dimension in pixels.
        pad_frac: Padding on each side as a fraction of the glyph's longer dimension.
        min_pixels: Minimum foreground pixel count required to return a valid glyph.
        binarize_threshold: If set (in [0, 1]), threshold the resized output to a bool array.

    Returns:
        Tuple of ``(normalized_array, original_aspect_ratio)``. If the input has fewer
        than ``min_pixels`` foreground pixels, returns ``(None, 1.0)``.
    """
    arr = np.asarray(mask_or_ink)
    if arr.dtype == bool:
        fg = arr
        vals = arr.astype(np.float32)
    else:
        vals = np.clip(arr.astype(np.float32), 0.0, 1.0)
        fg = vals > 0.05

    ys, xs = np.where(fg)
    if ys.size < min_pixels:
        return None, 1.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = vals[y0:y1, x0:x1]
    h, w = crop.shape
    aspect = float(w) / float(h)

    side = max(h, w)
    pad = max(1, int(side * pad_frac))
    canvas_side = side + 2 * pad
    canvas = np.zeros((canvas_side, canvas_side), dtype=np.uint8)
    oy = (canvas_side - h) // 2
    ox = (canvas_side - w) // 2
    canvas[oy : oy + h, ox : ox + w] = np.clip(crop * 255.0, 0, 255).astype(np.uint8)

    im = Image.fromarray(canvas).resize((size, size), Image.Resampling.BILINEAR)
    out = np.asarray(im, dtype=np.float32) / 255.0
    if binarize_threshold is not None:
        out_bool = out > binarize_threshold
        if int(out_bool.sum()) < min_pixels:
            return None, aspect
        return out_bool, aspect
    return out, aspect


def find_woodblock_columns(
    box: np.ndarray,
    line_threshold_frac: float = 0.32,
    min_col_width: int = 24,
    max_col_width: int = 58,
) -> list[tuple[int, int]]:
    """Locate vertical column intervals ``(x0, x1)`` inside a framed woodblock panel.

    Handles faded or missing vertical ruling lines by splitting overly wide spans at
    local minima of the vertical ink projection.
    """
    bh, _ = box.shape
    col_sums = box.sum(axis=0)
    vlines = np.where(col_sums > bh * line_threshold_frac)[0]
    if vlines.size < 2:
        return []

    line_xs: list[tuple[int, int]] = []
    start = prev = int(vlines[0])
    for x in vlines[1:]:
        xi = int(x)
        if xi > prev + 4:
            line_xs.append((start, prev))
            start = xi
        prev = xi
    line_xs.append((start, prev))

    cols: list[tuple[int, int]] = []
    for i in range(len(line_xs) - 1):
        cx0 = line_xs[i][1] + 2
        cx1 = line_xs[i + 1][0] - 2
        cw = cx1 - cx0
        if min_col_width <= cw <= max_col_width:
            cols.append((cx0, cx1))
        elif max_col_width < cw <= max_col_width * 2:
            mid_lo = cx0 + cw // 3
            mid_hi = cx1 - cw // 3
            if mid_hi > mid_lo:
                split = mid_lo + int(np.argmin(col_sums[mid_lo:mid_hi]))
                if split - cx0 >= max(16, min_col_width - 2):
                    cols.append((cx0, split - 1))
                if cx1 - split >= max(16, min_col_width - 2):
                    cols.append((split + 1, cx1))
        elif max_col_width * 2 < cw <= max_col_width * 3:
            step = cw // 3
            s1_lo = max(cx0 + 1, cx0 + step - 8)
            s1_hi = min(cx1 - 1, cx0 + step + 8)
            s2_lo = max(cx0 + 1, cx0 + 2 * step - 8)
            s2_hi = min(cx1 - 1, cx0 + 2 * step + 8)
            if s1_hi > s1_lo and s2_hi > s2_lo:
                s1 = s1_lo + int(np.argmin(col_sums[s1_lo:s1_hi]))
                s2 = s2_lo + int(np.argmin(col_sums[s2_lo:s2_hi]))
                if s1 - cx0 >= 16 and s2 - s1 >= 16 and cx1 - s2 >= 16:
                    cols.extend([(cx0, s1 - 1), (s1 + 1, s2 - 1), (s2 + 1, cx1)])
    return cols


def segment_column_glyphs(
    col_img: np.ndarray,
    min_run_height: int = 8,
    max_single_height: int = 68,
    min_window_height: int = 18,
    max_window_height: int = 75,
    max_merge_gap: int = 10,
) -> list[tuple[int, int]]:
    """Extract vertical glyph windows ``(y0, y1)`` from a binary column strip.

    Uses recursive valley splitting on tall merged runs and pairwise merging of closely
    spaced segments to preserve vertically split radicals (e.g. top-bottom structures).
    """
    bh, _ = col_img.shape
    rproj = col_img.sum(axis=1)
    segs: list[tuple[int, int]] = []
    in_run = False
    rs = 0
    for y in range(bh):
        if rproj[y] > 0 and not in_run:
            rs = y
            in_run = True
        elif rproj[y] == 0 and in_run:
            if y - rs >= min_run_height:
                segs.append((rs, y))
            in_run = False
    if in_run and bh - rs >= min_run_height:
        segs.append((rs, bh))

    refined: list[tuple[int, int]] = []
    stack = list(segs)
    while stack:
        sy0, sy1 = stack.pop(0)
        sh = sy1 - sy0
        if sh <= max_single_height:
            refined.append((sy0, sy1))
        else:
            margin = min(22, sh // 3)
            if sy1 - margin <= sy0 + margin:
                refined.append((sy0, sy1))
                continue
            sub_p = ndimage.gaussian_filter1d(
                rproj[sy0 + margin : sy1 - margin].astype(np.float64), sigma=1.5
            )
            sp = sy0 + margin + int(np.argmin(sub_p))
            if sp <= sy0 or sp >= sy1:
                refined.append((sy0, sy1))
                continue
            stack.insert(0, (sp, sy1))
            stack.insert(0, (sy0, sp))
    refined.sort()

    windows: list[tuple[int, int]] = []
    for i, (sy0, sy1) in enumerate(refined):
        sh = sy1 - sy0
        if min_window_height <= sh <= max_window_height:
            windows.append((sy0, sy1))
        if i + 1 < len(refined):
            ny0, ny1 = refined[i + 1]
            if (ny0 - sy1) <= max_merge_gap and (min_window_height + 4) <= (ny1 - sy0) <= max_window_height:
                windows.append((sy0, ny1))
    return windows


def segment_woodblock_page(
    image: ImageInput,
    page_id: str | int = 0,
    ink_threshold: int = 175,
    norm_size: int = 48,
    split_halves: bool = True,
) -> list[SegmentedGlyph]:
    """Segment candidate archaic glyphs from a ruled/framed woodblock dictionary page."""
    arr = load_grayscale(image)
    h, w = arr.shape
    ink = arr < ink_threshold
    candidates: list[SegmentedGlyph] = []
    halves = [(0, h // 2), (h // 2, h)] if split_halves else [(0, h)]

    for half_idx, (hy0, hy1) in enumerate(halves):
        sub = ink[hy0:hy1, :]
        x_lo = int(w * 0.10)
        x_hi = int(w * 0.90)
        sub_mid = sub[:, x_lo:x_hi]
        row_sums = sub_mid.sum(axis=1)
        frame_rows = np.where(row_sums > (x_hi - x_lo) * 0.42)[0]
        if frame_rows.size < 2:
            continue
        fy0 = int(frame_rows[0]) + 5
        fy1 = int(frame_rows[-1]) - 5
        if fy1 - fy0 < 80:
            continue

        box = sub[fy0:fy1, x_lo:x_hi]
        cols = find_woodblock_columns(box)
        for c_idx, (cx0, cx1) in enumerate(cols):
            cw = cx1 - cx0
            col_img = box[:, cx0:cx1]
            windows = segment_column_glyphs(col_img)
            for sy0, sy1 in windows:
                patch = col_img[sy0:sy1, :]
                ys, xs = np.where(patch)
                if ys.size < 35:
                    continue
                pw = int(xs.max() - xs.min() + 1)
                ph = int(ys.max() - ys.min() + 1)
                if pw < cw * 0.36 or ph < 16:
                    continue
                density = float(ys.size) / float(pw * ph)
                if density > 0.55:
                    continue
                abs_x0 = int(x_lo + cx0 + xs.min())
                abs_x1 = int(x_lo + cx0 + xs.max() + 1)
                abs_y0 = int(hy0 + fy0 + sy0 + ys.min())
                abs_y1 = int(hy0 + fy0 + sy0 + ys.max() + 1)
                norm, aspect = normalize_square(
                    patch, size=norm_size, binarize_threshold=85.0 / 255.0
                )
                if norm is None:
                    continue
                candidates.append(
                    SegmentedGlyph(
                        page=page_id,
                        half=half_idx,
                        col=c_idx,
                        bbox=(abs_x0, abs_y0, abs_x1, abs_y1),
                        aspect=aspect,
                        normalized=norm,
                    )
                )
    return candidates
