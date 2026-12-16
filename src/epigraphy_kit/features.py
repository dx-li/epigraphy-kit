"""Multi-channel FFT ZNCC templates and segmented glyph feature descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

DEFAULT_CHANNEL_WEIGHTS: tuple[float, ...] = (0.55, 0.1125, 0.1125, 0.1125, 0.1125)
DEFAULT_SHIFT_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
)


@dataclass(frozen=True)
class TemplateSpec:
    """A zero-mean unit-norm 5-channel template ready for sliding-window FFT ZNCC."""

    height: int
    width: int
    channels: tuple[np.ndarray, ...]
    weights: tuple[float, ...]
    ink_mass: float


@dataclass(frozen=True)
class GlyphDescriptor:
    """Multi-scale blurred ink + 4-orientation Sobel gradient descriptor for a normalized glyph."""

    blur_fine: np.ndarray
    blur_coarse: np.ndarray
    grad_orient: np.ndarray


def make_multichannel_maps(
    img: np.ndarray,
    ink_sigma: float = 1.0,
    grad_sigma: float = 0.9,
) -> list[np.ndarray]:
    """Build 5 spatial feature channels: smoothed ink + 4 undirected Sobel gradient bins.

    The 4 orientation bins cover ``0°, 45°, 90°, 135°`` (mod 180°) with soft linear
    interpolation so stroke direction similarity degrades smoothly under slight rotation
    or carving irregularity.
    """
    arr = np.asarray(img, dtype=np.float32)
    blurred = ndimage.gaussian_filter(arr, sigma=ink_sigma).astype(np.float32)
    gx = ndimage.sobel(blurred, axis=1)
    gy = ndimage.sobel(blurred, axis=0)
    mag = np.hypot(gx, gy) + 1e-6
    ang = np.mod(np.arctan2(gy, gx), np.pi)

    channels: list[np.ndarray] = [blurred]
    quarter_pi = np.pi / 4.0
    for k in range(4):
        center = k * quarter_pi
        d = np.abs(ang - center)
        d = np.minimum(d, np.pi - d)
        weighted = np.maximum(0.0, 1.0 - d / quarter_pi) * mag
        channels.append(ndimage.gaussian_filter(weighted, sigma=grad_sigma).astype(np.float32))
    return channels


def make_zncc_template(
    crop: np.ndarray,
    target_h: int,
    target_w: int,
    pad: int = 2,
    weights: Sequence[float] = DEFAULT_CHANNEL_WEIGHTS,
    ink_sigma: float = 1.0,
    grad_sigma: float = 0.9,
) -> TemplateSpec:
    """Create a 5-channel zero-mean unit-norm template from a cropped float32 [0, 1] ink map."""
    if len(weights) != 5:
        raise ValueError(f"Expected 5 channel weights, got {len(weights)}")
    inner_h = max(4, target_h - 2 * pad)
    inner_w = max(4, target_w - 2 * pad)
    u8 = np.clip(np.asarray(crop, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    resized = Image.fromarray(u8).resize((inner_w, inner_h), Image.Resampling.BILINEAR)

    canvas = np.zeros((target_h, target_w), dtype=np.float32)
    canvas[pad : pad + inner_h, pad : pad + inner_w] = np.asarray(resized, dtype=np.float32) / 255.0

    raw_chans = make_multichannel_maps(canvas, ink_sigma=ink_sigma, grad_sigma=grad_sigma)
    norm_chans: list[np.ndarray] = []
    for ch in raw_chans:
        zm = ch - float(ch.mean())
        norm = float(np.linalg.norm(zm)) + 1e-6
        norm_chans.append((zm / norm).astype(np.float32))

    return TemplateSpec(
        height=target_h,
        width=target_w,
        channels=tuple(norm_chans),
        weights=tuple(float(w) for w in weights),
        ink_mass=float(canvas.sum()),
    )


def build_multiscale_templates(
    crop: np.ndarray,
    heights: Sequence[int] = (24, 29),
    aspect_factors: Sequence[float] = (0.88, 1.04),
    min_width: int = 14,
    max_width: int = 44,
    pad: int = 2,
    weights: Sequence[float] = DEFAULT_CHANNEL_WEIGHTS,
) -> list[TemplateSpec]:
    """Generate scale- and aspect-tolerant ZNCC templates for a cropped query glyph."""
    ch, cw = crop.shape
    aspect = float(cw) / max(1.0, float(ch))
    seen_sizes: set[tuple[int, int]] = set()
    templates: list[TemplateSpec] = []
    for th in heights:
        for af in aspect_factors:
            tw = max(min_width, min(max_width, int(round(th * aspect * af))))
            key = (int(th), int(tw))
            if key in seen_sizes:
                continue
            seen_sizes.add(key)
            templates.append(
                make_zncc_template(crop, target_h=key[0], target_w=key[1], pad=pad, weights=weights)
            )
    return templates


def _pool_2d(arr: np.ndarray, grid: int) -> np.ndarray:
    h, w = arr.shape
    if h == grid and w == grid:
        return arr
    if h % grid == 0 and w % grid == 0:
        return arr.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3))
    im = Image.fromarray(arr.astype(np.float32), mode="F").resize(
        (grid, grid), Image.Resampling.BILINEAR
    )
    return np.asarray(im, dtype=np.float32)


def compute_glyph_descriptor(
    arr: np.ndarray,
    sigma_fine: float = 1.8,
    sigma_coarse: float = 3.2,
    pool_blur: int | None = 24,
    pool_grad: int = 12,
) -> GlyphDescriptor:
    """Compute a shift-tolerant descriptor for a normalized square glyph image.

    Combines:
      1. Fine-scale zero-mean Gaussian-blurred ink (captures local stroke geometry and whitespace).
      2. Coarse-scale zero-mean Gaussian-blurred ink (captures global mass balance).
      3. Pooled 4-orientation Sobel gradient magnitudes (captures directional stroke layout).
    """
    f = np.asarray(arr, dtype=np.float32)
    b1 = ndimage.gaussian_filter(f, sigma=sigma_fine)
    b1z = b1 - float(b1.mean())
    b1z /= float(np.linalg.norm(b1z)) + 1e-6

    b2 = ndimage.gaussian_filter(f, sigma=sigma_coarse)
    b2z = b2 - float(b2.mean())
    b2z /= float(np.linalg.norm(b2z)) + 1e-6

    gx = ndimage.sobel(b1, axis=1)
    gy = ndimage.sobel(b1, axis=0)
    mag = np.hypot(gx, gy) + 1e-6
    ang = np.mod(np.arctan2(gy, gx), np.pi)

    quarter_pi = np.pi / 4.0
    bins: list[np.ndarray] = []
    for k in range(4):
        center = k * quarter_pi
        d = np.abs(ang - center)
        d = np.minimum(d, np.pi - d)
        w = np.maximum(0.0, 1.0 - d / quarter_pi) * mag
        bins.append(_pool_2d(w, pool_grad))

    gvec = np.concatenate([b.ravel() for b in bins]).astype(np.float32)
    gvec -= float(gvec.mean())
    gvec /= float(np.linalg.norm(gvec)) + 1e-6

    if pool_blur is not None:
        v1 = _pool_2d(b1z, pool_blur).ravel().astype(np.float32)
        v1 /= float(np.linalg.norm(v1)) + 1e-6
        v2 = _pool_2d(b2z, pool_blur).ravel().astype(np.float32)
        v2 /= float(np.linalg.norm(v2)) + 1e-6
    else:
        v1 = b1z.ravel().astype(np.float32)
        v2 = b2z.ravel().astype(np.float32)

    return GlyphDescriptor(blur_fine=v1, blur_coarse=v2, grad_orient=gvec)


def shift_image(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2D array by ``(dy, dx)`` with zero padding along vacated edges."""
    if dy == 0 and dx == 0:
        return arr.copy()
    shifted = np.roll(np.roll(arr, dy, axis=0), dx, axis=1)
    if dy > 0:
        shifted[:dy, :] = 0
    elif dy < 0:
        shifted[dy:, :] = 0
    if dx > 0:
        shifted[:, :dx] = 0
    elif dx < 0:
        shifted[:, dx:] = 0
    return shifted


def score_descriptor_batch(
    matrix_fine: np.ndarray,
    matrix_coarse: np.ndarray,
    matrix_grad: np.ndarray,
    aspects: np.ndarray,
    query_norm: np.ndarray,
    query_aspect: float,
    shift_offsets: Sequence[tuple[int, int]] = DEFAULT_SHIFT_OFFSETS,
    weights: tuple[float, float, float] = (0.45, 0.25, 0.30),
    aspect_tolerance: float = 1.5,
    aspect_penalty: float = 0.08,
    pool_blur: int | None = 24,
    pool_grad: int = 12,
) -> np.ndarray:
    """Score a normalized query glyph against a stacked matrix of candidate descriptors."""
    n = matrix_fine.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)

    w1, w2, wg = weights
    best = np.full(n, -9.0, dtype=np.float32)
    for dy, dx in shift_offsets:
        shifted = shift_image(query_norm, dy, dx)
        desc = compute_glyph_descriptor(shifted, pool_blur=pool_blur, pool_grad=pool_grad)
        sc = (
            w1 * (matrix_fine @ desc.blur_fine)
            + w2 * (matrix_coarse @ desc.blur_coarse)
            + wg * (matrix_grad @ desc.grad_orient)
        )
        best = np.maximum(best, sc)

    safe_qasp = max(1e-3, float(query_aspect))
    safe_aspects = np.maximum(1e-3, np.asarray(aspects, dtype=np.float32))
    ar = np.maximum(safe_aspects / safe_qasp, safe_qasp / safe_aspects)
    best = best - np.maximum(0.0, ar - aspect_tolerance) * aspect_penalty
    return best.astype(np.float32, copy=False)
