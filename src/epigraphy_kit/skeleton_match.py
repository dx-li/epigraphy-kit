"""Skeleton-normalized 8-orientation gradient matcher and split-register part matcher."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from epigraphy_kit.features import DEFAULT_SHIFT_OFFSETS, _pool_2d, shift_image
from epigraphy_kit.preprocess import ArtifactExtractConfig, ImageInput, extract_artifact_mask

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize

    HAS_SKIMAGE = True
except ImportError:  # pragma: no cover - exercised via explicit fallback test
    _skimage_skeletonize = None
    HAS_SKIMAGE = False

ColorImageInput = Union[ImageInput, bytes, bytearray]


@dataclass(frozen=True)
class SkeletonConfig:
    """Parameters for aspect-stretched skeletonization and 8-orientation gradient matching."""

    size: int = 48
    pad: int = 4
    dilate_iters: int = 1
    resize_threshold: int = 90
    min_pixels: int = 12
    min_skeleton_pixels: int = 8
    blur_sigma: float = 1.6
    blur_pool: int = 24
    dist_sigma: float = 2.6
    dist_pool: int = 16
    orient_bins: int = 8
    orient_pool: int = 8
    weights: tuple[float, float, float] = (0.40, 0.25, 0.35)
    shift_offsets: tuple[tuple[int, int], ...] = DEFAULT_SHIFT_OFFSETS
    aspect_tolerance: float = 1.8
    aspect_penalty: float = 0.06

    @property
    def vector_dim(self) -> int:
        return (
            self.blur_pool * self.blur_pool
            + self.dist_pool * self.dist_pool
            + self.orient_bins * self.orient_pool * self.orient_pool
        )


@dataclass(frozen=True)
class SkeletonDescriptor:
    """Normalized skeleton descriptor combining blurred ink, distance field, and 8-orientation HOG."""

    blur: np.ndarray
    soft_dist: np.ndarray
    grad_orient: np.ndarray

    def to_weighted_vector(
        self, weights: tuple[float, float, float] = (0.40, 0.25, 0.35)
    ) -> np.ndarray:
        """Concatenate weighted channels into a single candidate row vector."""
        w_blur, w_dist, w_grad = weights
        return np.concatenate(
            [self.blur * w_blur, self.soft_dist * w_dist, self.grad_orient * w_grad]
        ).astype(np.float32)

    def to_query_vector(self) -> np.ndarray:
        """Concatenate unit-norm channels for direct dot product against weighted candidate rows."""
        return np.concatenate([self.blur, self.soft_dist, self.grad_orient]).astype(np.float32)


@dataclass(frozen=True)
class PartCandidate:
    """A candidate glyph supplied to the split-register (upper/lower) part matcher."""

    label: str
    mask: np.ndarray
    char: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PartMatch:
    """Split-register match score breaking out upper, lower, and joint register similarity."""

    label: str
    char: str
    source: str
    upper_score: float
    lower_score: float
    joint_score: float
    upper_aspect: float
    lower_aspect: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "label": self.label,
            "char": self.char,
            "source": self.source,
            "upper_score": round(float(self.upper_score), 4),
            "lower_score": round(float(self.lower_score), 4),
            "joint_score": round(float(self.joint_score), 4),
            "upper_aspect": round(float(self.upper_aspect), 3),
            "lower_aspect": round(float(self.lower_aspect), 3),
        }
        if self.char:
            out["codepoint"] = f"U+{ord(self.char[0]):04X}"
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class SplitRegisterResult:
    """Top upper-register, lower-register, and joint combined-register skeleton hits."""

    upper_hits: list[PartMatch]
    lower_hits: list[PartMatch]
    joint_hits: list[PartMatch]

    def to_dict(self) -> dict[str, object]:
        return {
            "upper_hits": [h.to_dict() for h in self.upper_hits],
            "lower_hits": [h.to_dict() for h in self.lower_hits],
            "joint_hits": [h.to_dict() for h in self.joint_hits],
        }


def _zhang_suen_thin(binary: np.ndarray) -> np.ndarray:
    """Pure-NumPy Zhang-Suen morphological thinning fallback when scikit-image is absent."""
    img = np.pad(np.asarray(binary, dtype=bool), 1, mode="constant", constant_values=False)
    while True:
        changed = False
        for step in (0, 1):
            p1 = img[1:-1, 1:-1]
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]

            neighbors = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            transitions = (
                ((~p2) & p3).astype(np.uint8)
                + ((~p3) & p4).astype(np.uint8)
                + ((~p4) & p5).astype(np.uint8)
                + ((~p5) & p6).astype(np.uint8)
                + ((~p6) & p7).astype(np.uint8)
                + ((~p7) & p8).astype(np.uint8)
                + ((~p8) & p9).astype(np.uint8)
                + ((~p9) & p2).astype(np.uint8)
            )
            if step == 0:
                cond3 = (~p2) | (~p4) | (~p6)
                cond4 = (~p4) | (~p6) | (~p8)
            else:
                cond3 = (~p2) | (~p4) | (~p8)
                cond4 = (~p2) | (~p6) | (~p8)

            remove = p1 & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond3 & cond4
            if np.any(remove):
                img[1:-1, 1:-1] &= ~remove
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def skeletonize_mask(mask: np.ndarray, *, use_skimage: bool = True) -> np.ndarray:
    """Thin a 2D boolean foreground mask to 1-pixel topological centerlines.

    Uses ``skimage.morphology.skeletonize`` when ``scikit-image`` is installed,
    and falls back to pure-NumPy Zhang-Suen thinning otherwise.
    """
    binary = np.asarray(mask, dtype=bool)
    if use_skimage and _skimage_skeletonize is not None:
        return np.asarray(_skimage_skeletonize(binary), dtype=bool)
    return _zhang_suen_thin(binary)


def load_min_rgb_channel(image: ColorImageInput) -> np.ndarray:
    """Load an image and take ``min(R, G, B)`` so vermilion red seal ink matches black ink.

    Red vermilion seal impressions (high R, low G and B) lose contrast under standard
    Rec. 601 grayscale conversion, whereas ``min(R, G, B)`` maps both red and black
    ink to similarly low intensities against light paper.
    """
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        return np.min(rgb, axis=2)
    if isinstance(image, (str, PathLike)):
        with Image.open(Path(image)) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        return np.min(rgb, axis=2)
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        return np.min(rgb, axis=2)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        return np.min(arr[..., :3], axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")
    return arr.astype(np.float32, copy=False)


def binarize_color_glyph(
    image: ColorImageInput,
    bg_sigma_frac: float = 0.25,
    inverted_bg_threshold: float = 95.0,
    percentile: float = 99.0,
    min_contrast: float = 20.0,
    threshold_min: float = 18.0,
    threshold_frac: float = 0.36,
    border_trim: int = 2,
    min_dim: int = 12,
) -> np.ndarray | None:
    """Binarize a color or grayscale glyph image using the ``min(R, G, B)`` channel.

    Automatically detects inverted (white-on-black) rubbings vs dark-on-light paper
    and handles red vermilion seal ink identically to black woodblock ink.
    """
    lum = load_min_rgb_channel(image)
    h, w = lum.shape
    if h < min_dim or w < min_dim:
        return None

    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    bg_med = float(np.median(border))
    if bg_med < inverted_bg_threshold:
        diff = lum - bg_med
    else:
        bg = ndimage.gaussian_filter(lum, sigma=max(1.0, max(h, w) * bg_sigma_frac))
        diff = bg - lum

    hi = float(np.percentile(diff, percentile))
    if hi < min_contrast:
        return None

    mask = diff > max(threshold_min, hi * threshold_frac)
    if border_trim > 0 and h > 16 and w > 16:
        mask[:border_trim, :] = False
        mask[-border_trim:, :] = False
        mask[:, :border_trim] = False
        mask[:, -border_trim:] = False
    return mask


def normalize_stretch_skeleton(
    mask: np.ndarray,
    config: SkeletonConfig | None = None,
) -> tuple[np.ndarray | None, float]:
    """Tight-crop, aspect-stretch into a padded square, skeletonize, and uniformly dilate.

    Aspect-stretching removes empty side-bar whitespace artifacts on tall narrow seal
    glyphs, while skeletonizing + uniform dilation eliminates brush thickness differences
    between woodblock carving, vermilion red seals, Han bronze impressions, and painted porcelain.

    Returns:
        Tuple ``(thick_skeleton_float32, original_aspect_ratio)``. Returns ``(None, aspect)``
        if the input has too few foreground pixels.
    """
    cfg = config or SkeletonConfig()
    arr = np.asarray(mask)
    fg = arr if arr.dtype == bool else (arr > 0.05)

    ys, xs = np.where(fg)
    if ys.size < cfg.min_pixels:
        return None, 1.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = fg[y0:y1, x0:x1]
    h, w = crop.shape
    aspect = float(w) / float(h)

    inner = max(4, cfg.size - 2 * cfg.pad)
    im = Image.fromarray(crop.astype(np.uint8) * 255).resize(
        (inner, inner), Image.Resampling.BILINEAR
    )
    canvas = np.zeros((cfg.size, cfg.size), dtype=bool)
    canvas[cfg.pad : cfg.pad + inner, cfg.pad : cfg.pad + inner] = (
        np.asarray(im, dtype=np.uint8) > cfg.resize_threshold
    )
    if int(canvas.sum()) < cfg.min_pixels:
        return None, aspect

    skel = skeletonize_mask(canvas)
    if int(skel.sum()) < cfg.min_skeleton_pixels:
        skel = canvas

    if cfg.dilate_iters > 0:
        thick = ndimage.binary_dilation(skel, iterations=cfg.dilate_iters).astype(np.float32)
    else:
        thick = skel.astype(np.float32)
    return thick, aspect


def compute_skeleton_descriptor(
    thick_skeleton: np.ndarray,
    config: SkeletonConfig | None = None,
) -> SkeletonDescriptor:
    """Compute fine blurred skeleton, distance-field soft overlap, and 8-orientation Sobel HOG.

    Default dimensions (for ``size=48``):
      - ``blur``: ``24 x 24 = 576``
      - ``soft_dist``: ``16 x 16 = 256``
      - ``grad_orient``: ``8 x 8 x 8 = 512``
      - Total concatenated vector: ``1344`` float32 elements.
    """
    cfg = config or SkeletonConfig()
    thick = np.asarray(thick_skeleton, dtype=np.float32)

    # 1. Fine Gaussian-blurred skeleton
    b1 = ndimage.gaussian_filter(thick, sigma=cfg.blur_sigma).astype(np.float32)
    b1z = b1 - float(b1.mean())
    b1s = _pool_2d(b1z, cfg.blur_pool).ravel().astype(np.float32)
    b1s /= float(np.linalg.norm(b1s)) + 1e-6

    # 2. Euclidean distance-field soft overlap reward
    dt = ndimage.distance_transform_edt(thick < 0.5)
    soft = np.exp(-(dt ** 2) / (2.0 * (cfg.dist_sigma ** 2))).astype(np.float32)
    softz = soft - float(soft.mean())
    softs = _pool_2d(softz, cfg.dist_pool).ravel().astype(np.float32)
    softs /= float(np.linalg.norm(softs)) + 1e-6

    # 3. 8-orientation undirected Sobel gradient histogram (mod pi)
    gx = ndimage.sobel(b1, axis=1)
    gy = ndimage.sobel(b1, axis=0)
    mag = np.hypot(gx, gy) + 1e-6
    ang = np.mod(np.arctan2(gy, gx), np.pi)

    bin_width = np.pi / float(cfg.orient_bins)
    bins: list[np.ndarray] = []
    for k in range(cfg.orient_bins):
        center = k * bin_width
        d = np.abs(ang - center)
        d = np.minimum(d, np.pi - d)
        w = np.maximum(0.0, 1.0 - d / bin_width) * mag
        bins.append(_pool_2d(w.astype(np.float32), cfg.orient_pool))

    gv = np.concatenate([b.ravel() for b in bins]).astype(np.float32)
    gv -= float(gv.mean())
    gv /= float(np.linalg.norm(gv)) + 1e-6

    return SkeletonDescriptor(blur=b1s, soft_dist=softs, grad_orient=gv)


def score_skeleton_matrix(
    matrix: np.ndarray,
    aspects: np.ndarray,
    query_thick: np.ndarray,
    query_aspect: float,
    config: SkeletonConfig | None = None,
) -> np.ndarray:
    """Score a skeletonized query against a stacked weighted candidate matrix with shift tolerance."""
    cfg = config or SkeletonConfig()
    n = matrix.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)

    best = np.full(n, -9.0, dtype=np.float32)
    for dy, dx in cfg.shift_offsets:
        shifted = shift_image(query_thick, dy, dx)
        desc = compute_skeleton_descriptor(shifted, cfg)
        qvec = desc.to_query_vector()
        best = np.maximum(best, matrix @ qvec)

    safe_qasp = max(1e-3, float(query_aspect))
    safe_aspects = np.maximum(1e-3, np.asarray(aspects, dtype=np.float32))
    ar = np.maximum(safe_aspects / safe_qasp, safe_qasp / safe_aspects)
    best = best - np.maximum(0.0, ar - cfg.aspect_tolerance) * cfg.aspect_penalty
    return best.astype(np.float32, copy=False)


def split_register_masks(
    mask: np.ndarray,
    upper_frac: float = 0.55,
    lower_frac: float = 0.55,
    min_pixels: int = 8,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Tight-crop a foreground mask and split into overlapping upper and lower registers.

    Overlapping vertical registers (default top 55% and bottom 55%) tolerate moderate
    vertical compression/stretching and let compound glyphs (e.g. ``⿱`` / ``⿳``)
    be matched independently on their top and bottom structural radicals.
    """
    if not (0.1 <= upper_frac <= 1.0) or not (0.1 <= lower_frac <= 1.0):
        raise ValueError("upper_frac and lower_frac must lie in [0.1, 1.0].")

    arr = np.asarray(mask)
    fg = arr if arr.dtype == bool else (arr > 0.05)
    ys, xs = np.where(fg)
    if ys.size < min_pixels:
        return None, None

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = fg[y0:y1, x0:x1]
    h = crop.shape[0]

    upper_end = max(1, min(h, int(math.ceil(h * upper_frac))))
    lower_start = max(0, min(h - 1, int(math.floor(h * (1.0 - lower_frac)))))

    upper = crop[:upper_end, :]
    lower = crop[lower_start:, :]
    upper_out = upper if int(upper.sum()) >= min_pixels else None
    lower_out = lower if int(lower.sum()) >= min_pixels else None
    return upper_out, lower_out


def _extract_query_mask(
    query_image: ColorImageInput,
    *,
    pre_extracted_mask: bool = False,
    color_mode: bool = False,
    artifact_config: ArtifactExtractConfig | None = None,
) -> np.ndarray:
    if pre_extracted_mask:
        return np.asarray(query_image, dtype=bool)
    if color_mode:
        mask = binarize_color_glyph(query_image)
        if mask is None:
            raise ValueError("Could not binarize color query glyph (insufficient contrast or size).")
        return mask
    if isinstance(query_image, (bytes, bytearray)):
        with Image.open(io.BytesIO(query_image)) as im:
            return extract_artifact_mask(im.convert("L"), artifact_config)
    return extract_artifact_mask(query_image, artifact_config)


def _select_top_part_hits(
    matches: Sequence[PartMatch],
    key: str,
    top_k: int,
    max_per_char: int,
) -> list[PartMatch]:
    ordered = sorted(matches, key=lambda m: getattr(m, key), reverse=True)
    if max_per_char <= 0:
        return ordered[:top_k]
    kept: list[PartMatch] = []
    counts: dict[str, int] = {}
    for m in ordered:
        dedup_key = m.char or m.label
        if counts.get(dedup_key, 0) >= max_per_char:
            continue
        counts[dedup_key] = counts.get(dedup_key, 0) + 1
        kept.append(m)
        if len(kept) >= top_k:
            break
    return kept


def match_split_register(
    query_image: ColorImageInput,
    candidates: Sequence[PartCandidate] | Mapping[str, np.ndarray],
    *,
    upper_frac: float = 0.55,
    lower_frac: float = 0.55,
    upper_weight: float = 0.50,
    lower_weight: float = 0.50,
    top_k: int = 20,
    max_per_char: int = 0,
    pre_extracted_mask: bool = False,
    color_mode: bool = False,
    artifact_config: ArtifactExtractConfig | None = None,
    config: SkeletonConfig | None = None,
) -> SplitRegisterResult:
    """Split query and candidate glyphs into overlapping upper/lower skeleton registers and score both.

    Returns independent rankings for upper-register matches, lower-register matches, and
    joint combined-register matches—making matching resilient to vertical stretching and
    hybrid studio adaptations where only one register matches an orthodox prototype.
    """
    cfg = config or SkeletonConfig()
    qmask = _extract_query_mask(
        query_image,
        pre_extracted_mask=pre_extracted_mask,
        color_mode=color_mode,
        artifact_config=artifact_config,
    )
    q_up_mask, q_lo_mask = split_register_masks(
        qmask, upper_frac=upper_frac, lower_frac=lower_frac, min_pixels=cfg.min_pixels
    )
    q_up_thick, q_up_asp = (
        normalize_stretch_skeleton(q_up_mask, cfg) if q_up_mask is not None else (None, 1.0)
    )
    q_lo_thick, q_lo_asp = (
        normalize_stretch_skeleton(q_lo_mask, cfg) if q_lo_mask is not None else (None, 1.0)
    )
    if q_up_thick is None and q_lo_thick is None:
        raise ValueError("Query glyph contains too few foreground pixels for split-register matching.")

    if isinstance(candidates, Mapping):
        cand_list = [PartCandidate(label=k, mask=v) for k, v in candidates.items()]
    else:
        cand_list = list(candidates)

    valid_cands: list[PartCandidate] = []
    up_vecs: list[np.ndarray] = []
    lo_vecs: list[np.ndarray] = []
    up_asps: list[float] = []
    lo_asps: list[float] = []
    has_up: list[bool] = []
    has_lo: list[bool] = []
    zero_vec = np.zeros(cfg.vector_dim, dtype=np.float32)

    for cand in cand_list:
        c_up_mask, c_lo_mask = split_register_masks(
            cand.mask, upper_frac=upper_frac, lower_frac=lower_frac, min_pixels=cfg.min_pixels
        )
        c_up_thick, c_up_asp = (
            normalize_stretch_skeleton(c_up_mask, cfg) if c_up_mask is not None else (None, 1.0)
        )
        c_lo_thick, c_lo_asp = (
            normalize_stretch_skeleton(c_lo_mask, cfg) if c_lo_mask is not None else (None, 1.0)
        )
        if c_up_thick is None and c_lo_thick is None:
            continue

        valid_cands.append(cand)
        if c_up_thick is not None:
            up_vecs.append(compute_skeleton_descriptor(c_up_thick, cfg).to_weighted_vector(cfg.weights))
            up_asps.append(c_up_asp)
            has_up.append(True)
        else:
            up_vecs.append(zero_vec)
            up_asps.append(1.0)
            has_up.append(False)

        if c_lo_thick is not None:
            lo_vecs.append(compute_skeleton_descriptor(c_lo_thick, cfg).to_weighted_vector(cfg.weights))
            lo_asps.append(c_lo_asp)
            has_lo.append(True)
        else:
            lo_vecs.append(zero_vec)
            lo_asps.append(1.0)
            has_lo.append(False)

    if not valid_cands:
        return SplitRegisterResult(upper_hits=[], lower_hits=[], joint_hits=[])

    n = len(valid_cands)
    if q_up_thick is not None:
        up_scores = score_skeleton_matrix(
            np.vstack(up_vecs),
            np.asarray(up_asps, dtype=np.float32),
            q_up_thick,
            q_up_asp,
            cfg,
        )
        up_scores = np.where(np.asarray(has_up, dtype=bool), up_scores, -1.0)
    else:
        up_scores = np.full(n, -1.0, dtype=np.float32)

    if q_lo_thick is not None:
        lo_scores = score_skeleton_matrix(
            np.vstack(lo_vecs),
            np.asarray(lo_asps, dtype=np.float32),
            q_lo_thick,
            q_lo_asp,
            cfg,
        )
        lo_scores = np.where(np.asarray(has_lo, dtype=bool), lo_scores, -1.0)
    else:
        lo_scores = np.full(n, -1.0, dtype=np.float32)

    w_sum = max(1e-6, float(upper_weight) + float(lower_weight))
    uw = float(upper_weight) / w_sum
    lw = float(lower_weight) / w_sum
    joint_scores = uw * up_scores + lw * lo_scores

    all_matches = [
        PartMatch(
            label=cand.label,
            char=cand.char,
            source=cand.source,
            upper_score=float(up_scores[i]),
            lower_score=float(lo_scores[i]),
            joint_score=float(joint_scores[i]),
            upper_aspect=float(up_asps[i]),
            lower_aspect=float(lo_asps[i]),
            metadata=cand.metadata,
        )
        for i, cand in enumerate(valid_cands)
    ]

    return SplitRegisterResult(
        upper_hits=_select_top_part_hits(all_matches, "upper_score", top_k, max_per_char),
        lower_hits=_select_top_part_hits(all_matches, "lower_score", top_k, max_per_char),
        joint_hits=_select_top_part_hits(all_matches, "joint_score", top_k, max_per_char),
    )
