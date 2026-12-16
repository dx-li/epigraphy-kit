"""Shoulder-split red-on-cyan thinned-stroke overlays, component ablation, and 3-band cosine ranking."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from epigraphy_kit.codh_match import (
    _BOOK_ID_RE,
    parse_codh_member,
    resolve_codh_book_label,
)
from epigraphy_kit.features import shift_image
from epigraphy_kit.preprocess import ArtifactExtractConfig, extract_artifact_mask
from epigraphy_kit.sheets import load_label_font
from epigraphy_kit.skeleton_match import (
    ColorImageInput,
    SkeletonConfig,
    binarize_color_glyph,
    normalize_stretch_skeleton,
)

OVERLAY_IMAGE_SUFFIXES: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
)

DEFAULT_BAND_BOUNDS: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (0.0, 0.38),
    (0.31, 0.69),
    (0.62, 1.0),
)

DEFAULT_OVERLAY_SHIFTS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
)


@dataclass(frozen=True)
class OverlayConfig:
    """Configuration for thinned-stroke red-on-cyan overlays and 3-band cosine ranking."""

    size: int = 96
    pad: int = 6
    dilate_iters: int = 1
    blur_sigma: float = 2.0
    split_ratio: float | None = None
    band_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        DEFAULT_BAND_BOUNDS
    )
    mask_box: tuple[float, float, float, float] | None = None
    mask_target: str = "both"
    shift_offsets: tuple[tuple[int, int], ...] = DEFAULT_OVERLAY_SHIFTS
    rank_by: str = "full"

    def __post_init__(self) -> None:
        if self.split_ratio is not None and not (0.05 <= float(self.split_ratio) <= 0.95):
            raise ValueError(f"split_ratio must lie in [0.05, 0.95], got {self.split_ratio}")
        if self.mask_target not in ("both", "query", "candidate"):
            raise ValueError(
                f"mask_target must be 'both', 'query', or 'candidate', got {self.mask_target!r}"
            )
        if self.mask_box is not None:
            x0, y0, x1, y1 = self.mask_box
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(
                    f"mask_box must be normalized (x0, y0, x1, y1) in [0, 1] with x0<x1, y0<y1; got {self.mask_box}"
                )
        if self.rank_by not in ("full", "band_mean", "above_split", "below_split", "top", "mid", "bot"):
            raise ValueError(f"Unsupported rank_by metric: {self.rank_by!r}")


@dataclass(frozen=True)
class OverlayScore:
    """Quantitative cosine similarities for full, shoulder-split, and 3-band stroke overlays."""

    label: str
    full_cosine: float
    above_split_cosine: float | None
    below_split_cosine: float | None
    split_ratio: float | None
    top_cosine: float
    mid_cosine: float
    bot_cosine: float
    band_mean_cosine: float
    best_shift: tuple[int, int]
    mask_box: tuple[float, float, float, float] | None = None
    mask_target: str = "both"
    char: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def sort_value(self, rank_by: str = "full") -> float:
        if rank_by == "band_mean":
            return float(self.band_mean_cosine)
        if rank_by == "above_split":
            return float(self.above_split_cosine if self.above_split_cosine is not None else self.top_cosine)
        if rank_by == "below_split":
            return float(self.below_split_cosine if self.below_split_cosine is not None else self.bot_cosine)
        if rank_by == "top":
            return float(self.top_cosine)
        if rank_by == "mid":
            return float(self.mid_cosine)
        if rank_by == "bot":
            return float(self.bot_cosine)
        return float(self.full_cosine)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "label": self.label,
            "char": self.char,
            "source": self.source,
            "full_cosine": round(float(self.full_cosine), 4),
            "top_cosine": round(float(self.top_cosine), 4),
            "mid_cosine": round(float(self.mid_cosine), 4),
            "bot_cosine": round(float(self.bot_cosine), 4),
            "band_mean_cosine": round(float(self.band_mean_cosine), 4),
            "best_shift": list(self.best_shift),
        }
        if self.char:
            out["codepoint"] = f"U+{ord(self.char[0]):04X}"
        if self.split_ratio is not None:
            out["split_ratio"] = round(float(self.split_ratio), 4)
            out["above_split_cosine"] = (
                round(float(self.above_split_cosine), 4)
                if self.above_split_cosine is not None
                else None
            )
            out["below_split_cosine"] = (
                round(float(self.below_split_cosine), 4)
                if self.below_split_cosine is not None
                else None
            )
        if self.mask_box is not None:
            out["mask_box"] = [round(float(v), 4) for v in self.mask_box]
            out["mask_target"] = self.mask_target
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class OverlayComparison:
    """Bundled overlay metrics, aligned thinned stroke maps, and optional candidate RGB preview."""

    score: OverlayScore
    query_strokes: np.ndarray
    candidate_strokes: np.ndarray
    candidate_image: Image.Image | None = None


def apply_region_mask(
    arr: np.ndarray,
    mask_box: tuple[float, float, float, float],
) -> np.ndarray:
    """Zero out a normalized ``(x0, y0, x1, y1)`` rectangular region for component ablation."""
    x0, y0, x1, y1 = mask_box
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"mask_box must be normalized in [0, 1] with x0<x1, y0<y1; got {mask_box}")
    out = np.array(arr, dtype=np.float32, copy=True)
    h, w = out.shape[:2]
    ix0 = max(0, min(w, int(round(x0 * w))))
    iy0 = max(0, min(h, int(round(y0 * h))))
    ix1 = max(ix0, min(w, int(round(x1 * w))))
    iy1 = max(iy0, min(h, int(round(y1 * h))))
    out[iy0:iy1, ix0:ix1] = 0.0
    return out


def _load_rgb_preview(image: ColorImageInput) -> Image.Image | None:
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as im:
            return im.convert("RGB")
    if isinstance(image, (str, PathLike)):
        with Image.open(Path(image)) as im:
            return im.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        if arr.dtype == bool:
            u8 = np.where(arr, 15, 250).astype(np.uint8)
        elif arr.max() <= 1.0:
            u8 = np.clip(255.0 - arr * 255.0, 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGB")
    if arr.ndim == 3:
        return Image.fromarray(np.clip(arr[..., :3], 0, 255).astype(np.uint8), mode="RGB")
    return None


def prepare_thinned_strokes(
    image: ColorImageInput,
    *,
    size: int = 96,
    pad: int = 6,
    dilate_iters: int = 1,
    color_mode: bool = False,
    pre_extracted_mask: bool = False,
    artifact_config: ArtifactExtractConfig | None = None,
) -> np.ndarray | None:
    """Extract, tight-crop, stretch-normalize, skeletonize, and uniformly dilate a glyph."""
    if pre_extracted_mask:
        arr = np.asarray(image)
        mask: np.ndarray | None = arr if arr.dtype == bool else (arr > 0.05)
    elif color_mode:
        mask = binarize_color_glyph(image)
        if mask is None or int(mask.sum()) < 12:
            if not isinstance(image, (bytes, bytearray)):
                mask = extract_artifact_mask(image, artifact_config)
    else:
        if isinstance(image, (bytes, bytearray)):
            with Image.open(io.BytesIO(image)) as im:
                mask = extract_artifact_mask(im.convert("L"), artifact_config)
        else:
            mask = extract_artifact_mask(image, artifact_config)
        if mask is None or int(mask.sum()) < 12:
            mask = binarize_color_glyph(image)

    if mask is None or int(mask.sum()) < 12:
        return None

    sk_cfg = SkeletonConfig(size=size, pad=pad, dilate_iters=dilate_iters)
    thick, _ = normalize_stretch_skeleton(mask, sk_cfg)
    return thick


def _cosine_2d(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def soft_blurred_cosine(
    a: np.ndarray,
    b: np.ndarray,
    *,
    blur_sigma: float = 2.0,
) -> float:
    """Compute Gaussian-softened cosine similarity between two 2D thinned-stroke maps."""
    fa = ndimage.gaussian_filter(np.asarray(a, dtype=np.float32), sigma=blur_sigma)
    fb = ndimage.gaussian_filter(np.asarray(b, dtype=np.float32), sigma=blur_sigma)
    return _cosine_2d(fa, fb)


def _score_thinned_pair(
    q_thick: np.ndarray,
    c_thick: np.ndarray,
    *,
    label: str,
    char: str,
    source: str,
    config: OverlayConfig,
    metadata: dict[str, Any] | None = None,
) -> tuple[OverlayScore, np.ndarray, np.ndarray]:
    q_work = (
        apply_region_mask(q_thick, config.mask_box)
        if config.mask_box is not None and config.mask_target in ("both", "query")
        else np.asarray(q_thick, dtype=np.float32)
    )
    c_work = (
        apply_region_mask(c_thick, config.mask_box)
        if config.mask_box is not None and config.mask_target in ("both", "candidate")
        else np.asarray(c_thick, dtype=np.float32)
    )

    c_blur = ndimage.gaussian_filter(c_work, sigma=config.blur_sigma).astype(np.float32)

    best_full = -1.0
    best_shift = (0, 0)
    best_q_aligned = q_work
    best_q_blur = ndimage.gaussian_filter(q_work, sigma=config.blur_sigma).astype(np.float32)

    shifts = config.shift_offsets if config.shift_offsets else ((0, 0),)
    for dy, dx in shifts:
        qs = shift_image(q_work, dy, dx) if (dy != 0 or dx != 0) else q_work
        qb = ndimage.gaussian_filter(qs, sigma=config.blur_sigma).astype(np.float32)
        cos = _cosine_2d(qb, c_blur)
        if cos > best_full:
            best_full = cos
            best_shift = (int(dy), int(dx))
            best_q_aligned = qs
            best_q_blur = qb

    h = best_q_blur.shape[0]
    above_cos: float | None = None
    below_cos: float | None = None
    if config.split_ratio is not None:
        split_row = max(1, min(h - 1, int(round(h * config.split_ratio))))
        above_cos = _cosine_2d(best_q_blur[:split_row, :], c_blur[:split_row, :])
        below_cos = _cosine_2d(best_q_blur[split_row:, :], c_blur[split_row:, :])

    band_scores: list[float] = []
    for y0_frac, y1_frac in config.band_bounds:
        r0 = max(0, min(h - 1, int(round(h * y0_frac))))
        r1 = max(r0 + 1, min(h, int(round(h * y1_frac))))
        band_scores.append(_cosine_2d(best_q_blur[r0:r1, :], c_blur[r0:r1, :]))

    top_c, mid_c, bot_c = band_scores[0], band_scores[1], band_scores[2]
    band_mean = float((top_c + mid_c + bot_c) / 3.0)

    score = OverlayScore(
        label=label,
        full_cosine=float(best_full),
        above_split_cosine=above_cos,
        below_split_cosine=below_cos,
        split_ratio=config.split_ratio,
        top_cosine=float(top_c),
        mid_cosine=float(mid_c),
        bot_cosine=float(bot_c),
        band_mean_cosine=band_mean,
        best_shift=best_shift,
        mask_box=config.mask_box,
        mask_target=config.mask_target,
        char=char,
        source=source,
        metadata=dict(metadata) if metadata else {},
    )
    return score, best_q_aligned, c_work


def compare_stroke_overlay(
    query: ColorImageInput,
    candidate: ColorImageInput,
    *,
    label: str = "candidate",
    char: str = "",
    source: str = "",
    config: OverlayConfig | None = None,
    query_color_mode: bool = False,
    candidate_color_mode: bool = True,
    pre_extracted_masks: bool = False,
    metadata: dict[str, Any] | None = None,
    load_preview: bool = True,
) -> OverlayComparison:
    """Align and compare thinned strokes of a query and candidate with split & 3-band cosine scores."""
    cfg = config or OverlayConfig()
    q_thick = prepare_thinned_strokes(
        query,
        size=cfg.size,
        pad=cfg.pad,
        dilate_iters=cfg.dilate_iters,
        color_mode=query_color_mode,
        pre_extracted_mask=pre_extracted_masks,
    )
    if q_thick is None:
        raise ValueError("Query glyph contains too few foreground pixels for stroke overlay.")

    c_thick = prepare_thinned_strokes(
        candidate,
        size=cfg.size,
        pad=cfg.pad,
        dilate_iters=cfg.dilate_iters,
        color_mode=candidate_color_mode,
        pre_extracted_mask=pre_extracted_masks,
    )
    if c_thick is None:
        raise ValueError(f"Candidate {label!r} contains too few foreground pixels for stroke overlay.")

    score, q_aligned, c_masked = _score_thinned_pair(
        q_thick,
        c_thick,
        label=label,
        char=char,
        source=source,
        config=cfg,
        metadata=metadata,
    )
    preview = _load_rgb_preview(candidate) if load_preview else None
    return OverlayComparison(
        score=score,
        query_strokes=q_aligned,
        candidate_strokes=c_masked,
        candidate_image=preview,
    )


def render_red_cyan_overlay(
    query_strokes: np.ndarray,
    candidate_strokes: np.ndarray,
    *,
    split_ratio: float | None = None,
    mask_box: tuple[float, float, float, float] | None = None,
    output_size: int = 240,
) -> Image.Image:
    """Render a red-on-cyan thinned-stroke overlay on white background (overlap = dark charcoal).

    - Query-only strokes render in vivid red.
    - Candidate-only strokes render in crisp cyan.
    - Overlapping strokes render in dark ink charcoal/indigo for immediate visual adjudication.
    """
    q = np.clip(np.asarray(query_strokes, dtype=np.float32), 0.0, 1.0)
    c = np.clip(np.asarray(candidate_strokes, dtype=np.float32), 0.0, 1.0)
    if q.shape != c.shape:
        raise ValueError(f"Stroke maps must match in shape, got {q.shape} vs {c.shape}")

    # Subtractive red-on-cyan composition on pure white background
    r = np.clip(1.0 - 0.90 * c - 0.08 * q, 0.0, 1.0)
    g = np.clip(1.0 - 0.86 * q - 0.14 * c, 0.0, 1.0)
    b = np.clip(1.0 - 0.86 * q - 0.06 * c, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    im = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")

    sz = max(32, int(output_size))
    if im.size != (sz, sz):
        im = im.resize((sz, sz), Image.Resampling.NEAREST)

    dr = ImageDraw.Draw(im)
    if mask_box is not None:
        x0, y0, x1, y1 = mask_box
        mx0, my0 = int(round(x0 * sz)), int(round(y0 * sz))
        mx1, my1 = int(round(x1 * sz)) - 1, int(round(y1 * sz)) - 1
        # Light gray diagonal hatch inside masked ablation box
        for off in range(mx0 - (my1 - my0), mx1 + 1, 10):
            ax = max(mx0, off)
            ay = my0 + (ax - off)
            bx = min(mx1, off + (my1 - my0))
            by = my0 + (bx - off)
            if ax <= bx and ay <= my1 and by >= my0:
                dr.line([(ax, ay), (bx, by)], fill=(190, 190, 195), width=1)
        dr.rectangle([mx0, my0, max(mx0, mx1), max(my0, my1)], outline=(120, 120, 130), width=2)

    if split_ratio is not None:
        sy = max(1, min(sz - 2, int(round(split_ratio * sz))))
        dash = 8
        for x in range(0, sz, dash * 2):
            dr.line([(x, sy), (min(sz - 1, x + dash), sy)], fill=(210, 120, 0), width=2)

    return im


def build_overlay_comparison_sheet(
    query_image: ColorImageInput,
    comparisons: Sequence[OverlayComparison],
    output_path: PathLike[str] | str,
    *,
    title: str | None = None,
    query_name: str = "query",
    panel_size: int = 160,
    max_items: int = 16,
) -> Path:
    """Build a side-by-side & superimposed red-on-cyan comparison sheet with cosine score readouts."""
    items = list(comparisons[:max_items])
    q_preview = _load_rgb_preview(query_image)
    if q_preview is None:
        q_preview = Image.new("RGB", (panel_size, panel_size), (245, 245, 245))
    q_thumb = q_preview.resize((panel_size, panel_size), Image.Resampling.LANCZOS)

    pad = 14
    header_h = 44
    row_text_h = 42
    row_h = panel_size + row_text_h + pad
    col_gap = 12
    sheet_w = max(640, pad * 2 + panel_size * 3 + col_gap * 2 + 220)
    sheet_h = header_h + max(1, len(items)) * row_h + pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (248, 248, 246))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(13, prefer_cjk=True)
    font_small = load_label_font(12, prefer_cjk=True)

    header = title or f"Red-on-Cyan Stroke Overlay Comparison: {query_name} (Query=Red, Candidate=Cyan, Overlap=Black)"
    dr.text((pad, 12), header, fill=(20, 20, 20), font=font)

    for idx, comp in enumerate(items):
        sc = comp.score
        oy = header_h + idx * row_h
        dr.rectangle(
            [pad - 4, oy - 4, sheet_w - pad + 4, oy + panel_size + row_text_h],
            outline=(210, 210, 205),
            width=1,
        )

        # Panel 1: Query
        x1 = pad
        sheet.paste(q_thumb, (x1, oy))
        dr.text((x1 + 2, oy + panel_size + 4), f"Query: {query_name}", fill=(175, 25, 25), font=font_small)

        # Panel 2: Candidate
        x2 = x1 + panel_size + col_gap
        if comp.candidate_image is not None:
            c_thumb = comp.candidate_image.resize((panel_size, panel_size), Image.Resampling.LANCZOS)
        else:
            u8 = np.clip(255.0 - comp.candidate_strokes * 255.0, 0, 255).astype(np.uint8)
            c_thumb = Image.fromarray(u8, mode="L").convert("RGB").resize(
                (panel_size, panel_size), Image.Resampling.NEAREST
            )
        sheet.paste(c_thumb, (x2, oy))
        cand_lbl = f"#{idx + 1} {sc.char + ' ' if sc.char else ''}{sc.label}"
        dr.text((x2 + 2, oy + panel_size + 4), cand_lbl[:24], fill=(0, 115, 135), font=font_small)

        # Panel 3: Red-on-Cyan Overlay
        x3 = x2 + panel_size + col_gap
        ov_im = render_red_cyan_overlay(
            comp.query_strokes,
            comp.candidate_strokes,
            split_ratio=sc.split_ratio,
            mask_box=sc.mask_box,
            output_size=panel_size,
        )
        sheet.paste(ov_im, (x3, oy))
        dr.text((x3 + 2, oy + panel_size + 4), f"Overlay shift={sc.best_shift}", fill=(40, 40, 40), font=font_small)

        # Metrics column
        tx = x3 + panel_size + 16
        ty = oy + 8
        metric_lines = [
            f"Full cosine:  {sc.full_cosine:.4f}",
            f"3-Band mean:  {sc.band_mean_cosine:.4f}",
            f"  Top: {sc.top_cosine:.4f}",
            f"  Mid: {sc.mid_cosine:.4f}",
            f"  Bot: {sc.bot_cosine:.4f}",
        ]
        if sc.split_ratio is not None and sc.above_split_cosine is not None and sc.below_split_cosine is not None:
            metric_lines.append(f"Split @ {sc.split_ratio:.2f}:")
            metric_lines.append(f"  Above: {sc.above_split_cosine:.4f}")
            metric_lines.append(f"  Below: {sc.below_split_cosine:.4f}")
        if sc.source:
            metric_lines.append(f"Src: {sc.source[:22]}")
        for mline in metric_lines:
            dr.text((tx, ty), mline, fill=(30, 30, 30), font=font_small)
            ty += 17

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def rank_overlay_folder(
    query: ColorImageInput,
    candidates_dir: PathLike[str] | str,
    *,
    config: OverlayConfig | None = None,
    top_k: int = 20,
    query_color_mode: bool = False,
    candidate_color_mode: bool = True,
    load_images: bool = True,
) -> list[OverlayComparison]:
    """Rank all candidate glyph images in a directory via 3-band & split soft-blurred cosine."""
    cfg = config or OverlayConfig()
    q_thick = prepare_thinned_strokes(
        query,
        size=cfg.size,
        pad=cfg.pad,
        dilate_iters=cfg.dilate_iters,
        color_mode=query_color_mode,
    )
    if q_thick is None:
        raise ValueError("Query glyph contains too few foreground pixels for overlay ranking.")

    cdir = Path(candidates_dir)
    files = sorted(
        p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in OVERLAY_IMAGE_SUFFIXES
    )

    results: list[OverlayComparison] = []
    for cp in files:
        c_thick = prepare_thinned_strokes(
            cp,
            size=cfg.size,
            pad=cfg.pad,
            dilate_iters=cfg.dilate_iters,
            color_mode=candidate_color_mode,
        )
        if c_thick is None:
            continue
        label = cp.stem
        ch = label[0] if len(label) == 1 else ""
        score, q_aligned, c_masked = _score_thinned_pair(
            q_thick,
            c_thick,
            label=label,
            char=ch,
            source=cdir.name,
            config=cfg,
            metadata={"path": str(cp)},
        )
        preview = _load_rgb_preview(cp) if load_images else None
        results.append(
            OverlayComparison(
                score=score,
                query_strokes=q_aligned,
                candidate_strokes=c_masked,
                candidate_image=preview,
            )
        )

    results.sort(key=lambda r: r.score.sort_value(cfg.rank_by), reverse=True)
    return results[:top_k]


def rank_overlay_codh(
    query: ColorImageInput,
    zip_paths: Sequence[PathLike[str] | str],
    *,
    char_pool: Iterable[str] | None = None,
    config: OverlayConfig | None = None,
    top_k: int = 20,
    max_per_char: int = 2,
    query_color_mode: bool = False,
    load_images: bool = True,
) -> list[OverlayComparison]:
    """Rank a CODH Tensho ZIP subset via 3-band & split soft-blurred skeleton cosine."""
    cfg = config or OverlayConfig()
    q_thick = prepare_thinned_strokes(
        query,
        size=cfg.size,
        pad=cfg.pad,
        dilate_iters=cfg.dilate_iters,
        color_mode=query_color_mode,
    )
    if q_thick is None:
        raise ValueError("Query glyph contains too few foreground pixels for CODH overlay ranking.")

    allowed: set[str] | None = set(char_pool) if char_pool is not None else None
    all_comps: list[OverlayComparison] = []

    for zp in zip_paths:
        zpath = Path(zp)
        tm = _BOOK_ID_RE.search(zpath.name)
        fallback_book = tm.group(1) if tm else None
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                parsed = parse_codh_member(member, fallback_book_id=fallback_book)
                if parsed is None:
                    continue
                ch, cp_str, book_id = parsed
                if allowed is not None and ch not in allowed:
                    continue
                raw = zf.read(member)
                c_thick = prepare_thinned_strokes(
                    raw,
                    size=cfg.size,
                    pad=cfg.pad,
                    dilate_iters=cfg.dilate_iters,
                    color_mode=True,
                )
                if c_thick is None:
                    continue
                book_name = resolve_codh_book_label(book_id)
                label = f"{ch}_{book_id}"
                score, q_aligned, c_masked = _score_thinned_pair(
                    q_thick,
                    c_thick,
                    label=label,
                    char=ch,
                    source=book_name,
                    config=cfg,
                    metadata={
                        "zip_path": str(zpath),
                        "member": member,
                        "codepoint": cp_str,
                        "book_id": book_id,
                    },
                )
                all_comps.append(
                    OverlayComparison(
                        score=score,
                        query_strokes=q_aligned,
                        candidate_strokes=c_masked,
                        candidate_image=None,
                    )
                )

    all_comps.sort(key=lambda r: r.score.sort_value(cfg.rank_by), reverse=True)
    kept: list[OverlayComparison] = []
    counts: dict[str, int] = {}
    for comp in all_comps:
        ch = comp.score.char or comp.score.label
        if max_per_char > 0 and counts.get(ch, 0) >= max_per_char:
            continue
        counts[ch] = counts.get(ch, 0) + 1
        kept.append(comp)
        if len(kept) >= top_k:
            break

    if not load_images or not kept:
        return kept

    # Hydrate candidate RGB images only for the retained top-K results
    hydrated: list[OverlayComparison] = []
    zip_handles: dict[str, zipfile.ZipFile] = {}
    try:
        for comp in kept:
            zp_str = str(comp.score.metadata.get("zip_path", ""))
            mem = str(comp.score.metadata.get("member", ""))
            img: Image.Image | None = None
            if zp_str and mem:
                if zp_str not in zip_handles:
                    zip_handles[zp_str] = zipfile.ZipFile(zp_str, "r")
                raw = zip_handles[zp_str].read(mem)
                img = _load_rgb_preview(raw)
            hydrated.append(
                OverlayComparison(
                    score=comp.score,
                    query_strokes=comp.query_strokes,
                    candidate_strokes=comp.candidate_strokes,
                    candidate_image=img,
                )
            )
    finally:
        for zh in zip_handles.values():
            zh.close()
    return hydrated
