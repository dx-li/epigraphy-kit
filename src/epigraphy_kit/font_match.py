"""TrueType/OpenType seal and archaic script font indexer & glyph matcher."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Sequence

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from epigraphy_kit.features import (
    DEFAULT_SHIFT_OFFSETS,
    compute_glyph_descriptor,
    score_descriptor_batch,
)
from epigraphy_kit.preprocess import (
    ArtifactExtractConfig,
    ImageInput,
    extract_artifact_mask,
    normalize_square,
)

DEFAULT_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
)


@dataclass(frozen=True)
class FontMatch:
    """A ranked candidate character from a seal/archaic font index."""

    char: str
    codepoint: str
    score: float
    aspect: float

    def to_dict(self) -> dict[str, object]:
        return {
            "char": self.char,
            "codepoint": self.codepoint,
            "score": round(float(self.score), 4),
            "aspect": round(float(self.aspect), 4),
        }


def _in_ranges(cp: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def _render_char_canvas(
    char: str,
    font: ImageFont.FreeTypeFont,
    canvas_size: int = 64,
    padding: int = 8,
) -> np.ndarray:
    im = Image.new("L", (canvas_size, canvas_size), 255)
    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), char, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    ox = (canvas_size - tw) // 2 - bbox[0]
    oy = (canvas_size - th) // 2 - bbox[1]
    # Keep safe fallback if bbox is degenerate
    if tw <= 1 and th <= 1:
        ox, oy = padding, padding
    draw.text((ox, oy), char, fill=0, font=font)
    return np.asarray(im, dtype=np.uint8)


class FontIndex:
    """In-memory vectorized descriptor index built from any ``.ttf`` / ``.otf`` font."""

    def __init__(
        self,
        font_path: Path,
        chars: list[str],
        matrix_fine: np.ndarray,
        matrix_coarse: np.ndarray,
        matrix_grad: np.ndarray,
        aspects: np.ndarray,
        norm_size: int = 48,
        pool_blur: int | None = 24,
        pool_grad: int = 12,
    ) -> None:
        self.font_path = font_path
        self.chars = chars
        self.matrix_fine = matrix_fine
        self.matrix_coarse = matrix_coarse
        self.matrix_grad = matrix_grad
        self.aspects = aspects
        self.norm_size = norm_size
        self.pool_blur = pool_blur
        self.pool_grad = pool_grad

    def __len__(self) -> int:
        return len(self.chars)

    @classmethod
    def from_font(
        cls,
        font_path: PathLike[str] | str,
        unicode_ranges: Sequence[tuple[int, int]] = DEFAULT_CJK_RANGES,
        render_size: int = 46,
        canvas_size: int = 64,
        norm_size: int = 48,
        ink_threshold: int = 160,
        min_ink_pixels: int = 25,
        pool_blur: int | None = 24,
        pool_grad: int = 12,
        max_chars: int | None = None,
    ) -> FontIndex:
        """Enumerate glyphs in ``unicode_ranges`` from a TTF/OTF font and compute descriptors."""
        path = Path(font_path)
        if not path.exists():
            raise FileNotFoundError(f"Font file not found: {path}")

        with TTFont(str(path)) as tt:
            cmap = tt.getBestCmap() or {}

        codepoints = [cp for cp in sorted(cmap.keys()) if _in_ranges(cp, unicode_ranges)]
        if max_chars is not None:
            codepoints = codepoints[:max_chars]

        font = ImageFont.truetype(str(path), render_size)
        notdef_arr = _render_char_canvas("\uFFFF", font, canvas_size=canvas_size)

        valid_chars: list[str] = []
        f1_list: list[np.ndarray] = []
        f2_list: list[np.ndarray] = []
        fg_list: list[np.ndarray] = []
        asp_list: list[float] = []

        for cp in codepoints:
            ch = chr(cp)
            arr = _render_char_canvas(ch, font, canvas_size=canvas_size)
            if np.array_equal(arr, notdef_arr):
                continue
            mask = arr < ink_threshold
            if int(mask.sum()) < min_ink_pixels:
                continue
            norm_arr, aspect = normalize_square(mask, size=norm_size)
            if norm_arr is None:
                continue
            desc = compute_glyph_descriptor(
                norm_arr, pool_blur=pool_blur, pool_grad=pool_grad
            )
            valid_chars.append(ch)
            f1_list.append(desc.blur_fine)
            f2_list.append(desc.blur_coarse)
            fg_list.append(desc.grad_orient)
            asp_list.append(aspect)

        if valid_chars:
            m1 = np.vstack(f1_list).astype(np.float32)
            m2 = np.vstack(f2_list).astype(np.float32)
            mg = np.vstack(fg_list).astype(np.float32)
            masp = np.asarray(asp_list, dtype=np.float32)
        else:
            blur_dim = (pool_blur * pool_blur) if pool_blur is not None else (norm_size * norm_size)
            grad_dim = 4 * pool_grad * pool_grad
            m1 = np.empty((0, blur_dim), dtype=np.float32)
            m2 = np.empty((0, blur_dim), dtype=np.float32)
            mg = np.empty((0, grad_dim), dtype=np.float32)
            masp = np.empty(0, dtype=np.float32)

        return cls(
            font_path=path,
            chars=valid_chars,
            matrix_fine=m1,
            matrix_coarse=m2,
            matrix_grad=mg,
            aspects=masp,
            norm_size=norm_size,
            pool_blur=pool_blur,
            pool_grad=pool_grad,
        )

    def match(
        self,
        query_image: ImageInput,
        top_k: int = 24,
        pre_extracted_mask: bool = False,
        artifact_config: ArtifactExtractConfig | None = None,
        shift_offsets: Sequence[tuple[int, int]] = DEFAULT_SHIFT_OFFSETS,
        aspect_tolerance: float = 1.5,
        aspect_penalty: float = 0.08,
    ) -> list[FontMatch]:
        """Match a query glyph image or binary mask against all indexed font characters."""
        if len(self) == 0:
            return []

        if pre_extracted_mask:
            qmask = np.asarray(query_image)
        else:
            qmask = extract_artifact_mask(query_image, artifact_config)

        qnorm, qasp = normalize_square(qmask, size=self.norm_size)
        if qnorm is None:
            raise ValueError("Query glyph contains too few foreground pixels to match.")

        scores = score_descriptor_batch(
            self.matrix_fine,
            self.matrix_coarse,
            self.matrix_grad,
            self.aspects,
            qnorm,
            qasp,
            shift_offsets=shift_offsets,
            aspect_tolerance=aspect_tolerance,
            aspect_penalty=aspect_penalty,
            pool_blur=self.pool_blur,
            pool_grad=self.pool_grad,
        )
        k = min(top_k, len(self.chars))
        order = np.argsort(-scores)[:k]
        return [
            FontMatch(
                char=self.chars[int(idx)],
                codepoint=f"U+{ord(self.chars[int(idx)]):04X}",
                score=float(scores[int(idx)]),
                aspect=float(self.aspects[int(idx)]),
            )
            for idx in order
        ]

    def render_glyph(self, char: str, size: int = 110, font_size: int | None = None) -> Image.Image:
        """Render a clean centered RGB image of ``char`` using the indexed font."""
        fsize = font_size or int(size * 0.80)
        font = ImageFont.truetype(str(self.font_path), fsize)
        im = Image.new("RGB", (size, size), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        bbox = draw.textbbox((0, 0), char, font=font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
        ox = (size - tw) // 2 - bbox[0]
        oy = (size - th) // 2 - bbox[1]
        draw.text((ox, oy), char, fill=(15, 15, 15), font=font)
        return im
