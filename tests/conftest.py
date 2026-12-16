"""Synthetic test fixtures for epigraphy-kit (100% offline, no private data)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from PIL import Image, ImageDraw


def draw_synthetic_glyph(pattern: str, size: int = 48) -> np.ndarray:
    """Render a distinct synthetic archaic-like glyph onto a float32 [0, 1] mask (1 = ink)."""
    im = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(im)
    w = max(2, size // 12)
    m = size // 6

    if pattern == "target_arch":
        # Distinct arched seal form with central spine, crossbars, and twin bottom legs
        dr.arc([m, m, size - m, size - m], start=180, end=360, fill=255, width=w)
        dr.line([m, size // 2, m, size - m], fill=255, width=w)
        dr.line([size - m, size // 2, size - m, size - m], fill=255, width=w)
        dr.line([size // 2, m, size // 2, size - m], fill=255, width=w)
        dr.line([m, int(size * 0.52), size - m, int(size * 0.52)], fill=255, width=w)
        dr.line([int(size * 0.28), int(size * 0.78), int(size * 0.72), int(size * 0.78)], fill=255, width=w)
    elif pattern == "grid_box":
        # 田-like boxed cross
        dr.rectangle([m, m, size - m, size - m], outline=255, width=w)
        dr.line([size // 2, m, size // 2, size - m], fill=255, width=w)
        dr.line([m, size // 2, size - m, size // 2], fill=255, width=w)
    elif pattern == "tri_bars":
        # 三-like horizontal bars
        for frac in (0.22, 0.50, 0.78):
            y = int(size * frac)
            dr.line([m, y, size - m, y], fill=255, width=w)
    elif pattern == "diagonal_x":
        # X with top cap
        dr.line([m, m, size - m, size - m], fill=255, width=w)
        dr.line([size - m, m, m, size - m], fill=255, width=w)
        dr.line([m, m, size - m, m], fill=255, width=w)
    elif pattern == "concentric_o":
        # Concentric rings
        dr.ellipse([m, m, size - m, size - m], outline=255, width=w)
        dr.ellipse([size // 3, size // 3, 2 * size // 3, 2 * size // 3], outline=255, width=w)
    elif pattern == "fork_trident":
        # 山-like trident
        dr.line([m, m, m, size - m], fill=255, width=w)
        dr.line([size // 2, m // 2, size // 2, size - m], fill=255, width=w)
        dr.line([size - m, m, size - m, size - m], fill=255, width=w)
        dr.line([m, size - m, size - m, size - m], fill=255, width=w)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    return (np.asarray(im, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def make_curved_artifact_image(
    glyph_mask: np.ndarray,
    canvas_size: int = 128,
    seed: int = 42,
) -> Image.Image:
    """Embed a glyph onto a curved, strongly unevenly lit porcelain-like surface with noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size].astype(np.float32)
    # Strong illumination gradient: bright specular band on left (235), deep shadow on right (110)
    bg = 235.0 - 115.0 * (xx / canvas_size) - 25.0 * np.sin(yy / canvas_size * np.pi)
    noise = rng.normal(0.0, 2.5, size=(canvas_size, canvas_size)).astype(np.float32)
    img = bg + noise

    # Paste centered glyph with local ink darkening (~65 intensity drop)
    g_side = int(canvas_size * 0.62)
    g_im = Image.fromarray((glyph_mask * 255).astype(np.uint8)).resize(
        (g_side, g_side), Image.Resampling.BILINEAR
    )
    g_arr = np.asarray(g_im, dtype=np.float32) / 255.0
    oy = (canvas_size - g_side) // 2
    ox = (canvas_size - g_side) // 2
    img[oy : oy + g_side, ox : ox + g_side] -= g_arr * 72.0

    # Add a small edge artifact near top-left corner that should be filtered out
    img[2:6, 2:10] -= 90.0

    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="L")


def make_synthetic_woodblock_page(
    planted_pattern: str = "target_arch",
    planted_pos: tuple[int, int] = (140, 110),
    glyph_size: int = 28,
    page_size: tuple[int, int] = (320, 420),
    seed: int = 123,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Create a synthetic aged woodblock page with a planted target glyph and distractors.

    Returns ``(pil_image, expected_box_xywh)``.
    """
    rng = np.random.default_rng(seed)
    w, h = page_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Aged-paper uneven yellowing & binding shadow near edges
    paper = 215.0 - 22.0 * (xx / w) - 18.0 * np.abs(yy / h - 0.5)
    paper += rng.normal(0.0, 3.5, size=(h, w)).astype(np.float32)

    # Dark scanner border shadow inside outer margins (to verify margin masking)
    paper[:12, :] -= 85.0
    paper[-12:, :] -= 85.0
    paper[:, :8] -= 85.0
    paper[:, -8:] -= 85.0

    # Faint vertical ruling lines
    for rx in (45, 115, 195, 270):
        paper[30 : h - 30, rx : rx + 1] -= 45.0

    def stamp(mask: np.ndarray, x: int, y: int, sz: int, darkness: float = 135.0) -> None:
        g_im = Image.fromarray((mask * 255).astype(np.uint8)).resize(
            (sz, sz), Image.Resampling.BILINEAR
        )
        g_arr = np.asarray(g_im, dtype=np.float32) / 255.0
        paper[y : y + sz, x : x + sz] -= g_arr * darkness

    # Stamp several distinct distractor glyphs across the page
    distractors = [
        ("grid_box", 55, 50),
        ("tri_bars", 55, 150),
        ("diagonal_x", 55, 260),
        ("concentric_o", 210, 65),
        ("fork_trident", 210, 185),
        ("grid_box", 210, 295),
        ("tri_bars", 140, 250),
    ]
    for pat, dx, dy in distractors:
        stamp(draw_synthetic_glyph(pat, size=48), dx, dy, glyph_size, darkness=130.0)

    # Add sparse dust specks in a blank area (to verify ink-mass gating rejects them)
    for sx, sy in ((145, 45), (152, 51), (148, 56)):
        paper[sy : sy + 2, sx : sx + 2] -= 130.0

    # Stamp the planted target glyph at the exact known coordinate
    px, py = planted_pos
    stamp(draw_synthetic_glyph(planted_pattern, size=48), px, py, glyph_size, darkness=140.0)

    img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8), mode="L")
    return img, (px, py, glyph_size, glyph_size)


def make_synthetic_ttf(output_path: Path) -> Path:
    """Build a minimal valid TrueType font containing 5 distinct CJK-range geometric glyphs."""
    fb = FontBuilder(1000, isTTF=True)
    glyph_order = [".notdef", "uni4E00", "uni53E3", "uni5DE5", "uni5C71", "uni5341"]
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(
        {
            0x4E00: "uni4E00",  # 一 (single thick horizontal bar)
            0x53E3: "uni53E3",  # 口 (hollow square frame)
            0x5DE5: "uni5DE5",  # 工 (I-beam)
            0x5C71: "uni5C71",  # 山 (trident)
            0x5341: "uni5341",  # 十 (cross)
        }
    )

    def rect(pen: TTGlyphPen, x0: int, y0: int, x1: int, y1: int) -> None:
        pen.moveTo((x0, y0))
        pen.lineTo((x0, y1))
        pen.lineTo((x1, y1))
        pen.lineTo((x1, y0))
        pen.closePath()

    glyphs = {}

    # .notdef: thin tall narrow box
    p = TTGlyphPen(None)
    rect(p, 100, 0, 400, 800)
    glyphs[".notdef"] = p.glyph()

    # 一: horizontal bar
    p = TTGlyphPen(None)
    rect(p, 100, 380, 900, 520)
    glyphs["uni4E00"] = p.glyph()

    # 口: 4 border bars forming a box
    p = TTGlyphPen(None)
    rect(p, 120, 120, 880, 240)
    rect(p, 120, 720, 880, 840)
    rect(p, 120, 120, 240, 840)
    rect(p, 760, 120, 880, 840)
    glyphs["uni53E3"] = p.glyph()

    # 工: top bar, bottom bar, center vertical
    p = TTGlyphPen(None)
    rect(p, 140, 720, 860, 840)
    rect(p, 140, 120, 860, 240)
    rect(p, 440, 180, 560, 780)
    glyphs["uni5DE5"] = p.glyph()

    # 山: bottom bar + 3 verticals
    p = TTGlyphPen(None)
    rect(p, 120, 120, 880, 240)
    rect(p, 120, 120, 240, 680)
    rect(p, 440, 120, 560, 860)
    rect(p, 760, 120, 880, 680)
    glyphs["uni5C71"] = p.glyph()

    # 十: centered plus cross
    p = TTGlyphPen(None)
    rect(p, 120, 420, 880, 540)
    rect(p, 440, 100, 560, 860)
    glyphs["uni5341"] = p.glyph()

    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({g: (1000, 100) for g in glyph_order})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "SyntheticSeal", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=880, sTypoDescender=-120, usWinAscent=880, usWinDescent=120)
    fb.setupPost()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(output_path))
    return output_path


def encode_mask_to_b64_png(mask: np.ndarray, inverted: bool = False, rgba: bool = False) -> str:
    """Encode a float/bool mask into a base64 PNG string matching paleographic APIs."""
    fg = (np.asarray(mask) > 0.5)
    if rgba:
        arr = np.zeros((*fg.shape, 4), dtype=np.uint8)
        arr[fg] = [15, 15, 15, 255]
        im = Image.fromarray(arr, mode="RGBA")
    elif inverted:
        arr = np.where(fg, 240, 15).astype(np.uint8)
        im = Image.fromarray(arr, mode="L")
    else:
        arr = np.where(fg, 15, 245).astype(np.uint8)
        im = Image.fromarray(arr, mode="L")

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def synthetic_query_and_page(tmp_path: Path) -> dict[str, object]:
    """Generate a curved-artifact query PNG and a synthetic woodblock page with planted match."""
    target_mask = draw_synthetic_glyph("target_arch", size=48)
    query_img = make_curved_artifact_image(target_mask, canvas_size=128, seed=7)
    query_path = tmp_path / "query_target.png"
    query_img.save(query_path)

    page_img, expected_box = make_synthetic_woodblock_page(
        planted_pattern="target_arch",
        planted_pos=(140, 110),
        glyph_size=28,
        page_size=(320, 420),
        seed=99,
    )
    page_path = tmp_path / "p-001.png"
    page_img.save(page_path)

    return {
        "query_path": query_path,
        "page_path": page_path,
        "expected_box": expected_box,
        "target_mask": target_mask,
    }


@pytest.fixture
def synthetic_ttf_path(tmp_path: Path) -> Path:
    return make_synthetic_ttf(tmp_path / "synthetic_seal.ttf")
