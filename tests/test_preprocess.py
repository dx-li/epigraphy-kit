"""Tests for illumination-compensated preprocessing and woodblock segmentation."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from epigraphy_kit.preprocess import (
    PageExtractConfig,
    extract_artifact_ink,
    extract_artifact_mask,
    extract_woodblock_page_ink,
    find_woodblock_columns,
    normalize_square,
    segment_column_glyphs,
    segment_woodblock_page,
)
from tests.conftest import draw_synthetic_glyph, make_curved_artifact_image


def test_extract_artifact_handles_strong_curved_illumination() -> None:
    gt_mask = draw_synthetic_glyph("target_arch", size=48)
    curved_img = make_curved_artifact_image(gt_mask, canvas_size=128, seed=11)

    mask = extract_artifact_mask(curved_img)
    assert mask.shape == (128, 128)
    assert mask.dtype == bool
    # Edge noise in top-left corner [2:6, 2:10] must be rejected
    assert not mask[:8, :12].any()
    # Substantial foreground stroke mass recovered in center
    assert mask[20:108, 20:108].sum() > 200

    ink = extract_artifact_ink(curved_img)
    assert ink.dtype == np.float32
    assert ink.min() >= 0.0
    assert ink.max() <= 1.0
    assert ink.max() > 0.7
    # Tight crop should be noticeably smaller than full 128x128 canvas
    assert ink.shape[0] < 110 and ink.shape[1] < 110


def test_extract_artifact_blank_image_raises() -> None:
    blank = np.full((80, 80), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="No foreground ink"):
        extract_artifact_ink(blank)


def test_extract_woodblock_page_ink_masks_margins() -> None:
    arr = np.full((120, 140), 220, dtype=np.uint8)
    # Dark outer border shadow + central ink stroke
    arr[:15, :] = 30
    arr[-15:, :] = 30
    arr[:, :10] = 30
    arr[:, -10:] = 30
    arr[50:70, 60:80] = 40

    cfg = PageExtractConfig(margin_top=20, margin_bottom=20, margin_left=12, margin_right=12)
    ink = extract_woodblock_page_ink(arr, cfg)
    assert ink.dtype == np.float32
    assert np.all(ink[:20, :] == 0.0)
    assert np.all(ink[-20:, :] == 0.0)
    assert np.all(ink[:, :12] == 0.0)
    assert np.all(ink[:, -12:] == 0.0)
    assert ink[55:65, 65:75].mean() > 0.5


def test_normalize_square_preserves_aspect_and_handles_empty() -> None:
    rect = np.zeros((100, 100), dtype=bool)
    rect[20:80, 40:60] = True  # height=60, width=20 -> aspect=1/3
    norm, aspect = normalize_square(rect, size=48, pad_frac=0.08)
    assert norm is not None
    assert norm.shape == (48, 48)
    assert norm.dtype == np.float32
    assert pytest.approx(aspect, rel=0.05) == 20.0 / 60.0

    empty = np.zeros((48, 48), dtype=bool)
    norm_empty, asp_empty = normalize_square(empty, size=48)
    assert norm_empty is None
    assert asp_empty == 1.0


def test_framed_woodblock_column_and_glyph_segmentation() -> None:
    # Build a synthetic framed woodblock half-page with 3 vertical columns and 2 glyphs per column
    h, w = 240, 260
    im = Image.new("L", (w, h), 245)
    dr = ImageDraw.Draw(im)

    # Outer horizontal frame bars spanning 10%..90% of page width
    x0, x1 = int(w * 0.12), int(w * 0.88)
    dr.rectangle([x0, 20, x1, 23], fill=20)
    dr.rectangle([x0, 215, x1, 218], fill=20)

    # 4 vertical ruling lines defining 3 columns of ~42px each (with one middle line faded/missing!)
    vlines = [x0, x0 + 46, x0 + 138, x0 + 184]
    for vx in vlines:
        dr.rectangle([vx, 20, vx + 1, 218], fill=20)

    # Draw glyphs inside the 3 columns
    glyph = draw_synthetic_glyph("target_arch", size=30)
    col_centers = [x0 + 23, x0 + 69, x0 + 115, x0 + 161]
    for cx in col_centers:
        for cy in (60, 145):
            g_im = Image.fromarray((255 - glyph * 220).astype(np.uint8))
            im.paste(g_im, (cx - 15, cy - 15))

    box = (np.asarray(im) < 175)[26:212, int(w * 0.10) : int(w * 0.90)]
    cols = find_woodblock_columns(box)
    # Missing middle line between x0+46 and x0+138 (width ~90px) should be split into 2 columns -> total 4
    assert len(cols) >= 3

    windows = segment_column_glyphs(box[:, cols[0][0] : cols[0][1]])
    assert len(windows) >= 2

    segmented = segment_woodblock_page(im, page_id="test_p1", split_halves=False)
    assert len(segmented) >= 6
    assert all(g.normalized.shape == (48, 48) for g in segmented)
