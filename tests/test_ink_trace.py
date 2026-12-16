"""Offline tests for native-pixel ink density, loop openness, maximin continuity, and stem-bar forensics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from epigraphy_kit.ink_trace import (
    DEFAULT_CONTOUR_BANDS,
    InkMapConfig,
    build_ink_trace_sheet,
    compute_ink_darkness_map,
    detect_horizontal_bars,
    measure_loop_openness,
    render_ink_contours,
    score_stroke_continuity,
)


def test_ink_darkness_map_gradient_red_ink_and_contours(tmp_path: Path) -> None:
    h, w = 80, 100
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong curved illumination gradient: left=240, right=140
    substrate = 240.0 - 100.0 * (xx / w)
    img = substrate.copy()
    # Two dark strokes at opposite illumination ends (left bright side & right shadow side)
    img[20:60, 18:24] -= 95.0
    img[20:60, 74:80] -= 95.0
    # Faint wash patch in middle (~30% of stroke darkness)
    img[30:50, 44:56] -= 28.0

    darkness = compute_ink_darkness_map(np.clip(img, 0, 255).astype(np.uint8))
    assert darkness.shape == (h, w)
    assert darkness.dtype == np.float32

    # Bare substrate near 0 on both bright and shadow ends
    assert float(darkness[10, 10]) < 0.08
    assert float(darkness[10, 90]) < 0.08
    # Both left & right stroke cores near 1.0 despite 100-level illumination slope
    assert float(darkness[40, 21]) > 0.85
    assert float(darkness[40, 77]) > 0.85
    # Wash patch in mid-range (cream/orange band)
    wash = float(darkness[40, 50])
    assert 0.15 <= wash <= 0.45

    # Vermilion red seal ink on cream paper using color_mode=True
    rgb = np.full((64, 64, 3), [235, 225, 200], dtype=np.uint8)
    rgb[16:48, 28:36] = [210, 35, 30]  # High R, low G/B
    red_dark = compute_ink_darkness_map(rgb, InkMapConfig(color_mode=True))
    assert float(red_dark[32, 32]) > 0.85
    assert float(red_dark[8, 8]) < 0.08

    # Verify exact 5-band false-color contour rendering
    ramp = np.array([[0.05, 0.25, 0.42, 0.58, 0.85]], dtype=np.float32)
    out_png = tmp_path / "contours.png"
    contour_im = render_ink_contours(ramp, scale=2, output_path=out_png)
    assert out_png.exists()
    assert contour_im.size == (10, 2)
    carr = np.asarray(contour_im)
    for idx, (_, _, expected_rgb) in enumerate(DEFAULT_CONTOUR_BANDS):
        assert tuple(int(v) for v in carr[0, idx * 2]) == expected_rgb


def test_measure_loop_openness_distinguishes_open_loop_from_pooled_blob() -> None:
    h, w = 80, 140
    darkness = np.full((h, w), 0.02, dtype=np.float32)

    # Helper to paint a ring
    yy, xx = np.mgrid[0:h, 0:w]
    # Reference open counter at (25, 40)
    r_ref = np.hypot(xx - 25, yy - 40)
    darkness[(r_ref >= 9) & (r_ref <= 14)] = 0.90

    # Candidate 1: true open loop at (70, 40)
    r_open = np.hypot(xx - 70, yy - 40)
    darkness[(r_open >= 9) & (r_open <= 14)] = 0.92

    # Candidate 2: pooled ink blob at (115, 40) (interior filled with 0.52 pooled ink)
    r_pool = np.hypot(xx - 115, yy - 40)
    darkness[(r_pool >= 9) & (r_pool <= 14)] = 0.92
    darkness[r_pool < 9] = 0.52

    ref_roi = (18, 33, 33, 48)
    open_res = measure_loop_openness(
        darkness,
        (63, 33, 78, 48),
        reference_rois=[ref_roi],
        label="true_loop",
    )
    pooled_res = measure_loop_openness(
        darkness,
        (108, 33, 123, 48),
        reference_rois=[ref_roi],
        label="pooled_blob",
    )

    assert open_res.is_open is True
    assert open_res.classification == "open_counter"
    assert open_res.min_darkness < 0.05
    assert open_res.contrast_delta is not None and abs(open_res.contrast_delta) < 0.05
    assert open_res.openness_ratio is not None and open_res.openness_ratio > 0.95

    assert pooled_res.is_open is False
    assert pooled_res.classification == "pooled_ink"
    assert pooled_res.min_darkness >= 0.50
    assert pooled_res.contrast_delta is not None and pooled_res.contrast_delta > 0.45
    assert pooled_res.openness_ratio is not None and pooled_res.openness_ratio < 0.55
    assert pooled_res.to_dict()["classification"] == "pooled_ink"


def test_score_stroke_continuity_connected_u_bridge_vs_substrate_gap() -> None:
    darkness = np.full((60, 70), 0.02, dtype=np.float32)

    # U-shaped continuous ink bridge connecting (12, 15) down to y=45 across to x=55 and up to (55, 15)
    darkness[12:48, 10:15] = 0.85
    darkness[44:48, 10:58] = 0.78
    darkness[12:48, 53:58] = 0.85

    conn = score_stroke_continuity(darkness, (12, 15), (55, 15), connectivity=8, label="u_bridge")
    assert conn.is_continuous is True
    assert conn.bottleneck_darkness >= 0.75
    assert conn.path[0] == (12, 15)
    assert conn.path[-1] == (55, 15)
    # Path must detour down through the U-bridge rather than crossing bare substrate at y=15
    assert max(y for _, y in conn.path) >= 44

    # Cut a 4px bare-substrate gap across the bottom bar
    broken_map = darkness.copy()
    broken_map[42:50, 32:36] = 0.02
    disc = score_stroke_continuity(broken_map, (12, 15), (55, 15), connectivity=8, label="broken")
    assert disc.is_continuous is False
    assert disc.bottleneck_darkness < 0.05

    # Out-of-bounds coordinates raise ValueError
    with pytest.raises(ValueError):
        score_stroke_continuity(darkness, (-1, 10), (10, 10))


def test_detect_horizontal_bars_pitch_widths_and_protrusion(tmp_path: Path) -> None:
    def make_stem_glyph(protrude_above: bool) -> np.ndarray:
        arr = np.full((96, 80), 0.02, dtype=np.float32)
        # Central vertical stem at x=38..42 (width 4px)
        y_start = 10 if protrude_above else 24
        arr[y_start:82, 38:42] = 0.90
        # 3 horizontal crossbars with vertical pitch = 18px and increasing widths
        # Bar 1: y=24..28 (center 25.5), width 24px (x=28..52)
        arr[24:28, 28:52] = 0.92
        # Bar 2: y=42..46 (center 43.5), width 36px (x=22..58)
        arr[42:46, 22:58] = 0.92
        # Bar 3: y=60..64 (center 61.5), width 48px (x=16..64)
        arr[60:64, 16:64] = 0.92
        return arr

    # Case A: protruding stem above Bar 1 (14px protrusion)
    prof_protrude = detect_horizontal_bars(make_stem_glyph(protrude_above=True), stem_roi=(10, 4, 70, 90))
    assert 38 <= prof_protrude.stem_x <= 41
    assert len(prof_protrude.bars) == 3
    assert [b.width for b in prof_protrude.bars] == [24, 36, 48]
    assert prof_protrude.mean_pitch is not None
    assert abs(prof_protrude.mean_pitch - 18.0) < 0.5
    assert prof_protrude.stem_protrudes_above_bar1 is True
    assert prof_protrude.protrusion_above_bar1_px == 14
    assert prof_protrude.stem_protrudes_below_last_bar is True
    assert prof_protrude.protrusion_below_last_bar_px == 18

    # Case B: flush top cap at Bar 1 (0px protrusion above Bar 1)
    prof_flush = detect_horizontal_bars(make_stem_glyph(protrude_above=False), stem_roi=(10, 4, 70, 90))
    assert len(prof_flush.bars) == 3
    assert prof_flush.stem_protrudes_above_bar1 is False
    assert prof_flush.protrusion_above_bar1_px == 0

    # End-to-end forensic sheet generation
    im = Image.new("L", (80, 96), 240)
    dr = ImageDraw.Draw(im)
    dr.line([(40, 10), (40, 82)], fill=20, width=4)
    dr.line([(28, 26), (52, 26)], fill=20, width=4)
    sheet_path = build_ink_trace_sheet(
        im,
        make_stem_glyph(protrude_above=True),
        tmp_path / "trace_sheet.png",
        bar_profile=prof_protrude,
        scale=3,
    )
    assert sheet_path.exists()
    with Image.open(sheet_path) as sh:
        assert sh.width >= 560 and sh.height >= 300
