"""Offline tests for shoulder-split red-on-cyan stroke overlays, ablation masking, and 3-band ranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from epigraphy_kit.overlay_compare import (
    OverlayConfig,
    apply_region_mask,
    build_overlay_comparison_sheet,
    compare_stroke_overlay,
    rank_overlay_codh,
    rank_overlay_folder,
    render_red_cyan_overlay,
)
from tests.conftest import draw_synthetic_glyph, make_curved_artifact_image


def _make_split_compound(top_style: str, bottom_style: str, size: int = 96) -> Image.Image:
    """Create a crisp dark-on-light compound glyph with distinct upper and lower registers."""
    im = Image.new("L", (size, size), 245)
    dr = ImageDraw.Draw(im)
    w = max(3, size // 24)
    m = size // 8
    mid = int(size * 0.44)

    if top_style == "roof":
        # 宀-like roof cap
        dr.line([size // 2, m - 4, size // 2, m + 6], fill=20, width=w)
        dr.line([m, m + 6, size - m, m + 6], fill=20, width=w)
        dr.line([m, m + 6, m, mid - 6], fill=20, width=w)
        dr.line([size - m, m + 6, size - m, mid - 6], fill=20, width=w)
    elif top_style == "x_crown":
        # Diagonal X crown (very different from roof)
        dr.line([m, m, size - m, mid - 4], fill=20, width=w)
        dr.line([size - m, m, m, mid - 4], fill=20, width=w)
    else:
        raise ValueError(top_style)

    if bottom_style == "grid":
        # 田-like lower box
        dr.rectangle([m + 4, mid + 4, size - m - 4, size - m], outline=20, width=w)
        dr.line([size // 2, mid + 4, size // 2, size - m], fill=20, width=w)
        dr.line([m + 4, (mid + size - m) // 2, size - m - 4, (mid + size - m) // 2], fill=20, width=w)
    elif bottom_style == "bars":
        # Three spaced horizontal bars
        for frac in (0.54, 0.70, 0.86):
            y = int(size * frac)
            dr.line([m + 4, y, size - m - 4, y], fill=20, width=w)
    else:
        raise ValueError(bottom_style)

    return im


def test_compare_stroke_overlay_split_ratio_3_bands_and_red_cyan_render() -> None:
    q = _make_split_compound("roof", "grid")
    same = _make_split_compound("roof", "grid")
    diff_bottom = _make_split_compound("roof", "bars")

    cfg = OverlayConfig(size=96, split_ratio=0.45, blur_sigma=2.0)
    res_same = compare_stroke_overlay(
        q, same, label="same", config=cfg, query_color_mode=True, candidate_color_mode=True
    )
    res_diff = compare_stroke_overlay(
        q, diff_bottom, label="diff_bottom", config=cfg, query_color_mode=True, candidate_color_mode=True
    )

    assert res_same.score.full_cosine > 0.95
    assert res_same.score.above_split_cosine is not None and res_same.score.above_split_cosine > 0.95
    assert res_same.score.below_split_cosine is not None and res_same.score.below_split_cosine > 0.95
    assert res_same.score.band_mean_cosine > 0.95

    # diff_bottom shares top roof but differs in lower register
    assert res_diff.score.above_split_cosine is not None
    assert res_diff.score.below_split_cosine is not None
    assert res_diff.score.above_split_cosine > res_diff.score.below_split_cosine + 0.15
    assert res_diff.score.top_cosine > res_diff.score.bot_cosine + 0.10
    assert res_same.score.full_cosine > res_diff.score.full_cosine + 0.10

    # Verify red-on-cyan pixel colors on simple synthetic strokes
    qs = np.zeros((40, 40), dtype=np.float32)
    cs = np.zeros((40, 40), dtype=np.float32)
    qs[10:15, 5:35] = 1.0  # query-only horizontal bar
    cs[25:30, 5:35] = 1.0  # candidate-only horizontal bar
    qs[5:35, 18:22] = 1.0  # shared vertical overlap
    cs[5:35, 18:22] = 1.0

    ov = render_red_cyan_overlay(qs, cs, split_ratio=0.5, mask_box=(0.0, 0.0, 0.2, 0.2), output_size=80)
    arr = np.asarray(ov)
    # Background pixel (bottom-right) is white
    assert tuple(int(v) for v in arr[75, 75]) == (255, 255, 255)
    # Query-only stroke is red (high R, low G/B)
    r, g, b = (int(v) for v in arr[24, 60])
    assert r > 200 and g < 60 and b < 60
    # Candidate-only stroke is cyan (low R, high G/B)
    r, g, b = (int(v) for v in arr[54, 60])
    assert r < 60 and g > 180 and b > 200
    # Overlapping stroke is dark (all channels low)
    r, g, b = (int(v) for v in arr[24, 40])
    assert r < 40 and g < 40 and b < 40


def test_mask_box_ablation_control() -> None:
    q = _make_split_compound("roof", "grid")
    c_diff_top = _make_split_compound("x_crown", "grid")

    base_cfg = OverlayConfig(size=96, blur_sigma=2.0)
    ablated_cfg = OverlayConfig(size=96, blur_sigma=2.0, mask_box=(0.0, 0.0, 1.0, 0.45))

    base = compare_stroke_overlay(
        q, c_diff_top, label="unmasked", config=base_cfg, query_color_mode=True, candidate_color_mode=True
    )
    ablated = compare_stroke_overlay(
        q, c_diff_top, label="top_masked", config=ablated_cfg, query_color_mode=True, candidate_color_mode=True
    )

    # Masking out the mismatching top radical must significantly raise cosine similarity
    assert ablated.score.full_cosine > base.score.full_cosine + 0.12
    assert ablated.score.to_dict()["mask_box"] == [0.0, 0.0, 1.0, 0.45]

    with pytest.raises(ValueError):
        apply_region_mask(np.ones((32, 32), dtype=np.float32), (0.8, 0.0, 0.2, 1.0))


def test_rank_overlay_folder_codh_subset_and_sheet(tmp_path: Path) -> None:
    from tests.test_codh_match import _build_synthetic_codh_zip_bytes, _make_seal_jpeg_bytes

    q_img = make_curved_artifact_image(draw_synthetic_glyph("target_arch", size=48), canvas_size=128)
    q_path = tmp_path / "query.png"
    q_img.save(q_path)

    # 1. Folder ranking
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    (cand_dir / "富.png").write_bytes(_make_seal_jpeg_bytes("target_arch", red_ink=True))
    (cand_dir / "田.png").write_bytes(_make_seal_jpeg_bytes("grid_box", red_ink=False))
    (cand_dir / "三.png").write_bytes(_make_seal_jpeg_bytes("tri_bars", red_ink=False))

    cfg = OverlayConfig(size=80, split_ratio=0.48, rank_by="band_mean")
    folder_hits = rank_overlay_folder(q_path, cand_dir, config=cfg, top_k=5)
    assert len(folder_hits) == 3
    assert folder_hits[0].score.char == "富"
    assert folder_hits[0].score.band_mean_cosine > folder_hits[1].score.band_mean_cosine + 0.15

    # 2. CODH ZIP subset ranking
    zip_path = tmp_path / "TE00001.zip"
    zip_path.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))
    codh_hits = rank_overlay_codh(
        q_path,
        [zip_path],
        char_pool=["富", "德", "壽"],
        config=cfg,
        top_k=5,
        max_per_char=1,
    )
    assert codh_hits
    assert codh_hits[0].score.char == "富"
    assert codh_hits[0].candidate_image is not None

    # 3. Comparison sheet rendering
    sheet = build_overlay_comparison_sheet(
        q_path,
        codh_hits,
        tmp_path / "overlay_sheet.png",
        query_name="query",
    )
    assert sheet.exists()
    with Image.open(sheet) as sh:
        assert sh.width >= 640 and sh.height >= 200
