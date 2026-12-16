"""Offline tests for skeleton-normalized 8-orientation HOG and split-register part matching."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from epigraphy_kit.skeleton_match import (
    HAS_SKIMAGE,
    PartCandidate,
    SkeletonConfig,
    binarize_color_glyph,
    compute_skeleton_descriptor,
    load_min_rgb_channel,
    match_split_register,
    normalize_stretch_skeleton,
    score_skeleton_matrix,
    skeletonize_mask,
    split_register_masks,
)
from tests.conftest import draw_synthetic_glyph


def _render_color_seal(
    mask: np.ndarray,
    ink_rgb: tuple[int, int, int],
    paper_rgb: tuple[int, int, int] = (238, 232, 215),
    canvas_size: int = 80,
) -> Image.Image:
    arr = np.empty((canvas_size, canvas_size, 3), dtype=np.uint8)
    arr[:] = paper_rgb
    g_side = int(canvas_size * 0.72)
    resized = np.asarray(
        Image.fromarray((mask * 255).astype(np.uint8)).resize((g_side, g_side), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    oy = (canvas_size - g_side) // 2
    ox = (canvas_size - g_side) // 2
    for c in range(3):
        patch = arr[oy : oy + g_side, ox : ox + g_side, c].astype(np.float32)
        blended = patch * (1.0 - resized) + ink_rgb[c] * resized
        arr[oy : oy + g_side, ox : ox + g_side, c] = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _compose_vertical_glyph(
    top_pattern: str,
    bottom_pattern: str,
    top_h: int = 44,
    bot_h: int = 44,
    width: int = 56,
    gap: int = 4,
) -> np.ndarray:
    top_src = draw_synthetic_glyph(top_pattern, size=48)
    bot_src = draw_synthetic_glyph(bottom_pattern, size=48)
    top_im = Image.fromarray((top_src * 255).astype(np.uint8)).resize(
        (width, top_h), Image.Resampling.BILINEAR
    )
    bot_im = Image.fromarray((bot_src * 255).astype(np.uint8)).resize(
        (width, bot_h), Image.Resampling.BILINEAR
    )
    canvas = np.zeros((top_h + gap + bot_h + 12, width + 12), dtype=bool)
    canvas[6 : 6 + top_h, 6 : 6 + width] = np.asarray(top_im) > 90
    canvas[6 + top_h + gap : 6 + top_h + gap + bot_h, 6 : 6 + width] = np.asarray(bot_im) > 90
    return canvas


def test_min_rgb_vermilion_red_ink_matches_black_ink_and_inverted_rubbing() -> None:
    glyph = draw_synthetic_glyph("target_arch", size=48)
    red_im = _render_color_seal(glyph, ink_rgb=(205, 30, 25))
    black_im = _render_color_seal(glyph, ink_rgb=(25, 25, 25))
    inverted_im = _render_color_seal(glyph, ink_rgb=(235, 235, 235), paper_rgb=(22, 22, 22))

    # min(R,G,B) collapses vermilion red ink (205,30,25) to ~25 just like black ink
    min_red = load_min_rgb_channel(red_im)
    assert float(min_red.min()) < 45.0

    m_red = binarize_color_glyph(red_im)
    m_blk = binarize_color_glyph(black_im)
    m_inv = binarize_color_glyph(inverted_im)
    assert m_red is not None and m_blk is not None and m_inv is not None

    cfg = SkeletonConfig()
    t_red, a_red = normalize_stretch_skeleton(m_red, cfg)
    t_blk, a_blk = normalize_stretch_skeleton(m_blk, cfg)
    t_inv, a_inv = normalize_stretch_skeleton(m_inv, cfg)
    assert t_red is not None and t_blk is not None and t_inv is not None

    # Compare red & inverted against black + distractor
    dist_im = _render_color_seal(draw_synthetic_glyph("concentric_o", size=48), ink_rgb=(25, 25, 25))
    t_dist, a_dist = normalize_stretch_skeleton(binarize_color_glyph(dist_im), cfg)  # type: ignore[arg-type]
    assert t_dist is not None

    mat = np.vstack(
        [
            compute_skeleton_descriptor(t_blk, cfg).to_weighted_vector(cfg.weights),
            compute_skeleton_descriptor(t_inv, cfg).to_weighted_vector(cfg.weights),
            compute_skeleton_descriptor(t_dist, cfg).to_weighted_vector(cfg.weights),
        ]
    )
    asps = np.asarray([a_blk, a_inv, a_dist], dtype=np.float32)
    scores = score_skeleton_matrix(mat, asps, t_red, a_red, cfg)
    assert scores[0] > 0.80
    assert scores[1] > 0.75
    assert scores[0] > scores[2] + 0.25


def test_skeleton_removes_thickness_and_both_thinning_backends_work() -> None:
    base = draw_synthetic_glyph("target_arch", size=64) > 0.5
    thick = ndimage.binary_dilation(base, iterations=3)
    # Stretch thick variant horizontally (simulating wide seal block vs narrow brush)
    thick_wide = (
        np.asarray(
            Image.fromarray(thick.astype(np.uint8) * 255).resize((96, 64), Image.Resampling.BILINEAR)
        )
        > 100
    )

    # Verify both scikit-image and pure-NumPy Zhang-Suen fallback produce valid thinner skeletons
    sk_fallback = skeletonize_mask(thick, use_skimage=False)
    assert sk_fallback.any() and int(sk_fallback.sum()) < int(thick.sum())
    if HAS_SKIMAGE:
        sk_sci = skeletonize_mask(thick, use_skimage=True)
        assert sk_sci.any() and int(sk_sci.sum()) < int(thick.sum())

    cfg = SkeletonConfig()
    q_thick, q_asp = normalize_stretch_skeleton(base, cfg)
    c_same, a_same = normalize_stretch_skeleton(thick_wide, cfg)
    c_diff, a_diff = normalize_stretch_skeleton(draw_synthetic_glyph("diagonal_x", size=64) > 0.5, cfg)
    assert q_thick is not None and c_same is not None and c_diff is not None

    desc = compute_skeleton_descriptor(c_same, cfg)
    assert desc.blur.shape == (576,)
    assert desc.soft_dist.shape == (256,)
    assert desc.grad_orient.shape == (512,)
    assert desc.to_weighted_vector(cfg.weights).shape == (cfg.vector_dim,) == (1344,)

    mat = np.vstack(
        [
            desc.to_weighted_vector(cfg.weights),
            compute_skeleton_descriptor(c_diff, cfg).to_weighted_vector(cfg.weights),
        ]
    )
    scores = score_skeleton_matrix(mat, np.asarray([a_same, a_diff], dtype=np.float32), q_thick, q_asp, cfg)
    assert scores[0] > scores[1] + 0.20

    # Extreme aspect mismatch beyond aspect_tolerance incurs penalty
    penalized = score_skeleton_matrix(
        mat[:1], np.asarray([q_asp * 4.0], dtype=np.float32), q_thick, q_asp, cfg
    )
    assert penalized[0] < scores[0]


def test_split_register_part_matching_handles_vertical_stretch_and_hybrids() -> None:
    # Query: compressed upper target_arch + stretched lower fork_trident
    query_mask = _compose_vertical_glyph("target_arch", "fork_trident", top_h=30, bot_h=56)

    up, lo = split_register_masks(query_mask, upper_frac=0.55, lower_frac=0.55)
    assert up is not None and lo is not None
    assert up.shape[0] > 0 and lo.shape[0] > 0

    candidates = [
        PartCandidate(
            label="both_match",
            char="合",
            source="synth",
            mask=_compose_vertical_glyph("target_arch", "fork_trident", top_h=50, bot_h=38),
        ),
        PartCandidate(
            label="upper_only",
            char="上",
            source="synth",
            mask=_compose_vertical_glyph("target_arch", "concentric_o", top_h=44, bot_h=44),
        ),
        PartCandidate(
            label="lower_only",
            char="下",
            source="synth",
            mask=_compose_vertical_glyph("diagonal_x", "fork_trident", top_h=44, bot_h=44),
        ),
        PartCandidate(
            label="distractor",
            char="雜",
            source="synth",
            mask=_compose_vertical_glyph("tri_bars", "grid_box", top_h=44, bot_h=44),
        ),
    ]

    result = match_split_register(
        query_mask,
        candidates,
        upper_frac=0.55,
        lower_frac=0.55,
        top_k=4,
        pre_extracted_mask=True,
    )
    assert result.joint_hits[0].label == "both_match"
    assert result.upper_hits[0].label in {"both_match", "upper_only"}
    assert result.upper_hits[1].label in {"both_match", "upper_only"}
    assert result.lower_hits[0].label in {"both_match", "lower_only"}
    assert result.lower_hits[1].label in {"both_match", "lower_only"}
    by_label = {m.label: m for m in result.joint_hits}
    assert by_label["both_match"].joint_score > by_label["distractor"].joint_score + 0.15
    assert by_label["upper_only"].upper_score > by_label["distractor"].upper_score
    assert by_label["lower_only"].lower_score > by_label["distractor"].lower_score

    payload = result.to_dict()
    assert len(payload["joint_hits"]) == 4  # type: ignore[arg-type]
