"""Tests for multi-channel FFT ZNCC templates and glyph descriptors."""

from __future__ import annotations

import numpy as np

from epigraphy_kit.features import (
    build_multiscale_templates,
    compute_glyph_descriptor,
    make_multichannel_maps,
    make_zncc_template,
    score_descriptor_batch,
    shift_image,
)
from epigraphy_kit.preprocess import normalize_square
from tests.conftest import draw_synthetic_glyph


def test_make_multichannel_maps_and_zncc_template() -> None:
    glyph = draw_synthetic_glyph("target_arch", size=48)
    chans = make_multichannel_maps(glyph)
    assert len(chans) == 5
    for ch in chans:
        assert ch.shape == (48, 48)
        assert ch.dtype == np.float32

    tmpl = make_zncc_template(glyph, target_h=28, target_w=26)
    assert tmpl.height == 28
    assert tmpl.width == 26
    assert len(tmpl.channels) == 5
    assert tmpl.ink_mass > 10.0
    for ch in tmpl.channels:
        assert abs(float(ch.mean())) < 1e-4
        assert abs(float(np.linalg.norm(ch)) - 1.0) < 1e-3

    multi = build_multiscale_templates(glyph, heights=(24, 29), aspect_factors=(0.88, 1.04))
    assert len(multi) == 4


def test_descriptor_self_similarity_beats_distractors_under_shift() -> None:
    patterns = ["target_arch", "grid_box", "tri_bars", "diagonal_x", "concentric_o", "fork_trident"]
    f1s, f2s, fgs, aspects = [], [], [], []
    for pat in patterns:
        norm, asp = normalize_square(draw_synthetic_glyph(pat, size=48), size=48)
        assert norm is not None
        d = compute_glyph_descriptor(norm)
        f1s.append(d.blur_fine)
        f2s.append(d.blur_coarse)
        fgs.append(d.grad_orient)
        aspects.append(asp)

    q_norm, q_asp = normalize_square(draw_synthetic_glyph("target_arch", size=48), size=48)
    assert q_norm is not None
    # Shift query by 2 pixels to verify shift tolerance
    q_shifted = shift_image(q_norm, dy=2, dx=0)

    scores = score_descriptor_batch(
        np.vstack(f1s),
        np.vstack(f2s),
        np.vstack(fgs),
        np.asarray(aspects, dtype=np.float32),
        q_shifted,
        q_asp,
    )
    best_idx = int(np.argmax(scores))
    assert best_idx == 0
    assert scores[0] > 0.90
    assert scores[0] - float(np.max(scores[1:])) > 0.15
