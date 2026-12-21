"""Unit tests for Stage-2 pairwise geometric/visual reranker (`training/rerank_pairwise.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
_TRAINING = _ROOT / "training"
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from rerank_pairwise import (
    DEFAULT_FEATURE_NAMES,
    fit_rerank_weights_lobo,
    prepare_batch_features,
    prepare_glyph_features,
    rerank_topk_candidates,
    score_glyph_pair,
    score_query_against_candidates,
)


def _make_base_glyph(h: int = 64, w: int = 64) -> np.ndarray:
    """Create a simple synthetic character ('日'-like rectangle with middle crossbar)."""
    m = np.zeros((h, w), dtype=np.float32)
    m[14:50, 18:22] = 1.0  # left vertical
    m[14:50, 42:46] = 1.0  # right vertical
    m[14:18, 18:46] = 1.0  # top bar
    m[46:50, 18:46] = 1.0  # bottom bar
    m[30:34, 18:46] = 1.0  # middle bar
    return m


def _make_one_stroke_diff_glyph(h: int = 64, w: int = 64) -> np.ndarray:
    """Create a 1-stroke-difference hard negative ('目'-like: two inner crossbars instead of one)."""
    m = np.zeros((h, w), dtype=np.float32)
    m[14:50, 18:22] = 1.0
    m[14:50, 42:46] = 1.0
    m[14:18, 18:46] = 1.0
    m[46:50, 18:46] = 1.0
    m[25:29, 18:46] = 1.0  # extra upper bar
    m[36:40, 18:46] = 1.0  # extra lower bar
    return m


class TestPairwiseGeometricReranker:
    def test_identical_glyph_scores_near_one(self):
        m = _make_base_glyph()
        f = prepare_glyph_features(m)
        s = score_glyph_pair(f, f, max_shift=3)
        for name in DEFAULT_FEATURE_NAMES:
            assert s[name] > 0.99, f"Expected {name} ~ 1.0, got {s[name]}"
        assert s["best_dy"] == 0.0
        assert s["best_dx"] == 0.0

    def test_shift_alignment_recovers_small_translation(self):
        m = _make_base_glyph()
        shifted = np.zeros_like(m)
        # Shift query by (+2, -2) relative to candidate -> candidate must shift (+2, -2)
        shifted[16:52, 16:44] = m[14:50, 18:46]
        fq = prepare_glyph_features(shifted)
        fc = prepare_glyph_features(m)

        s_no_shift = score_glyph_pair(fq, fc, max_shift=0)
        s_shifted = score_glyph_pair(fq, fc, max_shift=3)
        assert s_shifted["best_dy"] == 2.0
        assert s_shifted["best_dx"] == -2.0
        assert s_shifted["mask_dice"] > 0.98
        assert s_shifted["chamfer_sim"] > 0.98
        assert s_shifted["mask_dice"] > s_no_shift["mask_dice"]

    def test_separates_one_stroke_difference_hard_negative(self):
        q = prepare_glyph_features(_make_base_glyph())
        c_true = prepare_glyph_features(_make_base_glyph())
        c_hard = prepare_glyph_features(_make_one_stroke_diff_glyph())

        s_true = score_glyph_pair(q, c_true, max_shift=2)
        s_hard = score_glyph_pair(q, c_hard, max_shift=2)
        for name in DEFAULT_FEATURE_NAMES:
            assert s_true[name] > s_hard[name], f"{name} failed to separate 1-stroke diff"

    def test_aspect_variants_improve_stretched_match(self):
        from scipy.ndimage import zoom

        m = _make_base_glyph()
        z = zoom(m, (1.08, 0.92), order=1)
        stretched = np.zeros_like(m)
        h, w = m.shape
        zh, zw = z.shape
        sy0 = max(0, (zh - h) // 2)
        sx0 = max(0, (zw - w) // 2)
        dy0 = max(0, (h - zh) // 2)
        dx0 = max(0, (w - zw) // 2)
        ch, cw = min(zh, h), min(zw, w)
        stretched[dy0 : dy0 + ch, dx0 : dx0 + cw] = z[sy0 : sy0 + ch, sx0 : sx0 + cw]

        fq = prepare_glyph_features(stretched)
        fc = prepare_glyph_features(m)

        s_plain = score_glyph_pair(fq, fc, max_shift=2, aspect_variants=None)
        s_asp = score_glyph_pair(fq, fc, max_shift=2, aspect_variants=[(1.0, 1.0), (1.08, 0.92), (0.92, 1.08)])
        assert s_asp["mask_dice"] > s_plain["mask_dice"]
        assert s_asp["chamfer_sim"] > s_plain["chamfer_sim"]

    def test_drop_worst_patch_handles_damaged_quadrant(self):
        m_clean = _make_base_glyph()
        m_damaged = m_clean.copy()
        # Erase top-left quadrant (PD300-like localized damage)
        m_damaged[:32, :32] = 0.0

        fq = prepare_glyph_features(m_damaged)
        fc = prepare_glyph_features(m_clean)

        s_all = score_glyph_pair(fq, fc, max_shift=1, drop_worst_patch=0)
        s_drop = score_glyph_pair(fq, fc, max_shift=1, drop_worst_patch=1)
        assert s_drop["patch_quad_sim"] > s_all["patch_quad_sim"]
        assert s_drop["patch_strip_sim"] >= s_all["patch_strip_sim"]

    def test_rerank_topk_candidates_promotes_exact_match(self):
        m_true = _make_base_glyph()
        m_hard = _make_one_stroke_diff_glyph()
        m_other = np.zeros_like(m_true)
        m_other[20:44, 28:36] = 1.0

        q_feat = prepare_glyph_features(m_true)
        cand_feats = prepare_batch_features(np.stack([m_hard, m_true, m_other]))
        geom_mat = score_query_against_candidates(q_feat, cand_feats, max_shift=2)
        assert geom_mat.shape == (3, len(DEFAULT_FEATURE_NAMES))

        # Bi-encoder slightly prefers hard negative (idx 0) over true match (idx 1)
        base_scores = np.array([0.82, 0.80, 0.30], dtype=np.float32)
        comb, diag = rerank_topk_candidates(base_scores, geom_mat, geom_weight=0.5)
        assert int(np.argmax(comb)) == 1
        assert "base_z" in diag and "geom_z" in diag and "feature_z" in diag

    def test_fit_rerank_weights_lobo(self):
        m_true = _make_base_glyph()
        m_hard = _make_one_stroke_diff_glyph()
        m_other = np.zeros_like(m_true)
        m_other[20:44, 28:36] = 1.0

        q_feat = prepare_glyph_features(m_true)
        cand_feats = prepare_batch_features(np.stack([m_hard, m_true, m_other]))
        geom_mat = score_query_against_candidates(q_feat, cand_feats, max_shift=2)

        # Across 3 books, bi-encoder always misranks hard negative #1, geom puts true match #1
        n_q = 6
        base_list = [np.array([0.82, 0.80, 0.30], dtype=np.float32) for _ in range(n_q)]
        geom_list = [geom_mat for _ in range(n_q)]
        cand_cps_list = [np.array([2, 1, 3], dtype=np.int64) for _ in range(n_q)]
        target_cps = [1] * n_q
        q_books = ["b1", "b1", "b2", "b2", "b3", "b3"]

        res = fit_rerank_weights_lobo(base_list, geom_list, cand_cps_list, target_cps, q_books, metric="MRR")
        assert res["recommended_geom_weight"] > 0.0
        assert res["oof_R@1"] == pytest.approx(1.0)
        assert res["oof_MRR"] == pytest.approx(1.0)
        assert set(res["per_fold"].keys()) == {"b1", "b2", "b3"}
