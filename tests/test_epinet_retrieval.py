"""Unit tests for EpiNet post-encoding retrieval, reranking, quantization, and fusion upgrades."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
_TRAINING = _ROOT / "training"
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from epinet_eval import (
    apply_alpha_qe_gated,
    apply_multibook_consensus_fair,
    build_mutual_knn_affinity,
    build_total_books_by_cp,
    compute_csls_hubness,
    compute_headword_prototypes,
    dequantize_int8_hadamard_l2,
    dequantize_int8_l2,
    dequantize_uint8_affine_l2,
    eval_retrieval_headword_ranks,
    eval_retrieval_int8_headword_ranks,
    fwht_inverse_rotate,
    fwht_rotate,
    mutual_knn_ppr_rerank,
    pool_headword_scores,
    quantize_int8_absmax,
    quantize_int8_hadamard,
    quantize_uint8_affine,
)
from eval_hybrid_fusion import (
    calibrate_fusion_weight_lobo,
    fuse_neural_and_epidx,
    neural_top200_per_query,
    robust_loc_scale,
    smooth_tail_impute,
    trimmed_loc_scale,
    unsupervised_gallery_dba,
)


class TestEBMultiBookConsensusFair:
    def test_zero_boost_for_one_book_and_same_book_duplicates(self):
        # cp=100 appears 3 times in book 1 (same-book dupes)
        # cp=200 appears once in book 2 (1-book headword)
        # plus low-score background distractors to establish mu/sigma
        cps = [100, 100, 100, 200, 300, 301, 302, 303]
        books = [1, 1, 1, 2, 3, 4, 5, 6]
        scores = [0.92, 0.90, 0.88, 0.91, 0.10, 0.12, 0.08, 0.11]
        total_books = {100: 1, 200: 1, 300: 1, 301: 1, 302: 1, 303: 1}

        final_s, boosts = apply_multibook_consensus_fair(
            cps, books, scores, total_books_by_cp=total_books, consensus_weight=0.08, k_ref=8.0
        )
        assert all(b == 0.0 for b in boosts)
        assert final_s == pytest.approx(scores)

    def test_rare_headword_gets_higher_boost_than_common_with_same_corroboration(self):
        # cp=1 (rare, 2 total books) corroborated by book 2
        # cp=2 (common, 30 total books) corroborated by book 2 with identical scores
        cps = [1, 1, 2, 2, 10, 11, 12, 13]
        books = [1, 2, 1, 2, 3, 4, 5, 6]
        scores = [0.90, 0.85, 0.90, 0.85, 0.10, 0.10, 0.10, 0.10]
        total_books = {1: 2, 2: 30, 10: 1, 11: 1, 12: 1, 13: 1}

        _, boosts = apply_multibook_consensus_fair(
            cps, books, scores, total_books_by_cp=total_books, consensus_weight=0.08, k_ref=8.0
        )
        assert boosts[0] > 0.0
        assert boosts[2] > 0.0
        assert boosts[0] > boosts[2], "Rare 2-book headword must receive a larger fair EB boost than 30-book headword"

    def test_exact_formula_parity_with_rust(self):
        cps = [1, 1, 2, 3, 4, 5]
        books = [10, 20, 30, 40, 50, 60]
        scores = [0.80, 0.70, 0.20, 0.20, 0.15, 0.15]
        total_books = {1: 3, 2: 1, 3: 1, 4: 1, 5: 1}
        w, k_ref = 0.08, 8.0

        arr = np.asarray(scores, dtype=np.float64)
        mu = float(arr.mean())
        sigma = max(float(arr.std()), 0.02)
        z_ex_other = max((0.70 - mu) / sigma - 0.5, 0.0)
        n_other_total = 3 - 1
        eb_scale = math.sqrt(k_ref / (k_ref + n_other_total))
        support_bonus = 0.5 * (1.0 / n_other_total) * eb_scale * min(z_ex_other, 2.5)
        expected_boost_0 = w * math.log1p(z_ex_other * eb_scale + support_bonus)

        final_s, boosts = apply_multibook_consensus_fair(
            cps, books, scores, total_books_by_cp=total_books, consensus_weight=w, k_ref=k_ref
        )
        assert boosts[0] == pytest.approx(expected_boost_0, rel=1e-6, abs=1e-7)
        assert final_s[0] == pytest.approx(scores[0] + expected_boost_0, rel=1e-6, abs=1e-7)
        assert all(b == 0.0 for b in boosts[2:])


class TestHeadwordPooling:
    def test_logsumexp_deduplicates_same_book_and_boosts_distinct_books(self):
        g_cps = np.array([1, 1, 1, 2, 2], dtype=np.int64)
        g_books = np.array([10, 10, 10, 20, 30], dtype=np.int64)
        # cp=1 has 3 same-book dupes; cp=2 has 2 distinct books with identical top score
        idxs = np.array([0, 1, 2, 3, 4])
        scrs = np.array([0.80, 0.79, 0.78, 0.80, 0.80], dtype=np.float32)

        pooled = dict((cp, s) for s, cp in pool_headword_scores(idxs, scrs, g_cps, g_books, pool_mode="logsumexp", lse_temp=0.15))
        # cp=1 reduces to max of single book -> exactly 0.80
        assert pooled[1] == pytest.approx(0.80, abs=1e-5)
        # cp=2 aggregates two distinct books -> strictly greater than 0.80
        assert pooled[2] > pooled[1]

        # Adding another same-book duplicate to cp=1 must not change its LSE score
        g_cps_dup = np.array([1, 1, 1, 1, 2, 2], dtype=np.int64)
        g_books_dup = np.array([10, 10, 10, 10, 20, 30], dtype=np.int64)
        scrs_dup = np.array([0.80, 0.79, 0.78, 0.77, 0.80, 0.80], dtype=np.float32)
        pooled_dup = dict(
            (cp, s)
            for s, cp in pool_headword_scores(
                np.arange(6), scrs_dup, g_cps_dup, g_books_dup, pool_mode="logsumexp", lse_temp=0.15
            )
        )
        assert pooled_dup[1] == pytest.approx(pooled[1], abs=1e-6)

    def test_prototype_blend_prefers_aligned_centroid(self):
        rng = np.random.default_rng(0)
        d = 16
        # Headword 1: two exemplars centered near axis 0
        e1a = np.zeros(d, dtype=np.float32); e1a[0] = 1.0; e1a[1] = 0.2
        e1b = np.zeros(d, dtype=np.float32); e1b[0] = 1.0; e1b[1] = -0.2
        # Headword 2: one lucky exemplar near axis 0, one far exemplar dragging centroid away
        e2a = np.zeros(d, dtype=np.float32); e2a[0] = 1.0; e2a[2] = 0.05
        e2b = np.zeros(d, dtype=np.float32); e2b[5] = 1.0
        g = np.stack([e1a, e1b, e2a, e2b])
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        g_cps = np.array([1, 1, 2, 2], dtype=np.int64)
        protos, _, cp_to_idx = compute_headword_prototypes(g, g_cps)

        q = np.zeros(d, dtype=np.float32); q[0] = 1.0
        p_sims = protos @ q
        sims = g @ q

        res_max = pool_headword_scores(np.arange(4), sims, g_cps, pool_mode="max")
        res_proto = pool_headword_scores(
            np.arange(4),
            sims,
            g_cps,
            pool_mode="prototype_blend",
            proto_weight=0.5,
            proto_sims=p_sims,
            cp_to_proto_idx=cp_to_idx,
        )
        assert res_max[0][1] == 2  # lucky exemplar wins under pure max
        assert res_proto[0][1] == 1  # consistent centroid wins under prototype_blend


class TestDBAAndGatedAlphaQE:
    def test_unsupervised_gallery_dba_unit_norm_and_smoothing(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(1, 16)).astype(np.float32)
        base /= np.linalg.norm(base)
        cluster = base + 0.1 * rng.normal(size=(6, 16)).astype(np.float32)
        cluster /= np.linalg.norm(cluster, axis=1, keepdims=True)
        dba = unsupervised_gallery_dba(cluster, alpha=3.0, k=3, weight=0.5)
        norms = np.linalg.norm(dba, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        # Intra-cluster cosine similarity should increase after DBA
        orig_sim = float((cluster @ cluster.T).mean())
        dba_sim = float((dba @ dba.T).mean())
        assert dba_sim >= orig_sim

    def test_gated_alpha_qe_prevents_noisy_query_drift(self):
        d = 16
        # Gallery lies exclusively in subspace [4:]
        rng = np.random.default_rng(11)
        g = np.zeros((10, d), dtype=np.float32)
        g[:, 4:] = rng.normal(size=(10, d - 4)).astype(np.float32)
        g /= np.linalg.norm(g, axis=1, keepdims=True)

        # Noisy query is orthogonal to gallery (all sim ~ 0 < min_sim)
        q = np.zeros((1, d), dtype=np.float32)
        q[0, 0] = 1.0
        q_exp = apply_alpha_qe_gated(q, g, alpha=2.0, k=5, sim_ratio=0.85, min_sim=0.30)
        assert np.allclose(q_exp, q, atol=1e-6), "Gated aQE must not drift on orthogonal/noisy queries"

        # Clean query matching g[0] and g[1] closely should expand slightly toward them
        g_pair = g.copy()
        g_pair[1] = 0.96 * g_pair[0] + 0.28 * g_pair[1]
        g_pair[1] /= np.linalg.norm(g_pair[1])
        q_clean = (0.98 * g_pair[0] + 0.20 * np.eye(d, dtype=np.float32)[1])[None, :]
        q_clean /= np.linalg.norm(q_clean, axis=1, keepdims=True)
        q_clean_exp = apply_alpha_qe_gated(q_clean, g_pair, alpha=2.0, k=3, sim_ratio=0.80, min_sim=0.25)
        assert float(q_clean_exp[0] @ g_pair[0]) >= float(q_clean[0] @ g_pair[0]) - 1e-5


class TestDiffusionRerank:
    def test_mutual_knn_affinity_is_symmetric_zero_diag(self):
        rng = np.random.default_rng(3)
        emb = rng.normal(size=(20, 12)).astype(np.float32)
        w = build_mutual_knn_affinity(emb, knn_k=5)
        assert np.allclose(w, w.T, atol=1e-6)
        assert np.allclose(np.diag(w), 0.0)

    def test_ppr_promotes_mutually_supported_cluster(self):
        d = 16
        # Candidate 0: isolated distractor with slightly higher initial score
        # Candidates 1..4: tight coherent cluster representing true manifold
        emb = np.zeros((6, d), dtype=np.float32)
        emb[0, 0] = 1.0  # isolated
        for i in range(1, 5):
            emb[i, 1] = 1.0
            emb[i, 2 + i] = 0.05
        emb[5, 10] = 1.0  # another isolated low-score node
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        init_scores = np.array([0.82, 0.80, 0.79, 0.78, 0.77, 0.20], dtype=np.float32)
        diffused = mutual_knn_ppr_rerank(init_scores, emb, knn_k=2, alpha=0.5, n_iter=20, temp=0.1, blend=0.8)
        assert diffused[1] > diffused[0], "Mutually connected cluster member should overtake isolated distractor"


class TestRobustFusionAndLOBO:
    def test_robust_and_trimmed_loc_scale_resist_outliers(self):
        base = np.linspace(0.0, 1.0, 100)
        corrupted = base.copy()
        corrupted[-2:] = [25.0, 50.0]

        rm, rs = robust_loc_scale(corrupted)
        tm, ts = trimmed_loc_scale(corrupted, trim_frac=0.10)
        assert abs(rm - np.median(base)) < 0.05
        assert abs(rs - np.std(base)) < 0.15
        assert abs(tm - np.mean(base)) < 0.10
        assert ts < np.std(corrupted) * 0.1

    def test_smooth_tail_impute_strictly_monotone_in_rank(self):
        s_201 = smooth_tail_impute(0.10, 0.20, rank=201, k_cut=200, decay=0.25)
        s_500 = smooth_tail_impute(0.10, 0.20, rank=500, k_cut=200, decay=0.25)
        s_5000 = smooth_tail_impute(0.10, 0.20, rank=5000, k_cut=200, decay=0.25)
        assert 0.10 > s_201 > s_500 > s_5000

    def test_margin_gated_fusion_trusts_confident_retriever(self):
        # Query 0: Neural has huge top-1 margin favoring true cp=1; EPIDX is flat favoring wrong cp=2.
        # Query 1: EPIDX has huge top-1 margin favoring true cp=3; Neural is flat favoring wrong cp=4.
        n_list = [
            {1: (1, 0.99), 2: (2, 0.20), 10: (3, 0.19), 11: (4, 0.18), 12: (5, 0.17)},
            {4: (1, 0.51), 3: (2, 0.50), 10: (3, 0.49), 11: (4, 0.48), 12: (5, 0.47)},
        ]
        e_list = [
            {2: (1, 0.51), 1: (2, 0.50), 10: (3, 0.49), 11: (4, 0.48), 12: (5, 0.47)},
            {3: (1, 0.99), 4: (2, 0.20), 10: (3, 0.19), 11: (4, 0.18), 12: (5, 0.17)},
        ]
        q_cps = np.array([1, 3], dtype=np.int64)
        ranks = fuse_neural_and_epidx(
            n_list, e_list, q_cps, w_neural=0.50, mode="margin_gated", gate_strength=1.0, w_min=0.1, w_max=0.9
        )
        assert ranks == [1, 1]

    def test_lobo_cv_selects_dominant_retriever_weight(self):
        # 3 books, neural always ranks true target #1; EPIDX ranks it #3
        n_list = [{100 + i: (1, 0.95), 200 + i: (2, 0.30), 300 + i: (3, 0.20)} for i in range(6)]
        e_list = [{200 + i: (1, 0.90), 300 + i: (2, 0.85), 100 + i: (3, 0.20)} for i in range(6)]
        q_cps = np.array([100 + i for i in range(6)], dtype=np.int64)
        q_books = ["b1", "b1", "b2", "b2", "b3", "b3"]

        res = calibrate_fusion_weight_lobo(
            n_list, e_list, q_cps, q_books, weights=[0.2, 0.5, 0.8], mode="robust_zscore", metric="MRR"
        )
        assert res["recommended_weight"] >= 0.8
        assert res["oof_R@1"] == pytest.approx(1.0)
        assert set(res["per_fold"].keys()) == {"b1", "b2", "b3"}


class TestQuantizationAndInt8Eval:
    def test_fwht_roundtrip_non_pow2_dim(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(8, 100)).astype(np.float32)
        rot = fwht_rotate(x, seed=13)
        rec = fwht_inverse_rotate(rot, orig_dim=100, seed=13)
        assert np.allclose(x, rec, atol=1e-4)

    def test_hadamard_and_affine_beat_or_match_absmax_on_outlier_vectors(self):
        rng = np.random.default_rng(21)
        emb = rng.normal(scale=0.05, size=(64, 128)).astype(np.float32)
        # Inject strong positive spike outlier in dim 0
        emb[:, 0] = 3.0
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        q_abs, s_abs = quantize_int8_absmax(emb)
        rec_abs = dequantize_int8_l2(q_abs, s_abs)

        q_had, s_had, od = quantize_int8_hadamard(emb, seed=0)
        rec_had = dequantize_int8_hadamard_l2(q_had, s_had, orig_dim=od, seed=0)

        q_aff, s_aff, zp_aff = quantize_uint8_affine(emb)
        rec_aff = dequantize_uint8_affine_l2(q_aff, s_aff, zp_aff)

        err_abs = float(np.mean(1.0 - np.sum(emb * rec_abs, axis=1)))
        err_had = float(np.mean(1.0 - np.sum(emb * rec_had, axis=1)))
        err_aff = float(np.mean(1.0 - np.sum(emb * rec_aff, axis=1)))

        assert err_had <= err_abs, f"Expected Hadamard error ({err_had:.2e}) <= absmax ({err_abs:.2e})"
        assert err_aff <= err_abs, f"Expected Affine uint8 error ({err_aff:.2e}) <= absmax ({err_abs:.2e})"

    @pytest.mark.parametrize("quant_mode", ["absmax", "hadamard", "affine_u8"])
    def test_int8_eval_path_with_full_csls_and_eb(self, quant_mode: str):
        rng = np.random.default_rng(99)
        n_hw, d = 12, 64
        centers = rng.normal(size=(n_hw, d)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)

        g_emb = np.repeat(centers, 3, axis=0) + 0.05 * rng.normal(size=(n_hw * 3, d)).astype(np.float32)
        g_emb /= np.linalg.norm(g_emb, axis=1, keepdims=True)
        g_cps = np.repeat(np.arange(100, 100 + n_hw), 3)
        g_books = np.tile(np.array([1, 2, 3]), n_hw)

        q_emb = centers + 0.03 * rng.normal(size=(n_hw, d)).astype(np.float32)
        q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_cps = np.arange(100, 100 + n_hw)

        res = eval_retrieval_int8_headword_ranks(
            q_emb=q_emb,
            q_cps=q_cps,
            g_emb=g_emb,
            g_cps=g_cps,
            g_books=g_books,
            quant_mode=quant_mode,
            use_csls=True,
            csls_k=5,
            csls_anchors=16,
            csls_seed=123,
            use_eb_consensus=True,
            pool_mode="logsumexp",
        )
        assert res["quant_mode"] == quant_mode
        assert res["R@1"] == pytest.approx(1.0)
        assert res["MRR"] == pytest.approx(1.0)

    def test_csls_hubness_anchor_seed_and_eval_integration(self):
        rng = np.random.default_rng(17)
        g = rng.normal(size=(30, 16)).astype(np.float32)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        h1 = compute_csls_hubness(g, csls_k=5, n_anchors=10, seed=42)
        h2 = compute_csls_hubness(g, csls_k=5, n_anchors=10, seed=42)
        h3 = compute_csls_hubness(g, csls_k=5, n_anchors=10, seed=7)
        assert np.allclose(h1, h2)
        assert not np.allclose(h1, h3)

        g_cps = np.arange(30)
        g_books = np.arange(30) % 5
        res = eval_retrieval_headword_ranks(
            q_emb=g[:5],
            q_cps=g_cps[:5],
            g_emb=g,
            g_cps=g_cps,
            g_books=g_books,
            use_csls=True,
            csls_anchors=16,
            csls_seed=9,
            use_eb_consensus=True,
            use_diffusion=True,
            topk_pool=15,
        )
        assert res["R@1"] == pytest.approx(1.0)

        top200 = neural_top200_per_query(
            g[:3], g, g_cps, g_books, use_csls=True, csls_anchors=16, csls_seed=9, use_eb=True
        )
        assert len(top200) == 3
        assert top200[0][0][0] == 1
