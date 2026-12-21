"""Standardized leak-free retrieval evaluation for EpiNet (Val-A, CrossBook-600, PhysDeg-300).

Computes exact headword-deduplicated R@1, R@5, R@10, R@20, MRR matching benchmarks/eval_metrics.py,
plus CSLS hubness removal, absmax/Hadamard int8 & affine uint8 quantization, Query TTA,
gated alpha-QE, mutual-kNN/PPR diffusion reranking, headword pooling modes, and
frequency-fair Empirical-Bayes multi-book consensus aligned with rust/src/rerank.rs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_CONSENSUS_WEIGHT = 0.08
DEFAULT_CONSENSUS_K_REF = 8.0


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def quantize_int8_absmax(emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-vector absmax int8 quantization (~17.1 MB for 133,845 x 128-d embeddings)."""
    emb_f = np.asarray(emb, dtype=np.float32)
    scale = np.max(np.abs(emb_f), axis=1, keepdims=True) / 127.0 + 1e-8
    q = np.clip(np.round(emb_f / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize_int8_l2(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = q.astype(np.float32) * scale.astype(np.float32)
    return _l2_normalize(x)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _rademacher_signs(dim_p: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim_p)


def _fwht_rows(x: np.ndarray) -> np.ndarray:
    """In-place-style orthonormal Fast Walsh-Hadamard Transform along the last axis (power-of-2)."""
    n, d = x.shape
    h = x.copy().astype(np.float32)
    step = 1
    while step < d:
        h = h.reshape(n, -1, 2 * step)
        a = h[:, :, :step].copy()
        b = h[:, :, step:].copy()
        h[:, :, :step] = a + b
        h[:, :, step:] = a - b
        step <<= 1
    return h.reshape(n, d) / np.float32(math.sqrt(d))


def fwht_rotate(emb: np.ndarray, seed: int = 0) -> np.ndarray:
    """Apply deterministic randomized orthonormal Hadamard rotation to spread outlier coordinates."""
    emb_f = np.asarray(emb, dtype=np.float32)
    n, d = emb_f.shape
    dp = _next_pow2(d)
    if dp != d:
        padded = np.zeros((n, dp), dtype=np.float32)
        padded[:, :d] = emb_f
    else:
        padded = emb_f
    signs = _rademacher_signs(dp, seed=seed)
    return _fwht_rows(padded * signs[None, :])


def fwht_inverse_rotate(emb_rot: np.ndarray, orig_dim: int, seed: int = 0) -> np.ndarray:
    """Inverse of `fwht_rotate` (since orthonormal FWHT is self-inverse)."""
    emb_f = np.asarray(emb_rot, dtype=np.float32)
    dp = emb_f.shape[1]
    signs = _rademacher_signs(dp, seed=seed)
    unrot = _fwht_rows(emb_f) * signs[None, :]
    return unrot[:, :orig_dim]


def quantize_int8_hadamard(
    emb: np.ndarray,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Hadamard-rotated per-vector absmax int8 quantization to reduce outlier-dim quantization error.

    Returns (q_int8, scale_fp32, orig_dim).
    """
    emb_f = np.asarray(emb, dtype=np.float32)
    orig_dim = int(emb_f.shape[1])
    rot = fwht_rotate(emb_f, seed=seed)
    q, scale = quantize_int8_absmax(rot)
    return q, scale, orig_dim


def dequantize_int8_hadamard_l2(
    q: np.ndarray,
    scale: np.ndarray,
    orig_dim: int,
    seed: int = 0,
) -> np.ndarray:
    """Dequantize Hadamard-rotated int8 embeddings back to original dimension and L2-normalize."""
    rot = q.astype(np.float32) * scale.astype(np.float32)
    x = fwht_inverse_rotate(rot, orig_dim=orig_dim, seed=seed)
    return _l2_normalize(x)


def quantize_uint8_affine(emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-vector asymmetric affine uint8 quantization (min/max range with zero-point).

    Returns (q_uint8, scale_fp32, zero_point_fp32) where x_hat = q * scale + zero_point.
    """
    emb_f = np.asarray(emb, dtype=np.float32)
    vmin = np.min(emb_f, axis=1, keepdims=True)
    vmax = np.max(emb_f, axis=1, keepdims=True)
    scale = (vmax - vmin) / 255.0 + 1e-8
    q = np.clip(np.round((emb_f - vmin) / scale), 0, 255).astype(np.uint8)
    return q, scale.astype(np.float32), vmin.astype(np.float32)


def dequantize_uint8_affine_l2(
    q: np.ndarray,
    scale: np.ndarray,
    zero_point: np.ndarray,
) -> np.ndarray:
    x = q.astype(np.float32) * scale.astype(np.float32) + zero_point.astype(np.float32)
    return _l2_normalize(x)


def compute_csls_hubness(
    g: np.ndarray,
    csls_k: int = 10,
    n_anchors: int = 4096,
    seed: int = 42,
    chunk: int = 4096,
) -> np.ndarray:
    """Compute per-gallery-item CSLS local neighborhood mean similarity using seeded random anchors."""
    n_g = len(g)
    if n_g == 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    s_eff = min(int(n_anchors), n_g)
    sub_idx = rng.choice(n_g, size=s_eff, replace=False)
    g_sub = g[sub_idx]
    k_csls = max(1, min(int(csls_k), s_eff))
    g_hub = np.empty(n_g, dtype=np.float32)
    for s0 in range(0, n_g, chunk):
        s1 = min(n_g, s0 + chunk)
        sim_s = g[s0:s1] @ g_sub.T
        part = np.partition(sim_s, -k_csls, axis=1)[:, -k_csls:]
        g_hub[s0:s1] = part.mean(axis=1)
    return g_hub


def build_total_books_by_cp(g_cps: np.ndarray, g_books: np.ndarray) -> Dict[int, int]:
    """Count distinct attested books per codepoint across the full gallery."""
    by_cp: Dict[int, set] = defaultdict(set)
    for cp, bk in zip(g_cps, g_books):
        by_cp[int(cp)].add(int(bk))
    return {cp: len(bks) for cp, bks in by_cp.items()}


def apply_multibook_consensus_fair(
    codepoints: Sequence[int],
    book_ids: Sequence[int],
    stage2_scores: Sequence[float],
    total_books_by_cp: Optional[Dict[int, int]] = None,
    consensus_weight: float = DEFAULT_CONSENSUS_WEIGHT,
    k_ref: float = DEFAULT_CONSENSUS_K_REF,
) -> Tuple[List[float], List[float]]:
    """Frequency-fair Empirical-Bayes multi-book consensus matching rust/src/rerank.rs.

    Invariants (identical to Rust `apply_multibook_consensus_fair`):
    - Excludes the candidate's own book `b_star` so same-book duplicates never self-corroborate.
    - 1-book headwords and isolated distractors (`excess == 0`) receive strictly zero boost.
    - Scales corroborating z-excess by `sqrt(k_ref / (k_ref + n_other_total))` and adds
      `0.5 * support_rate * eb_scale * min(mean_z, 2.5)` so rare 2-3 book headwords with
      strong corroboration coverage are not drowned out by common 30+ book headwords.
    """
    m = len(stage2_scores)
    if (
        m == 0
        or len(codepoints) != m
        or len(book_ids) != m
        or not math.isfinite(consensus_weight)
        or consensus_weight <= 0.0
    ):
        return [float(s) for s in stage2_scores], [0.0] * m

    k_ref_eff = float(k_ref) if (math.isfinite(k_ref) and k_ref > 0.0) else DEFAULT_CONSENSUS_K_REF
    scores_f = np.asarray(stage2_scores, dtype=np.float64)
    mu = float(scores_f.mean())
    var = max(float(np.mean(scores_f * scores_f) - mu * mu), 0.0)
    sigma = max(math.sqrt(var), 0.02)

    # Max score per distinct (codepoint, book_id) pair
    max_per_cp_book: Dict[Tuple[int, int], float] = {}
    for i in range(m):
        key = (int(codepoints[i]), int(book_ids[i]))
        s = float(scores_f[i])
        prev = max_per_cp_book.get(key)
        if prev is None or s > prev:
            max_per_cp_book[key] = s

    # Group per-book positive z-excess by codepoint
    by_cp: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for (cp, bid), s_max in max_per_cp_book.items():
        z_ex = max((s_max - mu) / sigma - 0.5, 0.0)
        if z_ex > 0.0:
            by_cp[cp].append((bid, z_ex))

    total_map = total_books_by_cp or {}
    final_scores: List[float] = []
    boosts: List[float] = []
    for i in range(m):
        cp = int(codepoints[i])
        b_star = int(book_ids[i])
        excess = 0.0
        n_corrob = 0
        for b, z_ex in by_cp.get(cp, ()):
            if b != b_star:
                excess += z_ex
                n_corrob += 1

        if excess > 0.0 and n_corrob > 0:
            total_books = max(int(total_map.get(cp, n_corrob + 1)), n_corrob + 1)
            n_other_total = max(total_books - 1, 0)
            eb_scale = math.sqrt(k_ref_eff / (k_ref_eff + float(n_other_total)))
            scaled_excess = excess * eb_scale
            if n_other_total > 0:
                support_rate = min(max(float(n_corrob) / float(n_other_total), 0.0), 1.0)
                mean_z = min(excess / float(n_corrob), 2.5)
                support_bonus = 0.5 * support_rate * eb_scale * mean_z
            else:
                support_bonus = 0.0
            boost = float(consensus_weight) * math.log1p(scaled_excess + support_bonus)
        else:
            boost = 0.0

        boosts.append(boost)
        final_scores.append(float(scores_f[i]) + boost)

    return final_scores, boosts


def compute_headword_prototypes(
    g_emb: np.ndarray,
    g_cps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """Compute L2-normalized gallery centroid/prototype vector for each distinct headword.

    Returns (proto_emb [K, D], proto_cps [K], cp_to_proto_idx).
    """
    g = _l2_normalize(g_emb)
    cp_arr = np.asarray(g_cps, dtype=np.int64)
    uniq_cps = np.unique(cp_arr)
    cp_to_idx = {int(cp): i for i, cp in enumerate(uniq_cps)}
    protos = np.zeros((len(uniq_cps), g.shape[1]), dtype=np.float32)
    for i, cp in enumerate(uniq_cps):
        mask = cp_arr == cp
        protos[i] = g[mask].mean(axis=0)
    protos = _l2_normalize(protos)
    return protos, uniq_cps, cp_to_idx


def _logsumexp(values: Sequence[float], temp: float) -> float:
    t = max(float(temp), 1e-4)
    m = max(values)
    acc = sum(math.exp((v - m) / t) for v in values)
    return m + t * math.log(acc)


def pool_headword_scores(
    idxs: np.ndarray,
    scrs: np.ndarray,
    g_cps: np.ndarray,
    g_books: Optional[np.ndarray] = None,
    pool_mode: str = "max",
    use_eb_consensus: bool = False,
    total_books_by_cp: Optional[Dict[int, int]] = None,
    consensus_weight: float = DEFAULT_CONSENSUS_WEIGHT,
    k_ref: float = DEFAULT_CONSENSUS_K_REF,
    lse_temp: float = 0.15,
    proto_weight: float = 0.30,
    proto_sims: Optional[np.ndarray] = None,
    cp_to_proto_idx: Optional[Dict[int, int]] = None,
) -> List[Tuple[float, int]]:
    """Pool candidate exemplar scores into ranked `(score, codepoint)` headword pairs.

    Modes:
    - `'max'`: maximum exemplar score per headword.
    - `'logsumexp'`: max per distinct book first (so duplicates never double-count), then
      temperature-scaled log-sum-exp across distinct books.
    - `'prototype_blend'`: `(1 - proto_weight) * max_exemplar + proto_weight * proto_cosine`.
    """
    if pool_mode not in ("max", "logsumexp", "prototype_blend"):
        raise ValueError(f"Unsupported pool_mode: {pool_mode!r}")

    cps_list = [int(g_cps[gi]) for gi in idxs]
    bks_list = [int(g_books[gi]) for gi in idxs] if g_books is not None else [0] * len(idxs)
    work_scores = [float(s) for s in scrs]

    if use_eb_consensus and g_books is not None:
        work_scores, _ = apply_multibook_consensus_fair(
            codepoints=cps_list,
            book_ids=bks_list,
            stage2_scores=work_scores,
            total_books_by_cp=total_books_by_cp,
            consensus_weight=consensus_weight,
            k_ref=k_ref,
        )

    if pool_mode == "logsumexp":
        hw_book_best: Dict[int, Dict[int, float]] = defaultdict(dict)
        for cp, bk, scf in zip(cps_list, bks_list, work_scores):
            bd = hw_book_best[cp]
            if bk not in bd or scf > bd[bk]:
                bd[bk] = scf
        pooled = [(_logsumexp(list(bdict.values()), lse_temp), cp) for cp, bdict in hw_book_best.items()]
    else:
        hw_best: Dict[int, float] = {}
        for cp, scf in zip(cps_list, work_scores):
            prev = hw_best.get(cp)
            if prev is None or scf > prev:
                hw_best[cp] = scf
        if pool_mode == "prototype_blend" and proto_sims is not None and cp_to_proto_idx is not None:
            pw = float(np.clip(proto_weight, 0.0, 1.0))
            pooled = []
            for cp, best_s in hw_best.items():
                p_idx = cp_to_proto_idx.get(cp)
                if p_idx is not None:
                    p_cos = float(proto_sims[p_idx])
                    pooled.append(((1.0 - pw) * best_s + pw * p_cos, cp))
                else:
                    pooled.append((best_s, cp))
        else:
            pooled = [(best_s, cp) for cp, best_s in hw_best.items()]

    pooled.sort(key=lambda x: -x[0])
    return pooled


def apply_alpha_qe(
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    alpha: float = 3.0,
    k: int = 5,
    sim_ratio: Optional[float] = None,
    min_sim: float = 0.0,
) -> np.ndarray:
    """Alpha-weighted Query Expansion (zero extra training).

    When `sim_ratio` is provided, neighbors are gated by `sim >= max(min_sim, sim_ratio * top1_sim)`
    so noisy queries do not drift onto unrelated distractors.
    """
    q = _l2_normalize(q_emb)
    g = _l2_normalize(g_emb)
    k_eff = min(int(k), len(g))
    if k_eff <= 0:
        return q
    out = np.empty_like(q)
    for i0 in range(0, len(q), 256):
        i1 = min(len(q), i0 + 256)
        sims = q[i0:i1] @ g.T
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(i1 - i0)[:, None]
        raw_s = sims[rows, top_idx]
        if sim_ratio is not None:
            top1_s = np.max(raw_s, axis=1, keepdims=True)
            thresh = np.maximum(np.float32(min_sim), np.float32(sim_ratio) * top1_s)
            gate = (raw_s >= thresh).astype(np.float32)
            top_s = (np.maximum(raw_s, 0.0) ** alpha) * gate
        else:
            top_s = np.maximum(raw_s, 0.0) ** alpha
        agg = q[i0:i1] + np.einsum("ck,ckd->cd", top_s, g[top_idx])
        out[i0:i1] = _l2_normalize(agg)
    return out


def apply_alpha_qe_gated(
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    alpha: float = 3.0,
    k: int = 5,
    sim_ratio: float = 0.85,
    min_sim: float = 0.25,
) -> np.ndarray:
    """Similarity-ratio gated alpha-QE preventing noisy queries from drifting."""
    return apply_alpha_qe(
        q_emb=q_emb,
        g_emb=g_emb,
        alpha=alpha,
        k=k,
        sim_ratio=sim_ratio,
        min_sim=min_sim,
    )


def build_mutual_knn_affinity(
    cand_emb: np.ndarray,
    knn_k: int = 10,
    gamma: float = 3.0,
) -> np.ndarray:
    """Build a symmetric mutual-kNN affinity matrix W over a candidate embedding pool."""
    c_emb = _l2_normalize(cand_emb)
    m = len(c_emb)
    if m <= 1:
        return np.eye(m, dtype=np.float32)

    sim = c_emb @ c_emb.T
    np.fill_diagonal(sim, -np.inf)
    k_eff = max(1, min(int(knn_k), m - 1))

    mask = np.zeros((m, m), dtype=bool)
    top_idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(m)[:, None]
    mask[rows, top_idx] = True

    mutual = mask & mask.T
    w = np.where(mutual, np.maximum(sim, 0.0) ** gamma, 0.0).astype(np.float32)
    return w


def mutual_knn_ppr_rerank(
    init_scores: np.ndarray,
    cand_emb: np.ndarray,
    knn_k: int = 10,
    alpha: float = 0.30,
    n_iter: int = 15,
    temp: float = 0.15,
    gamma: float = 3.0,
    blend: float = 0.50,
) -> np.ndarray:
    """Rerank a top-M candidate pool via Personalized PageRank over a mutual-kNN graph."""
    sc = np.asarray(init_scores, dtype=np.float32)
    m = len(sc)
    if m <= 2:
        return sc.copy()

    w = build_mutual_knn_affinity(cand_emb, knn_k=knn_k, gamma=gamma)
    row_sums = w.sum(axis=1, keepdims=True)
    # Isolated nodes receive no mutual-kNN reinforcement (only restart mass (1-alpha)*r0).
    p = np.zeros_like(w)
    nonzero = row_sums[:, 0] > 1e-12
    if np.any(nonzero):
        p[nonzero] = w[nonzero] / row_sums[nonzero]

    t = max(float(temp), 1e-4)
    shifted = (sc - float(sc.max())) / t
    r0 = np.exp(shifted).astype(np.float32)
    r0 /= float(r0.sum()) + 1e-12

    r = r0.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    for _ in range(max(1, int(n_iter))):
        r = (1.0 - a) * r0 + a * (r @ p)

    # Rescale diffused score distribution back to init_scores location/scale before blending.
    b = float(np.clip(blend, 0.0, 1.0))
    sc_mu = float(sc.mean())
    sc_sd = float(sc.std()) + 1e-8
    r_z = (r - float(r.mean())) / (float(r.std()) + 1e-8)
    r_rescaled = r_z * sc_sd + sc_mu
    return (1.0 - b) * sc + b * r_rescaled


def eval_retrieval_headword_ranks(
    q_emb: np.ndarray,
    q_cps: np.ndarray,
    g_emb: np.ndarray,
    g_cps: np.ndarray,
    g_books: Optional[np.ndarray] = None,
    use_csls: bool = False,
    csls_k: int = 10,
    csls_anchors: int = 4096,
    csls_seed: int = 42,
    use_eb_consensus: bool = False,
    consensus_weight: float = DEFAULT_CONSENSUS_WEIGHT,
    k_ref: float = DEFAULT_CONSENSUS_K_REF,
    total_books_by_cp: Optional[Dict[int, int]] = None,
    pool_mode: str = "max",
    lse_temp: float = 0.15,
    proto_weight: float = 0.30,
    prototypes: Optional[Tuple[np.ndarray, np.ndarray, Dict[int, int]]] = None,
    use_diffusion: bool = False,
    diff_knn_k: int = 10,
    diff_alpha: float = 0.30,
    diff_n_iter: int = 15,
    diff_temp: float = 0.15,
    diff_blend: float = 0.50,
    topk_pool: int = 200,
    chunk: int = 512,
) -> Dict:
    """Compute exact headword-deduplicated R@1/5/10/20 and MRR."""
    q = _l2_normalize(q_emb)
    g = _l2_normalize(g_emb)

    g_hub = None
    if use_csls:
        g_hub = compute_csls_hubness(g, csls_k=csls_k, n_anchors=csls_anchors, seed=csls_seed)

    if use_eb_consensus and g_books is not None and total_books_by_cp is None:
        total_books_by_cp = build_total_books_by_cp(g_cps, g_books)

    proto_emb = None
    cp_to_proto_idx = None
    if pool_mode == "prototype_blend":
        if prototypes is None:
            proto_emb, _, cp_to_proto_idx = compute_headword_prototypes(g, g_cps)
        else:
            proto_emb, _, cp_to_proto_idx = prototypes

    ranks: List[Optional[int]] = []
    n_q = len(q)

    for i0 in range(0, n_q, chunk):
        i1 = min(n_q, i0 + chunk)
        sims = q[i0:i1] @ g.T  # (C, N_g)
        if g_hub is not None:
            sims = 2.0 * sims - g_hub[None, :]

        p_sims_batch = (q[i0:i1] @ proto_emb.T) if proto_emb is not None else None

        k_eff = min(topk_pool, sims.shape[1])
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(i1 - i0)[:, None]
        top_scores = sims[rows, top_idx]
        order = np.argsort(-top_scores, axis=1)
        top_idx = top_idx[rows, order]
        top_scores = top_scores[rows, order]

        for j in range(i1 - i0):
            target = int(q_cps[i0 + j])
            idxs = top_idx[j]
            scrs = top_scores[j]

            if use_diffusion:
                scrs = mutual_knn_ppr_rerank(
                    scrs,
                    g[idxs],
                    knn_k=diff_knn_k,
                    alpha=diff_alpha,
                    n_iter=diff_n_iter,
                    temp=diff_temp,
                    blend=diff_blend,
                )

            if pool_mode == "max" and (not use_eb_consensus or g_books is None) and not use_diffusion:
                seen = set()
                rank = None
                r = 0
                for gi in idxs:
                    cp = int(g_cps[gi])
                    if cp in seen:
                        continue
                    seen.add(cp)
                    r += 1
                    if cp == target:
                        rank = r
                        break
                ranks.append(rank)
            else:
                fused = pool_headword_scores(
                    idxs=idxs,
                    scrs=scrs,
                    g_cps=g_cps,
                    g_books=g_books,
                    pool_mode=pool_mode,
                    use_eb_consensus=use_eb_consensus,
                    total_books_by_cp=total_books_by_cp,
                    consensus_weight=consensus_weight,
                    k_ref=k_ref,
                    lse_temp=lse_temp,
                    proto_weight=proto_weight,
                    proto_sims=p_sims_batch[j] if p_sims_batch is not None else None,
                    cp_to_proto_idx=cp_to_proto_idx,
                )
                rank = None
                for r, (_, cp) in enumerate(fused, 1):
                    if cp == target:
                        rank = r
                        break
                ranks.append(rank)

    out = {"n": n_q, "ranks": ranks}
    for k in (1, 5, 10, 20):
        out[f"R@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n_q if n_q > 0 else 0.0
    out["MRR"] = float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks])) if n_q > 0 else 0.0
    return out


def quantize_and_dequantize_gallery(
    g_emb: np.ndarray,
    quant_mode: str = "absmax",
    hadamard_seed: int = 0,
) -> np.ndarray:
    """Round-trip gallery quantization + L2-normalized dequantization for ablation/eval."""
    if quant_mode == "absmax":
        q, sc = quantize_int8_absmax(g_emb)
        return dequantize_int8_l2(q, sc)
    if quant_mode == "hadamard":
        q, sc, orig_dim = quantize_int8_hadamard(g_emb, seed=hadamard_seed)
        return dequantize_int8_hadamard_l2(q, sc, orig_dim=orig_dim, seed=hadamard_seed)
    if quant_mode == "affine_u8":
        q, sc, zp = quantize_uint8_affine(g_emb)
        return dequantize_uint8_affine_l2(q, sc, zp)
    raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")


def eval_retrieval_int8_headword_ranks(
    q_emb: np.ndarray,
    q_cps: np.ndarray,
    g_emb: np.ndarray,
    g_cps: np.ndarray,
    g_books: Optional[np.ndarray] = None,
    quant_mode: str = "absmax",
    hadamard_seed: int = 0,
    use_csls: bool = True,
    csls_k: int = 10,
    csls_anchors: int = 4096,
    csls_seed: int = 42,
    use_eb_consensus: bool = True,
    consensus_weight: float = DEFAULT_CONSENSUS_WEIGHT,
    k_ref: float = DEFAULT_CONSENSUS_K_REF,
    pool_mode: str = "max",
    lse_temp: float = 0.15,
    proto_weight: float = 0.30,
    use_diffusion: bool = False,
    topk_pool: int = 200,
    chunk: int = 512,
) -> Dict:
    """Evaluate quantized gallery embeddings with full CSLS + fair EB + pooling + diffusion support."""
    g_q = quantize_and_dequantize_gallery(g_emb, quant_mode=quant_mode, hadamard_seed=hadamard_seed)
    res = eval_retrieval_headword_ranks(
        q_emb=q_emb,
        q_cps=q_cps,
        g_emb=g_q,
        g_cps=g_cps,
        g_books=g_books,
        use_csls=use_csls,
        csls_k=csls_k,
        csls_anchors=csls_anchors,
        csls_seed=csls_seed,
        use_eb_consensus=use_eb_consensus,
        consensus_weight=consensus_weight,
        k_ref=k_ref,
        pool_mode=pool_mode,
        lse_temp=lse_temp,
        proto_weight=proto_weight,
        use_diffusion=use_diffusion,
        topk_pool=topk_pool,
        chunk=chunk,
    )
    res["quant_mode"] = quant_mode
    return res


def make_tta_views(masks: np.ndarray, skels: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate 5 gentle deterministic TTA views: orig (2x weight), -4deg, +4deg, mild aspect +/-6%."""
    try:
        from .epinet_data import _GX64, _GY64, _bilinear_sample_batch
    except ImportError:
        from epinet_data import _GX64, _GY64, _bilinear_sample_batch

    B = masks.shape[0]
    imgs = np.stack([masks, skels], axis=1)
    views = [(masks, skels), (masks, skels)]  # double weight on clean canonical view
    configs = [
        (-4.0, 1.0, 1.0),
        (4.0, 1.0, 1.0),
        (0.0, 1.06, 0.95),
        (0.0, 0.95, 1.06),
    ]
    for deg, sx, sy in configs:
        rad = np.float32(deg * np.pi / 180.0)
        ca, sa = np.cos(rad), np.sin(rad)
        gx = (ca * _GX64 + sa * _GY64) * np.float32(1.0 / sx)
        gy = (-sa * _GX64 + ca * _GY64) * np.float32(1.0 / sy)
        gx_b = np.broadcast_to(gx[None], (B, 64, 64))
        gy_b = np.broadcast_to(gy[None], (B, 64, 64))
        w = _bilinear_sample_batch(imgs, gx_b, gy_b)
        views.append(((w[:, 0] > 0.35).astype(np.float32), (w[:, 1] > 0.20).astype(np.float32)))
    return views
