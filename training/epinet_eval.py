"""Standardized leak-free retrieval evaluation for EpiNet (Val-A, CrossBook-600, PhysDeg-300).

Computes exact headword-deduplicated R@1, R@5, R@10, R@20, MRR matching benchmarks/eval_metrics.py,
plus CSLS hubness removal, int8 per-vector quantization, Query TTA, alpha-QE, and Fair EB Consensus.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def quantize_int8_absmax(emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-vector absmax int8 quantization (~17.1 MB for 133,845 x 128-d embeddings)."""
    scale = np.max(np.abs(emb), axis=1, keepdims=True) / 127.0 + 1e-8
    q = np.clip(np.round(emb / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize_int8_l2(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = q.astype(np.float32) * scale.astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x


def eval_retrieval_headword_ranks(
    q_emb: np.ndarray,
    q_cps: np.ndarray,
    g_emb: np.ndarray,
    g_cps: np.ndarray,
    g_books: Optional[np.ndarray] = None,
    use_csls: bool = False,
    csls_k: int = 10,
    use_eb_consensus: bool = False,
    k_ref: float = 8.0,
    topk_pool: int = 200,
    chunk: int = 512,
) -> Dict:
    """Compute exact headword-deduplicated R@1/5/10/20 and MRR."""
    q = q_emb.astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    g = g_emb.astype(np.float32)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)

    g_hub = None
    if use_csls:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(g), size=min(4096, len(g)), replace=False)
        g_sub = g[sub_idx]  # (S, D)
        k_csls = min(csls_k, len(g_sub))
        g_hub = np.empty(len(g), dtype=np.float32)
        for s0 in range(0, len(g), 4096):
            s1 = min(len(g), s0 + 4096)
            sim_s = g[s0:s1] @ g_sub.T
            part = np.partition(sim_s, -k_csls, axis=1)[:, -k_csls:]
            g_hub[s0:s1] = part.mean(axis=1)

    ranks: List[Optional[int]] = []
    n_q = len(q)

    for i0 in range(0, n_q, chunk):
        i1 = min(n_q, i0 + chunk)
        sims = q[i0:i1] @ g.T  # (C, N_g)
        if g_hub is not None:
            sims = 2.0 * sims - g_hub[None, :]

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

            if not use_eb_consensus or g_books is None:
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
                hw_best: Dict[int, float] = {}
                hw_book_best: Dict[int, Dict[int, float]] = defaultdict(dict)
                for gi, sc in zip(idxs, scrs):
                    cp = int(g_cps[gi])
                    bk = int(g_books[gi])
                    scf = float(sc)
                    if cp not in hw_best or scf > hw_best[cp]:
                        hw_best[cp] = scf
                    bdict = hw_book_best[cp]
                    if bk not in bdict or scf > bdict[bk]:
                        bdict[bk] = scf

                fused = []
                for cp, best_s in hw_best.items():
                    bvals = sorted(hw_book_best[cp].values(), reverse=True)
                    n_bk = len(bvals)
                    top3 = bvals[:3]
                    mean_top = float(np.mean(top3))
                    eb_bonus = 0.045 * (n_bk / (n_bk + k_ref)) + 0.12 * max(
                        0.0, mean_top - best_s + 0.15
                    ) * (1.0 if n_bk >= 2 else 0.0)
                    fused.append((best_s + eb_bonus, cp))
                fused.sort(key=lambda x: -x[0])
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


def apply_alpha_qe(q_emb: np.ndarray, g_emb: np.ndarray, alpha: float = 3.0, k: int = 5) -> np.ndarray:
    """Alpha-weighted Query Expansion (zero extra training)."""
    q = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-8)
    g = g_emb / (np.linalg.norm(g_emb, axis=1, keepdims=True) + 1e-8)
    k_eff = min(k, len(g))
    out = np.empty_like(q)
    for i0 in range(0, len(q), 256):
        i1 = min(len(q), i0 + 256)
        sims = q[i0:i1] @ g.T
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(i1 - i0)[:, None]
        top_s = np.maximum(sims[rows, top_idx], 0.0) ** alpha  # (C, k)
        agg = q[i0:i1] + np.einsum("ck,ckd->cd", top_s, g[top_idx])
        out[i0:i1] = agg / (np.linalg.norm(agg, axis=1, keepdims=True) + 1e-8)
    return out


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
