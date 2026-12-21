#!/usr/bin/env python3
"""Rigorous apples-to-apples EpiBench evaluator: Standalone EpiNet, Multi-Model MRL Ensemble,
Unsupervised Gallery DBA, Gated alpha-QE, Mutual-kNN/PPR Diffusion, Quantized CSLS+EB,
and Calibrated Hybrid EpiNet (tinygrad) + EPIDX004 Fusion.

Computes exact paired bootstrap 95% CIs and two-sided paired sign-flip permutation p-values
via benchmarks/eval_metrics.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_BENCH_DIR = _THIS_DIR.parent / "benchmarks"
for _p in (str(_BENCH_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_eval import (
    DEFAULT_CONSENSUS_K_REF,
    DEFAULT_CONSENSUS_WEIGHT,
    apply_alpha_qe_gated,
    build_total_books_by_cp,
    compute_csls_hubness,
    compute_headword_prototypes,
    mutual_knn_ppr_rerank,
    pool_headword_scores,
    quantize_and_dequantize_gallery,
)
from eval_metrics import paired_significance, summarize_ranks


def load_epidx_top200(json_path: str) -> List[Dict[int, Tuple[int, float]]]:
    """Return list of {codepoint_int: (1-based_rank, score)} per query."""
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    out = []
    for r in d["results"]:
        mp: Dict[int, Tuple[int, float]] = {}
        for rank, m in enumerate(r["matches"], start=1):
            cp = int(m["codepoint"].replace("U+", ""), 16)
            if cp not in mp:
                mp[cp] = (rank, float(m["score"]))
        out.append(mp)
    return out


def compute_epidx_ranks(
    epidx_list: List[Dict[int, Tuple[int, float]]],
    q_cps: np.ndarray,
) -> List[Optional[int]]:
    ranks = []
    for mp, cp in zip(epidx_list, q_cps):
        item = mp.get(int(cp))
        ranks.append(item[0] if item is not None else None)
    return ranks


def unsupervised_gallery_dba(
    g_emb: np.ndarray,
    alpha: float = 3.0,
    k: int = 5,
    weight: float = 0.35,
    chunk: int = 2048,
) -> np.ndarray:
    """Strictly unsupervised Database-side Augmentation (DBA) over gallery embeddings."""
    g = g_emb.astype(np.float32)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    k_eff = min(k + 1, len(g))
    out = np.empty_like(g)
    for i0 in range(0, len(g), chunk):
        i1 = min(len(g), i0 + chunk)
        sims = g[i0:i1] @ g.T
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(i1 - i0)[:, None]
        top_s = np.maximum(sims[rows, top_idx], 0.0) ** alpha
        agg = g[i0:i1] + weight * np.einsum("ck,ckd->cd", top_s, g[top_idx])
        out[i0:i1] = agg / (np.linalg.norm(agg, axis=1, keepdims=True) + 1e-8)
    return out


def neural_top200_per_query(
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    g_cps: np.ndarray,
    g_books: np.ndarray,
    use_csls: bool = True,
    csls_k: int = 10,
    csls_anchors: int = 4096,
    csls_seed: int = 42,
    use_eb: bool = True,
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
    topk_pool: int = 300,
) -> List[Dict[int, Tuple[int, float]]]:
    """Return {codepoint_int: (1-based_rank, score)} for top-200 headwords per query."""
    q = q_emb.astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    g = g_emb.astype(np.float32)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)

    g_hub = None
    if use_csls:
        g_hub = compute_csls_hubness(g, csls_k=csls_k, n_anchors=csls_anchors, seed=csls_seed)

    if use_eb and total_books_by_cp is None:
        total_books_by_cp = build_total_books_by_cp(g_cps, g_books)

    proto_emb = None
    cp_to_proto_idx = None
    if pool_mode == "prototype_blend":
        if prototypes is None:
            proto_emb, _, cp_to_proto_idx = compute_headword_prototypes(g, g_cps)
        else:
            proto_emb, _, cp_to_proto_idx = prototypes

    out: List[Dict[int, Tuple[int, float]]] = []
    for i0 in range(0, len(q), 256):
        i1 = min(len(q), i0 + 256)
        sims = q[i0:i1] @ g.T
        if g_hub is not None:
            sims = 2.0 * sims - g_hub[None, :]
        p_sims_batch = (q[i0:i1] @ proto_emb.T) if proto_emb is not None else None

        k_eff = min(topk_pool, sims.shape[1])
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(i1 - i0)[:, None]
        top_sc = sims[rows, top_idx]
        order = np.argsort(-top_sc, axis=1)
        top_idx = top_idx[rows, order]
        top_sc = top_sc[rows, order]

        for j in range(i1 - i0):
            idxs = top_idx[j]
            scrs = top_sc[j]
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
            fused = pool_headword_scores(
                idxs=idxs,
                scrs=scrs,
                g_cps=g_cps,
                g_books=g_books,
                pool_mode=pool_mode,
                use_eb_consensus=use_eb,
                total_books_by_cp=total_books_by_cp,
                consensus_weight=consensus_weight,
                k_ref=k_ref,
                lse_temp=lse_temp,
                proto_weight=proto_weight,
                proto_sims=p_sims_batch[j] if p_sims_batch is not None else None,
                cp_to_proto_idx=cp_to_proto_idx,
            )
            mp = {cp: (rank, sc) for rank, (sc, cp) in enumerate(fused[:200], start=1)}
            out.append(mp)
    return out


def robust_loc_scale(vals: np.ndarray) -> Tuple[float, float]:
    """Compute robust location (median) and scale (IQR/1.349 with MAD/std fallback)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 1.0
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_scale = float(q75 - q25) / 1.3489795
    if iqr_scale > 1e-6:
        return med, iqr_scale
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    if mad > 1e-6:
        return med, mad
    sd = float(arr.std())
    return med, sd if sd > 1e-6 else 1.0


def trimmed_loc_scale(vals: np.ndarray, trim_frac: float = 0.10) -> Tuple[float, float]:
    """Compute trimmed mean and trimmed std (drops extreme top/bottom tails)."""
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = arr.size
    if n == 0:
        return 0.0, 1.0
    k = int(math.floor(n * float(np.clip(trim_frac, 0.0, 0.4))))
    trimmed = arr[k : n - k] if (n - 2 * k) >= 2 else arr
    mu = float(trimmed.mean())
    sd = float(trimmed.std())
    return mu, sd if sd > 1e-6 else 1.0


def smooth_tail_impute(
    min_val: float,
    scale: float,
    rank: Optional[int] = None,
    k_cut: int = 200,
    decay: float = 0.25,
) -> float:
    """Smooth log-rank-decay tail imputation instead of a flat `min - 0.5*sd` cliff."""
    s = max(float(scale), 1e-6)
    r_cut = max(int(k_cut), 1)
    r_eff = max(int(rank), r_cut + 1) if rank is not None else (r_cut + 1)
    # Soft logarithmic penalty past the cutoff rank.
    gap = max(r_eff - r_cut, 1)
    return float(min_val) - float(decay) * s * math.log1p(float(gap))


def _top1_margin_z(mp: Dict[int, Tuple[int, float]], scale: float) -> float:
    if len(mp) < 2:
        return 0.0
    top2 = sorted((v[1] for v in mp.values()), reverse=True)[:2]
    return max(0.0, (float(top2[0]) - float(top2[1])) / max(float(scale), 1e-6))


def _rank_list_from_scored(scored: List[Tuple[float, int]], target: int) -> Optional[int]:
    scored.sort(key=lambda x: -x[0])
    for r, (_, cp) in enumerate(scored, start=1):
        if cp == int(target):
            return r
    return None


def fuse_neural_and_epidx(
    neural_list: List[Dict[int, Tuple[int, float]]],
    epidx_list: List[Dict[int, Tuple[int, float]]],
    q_cps: np.ndarray,
    w_neural: float = 0.65,
    mode: str = "zscore",
    rrf_k: float = 15.0,
    trim_frac: float = 0.10,
    tail_decay: float = 0.25,
    gate_strength: float = 0.75,
    w_min: float = 0.35,
    w_max: float = 0.90,
) -> List[Optional[int]]:
    """Fuse Top-200 Neural U Top-200 EPIDX004 per query.

    Modes:
    - `'zscore'`: legacy per-query mean/std z-score with flat `min - 0.5*sd` floor.
    - `'rrf'`: Reciprocal Rank Fusion.
    - `'robust_zscore'`: median/IQR (with MAD/std fallback) + smooth rank-decay tail imputation.
    - `'trimmed_zscore'`: trimmed mean/std + smooth rank-decay tail imputation.
    - `'margin_gated'`: query-adaptive weight modulated by normalized top-1/top-2 margins
      over robust z-scores with smooth rank-decay tail imputation.
    """
    if mode not in ("zscore", "rrf", "robust_zscore", "trimmed_zscore", "margin_gated"):
        raise ValueError(f"Unsupported fusion mode: {mode!r}")

    ranks: List[Optional[int]] = []
    for n_mp, e_mp, target in zip(neural_list, epidx_list, q_cps):
        union_cps = set(n_mp.keys()) | set(e_mp.keys())
        if mode == "rrf":
            scored = []
            for cp in union_cps:
                rn = n_mp[cp][0] if cp in n_mp else 500
                re = e_mp[cp][0] if cp in e_mp else 500
                s = w_neural / (rrf_k + rn) + (1.0 - w_neural) / (rrf_k + re)
                scored.append((s, cp))
        elif mode == "zscore":
            n_vals = np.array([v[1] for v in n_mp.values()], dtype=np.float64) if n_mp else np.array([0.0])
            e_vals = np.array([v[1] for v in e_mp.values()], dtype=np.float64) if e_mp else np.array([0.0])
            nm, ns = float(n_vals.mean()), float(n_vals.std() + 1e-6)
            em, es = float(e_vals.mean()), float(e_vals.std() + 1e-6)
            n_floor = float(n_vals.min()) - 0.5 * ns
            e_floor = float(e_vals.min()) - 0.5 * es
            scored = []
            for cp in union_cps:
                sn = ((n_mp[cp][1] if cp in n_mp else n_floor) - nm) / ns
                se = ((e_mp[cp][1] if cp in e_mp else e_floor) - em) / es
                scored.append((w_neural * sn + (1.0 - w_neural) * se, cp))
        else:
            n_vals = np.array([v[1] for v in n_mp.values()], dtype=np.float64) if n_mp else np.array([0.0])
            e_vals = np.array([v[1] for v in e_mp.values()], dtype=np.float64) if e_mp else np.array([0.0])
            if mode == "trimmed_zscore":
                nm, ns = trimmed_loc_scale(n_vals, trim_frac=trim_frac)
                em, es = trimmed_loc_scale(e_vals, trim_frac=trim_frac)
            else:
                nm, ns = robust_loc_scale(n_vals)
                em, es = robust_loc_scale(e_vals)

            n_min = float(n_vals.min())
            e_min = float(e_vals.min())
            n_cut = max(len(n_mp), 1)
            e_cut = max(len(e_mp), 1)

            w_eff = float(w_neural)
            if mode == "margin_gated":
                m_n = _top1_margin_z(n_mp, ns)
                m_e = _top1_margin_z(e_mp, es)
                w_base = float(np.clip(w_neural, 1e-3, 1.0 - 1e-3))
                logit_base = math.log(w_base / (1.0 - w_base))
                logit = logit_base + float(gate_strength) * (m_n - m_e)
                logit = float(np.clip(logit, -12.0, 12.0))
                w_sig = 1.0 / (1.0 + math.exp(-logit))
                w_eff = float(np.clip(w_sig, w_min, w_max))

            scored = []
            for cp in union_cps:
                if cp in n_mp:
                    nv = n_mp[cp][1]
                else:
                    # Use smooth rank-decay penalty guided by the other retriever's rank when missing.
                    e_rank = e_mp[cp][0] if cp in e_mp else (n_cut + 1)
                    est_rank = n_cut + max(1, e_rank)
                    nv = smooth_tail_impute(n_min, ns, rank=est_rank, k_cut=n_cut, decay=tail_decay)
                if cp in e_mp:
                    ev = e_mp[cp][1]
                else:
                    n_rank = n_mp[cp][0] if cp in n_mp else (e_cut + 1)
                    est_rank = e_cut + max(1, n_rank)
                    ev = smooth_tail_impute(e_min, es, rank=est_rank, k_cut=e_cut, decay=tail_decay)

                sn = (nv - nm) / ns
                se = (ev - em) / es
                scored.append((w_eff * sn + (1.0 - w_eff) * se, cp))

        ranks.append(_rank_list_from_scored(scored, int(target)))
    return ranks


def _metric_from_ranks(ranks: List[Optional[int]], metric: str = "MRR") -> float:
    n = len(ranks)
    if n == 0:
        return 0.0
    if metric == "R@1":
        return sum(1 for r in ranks if r is not None and r <= 1) / float(n)
    return float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks]))


def calibrate_fusion_weight_lobo(
    neural_list: List[Dict[int, Tuple[int, float]]],
    epidx_list: List[Dict[int, Tuple[int, float]]],
    q_cps: np.ndarray,
    q_books: Sequence[str],
    weights: Optional[Sequence[float]] = None,
    mode: str = "robust_zscore",
    metric: str = "MRR",
) -> Dict:
    """Leave-one-book-out CV calibration for fusion weight `w_neural`."""
    cand_w = list(weights) if weights is not None else [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    n = len(q_cps)
    books_arr = [str(b) for b in q_books]
    uniq_books = sorted(set(books_arr))

    # Precompute ranks across all queries for each candidate weight (fast & leak-free slicing).
    ranks_by_w: Dict[float, List[Optional[int]]] = {
        float(w): fuse_neural_and_epidx(neural_list, epidx_list, q_cps, w_neural=float(w), mode=mode)
        for w in cand_w
    }

    oof_ranks: List[Optional[int]] = [None] * n
    per_fold: Dict[str, Dict] = {}
    chosen_ws: List[float] = []

    if len(uniq_books) < 2:
        best_w = max(cand_w, key=lambda w: _metric_from_ranks(ranks_by_w[float(w)], metric=metric))
        oof_ranks = ranks_by_w[float(best_w)]
        return {
            "mode": mode,
            "metric": metric,
            "per_fold": {},
            "recommended_weight": float(best_w),
            "oof_ranks": oof_ranks,
            "oof_R@1": _metric_from_ranks(oof_ranks, metric="R@1"),
            "oof_MRR": _metric_from_ranks(oof_ranks, metric="MRR"),
        }

    for held_book in uniq_books:
        tr_idx = [i for i, b in enumerate(books_arr) if b != held_book]
        va_idx = [i for i, b in enumerate(books_arr) if b == held_book]
        best_w = max(
            cand_w,
            key=lambda w: _metric_from_ranks([ranks_by_w[float(w)][i] for i in tr_idx], metric=metric),
        )
        chosen_ws.append(float(best_w))
        va_ranks = [ranks_by_w[float(best_w)][i] for i in va_idx]
        for i, r in zip(va_idx, va_ranks):
            oof_ranks[i] = r
        per_fold[held_book] = {
            "n_val": len(va_idx),
            "chosen_w": float(best_w),
            "val_R@1": _metric_from_ranks(va_ranks, metric="R@1"),
            "val_MRR": _metric_from_ranks(va_ranks, metric="MRR"),
        }

    rec_w = float(np.median(chosen_ws))
    return {
        "mode": mode,
        "metric": metric,
        "per_fold": per_fold,
        "recommended_weight": rec_w,
        "oof_ranks": oof_ranks,
        "oof_R@1": _metric_from_ranks(oof_ranks, metric="R@1"),
        "oof_MRR": _metric_from_ranks(oof_ranks, metric="MRR"),
    }


def report_row(
    name: str,
    ranks: List[Optional[int]],
    base_ranks: List[Optional[int]],
    books: Sequence[str],
) -> Dict:
    s = summarize_ranks(ranks, books=books, ks=(1, 5, 10, 20))
    sig_r1 = paired_significance(base_ranks, ranks, metric="R@1")
    sig_mrr = paired_significance(base_ranks, ranks, metric="MRR")
    print(
        f"| {name:<40s} | {s['R@1'] * 100:5.2f}% | {s['R@5'] * 100:5.2f}% | "
        f"{s['R@10'] * 100:5.2f}% | {s['R@20'] * 100:5.2f}% | {s['MRR']:.4f} | "
        f"dR@1={sig_r1['delta'] * 100:+6.2f}pp (p={sig_r1['p_value']:.2g}) |"
    )
    return {"summary": s, "sig_R@1": sig_r1, "sig_MRR": sig_mrr}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate standalone EpiNet, MRL ensembles, and Hybrid EPIDX004 + EpiNet fusion on EpiBench."
    )
    p.add_argument("--train-npz", default="./training_data/epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default="./training_data/epibench_eval64.npz")
    p.add_argument("--epidx-cb", default="./epibench_results/epidx004_cb600_top200.json")
    p.add_argument("--epidx-pd", default="./epibench_results/epidx004_pd300_top200.json")
    p.add_argument("--emb", nargs="+", required=True, help="One or more name=path_to_embeddings_fp16.npz")
    p.add_argument("--out-json", default="./epibench_results/hybrid_fusion_report.json")
    p.add_argument("--pd-mix", action="store_true", help="Explicitly mix 0.5*pd_raw + 0.5*pd_tri on PD300.")
    p.add_argument("--csls-anchors", type=int, default=4096, help="Number of seeded random CSLS anchors.")
    p.add_argument("--csls-seed", type=int, default=42, help="Seed for random CSLS anchor sampling.")
    p.add_argument("--pool-mode", choices=["max", "logsumexp", "prototype_blend"], default="max")
    p.add_argument("--lse-temp", type=float, default=0.15)
    p.add_argument("--proto-weight", type=float, default=0.30)
    p.add_argument("--eb-weight", type=float, default=DEFAULT_CONSENSUS_WEIGHT)
    p.add_argument("--k-ref", type=float, default=DEFAULT_CONSENSUS_K_REF)
    p.add_argument("--quant-mode", choices=["absmax", "hadamard", "affine_u8"], default="absmax")
    p.add_argument("--use-dba", action="store_true", help="Apply unsupervised gallery DBA before retrieval.")
    p.add_argument("--use-aqe", action="store_true", help="Apply similarity-ratio gated alpha-QE to queries.")
    p.add_argument("--use-diffusion", action="store_true", help="Apply mutual-kNN PPR diffusion reranking.")
    args = p.parse_args()

    tr = np.load(args.train_npz, allow_pickle=False)
    ev = np.load(args.eval_npz, allow_pickle=False)
    g_cps = tr["headword_cp"][tr["label_id"]]
    g_books = tr["book_id"]
    total_books_by_cp = build_total_books_by_cp(g_cps, g_books)

    cb_cps = ev["cb_cp"]
    cb_books = ev["cb_books"].tolist()
    pd_cps = ev["pd_cp"]
    pd_books = ev["pd_books"].tolist()

    epidx_cb = load_epidx_top200(args.epidx_cb)
    epidx_pd = load_epidx_top200(args.epidx_pd)
    base_cb_ranks = compute_epidx_ranks(epidx_cb, cb_cps)
    base_pd_ranks = compute_epidx_ranks(epidx_pd, pd_cps)

    models: Dict[str, Dict[str, np.ndarray]] = {}
    for spec in args.emb:
        name, path = spec.split("=", 1)
        d = np.load(path)
        models[name] = {k: d[k].astype(np.float32) for k in d.files}

    report: Dict[str, Dict] = {"CB600": {}, "PD300": {}, "config": vars(args)}

    for split_name, q_key_raw, q_key_tta, q_cps, q_books, epidx_list, base_ranks in [
        ("CB600", "cb_raw", "cb_tta", cb_cps, cb_books, epidx_cb, base_cb_ranks),
        ("PD300", "pd_raw", "pd_tta", pd_cps, pd_books, epidx_pd, base_pd_ranks),
    ]:
        print(f"\n================ {split_name} (n={len(q_cps)}, {len(g_cps):,} gallery) ================")
        report[split_name]["EPIDX004_v0171"] = report_row(
            "EPIDX004 v0.17.1 (baseline)", base_ranks, base_ranks, q_books
        )

        for mname, md in models.items():
            g = unsupervised_gallery_dba(md["g_emb"]) if args.use_dba else md["g_emb"]
            q_raw = apply_alpha_qe_gated(md[q_key_raw], g) if args.use_aqe else md[q_key_raw]
            q_tta = apply_alpha_qe_gated(md[q_key_tta], g) if args.use_aqe else md[q_key_tta]
            protos = compute_headword_prototypes(g, g_cps) if args.pool_mode == "prototype_blend" else None

            n_raw = neural_top200_per_query(
                q_raw, g, g_cps, g_books, use_csls=False, use_eb=False
            )
            r_raw = compute_epidx_ranks(n_raw, q_cps)
            report[split_name][f"{mname}_raw"] = report_row(f"{mname} (128d raw)", r_raw, base_ranks, q_books)

            g_q = quantize_and_dequantize_gallery(g, quant_mode=args.quant_mode)
            n_q_full = neural_top200_per_query(
                q_tta,
                g_q,
                g_cps,
                g_books,
                use_csls=True,
                csls_anchors=args.csls_anchors,
                csls_seed=args.csls_seed,
                use_eb=True,
                consensus_weight=args.eb_weight,
                k_ref=args.k_ref,
                total_books_by_cp=total_books_by_cp,
                pool_mode=args.pool_mode,
                lse_temp=args.lse_temp,
                proto_weight=args.proto_weight,
                use_diffusion=args.use_diffusion,
            )
            r_q_full = compute_epidx_ranks(n_q_full, q_cps)
            report[split_name][f"{mname}_{args.quant_mode}_CSLS_EB"] = report_row(
                f"{mname} ({args.quant_mode}+CSLS+EB)", r_q_full, base_ranks, q_books
            )

            n_tta = neural_top200_per_query(
                q_tta,
                g,
                g_cps,
                g_books,
                use_csls=True,
                csls_anchors=args.csls_anchors,
                csls_seed=args.csls_seed,
                use_eb=True,
                consensus_weight=args.eb_weight,
                k_ref=args.k_ref,
                total_books_by_cp=total_books_by_cp,
                pool_mode=args.pool_mode,
                lse_temp=args.lse_temp,
                proto_weight=args.proto_weight,
                prototypes=protos,
                use_diffusion=args.use_diffusion,
            )
            r_tta = compute_epidx_ranks(n_tta, q_cps)
            report[split_name][f"{mname}_TTA_CSLS_EB"] = report_row(
                f"{mname} (TTA+CSLS+EB,{args.pool_mode})", r_tta, base_ranks, q_books
            )

            for fmode in ("zscore", "robust_zscore", "margin_gated"):
                for wn in (0.60, 0.72):
                    r_hyb = fuse_neural_and_epidx(n_tta, epidx_list, q_cps, w_neural=wn, mode=fmode)
                    report[split_name][f"{mname}+EPIDX004_{fmode}_{int(wn * 100)}"] = report_row(
                        f"Hybrid {mname} ({fmode},{wn:.2f})", r_hyb, base_ranks, q_books
                    )

            lobo = calibrate_fusion_weight_lobo(
                n_tta, epidx_list, q_cps, q_books, mode="robust_zscore", metric="MRR"
            )
            report[split_name][f"{mname}_lobo_robust_zscore"] = {
                "recommended_weight": lobo["recommended_weight"],
                "oof_R@1": lobo["oof_R@1"],
                "oof_MRR": lobo["oof_MRR"],
                "per_fold": lobo["per_fold"],
            }

        if len(models) >= 2:
            mnames = list(models.keys())
            g_mrl = np.concatenate(
                [
                    models[mnames[0]]["g_emb"][:, :64]
                    / (np.linalg.norm(models[mnames[0]]["g_emb"][:, :64], axis=1, keepdims=True) + 1e-8),
                    models[mnames[1]]["g_emb"][:, :64]
                    / (np.linalg.norm(models[mnames[1]]["g_emb"][:, :64], axis=1, keepdims=True) + 1e-8),
                ],
                axis=1,
            )
            q_mrl = np.concatenate(
                [
                    models[mnames[0]][q_key_tta][:, :64]
                    / (np.linalg.norm(models[mnames[0]][q_key_tta][:, :64], axis=1, keepdims=True) + 1e-8),
                    models[mnames[1]][q_key_tta][:, :64]
                    / (np.linalg.norm(models[mnames[1]][q_key_tta][:, :64], axis=1, keepdims=True) + 1e-8),
                ],
                axis=1,
            )
            n_mrl = neural_top200_per_query(
                q_mrl,
                g_mrl,
                g_cps,
                g_books,
                use_csls=True,
                csls_anchors=args.csls_anchors,
                csls_seed=args.csls_seed,
                use_eb=True,
                consensus_weight=args.eb_weight,
                k_ref=args.k_ref,
                total_books_by_cp=total_books_by_cp,
                pool_mode=args.pool_mode,
                lse_temp=args.lse_temp,
                proto_weight=args.proto_weight,
                use_diffusion=args.use_diffusion,
            )
            r_mrl = compute_epidx_ranks(n_mrl, q_cps)
            report[split_name]["MRL_Ensemble_128d"] = report_row(
                "2-Model MRL 64+64=128d (TTA+CSLS+EB)", r_mrl, base_ranks, q_books
            )

            g_ens = np.concatenate([models[m]["g_emb"] for m in mnames], axis=1)
            q_ens = np.concatenate([models[m][q_key_tta] for m in mnames], axis=1)
            n_ens = neural_top200_per_query(
                q_ens,
                g_ens,
                g_cps,
                g_books,
                use_csls=True,
                csls_anchors=args.csls_anchors,
                csls_seed=args.csls_seed,
                use_eb=True,
                consensus_weight=args.eb_weight,
                k_ref=args.k_ref,
                total_books_by_cp=total_books_by_cp,
                pool_mode=args.pool_mode,
                lse_temp=args.lse_temp,
                proto_weight=args.proto_weight,
                use_diffusion=args.use_diffusion,
            )
            r_ens = compute_epidx_ranks(n_ens, q_cps)
            report[split_name]["Full_Ensemble"] = report_row(
                f"Full {len(mnames)}-Model Ensemble (TTA+CSLS+EB)", r_ens, base_ranks, q_books
            )

            q_raw_ens = np.concatenate(
                [
                    (0.5 * models[m]["pd_raw"] + 0.5 * models[m]["pd_tri"])
                    if (args.pd_mix and split_name == "PD300" and "pd_tri" in models[m])
                    else models[m][q_key_raw]
                    for m in mnames
                ],
                axis=1,
            )
            q_raw_ens /= np.linalg.norm(q_raw_ens, axis=1, keepdims=True) + 1e-8
            n_raw_ens = neural_top200_per_query(
                q_raw_ens,
                g_ens,
                g_cps,
                g_books,
                use_csls=True,
                csls_anchors=args.csls_anchors,
                csls_seed=args.csls_seed,
                use_eb=True,
                consensus_weight=args.eb_weight,
                k_ref=args.k_ref,
                total_books_by_cp=total_books_by_cp,
                pool_mode=args.pool_mode,
                lse_temp=args.lse_temp,
                proto_weight=args.proto_weight,
                use_diffusion=args.use_diffusion,
            )
            r_raw_ens = compute_epidx_ranks(n_raw_ens, q_cps)
            clean_label = "Clean+pd_mix" if (args.pd_mix and split_name == "PD300") else "Clean"
            report[split_name]["Full_Ensemble_Clean"] = report_row(
                f"Full {len(mnames)}-Model {clean_label} (CSLS+EB)", r_raw_ens, base_ranks, q_books
            )

            for wn in (0.72, 0.80):
                r_uhyb = fuse_neural_and_epidx(n_raw_ens, epidx_list, q_cps, w_neural=wn, mode="robust_zscore")
                report[split_name][f"Ultimate_Hybrid_rz{int(wn * 100)}"] = report_row(
                    f"HYBRID Ens({clean_label}) (rz,{wn:.2f})", r_uhyb, base_ranks, q_books
                )
                r_uhyb_tta = fuse_neural_and_epidx(n_ens, epidx_list, q_cps, w_neural=wn, mode="margin_gated")
                report[split_name][f"Ultimate_Hybrid_TTA_mg{int(wn * 100)}"] = report_row(
                    f"HYBRID Ens(TTA) (mg,{wn:.2f})", r_uhyb_tta, base_ranks, q_books
                )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full statistical report to {out_path}")


if __name__ == "__main__":
    main()
