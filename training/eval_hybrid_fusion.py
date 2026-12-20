#!/usr/bin/env python3
"""Rigorous apples-to-apples EpiBench evaluator: Standalone EpiNet, Multi-Model MRL Ensemble,
Unsupervised Gallery DBA, and Hybrid EpiNet (tinygrad) + EPIDX004 Fusion.

Computes exact paired bootstrap 95% CIs and two-sided paired sign-flip permutation p-values
via benchmarks/eval_metrics.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_BENCH_DIR = _THIS_DIR.parent / "benchmarks"
for _p in (str(_BENCH_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_eval import dequantize_int8_l2, quantize_int8_absmax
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
    use_eb: bool = True,
    k_ref: float = 8.0,
    topk_pool: int = 300,
) -> List[Dict[int, Tuple[int, float]]]:
    """Return {codepoint_int: (1-based_rank, score)} for top-200 headwords per query."""
    q = q_emb.astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    g = g_emb.astype(np.float32)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)

    g_hub = None
    if use_csls:
        rng = np.random.default_rng(42)
        sub = g[rng.choice(len(g), size=min(4096, len(g)), replace=False)]
        k_csls = min(csls_k, len(sub))
        g_hub = np.empty(len(g), dtype=np.float32)
        for s0 in range(0, len(g), 4096):
            s1 = min(len(g), s0 + 4096)
            sim_s = g[s0:s1] @ sub.T
            g_hub[s0:s1] = np.partition(sim_s, -k_csls, axis=1)[:, -k_csls:].mean(axis=1)

    out: List[Dict[int, Tuple[int, float]]] = []
    for i0 in range(0, len(q), 256):
        i1 = min(len(q), i0 + 256)
        sims = q[i0:i1] @ g.T
        if g_hub is not None:
            sims = 2.0 * sims - g_hub[None, :]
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
            hw_best: Dict[int, float] = {}
            hw_bk: Dict[int, Dict[int, float]] = defaultdict(dict)
            for gi, sc in zip(idxs, scrs):
                cp = int(g_cps[gi])
                bk = int(g_books[gi])
                scf = float(sc)
                if cp not in hw_best or scf > hw_best[cp]:
                    hw_best[cp] = scf
                bd = hw_bk[cp]
                if bk not in bd or scf > bd[bk]:
                    bd[bk] = scf

            fused = []
            for cp, best_s in hw_best.items():
                if use_eb:
                    bvals = sorted(hw_bk[cp].values(), reverse=True)
                    n_bk = len(bvals)
                    mean_top = float(np.mean(bvals[:3]))
                    eb_bonus = 0.045 * (n_bk / (n_bk + k_ref)) + 0.12 * max(
                        0.0, mean_top - best_s + 0.15
                    ) * (1.0 if n_bk >= 2 else 0.0)
                    fused.append((best_s + eb_bonus, cp))
                else:
                    fused.append((best_s, cp))
            fused.sort(key=lambda x: -x[0])
            mp = {cp: (rank, sc) for rank, (sc, cp) in enumerate(fused[:200], start=1)}
            out.append(mp)
    return out


def fuse_neural_and_epidx(
    neural_list: List[Dict[int, Tuple[int, float]]],
    epidx_list: List[Dict[int, Tuple[int, float]]],
    q_cps: np.ndarray,
    w_neural: float = 0.65,
    mode: str = "zscore",
    rrf_k: float = 15.0,
) -> List[Optional[int]]:
    """Fuse Top-200 Neural U Top-200 EPIDX004 per query."""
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
        else:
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
        scored.sort(key=lambda x: -x[0])
        rank = None
        for r, (_, cp) in enumerate(scored, start=1):
            if cp == int(target):
                rank = r
                break
        ranks.append(rank)
    return ranks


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
        f"| {name:<36s} | {s['R@1'] * 100:5.2f}% | {s['R@5'] * 100:5.2f}% | "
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
    args = p.parse_args()

    tr = np.load(args.train_npz, allow_pickle=False)
    ev = np.load(args.eval_npz, allow_pickle=False)
    g_cps = tr["headword_cp"][tr["label_id"]]
    g_books = tr["book_id"]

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

    report = {"CB600": {}, "PD300": {}}

    for split_name, q_key_raw, q_key_tta, q_cps, q_books, epidx_list, base_ranks in [
        ("CB600", "cb_raw", "cb_tta", cb_cps, cb_books, epidx_cb, base_cb_ranks),
        ("PD300", "pd_raw", "pd_tta", pd_cps, pd_books, epidx_pd, base_pd_ranks),
    ]:
        print(f"\n================ {split_name} (n={len(q_cps)}, {len(g_cps):,} gallery) ================")
        report[split_name]["EPIDX004_v0171"] = report_row(
            "EPIDX004 v0.17.1 (baseline)", base_ranks, base_ranks, q_books
        )

        for mname, md in models.items():
            g = md["g_emb"]
            n_raw = neural_top200_per_query(md[q_key_raw], g, g_cps, g_books, use_csls=False, use_eb=False)
            r_raw = compute_epidx_ranks(n_raw, q_cps)
            report[split_name][f"{mname}_raw"] = report_row(f"{mname} (128d raw)", r_raw, base_ranks, q_books)

            gq, gs = quantize_int8_absmax(g)
            g_i8 = dequantize_int8_l2(gq, gs)
            n_i8 = neural_top200_per_query(md[q_key_raw], g_i8, g_cps, g_books, use_csls=False, use_eb=False)
            r_i8 = compute_epidx_ranks(n_i8, q_cps)
            report[split_name][f"{mname}_int8"] = report_row(
                f"{mname} (128d int8, 17MB)", r_i8, base_ranks, q_books
            )

            n_tta = neural_top200_per_query(md[q_key_tta], g, g_cps, g_books, use_csls=True, use_eb=True)
            r_tta = compute_epidx_ranks(n_tta, q_cps)
            report[split_name][f"{mname}_TTA_CSLS_EB"] = report_row(
                f"{mname} (TTA+CSLS+EB)", r_tta, base_ranks, q_books
            )

            for wn in (0.60, 0.72):
                r_hyb = fuse_neural_and_epidx(n_tta, epidx_list, q_cps, w_neural=wn, mode="zscore")
                report[split_name][f"{mname}+EPIDX004_z{int(wn * 100)}"] = report_row(
                    f"Hybrid {mname}+EPIDX004 (z,{wn:.2f})", r_hyb, base_ranks, q_books
                )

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
            n_mrl = neural_top200_per_query(q_mrl, g_mrl, g_cps, g_books, use_csls=True, use_eb=True)
            r_mrl = compute_epidx_ranks(n_mrl, q_cps)
            report[split_name]["MRL_Ensemble_128d"] = report_row(
                "2-Model MRL 64+64=128d (TTA+CSLS+EB)", r_mrl, base_ranks, q_books
            )

            g_ens = np.concatenate([models[m]["g_emb"] for m in mnames], axis=1)
            q_ens = np.concatenate([models[m][q_key_tta] for m in mnames], axis=1)
            n_ens = neural_top200_per_query(q_ens, g_ens, g_cps, g_books, use_csls=True, use_eb=True)
            r_ens = compute_epidx_ranks(n_ens, q_cps)
            report[split_name]["Full_Ensemble"] = report_row(
                f"Full {len(mnames)}-Model Ensemble (TTA+CSLS+EB)", r_ens, base_ranks, q_books
            )

            q_raw_ens = np.concatenate(
                [
                    (0.5 * models[m]["pd_raw"] + 0.5 * models[m]["pd_tri"])
                    if (split_name == "PD300" and "pd_tri" in models[m])
                    else models[m][q_key_raw]
                    for m in mnames
                ],
                axis=1,
            )
            q_raw_ens /= np.linalg.norm(q_raw_ens, axis=1, keepdims=True) + 1e-8
            n_raw_ens = neural_top200_per_query(q_raw_ens, g_ens, g_cps, g_books, use_csls=True, use_eb=True)
            r_raw_ens = compute_epidx_ranks(n_raw_ens, q_cps)
            report[split_name]["Full_Ensemble_Clean"] = report_row(
                f"Full {len(mnames)}-Model Clean (CSLS+EB)", r_raw_ens, base_ranks, q_books
            )

            for wn in (0.72, 0.80):
                r_uhyb = fuse_neural_and_epidx(n_raw_ens, epidx_list, q_cps, w_neural=wn, mode="zscore")
                report[split_name][f"Ultimate_Hybrid_z{int(wn * 100)}"] = report_row(
                    f"HYBRID Ens(Clean)+EPIDX004 ({wn:.2f})", r_uhyb, base_ranks, q_books
                )
                r_uhyb_tta = fuse_neural_and_epidx(n_ens, epidx_list, q_cps, w_neural=wn, mode="zscore")
                report[split_name][f"Ultimate_Hybrid_TTA_z{int(wn * 100)}"] = report_row(
                    f"HYBRID Ens(TTA)+EPIDX004 ({wn:.2f})", r_uhyb_tta, base_ranks, q_books
                )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full statistical report to {out_path}")


if __name__ == "__main__":
    main()
