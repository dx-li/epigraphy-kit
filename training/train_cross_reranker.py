#!/usr/bin/env python3
"""Train and evaluate `EpiCrossReranker` (~123K params) on hard Stage-1 rank 2-50 negatives.

Consumes saved embeddings + token arrays (`--tokens-npz` produced by
`train_frontier_tournament.py --save-eval-tokens`), mines deterministic top-K hard
candidates (excluding held-out books & self-matches), trains with
`listwise_rerank_loss` + Stage-1 residual fusion, selects best checkpoint on Val-A,
and reports exact headword-deduplicated BEFORE vs AFTER metrics on CB600 and PD300
including rank 2-5 -> 1 flip counts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

sys.setrecursionlimit(20000)
os.environ.setdefault("DEV", "CUDA")
os.environ.setdefault("PARALLEL", "0")
os.environ.setdefault("JITBEAM", "0")

import argparse
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters, get_state_dict, safe_load, safe_save

from exp2_neural_reranker import EpiCrossReranker, listwise_rerank_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 EpiCrossReranker trainer & evaluator.")
    p.add_argument("--tokens-npz", required=False, default="", help="Saved embeddings_fp16.npz with g_emb, g_tok, cb_raw, cb_tok, pd_raw, pd_tok")
    p.add_argument("--train-npz", required=False, default="", help="Dataset npz providing raw_cp, book_id, val_mask")
    p.add_argument("--eval-npz", required=False, default="", help="Eval npz providing cb_cp, pd_cp")
    p.add_argument("--out-dir", default="/content/runs/cross_reranker")
    p.add_argument("--top-k", type=int, default=32, help="Hard-negative candidate pool size K")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-loops", type=int, default=3)
    p.add_argument("--stage1-weight", type=float, default=1.0, help="Residual weight on Stage-1 cosine scores")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--wd", type=float, default=1.0e-2)
    p.add_argument("--exclude-book-ids", default="", help="Comma-separated held-out book_ids excluded from reranker training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-queries", type=int, default=4000, help="Cap mined training queries for fast Stage-2 training")
    p.add_argument("--synth-smoke", action="store_true", default=False, help="Run fast synthetic DEV=CPU end-to-end smoke test")
    return p.parse_args()


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def mine_hard_candidates(
    q_emb: np.ndarray,
    q_cps: np.ndarray,
    g_emb: np.ndarray,
    g_cps: np.ndarray,
    top_k: int = 32,
    q_self_idx: Optional[np.ndarray] = None,
    q_books: Optional[np.ndarray] = None,
    g_books: Optional[np.ndarray] = None,
    exclude_same_book: bool = False,
    require_positive: bool = False,
    chunk: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mine deterministic top-K candidate indices & Stage-1 cosine scores.

    Returns:
      keep_q_idx : (M,) indices into q_emb
      cand_idx   : (M, K) indices into g_emb
      cand_s1    : (M, K) Stage-1 cosine scores
      pos_mask   : (M, K) float32 multi-positive mask (g_cps == q_cp)
    """
    qn = _l2_norm_np(q_emb)
    gn = _l2_norm_np(g_emb)
    n_q, n_g = len(qn), len(gn)
    k_eff = min(top_k, n_g)

    kept_q: List[int] = []
    c_idx_list: List[np.ndarray] = []
    c_s1_list: List[np.ndarray] = []
    p_msk_list: List[np.ndarray] = []

    for i0 in range(0, n_q, chunk):
        i1 = min(n_q, i0 + chunk)
        sims = qn[i0:i1] @ gn.T  # (C, N_g)
        for j in range(i1 - i0):
            qi = i0 + j
            row = sims[j].copy()
            if q_self_idx is not None:
                si = int(q_self_idx[qi])
                if 0 <= si < n_g:
                    row[si] = -1e9
            if exclude_same_book and q_books is not None and g_books is not None:
                row[g_books == q_books[qi]] = -1e9

            cand = np.argpartition(row, -k_eff)[-k_eff:]
            order = np.argsort(-row[cand])
            cand = cand[order].astype(np.int32)
            s1 = row[cand].astype(np.float32)
            pm = (g_cps[cand] == q_cps[qi]).astype(np.float32)
            if require_positive and pm.sum() < 1.0:
                continue
            kept_q.append(qi)
            c_idx_list.append(cand)
            c_s1_list.append(s1)
            p_msk_list.append(pm)

    if not kept_q:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, k_eff), dtype=np.int32),
            np.zeros((0, k_eff), dtype=np.float32),
            np.zeros((0, k_eff), dtype=np.float32),
        )
    return (
        np.array(kept_q, dtype=np.int32),
        np.stack(c_idx_list, axis=0),
        np.stack(c_s1_list, axis=0),
        np.stack(p_msk_list, axis=0),
    )


def _headword_ranks_from_scores(
    cand_idx: np.ndarray,
    scores: np.ndarray,
    q_cps: np.ndarray,
    g_cps: np.ndarray,
) -> List[Optional[int]]:
    ranks: List[Optional[int]] = []
    for i in range(len(q_cps)):
        order = np.argsort(-scores[i])
        target = int(q_cps[i])
        seen = set()
        rank = None
        r = 0
        for gi in cand_idx[i, order]:
            cp = int(g_cps[gi])
            if cp in seen:
                continue
            seen.add(cp)
            r += 1
            if cp == target:
                rank = r
                break
        ranks.append(rank)
    return ranks


def _summarize_ranks(ranks: List[Optional[int]]) -> Dict[str, Any]:
    n = max(1, len(ranks))
    out: Dict[str, Any] = {"n": len(ranks)}
    for k in (1, 5, 10, 20):
        out[f"R@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n
    out["MRR"] = float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks])) if ranks else 0.0
    return out


def score_reranker_batched(
    reranker: EpiCrossReranker,
    q_tok: np.ndarray,
    g_tok: np.ndarray,
    cand_idx: np.ndarray,
    cand_s1: np.ndarray,
    stage1_weight: float,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute fused Stage-1 + Stage-2 scores for (M, K) candidates."""
    m = len(cand_idx)
    out = np.empty_like(cand_s1, dtype=np.float32)
    with Context(TRAINING=0):
        for i0 in range(0, m, batch_size):
            i1 = min(m, i0 + batch_size)
            qb = Tensor(q_tok[i0:i1].astype(np.float32))
            cb = Tensor(g_tok[cand_idx[i0:i1]].astype(np.float32))
            res = reranker.score_candidates(qb, cb)
            logits = res["logit"].numpy()
            out[i0:i1] = stage1_weight * cand_s1[i0:i1] + logits
    return out


def evaluate_before_after(
    name: str,
    reranker: EpiCrossReranker,
    q_tok: np.ndarray,
    q_cps: np.ndarray,
    g_tok: np.ndarray,
    g_cps: np.ndarray,
    cand_idx: np.ndarray,
    cand_s1: np.ndarray,
    stage1_weight: float,
    batch_size: int,
) -> Dict[str, Any]:
    ranks_before = _headword_ranks_from_scores(cand_idx, cand_s1, q_cps, g_cps)
    fused_scores = score_reranker_batched(reranker, q_tok, g_tok, cand_idx, cand_s1, stage1_weight, batch_size)
    ranks_after = _headword_ranks_from_scores(cand_idx, fused_scores, q_cps, g_cps)

    mb = _summarize_ranks(ranks_before)
    ma = _summarize_ranks(ranks_after)
    flip_2_5_to_1 = sum(1 for rb, ra in zip(ranks_before, ranks_after) if rb is not None and 2 <= rb <= 5 and ra == 1)
    regressed_1 = sum(1 for rb, ra in zip(ranks_before, ranks_after) if rb == 1 and (ra is None or ra > 1))

    print(
        f"  [{name}] BEFORE: R@1={mb['R@1']*100:5.2f}% R@5={mb['R@5']*100:5.2f}% MRR={mb['MRR']:.4f} | "
        f"AFTER: R@1={ma['R@1']*100:5.2f}% R@5={ma['R@5']*100:5.2f}% MRR={ma['MRR']:.4f} | "
        f"flips(2-5->1)=+{flip_2_5_to_1} reg(1->gt1)=-{regressed_1}",
        flush=True,
    )
    return {
        "before": mb,
        "after": ma,
        "flipped_2_5_to_1": flip_2_5_to_1,
        "regressed_1_to_gt1": regressed_1,
    }


def _make_synthetic_data(seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_hw, per_hw = 12, 4
    n_g = n_hw * per_hw
    n_tok, d_tok, d_emb = 8, 16, 32
    centers = _l2_norm_np(rng.standard_normal((n_hw, n_tok, d_tok)).astype(np.float32))
    g_cps = np.repeat(np.arange(n_hw, dtype=np.uint32), per_hw)
    g_books = np.tile(np.arange(per_hw, dtype=np.int32), n_hw)
    g_tok = _l2_norm_np(centers[g_cps] + 0.15 * rng.standard_normal((n_g, n_tok, d_tok)).astype(np.float32))
    g_emb = _l2_norm_np(g_tok.mean(axis=1))

    cb_cps = np.arange(n_hw, dtype=np.uint32)
    cb_tok = _l2_norm_np(centers[cb_cps] + 0.25 * rng.standard_normal((n_hw, n_tok, d_tok)).astype(np.float32))
    cb_emb = _l2_norm_np(cb_tok.mean(axis=1))
    # Inject small Stage-1 noise so reranker can resolve rank 2-5 near-misses
    cb_emb = _l2_norm_np(cb_emb + 0.35 * rng.standard_normal((n_hw, d_emb if d_emb == d_tok else d_tok)).astype(np.float32))

    pd_cps = cb_cps.copy()
    pd_tok = _l2_norm_np(centers[pd_cps] + 0.30 * rng.standard_normal((n_hw, n_tok, d_tok)).astype(np.float32))
    pd_emb = _l2_norm_np(pd_tok.mean(axis=1) + 0.40 * rng.standard_normal((n_hw, d_tok)).astype(np.float32))

    return {
        "g_emb": g_emb, "g_tok": g_tok, "g_cps": g_cps, "g_books": g_books,
        "cb_emb": cb_emb, "cb_tok": cb_tok, "cb_cps": cb_cps,
        "pd_emb": pd_emb, "pd_tok": pd_tok, "pd_cps": pd_cps,
        "val_mask": np.zeros(n_g, dtype=bool),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    if args.synth_smoke:
        data = _make_synthetic_data(args.seed)
        g_emb, g_tok, g_cps, g_books = data["g_emb"], data["g_tok"], data["g_cps"], data["g_books"]
        cb_emb, cb_tok, cb_cps = data["cb_emb"], data["cb_tok"], data["cb_cps"]
        pd_emb, pd_tok, pd_cps = data["pd_emb"], data["pd_tok"], data["pd_cps"]
        train_idx = np.arange(len(g_cps), dtype=np.int32)
        val_idx = np.arange(min(8, len(g_cps)), dtype=np.int32)
    else:
        if not args.tokens_npz or not args.train_npz or not args.eval_npz:
            raise ValueError("Provide --tokens-npz, --train-npz, and --eval-npz (or use --synth-smoke).")
        tok_d = np.load(args.tokens_npz, allow_pickle=False)
        tr_d = np.load(args.train_npz, allow_pickle=False)
        ev_d = np.load(args.eval_npz, allow_pickle=False)
        n_base = int(tr_d["n_base_codh"][0]) if "n_base_codh" in tr_d.files else len(tok_d["g_emb"])
        g_emb = tok_d["g_emb"].astype(np.float32)
        g_tok = tok_d["g_tok"].astype(np.float32)
        g_cps = (tr_d["raw_cp"] if "raw_cp" in tr_d.files else tr_d["headword_cp"][tr_d["label_id"]])[:n_base].astype(np.uint32)
        g_books = tr_d["book_id"][:n_base].astype(np.int32)
        val_mask = tr_d["val_mask"][:n_base].astype(bool)
        excl = {int(x.strip()) for x in args.exclude_book_ids.split(",") if x.strip()}
        train_mask = (~val_mask) & (~np.isin(g_books, list(excl)) if excl else True)
        train_idx = np.where(train_mask)[0].astype(np.int32)
        val_idx = np.where(val_mask)[0].astype(np.int32)
        cb_emb, cb_tok, cb_cps = tok_d["cb_raw"].astype(np.float32), tok_d["cb_tok"].astype(np.float32), ev_d["cb_cp"].astype(np.uint32)
        pd_emb, pd_tok, pd_cps = tok_d["pd_raw"].astype(np.float32), tok_d["pd_tok"].astype(np.float32), ev_d["pd_cp"].astype(np.uint32)

    rng = np.random.default_rng(args.seed)
    if len(train_idx) > args.max_train_queries:
        train_idx = rng.choice(train_idx, size=args.max_train_queries, replace=False)

    print(f"=== EpiCrossReranker | tok_shape={g_tok.shape[1:]} | top_k={args.top_k} | train_q={len(train_idx)} | val_q={len(val_idx)} ===", flush=True)

    # Mine deterministic hard-negative candidates (exclude same-book copies during training!)
    tr_keep, tr_cand, tr_s1, tr_pos = mine_hard_candidates(
        g_emb[train_idx], g_cps[train_idx], g_emb, g_cps,
        top_k=args.top_k, q_self_idx=train_idx, q_books=g_books[train_idx], g_books=g_books,
        exclude_same_book=True, require_positive=True,
    )
    tr_q_tok = g_tok[train_idx[tr_keep]]

    val_keep, val_cand, val_s1, _ = mine_hard_candidates(
        g_emb[val_idx], g_cps[val_idx], g_emb, g_cps,
        top_k=args.top_k, q_self_idx=val_idx, q_books=g_books[val_idx], g_books=g_books,
        exclude_same_book=True, require_positive=True,
    )
    val_q_tok = g_tok[val_idx[val_keep]]
    val_q_cps = g_cps[val_idx[val_keep]]

    _, cb_cand, cb_s1, _ = mine_hard_candidates(cb_emb, cb_cps, g_emb, g_cps, top_k=args.top_k)
    _, pd_cand, pd_s1, _ = mine_hard_candidates(pd_emb, pd_cps, g_emb, g_cps, top_k=args.top_k)

    in_dim = g_tok.shape[-1]
    reranker = EpiCrossReranker(
        in_dim=in_dim,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_loops=args.num_loops,
        ffn_dim=args.d_model * 2,
    )
    n_params = reranker.param_count()
    print(f"EpiCrossReranker: {n_params:,} params | mined train={len(tr_keep)} val={len(val_keep)}", flush=True)

    # Exclude exemplar_headword-only scalars unused during pairwise score_candidates training
    unused = {"exemplar_logit_scale", "exemplar_ready_weight"}
    opt_params = [v for k, v in get_state_dict(reranker).items() if k not in unused and getattr(v, "requires_grad", True)]
    opt = nn.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.wd)
    best_val_mrr = -1.0
    best_path = out_dir / "best_reranker.safetensors"
    history: List[Dict[str, Any]] = []

    if len(tr_keep) == 0:
        raise RuntimeError("No training queries contained a cross-book positive in top-K!")

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(len(tr_keep))
        prog = float(ep - 1) / max(1, args.epochs)
        lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.lr.assign(Tensor([lr_cur], dtype=opt.lr.dtype, device=opt.lr.device)).realize()

        acc_loss = 0.0
        n_steps = 0
        with Context(TRAINING=1):
            for i0 in range(0, len(perm), args.batch_size):
                bi = perm[i0 : i0 + args.batch_size]
                qb = Tensor(tr_q_tok[bi].astype(np.float32))
                cb = Tensor(g_tok[tr_cand[bi]].astype(np.float32))
                s1b = Tensor(tr_s1[bi].astype(np.float32))
                # Use int32 target index (top-ranked positive in candidate pool) to avoid Ops.AND in tinygrad 0.14 autograd
                pos_idx = np.argmax(tr_pos[bi], axis=1).astype(np.int32)
                pm = Tensor(pos_idx, dtype=dtypes.int32)

                res = reranker.score_candidates(qb, cb)
                loss, _ = listwise_rerank_loss(
                    res["logit"], pm,
                    stage1_scores=s1b, stage1_weight=args.stage1_weight,
                    margin=0.25, w_margin=0.25,
                    uncertainty=res.get("uncertainty"), w_unc=0.05,
                )
                opt.zero_grad()
                loss.backward()
                sched = opt.schedule_step()
                Tensor.realize(loss, *sched)
                acc_loss += float(loss.numpy())
                n_steps += 1

        row: Dict[str, Any] = {"epoch": ep, "lr": lr_cur, "loss": acc_loss / max(1, n_steps), "sec": time.time() - t_ep}
        msg = f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} | loss={row['loss']:.4f} | {row['sec']:.1f}s"
        if len(val_keep) > 0:
            v_sc = score_reranker_batched(reranker, val_q_tok, g_tok, val_cand, val_s1, args.stage1_weight, args.batch_size)
            v_m = _summarize_ranks(_headword_ranks_from_scores(val_cand, v_sc, val_q_cps, g_cps))
            row["val_R1"], row["val_MRR"] = v_m["R@1"], v_m["MRR"]
            msg += f" || Val: R@1={v_m['R@1']*100:.2f}% MRR={v_m['MRR']:.4f}"
            if v_m["MRR"] > best_val_mrr:
                best_val_mrr = v_m["MRR"]
                safe_save(get_state_dict(reranker), str(best_path))
                msg += " *BEST*"
        print(msg, flush=True)
        history.append(row)

    if not best_path.exists():
        safe_save(get_state_dict(reranker), str(best_path))
    else:
        sd = safe_load(str(best_path))
        for k, v in get_state_dict(reranker).items():
            if k in sd:
                v.assign(sd[k].to(v.device)).realize()

    print("\n=== Stage-2 Before vs After Evaluation ===", flush=True)
    cb_res = evaluate_before_after("CB600", reranker, cb_tok, cb_cps, g_tok, g_cps, cb_cand, cb_s1, args.stage1_weight, args.batch_size)
    pd_res = evaluate_before_after("PD300", reranker, pd_tok, pd_cps, g_tok, g_cps, pd_cand, pd_s1, args.stage1_weight, args.batch_size)

    summary = {
        "params": n_params,
        "top_k": args.top_k,
        "stage1_weight": args.stage1_weight,
        "total_sec": time.time() - t0,
        "CB600": cb_res,
        "PD300": pd_res,
        "history": history,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== FINISHED EpiCrossReranker in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
