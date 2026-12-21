#!/usr/bin/env python3
"""Controlled head-to-head Colab GPU tournament trainer for EpiNet v4 & experimental architectures.

Supports:
  --arch: epinet_v4 | fourier | topo_gnn | stn | ids_comp | mae
  --loss: cosface | proxy_anchor | ms | combo

Every architecture is trained on the exact same Cross-Book PK batches & 6-ch geometric input
(build_6ch_geometric_input) and evaluated identically on held-out Val-A, CrossBook-600, and
PhysDeg-300 with:
  - Raw cosine retrieval (exact headword-deduplicated R@1/5/10/20/MRR)
  - Unified CSLS(4096) + Fair Empirical-Bayes consensus (epinet_eval.py)
  - Stage-2 late-interaction reranking for `epinet_v4` (EpiColBERT MaxSim) and
    `topo_gnn` (Sinkhorn & Soft-Chamfer node matching)

Saves:
  - summary.json
  - best_encoder.safetensors
  - embeddings_fp16.npz (includes slots/node_desc when applicable for ensembling/reranking)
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters, get_state_dict, safe_load, safe_save

from epinet_data import EpiBenchDataset, PrefetchPKLoader
from epinet_eval import eval_retrieval_headword_ranks
from epinet_models import (
    AuxiliaryIDSHead,
    BNNeck1d,
    SubCenterArcFaceHead,
    build_4ch_geometric_input,
    build_6ch_geometric_input,
    l2_norm,
)
from epinet_v4 import (
    EpiColBERTSlotAuxHead,
    EpiNetV4,
    StrokeCanonBlock,
    colbert_maxsim_score,
    slot_diversity_loss,
)
from exp_fourier_glyph import EpiFourierNet
from exp_ids_comp import EpiIDSComp
from exp_mae_glyph import EpiMAE
from exp_metric_losses import MultiSimilarityHardLoss, ProxyAnchorLoss
from exp_stn_canon import EpiSTN, stn_reg_loss
from exp_topo_gnn import (
    EpiTopoGNN,
    node_diversity_loss,
    sinkhorn_match_numpy,
    soft_chamfer_match_numpy,
)


ARCH_CHOICES = ("epinet_v4", "fourier", "topo_gnn", "stn", "ids_comp", "mae")
LOSS_CHOICES = ("cosface", "proxy_anchor", "ms", "combo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EpiNet creative architecture tournament runner.")
    p.add_argument("--arch", required=True, choices=ARCH_CHOICES)
    p.add_argument("--loss", default="cosface", choices=LOSS_CHOICES)
    p.add_argument("--train-npz", default="/content/epiv3/training_data/epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default="/content/epiv3/training_data/epibench_eval64.npz")
    p.add_argument("--out-dir", default="/content/runs/tourney_out")
    p.add_argument("--in-ch", type=int, default=6, choices=[4, 6])
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--P", type=int, default=32)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--margin-warmup-epochs", type=int, default=2)
    p.add_argument("--arc-k", type=int, default=2)
    p.add_argument("--arc-scale", type=float, default=28.0)
    p.add_argument("--arc-m-min", type=float, default=0.15)
    p.add_argument("--arc-m-max", type=float, default=0.30)
    p.add_argument("--label-smoothing", type=float, default=0.01)
    # Auxiliary loss weights
    p.add_argument("--w-ids", type=float, default=0.15)
    p.add_argument("--w-idc", type=float, default=0.10)
    p.add_argument("--w-canon", type=float, default=0.35, help="StrokeCanonBlock / Fourier recon loss weight")
    p.add_argument("--w-div", type=float, default=0.20, help="Slot / graph-node diversity regularizer weight")
    p.add_argument("--w-stn-reg", type=float, default=0.05, help="STN identity regularization weight")
    # MAE optional self-supervised pretraining
    p.add_argument("--mae-pretrain-steps", type=int, default=0, help="Self-supervised MAE steps before supervised training")
    p.add_argument("--mae-lr", type=float, default=1.5e-3)
    # Stage-2 reranking
    p.add_argument("--rerank-topk", type=int, default=100)
    p.add_argument("--rerank-w", type=float, default=0.45)
    # Runtime / eval
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--no-ema", dest="use_ema", action="store_false", default=True)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--use-all-train", action="store_true", default=False)
    p.add_argument("--aug-mode", default="student", choices=["student", "clean"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jit", action="store_true", default=False, help="Disable @TinyJit (useful for 1-step CPU sanity checks)")
    p.add_argument("--skip-official-eval", action="store_true", default=False, help="Skip CB600/PD300 eval (for smoke tests)")
    p.add_argument("--skip-if-collapse", action="store_true", default=True, help="Early-stop cleanly if mean_cos > 0.92 at end of Ep 1")
    p.add_argument("--no-skip-if-collapse", dest="skip_if_collapse", action="store_false")
    p.add_argument("--save-embeddings", action="store_true", default=True)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Unified Model Wrapper & Forward Adapter
# ---------------------------------------------------------------------------
def build_geom_input(m: Tensor, s: Tensor, in_ch: int) -> Tensor:
    return build_6ch_geometric_input(m, s) if in_ch == 6 else build_4ch_geometric_input(m, s)


def build_model(arch: str, in_ch: int, emb_dim: int, num_ids: int) -> Any:
    if arch == "epinet_v4":
        return EpiNetV4(in_ch=in_ch, global_dim=emb_dim, num_slots=5, slot_dim=64)
    if arch == "fourier":
        return EpiFourierNet(in_ch=in_ch, img_size=64, global_dim=emb_dim, band_dim=64)
    if arch == "topo_gnn":
        return EpiTopoGNN(in_ch=in_ch, global_dim=emb_dim, num_nodes=16, node_desc_dim=64)
    if arch == "stn":
        return EpiSTN(in_ch=in_ch, emb_dim=emb_dim)
    if arch == "ids_comp":
        return EpiIDSComp(in_ch=in_ch, emb_dim=emb_dim, num_radicals=0)
    if arch == "mae":
        return EpiMAE(in_ch=in_ch, img_size=64, grid_size=8, emb_dim=emb_dim)
    raise ValueError(f"Unknown arch: {arch}")


def get_encoder_module(arch: str, model: Any) -> Any:
    """Return the inference encoder module (strips decoder for MAE)."""
    return model.encoder if arch == "mae" else model


def forward_model(
    arch: str,
    model: Any,
    x: Tensor,
    training: bool = True,
) -> Tuple[Tensor, Dict[str, Any]]:
    """Unified forward returning (global_emb_norm (B, D), aux_dict)."""
    if arch == "epinet_v4":
        out = model(x, training=training)
        return out["global_emb"], out
    if arch == "fourier":
        out = model(x)
        return out["global_emb"], out
    if arch == "topo_gnn":
        out = model(x)
        return out["global_emb"], out
    if arch == "stn":
        out = model(x, return_dict=True)
        return out["emb"], out
    if arch == "ids_comp":
        emb, aux = model(x, training=training, return_structure=True)
        return emb, aux
    if arch == "mae":
        out = model.encoder.extract_embedding(x)
        return out["embedding"], out
    raise ValueError(f"Unknown arch: {arch}")


def get_bn_buffers(arch: str, model: Any) -> List[Tensor]:
    if arch == "epinet_v4":
        return [model.global_head.bn.running_mean, model.global_head.bn.running_var]
    if arch == "ids_comp":
        return [model.bn.running_mean, model.bn.running_var] if hasattr(model, "bn") else []
    return []


def get_bn_updates(arch: str, model: Any) -> List[Tensor]:
    if arch == "epinet_v4":
        return model.bn_updates()
    if arch == "ids_comp" and hasattr(model, "bn_updates"):
        return model.bn_updates()
    return []


def count_params(module: Any) -> int:
    return sum(p.numel() for p in get_parameters(module))


def copy_params(src_params: List[Tensor], dst_params: List[Tensor]) -> None:
    for ps, pd in zip(src_params, dst_params):
        pd.assign(ps.detach().to(pd.device)).realize()


def make_adamw_param_groups(
    model_params: List[Tensor],
    non_opt_ids: set,
    head_params: List[Tensor],
    aux_params: List[Tensor],
    lr: float,
    wd: float,
) -> Tuple[List[Tensor], nn.optim.AdamW]:
    """Single AdamW with clean zero-wd on norms/biases/gates/prototypes via OptimizerGroup."""
    decay_p: List[Tensor] = []
    nodecay_p: List[Tensor] = []
    seen: set = set()
    for p in model_params:
        if id(p) in non_opt_ids or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim <= 1 or p.numel() <= 16:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    for p in head_params:
        if id(p) not in seen:
            seen.add(id(p))
            nodecay_p.append(p)
    for p in aux_params:
        if id(p) not in seen:
            seen.add(id(p))
            (nodecay_p if p.ndim <= 1 else decay_p).append(p)

    if hasattr(nn.optim, "OptimizerGroup"):
        opts = []
        if decay_p:
            opts.append(nn.optim.AdamW(decay_p, lr=lr, weight_decay=wd))
        if nodecay_p:
            opts.append(nn.optim.AdamW(nodecay_p, lr=lr, weight_decay=0.0))
        all_p = decay_p + nodecay_p
        return all_p, nn.optim.OptimizerGroup(*opts)
    all_p = decay_p + nodecay_p
    return all_p, nn.optim.AdamW(all_p, lr=lr, weight_decay=wd)


def set_opt_lr(opt: Any, lr_val: float) -> None:
    if hasattr(opt, "optimizers"):
        for sub in opt.optimizers:
            sub.lr.assign(Tensor([lr_val], dtype=sub.lr.dtype, device=sub.lr.device)).realize()
    elif hasattr(opt, "lr"):
        opt.lr.assign(Tensor([lr_val], dtype=opt.lr.dtype, device=opt.lr.device)).realize()


# ---------------------------------------------------------------------------
# Batched Inference + Optional Late-Interaction Token Extraction
# ---------------------------------------------------------------------------
def encode_batched(
    arch: str,
    model: Any,
    masks_bits: np.ndarray,
    skels_bits: np.ndarray,
    in_ch: int,
    emb_dim: int,
    batch_size: int = 128,
    use_jit: bool = True,
    return_tokens: bool = False,
    shared_bn: Optional[BNNeck1d] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run batched inference returning (global_emb, optional_tokens)."""
    n = len(masks_bits)
    g_out = np.empty((n, emb_dim), dtype=np.float32)
    t_out: Optional[np.ndarray] = None
    want_tokens = return_tokens and arch in ("epinet_v4", "topo_gnn")

    def _run_raw(m_t: Tensor, s_t: Tensor):
        x = build_geom_input(m_t, s_t, in_ch)
        emb, aux = forward_model(arch, model, x, training=False)
        if shared_bn is not None:
            emb = l2_norm(shared_bn(emb, training=False))
        if want_tokens:
            tok = aux["slots"] if arch == "epinet_v4" else aux["node_desc"]
            return emb.realize(), tok.realize()
        return emb.realize()

    fwd_fn = TinyJit(_run_raw) if use_jit else _run_raw

    with Context(TRAINING=0):
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            cur = i1 - i0
            m = np.unpackbits(masks_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            s = np.unpackbits(skels_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            if cur < batch_size and use_jit:
                mp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                sp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                mp[:cur] = m
                sp[:cur] = s
                res = fwd_fn(Tensor(mp), Tensor(sp))
            else:
                res = fwd_fn(Tensor(m), Tensor(s))

            if want_tokens:
                emb_np = res[0].numpy()[:cur]
                tok_np = res[1].numpy()[:cur]
                if t_out is None:
                    t_out = np.empty((n, tok_np.shape[1], tok_np.shape[2]), dtype=np.float32)
                g_out[i0:i1] = emb_np
                t_out[i0:i1] = tok_np
            else:
                g_out[i0:i1] = res.numpy()[:cur]
    return g_out, t_out


# ---------------------------------------------------------------------------
# Headword-Deduplicated Stage-2 Late-Interaction Reranking Evaluation
# ---------------------------------------------------------------------------
def eval_stage2_rerank(
    q_global: np.ndarray,
    q_tokens: np.ndarray,
    q_cps: np.ndarray,
    g_global: np.ndarray,
    g_tokens: np.ndarray,
    g_cps: np.ndarray,
    mode: str,
    top_k: int = 100,
    w_stage2: float = 0.45,
) -> Dict[str, Any]:
    """Stage-1 global cosine top-K -> Stage-2 late-interaction rerank with exact headword dedup.

    mode:
      - 'colbert_sym'   : symmetric EpiColBERT MaxSim
      - 'colbert_asym'  : asymmetric EpiColBERT MaxSim (q->g)
      - 'sinkhorn'      : EpiTopoGNN entropic Sinkhorn OT matching
      - 'soft_chamfer'  : EpiTopoGNN symmetric Soft-Chamfer matching
    """
    qg = q_global.astype(np.float32)
    qg = qg / (np.linalg.norm(qg, axis=1, keepdims=True) + 1e-8)
    gg = g_global.astype(np.float32)
    gg = gg / (np.linalg.norm(gg, axis=1, keepdims=True) + 1e-8)

    n_q = len(qg)
    k_eff = min(top_k, len(gg))
    ranks: List[Optional[int]] = []

    sims = qg @ gg.T
    for i in range(n_q):
        cand = np.argpartition(sims[i], -k_eff)[-k_eff:]
        s1 = sims[i, cand]
        if mode == "colbert_sym":
            s2 = colbert_maxsim_score(q_tokens[i], g_tokens[cand], symmetric=True)
        elif mode == "colbert_asym":
            s2 = colbert_maxsim_score(q_tokens[i], g_tokens[cand], symmetric=False)
        elif mode == "sinkhorn":
            s2 = sinkhorn_match_numpy(q_tokens[i], g_tokens[cand], iters=5, tau=0.15)
        elif mode == "soft_chamfer":
            s2 = soft_chamfer_match_numpy(q_tokens[i], g_tokens[cand], symmetric=True)
        else:
            raise ValueError(f"Unknown rerank mode: {mode}")

        fused = (1.0 - w_stage2) * s1 + w_stage2 * s2
        order = np.argsort(-fused)
        ordered_cand = cand[order]

        target = int(q_cps[i])
        seen = set()
        rank = None
        r = 0
        for gi in ordered_cand:
            cp = int(g_cps[gi])
            if cp in seen:
                continue
            seen.add(cp)
            r += 1
            if cp == target:
                rank = r
                break
        ranks.append(rank)

    out: Dict[str, Any] = {"n": n_q}
    for k in (1, 5, 10, 20):
        out[f"R@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n_q if n_q > 0 else 0.0
    out["MRR"] = float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks])) if n_q > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# Main Tournament Driver
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_start = time.time()

    print(
        f"=== EpiNet Tournament | arch={args.arch} | loss={args.loss} | in_ch={args.in_ch} "
        f"| epochs={args.epochs}x{args.steps_per_epoch} | P={args.P} K={args.K} | jit={not args.no_jit} ===",
        flush=True,
    )

    ds = EpiBenchDataset(args.train_npz, use_all_train=args.use_all_train)
    print(f"Dataset: train={len(ds.train_idx)}, val={len(ds.val_idx)}, classes={ds.num_classes}, IDS={ds.ids_num_comp}", flush=True)

    model = build_model(args.arch, args.in_ch, args.emb_dim, ds.ids_num_comp)
    enc_module = get_encoder_module(args.arch, model)
    n_params = count_params(enc_module)
    print(f"Encoder {args.arch}: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16, {n_params / 1e6:.2f} MB int8)", flush=True)

    # Optional self-supervised MAE pretraining before supervised metric learning
    if args.arch == "mae" and args.mae_pretrain_steps > 0:
        print(f"--- MAE Pretraining: {args.mae_pretrain_steps} steps (lr={args.mae_lr:.2e}) ---", flush=True)
        mae_opt = nn.optim.AdamW(get_parameters(model), lr=args.mae_lr, weight_decay=0.05)
        loader_pre = PrefetchPKLoader(
            ds=ds, P=args.P, K=args.K, steps_per_epoch=args.mae_pretrain_steps, dual_view=False, aug_mode="clean", seed=args.seed + 777
        )

        def _mae_step(m_t: Tensor, s_t: Tensor) -> Tensor:
            x = build_geom_input(m_t, s_t, args.in_ch)
            out = model(x)
            loss = out["loss"]
            mae_opt.zero_grad()
            loss.backward()
            sched = mae_opt.schedule_step()
            Tensor.realize(loss, *sched)
            return loss

        mae_fn = TinyJit(_mae_step) if not args.no_jit else _mae_step
        with Context(TRAINING=1):
            for st, batch in enumerate(loader_pre.iter_epoch(0), 1):
                m_stu, s_stu = batch[0], batch[1]
                ml = float(mae_fn(Tensor(m_stu), Tensor(s_stu)).numpy())
                if st == 1 or st % max(1, args.mae_pretrain_steps // 5) == 0 or st == args.mae_pretrain_steps:
                    print(f"  [MAE pre] step {st:04d}/{args.mae_pretrain_steps}: loss={ml:.4f}", flush=True)

    # Shared BNNeck1d wrapper for all architectures without native BNNeck1d
    # (prevents instant cone collapse mean_cos=0.91-1.00 on 12,896-class EpiBench!)
    shared_bn: Optional[BNNeck1d] = None if args.arch == "epinet_v4" else BNNeck1d(args.emb_dim)
    ema_shared_bn: Optional[BNNeck1d] = None

    # EMA encoder copy
    ema_model: Optional[Any] = None
    if args.use_ema:
        ema_model = build_model(args.arch, args.in_ch, args.emb_dim, ds.ids_num_comp)
        copy_params(get_parameters(enc_module), get_parameters(get_encoder_module(args.arch, ema_model)))
        for p in get_parameters(ema_model):
            p.requires_grad = False
        if shared_bn is not None:
            ema_shared_bn = BNNeck1d(args.emb_dim)
            copy_params(get_parameters(shared_bn), get_parameters(ema_shared_bn))
            for p in get_parameters(ema_shared_bn):
                p.requires_grad = False

    # Metric-learning head(s)
    dyn_margins_np = ds.compute_dynamic_margins(args.arc_m_min, args.arc_m_max)
    arc_head: Optional[SubCenterArcFaceHead] = None
    pa_head: Optional[ProxyAnchorLoss] = None
    ms_loss_fn: Optional[MultiSimilarityHardLoss] = None
    head_params: List[Tensor] = []

    if args.loss == "cosface":
        arc_head = SubCenterArcFaceHead(
            emb_dim=args.emb_dim,
            num_classes=ds.num_classes,
            K=args.arc_k,
            scale=args.arc_scale,
            class_margins=Tensor(dyn_margins_np),
        )
        arc_head.m_scale.requires_grad = False
        head_params = [arc_head.weight]
    elif args.loss in ("proxy_anchor", "combo"):
        pa_head = ProxyAnchorLoss(
            num_classes=ds.num_classes,
            emb_dim=args.emb_dim,
            num_subcenters=args.arc_k,
            alpha=32.0,
            class_counts=ds.class_counts,
            m_min=max(0.05, args.arc_m_min - 0.10),
            m_max=args.arc_m_max,
        )
        head_params = [pa_head.proxies]
    if args.loss in ("ms", "combo"):
        ms_loss_fn = MultiSimilarityHardLoss(alpha=2.0, beta=50.0, base=0.5, eps=0.1, use_relative_mining=True)

    # Auxiliary IDS/IDC head (per-slot/node max-pool ASL for epinet_v4 AND topo_gnn so node_desc_head trains!)
    slot_aux: Optional[EpiColBERTSlotAuxHead] = None
    ids_head: Optional[AuxiliaryIDSHead] = None
    aux_params: List[Tensor] = []
    if args.arch in ("epinet_v4", "topo_gnn") and (args.w_ids > 0 or args.w_idc > 0):
        slot_aux = EpiColBERTSlotAuxHead(slot_dim=64, num_ids=ds.ids_num_comp, num_idc=13, global_dim=args.emb_dim)
        aux_params = get_parameters(slot_aux)
    elif args.w_ids > 0 or args.w_idc > 0:
        ids_head = AuxiliaryIDSHead(emb_dim=args.emb_dim, num_ids=ds.ids_num_comp, num_idc=13)
        aux_params = get_parameters(ids_head)

    # Optimizer with clean decay/no-decay separation (BNNeck1d buffers excluded, affine weights in no-decay)
    non_opt_ids = {id(b) for b in get_bn_buffers(args.arch, model)}
    enc_params = get_parameters(enc_module)
    if args.arch == "topo_gnn" and slot_aux is None:
        # Exclude unused node_desc_head params when auxiliary IDS/IDC supervision is disabled
        sd_enc = get_state_dict(enc_module)
        unused_ids = {id(v) for k, v in sd_enc.items() if k.startswith("node_desc_head.")}
        non_opt_ids |= unused_ids
    if shared_bn is not None:
        non_opt_ids |= {id(shared_bn.running_mean), id(shared_bn.running_var)}
        enc_params = enc_params + [shared_bn.weight, shared_bn.bias]
    _, opt = make_adamw_param_groups(enc_params, non_opt_ids, head_params, aux_params, lr=args.lr, wd=args.wd)

    ema_enc = get_encoder_module(args.arch, ema_model) if ema_model is not None else None
    ema_params = get_parameters(ema_enc) if ema_enc is not None else []
    ema_buf_ids = {id(b) for b in get_bn_buffers(args.arch, ema_model)} if ema_model is not None else set()
    ema_bn_target = ema_shared_bn if ema_shared_bn is not None else shared_bn
    bn_src_params = get_parameters(enc_module)
    bn_ema_params = get_parameters(ema_enc) if ema_enc is not None else []
    if shared_bn is not None and ema_shared_bn is not None:
        bn_src_params = bn_src_params + [shared_bn.weight, shared_bn.bias, shared_bn.running_mean, shared_bn.running_var]
        bn_ema_params = bn_ema_params + [ema_shared_bn.weight, ema_shared_bn.bias, ema_shared_bn.running_mean, ema_shared_bn.running_var]
        ema_buf_ids |= {id(ema_shared_bn.running_mean), id(ema_shared_bn.running_var)}

    def _save_target_state(path: Path) -> None:
        sd = dict(get_state_dict(eval_target))
        if ema_bn_target is not None:
            for k, v in get_state_dict(ema_bn_target).items():
                sd[f"shared_bn.{k}"] = v
        safe_save(sd, str(path))

    def _load_target_state(path: Path) -> None:
        sd = safe_load(str(path))
        for k, v in get_state_dict(eval_target).items():
            if k in sd:
                v.assign(sd[k].to(v.device)).realize()
        if ema_bn_target is not None:
            for k, v in get_state_dict(ema_bn_target).items():
                sk = f"shared_bn.{k}"
                if sk in sd:
                    v.assign(sd[sk].to(v.device)).realize()

    need_dual = args.arch in ("epinet_v4", "fourier") and args.w_canon > 0
    m_scale_buf = Tensor([0.0], dtype=dtypes.float32)
    m_scale_buf.requires_grad = False
    ema_d_buf = Tensor([0.99], dtype=dtypes.float32)
    ema_d_buf.requires_grad = False

    def _train_step(
        m_stu: Tensor,
        s_stu: Tensor,
        m_cln: Tensor,
        s_cln: Tensor,
        lbl: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        x_stu = build_geom_input(m_stu, s_stu, args.in_ch)
        emb, aux = forward_model(args.arch, model, x_stu, training=True)
        if shared_bn is not None:
            emb = l2_norm(shared_bn(emb, training=True))

        # 1. Primary metric loss
        if args.loss == "cosface":
            loss_metric = arc_head.logits_and_loss(emb, lbl, mrl_dim=None, label_smoothing=args.label_smoothing)
        elif args.loss == "proxy_anchor":
            loss_metric = pa_head(emb, lbl, margin_scale=1.0)
        elif args.loss == "ms":
            loss_metric = ms_loss_fn(emb, lbl, group_ids=grp)
        else:  # combo
            loss_metric = pa_head(emb, lbl, margin_scale=1.0) + 0.5 * ms_loss_fn(emb, lbl, group_ids=grp)

        # 2. Auxiliary IDS / IDC supervision
        loss_aux = Tensor(0.0, dtype=dtypes.float32)
        if slot_aux is not None:
            tok_key = "slots" if args.arch == "epinet_v4" else "node_desc"
            l_ids, l_idc = slot_aux.losses(aux[tok_key], emb, ids_t, idc_t)
            loss_aux = loss_aux + args.w_ids * l_ids + args.w_idc * l_idc
        elif ids_head is not None:
            l_ids, l_idc = ids_head.losses(emb, ids_t, idc_t)
            loss_aux = loss_aux + args.w_ids * l_ids + args.w_idc * l_idc

        # 3. Native architectural regularizers
        if args.arch == "epinet_v4":
            if args.w_canon > 0:
                x_cln = build_geom_input(m_cln, s_cln, args.in_ch)
                loss_aux = loss_aux + args.w_canon * StrokeCanonBlock.reconstruction_loss(aux["x_canon"], x_cln)
            if args.w_div > 0:
                loss_aux = loss_aux + args.w_div * slot_diversity_loss(aux["slot_attn"])
        elif args.arch == "fourier" and args.w_canon > 0:
            x_cln = build_geom_input(m_cln, s_cln, args.in_ch)
            loss_aux = loss_aux + args.w_canon * (aux["x_recon"] - x_cln.detach()).square().mean()
        elif args.arch == "topo_gnn" and args.w_div > 0:
            loss_aux = loss_aux + args.w_div * node_diversity_loss(aux["attn"])
        elif args.arch == "stn" and args.w_stn_reg > 0:
            loss_aux = loss_aux + args.w_stn_reg * stn_reg_loss(aux["stn_params"])
        elif args.arch == "ids_comp" and "op_logits" in aux and args.w_idc > 0:
            idc_12 = idc_t.clamp(0, 11)
            loss_aux = loss_aux + args.w_idc * aux["op_logits"].sparse_categorical_crossentropy(idc_12, label_smoothing=0.03)

        sim_m = emb @ emb.T
        bsz = float(emb.shape[0])
        mean_cos = (sim_m.sum() - bsz) / max(1.0, bsz * (bsz - 1.0))

        loss = loss_metric + loss_aux
        opt.zero_grad()
        loss.backward()
        sched = opt.schedule_step()
        bn_upds = list(get_bn_updates(args.arch, model))
        if shared_bn is not None:
            bn_upds.extend(shared_bn._pending_updates)

        ema_assigns = []
        if ema_enc is not None:
            for ps, pe in zip(bn_src_params, bn_ema_params):
                if id(pe) in ema_buf_ids:
                    ema_assigns.append(pe.assign(ps.detach()))
                else:
                    ema_assigns.append(pe.assign(pe * ema_d_buf + ps.detach() * (1.0 - ema_d_buf)))

        Tensor.realize(loss, loss_metric, loss_aux, mean_cos, *sched, *bn_upds, *ema_assigns)
        return loss, loss_metric, loss_aux, mean_cos

    train_step = TinyJit(_train_step) if not args.no_jit else _train_step
    eval_target = ema_enc if ema_enc is not None else enc_module

    loader = PrefetchPKLoader(
        ds=ds,
        P=args.P,
        K=args.K,
        steps_per_epoch=args.steps_per_epoch,
        dual_view=need_dual,
        aug_mode=args.aug_mode,
        seed=args.seed,
    )

    total_steps = max(1, args.epochs * args.steps_per_epoch)
    warmup_steps = args.warmup_epochs * args.steps_per_epoch
    best_val_r1 = -1.0
    history = []

    val_rng = np.random.default_rng(123)
    val_sub_local = val_rng.choice(len(ds.val_idx), size=min(2000, len(ds.val_idx)), replace=False) if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    val_sub_idx = ds.val_idx[val_sub_local] if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    train_cps_set = set(ds.headword_cp[ds.label_id[ds.train_idx]].tolist())
    val_sub_in_train = np.array([i for i in val_sub_idx if int(ds.headword_cp[ds.label_id[i]]) in train_cps_set], dtype=np.int32)

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        acc_loss = acc_m = acc_a = acc_cos = 0.0
        n_steps = 0

        if arc_head is not None:
            if args.epochs <= 6:
                # Smooth linear ramp across short tournament runs (e.g. 5 ep: 0.00 -> 0.25 -> 0.50 -> 0.75 -> 1.00)
                m_sc = min(1.0, float(ep - 1) / max(1.0, float(args.epochs - 1)))
            elif ep <= args.margin_warmup_epochs:
                m_sc = 0.0
            else:
                ramp_eps = min(4.0, max(2.0, float(args.epochs - args.margin_warmup_epochs) * 0.5))
                m_sc = min(1.0, float(ep - args.margin_warmup_epochs) / ramp_eps)
            arc_head.m_scale.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()
            m_scale_buf.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()
        else:
            m_sc = 1.0

        with Context(TRAINING=1):
            for batch in loader.iter_epoch(ep):
                m_stu, s_stu, m_cln, s_cln, lbl, _bk, grp, ids_t, idc_t = batch
                if global_step < warmup_steps:
                    lr_cur = args.lr * float(global_step + 1) / max(1, warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                set_opt_lr(opt, lr_cur)

                d_eff = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                ema_d_buf.assign(Tensor([d_eff], dtype=dtypes.float32)).realize()

                t_m_cln = Tensor(m_cln) if m_cln is not None else Tensor(m_stu)
                t_s_cln = Tensor(s_cln) if s_cln is not None else Tensor(s_stu)
                l_tot, l_met, l_aux, m_cos = train_step(
                    Tensor(m_stu),
                    Tensor(s_stu),
                    t_m_cln,
                    t_s_cln,
                    Tensor(lbl, dtype=dtypes.int32),
                    Tensor(grp, dtype=dtypes.int32),
                    Tensor(ids_t),
                    Tensor(idc_t, dtype=dtypes.int32),
                )
                acc_loss += float(l_tot.numpy())
                acc_m += float(l_met.numpy())
                acc_a += float(l_aux.numpy())
                acc_cos += float(m_cos.numpy())
                n_steps += 1
                global_step += 1
                if ep == 1 and n_steps in (1, 2, 10):
                    print(f"  [warmup] step {n_steps}: loss={float(l_tot.numpy()):.3f} met={float(l_met.numpy()):.3f} cos={float(m_cos.numpy()):.3f} t={time.time()-t_ep:.2f}s", flush=True)

        dt = time.time() - t_ep
        ips = (n_steps * args.P * args.K) / max(dt, 1e-6)
        row = {
            "epoch": ep,
            "lr": lr_cur,
            "loss": acc_loss / max(1, n_steps),
            "metric": acc_m / max(1, n_steps),
            "aux": acc_a / max(1, n_steps),
            "mean_cos": acc_cos / max(1, n_steps),
            "sec": dt,
            "img_s": ips,
        }
        msg = (
            f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} m={m_sc:.2f} | loss={row['loss']:.3f} "
            f"(met={row['metric']:.3f} aux={row['aux']:.3f} mean_cos={row['mean_cos']:.3f}) | {dt:.1f}s ({ips:.0f} img/s)"
        )

        if (not args.use_all_train) and (not args.skip_official_eval) and (ep == 2 or ep % args.eval_every == 0 or ep == args.epochs):
            t_ev = time.time()
            g_emb, _ = encode_batched(args.arch, eval_target, ds.mask64_bits[ds.train_idx], ds.skel64_bits[ds.train_idx], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, False, shared_bn=ema_bn_target)
            q_emb, _ = encode_batched(args.arch, eval_target, ds.mask64_bits[val_sub_in_train], ds.skel64_bits[val_sub_in_train], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, False, shared_bn=ema_bn_target)
            g_cps = ds.headword_cp[ds.label_id[ds.train_idx]]
            q_cps = ds.headword_cp[ds.label_id[val_sub_in_train]]
            res = eval_retrieval_headword_ranks(q_emb, q_cps, g_emb, g_cps)
            row["valA_R1"] = res["R@1"]
            row["valA_MRR"] = res["MRR"]
            msg += f" || Val-A: R@1={res['R@1']*100:.2f}% R@5={res['R@5']*100:.2f}% MRR={res['MRR']:.4f} ({time.time()-t_ev:.1f}s)"
            if res["R@1"] > best_val_r1:
                best_val_r1 = res["R@1"]
                _save_target_state(out_dir / "best_encoder.safetensors")
                msg += " *BEST*"
        print(msg, flush=True)
        history.append(row)

        if args.skip_if_collapse and ep == 1 and row["mean_cos"] > 0.92:
            print(f"!!! EARLY STOP ({args.arch}/{args.loss}): cone collapse detected at Ep 1 (mean_cos={row['mean_cos']:.4f} > 0.92)", flush=True)
            collapse_summary = {
                "arch": args.arch,
                "loss": args.loss,
                "in_ch": args.in_ch,
                "params": n_params,
                "status": "collapsed",
                "total_min": (time.time() - t_start) / 60.0,
                "metrics": {},
                "history": history,
            }
            with open(out_dir / "summary.json", "w") as f:
                json.dump(collapse_summary, f, indent=2)
            return

    # Save final & load best
    _save_target_state(out_dir / "final_encoder.safetensors")
    best_path = out_dir / "best_encoder.safetensors"
    if not best_path.exists():
        _save_target_state(best_path)
    else:
        _load_target_state(best_path)

    summary: Dict[str, Any] = {
        "arch": args.arch,
        "loss": args.loss,
        "in_ch": args.in_ch,
        "params": n_params,
        "status": "ok",
        "total_min": (time.time() - t_start) / 60.0,
        "metrics": {},
        "history": history,
    }

    if not args.skip_official_eval:
        n_base = ds.n_base_codh
        print(f"\n=== Official EpiBench Eval ({n_base:,} Base CODH Gallery) ===", flush=True)
        ev = np.load(args.eval_npz, allow_pickle=False)
        want_tok = args.arch in ("epinet_v4", "topo_gnn")
        g_emb, g_tok = encode_batched(args.arch, eval_target, ds.mask64_bits[:n_base], ds.skel64_bits[:n_base], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, want_tok, shared_bn=ema_bn_target)
        cb_emb, cb_tok = encode_batched(args.arch, eval_target, ev["cb_mask64_bits"], ev["cb_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, want_tok, shared_bn=ema_bn_target)
        pd_emb, pd_tok = encode_batched(args.arch, eval_target, ev["pd_mask64_bits"], ev["pd_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, want_tok, shared_bn=ema_bn_target)

        g_cps = ds.raw_cp[:n_base]
        g_books = ds.book_id[:n_base]

        suite = [
            ("CB600_raw", cb_emb, ev["cb_cp"], False, False),
            ("CB600_CSLS_EB", cb_emb, ev["cb_cp"], True, True),
            ("PD300_raw", pd_emb, ev["pd_cp"], False, False),
            ("PD300_CSLS_EB", pd_emb, ev["pd_cp"], True, True),
        ]
        for name, q_e, q_c, csls, eb in suite:
            r = eval_retrieval_headword_ranks(q_e, q_c, g_emb, g_cps, g_books, use_csls=csls, use_eb_consensus=eb)
            summary["metrics"][name] = {k: r[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
            print(f"  {name:<24s} | R@1={r['R@1']*100:5.2f}% | R@5={r['R@5']*100:5.2f}% | R@10={r['R@10']*100:5.2f}% | MRR={r['MRR']:.4f}", flush=True)

        # Stage-2 late-interaction reranking for architectures with token/node sets
        if want_tok and g_tok is not None and cb_tok is not None and pd_tok is not None:
            modes = ("colbert_sym", "colbert_asym") if args.arch == "epinet_v4" else ("sinkhorn", "soft_chamfer")
            for m in modes:
                for split_name, q_e, q_t, q_c in (("CB600", cb_emb, cb_tok, ev["cb_cp"]), ("PD300", pd_emb, pd_tok, ev["pd_cp"])):
                    rr = eval_stage2_rerank(q_e, q_t, q_c, g_emb, g_tok, g_cps, mode=m, top_k=args.rerank_topk, w_stage2=args.rerank_w)
                    key = f"{split_name}_stage2_{m}"
                    summary["metrics"][key] = {k: rr[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
                    print(f"  {key:<24s} | R@1={rr['R@1']*100:5.2f}% | R@5={rr['R@5']*100:5.2f}% | R@10={rr['R@10']*100:5.2f}% | MRR={rr['MRR']:.4f}", flush=True)

        if args.save_embeddings:
            save_dict = {
                "g_emb": g_emb.astype(np.float16),
                "cb_raw": cb_emb.astype(np.float16),
                "pd_raw": pd_emb.astype(np.float16),
            }
            if want_tok and g_tok is not None:
                tok_key = "slots" if args.arch == "epinet_v4" else "nodes"
                save_dict[f"g_{tok_key}"] = g_tok.astype(np.float16)
                save_dict[f"cb_{tok_key}"] = cb_tok.astype(np.float16)
                save_dict[f"pd_{tok_key}"] = pd_tok.astype(np.float16)
            np.savez_compressed(out_dir / "embeddings_fp16.npz", **save_dict)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== FINISHED {args.arch}/{args.loss} in {(time.time() - t_start)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
