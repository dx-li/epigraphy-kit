#!/usr/bin/env python3
"""Controlled Colab GPU tournament trainer for all 7 frontier XHigh architectures + EpiFourierIDS.

Supported --arch:
  - fourier_ids   (epinet_v5.EpiFourierIDS)
  - loop_trm      (exp2_looped_transformer.EpiLoopTRM, n_loops + T in {2,4,6,8} TTS eval!)
  - deq_flow      (exp2_deq_flow.EpiDEQFlow, dual_view Rectified Flow!)
  - scan_ssm      (exp2_axial_ssm.EpiScanSSM, selective_scan_1d + n_loops)
  - vec_stroke    (exp2_vector_stroke.EpiVectorNet, CPU-prefetched stroke tokens + Stage-2 MaxSim!)
  - hopfield      (exp2_hopfield_mem.EpiHopfieldNet, diversity_loss)
  - capsule_slots (exp2_slot_capsule.EpiCapsuleSlots, slot_compactness_and_coverage_loss)

Supported --loss:
  - cosface | proxy_anchor | ms | combo (ProxyAnchorLoss + 0.5 * MultiSimilarityHardLoss)

Tinygrad 0.14 integration rules strictly enforced:
  1. Captures trainable_params BEFORE first training=True forward (never walks BNNeck1d._pending_updates).
  2. Uses model.trainable_parameters() when defined; excludes non_trainable_buffers() & BNNeck stats.
  3. Clean decay / no_decay AdamW split (OptimizerGroup, wd=0 on norms/biases/gates/prototypes).
  4. Direct BNNeck running-stat sync to EMA (no double smoothing).
  5. Scalar Tensor(0.0, dtype=dtypes.float32), smooth short-run margin ramp, --skip-if-collapse guard.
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
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters, get_state_dict, safe_load, safe_save

from epinet_data import EpiBenchDataset, PrefetchPKLoader, augment_batch_np
from epinet_eval import eval_retrieval_headword_ranks
from epinet_models import (
    AuxiliaryIDSHead,
    SubCenterArcFaceHead,
    build_4ch_geometric_input,
    build_6ch_geometric_input,
)
from epinet_v5 import EpiFourierIDS, compute_v5_aux_loss
from exp2_axial_ssm import EpiScanSSM
from exp2_deq_flow import EpiDEQFlow, compute_deq_flow_loss
from exp2_hopfield_mem import EpiHopfieldNet
from exp2_looped_transformer import (
    EpiLoopTRM,
    act_ponder_loss,
    loop_deep_supervision_loss,
)
from exp2_slot_capsule import EpiCapsuleSlots, slot_compactness_and_coverage_loss
from exp2_vector_stroke import (
    EpiVectorNet,
    masked_stroke_maxsim,
    tokenize_batch_to_strokes,
)
from exp_metric_losses import MultiSimilarityHardLoss, ProxyAnchorLoss


ARCH_CHOICES = (
    "fourier_ids",
    "loop_trm",
    "deq_flow",
    "scan_ssm",
    "vec_stroke",
    "hopfield",
    "capsule_slots",
)
LOSS_CHOICES = ("cosface", "proxy_anchor", "ms", "combo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EpiNet Frontier XHigh Tournament Trainer.")
    p.add_argument("--arch", required=True, choices=ARCH_CHOICES)
    p.add_argument("--loss", default="cosface", choices=LOSS_CHOICES)
    p.add_argument("--train-npz", default="/content/epiv4/training_data/epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default="/content/epiv4/training_data/epibench_eval64.npz")
    p.add_argument("--out-dir", default="/content/runs/frontier_out")
    p.add_argument("--in-ch", type=int, default=6, choices=[4, 6])
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--P", type=int, default=32)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--margin-warmup-epochs", type=int, default=2)
    p.add_argument("--arc-k", type=int, default=2)
    p.add_argument("--arc-scale", type=float, default=28.0)
    p.add_argument("--arc-m-min", type=float, default=0.15)
    p.add_argument("--arc-m-max", type=float, default=0.30)
    p.add_argument("--label-smoothing", type=float, default=0.01)
    # Auxiliary & architecture-specific knobs
    p.add_argument("--w-ids", type=float, default=0.15)
    p.add_argument("--w-idc", type=float, default=0.10)
    p.add_argument("--w-aux", type=float, default=0.20, help="Native arch auxiliary loss weight")
    p.add_argument("--n-loops", type=int, default=6, help="Training loops for loop_trm")
    p.add_argument("--tts-loops", default="2,4,6,8", help="Comma-separated T values for loop_trm test-time scaling eval")
    p.add_argument("--ssm-loops", type=int, default=1, help="Recurrent loop count for scan_ssm")
    p.add_argument("--max-strokes", type=int, default=32, help="Max stroke tokens for vec_stroke")
    p.add_argument("--rerank-topk", type=int, default=100)
    p.add_argument("--rerank-w", type=float, default=0.40)
    # Runtime / eval
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--no-ema", dest="use_ema", action="store_false", default=True)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--use-all-train", action="store_true", default=False)
    p.add_argument("--aug-mode", default="student", choices=["student", "clean"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jit", action="store_true", default=False)
    p.add_argument("--skip-official-eval", action="store_true", default=False)
    p.add_argument("--skip-if-collapse", action="store_true", default=True)
    p.add_argument("--no-skip-if-collapse", dest="skip_if_collapse", action="store_false")
    p.add_argument("--save-embeddings", action="store_true", default=True)
    p.add_argument("--save-eval-tokens", action="store_true", default=False, help="Save compact token/slot arrays for downstream EpiCrossReranker")
    p.add_argument("--compact", action="store_true", default=False, help="Use tiny model dims for fast CPU smoke tests")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Builders, Buffers & Safe Parameter Discovery
# ---------------------------------------------------------------------------
def build_geom_input(m: Tensor, s: Tensor, in_ch: int) -> Tensor:
    return build_6ch_geometric_input(m, s) if in_ch == 6 else build_4ch_geometric_input(m, s)


def build_model(args: argparse.Namespace) -> Any:
    c = args.compact
    in_ch = args.in_ch
    d = args.emb_dim
    if args.arch == "fourier_ids":
        if c:
            return EpiFourierIDS(in_ch=in_ch, dims=(24, 48, 64), depths=(1, 1, 1), band_ch=16, slot_dim=32, emb_dim=d)
        return EpiFourierIDS(in_ch=in_ch, emb_dim=d, pool_mode="pyramid")
    if args.arch == "loop_trm":
        if c:
            return EpiLoopTRM(in_ch=in_ch, img_size=64, grid_size=8, d_model=48, n_heads=2, ffn_dim=96, d_t=32, num_slots=4, slot_dim=32, emb_dim=d, n_loops=args.n_loops, stem_dims=(16, 24, 32))
        return EpiLoopTRM(in_ch=in_ch, img_size=64, grid_size=8, emb_dim=d, n_loops=args.n_loops)
    if args.arch == "deq_flow":
        if c:
            return EpiDEQFlow(in_ch=in_ch, img_size=64, dims=(16, 32, 48), emb_dim=d, deq16_iters=2, deq_iters=2, deq_expand=2, cond_dim=32, flow_hidden=48, flow_blocks=1, flow_steps=2)
        return EpiDEQFlow(in_ch=in_ch, img_size=64, emb_dim=d)
    if args.arch == "scan_ssm":
        if c:
            return EpiScanSSM(in_ch=in_ch, img_size=64, d_model=48, d_inner=48, d_state=8, dt_rank=8, depth=1, loop_depth=1, n_loops=args.ssm_loops, emb_dim=d)
        return EpiScanSSM(in_ch=in_ch, img_size=64, n_loops=args.ssm_loops, emb_dim=d)
    if args.arch == "vec_stroke":
        if c:
            return EpiVectorNet(in_ch=in_ch, emb_dim=d, d_model=48, stroke_out_dim=32, num_loops=1, cnn_dims=(16, 24, 32, 48))
        return EpiVectorNet(in_ch=in_ch, emb_dim=d, stroke_out_dim=64)
    if args.arch == "hopfield":
        if c:
            return EpiHopfieldNet(in_ch=in_ch, img_size=64, dims=(16, 32, 48), n_mem_16=16, n_mem_8=16, n_heads=2, n_iters=2, n_loops_16=1, n_loops_8=1, stage3_depth=1, emb_dim=d, episodic_hidden=32)
        return EpiHopfieldNet(in_ch=in_ch, img_size=64, emb_dim=d)
    if args.arch == "capsule_slots":
        if c:
            return EpiCapsuleSlots(in_ch=in_ch, emb_dim=d, n_slots=4, slot_dim=32, n_iters=2, dims=(16, 24, 32, 48), depths=(1, 1, 1, 1), rel_dim=48, rel_layers=1, rel_heads=2)
        return EpiCapsuleSlots(in_ch=in_ch, emb_dim=d)
    raise ValueError(f"Unknown arch: {args.arch}")


def get_trainable_and_buffers(arch: str, model: Any) -> Tuple[List[Tensor], set]:
    """Rule #1 & #2: discover trainable params BEFORE first training=True forward."""
    buf_ids: set = set()
    if hasattr(model, "non_trainable_buffers"):
        for b in model.non_trainable_buffers():
            buf_ids.add(id(b))

    # Exclude BNNeck running stats by key name as a universal safety net
    sd = get_state_dict(model)
    for k, v in sd.items():
        if k.endswith(("running_mean", "running_var")) or "non_trainable" in k:
            buf_ids.add(id(v))
        # Hopfield episodic_head is unused under standard metric-learning tournament loss
        if arch == "hopfield" and k.startswith("episodic_head."):
            buf_ids.add(id(v))
        # EpiFourierIDS uses haar_stem.stem_feat & x_recon (not band_head projections)
        if arch == "fourier_ids" and k.startswith(("haar_stem.proj_", "haar_stem.norm_ll.", "haar_stem.norm_lh.", "haar_stem.norm_hl.", "haar_stem.norm_hh.")):
            buf_ids.add(id(v))

    if hasattr(model, "trainable_parameters"):
        raw_params = list(model.trainable_parameters())
    else:
        raw_params = list(get_parameters(model))

    seen = set()
    trainable = []
    for p in raw_params:
        if id(p) not in buf_ids and id(p) not in seen and getattr(p, "requires_grad", True):
            seen.add(id(p))
            trainable.append(p)
    return trainable, buf_ids


def get_bn_updates(model: Any) -> List[Tensor]:
    return list(model.bn_updates()) if hasattr(model, "bn_updates") else []


def make_adamw_param_groups(
    enc_params: List[Tensor],
    head_params: List[Tensor],
    aux_params: List[Tensor],
    lr: float,
    wd: float,
) -> nn.optim.AdamW:
    decay_p: List[Tensor] = []
    nodecay_p: List[Tensor] = []
    seen = set()
    for p in enc_params:
        if id(p) in seen:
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
        return nn.optim.OptimizerGroup(*opts)
    return nn.optim.AdamW(decay_p + nodecay_p, lr=lr, weight_decay=wd)


def set_opt_lr(opt: Any, lr_val: float) -> None:
    if hasattr(opt, "optimizers"):
        for sub in opt.optimizers:
            sub.lr.assign(Tensor([lr_val], dtype=sub.lr.dtype, device=sub.lr.device)).realize()
    elif hasattr(opt, "lr"):
        opt.lr.assign(Tensor([lr_val], dtype=opt.lr.dtype, device=opt.lr.device)).realize()


def copy_params(src_params: List[Tensor], dst_params: List[Tensor]) -> None:
    for ps, pd in zip(src_params, dst_params):
        pd.assign(ps.detach().to(pd.device)).realize()


# ---------------------------------------------------------------------------
# Stroke-Token-Aware Prefetch Loader (for vec_stroke)
# ---------------------------------------------------------------------------
class StrokePrefetchPKLoader:
    """Background CPU thread wrapping PK sampling + augmentation + Zhang-Suen stroke tokenization."""

    def __init__(self, ds: EpiBenchDataset, P: int, K: int, steps_per_epoch: int, max_strokes: int, aug_mode: str, seed: int):
        self.ds = ds
        self.P = P
        self.K = K
        self.steps_per_epoch = steps_per_epoch
        self.max_strokes = max_strokes
        self.aug_mode = aug_mode
        self.seed = seed

    def iter_epoch(self, epoch: int):
        q: queue.Queue = queue.Queue(maxsize=4)
        stop = threading.Event()

        def worker():
            rng = np.random.default_rng(self.seed + epoch * 1009)
            for _ in range(self.steps_per_epoch):
                if stop.is_set():
                    break
                idx = self.ds.sample_pk_indices(self.P, self.K, rng)
                m_raw, s_raw = self.ds.unpack_batch(idx)
                m_stu, s_stu = augment_batch_np(m_raw, s_raw, rng, mode=self.aug_mode)
                s_tok, s_msk = tokenize_batch_to_strokes(m_stu, s_stu, max_strokes=self.max_strokes)
                lbl = self.ds.label_id[idx]
                bk = self.ds.book_id[idx]
                grp = self.ds.image_group_id[idx]
                ids_t = self.ds.ids_mat[lbl]
                idc_t = self.ds.idc_op[lbl]
                q.put((m_stu[:, None], s_stu[:, None], None, None, lbl, bk, grp, ids_t, idc_t, s_tok, s_msk))
            q.put(None)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop.set()
            th.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Unified Forward Adapter
# ---------------------------------------------------------------------------
def forward_frontier(
    arch: str,
    model: Any,
    x: Tensor,
    training: bool,
    n_loops_override: Optional[int] = None,
    s_tok: Optional[Tensor] = None,
    s_msk: Optional[Tensor] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    if arch == "fourier_ids":
        out = model(x, training=training)
        return out["global_emb"], out
    if arch == "loop_trm":
        out = model(x, training=training, n_loops=n_loops_override, return_all_loops=training)
        return out["emb"], out
    if arch == "deq_flow":
        out = model(x, training=training)
        return out["global_emb"], out
    if arch == "scan_ssm":
        out = model(x, training=training)
        return out["global_emb"], out
    if arch == "vec_stroke":
        emb, tok, msk = model(x, s_tok, s_msk, training=training)
        return emb, {"stroke_tokens": tok, "stroke_mask": msk}
    if arch == "hopfield":
        out = model(x, training=training)
        return out["global_emb"], out
    if arch == "capsule_slots":
        out = model(x, training=training)
        return out["emb"], out
    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Batched Inference + Optional Token Extraction + Stage-2 Stroke MaxSim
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
    n_loops_override: Optional[int] = None,
    max_strokes: int = 32,
    return_tokens: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    n = len(masks_bits)
    g_out = np.empty((n, emb_dim), dtype=np.float32)
    t_out: Optional[np.ndarray] = None
    m_out: Optional[np.ndarray] = None
    want_tok = return_tokens and arch in ("loop_trm", "vec_stroke", "capsule_slots", "hopfield")

    def _run_img(m_t: Tensor, s_t: Tensor):
        x = build_geom_input(m_t, s_t, in_ch)
        emb, aux = forward_frontier(arch, model, x, training=False, n_loops_override=n_loops_override)
        if want_tok:
            if arch == "loop_trm":
                return emb.realize(), aux["slots"].realize()
            if arch == "capsule_slots":
                return emb.realize(), aux["slot_ids"].realize()
            if arch == "hopfield":
                return emb.realize(), aux["tokens_8"].realize()
        return emb.realize()

    def _run_vec(m_t: Tensor, s_t: Tensor, st_t: Tensor, sm_t: Tensor):
        x = build_geom_input(m_t, s_t, in_ch)
        emb, aux = forward_frontier(arch, model, x, training=False, s_tok=st_t, s_msk=sm_t)
        if want_tok:
            return emb.realize(), aux["stroke_tokens"].realize(), aux["stroke_mask"].realize()
        return emb.realize()

    fwd_fn = TinyJit(_run_vec if arch == "vec_stroke" else _run_img) if use_jit else (_run_vec if arch == "vec_stroke" else _run_img)

    with Context(TRAINING=0):
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            cur = i1 - i0
            m = np.unpackbits(masks_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            s = np.unpackbits(skels_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            if arch == "vec_stroke":
                st, sm = tokenize_batch_to_strokes(m[:, 0], s[:, 0], max_strokes=max_strokes)
                if cur < batch_size and use_jit:
                    mp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32); mp[:cur] = m
                    sp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32); sp[:cur] = s
                    stp = np.zeros((batch_size, max_strokes, 14), dtype=np.float32); stp[:cur] = st
                    smp = np.zeros((batch_size, max_strokes), dtype=np.float32); smp[:cur] = sm
                    res = fwd_fn(Tensor(mp), Tensor(sp), Tensor(stp), Tensor(smp))
                else:
                    res = fwd_fn(Tensor(m), Tensor(s), Tensor(st), Tensor(sm))
                if want_tok:
                    emb_np, tok_np, msk_np = res[0].numpy()[:cur], res[1].numpy()[:cur], res[2].numpy()[:cur]
                    if t_out is None:
                        t_out = np.empty((n, tok_np.shape[1], tok_np.shape[2]), dtype=np.float32)
                        m_out = np.empty((n, msk_np.shape[1]), dtype=np.float32)
                    g_out[i0:i1], t_out[i0:i1], m_out[i0:i1] = emb_np, tok_np, msk_np
                else:
                    g_out[i0:i1] = res.numpy()[:cur]
            else:
                if cur < batch_size and use_jit:
                    mp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32); mp[:cur] = m
                    sp = np.zeros((batch_size, 1, 64, 64), dtype=np.float32); sp[:cur] = s
                    res = fwd_fn(Tensor(mp), Tensor(sp))
                else:
                    res = fwd_fn(Tensor(m), Tensor(s))
                if want_tok:
                    emb_np, tok_np = res[0].numpy()[:cur], res[1].numpy()[:cur]
                    if t_out is None:
                        t_out = np.empty((n, tok_np.shape[1], tok_np.shape[2]), dtype=np.float32)
                    g_out[i0:i1], t_out[i0:i1] = emb_np, tok_np
                else:
                    g_out[i0:i1] = res.numpy()[:cur]
    return g_out, t_out, m_out


def eval_stroke_maxsim_rerank(
    q_global: np.ndarray,
    q_tok: np.ndarray,
    q_msk: np.ndarray,
    q_cps: np.ndarray,
    g_global: np.ndarray,
    g_tok: np.ndarray,
    g_msk: np.ndarray,
    g_cps: np.ndarray,
    top_k: int = 100,
    w_stroke: float = 0.40,
) -> Dict[str, Any]:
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
        s2 = masked_stroke_maxsim(q_tok[i], q_msk[i], g_tok[cand], g_msk[cand], symmetric=True)
        fused = (1.0 - w_stroke) * s1 + w_stroke * s2
        order = np.argsort(-fused)
        target = int(q_cps[i])
        seen = set()
        rank = None
        r = 0
        for gi in cand[order]:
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
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_start = time.time()

    print(
        f"=== Frontier Tournament | arch={args.arch} | loss={args.loss} | in_ch={args.in_ch} "
        f"| epochs={args.epochs}x{args.steps_per_epoch} | P={args.P} K={args.K} | jit={not args.no_jit} ===",
        flush=True,
    )
    ds = EpiBenchDataset(args.train_npz, use_all_train=args.use_all_train)
    print(f"Dataset: train={len(ds.train_idx)}, val={len(ds.val_idx)}, classes={ds.num_classes}, IDS={ds.ids_num_comp}", flush=True)

    model = build_model(args)
    # RULE #1: capture trainable params & buffers BEFORE any training=True forward!
    enc_params, buf_ids = get_trainable_and_buffers(args.arch, model)
    n_params = sum(p.numel() for p in enc_params)
    print(f"Trainable {args.arch}: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16, {n_params / 1e6:.2f} MB int8)", flush=True)

    ema_model: Optional[Any] = None
    ema_all_params: List[Tensor] = []
    ema_buf_ids: set = set()
    src_all_params: List[Tensor] = []
    if args.use_ema:
        ema_model = build_model(args)
        src_sd = get_state_dict(model)
        ema_sd = get_state_dict(ema_model)
        for k, pv in src_sd.items():
            if k in ema_sd:
                ev = ema_sd[k]
                ev.assign(pv.detach().to(ev.device)).realize()
                ev.requires_grad = False
                src_all_params.append(pv)
                ema_all_params.append(ev)
                if id(pv) in buf_ids:
                    ema_buf_ids.add(id(ev))

    # Metric loss head(s)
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

    # Auxiliary IDS/IDC head (fourier_ids uses op_logits natively + optional AuxiliaryIDSHead)
    ids_head: Optional[AuxiliaryIDSHead] = None
    aux_params: List[Tensor] = []
    if args.w_ids > 0 or args.w_idc > 0:
        ids_head = AuxiliaryIDSHead(emb_dim=args.emb_dim, num_ids=ds.ids_num_comp, num_idc=13)
        aux_params = get_parameters(ids_head)

    opt = make_adamw_param_groups(enc_params, head_params, aux_params, lr=args.lr, wd=args.wd)
    need_dual = args.arch in ("fourier_ids", "deq_flow")
    ema_d_buf = Tensor([0.99], dtype=dtypes.float32)
    ema_d_buf.requires_grad = False

    def _compute_metric(e: Tensor, lbl: Tensor, grp: Tensor) -> Tensor:
        if args.loss == "cosface":
            return arc_head.logits_and_loss(e, lbl, mrl_dim=None, label_smoothing=args.label_smoothing)
        if args.loss == "proxy_anchor":
            return pa_head(e, lbl, margin_scale=1.0)
        if args.loss == "ms":
            return ms_loss_fn(e, lbl, group_ids=grp)
        return pa_head(e, lbl, margin_scale=1.0) + 0.5 * ms_loss_fn(e, lbl, group_ids=grp)

    def _step_impl(
        m_stu: Tensor,
        s_stu: Tensor,
        m_cln: Tensor,
        s_cln: Tensor,
        lbl: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
        s_tok: Optional[Tensor] = None,
        s_msk: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        x_stu = build_geom_input(m_stu, s_stu, args.in_ch)
        emb, aux = forward_frontier(args.arch, model, x_stu, training=True, s_tok=s_tok, s_msk=s_msk)

        if args.arch == "loop_trm" and "all_embs" in aux:
            loss_metric, _ = loop_deep_supervision_loss(
                aux["all_embs"], lambda e: _compute_metric(e, lbl, grp), weight_mode="linear"
            )
        else:
            loss_metric = _compute_metric(emb, lbl, grp)

        loss_aux = Tensor(0.0, dtype=dtypes.float32)
        if args.arch == "fourier_ids":
            x_cln = build_geom_input(m_cln, s_cln, args.in_ch)
            l_v5, _ = compute_v5_aux_loss(
                aux, idc_targets=idc_t, ids_targets=ids_t, ids_head=ids_head, x_clean=x_cln,
                w_idc=args.w_idc, w_ids=args.w_ids, w_recon=args.w_aux,
            )
            loss_aux = loss_aux + l_v5
        else:
            if ids_head is not None:
                l_ids, l_idc = ids_head.losses(emb, ids_t, idc_t)
                loss_aux = loss_aux + args.w_ids * l_ids + args.w_idc * l_idc
            if args.arch == "loop_trm" and "halt_probs" in aux and args.w_aux > 0:
                loss_aux = loss_aux + args.w_aux * 0.05 * act_ponder_loss(aux["halt_probs"])
            elif args.arch == "deq_flow" and args.w_aux > 0:
                x_cln = build_geom_input(m_cln, s_cln, args.in_ch)
                out_cln = model(x_cln, training=False)
                deq_l = compute_deq_flow_loss(model, aux, out_clean=out_cln, w_flow=args.w_aux, w_res=0.05, w_amb=0.05)
                loss_aux = loss_aux + (deq_l["total"] if isinstance(deq_l, dict) else deq_l)
            elif args.arch == "hopfield" and args.w_aux > 0:
                loss_aux = loss_aux + args.w_aux * model.diversity_loss(aux)
            elif args.arch == "capsule_slots" and args.w_aux > 0:
                cap_l = slot_compactness_and_coverage_loss(
                    aux["slot_masks"], aux["dustbin_mask"], aux["slot_poses"], aux["slot_ids"]
                )
                loss_aux = loss_aux + args.w_aux * (cap_l["total"] if isinstance(cap_l, dict) else cap_l)

        sim_m = emb @ emb.T
        bsz = float(emb.shape[0])
        mean_cos = (sim_m.sum() - bsz) / max(1.0, bsz * (bsz - 1.0))

        loss = loss_metric + loss_aux
        opt.zero_grad()
        loss.backward()
        sched = opt.schedule_step()
        bn_upds = get_bn_updates(model)

        ema_assigns = []
        if ema_model is not None:
            for ps, pe in zip(src_all_params, ema_all_params):
                if id(pe) in ema_buf_ids:
                    ema_assigns.append(pe.assign(ps.detach()))
                else:
                    ema_assigns.append(pe.assign(pe * ema_d_buf + ps.detach() * (1.0 - ema_d_buf)))

        Tensor.realize(loss, loss_metric, loss_aux, mean_cos, *sched, *bn_upds, *ema_assigns)
        return loss, loss_metric, loss_aux, mean_cos

    if args.arch == "vec_stroke":
        def _train_vec(m_s, s_s, m_c, s_c, lbl, grp, ids_t, idc_t, st, sm):
            return _step_impl(m_s, s_s, m_c, s_c, lbl, grp, ids_t, idc_t, st, sm)
        train_step = TinyJit(_train_vec) if not args.no_jit else _train_vec
    else:
        train_step = TinyJit(_step_impl) if not args.no_jit else _step_impl

    eval_target = ema_model if ema_model is not None else model
    loader = (
        StrokePrefetchPKLoader(ds, args.P, args.K, args.steps_per_epoch, args.max_strokes, args.aug_mode, args.seed)
        if args.arch == "vec_stroke"
        else PrefetchPKLoader(ds, args.P, args.K, args.steps_per_epoch, dual_view=need_dual, aug_mode=args.aug_mode, seed=args.seed)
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
                m_sc = min(1.0, float(ep - 1) / max(1.0, float(args.epochs - 1)))
            elif ep <= args.margin_warmup_epochs:
                m_sc = 0.0
            else:
                ramp_eps = min(4.0, max(2.0, float(args.epochs - args.margin_warmup_epochs) * 0.5))
                m_sc = min(1.0, float(ep - args.margin_warmup_epochs) / ramp_eps)
            arc_head.m_scale.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()
        else:
            m_sc = 1.0

        with Context(TRAINING=1):
            for batch in loader.iter_epoch(ep):
                if global_step < warmup_steps:
                    lr_cur = args.lr * float(global_step + 1) / max(1, warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                set_opt_lr(opt, lr_cur)

                d_eff = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                ema_d_buf.assign(Tensor([d_eff], dtype=dtypes.float32)).realize()

                if args.arch == "vec_stroke":
                    m_stu, s_stu, m_cln, s_cln, lbl, _bk, grp, ids_t, idc_t, st, sm = batch
                    t_mc = Tensor(m_stu)
                    t_sc = Tensor(s_stu)
                    l_tot, l_met, l_aux, m_cos = train_step(
                        Tensor(m_stu), Tensor(s_stu), t_mc, t_sc,
                        Tensor(lbl, dtype=dtypes.int32), Tensor(grp, dtype=dtypes.int32),
                        Tensor(ids_t), Tensor(idc_t, dtype=dtypes.int32),
                        Tensor(st, dtype=dtypes.float32), Tensor(sm, dtype=dtypes.float32),
                    )
                else:
                    m_stu, s_stu, m_cln, s_cln, lbl, _bk, grp, ids_t, idc_t = batch
                    t_mc = Tensor(m_cln) if m_cln is not None else Tensor(m_stu)
                    t_sc = Tensor(s_cln) if s_cln is not None else Tensor(s_stu)
                    l_tot, l_met, l_aux, m_cos = train_step(
                        Tensor(m_stu), Tensor(s_stu), t_mc, t_sc,
                        Tensor(lbl, dtype=dtypes.int32), Tensor(grp, dtype=dtypes.int32),
                        Tensor(ids_t), Tensor(idc_t, dtype=dtypes.int32),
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
            "epoch": ep, "lr": lr_cur, "loss": acc_loss / max(1, n_steps),
            "metric": acc_m / max(1, n_steps), "aux": acc_a / max(1, n_steps),
            "mean_cos": acc_cos / max(1, n_steps), "sec": dt, "img_s": ips,
        }
        msg = f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} m={m_sc:.2f} | loss={row['loss']:.3f} (met={row['metric']:.3f} aux={row['aux']:.3f} mean_cos={row['mean_cos']:.3f}) | {dt:.1f}s ({ips:.0f} img/s)"

        if (not args.use_all_train) and (not args.skip_official_eval) and (ep == 2 or ep % args.eval_every == 0 or ep == args.epochs):
            t_ev = time.time()
            g_emb, _, _ = encode_batched(args.arch, eval_target, ds.mask64_bits[ds.train_idx], ds.skel64_bits[ds.train_idx], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, max_strokes=args.max_strokes)
            q_emb, _, _ = encode_batched(args.arch, eval_target, ds.mask64_bits[val_sub_in_train], ds.skel64_bits[val_sub_in_train], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, max_strokes=args.max_strokes)
            res = eval_retrieval_headword_ranks(q_emb, ds.headword_cp[ds.label_id[val_sub_in_train]], g_emb, ds.headword_cp[ds.label_id[ds.train_idx]])
            row["valA_R1"], row["valA_MRR"] = res["R@1"], res["MRR"]
            msg += f" || Val-A: R@1={res['R@1']*100:.2f}% R@5={res['R@5']*100:.2f}% MRR={res['MRR']:.4f} ({time.time()-t_ev:.1f}s)"
            if res["R@1"] > best_val_r1:
                best_val_r1 = res["R@1"]
                safe_save(get_state_dict(eval_target), str(out_dir / "best_encoder.safetensors"))
                msg += " *BEST*"
        print(msg, flush=True)
        history.append(row)

        if args.skip_if_collapse and ep == 1 and row["mean_cos"] > 0.92:
            print(f"!!! EARLY STOP ({args.arch}/{args.loss}): cone collapse (mean_cos={row['mean_cos']:.4f} > 0.92)", flush=True)
            with open(out_dir / "summary.json", "w") as f:
                json.dump({"arch": args.arch, "loss": args.loss, "params": n_params, "status": "collapsed", "total_min": (time.time() - t_start) / 60.0, "metrics": {}, "history": history}, f, indent=2)
            return

    safe_save(get_state_dict(eval_target), str(out_dir / "final_encoder.safetensors"))
    best_path = out_dir / "best_encoder.safetensors"
    if not best_path.exists():
        safe_save(get_state_dict(eval_target), str(best_path))
    else:
        sd = safe_load(str(best_path))
        for k, v in get_state_dict(eval_target).items():
            if k in sd:
                v.assign(sd[k].to(v.device)).realize()

    summary: Dict[str, Any] = {
        "arch": args.arch, "loss": args.loss, "in_ch": args.in_ch, "params": n_params,
        "status": "ok", "total_min": (time.time() - t_start) / 60.0, "metrics": {}, "history": history,
    }

    if not args.skip_official_eval:
        n_base = ds.n_base_codh
        ev = np.load(args.eval_npz, allow_pickle=False)
        g_cps, g_books = ds.raw_cp[:n_base], ds.book_id[:n_base]
        want_tok = args.save_eval_tokens or (args.arch == "vec_stroke")
        print(f"\n=== Official EpiBench Eval ({n_base:,} Base CODH Gallery) ===", flush=True)

        g_emb, g_tok, g_msk = encode_batched(args.arch, eval_target, ds.mask64_bits[:n_base], ds.skel64_bits[:n_base], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, max_strokes=args.max_strokes, return_tokens=want_tok)
        cb_emb, cb_tok, cb_msk = encode_batched(args.arch, eval_target, ev["cb_mask64_bits"], ev["cb_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, max_strokes=args.max_strokes, return_tokens=want_tok)
        pd_emb, pd_tok, pd_msk = encode_batched(args.arch, eval_target, ev["pd_mask64_bits"], ev["pd_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, max_strokes=args.max_strokes, return_tokens=want_tok)

        for name, q_e, q_c, csls, eb in (
            ("CB600_raw", cb_emb, ev["cb_cp"], False, False),
            ("CB600_CSLS_EB", cb_emb, ev["cb_cp"], True, True),
            ("PD300_raw", pd_emb, ev["pd_cp"], False, False),
            ("PD300_CSLS_EB", pd_emb, ev["pd_cp"], True, True),
        ):
            r = eval_retrieval_headword_ranks(q_e, q_c, g_emb, g_cps, g_books, use_csls=csls, use_eb_consensus=eb)
            summary["metrics"][name] = {k: r[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
            print(f"  {name:<26s} | R@1={r['R@1']*100:5.2f}% | R@5={r['R@5']*100:5.2f}% | MRR={r['MRR']:.4f}", flush=True)

        # Stage-2 Stroke MaxSim reranking for vec_stroke
        if args.arch == "vec_stroke" and g_tok is not None and g_msk is not None:
            for split, qe, qt, qm, qc in (("CB600", cb_emb, cb_tok, cb_msk, ev["cb_cp"]), ("PD300", pd_emb, pd_tok, pd_msk, ev["pd_cp"])):
                rr = eval_stroke_maxsim_rerank(qe, qt, qm, qc, g_emb, g_tok, g_msk, g_cps, top_k=args.rerank_topk, w_stroke=args.rerank_w)
                key = f"{split}_stage2_stroke_maxsim"
                summary["metrics"][key] = {k: rr[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
                print(f"  {key:<26s} | R@1={rr['R@1']*100:5.2f}% | R@5={rr['R@5']*100:5.2f}% | MRR={rr['MRR']:.4f}", flush=True)

        # Test-time scaling (T in {2, 4, 6, 8}) for loop_trm
        if args.arch == "loop_trm":
            for t_val in [int(x.strip()) for x in args.tts_loops.split(",") if x.strip()]:
                gt, _, _ = encode_batched(args.arch, eval_target, ds.mask64_bits[:n_base], ds.skel64_bits[:n_base], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, n_loops_override=t_val)
                ct, _, _ = encode_batched(args.arch, eval_target, ev["cb_mask64_bits"], ev["cb_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, n_loops_override=t_val)
                pt, _, _ = encode_batched(args.arch, eval_target, ev["pd_mask64_bits"], ev["pd_skel64_bits"], args.in_ch, args.emb_dim, args.eval_batch_size, not args.no_jit, n_loops_override=t_val)
                for split, qe, qc in (("CB600", ct, ev["cb_cp"]), ("PD300", pt, ev["pd_cp"])):
                    rt = eval_retrieval_headword_ranks(qe, qc, gt, g_cps, g_books, use_csls=True, use_eb_consensus=True)
                    key = f"{split}_TTS_T{t_val}"
                    summary["metrics"][key] = {k: rt[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
                    print(f"  {key:<26s} | R@1={rt['R@1']*100:5.2f}% | R@5={rt['R@5']*100:5.2f}% | MRR={rt['MRR']:.4f}", flush=True)

        if args.save_embeddings:
            save_dict = {"g_emb": g_emb.astype(np.float16), "cb_raw": cb_emb.astype(np.float16), "pd_raw": pd_emb.astype(np.float16)}
            if want_tok and g_tok is not None:
                save_dict["g_tok"] = g_tok.astype(np.float16)
                save_dict["cb_tok"] = cb_tok.astype(np.float16)
                save_dict["pd_tok"] = pd_tok.astype(np.float16)
                if g_msk is not None:
                    save_dict["g_msk"] = g_msk.astype(np.float16)
                    save_dict["cb_msk"] = cb_msk.astype(np.float16)
                    save_dict["pd_msk"] = pd_msk.astype(np.float16)
            np.savez_compressed(out_dir / "embeddings_fp16.npz", **save_dict)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== FINISHED {args.arch}/{args.loss} in {(time.time() - t_start)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
