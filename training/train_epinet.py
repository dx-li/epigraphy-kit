#!/usr/bin/env python3
"""Benchmax tinygrad 0.14+ training & evaluation driver for EpiNet (<1.8M params).

Features:
  - DEV=CUDA + @TinyJit + JITBEAM=2 (static shapes, in-place LR & EMA updates)
  - GPU-native 4-ch (v2 exact) or 6-ch (v3 optional) geometric input
  - Architectures: convnextv2_micro | repvgg_tiny | resnet_coordatt | starnet_s050
  - Neck pool modes: quad (v2 exact) | pyramid (1x1+2x2+1x3+3x1) | pyramid_gem (true GeM p=3.0)
  - Sub-Center ArcFace (K=2 default, dynamic long-tail margin) + MRL (64/128-d)
  - CJKVI IDS multi-label ASL + 12-class IDC layout CE (zero inference cost)
  - Cross-Book PK SupCon (2x cross-book positive weight + image_group_id alias mask + optional memory queue)
  - Clean-to-Degraded EMA Teacher Alignment (--w-ema) + optional offline teacher KD (--teacher-emb-npz / --w-kd)
  - Split AdamW param groups (decay vs no-decay), EMA decay warmup, direct BNNeck1d stat copy
  - Leak-free Val-A selection + full EpiBench-CrossBook-600 & PhysDeg-300 evaluation
"""

from __future__ import annotations

import os, sys
sys.setrecursionlimit(20000)
os.environ.setdefault("DEV", "CUDA")
os.environ.setdefault("PARALLEL", "0")
os.environ.setdefault("JITBEAM", "0")

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    from tinygrad import Tensor, nn, TinyJit, dtypes
    from tinygrad.helpers import Context
    from tinygrad.nn.state import get_parameters, get_state_dict, safe_save, safe_load
    from epinet_models import (
        AuxiliaryIDSHead,
        EpiNetEncoder,
        SubCenterArcFaceHead,
        build_4ch_geometric_input,
        build_6ch_geometric_input,
        cross_book_supcon_loss,
        ema_cosine_distill_loss,
        l2_norm,
        rkd_kl_distill_loss,
    )
    _HAS_TINYGRAD = True
except ImportError:  # pragma: no cover - allows pure-NumPy unit tests without tinygrad
    Tensor = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TinyJit = None  # type: ignore[assignment]
    dtypes = None  # type: ignore[assignment]
    Context = None  # type: ignore[assignment]
    _HAS_TINYGRAD = False

from epinet_data import EpiBenchDataset, PrefetchPKLoader, augment_batch_np
from epinet_eval import (
    apply_alpha_qe,
    dequantize_int8_l2,
    eval_retrieval_headword_ranks,
    make_tta_views,
    quantize_int8_absmax,
)


# ---------------------------------------------------------------------------
# Pure-NumPy EpiNet v3 training helpers (unit-testable without tinygrad)
# ---------------------------------------------------------------------------
def should_decay_param(name: str, shape: Tuple[int, ...]) -> bool:
    """Return True if parameter belongs in the AdamW weight-decay group.

    Excludes:
      - 0D / 1D tensors (biases, GroupNorm affine weights/biases)
      - Named norm/bias/GRN/arc_head.weight parameters (including LayerNorm2d `(1, C, 1, 1)`)
      - Any tensor with <= 1 non-singleton dimension (e.g. `(1, C)` BNNeck1d affine)
    """
    if len(shape) < 2:
        return False
    lname = name.lower()
    if lname == "arc_head.weight" or lname.endswith(".arc_head.weight"):
        return False
    if lname == "bias" or lname.endswith(".bias"):
        return False
    if any(
        tok in lname
        for tok in ("norm", ".grn.", "gamma", "beta", ".bn.", ".gn.", ".ln.", "stem_n", "final_norm")
    ):
        return False
    if sum(1 for d in shape if d > 1) <= 1:
        return False
    return True


def split_adamw_param_groups(named_params: List[Tuple[str, object]]) -> Tuple[List[object], List[object]]:
    """Split `(name, param)` pairs into `(decay_params, nodecay_params)`."""
    decay: List[object] = []
    nodecay: List[object] = []
    for name, param in named_params:
        if should_decay_param(name, tuple(param.shape)):
            decay.append(param)
        else:
            nodecay.append(param)
    return decay, nodecay


def compute_ema_decay(target_decay: float, step: int) -> float:
    """EMA decay warmup: min(target_decay, (1 + t) / (10 + t))."""
    t = max(0, int(step))
    return min(float(target_decay), (1.0 + t) / (10.0 + t))


def compute_margin_scale(epoch: int, margin_warmup_epochs: int, total_epochs: int) -> float:
    """Proportional CosFace margin ramp: 0.0 during warmup, linear over max(1, int(epochs * 0.16))."""
    if epoch <= margin_warmup_epochs:
        return 0.0
    ramp = max(1, int(total_epochs * 0.16))
    return min(1.0, float(epoch - margin_warmup_epochs) / float(ramp))


class EmbeddingQueue:
    """Fixed-capacity ring buffer of detached embeddings for cross-batch SupCon hard negatives."""

    def __init__(self, capacity: int, dim: int):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.emb = np.zeros((self.capacity, self.dim), dtype=np.float32)
        self.labels = np.full((self.capacity,), -1, dtype=np.int32)
        self.books = np.full((self.capacity,), -1, dtype=np.int32)
        self.groups = np.full((self.capacity,), -1, dtype=np.int32)
        self.ptr = 0
        self.filled = 0

    def enqueue(
        self,
        emb: np.ndarray,
        labels: np.ndarray,
        books: np.ndarray,
        groups: np.ndarray,
    ) -> None:
        n = int(emb.shape[0])
        if n == 0 or self.capacity == 0:
            return
        if n >= self.capacity:
            self.emb[:] = emb[-self.capacity :].astype(np.float32, copy=False)
            self.labels[:] = labels[-self.capacity :].astype(np.int32, copy=False)
            self.books[:] = books[-self.capacity :].astype(np.int32, copy=False)
            self.groups[:] = groups[-self.capacity :].astype(np.int32, copy=False)
            self.ptr = 0
            self.filled = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.emb[self.ptr : end] = emb
            self.labels[self.ptr : end] = labels
            self.books[self.ptr : end] = books
            self.groups[self.ptr : end] = groups
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.emb[self.ptr :] = emb[:first]
            self.labels[self.ptr :] = labels[:first]
            self.books[self.ptr :] = books[:first]
            self.groups[self.ptr :] = groups[:first]
            self.emb[:rem] = emb[first:]
            self.labels[:rem] = labels[first:]
            self.books[:rem] = books[first:]
            self.groups[:rem] = groups[first:]
        self.ptr = end % self.capacity
        self.filled = min(self.capacity, self.filled + n)


def _iter_epoch_with_indices(
    ds: EpiBenchDataset,
    P: int,
    K: int,
    steps_per_epoch: int,
    dual_view: bool,
    aug_mode: str,
    seed: int,
    epoch: int,
):
    """Yield `(m_stu, s_stu, m_cln, s_cln, lbl, bk, grp, ids_t, idc_t, idx)` for offline KD."""
    rng = np.random.default_rng(seed + epoch * 1009)
    for _ in range(steps_per_epoch):
        idx = ds.sample_pk_indices(P, K, rng)
        m_raw, s_raw = ds.unpack_batch(idx)
        m_stu, s_stu = augment_batch_np(m_raw, s_raw, rng, mode=aug_mode)
        lbl = ds.label_id[idx]
        bk = ds.book_id[idx]
        grp = ds.image_group_id[idx]
        ids_t = ds.ids_mat[lbl]
        idc_t = ds.idc_op[lbl]
        if dual_view:
            m_cln, s_cln = augment_batch_np(m_raw, s_raw, rng, mode="clean")
        else:
            m_cln, s_cln = None, None
        yield (
            m_stu[:, None],
            s_stu[:, None],
            m_cln[:, None] if m_cln is not None else None,
            s_cln[:, None] if s_cln is not None else None,
            lbl,
            bk,
            grp,
            ids_t,
            idc_t,
            idx,
        )


def load_teacher_embeddings(npz_path: str) -> np.ndarray:
    """Load offline teacher embeddings `(N, D_t)` float32 from an `.npz` file."""
    d = np.load(npz_path, allow_pickle=False)
    for key in ("emb", "train_emb", "g_emb"):
        if key in d.files:
            arr = d[key].astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / (norms + 1e-8)
    raise KeyError(f"No teacher embedding key found in {npz_path} (tried emb/train_emb/g_emb; got {d.files})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-npz", default="/content/epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default="/content/epibench_eval64.npz")
    p.add_argument("--out-dir", default="/content/run_out")
    p.add_argument("--arch", default="convnextv2_micro", choices=["convnextv2_micro", "repvgg_tiny", "resnet_coordatt", "starnet_s050"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--steps-per-epoch", type=int, default=750)
    p.add_argument("--P", type=int, default=32)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--arc-k", type=int, default=2)
    p.add_argument("--arc-scale", type=float, default=28.0)
    p.add_argument("--arc-m-min", type=float, default=0.18)
    p.add_argument("--arc-m-max", type=float, default=0.32)
    p.add_argument("--margin-warmup-epochs", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.01)
    p.add_argument("--w-supcon", type=float, default=0.40)
    p.add_argument("--supcon-queue", type=int, default=0, help="Detached cross-batch SupCon negative queue size (0 disables)")
    p.add_argument(
        "--w-ids",
        type=float,
        default=0.035,
        help="Weight for unscaled IDS ASL loss (0.035 == legacy v2 0.35*0.10; try 0.15-0.30 for stronger radical supervision)",
    )
    p.add_argument("--w-idc", type=float, default=0.10)
    p.add_argument("--w-ema", type=float, default=0.0, help="Clean-to-degraded EMA cosine distillation weight (>0 enables dual_view)")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--teacher-emb-npz", default=None, help="Optional offline teacher embeddings .npz (emb/train_emb/g_emb)")
    p.add_argument("--w-kd", type=float, default=0.0, help="Offline teacher distillation weight (cosine + RKD-KL)")
    p.add_argument("--kd-rkd-weight", type=float, default=0.5, help="Relative weight of RKD-KL vs cosine loss in offline KD")
    p.add_argument("--pool-mode", default="quad", choices=["quad", "pyramid", "pyramid_gem"])
    p.add_argument("--gem-p", type=float, default=3.0)
    p.add_argument("--in-ch", type=int, default=None, choices=[2, 4, 6], help="Override input channels (2, 4, or 6); defaults to 4 if --use-4ch else 2")
    p.add_argument("--sdf-steps", type=int, nargs=2, default=None, metavar=("BG", "FG"), help="Optional override for L_inf chamfer SDF steps")
    p.add_argument("--use-mrl", action="store_true", default=True)
    p.add_argument("--no-mrl", dest="use_mrl", action="store_false")
    p.add_argument("--use-ema", action="store_true", default=True)
    p.add_argument("--no-ema", dest="use_ema", action="store_false")
    p.add_argument("--use-4ch", action="store_true", default=True)
    p.add_argument("--no-4ch", dest="use_4ch", action="store_false")
    p.add_argument("--aug-mode", default="student", choices=["student", "clean"])
    p.add_argument("--use-all-train", action="store_true", default=False)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-embeddings", action="store_true", default=True)
    return p.parse_args()


def _make_input_builder(in_ch: int, sdf_steps: Optional[Tuple[int, int]] = None):
    if in_ch == 6:
        return lambda m_t, s_t: build_6ch_geometric_input(m_t, s_t, sdf_steps=sdf_steps or (6, 4))
    if in_ch == 4:
        return lambda m_t, s_t: build_4ch_geometric_input(m_t, s_t, sdf_steps=sdf_steps)
    return lambda m_t, s_t: m_t.cat(s_t, dim=1)


def encode_batched(
    model: EpiNetEncoder,
    masks_bits: np.ndarray,
    skels_bits: np.ndarray,
    use_4ch: bool,
    batch_size: int = 256,
    jit_fn=None,
    in_ch: Optional[int] = None,
    sdf_steps: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Fast static-shape batched inference for bit-packed (N, 512) masks & skels."""
    n = len(masks_bits)
    out = np.empty((n, model.emb_dim), dtype=np.float32)

    if jit_fn is None:
        eff_in_ch = in_ch if in_ch is not None else (4 if use_4ch else 2)
        build_in = _make_input_builder(eff_in_ch, sdf_steps=sdf_steps)

        @TinyJit
        def _fwd(m_t: Tensor, s_t: Tensor) -> Tensor:
            x = build_in(m_t, s_t)
            return model(x).realize()
        jit_fn = _fwd

    with Context(TRAINING=0):
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            cur = i1 - i0
            m = np.unpackbits(masks_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            s = np.unpackbits(skels_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
            if cur < batch_size:
                # Pad to static batch_size for @TinyJit!
                m_pad = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                s_pad = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                m_pad[:cur] = m
                s_pad[:cur] = s
                emb = jit_fn(Tensor(m_pad), Tensor(s_pad)).numpy()[:cur]
            else:
                emb = jit_fn(Tensor(m), Tensor(s)).numpy()
            out[i0:i1] = emb
    return out


def encode_float_batched(
    model: EpiNetEncoder,
    masks: np.ndarray,
    skels: np.ndarray,
    use_4ch: bool,
    batch_size: int = 256,
    jit_fn=None,
) -> np.ndarray:
    n = len(masks)
    out = np.empty((n, model.emb_dim), dtype=np.float32)
    with Context(TRAINING=0):
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            cur = i1 - i0
            m = masks[i0:i1, None]
            s = skels[i0:i1, None]
            if cur < batch_size:
                m_pad = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                s_pad = np.zeros((batch_size, 1, 64, 64), dtype=np.float32)
                m_pad[:cur] = m
                s_pad[:cur] = s
                emb = jit_fn(Tensor(m_pad), Tensor(s_pad)).numpy()[:cur]
            else:
                emb = jit_fn(Tensor(m), Tensor(s)).numpy()
            out[i0:i1] = emb
    return out


def copy_params(src_params: List[Tensor], dst_params: List[Tensor]) -> None:
    for ps, pd in zip(src_params, dst_params):
        pd.assign(ps.detach()).realize()


def main() -> None:
    args = parse_args()
    if not _HAS_TINYGRAD:
        raise RuntimeError("tinygrad is required to run train_epinet.py")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)

    in_ch = args.in_ch if args.in_ch is not None else (4 if args.use_4ch else 2)
    sdf_steps = tuple(args.sdf_steps) if args.sdf_steps is not None else None
    build_input = _make_input_builder(in_ch, sdf_steps=sdf_steps)
    use_ema_distill = args.w_ema > 0.0
    if use_ema_distill and not args.use_ema:
        raise ValueError("--w-ema > 0 requires --use-ema to be enabled")

    use_kd = bool(args.teacher_emb_npz) and args.w_kd > 0.0
    teacher_embs: Optional[np.ndarray] = None
    if use_kd:
        teacher_embs = load_teacher_embeddings(args.teacher_emb_npz)
        print(f"Loaded offline teacher embeddings: {teacher_embs.shape} from {args.teacher_emb_npz}", flush=True)

    t_start = time.time()
    print(
        f"=== EpiNet Benchmax | arch={args.arch} | in_ch={in_ch} | pool={args.pool_mode} "
        f"| MRL={args.use_mrl} | EMA={args.use_ema} (w_ema={args.w_ema}) | KD={use_kd} (w_kd={args.w_kd}) "
        f"| sc_queue={args.supcon_queue} | ls={args.label_smoothing} | all_train={args.use_all_train} ===",
        flush=True,
    )
    ds = EpiBenchDataset(args.train_npz, use_all_train=args.use_all_train)
    if teacher_embs is not None and len(teacher_embs) != len(ds.label_id):
        raise ValueError(
            f"Teacher embeddings rows ({len(teacher_embs)}) must match dataset size ({len(ds.label_id)})"
        )
    print(f"Dataset loaded: train={len(ds.train_idx)}, val={len(ds.val_idx)}, classes={ds.num_classes}, IDS={ds.ids_num_comp}", flush=True)

    model = EpiNetEncoder(
        arch=args.arch,
        in_ch=in_ch,
        emb_dim=args.emb_dim,
        pool_mode=args.pool_mode,
        gem_p=args.gem_p,
    )
    n_params = model.param_count()
    print(f"Model {args.arch}: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16, {n_params / 1e6:.2f} MB int8)", flush=True)

    ema_model: Optional[EpiNetEncoder] = None
    if args.use_ema:
        ema_model = EpiNetEncoder(
            arch=args.arch,
            in_ch=in_ch,
            emb_dim=args.emb_dim,
            pool_mode=args.pool_mode,
            gem_p=args.gem_p,
        )
        copy_params(get_parameters(model), get_parameters(ema_model))
        for p in get_parameters(ema_model):
            p.requires_grad = False

    dyn_margins = Tensor(ds.compute_dynamic_margins(args.arc_m_min, args.arc_m_max))
    arc_head = SubCenterArcFaceHead(
        emb_dim=args.emb_dim,
        num_classes=ds.num_classes,
        K=args.arc_k,
        scale=args.arc_scale,
        class_margins=dyn_margins,
    )
    ids_head = AuxiliaryIDSHead(emb_dim=args.emb_dim, num_ids=ds.ids_num_comp, num_idc=13)
    kd_proj = (
        nn.Linear(args.emb_dim, teacher_embs.shape[1], bias=False)
        if (teacher_embs is not None and teacher_embs.shape[1] != args.emb_dim)
        else None
    )

    # Exclude non-trainable buffers (running_mean, running_var, m_scale) from AdamW!
    arc_head.m_scale.requires_grad = False
    bn_buffer_ids = {id(model.neck.bn.running_mean), id(model.neck.bn.running_var)}
    named_opt: List[Tuple[str, Tensor]] = [
        (k, p) for k, p in get_state_dict(model).items() if id(p) not in bn_buffer_ids
    ]
    named_opt.append(("arc_head.weight", arc_head.weight))
    named_opt.extend((f"ids_head.{k}", p) for k, p in get_state_dict(ids_head).items())
    if kd_proj is not None:
        named_opt.extend((f"kd_proj.{k}", p) for k, p in get_state_dict(kd_proj).items())

    decay_params, nodecay_params = split_adamw_param_groups(named_opt)
    print(f"AdamW param groups: decay={len(decay_params)} (wd={args.wd}), no_decay={len(nodecay_params)} (wd=0.0)", flush=True)
    opt_decay = nn.optim.AdamW(decay_params, lr=args.lr, weight_decay=args.wd)
    opt_nodecay = nn.optim.AdamW(nodecay_params, lr=args.lr, weight_decay=0.0)

    model_params = get_parameters(model)
    ema_params = get_parameters(ema_model) if ema_model is not None else []
    ema_weight_pairs = [(ps, pe) for ps, pe in zip(model_params, ema_params) if id(ps) not in bn_buffer_ids]
    ema_bn_pairs = [(ps, pe) for ps, pe in zip(model_params, ema_params) if id(ps) in bn_buffer_ids]
    ema_d_t = Tensor([0.0], dtype=dtypes.float32)
    ema_d_t.requires_grad = False

    sc_queue = EmbeddingQueue(args.supcon_queue, args.emb_dim) if args.supcon_queue > 0 else None
    batch_size = args.P * args.K

    def _core_train_step(
        m_stu: Tensor,
        s_stu: Tensor,
        m_cln: Optional[Tensor],
        s_cln: Optional[Tensor],
        lbl: Tensor,
        bk: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
        q_emb: Optional[Tensor] = None,
        q_lbl: Optional[Tensor] = None,
        q_bk: Optional[Tensor] = None,
        q_grp: Optional[Tensor] = None,
        t_emb: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_stu = build_input(m_stu, s_stu).realize()
        if use_ema_distill and ema_model is not None and m_cln is not None and s_cln is not None:
            x_cln = build_input(m_cln, s_cln).realize()
            emb_ema_cln = ema_model(x_cln, training=False).detach().realize()
        else:
            emb_ema_cln = None

        emb = model(x_stu, training=True)

        # 1. Sub-Center CosFace (+ Matryoshka 64-d slice!) with live margin curriculum
        loss_arc = arc_head.logits_and_loss(emb, lbl, mrl_dim=None, label_smoothing=args.label_smoothing)
        if args.use_mrl:
            loss_arc_64 = arc_head.logits_and_loss(emb, lbl, mrl_dim=64, label_smoothing=args.label_smoothing)
            loss_arc = 0.65 * loss_arc + 0.35 * loss_arc_64

        # 2. Cross-Book SupCon with alias-group negative masking (+ optional detached queue!)
        if args.w_supcon > 0:
            loss_sc = cross_book_supcon_loss(
                emb, lbl, bk, grp, temp=0.07,
                queue_emb=q_emb, queue_labels=q_lbl, queue_books=q_bk, queue_groups=q_grp,
            )
            if args.use_mrl:
                q_emb64 = l2_norm(q_emb[:, :64]) if q_emb is not None else None
                loss_sc = 0.65 * loss_sc + 0.35 * cross_book_supcon_loss(
                    l2_norm(emb[:, :64]), lbl, bk, grp, temp=0.07,
                    queue_emb=q_emb64, queue_labels=q_lbl, queue_books=q_bk, queue_groups=q_grp,
                )
        else:
            loss_sc = Tensor(0.0, dtype=dtypes.float32)

        # 3. CJKVI IDS multi-label ASL (unscaled; weighted directly by --w-ids) + IDC layout CE
        if args.w_ids > 0 or args.w_idc > 0:
            loss_ids, loss_idc = ids_head.losses(emb, ids_t, idc_t)
        else:
            loss_ids, loss_idc = Tensor(0.0, dtype=dtypes.float32), Tensor(0.0, dtype=dtypes.float32)

        # 4. Clean-to-degraded EMA teacher cosine alignment (dual_view=True when w_ema > 0)
        if emb_ema_cln is not None:
            loss_ema = ema_cosine_distill_loss(emb, emb_ema_cln)
        else:
            loss_ema = Tensor(0.0, dtype=dtypes.float32)

        # 5. Optional offline teacher distillation (cosine + RKD relational KL)
        if use_kd and t_emb is not None:
            emb_kd = l2_norm(kd_proj(emb)) if kd_proj is not None else emb
            loss_kd_cos = ema_cosine_distill_loss(emb_kd, t_emb)
            loss_kd_rkd = rkd_kl_distill_loss(emb, t_emb, temp=0.07)
            loss_kd = loss_kd_cos + args.kd_rkd_weight * loss_kd_rkd
        else:
            loss_kd = Tensor(0.0, dtype=dtypes.float32)

        # Track mean pairwise cosine (isotropy health check: ~0.00-0.08 healthy, >0.85 collapsed!)
        sim_m = emb @ emb.T
        mean_cos = (sim_m.sum() - emb.shape[0]) / float(emb.shape[0] * (emb.shape[0] - 1))

        loss = (
            loss_arc
            + args.w_supcon * loss_sc
            + args.w_ids * loss_ids
            + args.w_idc * loss_idc
            + args.w_ema * loss_ema
            + args.w_kd * loss_kd
        )

        opt_decay.zero_grad()
        opt_nodecay.zero_grad()
        loss.backward()
        sched = opt_decay.schedule_step() + opt_nodecay.schedule_step()
        bn_upds = model.bn_updates()
        emb_det = emb.detach()
        Tensor.realize(loss, loss_arc, loss_sc, loss_ids, loss_ema, mean_cos, emb_det, *sched, *bn_upds)
        # Polyak EMA with warmup for weights; direct copy for BNNeck1d running stats (separate phase
        # avoids exploding tinygrad's unified_rewrite graph on large class counts!)
        if ema_model is not None:
            ema_assigns = [pe.assign(pe * ema_d_t + ps.detach() * (1.0 - ema_d_t)) for ps, pe in ema_weight_pairs]
            ema_assigns.extend(pe.assign(ps.detach()) for ps, pe in ema_bn_pairs)
            Tensor.realize(*ema_assigns)
        return loss, loss_arc, loss_sc, loss_ids, loss_ema, mean_cos, emb_det

    # Static-signature @TinyJit wrappers matching enabled optional inputs (zero recompile!)
    @TinyJit
    def train_step_basic(m_stu: Tensor, s_stu: Tensor, lbl: Tensor, bk: Tensor, grp: Tensor, ids_t: Tensor, idc_t: Tensor):
        return _core_train_step(m_stu, s_stu, None, None, lbl, bk, grp, ids_t, idc_t)

    @TinyJit
    def train_step_full(
        m_stu: Tensor,
        s_stu: Tensor,
        m_cln: Tensor,
        s_cln: Tensor,
        lbl: Tensor,
        bk: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
        q_emb: Tensor,
        q_lbl: Tensor,
        q_bk: Tensor,
        q_grp: Tensor,
        t_emb: Tensor,
    ):
        return _core_train_step(
            m_stu, s_stu,
            m_cln if use_ema_distill else None,
            s_cln if use_ema_distill else None,
            lbl, bk, grp, ids_t, idc_t,
            q_emb=q_emb if sc_queue is not None else None,
            q_lbl=q_lbl if sc_queue is not None else None,
            q_bk=q_bk if sc_queue is not None else None,
            q_grp=q_grp if sc_queue is not None else None,
            t_emb=t_emb if use_kd else None,
        )

    use_full_step = use_ema_distill or (sc_queue is not None) or use_kd
    dummy_m_cln = Tensor.zeros(batch_size, 1, 64, 64).realize()
    dummy_s_cln = Tensor.zeros(batch_size, 1, 64, 64).realize()
    dummy_q_emb = Tensor.zeros(1, args.emb_dim).realize()
    dummy_q_l = Tensor.full((1,), -1, dtype=dtypes.int32).realize()
    dummy_q_b = Tensor.full((1,), -1, dtype=dtypes.int32).realize()
    dummy_q_g = Tensor.full((1,), -1, dtype=dtypes.int32).realize()
    dummy_t_emb = Tensor.zeros(batch_size, teacher_embs.shape[1] if teacher_embs is not None else args.emb_dim).realize()

    eval_target_model = ema_model if ema_model is not None else model

    @TinyJit
    def eval_fwd(m_t: Tensor, s_t: Tensor) -> Tensor:
        x = build_input(m_t, s_t)
        return eval_target_model(x).realize()

    dual_view = use_ema_distill
    loader = PrefetchPKLoader(
        ds=ds,
        P=args.P,
        K=args.K,
        steps_per_epoch=args.steps_per_epoch,
        dual_view=dual_view,
        aug_mode=args.aug_mode,
        seed=args.seed,
    )

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = args.warmup_epochs * args.steps_per_epoch
    best_val_r1 = -1.0
    history = []

    # Pre-slice Val-A arrays (sampled 3,000 queries for fast per-epoch Val-A check; full 14,244 at end!)
    val_rng = np.random.default_rng(123)
    val_sub_local = val_rng.choice(len(ds.val_idx), size=min(3000, len(ds.val_idx)), replace=False) if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    val_sub_idx = ds.val_idx[val_sub_local] if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    # Only keep Val-A queries whose headword exists in train_idx (matches CrossBook-600 protocol)
    train_cps_set = set(ds.headword_cp[ds.label_id[ds.train_idx]].tolist())
    val_sub_in_train = np.array([i for i in val_sub_idx if int(ds.headword_cp[ds.label_id[i]]) in train_cps_set], dtype=np.int32)

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        acc_loss = acc_arc = acc_sc = acc_ids = acc_ema_d = acc_cos = 0.0
        n_steps = 0

        # Proportional margin curriculum: 0.0 during warmup -> linear ramp over max(1, int(epochs * 0.16))
        m_sc = compute_margin_scale(ep, args.margin_warmup_epochs, args.epochs)
        arc_head.m_scale.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()

        batch_iter = (
            _iter_epoch_with_indices(
                ds, args.P, args.K, args.steps_per_epoch,
                dual_view=dual_view, aug_mode=args.aug_mode, seed=args.seed, epoch=ep,
            )
            if use_kd
            else loader.iter_epoch(ep)
        )

        with Context(TRAINING=1):
            for batch in batch_iter:
                if use_kd:
                    m_stu, s_stu, m_cln, s_cln, lbl, bk, grp, ids_t, idc_t, b_idx = batch
                else:
                    m_stu, s_stu, m_cln, s_cln, lbl, bk, grp, ids_t, idc_t = batch
                    b_idx = None
                # Cosine LR with linear warmup (in-place tensor assign -> zero JIT recompile!)
                if global_step < warmup_steps:
                    lr_cur = args.lr * float(global_step + 1) / max(1, warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                opt_decay.lr.assign(Tensor([lr_cur], dtype=opt_decay.lr.dtype, device=opt_decay.lr.device)).realize()
                opt_nodecay.lr.assign(Tensor([lr_cur], dtype=opt_nodecay.lr.dtype, device=opt_nodecay.lr.device)).realize()

                if ema_model is not None:
                    ema_d_cur = compute_ema_decay(args.ema_decay, global_step)
                    ema_d_t.assign(Tensor([ema_d_cur], dtype=dtypes.float32)).realize()

                t_m_stu = Tensor(m_stu)
                t_s_stu = Tensor(s_stu)
                t_lbl = Tensor(lbl, dtype=dtypes.int32)
                t_bk = Tensor(bk, dtype=dtypes.int32)
                t_grp = Tensor(grp, dtype=dtypes.int32)
                t_ids = Tensor(ids_t)
                t_idc = Tensor(idc_t, dtype=dtypes.int32)

                if use_full_step:
                    t_m_cln = Tensor(m_cln) if (use_ema_distill and m_cln is not None) else dummy_m_cln
                    t_s_cln = Tensor(s_cln) if (use_ema_distill and s_cln is not None) else dummy_s_cln
                    t_qe = Tensor(sc_queue.emb) if sc_queue is not None else dummy_q_emb
                    t_ql = Tensor(sc_queue.labels, dtype=dtypes.int32) if sc_queue is not None else dummy_q_l
                    t_qb = Tensor(sc_queue.books, dtype=dtypes.int32) if sc_queue is not None else dummy_q_b
                    t_qg = Tensor(sc_queue.groups, dtype=dtypes.int32) if sc_queue is not None else dummy_q_g
                    t_te = Tensor(teacher_embs[b_idx]) if (use_kd and teacher_embs is not None and b_idx is not None) else dummy_t_emb
                    l_tot, l_arc, l_sc, l_ids, l_ema, m_cos, emb_det = train_step_full(
                        t_m_stu, t_s_stu, t_m_cln, t_s_cln,
                        t_lbl, t_bk, t_grp, t_ids, t_idc,
                        t_qe, t_ql, t_qb, t_qg, t_te,
                    )
                else:
                    l_tot, l_arc, l_sc, l_ids, l_ema, m_cos, emb_det = train_step_basic(
                        t_m_stu, t_s_stu, t_lbl, t_bk, t_grp, t_ids, t_idc
                    )

                if sc_queue is not None:
                    sc_queue.enqueue(emb_det.numpy(), lbl, bk, grp)

                lt = float(l_tot.numpy())
                acc_loss += lt
                acc_arc += float(l_arc.numpy())
                acc_sc += float(l_sc.numpy())
                acc_ids += float(l_ids.numpy())
                acc_ema_d += float(l_ema.numpy())
                acc_cos += float(m_cos.numpy())
                n_steps += 1
                global_step += 1
                if ep == 1 and n_steps in (1, 2, 3, 20):
                    print(
                        f"  [warmup trace] step {n_steps}: loss={lt:.3f} sc={float(l_sc.numpy()):.3f} "
                        f"ema={float(l_ema.numpy()):.3f} cos={float(m_cos.numpy()):.3f} elapsed={time.time()-t_ep:.2f}s",
                        flush=True,
                    )

        dt = time.time() - t_ep
        ips = (n_steps * args.P * args.K) / max(dt, 1e-6)
        row = {
            "epoch": ep,
            "lr": lr_cur,
            "loss": acc_loss / n_steps,
            "arc": acc_arc / n_steps,
            "supcon": acc_sc / n_steps,
            "ids": acc_ids / n_steps,
            "ema_distill": acc_ema_d / n_steps,
            "ema": acc_cos / n_steps,
            "sec": dt,
            "img_s": ips,
        }
        msg = (
            f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} m={m_sc:.2f} | loss={row['loss']:.3f} "
            f"(cosf={row['arc']:.3f} sc={row['supcon']:.3f} ids={row['ids']:.3f} ema={row['ema_distill']:.3f} mean_cos={row['ema']:.3f}) "
            f"| {dt:.1f}s ({ips:.0f} img/s)"
        )

        # Periodic Val-A evaluation (only when NOT using all-train mode)
        if (not args.use_all_train) and (ep == 2 or ep % args.eval_every == 0 or ep == args.epochs):
            t_ev = time.time()
            g_emb = encode_batched(eval_target_model, ds.mask64_bits[ds.train_idx], ds.skel64_bits[ds.train_idx], args.use_4ch, jit_fn=eval_fwd)
            q_emb = encode_batched(eval_target_model, ds.mask64_bits[val_sub_in_train], ds.skel64_bits[val_sub_in_train], args.use_4ch, jit_fn=eval_fwd)
            g_cps = ds.headword_cp[ds.label_id[ds.train_idx]]
            q_cps = ds.headword_cp[ds.label_id[val_sub_in_train]]
            res128 = eval_retrieval_headword_ranks(q_emb, q_cps, g_emb, g_cps)
            res64 = eval_retrieval_headword_ranks(q_emb[:, :64], q_cps, g_emb[:, :64], g_cps)
            row["valA_128_R1"] = res128["R@1"]
            row["valA_128_MRR"] = res128["MRR"]
            row["valA_64_R1"] = res64["R@1"]
            msg += (
                f" || Val-A 128d: R@1={res128['R@1']*100:.2f}% R@5={res128['R@5']*100:.2f}% MRR={res128['MRR']:.4f} "
                f"| 64d={res64['R@1']*100:.2f}% ({time.time()-t_ev:.1f}s)"
            )
            if res128["R@1"] > best_val_r1:
                best_val_r1 = res128["R@1"]
                safe_save(get_state_dict(eval_target_model), str(out_dir / "best_encoder.safetensors"))
                msg += " *BEST*"
        print(msg, flush=True)
        history.append(row)

    # Always save final EMA encoder
    final_ckpt = out_dir / "final_encoder.safetensors"
    safe_save(get_state_dict(eval_target_model), str(final_ckpt))
    if not (out_dir / "best_encoder.safetensors").exists():
        safe_save(get_state_dict(eval_target_model), str(out_dir / "best_encoder.safetensors"))
    else:
        # Load best Val-A checkpoint for official EpiBench eval!
        sd = safe_load(str(out_dir / "best_encoder.safetensors"))
        for k, v in get_state_dict(eval_target_model).items():
            if k in sd:
                v.assign(sd[k].to(v.device)).realize()

    # -----------------------------------------------------------------------
    # Official Strictly-Held-Out EpiBench Evaluation (Exact Base CODH 133,879 Gallery!)
    # -----------------------------------------------------------------------
    n_base = ds.n_base_codh
    print(f"\n=== Evaluating on Strictly Held-Out EpiBench ({n_base:,} Base CODH Gallery) ===", flush=True)
    ev = np.load(args.eval_npz, allow_pickle=False)
    g_all_emb = encode_batched(eval_target_model, ds.mask64_bits[:n_base], ds.skel64_bits[:n_base], args.use_4ch, jit_fn=eval_fwd)
    g_all_cps = ds.raw_cp[:n_base]
    g_all_books = ds.book_id[:n_base]

    # Int8 quantized gallery check
    g_q8, g_s8 = quantize_int8_absmax(g_all_emb[:, :128])
    g_128_i8 = dequantize_int8_l2(g_q8, g_s8)

    # CrossBook-600 raw + 5-view TTA
    cb_raw = encode_batched(eval_target_model, ev["cb_mask64_bits"], ev["cb_skel64_bits"], args.use_4ch, jit_fn=eval_fwd)
    cb_m_f = np.unpackbits(ev["cb_mask64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    cb_s_f = np.unpackbits(ev["cb_skel64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    cb_tta_list = [encode_float_batched(eval_target_model, vm, vs, args.use_4ch, jit_fn=eval_fwd) for vm, vs in make_tta_views(cb_m_f, cb_s_f)]
    cb_tta = np.mean(cb_tta_list, axis=0)
    cb_tta /= np.linalg.norm(cb_tta, axis=1, keepdims=True) + 1e-8
    cb_qe = apply_alpha_qe(cb_tta, g_all_emb, alpha=3.0, k=5)

    # PhysDeg-300 raw + tri-binarize + 5-view TTA (on BOTH raw & chrom-close!)
    pd_raw = encode_batched(eval_target_model, ev["pd_mask64_bits"], ev["pd_skel64_bits"], args.use_4ch, jit_fn=eval_fwd)
    pd_tri = encode_batched(eval_target_model, ev["pd_tri_mask64_bits"], ev["pd_tri_skel64_bits"], args.use_4ch, jit_fn=eval_fwd)
    pd_m_f = np.unpackbits(ev["pd_mask64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    pd_s_f = np.unpackbits(ev["pd_skel64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    pd_tm_f = np.unpackbits(ev["pd_tri_mask64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    pd_ts_f = np.unpackbits(ev["pd_tri_skel64_bits"], axis=1).reshape(-1, 64, 64).astype(np.float32)
    pd_tta_list = [encode_float_batched(eval_target_model, vm, vs, args.use_4ch, jit_fn=eval_fwd) for vm, vs in make_tta_views(pd_m_f, pd_s_f)]
    pd_tta_list += [encode_float_batched(eval_target_model, vm, vs, args.use_4ch, jit_fn=eval_fwd) for vm, vs in make_tta_views(pd_tm_f, pd_ts_f)]
    pd_tta = np.mean(pd_tta_list, axis=0)
    pd_tta /= np.linalg.norm(pd_tta, axis=1, keepdims=True) + 1e-8
    pd_qe = apply_alpha_qe(pd_tta, g_all_emb, alpha=3.0, k=5)

    summary = {
        "arch": args.arch,
        "in_ch": in_ch,
        "pool_mode": args.pool_mode,
        "gem_p": args.gem_p,
        "label_smoothing": args.label_smoothing,
        "w_ema": args.w_ema,
        "w_kd": args.w_kd,
        "w_ids": args.w_ids,
        "supcon_queue": args.supcon_queue,
        "params": n_params,
        "total_min": (time.time() - t_start) / 60.0,
        "metrics": {},
        "history": history,
    }
    eval_suite = [
        ("CB600_128d_raw", cb_raw, ev["cb_cp"], g_all_emb, False, False),
        ("CB600_128d_int8", cb_raw, ev["cb_cp"], g_128_i8, False, False),
        ("CB600_64d_mrl", cb_raw[:, :64], ev["cb_cp"], g_all_emb[:, :64], False, False),
        ("CB600_128d_CSLS", cb_raw, ev["cb_cp"], g_all_emb, True, False),
        ("CB600_128d_TTA", cb_tta, ev["cb_cp"], g_all_emb, False, False),
        ("CB600_128d_TTA_CSLS_EB", cb_tta, ev["cb_cp"], g_all_emb, True, True),
        ("CB600_128d_TTA_QE_CSLS_EB", cb_qe, ev["cb_cp"], g_all_emb, True, True),
        ("PD300_128d_raw", pd_raw, ev["pd_cp"], g_all_emb, False, False),
        ("PD300_128d_tri", pd_tri, ev["pd_cp"], g_all_emb, False, False),
        ("PD300_128d_TTA_raw+tri", pd_tta, ev["pd_cp"], g_all_emb, False, False),
        ("PD300_128d_TTA_CSLS_EB", pd_tta, ev["pd_cp"], g_all_emb, True, True),
        ("PD300_128d_TTA_QE_CSLS_EB", pd_qe, ev["pd_cp"], g_all_emb, True, True),
    ]
    for name, q_e, q_c, g_e, csls, eb in eval_suite:
        r = eval_retrieval_headword_ranks(q_e, q_c, g_e, g_all_cps, g_all_books, use_csls=csls, use_eb_consensus=eb)
        summary["metrics"][name] = {k: r[k] for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
        print(
            f"  {name:<26s} | R@1={r['R@1']*100:5.2f}% | R@5={r['R@5']*100:5.2f}% | "
            f"R@10={r['R@10']*100:5.2f}% | R@20={r['R@20']*100:5.2f}% | MRR={r['MRR']:.4f}",
            flush=True,
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if args.save_embeddings:
        # Save compact fp16 embeddings for multi-model diversity ensembling & EPIDX004 hybrid fusion!
        np.savez_compressed(
            out_dir / "embeddings_fp16.npz",
            g_emb=g_all_emb.astype(np.float16),
            cb_raw=cb_raw.astype(np.float16),
            cb_tta=cb_tta.astype(np.float16),
            pd_raw=pd_raw.astype(np.float16),
            pd_tri=pd_tri.astype(np.float16),
            pd_tta=pd_tta.astype(np.float16),
        )
    print(f"=== FINISHED in {(time.time() - t_start)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
