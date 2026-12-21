#!/usr/bin/env python3
"""Production-grade Colab GPU trainer for EpiFourierIDS (v5) & EpiFourierIDSLoop (v6).

Fixes every gap from the 5-epoch controlled screen (#178):
  - Full metric loss stack: SubCenterArcFace (K=2, dynamic long-tail margin, smooth ramp)
    + Cross-Book PK SupCon (+ optional MRL 64-d) + compute_v5_aux_loss (IDC CE + IDS ASL
    + Haar x_recon MSE) + optional Hopfield diversity loss for fourier_ids_loop.
  - Delayed/ramped clean-to-degraded EMA distillation (--w-ema, --ema-start-epoch 3,
    --ema-ramp-epochs 3) using a mutable 1-elem tensor (zero @TinyJit recompile, zero
    step-1 cone collapse, fixes 6-ch PD300_tri brittleness!).
  - Automatic per-epoch checkpoint/resume (--resume) via last_state.safetensors +
    last_meta.json so Colab ~2h VM reclaims never lose training progress.
  - Optional private Hugging Face auto-backup (--hf-repo, fail-soft with HF_TOKEN).
  - Unified Val-A, CB600, PD300 eval (raw + CSLS + FairEB + optional --tts-loops scaling
    eval for fourier_ids_loop) + --save-eval-tokens for EpiCrossReranker (123K Stage-2).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("DEV", "CUDA")
os.environ.setdefault("PARALLEL", "0")
os.environ.setdefault("JITBEAM", "0")
sys.setrecursionlimit(20000)

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_data import EpiBenchDataset, PrefetchPKLoader
from epinet_eval import (
    dequantize_int8_l2,
    eval_retrieval_headword_ranks,
    quantize_int8_absmax,
)

try:
    from tinygrad import Tensor, TinyJit, dtypes, nn
    from tinygrad.helpers import Context
    from tinygrad.nn.optim import OptimizerGroup
    from tinygrad.nn.state import get_parameters, get_state_dict, safe_load, safe_save
    from epinet_models import (
        AuxiliaryIDSHead,
        SubCenterArcFaceHead,
        build_4ch_geometric_input,
        build_6ch_geometric_input,
        cross_book_supcon_loss,
        ema_cosine_distill_loss,
        l2_norm,
    )
    from epinet_v5 import EpiFourierIDS, compute_v5_aux_loss

    _HAS_TINYGRAD = True
except ImportError:  # pragma: no cover
    Tensor = None  # type: ignore[assignment]
    _HAS_TINYGRAD = False


_UNUSED_PREFIXES = (
    "haar_stem.proj_",
    "haar_stem.norm_ll.",
    "haar_stem.norm_lh.",
    "haar_stem.norm_hl.",
    "haar_stem.norm_hh.",
    "bn._pending_updates",
    "global_head.bn._pending_updates",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Production trainer for EpiFourierIDS (v5) & EpiFourierIDSLoop (v6).")
    p.add_argument("--arch", default="fourier_ids", choices=["fourier_ids", "fourier_ids_loop"])
    p.add_argument("--train-npz", default="training_data/epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default="training_data/epibench_eval64.npz")
    p.add_argument("--out-dir", default="/content/runs/fourier_ids_full")
    p.add_argument("--in-ch", type=int, default=6, choices=[4, 6])
    p.add_argument("--n-loops", type=int, default=3, help="Recurrent loop count for fourier_ids_loop")
    p.add_argument("--tts-loops", default="1,2,3,4,6", help="Comma-separated test-time loop evals for fourier_ids_loop")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--steps-per-epoch", type=int, default=500)
    p.add_argument("--P", type=int, default=32)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--warmup-epochs", type=float, default=1.5)
    p.add_argument("--arc-k", type=int, default=2)
    p.add_argument("--arc-scale", type=float, default=28.0)
    p.add_argument("--arc-m-min", type=float, default=0.18)
    p.add_argument("--arc-m-max", type=float, default=0.32)
    p.add_argument("--margin-warmup-epochs", type=int, default=2)
    p.add_argument("--margin-ramp-epochs", type=int, default=0, help="0 => auto max(2, int(epochs * 0.16))")
    p.add_argument("--label-smoothing", type=float, default=0.01)
    p.add_argument("--w-supcon", type=float, default=0.35)
    p.add_argument("--w-idc", type=float, default=0.20)
    p.add_argument("--w-ids", type=float, default=0.15)
    p.add_argument("--w-recon", type=float, default=0.20)
    p.add_argument("--w-div", type=float, default=0.05, help="Hopfield diversity loss weight (fourier_ids_loop)")
    p.add_argument("--w-ema", type=float, default=0.50, help="Clean-to-degraded EMA cosine distillation weight")
    p.add_argument("--ema-start-epoch", type=int, default=3, help="Delay EMA distillation until this epoch (avoids step-1 collapse)")
    p.add_argument("--ema-ramp-epochs", type=int, default=3, help="Linear ramp epochs for w_ema from ema_start_epoch")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--use-mrl", action="store_true", default=True)
    p.add_argument("--no-mrl", dest="use_mrl", action="store_false")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--val-sample", type=int, default=3000)
    p.add_argument("--use-all-train", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False, help="Resume from out_dir/last_state.safetensors")
    p.add_argument("--save-eval-tokens", action="store_true", default=False, help="Save Stage-1 feat tokens for EpiCrossReranker")
    p.add_argument("--hf-repo", default=None, help="Optional private HF repo id for fail-soft checkpoint backup (requires HF_TOKEN)")
    p.add_argument("--hf-every", type=int, default=1, help="Upload last_state/last_meta to HF every N epochs (default: 1)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def should_decay_param(name: str, shape: Tuple[int, ...]) -> bool:
    if len(shape) < 2:
        return False
    ln = name.lower()
    if ln == "arc_head.weight" or ln.endswith(".arc_head.weight"):
        return False
    if ln == "bias" or ln.endswith(".bias"):
        return False
    if any(
        tok in ln
        for tok in ("norm", ".bn.", ".gn.", ".ln.", "gate", "gamma", "beta", "op_table", "time_emb", "loop_emb")
    ):
        return False
    if sum(1 for d in shape if d > 1) <= 1:
        return False
    return True


def compute_margin_scale(epoch: int, warmup_epochs: int, total_epochs: int, ramp_epochs: int = 0) -> float:
    if total_epochs <= 6:
        return min(1.0, float(epoch - 1) / float(max(1, total_epochs - 1)))
    if epoch <= warmup_epochs:
        return 0.0
    ramp = ramp_epochs if ramp_epochs > 0 else max(2, int(total_epochs * 0.16))
    return min(1.0, float(epoch - warmup_epochs) / float(ramp))


def compute_ema_distill_weight(epoch: int, target_w: float, start_epoch: int, ramp_epochs: int) -> float:
    if target_w <= 0.0 or epoch < start_epoch:
        return 0.0
    ramp = max(1, int(ramp_epochs))
    return float(target_w) * min(1.0, float(epoch - start_epoch + 1) / float(ramp))


def compute_ema_decay(target_decay: float, step: int) -> float:
    t = max(0, int(step))
    return min(float(target_decay), (1.0 + t) / (10.0 + t))


def _hf_backup(local_path: Path, hf_repo: Optional[str], path_in_repo: str) -> None:
    if not hf_repo or not local_path.exists():
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(f"  [hf-backup] skipped {path_in_repo}: HF_TOKEN not set", flush=True)
        return
    try:
        from huggingface_hub import HfApi

        HfApi(token=token).upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=hf_repo,
            repo_type="model",
        )
        print(f"  [hf-backup] uploaded {path_in_repo} -> {hf_repo}", flush=True)
    except Exception as e:
        print(f"  [hf-backup] WARNING failed uploading {path_in_repo}: {e}", flush=True)


def _build_model(arch: str, in_ch: int, n_loops: int) -> Any:
    if arch == "fourier_ids":
        return EpiFourierIDS(in_ch=in_ch, img_size=64, emb_dim=128, pool_mode="pyramid")
    if arch == "fourier_ids_loop":
        from epinet_v6_loop import EpiFourierIDSLoop

        return EpiFourierIDSLoop(in_ch=in_ch, img_size=64, emb_dim=128, n_loops=n_loops)
    raise ValueError(f"Unknown arch: {arch!r}")


def _collect_buffer_ids(model: Any) -> set[int]:
    ids: set[int] = set()
    if hasattr(model, "bn"):
        ids.update([id(model.bn.running_mean), id(model.bn.running_var)])
    if hasattr(model, "non_trainable_buffers"):
        for b in model.non_trainable_buffers():
            ids.add(id(b))
    return ids


def _collect_bn_ids(model: Any) -> set[int]:
    if hasattr(model, "bn"):
        return {id(model.bn.running_mean), id(model.bn.running_var)}
    return set()


def _collect_trainable_params(model: Any) -> List[Any]:
    if hasattr(model, "trainable_parameters"):
        return list(model.trainable_parameters())
    bn_ids = _collect_bn_ids(model)
    buf_ids = _collect_buffer_ids(model)
    return [p for p in get_parameters(model) if id(p) not in bn_ids and id(p) not in buf_ids]


def _extract_tokens(out: Dict[str, Any]) -> Optional[Tensor]:
    """Return compact (B, P, D) spatial tokens for EpiCrossReranker if available."""
    for key in ("feat8", "tokens", "patch_tokens", "z_tokens"):
        t = out.get(key)
        if t is not None:
            if len(t.shape) == 4:
                # (B, C, H, W) -> (B, H*W, C)
                b, c, h, w = t.shape
                return t.reshape(b, c, h * w).permute(0, 2, 1)
            return t
    return None


def main() -> None:
    args = parse_args()
    if not _HAS_TINYGRAD:
        raise RuntimeError("tinygrad is required to run train_v5_full.py")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_start = time.time()

    build_input = build_6ch_geometric_input if args.in_ch == 6 else build_4ch_geometric_input
    ds = EpiBenchDataset(args.train_npz, use_all_train=args.use_all_train)
    print(
        f"=== EpiNet v5/v6 Full | arch={args.arch} | in_ch={args.in_ch} | n_loops={args.n_loops} "
        f"| epochs={args.epochs}x{args.steps_per_epoch} | P={args.P} K={args.K} "
        f"| w_ema={args.w_ema} (start={args.ema_start_epoch}, ramp={args.ema_ramp_epochs}) "
        f"| w_sc={args.w_supcon} | mrl={args.use_mrl} | resume={args.resume} ===",
        flush=True,
    )
    print(f"Dataset: train={len(ds.train_idx)}, val={len(ds.val_idx)}, classes={ds.num_classes}, IDS={ds.ids_num_comp}", flush=True)

    model = _build_model(args.arch, args.in_ch, args.n_loops)
    ema_model = _build_model(args.arch, args.in_ch, args.n_loops)

    # IMPORTANT: capture trainable params & state_dict BEFORE first training=True forward
    # so BNNeck1d._pending_updates are never walked as parameters!
    m_trainable_list = _collect_trainable_params(model)
    m_trainable_ids = {id(p) for p in m_trainable_list}
    bn_ids = _collect_bn_ids(model)
    buf_ids = _collect_buffer_ids(model)

    m_all_params = get_parameters(model)
    e_all_params = get_parameters(ema_model)
    for ps, pe in zip(m_all_params, e_all_params):
        pe.assign(ps.detach()).realize()
        pe.requires_grad = False
    ema_weight_pairs = [(ps, pe) for ps, pe in zip(m_all_params, e_all_params) if id(ps) not in bn_ids]
    ema_bn_pairs = [(ps, pe) for ps, pe in zip(m_all_params, e_all_params) if id(ps) in bn_ids]

    n_params = sum(p.numel() for p in m_trainable_list)
    print(f"Trainable {args.arch}: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16, {n_params / 1e6:.2f} MB int8)", flush=True)
    if hasattr(model, "param_breakdown"):
        print(f"Breakdown: {model.param_breakdown()}", flush=True)

    dyn_margins = Tensor(ds.compute_dynamic_margins(args.arc_m_min, args.arc_m_max))
    arc_head = SubCenterArcFaceHead(
        emb_dim=128,
        num_classes=ds.num_classes,
        K=args.arc_k,
        scale=args.arc_scale,
        class_margins=dyn_margins,
    )
    arc_head.m_scale.requires_grad = False
    ids_head = AuxiliaryIDSHead(emb_dim=128, num_ids=ds.ids_num_comp, num_idc=13)

    # Restore full checkpoint state if --resume is set
    start_epoch = 1
    global_step = 0
    best_val_r1 = -1.0
    history: List[Dict[str, Any]] = []
    resume_sd: Optional[Dict[str, Tensor]] = None
    resume_cold_opt = False
    last_state_path = out_dir / "last_state.safetensors"
    last_meta_path = out_dir / "last_meta.json"
    if args.resume and last_state_path.exists() and last_meta_path.exists():
        meta = json.loads(last_meta_path.read_text())
        resume_sd = safe_load(str(last_state_path))
        for k, v in get_state_dict(model).items():
            fk = f"model.{k}"
            if fk in resume_sd:
                v.assign(resume_sd[fk].to(v.device)).realize()
        for k, v in get_state_dict(ema_model).items():
            fk = f"ema.{k}"
            if fk in resume_sd:
                v.assign(resume_sd[fk].to(v.device)).realize()
        if "arc_head.weight" in resume_sd:
            arc_head.weight.assign(resume_sd["arc_head.weight"].to(arc_head.weight.device)).realize()
        for k, v in get_state_dict(ids_head).items():
            fk = f"ids_head.{k}"
            if fk in resume_sd:
                v.assign(resume_sd[fk].to(v.device)).realize()
        start_epoch = int(meta["epoch"]) + 1
        global_step = int(meta["global_step"])
        best_val_r1 = float(meta["best_val_r1"])
        history = list(meta.get("history", []))
        print(f"Resumed from epoch {start_epoch - 1} (global_step={global_step}, best_val_r1={best_val_r1:.4f})", flush=True)

    # Build AdamW param groups (decay vs no_decay), strictly excluding unused buffers
    named_opt: List[Tuple[str, Tensor]] = [
        (k, v)
        for k, v in get_state_dict(model).items()
        if id(v) in m_trainable_ids
        and id(v) not in bn_ids
        and id(v) not in buf_ids
        and not k.startswith(_UNUSED_PREFIXES)
    ]
    named_opt.append(("arc_head.weight", arc_head.weight))
    named_opt.extend((f"ids_head.{k}", v) for k, v in get_state_dict(ids_head).items())

    decay_params: List[Tensor] = []
    nodecay_params: List[Tensor] = []
    for name, param in named_opt:
        if should_decay_param(name, tuple(param.shape)):
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    print(f"AdamW param groups: decay={len(decay_params)} (wd={args.wd}), no_decay={len(nodecay_params)} (wd=0.0)", flush=True)
    opt_decay = nn.optim.AdamW(decay_params, lr=args.lr, weight_decay=args.wd)
    opt_nodecay = nn.optim.AdamW(nodecay_params, lr=args.lr, weight_decay=0.0)
    opt = OptimizerGroup(opt_decay, opt_nodecay)

    # Strictly backward-compatible AdamW m/v/b1_t/b2_t restore
    if resume_sd is not None:
        has_opt = all(
            f"opt.{tag}.{nm}" in resume_sd
            for tag in ("decay", "nodecay")
            for nm in ("b1_t", "b2_t")
        )
        if has_opt:
            restored_m = restored_v = 0
            for tag, o in (("decay", opt_decay), ("nodecay", opt_nodecay)):
                o.b1_t.assign(resume_sd[f"opt.{tag}.b1_t"].to(o.b1_t.device)).realize()
                o.b2_t.assign(resume_sd[f"opt.{tag}.b2_t"].to(o.b2_t.device)).realize()
                for i, t in enumerate(o.m):
                    fk = f"opt.{tag}.m.{i}"
                    if fk in resume_sd and tuple(resume_sd[fk].shape) == tuple(t.shape):
                        t.assign(resume_sd[fk].to(t.device)).realize()
                        restored_m += 1
                for i, t in enumerate(o.v):
                    fk = f"opt.{tag}.v.{i}"
                    if fk in resume_sd and tuple(resume_sd[fk].shape) == tuple(t.shape):
                        t.assign(resume_sd[fk].to(t.device)).realize()
                        restored_v += 1
            print(
                f"Restored AdamW moments: m={restored_m}, v={restored_v} "
                f"(decay b1_t={float(opt_decay.b1_t.numpy().item()):.4e})",
                flush=True,
            )
        else:
            resume_cold_opt = True
            print(
                "No opt.* keys in checkpoint: applying gentle linear LR re-warmup "
                "(0.15x -> 1.0x over first 250 steps of resumed epoch)",
                flush=True,
            )
        resume_sd = None

    ema_d_t = Tensor([0.0], dtype=dtypes.float32)
    ema_d_t.requires_grad = False
    w_ema_t = Tensor(0.0, dtype=dtypes.float32)
    w_ema_t.requires_grad = False

    @TinyJit
    def train_step(
        m_stu: Tensor,
        s_stu: Tensor,
        m_cln: Tensor,
        s_cln: Tensor,
        lbl: Tensor,
        bk: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_stu = build_input(m_stu, s_stu).realize()
        x_cln = build_input(m_cln, s_cln).realize()
        emb_ema_cln = (
            ema_model(x_cln, training=False)["global_emb"].detach().realize()
            if args.w_ema > 0.0
            else None
        )

        out = model(x_stu, training=True)
        emb = out["global_emb"]

        # 1. Sub-Center CosFace (+ optional MRL 64-d)
        loss_arc = arc_head.logits_and_loss(emb, lbl, mrl_dim=None, label_smoothing=args.label_smoothing)
        if args.use_mrl:
            loss_arc = 0.65 * loss_arc + 0.35 * arc_head.logits_and_loss(
                emb, lbl, mrl_dim=64, label_smoothing=args.label_smoothing
            )

        # 2. Cross-Book PK SupCon (+ optional MRL 64-d)
        if args.w_supcon > 0.0:
            loss_sc = cross_book_supcon_loss(emb, lbl, bk, grp, temp=0.07)
            if args.use_mrl:
                loss_sc = 0.65 * loss_sc + 0.35 * cross_book_supcon_loss(
                    l2_norm(emb[:, :64]), lbl, bk, grp, temp=0.07
                )
        else:
            loss_sc = Tensor(0.0, dtype=dtypes.float32)

        # 3. Auxiliary losses (IDC CE + IDS ASL + Haar x_recon MSE + optional Hopfield diversity)
        loss_aux, _ = compute_v5_aux_loss(
            out,
            idc_targets=idc_t,
            ids_targets=ids_t,
            ids_head=ids_head,
            x_clean=x_cln,
            w_idc=args.w_idc,
            w_ids=args.w_ids,
            w_recon=args.w_recon,
        )
        if args.w_div > 0.0 and "hopfield_div" in out and out["hopfield_div"] is not None:
            loss_aux = loss_aux + args.w_div * out["hopfield_div"]
        elif args.w_div > 0.0 and hasattr(model, "diversity_loss"):
            div_l = model.diversity_loss(out)
            if div_l is not None:
                loss_aux = loss_aux + args.w_div * div_l

        # 4. Delayed/ramped clean-to-degraded EMA cosine alignment (zero step-1 collapse!)
        if emb_ema_cln is not None:
            loss_ema = ema_cosine_distill_loss(emb, emb_ema_cln)
        else:
            loss_ema = Tensor(0.0, dtype=dtypes.float32)

        sim_m = emb @ emb.T
        mean_cos = (sim_m.sum() - emb.shape[0]) / float(emb.shape[0] * (emb.shape[0] - 1))

        loss = loss_arc + args.w_supcon * loss_sc + loss_aux + w_ema_t * loss_ema

        opt.zero_grad()
        loss.backward()
        sched = opt.schedule_step()
        bn_upds = model.bn_updates() if hasattr(model, "bn_updates") else []
        Tensor.realize(loss, loss_arc, loss_sc, loss_aux, loss_ema, mean_cos, *sched, *bn_upds)

        ema_assigns = [pe.assign(pe * ema_d_t + ps.detach() * (1.0 - ema_d_t)) for ps, pe in ema_weight_pairs]
        ema_assigns.extend(pe.assign(ps.detach()) for ps, pe in ema_bn_pairs)
        Tensor.realize(*ema_assigns)
        return loss, loss_arc, loss_sc, loss_aux, loss_ema, mean_cos

    @TinyJit
    def eval_fwd(m_t: Tensor, s_t: Tensor) -> Tensor:
        x = build_input(m_t, s_t)
        return ema_model(x, training=False)["global_emb"].realize()

    def encode_bits(m_bits: np.ndarray, s_bits: np.ndarray, bs: int = 256, n_loops: Optional[int] = None) -> np.ndarray:
        n = len(m_bits)
        out = np.empty((n, 128), dtype=np.float32)
        with Context(TRAINING=0):
            for i0 in range(0, n, bs):
                i1 = min(n, i0 + bs)
                cur = i1 - i0
                m = np.unpackbits(m_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
                s = np.unpackbits(s_bits[i0:i1], axis=1).reshape(cur, 1, 64, 64).astype(np.float32)
                if cur < bs:
                    mp = np.zeros((bs, 1, 64, 64), dtype=np.float32)
                    sp = np.zeros((bs, 1, 64, 64), dtype=np.float32)
                    mp[:cur], sp[:cur] = m, s
                    tm, ts = Tensor(mp), Tensor(sp)
                else:
                    tm, ts = Tensor(m), Tensor(s)
                if n_loops is not None and args.arch == "fourier_ids_loop":
                    emb = ema_model(build_input(tm, ts), training=False, n_loops=n_loops)["global_emb"].numpy()
                else:
                    emb = eval_fwd(tm, ts).numpy()
                out[i0:i1] = emb[:cur]
        return out

    def encode_tokens_bits(m_bits: np.ndarray, s_bits: np.ndarray, bs: int = 128) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        n = len(m_bits)
        embs = np.empty((n, 128), dtype=np.float32)
        toks_out: Optional[np.ndarray] = None
        with Context(TRAINING=0):
            for i0 in range(0, n, bs):
                i1 = min(n, i0 + bs)
                m = np.unpackbits(m_bits[i0:i1], axis=1).reshape(i1 - i0, 1, 64, 64).astype(np.float32)
                s = np.unpackbits(s_bits[i0:i1], axis=1).reshape(i1 - i0, 1, 64, 64).astype(np.float32)
                out = ema_model(build_input(Tensor(m), Tensor(s)), training=False)
                embs[i0:i1] = out["global_emb"].numpy()
                tok_t = _extract_tokens(out)
                if tok_t is not None:
                    tk = tok_t.numpy().astype(np.float16)
                    if toks_out is None:
                        toks_out = np.empty((n, tk.shape[1], tk.shape[2]), dtype=np.float16)
                    toks_out[i0:i1] = tk
        return embs, toks_out

    def save_resume_checkpoint(ep: int) -> None:
        state: Dict[str, Tensor] = {}
        for k, v in get_state_dict(model).items():
            if not k.startswith(_UNUSED_PREFIXES) and "._pending_updates" not in k:
                state[f"model.{k}"] = v
        for k, v in get_state_dict(ema_model).items():
            if not k.startswith(_UNUSED_PREFIXES) and "._pending_updates" not in k:
                state[f"ema.{k}"] = v
        state["arc_head.weight"] = arc_head.weight
        for k, v in get_state_dict(ids_head).items():
            state[f"ids_head.{k}"] = v
        for tag, o in (("decay", opt_decay), ("nodecay", opt_nodecay)):
            state[f"opt.{tag}.b1_t"] = o.b1_t
            state[f"opt.{tag}.b2_t"] = o.b2_t
            for i, t in enumerate(o.m):
                state[f"opt.{tag}.m.{i}"] = t
            for i, t in enumerate(o.v):
                state[f"opt.{tag}.v.{i}"] = t
        safe_save(state, str(last_state_path))
        last_meta_path.write_text(
            json.dumps(
                {
                    "epoch": ep,
                    "global_step": global_step,
                    "best_val_r1": best_val_r1,
                    "history": history,
                    "arch": args.arch,
                    "in_ch": args.in_ch,
                },
                indent=2,
            )
        )

    loader = PrefetchPKLoader(
        ds=ds, P=args.P, K=args.K, steps_per_epoch=args.steps_per_epoch,
        dual_view=True, aug_mode="student", seed=args.seed,
    )
    val_rng = np.random.default_rng(123)
    val_sub_local = val_rng.choice(len(ds.val_idx), size=min(args.val_sample, len(ds.val_idx)), replace=False) if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    val_sub_idx = ds.val_idx[val_sub_local] if len(ds.val_idx) > 0 else np.array([], dtype=np.int32)
    train_cps_set = set(ds.headword_cp[ds.label_id[ds.train_idx]].tolist())
    val_sub_in_train = np.array([i for i in val_sub_idx if int(ds.headword_cp[ds.label_id[i]]) in train_cps_set], dtype=np.int32)

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(1, int(args.warmup_epochs * args.steps_per_epoch))

    for ep in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        m_sc = compute_margin_scale(ep, args.margin_warmup_epochs, args.epochs, args.margin_ramp_epochs)
        arc_head.m_scale.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()
        w_ema_cur = compute_ema_distill_weight(ep, args.w_ema, args.ema_start_epoch, args.ema_ramp_epochs)
        w_ema_t.assign(Tensor(w_ema_cur, dtype=dtypes.float32)).realize()

        acc_l = acc_a = acc_s = acc_x = acc_e = acc_c = 0.0
        n_s = 0
        with Context(TRAINING=1):
            for batch in loader.iter_epoch(ep):
                m_stu, s_stu, m_cln, s_cln, lbl, bk, grp, ids_t, idc_t = batch
                if global_step < warmup_steps:
                    lr_cur = args.lr * float(global_step + 1) / float(warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                if resume_cold_opt and ep == start_epoch:
                    rw_steps = min(250, args.steps_per_epoch)
                    if n_s < rw_steps:
                        lr_cur *= 0.15 + 0.85 * (float(n_s + 1) / float(rw_steps))
                opt_decay.lr.assign(Tensor([lr_cur], dtype=opt_decay.lr.dtype, device=opt_decay.lr.device)).realize()
                opt_nodecay.lr.assign(Tensor([lr_cur], dtype=opt_nodecay.lr.dtype, device=opt_nodecay.lr.device)).realize()
                ema_d_cur = compute_ema_decay(args.ema_decay, global_step)
                ema_d_t.assign(Tensor([ema_d_cur], dtype=dtypes.float32)).realize()

                lt, la, ls, lx, le, mc = train_step(
                    Tensor(m_stu), Tensor(s_stu), Tensor(m_cln), Tensor(s_cln),
                    Tensor(lbl, dtype=dtypes.int32), Tensor(bk, dtype=dtypes.int32),
                    Tensor(grp, dtype=dtypes.int32), Tensor(ids_t), Tensor(idc_t, dtype=dtypes.int32),
                )
                lv = float(lt.numpy())
                acc_l += lv
                acc_a += float(la.numpy())
                acc_s += float(ls.numpy())
                acc_x += float(lx.numpy())
                acc_e += float(le.numpy())
                acc_c += float(mc.numpy())
                n_s += 1
                global_step += 1
                if ep == start_epoch and n_s in (1, 2, 10):
                    print(
                        f"  [warmup] step {n_s}: loss={lv:.3f} arc={float(la.numpy()):.3f} "
                        f"sc={float(ls.numpy()):.3f} aux={float(lx.numpy()):.3f} "
                        f"ema={float(le.numpy()):.3f} cos={float(mc.numpy()):.3f} t={time.time()-t_ep:.2f}s",
                        flush=True,
                    )

        dt = time.time() - t_ep
        ips = (n_s * args.P * args.K) / max(dt, 1e-6)
        row: Dict[str, Any] = {
            "epoch": ep,
            "lr": lr_cur,
            "m": m_sc,
            "w_ema": w_ema_cur,
            "loss": acc_l / n_s,
            "arc": acc_a / n_s,
            "supcon": acc_s / n_s,
            "aux": acc_x / n_s,
            "ema_distill": acc_e / n_s,
            "mean_cos": acc_c / n_s,
            "sec": dt,
            "img_s": ips,
        }
        msg = (
            f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} m={m_sc:.2f} we={w_ema_cur:.2f} | "
            f"loss={row['loss']:.3f} (arc={row['arc']:.3f} sc={row['supcon']:.3f} "
            f"aux={row['aux']:.3f} ema={row['ema_distill']:.3f} cos={row['mean_cos']:.3f}) | "
            f"{dt:.1f}s ({ips:.0f} img/s)"
        )

        if (not args.use_all_train) and (ep == 2 or ep % args.eval_every == 0 or ep == args.epochs):
            t_ev = time.time()
            g_emb = encode_bits(ds.mask64_bits[ds.train_idx], ds.skel64_bits[ds.train_idx])
            q_emb = encode_bits(ds.mask64_bits[val_sub_in_train], ds.skel64_bits[val_sub_in_train])
            g_cps = ds.headword_cp[ds.label_id[ds.train_idx]]
            q_cps = ds.headword_cp[ds.label_id[val_sub_in_train]]
            r128 = eval_retrieval_headword_ranks(q_emb, q_cps, g_emb, g_cps)
            r64 = eval_retrieval_headword_ranks(q_emb[:, :64], q_cps, g_emb[:, :64], g_cps)
            row["valA_128_R1"] = float(r128["R@1"])
            row["valA_128_R5"] = float(r128["R@5"])
            row["valA_128_MRR"] = float(r128["MRR"])
            row["valA_64_R1"] = float(r64["R@1"])
            msg += (
                f" || Val-A 128d: R@1={r128['R@1']*100:.2f}% R@5={r128['R@5']*100:.2f}% MRR={r128['MRR']:.4f} "
                f"| 64d={r64['R@1']*100:.2f}% ({time.time()-t_ev:.1f}s)"
            )
            if r128["R@1"] > best_val_r1:
                best_val_r1 = float(r128["R@1"])
                best_p = out_dir / "best_encoder.safetensors"
                safe_save(get_state_dict(ema_model), str(best_p))
                msg += " *BEST*"
                _hf_backup(best_p, args.hf_repo, f"{out_dir.name}/best_encoder.safetensors")

        print(msg, flush=True)
        history.append(row)
        save_resume_checkpoint(ep)
        if args.hf_repo and (ep % max(1, args.hf_every) == 0 or ep % args.eval_every == 0 or ep == args.epochs):
            _hf_backup(last_state_path, args.hf_repo, f"{out_dir.name}/last_state.safetensors")
            _hf_backup(last_meta_path, args.hf_repo, f"{out_dir.name}/last_meta.json")

    final_p = out_dir / "final_encoder.safetensors"
    safe_save(get_state_dict(ema_model), str(final_p))
    best_p = out_dir / "best_encoder.safetensors"
    if not best_p.exists():
        safe_save(get_state_dict(ema_model), str(best_p))
    else:
        sd = safe_load(str(best_p))
        for k, v in get_state_dict(ema_model).items():
            if k in sd:
                v.assign(sd[k].to(v.device)).realize()

    # Official strictly-held-out EpiBench eval
    n_base = ds.n_base_codh
    print(f"\n=== Official EpiBench Eval ({n_base:,} Base CODH Gallery) ===", flush=True)
    ev = np.load(args.eval_npz, allow_pickle=False)
    g_all_emb = encode_bits(ds.mask64_bits[:n_base], ds.skel64_bits[:n_base])
    g_all_cps = ds.raw_cp[:n_base]
    g_all_books = ds.book_id[:n_base]
    cb_raw = encode_bits(ev["cb_mask64_bits"], ev["cb_skel64_bits"])
    pd_raw = encode_bits(ev["pd_mask64_bits"], ev["pd_skel64_bits"])
    pd_tri = encode_bits(ev["pd_tri_mask64_bits"], ev["pd_tri_skel64_bits"])

    g_q8, g_s8 = quantize_int8_absmax(g_all_emb)
    g_i8 = dequantize_int8_l2(g_q8, g_s8)

    summary: Dict[str, Any] = {
        "arch": args.arch,
        "in_ch": args.in_ch,
        "n_loops": args.n_loops,
        "params": n_params,
        "w_ema": args.w_ema,
        "w_supcon": args.w_supcon,
        "use_mrl": args.use_mrl,
        "total_min": (time.time() - t_start) / 60.0,
        "metrics": {},
        "history": history,
    }
    eval_suite = [
        ("CB600_128d_raw", cb_raw, ev["cb_cp"], g_all_emb, False, False),
        ("CB600_128d_int8", cb_raw, ev["cb_cp"], g_i8, False, False),
        ("CB600_64d_mrl", cb_raw[:, :64], ev["cb_cp"], g_all_emb[:, :64], False, False),
        ("CB600_128d_CSLS_EB", cb_raw, ev["cb_cp"], g_all_emb, True, True),
        ("PD300_128d_raw", pd_raw, ev["pd_cp"], g_all_emb, False, False),
        ("PD300_128d_tri", pd_tri, ev["pd_cp"], g_all_emb, False, False),
        ("PD300_128d_CSLS_EB", pd_raw, ev["pd_cp"], g_all_emb, True, True),
    ]
    for name, qe, qc, ge, csls, eb in eval_suite:
        r = eval_retrieval_headword_ranks(qe, qc, ge, g_all_cps, g_all_books, use_csls=csls, use_eb_consensus=eb)
        summary["metrics"][name] = {k: float(r[k]) for k in ("R@1", "R@5", "R@10", "R@20", "MRR")}
        print(
            f"  {name:<24s} | R@1={r['R@1']*100:5.2f}% | R@5={r['R@5']*100:5.2f}% | "
            f"R@10={r['R@10']*100:5.2f}% | R@20={r['R@20']*100:5.2f}% | MRR={r['MRR']:.4f}",
            flush=True,
        )

    # Optional test-time loop scaling eval for EpiFourierIDSLoop
    if args.arch == "fourier_ids_loop" and args.tts_loops:
        tts_results: Dict[str, Any] = {}
        for t_val in [int(x.strip()) for x in args.tts_loops.split(",") if x.strip()]:
            gt = encode_bits(ds.mask64_bits[:n_base], ds.skel64_bits[:n_base], n_loops=t_val)
            cbt = encode_bits(ev["cb_mask64_bits"], ev["cb_skel64_bits"], n_loops=t_val)
            pdt = encode_bits(ev["pd_mask64_bits"], ev["pd_skel64_bits"], n_loops=t_val)
            rc = eval_retrieval_headword_ranks(cbt, ev["cb_cp"], gt, g_all_cps, g_all_books, use_csls=True, use_eb_consensus=True)
            rp = eval_retrieval_headword_ranks(pdt, ev["pd_cp"], gt, g_all_cps, g_all_books, use_csls=True, use_eb_consensus=True)
            tts_results[f"T={t_val}"] = {
                "CB600_CSLS_EB": {k: float(rc[k]) for k in ("R@1", "R@5", "R@10", "MRR")},
                "PD300_CSLS_EB": {k: float(rp[k]) for k in ("R@1", "R@5", "R@10", "MRR")},
            }
            print(
                f"  [TTS T={t_val}] CB600={rc['R@1']*100:5.2f}% (MRR={rc['MRR']:.4f}) | "
                f"PD300={rp['R@1']*100:5.2f}% (MRR={rp['MRR']:.4f})",
                flush=True,
            )
        summary["tts_loops"] = tts_results

    sum_p = out_dir / "summary.json"
    sum_p.write_text(json.dumps(summary, indent=2))
    _hf_backup(sum_p, args.hf_repo, f"{out_dir.name}/summary.json")

    emb_p = out_dir / "embeddings_fp16.npz"
    save_dict: Dict[str, np.ndarray] = {
        "g_emb": g_all_emb.astype(np.float16),
        "cb_raw": cb_raw.astype(np.float16),
        "pd_raw": pd_raw.astype(np.float16),
        "pd_tri": pd_tri.astype(np.float16),
    }
    if args.save_eval_tokens:
        _, g_tok = encode_tokens_bits(ds.mask64_bits[:n_base], ds.skel64_bits[:n_base])
        _, cb_tok = encode_tokens_bits(ev["cb_mask64_bits"], ev["cb_skel64_bits"])
        _, pd_tok = encode_tokens_bits(ev["pd_mask64_bits"], ev["pd_skel64_bits"])
        if g_tok is not None and cb_tok is not None and pd_tok is not None:
            save_dict["g_tok"] = g_tok
            save_dict["cb_tok"] = cb_tok
            save_dict["pd_tok"] = pd_tok
    np.savez_compressed(emb_p, **save_dict)
    _hf_backup(emb_p, args.hf_repo, f"{out_dir.name}/embeddings_fp16.npz")
    print(f"=== FINISHED {args.arch} in {summary['total_min']:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
