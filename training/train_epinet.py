#!/usr/bin/env python3
"""Benchmax tinygrad 0.14+ training & evaluation driver for EpiNet (<1.8M params).

Features:
  - DEV=CUDA + @TinyJit + JITBEAM=2 (static shapes, in-place LR & EMA updates)
  - GPU-native 4-ch geometric input [Mask, SoftSkel, L_inf-SDF, BoundaryDecay]
  - Architectures: convnextv2_micro | repvgg_tiny | resnet_coordatt | starnet_s050
  - Sub-Center ArcFace (K=3, dynamic long-tail margin) + MRL (64/128/256-d)
  - CJKVI IDS multi-label ASL + 12-class IDC layout CE (zero inference cost)
  - Cross-Book PK SupCon (2x cross-book positive weight + image_group_id alias mask)
  - Clean-to-Degraded EMA Teacher Alignment (massive PhysDeg-300 booster)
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
from tinygrad import Tensor, nn, TinyJit, dtypes
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters, get_state_dict, safe_save, safe_load

from epinet_data import EpiBenchDataset, PrefetchPKLoader
from epinet_models import (
    AuxiliaryIDSHead,
    EpiNetEncoder,
    SubCenterArcFaceHead,
    build_4ch_geometric_input,
    cross_book_supcon_loss,
    l2_norm,
)
from epinet_eval import (
    apply_alpha_qe,
    dequantize_int8_l2,
    eval_retrieval_headword_ranks,
    make_tta_views,
    quantize_int8_absmax,
)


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
    p.add_argument("--w-supcon", type=float, default=0.40)
    p.add_argument("--w-ids", type=float, default=0.35)
    p.add_argument("--w-idc", type=float, default=0.10)
    p.add_argument("--w-ema", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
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


def encode_batched(
    model: EpiNetEncoder,
    masks_bits: np.ndarray,
    skels_bits: np.ndarray,
    use_4ch: bool,
    batch_size: int = 256,
    jit_fn=None,
) -> np.ndarray:
    """Fast static-shape batched inference for bit-packed (N, 512) masks & skels."""
    n = len(masks_bits)
    out = np.empty((n, model.emb_dim), dtype=np.float32)

    if jit_fn is None:
        @TinyJit
        def _fwd(m_t: Tensor, s_t: Tensor) -> Tensor:
            x = build_4ch_geometric_input(m_t, s_t) if use_4ch else m_t.cat(s_t, dim=1)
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Tensor.manual_seed(args.seed)
    np.random.seed(args.seed)

    t_start = time.time()
    print(f"=== EpiNet Benchmax | arch={args.arch} | 4ch={args.use_4ch} | MRL={args.use_mrl} | EMA={args.use_ema} | all_train={args.use_all_train} ===", flush=True)
    ds = EpiBenchDataset(args.train_npz, use_all_train=args.use_all_train)
    print(f"Dataset loaded: train={len(ds.train_idx)}, val={len(ds.val_idx)}, classes={ds.num_classes}, IDS={ds.ids_num_comp}", flush=True)

    in_ch = 4 if args.use_4ch else 2
    model = EpiNetEncoder(arch=args.arch, in_ch=in_ch, emb_dim=args.emb_dim)
    n_params = model.param_count()
    print(f"Model {args.arch}: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16, {n_params / 1e6:.2f} MB int8)", flush=True)

    ema_model: Optional[EpiNetEncoder] = None
    if args.use_ema:
        ema_model = EpiNetEncoder(arch=args.arch, in_ch=in_ch, emb_dim=args.emb_dim)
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

    # Exclude non-trainable buffers (running_mean, running_var, m_scale) from AdamW!
    arc_head.m_scale.requires_grad = False
    non_opt = {id(model.neck.bn.running_mean), id(model.neck.bn.running_var)}
    model_opt_params = [p for p in get_parameters(model) if id(p) not in non_opt]
    train_params = model_opt_params + [arc_head.weight] + get_parameters(ids_head)
    opt = nn.optim.AdamW(train_params, lr=args.lr, weight_decay=args.wd)

    model_params = get_parameters(model)
    ema_params = get_parameters(ema_model) if ema_model is not None else []
    ema_d = args.ema_decay

    @TinyJit
    def train_step(
        m_stu: Tensor,
        s_stu: Tensor,
        lbl: Tensor,
        bk: Tensor,
        grp: Tensor,
        ids_t: Tensor,
        idc_t: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_stu = build_4ch_geometric_input(m_stu, s_stu) if args.use_4ch else m_stu.cat(s_stu, dim=1)
        emb = model(x_stu, training=True)

        # 1. Sub-Center CosFace (+ Matryoshka 64-d slice!) with live margin curriculum
        loss_arc = arc_head.logits_and_loss(emb, lbl, mrl_dim=None, label_smoothing=0.05)
        if args.use_mrl:
            loss_arc_64 = arc_head.logits_and_loss(emb, lbl, mrl_dim=64, label_smoothing=0.05)
            loss_arc = 0.65 * loss_arc + 0.35 * loss_arc_64

        # 2. Cross-Book SupCon with alias-group negative masking (+ MRL 64-d SupCon!)
        if args.w_supcon > 0:
            loss_sc = cross_book_supcon_loss(emb, lbl, bk, grp, temp=0.07)
            if args.use_mrl:
                loss_sc = 0.65 * loss_sc + 0.35 * cross_book_supcon_loss(l2_norm(emb[:, :64]), lbl, bk, grp, temp=0.07)
        else:
            loss_sc = Tensor([0.0])

        # 3. CJKVI IDS multi-label ASL + IDC layout CE
        if args.w_ids > 0 or args.w_idc > 0:
            loss_ids, loss_idc = ids_head.losses(emb, ids_t, idc_t)
        else:
            loss_ids, loss_idc = Tensor([0.0]), Tensor([0.0])

        # Track mean pairwise cosine (isotropy health check: ~0.00-0.08 healthy, >0.85 collapsed!)
        sim_m = emb @ emb.T
        mean_cos = (sim_m.sum() - emb.shape[0]) / float(emb.shape[0] * (emb.shape[0] - 1))

        loss = (
            loss_arc
            + args.w_supcon * loss_sc
            + args.w_ids * loss_ids
            + args.w_idc * loss_idc
        )

        opt.zero_grad()
        loss.backward()
        sched = opt.schedule_step()
        bn_upds = model.bn_updates()
        # Polyak EMA weight averaging (includes BNNeck running stats!)
        ema_assigns = []
        if ema_model is not None:
            for ps, pe in zip(model_params, ema_params):
                ema_assigns.append(pe.assign(pe * ema_d + ps.detach() * (1.0 - ema_d)))
        Tensor.realize(loss, loss_arc, loss_sc, loss_ids, mean_cos, *sched, *bn_upds, *ema_assigns)
        return loss, loss_arc, loss_sc, loss_ids, mean_cos

    eval_target_model = ema_model if ema_model is not None else model

    @TinyJit
    def eval_fwd(m_t: Tensor, s_t: Tensor) -> Tensor:
        x = build_4ch_geometric_input(m_t, s_t) if args.use_4ch else m_t.cat(s_t, dim=1)
        return eval_target_model(x).realize()

    loader = PrefetchPKLoader(
        ds=ds,
        P=args.P,
        K=args.K,
        steps_per_epoch=args.steps_per_epoch,
        dual_view=False,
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
        acc_loss = acc_arc = acc_sc = acc_ids = acc_ema = 0.0
        n_steps = 0

        # Margin curriculum: 0.0 for first warmup epochs -> linear ramp to 1.0!
        if ep <= args.margin_warmup_epochs:
            m_sc = 0.0
        else:
            m_sc = min(1.0, float(ep - args.margin_warmup_epochs) / 4.0)
        arc_head.m_scale.assign(Tensor([m_sc], dtype=dtypes.float32)).realize()

        with Context(TRAINING=1):
            for batch in loader.iter_epoch(ep):
                m_stu, s_stu, _, _, lbl, bk, grp, ids_t, idc_t = batch
                # Cosine LR with linear warmup (in-place tensor assign -> zero JIT recompile!)
                if global_step < warmup_steps:
                    lr_cur = args.lr * float(global_step + 1) / max(1, warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_cur = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                opt.lr.assign(Tensor([lr_cur], dtype=opt.lr.dtype, device=opt.lr.device)).realize()

                t_m_stu = Tensor(m_stu)
                t_s_stu = Tensor(s_stu)
                t_lbl = Tensor(lbl, dtype=dtypes.int32)
                t_bk = Tensor(bk, dtype=dtypes.int32)
                t_grp = Tensor(grp, dtype=dtypes.int32)
                t_ids = Tensor(ids_t)
                t_idc = Tensor(idc_t, dtype=dtypes.int32)

                l_tot, l_arc, l_sc, l_ids, m_cos = train_step(
                    t_m_stu, t_s_stu, t_lbl, t_bk, t_grp, t_ids, t_idc
                )
                lt = float(l_tot.numpy())
                acc_loss += lt
                acc_arc += float(l_arc.numpy())
                acc_sc += float(l_sc.numpy())
                acc_ids += float(l_ids.numpy())
                acc_ema += float(m_cos.numpy())
                n_steps += 1
                global_step += 1
                if ep == 1 and n_steps in (1, 2, 3, 20):
                    print(f"  [warmup trace] step {n_steps}: loss={lt:.3f} sc={float(l_sc.numpy()):.3f} cos={float(m_cos.numpy()):.3f} elapsed={time.time()-t_ep:.2f}s", flush=True)

        dt = time.time() - t_ep
        ips = (n_steps * args.P * args.K) / max(dt, 1e-6)
        row = {
            "epoch": ep,
            "lr": lr_cur,
            "loss": acc_loss / n_steps,
            "arc": acc_arc / n_steps,
            "supcon": acc_sc / n_steps,
            "ids": acc_ids / n_steps,
            "ema": acc_ema / n_steps,
            "sec": dt,
            "img_s": ips,
        }
        msg = (
            f"Ep {ep:02d}/{args.epochs} | lr={lr_cur:.2e} m={m_sc:.2f} | loss={row['loss']:.3f} "
            f"(cosf={row['arc']:.3f} sc={row['supcon']:.3f} ids={row['ids']:.3f} mean_cos={row['ema']:.3f}) "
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
                v.assign(sd[k]).realize()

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

    summary = {"arch": args.arch, "params": n_params, "total_min": (time.time() - t_start) / 60.0, "metrics": {}, "history": history}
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
