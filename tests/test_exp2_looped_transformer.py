"""Unit tests for EpiLoopTRM (`training/exp2_looped_transformer.py`) in tinygrad 0.14."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(REPO_ROOT), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp2_looped_transformer import (  # noqa: E402
    EpiLoopTRM,
    act_ponder_loss,
    loop_deep_supervision_loss,
)


def _tiny_model(n_loops: int = 3, num_slots: int = 4) -> EpiLoopTRM:
    """Compact EpiLoopTRM config for fast CPU compilation (<10s pytest)."""
    return EpiLoopTRM(
        in_ch=6,
        img_size=32,
        grid_size=8,
        d_model=32,
        n_heads=4,
        ffn_dim=64,
        d_t=16,
        num_slots=num_slots,
        slot_dim=16,
        emb_dim=128,
        n_loops=n_loops,
        n_inner=1,
        stem_dims=(8, 12, 16),
    )


def test_default_param_budget_and_effective_depth() -> None:
    Tensor.manual_seed(42)
    model = EpiLoopTRM(in_ch=6, img_size=64, grid_size=8, num_slots=6, n_loops=6)
    bd = model.param_breakdown()

    assert bd["total"] < 2_000_000, f"EpiLoopTRM exceeded 2.0M trainable params: {bd}"
    assert bd["total_with_buffers"] < 2_000_000, f"EpiLoopTRM exceeded 2.0M total params: {bd}"
    assert bd["stem"] > 0 and bd["z_block"] > 0 and bd["y_block"] > 0
    assert bd["halt_gate"] > 0 and bd["bn_neck"] == 256

    d4 = model.effective_depth(4)
    d8 = model.effective_depth(8)
    assert d4["effective_sublayers"] == 28  # 4 stem + 4 * 6 recurrent
    assert d8["effective_sublayers"] == 52  # 4 stem + 8 * 6 recurrent
    assert d8["transformer_block_equiv"] == 24

    # Optional 16x16 grid and M=8 slots also remain strictly < 2.0M
    m_hi = EpiLoopTRM(in_ch=6, img_size=64, grid_size=16, num_slots=8, n_loops=6)
    assert m_hi.param_count(include_buffers=True) < 2_000_000


def test_arbitrary_test_time_depths_and_prefix_equivalence() -> None:
    Tensor.manual_seed(11)
    model = _tiny_model(n_loops=4, num_slots=4)
    x = Tensor.randn(2, 6, 32, 32).realize()

    with Context(TRAINING=0):
        out2 = model(x, training=False, n_loops=2, return_all_loops=True)
        out4 = model(x, training=False, n_loops=4, return_all_loops=True)
        out8 = model(x, training=False, n_loops=8, return_all_loops=True)
        Tensor.realize(
            out2["emb"], out2["slots"], out2["halt_probs"],
            out4["emb"], out4["slots"], out4["halt_probs"],
            out4["all_embs"][1],
            out8["emb"], out8["slots"], out8["halt_probs"],
            out8["all_embs"][1], out8["all_embs"][3],
        )

    # Exact structured output contract
    for T, out in ((2, out2), (4, out4), (8, out8)):
        assert out["emb"].shape == (2, 128)
        assert out["slots"].shape == (2, 4, 16)
        assert len(out["all_embs"]) == T
        assert out["halt_probs"].shape == (2, T)
        assert out["z_tokens"].shape == (2, 64, 32)

        emb_np = out["emb"].numpy()
        slots_np = out["slots"].numpy()
        halt_np = out["halt_probs"].numpy()
        assert np.isfinite(emb_np).all()
        assert np.isfinite(slots_np).all()
        assert np.isfinite(halt_np).all()
        assert (halt_np > 0.0).all() and (halt_np < 1.0).all()
        np.testing.assert_allclose(np.linalg.norm(emb_np, axis=-1), 1.0, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(slots_np, axis=-1), 1.0, atol=1e-4)

    # Absolute-step conditioning => exact prefix equivalence across T ∈ {2, 4, 8}!
    e2_from_2 = out2["emb"].numpy()
    e2_from_4 = out4["all_embs"][1].numpy()
    e2_from_8 = out8["all_embs"][1].numpy()
    e4_from_4 = out4["emb"].numpy()
    e4_from_8 = out8["all_embs"][3].numpy()
    np.testing.assert_allclose(e2_from_2, e2_from_4, atol=1e-5)
    np.testing.assert_allclose(e2_from_2, e2_from_8, atol=1e-5)
    np.testing.assert_allclose(e4_from_4, e4_from_8, atol=1e-5)

    # Extra loops strictly refine the latent representation
    assert np.linalg.norm(out8["emb"].numpy() - e2_from_2) > 1e-3

    # Eval-only adaptive early exit returns valid embeddings & steps_used
    with Context(TRAINING=0):
        ee = model.forward_early_exit(x, max_loops=6, min_loops=2, halt_thr=0.0)
    assert ee["emb"].shape == (2, 128)
    assert ee["steps_used"].shape == (2,)
    assert (ee["steps_used"] == 2).all()
    np.testing.assert_allclose(ee["emb"].numpy(), e2_from_2, atol=1e-5)


def test_bnneck_isotropy_deep_supervision_grads_and_adamw() -> None:
    Tensor.manual_seed(7)
    model = _tiny_model(n_loops=3, num_slots=4)
    x = Tensor.randn(4, 6, 32, 32).realize()
    # Fixed random prototype target for metric-like step loss
    target_dir = Tensor.randn(4, 128)
    target_dir = (target_dir * (target_dir.square().sum(axis=-1, keepdim=True) + 1e-6).rsqrt()).realize()

    def step_loss(emb_t: Tensor) -> Tensor:
        return (1.0 - (emb_t * target_dir).sum(axis=-1)).mean()

    with Context(TRAINING=1):
        out = model(x, training=True, n_loops=3, return_all_loops=True, detach_first_k=1)
        ds_loss, per_loop = loop_deep_supervision_loss(
            out["all_embs"], step_loss, weight_mode="linear"
        )
        p_loss = act_ponder_loss(out["halt_probs"], ponder_weight=0.1)
        loss = ds_loss + p_loss
        loss.backward()

        # Check BNNeck1d isotropy at EVERY loop (no cone collapse!)
        cos_checks = []
        for emb_t in out["all_embs"]:
            sim = emb_t @ emb_t.T
            cos_checks.append((sim.sum() - 4.0) / 12.0)

        # Probe gradients through every architectural mechanism
        probes = {
            "stem": model.stem.c0.weight,
            "input_inj_proj": model.z_block.in_proj.weight,
            "input_inj_gate": model.z_block.in_gate.weight,
            "time_emb": model.time_emb.loop_table,
            "z_adaln": model.z_block.adaln_proj.weight,
            "z_rope_q": model.z_block.self_attn.q_proj.weight,
            "z_rope_k": model.z_block.self_attn.k_proj.weight,
            "z_topdown_y": model.z_block.cross_y.k_proj.weight,
            "z_swiglu": model.z_block.ffn.w_gate.weight,
            "y_init": model.y_init,
            "y_cross_z": model.y_block.cross_z.q_proj.weight,
            "y_cross_z_kv": model.y_block.cross_z.k_proj.weight,
            "y_swiglu": model.y_block.ffn.w_down.weight,
            "slot_proj": model.slot_proj.weight,
            "global_fc": model.global_fc.weight,
            "bn_neck_w": model.bn.weight,
            "bn_neck_b": model.bn.bias,
            "halt_gate_w": model.halt_fc2.weight,
            "halt_gate_b": model.halt_fc2.bias,
        }
        for name, param in probes.items():
            assert param.grad is not None, f"Missing grad for {name}"

        grad_maxes = [p.grad.abs().max() for p in probes.values()]
        Tensor.realize(loss, ds_loss, p_loss, *per_loop, *cos_checks, *grad_maxes, *model.bn_updates())

        # Verify clean AdamW step excluding non-trainable buffers (no grad=None crash)
        non_tr_ids = {id(b) for b in model.non_trainable_buffers()}
        train_params = [p for p in get_parameters(model) if id(p) not in non_tr_ids]
        opt = nn.optim.AdamW(train_params, lr=1e-3, weight_decay=0.0)
        opt.step()

    assert len(per_loop) == 3
    assert np.isfinite(float(loss.numpy()))
    assert np.isfinite(float(p_loss.numpy()))
    for idx, ct in enumerate(cos_checks):
        mc = float(ct.numpy())
        assert abs(mc) < 0.35, f"Loop {idx} BNNeck cone collapse: mean_cos={mc}"

    for name, gm in zip(probes.keys(), grad_maxes):
        val = float(gm.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"

    # Check BNNeck running stats actually updated cleanly from final loop
    rm = model.bn.running_mean.numpy()
    rv = model.bn.running_var.numpy()
    assert np.isfinite(rm).all() and np.isfinite(rv).all()
    assert np.abs(rm).max() > 0.0
