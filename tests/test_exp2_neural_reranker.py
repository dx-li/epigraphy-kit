"""Unit tests for EpiCrossReranker (training/exp2_neural_reranker.py) in tinygrad 0.14."""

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

from exp2_neural_reranker import (  # noqa: E402
    EpiCrossReranker,
    listwise_rerank_loss,
    symmetric_rerank_loss,
)


def test_param_budget_and_breakdown() -> None:
    Tensor.manual_seed(42)
    model = EpiCrossReranker(in_dim=192, d_model=64, num_heads=4, num_loops=3)
    bd = model.param_breakdown()
    assert bd["total"] < 1_200_000, f"Exceeded 1.2M param budget: {bd}"
    assert bd["projector"] > 0
    assert bd["rel_bias"] > 0
    assert bd["cross_align_block"] > 0
    assert bd["score_head"] > 0
    assert bd["exemplar_pool"] > 0
    assert (
        bd["projector"]
        + bd["rel_bias"]
        + bd["cross_align_block"]
        + bd["score_head"]
        + bd["exemplar_pool"]
        == bd["total"]
    )

    # Larger config with DINOv2-scale input & learned token resampling still stays < 1.2M
    big = EpiCrossReranker(
        in_dim=384, d_model=128, num_heads=8, num_loops=4, ffn_dim=256, out_tokens=32
    )
    assert big.param_count() < 1_200_000, f"Big config exceeded 1.2M: {big.param_count()}"


def test_projector_adapters_and_resampling() -> None:
    Tensor.manual_seed(3)
    # 1. 4D feature map (EpiFourierIDS / EpiMAE 8x8 -> 4x4 tokens)
    m_pool = EpiCrossReranker(in_dim=64, d_model=32, num_heads=4, num_loops=1, target_grid=(4, 4))
    feat8 = Tensor.randn(2, 64, 8, 8)
    tok, coords = m_pool.precompute_tokens(feat8)
    assert tok.shape == (2, 16, 32)
    assert coords.shape == (2, 16, 2)
    c_np = coords.numpy()
    assert c_np.min() >= -1.0 and c_np.max() <= 1.0

    # 2. Non-divisible 4D grid (6x6 -> 4x4)
    feat6 = Tensor.randn(2, 64, 6, 6)
    tok6, coords6 = m_pool.precompute_tokens(feat6)
    assert tok6.shape == (2, 16, 32)
    assert coords6.shape == (2, 16, 2)
    assert np.isfinite(tok6.numpy()).all()

    # 3. 3D sequence (EpiVectorNet strokes / DINOv2 patches) with explicit coords + resampling
    m_res = EpiCrossReranker(in_dim=48, d_model=32, num_heads=4, num_loops=1, out_tokens=8)
    seq = Tensor.randn(2, 20, 48)
    seq_coords = Tensor(np.random.default_rng(3).uniform(-1.0, 1.0, (2, 20, 2)).astype(np.float32))
    rtok, rcoords = m_res.precompute_tokens(seq, coords=seq_coords)
    assert rtok.shape == (2, 8, 32)
    assert rcoords.shape == (2, 8, 2)
    assert np.isfinite(rtok.numpy()).all()
    assert rcoords.numpy().min() >= -1.01 and rcoords.numpy().max() <= 1.01


def test_one_token_diff_sensitivity_localization_and_symmetry() -> None:
    Tensor.manual_seed(11)
    rng = np.random.default_rng(11)
    model = EpiCrossReranker(in_dim=64, d_model=64, num_heads=4, num_loops=2)

    # Test on 4D feature maps (1, 64, 4, 4) -> 16 spatial/radical tokens
    q_np = rng.standard_normal((1, 64, 4, 4)).astype(np.float32)
    mod_indices = (0, 5, 10, 15)
    # Batch [same, diff@0, diff@5, diff@10, diff@15] to minimize CPU kernel recompiles
    q_batch = Tensor(np.repeat(q_np, len(mod_indices) + 1, axis=0))
    c_np = np.repeat(q_np, len(mod_indices) + 1, axis=0)
    for k, mod_idx in enumerate(mod_indices, start=1):
        r, c = divmod(mod_idx, 4)
        c_np[k, :, r, c] = -q_np[0, :, r, c]
    c_batch = Tensor(c_np)

    for loops in (1, 2, 4):
        with Context(TRAINING=0):
            out = model(q_batch, c_batch, num_loops=loops)
            logits = out["logit"].numpy()
            discs = out["discrepancy_map"].numpy()
            if loops == 2:
                out_rev = model(c_batch, q_batch, num_loops=loops)
                np.testing.assert_allclose(logits, out_rev["logit"].numpy(), atol=1e-4)

        logit_same = float(logits[0])
        disc_same = discs[0]
        for k, mod_idx in enumerate(mod_indices, start=1):
            assert float(logits[k]) < logit_same, (
                f"loops={loops}, idx={mod_idx}: expected diff logit < same logit, "
                f"got {logits[k]:.4f} >= {logit_same:.4f}"
            )
            assert int(np.argmax(discs[k])) == mod_idx, (
                f"loops={loops}, idx={mod_idx}: discrepancy_map peaked at "
                f"{int(np.argmax(discs[k]))}, vals={np.round(discs[k], 3)}"
            )
            assert discs[k, mod_idx] > disc_same[mod_idx] + 0.1

    # Also test pre-projected tokens directly with return_trajectory=True
    tok_q = Tensor(rng.standard_normal((1, 16, 64)).astype(np.float32))
    tok_c_np = tok_q.numpy().copy()
    tok_c_np[0, 6, :] = -tok_c_np[0, 6, :]
    tok_c = Tensor(tok_c_np)
    with Context(TRAINING=0):
        out_traj = model(
            tok_q, tok_c, num_loops=4, already_projected=True, return_trajectory=True
        )
    assert len(out_traj["per_loop_logits"]) == 4
    traj_vals = [float(x.numpy()[0]) for x in out_traj["per_loop_logits"]]
    assert all(np.isfinite(v) for v in traj_vals)
    np.testing.assert_allclose(traj_vals[-1], float(out_traj["logit"].numpy()[0]), atol=1e-5)
    assert int(np.argmax(out_traj["discrepancy_map"].numpy()[0])) == 6


def test_score_candidates_chunked_and_headword_pooling() -> None:
    Tensor.manual_seed(17)
    rng = np.random.default_rng(17)
    model = EpiCrossReranker(in_dim=32, d_model=32, num_heads=4, num_loops=2)

    B, K, P, D = 2, 4, 9, 32
    q_feat = Tensor(rng.standard_normal((B, P, D)).astype(np.float32))
    c_feats = Tensor(rng.standard_normal((B, K, P, D)).astype(np.float32))

    with Context(TRAINING=0):
        full = model.score_candidates(q_feat, c_feats, chunk_size=None)
        chunked = model.score_candidates(q_feat, c_feats, chunk_size=2)

    assert full["logit"].shape == (B, K)
    assert full["uncertainty"].shape == (B, K)
    assert full["margin_ready"].shape == (B, K)
    assert full["discrepancy_map"].shape == (B, K, P)
    np.testing.assert_allclose(full["logit"].numpy(), chunked["logit"].numpy(), atol=1e-5)
    np.testing.assert_allclose(
        full["discrepancy_map"].numpy(), chunked["discrepancy_map"].numpy(), atol=1e-5
    )

    ready = full["margin_ready"].numpy()
    unc = full["uncertainty"].numpy()
    assert (ready > 0.0).all() and (ready < 1.0).all()
    assert (unc > 0.0).all() and np.isfinite(unc).all()

    # Multi-exemplar distinct-book set pooling wrapper (precompute tokens once for speed)
    C_hw, E = 3, 4
    hw_np = np.repeat(q_feat.numpy()[:, None, None, :, :], C_hw, axis=1)
    hw_np = np.repeat(hw_np, E, axis=2)  # identical tied exemplars to test book dedup cleanly
    hw_feats = Tensor(hw_np)
    cand_mask = Tensor(
        np.array(
            [
                [[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0]],
                [[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]],
            ],
            dtype=np.float32,
        )
    )
    cand_books = Tensor(
        np.array(
            [
                [[0, 0, 0, 1], [2, 2, 3, 9], [4, 9, 9, 9]],
                [[5, 5, 6, 7], [1, 2, 9, 9], [3, 3, 3, 9]],
            ],
            dtype=np.int32,
        ),
        dtype=dtypes.int32,
    )

    for mode in ("attn", "lse", "max", "mean"):
        with Context(TRAINING=0):
            hw_out = model.score_headword_candidates(
                q_feat,
                hw_feats,
                cand_mask=cand_mask,
                cand_book_ids=cand_books,
                pool_mode=mode,
            )
        assert hw_out["logit"].shape == (B, C_hw)
        assert hw_out["discrepancy_map"].shape == (B, C_hw, P)
        w = hw_out["exemplar_weights"].numpy()
        assert w.shape == (B, C_hw, E)
        assert np.isfinite(hw_out["logit"].numpy()).all()
        assert (w[cand_mask.numpy() == 0] == 0.0).all()
        np.testing.assert_allclose(w.sum(axis=-1), 1.0, atol=1e-5)
        if mode in ("attn", "mean"):
            assert w[0, 0, 3] > w[0, 0, 0] * 2.5, f"mode={mode}: book dedup failed w={w[0, 0]}"


def test_grad_flow_all_components() -> None:
    Tensor.manual_seed(23)
    rng = np.random.default_rng(23)
    model = EpiCrossReranker(in_dim=32, d_model=32, num_heads=4, num_loops=2)

    B, K, P, D = 2, 3, 9, 32
    q = Tensor(rng.standard_normal((B, P, D)).astype(np.float32))
    c = Tensor(rng.standard_normal((B, K, P, D)).astype(np.float32))
    s1 = Tensor(rng.standard_normal((B, K)).astype(np.float32))
    targets = Tensor(np.array([0, 2], dtype=np.int32), dtype=dtypes.int32)

    with Context(TRAINING=1):
        out = model.score_candidates(q, c)
        # Also exercise symmetric_rerank_loss on a direct pair batch
        out_rev = model(
            c[:, 0], q, num_loops=2
        )
        loss, parts = listwise_rerank_loss(
            out["logit"],
            targets,
            stage1_scores=s1,
            stage1_weight=0.5,
            uncertainty=out["uncertainty"],
            w_unc=0.1,
        )
        sym_loss, _ = symmetric_rerank_loss(
            out["logit"],
            out["logit"].flip(axis=1),
            targets,
            w_sym=0.1,
        )
        total = loss + 0.1 * sym_loss + 0.01 * out_rev["logit"].mean()
        total.backward()

    probes = {
        "proj1": model.projector.proj1.weight,
        "proj2": model.projector.proj2.weight,
        "rel_bias_fc1": model.rel_bias.fc1.weight,
        "rel_bias_fc2": model.rel_bias.fc2.weight,
        "rel_locality": model.rel_bias.log_locality,
        "xattn_q": model.block.xq.weight,
        "xattn_k": model.block.xk.weight,
        "xattn_v": model.block.xv.weight,
        "xattn_o": model.block.xo.weight,
        "xattn_scale": model.block.log_logit_scale,
        "xattn_gate": model.block.gate_x,
        "res_fc1": model.block.res_fc1.weight,
        "delta_qkv": model.block.delta_qkv.weight,
        "delta_out": model.block.delta_out.weight,
        "delta_rel_fc1": model.block.delta_rel_bias.fc1.weight,
        "delta_ffn_fc1": model.block.delta_ffn_fc1.weight,
        "state_ffn_fc1": model.block.state_ffn_fc1.weight,
        "disc_fc1": model.head.disc_mlp_fc1.weight,
        "disc_fc2": model.head.disc_mlp_fc2.weight,
        "score_fc1": model.head.score_mlp_fc1.weight,
        "score_out": model.head.score_mlp_out.weight,
        "unc_fc1": model.head.unc_mlp_fc1.weight,
        "unc_fc2": model.head.unc_mlp_fc2.weight,
        "raw_energy_scale": model.head.raw_energy_scale,
        "w_disc_max": model.head.w_disc_max,
        "w_disc_mean": model.head.w_disc_mean,
    }
    grads = [p.grad.abs().max() for p in probes.values()]
    Tensor.realize(total, parts["hard_neg_margin"], parts["uncertainty_nll"], *grads)
    assert np.isfinite(float(total.numpy()))
    for name, g in zip(probes.keys(), grads):
        val = float(g.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"


def test_listwise_fit_flips_hard_negative() -> None:
    Tensor.manual_seed(31)
    rng = np.random.default_rng(31)

    # Compact 3x3 radical grid so a 10-step CPU fit finishes in ~1-2s
    B, K, H, W, D = 3, 3, 3, 3, 32
    P = H * W
    model = EpiCrossReranker(in_dim=D, d_model=32, num_heads=4, num_loops=2, ffn_dim=64)
    # Exclude exemplar_pool scalars (only active in score_headword_candidates)
    excl = {id(model.exemplar_logit_scale), id(model.exemplar_ready_weight)}
    opt = nn.optim.Adam([p for p in get_parameters(model) if id(p) not in excl], lr=0.03)

    # Synthetic hard ranking problem:
    #   - Positive (index 0): same radical tokens as query, shifted RIGHT by 1 column (elastic warp!)
    #   - Hard neg (index 1): unshifted, 8/9 tokens identical to query, 1 critical radical swapped!
    #   - Easy neg (index 2): random unrelated glyph tokens.
    # Plus Stage-1 scores initially favor the hard negative over the shifted positive!
    q_arr = rng.standard_normal((B, H, W, D)).astype(np.float32)
    c_arr = np.zeros((B, K, H, W, D), dtype=np.float32)
    for b in range(B):
        pos = np.roll(q_arr[b], shift=1, axis=1)
        pos[:, 0, :] = q_arr[b, :, 0, :] * 0.25
        hard_neg = q_arr[b].copy()
        hard_neg[1, 1, :] = -hard_neg[1, 1, :] * 2.5
        easy_neg = rng.standard_normal((H, W, D)).astype(np.float32)
        c_arr[b, 0] = pos
        c_arr[b, 1] = hard_neg
        c_arr[b, 2] = easy_neg

    q_t = Tensor(q_arr.reshape(B, P, D))
    c_t = Tensor(c_arr.reshape(B, K, P, D))
    # Stage-1 bi-encoder mistakenly gives hard_neg a higher score than shifted positive
    s1 = Tensor(np.tile(np.array([[0.70, 0.90, 0.10]], dtype=np.float32), (B, 1)))
    targets = Tensor(np.zeros(B, dtype=np.int32), dtype=dtypes.int32)

    losses = []
    init_gap = None
    final_gap = None
    for step in range(10):
        with Context(TRAINING=1):
            opt.zero_grad()
            out = model.score_candidates(q_t, c_t)
            loss, _ = listwise_rerank_loss(
                out["logit"],
                targets,
                stage1_scores=s1,
                stage1_weight=1.0,
                margin=0.5,
                w_margin=0.5,
                uncertainty=out["uncertainty"],
                w_unc=0.05,
            )
            loss.backward()
            opt.step()
        combined = (out["logit"] + s1).numpy()
        l_val = float(loss.numpy())
        losses.append(l_val)
        gap = float(np.mean(combined[:, 0] - combined[:, 1]))
        if step == 0:
            init_gap = gap
        final_gap = gap

    assert all(np.isfinite(x) for x in losses), f"Non-finite losses: {losses}"
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    assert init_gap is not None and final_gap is not None
    assert final_gap > init_gap, f"Gap failed to improve: {init_gap:.4f} -> {final_gap:.4f}"
    assert final_gap > 0.0, (
        f"Expected positive to flip strictly above hard negative, got final_gap={final_gap:.4f} "
        f"(init_gap={init_gap:.4f}, losses={np.round(losses, 3)})"
    )
