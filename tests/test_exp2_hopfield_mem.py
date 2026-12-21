"""Unit tests for EpiHopfieldNet (Modern Continuous Hopfield + Episodic Head) in tinygrad 0.14."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(REPO_ROOT), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp2_hopfield_mem import (  # noqa: E402
    ContinuousHopfieldLayer,
    EpiHopfieldNet,
    EpisodicSupportAggregator,
    hopfield_diversity_loss,
)


def test_param_budget_and_forward_shapes() -> None:
    Tensor.manual_seed(42)
    model = EpiHopfieldNet(in_ch=6, img_size=64, emb_dim=128)
    bd = model.param_breakdown()
    assert bd["total"] < 2_000_000, f"EpiHopfieldNet exceeded 2.0M param budget: {bd}"
    assert bd["stage1_hopfield16"] > 0 and bd["stage2_hopfield8"] > 0 and bd["episodic_head"] > 0

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        out = model(x, training=False, return_energy=True)

    g = out["global_emb"].numpy()
    assert g.shape == (2, 128)
    assert out["feat16"].shape == (2, 64, 16, 16)
    assert out["feat8"].shape == (2, 192, 8, 8)
    assert out["tokens_8"].shape == (2, 64, 128)
    assert out["hopfield_attn_16"].shape == (2, 4, 256, 256)
    assert out["hopfield_attn_8"].shape == (2, 4, 64, 256)
    assert out["hopfield_energy_16"].shape == (4,)
    assert out["hopfield_energy_8"].shape == (4,)
    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)

    # Exact Hopfield energy trace inside full encoder forward pass is non-increasing
    for key in ("hopfield_energy_16", "hopfield_energy_8"):
        e = out[key].numpy()
        assert np.all(np.isfinite(e)), f"Non-finite energy in {key}: {e}"
        diffs = np.diff(e)
        assert np.all(diffs <= 1e-4), f"Energy increased in {key}: {e} (diffs={diffs})"


def test_hopfield_energy_monotonicity_and_attractor_completion() -> None:
    Tensor.manual_seed(11)
    rng = np.random.default_rng(11)
    layer = ContinuousHopfieldLayer(
        d=32, n_mem=16, n_heads=2, n_iters=4, beta_init=10.0, normalize_keys=True
    )

    # Build well-separated orthogonal-ish unit attractors per head in (n_mem=16, d=32 -> d_h=16)
    eye_16 = np.eye(16, dtype=np.float32)
    q_orth = np.concatenate([eye_16, np.roll(eye_16, 3, axis=1)], axis=1)  # (16, 32)
    layer.xi.assign(Tensor(q_orth)).realize()

    # Corrupt stored attractors with Gaussian noise (SNR ~ 2.0 per dim)
    target_idx = np.array([0, 5, 11, 14])
    clean_keys = layer.effective_keys().numpy()  # (2, 16, 16)
    clean_targets = clean_keys[:, target_idx, :].transpose(1, 0, 2)  # (4, 2, 16)
    noise = rng.normal(0.0, 0.18, size=clean_targets.shape).astype(np.float32)
    noisy_q = Tensor((clean_targets + noise)[:, :, None, :])  # (4, 2, 1, 16)

    u_final, attn, energy_t = layer.retrieve(noisy_q, n_iters=4, return_energy=True)
    Tensor.realize(u_final, attn, energy_t)

    energies = energy_t.numpy()
    assert energies.shape == (5,)
    assert np.all(np.isfinite(energies))
    assert np.all(np.diff(energies) <= 1e-5), f"Hopfield energy rose: {energies}"
    assert energies[-1] < energies[0] - 1e-3, f"Energy failed to drop strictly: {energies}"

    u_np = u_final.numpy()[:, :, 0, :]  # (4, 2, 16)
    err_init = float(np.linalg.norm(noise))
    err_final = float(np.linalg.norm(u_np - clean_targets))
    assert err_final < 0.05 * err_init, f"Failed attractor snap: init={err_init:.4f}, final={err_final:.4f}"

    # Verify attention concentrates sharply onto the exact ground-truth memory slot
    attn_np = attn.numpy()[:, :, 0, :]  # (4, 2, 16)
    for bi, ti in enumerate(target_idx):
        for h in range(2):
            assert int(np.argmax(attn_np[bi, h])) == int(ti)
            assert float(attn_np[bi, h, ti]) > 0.99


def test_hopfield_diversity_loss_penalizes_collapse() -> None:
    rng = np.random.default_rng(3)
    m, d = 16, 16

    # Case 1: Uniform attention + orthogonal keys
    attn_unif = Tensor(np.full((2, 2, 8, m), 1.0 / m, dtype=np.float32))
    q_mat, _ = np.linalg.qr(rng.normal(size=(m, m)).astype(np.float32))
    keys_ortho = Tensor(q_mat.astype(np.float32))

    # Case 2: Collapsed attention onto slot 0 + identical collapsed keys
    attn_col_np = np.zeros((2, 2, 8, m), dtype=np.float32)
    attn_col_np[:, :, :, 0] = 1.0
    attn_col = Tensor(attn_col_np)
    one_vec = rng.normal(size=(1, d)).astype(np.float32)
    keys_col = Tensor(np.repeat(one_vec, m, axis=0))

    l_unif = float(hopfield_diversity_loss(attn_unif, keys_ortho, n_heads=2).numpy())
    l_attn_col = float(hopfield_diversity_loss(attn_col, keys_ortho, n_heads=2).numpy())
    l_key_col = float(hopfield_diversity_loss(attn_unif, keys_col, n_heads=2).numpy())
    l_both_col = float(hopfield_diversity_loss(attn_col, keys_col, n_heads=2).numpy())

    assert l_unif < 0.08, f"Expected near-zero loss for uniform/ortho bank, got {l_unif}"
    assert l_attn_col > l_unif + 0.5, f"Collapsed attn not penalized: {l_attn_col} vs {l_unif}"
    assert l_key_col > l_unif + 0.3, f"Collapsed keys not penalized: {l_key_col} vs {l_unif}"
    assert l_both_col > l_attn_col and l_both_col > l_key_col


def test_episodic_aggregator_permutation_invariance_and_book_mask() -> None:
    Tensor.manual_seed(19)
    rng = np.random.default_rng(19)
    head = EpisodicSupportAggregator(dim=32, n_heads=4, hidden_dim=32, dedup_support_books=True)

    q_np = rng.normal(size=(3, 32)).astype(np.float32)
    sup_np = rng.normal(size=(3, 6, 32)).astype(np.float32)
    mask_np = np.array(
        [
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    q_book = np.array([10, 20, 30], dtype=np.int32)
    s_book = np.array(
        [
            [10, 11, 11, 12, 13, -1],  # slot 0 shares query book 10 (masked!), 1&2 share book 11
            [21, 20, 22, 23, -1, -1],  # slot 1 shares query book 20 (masked!)
            [31, 32, 33, 34, 35, 36],
        ],
        dtype=np.int32,
    )

    with Context(TRAINING=0):
        ref = head(
            Tensor(q_np),
            Tensor(sup_np),
            support_mask=Tensor(mask_np),
            query_book_id=Tensor(q_book, dtype=dtypes.int32),
            support_book_ids=Tensor(s_book, dtype=dtypes.int32),
        )
        # Apply random permutation across support axis K_sup
        perm = np.array([4, 2, 5, 0, 3, 1])
        permed = head(
            Tensor(q_np),
            Tensor(sup_np[:, perm, :]),
            support_mask=Tensor(mask_np[:, perm]),
            query_book_id=Tensor(q_book, dtype=dtypes.int32),
            support_book_ids=Tensor(s_book[:, perm], dtype=dtypes.int32),
        )

        # Corrupt the same-book duplicate slot with extreme values — output must NOT change!
        sup_poison = sup_np.copy()
        sup_poison[0, 0, :] = 1e6
        sup_poison[1, 1, :] = -1e6
        poisoned = head(
            Tensor(q_np),
            Tensor(sup_poison),
            support_mask=Tensor(mask_np),
            query_book_id=Tensor(q_book, dtype=dtypes.int32),
            support_book_ids=Tensor(s_book, dtype=dtypes.int32),
        )

    np.testing.assert_allclose(ref["score"].numpy(), permed["score"].numpy(), atol=1e-5)
    np.testing.assert_allclose(ref["aggregated"].numpy(), permed["aggregated"].numpy(), atol=1e-5)
    np.testing.assert_allclose(ref["proto_cos"].numpy(), permed["proto_cos"].numpy(), atol=1e-5)
    np.testing.assert_allclose(
        ref["attn_weights"].numpy()[:, perm], permed["attn_weights"].numpy(), atol=1e-5
    )

    # Same-book exemplar receives strictly 0 attention and poisoning has zero effect
    assert float(ref["attn_weights"].numpy()[0, 0]) == 0.0
    assert float(ref["attn_weights"].numpy()[1, 1]) == 0.0
    np.testing.assert_allclose(ref["score"].numpy(), poisoned["score"].numpy(), atol=1e-5)
    np.testing.assert_allclose(ref["aggregated"].numpy(), poisoned["aggregated"].numpy(), atol=1e-5)

    # All-masked row gracefully returns 0.0 score with finite values (zero NaN)
    with Context(TRAINING=0):
        empty_out = head(
            Tensor(q_np[:1]),
            Tensor(sup_np[:1]),
            support_mask=Tensor(np.zeros((1, 6), dtype=np.float32)),
        )
    assert float(empty_out["has_valid"].numpy()[0]) == 0.0
    assert float(empty_out["score"].numpy()[0]) == 0.0
    assert np.all(np.isfinite(empty_out["aggregated"].numpy()))


def test_bnneck_isotropy_and_end_to_end_gradients() -> None:
    Tensor.manual_seed(7)
    model = EpiHopfieldNet(
        in_ch=6,
        img_size=32,
        dims=(16, 32, 48),
        n_mem_16=16,
        n_mem_8=16,
        n_heads=4,
        n_iters=2,
        n_loops_16=1,
        n_loops_8=2,
        stage3_depth=1,
        emb_dim=128,
        episodic_hidden=32,
    )

    # Deliberately shifted positive input mimics cone-collapse hazard (#126)
    x = Tensor.rand(8, 6, 32, 32) + 2.0
    sup = Tensor.randn(8, 4, 128)
    targets = Tensor(np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float32))

    with Context(TRAINING=1):
        out = model(x, training=True)
        emb = out["global_emb"]
        ep_out = model.score_support(emb, sup)
        div_loss = model.diversity_loss(out)
        # Binary logistic loss on episodic match logits + memory diversity regularizer
        ep_loss = (ep_out["score"].softplus() - targets * ep_out["score"]).mean()
        loss = ep_loss + 0.1 * div_loss
        loss.backward()

    sim = emb @ emb.T
    mean_cos_t = (sim.sum() - 8.0) / 56.0
    probes = {
        "stem_c1": model.stem.c1.weight,
        "xi_16": model.stage1.hopfield.xi,
        "beta_16": model.stage1.hopfield.raw_beta,
        "gate_16": model.stage1.hopfield.gate,
        "xi_8": model.stage2.hopfield.xi,
        "beta_8": model.stage2.hopfield.raw_beta,
        "stage3_pw": model.s3_blocks[0].pw1.weight,
        "neck_fc": model.neck_fc.weight,
        "bn_weight": model.bn.weight,
        "ep_q_proj": model.episodic_head.q_proj.weight,
        "ep_k_proj": model.episodic_head.k_proj.weight,
        "ep_score_fc1": model.episodic_head.score_fc1.weight,
    }
    grad_norms = [p.grad.abs().max() for p in probes.values()]
    bn_upd = model.bn_updates()
    assert len(bn_upd) == 2
    Tensor.realize(loss, mean_cos_t, *grad_norms, *bn_upd)

    mean_cos = float(mean_cos_t.numpy())
    assert abs(mean_cos) < 0.25, f"BNNeck1d failed isotropy check: mean_cos={mean_cos:.4f}"
    assert np.isfinite(float(loss.numpy()))
    for name, gn in zip(probes.keys(), grad_norms):
        val = float(gn.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"

    # Verify BN running stats updated cleanly
    assert float(model.bn.running_mean.abs().sum().numpy()) > 0.0
