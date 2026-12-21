"""Tiny DEV=CPU unit tests for training/exp_metric_losses.py (<2s total)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["DEV"] = "CPU"

import numpy as np
import pytest
from tinygrad import Tensor, dtypes

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_metric_losses import (  # noqa: E402
    HierarchicalRadiusLoss,
    MultiSimilarityHardLoss,
    ProxyAnchorLoss,
    SinkhornSetMatchLoss,
    compute_long_tail_margins,
    poincare_project,
)


def _tensor_grad(arr: np.ndarray) -> Tensor:
    t = Tensor(arr)
    t.requires_grad = True
    return t


def _assert_finite_grad(t: Tensor, name: str) -> np.ndarray:
    assert t.grad is not None, f"Missing gradient for {name}"
    g = t.grad.numpy()
    assert np.all(np.isfinite(g)), f"Non-finite gradient for {name}: {g}"
    return g


def test_proxy_anchor_multi_proxy_and_long_tail_margin() -> None:
    Tensor.manual_seed(11)
    counts = np.array([1, 2, 10, 50, 200, 1000], dtype=np.float32)
    margins = compute_long_tail_margins(counts, m_min=0.05, m_max=0.25).numpy()
    # Rare headwords must strictly get larger margins than frequent ones
    assert margins[0] > margins[-1]
    assert margins[0] == pytest.approx(0.25, abs=1e-5)
    assert margins[-1] == pytest.approx(0.05, abs=1e-5)

    for agg in ("max", "lse"):
        loss_fn = ProxyAnchorLoss(
            num_classes=6,
            emb_dim=8,
            num_subcenters=3,
            class_counts=counts,
            subcenter_agg=agg,
        )
        emb = Tensor.randn(4, 8).contiguous()
        emb.requires_grad = True
        labels = Tensor(np.array([0, 0, 2, 5], dtype=np.int32), dtype=dtypes.int32)
        loss = loss_fn(emb, labels)
        val = float(loss.numpy())
        assert np.isfinite(val) and val > 0.0
        loss.backward()
        _assert_finite_grad(emb, f"emb[{agg}]")
        _assert_finite_grad(loss_fn.proxies, f"proxies[{agg}]")


def test_proxy_anchor_stability_degenerate_inputs() -> None:
    loss_fn = ProxyAnchorLoss(num_classes=4, emb_dim=6, num_subcenters=2)
    labels = Tensor(np.array([0, 0, 1, 1], dtype=np.int32), dtype=dtypes.int32)

    identical = np.tile(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    orthogonal = np.eye(4, 6, dtype=np.float32)
    collapsed = np.zeros((4, 6), dtype=np.float32)

    for name, arr in [("identical", identical), ("orthogonal", orthogonal), ("collapsed", collapsed)]:
        loss_fn.proxies.grad = None
        emb = _tensor_grad(arr)
        loss = loss_fn(emb, labels)
        val = float(loss.numpy())
        assert np.isfinite(val), f"Non-finite ProxyAnchorLoss for {name}: {val}"
        loss.backward()
        _assert_finite_grad(emb, f"emb[{name}]")
        _assert_finite_grad(loss_fn.proxies, f"proxies[{name}]")


def test_multi_similarity_sharper_gradient_on_hard_vs_easy_negatives() -> None:
    # Anchor 0 & positive 1 near [1, 0, 0, 0]
    # Hard negative 2 at cos ~ 0.85, Easy negative 3 at cos ~ 0.0
    arr = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.95, 0.31225, 0.0, 0.0],
            [0.85, 0.52678, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    labels = Tensor(np.array([0, 0, 1, 2], dtype=np.int32), dtype=dtypes.int32)

    loss_fn = MultiSimilarityHardLoss(alpha=2.0, beta=50.0, base=0.5, eps=0.1, use_relative_mining=False)
    emb = _tensor_grad(arr)
    loss = loss_fn(emb, labels)
    val = float(loss.numpy())
    assert np.isfinite(val) and val > 0.0
    loss.backward()
    g = _assert_finite_grad(emb, "ms_emb")

    hard_norm = float(np.linalg.norm(g[2]))
    easy_norm = float(np.linalg.norm(g[3]))
    assert hard_norm > easy_norm * 10.0, f"Expected sharper hard-neg grad: hard={hard_norm}, easy={easy_norm}"

    # Verify strict relative-similarity mining and alias group masking are NaN-free
    mined_fn = MultiSimilarityHardLoss(alpha=2.0, beta=50.0, base=0.5, eps=0.1, use_relative_mining=True)
    emb2 = _tensor_grad(arr)
    groups = Tensor(np.array([10, 11, 10, 12], dtype=np.int32), dtype=dtypes.int32)
    loss2 = mined_fn(emb2, labels, group_ids=groups)
    assert np.isfinite(float(loss2.numpy()))
    loss2.backward()
    _assert_finite_grad(emb2, "ms_mined_emb")


def test_multi_similarity_stability_degenerate_inputs() -> None:
    loss_fn = MultiSimilarityHardLoss()
    labels = Tensor(np.array([0, 0, 1, 1], dtype=np.int32), dtype=dtypes.int32)

    for name, arr in [
        ("identical", np.ones((4, 6), dtype=np.float32)),
        ("orthogonal", np.eye(4, 6, dtype=np.float32)),
        ("collapsed", np.zeros((4, 6), dtype=np.float32)),
    ]:
        emb = _tensor_grad(arr)
        loss = loss_fn(emb, labels)
        assert np.isfinite(float(loss.numpy())), f"Non-finite MS loss for {name}"
        loss.backward()
        _assert_finite_grad(emb, f"ms[{name}]")


def test_sinkhorn_doubly_stochastic_and_same_lt_random() -> None:
    rng = np.random.default_rng(123)
    B, M, D = 2, 5, 8
    q_np = rng.standard_normal((B, M, D)).astype(np.float32)
    perm = rng.permutation(M)
    k_same_np = q_np[:, perm, :]
    k_rand_np = rng.standard_normal((B, M, D)).astype(np.float32)

    ot = SinkhornSetMatchLoss(eps=0.05, n_iters=20)
    q = _tensor_grad(q_np)
    k_same = _tensor_grad(k_same_np)
    k_rand = _tensor_grad(k_rand_np)

    P = ot.transport_plan(q, k_same).numpy()
    assert P.shape == (B, M, M)
    assert np.all(P >= 0.0)
    # Scaled by M, transport plan is doubly stochastic (rows & cols sum to 1)
    np.testing.assert_allclose(P.sum(axis=2) * M, 1.0, atol=1e-3)
    np.testing.assert_allclose(P.sum(axis=1) * M, 1.0, atol=1e-3)

    l_same = ot(q, k_same)
    l_rand = ot(q, k_rand)
    v_same = float(l_same.numpy())
    v_rand = float(l_rand.numpy())
    assert np.isfinite(v_same) and np.isfinite(v_rand)
    assert v_same < v_rand, f"Expected same < random OT cost: same={v_same}, rand={v_rand}"

    l_rand.backward()
    _assert_finite_grad(q, "sinkhorn_q")
    _assert_finite_grad(k_rand, "sinkhorn_k")


@pytest.mark.parametrize("geometry", ["poincare", "lorentz", "cosine"])
def test_hierarchical_radius_loss_geometries_and_stability(geometry: str) -> None:
    Tensor.manual_seed(23)
    counts = np.array([2, 10, 50, 200], dtype=np.float32)
    loss_fn = HierarchicalRadiusLoss(
        num_classes=4,
        emb_dim=6,
        geometry=geometry,
        curvature=1.0,
        radius_weight=0.2,
        class_counts=counts,
    )
    labels = Tensor(np.array([0, 1, 2, 3], dtype=np.int32), dtype=dtypes.int32)

    if geometry == "poincare":
        big = Tensor(np.full((4, 6), 10.0, dtype=np.float32))
        proj = poincare_project(big, c=1.0).numpy()
        assert np.all(np.linalg.norm(proj, axis=-1) < 1.0)

    for name, arr in [
        ("random", np.random.default_rng(7).standard_normal((4, 6)).astype(np.float32) * 0.5),
        ("identical", np.full((4, 6), 0.3, dtype=np.float32)),
        ("orthogonal", np.eye(4, 6, dtype=np.float32) * 0.5),
        ("collapsed", np.zeros((4, 6), dtype=np.float32)),
    ]:
        loss_fn.prototypes.grad = None
        emb = _tensor_grad(arr)
        loss = loss_fn(emb, labels)
        val = float(loss.numpy())
        assert np.isfinite(val) and val >= 0.0, f"Bad {geometry} loss on {name}: {val}"
        loss.backward()
        _assert_finite_grad(emb, f"{geometry}_emb[{name}]")
        _assert_finite_grad(loss_fn.prototypes, f"{geometry}_proto[{name}]")
