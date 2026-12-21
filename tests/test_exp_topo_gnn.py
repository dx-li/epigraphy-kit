"""Fast CPU unit tests for EpiTopoGNN (tinygrad 0.14+, <2s with DEV=CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_topo_gnn import (  # noqa: E402
    EpiTopoGNN,
    TopoMPNNLayer,
    compute_relative_edge_features,
    node_diversity_loss,
    rerank_with_topo_matcher,
    sinkhorn_match_numpy,
    sinkhorn_node_match_score,
    soft_chamfer_match_numpy,
    soft_chamfer_match_score,
)


def _make_tiny_model(**overrides) -> EpiTopoGNN:
    """Compact EpiTopoGNN config for sub-second CPU unit tests."""
    cfg = dict(
        in_ch=6,
        base_ch=16,
        feat_ch=24,
        feat_stride=2,
        num_nodes=8,
        node_dim=32,
        node_desc_dim=64,
        global_dim=128,
        num_layers=2,
        num_heads=4,
    )
    cfg.update(overrides)
    return EpiTopoGNN(**cfg)


def test_default_param_budget_under_3m() -> None:
    Tensor.manual_seed(0)
    model = EpiTopoGNN()
    bd = model.param_breakdown()
    assert bd["total"] < 3_000_000, f"Exceeded 3M param budget: {bd}"
    assert bd["cnn_stem"] > 0
    assert bd["graph_extractor"] > 0
    assert bd["mpnn"] > 0
    assert bd["heads"] > 0


def test_forward_shapes_norms_and_4ch_compat() -> None:
    Tensor.manual_seed(42)
    model = _make_tiny_model(in_ch=6, num_nodes=16)
    x = Tensor.randn(2, 6, 32, 32)
    out = model(x)

    g = out["global_emb"].numpy()
    nd = out["node_desc"].numpy()
    coords = out["coords"].numpy()
    attn = out["attn"].numpy()
    edge_feats = out["edge_feats"].numpy()

    assert g.shape == (2, 128)
    assert nd.shape == (2, 16, 64)
    assert coords.shape == (2, 16, 2)
    assert attn.shape == (2, 16, 16 * 16)
    assert edge_feats.shape == (2, 16, 16, 6)

    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(nd, axis=-1), 1.0, atol=1e-4)
    np.testing.assert_allclose(attn.sum(axis=-1), 1.0, atol=1e-4)
    assert np.all((coords >= -1e-5) & (coords <= 1.0 + 1e-5))

    # 4-ch input compatibility via zero-parameter topology prior derivation
    model4 = _make_tiny_model(in_ch=4, num_nodes=8)
    out4 = model4(Tensor.rand(2, 4, 32, 32))
    assert out4["global_emb"].shape == (2, 128)
    assert out4["node_desc"].shape == (2, 8, 64)


def test_edge_features_and_bias_translation_invariance() -> None:
    Tensor.manual_seed(11)
    rng = np.random.default_rng(11)
    base = rng.uniform(0.05, 0.75, size=(2, 12, 2)).astype(np.float32)
    shift = np.array([[[0.37, -0.52]]], dtype=np.float32)

    ef1 = compute_relative_edge_features(Tensor(base))
    ef2 = compute_relative_edge_features(Tensor(base + shift))
    np.testing.assert_allclose(ef1.numpy(), ef2.numpy(), atol=1e-5)

    layer = TopoMPNNLayer(node_dim=32, num_heads=4, edge_dim=6, edge_hidden=16)
    b1 = layer.compute_edge_bias(ef1).numpy()
    b2 = layer.compute_edge_bias(ef2).numpy()
    np.testing.assert_allclose(b1, b2, atol=1e-5)


def test_end_to_end_finite_gradients() -> None:
    Tensor.manual_seed(7)
    model = _make_tiny_model(in_ch=6, num_nodes=8, node_dim=32)
    x = Tensor.randn(2, 6, 32, 32)
    out = model(x)

    # Combine global, graph-matcher, and node-diversity losses so every branch gets grads
    l_glob = (out["global_emb"][0] * out["global_emb"][1]).sum()
    l_sink = sinkhorn_node_match_score(
        out["node_desc"][0:1],
        out["node_desc"][1:2],
        q_coords=out["coords"][0:1],
        g_coords=out["coords"][1:2],
        iters=3,
        tau=0.2,
        geo_weight=0.1,
    ).mean()
    l_div = node_diversity_loss(out["attn"])
    loss = l_glob + l_sink + 0.5 * l_div
    loss.backward()

    for name, module in [
        ("cnn_stem", model.cnn_stem),
        ("graph_extractor", model.graph_extractor),
        ("mpnn", model.mpnn),
        ("node_desc_head", model.node_desc_head),
    ]:
        grads = [p.grad for p in get_parameters(module) if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        max_g = max(float(g_t.abs().max().numpy()) for g_t in grads)
        assert np.isfinite(max_g) and max_g > 0.0, f"Invalid gradient in {name}: {max_g}"


def test_graph_matchers_self_greater_than_random_and_rerank() -> None:
    rng = np.random.default_rng(99)
    n, d = 16, 64

    def _rand_unit(shape):
        arr = rng.standard_normal(shape).astype(np.float32)
        return arr / np.linalg.norm(arr, axis=-1, keepdims=True)

    q = _rand_unit((n, d))
    # Permuted copy of q represents the same stroke graph topology
    perm = rng.permutation(n)
    q_perm = q[perm]
    other = _rand_unit((n, d))

    # Tinygrad differentiable matchers: self (permuted) > random
    tq = Tensor(q[None])
    tqp = Tensor(q_perm[None])
    to = Tensor(other[None])

    sc_self = float(soft_chamfer_match_score(tq, tqp, tau=0.05).numpy()[0])
    sc_rand = float(soft_chamfer_match_score(tq, to, tau=0.05).numpy()[0])
    assert sc_self > sc_rand + 0.3

    sk_self = float(sinkhorn_node_match_score(tq, tqp, iters=6, tau=0.05).numpy()[0])
    sk_rand = float(sinkhorn_node_match_score(tq, to, iters=6, tau=0.05).numpy()[0])
    assert sk_self > sk_rand + 0.3

    # NumPy reranking helpers agree and flip a close global miss to rank #1
    cand_nodes = np.stack([q_perm, other], axis=0)
    np_sc = soft_chamfer_match_numpy(q, cand_nodes)
    np_sk = sinkhorn_match_numpy(q, cand_nodes, iters=6, tau=0.05)
    assert np_sc[0] == pytest.approx(1.0, abs=1e-4)
    assert np_sk[0] > 0.9
    assert np_sc[0] > np_sc[1] + 0.3
    assert np_sk[0] > np_sk[1] + 0.3

    q_glob = np.zeros((1, 128), dtype=np.float32)
    q_glob[0, 0] = 1.0
    g_glob = np.zeros((2, 128), dtype=np.float32)
    g_glob[0, 0] = 0.72
    g_glob[0, 1] = np.sqrt(1.0 - 0.72**2)
    g_glob[1, 0] = 0.78
    g_glob[1, 1] = np.sqrt(1.0 - 0.78**2)
    idx, scr = rerank_with_topo_matcher(
        q_glob, g_glob, q[None], cand_nodes, top_k=2, w_graph=0.5, mode="sinkhorn", tau=0.05
    )
    assert idx[0, 0] == 0
    assert scr[0, 0] > scr[0, 1]
