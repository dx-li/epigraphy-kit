"""Unit tests for EpiNet v4 (epigraphy-native architecture in tinygrad 0.14)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from epinet_v4 import (  # noqa: E402
    EpiColBERTSlotAuxHead,
    EpiNetV4,
    StrokeCanonBlock,
    colbert_maxsim_matrix,
    colbert_maxsim_score,
    rerank_global_with_colbert,
    slot_diversity_loss,
)


def test_epinet_v4_param_budget_and_shapes() -> None:
    Tensor.manual_seed(42)
    model = EpiNetV4(in_ch=6, global_dim=128, num_slots=5, slot_dim=64)
    bd = model.param_breakdown()
    assert bd["total"] < 3_000_000, f"EpiNetV4 exceeded 3M param budget: {bd}"
    assert bd["canonicalizer"] > 10_000
    assert bd["colbert_head"] > 1_000

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        out = model(x, training=False)

    g = out["global_emb"].numpy()
    s = out["slots"].numpy()
    a = out["slot_attn"].numpy()
    xc = out["x_canon"].numpy()

    assert g.shape == (2, 128)
    assert s.shape == (2, 5, 64)
    assert a.shape == (2, 5, 64)
    assert xc.shape == (2, 6, 64, 64)

    # Unit L2 norms on global & per-slot embeddings
    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(s, axis=-1), 1.0, atol=1e-4)
    # Softmax spatial attention sums to 1 over H*W
    np.testing.assert_allclose(a.sum(axis=-1), 1.0, atol=1e-4)


def test_epinet_v4_grad_flow_and_no_cone_collapse() -> None:
    Tensor.manual_seed(7)
    # Compact dims for fast cold CPU tinygrad backward compile; full default config is tested in test_epinet_v4_param_budget_and_shapes
    model = EpiNetV4(
        in_ch=6,
        global_dim=128,
        num_slots=5,
        slot_dim=64,
        canon_hidden=16,
        canon_blocks=1,
        dims=(16, 32, 48, 64),
        depths=(1, 1, 1, 1),
        fpn_dim=48,
    )
    aux = EpiColBERTSlotAuxHead(slot_dim=64, num_ids=16, num_idc=13, global_dim=128)

    x_deg = Tensor.randn(4, 6, 32, 32)
    x_cln = Tensor.randn(4, 6, 32, 32)
    ids_t = Tensor((np.random.default_rng(7).random((4, 16)) < 0.2).astype(np.float32))
    idc_t = Tensor(np.array([0, 1, 2, 3], dtype=np.int32), dtype=dtypes.int32)

    with Context(TRAINING=1):
        out = model(x_deg, training=True)
        g = out["global_emb"]
        s = out["slots"]
        a = out["slot_attn"]
        xc = out["x_canon"]

        l_ids, l_idc = aux.losses(s, g, ids_t, idc_t)
        l_div = slot_diversity_loss(a)
        l_rec = StrokeCanonBlock.reconstruction_loss(xc, x_cln)
        loss = l_ids + l_idc + 0.2 * l_div + 0.5 * l_rec
        loss.backward()

    # Check one representative parameter per module in a single realize call
    probes = {
        "canonicalizer": model.canonicalizer.enc.weight,
        "backbone": model.backbone.stem_conv.weight,
        "global_head": model.global_head.fc.weight,
        "colbert_head": model.colbert_head.attn_conv.weight,
    }
    sim_t = (g @ g.T)
    mean_cos_t = (sim_t.sum() - 4.0) / 12.0
    grad_norms = [p.grad.abs().max() for p in probes.values()]
    Tensor.realize(loss, mean_cos_t, *grad_norms)

    mean_cos = float(mean_cos_t.numpy())
    assert abs(mean_cos) < 0.85, f"Unexpected cone collapse at init: mean_cos={mean_cos}"
    assert np.isfinite(float(loss.numpy()))
    for name, gn in zip(probes.keys(), grad_norms):
        val = float(gn.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"


def test_colbert_maxsim_and_rerank() -> None:
    rad = np.eye(4, 64, dtype=np.float32)

    # Query has radicals [0, 1, 2, 3, 0]
    q_slots = np.stack([rad[0], rad[1], rad[2], rad[3], rad[0]])
    # Candidate 0 is a permuted exact match [3, 2, 1, 0, 0] -> MaxSim must be ~1.0!
    g0 = np.stack([rad[3], rad[2], rad[1], rad[0], rad[0]])
    # Candidate 1 shares only 1 radical [0, 0, 0, 0, 0] -> lower MaxSim!
    g1 = np.stack([rad[0]] * 5)
    g_slots = np.stack([g0, g1])

    s_pair = float(colbert_maxsim_score(q_slots, g0, symmetric=True))
    assert s_pair == pytest.approx(1.0, abs=1e-5)

    s_pool = colbert_maxsim_score(q_slots, g_slots, symmetric=True)
    assert s_pool.shape == (2,)
    assert s_pool[0] > s_pool[1]

    s_mat = colbert_maxsim_matrix(np.stack([q_slots]), g_slots, symmetric=True)
    assert s_mat.shape == (1, 2)
    np.testing.assert_allclose(s_mat[0], s_pool, atol=1e-5)

    # Stage-2 reranking flips a close global-cosine miss into rank #1!
    q_glob = np.zeros((1, 128), dtype=np.float32)
    q_glob[0, 0] = 1.0
    g_glob = np.zeros((2, 128), dtype=np.float32)
    g_glob[0, 0] = 0.75; g_glob[0, 1] = np.sqrt(1.0 - 0.75 ** 2)
    g_glob[1, 0] = 0.80; g_glob[1, 1] = np.sqrt(1.0 - 0.80 ** 2)
    idx, scr = rerank_global_with_colbert(
        q_glob, g_glob, np.stack([q_slots]), g_slots, top_k=2, w_colbert=0.5, symmetric=True
    )
    assert idx[0, 0] == 0
    assert scr[0, 0] > scr[0, 1]
