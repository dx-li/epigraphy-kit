"""Unit tests for EpiNet v5 (`EpiFourierIDS`) in tinygrad 0.14."""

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

from epinet_models import AuxiliaryIDSHead  # noqa: E402
from epinet_v5 import EpiFourierIDS, compute_v5_aux_loss  # noqa: E402


def test_epinet_v5_param_budget_and_shapes() -> None:
    Tensor.manual_seed(42)
    model = EpiFourierIDS(in_ch=6, emb_dim=128, pool_mode="pyramid")
    bd = model.param_breakdown()
    assert bd["total"] < 2_000_000, f"EpiFourierIDS exceeded 2M param budget: {bd}"
    assert bd["haar_stem"] > 0 and bd["idc_router"] > 0 and bd["tree_mixer"] > 0

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        out = model(x, training=False)

    g = out["global_emb"].numpy()
    assert g.shape == (2, 128)
    assert out["op_logits"].shape == (2, 12)
    assert out["radical_slots"].shape == (2, 3, 128)
    assert out["band_gates"].shape == (2, 4)
    assert out["x_recon"].shape == (2, 6, 64, 64)

    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)
    np.testing.assert_allclose(out["op_probs"].numpy().sum(axis=-1), 1.0, atol=1e-4)


def test_epinet_v5_isotropy_and_grad_flow() -> None:
    Tensor.manual_seed(7)
    # Compact dims for fast cold CPU backward compile; full default config tested above
    model = EpiFourierIDS(
        in_ch=6,
        img_size=64,
        dims=(24, 48, 64),
        depths=(1, 1, 1),
        band_ch=16,
        slot_dim=32,
        emb_dim=128,
        pool_mode="pyramid",
    )
    ids_head = AuxiliaryIDSHead(emb_dim=128, num_ids=16, num_idc=13)

    x_deg = Tensor.randn(4, 6, 64, 64)
    x_cln = Tensor.randn(4, 6, 64, 64)
    ids_t = Tensor((np.random.default_rng(7).random((4, 16)) < 0.2).astype(np.float32))
    idc_t = Tensor(np.array([0, 1, 2, 3], dtype=np.int32), dtype=dtypes.int32)

    with Context(TRAINING=1):
        out = model(x_deg, training=True)
        g = out["global_emb"]
        aux_loss, _ = compute_v5_aux_loss(
            out, idc_targets=idc_t, ids_targets=ids_t, ids_head=ids_head, x_clean=x_cln
        )
        loss = aux_loss + (g.square().mean() * 0.1)
        loss.backward()

    # Check BNNeck1d prevents cone collapse + gradients flow through every component
    sim_t = g @ g.T
    mean_cos_t = (sim_t.sum() - 4.0) / 12.0
    probes = {
        "haar_gate": model.haar_stem.freq_gate.fc1.weight,
        "dct_block": model.stage2[0].gate_re,
        "idc_router": model.router.op_fc2.weight,
        "tree_mixer": model.mixer.op_table,
        "pyramid_head": model.pyr_fc.weight,
        "bn_neck": model.bn.weight,
    }
    grad_norms = [p.grad.abs().max() for p in probes.values()]
    Tensor.realize(loss, mean_cos_t, *grad_norms)

    mean_cos = float(mean_cos_t.numpy())
    assert abs(mean_cos) < 0.6, f"Unexpected cone collapse at init: mean_cos={mean_cos}"
    assert np.isfinite(float(loss.numpy()))
    for name, gn in zip(probes.keys(), grad_norms):
        val = float(gn.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"
