"""Unit tests for EpiNet v6 (`EpiFourierIDSLoop`) in tinygrad 0.14."""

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
from epinet_v6_loop import EpiFourierIDSLoop, compute_v6_aux_loss  # noqa: E402


def test_epinet_v6_param_budget_and_tts_loops() -> None:
    Tensor.manual_seed(42)
    model = EpiFourierIDSLoop(in_ch=6, emb_dim=128, n_loops=3, n_mem=128, pool_mode="pyramid")
    bd = model.param_breakdown()
    assert bd["total"] < 1_800_000, f"EpiFourierIDSLoop exceeded 1.8M param budget: {bd}"
    assert bd["loop_dct"] > 0 and bd["loop_hopfield"] > 0 and bd["haar_stem_active"] > 0

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        for t_loops in (1, 2, 4):
            out = model(x, training=False, n_loops=t_loops)
            g = out["global_emb"].numpy()
            assert g.shape == (2, 128)
            assert out["feat8"].shape == (2, 192, 8, 8)
            assert out["op_logits"].shape == (2, 12)
            assert out["x_recon"].shape == (2, 6, 64, 64)
            np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)


def test_epinet_v6_isotropy_and_all_trainable_grads() -> None:
    Tensor.manual_seed(7)
    model = EpiFourierIDSLoop(
        in_ch=6,
        img_size=64,
        dims=(24, 48, 64),
        depths=(1, 1),
        band_ch=16,
        slot_dim=32,
        emb_dim=128,
        n_loops=2,
        n_mem=32,
        hopfield_heads=4,
        hopfield_iters=2,
        pool_mode="pyramid",
    )
    ids_head = AuxiliaryIDSHead(emb_dim=128, num_ids=16, num_idc=13)
    # Capture trainable_parameters BEFORE first training=True forward
    trainable = model.trainable_parameters()

    x_deg = Tensor.randn(4, 6, 64, 64)
    x_cln = Tensor.randn(4, 6, 64, 64)
    ids_t = Tensor((np.random.default_rng(7).random((4, 16)) < 0.2).astype(np.float32))
    idc_t = Tensor(np.array([0, 1, 2, 3], dtype=np.int32), dtype=dtypes.int32)

    with Context(TRAINING=1):
        out = model(x_deg, training=True, n_loops=2)
        g = out["global_emb"]
        aux_loss, _ = compute_v6_aux_loss(
            model, out, idc_targets=idc_t, ids_targets=ids_t, ids_head=ids_head, x_clean=x_cln
        )
        loss = aux_loss + g.square().mean() * 0.1
        loss.backward()

    # Every single parameter in trainable_parameters() must have a non-None gradient!
    missing = [i for i, p in enumerate(trainable) if p.grad is None]
    assert len(missing) == 0, f"Found {len(missing)} trainable params with grad=None: {missing[:10]}"

    sim_t = g @ g.T
    mean_cos_t = (sim_t.sum() - 4.0) / 12.0
    probes = {
        "haar_gate": model.haar_stem.freq_gate.fc1.weight,
        "loop_dct": model.loop_dct.gate_re,
        "inj_gate": model.inj_gate,
        "hopfield_xi": model.loop_hopfield.xi,
        "idc_router": model.router.op_fc2.weight,
        "tree_mixer": model.mixer.op_table,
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
