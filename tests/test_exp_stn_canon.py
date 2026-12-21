"""Fast CPU unit tests for EpiSTN (training/exp_stn_canon.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_stn_canon import (  # noqa: E402
    BoundedSTN,
    EpiSTN,
    SteerableConvStem,
    affine_grid_sample,
    stn_reg_loss,
)


def test_bounded_stn_identity_preserves_input_exact() -> None:
    Tensor.manual_seed(0)
    stn = BoundedSTN(in_ch=6, loc_ch=16)
    x = Tensor.randn(2, 6, 16, 16)
    x_canon, params = stn(x)

    theta_np = params["theta"].numpy()
    eye_2x3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(theta_np[0], eye_2x3, atol=1e-6)
    np.testing.assert_allclose(theta_np[1], eye_2x3, atol=1e-6)

    # Exact preservation of input tensor
    np.testing.assert_allclose(x_canon.numpy(), x.numpy(), atol=1e-5)

    # Zero regularization loss at identity
    reg = float(stn_reg_loss(params).numpy())
    assert abs(reg) < 1e-10


def test_bounded_stn_prevents_collapse_under_extreme_logits() -> None:
    Tensor.manual_seed(1)
    stn = BoundedSTN(
        in_ch=4,
        loc_ch=8,
        max_log_scale=0.25,
        max_log_aspect=0.35,
        max_shear=0.30,
        max_rot_deg=18.0,
        max_shift=0.20,
    )
    # Force huge saturated logits (alternating -100 / +100)
    stn.loc_fc2.bias = Tensor([-100.0, 100.0, 100.0, -100.0, 100.0, -100.0])

    x = Tensor.randn(2, 4, 16, 16)
    x_canon, params = stn(x)
    xc_np = x_canon.numpy()
    assert np.all(np.isfinite(xc_np))

    ls = params["log_scale"].numpy()
    la = params["log_aspect"].numpy()
    sh = params["shear"].numpy()
    rot = params["rot"].numpy()
    tx = params["tx"].numpy()
    ty = params["ty"].numpy()

    assert np.all(np.abs(ls) <= 0.25 + 1e-5)
    assert np.all(np.abs(la) <= 0.35 + 1e-5)
    assert np.all(np.abs(sh) <= 0.30 + 1e-5)
    assert np.all(np.abs(rot) <= math.radians(18.0) + 1e-5)
    assert np.all(np.abs(tx) <= 0.20 + 1e-5)
    assert np.all(np.abs(ty) <= 0.20 + 1e-5)

    # Determinant must remain strictly positive (no collapse or mirror flip)
    th = params["theta"].numpy()
    det = th[:, 0, 0] * th[:, 1, 1] - th[:, 0, 1] * th[:, 1, 0]
    assert np.all(det >= math.exp(-2.0 * 0.25) - 1e-4)

    # Pure grid_sample identity sanity check on non-square input
    rect = Tensor.randn(1, 2, 12, 20)
    eye = Tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    np.testing.assert_allclose(affine_grid_sample(rect, eye).numpy(), rect.numpy(), atol=1e-5)


def test_steerable_conv_stem_shapes_and_zero_extra_params() -> None:
    Tensor.manual_seed(2)
    stem = SteerableConvStem(in_ch=6, out_ch=16, kernel_size=5, angles_deg=(-12.0, -6.0, 0.0, 6.0, 12.0))

    # Only base 5x5 weight (16*6*25=2400) + bias (16) + LayerNorm2d (32) = 2448 params!
    total_params = int(sum(int(np.prod(p.shape)) for p in get_parameters(stem)))
    expected = 16 * 6 * 25 + 16 + 2 * 16
    assert total_params == expected, f"Expected {expected} params (0 extra for angles), got {total_params}"

    # Center angle (0 deg) must equal base kernel exactly
    k_bank = stem.rotated_kernels().numpy()
    assert k_bank.shape == (5, 16, 6, 5, 5)
    np.testing.assert_allclose(k_bank[2], stem.weight.numpy(), atol=1e-6)

    x = Tensor.randn(2, 6, 16, 16)
    y_all = stem(x, return_all_angles=True).numpy()
    assert y_all.shape == (2, 5, 16, 16, 16)

    y = stem(x).numpy()
    assert y.shape == (2, 16, 16, 16)
    assert np.all(np.isfinite(y))


def test_epistn_param_budget_shapes_and_finite_grads() -> None:
    Tensor.manual_seed(3)
    model = EpiSTN(in_ch=6, emb_dim=128)
    bd = model.param_breakdown()
    assert bd["total"] < 3_000_000, f"EpiSTN exceeded 3M param budget: {bd}"

    # Small 32x32 batch keeps CPU test well under 2s while exercising all 4 downsamples (32->16->8->4->2)
    x = Tensor.randn(2, 6, 32, 32)
    out = model(x, return_dict=True)
    emb = out["emb"]
    reg = stn_reg_loss(out["stn_params"])

    # Push embeddings apart + penalize warp so gradients flow everywhere (incl. STN!)
    loss = (emb[0] * emb[1]).sum() + emb.sum() * 0.1 + 0.5 * reg
    loss.backward()

    emb_np = emb.numpy()
    assert emb_np.shape == (2, 128)
    np.testing.assert_allclose(np.linalg.norm(emb_np, axis=-1), 1.0, atol=1e-4)

    for name, module in [
        ("stn", model.stn),
        ("steerable_stem", model.stem),
        ("canon_backbone", model.canon_stages),
        ("raw_branch", model.raw_blocks),
        ("fusion_cond", model.cond_gate),
        ("neck", model.neck),
    ]:
        grads = [p.grad for p in get_parameters(module) if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        max_g = max(float(g.abs().max().numpy()) for g in grads)
        assert np.isfinite(max_g), f"Non-finite gradient in {name}: {max_g}"
        # stn.loc_fc2 starts at zero so earlier layers in stn receive 0 on step 0,
        # while loc_fc2 itself MUST receive a nonzero gradient!
        if name == "stn":
            assert model.stn.loc_fc2.weight.grad is not None
            fc2_g = float(model.stn.loc_fc2.weight.grad.abs().max().numpy())
            assert np.isfinite(fc2_g) and fc2_g > 0.0, f"Zero/NaN grad on STN loc_fc2: {fc2_g}"
        else:
            assert max_g > 0.0, f"Zero gradient in {name}"
