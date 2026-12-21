"""Unit tests for EpiScanSSM (Calligraphy-Aligned 6-Way 2D Selective SSM) in tinygrad 0.14."""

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

from exp2_axial_ssm import (  # noqa: E402
    CalligraphyScan2D,
    EpiScanSSM,
    selective_scan_1d,
    skew_diag_2d,
    unskew_diag_2d,
)


def _ref_sequential_scan_numpy(a: np.ndarray, x: np.ndarray, dim: int = 1) -> np.ndarray:
    """Exact float64 sequential reference loop for h_t = a_t * h_{t-1} + x_t."""
    a64 = np.moveaxis(a.astype(np.float64), dim, 0)
    x64 = np.moveaxis(x.astype(np.float64), dim, 0)
    out = np.empty_like(x64)
    h = np.zeros_like(x64[0])
    for t in range(x64.shape[0]):
        h = a64[t] * h + x64[t]
        out[t] = h
    return np.moveaxis(out, 0, dim).astype(np.float32)


def test_selective_scan_1d_parity_with_numpy() -> None:
    rng = np.random.default_rng(42)
    max_err = 0.0
    # Test power-of-2 L=256 (16x16), non-power-of-2 L=13 & L=496 (diag), and L=1
    for shape, dim in [
        ((2, 256, 8), 1),
        ((2, 3, 496, 4), 2),
        ((3, 13, 5), 1),
        ((4, 1, 6), 1),
    ]:
        a_np = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
        x_np = rng.standard_normal(size=shape).astype(np.float32)
        ref = _ref_sequential_scan_numpy(a_np, x_np, dim=dim)
        got = selective_scan_1d(Tensor(a_np), Tensor(x_np), dim=dim).numpy()
        assert got.shape == ref.shape
        err = float(np.max(np.abs(got - ref)))
        max_err = max(max_err, err)
        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Edge case: pure accumulation (a_t == 1.0 everywhere) over L=256
    a_ones = np.ones((2, 256, 4), dtype=np.float32)
    x_np = rng.standard_normal((2, 256, 4)).astype(np.float32)
    ref_sum = np.cumsum(x_np.astype(np.float64), axis=1).astype(np.float32)
    got_sum = selective_scan_1d(Tensor(a_ones), Tensor(x_np), dim=1).numpy()
    np.testing.assert_allclose(got_sum, ref_sum, atol=1e-4, rtol=1e-4)
    assert max_err < 1e-4


def test_diag_skew_roundtrip_and_direction_order() -> None:
    rng = np.random.default_rng(7)
    # Verify exact invertibility on both square (16x16) and rectangular (3x5) grids
    for h, w in [(16, 16), (3, 5)]:
        arr = rng.standard_normal((2, 3, h, w)).astype(np.float32)
        t = Tensor(arr)
        for flip_w in (False, True):
            rt = unskew_diag_2d(skew_diag_2d(t, flip_w=flip_w), h, w, flip_w=flip_w).numpy()
            np.testing.assert_allclose(rt, arr, atol=1e-6)

    # Verify diagonal stroke order on 4x4 grid encoded by r*10 + c
    grid = (np.arange(4)[:, None] * 10 + np.arange(4)[None, :]).astype(np.float32)
    pie_seq = skew_diag_2d(Tensor(grid), flip_w=False).numpy()
    na_seq = skew_diag_2d(Tensor(grid), flip_w=True).numpy()
    # Anti-diagonal s=3 must visit (0,3)->(1,2)->(2,1)->(3,0) consecutively (Pie 撇)
    s3 = pie_seq[3 * 4 : 4 * 4]
    np.testing.assert_array_equal(s3, np.array([3.0, 12.0, 21.0, 30.0], dtype=np.float32))
    # Main-diagonal s=3 (flipped) must visit (0,0)->(1,1)->(2,2)->(3,3) consecutively (Na 捺)
    d0 = na_seq[3 * 4 : 4 * 4]
    np.testing.assert_array_equal(d0, np.array([0.0, 11.0, 22.0, 33.0], dtype=np.float32))


def test_episcan_ssm_param_budget_and_shapes() -> None:
    Tensor.manual_seed(42)
    model = EpiScanSSM(in_ch=6, img_size=64, emb_dim=128)
    bd = model.param_breakdown()
    assert bd["total"] < 2_000_000, f"EpiScanSSM exceeded 2M param budget: {bd}"
    assert bd["stem"] > 0 and bd["blocks"] > 0 and bd["loop_blocks"] > 0 and bd["neck_fc"] > 0

    # Verify forward shapes including 16x16 high-res feature map (no backward needed for full config)
    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        out = model(x, training=False)

    emb = out["global_emb"].numpy()
    feat = out["feat_map"].numpy()
    assert emb.shape == (2, 128)
    assert feat.shape == (2, model.d_model, 16, 16)
    assert np.isfinite(emb).all() and np.isfinite(feat).all()
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-4)


def test_full_canvas_impulse_propagation_single_block() -> None:
    """Pixel (0, 0) must causally affect pixel (15, 15) in a single CalligraphyScan2D block."""
    Tensor.manual_seed(11)
    rng = np.random.default_rng(11)
    scan = CalligraphyScan2D(d_model=24, d_inner=24, d_state=8, dt_rank=8)

    # Non-zero background so SwiGLU gate z = silu(...) is active at every pixel
    x_base = rng.standard_normal((1, 24, 16, 16)).astype(np.float32) * 0.5
    x_imp = x_base.copy()
    x_imp[0, :, 0, 0] += 5.0

    y_base = scan(Tensor(x_base)).numpy()
    y_imp = scan(Tensor(x_imp)).numpy()
    assert y_base.shape == (1, 24, 16, 16)
    assert np.isfinite(y_imp).all()

    delta_far = float(np.max(np.abs(y_imp[0, :, 15, 15] - y_base[0, :, 15, 15])))
    assert delta_far > 1e-6, f"No (0,0)->(15,15) full-canvas impulse propagation: delta={delta_far}"

    # Verify reverse propagation too: (15, 15) must affect (0, 0) via reverse scans
    x_rev = x_base.copy()
    x_rev[0, :, 15, 15] += 5.0
    y_rev = scan(Tensor(x_rev)).numpy()
    delta_rev = float(np.max(np.abs(y_rev[0, :, 0, 0] - y_base[0, :, 0, 0])))
    assert delta_rev > 1e-6, f"No (15,15)->(0,0) reverse propagation: delta={delta_rev}"


def test_bnneck_isotropy_looping_and_ssm_gate_gradients() -> None:
    Tensor.manual_seed(7)
    # Compact dims + n_loops=2 on 32x32 (8x8 scan grid) for fast CPU backward compile
    model = EpiScanSSM(
        in_ch=6,
        img_size=32,
        d_model=24,
        d_inner=24,
        d_state=4,
        dt_rank=4,
        stem_c1=12,
        stem_c2=16,
        depth=1,
        loop_depth=1,
        n_loops=2,
        ffn_expand=2,
        emb_dim=128,
        pool_mode="pyramid_gem",
    )

    x = Tensor.randn(4, 6, 32, 32)
    with Context(TRAINING=1):
        out = model(x, training=True)
        g = out["global_emb"]
        pre_bn = out["pre_bn_emb"]
        # Use target-dependent loss so all parameters including B/C/dt/A and loop_embeds receive grad
        target = Tensor.randn(4, 128)
        loss = ((g - target).square().mean()) + 0.01 * pre_bn.square().mean()
        loss.backward()

    sim_t = g @ g.T
    mean_cos_t = (sim_t.sum() - 4.0) / 12.0

    scan0 = model.blocks[0].scan
    loop_scan = model.loop_blocks[0].scan
    probes = {
        "dt_in": scan0.dt_in.weight,
        "dt_out": scan0.dt_out.weight,
        "dt_bias": scan0.dt_bias,
        "B_proj": scan0.b_proj.weight,
        "C_proj": scan0.c_proj.weight,
        "A_log": scan0.A_log,
        "D_skip": scan0.D_skip,
        "boundary_gate": scan0.boundary_gate,
        "loop_A_log": loop_scan.A_log,
        "loop_embeds": model.loop_embeds,
        "bn_weight": model.neck.bn.weight,
    }
    grads = [p.grad.abs().max() for p in probes.values()]
    bn_upd = model.bn_updates()
    assert len(bn_upd) == 2
    Tensor.realize(loss, mean_cos_t, *grads, *bn_upd)

    loss_val = float(loss.numpy())
    mean_cos = float(mean_cos_t.numpy())
    assert np.isfinite(loss_val)
    assert abs(mean_cos) < 0.6, f"Unexpected cone collapse with BNNeck1d: mean_cos={mean_cos}"
    for name, gv in zip(probes.keys(), grads):
        val = float(gv.numpy())
        assert np.isfinite(val) and val > 0.0, f"Zero/NaN gradient in {name}: {val}"

    # Verify BNNeck running stats updated during training=True
    rm = model.neck.bn.running_mean.numpy()
    rv = model.neck.bn.running_var.numpy()
    assert np.isfinite(rm).all() and np.isfinite(rv).all()
    assert np.abs(rm).max() > 0.0
