"""Fast (<2s) unit tests for DINOv2 Teacher Extraction & Dense Patch Distillation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_teacher_dinov2 import (  # noqa: E402
    _HAS_TINYGRAD,
    DenseTeacherKDLoss,
    dense_teacher_kd_loss_np,
    estimate_storage_mb,
    fit_patch_pca,
    pool_patch_grid,
    reconstruct_patch_pca,
    render_glyphs_to_rgb224,
    transform_patch_pca,
    unpack_64x64_bits,
)


def _make_synthetic_glyph(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Create a crisp 64x64 synthetic cross/box glyph mask & skeleton."""
    mask = np.zeros((64, 64), dtype=np.float32)
    skel = np.zeros((64, 64), dtype=np.float32)
    off = (seed % 5) * 2
    mask[12 + off : 52 - off, 28:36] = 1.0
    mask[28:36, 12 + off : 52 - off] = 1.0
    skel[12 + off : 52 - off, 32] = 1.0
    skel[32, 12 + off : 52 - off] = 1.0
    return mask, skel


def test_render_glyphs_to_rgb224_aspect_and_channels() -> None:
    m0, s0 = _make_synthetic_glyph(0)
    m1, s1 = _make_synthetic_glyph(1)
    masks = np.stack([m0, m1])
    skels = np.stack([s0, s1])

    # Bit-packed round-trip check
    packed = np.packbits((masks > 0.5).reshape(2, -1), axis=1)
    unpacked = unpack_64x64_bits(packed)
    np.testing.assert_array_equal(unpacked, masks)

    # Render with aspect preservation (glyph 0 wide 1.5, glyph 1 tall 0.67)
    aspect_q = np.array([1500, 670], dtype=np.uint16)
    rgb = render_glyphs_to_rgb224(
        masks, skels, aspect_q=aspect_q, out_size=224, pad_px=12, return_uint8=True
    )
    assert rgb.shape == (2, 224, 224, 3)
    assert rgb.dtype == np.uint8

    # Check border padding is clean background (no stroke leakage in R/B channels)
    assert rgb[:, :8, :, 0].max() == 0
    assert rgb[:, :8, :, 2].max() == 0

    # Check wide glyph has larger horizontal than vertical foreground extent
    fg0 = rgb[0, :, :, 2] > 127
    ys0, xs0 = np.nonzero(fg0)
    assert (xs0.max() - xs0.min()) > (ys0.max() - ys0.min())

    # Check tall glyph has larger vertical than horizontal foreground extent
    fg1 = rgb[1, :, :, 2] > 127
    ys1, xs1 = np.nonzero(fg1)
    assert (ys1.max() - ys1.min()) > (xs1.max() - xs1.min())

    # All 3 geometric channels carry non-trivial contrast
    for c in range(3):
        assert int(rgb[0, :, :, c].max()) > int(rgb[0, :, :, c].min())


def test_patch_pool_and_pca_roundtrip() -> None:
    rng = np.random.default_rng(42)
    # Test both 16x16 -> 8x8 (exact) and 14x14 -> 8x8 (SigLIP2 adaptive)
    p16 = rng.normal(size=(8, 256, 32)).astype(np.float32)
    g16 = pool_patch_grid(p16, src_grid=16, dst_grid=8)
    assert g16.shape == (8, 8, 8, 32)

    p14 = rng.normal(size=(4, 196, 32)).astype(np.float32)
    g14 = pool_patch_grid(p14, src_grid=14, dst_grid=8)
    assert g14.shape == (4, 8, 8, 32)

    # Low-rank structured tensor should reconstruct with near-zero error via PCA
    n, g, d, true_rank = 16, 8, 96, 12
    basis = rng.normal(size=(true_rank, d)).astype(np.float32)
    coeffs = rng.normal(size=(n, g, g, true_rank)).astype(np.float32)
    patches = coeffs @ basis + 0.5  # non-zero mean

    pca = fit_patch_pca(patches, n_components=24, max_fit_samples=16, seed=7)
    assert pca["mean"].shape == (d,)
    assert pca["components"].shape == (d, 24)
    assert float(pca["explained_var_ratio"].sum()) == pytest.approx(1.0, abs=1e-4)

    z_fp16 = transform_patch_pca(patches, pca["mean"], pca["components"], dtype=np.float16)
    assert z_fp16.shape == (n, g, g, 24)
    assert z_fp16.dtype == np.float16

    recon = reconstruct_patch_pca(z_fp16, pca["mean"], pca["components"])
    assert recon.shape == patches.shape
    rel_err = np.linalg.norm(recon - patches) / np.linalg.norm(patches)
    assert rel_err < 1e-2, f"PCA fp16 round-trip relative error too high: {rel_err}"

    est = estimate_storage_mb(n_glyphs=133_845, global_dim=768, grid_size=8, patch_pca_dim=64, fp16=True)
    assert est["global_mb"] == pytest.approx(205.59, abs=0.5)
    assert est["patch_grid_mb"] == pytest.approx(1096.46, abs=1.0)


def test_dense_teacher_kd_loss_numpy_reference() -> None:
    rng = np.random.default_rng(123)
    b, d_g, g, d_p = 6, 64, 4, 32

    gt = rng.normal(size=(b, d_g)).astype(np.float32)
    pt = rng.normal(size=(b, g, g, d_p)).astype(np.float32)

    same = dense_teacher_kd_loss_np(gt, gt, pt, pt, w_global=1.0, w_rkd=0.5, w_gram=2.0)
    assert same["loss"] == pytest.approx(0.0, abs=1e-5)
    assert same["l_global"] == pytest.approx(0.0, abs=1e-5)
    assert same["l_rkd"] == pytest.approx(0.0, abs=1e-5)
    assert same["l_gram"] == pytest.approx(0.0, abs=1e-5)

    gs_rand = rng.normal(size=(b, d_g)).astype(np.float32)
    ps_rand = rng.normal(size=(b, g, g, d_p)).astype(np.float32)
    diff = dense_teacher_kd_loss_np(gs_rand, gt, ps_rand, pt, w_global=1.0, w_rkd=0.5, w_gram=2.0)
    assert diff["loss"] > 0.1
    assert diff["l_global"] > 0.0
    assert diff["l_rkd"] > 0.0
    assert diff["l_gram"] > 0.0


@pytest.mark.skipif(not _HAS_TINYGRAD, reason="tinygrad not installed")
def test_dense_teacher_kd_loss_tinygrad_parity_and_grads() -> None:
    from tinygrad import Tensor

    rng = np.random.default_rng(99)
    b, d_g, g, d_p = 4, 32, 4, 16

    gt_np = rng.normal(size=(b, d_g)).astype(np.float32)
    pt_np = rng.normal(size=(b, g, g, d_p)).astype(np.float32)
    gs_np = rng.normal(size=(b, d_g)).astype(np.float32)
    ps_np = rng.normal(size=(b, g, g, d_p)).astype(np.float32)

    crit = DenseTeacherKDLoss(w_global=1.0, w_rkd=0.5, w_gram=2.0, temp=0.07)

    # Identical inputs -> loss == 0
    loss_same = crit(Tensor(gt_np), Tensor(gt_np), Tensor(pt_np), Tensor(pt_np)).numpy()
    assert float(loss_same) == pytest.approx(0.0, abs=1e-4)

    # Parity with pure-NumPy reference + finite non-zero gradients
    gs_t = Tensor(gs_np)
    gs_t.requires_grad = True
    ps_t = Tensor(ps_np)
    ps_t.requires_grad = True
    gt_t = Tensor(gt_np)
    pt_t = Tensor(pt_np)

    total, parts = crit(gs_t, gt_t, ps_t, pt_t, return_parts=True)
    ref = dense_teacher_kd_loss_np(gs_np, gt_np, ps_np, pt_np, w_global=1.0, w_rkd=0.5, w_gram=2.0, temp=0.07)
    assert float(total.numpy()) == pytest.approx(ref["loss"], rel=1e-4, abs=1e-4)
    assert float(parts["l_gram"].numpy()) == pytest.approx(ref["l_gram"], rel=1e-4, abs=1e-4)

    total.backward()
    g_grad = gs_t.grad.numpy()
    p_grad = ps_t.grad.numpy()
    assert np.all(np.isfinite(g_grad)) and float(np.abs(g_grad).max()) > 0.0
    assert np.all(np.isfinite(p_grad)) and float(np.abs(p_grad).max()) > 0.0

    # Dimension-agnostic test: student global=128 -> teacher=768, student NCHW 16-ch -> teacher 64-ch
    crit_proj = DenseTeacherKDLoss(stu_global_dim=128, tch_global_dim=768, patch_layout="nchw")
    g_s2 = Tensor.randn(2, 128)
    g_s2.requires_grad = True
    p_s2 = Tensor.randn(2, 16, 8, 8)
    p_s2.requires_grad = True
    g_t2 = Tensor.randn(2, 768)
    p_t2 = Tensor.randn(2, 8, 8, 64)
    l2 = crit_proj(g_s2, g_t2, p_s2, p_t2)
    l2.backward()
    assert float(l2.numpy()) > 0.0
    assert np.all(np.isfinite(g_s2.grad.numpy()))
    assert np.all(np.isfinite(p_s2.grad.numpy()))
