"""Tiny CPU unit tests (<2s) for EpiFourierNet in training/exp_fourier_glyph.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_fourier_glyph import (  # noqa: E402
    BAND_NAMES,
    EpiFourierNet,
    FrequencyAdaptiveGate,
    HaarWavelet2D,
    SpectralDCTBlock,
    dct2d_numpy,
    export_spectral_constants,
    idct2d_numpy,
    make_dct_matrix,
)


def test_dct2d_orthogonality_and_exact_round_trip() -> None:
    rng = np.random.default_rng(42)
    for n in (8, 16, 32):
        c = make_dct_matrix(n)
        np.testing.assert_allclose(c @ c.T, np.eye(n, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(c.T @ c, np.eye(n, dtype=np.float32), atol=1e-5)

        x = rng.standard_normal((2, 4, n, n)).astype(np.float32)
        y = dct2d_numpy(x)
        xr = idct2d_numpy(y)
        np.testing.assert_allclose(xr, x, atol=1e-4)

    # Verify tinygrad SpectralDCTBlock DCT/IDCT matches exact identity & NumPy
    blk = SpectralDCTBlock(dim=8, height=16, width=16)
    x_np = rng.standard_normal((2, 8, 16, 16)).astype(np.float32)
    x_t = Tensor(x_np)
    y_t = blk._dct2d(x_t)
    xr_t = blk._idct2d(y_t)
    np.testing.assert_allclose(y_t.numpy(), dct2d_numpy(x_np), atol=1e-4)
    np.testing.assert_allclose(xr_t.numpy(), x_np, atol=1e-4)


def test_haar_wavelet_round_trip_and_orientation_separation() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 3, 16, 16)).astype(np.float32)
    haar = HaarWavelet2D(channels=3)
    ll, lh, hl, hh = haar.dwt(Tensor(x_np))
    assert ll.shape == (2, 3, 8, 8)
    xr = haar.idwt(ll, lh, hl, hh).numpy()
    np.testing.assert_allclose(xr, x_np, atol=1e-5)

    # Pure horizontal stripes -> energy concentrated in LH, zero in HL and HH
    horiz = np.zeros((1, 1, 8, 8), dtype=np.float32)
    horiz[:, :, 1::2, :] = 1.0
    _, lh_h, hl_h, hh_h = HaarWavelet2D(1).dwt(Tensor(horiz))
    assert float(lh_h.abs().mean().numpy()) > 0.5
    assert float(hl_h.abs().max().numpy()) < 1e-6
    assert float(hh_h.abs().max().numpy()) < 1e-6

    # Pure vertical stripes -> energy concentrated in HL, zero in LH and HH
    vert = np.zeros((1, 1, 8, 8), dtype=np.float32)
    vert[:, :, :, 1::2] = 1.0
    _, lh_v, hl_v, hh_v = HaarWavelet2D(1).dwt(Tensor(vert))
    assert float(hl_v.abs().mean().numpy()) > 0.5
    assert float(lh_v.abs().max().numpy()) < 1e-6
    assert float(hh_v.abs().max().numpy()) < 1e-6

    # Export helper for pure-Rust parity contains all Haar kernels and DCT bases
    consts = export_spectral_constants(dct_sizes=(8, 16, 32))
    assert set(consts.keys()) == {"haar_ll", "haar_lh", "haar_hl", "haar_hh", "dct_8", "dct_16", "dct_32"}


def test_frequency_adaptive_gate_bounds_and_stats() -> None:
    gate = FrequencyAdaptiveGate(hidden=16)
    haar = HaarWavelet2D(channels=2)

    # Sample 0: sparse/low-ink; Sample 1: dense clean contrast
    x_np = np.zeros((2, 2, 16, 16), dtype=np.float32)
    x_np[0, 0, 7, 7] = 0.2
    x_np[1, 0, 2:14, 2:14] = 1.0
    x = Tensor(x_np)
    ll, lh, hl, hh = haar.dwt(x)
    gates, stats = gate(x, ll, lh, hl, hh)

    g_np = gates.numpy()
    s_np = stats.numpy()
    assert g_np.shape == (2, 4)
    assert s_np.shape == (2, 6)
    assert np.all(np.isfinite(g_np)) and np.all(np.isfinite(s_np))
    assert np.all((g_np > 0.0) & (g_np < 2.0))
    # LL gate initialized higher than HF gates to protect coarse layout
    assert float(g_np[:, 0].mean()) > float(g_np[:, 1:].mean())
    # Ink density stats distinguish sparse vs dense glyph
    assert s_np[1, 0] > s_np[0, 0]


def test_epifouriernet_shapes_norms_budget_and_gradients() -> None:
    Tensor.manual_seed(123)
    model = EpiFourierNet(
        in_ch=6,
        img_size=64,
        dims=(64, 128, 192),
        depths=(1, 2, 2),
        band_ch=48,
        global_dim=128,
        band_dim=64,
    )
    bd = model.param_breakdown()
    assert bd["total"] < 3_000_000, f"Exceeded 3M param budget: {bd}"
    assert bd["total"] > 100_000

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=1):
        out = model(x)
        g = out["global_emb"]
        b = out["band_embs"]
        gates = out["band_gates"]
        stats = out["degradation_stats"]
        xr = out["x_recon"]

        g_np = g.numpy()
        b_np = b.numpy()
        gates_np = gates.numpy()
        stats_np = stats.numpy()
        xr_np = xr.numpy()

        assert out["band_names"] == BAND_NAMES
        assert g_np.shape == (2, 128)
        assert b_np.shape == (2, 4, 64)
        assert gates_np.shape == (2, 4)
        assert stats_np.shape == (2, 6)
        assert xr_np.shape == (2, 6, 64, 64)

        for arr in (g_np, b_np, gates_np, stats_np, xr_np):
            assert np.all(np.isfinite(arr))

        # Exact unit L2 normalization on global and all 4 band embeddings
        np.testing.assert_allclose(np.linalg.norm(g_np, axis=-1), 1.0, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(b_np, axis=-1), 1.0, atol=1e-4)

        # Backprop composite loss through global, band, and wavelet-reconstruction paths
        loss = (
            g.square().sum()
            + b.square().sum()
            + (g[:, :64] * b[:, 0, :]).sum()
            + 0.1 * (xr - x).square().mean()
        )
        loss.backward()

    for name, module in [
        ("freq_gate", model.haar_stem.freq_gate),
        ("stage1", model.stage1[0]),
        ("stage2", model.stage2[0]),
        ("stage3", model.stage3[0]),
        ("band_head_0", model.band_heads[0]),
        ("global_head", model.global_fc),
    ]:
        grads = [p.grad for p in get_parameters(module) if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        for g_t in grads:
            gn = g_t.numpy()
            assert np.all(np.isfinite(gn)), f"Non-finite gradient in {name}"
        max_g = max(float(g_t.abs().max().numpy()) for g_t in grads)
        assert max_g > 0.0, f"Zero gradient in {name}"
