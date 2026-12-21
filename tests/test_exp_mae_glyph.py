"""Tiny (<2s on DEV=CPU) unit tests for EpiMAE (training/exp_mae_glyph.py)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DEV", "CPU")

import numpy as np
import pytest
from tinygrad import Tensor, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from exp_mae_glyph import (  # noqa: E402
    EpiMAE,
    RoPE2D,
    apply_stroke_cracks,
    stroke_aware_mask,
)


def _make_synthetic_6ch_batch(batch_size: int = 2, seed: int = 42) -> Tensor:
    """Synthetic 64x64 6-ch geometric glyph batch with concentrated foreground ink."""
    rng = np.random.default_rng(seed)
    x = np.zeros((batch_size, 6, 64, 64), dtype=np.float32)
    for b in range(batch_size):
        # Place glyph strokes in a localized corner/center band so background is sparse
        y0 = 16 + int(rng.integers(-4, 5))
        x0 = 16 + int(rng.integers(-4, 5))
        # Mask (ch 0)
        x[b, 0, y0 : y0 + 28, x0 + 11 : x0 + 17] = 1.0
        x[b, 0, y0 + 11 : y0 + 17, x0 : x0 + 28] = 1.0
        x[b, 0, y0 : y0 + 5, x0 + 2 : x0 + 26] = 1.0
        # Soft skeleton (ch 1)
        x[b, 1, y0 : y0 + 28, x0 + 14] = 1.0
        x[b, 1, y0 + 14, x0 : x0 + 28] = 1.0
        x[b, 1, y0 + 2, x0 + 2 : x0 + 26] = 1.0
        # Signed distance proxy (ch 2) & boundary halo (ch 3)
        x[b, 2] = np.where(x[b, 0] > 0.5, 0.5, -0.5)
        x[b, 3] = x[b, 0] * 0.8
        # Orientation Sobel proxy (ch 4) & junction/endpoint topo (ch 5)
        x[b, 4, y0 : y0 + 28, x0 + 14] = 0.7
        x[b, 4, y0 + 14, x0 : x0 + 28] = -0.7
        x[b, 5, y0 + 14, x0 + 14] = 1.0
    return Tensor(x)


def test_rope2d_relative_shift_invariance() -> None:
    """Attention dot products under RoPE2D must be invariant to 2D integer shifts."""
    rng = np.random.default_rng(7)
    rope = RoPE2D(head_dim=32, base=100.0)
    q_np = rng.standard_normal((1, 4, 5, 32)).astype(np.float32)
    k_np = rng.standard_normal((1, 4, 5, 32)).astype(np.float32)
    q = Tensor(q_np)
    k = Tensor(k_np)

    yq = np.array([1, 2, 0, 3, 2], dtype=np.float32)
    xq = np.array([0, 3, 2, 1, 4], dtype=np.float32)
    yk = np.array([2, 1, 3, 0, 2], dtype=np.float32)
    xk = np.array([1, 4, 0, 3, 2], dtype=np.float32)

    q0 = rope.apply_with_coords(q, yq, xq).numpy()
    k0 = rope.apply_with_coords(k, yk, xk).numpy()
    dots0 = np.einsum("bhnd,bhmd->bhnm", q0, k0)

    for dy, dx in [(3, -2), (-5, 7), (11, 13)]:
        q1 = rope.apply_with_coords(q, yq + dy, xq + dx).numpy()
        k1 = rope.apply_with_coords(k, yk + dy, xk + dx).numpy()
        dots1 = np.einsum("bhnd,bhmd->bhnm", q1, k1)
        np.testing.assert_allclose(dots1, dots0, rtol=1e-4, atol=1e-4)


def test_stroke_aware_mask_ratio_and_foreground_bias() -> None:
    """Masking must match target ratio and bias heavily toward high-ink patches."""
    x = _make_synthetic_6ch_batch(batch_size=8, seed=11)
    rng = np.random.default_rng(11)
    mask_ratio = 0.50

    patch_mask, pixel_mask = stroke_aware_mask(
        x, grid_size=8, mask_ratio=mask_ratio, ink_bias=3.0, crack_prob=0.5, rng=rng
    )
    pm = patch_mask.numpy()
    pxm = pixel_mask.numpy()

    assert pm.shape == (8, 64)
    assert pxm.shape == (8, 1, 64, 64)
    assert np.all((pm == 0.0) | (pm == 1.0))

    # Exact target mask count per sample (0.50 * 64 = 32)
    np.testing.assert_allclose(pm.mean(axis=1), mask_ratio, atol=1e-6)

    # Foreground ink fraction captured by masked patches must significantly beat uniform baseline
    ink_np = x.numpy()[:, 0].reshape(8, 8, 8, 8, 8).mean(axis=(2, 4)).reshape(8, 64)
    fg_frac_biased = float((pm * ink_np).sum() / ink_np.sum())

    pm_unif, _ = stroke_aware_mask(
        x, grid_size=8, mask_ratio=mask_ratio, ink_bias=0.0, crack_prob=0.0, rng=rng
    )
    fg_frac_unif = float((pm_unif.numpy() * ink_np).sum() / ink_np.sum())
    assert fg_frac_biased > fg_frac_unif + 0.15, (
        f"Expected foreground-biased masking ({fg_frac_biased:.3f}) to beat uniform ({fg_frac_unif:.3f})"
    )

    # Synthetic pixel crack injection keeps shape & zeros some pixels
    x_cracked = apply_stroke_cracks(x, prob=1.0, max_width=2, rng=rng)
    assert x_cracked.shape == x.shape
    assert float(x_cracked.numpy()[:, 0].sum()) <= float(x.numpy()[:, 0].sum())


def test_epimae_param_budget_and_extract_embedding_shapes() -> None:
    """Default EpiMAE encoder (d=192, L=6, H=6) must stay strictly under 3M params."""
    Tensor.manual_seed(0)
    model = EpiMAE(
        in_ch=6,
        img_size=64,
        grid_size=8,
        d_model=192,
        n_layers=6,
        n_heads=6,
        mlp_ratio=3.0,
        emb_dim=128,
    )
    bd = model.param_breakdown()
    assert bd["encoder_total"] < 3_000_000, f"Encoder exceeded 3M param budget: {bd}"
    assert bd["decoder_total"] > 0

    x = _make_synthetic_6ch_batch(batch_size=2, seed=3)
    with Context(TRAINING=0):
        out = model.extract_embedding(x)
    emb = out["embedding"].numpy()
    tok = out["patch_tokens"].numpy()
    grid = out["patch_grid"].numpy()

    assert emb.shape == (2, 128)
    assert tok.shape == (2, 64, 192)
    assert grid.shape == (2, 8, 8, 192)
    assert np.all(np.isfinite(emb))
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, atol=1e-4)


def test_epimae_reconstruction_loss_decreases_and_finite() -> None:
    """A few tiny CPU optimization steps must decrease reconstruction loss cleanly."""
    Tensor.manual_seed(123)
    # Compact config solely so the CPU unit test finishes fast (<2s)
    model = EpiMAE(
        in_ch=6,
        img_size=32,
        grid_size=8,
        d_model=32,
        n_layers=1,
        n_heads=2,
        mlp_ratio=2.0,
        emb_dim=128,
        dec_dim=24,
        dec_layers=1,
        dec_heads=2,
        mask_ratio=0.5,
    )
    x_full = _make_synthetic_6ch_batch(batch_size=2, seed=5)
    x = Tensor(x_full.numpy()[:, :, ::2, ::2])  # (2, 6, 32, 32)
    rng = np.random.default_rng(5)
    patch_mask, _ = stroke_aware_mask(x, grid_size=8, mask_ratio=0.5, ink_bias=2.0, crack_prob=0.5, rng=rng)

    # Exclude emb_proj (inference-only head, unused in MAE reconstruction)
    emb_proj_ids = {id(p) for p in get_parameters(model.encoder.emb_proj)}
    params = [p for p in get_parameters(model) if id(p) not in emb_proj_ids]
    opt = nn.optim.Adam(params, lr=1e-2)

    losses = []
    with Context(TRAINING=1):
        for _ in range(3):
            opt.zero_grad()
            out = model(x, patch_mask=patch_mask)
            loss = out["loss"]
            loss.backward()
            val = float(loss.numpy())
            assert np.isfinite(val), f"Non-finite loss: {val}"
            losses.append(val)
            opt.step()

    assert losses[-1] < losses[0], f"Expected loss to decrease, got {losses}"
