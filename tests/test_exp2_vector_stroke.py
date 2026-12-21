"""Lightweight CPU unit tests for EpiVectorNet (training/exp2_vector_stroke.py)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DEV", "CPU")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_DIR = _REPO_ROOT / "training"
for _p in (str(_REPO_ROOT), str(_TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

from exp2_vector_stroke import (
    STROKE_DIM,
    EpiVectorNet,
    compute_stroke_pair_features,
    masked_stroke_maxsim,
    masked_stroke_maxsim_matrix,
    rerank_with_stroke_maxsim,
    tokenize_batch_to_strokes,
    tokenize_mask_to_strokes,
)


# ---------------------------------------------------------------------------
# Synthetic glyph helpers (pure NumPy)
# ---------------------------------------------------------------------------
def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary square/octagon dilation by ``radius`` pixels (pure NumPy)."""
    out = mask.astype(bool).copy()
    h, w = out.shape
    for _ in range(radius):
        pad = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            pad[1:-1, 1:-1]
            | pad[0:-2, 1:-1]
            | pad[2:, 1:-1]
            | pad[1:-1, 0:-2]
            | pad[1:-1, 2:]
            | pad[0:-2, 0:-2]
            | pad[0:-2, 2:]
            | pad[2:, 0:-2]
            | pad[2:, 2:]
        )
    assert out.shape == (h, w)
    return out


def _make_t_junction(h: int = 64, w: int = 64, thick_r: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[14, 12:52] = True   # top horizontal bar
    m[14:52, 32] = True   # vertical stem
    return _dilate(m, thick_r) if thick_r > 0 else m


def _make_cross(h: int = 64, w: int = 64, thick_r: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[32, 10:54] = True
    m[10:54, 32] = True
    return _dilate(m, thick_r) if thick_r > 0 else m


def _make_circle(h: int = 64, w: int = 64, radius: float = 18.0, thick_r: int = 0) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - (h - 1) / 2.0) ** 2 + (xx - (w - 1) / 2.0) ** 2)
    m = np.abs(dist - radius) <= 0.75
    return _dilate(m, thick_r) if thick_r > 0 else m


def _make_square(h: int = 64, w: int = 64, thick_r: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[14, 14:50] = True
    m[49, 14:50] = True
    m[14:50, 14] = True
    m[14:50, 49] = True
    return _dilate(m, thick_r) if thick_r > 0 else m


def _make_two_bars(h: int = 64, w: int = 64, thick_r: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[20, 12:52] = True
    m[44, 12:52] = True
    return _dilate(m, thick_r) if thick_r > 0 else m


def _angle_distance_deg(u: np.ndarray, v: np.ndarray) -> float:
    dot = abs(float(np.dot(u, v)))
    return float(np.degrees(np.arccos(np.clip(dot, 0.0, 1.0))))


def _match_angles_max_deg(tok_a: np.ndarray, n_a: int, tok_b: np.ndarray, n_b: int) -> float:
    """Greedy best-match max undirected angle difference between two stroke sets."""
    assert n_a == n_b
    used = set()
    worst = 0.0
    for i in range(n_a):
        best_j, best_ang = -1, 180.0
        for j in range(n_b):
            if j in used:
                continue
            ang = _angle_distance_deg(tok_a[i, 6:8], tok_b[j, 6:8])
            if ang < best_ang:
                best_ang = ang
                best_j = j
        used.add(best_j)
        worst = max(worst, best_ang)
    return worst


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Tokenizer Tests
# ---------------------------------------------------------------------------
def test_tokenizer_blank_noisy_and_solid():
    blank = np.zeros((64, 64), dtype=np.float32)
    tok, msk = tokenize_mask_to_strokes(blank, max_strokes=32)
    assert tok.shape == (32, STROKE_DIM) and tok.dtype == np.float32
    assert msk.shape == (32,) and msk.dtype == np.float32
    assert msk.sum() == 0.0
    assert np.all(tok == 0.0)

    # Isolated 1-px salt specks should be filtered out cleanly
    noisy = np.zeros((64, 64), dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(25):
        noisy[rng.integers(1, 31) * 2, rng.integers(1, 31) * 2] = 255
    tok_n, msk_n = tokenize_mask_to_strokes(noisy, max_strokes=32)
    assert msk_n.sum() == 0.0
    assert np.isfinite(tok_n).all()

    # Solid block edge case must terminate quickly with valid finite tokens
    solid = np.zeros((64, 64), dtype=np.float32)
    solid[18:46, 18:46] = 1.0
    tok_s, msk_s = tokenize_mask_to_strokes(solid, max_strokes=32)
    assert np.isfinite(tok_s).all()
    assert msk_s.sum() <= 32


@pytest.mark.parametrize(
    "builder,expected_n,check_loop",
    [
        (_make_t_junction, 3, False),
        (_make_cross, 4, False),
        (_make_circle, 1, True),
        (_make_square, 4, False),
        (_make_two_bars, 2, False),
    ],
)
def test_tokenizer_thin_vs_thick_invariance(builder, expected_n, check_loop):
    thin = builder(thick_r=0)
    thick = builder(thick_r=2)  # 5-px thick stroke vs 1-px skeleton

    tok_thin, m_thin = tokenize_mask_to_strokes(thin, max_strokes=32)
    tok_thick, m_thick = tokenize_mask_to_strokes(thick, max_strokes=32)

    n_thin = int(m_thin.sum())
    n_thick = int(m_thick.sum())
    assert n_thin == expected_n, f"thin count={n_thin}, expected={expected_n}"
    assert n_thick == expected_n, f"thick count={n_thick}, expected={expected_n}"

    assert np.isfinite(tok_thin).all() and np.isfinite(tok_thick).all()
    assert np.all(tok_thin[n_thin:] == 0.0)
    assert np.all(tok_thick[n_thick:] == 0.0)

    if check_loop:
        assert tok_thin[0, 12] == 1.0
        assert tok_thick[0, 12] == 1.0
        # Loop centers & arc lengths match closely
        assert abs(float(tok_thin[0, 8]) - float(tok_thick[0, 8])) < 0.08
    else:
        max_ang = _match_angles_max_deg(tok_thin, n_thin, tok_thick, n_thick)
        assert max_ang < 10.0, f"thin-vs-thick max angle diff={max_ang:.2f} deg"

        # Verify topological junction degrees match on T and +
        if expected_n == 3:
            assert max(tok_thin[:n_thin, 10:12].max(), 0.0) == pytest.approx(0.75)
            assert max(tok_thick[:n_thick, 10:12].max(), 0.0) == pytest.approx(0.75)
        elif expected_n == 4 and builder is _make_cross:
            assert max(tok_thin[:n_thin, 10:12].max(), 0.0) == pytest.approx(1.0)
            assert max(tok_thick[:n_thick, 10:12].max(), 0.0) == pytest.approx(1.0)


def test_tokenizer_reading_order_truncation_and_batch():
    # 12 parallel horizontal bars -> reading order strictly increases in y
    grid = np.zeros((64, 64), dtype=np.float32)
    for y in range(4, 60, 5):
        grid[y, 10:54] = 1.0
    tok, msk = tokenize_mask_to_strokes(grid, max_strokes=6)
    assert int(msk.sum()) == 6
    cys = (tok[:6, 1] + tok[:6, 3] + tok[:6, 5]) / 3.0
    assert np.all(np.diff(cys) >= -1e-4)

    batch = np.stack([_make_t_junction(), _make_circle(), np.zeros((64, 64), dtype=bool)], axis=0)
    btok, bmsk = tokenize_batch_to_strokes(batch, max_strokes=16)
    assert btok.shape == (3, 16, STROKE_DIM)
    assert bmsk.shape == (3, 16)
    assert bmsk.sum(axis=1).tolist() == [3.0, 1.0, 0.0]


# ---------------------------------------------------------------------------
# 2. Geometric Edge Features (Translation Invariance + Relations)
# ---------------------------------------------------------------------------
def test_pairwise_edge_features_translation_and_relations():
    # Crossing +, parallel =, and T-junction strokes in [0, 1]
    cross_pair = np.array(
        [
            [
                [0.2, 0.5, 0.5, 0.5, 0.8, 0.5, 1.0, 0.0, 0.4, 0.0, 0.25, 0.25, 0.0, 1.0],
                [0.5, 0.2, 0.5, 0.5, 0.5, 0.8, 0.0, 1.0, 0.4, 0.0, 0.25, 0.25, 0.0, 1.0],
                [0.2, 0.3, 0.5, 0.3, 0.8, 0.3, 1.0, 0.0, 0.4, 0.0, 0.25, 0.25, 0.0, 1.0],
                [0.5, 0.3, 0.5, 0.45, 0.5, 0.6, 0.0, 1.0, 0.2, 0.0, 0.75, 0.25, 0.0, 1.0],
            ]
        ],
        dtype=np.float32,
    )
    shifted = cross_pair.copy()
    shifted[..., [0, 2, 4]] += 0.12
    shifted[..., [1, 3, 5]] -= 0.08

    e1 = compute_stroke_pair_features(Tensor(cross_pair)).numpy()
    e2 = compute_stroke_pair_features(Tensor(shifted)).numpy()
    assert np.allclose(e1, e2, atol=1e-5)

    # Crossing (0, 1): soft_cross ~ 1, cos_diff ~ 0, sin_diff ~ 1
    assert e1[0, 0, 1, 7] > 0.85
    assert e1[0, 0, 1, 5] < 1e-4
    assert e1[0, 0, 1, 6] > 0.99
    # Parallel (0, 2): soft_cross ~ 0, cos_diff ~ 1
    assert e1[0, 0, 2, 7] < 1e-4
    assert e1[0, 0, 2, 5] > 0.99
    # Diagonal self flag
    assert np.allclose(np.diag(e1[0, :, :, 9]), 1.0)


# ---------------------------------------------------------------------------
# 3. EpiVectorNet Model Tests (Params, Masking, BNNeck, Grads, MaxSim)
# ---------------------------------------------------------------------------
def _make_dummy_batch(batch_size: int = 4, s_max: int = 12, in_ch: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    builders = [_make_t_junction, _make_cross, _make_circle, _make_square, _make_two_bars]
    imgs = []
    toks = []
    msks = []
    for i in range(batch_size):
        raw = builders[i % len(builders)](thick_r=(i % 2) * 2).astype(np.float32)
        t, m = tokenize_mask_to_strokes(raw, max_strokes=s_max)
        # Lightweight synthetic 4-ch input [mask, soft, sdf-like, noise]
        ch = np.stack(
            [
                raw,
                raw * 0.8 + rng.normal(0.0, 0.02, raw.shape).astype(np.float32),
                (raw - 0.5) * 2.0,
                rng.uniform(0.0, 0.1, raw.shape).astype(np.float32),
            ],
            axis=0,
        )[:in_ch].astype(np.float32)
        imgs.append(ch)
        toks.append(t)
        msks.append(m)
    return (
        np.stack(imgs, axis=0),
        np.stack(toks, axis=0),
        np.stack(msks, axis=0),
    )


def _make_compact_model() -> EpiVectorNet:
    return EpiVectorNet(
        in_ch=4,
        emb_dim=32,
        d_model=32,
        stroke_out_dim=16,
        n_heads=2,
        n_freqs=3,
        num_loops=2,
        ffn_expand=2,
        cnn_dims=(8, 16, 24, 32),
        cnn_depths=(1, 1, 1),
    )


def test_model_params_shapes_and_masking_invariance():
    Tensor.manual_seed(42)
    full_model = EpiVectorNet(in_ch=4, emb_dim=128, d_model=128, stroke_out_dim=64, num_loops=3)
    bd = full_model.param_breakdown()
    total = full_model.param_count(include_buffers=True)
    assert total == bd["total"]
    assert total == sum(int(p.numel()) for p in get_parameters(full_model))
    assert bd["trainable"] < 1_800_000 and total < 1_800_000, f"Parameter budget exceeded: {bd}"

    model = _make_compact_model()
    imgs, toks, msks = _make_dummy_batch(batch_size=3, s_max=8)
    imgs = imgs[:, :, ::2, ::2].copy()  # 32x32 compact input for fast CPU pytest
    # Append one completely blank glyph with zero valid strokes
    blank_img = np.zeros((1, 4, 32, 32), dtype=np.float32)
    blank_tok = np.zeros((1, 8, STROKE_DIM), dtype=np.float32)
    blank_msk = np.zeros((1, 8), dtype=np.float32)
    imgs = np.concatenate([imgs, blank_img], axis=0)
    toks = np.concatenate([toks, blank_tok], axis=0)
    msks = np.concatenate([msks, blank_msk], axis=0)

    # Corrupt all padded stroke token slots with huge random garbage
    rng = np.random.default_rng(123)
    toks_junk = toks.copy()
    pad_locs = msks < 0.5
    toks_junk[pad_locs] = rng.normal(0.0, 100.0, size=(int(pad_locs.sum()), STROKE_DIM)).astype(np.float32)

    emb1, desc1, out_m1 = model(Tensor(imgs), Tensor(toks), Tensor(msks), training=False)
    emb2, desc2, out_m2 = model(Tensor(imgs), Tensor(toks_junk), Tensor(msks), training=False)

    e1, d1, om1 = emb1.numpy(), desc1.numpy(), out_m1.numpy()
    e2, d2, om2 = emb2.numpy(), desc2.numpy(), out_m2.numpy()

    assert e1.shape == (4, 32)
    assert d1.shape == (4, 8, 16)
    assert om1.shape == (4, 8)
    assert np.isfinite(e1).all() and np.isfinite(d1).all()
    assert np.allclose(om1, msks) and np.allclose(om2, msks)

    # Exact masking invariance: padded tokens have ZERO effect on output!
    assert np.max(np.abs(e1 - e2)) < 1e-6
    assert np.max(np.abs(d1 - d2)) < 1e-6
    # Padded descriptor slots are strictly zero; valid slots are unit-norm
    assert np.all(d1[pad_locs] == 0.0)
    valid_norms = np.linalg.norm(d1[~pad_locs], axis=-1)
    assert np.allclose(valid_norms, 1.0, atol=1e-4)
    # Global embeddings are unit-norm (including blank glyph handled by CNN anchor!)
    assert np.allclose(np.linalg.norm(e1[:3], axis=-1), 1.0, atol=1e-4)


def test_model_bnneck_isotropy_and_full_gradients():
    Tensor.manual_seed(11)
    model = _make_compact_model()

    # Confirm non-trainable buffers won't cause None grads in optimizers
    assert model.stroke_encoder.freqs.requires_grad is False
    assert model.cnn_anchor.pos_freqs.requires_grad is False
    assert model.bn_neck.running_mean.requires_grad is False
    assert model.bn_neck.running_var.requires_grad is False

    # Include a blank sample in the batch too to verify NaN-free empty-mask backward
    imgs, toks, msks = _make_dummy_batch(batch_size=8, s_max=8, seed=5)
    imgs = imgs[:, :, ::2, ::2].copy()  # 32x32 compact input for fast CPU pytest
    imgs[-1] = 0.0
    toks[-1] = 0.0
    msks[-1] = 0.0

    # 1. Verify BNNeck1d centers embeddings -> low mean pairwise cosine similarity
    pre_bn, _, _ = model.forward_pre_bn(Tensor(imgs[:7]), Tensor(toks[:7]), Tensor(msks[:7]))
    bn_out = model.bn_neck(pre_bn, training=True)
    bn_np = bn_out.numpy()
    assert np.max(np.abs(bn_np.mean(axis=0))) < 1e-4
    bn_unit = bn_np / np.maximum(np.linalg.norm(bn_np, axis=1, keepdims=True), 1e-8)
    sim = bn_unit @ bn_unit.T
    off_diag = sim[~np.eye(sim.shape[0], dtype=bool)]
    assert abs(float(off_diag.mean())) < 0.25, f"BNNeck isotropy failed: mean_cos={off_diag.mean():.4f}"
    assert len(model.bn_updates()) == 2

    # 2. Verify finite non-zero gradients across BOTH streams + cross-attention + heads
    # (Capture trainable params BEFORE forward so BNNeck1d._pending_updates aren't mixed in.)
    params = model.trainable_parameters()
    for p in params:
        p.requires_grad = True

    emb, stroke_desc, stroke_mask = model(Tensor(imgs), Tensor(toks), Tensor(msks), training=True)
    target = Tensor.arange(8).reshape(8, 1) * 0.1
    loss_emb = (emb * (1.0 + target)).square().sum()
    loss_stk = (stroke_desc * stroke_mask.reshape(8, 8, 1)).sum(axis=-1).square().mean()
    loss = loss_emb + loss_stk
    loss.backward()

    def _trainable(mod):
        return [p for p in get_parameters(mod) if getattr(p, "requires_grad", None) is not False]

    groups = {
        "stroke_encoder": _trainable(model.stroke_encoder),
        "cnn_anchor": _trainable(model.cnn_anchor),
        "s2v_cross": _trainable(model.s2v_cross),
        "v2s_cross": _trainable(model.v2s_cross),
        "stroke_pool": _trainable([model.stroke_pool_q, model.stroke_pool_k]),
        "head_fc": _trainable(model.head_fc),
        "bn_neck": [model.bn_neck.weight, model.bn_neck.bias],
        "stroke_desc_proj": _trainable(model.stroke_desc_proj),
    }
    for name, plist in groups.items():
        gnorm = 0.0
        for p in plist:
            assert p.grad is not None, f"Missing grad in group {name} for param shape {p.shape}"
            g = p.grad.numpy()
            assert np.isfinite(g).all(), f"Non-finite grad in group {name} for param shape {p.shape}"
            gnorm += float(np.sum(g * g))
        assert gnorm > 0.0, f"Zero grad norm across group {name}"


def test_stage2_masked_stroke_maxsim():
    rng = np.random.default_rng(99)
    n, s, d = 6, 12, 64
    tokens = rng.normal(size=(n, s, d)).astype(np.float32)
    masks = np.zeros((n, s), dtype=np.float32)
    for i in range(n - 1):
        masks[i, : (i % 5) + 2] = 1.0
    # Last item is blank (0 valid strokes)

    # Self > random for all non-empty items
    mat = masked_stroke_maxsim_matrix(tokens, masks, tokens, masks, symmetric=True)
    assert mat.shape == (n, n)
    for i in range(n - 1):
        assert mat[i, i] == pytest.approx(1.0, abs=1e-5)
        others = [mat[i, j] for j in range(n - 1) if j != i]
        assert mat[i, i] > max(others)
    # Blank row & col return exactly 0.0
    assert np.all(mat[-1, :] == 0.0) and np.all(mat[:, -1] == 0.0)

    # Padded slots have zero effect on MaxSim
    tokens_junk = tokens.copy()
    pad = masks < 0.5
    tokens_junk[pad] = rng.normal(0.0, 50.0, size=(int(pad.sum()), d)).astype(np.float32)
    s_clean = masked_stroke_maxsim(tokens[0], masks[0], tokens, masks)
    s_junk = masked_stroke_maxsim(tokens_junk[0], masks[0], tokens_junk, masks)
    assert np.allclose(s_clean, s_junk, atol=1e-6)

    # Batched pair API + rerank helper
    b_self = masked_stroke_maxsim(tokens[:-1], masks[:-1], tokens[:-1], masks[:-1])
    assert np.allclose(b_self, 1.0, atol=1e-5)

    q_glob = rng.normal(size=(3, 128)).astype(np.float32)
    g_glob = rng.normal(size=(n, 128)).astype(np.float32)
    idx, scr = rerank_with_stroke_maxsim(q_glob, g_glob, tokens[:3], masks[:3], tokens, masks, top_k=4)
    assert idx.shape == (3, 4) and scr.shape == (3, 4)
    assert np.isfinite(scr).all()
