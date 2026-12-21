"""EpiMAE: Stroke-Aware Masked Autoencoder with Hybrid Conv-Stem Axial-RoPE ViT.

Creative thesis
---------------
Label noise and cross-era variant disagreement across 258,000+ multi-era glyphs
(Oracle Bone, Bronze, Chu bamboo, Seal, Clerical, Han seals) limit purely
supervised metric learning. Self-supervised *stroke-masked reconstruction* —
masking whole high-ink patches AND synthetic fissure cracks — forces a compact
(<3M param) global-attention encoder to infer missing archaic strokes from
surviving topology *before* ArcFace fine-tuning.

Architecture (tinygrad 0.14+, CUDA/Metal/CPU friendly)
------------------------------------------------------
  1. StrokeConvStem       — stride-1 3x3 high-res stem -> 8x8 (or 16x16) tokens
                            (avoids linear-patch aliasing of 1-px strokes)
  2. RoPE2D               — 2D axial rotary position embeddings (exact relative
                            shift invariance across glyph translation)
  3. PreLNTransformerBlock — Pre-LN MHSA (with RoPE2D) + GELU MLP
                            (default: d_model=192, 6 layers, 6 heads, mlp=3.0)
  4. stroke_aware_mask    — ink-biased patch masking + contiguous crack strips
                            (focuses compute on foreground strokes, not blank bg)
  5. EpiMAEDecoder        — lightweight 2-layer asymmetric decoder (discarded
                            at export) predicting clean 6-ch geometric tensor
  6. mae_reconstruction_loss — weighted MSE (boosting skeleton/topology & fg
                            pixels) + soft-Dice loss strictly on masked patches
  7. extract_embedding()  — outputs 128-d L2-normed global embedding + dense
                            8x8 patch tokens for ArcFace fine-tuning, ColBERT
                            reranking, or DINOv2 patch distillation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _count_params(module: object) -> int:
    """Count total scalar parameters in a tinygrad module."""
    total = 0
    for p in get_parameters(module):
        n = 1
        for d in p.shape:
            n *= int(d)
        total += n
    return total


def _l2_normalize(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """Numerically safe L2 normalization."""
    norm = (x.square().sum(axis=dim, keepdim=True) + eps).sqrt()
    return x / norm


# ---------------------------------------------------------------------------
# 2D Axial Rotary Position Embedding (RoPE2D)
# ---------------------------------------------------------------------------
class RoPE2D:
    """2D Axial Rotary Position Embedding for grid patch tokens.

    Splits ``head_dim`` evenly into Y (row) and X (column) halves. Each half
    is rotated by its respective coordinate frequency table so that attention
    logits depend *exclusively* on relative 2D displacement ``(y_q - y_k, x_q - x_k)``.
    """

    def __init__(self, head_dim: int, base: float = 100.0) -> None:
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4 for RoPE2D, got {head_dim}")
        self.head_dim = head_dim
        self.half_dim = head_dim // 2      # per-axis dim (must be even)
        self.quarter_dim = head_dim // 4   # frequency pairs per axis
        self.base = float(base)
        # Precompute inverse frequencies in NumPy (constant, non-trainable)
        exponents = np.arange(0, self.quarter_dim, dtype=np.float32) / float(self.quarter_dim)
        self._inv_freq_np = (1.0 / (self.base ** exponents)).astype(np.float32)
        self._cache: Dict[Tuple[int, int], Tuple[Tensor, Tensor, Tensor, Tensor]] = {}

    def _grid_cos_sin(self, grid_h: int, grid_w: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        key = (grid_h, grid_w)
        if key not in self._cache:
            ys = np.repeat(np.arange(grid_h, dtype=np.float32), grid_w)  # (N,)
            xs = np.tile(np.arange(grid_w, dtype=np.float32), grid_h)    # (N,)
            ang_y = ys[:, None] * self._inv_freq_np[None, :]  # (N, Q)
            ang_x = xs[:, None] * self._inv_freq_np[None, :]  # (N, Q)
            self._cache[key] = (
                Tensor(np.cos(ang_y)).reshape(1, 1, grid_h * grid_w, self.quarter_dim),
                Tensor(np.sin(ang_y)).reshape(1, 1, grid_h * grid_w, self.quarter_dim),
                Tensor(np.cos(ang_x)).reshape(1, 1, grid_h * grid_w, self.quarter_dim),
                Tensor(np.sin(ang_x)).reshape(1, 1, grid_h * grid_w, self.quarter_dim),
            )
        return self._cache[key]

    @staticmethod
    def _rotate_half(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Apply complex rotation to last dim split into (first_half, second_half)."""
        h = x.shape[-1] // 2
        x1 = x[..., :h]
        x2 = x[..., h:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return out1.cat(out2, dim=-1)

    def apply_with_coords(self, x: Tensor, coords_y: np.ndarray, coords_x: np.ndarray) -> Tensor:
        """Rotate tensor ``x`` of shape ``(B, H, N, head_dim)`` with explicit 1-D coords."""
        ys = np.asarray(coords_y, dtype=np.float32)
        xs = np.asarray(coords_x, dtype=np.float32)
        ang_y = ys[:, None] * self._inv_freq_np[None, :]
        ang_x = xs[:, None] * self._inv_freq_np[None, :]
        N = ys.shape[0]
        cy = Tensor(np.cos(ang_y)).reshape(1, 1, N, self.quarter_dim)
        sy = Tensor(np.sin(ang_y)).reshape(1, 1, N, self.quarter_dim)
        cx = Tensor(np.cos(ang_x)).reshape(1, 1, N, self.quarter_dim)
        sx = Tensor(np.sin(ang_x)).reshape(1, 1, N, self.quarter_dim)
        x_y = self._rotate_half(x[..., : self.half_dim], cy, sy)
        x_x = self._rotate_half(x[..., self.half_dim :], cx, sx)
        return x_y.cat(x_x, dim=-1)

    def apply(self, q: Tensor, k: Tensor, grid_h: int, grid_w: int) -> Tuple[Tensor, Tensor]:
        """Apply 2D axial RoPE to ``q, k`` of shape ``(B, H, grid_h*grid_w, head_dim)``."""
        cy, sy, cx, sx = self._grid_cos_sin(grid_h, grid_w)
        q_y = self._rotate_half(q[..., : self.half_dim], cy, sy)
        q_x = self._rotate_half(q[..., self.half_dim :], cx, sx)
        k_y = self._rotate_half(k[..., : self.half_dim], cy, sy)
        k_x = self._rotate_half(k[..., self.half_dim :], cx, sx)
        return q_y.cat(q_x, dim=-1), k_y.cat(k_x, dim=-1)


# ---------------------------------------------------------------------------
# Compact High-Res Conv-Stem -> 8x8 (or 16x16) Patch Tokens
# ---------------------------------------------------------------------------
class _DWSepResBlock:
    """Lightweight residual depthwise-separable 3x3 block for stroke continuity."""

    def __init__(self, ch: int, groups: int = 8) -> None:
        self.dw = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, groups=ch, bias=False)
        self.gn1 = nn.GroupNorm(groups, ch)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.gn2 = nn.GroupNorm(groups, ch)

    def __call__(self, x: Tensor) -> Tensor:
        h = self.gn1(self.dw(x)).gelu()
        h = self.gn2(self.pw(h))
        return (x + h).gelu()


class StrokeConvStem:
    """High-resolution convolutional stem preserving 1-px strokes & junctions.

    Maps ``(B, in_ch, 64, 64)`` -> ``(B, grid_size*grid_size, d_model)`` patch tokens.
    Supports ``grid_size=8`` (default, 64 tokens) and ``grid_size=16`` (256 tokens).
    """

    def __init__(
        self,
        in_ch: int = 6,
        d_model: int = 192,
        img_size: int = 64,
        grid_size: int = 8,
    ) -> None:
        if grid_size not in (8, 16):
            raise ValueError(f"grid_size must be 8 or 16, got {grid_size}")
        if img_size % grid_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by grid_size ({grid_size})")
        self.in_ch = in_ch
        self.d_model = d_model
        self.img_size = img_size
        self.grid_size = grid_size

        # Stride-1 full-res stage prevents aliasing of 1-px medial skeletons & endpoints
        self.c0 = nn.Conv2d(in_ch, 48, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn0 = nn.GroupNorm(8, 48)

        # Downsample img_size -> grid_size (patch_size=4 -> 2 stride-2 convs; patch_size=8 -> 3 stride-2 convs)
        patch_size = img_size // grid_size
        if patch_size not in (4, 8):
            raise ValueError(f"patch_size (img_size // grid_size) must be 4 or 8, got {patch_size}")

        self.c1 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, 64)
        self.res1 = _DWSepResBlock(64, groups=8)

        if patch_size == 4:
            self.c2 = nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(8, d_model)
            self.c3 = None
            self.gn3 = None
        else:
            self.c2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(8, 128)
            self.c3 = nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1, bias=False)
            self.gn3 = nn.GroupNorm(8, d_model)

        self.norm = nn.LayerNorm(d_model)

    def __call__(self, x: Tensor) -> Tensor:
        h = self.gn0(self.c0(x)).gelu()
        h = self.gn1(self.c1(h)).gelu()
        h = self.res1(h)
        h = self.gn2(self.c2(h)).gelu()
        if self.c3 is not None and self.gn3 is not None:
            h = self.gn3(self.c3(h)).gelu()
        B, C, gH, gW = h.shape
        tokens = h.reshape(B, C, gH * gW).permute(0, 2, 1)  # (B, N, d_model)
        return self.norm(tokens)


# ---------------------------------------------------------------------------
# Pre-LN Transformer Block with RoPE2D
# ---------------------------------------------------------------------------
class _RoPEAttention:
    """Multi-head self-attention with 2D axial rotary position embeddings."""

    def __init__(self, d_model: int, n_heads: int, rope: RoPE2D, bias: bool = False) -> None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope = rope
        self.qkv = nn.Linear(d_model, d_model * 3, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)

    def __call__(self, x: Tensor, grid_h: int, grid_w: int) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, n_heads, N, head_dim)
        q, k = self.rope.apply(q, k, grid_h, grid_w)
        out = q.scaled_dot_product_attention(k, v)
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(out)


class PreLNTransformerBlock:
    """Pre-LayerNorm Transformer block with 2D Axial RoPE and GELU MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope: RoPE2D,
        mlp_ratio: float = 3.0,
        bias: bool = False,
    ) -> None:
        hidden = int(round(d_model * mlp_ratio))
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _RoPEAttention(d_model, n_heads, rope=rope, bias=bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, d_model, bias=True)

    def __call__(self, x: Tensor, grid_h: int, grid_w: int) -> Tensor:
        x = x + self.attn(self.norm1(x), grid_h, grid_w)
        h = self.fc1(self.norm2(x)).gelu()
        x = x + self.fc2(h)
        return x


# ---------------------------------------------------------------------------
# Stroke-Aware Masking & Synthetic Fissure Cracks
# ---------------------------------------------------------------------------
def expand_patch_mask(patch_mask: Tensor, grid_size: int, img_size: int) -> Tensor:
    """Expand ``(B, N)`` patch mask into ``(B, 1, H, W)`` pixel mask."""
    p = img_size // grid_size
    B = patch_mask.shape[0]
    m = patch_mask.reshape(B, 1, grid_size, 1, grid_size, 1)
    m = m.expand(B, 1, grid_size, p, grid_size, p)
    return m.reshape(B, 1, img_size, img_size)


def stroke_aware_mask(
    x: Tensor,
    grid_size: int = 8,
    mask_ratio: float = 0.65,
    ink_bias: float = 2.0,
    crack_prob: float = 0.5,
    max_cracks: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Generate foreground-biased patch mask + optional contiguous crack strips.

    Args:
        x: ``(B, C, H, W)`` geometric glyph tensor (ch 0 = mask, ch 1 = soft_skel).
        grid_size: patch grid resolution (e.g. 8 for 8x8 = 64 patches).
        mask_ratio: fraction of patches to mask per sample.
        ink_bias: strength of foreground ink bias (0.0 = uniform random;
            >0 biases masking toward high-ink / high-skeleton patches so compute
            is spent reconstructing strokes instead of blank background).
        crack_prob: probability per sample of injecting contiguous 1-patch-wide
            crack strips crossing the glyph bounding area.
        max_cracks: max number of crack strips when triggered.
        rng: optional NumPy Generator for reproducible masking.

    Returns:
        (patch_mask, pixel_mask):
          - patch_mask: ``(B, N)`` float32 Tensor in ``{0.0, 1.0}`` (1 = masked)
          - pixel_mask: ``(B, 1, H, W)`` float32 Tensor in ``{0.0, 1.0}``
    """
    if rng is None:
        rng = np.random.default_rng()

    x_np = x.numpy()
    B, C, H, W = x_np.shape
    p = H // grid_size
    N = grid_size * grid_size
    num_mask = max(1, min(N - 1, int(round(N * float(mask_ratio)))))

    # Compute per-patch ink density (favoring mask + skeleton channels)
    m_ch = np.clip(x_np[:, 0], 0.0, 1.0).reshape(B, grid_size, p, grid_size, p)
    ink = m_ch.mean(axis=(2, 4))  # (B, g, g)
    if C >= 2:
        s_ch = np.clip(x_np[:, 1], 0.0, 1.0).reshape(B, grid_size, p, grid_size, p)
        ink = 0.6 * ink + 0.4 * s_ch.mean(axis=(2, 4))
    ink_flat = ink.reshape(B, N)

    patch_mask_np = np.zeros((B, N), dtype=np.float32)

    for b in range(B):
        chosen = np.zeros((grid_size, grid_size), dtype=np.float32)

        # Optional contiguous crack strips (horizontal or vertical across inked rows/cols)
        if crack_prob > 0.0 and max_cracks > 0 and rng.random() < crack_prob:
            n_cracks = int(rng.integers(1, max_cracks + 1))
            row_ink = ink[b].sum(axis=1)
            col_ink = ink[b].sum(axis=0)
            for _ in range(n_cracks):
                if int(chosen.sum()) >= num_mask:
                    break
                if rng.random() < 0.5:
                    # Horizontal fissure along a high-ink row
                    probs = row_ink + 1e-3
                    probs = probs / probs.sum()
                    r = int(rng.choice(grid_size, p=probs))
                    c0 = int(rng.integers(0, max(1, grid_size // 2)))
                    c1 = min(grid_size, c0 + int(rng.integers(max(2, grid_size // 2), grid_size + 1)))
                    chosen[r, c0:c1] = 1.0
                else:
                    # Vertical fissure along a high-ink column
                    probs = col_ink + 1e-3
                    probs = probs / probs.sum()
                    c = int(rng.choice(grid_size, p=probs))
                    r0 = int(rng.integers(0, max(1, grid_size // 2)))
                    r1 = min(grid_size, r0 + int(rng.integers(max(2, grid_size // 2), grid_size + 1)))
                    chosen[r0:r1, c] = 1.0

        # If cracks exceeded num_mask, randomly trim back to num_mask
        chosen_flat = chosen.reshape(N)
        cur = int(chosen_flat.sum())
        if cur > num_mask:
            ones_idx = np.flatnonzero(chosen_flat > 0.5)
            drop = rng.choice(ones_idx, size=cur - num_mask, replace=False)
            chosen_flat[drop] = 0.0
        elif cur < num_mask:
            # Fill remaining slots via foreground-biased Gumbel-top-k without replacement
            rem = num_mask - cur
            avail = np.flatnonzero(chosen_flat < 0.5)
            if ink_bias > 0.0:
                log_w = ink_bias * np.log(ink_flat[b, avail] + 0.02)
            else:
                log_w = np.zeros_like(avail, dtype=np.float32)
            gumbel = -np.log(-np.log(np.clip(rng.random(avail.shape[0]), 1e-6, 1.0 - 1e-6)))
            scores = log_w + gumbel
            pick_local = np.argpartition(scores, -rem)[-rem:]
            chosen_flat[avail[pick_local]] = 1.0

        patch_mask_np[b] = chosen_flat

    patch_mask = Tensor(patch_mask_np)
    pixel_mask = expand_patch_mask(patch_mask, grid_size=grid_size, img_size=H)
    return patch_mask, pixel_mask


def apply_stroke_cracks(
    x: Tensor,
    prob: float = 0.5,
    max_width: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """Inject thin pixel-level synthetic cracks across ``(B, C, H, W)`` glyph tensors.

    Simulates oracle-bone shell fractures, bamboo-slip splits, and rubbing wear
    inside *visible* patches so the encoder learns to bridge broken strokes.
    """
    if rng is None:
        rng = np.random.default_rng()
    out = x.numpy().copy()
    B, _, H, W = out.shape
    for b in range(B):
        if rng.random() >= prob:
            continue
        width = int(rng.integers(1, max_width + 1))
        if rng.random() < 0.5:
            y0 = int(rng.integers(H // 6, max(H // 6 + 1, (5 * H) // 6)))
            x0 = int(rng.integers(0, W // 3))
            x1 = int(rng.integers((2 * W) // 3, W))
            out[b, :, y0 : min(H, y0 + width), x0:x1] = 0.0
        else:
            x0 = int(rng.integers(W // 6, max(W // 6 + 1, (5 * W) // 6)))
            y0 = int(rng.integers(0, H // 3))
            y1 = int(rng.integers((2 * H) // 3, H))
            out[b, :, y0:y1, x0 : min(W, x0 + width)] = 0.0
    return Tensor(out)


# ---------------------------------------------------------------------------
# EpiMAE Encoder (<3M params) & Lightweight Asymmetric Decoder
# ---------------------------------------------------------------------------
class EpiMAEEncoder:
    """Compact Hybrid Conv-Stem + Axial-RoPE ViT encoder (<3M parameters)."""

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        grid_size: int = 8,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_ratio: float = 3.0,
        emb_dim: int = 128,
        rope_base: float = 100.0,
    ) -> None:
        self.in_ch = in_ch
        self.img_size = img_size
        self.grid_size = grid_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim

        self.stem = StrokeConvStem(in_ch=in_ch, d_model=d_model, img_size=img_size, grid_size=grid_size)
        self.rope = RoPE2D(head_dim=d_model // n_heads, base=rope_base)
        self.blocks: List[PreLNTransformerBlock] = [
            PreLNTransformerBlock(d_model=d_model, n_heads=n_heads, rope=self.rope, mlp_ratio=mlp_ratio)
            for _ in range(n_layers)
        ]
        self.norm = nn.LayerNorm(d_model)
        self.enc_mask_token = (Tensor.randn(1, 1, d_model) * 0.02).contiguous()
        self.enc_mask_token.requires_grad = True
        self.emb_proj = nn.Linear(d_model, emb_dim, bias=True)

    def encode_tokens(self, x: Tensor, patch_mask: Optional[Tensor] = None) -> Tensor:
        """Encode ``(B, C, H, W)`` into dense ``(B, N, d_model)`` patch tokens.

        When ``patch_mask`` is supplied during MAE pretraining, masked patches are
        zeroed in pixel space (preventing leakage through overlapping 3x3 convs)
        and replaced with ``enc_mask_token`` before entering the Transformer blocks.
        """
        if patch_mask is not None:
            pixel_mask = expand_patch_mask(patch_mask, grid_size=self.grid_size, img_size=self.img_size)
            x_in = x * (1.0 - pixel_mask)
        else:
            x_in = x

        tokens = self.stem(x_in)  # (B, N, d_model)
        if patch_mask is not None:
            m = patch_mask.unsqueeze(-1)  # (B, N, 1)
            tokens = tokens * (1.0 - m) + self.enc_mask_token * m

        for blk in self.blocks:
            tokens = blk(tokens, self.grid_size, self.grid_size)
        return self.norm(tokens)

    def extract_embedding(self, x: Tensor) -> Dict[str, Tensor]:
        """Inference/downstream interface.

        Returns:
            dict containing:
              - ``embedding``: ``(B, emb_dim)`` L2-normalized global descriptor
              - ``patch_tokens``: ``(B, grid_size*grid_size, d_model)`` dense tokens
              - ``patch_grid``: ``(B, grid_size, grid_size, d_model)`` spatial grid view
        """
        tokens = self.encode_tokens(x, patch_mask=None)  # (B, N, d_model)
        pooled = tokens.mean(axis=1)                    # (B, d_model)
        emb = _l2_normalize(self.emb_proj(pooled), dim=-1)
        B, N, D = tokens.shape
        return {
            "embedding": emb,
            "patch_tokens": tokens,
            "patch_grid": tokens.reshape(B, self.grid_size, self.grid_size, D),
        }

    def __call__(self, x: Tensor) -> Dict[str, Tensor]:
        return self.extract_embedding(x)


class EpiMAEDecoder:
    """Lightweight asymmetric MAE decoder (training-only, discarded at export)."""

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        grid_size: int = 8,
        enc_dim: int = 192,
        dec_dim: int = 128,
        dec_layers: int = 2,
        dec_heads: int = 4,
        mlp_ratio: float = 2.5,
        rope_base: float = 100.0,
    ) -> None:
        self.in_ch = in_ch
        self.img_size = img_size
        self.grid_size = grid_size
        self.patch_size = img_size // grid_size
        self.dec_dim = dec_dim

        self.in_proj = nn.Linear(enc_dim, dec_dim, bias=True)
        self.mask_token = (Tensor.randn(1, 1, dec_dim) * 0.02).contiguous()
        self.mask_token.requires_grad = True
        self.rope = RoPE2D(head_dim=dec_dim // dec_heads, base=rope_base)
        self.blocks: List[PreLNTransformerBlock] = [
            PreLNTransformerBlock(d_model=dec_dim, n_heads=dec_heads, rope=self.rope, mlp_ratio=mlp_ratio)
            for _ in range(dec_layers)
        ]
        self.norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, in_ch * self.patch_size * self.patch_size, bias=True)

    def __call__(self, enc_tokens: Tensor, patch_mask: Tensor) -> Tensor:
        """Predict full ``(B, in_ch, H, W)`` geometric tensor from encoder tokens."""
        h = self.in_proj(enc_tokens)
        m = patch_mask.unsqueeze(-1)
        h = h * (1.0 - m) + self.mask_token * m
        for blk in self.blocks:
            h = blk(h, self.grid_size, self.grid_size)
        h = self.norm(h)
        patches = self.head(h)  # (B, N, C*p*p)
        B = patches.shape[0]
        g = self.grid_size
        p = self.patch_size
        C = self.in_ch
        # Unpatchify: (B, g, g, C, p, p) -> (B, C, g, p, g, p) -> (B, C, H, W)
        img = (
            patches.reshape(B, g, g, C, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, C, g * p, g * p)
        )
        return img


# ---------------------------------------------------------------------------
# Reconstruction Loss (Weighted MSE + Soft-Dice on masked patches)
# ---------------------------------------------------------------------------
DEFAULT_CHANNEL_WEIGHTS: Tuple[float, ...] = (1.5, 3.0, 1.0, 1.0, 1.2, 2.5)


def mae_reconstruction_loss(
    pred: Tensor,
    target: Tensor,
    pixel_mask: Tensor,
    channel_weights: Optional[Tuple[float, ...]] = None,
    fg_weight: float = 4.0,
    dice_weight: float = 0.5,
    eps: float = 1e-5,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Masked weighted MSE + soft-Dice loss for 6-ch geometric glyph reconstruction.

    Heavily weights medial skeleton (ch 1), skeleton topology (ch 5), and
    foreground stroke pixels so the decoder cannot cheat by predicting blank bg.
    """
    C = target.shape[1]
    if channel_weights is None:
        if C == len(DEFAULT_CHANNEL_WEIGHTS):
            cw = DEFAULT_CHANNEL_WEIGHTS
        else:
            cw = tuple([1.0] * C)
    else:
        cw = channel_weights
    cw_t = Tensor(np.array(cw, dtype=np.float32)).reshape(1, C, 1, 1)

    # Foreground pixel weight boost from ch 0 (mask)
    fg = (target[:, 0:1] > 0.25).cast(dtypes.float32)
    pix_w = (1.0 + float(fg_weight) * fg) * pixel_mask  # (B, 1, H, W)

    sq_err = (pred - target).square() * cw_t * pix_w
    denom = (pix_w.sum() * float(sum(cw))).maximum(eps)
    mse_loss = sq_err.sum() / denom

    # Soft-Dice on binary-ish foreground channels (mask ch 0 + soft_skel ch 1)
    dice_ch = min(2, C)
    dice_terms: List[Tensor] = []
    for c in range(dice_ch):
        p_c = pred[:, c : c + 1].sigmoid() * pixel_mask
        t_c = target[:, c : c + 1].clamp(0.0, 1.0) * pixel_mask
        inter = (p_c * t_c).sum()
        card = p_c.sum() + t_c.sum()
        dice_terms.append(1.0 - (2.0 * inter + eps) / (card + eps))
    dice_loss = dice_terms[0] if len(dice_terms) == 1 else (dice_terms[0] + dice_terms[1]) * 0.5

    total = mse_loss + float(dice_weight) * dice_loss
    return total, {"mse": mse_loss, "dice": dice_loss}


# ---------------------------------------------------------------------------
# Full EpiMAE Wrapper
# ---------------------------------------------------------------------------
class EpiMAE:
    """Stroke-Aware Masked Autoencoder combining EpiMAEEncoder & EpiMAEDecoder."""

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        grid_size: int = 8,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_ratio: float = 3.0,
        emb_dim: int = 128,
        dec_dim: int = 128,
        dec_layers: int = 2,
        dec_heads: int = 4,
        mask_ratio: float = 0.65,
        ink_bias: float = 2.0,
        crack_prob: float = 0.5,
    ) -> None:
        self.in_ch = in_ch
        self.img_size = img_size
        self.grid_size = grid_size
        self.mask_ratio = mask_ratio
        self.ink_bias = ink_bias
        self.crack_prob = crack_prob

        self.encoder = EpiMAEEncoder(
            in_ch=in_ch,
            img_size=img_size,
            grid_size=grid_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            emb_dim=emb_dim,
        )
        self.decoder = EpiMAEDecoder(
            in_ch=in_ch,
            img_size=img_size,
            grid_size=grid_size,
            enc_dim=d_model,
            dec_dim=dec_dim,
            dec_layers=dec_layers,
            dec_heads=dec_heads,
        )

    def __call__(
        self,
        x_clean: Tensor,
        patch_mask: Optional[Tensor] = None,
        x_input: Optional[Tensor] = None,
        fg_weight: float = 4.0,
        dice_weight: float = 0.5,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Tensor]:
        """Run one self-supervised stroke-masked reconstruction forward pass."""
        if patch_mask is None:
            patch_mask, pixel_mask = stroke_aware_mask(
                x_clean,
                grid_size=self.grid_size,
                mask_ratio=self.mask_ratio,
                ink_bias=self.ink_bias,
                crack_prob=self.crack_prob,
                rng=rng,
            )
        else:
            pixel_mask = expand_patch_mask(patch_mask, grid_size=self.grid_size, img_size=self.img_size)

        src = x_clean if x_input is None else x_input
        enc_tokens = self.encoder.encode_tokens(src, patch_mask=patch_mask)
        pred = self.decoder(enc_tokens, patch_mask=patch_mask)
        loss, parts = mae_reconstruction_loss(
            pred,
            x_clean,
            pixel_mask=pixel_mask,
            fg_weight=fg_weight,
            dice_weight=dice_weight,
        )
        return {
            "loss": loss,
            "mse": parts["mse"],
            "dice": parts["dice"],
            "pred": pred,
            "patch_mask": patch_mask,
            "pixel_mask": pixel_mask,
        }

    def extract_embedding(self, x: Tensor) -> Dict[str, Tensor]:
        """Export/inference interface (decoder is completely bypassed)."""
        return self.encoder.extract_embedding(x)

    def param_breakdown(self) -> Dict[str, int]:
        """Return parameter counts for each component and totals."""
        stem = _count_params(self.encoder.stem)
        blocks = sum(_count_params(b) for b in self.encoder.blocks)
        head = _count_params(self.encoder.norm) + _count_params(self.encoder.emb_proj)
        enc_mask = _count_params(self.encoder.enc_mask_token)
        encoder_total = _count_params(self.encoder)
        decoder_total = _count_params(self.decoder)
        return {
            "stem": stem,
            "blocks": blocks,
            "head": head,
            "enc_mask_token": enc_mask,
            "encoder_total": encoder_total,
            "decoder_total": decoder_total,
            "total": encoder_total + decoder_total,
        }


__all__ = [
    "DEFAULT_CHANNEL_WEIGHTS",
    "EpiMAE",
    "EpiMAEDecoder",
    "EpiMAEEncoder",
    "PreLNTransformerBlock",
    "RoPE2D",
    "StrokeConvStem",
    "apply_stroke_cracks",
    "expand_patch_mask",
    "mae_reconstruction_loss",
    "stroke_aware_mask",
]
