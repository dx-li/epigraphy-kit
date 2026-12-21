"""EpiLoopTRM: Weight-tied Recurrent-Depth Dual-Stream Transformer for ancient Chinese epigraphy.

Architectural Thesis (Huginn / TRM / HRM style):
  Ancient glyph decipherment is iterative hypothesis refinement:
    1) Trace thin, faded, or broken 1-px strokes & bridge 1-2 px gaps.
    2) Group strokes into compositional radicals / structural slots.
    3) Disambiguate 1-stroke-difference lookalikes (e.g. 未/末, 土/士, 己/已/巳, 大/太/犬).

  Static 6-layer <2M CNNs lack reasoning depth for hard degraded rubbings (PD300) and
  damaged woodblock glyphs (Song Hanjian TE00005). By looping weight-tied dual-stream
  blocks for T = 4..12 iterations with **persistent gated input injection** at every step,
  EpiLoopTRM achieves 28..76+ effective sublayers inside <1.8M parameters AND supports
  genuine **test-time compute scaling** via absolute-step conditioning and ACT-lite halting.

Key Guarantees:
  - Pure tinygrad 0.14 (CPU / Metal / CUDA / @TinyJit safe).
  - ZERO `.numpy()` sync inside `__call__`, deep-supervision loss, or ponder loss.
    (`forward_early_exit` is an explicit eval-only helper for adaptive stopping.)
  - Native `BNNeck1d(emb_dim)` right before `l2_norm` at every loop (Round 1 finding #126):
    guarantees batch-centered isotropy (`mean_cos ~ 0`) and prevents step-1 cone collapse
    at 12,896+ classes. Only the final loop mutates running_mean/running_var.
  - Per-head QK-Norm (RMSNorm) + bounded AdaLN-lite (`1 + tanh(scale)`) prevent attention
    entropy collapse and activation blow-up when extrapolating to unseen test-time depths T.
  - Absolute loop-step conditioning (sinusoidal + clamped learned table) guarantees exact
    prefix equivalence: loop k of a T=8 run matches loop k of a T=k run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tinygrad import Tensor, dtypes, nn

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_models import BNNeck1d, LayerNorm2d, l2_norm


# ---------------------------------------------------------------------------
# Initialization & Math Helpers (pure tinygrad, zero .numpy() in forward/loss)
# ---------------------------------------------------------------------------
def _make_leaf_randn(shape: Tuple[int, ...], scale: float = 0.02) -> Tensor:
    """Create a realized contiguous float32 parameter respecting Tensor.manual_seed."""
    return (Tensor.randn(*shape, dtype=dtypes.float32) * scale).contiguous().realize()


def _make_2d_rope_tables(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Precompute exact 2D-RoPE (Y, X) cos/sin tables shaped (1, 1, H*W, head_dim//4)."""
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 for 2D-RoPE, got {head_dim}")
    quarter = head_dim // 4
    inv_freq = [theta ** (-float(k) / float(quarter)) for k in range(quarter)]

    cos_y, sin_y, cos_x, sin_x = [], [], [], []
    for iy in range(grid_h):
        for ix in range(grid_w):
            cos_y.append([math.cos(iy * f) for f in inv_freq])
            sin_y.append([math.sin(iy * f) for f in inv_freq])
            cos_x.append([math.cos(ix * f) for f in inv_freq])
            sin_x.append([math.sin(ix * f) for f in inv_freq])

    n_tok = grid_h * grid_w
    return (
        Tensor(cos_y, dtype=dtypes.float32).reshape(1, 1, n_tok, quarter).realize(),
        Tensor(sin_y, dtype=dtypes.float32).reshape(1, 1, n_tok, quarter).realize(),
        Tensor(cos_x, dtype=dtypes.float32).reshape(1, 1, n_tok, quarter).realize(),
        Tensor(sin_x, dtype=dtypes.float32).reshape(1, 1, n_tok, quarter).realize(),
    )


def _sinusoidal_step_vec(step: int, dim: int, max_period: float = 1000.0) -> Tensor:
    """Absolute sinusoidal embedding for loop index `step`, shaped (1, 1, dim)."""
    half = dim // 2
    vals: List[float] = []
    for i in range(half):
        freq = max_period ** (-float(i) / float(max(half - 1, 1)))
        ang = float(step) * freq
        vals.append(math.cos(ang))
    for i in range(half):
        freq = max_period ** (-float(i) / float(max(half - 1, 1)))
        ang = float(step) * freq
        vals.append(math.sin(ang))
    if len(vals) < dim:
        vals.append(0.0)
    return Tensor(vals, dtype=dtypes.float32).reshape(1, 1, dim)


def apply_2d_rope(
    x: Tensor,
    cos_y: Tensor,
    sin_y: Tensor,
    cos_x: Tensor,
    sin_x: Tensor,
) -> Tensor:
    """Apply factorized 2D Rotary Position Embedding to (B, H, N, head_dim)."""
    q = x.shape[-1] // 4
    y0 = x[:, :, :, :q]
    y1 = x[:, :, :, q : 2 * q]
    x0 = x[:, :, :, 2 * q : 3 * q]
    x1 = x[:, :, :, 3 * q :]

    cy = cos_y.detach()
    sy = sin_y.detach()
    cx = cos_x.detach()
    sx = sin_x.detach()

    y_rot = (y0 * cy - y1 * sy).cat(y0 * sy + y1 * cy, dim=-1)
    x_rot = (x0 * cx - x1 * sx).cat(x0 * sx + x1 * cx, dim=-1)
    return y_rot.cat(x_rot, dim=-1)


def modulate_adaln(h: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Bounded AdaLN-lite modulation: scale in (0, 2) keeps arbitrary-depth loops stable."""
    return h * (1.0 + scale.tanh()) + shift


# ---------------------------------------------------------------------------
# Core Transformer Primitives (stateless, @TinyJit-safe)
# ---------------------------------------------------------------------------
class RMSNorm:
    """Root Mean Square Layer Normalization over the last dimension."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim, dtype=dtypes.float32)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        return x * (x.square().mean(axis=-1, keepdim=True) + self.eps).rsqrt() * self.weight


class SwiGLU:
    """Bias-free SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int):
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: Tensor) -> Tensor:
        return self.w_down(self.w_gate(x).silu() * self.w_up(x))


class MultiHeadAttention:
    """Multi-head self-/cross-attention with per-head QK-Norm & optional 2D-RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_rope: bool = False,
        qk_norm: bool = True,
    ):
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.use_rope = use_rope
        if use_rope and self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for 2D-RoPE")

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def __call__(
        self,
        x_q: Tensor,
        kv: Optional[Tensor] = None,
        rope: Optional[Tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    ) -> Tensor:
        x_kv = x_q if kv is None else kv
        bsz, n_q, _ = x_q.shape
        n_k = x_kv.shape[1]

        q = self.q_proj(x_q).reshape(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_kv).reshape(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_kv).reshape(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        if self.use_rope and rope is not None:
            q = apply_2d_rope(q, *rope)
            k = apply_2d_rope(k, *rope)

        attn = (q @ k.transpose(-2, -1) * self.scale).softmax(axis=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, n_q, self.d_model)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# Stride-1 High-Res Anisotropic Conv Stem -> Patch Token Grid x_in
# ---------------------------------------------------------------------------
class _AnisoResidualConvBlock:
    """Anisotropic depthwise strip-conv block (3x3 + 1x5 + 5x1) for stroke continuity."""

    def __init__(self, dim: int):
        self.dw_3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw_1x5 = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim)
        self.dw_5x1 = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        y = self.dw_3x3(x) + self.dw_1x5(x) + self.dw_5x1(x)
        return x + self.pw(self.norm(y).silu())


class _LocalStemBlock:
    """Stride-1 3x3 depthwise-pointwise residual refinement at full input resolution."""

    def __init__(self, dim: int):
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        return x + self.pw(self.norm(self.dw(x)).silu())


class HighResGlyphStem:
    """Stride-1 full-res stem preserving 1-px skeletons & endpoints -> (B, G*G, d_model)."""

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        grid_size: int = 8,
        d_model: int = 192,
        stem_dims: Tuple[int, int, int] = (32, 48, 64),
    ):
        if img_size % grid_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by grid_size ({grid_size})")
        ratio = img_size // grid_size
        if ratio not in (4, 8):
            raise ValueError(f"img_size // grid_size must be 4 or 8 (e.g. 16x16 or 8x8 on 64x64), got {ratio}")

        self.img_size = img_size
        self.grid_size = grid_size
        self.d_model = d_model
        self.ratio = ratio
        c0, c1, c2 = stem_dims

        # Stage 0: Stride-1 full resolution preserves 1-px skeletons & endpoints/junctions
        self.c0 = nn.Conv2d(in_ch, c0, kernel_size=3, stride=1, padding=1)
        self.n0 = LayerNorm2d(c0)
        self.r0 = _LocalStemBlock(c0)

        # Stage 1: /2 (64 -> 32)
        self.c1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.n1 = LayerNorm2d(c1)
        self.r1 = _AnisoResidualConvBlock(c1)

        # Stage 2: /4 (32 -> 16)
        self.c2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.n2 = LayerNorm2d(c2)
        self.r2 = _AnisoResidualConvBlock(c2)

        # Stage 3: /8 (16 -> 8) for grid_size=8, or stride-1 proj (16 -> 16) for grid_size=16
        s3 = 2 if ratio == 8 else 1
        self.c3 = nn.Conv2d(c2, d_model, kernel_size=3, stride=s3, padding=1)
        self.n3 = LayerNorm2d(d_model)

        # Factorized 2D spatial anchor breaks left-right / top-bottom radical symmetry
        self.row_emb = _make_leaf_randn((1, grid_size, 1, d_model), scale=0.02)
        self.col_emb = _make_leaf_randn((1, 1, grid_size, d_model), scale=0.02)
        self.out_norm = RMSNorm(d_model)

    def __call__(self, x: Tensor) -> Tensor:
        h = self.r0(self.n0(self.c0(x)).silu())
        h = self.r1(self.n1(self.c1(h)).silu())
        h = self.r2(self.n2(self.c2(h)).silu())
        h = self.n3(self.c3(h)).silu()  # (B, d_model, G, G)

        bsz, d, gh, gw = h.shape
        tok = h.permute(0, 2, 3, 1)  # (B, G, G, d_model)
        if gh == self.grid_size and gw == self.grid_size:
            tok = tok + self.row_emb + self.col_emb
        return self.out_norm(tok.reshape(bsz, gh * gw, d))


# ---------------------------------------------------------------------------
# Absolute Loop-Step Conditioning (supports arbitrary test-time T)
# ---------------------------------------------------------------------------
class LoopTimeEmbedding:
    """Sinusoidal(t) + clamped learned loop embedding table -> AdaLN conditioning vector.

    Conditioned strictly on absolute loop index `t` (never `t / T`) so early-exit
    predictions at loop k from a T=8 run are mathematically identical to T=k!
    """

    def __init__(self, d_t: int = 64, max_loops: int = 16):
        self.d_t = d_t
        self.max_loops = max_loops
        # Precomputed sinusoidal vectors for fast static indexing on t < max_loops
        self._sin_cache = [
            _sinusoidal_step_vec(t, d_t).realize() for t in range(max_loops)
        ]
        self.loop_table = _make_leaf_randn((max_loops, d_t), scale=0.02)
        self.fc1 = nn.Linear(d_t, d_t)
        self.fc2 = nn.Linear(d_t, d_t)

    def __call__(self, step: int) -> Tensor:
        if step < self.max_loops:
            sin_v = self._sin_cache[step].detach()
            idx = step
        else:
            sin_v = _sinusoidal_step_vec(step, self.d_t).detach()
            idx = self.max_loops - 1
        learned = self.loop_table[idx : idx + 1].reshape(1, 1, self.d_t)
        return self.fc2(self.fc1(sin_v + learned).silu())  # (1, 1, d_t)


# ---------------------------------------------------------------------------
# Weight-Tied Dual-Stream Recurrent Blocks: Fast z & Slow y
# ---------------------------------------------------------------------------
class FastScratchpadBlock:
    """Fast stroke-tracing scratchpad z: gated x_in injection + 2D-RoPE SA + y->z FB + SwiGLU."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 512,
        d_t: int = 64,
        use_top_down: bool = True,
    ):
        self.d_model = d_model
        self.use_top_down = use_top_down

        # Persistent gated input injection (Huginn / TRM anchor to stem tokens x_in)
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.in_gate = nn.Linear(d_model * 2, d_model, bias=True)

        # AdaLN-lite modulation: (shift, scale) for SA, top-down FB, and SwiGLU
        n_mod = 6 if use_top_down else 4
        self.n_mod = n_mod
        self.adaln_proj = nn.Linear(d_t, n_mod * d_model, bias=True)

        # 2D-RoPE Self-Attention over stroke grid tokens z
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=True, qk_norm=True)

        # Optional HRM/TRM top-down cross-attention: slow hypothesis y guides z re-tracing
        if use_top_down:
            self.norm_fb = RMSNorm(d_model)
            self.norm_kv_y = RMSNorm(d_model)
            self.cross_y = MultiHeadAttention(d_model, n_heads, use_rope=False, qk_norm=True)
        else:
            self.norm_fb = None
            self.norm_kv_y = None
            self.cross_y = None

        # SwiGLU FFN
        self.norm_ff = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def __call__(
        self,
        z: Tensor,
        x_in: Tensor,
        y: Tensor,
        t_emb: Tensor,
        rope: Tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> Tensor:
        # 1. Persistent gated input injection from stem tokens x_in
        x_p = self.in_proj(x_in)
        gate = self.in_gate(z.cat(x_p, dim=-1)).sigmoid()
        z = z + gate * x_p

        # 2. AdaLN-lite time modulation parameters (1, 1, n_mod * d_model)
        mods = self.adaln_proj(t_emb)
        d = self.d_model
        s1, c1 = mods[:, :, 0:d], mods[:, :, d : 2 * d]
        z = z + self.self_attn(modulate_adaln(self.norm1(z), s1, c1), rope=rope)

        # 3. Top-down hypothesis feedback y -> z
        if self.use_top_down and self.cross_y is not None:
            s2, c2 = mods[:, :, 2 * d : 3 * d], mods[:, :, 3 * d : 4 * d]
            s3, c3 = mods[:, :, 4 * d : 5 * d], mods[:, :, 5 * d : 6 * d]
            z = z + self.cross_y(
                modulate_adaln(self.norm_fb(z), s2, c2),
                kv=self.norm_kv_y(y),
            )
        else:
            s3, c3 = mods[:, :, 2 * d : 3 * d], mods[:, :, 3 * d : 4 * d]

        # 4. SwiGLU refinement
        z = z + self.ffn(modulate_adaln(self.norm_ff(z), s3, c3))
        return z


class SlowHypothesisBlock:
    """Slow radical/glyph hypothesis slots y: slot SA + cross-attn(y<-z) + SwiGLU."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 512,
        d_t: int = 64,
    ):
        self.d_model = d_model
        self.adaln_proj = nn.Linear(d_t, 6 * d_model, bias=True)

        # Hypothesis slot coordination (resolves radical layout & competing interpretations)
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=False, qk_norm=True)

        # Compositional cross-attention readout from fast stroke scratchpad z
        self.norm2 = RMSNorm(d_model)
        self.norm_kv_z = RMSNorm(d_model)
        self.cross_z = MultiHeadAttention(d_model, n_heads, use_rope=False, qk_norm=True)

        # SwiGLU FFN
        self.norm_ff = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def __call__(self, y: Tensor, z: Tensor, t_emb: Tensor) -> Tensor:
        mods = self.adaln_proj(t_emb)
        d = self.d_model
        s1, c1 = mods[:, :, 0:d], mods[:, :, d : 2 * d]
        s2, c2 = mods[:, :, 2 * d : 3 * d], mods[:, :, 3 * d : 4 * d]
        s3, c3 = mods[:, :, 4 * d : 5 * d], mods[:, :, 5 * d : 6 * d]

        y = y + self.self_attn(modulate_adaln(self.norm1(y), s1, c1))
        y = y + self.cross_z(
            modulate_adaln(self.norm2(y), s2, c2),
            kv=self.norm_kv_z(z),
        )
        y = y + self.ffn(modulate_adaln(self.norm_ff(y), s3, c3))
        return y


# ---------------------------------------------------------------------------
# EpiLoopTRM: Complete Dual-Stream Looping Epigraphy Encoder
# ---------------------------------------------------------------------------
class EpiLoopTRM:
    """Weight-tied Dual-Stream Recurrent-Depth Transformer for ancient Chinese epigraphy.

    Args:
        in_ch: Input channels (default 6 for build_6ch_geometric_input; supports 4 or 1).
        img_size: Input height/width (default 64).
        grid_size: Patch token grid size (default 8 -> N=64 tokens; supports 16 -> N=256).
        d_model: Recurrent latent width (default 192).
        n_heads: Attention heads (default 6 -> head_dim=32, divisible by 4 for 2D-RoPE).
        ffn_dim: SwiGLU hidden width (default 512).
        d_t: Loop-time embedding dimension (default 64).
        num_slots: Number of slow hypothesis/radical slots M (default 6, typical 4..8).
        slot_dim: Per-slot output descriptor dimension (default 64).
        emb_dim: Global L2-normalized embedding dimension (default 128).
        n_loops: Default recurrent loops T (default 6; arbitrary T>=1 at train/eval).
        n_inner: Fast z refinements per slow y step (default 1; set 2 for TRM double-trace).
        max_loops: Learned loop-table capacity (higher T falls back to sin(t)+table[-1]).
        stem_dims: Conv stem channel widths (default (32, 48, 64)).
        use_top_down: Enable y->z top-down cross-attention feedback (default True).
        rope_theta: Base wavelength for 2D-RoPE (default 10000.0).
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        grid_size: int = 8,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 512,
        d_t: int = 64,
        num_slots: int = 6,
        slot_dim: int = 64,
        emb_dim: int = 128,
        n_loops: int = 6,
        n_inner: int = 1,
        max_loops: int = 16,
        stem_dims: Tuple[int, int, int] = (32, 48, 64),
        use_top_down: bool = True,
        rope_theta: float = 10000.0,
    ):
        if n_loops < 1 or n_inner < 1:
            raise ValueError(f"n_loops ({n_loops}) and n_inner ({n_inner}) must be >= 1")
        if num_slots < 1:
            raise ValueError(f"num_slots ({num_slots}) must be >= 1")

        self.in_ch = in_ch
        self.img_size = img_size
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.ffn_dim = ffn_dim
        self.d_t = d_t
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.emb_dim = emb_dim
        self.n_loops = n_loops
        self.n_inner = n_inner
        self.max_loops = max_loops
        self.use_top_down = use_top_down

        # 1. High-resolution stride-1 conv stem -> (B, N, d_model)
        self.stem = HighResGlyphStem(
            in_ch=in_ch,
            img_size=img_size,
            grid_size=grid_size,
            d_model=d_model,
            stem_dims=stem_dims,
        )

        # 2. Precomputed 2D-RoPE tables (non-trainable buffers)
        cy, sy, cx, sx = _make_2d_rope_tables(
            grid_size, grid_size, d_model // n_heads, theta=rope_theta
        )
        self.rope_cos_y = cy
        self.rope_sin_y = sy
        self.rope_cos_x = cx
        self.rope_sin_x = sx

        # 3. Absolute loop-step conditioning & learned initial hypothesis slots y_0
        self.time_emb = LoopTimeEmbedding(d_t=d_t, max_loops=max_loops)
        self.y_init = _make_leaf_randn((1, num_slots, d_model), scale=0.02)

        # 4. Weight-tied Dual-Stream recurrent blocks
        self.z_block = FastScratchpadBlock(
            d_model=d_model,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            d_t=d_t,
            use_top_down=use_top_down,
        )
        self.y_block = SlowHypothesisBlock(
            d_model=d_model,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            d_t=d_t,
        )

        # 5. Shared per-loop readout head + native BNNeck1d (mandatory vs cone collapse!)
        self.head_norm = RMSNorm(d_model)
        self.slot_proj = nn.Linear(d_model, slot_dim, bias=False)
        self.global_fc = nn.Linear(num_slots * slot_dim + d_model, emb_dim, bias=False)
        self.bn = BNNeck1d(emb_dim)

        # 6. ACT-lite learned halting / confidence gate (shared across loops)
        halt_hidden = max(32, d_t)
        self.halt_fc1 = nn.Linear(d_model * 2 + d_t, halt_hidden, bias=True)
        self.halt_fc2 = nn.Linear(halt_hidden, 1, bias=True)
        # Encourage multiple loops at init: sigmoid(-1.0) ~= 0.27
        self.halt_fc2.bias = Tensor([-1.0], dtype=dtypes.float32).contiguous().realize()

    def _rope(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return (self.rope_cos_y, self.rope_sin_y, self.rope_cos_x, self.rope_sin_x)

    def _bn_apply(self, raw_emb: Tensor, training: bool, update_stats: bool) -> Tensor:
        """Apply native BNNeck1d; only the final loop updates running_mean/running_var."""
        if update_stats or not training:
            return self.bn(raw_emb, training=training if update_stats else False)
        # Intermediate training loop: batch-center with shared affine params so every loop
        # remains isotropic (mean_cos ~ 0) without polluting final-depth running stats.
        mu = raw_emb.mean(axis=0, keepdim=True)
        var = (raw_emb - mu).square().mean(axis=0, keepdim=True)
        x_hat = (raw_emb - mu) * (var + self.bn.eps).rsqrt()
        return x_hat * self.bn.weight + self.bn.bias

    def _halt_prob(self, y_n: Tensor, t_emb: Tensor, bsz: int) -> Tensor:
        """Compute scalar halting probability h_t in (0, 1), shaped (B, 1)."""
        y_mean = y_n.mean(axis=1)
        y_max = y_n.max(axis=1)
        t_b = t_emb.reshape(1, self.d_t).expand(bsz, self.d_t)
        h = self.halt_fc1(y_mean.cat(y_max, t_b, dim=1)).silu()
        return self.halt_fc2(h).sigmoid()

    def _readout_y(
        self,
        y: Tensor,
        t_emb: Tensor,
        training: bool,
        update_bn_stats: bool,
        need_emb: bool,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor]:
        bsz = y.shape[0]
        y_n = self.head_norm(y)
        h_t = self._halt_prob(y_n, t_emb, bsz)
        if not need_emb:
            return None, None, h_t
        slot_raw = self.slot_proj(y_n)  # (B, M, slot_dim)
        slots = l2_norm(slot_raw)
        y_flat = slot_raw.reshape(bsz, self.num_slots * self.slot_dim)
        y_mean = y_n.mean(axis=1)
        raw_emb = self.global_fc(y_flat.cat(y_mean, dim=1))
        emb = l2_norm(self._bn_apply(raw_emb, training=training, update_stats=update_bn_stats))
        return emb, slots, h_t

    def _step(
        self,
        z: Tensor,
        y: Tensor,
        x_in: Tensor,
        step: int,
        rope: Tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Run one outer recurrent iteration: n_inner fast z passes + 1 slow y pass."""
        t_emb = self.time_emb(step)
        for _ in range(self.n_inner):
            z = self.z_block(z, x_in, y, t_emb, rope)
        y = self.y_block(y, z, t_emb)
        return z, y, t_emb

    def __call__(
        self,
        x: Tensor,
        training: bool = False,
        n_loops: Optional[int] = None,
        return_all_loops: bool = False,
        detach_first_k: int = 0,
    ) -> Dict[str, Any]:
        """Static-graph, zero-host-sync forward pass (@TinyJit safe).

        Args:
            x: (B, in_ch, H, W) input tensor.
            training: Enable BNNeck1d batch centering & running stat update.
            n_loops: Override default recurrent depth T (supports arbitrary T >= 1).
            return_all_loops: If True, compute BNNeck1d+L2 embedding at every loop for
                deep supervision (`all_embs` has length T). If False, only final loop
                runs the embedding projection (`all_embs = [emb]`).
            detach_first_k: Truncated-BPTT depth. Detaches (z, y) after each loop
                `t < detach_first_k` (never after the last loop) to cap activation VRAM
                for deep T=8..12 training while preserving local deep-supervision grads.

        Returns:
            Dict with keys:
              - "emb":        (B, emb_dim) final L2-normalized embedding
              - "slots":      (B, M, slot_dim) L2-normalized hypothesis/radical slots
              - "all_embs":   list of (B, emb_dim) embeddings (T entries if return_all_loops)
              - "halt_probs": (B, T) scalar halting probabilities in (0, 1)
              - "z_tokens":   (B, N, d_model) final fast stroke-tracing tokens
        """
        loops = self.n_loops if n_loops is None else int(n_loops)
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        if detach_first_k < 0:
            raise ValueError(f"detach_first_k must be >= 0, got {detach_first_k}")

        bsz = x.shape[0]
        x_in = self.stem(x)  # (B, N, d_model)
        z = x_in
        y = self.y_init.expand(bsz, self.num_slots, self.d_model)
        rope = self._rope()

        all_embs: List[Tensor] = []
        halt_list: List[Tensor] = []
        final_emb: Optional[Tensor] = None
        final_slots: Optional[Tensor] = None

        for t in range(loops):
            z, y, t_emb = self._step(z, y, x_in, t, rope)
            is_last = t == loops - 1
            need_emb = return_all_loops or is_last
            emb_t, slots_t, h_t = self._readout_y(
                y,
                t_emb,
                training=training,
                update_bn_stats=is_last,
                need_emb=need_emb,
            )
            halt_list.append(h_t)
            if emb_t is not None:
                all_embs.append(emb_t)
                if is_last:
                    final_emb = emb_t
                    final_slots = slots_t

            if t < detach_first_k and not is_last:
                z = z.detach()
                y = y.detach()

        halt_probs = halt_list[0] if len(halt_list) == 1 else halt_list[0].cat(*halt_list[1:], dim=1)
        assert final_emb is not None and final_slots is not None
        return {
            "emb": final_emb,
            "slots": final_slots,
            "all_embs": all_embs,
            "halt_probs": halt_probs,
            "z_tokens": z,
        }

    def forward_early_exit(
        self,
        x: Tensor,
        max_loops: int = 12,
        min_loops: int = 2,
        halt_thr: float = 0.85,
    ) -> Dict[str, Any]:
        """Eval-only adaptive test-time compute scaling (per-sample early exit).

        NOTE: Intentionally performs a lightweight host sync on `h_t` at each loop
        to stop early once all glyphs cross `halt_thr`. Never use inside `@TinyJit`.
        """
        if max_loops < 1 or min_loops < 1 or min_loops > max_loops:
            raise ValueError(f"Invalid min_loops={min_loops}, max_loops={max_loops}")

        import numpy as np

        bsz = x.shape[0]
        x_in = self.stem(x)
        z = x_in
        y = self.y_init.expand(bsz, self.num_slots, self.d_model)
        rope = self._rope()

        all_embs: List[Tensor] = []
        halt_list: List[Tensor] = []
        exited = np.zeros(bsz, dtype=bool)
        steps_used = np.full(bsz, max_loops, dtype=np.int32)
        emb_out: Optional[np.ndarray] = None
        slots_out: Optional[np.ndarray] = None

        for t in range(max_loops):
            z, y, t_emb = self._step(z, y, x_in, t, rope)
            emb_t, slots_t, h_t = self._readout_y(
                y, t_emb, training=False, update_bn_stats=False, need_emb=True
            )
            assert emb_t is not None and slots_t is not None
            all_embs.append(emb_t)
            halt_list.append(h_t)

            if t + 1 >= min_loops:
                h_np = h_t.reshape(bsz).numpy()
                newly = (~exited) & (h_np > halt_thr)
                if newly.any() or t == max_loops - 1:
                    emb_np = emb_t.numpy()
                    slots_np = slots_t.numpy()
                    if emb_out is None or slots_out is None:
                        emb_out = emb_np.copy()
                        slots_out = slots_np.copy()
                    else:
                        mask = newly if t < max_loops - 1 else (~exited)
                        emb_out[mask] = emb_np[mask]
                        slots_out[mask] = slots_np[mask]
                    steps_used[newly] = t + 1
                    exited |= newly
                if exited.all():
                    break

        assert emb_out is not None and slots_out is not None
        halt_probs = halt_list[0] if len(halt_list) == 1 else halt_list[0].cat(*halt_list[1:], dim=1)
        return {
            "emb": Tensor(emb_out, dtype=dtypes.float32),
            "slots": Tensor(slots_out, dtype=dtypes.float32),
            "all_embs": all_embs,
            "halt_probs": halt_probs,
            "z_tokens": z,
            "steps_used": steps_used,
        }

    def bn_updates(self) -> List[Tensor]:
        return self.bn._pending_updates

    def non_trainable_buffers(self) -> List[Tensor]:
        """Buffers to exclude from optimizer weight decay / updates."""
        return [
            self.bn.running_mean,
            self.bn.running_var,
            self.rope_cos_y,
            self.rope_sin_y,
            self.rope_cos_x,
            self.rope_sin_x,
            *self.time_emb._sin_cache,
        ]

    def _trainable_count(self, obj: Any) -> int:
        from tinygrad.nn.state import get_parameters

        non_tr_ids = {id(b) for b in self.non_trainable_buffers()}
        return sum(p.numel() for p in get_parameters(obj) if id(p) not in non_tr_ids)

    def param_count(self, include_buffers: bool = False) -> int:
        from tinygrad.nn.state import get_parameters

        if include_buffers:
            return sum(p.numel() for p in get_parameters(self))
        return self._trainable_count(self)

    def param_breakdown(self) -> Dict[str, int]:
        bd = {
            "stem": self._trainable_count(self.stem),
            "time_emb": self._trainable_count(self.time_emb),
            "y_init": self.y_init.numel(),
            "z_block": self._trainable_count(self.z_block),
            "y_block": self._trainable_count(self.y_block),
            "readout_head": (
                self._trainable_count(self.head_norm)
                + self._trainable_count(self.slot_proj)
                + self._trainable_count(self.global_fc)
            ),
            "bn_neck": self.bn.weight.numel() + self.bn.bias.numel(),
            "halt_gate": self._trainable_count(self.halt_fc1) + self._trainable_count(self.halt_fc2),
        }
        bd["total"] = self.param_count(include_buffers=False)
        bd["total_with_buffers"] = self.param_count(include_buffers=True)
        return bd

    def effective_depth(self, n_loops: Optional[int] = None) -> Dict[str, int]:
        """Compute exact effective layer count (conv stages + recurrent sublayers)."""
        loops = self.n_loops if n_loops is None else int(n_loops)
        stem_stages = 4
        z_sublayers_per_pass = 3 if self.use_top_down else 2  # SA [+ FB] + SwiGLU
        y_sublayers_per_pass = 3  # SA + CA(y<-z) + SwiGLU
        rec_sublayers = loops * (self.n_inner * z_sublayers_per_pass + y_sublayers_per_pass)
        # Standard Transformer-block equivalent counts 2 sublayers (Attn + FFN) per block
        return {
            "n_loops": loops,
            "n_inner": self.n_inner,
            "stem_stages": stem_stages,
            "recurrent_sublayers": rec_sublayers,
            "effective_sublayers": stem_stages + rec_sublayers,
            "transformer_block_equiv": rec_sublayers // 2,
        }


# ---------------------------------------------------------------------------
# Deep-Supervision & ACT-lite Ponder Loss Helpers (zero .numpy() sync)
# ---------------------------------------------------------------------------
def loop_deep_supervision_loss(
    all_embs: Sequence[Tensor],
    step_loss_fn: Callable[[Tensor], Tensor],
    weights: Optional[Sequence[float]] = None,
    weight_mode: str = "linear",
    exp_gamma: float = 0.75,
) -> Tuple[Tensor, List[Tensor]]:
    """Apply deep supervision across intermediate loop embeddings.

    Args:
        all_embs: List of T tensors shaped (B, emb_dim).
        step_loss_fn: Callable mapping emb_t -> scalar loss Tensor.
        weights: Optional explicit length-T non-negative weights.
        weight_mode: "linear" (1, 2, ..., T), "uniform", or "exp" (gamma^(T-1-t)).
        exp_gamma: Decay factor for weight_mode="exp".

    Returns:
        (weighted_loss, per_loop_losses)
    """
    n = len(all_embs)
    if n == 0:
        raise ValueError("all_embs must be non-empty")

    if weights is not None:
        if len(weights) != n:
            raise ValueError(f"weights length ({len(weights)}) must match len(all_embs) ({n})")
        w = [float(v) for v in weights]
    elif weight_mode == "linear":
        w = [float(t + 1) for t in range(n)]
    elif weight_mode == "uniform":
        w = [1.0] * n
    elif weight_mode == "exp":
        w = [exp_gamma ** (n - 1 - t) for t in range(n)]
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode!r}")

    w_sum = sum(w)
    if w_sum <= 0.0:
        raise ValueError("Sum of deep-supervision weights must be > 0")

    per_loop: List[Tensor] = []
    total: Optional[Tensor] = None
    for emb_t, wt in zip(all_embs, w):
        lt = step_loss_fn(emb_t)
        per_loop.append(lt)
        term = lt * (wt / w_sum)
        total = term if total is None else (total + term)

    assert total is not None
    return total, per_loop


def act_ponder_loss(
    halt_probs: Tensor,
    target_steps: Optional[float] = None,
    ponder_weight: float = 1.0,
) -> Tensor:
    """Differentiable ACT-lite ponder cost over halt_probs (B, T) in (0, 1).

    Computes `E_extra = sum_{t=0}^{T-1} prod_{j<=t} (1 - h_j)`, the expected number
    of additional refinement steps requested past loop 0. Unlike naive truncated
    `sum_{t<T-1}`, this gives strictly non-zero gradients to EVERY `h_t`, including
    the final loop `h_{T-1}`!
    """
    n_t = halt_probs.shape[1]
    cont = 1.0 - halt_probs  # (B, T)
    stay = cont[:, 0:1]
    expected_extra = stay
    for t in range(1, n_t):
        stay = stay * cont[:, t : t + 1]
        expected_extra = expected_extra + stay

    if target_steps is None:
        base = expected_extra.mean() / float(max(n_t, 1))
    else:
        expected_total = 1.0 + expected_extra
        base = (expected_total - float(target_steps)).square().mean()
    return base * float(ponder_weight)
