"""EpiScanSSM: Calligraphy-Aligned Multi-Directional 2D Selective State-Space Model.

Pure tinygrad 0.14 implementation (zero custom CUDA/Triton kernels, zero O(L^2) gather
or attention ops) — trivially exportable to blazing O(L) pure Rust inference!

Architectural thesis:
  Ancient Chinese strokes are 1D continuous trajectories across a 2D canvas. Convolutions
  see only small local neighborhoods; self-attention is O(N^2) and order-blind. A selective
  input-dependent SSM:
      h_t = a_t * h_{t-1} + b_t * u_t,   a_t = exp(-dt_t * A)
  closes its gates across empty background while carrying stroke state straight across
  2-4 px erosion cracks — exact full-canvas receptive field in O(L)!

Key components:
  1. HighResGlyphStem      : Stride-1 3x3 stem -> 16x16 (L=256) feature grid (keeps 1-px strokes).
  2. selective_scan_1d     : Exact O(log L) Hillis-Steele parallel prefix scan (8 steps for L=256).
  3. CalligraphyScan2D     : 6-way grouped, weight-tied SSM scan aligned with Chinese brush strokes:
                               0: Row L->R (Heng, 橫)
                               1: Row R->L (reverse Heng)
                               2: Col T->B (Shu, 豎)
                               3: Col B->T (reverse Shu)
                               4: Anti-diagonal TR->BL (Pie, 撇) — O(L) pad+reshape skew!
                               5: Main-diagonal TL->BR (Na, 捺)   — O(L) flip+skew!
                             with SwiGLU gating and learnable scanline boundary gates.
  4. EpiScanSSM            : Optional recurrent-depth looping stage (n_loops), multi-scale radical
                             pooling (1x1 + 2x2 + 1x3 + 3x1, Avg + Signed-GeM), and native
                             BNNeck1d(emb_dim) -> l2_norm (#126 cone-collapse fix).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_models import BNNeck1d, LayerNorm2d, _split_thirds, gem_pool2d, l2_norm


# ---------------------------------------------------------------------------
# Module-level cache for deterministic geometry masks (keeps get_parameters clean!)
# ---------------------------------------------------------------------------
_GEOM_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _inv_softplus(y: np.ndarray) -> np.ndarray:
    """Numerically stable inverse softplus for positive targets y > 0."""
    return np.log(np.expm1(np.maximum(y, 1e-6)))


def _get_scan_valid_mask(h: int, w: int, device: str) -> Tensor:
    """Return cached (1, 6, (H+W-1)*H, 1) float32 validity mask for unified 6-way scan.

    Groups 0..3 (axial): 1 on [0..H*W), 0 on right-padding up to (H+W-1)*H.
    Groups 4..5 (diagonal): 1 on real pixels, 0 on skew padding.
    """
    key = ("scan_valid6", h, w, device)
    cached = _GEOM_CACHE.get(key)
    if cached is not None:
        return cached
    s_len = h + w - 1
    l_len = h * w
    seq_len = s_len * h
    mask = np.zeros((1, 6, seq_len, 1), dtype=np.float32)
    mask[0, :4, :l_len, 0] = 1.0

    ones_np = np.ones((1, 1, h, w), dtype=np.float32)
    padded = np.pad(ones_np, ((0, 0), (0, 0), (0, 0), (0, h)))
    skewed = padded.reshape(1, 1, -1)[:, :, :seq_len].reshape(1, 1, h, s_len)
    diag_seq = skewed.transpose(0, 1, 3, 2).reshape(seq_len)
    mask[0, 4, :, 0] = diag_seq
    mask[0, 5, :, 0] = diag_seq

    t = Tensor(mask, device=device, dtype=dtypes.float32)
    t.requires_grad = False
    _GEOM_CACHE[key] = t
    return t


def _get_boundary_masks(h: int, w: int, device: str) -> Tuple[Tensor, Tensor]:
    """Return cached boundary masks (axial: (1, 4, 1, H, W), diag: (1, 2, 1, H, W)).

    Marks the start cell of each scanline / diagonal (excluding the very first cell of each scan)
    so a learnable scalar boundary gate per direction can modulate cross-line state carryover
    without breaking full-canvas propagation when initialized near 0.
    """
    key = ("boundary", h, w, device)
    cached = _GEOM_CACHE.get(key)
    if cached is not None:
        return cached

    ax = np.zeros((1, 4, 1, h, w), dtype=np.float32)
    # 0: row L->R — new row starts at c == 0 (r > 0)
    ax[0, 0, 0, 1:, 0] = 1.0
    # 1: row R->L — new row starts at c == w-1 (r < h-1)
    ax[0, 1, 0, :-1, w - 1] = 1.0
    # 2: col T->B — new col starts at r == 0 (c > 0)
    ax[0, 2, 0, 0, 1:] = 1.0
    # 3: col B->T — new col starts at r == h-1 (c < w-1)
    ax[0, 3, 0, h - 1, :-1] = 1.0

    dg = np.zeros((1, 2, 1, h, w), dtype=np.float32)
    # 4: Pie (TR->BL anti-diagonal s=r+c): start has r==0 or c==w-1 (exclude s=0 at (0,0))
    dg[0, 0, 0, 0, :] = 1.0
    dg[0, 0, 0, :, w - 1] = 1.0
    dg[0, 0, 0, 0, 0] = 0.0
    # 5: Na (TL->BR main-diagonal r-c): start has r==0 or c==0 (exclude top-right corner (0, w-1))
    dg[0, 1, 0, 0, :] = 1.0
    dg[0, 1, 0, :, 0] = 1.0
    dg[0, 1, 0, 0, w - 1] = 0.0

    ax_t = Tensor(ax, device=device, dtype=dtypes.float32)
    dg_t = Tensor(dg, device=device, dtype=dtypes.float32)
    ax_t.requires_grad = False
    dg_t.requires_grad = False
    _GEOM_CACHE[key] = (ax_t, dg_t)
    return ax_t, dg_t


# ---------------------------------------------------------------------------
# Pure-Tensor O(log L) Parallel Prefix Scan & O(L) Diagonal Skew Primitives
# ---------------------------------------------------------------------------
def selective_scan_1d(a: Tensor, x: Tensor, dim: int = 1, fuse_steps: int = 2) -> Tensor:
    """Exact inclusive linear recurrence h_t = a_t * h_{t-1} + x_t (h_{-1} = 0).

    Implemented via Hillis-Steele associative parallel prefix doubling in ceil(log2(L))
    parallel tensor steps (8 steps for L=256). Zero Python loops over L and zero custom
    CUDA/Triton kernels. Materializes `.contiguous()` every `fuse_steps` doubling steps
    (default 2) to halve kernel launches while preventing exponential lazy AST growth.

    Associative operator: (a_2, x_2) o (a_1, x_1) = (a_2 * a_1, a_2 * x_1 + x_2).
    """
    if a.shape != x.shape:
        raise ValueError(f"Shape mismatch in selective_scan_1d: a={a.shape}, x={x.shape}")
    ndim = a.ndim
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise ValueError(f"Invalid scan dim {dim} for ndim={ndim}")

    orig_shape = a.shape
    seq_len = orig_shape[dim]
    if seq_len <= 1:
        return x

    # Move scan axis to dim 0 and flatten remaining axes to (L, M)
    perm = [dim] + [i for i in range(ndim) if i != dim]
    inv_perm = [0] * ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i

    a_cur = a.permute(*perm).reshape(seq_len, -1).contiguous()
    x_cur = x.permute(*perm).reshape(seq_len, -1).contiguous()

    step = 1
    k = 0
    stride = max(1, fuse_steps)
    while step < seq_len:
        a_r = a_cur[step:]
        x_new = a_r * x_cur[:-step] + x_cur[step:]
        x_cur = x_cur[:step].cat(x_new, dim=0)
        if step * 2 < seq_len:
            a_new = a_r * a_cur[:-step]
            a_cur = a_cur[:step].cat(a_new, dim=0)
            if (k + 1) % stride == 0:
                x_cur = x_cur.contiguous()
                a_cur = a_cur.contiguous()
        else:
            x_cur = x_cur.contiguous()
        step *= 2
        k += 1

    out_perm_shape = tuple(orig_shape[p] for p in perm)
    return x_cur.reshape(*out_perm_shape).permute(*inv_perm).contiguous()


def skew_diag_2d(x: Tensor, flip_w: bool = False) -> Tensor:
    """Skew (..., H, W) into diagonal-major sequence (..., (H+W-1)*H) in pure O(H*(H+W)).

    Zero gather / zero O(L^2) one-hot: a single right-pad + reshape places anti-diagonals
    (s = r + c, ordered TR->BL as r increases) into columns. Setting flip_w=True maps
    main diagonals (r - c, ordered TL->BR as r increases) instead.
    """
    *prefix, h, w = x.shape
    s_len = h + w - 1
    cur = x.flip(axis=-1) if flip_w else x
    pad_spec = tuple((0, 0) for _ in prefix) + ((0, 0), (0, h))
    # Row r element c lands at index r*(w+h) + c == r*s_len + (r + c)
    padded = cur.pad(pad_spec).reshape(*prefix, h * (w + h))
    # Slice first h*s_len elements and reshape to (..., H, S), then transpose to (..., S, H)
    skewed = padded[..., : h * s_len].reshape(*prefix, h, s_len)
    return skewed.transpose(-1, -2).reshape(*prefix, s_len * h)


def unskew_diag_2d(x_seq: Tensor, h: int, w: int, flip_w: bool = False) -> Tensor:
    """Exact inverse of skew_diag_2d: (..., (H+W-1)*H) -> (..., H, W)."""
    *prefix, seq_len = x_seq.shape
    s_len = h + w - 1
    if seq_len != s_len * h:
        raise ValueError(f"Expected seq_len={s_len * h} for ({h}, {w}), got {seq_len}")
    skewed = x_seq.reshape(*prefix, s_len, h).transpose(-1, -2).reshape(*prefix, h * s_len)
    pad_spec = tuple((0, 0) for _ in prefix) + ((0, h),)
    unpadded = skewed.pad(pad_spec).reshape(*prefix, h, w + h)[..., :w]
    return unpadded.flip(axis=-1) if flip_w else unpadded


# ---------------------------------------------------------------------------
# Building Blocks (100% stateless LayerNorm2d -> @TinyJit safe)
# ---------------------------------------------------------------------------
class HighResGlyphStem:
    """Stride-1 3x3 glyph stem -> 16x16 (L=256) feature grid for 64x64 input.

    Preserves 1-px ancient ink strokes at full 64x64 before two stride-2 stages,
    avoiding the coarse 4x4 spatial collapse of standard ConvNet backbones.
    """

    def __init__(self, in_ch: int, d_model: int, stem_c1: int = 32, stem_c2: int = 64):
        self.c0 = nn.Conv2d(in_ch, stem_c1, kernel_size=3, stride=1, padding=1)
        self.n0 = LayerNorm2d(stem_c1)
        self.c1 = nn.Conv2d(stem_c1, stem_c2, kernel_size=3, stride=2, padding=1)
        self.n1 = LayerNorm2d(stem_c2)
        self.c2 = nn.Conv2d(stem_c2, d_model, kernel_size=3, stride=2, padding=1)
        self.n2 = LayerNorm2d(d_model)
        # Local 3x3 DW residual gives translation-covariant conditional positional encoding
        self.dw_cpe = nn.Conv2d(d_model, d_model, kernel_size=3, stride=1, padding=1, groups=d_model)
        self.n_cpe = LayerNorm2d(d_model)

    def __call__(self, x: Tensor) -> Tensor:
        h = self.n0(self.c0(x)).silu()
        h = self.n1(self.c1(h)).silu()
        h = self.n2(self.c2(h)).silu()
        return h + self.n_cpe(self.dw_cpe(h)).silu()


class CalligraphyScan2D:
    """6-Way Calligraphy-Aligned Grouped Selective SSM (S6) with SwiGLU gating.

    Splits d_inner evenly into 6 stroke-aligned channel groups with weight-tied
    token-wise projections (dt_in, dt_out, b_proj, c_proj) and per-direction
    multi-scale decay spectra (A_log, dt_bias, D_skip, boundary_gate):
      - Group 0: Row L->R        (Heng, 橫)
      - Group 1: Row R->L        (reverse Heng)
      - Group 2: Col T->B        (Shu, 豎)
      - Group 3: Col B->T        (reverse Shu)
      - Group 4: Anti-diag TR->BL (Pie, 撇)
      - Group 5: Main-diag TL->BR (Na, 捺)

    All 6 scans use pure O(L) tensor permutations/skews + O(log L) Hillis-Steele
    selective_scan_1d. For Rust export, the identical recurrence runs sequentially
    in O(L * d_inner * d_state) time and O(d_group * d_state) working memory.
    """

    NUM_DIRS = 6

    def __init__(
        self,
        d_model: int,
        d_inner: Optional[int] = None,
        d_state: int = 16,
        dt_rank: int = 16,
        use_boundary_gate: bool = True,
    ):
        d_in = d_model if d_inner is None else d_inner
        if d_in % self.NUM_DIRS != 0:
            raise ValueError(f"d_inner must be divisible by {self.NUM_DIRS}, got {d_in}")

        self.d_model = d_model
        self.d_inner = d_in
        self.d_group = d_in // self.NUM_DIRS
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.use_boundary_gate = use_boundary_gate

        # SwiGLU dual-branch projection: [u_ssm, z_gate]
        self.in_proj = nn.Conv2d(d_model, 2 * d_in, kernel_size=1, bias=False)
        # 2D depthwise tangent conv (generalizes Mamba's causal Conv1d to 2D brush strokes)
        self.dw_conv = nn.Conv2d(d_in, d_in, kernel_size=3, padding=1, groups=d_in)

        # Weight-tied input-dependent SSM projections shared across all 6 directions
        self.dt_in = nn.Linear(self.d_group, dt_rank, bias=False)
        self.dt_out = nn.Linear(dt_rank, self.d_group, bias=False)
        self.b_proj = nn.Linear(self.d_group, d_state, bias=False)
        self.c_proj = nn.Linear(self.d_group, d_state, bias=False)

        # Per-direction multi-scale decay spectrum A_log (S4D-style geomspace [0.5, 4.0])
        a_base = np.geomspace(0.5, 4.0, d_state).astype(np.float32)
        a_log_np = np.broadcast_to(
            np.log(a_base)[None, None, None, None, :],
            (1, self.NUM_DIRS, 1, self.d_group, d_state),
        ).copy()
        self.A_log = Tensor(a_log_np, dtype=dtypes.float32)

        # Per-direction log-uniform step-size bias in [0.02, 0.25]:
        # spans full-canvas (~69-cell half-life) down to crack/edge gating (~0.7-cell half-life).
        rng = np.random.default_rng(1337 + d_model * 31 + d_state)
        dt_init = np.exp(
            rng.uniform(math.log(0.02), math.log(0.25), size=(1, self.NUM_DIRS, 1, self.d_group))
        ).astype(np.float32)
        self.dt_bias = Tensor(_inv_softplus(dt_init).astype(np.float32), dtype=dtypes.float32)

        # Per-direction residual skip D (Mamba convention: initialized to 1.0)
        self.D_skip = Tensor.ones(1, self.NUM_DIRS, 1, self.d_group, dtype=dtypes.float32)

        # Optional learnable scanline/diagonal wrap-around gate (0.0 => continuous full-canvas)
        if use_boundary_gate:
            self.boundary_gate = Tensor.zeros(1, self.NUM_DIRS, 1, 1, dtype=dtypes.float32)
        else:
            self.boundary_gate = None

        self.scan_norm = LayerNorm2d(d_in)
        self.out_proj = nn.Conv2d(d_in, d_model, kernel_size=1, bias=False)

    def __call__(self, x: Tensor) -> Tensor:
        bsz, _, h, w = x.shape
        l_len = h * w
        s_len = h + w - 1
        seq_len = s_len * h
        pad_tail = seq_len - l_len
        dg = self.d_group
        dev = str(x.device)

        # Dual SwiGLU branch + 2D local stroke-tangent depthwise conv
        uz = self.in_proj(x)
        u_2d = self.dw_conv(uz[:, : self.d_inner, :, :]).silu()
        z_2d = uz[:, self.d_inner :, :, :].silu()

        # Compute weight-tied SSM parameters in 2D BEFORE skewing (avoids wasted pad FLOPs!)
        u_grp = u_2d.reshape(bsz, self.NUM_DIRS, dg, h, w).permute(0, 1, 3, 4, 2)  # (B, 6, H, W, dg)
        dt_logit = self.dt_out(self.dt_in(u_grp).silu()) + self.dt_bias.unsqueeze(3)  # (B, 6, H, W, dg)
        if self.boundary_gate is not None:
            bmask_ax, bmask_dg = _get_boundary_masks(h, w, dev)
            bg_ax = self.boundary_gate[:, :4, :, :].unsqueeze(-1) * bmask_ax.permute(0, 1, 3, 4, 2)
            bg_dg = self.boundary_gate[:, 4:, :, :].unsqueeze(-1) * bmask_dg.permute(0, 1, 3, 4, 2)
            dt_logit = dt_logit + bg_ax.cat(bg_dg, dim=1)

        dt_2d = dt_logit.softplus().clamp(1e-4, 20.0)   # (B, 6, H, W, dg)
        b_2d = self.b_proj(u_grp)                       # (B, 6, H, W, N)
        c_2d = self.c_proj(u_grp)                       # (B, 6, H, W, N)

        # Pack all 6 stroke-aligned scans into a single (B, 6, S*H, C) sequence for ONE scan call!
        def _pack_all6(t_hw: Tensor) -> Tensor:
            # t_hw: (B, 6, H, W, C) -> (B, 6, S*H, C)
            t = t_hw.permute(0, 1, 4, 2, 3)  # (B, 6, C, H, W)
            c = t.shape[2]
            g0 = t[:, 0:1].reshape(bsz, 1, c, l_len)
            g1 = t[:, 1:2].reshape(bsz, 1, c, l_len).flip(axis=-1)
            g2 = t[:, 2:3].permute(0, 1, 2, 4, 3).reshape(bsz, 1, c, l_len)
            g3 = t[:, 3:4].permute(0, 1, 2, 4, 3).reshape(bsz, 1, c, l_len).flip(axis=-1)
            ax = g0.cat(g1, g2, g3, dim=1)
            if pad_tail > 0:
                ax = ax.pad(((0, 0), (0, 0), (0, 0), (0, pad_tail)))
            g4 = skew_diag_2d(t[:, 4:5], flip_w=False)
            g5 = skew_diag_2d(t[:, 5:6], flip_w=True)
            return ax.cat(g4, g5, dim=1).permute(0, 1, 3, 2)

        valid = _get_scan_valid_mask(h, w, dev)  # (1, 6, S*H, 1)
        valid_e = valid.unsqueeze(-1)            # (1, 6, S*H, 1, 1)

        u_seq = _pack_all6(u_grp) * valid
        dt_seq = _pack_all6(dt_2d) * valid
        b_seq = _pack_all6(b_2d) * valid
        c_seq = _pack_all6(c_2d) * valid

        # Discretize all 6 directions; padding cells become exact no-ops: h_t = 1*h_{t-1} + 0
        A = self.A_log.clamp(-4.0, 4.0).exp()
        dt_e = dt_seq.unsqueeze(-1)
        a_bar = valid_e * (-(dt_e * A)).clamp(-20.0, 0.0).exp() + (1.0 - valid_e)
        bu = ((dt_e * b_seq.unsqueeze(3)) * u_seq.unsqueeze(-1)) * valid_e

        h_seq = selective_scan_1d(a_bar, bu, dim=2)  # (B, 6, S*H, dg, N)
        y_seq = (h_seq * c_seq.unsqueeze(3)).sum(axis=-1) + u_seq * self.D_skip
        y_cf = y_seq.permute(0, 1, 3, 2)  # (B, 6, dg, S*H)

        # Unpack axial (trim padding) and unskew diagonals back to (B, 6, dg, H, W)
        y0 = y_cf[:, 0:1, :, :l_len].reshape(bsz, 1, dg, h, w)
        y1 = y_cf[:, 1:2, :, :l_len].flip(axis=-1).reshape(bsz, 1, dg, h, w)
        y2 = y_cf[:, 2:3, :, :l_len].reshape(bsz, 1, dg, w, h).permute(0, 1, 2, 4, 3)
        y3 = y_cf[:, 3:4, :, :l_len].flip(axis=-1).reshape(bsz, 1, dg, w, h).permute(0, 1, 2, 4, 3)
        y4 = unskew_diag_2d(y_cf[:, 4:5], h, w, flip_w=False)
        y5 = unskew_diag_2d(y_cf[:, 5:6], h, w, flip_w=True)

        # Reassemble all 6 directions, apply SwiGLU gate, norm, and project back to d_model
        y_all = y0.cat(y1, y2, y3, y4, y5, dim=1).reshape(bsz, self.d_inner, h, w)
        return self.out_proj(self.scan_norm(y_all * z_2d))


class SwiGLUFFN:
    """Channel-mixing SwiGLU 1x1 FFN with stateless LayerNorm2d."""

    def __init__(self, d_model: int, expand: int = 2):
        hidden = d_model * expand
        self.w12 = nn.Conv2d(d_model, hidden * 2, kernel_size=1, bias=False)
        self.w3 = nn.Conv2d(hidden, d_model, kernel_size=1, bias=False)
        self.hidden = hidden

    def __call__(self, x: Tensor) -> Tensor:
        gv = self.w12(x)
        return self.w3(gv[:, : self.hidden, :, :].silu() * gv[:, self.hidden :, :, :])


class EpiScanBlock:
    """Pre-Norm CalligraphyScan2D + LayerScale + Pre-Norm SwiGLUFFN + LayerScale."""

    def __init__(
        self,
        d_model: int,
        d_inner: Optional[int] = None,
        d_state: int = 16,
        dt_rank: int = 16,
        ffn_expand: int = 2,
        layer_scale_init: float = 0.5,
        use_boundary_gate: bool = True,
    ):
        self.norm1 = LayerNorm2d(d_model)
        self.scan = CalligraphyScan2D(
            d_model=d_model,
            d_inner=d_inner,
            d_state=d_state,
            dt_rank=dt_rank,
            use_boundary_gate=use_boundary_gate,
        )
        self.ls1 = Tensor.full((1, d_model, 1, 1), layer_scale_init, dtype=dtypes.float32)

        self.norm2 = LayerNorm2d(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, expand=ffn_expand)
        self.ls2 = Tensor.full((1, d_model, 1, 1), layer_scale_init, dtype=dtypes.float32)

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self.ls1 * self.scan(self.norm1(x))
        x = x + self.ls2 * self.ffn(self.norm2(x))
        return x


class RadicalSSMNeck:
    """Multi-scale radical spatial pooling -> Linear -> native BNNeck1d.

    pool_mode:
      - 'quad'        : 1x1 + 2x2 (5 regions, Avg+Max -> 10*C)
      - 'pyramid'     : 1x1 + 2x2 + 1x3 + 3x1 (11 regions, Avg+Max -> 22*C)
      - 'pyramid_gem' : 1x1 + 2x2 + 1x3 + 3x1 (11 regions, Avg+Signed-GeM(p=3) -> 22*C)
    """

    def __init__(
        self,
        in_dim: int,
        emb_dim: int = 128,
        pool_mode: str = "pyramid_gem",
        gem_p: float = 3.0,
    ):
        if pool_mode not in ("quad", "pyramid", "pyramid_gem"):
            raise ValueError(f"Unknown pool_mode: {pool_mode!r}")
        self.pool_mode = pool_mode
        self.gem_p = gem_p
        n_regions = 5 if pool_mode == "quad" else 11
        self.fc = nn.Linear(in_dim * n_regions * 2, emb_dim, bias=False)
        self.bn = BNNeck1d(emb_dim)
        self.emb_dim = emb_dim

    def __call__(self, feat: Tensor, training: bool = True) -> Tuple[Tensor, Tensor]:
        h, w = feat.shape[2], feat.shape[3]
        hm, wm = h // 2, w // 2
        regions = [
            feat,
            feat[:, :, :hm, :wm],
            feat[:, :, :hm, wm:],
            feat[:, :, hm:, :wm],
            feat[:, :, hm:, wm:],
        ]
        if self.pool_mode in ("pyramid", "pyramid_gem"):
            for y0, y1 in _split_thirds(h):
                regions.append(feat[:, :, y0:y1, :])
            for x0, x1 in _split_thirds(w):
                regions.append(feat[:, :, :, x0:x1])

        pooled: List[Tensor] = []
        if self.pool_mode == "pyramid_gem":
            for r in regions:
                pooled.append(r.mean(axis=(2, 3)))
                pooled.append(gem_pool2d(r, p=self.gem_p))
        else:
            for r in regions:
                pooled.append(r.mean(axis=(2, 3)))
                pooled.append(r.max(axis=(2, 3)))
        cat = pooled[0].cat(*pooled[1:], dim=1)
        pre_bn = self.fc(cat)
        post_bn = self.bn(pre_bn, training=training)
        return pre_bn, post_bn


# ---------------------------------------------------------------------------
# Complete Model: EpiScanSSM
# ---------------------------------------------------------------------------
class EpiScanSSM:
    """Calligraphy-Aligned 6-Way 2D Selective SSM with optional looping & native BNNeck1d.

    For 64x64 input:
      HighResGlyphStem : (B, in_ch, 64, 64) -> (B, d_model, 16, 16)  [L = 256]
      base blocks      : `depth` x EpiScanBlock @ 16x16
      loop stage       : `loop_depth` x EpiScanBlock iterated `n_loops` times (weight-tied!)
      final_norm       : LayerNorm2d(d_model)
      RadicalSSMNeck   : 1x1 + 2x2 + 1x3 + 3x1 (Avg + Signed-GeM) -> Linear -> BNNeck1d -> L2Norm

    Default parameter budget: ~1.67M params (< 2.0M).
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        d_model: int = 144,
        d_inner: Optional[int] = None,
        d_state: int = 16,
        dt_rank: int = 16,
        stem_c1: int = 32,
        stem_c2: int = 64,
        depth: int = 4,
        loop_depth: int = 2,
        n_loops: int = 1,
        ffn_expand: int = 2,
        emb_dim: int = 128,
        pool_mode: str = "pyramid_gem",
        gem_p: float = 3.0,
        use_boundary_gate: bool = True,
    ):
        if img_size % 4 != 0:
            raise ValueError(f"img_size must be divisible by 4, got {img_size}")
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        d_in = d_model if d_inner is None else d_inner
        if d_in % CalligraphyScan2D.NUM_DIRS != 0:
            raise ValueError(
                f"d_inner must be divisible by {CalligraphyScan2D.NUM_DIRS}, got {d_in}"
            )

        self.in_ch = in_ch
        self.img_size = img_size
        self.d_model = d_model
        self.d_inner = d_in
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.depth = depth
        self.loop_depth = loop_depth
        self.n_loops = n_loops
        self.emb_dim = emb_dim
        self.pool_mode = pool_mode

        self.stem = HighResGlyphStem(in_ch=in_ch, d_model=d_model, stem_c1=stem_c1, stem_c2=stem_c2)
        self.blocks = [
            EpiScanBlock(
                d_model=d_model,
                d_inner=d_in,
                d_state=d_state,
                dt_rank=dt_rank,
                ffn_expand=ffn_expand,
                use_boundary_gate=use_boundary_gate,
            )
            for _ in range(depth)
        ]
        self.loop_blocks = [
            EpiScanBlock(
                d_model=d_model,
                d_inner=d_in,
                d_state=d_state,
                dt_rank=dt_rank,
                ffn_expand=ffn_expand,
                use_boundary_gate=use_boundary_gate,
            )
            for _ in range(loop_depth)
        ]
        if loop_depth > 0:
            self.loop_embeds = Tensor.zeros(n_loops, 1, d_model, 1, 1, dtype=dtypes.float32)
        else:
            self.loop_embeds = None

        self.final_norm = LayerNorm2d(d_model)
        self.neck = RadicalSSMNeck(
            in_dim=d_model, emb_dim=emb_dim, pool_mode=pool_mode, gem_p=gem_p
        )

    def __call__(self, x: Tensor, training: bool = False) -> Dict[str, Any]:
        h = self.stem(x)  # (B, d_model, H/4, W/4) — (B, d_model, 16, 16) for 64x64
        for blk in self.blocks:
            h = blk(h)

        if self.loop_blocks and self.loop_embeds is not None:
            for li in range(self.n_loops):
                h = h + self.loop_embeds[li]
                for blk in self.loop_blocks:
                    h = blk(h)

        feat = self.final_norm(h)
        pre_bn, post_bn = self.neck(feat, training=training)
        emb = l2_norm(post_bn)
        return {
            "global_emb": emb,
            "pre_bn_emb": pre_bn,
            "feat_map": feat,
        }

    def bn_updates(self) -> List[Tensor]:
        return self.neck.bn._pending_updates

    def param_count(self) -> int:
        from tinygrad.nn.state import get_parameters

        return sum(p.numel() for p in get_parameters(self))

    def trainable_param_count(self) -> int:
        """Parameter count excluding BNNeck running_mean/running_var buffers."""
        return self.param_count() - (self.neck.bn.running_mean.numel() + self.neck.bn.running_var.numel())

    def param_breakdown(self) -> Dict[str, int]:
        from tinygrad.nn.state import get_parameters

        def _cnt(obj: Any) -> int:
            return sum(p.numel() for p in get_parameters(obj)) if obj is not None else 0

        bd = {
            "stem": _cnt(self.stem),
            "blocks": _cnt(self.blocks),
            "loop_blocks": _cnt(self.loop_blocks) + _cnt(self.loop_embeds),
            "final_norm": _cnt(self.final_norm),
            "neck_fc": _cnt(self.neck.fc),
            "bn_neck": _cnt(self.neck.bn.weight) + _cnt(self.neck.bn.bias),
            "bn_buffers": _cnt(self.neck.bn.running_mean) + _cnt(self.neck.bn.running_var),
        }
        bd["total"] = self.param_count()
        return bd
