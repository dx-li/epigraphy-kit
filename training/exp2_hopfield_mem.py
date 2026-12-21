"""EpiHopfieldNet: Modern Continuous Hopfield Associative-Memory Network + Episodic Support Head.

Architectural thesis:
  Human epigraphers decipher degraded/eroded rubbings (PD300) by associative pattern
  completion against memorized paleographic stroke/radical motifs — AND identify
  multi-edition characters by comparing across a character's variable-size support set
  of historical books (>10-book headwords hit 76.9% R@1 / 100% R@5 vs 1-book 15%).

Key components (pure tinygrad 0.14, CUDA/Metal/CPU/@TinyJit safe, zero .numpy() syncs):
  1. ContinuousHopfieldLayer(d, n_mem=256, n_heads=4, n_iters=3, beta_init=...):
     Stores a learned bank of paleographic motif patterns Xi (n_mem, d) and runs K
     exact Ramsauer et al. (2020) CCCP iterative retrieval updates in head space:
       u_{k+1,h} = softmax(beta_h * u_{k,h} @ K_h^T) @ K_h
     guaranteed to strictly decrease (or preserve) the exact Hopfield energy:
       E(u) = sum_h [ -beta_h^-1 lse(beta_h * u_h @ K_h^T) + 0.5 ||u_h||^2
                      + beta_h^-1 log(M) + 0.5 max_m ||K_{h,m}||^2 ]
     followed by a residual gated projection and LayerNorm for deep gradient flow.
     Paired with hopfield_diversity_loss to prevent prototype/attention collapse.
  2. Multi-scale stride-1 encoder with interleaved Hopfield motif completion:
     - 16x16 stage: stroke-level completion (bridges broken hooks, dots, eroded edges)
     - 8x8 stage:   radical-level completion with weight-tied looped refinement
  3. EpisodicSupportAggregator:
     Permutation-invariant multi-head cross-attention + allograph prototype/dispersion
     scorer over variable-size cross-book support sets (B, K_sup, D), with exact
     same-book masking and symmetric book-frequency deduplication.
  4. Native BNNeck1d(emb_dim) -> l2_norm (eliminates 12,896-class cone collapse, #126).

Total parameter budget (default config incl. episodic head): ~1.5-1.7M (< 2.0M).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from tinygrad import Tensor, dtypes, nn

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_models import BNNeck1d, LayerNorm2d, _split_thirds, gem_pool2d, l2_norm


# ---------------------------------------------------------------------------
# Numerically Stable Pure-Tinygrad Primitives (@TinyJit safe)
# ---------------------------------------------------------------------------
def _safe_softplus(x: Tensor) -> Tensor:
    """Overflow-free softplus(x) = max(x, 0) + log(1 + exp(-|x|))."""
    return x.relu() + (1.0 + (-x.abs()).exp()).log()


def _inv_softplus(v: float) -> float:
    """Exact inverse softplus for positive scalar initialization."""
    vv = max(float(v), 1e-4)
    if vv > 20.0:
        return vv
    return math.log(math.expm1(vv))


def _resolve_betas(
    beta_init: Union[float, Sequence[float]],
    n_heads: int,
) -> List[float]:
    if isinstance(beta_init, (int, float)):
        return [max(float(beta_init), 1e-3)] * n_heads
    vals = [max(float(b), 1e-3) for b in beta_init]
    if len(vals) == n_heads:
        return vals
    if len(vals) == 1:
        return vals * n_heads
    # Log-linearly interpolate requested range across n_heads
    lo, hi = math.log(min(vals)), math.log(max(vals))
    if n_heads == 1:
        return [math.exp(0.5 * (lo + hi))]
    return [math.exp(lo + (hi - lo) * i / (n_heads - 1)) for i in range(n_heads)]


def _masked_logsumexp(
    logits: Tensor,
    valid_mask: Tensor,
    axis: int = -1,
    neg_inf: float = -1e4,
) -> Tensor:
    """fp16/fp32-safe logsumexp ignoring positions where valid_mask is False."""
    masked = valid_mask.where(logits, neg_inf)
    return masked.logsumexp(axis=axis)


class LayerNorm1d:
    """Stateless LayerNorm over the last feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim)
        self.bias = Tensor.zeros(dim)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


# ---------------------------------------------------------------------------
# Modern Continuous Hopfield Energy & Diversity Regularizer
# ---------------------------------------------------------------------------
def hopfield_energy(
    state: Tensor,
    keys: Tensor,
    beta: Union[Tensor, float],
    reduce: bool = True,
) -> Tensor:
    """Exact Ramsauer et al. (2020) Modern Continuous Hopfield energy.

    Args:
      state: (B, H, N, d_h) or (B, N, d) query state tensor.
      keys:  (H, M, d_h) or (M, d) stored motif patterns.
      beta:  positive inverse temperature, scalar or shape (H,).
      reduce: if True, returns scalar mean over (B, N) of the head-summed energy;
              otherwise returns (B, H, N) per-head token energies.
    """
    if state.ndim == 3:
        state_h = state.unsqueeze(1)
    elif state.ndim == 4:
        state_h = state
    else:
        raise ValueError(f"Expected state ndim 3 or 4, got shape {state.shape}")

    if keys.ndim == 2:
        keys_h = keys.unsqueeze(0)
    elif keys.ndim == 3:
        keys_h = keys
    else:
        raise ValueError(f"Expected keys ndim 2 or 3, got shape {keys.shape}")

    _, h_dim, _, _ = state_h.shape
    _, n_mem, _ = keys_h.shape
    if isinstance(beta, (int, float)):
        beta_h = Tensor([max(float(beta), 1e-6)] * h_dim, dtype=dtypes.float32)
    else:
        beta_h = beta.reshape(h_dim) if beta.numel() == h_dim else beta.reshape(1).expand(h_dim)

    inv_beta = (1.0 / beta_h).reshape(1, h_dim, 1)
    beta_4d = beta_h.reshape(1, h_dim, 1, 1)

    sim = state_h @ keys_h.transpose(-1, -2)  # (B, H, N, M)
    lse = (beta_4d * sim).logsumexp(axis=-1) * inv_beta  # (B, H, N)
    quad = 0.5 * state_h.square().sum(axis=-1)  # (B, H, N)
    m_max_sq = keys_h.square().sum(axis=-1).max(axis=-1).reshape(1, h_dim, 1)
    const = inv_beta * math.log(max(n_mem, 1)) + 0.5 * m_max_sq
    e_bhn = -lse + quad + const
    if not reduce:
        return e_bhn
    return e_bhn.sum(axis=1).mean()


def hopfield_diversity_loss(
    attn_weights: Tensor,
    memory_keys: Tensor,
    n_heads: int = 1,
    w_util: float = 1.0,
    w_ortho: float = 0.5,
    eps: float = 1e-7,
) -> Tensor:
    """Memory utilization entropy + tight-frame key decorrelation regularizer.

    Prevents all 256 motif slots from collapsing onto a handful of prototypes:
      1. Utilization term: normalized KL(p_bar || Uniform(M)) = (log M - H(p_bar)) / log M,
         in [0, 1] (0 = perfectly balanced across all M motifs, 1 = single-slot collapse).
      2. Key redundancy term: mean squared off-diagonal cosine similarity of unit-norm
         keys per head (minimized at an equiangular tight frame; 1.0 for identical keys).
    """
    if attn_weights.ndim == 3:
        attn_h = attn_weights.unsqueeze(1)
    elif attn_weights.ndim == 4:
        attn_h = attn_weights
    else:
        raise ValueError(f"Expected attn_weights ndim 3 or 4, got {attn_weights.shape}")

    n_mem = attn_h.shape[-1]
    loss = Tensor(0.0, dtype=dtypes.float32)

    if w_util > 0.0 and n_mem > 1:
        p_bar = attn_h.mean(axis=(0, 2))  # (H, M)
        entropy = -(p_bar * (p_bar + eps).log()).sum(axis=-1)  # (H,)
        log_m = math.log(n_mem)
        loss_util = ((log_m - entropy) * (1.0 / log_m)).mean()
        loss = loss + w_util * loss_util

    if w_ortho > 0.0 and n_mem > 1:
        if memory_keys.ndim == 2:
            m_k, d_k = memory_keys.shape
            if d_k % n_heads != 0:
                raise ValueError(f"memory_keys dim {d_k} not divisible by n_heads {n_heads}")
            keys_h = memory_keys.reshape(m_k, n_heads, d_k // n_heads).permute(1, 0, 2)
        elif memory_keys.ndim == 3:
            keys_h = memory_keys
        else:
            raise ValueError(f"Expected memory_keys ndim 2 or 3, got {memory_keys.shape}")

        m_k = keys_h.shape[1]
        k_unit = l2_norm(keys_h, eps=1e-6)  # (H, M, d_h)
        gram = k_unit @ k_unit.transpose(-1, -2)  # (H, M, M)
        eye = Tensor.eye(m_k).cast(dtypes.bool).reshape(1, m_k, m_k)
        off_sq = eye.where(0.0, gram.square())
        denom = float(m_k * max(m_k - 1, 1))
        loss_ortho = (off_sq.sum(axis=(-1, -2)) * (1.0 / denom)).mean()
        loss = loss + w_ortho * loss_ortho

    return loss


# ---------------------------------------------------------------------------
# 1. Continuous Hopfield Associative-Memory Layer
# ---------------------------------------------------------------------------
class ContinuousHopfieldLayer:
    """Multi-head Modern Continuous Hopfield associative pattern-completion layer.

    Stores a learned bank of paleographic motifs `xi` of shape `(n_mem, d)` (sliced
    across `n_heads` subspaces of dim `d_h = d // n_heads`) with learnable positive
    per-head inverse temperatures `beta = softplus(raw_beta) + 1e-3`.

    Runs `n_iters` exact CCCP fixed-point updates in head space:
      u_{k+1,h} = softmax(beta_h * u_{k,h} @ K_h^T) @ K_h
    so the exact Ramsauer Hopfield energy is strictly non-increasing at every step,
    then writes completed motifs back via gated residual + LayerNorm:
      out = LayerNorm(x + tanh(gate) * W_v(u_K * sqrt(d_h)))
    (Note: by linearity, W_v(softmax(...) @ K) == softmax(...) @ (K W_v) = softmax(...) @ Xi_v.)
    """

    def __init__(
        self,
        d: int,
        n_mem: int = 256,
        n_heads: int = 4,
        n_iters: int = 3,
        beta_init: Union[float, Sequence[float]] = 8.0,
        normalize_keys: bool = True,
        gate_init: float = 0.35,
    ):
        if d % n_heads != 0:
            raise ValueError(f"d ({d}) must be divisible by n_heads ({n_heads})")
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}")

        self.d = d
        self.n_mem = n_mem
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.n_iters = n_iters
        self.normalize_keys = normalize_keys
        self._scale = 1.0 / math.sqrt(self.d_h)
        self._inv_scale = math.sqrt(self.d_h)

        # Learned motif memory bank Xi: (n_mem, d), isotropic init across subspaces
        self.xi = Tensor.randn(n_mem, d) * self._scale
        self.xi.requires_grad = True

        # Positive per-head inverse temperatures beta_h (learnable via softplus)
        init_betas = _resolve_betas(beta_init, n_heads)
        self.raw_beta = Tensor([_inv_softplus(b) for b in init_betas], dtype=dtypes.float32)
        self.raw_beta.requires_grad = True

        # Query & value projections + norms + non-zero initial residual gate
        self.norm_in = LayerNorm1d(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.gate = Tensor([gate_init] * d, dtype=dtypes.float32)
        self.gate.requires_grad = True
        self.norm_out = LayerNorm1d(d)

    @property
    def beta(self) -> Tensor:
        """Strictly positive learnable inverse temperatures of shape (n_heads,)."""
        return _safe_softplus(self.raw_beta) + 1e-3

    def effective_keys(self) -> Tensor:
        """Return memory patterns reshaped to (n_heads, n_mem, d_h)."""
        keys_h = self.xi.reshape(self.n_mem, self.n_heads, self.d_h).permute(1, 0, 2)
        if self.normalize_keys:
            return l2_norm(keys_h, eps=1e-6)
        return keys_h

    def retrieve(
        self,
        q: Tensor,
        n_iters: Optional[int] = None,
        return_energy: bool = False,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Run exact energy-decreasing CCCP associative retrieval onto `xi`.

        Args:
          q: (B, H, N, d_h) or (B, N, d) query state directly in attractor space.
          n_iters: number of update steps (defaults to self.n_iters).
          return_energy: if True, returns stacked energy trace of shape (steps + 1,).

        Returns:
          (u_final, last_attn, energy_trace)
          where u_final has shape matching q (or (B, H, N, d_h) for 4D input),
          last_attn has shape (B, H, N, n_mem).
        """
        was_3d = q.ndim == 3
        if was_3d:
            bsz, n_tok, d_in = q.shape
            if d_in != self.d:
                raise ValueError(f"Expected query dim {self.d}, got {d_in}")
            u = q.reshape(bsz, n_tok, self.n_heads, self.d_h).permute(0, 2, 1, 3)
        elif q.ndim == 4:
            u = q
            bsz, _, n_tok, _ = q.shape
        else:
            raise ValueError(f"Expected q ndim 3 or 4, got {q.shape}")

        steps = self.n_iters if n_iters is None else int(n_iters)
        keys_h = self.effective_keys()  # (H, M, d_h)
        keys_t = keys_h.transpose(-1, -2)  # (H, d_h, M)
        beta_h = self.beta  # (H,)
        beta_4d = beta_h.reshape(1, self.n_heads, 1, 1)

        energies: List[Tensor] = []
        if return_energy:
            energies.append(hopfield_energy(u, keys_h, beta_h, reduce=True))

        last_attn = Tensor.zeros(bsz, self.n_heads, n_tok, self.n_mem, dtype=dtypes.float32)
        for _ in range(steps):
            logits = (u @ keys_t) * beta_4d  # (B, H, N, M)
            last_attn = logits.softmax(axis=-1)
            u = (last_attn @ keys_h).contiguous()  # (B, H, N, d_h)
            if return_energy:
                energies.append(hopfield_energy(u, keys_h, beta_h, reduce=True))

        energy_trace = Tensor.stack(*energies) if return_energy else None
        if was_3d:
            u = u.permute(0, 2, 1, 3).reshape(bsz, n_tok, self.d)
        return u, last_attn, energy_trace

    def __call__(
        self,
        x: Tensor,
        return_energy: bool = False,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Token associative completion: (B, N, d) -> (out, attn, energy_trace)."""
        bsz, n_tok, d_in = x.shape
        h = self.norm_in(x)
        q0 = (
            self.q_proj(h)
            .reshape(bsz, n_tok, self.n_heads, self.d_h)
            .permute(0, 2, 1, 3)
            * self._scale
        )
        u_k, attn, energies = self.retrieve(q0, n_iters=self.n_iters, return_energy=return_energy)
        u_flat = u_k.permute(0, 2, 1, 3).reshape(bsz, n_tok, self.d) * self._inv_scale
        retrieved = self.v_proj(u_flat)
        out = self.norm_out(x + self.gate.tanh().reshape(1, 1, self.d) * retrieved)
        return out, attn, energies


# ---------------------------------------------------------------------------
# 2. Multi-Scale Spatial Context & Interleaved Hopfield Stages
# ---------------------------------------------------------------------------
class LocalContextBlock:
    """ConvNeXt-style depthwise context block that bridges erosion gaps locally."""

    def __init__(self, dim: int, kernel_size: int = 5, expand: int = 2):
        pad = kernel_size // 2
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        y = self.norm(self.dwconv(x))
        y = self.pw2(self.pw1(y).gelu())
        return r + y


class HopfieldCompletionStage:
    """Spatial context -> Modern Continuous Hopfield completion -> token FFN (loopable)."""

    def __init__(
        self,
        dim: int,
        n_mem: int = 256,
        n_heads: int = 4,
        n_iters: int = 3,
        beta_init: Union[float, Sequence[float]] = (3.0, 6.0, 10.0, 16.0),
        kernel_size: int = 5,
        ffn_expand: int = 2,
    ):
        self.dim = dim
        self.ctx = LocalContextBlock(dim, kernel_size=kernel_size, expand=2)
        self.hopfield = ContinuousHopfieldLayer(
            d=dim,
            n_mem=n_mem,
            n_heads=n_heads,
            n_iters=n_iters,
            beta_init=beta_init,
        )
        self.ffn_norm = LayerNorm1d(dim)
        self.ffn_fc1 = nn.Linear(dim, dim * ffn_expand)
        self.ffn_fc2 = nn.Linear(dim * ffn_expand, dim)

    def __call__(
        self,
        x: Tensor,
        n_loops: int = 1,
        return_energy: bool = False,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        bsz, ch, hh, ww = x.shape
        attn: Optional[Tensor] = None
        energies: Optional[Tensor] = None
        for _ in range(max(1, n_loops)):
            x = self.ctx(x)
            tok = x.reshape(bsz, ch, hh * ww).permute(0, 2, 1)  # (B, H*W, C)
            tok, attn, energies = self.hopfield(tok, return_energy=return_energy)
            tok = tok + self.ffn_fc2(self.ffn_fc1(self.ffn_norm(tok)).gelu())
            x = tok.permute(0, 2, 1).reshape(bsz, ch, hh, ww).contiguous()
        assert attn is not None
        return x, attn, energies


class _Stride1GlyphStem:
    """Stride-1 3x3 stem preserving 1-px skeletons before downsampling to 16x16."""

    def __init__(self, in_ch: int, c0: int = 32, c1: int = 48, out_ch: int = 64):
        self.c1 = nn.Conv2d(in_ch, c0, kernel_size=3, stride=1, padding=1)
        self.n1 = LayerNorm2d(c0)
        self.c2 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.n2 = LayerNorm2d(c1)
        self.mid_blk = LocalContextBlock(c1, kernel_size=5, expand=2)
        self.c3 = nn.Conv2d(c1, out_ch, kernel_size=3, stride=2, padding=1)
        self.n3 = LayerNorm2d(out_ch)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.n1(self.c1(x)).gelu()  # 64x64
        x = self.n2(self.c2(x)).gelu()  # 32x32
        x = self.mid_blk(x)
        return self.n3(self.c3(x)).gelu()  # 16x16


# ---------------------------------------------------------------------------
# 3. Episodic Support-Set Cross-Attention Head (Multi-Edition Allographs)
# ---------------------------------------------------------------------------
class EpisodicSupportAggregator:
    """Permutation-invariant cross-attention scorer for multi-edition support sets.

    Given a query embedding `(B, D)` (or token set `(B, Q_tok, D)`) and a candidate
    headword's support set `(B, K_sup, D)` of historical book exemplars:
      - Masks out padded slots AND any exemplar sharing the query's `book_id`
        (zero duplicate-in-same-book leakage/bias!).
      - Applies exact symmetric book-frequency deduplication `-log(count_book)`
        so N scans of the same edition carry the weight of 1 edition.
      - Computes multi-head cross-attention + permutation-invariant prototype cosine,
        weighted cosine, soft-max allograph match (LSE), and intra-set dispersion
        to distinguish genuine historical allographs from different characters.
    """

    def __init__(
        self,
        dim: int = 128,
        n_heads: int = 4,
        hidden_dim: int = 128,
        lse_temp: float = 8.0,
        dedup_support_books: bool = True,
    ):
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.dim = dim
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self._scale = 1.0 / math.sqrt(self.d_h)
        self.lse_temp = float(lse_temp)
        self.dedup_support_books = dedup_support_books

        self.q_norm = LayerNorm1d(dim)
        self.s_norm = LayerNorm1d(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=True)

        # Pairwise allograph + edition-spread scorer MLP
        # Inputs: [agg * q_n, |agg - q_n|, q_n * proto, weighted_cos, proto_cos, lse_cos, disp_std]
        in_mlp = dim * 3 + 4
        self.score_fc1 = nn.Linear(in_mlp, hidden_dim)
        self.score_fc2 = nn.Linear(hidden_dim, 1)
        self.cos_scale = Tensor([2.0], dtype=dtypes.float32)
        self.cos_scale.requires_grad = True
        self.score_bias = Tensor([0.0], dtype=dtypes.float32)
        self.score_bias.requires_grad = True

    def __call__(
        self,
        query: Tensor,
        support: Tensor,
        support_mask: Optional[Tensor] = None,
        query_book_id: Optional[Tensor] = None,
        support_book_ids: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if query.ndim == 2:
            q_tok = query.unsqueeze(1)  # (B, 1, D)
        elif query.ndim == 3:
            q_tok = query
        else:
            raise ValueError(f"Expected query ndim 2 or 3, got {query.shape}")

        if support.ndim != 3:
            raise ValueError(f"Expected support shape (B, K_sup, D), got {support.shape}")

        bsz, q_len, d_in = q_tok.shape
        _, k_sup, d_sup = support.shape
        if d_in != self.dim or d_sup != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got query={d_in}, support={d_sup}")

        # Build effective validity mask: padding & exact same-book exclusion
        if support_mask is None:
            valid_mask = Tensor.ones(bsz, k_sup, dtype=dtypes.bool)
        else:
            valid_mask = support_mask.cast(dtypes.float32) > 0.5

        if query_book_id is not None and support_book_ids is not None:
            diff_book = support_book_ids.reshape(bsz, k_sup) != query_book_id.reshape(bsz, 1)
            valid_mask = valid_mask & diff_book

        # Symmetric per-book deduplication weight (100% permutation-invariant)
        if self.dedup_support_books and support_book_ids is not None:
            sb = support_book_ids.reshape(bsz, k_sup)
            same_bk = (sb.reshape(bsz, k_sup, 1) == sb.reshape(bsz, 1, k_sup)) & valid_mask.reshape(
                bsz, 1, k_sup
            )
            bk_cnt = same_bk.cast(dtypes.float32).sum(axis=-1).clamp(1.0, 1e6)
            log_bk_w = -bk_cnt.log()  # (B, K_sup)
        else:
            log_bk_w = Tensor.zeros(bsz, k_sup, dtype=dtypes.float32)

        valid_f = valid_mask.cast(dtypes.float32)
        has_valid_b = valid_f.sum(axis=-1) > 0.5  # (B,)
        has_valid_f = has_valid_b.cast(dtypes.float32)

        # Zero masked/same-book slots before projections and norms (immune to huge garbage values)
        s_clean = valid_mask.reshape(bsz, k_sup, 1).where(support, 0.0)

        # Multi-head cross-attention (no positional encoding -> exact permutation invariance)
        q_h = (
            self.q_proj(self.q_norm(q_tok))
            .reshape(bsz, q_len, self.n_heads, self.d_h)
            .permute(0, 2, 1, 3)
        )
        s_normed = self.s_norm(s_clean)
        k_h = (
            self.k_proj(s_normed)
            .reshape(bsz, k_sup, self.n_heads, self.d_h)
            .permute(0, 2, 1, 3)
        )
        v_h = (
            self.v_proj(s_normed)
            .reshape(bsz, k_sup, self.n_heads, self.d_h)
            .permute(0, 2, 1, 3)
        )

        logits = (q_h @ k_h.transpose(-1, -2)) * self._scale  # (B, H, Q, K)
        logits = logits + log_bk_w.reshape(bsz, 1, 1, k_sup)
        mask_4d = valid_mask.reshape(bsz, 1, 1, k_sup)
        active_4d = mask_4d & has_valid_b.reshape(bsz, 1, 1, 1)
        attn_raw = mask_4d.where(logits, -1e4).softmax(axis=-1)
        attn = active_4d.where(attn_raw, 0.0)

        ctx = (attn @ v_h).permute(0, 2, 1, 3).reshape(bsz, q_len, self.dim).mean(axis=1)
        agg = has_valid_f.reshape(bsz, 1) * self.o_proj(ctx)  # (B, D)
        attn_mean = attn.mean(axis=(1, 2))  # (B, K_sup)

        # Symmetric allograph geometry descriptors
        q_vec = q_tok.mean(axis=1)  # (B, D)
        q_n = l2_norm(q_vec, eps=1e-6)
        s_n = valid_mask.reshape(bsz, k_sup, 1).where(l2_norm(s_clean, eps=1e-6), 0.0)

        cos_sim = (q_n.reshape(bsz, 1, self.dim) * s_n).sum(axis=-1)  # (B, K_sup)
        proto = l2_norm((attn_mean.reshape(bsz, k_sup, 1) * s_n).sum(axis=1), eps=1e-6)
        proto_cos = has_valid_f * (q_n * proto).sum(axis=-1)
        weighted_cos = has_valid_f * (attn_mean * cos_sim).sum(axis=-1)
        lse_raw = _masked_logsumexp(cos_sim * self.lse_temp + log_bk_w, valid_mask, axis=-1)
        lse_cos = has_valid_f * (lse_raw * (1.0 / self.lse_temp))
        disp_sq = (attn_mean * (s_n - proto.reshape(bsz, 1, self.dim)).square().sum(axis=-1)).sum(
            axis=-1
        )
        disp_std = has_valid_f * (disp_sq + 1e-6).sqrt()

        rel = (agg * q_n).cat(
            (agg - q_n).abs(),
            q_n * proto,
            weighted_cos.reshape(bsz, 1),
            proto_cos.reshape(bsz, 1),
            lse_cos.reshape(bsz, 1),
            disp_std.reshape(bsz, 1),
            dim=1,
        )
        mlp_logit = self.score_fc2(self.score_fc1(rel).gelu()).reshape(bsz)
        score = (mlp_logit + self.cos_scale * proto_cos + self.score_bias) * has_valid_f

        return {
            "score": score,
            "attn_weights": attn_mean,
            "aggregated": agg,
            "proto_cos": proto_cos,
            "weighted_cos": weighted_cos,
            "lse_cos": lse_cos,
            "dispersion": disp_std,
            "valid_mask": valid_mask,
            "has_valid": has_valid_f,
        }


# ---------------------------------------------------------------------------
# 4. Complete EpiHopfieldNet Architecture
# ---------------------------------------------------------------------------
class EpiHopfieldNet:
    """Multi-scale Modern Continuous Hopfield Network + Episodic Head + BNNeck1d.

    For 64x64 input:
      Stem    : 64x64 (stride-1 3x3) -> 32x32 -> 16x16 (dims[0]=64)
      Stage 1 : HopfieldCompletionStage @ 16x16 (stroke motif bank, 256 x 64)
      Down    : 16x16 -> 8x8 (dims[1]=128)
      Stage 2 : HopfieldCompletionStage @ 8x8 (radical motif bank, 256 x 128, looped x2)
      Stage 3 : 1x1 expand (dims[2]=192) + LocalContextBlock(k=7) x stage3_depth
      Neck    : 1x1 + 2x2 + 1x3 + 3x1 (Avg + Signed-GeM) -> Linear -> BNNeck1d(128) -> l2_norm
      Head    : EpisodicSupportAggregator(128) for cross-book few-shot / set scoring
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        dims: Tuple[int, int, int] = (64, 128, 192),
        n_mem_16: int = 256,
        n_mem_8: int = 256,
        n_heads: int = 4,
        n_iters: int = 3,
        n_loops_16: int = 1,
        n_loops_8: int = 2,
        stage3_depth: int = 2,
        emb_dim: int = 128,
        beta_init: Union[float, Sequence[float]] = (3.0, 6.0, 10.0, 16.0),
        pool_mode: str = "pyramid_gem",
        gem_p: float = 3.0,
        episodic_hidden: int = 128,
    ):
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        if pool_mode not in ("quad", "pyramid_gem"):
            raise ValueError(f"pool_mode must be 'quad' or 'pyramid_gem', got {pool_mode!r}")

        d1, d2, d3 = dims
        self.in_ch = in_ch
        self.img_size = img_size
        self.dims = dims
        self.n_mem_16 = n_mem_16
        self.n_mem_8 = n_mem_8
        self.n_heads = n_heads
        self.n_iters = n_iters
        self.n_loops_16 = n_loops_16
        self.n_loops_8 = n_loops_8
        self.emb_dim = emb_dim
        self.pool_mode = pool_mode
        self.gem_p = gem_p

        # Stride-1 glyph stem (64 -> 32 -> 16)
        self.stem = _Stride1GlyphStem(in_ch=in_ch, c0=max(16, d1 // 2), c1=max(24, (3 * d1) // 4), out_ch=d1)

        # Stage 1 @ 16x16: stroke-level associative motif completion
        self.stage1 = HopfieldCompletionStage(
            dim=d1,
            n_mem=n_mem_16,
            n_heads=n_heads,
            n_iters=n_iters,
            beta_init=beta_init,
            kernel_size=5,
            ffn_expand=2,
        )

        # Downsample 16x16 -> 8x8
        self.down_norm = LayerNorm2d(d1)
        self.down_conv = nn.Conv2d(d1, d2, kernel_size=3, stride=2, padding=1)

        # Stage 2 @ 8x8: radical-level associative motif completion (weight-tied loops)
        self.stage2 = HopfieldCompletionStage(
            dim=d2,
            n_mem=n_mem_8,
            n_heads=n_heads,
            n_iters=n_iters,
            beta_init=beta_init,
            kernel_size=5,
            ffn_expand=3,
        )

        # Stage 3 @ 8x8: radical layout refinement before spatial pyramid pooling
        self.s3_proj = nn.Conv2d(d2, d3, kernel_size=1)
        self.s3_blocks = [LocalContextBlock(d3, kernel_size=7, expand=3) for _ in range(stage3_depth)]
        self.final_norm = LayerNorm2d(d3)

        # Spatial pyramid neck + native BNNeck1d (prevents cone collapse, #126)
        n_regions = 5 if pool_mode == "quad" else 11
        self.neck_fc = nn.Linear(d3 * n_regions * 2, emb_dim, bias=False)
        self.bn = BNNeck1d(emb_dim)

        # Episodic cross-book support-set aggregator
        self.episodic_head = EpisodicSupportAggregator(
            dim=emb_dim,
            n_heads=n_heads,
            hidden_dim=episodic_hidden,
        )

    def __call__(
        self,
        x: Tensor,
        training: bool = False,
        return_energy: bool = False,
    ) -> Dict[str, Any]:
        h16 = self.stem(x)  # (B, d1, 16, 16)
        h16, attn16, energy16 = self.stage1(
            h16, n_loops=self.n_loops_16, return_energy=return_energy
        )

        h8 = self.down_conv(self.down_norm(h16)).gelu()  # (B, d2, 8, 8)
        h8, attn8, energy8 = self.stage2(
            h8, n_loops=self.n_loops_8, return_energy=return_energy
        )
        bsz, d2, hh8, ww8 = h8.shape
        tokens_8 = h8.reshape(bsz, d2, hh8 * ww8).permute(0, 2, 1)  # (B, 64, d2)

        feat8 = self.s3_proj(h8)
        for blk in self.s3_blocks:
            feat8 = blk(feat8)
        feat8 = self.final_norm(feat8)  # (B, d3, 8, 8)

        # Multi-region spatial pyramid (1x1 + 2x2 [+ 1x3 + 3x1], Avg + Signed-GeM)
        hh, ww = feat8.shape[2], feat8.shape[3]
        hm, wm = hh // 2, ww // 2
        regions = [
            feat8,
            feat8[:, :, :hm, :wm],
            feat8[:, :, :hm, wm:],
            feat8[:, :, hm:, :wm],
            feat8[:, :, hm:, wm:],
        ]
        if self.pool_mode == "pyramid_gem":
            for y0, y1 in _split_thirds(hh):
                regions.append(feat8[:, :, y0:y1, :])
            for x0, x1 in _split_thirds(ww):
                regions.append(feat8[:, :, :, x0:x1])

        pooled: List[Tensor] = []
        for r in regions:
            pooled.append(r.mean(axis=(2, 3)))
            if self.pool_mode == "pyramid_gem":
                pooled.append(gem_pool2d(r, p=self.gem_p))
            else:
                pooled.append(r.max(axis=(2, 3)))
        cat = pooled[0].cat(*pooled[1:], dim=1)

        pre_norm_emb = self.bn(self.neck_fc(cat), training=training)
        global_emb = l2_norm(pre_norm_emb)

        return {
            "global_emb": global_emb,
            "pre_norm_emb": pre_norm_emb,
            "feat16": h16,
            "feat8": feat8,
            "tokens_8": tokens_8,
            "hopfield_attn_16": attn16,
            "hopfield_attn_8": attn8,
            "hopfield_energy_16": energy16,
            "hopfield_energy_8": energy8,
        }

    def score_support(
        self,
        query_emb: Tensor,
        support_emb: Tensor,
        support_mask: Optional[Tensor] = None,
        query_book_id: Optional[Tensor] = None,
        support_book_ids: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Score query against variable-size cross-book support set via episodic head."""
        return self.episodic_head(
            query=query_emb,
            support=support_emb,
            support_mask=support_mask,
            query_book_id=query_book_id,
            support_book_ids=support_book_ids,
        )

    def diversity_loss(
        self,
        out: Dict[str, Any],
        w_util: float = 1.0,
        w_ortho: float = 0.5,
    ) -> Tensor:
        """Combined memory utilization & key-decorrelation loss across 16x16 and 8x8 banks."""
        l16 = hopfield_diversity_loss(
            out["hopfield_attn_16"],
            self.stage1.hopfield.xi,
            n_heads=self.n_heads,
            w_util=w_util,
            w_ortho=w_ortho,
        )
        l8 = hopfield_diversity_loss(
            out["hopfield_attn_8"],
            self.stage2.hopfield.xi,
            n_heads=self.n_heads,
            w_util=w_util,
            w_ortho=w_ortho,
        )
        return 0.5 * (l16 + l8)

    def bn_updates(self) -> List[Tensor]:
        return self.bn._pending_updates

    def param_count(self) -> int:
        from tinygrad.nn.state import get_parameters

        return sum(p.numel() for p in get_parameters(self))

    def param_breakdown(self) -> Dict[str, int]:
        from tinygrad.nn.state import get_parameters

        def _cnt(obj: Any) -> int:
            return sum(p.numel() for p in get_parameters(obj)) if obj is not None else 0

        bd = {
            "stem": _cnt(self.stem),
            "stage1_hopfield16": _cnt(self.stage1),
            "down_16to8": _cnt(self.down_norm) + _cnt(self.down_conv),
            "stage2_hopfield8": _cnt(self.stage2),
            "stage3_refine": _cnt(self.s3_proj) + _cnt(self.s3_blocks) + _cnt(self.final_norm),
            "neck_fc": _cnt(self.neck_fc),
            "bn_neck": _cnt(self.bn.weight) + _cnt(self.bn.bias),
            "episodic_head": _cnt(self.episodic_head),
        }
        bd["encoder_only"] = self.param_count() - bd["episodic_head"]
        bd["total"] = self.param_count()
        return bd
