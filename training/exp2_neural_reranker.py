"""EpiCrossReranker: Bidirectional Token-Level Looped Cross-Attention Reranker.

Stage-2 neural cross-encoder designed to break the single-vector bi-encoder
rank 2-5 ceiling (e.g., 126 CB600 near-misses at ranks 2-5 in #68) without the
cross-edition elastic-warp brittleness of raw-pixel Dice/Chamfer reranking
(`w=0.00` under LOBO CV in #66).

Core thesis:
  A single 128-D bi-encoder vector discards fine-grained stroke geometry before
  ever seeing the candidate. EpiCrossReranker keeps compact `P x d` (d=64)
  spatial/radical/stroke tokens from ANY Stage-1 encoder and performs:
    1. `TokenProjector`: adapts 2D feature maps `(B, C, H, W)` or token/stroke
       sequences `(B, P, D)` (EpiLoopTRM, EpiFourierIDS, EpiMAE, EpiNetV4,
       DINOv2 patches, EpiVectorNet strokes, EpiCapsuleSlots) into `(P, d)`
       tokens with normalized 2D coordinates `(x, y) in [-1, 1]^2`.
    2. `CrossAlignBlock` (weight-tied, looped `R` times for arbitrary `R>=1`):
       - Symmetric QK-Norm bidirectional cross-attention `q->c` and `c->q` with
         2D relative displacement bias `RelPosBias2D(dx, dy, dist)`.
       - Explicit multi-head soft-alignment residual features
         `[q - aligned_c, Charbonnier(|q - aligned_c|), q * aligned_c]`.
       - Self-attention refinement over residual difference tokens so coherent
         stroke/radical differences are amplified while scattered rubbing noise
         is suppressed.
    3. `PairScoreHead`: predicts pairwise `logit`, per-token `discrepancy_map`,
       calibrated `uncertainty` (sigma), and `margin_ready` confidence in (0, 1).
    4. `listwise_rerank_loss` & `symmetric_rerank_loss`: trained directly on
       hard rank 2-50 negatives with hardest-negative margin + calibration.
    5. `score_headword_candidates`: multi-exemplar distinct-book set-pooling
       wrapper (FairEB-style duplicate-book weighting + `attn`/`lse`/`max`).

All operations are pure tinygrad 0.14 (CUDA/Metal/CPU/`@TinyJit` safe; zero
`.numpy()` sync inside graphs). Default config is ~123K params (< 1.2M budget).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from tinygrad import Tensor, dtypes, nn


# ---------------------------------------------------------------------------
# Stateless building blocks (@TinyJit & CUDA/Metal/CPU safe)
# ---------------------------------------------------------------------------
def _charbonnier_abs(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Smooth non-negative L1 surrogate avoiding the gradient kink at zero."""
    return (x.square() + eps).sqrt()


def _l2_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * (x.square().sum(axis=-1, keepdim=True) + eps).rsqrt()


def _softplus_inv(y: float) -> float:
    """Exact inverse of softplus for positive parameter initialization."""
    y = max(y, 1e-6)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


class LayerNorm1d:
    """Stateless LayerNorm over the trailing feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim)
        self.bias = Tensor.zeros(dim)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        mu = x.mean(axis=-1, keepdim=True)
        var = (x - mu).square().mean(axis=-1, keepdim=True)
        return (x - mu) * (var + self.eps).rsqrt() * self.weight + self.bias


def _pool_map_to_grid(feat: Tensor, target_h: int, target_w: int) -> Tensor:
    """Differentiably pool `(B, C, H, W)` to `(B, C, target_h, target_w)`."""
    B, C, H, W = feat.shape
    if H == target_h and W == target_w:
        return feat
    if H % target_h == 0 and W % target_w == 0 and H >= target_h and W >= target_w:
        kh, kw = H // target_h, W // target_w
        return feat.avg_pool2d(kernel_size=(kh, kw), stride=(kh, kw))

    # Deterministic bilinear-like normalized bin-average matrices for arbitrary sizes
    def _bin_matrix(src: int, dst: int) -> Tensor:
        src_c = (Tensor.arange(src, dtype=dtypes.float32) + 0.5) * (dst / float(src))
        dst_c = Tensor.arange(dst, dtype=dtypes.float32) + 0.5
        # Soft triangular overlap kernel with width 1.0 (always sums > 0)
        w = (1.0 - (src_c.reshape(1, src) - dst_c.reshape(dst, 1)).abs()).relu()
        row_sum = w.sum(axis=1, keepdim=True)
        # Fallback to nearest center if a bin has zero triangular support (src << dst)
        nearest = (src_c.reshape(1, src) - dst_c.reshape(dst, 1)).abs()
        argmin_mask = (nearest == nearest.min(axis=1, keepdim=True)).cast(dtypes.float32)
        w_safe = (row_sum > 1e-6).where(w / row_sum.clamp(1e-6, 1e6), argmin_mask / argmin_mask.sum(axis=1, keepdim=True).clamp(1.0, 1e6))
        return w_safe

    wh = _bin_matrix(H, target_h)  # (target_h, H)
    ww = _bin_matrix(W, target_w)  # (target_w, W)
    # Apply along H then W via reshape+matmul (supports any batch/channel size)
    y = wh @ feat.reshape(B * C, H, W)  # (B*C, target_h, W)
    y = y @ ww.T  # (B*C, target_h, target_w)
    return y.reshape(B, C, target_h, target_w)


def build_grid_coords(h: int, w: int, batch_size: int = 1) -> Tensor:
    """Normalized 2D cell-center coordinates `(x, y)` in `[-1, 1]^2`, shape `(B, H*W, 2)`."""
    if w == 1:
        xs = Tensor.zeros(1, dtype=dtypes.float32)
    else:
        xs = (Tensor.arange(w, dtype=dtypes.float32) + 0.5) * (2.0 / float(w)) - 1.0
    if h == 1:
        ys = Tensor.zeros(1, dtype=dtypes.float32)
    else:
        ys = (Tensor.arange(h, dtype=dtypes.float32) + 0.5) * (2.0 / float(h)) - 1.0
    gx = xs.reshape(1, w).expand(h, w).reshape(h * w, 1)
    gy = ys.reshape(h, 1).expand(h, w).reshape(h * w, 1)
    coords = gx.cat(gy, dim=1).reshape(1, h * w, 2)
    if batch_size > 1:
        coords = coords.expand(batch_size, h * w, 2)
    return coords.contiguous()


def _infer_coords_for_seq(batch_size: int, seq_len: int) -> Tensor:
    """Infer normalized 2D coordinates for a token sequence without explicit coords."""
    root = int(math.isqrt(seq_len))
    if root * root == seq_len:
        return build_grid_coords(root, root, batch_size=batch_size)
    if seq_len == 1:
        return Tensor.zeros(batch_size, 1, 2, dtype=dtypes.float32)
    xs = (Tensor.arange(seq_len, dtype=dtypes.float32) + 0.5) * (2.0 / float(seq_len)) - 1.0
    ys = Tensor.zeros(seq_len, dtype=dtypes.float32)
    coords = xs.reshape(1, seq_len, 1).cat(ys.reshape(1, seq_len, 1), dim=2)
    return coords.expand(batch_size, seq_len, 2).contiguous()


# ---------------------------------------------------------------------------
# 1. Compact Token Compressor (plugs onto ANY Stage-1 encoder)
# ---------------------------------------------------------------------------
class TokenProjector:
    """Project 2D feature maps `(B, C, H, W)` or sequences `(B, P, D)` to `P x d` tokens.

    Pairs with any Stage-1 retriever:
      - 2D maps: EpiNetV4, EpiFourierIDS (`8x8`), EpiMAE, ConvNeXtV2 (`4x4`/`8x8`)
      - 1D sequences: DINOv2 patch tokens, EpiLoopTRM tokens, EpiVectorNet strokes,
        or EpiCapsuleSlots radical capsules (passing explicit `coords=(B, P, 2)`).

    When `out_tokens` is set, applies learned soft attention resampling to compress
    `P -> out_tokens` compact radical tokens while softly pooling their `(x, y)` coords.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        target_grid: Optional[Tuple[int, int]] = None,
        out_tokens: Optional[int] = None,
        use_abs_pos: bool = True,
        pos_scale: float = 0.10,
    ):
        self.in_dim = in_dim
        self.d_model = d_model
        self.target_grid = target_grid
        self.out_tokens = out_tokens
        self.use_abs_pos = use_abs_pos

        self.in_norm = LayerNorm1d(in_dim)
        self.proj1 = nn.Linear(in_dim, d_model)
        self.proj2 = nn.Linear(d_model, d_model)
        self.out_norm = LayerNorm1d(d_model)

        if use_abs_pos:
            self.pos_proj = nn.Linear(2, d_model, bias=False)
            self.pos_scale = Tensor([pos_scale], dtype=dtypes.float32)
        else:
            self.pos_proj = None
            self.pos_scale = None

        if out_tokens is not None:
            if out_tokens < 1:
                raise ValueError(f"out_tokens must be >= 1, got {out_tokens}")
            self.resample_queries = Tensor.randn(1, out_tokens, d_model) * 0.25
            self.resample_k = nn.Linear(d_model, d_model, bias=False)
            self.resample_v = nn.Linear(d_model, d_model, bias=False)
            self.resample_norm = LayerNorm1d(d_model)
        else:
            self.resample_queries = None
            self.resample_k = None
            self.resample_v = None
            self.resample_norm = None

    def __call__(
        self,
        feat: Tensor,
        coords: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if feat.ndim == 4:
            B, C, H, W = feat.shape
            if C != self.in_dim:
                raise ValueError(f"Expected {self.in_dim} input channels, got {C}")
            if self.target_grid is not None:
                th, tw = self.target_grid
                feat = _pool_map_to_grid(feat, th, tw)
                H, W = th, tw
            seq = feat.reshape(B, C, H * W).permute(0, 2, 1)  # (B, P, C)
            if coords is None:
                coords = build_grid_coords(H, W, batch_size=B)
        elif feat.ndim == 3:
            B, P, D = feat.shape
            if D != self.in_dim:
                raise ValueError(f"Expected input token dim {self.in_dim}, got {D}")
            seq = feat
            if coords is None:
                coords = _infer_coords_for_seq(B, P)
        else:
            raise ValueError(f"Expected 3D (B, P, D) or 4D (B, C, H, W) input, got shape {feat.shape}")

        if coords.ndim == 2:
            coords = coords.reshape(1, coords.shape[0], 2).expand(B, coords.shape[0], 2)
        if coords.shape[0] != B or coords.shape[1] != seq.shape[1] or coords.shape[2] != 2:
            raise ValueError(
                f"coords shape {coords.shape} incompatible with tokens {(B, seq.shape[1])}"
            )

        # Per-token MLP (preserves strict locality when one token changes!)
        h = self.in_norm(seq)
        h = self.proj2(self.proj1(h).gelu())
        tok = self.out_norm(h)

        if self.resample_queries is not None and self.resample_k is not None and self.resample_v is not None and self.resample_norm is not None:
            q = _l2_norm(self.resample_queries).expand(B, self.out_tokens, self.d_model)
            k = _l2_norm(self.resample_k(tok))
            v = self.resample_v(tok)
            logits = (q @ k.transpose(-1, -2)) * math.sqrt(float(self.d_model)) * 0.5
            attn = logits.softmax(axis=-1)  # (B, out_tokens, P)
            tok = self.resample_norm(attn @ v)
            coords = attn @ coords  # softly pooled 2D centroids

        if self.pos_proj is not None and self.pos_scale is not None:
            tok = tok + self.pos_scale * self.pos_proj(coords)
        return tok, coords


# ---------------------------------------------------------------------------
# 2. 2D Relative Displacement Bias & Looped Bidirectional Cross-Alignment
# ---------------------------------------------------------------------------
class RelPosBias2D:
    """Learned 2D relative displacement attention bias MLP(dx, dy, dist) -> num_heads.

    Includes a learnable per-head spatial locality penalty `-softplus(log_locality) * dist`
    so attention tolerates elastic shifts/warps while staying anchored near corresponding
    radical locations across cross-edition rubbing differences.
    """

    def __init__(self, num_heads: int = 4, hidden_dim: int = 32, init_locality: float = 2.5):
        self.num_heads = num_heads
        self.fc1 = nn.Linear(3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_heads)
        # Small final projection so init behavior starts smoothly near the locality prior
        self.fc2.weight = (self.fc2.weight.detach() * 0.1).contiguous()
        self.fc2.bias = Tensor.zeros(num_heads)
        self.log_locality = Tensor(
            [_softplus_inv(init_locality * (0.65 + 0.25 * i)) for i in range(num_heads)],
            dtype=dtypes.float32,
        )

    def __call__(self, q_coords: Tensor, k_coords: Tensor) -> Tensor:
        """Compute additive bias `(B, H, Pq, Pk)` from `(B, Pq, 2)` and `(B, Pk, 2)`."""
        B, Pq, _ = q_coords.shape
        Pk = k_coords.shape[1]
        delta = k_coords.reshape(B, 1, Pk, 2) - q_coords.reshape(B, Pq, 1, 2)  # (B, Pq, Pk, 2)
        dx = delta[:, :, :, 0:1]
        dy = delta[:, :, :, 1:2]
        dist = (dx.square() + dy.square() + 1e-6).sqrt()  # (B, Pq, Pk, 1)
        rel = dx.cat(dy, dist, dim=-1)  # (B, Pq, Pk, 3)

        mlp_bias = self.fc2(self.fc1(rel).gelu()).permute(0, 3, 1, 2)  # (B, H, Pq, Pk)
        loc_w = self.log_locality.softplus().reshape(1, self.num_heads, 1, 1)
        loc_bias = -loc_w * dist.permute(0, 3, 1, 2)
        return mlp_bias + loc_bias


class CrossAlignBlock:
    """Single weight-tied looped bidirectional cross-alignment & residual-refinement block.

    Weights are shared across `q->c` and `c->q` (and across all `R` loops), cutting params
    in half and preserving exact mathematical symmetry when `(q, c)` are swapped.
    """

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_dim: int = 128,
        rel_hidden: int = 32,
        init_scale: float = 0.2,
        init_logit_scale: float = 6.0,
        init_locality: float = 2.5,
    ):
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Bidirectional cross-attention (weight-shared q<->c for exact symmetry)
        self.norm_x = LayerNorm1d(d_model)
        self.xq = nn.Linear(d_model, d_model, bias=False)
        self.xk = nn.Linear(d_model, d_model, bias=False)
        # Initialize K equal to Q (still separate trainable tensors!) so identical tokens
        # achieve cos=+1.0 self-correspondence at step 0 without degenerate uniform blur.
        self.xk.weight = self.xq.weight.detach().contiguous()
        self.xk.weight.requires_grad = True
        self.xv = nn.Linear(d_model, d_model, bias=False)
        self.xo = nn.Linear(d_model, d_model)
        self.log_logit_scale = Tensor(
            [math.log(init_logit_scale)] * num_heads, dtype=dtypes.float32
        )
        self.gate_x = Tensor.full((d_model,), init_scale, dtype=dtypes.float32)

        # Explicit alignment residual fusion: [diff, Charbonnier(|diff|), q * aligned_c]
        self.res_fc1 = nn.Linear(d_model * 3, d_model)
        self.res_norm = LayerNorm1d(d_model)
        self.res_gate = Tensor.full((d_model,), init_scale, dtype=dtypes.float32)

        # Residual-token self-attention (coherent stroke diffs vs scattered rubbing noise)
        self.delta_norm = LayerNorm1d(d_model)
        self.delta_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.delta_out = nn.Linear(d_model, d_model)
        self.delta_log_scale = Tensor(
            [math.log(4.0)] * num_heads, dtype=dtypes.float32
        )
        self.delta_rel_bias = RelPosBias2D(
            num_heads=num_heads, hidden_dim=rel_hidden, init_locality=init_locality * 0.7
        )
        self.delta_gate_attn = Tensor.full((d_model,), init_scale, dtype=dtypes.float32)

        # Residual-token FFN
        self.delta_ffn_norm = LayerNorm1d(d_model)
        self.delta_ffn_fc1 = nn.Linear(d_model, ffn_dim)
        self.delta_ffn_fc2 = nn.Linear(ffn_dim, d_model)
        self.delta_gate_ffn = Tensor.full((d_model,), init_scale, dtype=dtypes.float32)

        # State-token FFN
        self.state_ffn_norm = LayerNorm1d(d_model)
        self.state_ffn_fc1 = nn.Linear(d_model, ffn_dim)
        self.state_ffn_fc2 = nn.Linear(ffn_dim, d_model)
        self.state_gate_ffn = Tensor.full((d_model,), init_scale, dtype=dtypes.float32)

    def _split_heads(self, x: Tensor) -> Tensor:
        B, P, _ = x.shape
        return x.reshape(B, P, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def _merge_heads(self, x: Tensor) -> Tensor:
        B, H, P, Dh = x.shape
        return x.permute(0, 2, 1, 3).reshape(B, P, H * Dh)

    def _cross_attend_one_way(
        self, q_n: Tensor, k_n: Tensor, bias: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute QK-Norm cross-attention, aligned token features (same basis), and value ctx."""
        qh = _l2_norm(self._split_heads(self.xq(q_n)))
        kh = _l2_norm(self._split_heads(self.xk(k_n)))
        vh = self._split_heads(self.xv(k_n))
        scale = self.log_logit_scale.clamp(0.0, math.log(32.0)).exp().reshape(1, self.num_heads, 1, 1)
        scores = (qh @ kh.transpose(-1, -2)) * scale + bias
        attn = scores.softmax(axis=-1)  # (B, H, Pq, Pk)

        # Align raw normalized tokens per head (no mixing matrix distortion -> exact 0 residual on match!)
        k_raw_h = self._split_heads(k_n)
        aligned_k = self._merge_heads(attn @ k_raw_h)  # (B, Pq, d)
        ctx = self.xo(self._merge_heads(attn @ vh))
        return attn, aligned_k, ctx

    def _refine_delta(self, delta: Tensor, self_bias: Tensor) -> Tensor:
        dn = self.delta_norm(delta)
        B, P, _ = dn.shape
        qkv = self.delta_qkv(dn).reshape(B, P, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        dq, dk, dv = _l2_norm(qkv[0]), _l2_norm(qkv[1]), qkv[2]
        scale = self.delta_log_scale.clamp(0.0, math.log(32.0)).exp().reshape(1, self.num_heads, 1, 1)
        attn = ((dq @ dk.transpose(-1, -2)) * scale + self_bias).softmax(axis=-1)
        d_ctx = self.delta_out(self._merge_heads(attn @ dv))
        delta = delta + self.delta_gate_attn * d_ctx

        df = self.delta_ffn_norm(delta)
        delta = delta + self.delta_gate_ffn * self.delta_ffn_fc2(self.delta_ffn_fc1(df).gelu())
        return delta

    def __call__(
        self,
        q: Tensor,
        c: Tensor,
        delta_q: Tensor,
        delta_c: Tensor,
        bias_q2c: Tensor,
        bias_c2q: Tensor,
        self_bias_q: Tensor,
        self_bias_c: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        q_n = self.norm_x(q)
        c_n = self.norm_x(c)

        attn_q2c, aligned_c_for_q, ctx_q = self._cross_attend_one_way(q_n, c_n, bias_q2c)
        attn_c2q, aligned_q_for_c, ctx_c = self._cross_attend_one_way(c_n, q_n, bias_c2q)

        # Explicit signed, magnitude (Charbonnier |.|), and multiplicative alignment residuals
        diff_q = q_n - aligned_c_for_q
        abs_q = _charbonnier_abs(diff_q)
        prod_q = q_n * aligned_c_for_q
        res_feat_q = self.res_norm(self.res_fc1(diff_q.cat(abs_q, prod_q, dim=-1)).gelu())
        raw_energy_q = abs_q.mean(axis=-1)  # (B, Pq), strictly >= 0

        diff_c = c_n - aligned_q_for_c
        abs_c = _charbonnier_abs(diff_c)
        prod_c = c_n * aligned_q_for_c
        res_feat_c = self.res_norm(self.res_fc1(diff_c.cat(abs_c, prod_c, dim=-1)).gelu())
        raw_energy_c = abs_c.mean(axis=-1)  # (B, Pc), strictly >= 0

        # Refine residual difference tokens via relative-position self-attention + FFN
        delta_q_next = self._refine_delta(delta_q + self.res_gate * res_feat_q, self_bias_q)
        delta_c_next = self._refine_delta(delta_c + self.res_gate * res_feat_c, self_bias_c)

        # Iterative state update for next alignment loop
        q_next = q + self.gate_x * ctx_q
        q_next = q_next + self.state_gate_ffn * self.state_ffn_fc2(
            self.state_ffn_fc1(self.state_ffn_norm(q_next)).gelu()
        )
        c_next = c + self.gate_x * ctx_c
        c_next = c_next + self.state_gate_ffn * self.state_ffn_fc2(
            self.state_ffn_fc1(self.state_ffn_norm(c_next)).gelu()
        )

        return (
            q_next,
            c_next,
            delta_q_next,
            delta_c_next,
            raw_energy_q,
            raw_energy_c,
            attn_q2c,
            attn_c2q,
        )


# ---------------------------------------------------------------------------
# 3. Pairwise Score, Discrepancy Map & Calibrated Uncertainty Head
# ---------------------------------------------------------------------------
class PairScoreHead:
    """Outputs pairwise match logit, per-token discrepancy map, uncertainty, and margin_ready."""

    def __init__(self, d_model: int = 64, hidden_dim: int = 64):
        self.d_model = d_model

        # Per-token discrepancy residual head (small initial weight -> immediate non-zero grads
        # across all upstream layers while keeping raw alignment energy dominant at init!)
        self.disc_mlp_fc1 = nn.Linear(d_model, d_model)
        self.disc_mlp_fc2 = nn.Linear(d_model, 1)
        self.disc_mlp_fc2.weight = (self.disc_mlp_fc2.weight.detach() * 0.05).contiguous()
        self.disc_mlp_fc2.weight.requires_grad = True
        self.disc_mlp_fc2.bias = Tensor([-2.5], dtype=dtypes.float32)

        self.raw_energy_scale = Tensor([_softplus_inv(2.0)], dtype=dtypes.float32)
        self.learned_disc_scale = Tensor([_softplus_inv(0.5)], dtype=dtypes.float32)

        # Pair summary: delta_mean(d) + delta_max(d) + state_sim(d) + 5 scalars
        pair_in = d_model * 3 + 5
        self.score_norm = LayerNorm1d(pair_in)
        self.score_mlp_fc1 = nn.Linear(pair_in, hidden_dim)
        self.score_mlp_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.score_mlp_out = nn.Linear(hidden_dim // 2, 1)
        self.score_mlp_out.weight = (self.score_mlp_out.weight.detach() * 0.05).contiguous()
        self.score_mlp_out.weight.requires_grad = True
        self.score_mlp_out.bias = Tensor.zeros(1)

        # Explicit inductive-bias scoring anchors (learnable positive magnitudes)
        self.w_disc_mean = Tensor([_softplus_inv(1.5)], dtype=dtypes.float32)
        self.w_disc_max = Tensor([_softplus_inv(2.5)], dtype=dtypes.float32)
        self.w_match_cos = Tensor([_softplus_inv(1.5)], dtype=dtypes.float32)
        self.score_bias = Tensor.zeros(1)

        # Calibrated uncertainty (sigma) + margin_ready confidence in (0, 1)
        self.unc_mlp_fc1 = nn.Linear(pair_in + 1, hidden_dim // 2)
        self.unc_mlp_fc2 = nn.Linear(hidden_dim // 2, 2)

    def __call__(
        self,
        q_state: Tensor,
        c_state: Tensor,
        delta_q: Tensor,
        delta_c: Tensor,
        raw_energy_q: Tensor,
        raw_energy_c: Tensor,
        attn_q2c: Tensor,
    ) -> Dict[str, Tensor]:
        raw_w = self.raw_energy_scale.softplus()
        lrn_w = self.learned_disc_scale.softplus()

        disc_q = raw_w * raw_energy_q + lrn_w * self.disc_mlp_fc2(
            self.disc_mlp_fc1(delta_q).gelu()
        ).squeeze(-1).softplus()
        disc_c = raw_w * raw_energy_c + lrn_w * self.disc_mlp_fc2(
            self.disc_mlp_fc1(delta_c).gelu()
        ).squeeze(-1).softplus()

        if disc_q.shape[1] == disc_c.shape[1]:
            disc_map = 0.5 * (disc_q + disc_c)
        else:
            disc_map = disc_q

        # Symmetric pooled summary across both directions
        delta_mean = 0.5 * (delta_q.mean(axis=1) + delta_c.mean(axis=1))
        delta_max = 0.5 * (delta_q.max(axis=1) + delta_c.max(axis=1))
        q_pool = _l2_norm(q_state.mean(axis=1))
        c_pool = _l2_norm(c_state.mean(axis=1))
        state_sim = q_pool * c_pool  # (B, d), symmetric
        global_cos = state_sim.sum(axis=-1, keepdim=True)  # (B, 1)

        disc_mean_q = disc_q.mean(axis=-1, keepdim=True)
        disc_mean_c = disc_c.mean(axis=-1, keepdim=True)
        disc_mean = 0.5 * (disc_mean_q + disc_mean_c)
        disc_max = 0.5 * (disc_q.max(axis=-1, keepdim=True) + disc_c.max(axis=-1, keepdim=True))
        # Soft-max (LSE) captures coherent localized spikes smoothly
        disc_lse = 0.5 * (
            (disc_q * 4.0).logsumexp(axis=-1, keepdim=True) * 0.25
            + (disc_c * 4.0).logsumexp(axis=-1, keepdim=True) * 0.25
        )
        attn_entropy = -(
            attn_q2c * attn_q2c.clamp(1e-6, 1.0).log()
        ).sum(axis=-1).mean(axis=(1, 2)).reshape(-1, 1)

        pair_feat = self.score_norm(
            delta_mean.cat(
                delta_max,
                state_sim,
                global_cos,
                disc_mean,
                disc_max,
                disc_lse,
                attn_entropy,
                dim=-1,
            )
        )

        mlp_logit = self.score_mlp_out(
            self.score_mlp_fc2(self.score_mlp_fc1(pair_feat).gelu()).gelu()
        ).squeeze(-1)
        anchor_logit = (
            self.w_match_cos.softplus() * global_cos.squeeze(-1)
            - self.w_disc_mean.softplus() * disc_mean.squeeze(-1)
            - self.w_disc_max.softplus() * disc_max.squeeze(-1)
            + self.score_bias
        )
        logit = anchor_logit + mlp_logit

        unc_in = pair_feat.cat(logit.reshape(-1, 1), dim=-1)
        unc_out = self.unc_mlp_fc2(self.unc_mlp_fc1(unc_in).gelu())
        uncertainty = unc_out[:, 0].softplus() + 1e-3
        margin_ready = unc_out[:, 1].sigmoid()

        return {
            "logit": logit,
            "uncertainty": uncertainty,
            "margin_ready": margin_ready,
            "discrepancy_map": disc_map,
            "discrepancy_q": disc_q,
            "discrepancy_c": disc_c,
        }


# ---------------------------------------------------------------------------
# 4. Complete EpiCrossReranker Model + Multi-Exemplar Set-Pooling Wrapper
# ---------------------------------------------------------------------------
class EpiCrossReranker:
    """Bidirectional Token-Level Looped Cross-Attention Stage-2 Reranker (<1.2M params)."""

    def __init__(
        self,
        in_dim: int = 192,
        d_model: int = 64,
        num_heads: int = 4,
        num_loops: int = 3,
        ffn_dim: int = 128,
        rel_hidden: int = 32,
        head_hidden: int = 64,
        target_grid: Optional[Tuple[int, int]] = None,
        out_tokens: Optional[int] = None,
        use_abs_pos: bool = True,
        init_scale: float = 0.2,
    ):
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        self.in_dim = in_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_loops = num_loops
        self.ffn_dim = ffn_dim
        self.rel_hidden = rel_hidden

        self.projector = TokenProjector(
            in_dim=in_dim,
            d_model=d_model,
            target_grid=target_grid,
            out_tokens=out_tokens,
            use_abs_pos=use_abs_pos,
        )
        self.rel_bias = RelPosBias2D(num_heads=num_heads, hidden_dim=rel_hidden)
        self.block = CrossAlignBlock(
            d_model=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            rel_hidden=rel_hidden,
            init_scale=init_scale,
        )
        self.head = PairScoreHead(d_model=d_model, hidden_dim=head_hidden)

        # Learned multi-exemplar attention-pooling weights (used by score_headword_candidates)
        self.exemplar_logit_scale = Tensor([_softplus_inv(1.0)], dtype=dtypes.float32)
        self.exemplar_ready_weight = Tensor([0.5], dtype=dtypes.float32)

    def precompute_tokens(
        self, feat: Tensor, coords: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Project encoder features once into compact `(tokens, coords)` for caching/reuse."""
        return self.projector(feat, coords=coords)

    def _run_token_pairs(
        self,
        q_tok: Tensor,
        c_tok: Tensor,
        q_coords: Tensor,
        c_coords: Tensor,
        num_loops: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> Dict[str, Any]:
        loops = self.num_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        B, Pq, D = q_tok.shape
        Pc = c_tok.shape[1]

        # Precompute 2D relative displacement biases once (reused across all R loops!)
        # .contiguous() breaks redundant AST duplication across R loops in tinygrad 0.14.
        bias_q2c = self.rel_bias(q_coords, c_coords).contiguous()
        bias_c2q = self.rel_bias(c_coords, q_coords).contiguous()
        self_bias_q = self.block.delta_rel_bias(q_coords, q_coords).contiguous()
        self_bias_c = self.block.delta_rel_bias(c_coords, c_coords).contiguous()

        q_state = q_tok
        c_state = c_tok
        delta_q = Tensor.zeros(B, Pq, D, dtype=q_tok.dtype)
        delta_c = Tensor.zeros(B, Pc, D, dtype=c_tok.dtype)

        per_loop_logits: List[Tensor] = []
        raw_energy_q = Tensor.zeros(B, Pq, dtype=q_tok.dtype)
        raw_energy_c = Tensor.zeros(B, Pc, dtype=c_tok.dtype)
        attn_q2c = Tensor.zeros(B, self.num_heads, Pq, Pc, dtype=q_tok.dtype)
        attn_c2q = Tensor.zeros(B, self.num_heads, Pc, Pq, dtype=c_tok.dtype)

        for r in range(loops):
            (
                q_state,
                c_state,
                delta_q,
                delta_c,
                raw_energy_q,
                raw_energy_c,
                attn_q2c,
                attn_c2q,
            ) = self.block(
                q_state,
                c_state,
                delta_q,
                delta_c,
                bias_q2c,
                bias_c2q,
                self_bias_q,
                self_bias_c,
            )
            # Materialize loop boundary views cleanly to prevent exponential AST blowup for R>1
            if r < loops - 1:
                q_state = q_state.contiguous()
                c_state = c_state.contiguous()
                delta_q = delta_q.contiguous()
                delta_c = delta_c.contiguous()
            if return_trajectory and r < loops - 1:
                step_out = self.head(
                    q_state, c_state, delta_q, delta_c, raw_energy_q, raw_energy_c, attn_q2c
                )
                per_loop_logits.append(step_out["logit"])

        out = self.head(
            q_state, c_state, delta_q, delta_c, raw_energy_q, raw_energy_c, attn_q2c
        )
        out["attn_q2c"] = attn_q2c
        out["attn_c2q"] = attn_c2q
        if return_trajectory:
            per_loop_logits.append(out["logit"])
            out["per_loop_logits"] = per_loop_logits
        return out

    def __call__(
        self,
        q_feat: Tensor,
        c_feat: Tensor,
        q_coords: Optional[Tensor] = None,
        c_coords: Optional[Tensor] = None,
        num_loops: Optional[int] = None,
        already_projected: bool = False,
        return_trajectory: bool = False,
    ) -> Dict[str, Any]:
        """Score a batch of `(query, candidate)` pairs.

        Inputs can be 4D feature maps `(B, C, H, W)` or 3D token sequences `(B, P, D)`.
        Set `already_projected=True` when passing precomputed `(B, P, d_model)` tokens.
        """
        if already_projected:
            q_tok = q_feat
            c_tok = c_feat
            if q_coords is None:
                q_coords = _infer_coords_for_seq(q_tok.shape[0], q_tok.shape[1])
            if c_coords is None:
                c_coords = _infer_coords_for_seq(c_tok.shape[0], c_tok.shape[1])
        else:
            q_tok, q_coords = self.projector(q_feat, coords=q_coords)
            c_tok, c_coords = self.projector(c_feat, coords=c_coords)

        return self._run_token_pairs(
            q_tok,
            c_tok,
            q_coords,
            c_coords,
            num_loops=num_loops,
            return_trajectory=return_trajectory,
        )

    def _tile_query_to_flat(
        self, q_tok: Tensor, q_coords: Tensor, repeat: int
    ) -> Tuple[Tensor, Tensor]:
        B, Pq, D = q_tok.shape
        q_rep = q_tok.reshape(B, 1, Pq, D).expand(B, repeat, Pq, D).reshape(B * repeat, Pq, D)
        qc_rep = q_coords.reshape(B, 1, Pq, 2).expand(B, repeat, Pq, 2).reshape(B * repeat, Pq, 2)
        return q_rep, qc_rep

    def score_candidates(
        self,
        q_feat: Tensor,
        c_feats: Tensor,
        q_coords: Optional[Tensor] = None,
        c_coords: Optional[Tensor] = None,
        num_loops: Optional[int] = None,
        already_projected: bool = False,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, Tensor]:
        """Fast batched `(Q, topK)` reranking helper (encodes each query only ONCE!).

        Args:
            q_feat: `(B, C, H, W)` or `(B, Pq, D)` query representations.
            c_feats: `(B, K, C, H, W)` or `(B, K, Pc, D)` candidate representations.
            chunk_size: Optional max candidate slice per forward call (low-VRAM inference).
        Returns:
            Dict with `logit`, `uncertainty`, `margin_ready` of shape `(B, K)` and
            `discrepancy_map` of shape `(B, K, P)`.
        """
        B = c_feats.shape[0]
        K = c_feats.shape[1]
        c_flat = c_feats.reshape(B * K, *c_feats.shape[2:])
        cc_flat = None if c_coords is None else c_coords.reshape(B * K, *c_coords.shape[2:])

        if already_projected:
            q_tok = q_feat
            qc = _infer_coords_for_seq(B, q_tok.shape[1]) if q_coords is None else q_coords
            c_tok = c_flat
            cc = _infer_coords_for_seq(B * K, c_tok.shape[1]) if cc_flat is None else cc_flat
        else:
            q_tok, qc = self.projector(q_feat, coords=q_coords)
            c_tok, cc = self.projector(c_flat, coords=cc_flat)

        Pq, D = q_tok.shape[1], q_tok.shape[2]
        Pc = c_tok.shape[1]
        c_tok_bk = c_tok.reshape(B, K, Pc, D)
        cc_bk = cc.reshape(B, K, Pc, 2)

        if chunk_size is None or chunk_size >= K:
            q_rep, qc_rep = self._tile_query_to_flat(q_tok, qc, K)
            out = self._run_token_pairs(
                q_rep, c_tok, qc_rep, cc, num_loops=num_loops, return_trajectory=False
            )
            P_out = out["discrepancy_map"].shape[1]
            return {
                "logit": out["logit"].reshape(B, K),
                "uncertainty": out["uncertainty"].reshape(B, K),
                "margin_ready": out["margin_ready"].reshape(B, K),
                "discrepancy_map": out["discrepancy_map"].reshape(B, K, P_out),
            }

        logits, uncs, readies, discs = [], [], [], []
        for s in range(0, K, chunk_size):
            e = min(K, s + chunk_size)
            ck = e - s
            q_rep, qc_rep = self._tile_query_to_flat(q_tok, qc, ck)
            c_slice = c_tok_bk[:, s:e].reshape(B * ck, Pc, D)
            cc_slice = cc_bk[:, s:e].reshape(B * ck, Pc, 2)
            out = self._run_token_pairs(
                q_rep, c_slice, qc_rep, cc_slice, num_loops=num_loops, return_trajectory=False
            )
            P_out = out["discrepancy_map"].shape[1]
            logits.append(out["logit"].reshape(B, ck))
            uncs.append(out["uncertainty"].reshape(B, ck))
            readies.append(out["margin_ready"].reshape(B, ck))
            discs.append(out["discrepancy_map"].reshape(B, ck, P_out))

        return {
            "logit": logits[0].cat(*logits[1:], dim=1) if len(logits) > 1 else logits[0],
            "uncertainty": uncs[0].cat(*uncs[1:], dim=1) if len(uncs) > 1 else uncs[0],
            "margin_ready": readies[0].cat(*readies[1:], dim=1) if len(readies) > 1 else readies[0],
            "discrepancy_map": discs[0].cat(*discs[1:], dim=1) if len(discs) > 1 else discs[0],
        }

    def score_headword_candidates(
        self,
        q_feat: Tensor,
        cand_feats: Tensor,
        cand_mask: Optional[Tensor] = None,
        q_coords: Optional[Tensor] = None,
        cand_coords: Optional[Tensor] = None,
        cand_book_ids: Optional[Tensor] = None,
        pool_mode: str = "attn",
        lse_temp: float = 1.0,
        num_loops: Optional[int] = None,
        already_projected: bool = False,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, Tensor]:
        """Multi-exemplar headword scoring with distinct-book set pooling.

        Args:
            q_feat: `(B, C, H, W)` or `(B, Pq, D)`.
            cand_feats: `(B, C_hw, E, ...)` up to `E` exemplars per candidate headword.
            cand_mask: Optional `(B, C_hw, E)` bool/float mask (`1`/True = valid exemplar).
            cand_book_ids: Optional `(B, C_hw, E)` integer book IDs. When provided,
                duplicate exemplars from the same book are downweighted by `1/dup_count`
                (FairEB-style distinct-book balancing, zero loops!).
            pool_mode: `'attn'` (learned logit+margin_ready attention), `'lse'` (smooth
                LogSumExp max), `'max'` (FairEB max), or `'mean'`.
        """
        if pool_mode not in ("attn", "lse", "max", "mean"):
            raise ValueError(f"Unknown pool_mode: {pool_mode!r}")

        B, C_hw, E = cand_feats.shape[0], cand_feats.shape[1], cand_feats.shape[2]
        flat_feats = cand_feats.reshape(B, C_hw * E, *cand_feats.shape[3:])
        flat_coords = None if cand_coords is None else cand_coords.reshape(B, C_hw * E, *cand_coords.shape[3:])

        pair_out = self.score_candidates(
            q_feat,
            flat_feats,
            q_coords=q_coords,
            c_coords=flat_coords,
            num_loops=num_loops,
            already_projected=already_projected,
            chunk_size=chunk_size,
        )
        ex_logit = pair_out["logit"].reshape(B, C_hw, E)
        ex_unc = pair_out["uncertainty"].reshape(B, C_hw, E)
        ex_ready = pair_out["margin_ready"].reshape(B, C_hw, E)
        P_out = pair_out["discrepancy_map"].shape[-1]
        ex_disc = pair_out["discrepancy_map"].reshape(B, C_hw, E, P_out)

        if cand_mask is None:
            valid = Tensor.ones(B, C_hw, E, dtype=dtypes.bool)
        else:
            valid = cand_mask.cast(dtypes.bool) if cand_mask.dtype != dtypes.bool else cand_mask
        valid_f = valid.cast(dtypes.float32)

        # FairEB-style distinct-book weighting: duplicate books split weight 1/dup_count
        if cand_book_ids is not None:
            same_book = cand_book_ids.reshape(B, C_hw, E, 1) == cand_book_ids.reshape(B, C_hw, 1, E)
            valid_pair = valid.reshape(B, C_hw, E, 1) & valid.reshape(B, C_hw, 1, E)
            dup_count = (same_book & valid_pair).cast(dtypes.float32).sum(axis=-1).clamp(1.0, float(E))
            book_w = 1.0 / dup_count
            log_book_w = -dup_count.log()
        else:
            book_w = Tensor.ones(B, C_hw, E, dtype=dtypes.float32)
            log_book_w = Tensor.zeros(B, C_hw, E, dtype=dtypes.float32)

        if pool_mode == "attn":
            attn_score = (
                self.exemplar_logit_scale.softplus() * ex_logit
                + self.exemplar_ready_weight * ex_ready
                + log_book_w
            )
            masked_score = valid.where(attn_score, -1e4)
            weights = masked_score.softmax(axis=-1) * valid_f
            weights = weights / weights.sum(axis=-1, keepdim=True).clamp(1e-6, 1e6)
            pooled_logit = (weights * ex_logit).sum(axis=-1)
        elif pool_mode == "lse":
            tau = max(float(lse_temp), 1e-3)
            scaled = valid.where((ex_logit + tau * log_book_w) / tau, -1e4)
            pooled_logit = scaled.logsumexp(axis=-1) * tau
            weights = scaled.softmax(axis=-1) * valid_f
            weights = weights / weights.sum(axis=-1, keepdim=True).clamp(1e-6, 1e6)
        elif pool_mode == "max":
            masked_l = valid.where(ex_logit, -1e4)
            pooled_logit = masked_l.max(axis=-1)
            is_best = (masked_l == pooled_logit.reshape(B, C_hw, 1)) & valid
            w_raw = is_best.cast(dtypes.float32) * book_w
            weights = w_raw / w_raw.sum(axis=-1, keepdim=True).clamp(1e-6, 1e6)
        else:  # "mean"
            w_raw = valid_f * book_w
            weights = w_raw / w_raw.sum(axis=-1, keepdim=True).clamp(1e-6, 1e6)
            pooled_logit = (weights * ex_logit).sum(axis=-1)

        pooled_unc = (weights * ex_unc).sum(axis=-1)
        pooled_ready = (weights * ex_ready).sum(axis=-1)
        pooled_disc = (weights.reshape(B, C_hw, E, 1) * ex_disc).sum(axis=2)

        return {
            "logit": pooled_logit,
            "uncertainty": pooled_unc,
            "margin_ready": pooled_ready,
            "discrepancy_map": pooled_disc,
            "exemplar_logits": ex_logit,
            "exemplar_weights": weights,
        }

    def param_count(self) -> int:
        from tinygrad.nn.state import get_parameters

        return sum(p.numel() for p in get_parameters(self))

    def param_breakdown(self) -> Dict[str, int]:
        from tinygrad.nn.state import get_parameters

        def _cnt(obj: Any) -> int:
            return sum(p.numel() for p in get_parameters(obj)) if obj is not None else 0

        bd = {
            "projector": _cnt(self.projector),
            "rel_bias": _cnt(self.rel_bias),
            "cross_align_block": _cnt(self.block),
            "score_head": _cnt(self.head),
            "exemplar_pool": _cnt(self.exemplar_logit_scale) + _cnt(self.exemplar_ready_weight),
        }
        bd["total"] = self.param_count()
        return bd


# ---------------------------------------------------------------------------
# 5. Listwise & Symmetric Hard-Negative Reranking Losses
# ---------------------------------------------------------------------------
def listwise_rerank_loss(
    logits: Tensor,
    targets: Tensor,
    stage1_scores: Optional[Tensor] = None,
    stage1_weight: float = 0.0,
    temp: float = 1.0,
    margin: float = 0.25,
    w_margin: float = 0.25,
    uncertainty: Optional[Tensor] = None,
    w_unc: float = 0.05,
    label_smoothing: float = 0.0,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Listwise softmax + hardest-negative margin loss for Stage-2 reranking.

    Args:
        logits: `(B, K)` reranker logits over top-K Stage-1 candidates.
        targets: Either `(B,)` int32 positive candidate index in `[0, K)` OR
            `(B, K)` multi-positive mask (float/bool).
        stage1_scores: Optional `(B, K)` Stage-1 cosine/CSLS scores fused as
            `logits + stage1_weight * stage1_scores`.
        margin: Margin subtracted from positives inside softmax and enforced
            against the *hardest* negative per query (`w_margin`).
        uncertainty: Optional `(B, K)` predicted sigma; regularized to grow when
            reranker margin probability is poor (heteroscedastic calibration).
    """
    B, K = logits.shape
    scores = logits if (stage1_scores is None or stage1_weight == 0.0) else (
        logits + float(stage1_weight) * stage1_scores
    )
    tau = max(float(temp), 1e-4)

    if targets.ndim == 1:
        pos_mask = targets.one_hot(K).cast(dtypes.bool)
        is_single_pos = True
    elif targets.ndim == 2:
        pos_mask = targets.cast(dtypes.bool) if targets.dtype != dtypes.bool else targets
        is_single_pos = False
    else:
        raise ValueError(f"targets must be 1D (B,) or 2D (B, K), got shape {targets.shape}")

    pos_f = pos_mask.cast(dtypes.float32)
    neg_mask = ~pos_mask

    # Listwise softmax cross-entropy with optional positive margin
    adj_scores = (pos_mask.where(scores - float(margin), scores)) / tau
    if is_single_pos:
        l_list = adj_scores.sparse_categorical_crossentropy(
            targets, label_smoothing=label_smoothing
        )
    else:
        log_p = adj_scores.log_softmax(axis=-1)
        pos_cnt = pos_f.sum(axis=-1).clamp(1.0, float(K))
        l_list = (-(pos_f * log_p).sum(axis=-1) / pos_cnt).mean()

    total = l_list
    parts: Dict[str, Tensor] = {"listwise": l_list}

    # Direct hardest-negative pairwise hinge/softplus (attacks rank 2-5 near-misses!)
    if w_margin > 0.0 and K > 1:
        min_pos = pos_mask.where(scores, 1e4).min(axis=-1)
        max_neg = neg_mask.where(scores, -1e4).max(axis=-1)
        has_both = (pos_f.sum(axis=-1) > 0.0) & (neg_mask.cast(dtypes.float32).sum(axis=-1) > 0.0)
        per_q = (float(margin) - (min_pos - max_neg)).softplus()
        hb_f = has_both.cast(dtypes.float32)
        l_margin = (per_q * hb_f).sum() / hb_f.sum().clamp(1.0, float(B))
        total = total + float(w_margin) * l_margin
        parts["hard_neg_margin"] = l_margin

    # Optional uncertainty calibration (beta-NLL style on listwise probability error)
    if uncertainty is not None and w_unc > 0.0:
        probs = (scores / tau).softmax(axis=-1).detach()
        # Target uncertainty is higher on misranked/ambiguous queries, low on confident hits
        err = (pos_f - probs).abs().clamp(1e-3, 1.0)
        sig = uncertainty.clamp(1e-3, 1e2)
        l_unc = (0.5 * (err.square() / sig.square()) + sig.log()).mean()
        total = total + float(w_unc) * l_unc
        parts["uncertainty_nll"] = l_unc

    parts["total"] = total
    return total, parts


def symmetric_rerank_loss(
    logits_qc: Tensor,
    logits_cq: Tensor,
    targets: Tensor,
    stage1_scores: Optional[Tensor] = None,
    stage1_weight: float = 0.0,
    temp: float = 1.0,
    margin: float = 0.25,
    w_margin: float = 0.25,
    w_sym: float = 0.10,
    uncertainty_qc: Optional[Tensor] = None,
    uncertainty_cq: Optional[Tensor] = None,
    w_unc: float = 0.05,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Bidirectional symmetric listwise loss enforcing `score(q, c) == score(c, q)`."""
    l_qc, p_qc = listwise_rerank_loss(
        logits_qc,
        targets,
        stage1_scores=stage1_scores,
        stage1_weight=stage1_weight,
        temp=temp,
        margin=margin,
        w_margin=w_margin,
        uncertainty=uncertainty_qc,
        w_unc=w_unc,
    )
    l_cq, p_cq = listwise_rerank_loss(
        logits_cq,
        targets,
        stage1_scores=stage1_scores,
        stage1_weight=stage1_weight,
        temp=temp,
        margin=margin,
        w_margin=w_margin,
        uncertainty=uncertainty_cq,
        w_unc=w_unc,
    )
    l_sym = (logits_qc - logits_cq).square().mean()
    total = 0.5 * (l_qc + l_cq) + float(w_sym) * l_sym
    parts = {
        "qc": l_qc,
        "cq": l_cq,
        "sym_mse": l_sym,
        "total": total,
    }
    if "hard_neg_margin" in p_qc and "hard_neg_margin" in p_cq:
        parts["hard_neg_margin"] = 0.5 * (p_qc["hard_neg_margin"] + p_cq["hard_neg_margin"])
    return total, parts
