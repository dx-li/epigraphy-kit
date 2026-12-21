"""Epigraphy-native metric-learning & retrieval losses in tinygrad 0.14.

All losses in this module obey strict tinygrad runtime constraints:
  - Pure tensor ops only: ZERO ``.numpy()`` / CPU sync calls inside the forward
    or loss graph, so every loss is safe inside ``@TinyJit`` on CUDA and Metal.
  - Numerically guarded against identical, orthogonal, zero, or collapsed inputs
    (safe norms, clamped arcosh/log/sqrt, log-domain Sinkhorn, stable softplus).

Included losses:
  1. ``ProxyAnchorLoss`` — Multi-Proxy (``K=2..4``) sub-center Proxy-Anchor with
     long-tail class-frequency dynamic margin to eliminate gradient starvation on
     rare single-book headwords.
  2. ``MultiSimilarityHardLoss`` — Vectorized Wang et al. Multi-Similarity loss
     with detached relative-similarity hard-pair mining and optional alias-group
     masking to resolve rank 2–5 visual near-misses.
  3. ``SinkhornSetMatchLoss`` — Differentiable log-domain entropic Sinkhorn
     optimal-transport loss for multi-part token sets ``(B, M, D)`` (e.g.
     ``EpiColBERT`` / ``EpiTopoGNN`` radical-to-radical matching).
  4. ``HierarchicalRadiusLoss`` — Multi-radius prototype margin loss supporting
     ``poincare`` (Poincaré ball), ``lorentz`` (hyperboloid inner product), and
     ``cosine`` geometries, with optional target-radius regularization mapping
     embedding norm to script-evolution generality.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from tinygrad import Tensor, dtypes


# ---------------------------------------------------------------------------
# Numerically safe tensor primitives (zero CPU sync, CUDA/Metal float32 safe)
# ---------------------------------------------------------------------------

def safe_l2_norm(x: Tensor, axis: int = -1, eps: float = 1e-8) -> Tensor:
    """L2-normalize ``x`` along ``axis`` without NaN gradients on zero vectors."""
    sq_sum = (x * x).sum(axis=axis, keepdim=True)
    denom = sq_sum.clamp(eps * eps, 1e12).sqrt()
    return x / denom


def safe_norm(x: Tensor, axis: int = -1, keepdim: bool = True, eps: float = 1e-6) -> Tensor:
    """Euclidean norm with clamped radicand for finite gradients at zero."""
    return (x * x).sum(axis=axis, keepdim=keepdim).clamp(eps * eps, 1e12).sqrt()


def stable_softplus(x: Tensor) -> Tensor:
    """Compute ``log(1 + exp(x))`` without float32 overflow or NaN."""
    return x.relu() + (1.0 + (-x.abs()).exp()).log()


def safe_arcosh(z: Tensor, eps: float = 1e-6, max_val: float = 1e6) -> Tensor:
    """Compute ``arcosh(z)`` for ``z >= 1`` with bounded derivative at ``z -> 1+``."""
    zc = z.clamp(1.0 + eps, max_val)
    return (zc + (zc * zc - 1.0).clamp(eps * eps, 1e12).sqrt()).log()


def compute_long_tail_margins(
    class_counts: Union[Sequence[float], np.ndarray],
    m_min: float = 0.05,
    m_max: float = 0.25,
    power: float = 0.25,
) -> Tensor:
    """Compute per-class dynamic margins inversely scaled by class frequency.

    Rare headwords receive larger margins (up to ``m_max``) to counteract
    decision-boundary crowding; frequent headwords receive smaller margins
    (down to ``m_min``):
        ``m_c = clip(m_max * (n_c / n_min)^(-power), m_min, m_max)``
    or linearly normalized in ``n_c^(-power)`` across ``[m_min, m_max]``.
    """
    counts = np.asarray(class_counts, dtype=np.float32)
    counts = np.maximum(counts, 1.0)
    inv_pow = np.power(counts, -float(power))
    lo = float(inv_pow.min())
    hi = float(inv_pow.max())
    if hi - lo < 1e-8:
        margins = np.full_like(counts, 0.5 * (m_min + m_max), dtype=np.float32)
    else:
        normed = (inv_pow - lo) / (hi - lo)
        margins = (m_min + (m_max - m_min) * normed).astype(np.float32)
    return Tensor(margins, dtype=dtypes.float32)


def compute_frequency_target_radii(
    class_counts: Union[Sequence[float], np.ndarray],
    r_min: float = 0.15,
    r_max: float = 0.85,
) -> Tensor:
    """Map class counts to normalized target radii in ``[r_min, r_max]``.

    Frequent canonical forms sit closer to the origin (``r_min``); rare/specific
    variants sit closer to the Poincaré ball boundary (``r_max``).
    """
    counts = np.asarray(class_counts, dtype=np.float32)
    log_c = np.log1p(np.maximum(counts, 0.0))
    lo = float(log_c.min())
    hi = float(log_c.max())
    if hi - lo < 1e-8:
        radii = np.full_like(counts, 0.5 * (r_min + r_max), dtype=np.float32)
    else:
        freq_norm = (log_c - lo) / (hi - lo)
        radii = (r_max - (r_max - r_min) * freq_norm).astype(np.float32)
    return Tensor(radii, dtype=dtypes.float32)


# ---------------------------------------------------------------------------
# 1. ProxyAnchorLoss (Multi-Proxy K=2..4 Sub-Centers + Long-Tail Margin)
# ---------------------------------------------------------------------------

class ProxyAnchorLoss:
    """Multi-proxy sub-center Proxy-Anchor loss with long-tail dynamic margin.

    Weights every class proxy by its hardest in-batch positives and negatives
    via log-sum-exp aggregation, preventing rare-headword gradient starvation
    without requiring huge batch sizes or a memory queue.

    Math (per class ``c`` with class-specific margin ``delta_c``):
      - Multi-proxy similarity:
          ``s_{b,c} = max_{k=1..K} <e_b, w_{c,k}>``  (or smooth LSE over ``K``)
      - Positive term (averaged over active classes ``C+`` in batch):
          ``L+ = (1 / |C+|) * sum_{c in C+} softplus(lse_{b in P_c}(-alpha * (s_{b,c} - delta_c)))``
      - Negative term (averaged over classes with negatives ``C-``):
          ``L- = (1 / |C-|) * sum_{c in C-} softplus(lse_{b in N_c}( alpha * (s_{b,c} + delta_c)))``
      - Total: ``L = L+ + L-``.

    Args:
        num_classes: Number of headword classes ``C``.
        emb_dim: Embedding dimension ``D``.
        num_subcenters: Number of proxies per class ``K`` (recommended ``2..4``).
        margin: Base scalar margin ``delta`` used when ``class_counts`` is None.
        alpha: Scaling factor controlling hardness emphasis (default ``32.0``).
        class_counts: Optional per-class sample counts for dynamic long-tail margins.
        m_min: Minimum dynamic margin for frequent classes.
        m_max: Maximum dynamic margin for rare classes.
        margin_power: Exponent for frequency-to-margin scaling.
        subcenter_agg: ``"max"`` (hard sub-center) or ``"lse"`` (smooth log-sum-exp).
        subcenter_temp: Temperature for ``"lse"`` sub-center aggregation.
    """

    def __init__(
        self,
        num_classes: int,
        emb_dim: int,
        num_subcenters: int = 2,
        margin: float = 0.1,
        alpha: float = 32.0,
        class_counts: Optional[Union[Sequence[float], np.ndarray]] = None,
        m_min: float = 0.05,
        m_max: float = 0.25,
        margin_power: float = 0.25,
        subcenter_agg: str = "max",
        subcenter_temp: float = 0.1,
    ) -> None:
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")
        if emb_dim <= 0:
            raise ValueError(f"emb_dim must be > 0, got {emb_dim}")
        if num_subcenters < 1:
            raise ValueError(f"num_subcenters must be >= 1, got {num_subcenters}")
        if subcenter_agg not in ("max", "lse"):
            raise ValueError(f"subcenter_agg must be 'max' or 'lse', got {subcenter_agg!r}")

        self.num_classes = int(num_classes)
        self.emb_dim = int(emb_dim)
        self.K = int(num_subcenters)
        self.alpha = float(alpha)
        self.subcenter_agg = subcenter_agg
        self.subcenter_temp = float(subcenter_temp)

        # Learnable proxy bank: (C * K, D), initialized with small Gaussian noise
        bound = 1.0 / math.sqrt(self.emb_dim)
        self.proxies = (Tensor.randn(self.num_classes * self.K, self.emb_dim) * bound).contiguous()
        self.proxies.requires_grad = True

        # Non-trainable dynamic margin vector: (1, C)
        if class_counts is not None:
            m = compute_long_tail_margins(
                class_counts, m_min=m_min, m_max=m_max, power=margin_power
            )
            if m.shape != (self.num_classes,):
                raise ValueError(
                    f"class_counts length {m.shape[0]} != num_classes {self.num_classes}"
                )
            self.margins = m.reshape(1, self.num_classes).detach()
        else:
            self.margins = Tensor.full((1, self.num_classes), float(margin), dtype=dtypes.float32)

    def _class_similarities(self, emb_norm: Tensor) -> Tensor:
        """Compute ``(B, C)`` cosine similarities aggregated across ``K`` sub-centers."""
        w = safe_l2_norm(self.proxies, axis=-1)
        cos_all = (emb_norm @ w.T).clamp(-0.99999, 0.99999)
        if self.K == 1:
            return cos_all
        cos_k = cos_all.reshape(emb_norm.shape[0], self.num_classes, self.K)
        if self.subcenter_agg == "max":
            return cos_k.max(axis=2)
        inv_t = 1.0 / max(self.subcenter_temp, 1e-4)
        # Subtract log(K) so LSE stays bounded inside [-1, 1] when all sub-centers tie
        return (cos_k * inv_t).logsumexp(axis=2) * self.subcenter_temp - math.log(self.K) * self.subcenter_temp

    def __call__(
        self,
        emb: Tensor,
        labels: Tensor,
        margin_scale: float = 1.0,
    ) -> Tensor:
        """Compute Proxy-Anchor loss for batch embeddings ``(B, D)`` and labels ``(B,)``."""
        emb_norm = safe_l2_norm(emb, axis=-1)
        cos = self._class_similarities(emb_norm)  # (B, C)

        pos_mask = labels.one_hot(self.num_classes).cast(dtypes.bool)  # (B, C)
        neg_mask = ~pos_mask

        delta = self.margins * float(margin_scale)  # (1, C)

        # Positive term: log(1 + sum_{b in P_c} exp(-alpha * (s_{b,c} - delta_c)))
        pos_scaled = -self.alpha * (cos - delta)
        pos_masked = pos_mask.where(pos_scaled, -1e4)
        pos_lse = pos_masked.logsumexp(axis=0)  # (C,)
        pos_has = (pos_mask.cast(dtypes.float32).sum(axis=0) > 0.0).cast(dtypes.float32)
        pos_per_class = stable_softplus(pos_lse) * pos_has
        pos_loss = pos_per_class.sum() / pos_has.sum().clamp(1.0, 1e9)

        # Negative term: log(1 + sum_{b in N_c} exp(alpha * (s_{b,c} + delta_c)))
        neg_scaled = self.alpha * (cos + delta)
        neg_masked = neg_mask.where(neg_scaled, -1e4)
        neg_lse = neg_masked.logsumexp(axis=0)  # (C,)
        neg_has = (neg_mask.cast(dtypes.float32).sum(axis=0) > 0.0).cast(dtypes.float32)
        neg_per_class = stable_softplus(neg_lse) * neg_has
        neg_loss = neg_per_class.sum() / neg_has.sum().clamp(1.0, 1e9)

        return pos_loss + neg_loss


# ---------------------------------------------------------------------------
# 2. MultiSimilarityHardLoss (self + relative similarity hard-pair mining)
# ---------------------------------------------------------------------------

class MultiSimilarityHardLoss:
    """Vectorized Multi-Similarity loss with relative-similarity hard-pair mining.

    Directly targets visual near-misses (rank 2–5 confusions) by applying steep
    exponential weighting (``alpha``, ``beta``) around threshold ``base``
    (``lambda``) and optionally restricting active pairs to those violating the
    relative-similarity margin ``eps``.

    Pure tensor implementation with zero CPU/numpy synchronization.

    Args:
        alpha: Scale for positive pairs (default ``2.0``).
        beta: Scale for negative pairs (default ``50.0``).
        base: Cosine similarity threshold ``lambda`` (default ``0.5``).
        eps: Relative-similarity mining margin ``epsilon`` (default ``0.1``).
        use_relative_mining: If True, applies detached Wang et al. relative
            mining masks (``S_neg + eps > min S_pos`` and ``S_pos - eps < max S_neg``).
    """

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 50.0,
        base: float = 0.5,
        eps: float = 0.1,
        use_relative_mining: bool = True,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.base = float(base)
        self.eps = float(eps)
        self.use_relative_mining = bool(use_relative_mining)

    def __call__(
        self,
        emb: Tensor,
        labels: Tensor,
        group_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute Multi-Similarity loss for batch ``(B, D)`` and labels ``(B,)``.

        Args:
            emb: Batch embeddings of shape ``(B, D)``.
            labels: Integer class labels of shape ``(B,)``.
            group_ids: Optional alias-group IDs ``(B,)``. Different labels sharing
                an identical bitmap group ID are masked out from negatives so they
                are never pushed apart as false hard negatives.
        """
        B = emb.shape[0]
        e = safe_l2_norm(emb, axis=-1)
        sim = (e @ e.T).clamp(-0.99999, 0.99999)  # (B, B)

        eye = Tensor.eye(B).cast(dtypes.bool)
        lbl_row = labels.reshape(B, 1)
        lbl_col = labels.reshape(1, B)

        pos_mask = (lbl_row == lbl_col) & (~eye)
        neg_mask = (lbl_row != lbl_col) & (~eye)
        if group_ids is not None:
            same_grp = group_ids.reshape(B, 1) == group_ids.reshape(1, B)
            neg_mask = neg_mask & (~same_grp)

        pos_count = pos_mask.cast(dtypes.float32).sum(axis=1)
        neg_count = neg_mask.cast(dtypes.float32).sum(axis=1)
        valid_anchor = ((pos_count > 0.0) & (neg_count > 0.0)).cast(dtypes.float32)

        if self.use_relative_mining:
            sim_det = sim.detach()
            min_pos = pos_mask.where(sim_det, 1e4).min(axis=1, keepdim=True)
            max_neg = neg_mask.where(sim_det, -1e4).max(axis=1, keepdim=True)
            pos_active = pos_mask & (sim_det - self.eps < max_neg)
            neg_active = neg_mask & (sim_det + self.eps > min_pos)
        else:
            pos_active = pos_mask
            neg_active = neg_mask

        # Positive term: (1/alpha) * log(1 + sum_{k in P_i'} exp(-alpha * (S_ik - base)))
        pos_scaled = -self.alpha * (sim - self.base)
        pos_masked = pos_active.where(pos_scaled, -1e4)
        pos_has = (pos_active.cast(dtypes.float32).sum(axis=1) > 0.0).cast(dtypes.float32)
        pos_term = (1.0 / self.alpha) * stable_softplus(pos_masked.logsumexp(axis=1)) * pos_has

        # Negative term: (1/beta) * log(1 + sum_{k in N_i'} exp(beta * (S_ik - base)))
        neg_scaled = self.beta * (sim - self.base)
        neg_masked = neg_active.where(neg_scaled, -1e4)
        neg_has = (neg_active.cast(dtypes.float32).sum(axis=1) > 0.0).cast(dtypes.float32)
        neg_term = (1.0 / self.beta) * stable_softplus(neg_masked.logsumexp(axis=1)) * neg_has

        per_anchor = (pos_term + neg_term) * valid_anchor
        return per_anchor.sum() / valid_anchor.sum().clamp(1.0, 1e9)


# ---------------------------------------------------------------------------
# 3a. SinkhornSetMatchLoss (Entropic Optimal Transport on token sets)
# ---------------------------------------------------------------------------

class SinkhornSetMatchLoss:
    """Differentiable log-domain entropic Sinkhorn OT loss for token sets.

    Given pairs of multi-part embeddings ``q: (B, M, D)`` and ``k: (B, N, D)``
    (e.g. ``EpiColBERT`` radical slots or ``EpiTopoGNN`` stroke nodes), solves
    the entropy-regularized optimal transport problem in log-space so soft
    stroke-to-stroke correspondence is learned end-to-end without raw-pixel
    alignment brittleness or float32 overflow.

    Transport plan ``P`` has shape ``(B, M, N)`` with:
      - Row sums equal to ``1 / M``
      - Column sums equal to ``1 / N``
      - Total mass equal to ``1.0``
    When ``M == N``, ``M * P`` is doubly stochastic (all row/col sums = 1).

    Args:
        eps: Entropic regularization temperature (default ``0.1``).
        n_iters: Number of Sinkhorn-Knopp scaling iterations (default ``15``).
    """

    def __init__(self, eps: float = 0.1, n_iters: int = 15) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}")
        self.eps = float(eps)
        self.n_iters = int(n_iters)

    def cost_and_sim(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """Return ``(cost, sim)`` tensors of shape ``(B, M, N)``."""
        qn = safe_l2_norm(q, axis=-1)
        kn = safe_l2_norm(k, axis=-1)
        sim = (qn @ kn.transpose(-2, -1)).clamp(-0.99999, 0.99999)
        cost = 1.0 - sim
        return cost, sim

    def transport_plan(self, q: Tensor, k: Tensor, cost: Optional[Tensor] = None) -> Tensor:
        """Compute log-domain entropic Sinkhorn transport plan ``P`` of shape ``(B, M, N)``."""
        if cost is None:
            cost, _ = self.cost_and_sim(q, k)
        B, M, N = cost.shape
        log_a = -math.log(float(M))
        log_b = -math.log(float(N))
        log_K = -cost * (1.0 / self.eps)  # (B, M, N)

        u = Tensor.zeros((B, M), dtype=cost.dtype, device=cost.device)
        v = Tensor.zeros((B, N), dtype=cost.dtype, device=cost.device)
        for _ in range(self.n_iters):
            u = log_a - (log_K + v.unsqueeze(1)).logsumexp(axis=2)
            v = log_b - (log_K + u.unsqueeze(2)).logsumexp(axis=1)

        log_P = log_K + u.unsqueeze(2) + v.unsqueeze(1)
        return log_P.exp()

    def pair_cost(self, q: Tensor, k: Tensor) -> Tensor:
        """Return per-pair optimal transport cost of shape ``(B,)`` in ``[0, 2]``."""
        cost, _ = self.cost_and_sim(q, k)
        P = self.transport_plan(q, k, cost=cost)
        return (P * cost).sum(axis=(1, 2))

    def pair_similarity(self, q: Tensor, k: Tensor) -> Tensor:
        """Return per-pair OT similarity ``<P, S>`` of shape ``(B,)`` in ``[-1, 1]``."""
        cost, sim = self.cost_and_sim(q, k)
        P = self.transport_plan(q, k, cost=cost)
        return (P * sim).sum(axis=(1, 2))

    def __call__(self, q: Tensor, k: Tensor) -> Tensor:
        """Mean optimal-transport cost over paired token sets ``(q_i, k_i)``."""
        return self.pair_cost(q, k).mean()


# ---------------------------------------------------------------------------
# 3b. HierarchicalRadiusLoss (Poincaré / Lorentz / Cosine Prototype Margin)
# ---------------------------------------------------------------------------

def poincare_project(x: Tensor, c: float = 1.0, max_norm_eps: float = 1e-3) -> Tensor:
    """Smoothly project Euclidean vectors ``(..., D)`` strictly inside the Poincaré ball."""
    max_r = (1.0 - max_norm_eps) / math.sqrt(c)
    r = safe_norm(x, axis=-1, keepdim=True, eps=1e-6)
    scale = (max_r / r).clamp(0.0, 1.0)
    return x * scale


def poincare_distance(u: Tensor, v: Tensor, c: float = 1.0, eps: float = 1e-5) -> Tensor:
    """Pairwise Poincaré-ball distance matrix ``(B, C)`` between ``u:(B,D)`` and ``v:(C,D)``."""
    u_sq = (u * u).sum(axis=-1, keepdim=True)  # (B, 1)
    v_sq = (v * v).sum(axis=-1, keepdim=True).T  # (1, C)
    diff_sq = (u_sq + v_sq - 2.0 * (u @ v.T)).clamp(0.0, 1e12)  # (B, C)
    denom = ((1.0 - c * u_sq) * (1.0 - c * v_sq)).clamp(eps, 1e12)
    z = 1.0 + 2.0 * c * diff_sq / denom
    return safe_arcosh(z, eps=1e-5) * (1.0 / math.sqrt(c))


def lorentz_distance(u: Tensor, v: Tensor, c: float = 1.0) -> Tensor:
    """Pairwise Lorentzian (hyperboloid) distance matrix ``(B, C)``.

    Lifts Euclidean tangent vectors ``u, v`` onto the upper sheet of the
    hyperboloid ``x_0 = sqrt(1/c + ||x||^2)`` and computes:
        ``d_L(u, v) = (1/sqrt(c)) * arcosh(-c * <u~, v~>_L)``
    where ``<u~, v~>_L = -u_0 * v_0 + u^T v``.
    """
    inv_c = 1.0 / c
    u_0 = (inv_c + (u * u).sum(axis=-1, keepdim=True)).clamp(inv_c, 1e12).sqrt()  # (B, 1)
    v_0 = (inv_c + (v * v).sum(axis=-1, keepdim=True)).clamp(inv_c, 1e12).sqrt().T  # (1, C)
    lorentz_inner = -(u_0 * v_0) + (u @ v.T)  # (B, C), <= -1/c
    return safe_arcosh(-c * lorentz_inner, eps=1e-5) * (1.0 / math.sqrt(c))


class HierarchicalRadiusLoss:
    """Multi-radius prototype margin loss for script-evolution hierarchy.

    Maps embedding radius to generality (e.g., canonical high-frequency forms
    closer to origin, rare/specific variants nearer the boundary) via an
    optional target-radius MSE term, and classifies against learnable prototypes
    using one of three selectable geometries:
      - ``"poincare"``: Poincaré ball distance with smooth ball projection
      - ``"lorentz"``: Hyperboloid model via Lorentzian inner product
      - ``"cosine"``: Pure unit-sphere cosine distance ``1 - cos(u, v)``

    Args:
        num_classes: Number of prototype classes ``C``.
        emb_dim: Embedding dimension ``D``.
        geometry: One of ``"poincare"``, ``"lorentz"``, ``"cosine"``.
        curvature: Positive curvature ``c`` for hyperbolic geometries (default ``1.0``).
        scale: Logit temperature multiplier (default ``8.0``).
        margin: Additive distance margin applied to the target class prototype.
        radius_weight: Weight on the optional target-radius regularization term.
        class_counts: Optional per-class counts to derive default target radii.
    """

    def __init__(
        self,
        num_classes: int,
        emb_dim: int,
        geometry: str = "poincare",
        curvature: float = 1.0,
        scale: float = 8.0,
        margin: float = 0.1,
        radius_weight: float = 0.1,
        class_counts: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> None:
        if geometry not in ("poincare", "lorentz", "cosine"):
            raise ValueError(
                f"geometry must be 'poincare', 'lorentz', or 'cosine', got {geometry!r}"
            )
        if curvature <= 0.0:
            raise ValueError(f"curvature must be > 0, got {curvature}")

        self.num_classes = int(num_classes)
        self.emb_dim = int(emb_dim)
        self.geometry = geometry
        self.c = float(curvature)
        self.scale = float(scale)
        self.margin = float(margin)
        self.radius_weight = float(radius_weight)

        init_scale = 0.2 / math.sqrt(self.emb_dim)
        self.prototypes = (Tensor.randn(self.num_classes, self.emb_dim) * init_scale).contiguous()
        self.prototypes.requires_grad = True

        if class_counts is not None:
            self.target_radii: Optional[Tensor] = compute_frequency_target_radii(class_counts).detach()
        else:
            self.target_radii = None

    def distances(self, emb: Tensor) -> Tensor:
        """Compute ``(B, C)`` distances between embeddings and class prototypes."""
        if self.geometry == "poincare":
            u = poincare_project(emb, c=self.c)
            v = poincare_project(self.prototypes, c=self.c)
            return poincare_distance(u, v, c=self.c)
        if self.geometry == "lorentz":
            return lorentz_distance(emb, self.prototypes, c=self.c)
        # Pure cosine distance
        u = safe_l2_norm(emb, axis=-1)
        v = safe_l2_norm(self.prototypes, axis=-1)
        return 1.0 - (u @ v.T).clamp(-0.99999, 0.99999)

    def __call__(
        self,
        emb: Tensor,
        labels: Tensor,
        target_radii: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute prototype margin CE + optional hierarchical radius loss."""
        dist = self.distances(emb)  # (B, C)
        one_hot = labels.one_hot(self.num_classes).cast(dtypes.bool)
        dist_m = one_hot.where(dist + self.margin, dist)
        logits = -self.scale * dist_m
        ce_loss = logits.sparse_categorical_crossentropy(labels)

        if self.radius_weight <= 0.0:
            return ce_loss

        if target_radii is None and self.target_radii is not None:
            target_radii = self.target_radii.gather(0, labels.cast(dtypes.int32))
        if target_radii is None:
            return ce_loss

        if self.geometry == "poincare":
            u = poincare_project(emb, c=self.c)
            r = safe_norm(u, axis=-1, keepdim=False, eps=1e-6) * math.sqrt(self.c)
        else:
            r = safe_norm(emb, axis=-1, keepdim=False, eps=1e-6)
            # Soft-squashed radius in (0, 1) for Lorentz / cosine modes
            r = r / (1.0 + r)

        reg_loss = ((r - target_radii) ** 2).mean()
        return ce_loss + self.radius_weight * reg_loss


__all__ = [
    "ProxyAnchorLoss",
    "MultiSimilarityHardLoss",
    "SinkhornSetMatchLoss",
    "HierarchicalRadiusLoss",
    "compute_long_tail_margins",
    "compute_frequency_target_radii",
    "poincare_project",
    "poincare_distance",
    "lorentz_distance",
    "safe_l2_norm",
    "safe_norm",
    "stable_softplus",
    "safe_arcosh",
]
