"""EpiCapsuleSlots: Object-Centric Radical Slot-Attention + Pose-Equivariant Part-Whole Capsule Network.

Architectural thesis
--------------------
Rigid rectangular quadrant / 1x3 / IDC spatial masks (e.g. ``EpiIDSComp``) break when
bronze (*jinwen*), Chu bamboo, and Song *Hanjian* glyphs curve, tilt, stretch, or nest
radicals organically. ``EpiCapsuleSlots`` replaces hardcoded masks with iterative
competitive **Slot-Attention** (T=3..5 routing iterations with GRU updates) plus a
**learned background dustbin slot** so border noise, cracks, and rim shadows are routed
away instead of corrupting radical capsules.

For each dynamically segmented radical slot k in 1..K, the network extracts:
  - A radical identity vector ``u_k`` in R^{slot_dim}
  - An explicit continuous 2D spatial pose capsule
    ``p_k = (cx, cy, sx, sy, cos 2*theta, sin 2*theta)``
    computed differentiably from the exact 1st and 2nd central spatial moments of the
    slot's 2D attention mask (zero atan2 singularities; pi-periodic for undirected strokes).

A permutation-equivariant **Pose-Biased Set-Transformer** then reasons over normalized,
translation- and anisotropic-scale-invariant pairwise relational poses (left-of, above,
relative scale, soft containment/nesting, relative tilt) together with radical identities,
followed by a native ``BNNeck1d(emb_dim)`` right before ``l2_norm`` (fixing the 12,896-class
cone collapse identified in #126).

All ops are pure ``tinygrad 0.14`` (CUDA/Metal/CPU/``@TinyJit`` safe, zero ``.numpy()``
calls inside forward or loss graphs).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters

try:
  from training.epinet_models import BNNeck1d, GRN, LayerNorm2d, l2_norm
except ImportError:  # pragma: no cover - direct training/ script import path
  from epinet_models import BNNeck1d, GRN, LayerNorm2d, l2_norm


# ---------------------------------------------------------------------------
# 1. Stride-1 High-Resolution Anisotropic Backbone -> 16x16 (FPN) or 8x8
# ---------------------------------------------------------------------------
class AnisotropicStemBlock:
  """Parallel 3x3 + 1xk + kx1 depthwise convs + LayerNorm2d + GRN FFN.

  Captures elongated horizontal (*heng*), vertical (*shu*), and compact local
  stroke features simultaneously while GRN prevents channel collapse.
  """

  def __init__(self, dim: int, expand: int = 2, k_strip: int = 7):
    pad_s = k_strip // 2
    self.dw_3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
    self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_strip), padding=(0, pad_s), groups=dim)
    self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_strip, 1), padding=(pad_s, 0), groups=dim)
    self.norm = LayerNorm2d(dim)
    self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
    self.grn = GRN(dim * expand)
    self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

  def __call__(self, x: Tensor) -> Tensor:
    r = x
    y = self.dw_3x3(x) + self.dw_h(x) + self.dw_v(x)
    y = self.norm(y)
    y = self.pw1(y).gelu()
    y = self.grn(y)
    y = self.pw2(y)
    return r + y


class _Downsample2d:
  """Stateless LayerNorm2d + stride-2 3x3 Conv2d."""

  def __init__(self, in_c: int, out_c: int):
    self.norm = LayerNorm2d(in_c)
    self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)

  def __call__(self, x: Tensor) -> Tensor:
    return self.conv(self.norm(x))


class AnisotropicCapsuleBackbone:
  """Stride-1 anisotropic glyph stem preserving 1px skeletons -> 16x16 FPN or 8x8 map.

  For 64x64 input:
    stem   : stride-1 3x3 + parallel 1x5 / 5x1 -> (B, dims[0], 64, 64)
    stage0 : AnisotropicStemBlock @ 64x64
    stage1 : downsample -> 32x32, AnisotropicStemBlock x depths[1]
    stage2 : downsample -> 16x16, AnisotropicStemBlock x depths[2]   (skip for FPN)
    stage3 : downsample ->  8x8,  AnisotropicStemBlock x depths[3]   (global context)
    out    : if slot_grid=='16x16', top-down FPN fuse stage3 -> stage2 -> (B, out_dim, 16, 16)
             if slot_grid=='8x8',   project stage3 -> (B, out_dim, 8, 8)
  """

  def __init__(
    self,
    in_ch: int = 6,
    dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
    depths: Tuple[int, int, int, int] = (1, 2, 2, 2),
    expand: int = 2,
    k_strip: int = 7,
    slot_grid: str = "16x16",
    out_dim: int = 128,
  ):
    if slot_grid not in ("16x16", "8x8"):
      raise ValueError(f"slot_grid must be '16x16' or '8x8', got {slot_grid!r}")
    self.slot_grid = slot_grid
    self.out_dim = out_dim
    self.dims = dims

    # Stride-1 anisotropic stem keeps 1-px skeletons intact at full input resolution.
    self.stem_3x3 = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1)
    self.stem_h = nn.Conv2d(in_ch, dims[0], kernel_size=(1, 5), stride=1, padding=(0, 2))
    self.stem_v = nn.Conv2d(in_ch, dims[0], kernel_size=(5, 1), stride=1, padding=(2, 0))
    self.stem_norm = LayerNorm2d(dims[0])

    self.stage0 = [AnisotropicStemBlock(dims[0], expand=expand, k_strip=5) for _ in range(depths[0])]
    self.down1 = _Downsample2d(dims[0], dims[1])
    self.stage1 = [AnisotropicStemBlock(dims[1], expand=expand, k_strip=k_strip) for _ in range(depths[1])]
    self.down2 = _Downsample2d(dims[1], dims[2])
    self.stage2 = [AnisotropicStemBlock(dims[2], expand=expand, k_strip=k_strip) for _ in range(depths[2])]
    self.down3 = _Downsample2d(dims[2], dims[3])
    self.stage3 = [AnisotropicStemBlock(dims[3], expand=expand, k_strip=5) for _ in range(depths[3])]
    self.deep_norm = LayerNorm2d(dims[3])

    if slot_grid == "16x16":
      self.fpn_lat = nn.Conv2d(dims[2], out_dim, kernel_size=1)
      self.fpn_top = nn.Conv2d(dims[3], out_dim, kernel_size=1)
      self.fpn_fuse_dw = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim)
      self.fpn_fuse_pw = nn.Conv2d(out_dim, out_dim, kernel_size=1)
      self.out_norm = LayerNorm2d(out_dim)
    else:
      self.fpn_lat = None
      self.fpn_top = nn.Conv2d(dims[3], out_dim, kernel_size=1)
      self.fpn_fuse_dw = None
      self.fpn_fuse_pw = None
      self.out_norm = LayerNorm2d(out_dim)

  def __call__(self, x: Tensor) -> Tensor:
    h = self.stem_norm(self.stem_3x3(x) + self.stem_h(x) + self.stem_v(x)).gelu()
    for blk in self.stage0:
      h = blk(h)

    h = self.down1(h)
    for blk in self.stage1:
      h = blk(h)

    h = self.down2(h)
    for blk in self.stage2:
      h = blk(h)
    skip_16 = h.contiguous()

    h = self.down3(h)
    for blk in self.stage3:
      h = blk(h)
    deep_8 = self.deep_norm(h).contiguous()

    if self.slot_grid == "16x16":
      # Exact nearest-neighbor 2x upsample via repeat/reshape matches skip_16 shape.
      target_h, target_w = skip_16.shape[2], skip_16.shape[3]
      top = self.fpn_top(deep_8)
      if top.shape[2] * 2 == target_h and top.shape[3] * 2 == target_w:
        b, c, th, tw = top.shape
        top_up = (
          top.reshape(b, c, th, 1, tw, 1)
          .expand(b, c, th, 2, tw, 2)
          .reshape(b, c, target_h, target_w)
        )
      else:
        top_up = top.interpolate((target_h, target_w), mode="nearest")
      fused = self.fpn_lat(skip_16) + top_up
      fused = fused + self.fpn_fuse_pw(self.fpn_fuse_dw(fused).gelu())
      return self.out_norm(fused).contiguous()

    return self.out_norm(self.fpn_top(deep_8)).contiguous()


# ---------------------------------------------------------------------------
# 2. Iterative Competitive Radical Slot-Attention + Background Dustbin Slot
# ---------------------------------------------------------------------------
def _orthogonal_slot_init_np(n_slots: int, dim: int, seed: int = 42, scale: float = 0.5) -> np.ndarray:
  """Deterministic well-separated initial prototypes to break slot symmetry cleanly."""
  rng = np.random.default_rng(seed)
  mat = rng.standard_normal((max(n_slots, dim), max(n_slots, dim))).astype(np.float32)
  q, _ = np.linalg.qr(mat)
  return (q[:n_slots, :dim] * (scale * math.sqrt(dim))).astype(np.float32)


def _spatial_coord_features(h: int, w: int) -> Tensor:
  """(1, H*W, 5) deterministic coord cues [x, 1-x, y, 1-y, r^2] in [0, 1]."""
  ys = (Tensor.arange(h, dtype=dtypes.float32) + 0.5) / float(h)
  xs = (Tensor.arange(w, dtype=dtypes.float32) + 0.5) / float(w)
  yy = ys.reshape(h, 1).expand(h, w)
  xx = xs.reshape(1, w).expand(h, w)
  r2 = ((xx - 0.5).square() + (yy - 0.5).square()) * 2.0  # [0, 1] corners -> 1
  feats = xx.stack(1.0 - xx, yy, 1.0 - yy, r2, dim=-1)  # (H, W, 5)
  return feats.reshape(1, h * w, 5)


class _GRUCell:
  """Pure tinygrad 0.14 GRU cell with fused input/hidden projections."""

  def __init__(self, input_dim: int, hidden_dim: int):
    self.hidden_dim = hidden_dim
    self.w_ih = nn.Linear(input_dim, 3 * hidden_dim, bias=True)
    self.w_hh = nn.Linear(hidden_dim, 3 * hidden_dim, bias=True)

  def __call__(self, x: Tensor, h: Tensor) -> Tensor:
    d = self.hidden_dim
    gi = self.w_ih(x)
    gh = self.w_hh(h)
    i_r, i_z, i_n = gi[:, :d], gi[:, d : 2 * d], gi[:, 2 * d :]
    h_r, h_z, h_n = gh[:, :d], gh[:, d : 2 * d], gh[:, 2 * d :]
    r = (i_r + h_r).sigmoid()
    z = (i_z + h_z).sigmoid()
    n = (i_n + r * h_n).tanh()
    return (1.0 - z) * n + z * h


class RadicalSlotAttention:
  """Competitive Slot-Attention over K radical slots + 1 learned background dustbin slot.

  At every pixel (b, y, x), softmax competition runs strictly across the K+1 slots so
  ``slot_masks.sum(axis=1) + dustbin_mask == 1.0`` identically. All K+1 slots update
  iteratively via a shared GRU cell and residual Pre-LN FFN so both radical capsules
  and the dustbin adapt to each glyph's patina, cracks, strokes, and rim shadows.
  """

  def __init__(
    self,
    d_in: int,
    n_slots: int = 6,
    slot_dim: int = 64,
    n_iters: int = 4,
    mlp_expand: int = 2,
    init_noise: float = 0.0,
    eps: float = 1e-4,
  ):
    if n_slots < 2:
      raise ValueError(f"n_slots must be >= 2, got {n_slots}")
    if n_iters < 1:
      raise ValueError(f"n_iters must be >= 1, got {n_iters}")
    self.d_in = d_in
    self.n_slots = n_slots
    self.slot_dim = slot_dim
    self.n_iters = n_iters
    self.init_noise = init_noise
    self.eps = eps

    self.in_proj = nn.Linear(d_in, slot_dim, bias=True)
    self.pos_proj = nn.Linear(5, slot_dim, bias=True)
    self.norm_inputs = nn.LayerNorm(slot_dim)

    self.norm_slots = nn.LayerNorm(slot_dim)
    self.norm_mlp = nn.LayerNorm(slot_dim)
    self.norm_out = nn.LayerNorm(slot_dim)

    self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
    self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
    self.to_v = nn.Linear(slot_dim, slot_dim, bias=False)

    self.gru = _GRUCell(slot_dim, slot_dim)
    hidden = slot_dim * mlp_expand
    self.mlp_fc1 = nn.Linear(slot_dim, hidden)
    self.mlp_fc2 = nn.Linear(hidden, slot_dim)

    # Deterministic orthogonal slot queries + dedicated dustbin slot prototype.
    init_all = _orthogonal_slot_init_np(n_slots + 1, slot_dim, seed=2026, scale=0.35)
    self.slot_init = Tensor(init_all[:n_slots].reshape(1, n_slots, slot_dim))
    self.dustbin_init = Tensor(init_all[n_slots : n_slots + 1].reshape(1, 1, slot_dim))

    # Learnable dustbin competition bias (starts balanced) & logit sharpness.
    self.dustbin_bias = Tensor([0.0], dtype=dtypes.float32)
    self.logit_scale = Tensor([0.0], dtype=dtypes.float32)

  def __call__(
    self,
    feat: Tensor,
    training: bool = False,
  ) -> Tuple[Tensor, Tensor, Tensor]:
    """Run T competitive routing iterations.

    Args:
      feat: (B, d_in, H, W) feature map.
      training: enables optional ``init_noise`` jitter on radical slots (0.0 by default
        so metric-learning retrieval is deterministic).

    Returns:
      slot_ids:     (B, K, slot_dim) radical identity vectors u_k
      slot_masks:   (B, K, H, W) competitive radical masks
      dustbin_mask: (B, H, W) background dustbin mask
    """
    b, d, h, w = feat.shape
    n = h * w
    k_rad = self.n_slots
    k_tot = k_rad + 1

    # Flatten spatial grid and fuse 2D border/radial positional encoding.
    x_flat = feat.permute(0, 2, 3, 1).reshape(b, n, d)
    coords = _spatial_coord_features(h, w)  # (1, N, 5)
    inputs = self.norm_inputs(self.in_proj(x_flat) + self.pos_proj(coords)).contiguous()
    k_proj = self.to_k(inputs).contiguous()  # (B, N, D)
    v_proj = self.to_v(inputs).contiguous()  # (B, N, D)

    slots_fg = self.slot_init.expand(b, k_rad, self.slot_dim)
    if training and self.init_noise > 0.0:
      slots_fg = slots_fg + Tensor.randn(b, k_rad, self.slot_dim) * self.init_noise
    slot_bg = self.dustbin_init.expand(b, 1, self.slot_dim)
    slots = slots_fg.cat(slot_bg, dim=1)  # (B, K+1, D)

    # Pre-build dustbin additive bias mask of shape (1, K+1, 1).
    zeros_fg = Tensor.zeros(1, k_rad, 1, dtype=dtypes.float32)
    bg_bias = self.dustbin_bias.reshape(1, 1, 1)
    slot_bias = zeros_fg.cat(bg_bias, dim=1)
    scale = (self.logit_scale.clamp(-1.0, 2.5).exp()) * (self.slot_dim ** -0.5)

    attn = Tensor.zeros(b, k_tot, n, dtype=dtypes.float32)
    for _ in range(self.n_iters):
      slots_prev = slots
      q = self.to_q(self.norm_slots(slots))  # (B, K+1, D)
      logits = (q @ k_proj.transpose(1, 2)) * scale + slot_bias  # (B, K+1, N)

      # Competitive softmax ACROSS slots (including dustbin) at every pixel.
      attn = logits.softmax(axis=1).contiguous()  # (B, K+1, N), sum_axis1 == 1.0

      # Slot-normalized weighted mean of pixel values.
      denom = attn.sum(axis=2, keepdim=True) + self.eps
      weights = attn / denom
      updates = weights @ v_proj  # (B, K+1, D)

      # GRU update + residual Pre-LN FFN (.contiguous() stops lazy AST blowup across iters).
      u_flat = updates.reshape(b * k_tot, self.slot_dim)
      h_flat = slots_prev.reshape(b * k_tot, self.slot_dim)
      slots = self.gru(u_flat, h_flat).reshape(b, k_tot, self.slot_dim)
      slots = (slots + self.mlp_fc2(self.mlp_fc1(self.norm_mlp(slots)).gelu())).contiguous()

    slot_ids = self.norm_out(slots[:, :k_rad, :])  # (B, K, D)
    slot_masks = attn[:, :k_rad, :].reshape(b, k_rad, h, w)
    dustbin_mask = attn[:, k_rad, :].reshape(b, h, w)
    return slot_ids, slot_masks, dustbin_mask


# ---------------------------------------------------------------------------
# 3. Exact Differentiable Spatial Moment Pose Extractor
# ---------------------------------------------------------------------------
def extract_slot_poses(
  slot_masks: Tensor,
  eps: float = 1e-6,
  eps_var: float = 1e-6,
  eps_ori: float = 1e-6,
) -> Tensor:
  """Compute continuous 2D spatial pose capsules from soft slot masks.

  For each slot mask ``M[b, k, y, x] >= 0`` over normalized pixel centers in ``[0, 1]^2``:
    - ``cx, cy`` in ``[0, 1]``: soft centroid (defaults smoothly to 0.5 if mask mass -> 0)
    - ``sx, sy`` in ``[0, 0.5]``: soft spatial standard deviation (sqrt variance)
    - ``cos_2t, sin_2t`` in ``[-1, 1]``: principal axis double-angle orientation from
      the 2x2 central covariance matrix ``[[var_x, cov_xy], [cov_xy, var_y]]``:
        ``cos(2*theta) = (var_x - var_y) / sqrt((var_x - var_y)^2 + (2*cov_xy)^2 + eps_ori)``
        ``sin(2*theta) = (2*cov_xy)      / sqrt((var_x - var_y)^2 + (2*cov_xy)^2 + eps_ori)``
      Horizontal stroke -> ``(+1, 0)``, vertical -> ``(-1, 0)``, +45 deg -> ``(0, +1)``,
      -45 deg -> ``(0, -1)``, isotropic circle -> smoothly ``(0, 0)``.

  Returns:
    Tensor of shape ``(B, K, 6)`` ordered as ``[cx, cy, sx, sy, cos_2t, sin_2t]``.
  """
  b, k, h, w = slot_masks.shape
  ys = (Tensor.arange(h, dtype=dtypes.float32) + 0.5) / float(h)
  xs = (Tensor.arange(w, dtype=dtypes.float32) + 0.5) / float(w)
  y_grid = ys.reshape(1, 1, h, 1)
  x_grid = xs.reshape(1, 1, 1, w)

  m = slot_masks.clamp(0.0, 1.0)
  mass = m.sum(axis=(2, 3))  # (B, K)
  denom = mass + eps

  cx = ((m * x_grid).sum(axis=(2, 3)) + 0.5 * eps) / denom
  cy = ((m * y_grid).sum(axis=(2, 3)) + 0.5 * eps) / denom

  dx = x_grid - cx.reshape(b, k, 1, 1)
  dy = y_grid - cy.reshape(b, k, 1, 1)
  var_x = (m * dx * dx).sum(axis=(2, 3)) / denom
  var_y = (m * dy * dy).sum(axis=(2, 3)) / denom
  cov_xy = (m * dx * dy).sum(axis=(2, 3)) / denom

  sx = (var_x + eps_var).sqrt()
  sy = (var_y + eps_var).sqrt()

  diff = var_x - var_y
  cross = 2.0 * cov_xy
  aniso = (diff * diff + cross * cross + eps_ori).sqrt()
  cos_2t = diff / aniso
  sin_2t = cross / aniso

  return cx.stack(cy, sx, sy, cos_2t, sin_2t, dim=-1)


# ---------------------------------------------------------------------------
# 4. Pose-Equivariant Part-Whole Relational Head + Native BNNeck1d -> L2Norm
# ---------------------------------------------------------------------------
def build_pose_features(
  slot_poses: Tensor,
  slot_mass: Optional[Tensor] = None,
  eps_scale: float = 1e-3,
  eps_nest: float = 1e-3,
) -> Tuple[Tensor, Tensor]:
  """Build normalized node & pairwise relational geometric features from slot poses.

  Global centroid ``(gx, gy)`` and global anisotropic spread ``(gsx, gsy)`` are computed
  as mass-weighted moments over the K radical slots.

  Pairwise features ``pair_feats[b, i, j]`` (10 dims, strictly invariant to global
  translation and global anisotropic stretch; relative angle invariant to rotation):
    0: rel_dx   = (cx_j - cx_i) / gsx          (clamped [-6, 6])
    1: rel_dy   = (cy_j - cy_i) / gsy          (clamped [-6, 6])
    2: rel_dist = sqrt(rel_dx^2 + rel_dy^2)    (clamped [0, 6])
    3: log_sx   = log(sx_j / sx_i)             (clamped [-3, 3])
    4: log_sy   = log(sy_j / sy_i)             (clamped [-3, 3])
    5: nest_ij  = soft containment score of slot i inside slot j's ellipse
    6: cos_d2t  = cos(2*(theta_j - theta_i))   (+1 parallel, -1 orthogonal)
    7: sin_d2t  = sin(2*(theta_j - theta_i))   (signed relative tilt)
    8: dir_x    = rel_dx / sqrt(rel_dx^2 + rel_dy^2 + 1e-4)
    9: dir_y    = rel_dy / sqrt(rel_dx^2 + rel_dy^2 + 1e-4)

  Node features ``node_feats[b, k]`` (8 dims):
    [(cx-gx)/gsx, (cy-gy)/gsy, sx/gsx, sy/gsy, log(sx/sy), cos_2t, sin_2t, mass]
  """
  b, k, _ = slot_poses.shape
  cx = slot_poses[:, :, 0]
  cy = slot_poses[:, :, 1]
  sx = slot_poses[:, :, 2].clamp(1e-5, 2.0)
  sy = slot_poses[:, :, 3].clamp(1e-5, 2.0)
  c2 = slot_poses[:, :, 4]
  s2 = slot_poses[:, :, 5]

  if slot_mass is None:
    w = Tensor.ones(b, k, dtype=dtypes.float32) * (1.0 / float(k))
    mass_feat = w
  else:
    w = slot_mass.clamp(0.0, 1.0)
    mass_feat = w

  w_sum = w.sum(axis=1, keepdim=True) + 1e-6
  gx = (w * cx).sum(axis=1, keepdim=True) / w_sum
  gy = (w * cy).sum(axis=1, keepdim=True) / w_sum
  gsx = (((w * ((cx - gx).square() + sx.square())).sum(axis=1, keepdim=True) / w_sum) + 1e-6).sqrt()
  gsy = (((w * ((cy - gy).square() + sy.square())).sum(axis=1, keepdim=True) / w_sum) + 1e-6).sqrt()

  # Node descriptors (8 dims).
  nx = ((cx - gx) / gsx).clamp(-4.0, 4.0)
  ny = ((cy - gy) / gsy).clamp(-4.0, 4.0)
  nsx = (sx / gsx).clamp(0.0, 4.0)
  nsy = (sy / gsy).clamp(0.0, 4.0)
  n_aspect = ((sx + eps_scale) / (sy + eps_scale)).log().clamp(-3.0, 3.0)
  node_feats = nx.stack(ny, nsx, nsy, n_aspect, c2, s2, mass_feat, dim=-1)  # (B, K, 8)

  # Pairwise tensors: index i along dim=1, index j along dim=2.
  cx_i, cx_j = cx.reshape(b, k, 1), cx.reshape(b, 1, k)
  cy_i, cy_j = cy.reshape(b, k, 1), cy.reshape(b, 1, k)
  sx_i, sx_j = sx.reshape(b, k, 1), sx.reshape(b, 1, k)
  sy_i, sy_j = sy.reshape(b, k, 1), sy.reshape(b, 1, k)
  c2_i, c2_j = c2.reshape(b, k, 1), c2.reshape(b, 1, k)
  s2_i, s2_j = s2.reshape(b, k, 1), s2.reshape(b, 1, k)

  dx_raw = cx_j - cx_i
  dy_raw = cy_j - cy_i
  rel_dx_unclamped = dx_raw / gsx.reshape(b, 1, 1)
  rel_dy_unclamped = dy_raw / gsy.reshape(b, 1, 1)
  rel_dist_raw = (rel_dx_unclamped.square() + rel_dy_unclamped.square() + 1e-4).sqrt()

  rel_dx = rel_dx_unclamped.clamp(-6.0, 6.0)
  rel_dy = rel_dy_unclamped.clamp(-6.0, 6.0)
  rel_dist = rel_dist_raw.clamp(0.0, 6.0)
  dir_x = rel_dx_unclamped / rel_dist_raw
  dir_y = rel_dy_unclamped / rel_dist_raw

  log_sx = ((sx_j + eps_scale) / (sx_i + eps_scale)).log().clamp(-3.0, 3.0)
  log_sy = ((sy_j + eps_scale) / (sy_i + eps_scale)).log().clamp(-3.0, 3.0)

  # Soft containment: ~1 when i sits centered inside a much larger j ellipse.
  maha2 = (dx_raw / (sx_j + eps_nest)).square() + (dy_raw / (sy_j + eps_nest)).square()
  area_i = sx_i * sy_i
  area_j = sx_j * sy_j
  nest_ij = (-0.5 * maha2.clamp(0.0, 20.0)).exp() * (area_j / (area_i + area_j + 1e-6))

  # Relative double-angle orientation without atan2.
  cos_d2t = c2_i * c2_j + s2_i * s2_j
  sin_d2t = s2_j * c2_i - c2_j * s2_i

  pair_feats = rel_dx.stack(
    rel_dy, rel_dist, log_sx, log_sy, nest_ij, cos_d2t, sin_d2t, dir_x, dir_y, dim=-1
  )  # (B, K, K, 10)
  return node_feats, pair_feats


class PoseRelationalBlock:
  """Permutation-equivariant Set-Transformer block with pairwise pose bias & edge messages."""

  def __init__(self, d_model: int = 128, n_heads: int = 4, rel_dim: int = 10, ffn_expand: int = 2):
    if d_model % n_heads != 0:
      raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads

    self.ln1 = nn.LayerNorm(d_model)
    self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
    self.rel_bias = nn.Linear(rel_dim, n_heads, bias=True)
    self.rel_val = nn.Linear(rel_dim, d_model, bias=False)
    self.out_proj = nn.Linear(d_model, d_model, bias=True)

    self.ln2 = nn.LayerNorm(d_model)
    self.ffn1 = nn.Linear(d_model, d_model * ffn_expand)
    self.ffn2 = nn.Linear(d_model * ffn_expand, d_model)

  def __call__(self, h: Tensor, pair_feats: Tensor) -> Tensor:
    b, k, d = h.shape
    nh, hd = self.n_heads, self.head_dim

    x = self.ln1(h)
    qkv = self.qkv(x).reshape(b, k, 3, nh, hd)
    q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # (B, nh, K, hd)
    k_t = qkv[:, :, 1, :, :].permute(0, 2, 3, 1)  # (B, nh, hd, K)
    v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)  # (B, nh, K, hd)

    attn_bias = self.rel_bias(pair_feats).permute(0, 3, 1, 2)  # (B, nh, K, K)
    scores = (q @ k_t) * (hd ** -0.5) + attn_bias
    attn = scores.softmax(axis=-1)

    ctx = (attn @ v).permute(0, 2, 1, 3).reshape(b, k, d)
    # Inject pairwise geometric relation messages weighted by mean attention across heads.
    attn_mean = attn.mean(axis=1).unsqueeze(-1)  # (B, K, K, 1)
    edge_msg = (attn_mean * self.rel_val(pair_feats)).sum(axis=2)  # (B, K, D)
    h = h + self.out_proj(ctx + edge_msg)
    h = (h + self.ffn2(self.ffn1(self.ln2(h)).gelu())).contiguous()
    return h


class PoseEquivariantRelationalHead:
  """Reasons over part-whole radical capsules + native BNNeck1d(emb_dim) -> L2Norm."""

  def __init__(
    self,
    slot_dim: int = 64,
    feat_dim: int = 128,
    d_model: int = 128,
    emb_dim: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    ffn_expand: int = 2,
  ):
    self.d_model = d_model
    self.emb_dim = emb_dim

    # Node fusion: radical identity u_k + 8-dim normalized self-pose descriptor.
    self.node_proj = nn.Linear(slot_dim + 8, d_model, bias=True)
    self.node_norm = nn.LayerNorm(d_model)

    # Shared tiny MLP embedding the 10-dim pairwise pose features before per-layer projections.
    self.rel_fc1 = nn.Linear(10, 32, bias=True)
    self.rel_fc2 = nn.Linear(32, 16, bias=True)

    self.blocks = [
      PoseRelationalBlock(d_model=d_model, n_heads=n_heads, rel_dim=16, ffn_expand=ffn_expand)
      for _ in range(n_layers)
    ]
    self.final_norm = nn.LayerNorm(d_model)

    # Permutation-invariant mass-aware attention pooling + mean + max + fg global summary.
    self.pool_score = nn.Linear(d_model, 1, bias=True)
    self.fg_proj = nn.Linear(feat_dim, d_model, bias=True)
    self.head_fc = nn.Linear(4 * d_model, emb_dim, bias=False)
    self.bn = BNNeck1d(emb_dim)

  def __call__(
    self,
    slot_ids: Tensor,
    slot_poses: Tensor,
    slot_masks: Tensor,
    dustbin_mask: Tensor,
    feat: Tensor,
    training: bool = False,
  ) -> Tensor:
    slot_mass = slot_masks.mean(axis=(2, 3))  # (B, K)
    node_feats, raw_pair = build_pose_features(slot_poses, slot_mass=slot_mass)

    h = self.node_norm(self.node_proj(slot_ids.cat(node_feats, dim=-1)))
    pair_emb = self.rel_fc2(self.rel_fc1(raw_pair).gelu())
    for blk in self.blocks:
      h = blk(h, pair_emb)
    h = self.final_norm(h)  # (B, K, d_model)

    # 1) Mass-aware learned attention pooling (permutation-invariant).
    log_m = (slot_mass + 1e-3).log()
    alpha = (self.pool_score(h).squeeze(-1) + 0.5 * log_m).softmax(axis=1)
    h_attn = (alpha.unsqueeze(-1) * h).sum(axis=1)

    # 2) Mass-weighted mean pooling (permutation-invariant).
    mw = slot_mass / (slot_mass.sum(axis=1, keepdim=True) + 1e-6)
    h_mean = (mw.unsqueeze(-1) * h).sum(axis=1)

    # 3) Elementwise max pooling (preserves rare distinctive radical cues).
    h_max = h.max(axis=1)

    # 4) Foreground-weighted global summary routes metric grads directly into dustbin.
    fg_w = (1.0 - dustbin_mask).clamp(0.0, 1.0)  # (B, H, W)
    fg_den = fg_w.sum(axis=(1, 2), keepdim=True) + 1e-4
    fg_feat = (feat * fg_w.unsqueeze(1)).sum(axis=(2, 3)) / fg_den.reshape(feat.shape[0], 1)
    h_fg = self.fg_proj(fg_feat)

    raw_emb = self.head_fc(h_attn.cat(h_mean, h_max, h_fg, dim=-1))
    bn_emb = self.bn(raw_emb, training=training)
    return l2_norm(bn_emb)


# ---------------------------------------------------------------------------
# 5. Complete EpiCapsuleSlots Model
# ---------------------------------------------------------------------------
class EpiCapsuleSlots:
  """Object-Centric Radical Slot-Attention + Pose-Equivariant Capsule Network (<1.8M params)."""

  def __init__(
    self,
    in_ch: int = 6,
    emb_dim: int = 128,
    n_slots: int = 6,
    slot_dim: int = 64,
    n_iters: int = 4,
    dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
    depths: Tuple[int, int, int, int] = (1, 2, 2, 2),
    expand: int = 2,
    k_strip: int = 7,
    slot_grid: str = "16x16",
    fpn_dim: int = 128,
    rel_dim: int = 128,
    rel_layers: int = 2,
    rel_heads: int = 4,
    init_noise: float = 0.0,
  ):
    self.in_ch = in_ch
    self.emb_dim = emb_dim
    self.n_slots = n_slots
    self.slot_dim = slot_dim
    self.n_iters = n_iters
    self.slot_grid = slot_grid

    self.backbone = AnisotropicCapsuleBackbone(
      in_ch=in_ch,
      dims=dims,
      depths=depths,
      expand=expand,
      k_strip=k_strip,
      slot_grid=slot_grid,
      out_dim=fpn_dim,
    )
    self.slot_attn = RadicalSlotAttention(
      d_in=fpn_dim,
      n_slots=n_slots,
      slot_dim=slot_dim,
      n_iters=n_iters,
      init_noise=init_noise,
    )
    self.rel_head = PoseEquivariantRelationalHead(
      slot_dim=slot_dim,
      feat_dim=fpn_dim,
      d_model=rel_dim,
      emb_dim=emb_dim,
      n_layers=rel_layers,
      n_heads=rel_heads,
    )

  def __call__(self, x: Tensor, training: bool = False) -> Dict[str, Tensor]:
    feat = self.backbone(x)
    slot_ids, slot_masks, dustbin_mask = self.slot_attn(feat, training=training)
    slot_poses = extract_slot_poses(slot_masks)
    emb = self.rel_head(
      slot_ids=slot_ids,
      slot_poses=slot_poses,
      slot_masks=slot_masks,
      dustbin_mask=dustbin_mask,
      feat=feat,
      training=training,
    )
    return {
      "emb": emb,
      "slot_ids": slot_ids,
      "slot_poses": slot_poses,
      "slot_masks": slot_masks,
      "dustbin_mask": dustbin_mask,
    }

  def encode(self, x: Tensor, training: bool = False) -> Tensor:
    """Drop-in embedding interface returning only L2-normalized ``(B, emb_dim)``."""
    return self(x, training=training)["emb"]

  def bn_updates(self) -> List[Tensor]:
    """Return pending BNNeck1d running-stat assign ops for @TinyJit trainers."""
    return self.rel_head.bn._pending_updates

  def param_breakdown(self) -> Dict[str, int]:
    bb = sum(p.numel() for p in get_parameters(self.backbone))
    sa = sum(p.numel() for p in get_parameters(self.slot_attn))
    rh = sum(p.numel() for p in get_parameters(self.rel_head))
    return {"backbone": bb, "slot_attention": sa, "rel_head": rh, "total": bb + sa + rh}

  def param_count(self) -> int:
    return self.param_breakdown()["total"]


# ---------------------------------------------------------------------------
# 6. Slot Compactness, Diversity & Dustbin Coverage Regularizer
# ---------------------------------------------------------------------------
def _downsample_mask_to(mask: Tensor, target_h: int, target_w: int) -> Tensor:
  """Resize (B, 1, H_in, W_in) or (B, H_in, W_in) foreground mask to (B, target_h, target_w)."""
  m = mask.unsqueeze(1) if mask.ndim == 3 else mask
  _, _, mh, mw = m.shape
  if mh == target_h and mw == target_w:
    return m.squeeze(1).clamp(0.0, 1.0)
  if mh % target_h == 0 and mw % target_w == 0:
    sh, sw = mh // target_h, mw // target_w
    return m.avg_pool2d(kernel_size=(sh, sw), stride=(sh, sw)).squeeze(1).clamp(0.0, 1.0)
  return m.interpolate((target_h, target_w), mode="linear").squeeze(1).clamp(0.0, 1.0)


def slot_compactness_and_coverage_loss(
  slot_masks: Tensor,
  dustbin_mask: Tensor,
  slot_poses: Tensor,
  slot_ids: Tensor,
  fg_mask: Optional[Tensor] = None,
  w_compact: float = 0.20,
  w_coverage: float = 0.50,
  w_diversity: float = 0.15,
  w_balance: float = 0.15,
  w_entropy: float = 0.05,
  max_simpson: float = 0.55,
  min_fg_ratio: float = 0.10,
  max_fg_ratio: float = 0.85,
) -> Dict[str, Tensor]:
  """Auxiliary loss preventing slot collapse while routing background to the dustbin.

  Terms:
    - ``compact``:   mass-weighted spatial variance ``sum_k share_k * (sx_k^2 + sy_k^2)``
                     (soft K-means inertia over radical stroke regions).
    - ``coverage``:  when ``fg_mask`` is supplied, soft Dice foreground coverage +
                     background-to-dustbin leak penalty so cracks/rims/noise go to dustbin.
                     Without ``fg_mask``, a gentle range hinge keeps foreground mass healthy.
    - ``diversity``: off-diagonal cosine-squared similarity penalty on ``slot_ids`` so
                     slots specialize to distinct radical identities.
    - ``balance``:   Simpson concentration hinge ``relu(sum_k share_k^2 - max_simpson)``
                     discouraging 1-slot monopoly while allowing atomic glyphs to stay sparse.
    - ``entropy``:   mean per-pixel categorical entropy across K+1 slots encouraging sharp
                     competitive assignments.
  """
  b, k, h, w = slot_masks.shape
  slot_mass = slot_masks.mean(axis=(2, 3))  # (B, K)
  fg_total = slot_mass.sum(axis=1, keepdim=True) + 1e-6
  share = slot_mass / fg_total  # (B, K)

  # 1. Spatial compactness (inertia).
  var_sum = slot_poses[:, :, 2].square() + slot_poses[:, :, 3].square()  # sx^2 + sy^2
  compact = (share * var_sum).sum(axis=1).mean()

  # 2. Dustbin foreground/background coverage.
  p_fg = slot_masks.sum(axis=1).clamp(0.0, 1.0)  # (B, H, W)
  if fg_mask is not None:
    fg = _downsample_mask_to(fg_mask, h, w)
    bg = (1.0 - fg).clamp(0.0, 1.0)
    inter = (fg * p_fg).sum(axis=(1, 2))
    dice_fg = 1.0 - (2.0 * inter + 1e-4) / (fg.sum(axis=(1, 2)) + p_fg.sum(axis=(1, 2)) + 1e-4)
    bg_leak = (bg * p_fg).sum(axis=(1, 2)) / (bg.sum(axis=(1, 2)) + 1e-4)
    coverage = 0.5 * (dice_fg.mean() + bg_leak.mean())
  else:
    p_fg_mean = p_fg.mean(axis=(1, 2))
    coverage = (min_fg_ratio - p_fg_mean).relu().mean() + (p_fg_mean - max_fg_ratio).relu().mean()

  # 3. Radical identity descriptor diversity (off-diagonal cos^2).
  u_norm = l2_norm(slot_ids)
  sim = u_norm @ u_norm.transpose(1, 2)  # (B, K, K)
  off_diag = (1.0 - Tensor.eye(k, dtype=dtypes.float32)).reshape(1, k, k)
  diversity = (sim.square() * off_diag).sum(axis=(1, 2)).mean() / float(max(1, k * (k - 1)))

  # 4. Anti-monopoly concentration hinge (permits sparse atomic glyphs!).
  simpson = share.square().sum(axis=1)  # 1/K balanced .. 1.0 collapsed
  balance = (simpson - max_simpson).relu().mean()

  # 5. Per-pixel assignment entropy across all K+1 competitive slots.
  all_probs = slot_masks.cat(dustbin_mask.unsqueeze(1), dim=1).clamp(1e-6, 1.0)
  entropy = (-(all_probs * all_probs.log()).sum(axis=1)).mean() / math.log(float(k + 1))

  total = (
    w_compact * compact
    + w_coverage * coverage
    + w_diversity * diversity
    + w_balance * balance
    + w_entropy * entropy
  )
  return {
    "total": total,
    "compact": compact,
    "coverage": coverage,
    "diversity": diversity,
    "balance": balance,
    "entropy": entropy,
  }
