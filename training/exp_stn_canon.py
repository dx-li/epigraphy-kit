"""EpiSTN: Bounded Canonicalizing Spatial Transformer + Small-Angle Steerable Encoder.

Designed for ancient Chinese epigraphy (Song Hanjian TE00005, porcelain curves PD300,
narrow tall woodblock cuts) where nonlinear shear, aspect distortion, and +-15 deg
tilt dominate intra-class variance.

Core components (100% pure tinygrad 0.14+, zero custom CUDA ops, CUDA/Metal/CPU safe):
  1. ``BoundedSTN``        — identity-initialized, tanh-bounded 6-param affine warp
                             (log_scale, log_aspect, shear, rot, tx, ty) + pure tinygrad
                             bilinear ``affine_grid_sample`` (gather/lerp, border=0).
  2. ``SteerableConvStem`` — weight-shared 5x5 kernel evaluated across 5 canonical small
                             angles (-12, -6, 0, +6, +12 deg) via fixed bilinear rotation
                             matrices (0 extra conv params) with softmax/max angle pooling.
  3. ``DualBranchBackbone``— canonicalized steerable branch + lighter raw branch, fused
                             via explicit FiLM conditioning on predicted (scale, aspect, rot).
  4. ``GeMNeck``           — Generalized Mean Pooling + LayerNorm/L2 neck.
  5. ``stn_reg_loss``      — quadratic regularization toward identity transform.
  6. ``EpiSTN``            — full encoder (<3M params; default ~1.5M params).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters


# ---------------------------------------------------------------------------
# Stateless normalization & basic blocks (TinyJit / Metal / CUDA / CPU safe)
# ---------------------------------------------------------------------------
class LayerNorm2d:
    def __init__(self, c: int, eps: float = 1e-6):
        self.weight = Tensor.ones(1, c, 1, 1)
        self.bias = Tensor.zeros(1, c, 1, 1)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=1, keepdim=True)
        v = (x - u).square().mean(axis=1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class LayerNorm1d:
    def __init__(self, c: int, eps: float = 1e-5):
        self.weight = Tensor.ones(1, c)
        self.bias = Tensor.zeros(1, c)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=1, keepdim=True)
        v = (x - u).square().mean(axis=1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class DepthwiseResBlock:
    """Compact residual block: 5x5 DWConv -> LN -> 1x1 expand -> GELU -> 1x1 project."""

    def __init__(self, c: int, expand: int = 2):
        hidden = c * expand
        self.dw = nn.Conv2d(c, c, kernel_size=5, padding=2, groups=c)
        self.norm = LayerNorm2d(c)
        self.pw1 = nn.Conv2d(c, hidden, kernel_size=1)
        self.pw2 = nn.Conv2d(hidden, c, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        x = self.norm(self.dw(x))
        x = self.pw1(x).gelu()
        x = self.pw2(x)
        return r + x


class ConvDownsample:
    def __init__(self, in_c: int, out_c: int):
        self.norm = LayerNorm2d(in_c)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.conv(self.norm(x)).gelu()


# ---------------------------------------------------------------------------
# 1. Pure tinygrad differentiable bilinear affine grid sampling
# ---------------------------------------------------------------------------
def affine_grid_sample(x: Tensor, theta: Tensor) -> Tensor:
    """Differentiable bilinear affine grid sample (zero padding, align_corners=True).

    Args:
        x: Input tensor of shape ``(B, C, H, W)``.
        theta: Affine matrix of shape ``(B, 2, 3)`` mapping normalized output
            coordinates ``(x_t, y_t) in [-1, 1]`` to normalized input coordinates
            ``(g_x, g_y)``. At identity ``[[1, 0, 0], [0, 1, 0]]``, output equals
            ``x`` exactly.

    Returns:
        Warped tensor of shape ``(B, C, H, W)``.
    """
    b, c, h, w = x.shape

    # Normalized target coordinate grid in [-1, 1], shape (1, H, W)
    if w > 1:
        xs = Tensor.arange(w, dtype=dtypes.float32) * (2.0 / (w - 1)) - 1.0
    else:
        xs = Tensor.zeros(1, dtype=dtypes.float32)
    if h > 1:
        ys = Tensor.arange(h, dtype=dtypes.float32) * (2.0 / (h - 1)) - 1.0
    else:
        ys = Tensor.zeros(1, dtype=dtypes.float32)

    grid_x = xs.reshape(1, 1, w).expand(1, h, w)
    grid_y = ys.reshape(1, h, 1).expand(1, h, w)

    # Extract affine entries, shape (B, 1, 1)
    a00 = theta[:, 0, 0].reshape(b, 1, 1)
    a01 = theta[:, 0, 1].reshape(b, 1, 1)
    tx = theta[:, 0, 2].reshape(b, 1, 1)
    a10 = theta[:, 1, 0].reshape(b, 1, 1)
    a11 = theta[:, 1, 1].reshape(b, 1, 1)
    ty = theta[:, 1, 2].reshape(b, 1, 1)

    # Map normalized target coords -> source pixel coords (align_corners=True)
    gx = a00 * grid_x + a01 * grid_y + tx
    gy = a10 * grid_x + a11 * grid_y + ty

    px = (gx + 1.0) * (0.5 * float(max(w - 1, 0)))
    py = (gy + 1.0) * (0.5 * float(max(h - 1, 0)))

    # Floor coords & fractional bilinear offsets (detach discrete floor/mask ops so
    # tinygrad 0.14 autograd never tries to differentiate Ops.AND/Ops.FLOOR while
    # keeping bilinear weights fx/fy fully differentiable w.r.t. theta!)
    x0_f = px.floor().detach()
    y0_f = py.floor().detach()
    x1_f = x0_f + 1.0
    y1_f = y0_f + 1.0

    fx = px - x0_f
    fy = py - y0_f
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    # In-bounds masks for zero-padding border behavior (avoid Ops.AND in tinygrad autograd)
    x0_in = (x0_f >= 0.0).cast(dtypes.float32) * (x0_f <= float(w - 1)).cast(dtypes.float32)
    x1_in = (x1_f >= 0.0).cast(dtypes.float32) * (x1_f <= float(w - 1)).cast(dtypes.float32)
    y0_in = (y0_f >= 0.0).cast(dtypes.float32) * (y0_f <= float(h - 1)).cast(dtypes.float32)
    y1_in = (y1_f >= 0.0).cast(dtypes.float32) * (y1_f <= float(h - 1)).cast(dtypes.float32)

    m00 = (x0_in * y0_in).detach()
    m10 = (x1_in * y0_in).detach()
    m01 = (x0_in * y1_in).detach()
    m11 = (x1_in * y1_in).detach()

    # Clamped integer indices into flattened spatial axis (B, C, H*W)
    x0_i = x0_f.clamp(0.0, float(w - 1)).cast(dtypes.int32)
    x1_i = x1_f.clamp(0.0, float(w - 1)).cast(dtypes.int32)
    y0_i = y0_f.clamp(0.0, float(h - 1)).cast(dtypes.int32)
    y1_i = y1_f.clamp(0.0, float(h - 1)).cast(dtypes.int32)

    n_pix = h * w
    idx00 = (y0_i * w + x0_i).reshape(b, 1, n_pix).expand(b, c, n_pix)
    idx10 = (y0_i * w + x1_i).reshape(b, 1, n_pix).expand(b, c, n_pix)
    idx01 = (y1_i * w + x0_i).reshape(b, 1, n_pix).expand(b, c, n_pix)
    idx11 = (y1_i * w + x1_i).reshape(b, 1, n_pix).expand(b, c, n_pix)

    x_flat = x.reshape(b, c, n_pix)
    v00 = x_flat.gather(2, idx00)
    v10 = x_flat.gather(2, idx10)
    v01 = x_flat.gather(2, idx01)
    v11 = x_flat.gather(2, idx11)

    wt00 = (w00 * m00).reshape(b, 1, n_pix)
    wt10 = (w10 * m10).reshape(b, 1, n_pix)
    wt01 = (w01 * m01).reshape(b, 1, n_pix)
    wt11 = (w11 * m11).reshape(b, 1, n_pix)

    out = v00 * wt00 + v10 * wt10 + v01 * wt01 + v11 * wt11
    return out.reshape(b, c, h, w)


# ---------------------------------------------------------------------------
# 2. Bounded Canonicalizing Spatial Transformer
# ---------------------------------------------------------------------------
class BoundedSTN:
    """Identity-initialized, tanh-bounded 6-parameter affine spatial transformer.

    Parameters predicted via a lightweight localization CNN:
      - ``log_scale``  in ``[-max_log_scale, +max_log_scale]``
      - ``log_aspect`` in ``[-max_log_aspect, +max_log_aspect]``
      - ``shear``      in ``[-max_shear, +max_shear]``
      - ``rot``        in ``[-max_rot_rad, +max_rot_rad]``
      - ``tx, ty``     in ``[-max_shift, +max_shift]``

    Since ``det(A) = exp(2 * log_scale) > 0`` strictly, the warp can NEVER
    collapse to zero area, mirror/flip the glyph, or zoom out arbitrarily.
    """

    def __init__(
        self,
        in_ch: int = 6,
        loc_ch: int = 24,
        max_log_scale: float = 0.25,
        max_log_aspect: float = 0.35,
        max_shear: float = 0.30,
        max_rot_deg: float = 18.0,
        max_shift: float = 0.20,
    ):
        self.max_log_scale = float(max_log_scale)
        self.max_log_aspect = float(max_log_aspect)
        self.max_shear = float(max_shear)
        self.max_rot_rad = float(math.radians(max_rot_deg))
        self.max_shift = float(max_shift)

        # Compact localization network (64->32->16->8->4->GAP)
        self.loc_c1 = nn.Conv2d(in_ch, loc_ch, kernel_size=3, stride=2, padding=1)
        self.loc_n1 = LayerNorm2d(loc_ch)
        self.loc_c2 = nn.Conv2d(loc_ch, loc_ch * 2, kernel_size=3, stride=2, padding=1)
        self.loc_n2 = LayerNorm2d(loc_ch * 2)
        self.loc_c3 = nn.Conv2d(loc_ch * 2, loc_ch * 2, kernel_size=3, stride=2, padding=1)
        self.loc_n3 = LayerNorm2d(loc_ch * 2)
        self.loc_fc1 = nn.Linear(loc_ch * 2, loc_ch * 2)
        self.loc_fc2 = nn.Linear(loc_ch * 2, 6)

        # Exact identity initialization on final affine delta layer
        self.loc_fc2.weight = Tensor.zeros(6, loc_ch * 2)
        self.loc_fc2.bias = Tensor.zeros(6)

    def predict_params(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Predict bounded affine parameters and 2x3 matrix ``theta``."""
        h = self.loc_n1(self.loc_c1(x)).gelu()
        h = self.loc_n2(self.loc_c2(h)).gelu()
        h = self.loc_n3(self.loc_c3(h)).gelu()
        h = h.mean(axis=(2, 3))
        h = self.loc_fc1(h).gelu()
        raw = self.loc_fc2(h)  # (B, 6), all zeros at init

        u = raw.tanh()
        log_scale = u[:, 0] * self.max_log_scale
        log_aspect = u[:, 1] * self.max_log_aspect
        shear = u[:, 2] * self.max_shear
        rot = u[:, 3] * self.max_rot_rad
        tx = u[:, 4] * self.max_shift
        ty = u[:, 5] * self.max_shift

        # sx = exp(log_scale + 0.5*log_aspect), sy = exp(log_scale - 0.5*log_aspect)
        sx = (log_scale + 0.5 * log_aspect).exp()
        sy = (log_scale - 0.5 * log_aspect).exp()
        scale = log_scale.exp()
        aspect = log_aspect.exp()

        cos_r = rot.cos()
        sin_r = rot.sin()

        # A = R @ Shear @ Scale
        a00 = cos_r * sx
        a01 = (cos_r * shear - sin_r) * sy
        a10 = sin_r * sx
        a11 = (sin_r * shear + cos_r) * sy

        row0 = a00.stack(a01, tx, dim=1)
        row1 = a10.stack(a11, ty, dim=1)
        theta = row0.stack(row1, dim=1)  # (B, 2, 3)

        # Compact transform descriptor for aspect-conditioned fusion
        t_vec = log_scale.stack(log_aspect, shear, rot, tx, ty, dim=1)  # (B, 6)
        params = {
            "log_scale": log_scale,
            "log_aspect": log_aspect,
            "scale": scale,
            "aspect": aspect,
            "shear": shear,
            "rot": rot,
            "tx": tx,
            "ty": ty,
            "t_vec": t_vec,
            "theta": theta,
        }
        return theta, t_vec, params

    def __call__(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        theta, _t_vec, params = self.predict_params(x)
        x_canon = affine_grid_sample(x, theta)
        return x_canon, params


# ---------------------------------------------------------------------------
# 3. Transform Regularization Loss
# ---------------------------------------------------------------------------
def stn_reg_loss(
    params: Dict[str, Tensor],
    w_scale: float = 1.0,
    w_aspect: float = 0.8,
    w_shear: float = 1.2,
    w_rot: float = 1.0,
    w_shift: float = 1.5,
) -> Tensor:
    """Quadratic penalty encouraging minimal affine warp toward identity."""
    l_scale = params["log_scale"].square().mean()
    l_aspect = params["log_aspect"].square().mean()
    l_shear = params["shear"].square().mean()
    l_rot = params["rot"].square().mean()
    l_shift = (params["tx"].square() + params["ty"].square()).mean()
    return (
        w_scale * l_scale
        + w_aspect * l_aspect
        + w_shear * l_shear
        + w_rot * l_rot
        + w_shift * l_shift
    )


# ---------------------------------------------------------------------------
# 4. Multi-Angle Steerable Orientation Bank (0 extra conv params)
# ---------------------------------------------------------------------------
def _build_kernel_rotation_matrices(k: int, angles_deg: Sequence[float]) -> np.ndarray:
    """Build fixed bilinear rotation interpolation matrices of shape ``(A, k*k, k*k)``.

    For each angle ``a``, ``M[a] @ flat_kernel`` produces the ``k x k`` kernel
    sampled via bilinear interpolation from ``flat_kernel`` rotated by ``-a``
    around the kernel center ``((k-1)/2, (k-1)/2)`` (exact identity at 0 deg).
    """
    center = 0.5 * float(k - 1)
    n = k * k
    mats = np.zeros((len(angles_deg), n, n), dtype=np.float32)

    for a_idx, deg in enumerate(angles_deg):
        rad = math.radians(float(deg))
        c = math.cos(rad)
        s = math.sin(rad)
        for oy in range(k):
            for ox in range(k):
                dx = ox - center
                dy = oy - center
                # Inverse-map output kernel coord back into base kernel coord
                sx = c * dx + s * dy + center
                sy = -s * dx + c * dy + center

                x0 = int(math.floor(sx))
                y0 = int(math.floor(sy))
                fx = sx - x0
                fy = sy - y0

                out_i = oy * k + ox
                for ix, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                    if 0 <= ix < k and wx > 0.0:
                        for iy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
                            if 0 <= iy < k and wy > 0.0:
                                mats[a_idx, out_i, iy * k + ix] += float(wx * wy)
    return mats


class SteerableConvStem:
    """Weight-shared 5x5 conv evaluated across 5 canonical small angles.

    Rotations are applied via fixed precomputed bilinear matrices so the 5
    orientation filters share the exact same underlying ``5x5`` weights
    (**0 extra parameters**). Outputs across angles are aggregated by smooth
    softmax-weighted pooling (or max pooling).
    """

    def __init__(
        self,
        in_ch: int = 6,
        out_ch: int = 32,
        kernel_size: int = 5,
        angles_deg: Tuple[float, ...] = (-12.0, -6.0, 0.0, 6.0, 12.0),
        pool: str = "softmax",
        softmax_temp: float = 2.0,
    ):
        assert pool in ("softmax", "max"), f"Unsupported pool mode: {pool}"
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.angles_deg = tuple(float(a) for a in angles_deg)
        self.num_angles = len(self.angles_deg)
        self.pool = pool
        self.softmax_temp = float(softmax_temp)

        # Single shared base 5x5 kernel (Kaiming-like uniform init)
        bound = 1.0 / math.sqrt(in_ch * kernel_size * kernel_size)
        self.weight = Tensor.uniform(out_ch, in_ch, kernel_size, kernel_size, low=-bound, high=bound)
        self.bias = Tensor.zeros(out_ch)
        self.norm = LayerNorm2d(out_ch)

        # Non-trainable fixed bilinear rotation matrices (K, 25, 25)
        self._rot_mats_np = _build_kernel_rotation_matrices(kernel_size, self.angles_deg)
        self._rot_mats_cache: Optional[Tensor] = None

    def _get_rot_mats(self, device: Optional[str] = None) -> Tensor:
        if self._rot_mats_cache is None or self._rot_mats_cache.device != device:
            rm = Tensor(self._rot_mats_np, device=device)
            rm.requires_grad = False
            self._rot_mats_cache = rm
        return self._rot_mats_cache

    def rotated_kernels(self, device: Optional[str] = None) -> Tensor:
        """Return rotated filter bank of shape ``(num_angles, out_ch, in_ch, k, k)``."""
        k = self.kernel_size
        rm = self._get_rot_mats(device=device)  # (A, k*k, k*k)
        w_flat = self.weight.reshape(1, self.out_ch * self.in_ch, k * k)
        # (A, out_ch*in_ch, k*k)
        w_rot = w_flat.matmul(rm.transpose(1, 2))
        return w_rot.reshape(self.num_angles, self.out_ch, self.in_ch, k, k)

    def __call__(self, x: Tensor, return_all_angles: bool = False) -> Tensor:
        b, _c, h, w = x.shape
        k = self.kernel_size
        w_bank = self.rotated_kernels(device=x.device).reshape(
            self.num_angles * self.out_ch, self.in_ch, k, k
        )
        bias_bank = self.bias.reshape(1, self.out_ch).expand(self.num_angles, self.out_ch).reshape(-1)
        y = x.conv2d(w_bank, bias=bias_bank, stride=1, padding=self.padding)
        y = y.reshape(b, self.num_angles, self.out_ch, h, w)

        if return_all_angles:
            return y

        if self.pool == "max":
            pooled = y.max(axis=1)
        else:
            attn = (y * self.softmax_temp).softmax(axis=1)
            pooled = (y * attn).sum(axis=1)
        return self.norm(pooled).gelu()


# ---------------------------------------------------------------------------
# 5. Aspect-Conditioned Fusion + GeM Neck
# ---------------------------------------------------------------------------
class TransformCondGate:
    """FiLM-style transform conditioning on predicted ``(scale, aspect, rot, ...)``."""

    def __init__(self, t_dim: int, feat_ch: int, hidden: int = 32):
        self.fc1 = nn.Linear(t_dim, hidden)
        self.fc2 = nn.Linear(hidden, feat_ch * 2)
        # Identity init: gamma=1 (via 1 + delta), beta=0
        self.fc2.weight = Tensor.zeros(feat_ch * 2, hidden)
        self.fc2.bias = Tensor.zeros(feat_ch * 2)
        self.feat_ch = feat_ch

    def __call__(self, feat: Tensor, t_vec: Tensor) -> Tensor:
        h = self.fc1(t_vec).gelu()
        gb = self.fc2(h)
        gamma = 1.0 + gb[:, : self.feat_ch].tanh()
        beta = gb[:, self.feat_ch :]
        return feat * gamma.reshape(-1, self.feat_ch, 1, 1) + beta.reshape(-1, self.feat_ch, 1, 1)


class GeMNeck:
    """Multi-scale GeM + Avg pooling neck -> Linear -> LayerNorm1d -> L2 norm."""

    def __init__(self, in_ch: int, emb_dim: int = 128, init_p: float = 3.0, eps: float = 1e-6):
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.eps = eps
        self.p = Tensor([float(init_p)], dtype=dtypes.float32)
        self.proj = nn.Linear(in_ch * 2, emb_dim)
        self.norm = LayerNorm1d(emb_dim)

    def __call__(self, x: Tensor) -> Tensor:
        p = self.p.clamp(1.0, 6.0)
        # Generalized Mean Pooling (shift-safe via softplus/relu + eps)
        gem = x.relu().clamp(min_=self.eps).pow(p).mean(axis=(2, 3)).pow(1.0 / p)
        avg = x.mean(axis=(2, 3))
        z = self.proj(gem.cat(avg, dim=1))
        z = self.norm(z)
        return z / (z.square().sum(axis=1, keepdim=True) + 1e-12).sqrt()


# ---------------------------------------------------------------------------
# 6. Full EpiSTN Model
# ---------------------------------------------------------------------------
class EpiSTN:
    """Canonicalizing Spatial-Transformer + Small-Angle Steerable-Equivariant Encoder.

    Dual-branch design:
      - Canonicalized branch: ``BoundedSTN`` -> ``SteerableConvStem`` -> 4-stage DW-ResNet
      - Raw branch: compact 4-stage CNN on unwarped glyph (preserves aspect/layout cues)
      - Fusion: concat -> 1x1 fuse -> FiLM conditioned on ``(log_scale, log_aspect, shear, rot, tx, ty)``
      - Neck: ``GeMNeck`` -> L2-normalized embedding of dim ``emb_dim``
    """

    def __init__(
        self,
        in_ch: int = 6,
        emb_dim: int = 128,
        canon_dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
        raw_dims: Tuple[int, int, int, int] = (16, 32, 64, 96),
        canon_depths: Tuple[int, int, int, int] = (1, 2, 2, 2),
        angles_deg: Tuple[float, ...] = (-12.0, -6.0, 0.0, 6.0, 12.0),
        steerable_pool: str = "softmax",
        loc_ch: int = 24,
    ):
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.canon_dims = canon_dims
        self.raw_dims = raw_dims

        # 1. Bounded Canonicalizing Spatial Transformer
        self.stn = BoundedSTN(in_ch=in_ch, loc_ch=loc_ch)

        # 2. Canonicalized branch: Steerable 5x5 stem + 4-stage DW-ResNet
        self.stem = SteerableConvStem(
            in_ch=in_ch,
            out_ch=canon_dims[0],
            kernel_size=5,
            angles_deg=angles_deg,
            pool=steerable_pool,
        )
        self.canon_downs = [
            ConvDownsample(canon_dims[0], canon_dims[0]),  # 64->32
            ConvDownsample(canon_dims[0], canon_dims[1]),  # 32->16
            ConvDownsample(canon_dims[1], canon_dims[2]),  # 16->8
            ConvDownsample(canon_dims[2], canon_dims[3]),  # 8->4
        ]
        self.canon_stages = [
            [DepthwiseResBlock(canon_dims[i], expand=2) for _ in range(canon_depths[i])]
            for i in range(4)
        ]

        # 3. Raw (unwarped) branch preserves intrinsic aspect & curvature
        self.raw_stem = nn.Conv2d(in_ch, raw_dims[0], kernel_size=3, stride=1, padding=1)
        self.raw_stem_n = LayerNorm2d(raw_dims[0])
        self.raw_downs = [
            ConvDownsample(raw_dims[0], raw_dims[0]),  # 64->32
            ConvDownsample(raw_dims[0], raw_dims[1]),  # 32->16
            ConvDownsample(raw_dims[1], raw_dims[2]),  # 16->8
            ConvDownsample(raw_dims[2], raw_dims[3]),  # 8->4
        ]
        self.raw_blocks = [DepthwiseResBlock(raw_dims[i], expand=2) for i in range(4)]

        # 4. Transform-conditioned dual-branch fusion
        fused_in = canon_dims[-1] + raw_dims[-1]
        fused_out = canon_dims[-1]
        self.fuse_conv = nn.Conv2d(fused_in, fused_out, kernel_size=1)
        self.fuse_norm = LayerNorm2d(fused_out)
        self.cond_gate = TransformCondGate(t_dim=6, feat_ch=fused_out, hidden=32)

        # 5. GeM Neck
        self.neck = GeMNeck(in_ch=fused_out, emb_dim=emb_dim)

    def forward_features(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Run dual branches and return ``(fused_feat, x_canon, stn_params)``."""
        x_canon, stn_params = self.stn(x)

        # Canonicalized steerable branch
        hc = self.stem(x_canon)
        for i in range(4):
            hc = self.canon_downs[i](hc)
            for blk in self.canon_stages[i]:
                hc = blk(hc)

        # Raw branch
        hr = self.raw_stem_n(self.raw_stem(x)).gelu()
        for i in range(4):
            hr = self.raw_downs[i](hr)
            hr = self.raw_blocks[i](hr)

        # Fuse + condition on predicted (log_scale, log_aspect, shear, rot, tx, ty)
        h = self.fuse_norm(self.fuse_conv(hc.cat(hr, dim=1))).gelu()
        h = self.cond_gate(h, stn_params["t_vec"])
        return h, x_canon, stn_params

    def __call__(self, x: Tensor, return_dict: bool = False):
        h, x_canon, stn_params = self.forward_features(x)
        emb = self.neck(h)
        if return_dict:
            return {
                "emb": emb,
                "x_canon": x_canon,
                "stn_params": stn_params,
                "theta": stn_params["theta"],
                "t_vec": stn_params["t_vec"],
            }
        return emb

    def param_breakdown(self) -> Dict[str, int]:
        def count(obj) -> int:
            return int(sum(int(np.prod(p.shape)) for p in get_parameters(obj)))

        bd = {
            "stn": count(self.stn),
            "steerable_stem": count(self.stem),
            "canon_backbone": count(self.canon_downs) + count(self.canon_stages),
            "raw_branch": count(self.raw_stem)
            + count(self.raw_stem_n)
            + count(self.raw_downs)
            + count(self.raw_blocks),
            "fusion_cond": count(self.fuse_conv) + count(self.fuse_norm) + count(self.cond_gate),
            "neck": count(self.neck),
        }
        bd["total"] = sum(bd.values())
        return bd
