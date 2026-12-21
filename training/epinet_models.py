"""Tiny (<1.9M param) edge-ready epigraphy encoders & metric losses in tinygrad 0.14+.

Architectures (all stride-1 3x3 glyph stem, 64x64 -> 32 -> 16 -> 8 -> 4, stateless GroupNorm/LayerNorm):
  1. ConvNeXtV2-Micro (GRN)   ~1.83M params — 7x7 DW conv + Global Response Normalization
  2. RepVGG-Tiny (GN-folded)  ~1.62M params (1.46M folded) — 3x3+1x1+id -> exact branchless Conv3x3 at export
  3. ResNet-Tiny + CoordAtt   ~1.65M params — Residual 3x3 + directional H/W Coordinate Attention
  4. StarNet-S050             ~1.35M params — 7x7 DW + elementwise Star polynomial mixing

Input Transforms:
  - 4-ch geometric (default, v2 exact parity): [mask, soft_skel, L_inf-SDF, boundary_decay]
  - 6-ch geometric (v3 optional): + Sobel orientation-weighted magnitude + skeleton endpoint/junction map

Neck:
  - pool_mode='quad' (default, v2 exact): 1x1 + 2x2 (Avg+Max) -> Linear(10*C -> emb_dim) + BNNeck1d
  - pool_mode='pyramid': 1x1 + 2x2 + 1x3 + 3x1 (Avg+Max) -> Linear(22*C -> emb_dim) + BNNeck1d
  - pool_mode='pyramid_gem': 1x1 + 2x2 + 1x3 + 3x1 (Avg+GeM(p=3.0)) -> Linear(22*C -> emb_dim) + BNNeck1d

Training Heads (discarded at inference):
  - Sub-Center CosFace/ArcFace (K=2, s=28, dynamic long-tail margin m_c, zero-acos NaN-free)
  - CJKVI IDS Multi-Label Head (Asymmetric Loss ASL, gamma+=0, gamma-=4, clip=0.05)
  - 12-Class Top-Level IDC Layout Head (Cross-Entropy)
  - Cross-Book SupCon Loss with image_group_id alias masking + optional detached memory queue
  - Clean-to-Degraded EMA cosine distillation + offline teacher cosine/RKD-KL distillation
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from tinygrad import Tensor, dtypes, nn


# ---------------------------------------------------------------------------
# GPU-native 4-channel geometric transform (exact parity with pure-Rust edge!)
# ---------------------------------------------------------------------------
def build_4ch_geometric_input(
    mask: Tensor,
    skel: Tensor,
    sdf_steps: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Convert (B, 1, H, W) mask & skel in [0, 1] into 4-ch geometric tensor on GPU.

    Channels:
      0: mask        — binary/soft glyph silhouette in [0, 1]
      1: soft_skel   — smoothed 1px medial axis (3x3 box/tent smooth, boosts thin strokes)
      2: sdf         — tanh((d_fg - d_bg) / 2.5) via bg/fg L_inf chamfer min-pool (default 4/3 steps)
      3: decay       — exp(-d_bg / 2.0) smooth boundary halo for 1-3px shift tolerance
    """
    bg_steps, fg_steps = (4, 3) if sdf_steps is None else sdf_steps
    m = mask.clamp(0.0, 1.0)
    s = skel.clamp(0.0, 1.0)
    # Soft medial skeleton: slight 3x3 avg + max blend keeps 1px strokes crisp & shift-tolerant
    s_avg = s.avg_pool2d(kernel_size=3, stride=1, padding=1)
    s_max = s.max_pool2d(kernel_size=3, stride=1, padding=1)
    soft_skel = (0.55 * s + 0.30 * s_max + 0.15 * s_avg).clamp(0.0, 1.0)

    # Iterative 3x3 L_inf chamfer distance transform (default 4-step bg + 3-step fg; bit-exact v2!)
    d_bg = ((1.0 - (m > 0.35).cast(dtypes.float32)) * 6.0).contiguous()
    for _ in range(bg_steps):
        nbr_min = -((-d_bg).max_pool2d(kernel_size=3, stride=1, padding=1))
        d_bg = d_bg.minimum(nbr_min + 1.0).contiguous()

    d_fg = ((m > 0.35).cast(dtypes.float32) * 4.0).contiguous()
    for _ in range(fg_steps):
        nbr_min = -((-d_fg).max_pool2d(kernel_size=3, stride=1, padding=1))
        d_fg = d_fg.minimum(nbr_min + 1.0).contiguous()

    sdf = ((d_fg - d_bg) * (1.0 / 2.5)).tanh()
    decay = (-d_bg * (1.0 / 2.0)).exp()
    return m.cat(soft_skel, sdf, decay, dim=1)


def build_6ch_geometric_input(
    mask: Tensor,
    skel: Tensor,
    sdf_steps: Optional[Tuple[int, int]] = (6, 4),
) -> Tensor:
    """Convert (B, 1, H, W) mask & skel in [0, 1] into 6-ch geometric tensor on GPU (EpiNet v3).

    Channels:
      0..3: [mask, soft_skel, sdf, decay] via build_4ch_geometric_input (default sdf_steps=(6, 4))
      4: sobel_orient_mag — orientation-weighted Sobel gradient in [-1, 1]
                            cos(2*theta) * clip(mag / 4, 0, 1): + vertical, - horizontal, ~0 diagonal/bg
      5: skel_topo        — skeleton endpoint/junction topology map in [0, 1]:
                            1.0 = junction (deg>=3), 0.5 = endpoint (deg==1),
                            0.25 = isolated pixel (deg==0), 0.0 = interior/bg
    """
    base4 = build_4ch_geometric_input(mask, skel, sdf_steps=sdf_steps)
    m = mask.clamp(0.0, 1.0)
    s_bin = (skel.clamp(0.0, 1.0) > 0.35).cast(dtypes.float32)

    # Zero-parameter 3x3 Sobel gradient on padded mask
    mp = m.pad(((0, 0), (0, 0), (1, 1), (1, 1)))
    tl = mp[:, :, :-2, :-2]
    tc = mp[:, :, :-2, 1:-1]
    tr = mp[:, :, :-2, 2:]
    ml = mp[:, :, 1:-1, :-2]
    mr = mp[:, :, 1:-1, 2:]
    bl = mp[:, :, 2:, :-2]
    bc = mp[:, :, 2:, 1:-1]
    br = mp[:, :, 2:, 2:]
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    gx2 = gx.square()
    gy2 = gy.square()
    denom = gx2 + gy2 + 1e-4
    g_mag = (denom.sqrt() * 0.25).clamp(0.0, 1.0)
    sobel_orient_mag = ((gx2 - gy2) / denom) * g_mag

    # 8-neighbor degree map on binary skeleton (endpoints & junctions)
    sp = s_bin.pad(((0, 0), (0, 0), (1, 1), (1, 1)))
    nbr_sum = (
        sp[:, :, :-2, :-2]
        + sp[:, :, :-2, 1:-1]
        + sp[:, :, :-2, 2:]
        + sp[:, :, 1:-1, :-2]
        + sp[:, :, 1:-1, 2:]
        + sp[:, :, 2:, :-2]
        + sp[:, :, 2:, 1:-1]
        + sp[:, :, 2:, 2:]
    )
    is_skel = s_bin > 0.5
    is_junc = is_skel & (nbr_sum >= 3.0)
    is_end = is_skel & (nbr_sum == 1.0)
    is_iso = is_skel & (nbr_sum == 0.0)
    skel_topo = is_junc.where(1.0, is_end.where(0.5, is_iso.where(0.25, 0.0)))

    return base4.cat(sobel_orient_mag, skel_topo, dim=1)


# ---------------------------------------------------------------------------
# Building Blocks (100% stateless Norm -> @TinyJit safe, zero BN drift)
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


class GRN:
    """Global Response Normalization (ConvNeXt V2) — prevents feature collapse across channels."""

    def __init__(self, c: int, eps: float = 1e-6):
        self.gamma = Tensor.zeros(1, c, 1, 1)
        self.beta = Tensor.zeros(1, c, 1, 1)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        gx = (x.square().sum(axis=(2, 3), keepdim=True) + self.eps).sqrt()
        nx = gx / (gx.mean(axis=1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block:
    def __init__(self, dim: int, expand: int = 3):
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.grn = GRN(dim * expand)
        self.pwconv2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x).gelu()
        x = self.grn(x)
        x = self.pwconv2(x)
        return r + x


class ConvNeXtV2MicroBackbone:
    """ConvNeXtV2-Micro (GRN) with stride-1 3x3 glyph stem. ~1.83M total params with neck."""

    def __init__(self, in_ch: int = 4, dims=(32, 64, 128, 256), depths=(2, 2, 4, 2)):
        self.dims = dims
        # Stride-1 3x3 glyph stem preserves 1px strokes at full 64x64 before first stride-2!
        self.stem_c1 = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_n1 = LayerNorm2d(dims[0])
        self.stem_c2 = nn.Conv2d(dims[0], dims[0], kernel_size=3, stride=2, padding=1)
        self.stem_n2 = LayerNorm2d(dims[0])

        self.downsamples = [
            None,
            (LayerNorm2d(dims[0]), nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2)),
            (LayerNorm2d(dims[1]), nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2)),
            (LayerNorm2d(dims[2]), nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2)),
        ]
        self.stages = [
            [ConvNeXtV2Block(dims[i], expand=3) for _ in range(depths[i])]
            for i in range(4)
        ]
        self.final_norm = LayerNorm2d(dims[-1])
        self.out_dim = dims[-1]

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem_n1(self.stem_c1(x)).gelu()
        x = self.stem_n2(self.stem_c2(x)).gelu()  # 32x32
        for i in range(4):
            ds = self.downsamples[i]
            if ds is not None:
                x = ds[1](ds[0](x))
            for blk in self.stages[i]:
                x = blk(x)
        return self.final_norm(x)  # (B, 256, 4, 4) for 64x64 input


class RepVGGGNBlock:
    """RepVGG block with exact linear 3x3+1x1+id folding + stateless GroupNorm!

    At export time, conv3x3 + pad(conv1x1) + identity folds with 100% mathematical
    exactness into a single Conv3x3 followed by GroupNorm + ReLU.
    """

    def __init__(self, in_c: int, out_c: int, stride: int = 1, groups_gn: int = 8):
        self.in_c = in_c
        self.out_c = out_c
        self.stride = stride
        self.rbr_3x3 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=True)
        self.rbr_1x1 = nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, padding=0, bias=False)
        self.has_id = in_c == out_c and stride == 1
        g = min(groups_gn, out_c)
        while out_c % g != 0:
            g -= 1
        self.norm = nn.GroupNorm(g, out_c)

    def __call__(self, x: Tensor) -> Tensor:
        y = self.rbr_3x3(x) + self.rbr_1x1(x)
        if self.has_id:
            y = y + x
        return self.norm(y).relu()


class RepVGGTinyBackbone:
    """RepVGG-Tiny with stride-1 glyph stem. ~1.62M train params (folds to 12 plain 3x3 convs!)."""

    def __init__(self, in_ch: int = 4, dims=(32, 64, 112, 224), depths=(2, 3, 4, 2)):
        self.stem = RepVGGGNBlock(in_ch, dims[0], stride=1)
        self.blocks: List[RepVGGGNBlock] = []
        c_in = dims[0]
        for c_out, depth in zip(dims, depths):
            for b_idx in range(depth):
                stride = 2 if b_idx == 0 else 1
                self.blocks.append(RepVGGGNBlock(c_in, c_out, stride=stride))
                c_in = c_out
        self.out_dim = dims[-1]

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem(x)  # 64x64
        for blk in self.blocks:
            x = blk(x)
        return x  # (B, 224, 4, 4)


class CoordAtt:
    """Coordinate Attention (CVPR 2021) — pools along H & W independently to encode
    left-right / top-bottom Chinese radical positions!"""

    def __init__(self, c: int, reduction: int = 8):
        mid = max(8, c // reduction)
        self.conv1 = nn.Conv2d(c, mid, kernel_size=1)
        self.norm1 = LayerNorm2d(mid)
        self.conv_h = nn.Conv2d(mid, c, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, c, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        x_h = x.mean(axis=3, keepdim=True)  # (B, C, H, 1)
        x_w = x.mean(axis=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)
        y = x_h.cat(x_w, dim=2)  # (B, C, H+W, 1)
        y = self.norm1(self.conv1(y)).silu()
        h = x.shape[2]
        y_h = y[:, :, :h, :]
        y_w = y[:, :, h:, :].permute(0, 1, 3, 2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w).sigmoid()
        return x * a_h * a_w


class ResCoordBlock:
    def __init__(self, in_c: int, out_c: int, stride: int = 1, use_ca: bool = True):
        g_out = 8 if out_c % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_out, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_out, out_c)
        self.ca = CoordAtt(out_c) if use_ca else None
        if stride != 1 or in_c != out_c:
            self.short_conv = nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False)
            self.short_gn = nn.GroupNorm(g_out, out_c)
        else:
            self.short_conv = None
            self.short_gn = None

    def __call__(self, x: Tensor) -> Tensor:
        r = x if self.short_conv is None else self.short_gn(self.short_conv(x))
        y = self.gn1(self.conv1(x)).silu()
        y = self.gn2(self.conv2(y))
        if self.ca is not None:
            y = self.ca(y)
        return (y + r).silu()


class ResNetTinyCoordAttBackbone:
    """ResNet-Tiny + Coordinate Attention with stride-1 3x3 glyph stem. ~1.65M params."""

    def __init__(self, in_ch: int = 4, dims=(32, 64, 96, 160), depths=(2, 2, 3, 2)):
        self.stem_c = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_gn = nn.GroupNorm(8, dims[0])
        self.blocks: List[ResCoordBlock] = []
        c_in = dims[0]
        for s_idx, (c_out, depth) in enumerate(zip(dims, depths)):
            for b_idx in range(depth):
                stride = 2 if b_idx == 0 else 1
                self.blocks.append(ResCoordBlock(c_in, c_out, stride=stride, use_ca=(s_idx >= 1)))
                c_in = c_out
        self.out_dim = dims[-1]

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem_gn(self.stem_c(x)).silu()
        for blk in self.blocks:
            x = blk(x)
        return x


class StarBlock:
    """StarNet block (CVPR 2024): f1(x) * f2(x) projects features into implicit high-dim space."""

    def __init__(self, dim: int, mlp_ratio: int = 3):
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.f1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1)
        self.f2 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1)
        self.g = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1)
        self.dw2 = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        y = self.norm(self.dw(x))
        y = self.f1(y).relu6() * self.f2(y)
        y = self.dw2(self.g(y))
        return r + y


class StarNetS050Backbone:
    """StarNet-S050 adapted with stride-1 3x3 glyph stem. ~1.35M params."""

    def __init__(self, in_ch: int = 4, dims=(32, 64, 128, 224), depths=(2, 2, 4, 2)):
        self.stem_c1 = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_n1 = LayerNorm2d(dims[0])
        self.stem_c2 = nn.Conv2d(dims[0], dims[0], kernel_size=3, stride=2, padding=1)
        self.stem_n2 = LayerNorm2d(dims[0])
        self.downsamples = [
            None,
            (LayerNorm2d(dims[0]), nn.Conv2d(dims[0], dims[1], kernel_size=3, stride=2, padding=1)),
            (LayerNorm2d(dims[1]), nn.Conv2d(dims[1], dims[2], kernel_size=3, stride=2, padding=1)),
            (LayerNorm2d(dims[2]), nn.Conv2d(dims[2], dims[3], kernel_size=3, stride=2, padding=1)),
        ]
        self.stages = [[StarBlock(dims[i], mlp_ratio=2) for _ in range(depths[i])] for i in range(4)]
        self.final_norm = LayerNorm2d(dims[-1])
        self.out_dim = dims[-1]

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem_n1(self.stem_c1(x)).gelu()
        x = self.stem_n2(self.stem_c2(x)).gelu()
        for i in range(4):
            ds = self.downsamples[i]
            if ds is not None:
                x = ds[1](ds[0](x))
            for blk in self.stages[i]:
                x = blk(x)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Quadrant GeM Neck + Matryoshka L2 Embedding
# ---------------------------------------------------------------------------
class BNNeck1d:
    """Explicit @TinyJit-safe BatchNorm1d (BNNeck) that mathematically guarantees zero
    batch mean (mean_cos ~ 0.00, 100% immune to embedding cone collapse!) and folds
    exact affine parameters into Linear at edge export time!"""

    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.05):
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        self.running_mean = Tensor.zeros(1, dim)
        self.running_var = Tensor.ones(1, dim)
        self.running_mean.requires_grad = False
        self.running_var.requires_grad = False
        self.weight = Tensor.ones(1, dim)
        self.bias = Tensor.zeros(1, dim)
        self._pending_updates: List[Tensor] = []

    def __call__(self, x: Tensor, training: bool = True) -> Tensor:
        if training:
            mu = x.mean(axis=0, keepdim=True)
            var = (x - mu).square().mean(axis=0, keepdim=True)
            self._pending_updates = [
                self.running_mean.assign(
                    self.running_mean * (1.0 - self.momentum) + mu.detach() * self.momentum
                ),
                self.running_var.assign(
                    self.running_var * (1.0 - self.momentum) + var.detach() * self.momentum
                ),
            ]
            x_hat = (x - mu) * (var + self.eps).rsqrt()
        else:
            x_hat = (x - self.running_mean) * (self.running_var + self.eps).rsqrt()
        return x_hat * self.weight + self.bias


def _split_thirds(n: int) -> List[Tuple[int, int]]:
    """Balanced 3-way spatial split for 1x3 and 3x1 radical strips (works on 4x4, 6x6, etc.)."""
    if n <= 3:
        return [(0, min(1, n)), (min(1, n - 1), min(2, n)), (max(0, n - 1), n)]
    if n == 4:
        return [(0, 2), (1, 3), (2, 4)]
    s1 = n // 3
    s2 = (2 * n) // 3
    return [(0, s1), (s1, s2), (s2, n)]


def gem_pool2d(x: Tensor, p: float = 3.0, eps: float = 1e-6) -> Tensor:
    """Signed Generalized Mean (GeM) spatial pooling over (H, W).

    Uses smooth odd-symmetric power pooling for signed LayerNorm2d/GroupNorm
    features (default p=3.0 uses exact signed cube root with no NaN and no
    clamping away of negative channels).
    """
    if p == 3.0:
        m = (x * x * x).mean(axis=(2, 3))
        return m * (m.square() + eps).pow(-1.0 / 3.0)
    return x.clamp(eps, 1e4).pow(p).mean(axis=(2, 3)).clamp(eps, 1e12).pow(1.0 / p)


class QuadrantGeMNeck:
    """Spatial Pooling -> Linear -> BNNeck1d.

    pool_mode:
      - 'quad' (default, v2 exact): 1x1 Global + 2x2 Quadrants (5 regions, Avg+Max -> 10*C)
      - 'pyramid': 1x1 + 2x2 + 1x3 + 3x1 radical strips (11 regions, Avg+Max -> 22*C)
      - 'pyramid_gem': 1x1 + 2x2 + 1x3 + 3x1 radical strips (11 regions, Avg+GeM(p) -> 22*C)
    """

    def __init__(
        self,
        in_dim: int,
        emb_dim: int = 128,
        pool_mode: str = "quad",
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

    def __call__(self, feat: Tensor, training: bool = True) -> Tensor:
        # feat: (B, C, H, W) — works for 4x4 (64x64) AND 6x6 (96x96)!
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

        pooled = []
        if self.pool_mode == "pyramid_gem":
            for r in regions:
                pooled.append(r.mean(axis=(2, 3)))
                pooled.append(gem_pool2d(r, p=self.gem_p))
        else:
            for r in regions:
                pooled.append(r.mean(axis=(2, 3)))
                pooled.append(r.max(axis=(2, 3)))
        cat = pooled[0].cat(*pooled[1:], dim=1)
        return self.bn(self.fc(cat), training=training)  # (B, emb_dim)


def l2_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * (x.square().sum(axis=-1, keepdim=True) + eps).rsqrt()


class EpiNetEncoder:
    """Complete edge-deployable tiny epigraphy encoder (backbone + Quadrant BNNeck)."""

    def __init__(
        self,
        arch: str = "convnextv2_micro",
        in_ch: int = 4,
        emb_dim: int = 128,
        pool_mode: str = "quad",
        gem_p: float = 3.0,
    ):
        self.arch = arch
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.pool_mode = pool_mode
        if arch == "convnextv2_micro":
            self.backbone = ConvNeXtV2MicroBackbone(in_ch=in_ch)
        elif arch == "repvgg_tiny":
            self.backbone = RepVGGTinyBackbone(in_ch=in_ch)
        elif arch == "resnet_coordatt":
            self.backbone = ResNetTinyCoordAttBackbone(in_ch=in_ch)
        elif arch == "starnet_s050":
            self.backbone = StarNetS050Backbone(in_ch=in_ch)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.neck = QuadrantGeMNeck(
            self.backbone.out_dim, emb_dim=emb_dim, pool_mode=pool_mode, gem_p=gem_p
        )

    def __call__(self, x: Tensor, training: bool = False) -> Tensor:
        feat = self.backbone(x)
        emb = self.neck(feat, training=training)
        return l2_norm(emb)

    def bn_updates(self) -> List[Tensor]:
        return self.neck.bn._pending_updates

    def param_count(self) -> int:
        from tinygrad.nn.state import get_parameters

        return sum(p.numel() for p in get_parameters(self))


# ---------------------------------------------------------------------------
# Metric & Multi-Task Training Heads (Discarded at Inference!)
# ---------------------------------------------------------------------------
class SubCenterArcFaceHead:
    """Sub-Center CosFace/ArcFace (K=2) with dynamic long-tail margin & live margin_scale!

    Supports smooth margin curriculum (m_scale: 0.0 -> 1.0) via a 1-element Tensor so
    @TinyJit NEVER recompiles when ramping margin from 0.0 (cold-start symmetry breaking)
    to full dynamic margin [m_min, m_max]!
    Uses CosFace (cos_t - m) which is strictly linear, faster, and immune to sin(theta)
    gradient vanishing on 12,895 long-tail classes.
    """

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        K: int = 2,
        scale: float = 28.0,
        margin: float = 0.25,
        class_margins: Optional[Tensor] = None,
    ):
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.K = K
        self.scale = scale
        self.weight = Tensor.glorot_uniform(num_classes * K, emb_dim)
        if class_margins is not None:
            self.margins = class_margins.reshape(1, num_classes)
        else:
            self.margins = Tensor([margin]).reshape(1, 1)
        # Mutable scalar tensor for @TinyJit-safe margin curriculum (0.0 -> 1.0)
        self.m_scale = Tensor([0.0])

    def logits_and_loss(
        self,
        emb_norm: Tensor,
        labels: Tensor,
        mrl_dim: Optional[int] = None,
        label_smoothing: float = 0.01,
    ) -> Tensor:
        if mrl_dim is not None and mrl_dim < self.emb_dim:
            e = l2_norm(emb_norm[:, :mrl_dim])
            w = l2_norm(self.weight[:, :mrl_dim])
        else:
            e = emb_norm
            w = l2_norm(self.weight)
        cos_all = e @ w.T
        if self.K > 1:
            cos_t = cos_all.reshape(e.shape[0], self.num_classes, self.K).max(axis=2)
        else:
            cos_t = cos_all

        cos_t = cos_t.clamp(-0.99999, 0.99999)
        phi = cos_t - self.margins * self.m_scale
        one_hot = labels.one_hot(self.num_classes).cast(dtypes.bool)
        logits = one_hot.where(phi, cos_t) * self.scale
        return logits.sparse_categorical_crossentropy(labels, label_smoothing=label_smoothing)


class AuxiliaryIDSHead:
    """Multi-label CJKVI recursive IDS radical head (ASL) + 12-class IDC layout head."""

    def __init__(self, emb_dim: int, num_ids: int, num_idc: int = 13):
        self.ids_fc = nn.Linear(emb_dim, num_ids)
        self.idc_fc = nn.Linear(emb_dim, num_idc)

    def losses(
        self,
        emb_norm: Tensor,
        ids_targets: Tensor,
        idc_targets: Tensor,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
    ) -> Tuple[Tensor, Tensor]:
        # Asymmetric Loss (ASL, ICCV 2021) for sparse multi-label radical prediction
        logits = self.ids_fc(emb_norm)
        p = logits.sigmoid()
        p_pos = p.clamp(1e-6, 1.0)
        p_neg = (1.0 - p + clip).clamp(1e-6, 1.0)
        loss_pos = -ids_targets * p_pos.log()
        # Detach focusing weight for clean gradients
        w_neg = ((1.0 - p_neg).detach()) ** gamma_neg
        loss_neg = -(1.0 - ids_targets) * w_neg * p_neg.log()
        # Unscaled per-sample summed ASL loss; caller applies weight directly via --w-ids
        # (equivalent to legacy v2 default: w_ids=0.035 == old 0.35 * 0.10).
        ids_loss = (loss_pos + loss_neg).sum(axis=1).mean()

        idc_logits = self.idc_fc(emb_norm)
        idc_loss = idc_logits.sparse_categorical_crossentropy(idc_targets, label_smoothing=0.03)
        return ids_loss, idc_loss


def ema_cosine_distill_loss(emb_stu: Tensor, emb_teacher: Tensor) -> Tensor:
    """Clean-to-degraded / teacher-to-student cosine alignment loss: 1 - cos(stu, stopgrad(teacher))."""
    es = l2_norm(emb_stu)
    et = l2_norm(emb_teacher.detach())
    return (1.0 - (es * et).sum(axis=-1)).mean()


def rkd_kl_distill_loss(emb_stu: Tensor, emb_teacher: Tensor, temp: float = 0.07) -> Tensor:
    """Relational similarity KL divergence KL(P_teacher || P_student) over off-diagonal pairs."""
    B = emb_stu.shape[0]
    es = l2_norm(emb_stu)
    et = l2_norm(emb_teacher.detach())
    eye = Tensor.eye(B).cast(dtypes.bool)
    sim_s = eye.where(-1e4, (es @ es.T) * (1.0 / temp))
    sim_t = eye.where(-1e4, (et @ et.T) * (1.0 / temp))
    log_p_t = sim_t.log_softmax(axis=1)
    p_t = log_p_t.exp()
    log_p_s = sim_s.log_softmax(axis=1)
    return eye.where(0.0, p_t * (log_p_t - log_p_s)).sum(axis=1).mean()


def cross_book_supcon_loss(
    emb_norm: Tensor,
    labels: Tensor,
    books: Tensor,
    group_ids: Tensor,
    temp: float = 0.07,
    queue_emb: Optional[Tensor] = None,
    queue_labels: Optional[Tensor] = None,
    queue_books: Optional[Tensor] = None,
    queue_groups: Optional[Tensor] = None,
) -> Tensor:
    """Static-shape Cross-Book Supervised Contrastive Loss with alias-group masking!

    - Upweights cross-book positives (same label, DIFFERENT book) by 2.0x!
    - Masks out same-image_group_id pairs from negatives so multi-codepoint aliases
      sharing an identical bitmap are NEVER pushed apart as false hard negatives!
    - Optional detached cross-batch memory queue (queue_* with label=-1 for empty slots)
      adds hard negatives at zero inference cost.
    """
    B = emb_norm.shape[0]
    if queue_emb is not None and queue_labels is not None and queue_books is not None and queue_groups is not None:
        Q = queue_emb.shape[0]
        k_emb = emb_norm.cat(queue_emb.detach(), dim=0)
        k_lbl = labels.cat(queue_labels, dim=0)
        k_bk = books.cat(queue_books, dim=0)
        k_grp = group_ids.cat(queue_groups, dim=0)
        row_idx = Tensor.arange(B).reshape(B, 1)
        col_idx = Tensor.arange(B + Q).reshape(1, B + Q)
        eye = row_idx == col_idx
        valid_key = k_lbl.reshape(1, B + Q) >= 0
    else:
        k_emb = emb_norm
        k_lbl = labels
        k_bk = books
        k_grp = group_ids
        eye = Tensor.eye(B).cast(dtypes.bool)
        valid_key = (k_lbl.reshape(1, B) >= 0)

    M = k_emb.shape[0]
    sim = (emb_norm @ k_emb.T) * (1.0 / temp)  # (B, M)

    same_lbl = (labels.reshape(B, 1) == k_lbl.reshape(1, M)) & (~eye) & valid_key
    diff_book = books.reshape(B, 1) != k_bk.reshape(1, M)
    same_grp = group_ids.reshape(B, 1) == k_grp.reshape(1, M)

    # Denominator excludes self, empty queue slots, AND same-image alias pairs of different headwords
    valid_denom = (~eye) & valid_key & ((~same_grp) | same_lbl)

    # Numerically stable logsumexp over valid denominator
    sim_masked = valid_denom.where(sim, -1e4)
    lse = sim_masked.logsumexp(axis=1, keepdim=True)  # (B, 1)
    log_prob = sim - lse  # (B, M)

    # Positive weights: 2.0x for cross-book positives, 1.0x for same-book positives
    pos_w = same_lbl.cast(dtypes.float32) * (1.0 + diff_book.cast(dtypes.float32))
    pos_w_sum = pos_w.sum(axis=1)
    has_pos = (pos_w_sum > 0.0).cast(dtypes.float32)
    per_anchor = -(pos_w * log_prob).sum(axis=1) / pos_w_sum.clamp(1.0, 1e6)
    return (per_anchor * has_pos).sum() / has_pos.sum().clamp(1.0, 1e6)
