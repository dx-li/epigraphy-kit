"""EpiNet v4: Epigraphy-Native Architecture in tinygrad 0.14+ (pure-Rust friendly).

Designed to directly target the three measured failure modes from EpiBench v2/v3:
  1. Thin / low-ink stroke cliff (+36.6 pp PD300 / +17.1 pp CB600)
     -> StrokeCanonBlock: learned residual stroke canonicalizer (anisotropic 1x5 / 5x1 /
        3x3 + dilated 3x3 gap-bridging convs) that restores canonical stroke width and
        bridges 1-2 px breaks BEFORE encoding, with an optional paired reconstruction loss.
  2. Loss of 1-px skeletons & stroke directionality / cross-scale radical structure
     -> EpiMSLABackbone + StrokeFPN: stride-1 full-64x64 stem, anisotropic depthwise strip
        convolutions (1x5, 5x1, 3x3, dilated 3x3), GRN, and Multi-Scale Feature Pyramid
        fusing Stage 2 (16x16 endings), Stage 3 (8x8 radicals), and Stage 4 (4x4 layout)
        onto an 8x8 FPN map.
  3. Flat 128-d bottleneck causing rank 2-5 near-misses (126 CB600 misses!)
     -> EpiColBERT Head: emits BOTH a compact 128-d global embedding (fast Stage-1 ANN)
        AND M=5 learned spatial/radical slot embeddings (M x 64-d) with IDC-inspired
        spatial priors, attention-diversity regularization, auxiliary IDS/IDC supervision,
        and vectorized MaxSim / Chamfer late-interaction reranking (`colbert_maxsim_score`).

Total parameter budget: ~1.8M params (< 2 MB per-channel int8), zero exotic ops
(Conv2d, LayerNorm2d, GRN, GELU, AvgPool2d, Softmax, BNNeck1d, L2Norm only).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn


# ---------------------------------------------------------------------------
# Shared Primitive Helpers (100% tinygrad 0.14 & pure-Rust friendly)
# ---------------------------------------------------------------------------
def l2_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * (x.square().sum(axis=-1, keepdim=True) + eps).rsqrt()


def signed_gem_pool2d(x: Tensor, p: float = 3.0, eps: float = 1e-4) -> Tensor:
    """Signed cube-root GeM pooling over (H, W) -> (B, C).

    Avoids the positive-only bias of standard GeM on signed LayerNorm/GRN features,
    preventing embedding cone collapse.
    """
    if abs(p - 3.0) < 1e-6:
        m3 = x.square().mul(x).mean(axis=(2, 3))
        sign = (m3 >= 0.0).cast(m3.dtype) * 2.0 - 1.0
        return sign * (m3.abs() + eps).pow(1.0 / 3.0)
    sign_x = (x >= 0.0).cast(x.dtype) * 2.0 - 1.0
    mp = (sign_x * (x.abs() + eps).pow(p)).mean(axis=(2, 3))
    sign_m = (mp >= 0.0).cast(mp.dtype) * 2.0 - 1.0
    return sign_m * (mp.abs() + eps).pow(1.0 / p)


class LayerNorm2d:
    """Channel-wise LayerNorm over (B, C, H, W) — stateless, @TinyJit safe."""

    def __init__(self, c: int, eps: float = 1e-6):
        self.weight = Tensor.ones(1, c, 1, 1)
        self.bias = Tensor.zeros(1, c, 1, 1)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=1, keepdim=True)
        v = (x - u).square().mean(axis=1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class LayerNorm1d:
    """Feature-wise LayerNorm over (..., D) — stateless, @TinyJit safe."""

    def __init__(self, d: int, eps: float = 1e-6):
        self.weight = Tensor.ones(d)
        self.bias = Tensor.zeros(d)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class GRN:
    """Global Response Normalization (ConvNeXt V2) — prevents channel collapse."""

    def __init__(self, c: int, eps: float = 1e-6):
        self.gamma = Tensor.zeros(1, c, 1, 1)
        self.beta = Tensor.zeros(1, c, 1, 1)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        gx = (x.square().sum(axis=(2, 3), keepdim=True) + self.eps).sqrt()
        nx = gx / (gx.mean(axis=1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class BNNeck1d:
    """Explicit @TinyJit-safe BatchNorm1d keeping mean_cos ~ 0.00."""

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


# ---------------------------------------------------------------------------
# 1. Learned Residual Stroke Canonicalizer (attacks thin/low-ink cliff!)
# ---------------------------------------------------------------------------
class AnisoStrokeBlock:
    """Anisotropic depthwise strip-conv block aligned with brush/chisel strokes.

    Parallel depthwise branches:
      - 3x3 local isotropic  (diagonals, corners, junctions, stroke endings)
      - 1x5 horizontal strip (horizontal strokes `橫` & horizontal gap bridging)
      - 5x1 vertical strip   (vertical strokes `豎` & vertical gap bridging)
      - 3x3 dilated (d=2)    (bridges 1-2 px dry-stamp / erosion gaps)
    Followed by LayerNorm2d -> 1x1 expand -> GELU -> GRN -> 1x1 project + residual.
    """

    def __init__(self, dim: int, expand: int = 2, use_grn: bool = True):
        self.dw_3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw_1x5 = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim)
        self.dw_5x1 = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim)
        self.dw_d3 = nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim)
        self.norm = LayerNorm2d(dim)
        hidden = dim * expand
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.grn = GRN(hidden) if use_grn else None
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        y = self.dw_3x3(x) + self.dw_1x5(x) + self.dw_5x1(x) + self.dw_d3(x)
        y = self.norm(y)
        y = self.pw1(y).gelu()
        if self.grn is not None:
            y = self.grn(y)
        y = self.pw2(y)
        return r + y


class StrokeCanonBlock:
    """Tiny learned residual stroke canonicalizer (~50k params).

    Takes degraded/thin/thick `in_ch` geometric input at full 64x64 resolution and
    predicts a gated residual correction that normalizes stroke width and bridges
    small 1-2 px chisel/rubbing breaks before backbone encoding.
    """

    def __init__(self, in_ch: int = 6, hidden: int = 48, num_blocks: int = 2):
        self.in_ch = in_ch
        self.hidden = hidden
        self.enc = nn.Conv2d(in_ch, hidden, kernel_size=3, stride=1, padding=1)
        self.enc_norm = LayerNorm2d(hidden)
        self.blocks = [AnisoStrokeBlock(hidden, expand=2, use_grn=False) for _ in range(num_blocks)]
        self.refine = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1)
        self.refine_norm = LayerNorm2d(hidden)
        self.dec = nn.Conv2d(hidden, in_ch, kernel_size=1)
        # Learnable per-channel residual gate initialized near zero for stable start
        self.gate = Tensor.full((1, in_ch, 1, 1), 0.10)

    def __call__(self, x: Tensor) -> Tensor:
        h = self.enc_norm(self.enc(x)).gelu()
        for blk in self.blocks:
            h = blk(h)
        h = self.refine_norm(self.refine(h)).gelu()
        delta = self.dec(h)
        return x + self.gate.tanh() * delta

    @staticmethod
    def reconstruction_loss(
        x_canon: Tensor,
        x_clean: Tensor,
        fg_weight: float = 3.0,
    ) -> Tensor:
        """Foreground-weighted Smooth-L1 canonicalization loss against clean paired target.

        Emphasizes stroke/skeleton pixels (ch 0 > 0.35 or ch 1 > 0.25) so thin strokes
        are actively restored rather than washed out by background pixels.
        """
        diff = x_canon - x_clean.detach()
        abs_d = diff.abs()
        smooth = (abs_d < 0.1).where(0.5 * abs_d.square() / 0.1, abs_d - 0.05)
        fg_mask = (x_clean[:, :1, :, :] > 0.35).cast(dtypes.float32)
        if x_clean.shape[1] >= 2:
            skel_mask = (x_clean[:, 1:2, :, :] > 0.25).cast(dtypes.float32)
            fg_mask = fg_mask.maximum(skel_mask)
        w = 1.0 + (fg_weight - 1.0) * fg_mask
        return (smooth * w).mean()


# ---------------------------------------------------------------------------
# 2. Stride-1 Anisotropic Multi-Scale Backbone + StrokeFPN
# ---------------------------------------------------------------------------
class _Downsample:
    def __init__(self, in_c: int, out_c: int):
        self.norm = LayerNorm2d(in_c)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.conv(self.norm(x))


def _upsample_2x_nearest(x: Tensor) -> Tensor:
    """Exact 2x nearest-neighbor upsample for (B, C, H, W) using tinygrad reshape/expand."""
    b, c, h, w = x.shape
    return (
        x.reshape(b, c, h, 1, w, 1)
        .expand(b, c, h, 2, w, 2)
        .reshape(b, c, h * 2, w * 2)
    )


class EpiMSLABackbone:
    """Stride-1 high-res anisotropic backbone with StrokeFPN multi-scale fusion.

    Spatial progression for 64x64 input:
      stem   (64x64, c=32)  -> preserves 1-px skeleton & endpoints at native resolution
      stage1 (32x32, c=48)
      stage2 (16x16, c=96)  -> f2 (stroke endings, tiny dots, thin hooks)
      stage3 (8x8,   c=160) -> f3 (radicals, loops, crossings)
      stage4 (4x4,   c=224) -> f4 (global enclosure & character layout)
      StrokeFPN -> fuses (f2↓, f3, f4↑) into crisp (B, fpn_dim=128, 8, 8) feature map!
    """

    def __init__(
        self,
        in_ch: int = 6,
        dims: Tuple[int, int, int, int] = (48, 96, 160, 224),
        depths: Tuple[int, int, int, int] = (2, 2, 3, 2),
        fpn_dim: int = 128,
    ):
        stem_c = 32
        self.dims = dims
        self.fpn_dim = fpn_dim

        # Full-resolution stride-1 glyph stem (no early 32x32 decimation!)
        self.stem_conv = nn.Conv2d(in_ch, stem_c, kernel_size=3, stride=1, padding=1)
        self.stem_norm = LayerNorm2d(stem_c)
        self.stem_blk = AnisoStrokeBlock(stem_c, expand=2, use_grn=True)

        self.downsamples = [
            _Downsample(stem_c, dims[0]),
            _Downsample(dims[0], dims[1]),
            _Downsample(dims[1], dims[2]),
            _Downsample(dims[2], dims[3]),
        ]
        self.stages = [
            [AnisoStrokeBlock(dims[i], expand=2, use_grn=True) for _ in range(depths[i])]
            for i in range(4)
        ]

        # StrokeFPN lateral projections -> unified 8x8 map
        self.lat2 = nn.Conv2d(dims[1], fpn_dim, kernel_size=1)
        self.lat2_n = LayerNorm2d(fpn_dim)
        self.lat3 = nn.Conv2d(dims[2], fpn_dim, kernel_size=1)
        self.lat3_n = LayerNorm2d(fpn_dim)
        self.lat4 = nn.Conv2d(dims[3], fpn_dim, kernel_size=1)
        self.lat4_n = LayerNorm2d(fpn_dim)

        self.fpn_smooth = nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, stride=1, padding=1)
        self.fpn_norm = LayerNorm2d(fpn_dim)

    def __call__(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.stem_norm(self.stem_conv(x)).gelu()
        x = self.stem_blk(x)  # (B, 32, 64, 64)

        feats: List[Tensor] = []
        for i in range(4):
            x = self.downsamples[i](x)
            for blk in self.stages[i]:
                x = blk(x)
            feats.append(x)

        _, f2, f3, f4 = feats
        # Align all 3 scales to 8x8: f2 (16x16->8x8), f3 (8x8), f4 (4x4->8x8)
        p2 = self.lat2_n(self.lat2(f2.avg_pool2d(kernel_size=2, stride=2)))
        p3 = self.lat3_n(self.lat3(f3))
        p4 = self.lat4_n(self.lat4(_upsample_2x_nearest(f4)))
        fpn = self.fpn_norm(self.fpn_smooth(p2 + p3 + p4)).gelu()  # (B, 128, 8, 8)
        return fpn, f4


# ---------------------------------------------------------------------------
# 3. Radical-Aware Global Pyramid Head + EpiColBERT Slot Late-Interaction Head
# ---------------------------------------------------------------------------
def _make_idc_slot_priors(num_slots: int, h: int = 8, w: int = 8) -> np.ndarray:
    """Create soft 2D Gaussian spatial priors matching Chinese IDC radical regions.

    For num_slots=5: top-left, top-right, bottom-left, bottom-right, center (enclosure core).
    For other counts: evenly spaced around a ring + center.
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    if num_slots == 5:
        centers = [(-0.45, -0.45), (-0.45, 0.45), (0.45, -0.45), (0.45, 0.45), (0.0, 0.0)]
    elif num_slots == 4:
        centers = [(-0.45, -0.45), (-0.45, 0.45), (0.45, -0.45), (0.45, 0.45)]
    else:
        centers = []
        for s in range(num_slots):
            if s == num_slots - 1:
                centers.append((0.0, 0.0))
            else:
                ang = 2.0 * math.pi * s / max(1, num_slots - 1)
                centers.append((0.5 * math.sin(ang), 0.5 * math.cos(ang)))
    priors = np.zeros((1, num_slots, h, w), dtype=np.float32)
    sigma2 = 0.55 ** 2
    for s, (cy, cx) in enumerate(centers):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        priors[0, s] = 0.5 * np.exp(-d2 / (2.0 * sigma2))
    return priors


class RadicalPyramidHead:
    """1x1 + 2x2 + overlapping 1x3 + 3x1 (11 regions) Signed-GeM -> Linear -> BNNeck1d."""

    def __init__(self, in_dim: int = 128, emb_dim: int = 128, gem_p: float = 3.0):
        self.in_dim = in_dim
        self.emb_dim = emb_dim
        self.gem_p = gem_p
        # 1 global + 4 quadrants + 3 horizontal bands + 3 vertical bands = 11 regions
        self.fc = nn.Linear(in_dim * 11, emb_dim, bias=False)
        self.bn = BNNeck1d(emb_dim)

    def __call__(self, feat: Tensor, training: bool = True) -> Tensor:
        h, w = feat.shape[2], feat.shape[3]
        hm, wm = h // 2, w // 2
        # Clean overlapping thirds for 8x8 -> [0:3], [2:6], [5:8] (scales to any H, W >= 3)
        h1, h2 = max(1, round(h * 3 / 8)), min(h, round(h * 5 / 8))
        h_mid0, h_mid1 = max(0, h // 4), min(h, h - h // 4)
        w1, w2 = max(1, round(w * 3 / 8)), min(w, round(w * 5 / 8))
        w_mid0, w_mid1 = max(0, w // 4), min(w, w - w // 4)

        regions = [
            feat,
            feat[:, :, :hm, :wm],
            feat[:, :, :hm, wm:],
            feat[:, :, hm:, :wm],
            feat[:, :, hm:, wm:],
            feat[:, :, :h1, :],
            feat[:, :, h_mid0:h_mid1, :],
            feat[:, :, h2:, :],
            feat[:, :, :, :w1],
            feat[:, :, :, w_mid0:w_mid1],
            feat[:, :, :, w2:],
        ]
        pooled = [signed_gem_pool2d(r, p=self.gem_p) for r in regions]
        cat = pooled[0].cat(*pooled[1:], dim=1)  # (B, 11 * in_dim)
        return l2_norm(self.bn(self.fc(cat), training=training))


class EpiColBERTHead:
    """Spatial/Radical-Slot Late-Interaction Head emitting M x slot_dim L2-normed vectors.

    Produces attention masks A: (B, M, H*W) over the 2D FPN map (seeded with soft IDC
    spatial priors) and pools value-projected radical descriptors V: (B, slot_dim, H*W)
    into compact slot vectors S: (B, M, slot_dim).
    """

    def __init__(
        self,
        in_dim: int = 128,
        num_slots: int = 5,
        slot_dim: int = 64,
        spatial_hw: Tuple[int, int] = (8, 8),
    ):
        self.in_dim = in_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.attn_conv = nn.Conv2d(in_dim, num_slots, kernel_size=1)
        self.val_conv = nn.Conv2d(in_dim, slot_dim, kernel_size=1, bias=False)
        self.slot_norm = LayerNorm1d(slot_dim)
        # Learnable IDC spatial prior bias over the 8x8 FPN grid
        self.slot_pos = Tensor(_make_idc_slot_priors(num_slots, spatial_hw[0], spatial_hw[1]))

    def __call__(self, fpn: Tensor) -> Tuple[Tensor, Tensor]:
        """Return (slot_embs: (B, M, slot_dim), attn_masks: (B, M, H*W))."""
        b, _, h, w = fpn.shape
        hw = h * w
        pos = self.slot_pos
        if pos.shape[2] != h or pos.shape[3] != w:
            pos = Tensor(_make_idc_slot_priors(self.num_slots, h, w))
        logits = self.attn_conv(fpn) + pos  # (B, M, H, W)
        attn = logits.reshape(b, self.num_slots, hw).softmax(axis=-1)  # (B, M, HW)
        val = self.val_conv(fpn).reshape(b, self.slot_dim, hw)  # (B, D, HW)
        slots = attn @ val.permute(0, 2, 1)  # (B, M, D)
        slots = l2_norm(self.slot_norm(slots))
        return slots, attn


def slot_diversity_loss(attn: Tensor) -> Tensor:
    """Orthogonality penalty on normalized slot attention masks to prevent slot collapse."""
    _, m, _ = attn.shape
    a_norm = l2_norm(attn)
    gram = a_norm @ a_norm.permute(0, 2, 1)  # (B, M, M)
    eye = Tensor.eye(m, dtype=dtypes.float32).reshape(1, m, m)
    off_diag = gram * (1.0 - eye)
    return off_diag.square().sum(axis=(1, 2)).mean() / float(max(1, m * (m - 1)))


# ---------------------------------------------------------------------------
# 4. Complete EpiNet v4 Encoder + Slot-Aware Auxiliary Training Head
# ---------------------------------------------------------------------------
class EpiNetV4:
    """Complete EpiNet v4 encoder (< 2M params, edge-ready).

    Outputs a dict containing:
      - `global_emb`: (B, 128) L2-normalized embedding for fast Stage-1 ANN search
      - `slots`:      (B, M, 64) L2-normalized radical-slot embeddings for Stage-2 MaxSim
      - `slot_attn`:  (B, M, H*W) spatial slot attention masks (for diversity reg)
      - `x_canon`:    (B, in_ch, H, W) canonicalized geometric input (for recon aux loss)
    """

    def __init__(
        self,
        in_ch: int = 6,
        global_dim: int = 128,
        num_slots: int = 5,
        slot_dim: int = 64,
        canon_hidden: int = 48,
        canon_blocks: int = 2,
        dims: Tuple[int, int, int, int] = (48, 96, 160, 224),
        depths: Tuple[int, int, int, int] = (2, 2, 3, 2),
        fpn_dim: int = 128,
    ):
        self.in_ch = in_ch
        self.global_dim = global_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim

        self.canonicalizer = StrokeCanonBlock(in_ch=in_ch, hidden=canon_hidden, num_blocks=canon_blocks)
        self.backbone = EpiMSLABackbone(in_ch=in_ch, dims=dims, depths=depths, fpn_dim=fpn_dim)
        self.global_head = RadicalPyramidHead(in_dim=fpn_dim, emb_dim=global_dim, gem_p=3.0)
        self.colbert_head = EpiColBERTHead(
            in_dim=fpn_dim, num_slots=num_slots, slot_dim=slot_dim, spatial_hw=(8, 8)
        )

    def __call__(self, x: Tensor, training: bool = False) -> Dict[str, Tensor]:
        x_canon = self.canonicalizer(x)
        fpn, _ = self.backbone(x_canon)
        global_emb = self.global_head(fpn, training=training)
        slots, slot_attn = self.colbert_head(fpn)
        return {
            "global_emb": global_emb,
            "slots": slots,
            "slot_attn": slot_attn,
            "x_canon": x_canon,
        }

    def bn_updates(self) -> List[Tensor]:
        return self.global_head.bn._pending_updates

    def param_count(self) -> int:
        from tinygrad.nn.state import get_parameters

        return sum(p.numel() for p in get_parameters(self))

    def param_breakdown(self) -> Dict[str, int]:
        from tinygrad.nn.state import get_parameters

        return {
            "canonicalizer": sum(p.numel() for p in get_parameters(self.canonicalizer)),
            "backbone_fpn": sum(p.numel() for p in get_parameters(self.backbone)),
            "global_head": sum(p.numel() for p in get_parameters(self.global_head)),
            "colbert_head": sum(p.numel() for p in get_parameters(self.colbert_head)),
            "total": self.param_count(),
        }


class EpiColBERTSlotAuxHead:
    """Training-only IDS multi-label ASL (per-slot max-pool) + IDC layout CE head.

    Discarded completely at inference — zero edge memory cost!
    Supervising the *max over slots* for each IDS radical forces individual slots
    to specialize on distinct compositional components (木, 水, 口, 門, ...).
    """

    def __init__(self, slot_dim: int, num_ids: int, num_idc: int = 13, global_dim: int = 128):
        self.slot_ids_fc = nn.Linear(slot_dim, num_ids)
        self.idc_fc = nn.Linear(global_dim, num_idc)

    def losses(
        self,
        slots: Tensor,
        global_emb: Tensor,
        ids_targets: Tensor,
        idc_targets: Tensor,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
    ) -> Tuple[Tensor, Tensor]:
        slot_logits = self.slot_ids_fc(slots).max(axis=1)  # (B, num_ids)
        p = slot_logits.sigmoid()
        p_pos = p.clamp(1e-6, 1.0)
        p_neg = (1.0 - p + clip).clamp(1e-6, 1.0)
        loss_pos = -ids_targets * p_pos.log()
        w_neg = ((1.0 - p_neg).detach()) ** gamma_neg
        loss_neg = -(1.0 - ids_targets) * w_neg * p_neg.log()
        ids_loss = (loss_pos + loss_neg).sum(axis=1).mean() * 0.15

        idc_logits = self.idc_fc(global_emb)
        idc_loss = idc_logits.sparse_categorical_crossentropy(idc_targets, label_smoothing=0.03)
        return ids_loss, idc_loss


# ---------------------------------------------------------------------------
# 5. Vectorized ColBERT MaxSim / Chamfer Late-Interaction Scorer (NumPy)
# ---------------------------------------------------------------------------
def colbert_maxsim_score(
    q_slots: np.ndarray,
    g_slots: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Compute vectorized ColBERT MaxSim (or symmetric Chamfer) score between slot embeddings.

    Supports:
      - single pair:   (M, D) vs (M, D)       -> scalar float32
      - 1-vs-N pool:   (M, D) vs (N, M, D)    -> (N,)
      - batched pairs: (B, M, D) vs (B, M, D) -> (B,)
    """
    q = np.asarray(q_slots, dtype=np.float32)
    g = np.asarray(g_slots, dtype=np.float32)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8)

    if q.ndim == 2 and g.ndim == 2:
        sim = q @ g.T
        q2g = sim.max(axis=1).mean()
        if symmetric:
            g2q = sim.max(axis=0).mean()
            return np.float32(0.5 * (q2g + g2q))
        return np.float32(q2g)

    if q.ndim == 2 and g.ndim == 3:
        sim = np.einsum("md,nkd->nmk", q, g)
        q2g = sim.max(axis=2).mean(axis=1)
        if symmetric:
            g2q = sim.max(axis=1).mean(axis=1)
            return (0.5 * (q2g + g2q)).astype(np.float32)
        return q2g.astype(np.float32)

    if q.ndim == 3 and g.ndim == 3 and q.shape[0] == g.shape[0]:
        sim = np.einsum("bmd,bkd->bmk", q, g)
        q2g = sim.max(axis=2).mean(axis=1)
        if symmetric:
            g2q = sim.max(axis=1).mean(axis=1)
            return (0.5 * (q2g + g2q)).astype(np.float32)
        return q2g.astype(np.float32)

    raise ValueError(f"Unsupported shapes for colbert_maxsim_score: q={q.shape}, g={g.shape}")


def colbert_maxsim_matrix(
    q_slots: np.ndarray,
    g_slots: np.ndarray,
    symmetric: bool = True,
    chunk: int = 128,
) -> np.ndarray:
    """Compute full (N_q, N_g) ColBERT MaxSim similarity matrix in memory-safe chunks."""
    q = np.asarray(q_slots, dtype=np.float32)
    g = np.asarray(g_slots, dtype=np.float32)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8)

    n_q, n_g = q.shape[0], g.shape[0]
    out = np.empty((n_q, n_g), dtype=np.float32)
    for i0 in range(0, n_q, chunk):
        i1 = min(n_q, i0 + chunk)
        sim = np.einsum("cmd,nkd->cnmk", q[i0:i1], g)
        q2g = sim.max(axis=3).mean(axis=2)
        if symmetric:
            g2q = sim.max(axis=2).mean(axis=2)
            out[i0:i1] = 0.5 * (q2g + g2q)
        else:
            out[i0:i1] = q2g
    return out


def rerank_global_with_colbert(
    q_global: np.ndarray,
    g_global: np.ndarray,
    q_slots: np.ndarray,
    g_slots: np.ndarray,
    top_k: int = 50,
    w_colbert: float = 0.45,
    symmetric: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-stage retrieval: fast Stage-1 global cosine -> Stage-2 ColBERT MaxSim rerank."""
    qg = q_global.astype(np.float32)
    qg = qg / (np.linalg.norm(qg, axis=1, keepdims=True) + 1e-8)
    gg = g_global.astype(np.float32)
    gg = gg / (np.linalg.norm(gg, axis=1, keepdims=True) + 1e-8)

    n_q = len(qg)
    k_eff = min(top_k, len(gg))
    out_idx = np.empty((n_q, k_eff), dtype=np.int32)
    out_scr = np.empty((n_q, k_eff), dtype=np.float32)

    sims = qg @ gg.T
    for i in range(n_q):
        cand = np.argpartition(sims[i], -k_eff)[-k_eff:]
        s_glob = sims[i, cand]
        s_col = colbert_maxsim_score(q_slots[i], g_slots[cand], symmetric=symmetric)
        fused = (1.0 - w_colbert) * s_glob + w_colbert * s_col
        order = np.argsort(-fused)
        out_idx[i] = cand[order]
        out_scr[i] = fused[order]
    return out_idx, out_scr
