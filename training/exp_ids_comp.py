"""EpiIDSComp: Compositional IDC-Routed Radical-Tree Encoder (tinygrad 0.14+).

Creative thesis
---------------
On EpiBench (#68), rare 1-book headwords drop to 15.0% (CB600) / 0.0% (PD300) R@1
while >10-book headwords reach 76.9% R@1 / 100.0% R@5. Flat global-pooling encoders
memorize whole-glyph prototypes and starve rare radical combinations of positives.

Human epigraphers decipher rare/unseen characters compositionally:
  1. Parse the glyph's Ideographic Description Character (IDC) layout operator
     (atomic, ⿰, ⿱, ⿲, ⿳, ⿴, ⿵, ⿶, ⿷, ⿸, ⿹, ⿺).
  2. Attend to layout-specific spatial sub-regions to extract explicit child-radical
     embeddings (r_1, r_2, [r_3]) through a *shared* radical encoder.
  3. Compose (op_emb, r_1, r_2, r_3) via a residual gated bilinear/MLP tree mixer.

Because radical extraction and classification are weight-shared across all slots,
a rare character built from familiar radicals inherits a strong compositional
embedding even with 1-shot or 0-shot whole-character supervision.

All normalization layers are stateless (LayerNorm2d / LayerNorm) so the model is
CUDA/Metal/@TinyJit friendly with zero BatchNorm running-stat drift.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters

from training.epinet_models import (
    ConvNeXtV2Block,
    LayerNorm2d,
    SubCenterArcFaceHead,
    l2_norm,
)

# 12 standard CJKVI IDC classes (0 = atomic / indivisible, 1..11 = structured layouts)
IDC_CLASSES: Tuple[str, ...] = (
    "atomic",  # 0: single indivisible component
    "⿰",      # 1: left-to-right (2 slots)
    "⿱",      # 2: above-to-below (2 slots)
    "⿲",      # 3: left-middle-right (3 slots)
    "⿳",      # 4: above-middle-below (3 slots)
    "⿴",      # 5: full surround (outer / inner)
    "⿵",      # 6: surround from above (∩ / inner)
    "⿶",      # 7: surround from below (∪ / inner)
    "⿷",      # 8: surround from left (⊂ / inner)
    "⿸",      # 9: surround from upper-left (┌ / inner)
    "⿹",      # 10: surround from upper-right (┐ / inner)
    "⿺",      # 11: surround from lower-left (└ / inner)
)
NUM_IDC_CLASSES: int = len(IDC_CLASSES)  # 12
NUM_SLOTS: int = 3  # (r_1, r_2, r_3)

# Binary table indicating which of the 3 radical slots are active for each IDC operator.
SLOT_ACTIVE_NP: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],  # 0: atomic
        [1.0, 1.0, 0.0],  # 1: ⿰
        [1.0, 1.0, 0.0],  # 2: ⿱
        [1.0, 1.0, 1.0],  # 3: ⿲
        [1.0, 1.0, 1.0],  # 4: ⿳
        [1.0, 1.0, 0.0],  # 5: ⿴
        [1.0, 1.0, 0.0],  # 6: ⿵
        [1.0, 1.0, 0.0],  # 7: ⿶
        [1.0, 1.0, 0.0],  # 8: ⿷
        [1.0, 1.0, 0.0],  # 9: ⿸
        [1.0, 1.0, 0.0],  # 10: ⿹
        [1.0, 1.0, 0.0],  # 11: ⿺
    ],
    dtype=np.float32,
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _norm_mask(m: np.ndarray) -> np.ndarray:
    s = float(m.sum())
    if s <= 1e-8:
        return np.zeros_like(m, dtype=np.float32)
    return (m / s).astype(np.float32)


def build_idc_layout_masks_np(
    h: int,
    w: int,
    sharpness: float = 8.0,
) -> np.ndarray:
    """Construct canonical normalized spatial masks of shape (12, 3, H, W).

    Invariant:
      - For every active slot s of IDC operator k, sum_{y,x} masks[k, s, y, x] == 1.0.
      - For every inactive slot s of IDC operator k, masks[k, s, :, :] == 0.0.
    """
    ys = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")  # (H, W) in (0, 1)

    masks = np.zeros((NUM_IDC_CLASSES, NUM_SLOTS, h, w), dtype=np.float32)
    ones = np.ones((h, w), dtype=np.float32)

    # 0: atomic (full glyph in slot 0)
    masks[0, 0] = _norm_mask(ones)

    # 1: ⿰ left / right halves
    left = _sigmoid_np(sharpness * (0.5 - xx))
    right = _sigmoid_np(sharpness * (xx - 0.5))
    masks[1, 0] = _norm_mask(left)
    masks[1, 1] = _norm_mask(right)

    # 2: ⿱ top / bottom halves
    top = _sigmoid_np(sharpness * (0.5 - yy))
    bottom = _sigmoid_np(sharpness * (yy - 0.5))
    masks[2, 0] = _norm_mask(top)
    masks[2, 1] = _norm_mask(bottom)

    # 3: ⿲ left / middle / right thirds
    l3 = _sigmoid_np(sharpness * ((1.0 / 3.0) - xx))
    r3 = _sigmoid_np(sharpness * (xx - (2.0 / 3.0)))
    m3 = np.clip(1.0 - l3 - r3, 0.02, 1.0)
    masks[3, 0] = _norm_mask(l3)
    masks[3, 1] = _norm_mask(m3)
    masks[3, 2] = _norm_mask(r3)

    # 4: ⿳ top / middle / bottom thirds
    t3 = _sigmoid_np(sharpness * ((1.0 / 3.0) - yy))
    b3 = _sigmoid_np(sharpness * (yy - (2.0 / 3.0)))
    c3 = np.clip(1.0 - t3 - b3, 0.02, 1.0)
    masks[4, 0] = _norm_mask(t3)
    masks[4, 1] = _norm_mask(c3)
    masks[4, 2] = _norm_mask(b3)

    # Helper distances from each border in [0, 1]
    d_left = xx
    d_right = 1.0 - xx
    d_top = yy
    d_bottom = 1.0 - yy

    def _surround_pair(inner_score: np.ndarray, thresh: float = 0.28) -> Tuple[np.ndarray, np.ndarray]:
        inner = _sigmoid_np(sharpness * 1.2 * (inner_score - thresh))
        outer = _sigmoid_np(sharpness * 1.2 * (thresh - inner_score))
        return _norm_mask(outer), _norm_mask(inner)

    # 5: ⿴ full surround (outer ring / inner core)
    full_inner = np.minimum(np.minimum(d_left, d_right), np.minimum(d_top, d_bottom))
    masks[5, 0], masks[5, 1] = _surround_pair(full_inner, thresh=0.22)

    # 6: ⿵ surround from above (open at bottom)
    above_inner = np.minimum(np.minimum(d_left, d_right), d_top)
    masks[6, 0], masks[6, 1] = _surround_pair(above_inner, thresh=0.25)

    # 7: ⿶ surround from below (open at top)
    below_inner = np.minimum(np.minimum(d_left, d_right), d_bottom)
    masks[7, 0], masks[7, 1] = _surround_pair(below_inner, thresh=0.25)

    # 8: ⿷ surround from left (open at right)
    left_inner = np.minimum(np.minimum(d_top, d_bottom), d_left)
    masks[8, 0], masks[8, 1] = _surround_pair(left_inner, thresh=0.25)

    # 9: ⿸ surround from upper-left (open at bottom-right)
    ul_inner = np.minimum(d_top, d_left)
    masks[9, 0], masks[9, 1] = _surround_pair(ul_inner, thresh=0.28)

    # 10: ⿹ surround from upper-right (open at bottom-left)
    ur_inner = np.minimum(d_top, d_right)
    masks[10, 0], masks[10, 1] = _surround_pair(ur_inner, thresh=0.28)

    # 11: ⿺ surround from lower-left (open at top-right)
    ll_inner = np.minimum(d_bottom, d_left)
    masks[11, 0], masks[11, 1] = _surround_pair(ll_inner, thresh=0.28)

    return masks


class LayerNorm1d:
    """Stateless 1D LayerNorm over the last dimension (tinygrad @TinyJit safe)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim)
        self.bias = Tensor.zeros(dim)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class SpatialRadicalBackbone:
    """Compact ConvNeXtV2-Micro backbone preserving an 8x8 spatial radical map for 64x64 glyphs.

    Stride-1 3x3 stem preserves 1px epigraphic strokes, followed by 3 downsampling stages
    (64 -> 32 -> 16 -> 8). Retaining an 8x8 map (instead of 4x4) keeps 3-part (⿲/⿳)
    and surround (⿴) inner/outer spatial regions cleanly separable.
    """

    def __init__(
        self,
        in_ch: int = 4,
        dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
        depths: Tuple[int, int, int, int] = (2, 2, 3, 2),
        expand: int = 3,
    ):
        self.dims = dims
        self.out_dim = dims[-1]

        # Stride-1 stem + first stride-2 downsampling
        self.stem_c1 = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_n1 = LayerNorm2d(dims[0])
        self.stem_c2 = nn.Conv2d(dims[0], dims[0], kernel_size=3, stride=2, padding=1)
        self.stem_n2 = LayerNorm2d(dims[0])

        # Stage 0 stays at H/2; stages 1 and 2 downsample to H/4 and H/8; stage 3 refines at H/8.
        self.downsamples = [
            None,
            (LayerNorm2d(dims[0]), nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2)),
            (LayerNorm2d(dims[1]), nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2)),
            (LayerNorm2d(dims[2]), nn.Conv2d(dims[2], dims[3], kernel_size=1, stride=1)),
        ]
        self.stages = [
            [ConvNeXtV2Block(dims[i], expand=expand) for _ in range(depths[i])]
            for i in range(4)
        ]
        self.final_norm = LayerNorm2d(dims[-1])

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem_n1(self.stem_c1(x)).gelu()
        x = self.stem_n2(self.stem_c2(x)).gelu()
        for i in range(4):
            ds = self.downsamples[i]
            if ds is not None:
                x = ds[1](ds[0](x))
            for blk in self.stages[i]:
                x = blk(x)
        return self.final_norm(x)  # (B, out_dim, H/8, W/8)


class IDCSpatialRouter:
    """Differentiable IDC layout predictor & layout-specific spatial radical extractor.

    For a spatial radical map ``feat`` of shape ``(B, C, H, W)``:
      1. Predicts soft probabilities ``op_probs`` over the 12 standard CJKVI IDC layouts.
      2. Mixes canonical normalized spatial masks ``(12, 3, H, W)`` weighted by ``op_probs``.
      3. Applies a tiny content-aware spatial gate (renormalized per active slot) so the
         router can shift boundaries for asymmetric radicals (e.g. narrow 氵 vs wide 木).
      4. Extracts explicit child-radical embeddings ``(r_1, r_2, r_3)`` via a single batched
         matmul and projects them with a *shared* radical encoder.
    """

    def __init__(
        self,
        in_dim: int,
        slot_dim: int = 128,
        num_idc: int = NUM_IDC_CLASSES,
        num_slots: int = NUM_SLOTS,
        sharpness: float = 8.0,
        temperature: float = 1.0,
        use_content_gate: bool = True,
    ):
        self.in_dim = in_dim
        self.slot_dim = slot_dim
        self.num_idc = num_idc
        self.num_slots = num_slots
        self.sharpness = sharpness
        self.temperature = temperature
        self.use_content_gate = use_content_gate

        # Global descriptor (Avg + Max = 2*C) -> IDC layout logits
        self.op_fc1 = nn.Linear(in_dim * 2, in_dim)
        self.op_norm = LayerNorm1d(in_dim)
        self.op_fc2 = nn.Linear(in_dim, num_idc)

        # Lightweight content-aware spatial boundary adjustment (1x1 conv)
        if use_content_gate:
            self.gate_conv = nn.Conv2d(in_dim, num_slots, kernel_size=1)
        else:
            self.gate_conv = None

        # Weight-shared slot radical projector for compositional transfer across positions
        self.rad_proj = nn.Linear(in_dim, slot_dim)
        self.rad_norm = LayerNorm1d(slot_dim)

        self._mask_cache: Dict[Tuple[int, int], Tensor] = {}
        self._slot_active_table: Optional[Tensor] = None

    def _get_canonical_masks(self, h: int, w: int) -> Tensor:
        key = (h, w)
        if key not in self._mask_cache:
            arr = build_idc_layout_masks_np(h, w, sharpness=self.sharpness)
            t = Tensor(arr)
            t.requires_grad = False
            self._mask_cache[key] = t
        return self._mask_cache[key]

    def _get_slot_active_table(self) -> Tensor:
        if self._slot_active_table is None:
            t = Tensor(SLOT_ACTIVE_NP)
            t.requires_grad = False
            self._slot_active_table = t
        return self._slot_active_table

    def __call__(
        self, feat: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Route spatial radical map into child-radical embeddings.

        Returns:
            op_logits:     (B, 12)
            op_probs:      (B, 12)
            radical_slots: (B, 3, slot_dim)
            routed_masks:  (B, 3, H, W)  (sum over H,W == slot_active[b, s])
            slot_active:   (B, 3)
        """
        b, c, h, w = feat.shape

        # 1. Predict soft IDC operator probabilities
        g_avg = feat.mean(axis=(2, 3))
        g_max = feat.max(axis=(2, 3))
        g = g_avg.cat(g_max, dim=1)  # (B, 2*C)
        op_h = self.op_norm(self.op_fc1(g)).gelu()
        op_logits = self.op_fc2(op_h)  # (B, 12)
        op_probs = (op_logits * (1.0 / self.temperature)).softmax(axis=-1)

        # 2. Mix canonical layout masks: (B, 12) @ (12, 3*H*W) -> (B, 3, H, W)
        base_masks = self._get_canonical_masks(h, w).reshape(self.num_idc, self.num_slots * h * w)
        routed_masks = (op_probs @ base_masks).reshape(b, self.num_slots, h, w)
        slot_active = op_probs @ self._get_slot_active_table()  # (B, 3)

        # 3. Optional content-aware spatial refinement preserving exact sum == slot_active
        if self.gate_conv is not None:
            content_w = 0.5 + self.gate_conv(feat).sigmoid()  # in (0.5, 1.5)
            refined = routed_masks * content_w
            denom = refined.sum(axis=(2, 3), keepdim=True).clamp(1e-6, 1e6)
            routed_masks = (refined / denom) * slot_active.reshape(b, self.num_slots, 1, 1)

        # 4. Extract child-radical vectors via batched matmul: (B, 3, H*W) @ (B, H*W, C) -> (B, 3, C)
        masks_flat = routed_masks.reshape(b, self.num_slots, h * w)
        feat_flat = feat.reshape(b, c, h * w).transpose(1, 2)
        raw_slots = masks_flat @ feat_flat  # (B, 3, C)

        # Shared radical projection + gating by slot activity
        radical_slots = self.rad_norm(self.rad_proj(raw_slots)).gelu()
        radical_slots = radical_slots * slot_active.reshape(b, self.num_slots, 1)

        return op_logits, op_probs, radical_slots, routed_masks, slot_active


class RadicalTreeMixer:
    """Residual gated bilinear/MLP composer for (op_emb, r_1, r_2, r_3) -> compositional char emb."""

    def __init__(
        self,
        slot_dim: int = 128,
        emb_dim: int = 128,
        hidden_dim: int = 256,
        num_idc: int = NUM_IDC_CLASSES,
    ):
        self.slot_dim = slot_dim
        self.emb_dim = emb_dim
        self.num_idc = num_idc

        # Learnable IDC operator embedding table
        self.op_table = Tensor.glorot_uniform(num_idc, slot_dim)

        # Operator-conditioned bilinear gate (modulates pairwise radical interactions)
        self.op_gate = nn.Linear(slot_dim, emb_dim)
        self.bilin_proj = nn.Linear(slot_dim, emb_dim)

        # Compositional MLP over concatenated [op_emb, r_1, r_2, r_3]
        self.mlp_fc1 = nn.Linear(slot_dim * 4, hidden_dim)
        self.mlp_norm = LayerNorm1d(hidden_dim)
        self.mlp_fc2 = nn.Linear(hidden_dim, emb_dim)

        # Residual linear shortcut over pooled operator + radical sum
        self.shortcut = nn.Linear(slot_dim, emb_dim)
        self.out_norm = LayerNorm1d(emb_dim)

    def __call__(
        self,
        op_probs: Tensor,
        radical_slots: Tensor,
        slot_active: Tensor,
    ) -> Tensor:
        """Compose operator embedding and extracted radical slots into (B, emb_dim)."""
        op_emb = op_probs @ self.op_table  # (B, slot_dim)
        r1 = radical_slots[:, 0, :]
        r2 = radical_slots[:, 1, :]
        r3 = radical_slots[:, 2, :]
        s3_act = slot_active[:, 2:3]

        # Gated bilinear radical interaction: pairs (r1, r2) and (when 3-part) (r2, r3)
        pair_inter = r1 * r2 + s3_act * (r2 * r3)
        gate = self.op_gate(op_emb).sigmoid()
        bilin = gate * self.bilin_proj(pair_inter)

        # Non-linear compositional tree MLP
        cat_in = op_emb.cat(r1, r2, r3, dim=1)  # (B, 4*slot_dim)
        mlp = self.mlp_fc2(self.mlp_norm(self.mlp_fc1(cat_in)).gelu())

        # Residual shortcut preserves additive bag-of-radicals generalization for rare glyphs
        short = self.shortcut(op_emb + r1 + r2 + r3)
        return self.out_norm(short + mlp + bilin)


class EpiIDSComp:
    """Compositional IDC-Routed Radical-Tree Encoder (<3M params, tinygrad 0.14+).

    Outputs:
      - global L2-normalized embedding: (B, emb_dim) (default 128-d)
      - structured dict: {op_logits, op_probs, radical_slots, routed_masks, slot_active,
                          [slot_rad_logits]}
    """

    def __init__(
        self,
        in_ch: int = 4,
        emb_dim: int = 128,
        slot_dim: int = 128,
        dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
        depths: Tuple[int, int, int, int] = (2, 2, 3, 2),
        expand: int = 3,
        num_radicals: int = 0,
        use_content_gate: bool = True,
    ):
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.slot_dim = slot_dim
        self.num_radicals = num_radicals

        self.backbone = SpatialRadicalBackbone(
            in_ch=in_ch, dims=dims, depths=depths, expand=expand
        )
        c_out = self.backbone.out_dim

        self.router = IDCSpatialRouter(
            in_dim=c_out,
            slot_dim=slot_dim,
            use_content_gate=use_content_gate,
        )
        self.mixer = RadicalTreeMixer(
            slot_dim=slot_dim,
            emb_dim=emb_dim,
            hidden_dim=emb_dim * 2,
        )

        # Lightweight holistic residual branch fused with a learnable scalar gate
        self.global_proj = nn.Linear(c_out * 2, emb_dim)
        self.global_norm = LayerNorm1d(emb_dim)
        self.global_gate = Tensor([0.0])  # sigmoid(0) = 0.5 initial balance

        # Optional shared per-slot radical classifier (for training multi-task supervision)
        self.slot_rad_fc: Optional[nn.Linear] = (
            nn.Linear(slot_dim, num_radicals) if num_radicals > 0 else None
        )

    def __call__(
        self,
        x: Tensor,
        training: bool = False,  # noqa: ARG002 (parity with EpiNetEncoder API)
        return_structure: bool = True,
    ):
        feat = self.backbone(x)  # (B, C, H', W')
        op_logits, op_probs, radical_slots, routed_masks, slot_active = self.router(feat)
        comp_emb = self.mixer(op_probs, radical_slots, slot_active)

        g_feat = feat.mean(axis=(2, 3)).cat(feat.max(axis=(2, 3)), dim=1)
        g_emb = self.global_norm(self.global_proj(g_feat))
        alpha = self.global_gate.sigmoid()
        emb_norm = l2_norm(comp_emb + alpha * g_emb)

        if not return_structure:
            return emb_norm

        aux: Dict[str, Tensor] = {
            "op_logits": op_logits,
            "op_probs": op_probs,
            "radical_slots": radical_slots,
            "routed_masks": routed_masks,
            "slot_active": slot_active,
        }
        if self.slot_rad_fc is not None:
            aux["slot_rad_logits"] = self.slot_rad_fc(radical_slots)  # (B, 3, num_radicals)
        return emb_norm, aux

    def param_count(self) -> int:
        return sum(p.numel() for p in get_parameters(self))


def slot_radical_multilabel_loss(
    slot_rad_logits: Tensor,
    slot_rad_targets: Tensor,
    slot_mask: Optional[Tensor] = None,
    loss_type: str = "asl",
    gamma_neg: float = 4.0,
    clip: float = 0.05,
) -> Tensor:
    """Per-slot radical multi-label Asymmetric Loss (ASL) or BCE loss.

    Args:
        slot_rad_logits:  (B, 3, R)
        slot_rad_targets: (B, 3, R) binary multi-hot targets per slot
        slot_mask:        optional (B, 3) float mask (1 for active supervised slot, 0 otherwise)
        loss_type:        'asl' (default, sparse multi-label) or 'bce'
    """
    p = slot_rad_logits.sigmoid()
    if loss_type == "asl":
        p_pos = p.clamp(1e-6, 1.0)
        p_neg = (1.0 - p + clip).clamp(1e-6, 1.0)
        loss_pos = -slot_rad_targets * p_pos.log()
        w_neg = ((1.0 - p_neg).detach()) ** gamma_neg
        loss_neg = -(1.0 - slot_rad_targets) * w_neg * p_neg.log()
        per_slot = (loss_pos + loss_neg).sum(axis=-1)  # (B, 3)
    elif loss_type == "bce":
        p_c = p.clamp(1e-6, 1.0 - 1e-6)
        bce = -(slot_rad_targets * p_c.log() + (1.0 - slot_rad_targets) * (1.0 - p_c).log())
        per_slot = bce.mean(axis=-1)  # (B, 3)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}; expected 'asl' or 'bce'")

    if slot_mask is not None:
        m = slot_mask.cast(dtypes.float32)
        return (per_slot * m).sum() / m.sum().clamp(1.0, 1e6)
    return per_slot.mean()


def compute_ids_comp_loss(
    emb_norm: Tensor,
    aux: Dict[str, Tensor],
    idc_targets: Optional[Tensor] = None,
    slot_rad_targets: Optional[Tensor] = None,
    slot_mask: Optional[Tensor] = None,
    labels: Optional[Tensor] = None,
    subcenter_head: Optional[SubCenterArcFaceHead] = None,
    w_metric: float = 1.0,
    w_idc: float = 0.25,
    w_slot_rad: float = 0.05,
    slot_loss_type: str = "asl",
    label_smoothing: float = 0.03,
) -> Dict[str, Tensor]:
    """Multi-task training loss combining:
      1. Global Sub-Center CosFace/ArcFace metric loss (optional)
      2. IDC 12-class layout cross-entropy loss (optional)
      3. Per-slot radical multi-label ASL/BCE loss (optional)

    Returns a dict containing 'total' and each individual loss term Tensor.
    """
    zero = emb_norm.sum() * 0.0
    total = zero
    out: Dict[str, Tensor] = {}

    if subcenter_head is not None and labels is not None:
        l_metric = subcenter_head.logits_and_loss(emb_norm, labels)
        out["metric"] = l_metric
        total = total + w_metric * l_metric
    else:
        out["metric"] = zero

    if idc_targets is not None:
        l_idc = aux["op_logits"].sparse_categorical_crossentropy(
            idc_targets, label_smoothing=label_smoothing
        )
        out["idc"] = l_idc
        total = total + w_idc * l_idc
    else:
        out["idc"] = zero

    if slot_rad_targets is not None and "slot_rad_logits" in aux:
        l_slot = slot_radical_multilabel_loss(
            aux["slot_rad_logits"],
            slot_rad_targets,
            slot_mask=slot_mask,
            loss_type=slot_loss_type,
        )
        out["slot_rad"] = l_slot
        total = total + w_slot_rad * l_slot
    else:
        out["slot_rad"] = zero

    out["total"] = total
    return out
