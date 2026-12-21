"""EpiNet v5 (`EpiFourierIDS`): synthesis of the two Round 2 tournament winners (#143).

Combines:
  1. From `EpiFourierNet` (CB600 CSLS+EB = 8.50%, PD300 = 2.33%, 1.04M params):
     - Exact orthonormal 2-level Haar wavelet stem (`MultiLevelHaarStem`)
     - Frequency-adaptive degradation gating (`FrequencyAdaptiveGate`) + denoised `x_recon`
     - Real-valued 2D DCT global spectral mixing (`SpectralDCTBlock`) — zero FFT ops!
  2. From `EpiIDSComp` (Val-A MRR = 0.1115, CB600_raw = 8.00%, 340 img/s):
     - Differentiable 12-class CJKVI IDC spatial router (`IDCSpatialRouter`) on crisp 8x8 map
     - Weight-shared radical descriptor extraction + `RadicalTreeMixer`
  3. Round 1 smoking-gun stability fix baked in natively:
     - `BNNeck1d(emb_dim)` right before `l2_norm` (eliminates 12,896-class cone collapse!)
     - Optional Signed-GeM spatial pyramid residual (`1x1 + 2x2`) fused with `RadicalTreeMixer`.

All ops are pure tinygrad 0.14 (CUDA/Metal/CPU safe) and pure-Rust exportable.
Total parameter budget: ~1.4M params (< 1.5 MB per-channel int8, strictly < 2.0M).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tinygrad import Tensor, dtypes, nn

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_models import AuxiliaryIDSHead, BNNeck1d, l2_norm
from epinet_v4 import signed_gem_pool2d
from exp_fourier_glyph import LayerNorm2d, MultiLevelHaarStem, SpectralDCTBlock
from exp_ids_comp import IDCSpatialRouter, NUM_IDC_CLASSES, RadicalTreeMixer


class _SpectralDownsample:
    """Stride-2 3x3 downsample with stateless LayerNorm2d."""

    def __init__(self, in_c: int, out_c: int):
        self.norm = LayerNorm2d(in_c)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.conv(self.norm(x))


class EpiFourierIDS:
    """EpiNet v5: Haar+DCT Spectral Front-End + IDC-Routed Radical-Tree Composer + BNNeck1d.

    For 64x64 input:
      HaarStem   : (B, in_ch, 64, 64) -> (B, dims[0], 16, 16) + band_gates + x_recon
      Stage 1    : SpectralDCTBlock @ 16x16 (dims[0])
      Downsample : 16x16 -> 8x8 (dims[0] -> dims[1])
      Stage 2    : SpectralDCTBlock @ 8x8 (dims[1])
      Stage 3    : 1x1 expand + SpectralDCTBlock @ 8x8 (dims[2]) — preserves crisp 8x8 layout!
      Head       : IDCSpatialRouter + RadicalTreeMixer (+ optional 1x1+2x2 Signed-GeM pyramid)
                   -> BNNeck1d(emb_dim) -> L2Norm
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        dims: Tuple[int, int, int] = (64, 128, 192),
        depths: Tuple[int, int, int] = (1, 2, 2),
        band_ch: int = 32,
        slot_dim: int = 128,
        emb_dim: int = 128,
        ffn_expand: int = 2,
        pool_mode: str = "pyramid",
        use_content_gate: bool = True,
    ):
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        if pool_mode not in ("pyramid", "none"):
            raise ValueError(f"pool_mode must be 'pyramid' or 'none', got {pool_mode}")

        self.in_ch = in_ch
        self.img_size = img_size
        self.dims = dims
        self.emb_dim = emb_dim
        self.pool_mode = pool_mode

        h32 = img_size // 2  # 32 for 64x64 (MultiLevelHaarStem outputs stride-2 stem_feat)
        h16 = img_size // 4  # 16 for 64x64
        h8 = img_size // 8   # 8 for 64x64

        # 1. Multi-level Haar wavelet stem with frequency-adaptive gating (from EpiFourierNet)
        self.haar_stem = MultiLevelHaarStem(in_ch=in_ch, stem_dim=dims[0], band_ch=band_ch)
        self.stage1 = [
            SpectralDCTBlock(dims[0], height=h32, width=h32, ffn_expand=ffn_expand)
            for _ in range(depths[0])
        ]

        # 2. Downsample 32x32 -> 16x16 and run global DCT mixing
        self.down1 = _SpectralDownsample(dims[0], dims[1])
        self.stage2 = [
            SpectralDCTBlock(dims[1], height=h16, width=h16, ffn_expand=ffn_expand)
            for _ in range(depths[1])
        ]

        # 3. Downsample 16x16 -> 8x8 and run global DCT mixing over crisp 8x8 radical grid
        self.down2 = _SpectralDownsample(dims[1], dims[2])
        self.stage3 = [
            SpectralDCTBlock(dims[2], height=h8, width=h8, ffn_expand=ffn_expand)
            for _ in range(depths[2])
        ]
        self.final_norm = LayerNorm2d(dims[2])

        # 4. Compositional IDC-routed radical tree (from EpiIDSComp)
        self.router = IDCSpatialRouter(
            in_dim=dims[2],
            slot_dim=slot_dim,
            num_idc=NUM_IDC_CLASSES,
            use_content_gate=use_content_gate,
        )
        self.mixer = RadicalTreeMixer(
            slot_dim=slot_dim,
            emb_dim=emb_dim,
            hidden_dim=slot_dim * 2,
            num_idc=NUM_IDC_CLASSES,
        )

        # 5. Optional Signed-GeM spatial pyramid residual (1x1 global + 2x2 quadrants)
        if pool_mode == "pyramid":
            self.pyr_fc = nn.Linear(dims[2] * 5, emb_dim, bias=False)
            self.pyr_gate = Tensor([0.5], dtype=dtypes.float32)
        else:
            self.pyr_fc = None
            self.pyr_gate = None

        # 6. Native BNNeck1d before L2 norm (prevents cone collapse on 12,896 classes!)
        self.bn = BNNeck1d(emb_dim)

    def __call__(self, x: Tensor, training: bool = False) -> Dict[str, Any]:
        stem_out = self.haar_stem(x)
        h = stem_out["stem_feat"]  # (B, dims[0], 16, 16)
        for blk in self.stage1:
            h = blk(h)

        h = self.down1(h)  # (B, dims[1], 16, 16)
        for blk in self.stage2:
            h = blk(h)

        h = self.down2(h)  # (B, dims[2], 8, 8)
        for blk in self.stage3:
            h = blk(h)
        feat8 = self.final_norm(h)  # (B, dims[2], 8, 8)

        # Compositional IDC radical routing + tree composition
        op_logits, op_probs, radical_slots, routed_masks, slot_active = self.router(feat8)
        comp_emb = self.mixer(op_probs, radical_slots, slot_active)

        if self.pyr_fc is not None and self.pyr_gate is not None:
            hh, ww = feat8.shape[2], feat8.shape[3]
            hm, wm = hh // 2, ww // 2
            regions = [
                feat8,
                feat8[:, :, :hm, :wm],
                feat8[:, :, :hm, wm:],
                feat8[:, :, hm:, :wm],
                feat8[:, :, hm:, wm:],
            ]
            pooled = [signed_gem_pool2d(r, p=3.0) for r in regions]
            cat = pooled[0].cat(*pooled[1:], dim=1)  # (B, 5 * dims[2])
            pyr_emb = self.pyr_fc(cat)
            fused = comp_emb + self.pyr_gate.tanh() * pyr_emb
        else:
            fused = comp_emb

        emb = l2_norm(self.bn(fused, training=training))
        return {
            "global_emb": emb,
            "op_logits": op_logits,
            "op_probs": op_probs,
            "radical_slots": radical_slots,
            "routed_masks": routed_masks,
            "slot_active": slot_active,
            "band_gates": stem_out["band_gates"],
            "degradation_stats": stem_out["degradation_stats"],
            "x_recon": stem_out["x_recon"],
        }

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
            "haar_stem": _cnt(self.haar_stem),
            "stage1": _cnt(self.stage1),
            "down1": _cnt(self.down1),
            "stage2": _cnt(self.stage2),
            "down2_stage3": _cnt(self.down2) + _cnt(self.stage3) + _cnt(self.final_norm),
            "idc_router": _cnt(self.router),
            "tree_mixer": _cnt(self.mixer),
            "pyramid_head": _cnt(self.pyr_fc) + _cnt(self.pyr_gate),
            "bn_neck": _cnt(self.bn.weight) + _cnt(self.bn.bias),
        }
        bd["total"] = self.param_count()
        return bd


def compute_v5_aux_loss(
    out: Dict[str, Any],
    idc_targets: Optional[Tensor] = None,
    ids_targets: Optional[Tensor] = None,
    ids_head: Optional[AuxiliaryIDSHead] = None,
    x_clean: Optional[Tensor] = None,
    w_idc: float = 0.20,
    w_ids: float = 0.15,
    w_recon: float = 0.20,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute combined auxiliary losses for EpiFourierIDS (IDC CE + IDS ASL + Haar recon)."""
    total = Tensor(0.0, dtype=dtypes.float32)
    parts: Dict[str, Tensor] = {}

    if idc_targets is not None and w_idc > 0:
        idc_12 = idc_targets.clamp(0, NUM_IDC_CLASSES - 1)
        l_idc = out["op_logits"].sparse_categorical_crossentropy(idc_12, label_smoothing=0.03)
        total = total + w_idc * l_idc
        parts["idc"] = l_idc

    if ids_head is not None and ids_targets is not None and idc_targets is not None and w_ids > 0:
        l_ids, l_idc_h = ids_head.losses(out["global_emb"], ids_targets, idc_targets)
        total = total + w_ids * l_ids + 0.05 * l_idc_h
        parts["ids"] = l_ids

    if x_clean is not None and w_recon > 0:
        l_rec = (out["x_recon"] - x_clean.detach()).square().mean()
        total = total + w_recon * l_rec
        parts["recon"] = l_rec

    parts["aux_total"] = total
    return total, parts
