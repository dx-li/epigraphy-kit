"""EpiNet v6 (`EpiFourierIDSLoop`): Weight-Tied Looping + Hopfield Motif Completion on EpiFourierIDS.

Builds directly on our proven Tournament Champion `EpiFourierIDS` (Val-A 21.90%, CB600 CSLS+EB
22.67%, PD300 4.00% in just 5 epochs — 2.7x-3.4x over both parents!) by adding two frontier upgrades
while keeping total parameters strictly < 1.8M (~1.37M params, < 1.4 MB int8):

  1. Weight-tied looping refinement over the 8x8 `SpectralDCTBlock` (`n_loops=3` default, supporting
     test-time scaling `T in {1, 2, 3, 4, 6, ...}`) with:
       - Persistent gated input injection from `stage3_in`
       - Loop-step embedding (`AdaLN-lite` shift & scale per loop `t`)
       - `.contiguous()` loop boundary breaks (zero tinygrad AST blowup!)
  2. Interleaved `ContinuousHopfieldLayer` motif completion (`n_mem=128`, `n_iters=2`) inside the loop
     to snap eroded/broken PD300 8x8 patch tokens onto valid paleographic stroke archetypes.
  3. Exports `feat8 (B, dims[2], 8, 8)` directly for Stage-2 `EpiCrossReranker` (123K params).
  4. Native `BNNeck1d(emb_dim)` before `l2_norm` + `trainable_parameters()` automatically excluding
     unused `haar_stem.proj_*` / `norm_{ll,lh,hl,hh}` buffers (zero `t.grad is None`!).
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
from exp2_hopfield_mem import ContinuousHopfieldLayer, hopfield_diversity_loss
from exp_fourier_glyph import LayerNorm2d, MultiLevelHaarStem, SpectralDCTBlock
from exp_ids_comp import IDCSpatialRouter, NUM_IDC_CLASSES, RadicalTreeMixer


class _SpectralDownsample:
    """Stride-2 3x3 downsample with stateless LayerNorm2d."""

    def __init__(self, in_c: int, out_c: int):
        self.norm = LayerNorm2d(in_c)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.conv(self.norm(x))


class EpiFourierIDSLoop:
    """EpiNet v6: Haar+DCT + Weight-Tied Looping Spectral/Hopfield Refiner + IDC Tree + BNNeck1d."""

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        dims: Tuple[int, int, int] = (64, 128, 192),
        depths: Tuple[int, int] = (1, 2),
        band_ch: int = 32,
        slot_dim: int = 128,
        emb_dim: int = 128,
        ffn_expand: int = 2,
        n_loops: int = 3,
        max_loops: int = 12,
        n_mem: int = 128,
        hopfield_heads: int = 4,
        hopfield_iters: int = 2,
        pool_mode: str = "pyramid",
        use_content_gate: bool = True,
    ):
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        if n_loops < 1 or n_loops > max_loops:
            raise ValueError(f"n_loops ({n_loops}) must be in [1, {max_loops}]")
        if pool_mode not in ("pyramid", "none"):
            raise ValueError(f"pool_mode must be 'pyramid' or 'none', got {pool_mode}")

        self.in_ch = in_ch
        self.img_size = img_size
        self.dims = dims
        self.emb_dim = emb_dim
        self.n_loops = n_loops
        self.max_loops = max_loops
        self.n_mem = n_mem
        self.hopfield_heads = hopfield_heads
        self.pool_mode = pool_mode

        h32 = img_size // 2  # 32 for 64x64
        h16 = img_size // 4  # 16 for 64x64
        h8 = img_size // 8   # 8 for 64x64
        c3 = dims[2]

        # 1. Proven EpiFourierIDS Haar + DCT front-end (32x32 -> 16x16 -> 8x8)
        self.haar_stem = MultiLevelHaarStem(in_ch=in_ch, stem_dim=dims[0], band_ch=band_ch)
        self.stage1 = [
            SpectralDCTBlock(dims[0], height=h32, width=h32, ffn_expand=ffn_expand)
            for _ in range(depths[0])
        ]
        self.down1 = _SpectralDownsample(dims[0], dims[1])
        self.stage2 = [
            SpectralDCTBlock(dims[1], height=h16, width=h16, ffn_expand=ffn_expand)
            for _ in range(depths[1])
        ]
        self.down2 = _SpectralDownsample(dims[1], c3)

        # 2. Weight-tied looping 8x8 refiner (SpectralDCTBlock + Hopfield motif completion)
        self.loop_dct = SpectralDCTBlock(c3, height=h8, width=h8, ffn_expand=ffn_expand)
        self.loop_hopfield = ContinuousHopfieldLayer(
            d=c3,
            n_mem=n_mem,
            n_heads=hopfield_heads,
            n_iters=hopfield_iters,
            beta_init=(3.0, 6.0, 10.0, 16.0)[:hopfield_heads] if hopfield_heads <= 4 else 8.0,
            normalize_keys=True,
            gate_init=0.35,
        )
        # Persistent gated input injection from stage3_in
        self.inj_proj = nn.Conv2d(c3, c3, kernel_size=1)
        self.inj_gate = Tensor.full((1, c3, 1, 1), 0.25, dtype=dtypes.float32)

        # Loop-step embedding (AdaLN-lite shift & scale modulation per iteration t)
        d_t = 32
        self.loop_step_emb = Tensor.randn(max_loops, d_t) * 0.02
        self.adaln_shift = nn.Linear(d_t, c3)
        self.adaln_scale = nn.Linear(d_t, c3)
        self.adaln_norm = LayerNorm2d(c3)
        self.final_norm = LayerNorm2d(c3)

        # 3. Proven EpiFourierIDS compositional head (IDC router + tree mixer + pyramid + BNNeck1d)
        self.router = IDCSpatialRouter(
            in_dim=c3,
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
        if pool_mode == "pyramid":
            self.pyr_fc = nn.Linear(c3 * 5, emb_dim, bias=False)
            self.pyr_gate = Tensor([0.5], dtype=dtypes.float32)
        else:
            self.pyr_fc = None
            self.pyr_gate = None

        self.bn = BNNeck1d(emb_dim)

    def __call__(
        self,
        x: Tensor,
        training: bool = False,
        n_loops: Optional[int] = None,
    ) -> Dict[str, Any]:
        loops = self.n_loops if n_loops is None else int(n_loops)
        if loops < 1 or loops > self.max_loops:
            raise ValueError(f"n_loops ({loops}) must be in [1, {self.max_loops}]")

        stem_out = self.haar_stem(x)
        h = stem_out["stem_feat"]  # (B, dims[0], 32, 32)
        for blk in self.stage1:
            h = blk(h)

        h = self.down1(h)  # (B, dims[1], 16, 16)
        for blk in self.stage2:
            h = blk(h)

        stage3_in = self.down2(h).contiguous()  # (B, c3, 8, 8)
        inj = self.inj_proj(stage3_in)
        inj_g = self.inj_gate.tanh()

        bsz, c3, hh, ww = stage3_in.shape
        hw = hh * ww
        state = stage3_in
        last_attn: Optional[Tensor] = None

        for t in range(loops):
            # 1. Persistent gated input injection + AdaLN-lite step modulation
            s_t = self.loop_step_emb[t : t + 1]  # (1, d_t)
            shift = self.adaln_shift(s_t).reshape(1, c3, 1, 1)
            scale = self.adaln_scale(s_t).reshape(1, c3, 1, 1).tanh()
            h_in = self.adaln_norm(state + inj_g * inj) * (1.0 + scale) + shift

            # 2. Global 8x8 real-valued 2D DCT spectral mixing
            h_dct = self.loop_dct(h_in)

            # 3. Lightweight Hopfield associative motif completion on 8x8 tokens
            tok = h_dct.reshape(bsz, c3, hw).permute(0, 2, 1)  # (B, 64, c3)
            tok_out, attn_t, _ = self.loop_hopfield(tok, return_energy=False)
            last_attn = attn_t
            state = tok_out.permute(0, 2, 1).reshape(bsz, c3, hh, ww).contiguous()

        feat8 = self.final_norm(state)  # (B, c3, 8, 8) — exported for EpiCrossReranker!

        # Compositional IDC radical routing + tree composition
        op_logits, op_probs, radical_slots, routed_masks, slot_active = self.router(feat8)
        comp_emb = self.mixer(op_probs, radical_slots, slot_active)

        if self.pyr_fc is not None and self.pyr_gate is not None:
            hm, wm = hh // 2, ww // 2
            regions = [
                feat8,
                feat8[:, :, :hm, :wm],
                feat8[:, :, :hm, wm:],
                feat8[:, :, hm:, :wm],
                feat8[:, :, hm:, wm:],
            ]
            pooled = [signed_gem_pool2d(r, p=3.0) for r in regions]
            cat = pooled[0].cat(*pooled[1:], dim=1)
            pyr_emb = self.pyr_fc(cat)
            fused = comp_emb + self.pyr_gate.tanh() * pyr_emb
        else:
            fused = comp_emb

        emb = l2_norm(self.bn(fused, training=training))
        return {
            "global_emb": emb,
            "feat8": feat8,
            "op_logits": op_logits,
            "op_probs": op_probs,
            "radical_slots": radical_slots,
            "routed_masks": routed_masks,
            "slot_active": slot_active,
            "hopfield_attn": last_attn,
            "band_gates": stem_out["band_gates"],
            "degradation_stats": stem_out["degradation_stats"],
            "x_recon": stem_out["x_recon"],
        }

    def diversity_loss(self, out: Dict[str, Any], w_util: float = 1.0, w_ortho: float = 0.5) -> Tensor:
        """Hopfield motif-bank utilization & orthogonality regularizer."""
        if out.get("hopfield_attn") is None:
            return Tensor(0.0, dtype=dtypes.float32)
        return hopfield_diversity_loss(
            out["hopfield_attn"],
            self.loop_hopfield.xi,
            n_heads=self.hopfield_heads,
            w_util=w_util,
            w_ortho=w_ortho,
        )

    def bn_updates(self) -> List[Tensor]:
        return self.bn._pending_updates

    def non_trainable_buffers(self) -> List[Tensor]:
        return [self.bn.running_mean, self.bn.running_var]

    def trainable_parameters(self) -> List[Tensor]:
        """Exclude BNNeck running stats and unused haar_stem band_head projections."""
        from tinygrad.nn.state import get_state_dict

        unused_prefixes = (
            "haar_stem.proj_",
            "haar_stem.norm_ll.",
            "haar_stem.norm_lh.",
            "haar_stem.norm_hl.",
            "haar_stem.norm_hh.",
            "bn._pending_updates.",
        )
        sd = get_state_dict(self)
        buf_ids = {id(self.bn.running_mean), id(self.bn.running_var)}
        out: List[Tensor] = []
        seen = set()
        for k, v in sd.items():
            if k.startswith(unused_prefixes) or id(v) in buf_ids or id(v) in seen:
                continue
            if getattr(v, "requires_grad", True):
                seen.add(id(v))
                out.append(v)
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def param_breakdown(self) -> Dict[str, int]:
        from tinygrad.nn.state import get_state_dict

        sd = get_state_dict(self)
        buckets: Dict[str, int] = {
            "haar_stem_active": 0,
            "stage1": 0,
            "down1": 0,
            "stage2": 0,
            "down2": 0,
            "loop_dct": 0,
            "loop_hopfield": 0,
            "loop_ctrl": 0,
            "idc_router": 0,
            "tree_mixer": 0,
            "pyramid_head": 0,
            "bn_neck": 0,
        }
        unused_prefixes = (
            "haar_stem.proj_",
            "haar_stem.norm_ll.",
            "haar_stem.norm_lh.",
            "haar_stem.norm_hl.",
            "haar_stem.norm_hh.",
            "bn._pending_updates.",
            "bn.running_",
        )
        for k, v in sd.items():
            if k.startswith(unused_prefixes):
                continue
            n = v.numel()
            if k.startswith("haar_stem."):
                buckets["haar_stem_active"] += n
            elif k.startswith("stage1."):
                buckets["stage1"] += n
            elif k.startswith("down1."):
                buckets["down1"] += n
            elif k.startswith("stage2."):
                buckets["stage2"] += n
            elif k.startswith("down2."):
                buckets["down2"] += n
            elif k.startswith("loop_dct."):
                buckets["loop_dct"] += n
            elif k.startswith("loop_hopfield."):
                buckets["loop_hopfield"] += n
            elif k.startswith(("inj_", "loop_step_emb", "adaln_", "final_norm.")):
                buckets["loop_ctrl"] += n
            elif k.startswith("router."):
                buckets["idc_router"] += n
            elif k.startswith("mixer."):
                buckets["tree_mixer"] += n
            elif k.startswith(("pyr_fc.", "pyr_gate")):
                buckets["pyramid_head"] += n
            elif k.startswith("bn."):
                buckets["bn_neck"] += n
        buckets["total"] = sum(buckets.values())
        return buckets


def compute_v6_aux_loss(
    model: EpiFourierIDSLoop,
    out: Dict[str, Any],
    idc_targets: Optional[Tensor] = None,
    ids_targets: Optional[Tensor] = None,
    ids_head: Optional[AuxiliaryIDSHead] = None,
    x_clean: Optional[Tensor] = None,
    w_idc: float = 0.20,
    w_ids: float = 0.15,
    w_recon: float = 0.20,
    w_hopfield: float = 0.05,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute combined auxiliary loss for EpiFourierIDSLoop."""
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

    if w_hopfield > 0:
        l_div = model.diversity_loss(out)
        total = total + w_hopfield * l_div
        parts["hopfield_div"] = l_div

    parts["aux_total"] = total
    return total, parts
