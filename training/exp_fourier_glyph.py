"""EpiFourierNet: frequency/wavelet-disentangled, global-receptive-field epigraphy encoder.

Core hypothesis:
    The measured +36.6 pp PD300 / +17.1 pp CB600 low-ink cliff occurs because erosion,
    ink bleed, and stone/paper cracks disproportionately corrupt high-frequency stroke
    edges, whereas global character layout lives in low spatial frequencies.

Key components (<3M params, tinygrad 0.14 CUDA/Metal/CPU friendly, zero FFT ops):
    1. HaarWavelet2D / MultiLevelHaarStem:
       Fixed orthonormal 2x2 2D Haar wavelet decomposition & reconstruction via
       grouped conv2d / conv_transpose2d. Separates coarse layout (LL) from horizontal
       (LH), vertical (HL), and diagonal (HH) stroke edges without aliasing 1-px skeletons.
    2. SpectralDCTBlock:
       Exact real-valued Type-II 2D DCT basis mixing (C @ X @ C^T) with learnable
       complex-equivalent paired-channel spectral gating and inverse DCT (C^T @ Y @ C).
       Provides an exact global receptive field from layer 1 using only matmuls —
       exportable to pure Rust without any FFT library.
    3. FrequencyAdaptiveGate:
       Estimates per-sample degradation statistics (ink density, contrast variance, and
       Haar subband energy ratios) to adaptively suppress noisy high-frequency bands on
       degraded/low-ink rubbings while sharpening stroke bands on clean glyphs.
    4. Structured Dual Output:
       - global_emb: (B, 128) L2-normalized global glyph embedding
       - band_embs:  (B, 4, 64) L2-normalized per-band embeddings for
         ("coarse_layout", "horizontal", "vertical", "diagonal").
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters

BAND_NAMES: Tuple[str, str, str, str] = (
    "coarse_layout",
    "horizontal",
    "vertical",
    "diagonal",
)

# Module-level cache for fixed non-trainable mathematical basis tensors keyed by
# (kind, args) so bases are not tracked as learnable model parameters.
_BASIS_CACHE: Dict[Tuple, Tensor] = {}


# ---------------------------------------------------------------------------
# Pure NumPy mathematical basis constructors (direct Rust export parity)
# ---------------------------------------------------------------------------
def make_haar_kernels_2d(channels: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal 2x2 2D Haar filters (LL, LH, HL, HH) for grouped conv2d.

    Each returned array has shape (channels, 1, 2, 2), dtype float32.
    For any even-sized (B, C, H, W) tensor X:
        idwt2d(*dwt2d(X)) == X  (up to float32 precision).
    """
    ll = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
    lh = np.array([[-0.5, -0.5], [0.5, 0.5]], dtype=np.float32)
    hl = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float32)
    hh = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float32)
    return tuple(
        np.broadcast_to(k[None, None, :, :], (channels, 1, 2, 2)).copy()
        for k in (ll, lh, hl, hh)
    )  # type: ignore[return-value]


def make_dct_matrix(n: int) -> np.ndarray:
    """Return orthonormal Type-II DCT basis matrix C of shape (n, n), dtype float32.

    C[k, i] = alpha(k) * cos(pi * (2*i + 1) * k / (2*n)),
    with alpha(0) = sqrt(1/n) and alpha(k > 0) = sqrt(2/n).
    Satisfies C @ C.T == I_n and C.T @ C == I_n.
    """
    if n <= 0:
        raise ValueError(f"DCT size must be positive, got {n}")
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    c = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    alpha = np.full((n, 1), np.sqrt(2.0 / n), dtype=np.float64)
    alpha[0, 0] = np.sqrt(1.0 / n)
    return (alpha * c).astype(np.float32)


def dct2d_numpy(x: np.ndarray) -> np.ndarray:
    """Reference 2D Type-II DCT: Y = C_h @ X @ C_w^T for (..., H, W) array."""
    ch = make_dct_matrix(x.shape[-2])
    cw = make_dct_matrix(x.shape[-1])
    return (ch @ x) @ cw.T


def idct2d_numpy(y: np.ndarray) -> np.ndarray:
    """Reference 2D inverse Type-II DCT: X = C_h^T @ Y @ C_w for (..., H, W) array."""
    ch = make_dct_matrix(y.shape[-2])
    cw = make_dct_matrix(y.shape[-1])
    return (ch.T @ y) @ cw


def export_spectral_constants(
    dct_sizes: Tuple[int, ...] = (32, 16, 8),
) -> Dict[str, np.ndarray]:
    """Export fixed Haar kernels and DCT-II basis matrices for pure-Rust inference."""
    out: Dict[str, np.ndarray] = {}
    ll, lh, hl, hh = make_haar_kernels_2d(channels=1)
    out["haar_ll"] = ll[0, 0]
    out["haar_lh"] = lh[0, 0]
    out["haar_hl"] = hl[0, 0]
    out["haar_hh"] = hh[0, 0]
    for n in dct_sizes:
        out[f"dct_{n}"] = make_dct_matrix(n)
    return out


def _get_haar_tensors(channels: int, device: Optional[str] = None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    key = ("haar", channels, device)
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    ks = make_haar_kernels_2d(channels)
    ts = []
    for k in ks:
        t = Tensor(k, device=device).realize()
        t.requires_grad = False
        ts.append(t)
    tup = tuple(ts)
    _BASIS_CACHE[key] = tup  # type: ignore[assignment]
    return tup  # type: ignore[return-value]


def _get_dct_tensors(n: int, device: Optional[str] = None) -> Tuple[Tensor, Tensor]:
    key = ("dct", n, device)
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    c_np = make_dct_matrix(n)
    c = Tensor(c_np, device=device).realize()
    c.requires_grad = False
    ct = Tensor(c_np.T.copy(), device=device).realize()
    ct.requires_grad = False
    pair = (c, ct)
    _BASIS_CACHE[key] = pair  # type: ignore[assignment]
    return pair


def _count_trainable_params(module: object) -> int:
    return sum(int(p.numel()) for p in get_parameters(module))


# ---------------------------------------------------------------------------
# Stateless normalization & utility helpers (@TinyJit-safe, zero BN drift)
# ---------------------------------------------------------------------------
class LayerNorm2d:
    """Channel-wise LayerNorm over (B, C, H, W)."""

    def __init__(self, c: int, eps: float = 1e-6):
        self.weight = Tensor.ones(1, c, 1, 1)
        self.bias = Tensor.zeros(1, c, 1, 1)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=1, keepdim=True)
        v = (x - u).square().mean(axis=1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class LayerNorm1d:
    """Feature-wise LayerNorm over (..., D)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim)
        self.bias = Tensor.zeros(dim)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


def l2_normalize(x: Tensor, axis: int = -1, eps: float = 1e-6) -> Tensor:
    """L2-normalize along `axis` with epsilon floor for finite gradients."""
    norm = (x.square().sum(axis=axis, keepdim=True) + eps).sqrt()
    return x / norm


# ---------------------------------------------------------------------------
# 1. Fixed Orthonormal 2D Haar Wavelet Decomposition / Reconstruction
# ---------------------------------------------------------------------------
class HaarWavelet2D:
    """Exact orthonormal 2D Haar DWT / IDWT via fixed grouped 2x2 convolutions.

    Zero learnable parameters; fully exportable to pure Rust using 2x2 stride-2 conv.
    """

    def __init__(self, channels: int):
        self.channels = channels

    def dwt(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Decompose (B, C, H, W) into (LL, LH, HL, HH) each of shape (B, C, H/2, W/2)."""
        k_ll, k_lh, k_hl, k_hh = _get_haar_tensors(self.channels, device=x.device)
        ll = x.conv2d(k_ll, stride=2, groups=self.channels)
        lh = x.conv2d(k_lh, stride=2, groups=self.channels)
        hl = x.conv2d(k_hl, stride=2, groups=self.channels)
        hh = x.conv2d(k_hh, stride=2, groups=self.channels)
        return ll, lh, hl, hh

    def idwt(self, ll: Tensor, lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        """Exact inverse 2D Haar reconstruction from (LL, LH, HL, HH) back to (B, C, H, W)."""
        k_ll, k_lh, k_hl, k_hh = _get_haar_tensors(self.channels, device=ll.device)
        return (
            ll.conv_transpose2d(k_ll, stride=2, groups=self.channels)
            + lh.conv_transpose2d(k_lh, stride=2, groups=self.channels)
            + hl.conv_transpose2d(k_hl, stride=2, groups=self.channels)
            + hh.conv_transpose2d(k_hh, stride=2, groups=self.channels)
        )

    def __call__(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.dwt(x)


# ---------------------------------------------------------------------------
# 2. Frequency-Adaptive Gate (degradation-aware subband modulation)
# ---------------------------------------------------------------------------
class FrequencyAdaptiveGate:
    """Predict per-sample spectral band gains in (0, 2) from glyph degradation stats.

    Summary descriptor (6-d per sample):
        0: ink_density — mean of primary mask channel (low on faded/eroded rubbings)
        1: ink_std     — spatial std of primary mask channel (contrast signal)
        2: hf_ratio    — (E_LH + E_HL + E_HH) / (E_total + eps)
        3: lh_ratio    — E_LH / (E_total + eps) (horizontal stroke energy share)
        4: hl_ratio    — E_HL / (E_total + eps) (vertical stroke energy share)
        5: hh_ratio    — E_HH / (E_total + eps) (diagonal / crack noise share)

    Bias initialization keeps LL open (~1.4) to protect global layout under heavy
    degradation while LH/HL/HH start near neutral (~1.0) so training can either
    suppress noisy high-frequency bands (<1) or sharpen clean stroke edges (>1).
    """

    def __init__(self, hidden: int = 32, eps: float = 1e-6):
        self.eps = eps
        self.fc1 = nn.Linear(6, hidden)
        self.fc2 = nn.Linear(hidden, 4)
        # Anchor LL high (~sigmoid(0.85)*2 ≈ 1.40) and HF bands near neutral (~1.0).
        self.fc2.bias = Tensor([0.85, 0.0, 0.0, 0.0], dtype=dtypes.float32)

    def compute_stats(
        self,
        x: Tensor,
        ll: Tensor,
        lh: Tensor,
        hl: Tensor,
        hh: Tensor,
    ) -> Tensor:
        """Compute (B, 6) degradation & subband-energy descriptor."""
        mask = x[:, :1, :, :]
        ink_density = mask.mean(axis=(1, 2, 3))
        ink_var = (mask - ink_density.reshape(-1, 1, 1, 1)).square().mean(axis=(1, 2, 3))
        ink_std = (ink_var + self.eps).sqrt()

        e_ll = ll.square().mean(axis=(1, 2, 3))
        e_lh = lh.square().mean(axis=(1, 2, 3))
        e_hl = hl.square().mean(axis=(1, 2, 3))
        e_hh = hh.square().mean(axis=(1, 2, 3))
        e_tot = e_ll + e_lh + e_hl + e_hh + self.eps

        hf_ratio = (e_lh + e_hl + e_hh) / e_tot
        lh_ratio = e_lh / e_tot
        hl_ratio = e_hl / e_tot
        hh_ratio = e_hh / e_tot

        return Tensor.stack(
            ink_density,
            ink_std,
            hf_ratio,
            lh_ratio,
            hl_ratio,
            hh_ratio,
            dim=1,
        )

    def __call__(
        self,
        x: Tensor,
        ll: Tensor,
        lh: Tensor,
        hl: Tensor,
        hh: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Return (band_gates (B, 4) in (0, 2), degradation_stats (B, 6))."""
        stats = self.compute_stats(x, ll, lh, hl, hh)
        h = self.fc1(stats).gelu()
        gates = self.fc2(h).sigmoid() * 2.0
        return gates, stats

    @staticmethod
    def apply(
        ll: Tensor,
        lh: Tensor,
        hl: Tensor,
        hh: Tensor,
        gates: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Scale each Haar subband by its per-sample adaptive gate."""
        g_ll = gates[:, 0].reshape(-1, 1, 1, 1)
        g_lh = gates[:, 1].reshape(-1, 1, 1, 1)
        g_hl = gates[:, 2].reshape(-1, 1, 1, 1)
        g_hh = gates[:, 3].reshape(-1, 1, 1, 1)
        return ll * g_ll, lh * g_lh, hl * g_hl, hh * g_hh


# ---------------------------------------------------------------------------
# 3. Multi-Level 2D Haar Wavelet Stem
# ---------------------------------------------------------------------------
class MultiLevelHaarStem:
    """Two-level orthonormal Haar decomposition/reconstruction stem.

    For input (B, in_ch, H, W) (e.g. 64x64):
      - Level 1 Haar DWT -> (ll1, lh1, hl1, hh1) at H/2 x W/2 (32x32)
      - FrequencyAdaptiveGate modulates the 4 level-1 subbands
      - Level 1 Haar IDWT reconstructs denoised x_recon at H x W (64x64)
      - Level 2 Haar DWT on gated ll1 -> (ll2, lh2, hl2, hh2) at H/4 x W/4 (16x16)
      - Projects fused multi-level subbands into 4 explicit (B, band_ch, H/4, W/4)
        band feature maps plus a stride-2 stem feature map (B, stem_dim, H/2, W/2).
    """

    def __init__(self, in_ch: int = 6, stem_dim: int = 64, band_ch: int = 48):
        self.in_ch = in_ch
        self.stem_dim = stem_dim
        self.band_ch = band_ch

        self.haar = HaarWavelet2D(in_ch)
        self.freq_gate = FrequencyAdaptiveGate(hidden=32)

        # Reconstructed spatial stem (full resolution -> 32x32) preserves 1-px strokes
        self.stem_conv1 = nn.Conv2d(in_ch, stem_dim, kernel_size=3, stride=1, padding=1)
        self.stem_norm1 = LayerNorm2d(stem_dim)
        self.stem_conv2 = nn.Conv2d(stem_dim, stem_dim, kernel_size=3, stride=2, padding=1)
        self.stem_norm2 = LayerNorm2d(stem_dim)

        # Multi-level band projections (level-1 pooled + level-2 -> band_ch at H/4 x W/4)
        self.proj_ll = nn.Conv2d(in_ch * 2, band_ch, kernel_size=1)
        self.proj_lh = nn.Conv2d(in_ch * 2, band_ch, kernel_size=1)
        self.proj_hl = nn.Conv2d(in_ch * 2, band_ch, kernel_size=1)
        self.proj_hh = nn.Conv2d(in_ch * 2, band_ch, kernel_size=1)
        self.norm_ll = LayerNorm2d(band_ch)
        self.norm_lh = LayerNorm2d(band_ch)
        self.norm_hl = LayerNorm2d(band_ch)
        self.norm_hh = LayerNorm2d(band_ch)

    def __call__(self, x: Tensor) -> Dict[str, Tensor]:
        # Level-1 Haar decomposition
        ll1, lh1, hl1, hh1 = self.haar.dwt(x)

        # Adaptive gating driven by degradation & subband energy ratios
        gates, stats = self.freq_gate(x, ll1, lh1, hl1, hh1)
        g_ll1, g_lh1, g_hl1, g_hh1 = self.freq_gate.apply(ll1, lh1, hl1, hh1, gates)

        # Adaptive wavelet reconstruction (denoised spatial residual)
        x_recon = self.haar.idwt(g_ll1, g_lh1, g_hl1, g_hh1)

        # Level-2 Haar decomposition on gated coarse layout
        ll2, lh2, hl2, hh2 = self.haar.dwt(g_ll1)

        # Fuse level-1 (avg-pooled to H/4 x W/4) with level-2 for each orientation band
        p_ll1 = g_ll1.avg_pool2d(kernel_size=2, stride=2)
        p_lh1 = g_lh1.avg_pool2d(kernel_size=2, stride=2)
        p_hl1 = g_hl1.avg_pool2d(kernel_size=2, stride=2)
        p_hh1 = g_hh1.avg_pool2d(kernel_size=2, stride=2)

        f_ll = self.norm_ll(self.proj_ll(p_ll1.cat(ll2, dim=1))).gelu()
        f_lh = self.norm_lh(self.proj_lh(p_lh1.cat(lh2, dim=1))).gelu()
        f_hl = self.norm_hl(self.proj_hl(p_hl1.cat(hl2, dim=1))).gelu()
        f_hh = self.norm_hh(self.proj_hh(p_hh1.cat(hh2, dim=1))).gelu()

        # Spatial stem consumes denoised reconstruction
        h = self.stem_norm1(self.stem_conv1(x_recon)).gelu()
        h = self.stem_norm2(self.stem_conv2(h)).gelu()

        return {
            "stem_feat": h,
            "bands": (f_ll, f_lh, f_hl, f_hh),
            "band_gates": gates,
            "degradation_stats": stats,
            "x_recon": x_recon,
        }


# ---------------------------------------------------------------------------
# 4. Real-Valued 2D DCT Spectral Gating / Mixing Block (zero FFT!)
# ---------------------------------------------------------------------------
class SpectralDCTBlock:
    """Global-receptive-field mixing via orthonormal Type-II 2D DCT matmuls.

    Forward transform:  Y = C_h @ X @ C_w^T
    Spectral gating:    Complex-equivalent paired-channel modulation using only
                        real arithmetic (initialized to exact identity: re=1, im=0):
                            r' = w_re * r - w_im * i
                            i' = w_im * r + w_re * i
    Inverse transform:  X' = C_h^T @ Y' @ C_w

    Followed by a residual 1x1 channel FFN with GELU activation.
    """

    def __init__(self, dim: int, height: int, width: int, ffn_expand: int = 2):
        if dim % 2 != 0:
            raise ValueError(f"SpectralDCTBlock requires even dim, got {dim}")
        self.dim = dim
        self.height = height
        self.width = width
        half_c = dim // 2

        self.norm1 = LayerNorm2d(dim)
        # Learnable real/imag-equivalent per-frequency spectral gate (identity init)
        self.gate_re = Tensor.ones(1, half_c, height, width)
        self.gate_im = Tensor.zeros(1, half_c, height, width)
        # Slight spectral bias lets the block modulate DC/AC offsets directly
        self.spec_bias = Tensor.zeros(1, dim, 1, 1)

        self.norm2 = LayerNorm2d(dim)
        hidden = dim * ffn_expand
        self.ffn_pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.ffn_pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def _dct2d(self, x: Tensor) -> Tensor:
        ch, ch_t = _get_dct_tensors(self.height, device=x.device)
        cw, cw_t = _get_dct_tensors(self.width, device=x.device)
        del ch_t, cw
        return (ch @ x) @ cw_t

    def _idct2d(self, y: Tensor) -> Tensor:
        ch, ch_t = _get_dct_tensors(self.height, device=y.device)
        cw, cw_t = _get_dct_tensors(self.width, device=y.device)
        del ch, cw_t
        return (ch_t @ y) @ cw

    def __call__(self, x: Tensor) -> Tensor:
        # 1. Global DCT-domain complex-equivalent gating
        h = self.norm1(x)
        y = self._dct2d(h)
        half_c = self.dim // 2
        r = y[:, :half_c, :, :]
        i = y[:, half_c:, :, :]
        r_out = self.gate_re * r - self.gate_im * i
        i_out = self.gate_im * r + self.gate_re * i
        y_gated = r_out.cat(i_out, dim=1) + self.spec_bias
        x = x + self._idct2d(y_gated)

        # 2. Pointwise channel mixing FFN
        f = self.norm2(x)
        f = self.ffn_pw1(f).gelu()
        f = self.ffn_pw2(f)
        return x + f


# ---------------------------------------------------------------------------
# 5. Per-Band Embedding Head
# ---------------------------------------------------------------------------
class BandEmbeddingHead:
    """Refines a Haar frequency-band map and projects it to an L2-normed embedding."""

    def __init__(self, in_ch: int, out_dim: int = 64):
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch)
        self.norm_s = LayerNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.fc = nn.Linear(in_ch * 2, out_dim)
        self.norm_e = LayerNorm1d(out_dim)

    def __call__(self, x: Tensor) -> Tensor:
        h = x + self.pw(self.norm_s(self.dw(x)).gelu())
        avg_p = h.mean(axis=(2, 3))
        max_p = h.max(axis=(2, 3))
        emb = self.norm_e(self.fc(avg_p.cat(max_p, dim=1)))
        return l2_normalize(emb, axis=-1)


# ---------------------------------------------------------------------------
# 6. EpiFourierNet (full encoder with structured dual output)
# ---------------------------------------------------------------------------
class EpiFourierNet:
    """Frequency/wavelet-disentangled global-receptive-field epigraphy encoder.

    Default configuration targets ~1.1M trainable params (well under 3M budget)
    for 64x64 6-channel geometric glyph inputs.

    Outputs dict:
        "global_emb":        (B, global_dim) L2-normalized embedding (default 128-d)
        "band_embs":         (B, 4, band_dim) L2-normalized embeddings (default 4x64-d)
        "band_names":        ("coarse_layout", "horizontal", "vertical", "diagonal")
        "band_gates":        (B, 4) adaptive frequency gate values in (0, 2)
        "degradation_stats": (B, 6) [ink_density, ink_std, hf, lh, hl, hh ratios]
        "x_recon":           (B, in_ch, H, W) adaptively gated Haar IDWT reconstruction
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        dims: Tuple[int, int, int] = (64, 128, 192),
        depths: Tuple[int, int, int] = (1, 2, 2),
        band_ch: int = 48,
        global_dim: int = 128,
        band_dim: int = 64,
        ffn_expand: int = 2,
    ):
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        self.in_ch = in_ch
        self.img_size = img_size
        self.dims = dims
        self.depths = depths
        self.band_ch = band_ch
        self.global_dim = global_dim
        self.band_dim = band_dim
        self.band_names = BAND_NAMES

        h1 = img_size // 2  # 32 for 64x64
        h2 = img_size // 4  # 16 for 64x64
        h3 = img_size // 8  # 8  for 64x64

        # 1. Multi-level Haar wavelet stem + FrequencyAdaptiveGate
        self.haar_stem = MultiLevelHaarStem(in_ch=in_ch, stem_dim=dims[0], band_ch=band_ch)

        # 2. Stage 1 (H/2 x H/2): global receptive field from layer 1 via DCT-2D
        self.stage1: List[SpectralDCTBlock] = [
            SpectralDCTBlock(dims[0], h1, h1, ffn_expand=ffn_expand)
            for _ in range(depths[0])
        ]

        # 3. Downsample 1->2 fused with the 4 gated Haar subbands at H/4 x H/4
        self.down1_norm = LayerNorm2d(dims[0])
        self.down1_conv = nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2)
        self.band_fuse = nn.Conv2d(dims[1] + 4 * band_ch, dims[1], kernel_size=1)
        self.band_fuse_norm = LayerNorm2d(dims[1])

        # 4. Stage 2 (H/4 x H/4): spectral mixing on wavelet-fused representation
        self.stage2: List[SpectralDCTBlock] = [
            SpectralDCTBlock(dims[1], h2, h2, ffn_expand=ffn_expand)
            for _ in range(depths[1])
        ]

        # 5. Downsample 2->3
        self.down2_norm = LayerNorm2d(dims[1])
        self.down2_conv = nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2)

        # 6. Stage 3 (H/8 x H/8): deep semantic spectral mixing
        self.stage3: List[SpectralDCTBlock] = [
            SpectralDCTBlock(dims[2], h3, h3, ffn_expand=ffn_expand)
            for _ in range(depths[2])
        ]
        self.final_norm = LayerNorm2d(dims[2])

        # 7. Four explicit frequency-band-aware embedding heads (4 x 64-d)
        self.band_heads: List[BandEmbeddingHead] = [
            BandEmbeddingHead(band_ch, out_dim=band_dim) for _ in range(4)
        ]

        # 8. Global embedding head (1x1 avg + 1x1 max + 2x2 avg + 4*band_dim -> 128-d)
        pool_dim = dims[2] * 6 + 4 * band_dim
        self.global_fc = nn.Linear(pool_dim, global_dim)
        self.global_norm = LayerNorm1d(global_dim)

    def _pool_global(self, x: Tensor, band_embs: Tensor) -> Tensor:
        avg1 = x.mean(axis=(2, 3))
        max1 = x.max(axis=(2, 3))
        h2 = x.shape[2] // 2
        w2 = x.shape[3] // 2
        avg2 = x.avg_pool2d(kernel_size=(h2, w2), stride=(h2, w2)).reshape(x.shape[0], -1)
        band_flat = band_embs.reshape(x.shape[0], -1)
        feat = avg1.cat(max1, avg2, band_flat, dim=1)
        return l2_normalize(self.global_norm(self.global_fc(feat)), axis=-1)

    def __call__(self, x: Tensor) -> Dict[str, object]:
        stem_out = self.haar_stem(x)
        h = stem_out["stem_feat"]
        f_ll, f_lh, f_hl, f_hh = stem_out["bands"]

        for blk in self.stage1:
            h = blk(h)

        # Downsample and fuse with gated Haar frequency bands at H/4 x H/4
        h = self.down1_conv(self.down1_norm(h))
        bands_cat = f_ll.cat(f_lh, f_hl, f_hh, dim=1)
        h = self.band_fuse_norm(self.band_fuse(h.cat(bands_cat, dim=1))).gelu()

        for blk in self.stage2:
            h = blk(h)

        h = self.down2_conv(self.down2_norm(h))
        for blk in self.stage3:
            h = blk(h)
        h = self.final_norm(h)

        # Structured frequency-band embeddings: (B, 4, band_dim)
        b_list = [
            head(feat)
            for head, feat in zip(self.band_heads, (f_ll, f_lh, f_hl, f_hh))
        ]
        band_embs = Tensor.stack(*b_list, dim=1)

        # Global embedding: (B, global_dim)
        global_emb = self._pool_global(h, band_embs)

        return {
            "global_emb": global_emb,
            "band_embs": band_embs,
            "band_names": self.band_names,
            "band_gates": stem_out["band_gates"],
            "degradation_stats": stem_out["degradation_stats"],
            "x_recon": stem_out["x_recon"],
        }

    def param_breakdown(self) -> Dict[str, int]:
        """Return trainable parameter counts per submodule (excludes fixed bases)."""
        bd = {
            "haar_stem": _count_trainable_params(self.haar_stem),
            "stage1": sum(_count_trainable_params(b) for b in self.stage1),
            "down1_and_fuse": (
                _count_trainable_params(self.down1_norm)
                + _count_trainable_params(self.down1_conv)
                + _count_trainable_params(self.band_fuse)
                + _count_trainable_params(self.band_fuse_norm)
            ),
            "stage2": sum(_count_trainable_params(b) for b in self.stage2),
            "down2": (
                _count_trainable_params(self.down2_norm)
                + _count_trainable_params(self.down2_conv)
            ),
            "stage3": (
                sum(_count_trainable_params(b) for b in self.stage3)
                + _count_trainable_params(self.final_norm)
            ),
            "band_heads": sum(_count_trainable_params(h) for h in self.band_heads),
            "global_head": (
                _count_trainable_params(self.global_fc)
                + _count_trainable_params(self.global_norm)
            ),
        }
        bd["total"] = sum(bd.values())
        return bd
