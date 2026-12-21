#!/usr/bin/env python3
"""Foundation Teacher Extraction & Dense Patch Distillation Pipeline (Colab-ready).

Extracts BOTH global `[CLS]` (or pooled) embeddings AND dense 2D spatial patch grids
(e.g. `8x8` avg-pooled from `16x16` patches, PCA-compressed to `64-d` fp16) from:
  - `facebook/dinov2-base`                  (768-d, 16x16 patches at 224x224)
  - `facebook/dinov2-large`                 (1024-d, 16x16 patches at 224x224)
  - `google/siglip2-base-patch16-naflex`    (768-d, 14x14 patches at 224x224 -> 8x8)

Key design properties:
  1. PyTorch / HuggingFace / PEFT are **strictly optional & CLI-gated** so pure-NumPy
     preprocessing, PCA compression, and `tinygrad 0.14` distillation loss tests run
     locally in <1s without GPU or model downloads.
  2. Crisp 3-channel geometric rendering `[soft_skel, sdf, mask]` upsampled cleanly
     with aspect preservation and padding to `224x224` so vision transformers see
     sharp epigraphic stroke topology rather than flat binary pixels.
  3. Pure `tinygrad 0.14` `DenseTeacherKDLoss` distills:
       - Global cosine alignment (`1 - cos(g_s, stopgrad(g_t))`)
       - Batch relational geometry (off-diagonal RKD/CKA KL divergence)
       - Dense 2D spatial patch-to-patch self-similarity Gram matrix MSE
     Any `<3M` epigraphy-native student (`EpiNet v4`, `EpiFourierNet`, `EpiTopoGNN`,
     `EpiMAE`) inherits DINOv2's cross-edition structural correspondence with zero
     inference-time overhead.

Example Colab GPU command:
  pip install "torch>=2.2" "transformers>=4.48" "peft>=0.13" "numpy>=1.26" "pillow>=10.0"
  python3 training/exp_teacher_dinov2.py \\
    --model facebook/dinov2-base \\
    --train-npz ./training_data/epibench_train64_clean.npz \\
    --eval-npz ./training_data/epibench_eval64.npz \\
    --out-dir ./teacher_cache/dinov2_base \\
    --grid-size 8 --patch-pca-dim 64 --batch-size 128 \\
    --finetune-epochs 0 --finetune-mode lora
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    from tinygrad import Tensor, dtypes, nn

    _HAS_TINYGRAD = True
except ImportError:  # pragma: no cover - optional for pure-NumPy usage
    Tensor = None  # type: ignore[assignment]
    dtypes = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TINYGRAD = False


MODEL_PRESETS: Dict[str, str] = {
    "dinov2-base": "facebook/dinov2-base",
    "dinov2-large": "facebook/dinov2-large",
    "siglip2-base": "google/siglip2-base-patch16-naflex",
}

DEFAULT_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DEFAULT_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Pure-NumPy geometric preprocessing (64x64 bit-packed -> 224x224 3-ch RGB)
# ---------------------------------------------------------------------------
def unpack_64x64_bits(bits: np.ndarray) -> np.ndarray:
    """Unpack `(N, 512)` uint8 bit-packed masks/skeletons into `(N, 64, 64)` float32 in `{0, 1}`."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 512:
        raise ValueError(f"Expected bit-packed shape (N, 512), got {arr.shape}")
    return np.unpackbits(arr, axis=1).reshape(arr.shape[0], 64, 64).astype(np.float32)


def _min_pool3x3_np(x: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 min-pooling with edge replication for `(B, H, W)` float32."""
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = p[:, 1:-1, 1:-1].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            np.minimum(out, p[:, dy : dy + x.shape[1], dx : dx + x.shape[2]], out=out)
    return out


def _box_pool3x3_np(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(avg3x3, max3x3)` for `(B, H, W)` float32 using zero padding."""
    B, H, W = x.shape
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    acc = np.zeros_like(x)
    mx = np.zeros_like(x)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            patch = p[:, dy : dy + H, dx : dx + W]
            acc += patch
            np.maximum(mx, patch, out=mx)
    return acc * (1.0 / 9.0), mx


def compute_soft_skel_and_sdf_np(
    mask64: np.ndarray,
    skel64: np.ndarray,
    sdf_steps: Tuple[int, int] = (4, 3),
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy `soft_skel` in `[0, 1]` and signed chamfer `sdf` in `[-1, 1]`.

    Matches `training/epinet_models.py::build_4ch_geometric_input` formula exactly.
    """
    m = np.clip(np.asarray(mask64, dtype=np.float32), 0.0, 1.0)
    s = np.clip(np.asarray(skel64, dtype=np.float32), 0.0, 1.0)
    if m.ndim == 2:
        m = m[None, :, :]
        s = s[None, :, :]

    s_avg, s_max = _box_pool3x3_np(s)
    soft_skel = np.clip(0.55 * s + 0.30 * s_max + 0.15 * s_avg, 0.0, 1.0)

    bg_steps, fg_steps = sdf_steps
    fg = (m > 0.35).astype(np.float32)

    d_bg = (1.0 - fg) * 6.0
    for _ in range(bg_steps):
        d_bg = np.minimum(d_bg, _min_pool3x3_np(d_bg) + 1.0)

    d_fg = fg * 4.0
    for _ in range(fg_steps):
        d_fg = np.minimum(d_fg, _min_pool3x3_np(d_fg) + 1.0)

    sdf = np.tanh((d_fg - d_bg) * (1.0 / 2.5)).astype(np.float32)
    return soft_skel, sdf


def _resize_bilinear_hwc(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast vectorized bilinear resize for a single `(H, W, C)` float32 array in pure NumPy."""
    h, w, c = img.shape
    if h == out_h and w == out_w:
        return img.copy()

    y = (np.arange(out_h, dtype=np.float32) + 0.5) * (h / out_h) - 0.5
    x = (np.arange(out_w, dtype=np.float32) + 0.5) * (w / out_w) - 0.5
    y = np.clip(y, 0.0, max(h - 1, 0))
    x = np.clip(x, 0.0, max(w - 1, 0))

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)

    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def render_glyphs_to_rgb224(
    mask64: np.ndarray,
    skel64: np.ndarray,
    aspect_q: Optional[np.ndarray] = None,
    out_size: int = 224,
    pad_px: int = 12,
    sdf_steps: Tuple[int, int] = (4, 3),
    sharpen_contrast: bool = True,
    return_uint8: bool = True,
) -> np.ndarray:
    """Render `(N, 64, 64)` mask & skeleton into aspect-preserved 3-ch `(N, out_size, out_size, 3)`.

    Channel layout designed for DINOv2 / SigLIP2 structural perception:
      - Ch 0 (R): `soft_skel` (medial axis stroke topology, contrast-boosted if enabled)
      - Ch 1 (G): `0.5 * (sdf + 1.0)` (bounded signed chamfer distance field)
      - Ch 2 (B): `mask` (clean binary/soft glyph silhouette)

    If `aspect_q` (uint16 = `round(aspect * 1000)`) is provided and valid (> 0), we
    preserve the glyph's aspect inside the padded square canvas of side `out_size`.
    """
    m = np.clip(np.asarray(mask64, dtype=np.float32), 0.0, 1.0)
    s = np.clip(np.asarray(skel64, dtype=np.float32), 0.0, 1.0)
    single = m.ndim == 2
    if single:
        m = m[None, :, :]
        s = s[None, :, :]

    n = m.shape[0]
    soft_skel, sdf = compute_soft_skel_and_sdf_np(m, s, sdf_steps=sdf_steps)
    sdf01 = np.clip(0.5 * (sdf + 1.0), 0.0, 1.0)

    if sharpen_contrast:
        # Boost thin skeleton ridge contrast slightly and keep mask crisp
        soft_skel = np.clip(np.power(soft_skel, 0.75), 0.0, 1.0)
        # Mild S-curve around 0.5 on SDF for sharper stroke boundaries
        sdf01 = np.clip(0.5 + 0.65 * (sdf01 - 0.5), 0.0, 1.0)

    inner_max = max(8, int(out_size) - 2 * int(pad_px))
    out = np.zeros((n, out_size, out_size, 3), dtype=np.float32)

    for i in range(n):
        src = np.stack([soft_skel[i], sdf01[i], m[i]], axis=-1)  # (64, 64, 3)
        # Tight foreground background value for SDF channel is ~0.0 (far bg tanh(-6/2.5))
        bg_val = np.array([0.0, float(sdf01[i, 0, 0]), 0.0], dtype=np.float32)

        if aspect_q is not None and i < len(aspect_q) and float(aspect_q[i]) > 0.0:
            # Find tight foreground crop when aspect metadata is supplied, then preserve ratio
            ys, xs = np.nonzero(m[i] > 0.25)
            if ys.size >= 4:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                crop = src[y0:y1, x0:x1]
                aspect = float(np.clip(float(aspect_q[i]) / 1000.0, 0.15, 6.5))
                if aspect >= 1.0:
                    tw = inner_max
                    th = max(4, int(round(inner_max / aspect)))
                else:
                    th = inner_max
                    tw = max(4, int(round(inner_max * aspect)))
                resized = _resize_bilinear_hwc(crop, th, tw)
            else:
                th = tw = inner_max
                resized = _resize_bilinear_hwc(src, th, tw)
        else:
            th = tw = inner_max
            resized = _resize_bilinear_hwc(src, th, tw)

        canvas = np.broadcast_to(bg_val, (out_size, out_size, 3)).copy()
        oy = (out_size - th) // 2
        ox = (out_size - tw) // 2
        canvas[oy : oy + th, ox : ox + tw] = np.clip(resized, 0.0, 1.0)
        out[i] = canvas

    if return_uint8:
        res = np.rint(out * 255.0).clip(0, 255).astype(np.uint8)
    else:
        res = out
    return res[0] if single else res


# ---------------------------------------------------------------------------
# Dense patch grid pooling, PCA compression & storage estimator (pure NumPy)
# ---------------------------------------------------------------------------
def pool_patch_grid(
    patches: np.ndarray,
    src_grid: Optional[int] = None,
    dst_grid: int = 8,
) -> np.ndarray:
    """Spatially average-pool ViT patch tokens to a compact `(N, dst_grid, dst_grid, D)` grid.

    Accepts `(N, P, D)` (where `P = src_grid * src_grid`) or `(N, H, W, D)`.
    Handles non-divisible sizes (e.g. SigLIP2 `14x14 -> 8x8`) via exact adaptive box averaging.
    """
    x = np.asarray(patches, dtype=np.float32)
    if x.ndim == 3:
        n, p, d = x.shape
        if src_grid is None:
            src_grid = int(round(math.sqrt(p)))
            if src_grid * src_grid != p:
                raise ValueError(f"Patch count {p} is not a perfect square; pass src_grid explicitly")
        x = x.reshape(n, src_grid, src_grid, d)
    elif x.ndim != 4:
        raise ValueError(f"Expected (N, P, D) or (N, H, W, D) patches, got {x.shape}")

    n, h, w, d = x.shape
    if h == dst_grid and w == dst_grid:
        return x.copy()

    if h % dst_grid == 0 and w % dst_grid == 0:
        ky, kx = h // dst_grid, w // dst_grid
        return x.reshape(n, dst_grid, ky, dst_grid, kx, d).mean(axis=(2, 4)).astype(np.float32)

    # Adaptive average pooling for non-divisible grids (e.g. 14x14 -> 8x8)
    out = np.empty((n, dst_grid, dst_grid, d), dtype=np.float32)
    for gy in range(dst_grid):
        y0 = int(math.floor(gy * h / dst_grid))
        y1 = max(y0 + 1, int(math.ceil((gy + 1) * h / dst_grid)))
        for gx in range(dst_grid):
            x0 = int(math.floor(gx * w / dst_grid))
            x1 = max(x0 + 1, int(math.ceil((gx + 1) * w / dst_grid)))
            out[:, gy, gx, :] = x[:, y0:y1, x0:x1, :].mean(axis=(1, 2))
    return out


def fit_patch_pca(
    patch_grid: np.ndarray,
    n_components: int = 64,
    max_fit_samples: int = 4096,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Fit centered SVD/PCA basis on flattened patch tokens `(N, G, G, D)` -> `(D, K)`."""
    x = np.asarray(patch_grid, dtype=np.float32)
    if x.ndim == 4:
        n, gh, gw, d = x.shape
        if n > max_fit_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=max_fit_samples, replace=False)
            x = x[idx]
        flat = x.reshape(-1, d)
    elif x.ndim == 2:
        flat = x
        d = flat.shape[1]
    else:
        raise ValueError(f"Expected (N, G, G, D) or (M, D), got {x.shape}")

    k = min(int(n_components), d, flat.shape[0])
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc = (flat - mean).astype(np.float64, copy=False)

    # Use covariance eigendecomposition when M > D for speed & tiny memory footprint
    m = xc.shape[0]
    if m > d:
        cov = (xc.T @ xc) / max(m - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        components = eigvecs[:, order[:k]].astype(np.float32)
        total_var = float(eigvals.sum())
        evr = (eigvals[:k] / max(total_var, 1e-12)).astype(np.float32)
    else:
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        var = (s ** 2) / max(m - 1, 1)
        components = vt[:k].T.astype(np.float32)
        total_var = float(var.sum())
        evr = (var[:k] / max(total_var, 1e-12)).astype(np.float32)

    return {
        "mean": mean,
        "components": components,
        "explained_var_ratio": evr,
    }


def transform_patch_pca(
    patch_grid: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    dtype: Any = np.float16,
    l2_normalize: bool = False,
) -> np.ndarray:
    """Project `(..., D)` patch grid into compact `(..., K)` PCA subspace (default `fp16`)."""
    x = np.asarray(patch_grid, dtype=np.float32)
    proj = (x - mean.astype(np.float32)) @ components.astype(np.float32)
    if l2_normalize:
        norms = np.maximum(np.linalg.norm(proj, axis=-1, keepdims=True), 1e-6)
        proj = proj / norms
    return proj.astype(dtype)


def reconstruct_patch_pca(
    patch_grid_pca: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Reconstruct `(..., K)` PCA-compressed patch grid back to `(..., D)` float32."""
    z = np.asarray(patch_grid_pca, dtype=np.float32)
    return (z @ components.astype(np.float32).T + mean.astype(np.float32)).astype(np.float32)


def estimate_storage_mb(
    n_glyphs: int,
    global_dim: int = 768,
    grid_size: int = 8,
    patch_pca_dim: int = 64,
    fp16: bool = True,
) -> Dict[str, float]:
    """Estimate exact raw and approximate compressed `.npz` storage in MB (10^6 bytes)."""
    bpe = 2.0 if fp16 else 4.0
    global_mb = n_glyphs * global_dim * bpe / 1e6
    patch_mb = n_glyphs * (grid_size * grid_size) * patch_pca_dim * bpe / 1e6
    pca_meta_mb = (global_dim + global_dim * patch_pca_dim + patch_pca_dim) * 4.0 / 1e6
    raw_total = global_mb + patch_mb + pca_meta_mb
    # fp16 embeddings typically compress ~5-12% with deflate
    est_npz_total = raw_total * 0.90
    return {
        "n_glyphs": float(n_glyphs),
        "global_mb": round(global_mb, 2),
        "patch_grid_mb": round(patch_mb, 2),
        "pca_meta_mb": round(pca_meta_mb, 2),
        "raw_total_mb": round(raw_total, 2),
        "est_npz_compressed_mb": round(est_npz_total, 2),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy reference DenseTeacherKDLoss (fast local unit tests, zero deps)
# ---------------------------------------------------------------------------
def _l2_norm_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)
    return x / n


def _flatten_patches_np(p: np.ndarray) -> np.ndarray:
    """Normalize patch layout to `(B, N_p, C)` float32."""
    arr = np.asarray(p, dtype=np.float32)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        # Accept either NHWC (B, G, G, D) or NCHW (B, C, H, W)
        # Heuristic: square spatial dims H==W on axes (1,2) => NHWC, else NCHW
        if arr.shape[1] == arr.shape[2] and arr.shape[3] != arr.shape[1]:
            b, h, w, d = arr.shape
            return arr.reshape(b, h * w, d)
        if arr.shape[2] == arr.shape[3] and arr.shape[1] != arr.shape[2]:
            b, c, h, w = arr.shape
            return np.transpose(arr, (0, 2, 3, 1)).reshape(b, h * w, c)
        # Ambiguous square tensor (e.g. B, 8, 8, 8): default to NHWC
        b, h, w, d = arr.shape
        return arr.reshape(b, h * w, d)
    raise ValueError(f"Expected 3D or 4D patch tensor, got {arr.shape}")


def dense_teacher_kd_loss_np(
    global_stu: np.ndarray,
    global_tch: np.ndarray,
    patches_stu: np.ndarray,
    patches_tch: np.ndarray,
    w_global: float = 1.0,
    w_rkd: float = 0.5,
    w_gram: float = 2.0,
    temp: float = 0.07,
) -> Dict[str, float]:
    """Pure-NumPy reference implementation of `DenseTeacherKDLoss`."""
    gs = _l2_norm_np(np.asarray(global_stu, dtype=np.float32))
    gt = _l2_norm_np(np.asarray(global_tch, dtype=np.float32))
    if gs.shape != gt.shape:
        raise ValueError(f"Global shapes must match in reference loss: {gs.shape} vs {gt.shape}")

    # 1. Global cosine alignment: 1 - cos
    l_global = float((1.0 - (gs * gt).sum(axis=-1)).mean())

    # 2. Batch relational geometry (off-diagonal RKD/CKA KL divergence)
    b = gs.shape[0]
    if b >= 2:
        eye = np.eye(b, dtype=bool)
        sim_s = (gs @ gs.T) / float(temp)
        sim_t = (gt @ gt.T) / float(temp)
        sim_s = np.where(eye, -1e9, sim_s)
        sim_t = np.where(eye, -1e9, sim_t)

        sim_s = sim_s - sim_s.max(axis=1, keepdims=True)
        sim_t = sim_t - sim_t.max(axis=1, keepdims=True)
        log_p_s = sim_s - np.log(np.exp(sim_s).sum(axis=1, keepdims=True) + 1e-12)
        log_p_t = sim_t - np.log(np.exp(sim_t).sum(axis=1, keepdims=True) + 1e-12)
        p_t = np.exp(log_p_t)
        l_rkd = float(np.where(eye, 0.0, p_t * (log_p_t - log_p_s)).sum(axis=1).mean())
    else:
        l_rkd = 0.0

    # 3. Dense 2D spatial patch-to-patch self-similarity Gram matrix MSE (dimension-agnostic!)
    ps = _l2_norm_np(_flatten_patches_np(patches_stu))
    pt = _l2_norm_np(_flatten_patches_np(patches_tch))
    if ps.shape[1] != pt.shape[1]:
        raise ValueError(f"Patch count mismatch: student {ps.shape[1]} vs teacher {pt.shape[1]}")
    gram_s = np.matmul(ps, np.swapaxes(ps, -1, -2))  # (B, N_p, N_p)
    gram_t = np.matmul(pt, np.swapaxes(pt, -1, -2))  # (B, N_p, N_p)
    l_gram = float(((gram_s - gram_t) ** 2).mean())

    total = w_global * l_global + w_rkd * l_rkd + w_gram * l_gram
    return {
        "loss": float(total),
        "l_global": l_global,
        "l_rkd": l_rkd,
        "l_gram": l_gram,
    }


# ---------------------------------------------------------------------------
# Pure tinygrad 0.14 DenseTeacherKDLoss
# ---------------------------------------------------------------------------
class DenseTeacherKDLoss:
    """Pure `tinygrad 0.14` Dense Patch-Relation Teacher Distillation Loss.

    Combines:
      1. `l_global`: Global cosine alignment `1 - cos(l2(proj(g_s)), l2(stopgrad(g_t)))`
      2. `l_rkd`:    Batch off-diagonal relational KL divergence `KL(P_t || P_s)`
      3. `l_gram`:   Dense 2D spatial patch self-similarity Gram matrix MSE
                     `(G_s - G_t)^2`, where `G = P_norm @ P_norm^T` is `(B, N_p, N_p)`.
                     Dimension-agnostic across student and teacher channel widths!

    Accepts:
      - `global_stu`: `(B, D_s)` Tensor
      - `global_tch`: `(B, D_t)` Tensor (detached automatically)
      - `patches_stu`: `(B, N_p, C_s)` or `(B, C_s, H, W)` (NCHW) or `(B, H, W, C_s)` (NHWC)
      - `patches_tch`: `(B, N_p, D_t)` or `(B, G, G, D_t)` (detached automatically)
    """

    def __init__(
        self,
        stu_global_dim: Optional[int] = None,
        tch_global_dim: Optional[int] = None,
        w_global: float = 1.0,
        w_rkd: float = 0.5,
        w_gram: float = 2.0,
        temp: float = 0.07,
        patch_layout: str = "auto",
    ) -> None:
        if not _HAS_TINYGRAD:
            raise ImportError("tinygrad is required for DenseTeacherKDLoss; use dense_teacher_kd_loss_np otherwise")
        self.w_global = float(w_global)
        self.w_rkd = float(w_rkd)
        self.w_gram = float(w_gram)
        self.temp = float(temp)
        self.patch_layout = patch_layout

        # Optional linear adapter when student global_dim != teacher global_dim
        if (
            stu_global_dim is not None
            and tch_global_dim is not None
            and int(stu_global_dim) != int(tch_global_dim)
        ):
            self.global_proj = nn.Linear(int(stu_global_dim), int(tch_global_dim), bias=False)
        else:
            self.global_proj = None

    @staticmethod
    def _l2_norm(x: "Tensor", eps: float = 1e-6) -> "Tensor":
        return x / ((x * x).sum(axis=-1, keepdim=True) + eps).sqrt()

    def _to_bnc(self, p: "Tensor", layout: Optional[str] = None) -> "Tensor":
        if p.ndim == 3:
            return p
        if p.ndim == 4:
            mode = self.patch_layout if layout is None else layout
            if mode == "nchw":
                b, c, h, w = p.shape
                return p.permute(0, 2, 3, 1).reshape(b, h * w, c)
            if mode == "nhwc":
                b, h, w, c = p.shape
                return p.reshape(b, h * w, c)
            # Auto-detect NCHW vs NHWC
            if p.shape[2] == p.shape[3] and p.shape[1] != p.shape[2]:
                b, c, h, w = p.shape
                return p.permute(0, 2, 3, 1).reshape(b, h * w, c)
            b, h, w, c = p.shape
            return p.reshape(b, h * w, c)
        raise ValueError(f"Expected 3D or 4D patch tensor, got shape {tuple(p.shape)}")

    def __call__(
        self,
        global_stu: "Tensor",
        global_tch: "Tensor",
        patches_stu: "Tensor",
        patches_tch: "Tensor",
        return_parts: bool = False,
    ):
        gs_in = self.global_proj(global_stu) if self.global_proj is not None else global_stu
        gs = self._l2_norm(gs_in)
        gt = self._l2_norm(global_tch.detach())

        # 1. Global cosine alignment
        l_global = (1.0 - (gs * gt).sum(axis=-1)).mean()

        # 2. Batch relational geometry (off-diagonal RKD/CKA KL divergence)
        b = gs.shape[0]
        if b >= 2:
            eye = Tensor.eye(b).cast(dtypes.bool)
            sim_s = eye.where(-1e4, (gs @ gs.T) * (1.0 / self.temp))
            sim_t = eye.where(-1e4, (gt @ gt.T) * (1.0 / self.temp))
            log_p_t = sim_t.log_softmax(axis=1)
            p_t = log_p_t.exp()
            log_p_s = sim_s.log_softmax(axis=1)
            l_rkd = eye.where(0.0, p_t * (log_p_t - log_p_s)).sum(axis=1).mean()
        else:
            l_rkd = Tensor.zeros((), dtype=gs.dtype)

        # 3. Dense 2D spatial patch-to-patch self-similarity Gram matrix MSE
        # Teacher patch grids extracted by this pipeline are always NHWC (B, G, G, D) or (B, N_p, D).
        ps = self._l2_norm(self._to_bnc(patches_stu, layout=self.patch_layout))
        pt = self._l2_norm(self._to_bnc(patches_tch.detach(), layout="nhwc"))
        gram_s = ps @ ps.transpose(-1, -2)  # (B, N_p, N_p)
        gram_t = pt @ pt.transpose(-1, -2)  # (B, N_p, N_p)
        l_gram = ((gram_s - gram_t) ** 2).mean()

        total = self.w_global * l_global + self.w_rkd * l_rkd + self.w_gram * l_gram
        if return_parts:
            return total, {"l_global": l_global, "l_rkd": l_rkd, "l_gram": l_gram}
        return total


# ---------------------------------------------------------------------------
# CLI-gated PyTorch / HuggingFace extraction + optional ArcFace/LoRA finetune
# ---------------------------------------------------------------------------
def _require_torch_hf():
    try:
        import torch
        import torch.nn as torch_nn
        import torch.nn.functional as F
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise ImportError(
            "PyTorch & transformers are required for GPU extraction. Run on Colab GPU:\n"
            '  pip install "torch>=2.2" "transformers>=4.48" "peft>=0.13" "numpy>=1.26" "pillow>=10.0"'
        ) from exc
    return torch, torch_nn, F, AutoImageProcessor, AutoModel


def _extract_global_and_patches_torch(model: Any, pixel_values: Any, model_name: str, grid_size: int):
    """Forward pass returning `(global_emb [B, D], patch_grid [B, G, G, D])` for DINOv2 / SigLIP2."""
    torch, _, F, _, _ = _require_torch_hf()
    name_l = model_name.lower()

    if "siglip" in name_l and hasattr(model, "get_image_features"):
        vision_out = model.vision_model(pixel_values=pixel_values)
        tokens = vision_out.last_hidden_state  # (B, P, D)
        g_emb = tokens.mean(dim=1)
        patch_tokens = tokens
    else:
        out = model(pixel_values=pixel_values)
        tokens = out.last_hidden_state  # DINOv2: [CLS, patch_1..patch_P]
        g_emb = tokens[:, 0]
        patch_tokens = tokens[:, 1:]

    b, p, d = patch_tokens.shape
    side = int(round(math.sqrt(p)))
    if side * side != p:
        raise ValueError(f"Expected square patch token count, got P={p} for {model_name}")
    grid = patch_tokens.reshape(b, side, side, d).permute(0, 3, 1, 2)  # (B, D, S, S)
    pooled = F.adaptive_avg_pool2d(grid, (grid_size, grid_size)).permute(0, 2, 3, 1)  # (B, G, G, D)
    return g_emb, pooled


def _maybe_finetune_teacher_torch(
    model: Any,
    mask64: np.ndarray,
    skel64: np.ndarray,
    labels: np.ndarray,
    aspect_q: Optional[np.ndarray],
    train_indices: np.ndarray,
    model_name: str,
    image_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    epochs: int,
    mode: str,
    lr: float,
    batch_size: int,
    device: str,
    arcface_scale: float = 24.0,
    arcface_margin: float = 0.25,
) -> Any:
    """Lightweight optional teacher adaptation (linear-probe / LoRA / full + ArcFace/CosFace)."""
    if epochs <= 0:
        return model
    torch, torch_nn, F, _, _ = _require_torch_hf()

    unique_labels = np.unique(labels[train_indices])
    remap = {int(c): i for i, c in enumerate(unique_labels)}
    num_classes = len(unique_labels)
    print(f"[finetune] mode={mode}, epochs={epochs}, classes={num_classes}, samples={len(train_indices)}")

    if mode == "linear":
        for p in model.parameters():
            p.requires_grad_(False)
    elif mode == "lora":
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for --finetune-mode lora. Install with: pip install 'peft>=0.13'"
            ) from exc
        target_modules = ["query", "value"] if "dinov2" in model_name.lower() else ["q_proj", "v_proj"]
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown --finetune-mode: {mode}")

    # Infer hidden dim with one dummy pass
    model.to(device)
    model.train()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, image_size, image_size, device=device)
        g_dummy, _ = _extract_global_and_patches_torch(model, dummy, model_name, grid_size=4)
        feat_dim = int(g_dummy.shape[-1])

    # Lightweight CosFace/ArcFace-style cosine margin head
    cls_weight = torch_nn.Parameter(torch.randn(num_classes, feat_dim, device=device) * 0.02)
    params = [p for p in model.parameters() if p.requires_grad] + [cls_weight]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(42)

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    for ep in range(1, epochs + 1):
        perm = rng.permutation(train_indices)
        loss_sum = 0.0
        steps = 0
        t0 = time.time()
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            aq = aspect_q[idx] if aspect_q is not None else None
            rgb = render_glyphs_to_rgb224(
                mask64[idx], skel64[idx], aspect_q=aq, out_size=image_size, return_uint8=False
            )
            x = torch.from_numpy(np.transpose(rgb, (0, 3, 1, 2))).to(device)
            x = (x - mean_t) / std_t
            y = torch.tensor([remap[int(c)] for c in labels[idx]], dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.float16):
                g_emb, _ = _extract_global_and_patches_torch(model, x, model_name, grid_size=4)
                gn = F.normalize(g_emb.float(), dim=-1)
                wn = F.normalize(cls_weight.float(), dim=-1)
                cos = torch.matmul(gn, wn.t())
                one_hot = F.one_hot(y, num_classes=num_classes).float()
                logits = (cos - one_hot * arcface_margin) * arcface_scale
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            loss_sum += float(loss.item())
            steps += 1
        print(f"  [finetune ep {ep}/{epochs}] loss={loss_sum / max(steps, 1):.4f} ({time.time() - t0:.1f}s)")

    model.eval()
    return model


def _extract_split_torch(
    model: Any,
    mask64: np.ndarray,
    skel64: np.ndarray,
    aspect_q: Optional[np.ndarray],
    model_name: str,
    image_size: int,
    grid_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched GPU extraction returning `(global_fp16 [N, D], patch_grid_fp32 [N, G, G, D])`."""
    torch, _, F, _, _ = _require_torch_hf()
    n = mask64.shape[0]
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    globals_out = []
    patches_out = []
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            aq = aspect_q[start:end] if aspect_q is not None else None
            rgb = render_glyphs_to_rgb224(
                mask64[start:end], skel64[start:end], aspect_q=aq, out_size=image_size, return_uint8=False
            )
            x = torch.from_numpy(np.transpose(rgb, (0, 3, 1, 2))).to(device)
            x = (x - mean_t) / std_t

            with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.float16):
                g_emb, p_grid = _extract_global_and_patches_torch(model, x, model_name, grid_size=grid_size)
                g_emb = F.normalize(g_emb.float(), dim=-1)
                p_grid = F.normalize(p_grid.float(), dim=-1)

            globals_out.append(g_emb.cpu().numpy().astype(np.float16))
            patches_out.append(p_grid.cpu().numpy().astype(np.float16))

            if (start // batch_size) % 50 == 0 or end == n:
                elapsed = time.time() - t0
                rate = end / max(elapsed, 1e-6)
                print(f"  extracted {end}/{n} ({rate:.1f} img/s)", flush=True)

    return np.concatenate(globals_out, axis=0), np.concatenate(patches_out, axis=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract DINOv2/SigLIP2 global [CLS] + PCA-compressed dense 2D patch grids."
    )
    p.add_argument(
        "--model",
        default="facebook/dinov2-base",
        help="HF model ID or preset (dinov2-base | dinov2-large | siglip2-base)",
    )
    p.add_argument("--train-npz", required=True, help="Path to epibench_train64_clean.npz")
    p.add_argument("--eval-npz", default=None, help="Optional path to epibench_eval64.npz")
    p.add_argument("--out-dir", required=True, help="Output directory for compressed teacher .npz")
    p.add_argument("--image-size", type=int, default=224, help="Input resolution for ViT teacher")
    p.add_argument("--grid-size", type=int, default=8, help="Pooled spatial patch grid size (G x G)")
    p.add_argument("--patch-pca-dim", type=int, default=64, help="PCA dim for dense patch storage")
    p.add_argument("--pca-fit-samples", type=int, default=4096, help="Glyphs sampled to fit PCA")
    p.add_argument("--batch-size", type=int, default=128, help="Extraction batch size")
    p.add_argument("--device", default="cuda", help="Torch device (cuda | cpu | mps)")
    p.add_argument("--max-glyphs", type=int, default=0, help="Optional debug cap (0 = all glyphs)")
    p.add_argument("--finetune-epochs", type=int, default=0, help="Optional teacher adaptation epochs")
    p.add_argument("--finetune-mode", choices=["linear", "lora", "full"], default="lora")
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--use-all-train", action="store_true", help="Include Val-A glyphs in teacher finetuning")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_name = MODEL_PRESETS.get(args.model, args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch, _, _, AutoImageProcessor, AutoModel = _require_torch_hf()
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    print(f"[teacher] Loading {model_name} on device={device} ...")

    processor = AutoImageProcessor.from_pretrained(model_name)
    mean = np.array(getattr(processor, "image_mean", DEFAULT_IMAGENET_MEAN), dtype=np.float32)
    std = np.array(getattr(processor, "image_std", DEFAULT_IMAGENET_STD), dtype=np.float32)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    train_d = np.load(args.train_npz)
    mask64 = unpack_64x64_bits(train_d["mask64_bits"])
    skel64 = unpack_64x64_bits(train_d["skel64_bits"])
    aspect_q = train_d["aspect_q"] if "aspect_q" in train_d.files else None
    labels = train_d["label_id"] if "label_id" in train_d.files else None
    val_mask = train_d["val_mask"].astype(bool) if "val_mask" in train_d.files else None

    if args.max_glyphs > 0:
        cap = min(args.max_glyphs, mask64.shape[0])
        mask64 = mask64[:cap]
        skel64 = skel64[:cap]
        if aspect_q is not None:
            aspect_q = aspect_q[:cap]
        if labels is not None:
            labels = labels[:cap]
        if val_mask is not None:
            val_mask = val_mask[:cap]

    n_train = mask64.shape[0]
    print(f"[data] Train glyphs: {n_train}")

    if args.finetune_epochs > 0:
        if labels is None:
            raise ValueError("label_id missing from train-npz; required for --finetune-epochs > 0")
        if val_mask is not None and not args.use_all_train:
            ft_idx = np.nonzero(~val_mask)[0]
        else:
            ft_idx = np.arange(n_train)
        model = _maybe_finetune_teacher_torch(
            model=model,
            mask64=mask64,
            skel64=skel64,
            labels=labels,
            aspect_q=aspect_q,
            train_indices=ft_idx,
            model_name=model_name,
            image_size=args.image_size,
            mean=mean,
            std=std,
            epochs=args.finetune_epochs,
            mode=args.finetune_mode,
            lr=args.finetune_lr,
            batch_size=min(args.batch_size, 64),
            device=device,
        )

    print(f"[extract] Extracting global [CLS] + {args.grid_size}x{args.grid_size} patch grid ...")
    g_train, p_train_full = _extract_split_torch(
        model, mask64, skel64, aspect_q, model_name,
        args.image_size, args.grid_size, mean, std, args.batch_size, device,
    )

    print(f"[pca] Fitting {args.patch_pca_dim}-d PCA on up to {args.pca_fit_samples} glyphs ...")
    pca = fit_patch_pca(p_train_full, n_components=args.patch_pca_dim, max_fit_samples=args.pca_fit_samples)
    ev_sum = float(pca["explained_var_ratio"].sum())
    print(f"[pca] Explained variance retained ({args.patch_pca_dim}-d): {ev_sum * 100:.2f}%")
    p_train_pca = transform_patch_pca(p_train_full, pca["mean"], pca["components"], dtype=np.float16)
    del p_train_full

    save_dict: Dict[str, Any] = {
        "global_fp16": g_train,
        "patch_grid_fp16": p_train_pca,
        "pca_mean": pca["mean"],
        "pca_components": pca["components"],
        "pca_explained_var_ratio": pca["explained_var_ratio"],
        "meta_model": np.array([model_name]),
        "meta_grid_size": np.array([args.grid_size], dtype=np.int32),
        "meta_global_dim": np.array([g_train.shape[1]], dtype=np.int32),
        "meta_patch_pca_dim": np.array([p_train_pca.shape[-1]], dtype=np.int32),
    }

    if args.eval_npz:
        eval_d = np.load(args.eval_npz)
        for split in ("cb", "pd"):
            mk = f"{split}_mask64_bits"
            sk = f"{split}_skel64_bits"
            if mk in eval_d.files and sk in eval_d.files:
                print(f"[extract] Eval split '{split}' ...")
                em = unpack_64x64_bits(eval_d[mk])
                es = unpack_64x64_bits(eval_d[sk])
                eaq = eval_d[f"{split}_aspect_q"] if f"{split}_aspect_q" in eval_d.files else None
                eg, ep_full = _extract_split_torch(
                    model, em, es, eaq, model_name,
                    args.image_size, args.grid_size, mean, std, args.batch_size, device,
                )
                ep_pca = transform_patch_pca(ep_full, pca["mean"], pca["components"], dtype=np.float16)
                save_dict[f"{split}_global_fp16"] = eg
                save_dict[f"{split}_patch_grid_fp16"] = ep_pca

    out_path = out_dir / "teacher_dense_fp16.npz"
    np.savez_compressed(out_path, **save_dict)
    size_mb = out_path.stat().st_size / 1e6
    est = estimate_storage_mb(n_train, g_train.shape[1], args.grid_size, p_train_pca.shape[-1], fp16=True)
    meta_path = out_dir / "teacher_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_name,
                "n_train": n_train,
                "global_dim": int(g_train.shape[1]),
                "grid_size": int(args.grid_size),
                "patch_pca_dim": int(p_train_pca.shape[-1]),
                "pca_explained_var": ev_sum,
                "finetune_epochs": int(args.finetune_epochs),
                "finetune_mode": args.finetune_mode,
                "file_size_mb": round(size_mb, 2),
                "storage_estimate": est,
            },
            f,
            indent=2,
        )
    print(f"[done] Saved {out_path} ({size_mb:.2f} MB) and {meta_path}")


if __name__ == "__main__":
    main()
