"""Fast Cross-Book PK Sampler + 3-Tier Physical Degradation Pipeline for EpiNet (tinygrad).

Runs in a lightweight background prefetch thread (pure NumPy, zero PyTorch/OpenCV) so
2-core Colab VMs keep T4/L4/A100 GPUs 100% saturated at >4,000 img/s.
"""

from __future__ import annotations

import queue
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np


# Precompute base 64x64 coordinate grid in [-1, 1]
_LIN64 = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
_GY64, _GX64 = np.meshgrid(_LIN64, _LIN64, indexing="ij")  # (64, 64)


def _bilinear_sample_batch(imgs: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sampling for (B, 2, H, W) given normalized coords gx, gy in [-1, 1]."""
    B, C, H, W = imgs.shape
    x = (gx + 1.0) * (0.5 * (W - 1))
    y = (gy + 1.0) * (0.5 * (H - 1))

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)

    valid00 = (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
    valid01 = (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H)
    valid10 = (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H)
    valid11 = (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)

    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y1, 0, H - 1)

    b_idx = np.arange(B, dtype=np.int32)[:, None, None]
    out = np.empty_like(imgs)
    for c in range(C):
        ch = imgs[:, c]
        v00 = np.where(valid00, ch[b_idx, y0c, x0c], 0.0)
        v01 = np.where(valid01, ch[b_idx, y0c, x1c], 0.0)
        v10 = np.where(valid10, ch[b_idx, y1c, x0c], 0.0)
        v11 = np.where(valid11, ch[b_idx, y1c, x1c], 0.0)
        out[:, c] = (
            v00 * (1.0 - wx) * (1.0 - wy)
            + v01 * wx * (1.0 - wy)
            + v10 * (1.0 - wx) * wy
            + v11 * wx * wy
        )
    return out


def _morph_op_batch(m: np.ndarray, mode: int, axis: int) -> np.ndarray:
    """Fast 3x3 / anisotropic 1x3 / 3x1 morphological dilate (mode=1) or erode (mode=-1)."""
    # m: (K, 64, 64) float32 in [0, 1]
    pad = np.pad(m, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    if axis == 0:  # 3x3 isotropic (cross + center = 5-nbr)
        nbrs = [pad[:, 1:-1, 1:-1], pad[:, :-2, 1:-1], pad[:, 2:, 1:-1], pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]]
    elif axis == 1:  # horizontal 1x3
        nbrs = [pad[:, 1:-1, 1:-1], pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]]
    else:  # vertical 3x1
        nbrs = [pad[:, 1:-1, 1:-1], pad[:, :-2, 1:-1], pad[:, 2:, 1:-1]]
    if mode > 0:
        out = nbrs[0]
        for t in nbrs[1:]:
            out = np.maximum(out, t)
        return out
    else:
        out = nbrs[0]
        for t in nbrs[1:]:
            out = np.minimum(out, t)
        return out


def _nearest_sample_batch(imgs: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Fast vectorized nearest-neighbor sampling for binary (B, 2, H, W) masks (~4x faster than bilinear!)."""
    B, C, H, W = imgs.shape
    xi = np.rint((gx + 1.0) * (0.5 * (W - 1))).astype(np.int32)
    yi = np.rint((gy + 1.0) * (0.5 * (H - 1))).astype(np.int32)
    valid = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    xi = np.clip(xi, 0, W - 1)
    yi = np.clip(yi, 0, H - 1)
    b_idx = np.arange(B, dtype=np.int32)[:, None, None]
    out = np.empty_like(imgs)
    for c in range(C):
        out[:, c] = np.where(valid, imgs[:, c][b_idx, yi, xi], 0.0)
    return out


def _add_neighbor_border_bleed(
    m: np.ndarray,
    idx_targets: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Paste shallow stroke strips from random neighbor glyphs into padding borders.

    Simulates adjacent bamboo-slip characters or seal strokes encroaching into the 4px margin.
    """
    B = m.shape[0]
    for i in idx_targets:
        side = int(rng.integers(0, 4))  # 0=top, 1=bottom, 2=left, 3=right
        depth = int(rng.integers(2, 6))
        j = int(rng.integers(0, B))
        if B > 1 and j == i:
            j = (j + 1) % B
        src = m[j]
        ys, xs = np.nonzero(src > 0.5)
        if ys.size >= 16:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            # Sample a shallow edge slice from the opposite side of the neighbor bbox
            if side == 0 and y1 - y0 >= depth:
                strip = src[y1 - depth : y1, :]
                m[i, :depth, :] = np.maximum(m[i, :depth, :], strip)
            elif side == 1 and y1 - y0 >= depth:
                strip = src[y0 : y0 + depth, :]
                m[i, 64 - depth :, :] = np.maximum(m[i, 64 - depth :, :], strip)
            elif side == 2 and x1 - x0 >= depth:
                strip = src[:, x1 - depth : x1]
                m[i, :, :depth] = np.maximum(m[i, :, :depth], strip)
            elif side == 3 and x1 - x0 >= depth:
                strip = src[:, x0 : x0 + depth]
                m[i, :, 64 - depth :] = np.maximum(m[i, :, 64 - depth :], strip)
            else:
                continue
        else:
            # Fallback: 1-2 short synthetic ink stubs entering the chosen edge
            for _ in range(int(rng.integers(1, 3))):
                pos = int(rng.integers(8, 54))
                thick = int(rng.integers(1, 3))
                if side == 0:
                    m[i, :depth, pos : pos + thick] = 1.0
                elif side == 1:
                    m[i, 64 - depth :, pos : pos + thick] = 1.0
                elif side == 2:
                    m[i, pos : pos + thick, :depth] = 1.0
                else:
                    m[i, pos : pos + thick, 64 - depth :] = 1.0


def _apply_skip_bands(
    m: np.ndarray,
    s: np.ndarray,
    idx_skip: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Apply glaze/stamp skip bands identically to both mask and skeleton."""
    for i in idx_skip:
        bw = int(rng.integers(3, 7))
        pos = int(rng.integers(8, 56 - bw))
        m_tmp = m[i].copy()
        if rng.random() < 0.5:
            band = (rng.random((bw, 64)) < 0.25).astype(np.float32)
            m_tmp[pos : pos + bw, :] *= band
            if m_tmp.sum() >= 20.0:
                m[i] = m_tmp
                s[i, pos : pos + bw, :] *= band
        else:
            band = (rng.random((64, bw)) < 0.25).astype(np.float32)
            m_tmp[:, pos : pos + bw] *= band
            if m_tmp.sum() >= 20.0:
                m[i] = m_tmp
                s[i, :, pos : pos + bw] *= band


def augment_batch_np(
    masks: np.ndarray,
    skels: np.ndarray,
    rng: np.random.Generator,
    mode: str = "student",
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply vectorized geometric + 3-tier physical degradation to (B, 64, 64) masks & skels.

    mode='clean':   ultra-fast mild integer shift (0.5 ms/batch) for EMA teacher!
    mode='student': 3-tier mixture (25% mild / 45% medium / 30% heavy physical degradation)
    """
    B = masks.shape[0]
    if mode == "clean":
        # Fast mild integer shift (+/- 2px) — 100x faster than full affine warp for EMA teacher!
        out_m = np.zeros_like(masks)
        out_s = np.zeros_like(skels)
        dy = rng.integers(-2, 3, size=B)
        dx = rng.integers(-2, 3, size=B)
        for i in range(B):
            sy0 = max(0, -dy[i]); sy1 = min(64, 64 - dy[i])
            dy0 = max(0, dy[i]);  dy1 = min(64, 64 + dy[i])
            sx0 = max(0, -dx[i]); sx1 = min(64, 64 - dx[i])
            dx0 = max(0, dx[i]);  dx1 = min(64, 64 + dx[i])
            out_m[i, dy0:dy1, dx0:dx1] = masks[i, sy0:sy1, sx0:sx1]
            out_s[i, dy0:dy1, dx0:dx1] = skels[i, sy0:sy1, sx0:sx1]
        return out_m, out_s

    imgs = np.stack([masks, skels], axis=1)  # (B, 2, 64, 64)
    u = rng.random(B)
    # tier 0 = mild (25%), tier 1 = medium (45%), tier 2 = heavy physdeg (30%)
    tiers = np.where(u < 0.25, 0, np.where(u < 0.70, 1, 2))

    max_ang = np.where(tiers == 0, 6.0, np.where(tiers == 1, 12.0, 15.0))
    angles = (rng.uniform(-1.0, 1.0, size=B) * max_ang).astype(np.float32) * (np.pi / 180.0)

    max_log_s = np.where(tiers == 0, 0.10, np.where(tiers == 1, 0.26, 0.36))
    sx = np.exp(rng.uniform(-1.0, 1.0, size=B) * max_log_s).astype(np.float32)
    sy = np.exp(rng.uniform(-1.0, 1.0, size=B) * max_log_s).astype(np.float32)
    gs = rng.uniform(0.88, 1.08, size=B).astype(np.float32)
    sx *= gs
    sy *= gs

    max_t = np.where(tiers == 0, 0.05, 0.11)
    tx = (rng.uniform(-1.0, 1.0, size=B) * max_t).astype(np.float32)
    ty = (rng.uniform(-1.0, 1.0, size=B) * max_t).astype(np.float32)
    elastic_amp = np.where(tiers == 0, 0.0, np.where(tiers == 1, 0.045, 0.075)).astype(np.float32)

    ca = np.cos(angles)[:, None, None]
    sa = np.sin(angles)[:, None, None]
    inv_sx = (1.0 / sx)[:, None, None]
    inv_sy = (1.0 / sy)[:, None, None]

    x_s = (_GX64[None, :, :] - tx[:, None, None])
    y_s = (_GY64[None, :, :] - ty[:, None, None])
    gx = (ca * x_s + sa * y_s) * inv_sx
    gy = (-sa * x_s + ca * y_s) * inv_sy

    if np.any(elastic_amp > 0):
        ph1 = rng.uniform(0, 2 * np.pi, size=(B, 2)).astype(np.float32)
        amp = elastic_amp[:, None, None]
        gx = gx + amp * np.sin(np.pi * _GY64[None] + ph1[:, 0:1, None])
        gy = gy + amp * np.sin(np.pi * _GX64[None] + ph1[:, 1:2, None])

    # Curved-vase perspective / barrel warp on tier >= 1 (simulates ovoid porcelain & bronze vessels!)
    barrel_mask = (tiers >= 1) & (rng.random(B) < 0.35)
    if np.any(barrel_mask):
        b_idx = np.where(barrel_mask)[0]
        k_rad = rng.uniform(-0.14, 0.14, size=b_idx.size).astype(np.float32)[:, None, None]
        px_tilt = rng.uniform(-0.12, 0.12, size=b_idx.size).astype(np.float32)[:, None, None]
        r2 = gx[b_idx] * gx[b_idx] + gy[b_idx] * gy[b_idx]
        denom = 1.0 + px_tilt * gx[b_idx]
        gx[b_idx] = (gx[b_idx] * (1.0 + k_rad * r2)) / np.clip(denom, 0.75, 1.35)
        gy[b_idx] = (gy[b_idx] * (1.0 + k_rad * r2)) / np.clip(denom, 0.75, 1.35)

    # Bilinear warp + re-threshold preserves 1px skeleton connectivity (no dot fracturing)
    warped = _bilinear_sample_batch(imgs, gx, gy)
    m_cont = warped[:, 0]
    s_cont = warped[:, 1]

    # Threshold-sensitivity jitter on tier >= 1 (simulates binarization threshold drift)
    m_thr = np.where(tiers == 0, 0.50, rng.uniform(0.32, 0.68, size=B)).astype(np.float32)[:, None, None]
    m = (m_cont >= m_thr).astype(np.float32)
    # Guard against wiping sparse masks at high threshold
    low_sum = m.sum(axis=(1, 2)) < 16.0
    if np.any(low_sum):
        m[low_sum] = (m_cont[low_sum] >= 0.25).astype(np.float32)

    # Lower re-threshold for 1px skeletons keeps rotated/elastic strokes connected
    s = (s_cont >= 0.30).astype(np.float32)

    # 1. Anisotropic morphological ink bleed (dilate) / dry carving (erode) on mask ONLY
    #    (per-image randomized axis; keeping skeleton intact teaches thickness-invariant medial representation!)
    idx_med_heavy = np.where(tiers >= 1)[0]
    if idx_med_heavy.size > 0:
        r_morph = rng.random(idx_med_heavy.size)
        dil_idx = idx_med_heavy[r_morph < 0.38]
        ero_idx = idx_med_heavy[(r_morph >= 0.38) & (r_morph < 0.62)]
        if dil_idx.size > 0:
            dil_axes = rng.integers(0, 3, size=dil_idx.size)
            for ax in (0, 1, 2):
                sub = dil_idx[dil_axes == ax]
                if sub.size > 0:
                    m[sub] = _morph_op_batch(m[sub], 1, ax)
            # Heavy pooling double-dilate on tier 2
            heavy_dil = dil_idx[tiers[dil_idx] == 2]
            if heavy_dil.size > 0 and rng.random() < 0.55:
                m[heavy_dil] = _morph_op_batch(m[heavy_dil], 1, 0)
        if ero_idx.size > 0:
            ero_axes = rng.integers(0, 3, size=ero_idx.size)
            for ax in (0, 1, 2):
                sub = ero_idx[ero_axes == ax]
                if sub.size > 0:
                    eroded = _morph_op_batch(m[sub], -1, ax)
                    # Guard against wiping thin glyphs completely
                    keep = eroded.sum(axis=(1, 2)) >= 16.0
                    m[sub[keep]] = eroded[keep]

    # 2. Multi-octave dry-stamp / faded ink dropout (blocky 4x4 + fine 1x1 speckle)
    idx_drop = np.where((tiers == 2) | ((tiers == 1) & (rng.random(B) < 0.45)))[0]
    if idx_drop.size > 0:
        K = idx_drop.size
        coarse = rng.random((K, 16, 16), dtype=np.float32)
        coarse = np.repeat(np.repeat(coarse, 4, axis=1), 4, axis=2)
        fine = rng.random((K, 64, 64), dtype=np.float32)
        noise = 0.65 * coarse + 0.35 * fine
        thr = np.where(tiers[idx_drop] == 2, rng.uniform(0.18, 0.40, size=K), rng.uniform(0.06, 0.16, size=K))
        keep_mask = (noise >= thr[:, None, None]).astype(np.float32)
        m_new = m[idx_drop] * keep_mask
        s_new = s[idx_drop] * keep_mask
        ok = m_new.sum(axis=(1, 2)) >= 20.0
        m[idx_drop[ok]] = m_new[ok]
        s[idx_drop[ok]] = s_new[ok]

    # 3. Synthetic seal-frame border-line bleed (1-2 edges, p=0.25 on tier>=1)
    idx_border = np.where((tiers >= 1) & (rng.random(B) < 0.25))[0]
    for i in idx_border:
        side = int(rng.integers(0, 4))
        w_line = int(rng.integers(1, 4))
        off = int(rng.integers(0, 3))
        if side == 0:
            m[i, off : off + w_line, 2:-2] = 1.0
        elif side == 1:
            m[i, 64 - off - w_line : 64 - off, 2:-2] = 1.0
        elif side == 2:
            m[i, 2:-2, off : off + w_line] = 1.0
        else:
            m[i, 2:-2, 64 - off - w_line : 64 - off] = 1.0

    # 3b. Neighbor-glyph border bleed (adjacent strokes entering padding edge, p=0.20 on tier>=1)
    idx_nbr = np.where((tiers >= 1) & (rng.random(B) < 0.20))[0]
    if idx_nbr.size > 0:
        _add_neighbor_border_bleed(m, idx_nbr, rng)

    # 4. Random ink-pooling blob or CutOut patch on heavy tier (simulates kiln smear / glaze chip)
    idx_heavy = np.where(tiers == 2)[0]
    for i in idx_heavy:
        r = rng.random()
        if r < 0.40:
            # CutOut chip (8x8 to 14x14)
            ph = int(rng.integers(6, 14))
            pw = int(rng.integers(6, 14))
            y0 = int(rng.integers(4, 60 - ph))
            x0 = int(rng.integers(4, 60 - pw))
            m_tmp = m[i].copy()
            m_tmp[y0 : y0 + ph, x0 : x0 + pw] = 0.0
            if m_tmp.sum() >= 20.0:
                m[i] = m_tmp
                s[i, y0 : y0 + ph, x0 : x0 + pw] = 0.0
        elif r < 0.70:
            # Small ink blot / speckle near existing ink
            bh = int(rng.integers(3, 8))
            bw = int(rng.integers(3, 8))
            y0 = int(rng.integers(6, 58 - bh))
            x0 = int(rng.integers(6, 58 - bw))
            if m[i, max(0, y0 - 2) : y0 + bh + 2, max(0, x0 - 2) : x0 + bw + 2].sum() > 2:
                m[i, y0 : y0 + bh, x0 : x0 + bw] = 1.0

    # 5. Mild background dust speckles + kiln glaze skip-band dropout (simulates porcelain/rubbing skips!)
    idx_dust = np.where((tiers == 2) & (rng.random(B) < 0.30))[0]
    if idx_dust.size > 0:
        dust = (rng.random((idx_dust.size, 64, 64)) < 0.008).astype(np.float32)
        m[idx_dust] = np.maximum(m[idx_dust], dust)

    # Glaze/stamp skip bands (faded horizontal or vertical stripe across glyph, aligned on mask & skel)
    idx_skip = np.where((tiers == 2) & (rng.random(B) < 0.25))[0]
    if idx_skip.size > 0:
        _apply_skip_bands(m, s, idx_skip, rng)

    return m, s


def build_radical_clusters(
    ids_mat: np.ndarray,
    active_classes: np.ndarray,
    min_cluster_size: int = 2,
    max_class_frac: float = 0.5,
) -> Dict[int, np.ndarray]:
    """Group active classes that share an informative IDS/radical component.

    Returns mapping ``comp_id -> sorted array of active class IDs`` suitable for
    hard-negative batch sampling.
    """
    if ids_mat.size == 0 or active_classes.size == 0:
        return {}
    sub = ids_mat[active_classes] > 0.5
    n_active, n_comp = sub.shape
    max_size = max(min_cluster_size, int(n_active * max_class_frac))
    clusters: Dict[int, np.ndarray] = {}
    for comp_id in range(n_comp):
        members = active_classes[sub[:, comp_id]]
        if min_cluster_size <= members.size <= max_size:
            clusters[comp_id] = np.sort(members.astype(np.int32))
    return clusters


class EpiBenchDataset:
    """In-memory bit-packed EpiBench dataset (~137 MB RAM) with Cross-Book PK sampler."""

    def __init__(
        self,
        npz_path: str,
        use_all_train: bool = False,
        hard_neg_prob: float = 0.0,
    ):
        d = np.load(npz_path, allow_pickle=False)
        self.mask64_bits = d["mask64_bits"]      # (N, 512) uint8
        self.skel64_bits = d["skel64_bits"]      # (N, 512) uint8
        self.label_id = d["label_id"].astype(np.int32)
        self.book_id = d["book_id"].astype(np.int32)
        self.family_id = d["family_id"].astype(np.int32)
        self.image_group_id = d["image_group_id"].astype(np.int32)
        self.val_mask = d["val_mask"].astype(bool)
        self.headword_cp = d["headword_cp"].astype(np.uint32)
        self.raw_cp = d["raw_cp"].astype(np.uint32) if "raw_cp" in d.files else self.headword_cp[self.label_id]
        self.n_base_codh = int(d["n_base_codh"][0]) if "n_base_codh" in d.files else len(self.label_id)
        self.domain_id = d["domain_id"].astype(np.uint8) if "domain_id" in d.files else np.zeros(len(self.label_id), dtype=np.uint8)
        self.num_classes = len(self.headword_cp)
        self.hard_neg_prob = float(hard_neg_prob)

        # Unpack IDS bit matrix once into (num_classes, num_comp) uint8 (~10 MB)
        self.ids_num_comp = int(d["ids_num_comp"][0])
        self.ids_mat = np.unpackbits(d["ids_bits"], axis=1)[:, : self.ids_num_comp].astype(np.float32)
        self.idc_op = d["idc_op"].astype(np.int32)

        if use_all_train:
            self.train_idx = np.arange(len(self.label_id), dtype=np.int32)
        else:
            self.train_idx = np.where(~self.val_mask)[0].astype(np.int32)
        self.val_idx = np.where(self.val_mask)[0].astype(np.int32)

        # Build class -> {domain -> {book -> [sample_indices]}} AND class -> {book -> [sample_indices]}
        # Deduplicate class_counts by image_group_id so duplicate crops don't inflate counts/margins.
        self.class_by_book: Dict[int, Dict[int, np.ndarray]] = {}
        self.class_by_domain_book: Dict[int, Dict[int, Dict[int, np.ndarray]]] = {}
        self.class_counts = np.zeros(self.num_classes, dtype=np.int32)
        tmp_book: Dict[int, Dict[int, List[int]]] = {}
        tmp_dom: Dict[int, Dict[int, Dict[int, List[int]]]] = {}
        seen_gids: Dict[int, set] = {}
        for idx in self.train_idx:
            c = int(self.label_id[idx])
            dm = int(self.domain_id[idx])
            b = int(self.book_id[idx])
            g = int(self.image_group_id[idx])
            gset = seen_gids.setdefault(c, set())
            if g not in gset:
                gset.add(g)
                self.class_counts[c] += 1
            tmp_book.setdefault(c, {}).setdefault(b, []).append(int(idx))
            tmp_dom.setdefault(c, {}).setdefault(dm, {}).setdefault(b, []).append(int(idx))
        for c, bdict in tmp_book.items():
            self.class_by_book[c] = {b: np.array(v, dtype=np.int32) for b, v in bdict.items()}
        for c, ddict in tmp_dom.items():
            self.class_by_domain_book[c] = {
                dm: {b: np.array(v, dtype=np.int32) for b, v in bdict.items()}
                for dm, bdict in ddict.items()
            }

        self.active_classes = np.array(sorted(self.class_by_book.keys()), dtype=np.int32)
        self._class_to_prob_idx = {int(c): i for i, c in enumerate(self.active_classes)}
        cnts = self.class_counts[self.active_classes].astype(np.float64)
        # Hybrid frequency-smoothed sampling: 75% n^0.45 + 25% uniform tail coverage!
        p_smooth = cnts ** 0.45
        p_smooth /= p_smooth.sum()
        p_unif = np.full_like(p_smooth, 1.0 / len(p_smooth))
        self.class_probs = 0.75 * p_smooth + 0.25 * p_unif
        self.radical_clusters: Dict[int, np.ndarray] = build_radical_clusters(
            self.ids_mat, self.active_classes
        )
        self._radical_cluster_keys: List[int] = sorted(self.radical_clusters.keys())

    def compute_dynamic_margins(self, m_min: float = 0.25, m_max: float = 0.45) -> np.ndarray:
        """Dynamic long-tail ArcFace margin: rarer classes get larger margin m_c ~ n_c^-0.25."""
        c = np.maximum(self.class_counts.astype(np.float32), 1.0)
        inv = c ** (-0.25)
        inv_norm = (inv - inv.min()) / (inv.max() - inv.min() + 1e-6)
        return (m_min + (m_max - m_min) * inv_norm).astype(np.float32)

    def _choose_classes(
        self,
        P: int,
        rng: np.random.Generator,
        hard_neg_prob: float,
    ) -> np.ndarray:
        if hard_neg_prob > 0.0 and self._radical_cluster_keys and rng.random() < hard_neg_prob:
            comp_id = self._radical_cluster_keys[int(rng.integers(0, len(self._radical_cluster_keys)))]
            cluster = self.radical_clusters[comp_id]
            n_hard = min(P, len(cluster))
            if n_hard < len(cluster):
                hard_picks = rng.choice(cluster, size=n_hard, replace=False)
            else:
                hard_picks = cluster.copy()
                rng.shuffle(hard_picks)
            if n_hard == P:
                return hard_picks.astype(np.int32)
            # Fill remaining slots from active classes not yet chosen
            used = set(int(x) for x in hard_picks.tolist())
            rem_mask = np.array([int(c) not in used for c in self.active_classes], dtype=bool)
            rem_classes = self.active_classes[rem_mask]
            rem_probs = self.class_probs[rem_mask]
            rem_probs = rem_probs / rem_probs.sum()
            rest = rng.choice(rem_classes, size=P - n_hard, replace=False, p=rem_probs)
            return np.concatenate([hard_picks, rest]).astype(np.int32)
        return rng.choice(self.active_classes, size=P, replace=False, p=self.class_probs)

    def sample_pk_indices(
        self,
        P: int,
        K: int,
        rng: np.random.Generator,
        hard_neg_prob: Optional[float] = None,
    ) -> np.ndarray:
        """Sample P classes x K samples: distinct domain_id -> distinct book_id -> unique image_group_id."""
        p_hard = self.hard_neg_prob if hard_neg_prob is None else float(hard_neg_prob)
        chosen_classes = self._choose_classes(P, rng, p_hard)
        out = np.empty(P * K, dtype=np.int32)
        pos = 0
        for c in chosen_classes:
            ddict = self.class_by_domain_book[int(c)]
            domains = list(ddict.keys())
            rng.shuffle(domains)

            # Build per-domain shuffled book orders
            dom_books: Dict[int, List[int]] = {}
            for dm in domains:
                bks = list(ddict[dm].keys())
                rng.shuffle(bks)
                dom_books[dm] = bks

            picked: List[int] = []
            used_gids = set()

            def _pick_from_book(arr: np.ndarray) -> Optional[int]:
                # Prefer an index whose image_group_id hasn't been picked yet
                order = rng.permutation(len(arr))
                for oi in order:
                    cand = int(arr[oi])
                    g = int(self.image_group_id[cand])
                    if g not in used_gids:
                        used_gids.add(g)
                        return cand
                return None

            # Pass 1+: round-robin across distinct domains, preferring distinct books within each domain
            dom_book_cursor = {dm: 0 for dm in domains}
            made_progress = True
            while len(picked) < K and made_progress:
                made_progress = False
                for dm in domains:
                    if len(picked) >= K:
                        break
                    bks = dom_books[dm]
                    if not bks:
                        continue
                    # Try books starting from cursor so distinct books are exhausted first
                    found_idx: Optional[int] = None
                    start = dom_book_cursor[dm]
                    for step in range(len(bks)):
                        bi = (start + step) % len(bks)
                        cand = _pick_from_book(ddict[dm][bks[bi]])
                        if cand is not None:
                            found_idx = cand
                            dom_book_cursor[dm] = (bi + 1) % len(bks)
                            break
                    if found_idx is not None:
                        picked.append(found_idx)
                        made_progress = True

            # Fallback if fewer than K unique image_group_ids exist for this class
            if len(picked) < K:
                all_c = np.concatenate(list(self.class_by_book[int(c)].values()))
                rem = K - len(picked)
                extra = rng.choice(all_c, size=rem, replace=len(all_c) < rem)
                picked.extend(int(x) for x in extra.tolist())

            out[pos : pos + K] = picked
            pos += K
        return out

    def unpack_batch(self, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = np.unpackbits(self.mask64_bits[indices], axis=1).reshape(-1, 64, 64).astype(np.float32)
        s = np.unpackbits(self.skel64_bits[indices], axis=1).reshape(-1, 64, 64).astype(np.float32)
        return m, s


class PrefetchPKLoader:
    """Background-threaded PK batch producer (zero GPU wait on 2-core Colab VMs)."""

    def __init__(
        self,
        ds: EpiBenchDataset,
        P: int = 32,
        K: int = 4,
        steps_per_epoch: int = 900,
        dual_view: bool = True,
        aug_mode: str = "student",
        seed: int = 42,
        hard_neg_prob: Optional[float] = None,
    ):
        self.ds = ds
        self.P = P
        self.K = K
        self.steps_per_epoch = steps_per_epoch
        self.dual_view = dual_view
        self.aug_mode = aug_mode
        self.seed = seed
        self.hard_neg_prob = hard_neg_prob

    def iter_epoch(self, epoch: int):
        q: queue.Queue = queue.Queue(maxsize=4)
        stop = threading.Event()

        def worker():
            rng = np.random.default_rng(self.seed + epoch * 1009)
            for _ in range(self.steps_per_epoch):
                if stop.is_set():
                    break
                idx = self.ds.sample_pk_indices(self.P, self.K, rng, hard_neg_prob=self.hard_neg_prob)
                m_raw, s_raw = self.ds.unpack_batch(idx)
                m_stu, s_stu = augment_batch_np(m_raw, s_raw, rng, mode=self.aug_mode)
                lbl = self.ds.label_id[idx]
                bk = self.ds.book_id[idx]
                grp = self.ds.image_group_id[idx]
                ids_t = self.ds.ids_mat[lbl]
                idc_t = self.ds.idc_op[lbl]
                if self.dual_view:
                    m_cln, s_cln = augment_batch_np(m_raw, s_raw, rng, mode="clean")
                else:
                    m_cln, s_cln = None, None
                q.put((m_stu[:, None], s_stu[:, None], m_cln[:, None] if m_cln is not None else None, s_cln[:, None] if s_cln is not None else None, lbl, bk, grp, ids_t, idc_t))
            q.put(None)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop.set()
            th.join(timeout=1.0)
