"""Stage-2 pairwise geometric/visual reranker for top-K epigraphy candidates.

Compares a query's 64x64 (or arbitrary HxW) `[mask, skel]` pair side-by-side against each
top-K candidate using:
1. FFT shift-aligned soft Dice / IoU on smoothed mask & cosine on smoothed skeleton
   (best integer shift `dx, dy in {-max_shift..max_shift}` + optional gentle scale/aspect).
2. Bidirectional truncated Chamfer distance on skeleton/boundary pixels using precomputed
   Euclidean Distance Transforms (`scipy.ndimage.distance_transform_edt`).
3. 2x2 quadrant and 1x3 / 3x1 radical-strip local patch soft-IoU / correlation
   (with optional `drop_worst` for damaged / PD300 glyphs).
4. Weighted z-score blending with bi-encoder / hybrid scores + leave-one-book-out (LOBO)
   cross-validated weight calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, zoom

DEFAULT_FEATURE_NAMES: Tuple[str, ...] = (
    "mask_dice",
    "skel_cos",
    "chamfer_sim",
    "patch_quad_sim",
    "patch_strip_sim",
)

DEFAULT_FEATURE_WEIGHTS: Dict[str, float] = {
    "mask_dice": 0.25,
    "skel_cos": 0.25,
    "chamfer_sim": 0.25,
    "patch_quad_sim": 0.15,
    "patch_strip_sim": 0.10,
}


@dataclass
class GlyphGeomFeatures:
    """Precomputed single-glyph geometric representation for fast pairwise scoring."""

    mask: np.ndarray
    mask_smooth: np.ndarray
    skel: np.ndarray
    skel_smooth: np.ndarray
    dt_mask: np.ndarray
    dt_skel: np.ndarray
    fg_mask: np.ndarray
    fg_skel: np.ndarray
    trunc_dist: float


def _fallback_boundary_skel(mask_bin: np.ndarray) -> np.ndarray:
    """Extract a lightweight 1px morphological boundary when no skeleton channel is supplied."""
    if not np.any(mask_bin):
        return np.zeros_like(mask_bin, dtype=np.float32)
    eroded = binary_erosion(mask_bin, border_value=0)
    boundary = mask_bin & ~eroded
    if not np.any(boundary):
        return mask_bin.astype(np.float32)
    return boundary.astype(np.float32)


def _compute_truncated_dt(fg_bin: np.ndarray, trunc_dist: float) -> np.ndarray:
    if not np.any(fg_bin):
        return np.full(fg_bin.shape, float(trunc_dist), dtype=np.float32)
    dt = distance_transform_edt(~fg_bin).astype(np.float32)
    return np.minimum(dt, np.float32(trunc_dist))


def prepare_glyph_features(
    mask: np.ndarray,
    skel: Optional[np.ndarray] = None,
    trunc_dist: float = 8.0,
    smooth_sigma: float = 1.0,
    skel_sigma: float = 0.8,
    mask_thr: float = 0.35,
    skel_thr: float = 0.25,
) -> GlyphGeomFeatures:
    """Precompute smoothed masks, skeleton, and truncated EDTs once per glyph."""
    m = np.asarray(mask, dtype=np.float32)
    m = np.clip(m, 0.0, 1.0)
    fg_m = m > mask_thr

    if skel is None:
        s = _fallback_boundary_skel(fg_m)
    else:
        s = np.clip(np.asarray(skel, dtype=np.float32), 0.0, 1.0)
    fg_s = s > skel_thr
    if not np.any(fg_s) and np.any(fg_m):
        s = _fallback_boundary_skel(fg_m)
        fg_s = s > skel_thr

    m_sm = gaussian_filter(m, sigma=smooth_sigma).astype(np.float32) if smooth_sigma > 0 else m
    s_sm = gaussian_filter(s, sigma=skel_sigma).astype(np.float32) if skel_sigma > 0 else s
    dt_m = _compute_truncated_dt(fg_m, trunc_dist=trunc_dist)
    dt_s = _compute_truncated_dt(fg_s, trunc_dist=trunc_dist)
    return GlyphGeomFeatures(
        mask=m,
        mask_smooth=m_sm,
        skel=s,
        skel_smooth=s_sm,
        dt_mask=dt_m,
        dt_skel=dt_s,
        fg_mask=fg_m,
        fg_skel=fg_s,
        trunc_dist=float(trunc_dist),
    )


def prepare_batch_features(
    masks: np.ndarray,
    skels: Optional[np.ndarray] = None,
    trunc_dist: float = 8.0,
    smooth_sigma: float = 1.0,
    skel_sigma: float = 0.8,
) -> List[GlyphGeomFeatures]:
    """Precompute `GlyphGeomFeatures` for a batch `(N, H, W)` of masks (and optional skels)."""
    n = len(masks)
    out: List[GlyphGeomFeatures] = []
    for i in range(n):
        sk = skels[i] if skels is not None else None
        out.append(
            prepare_glyph_features(
                masks[i],
                skel=sk,
                trunc_dist=trunc_dist,
                smooth_sigma=smooth_sigma,
                skel_sigma=skel_sigma,
            )
        )
    return out


def _shift_2d(arr: np.ndarray, dy: int, dx: int, fill_value: float = 0.0) -> np.ndarray:
    """Shift a 2D array by `(dy, dx)` with constant padding (no wrap-around)."""
    if dy == 0 and dx == 0:
        return arr
    h, w = arr.shape
    out = np.full((h, w), fill_value, dtype=arr.dtype)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def _center_crop_or_pad(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = arr.shape
    out = np.zeros((target_h, target_w), dtype=arr.dtype)
    src_y0 = max(0, (h - target_h) // 2)
    src_x0 = max(0, (w - target_w) // 2)
    dst_y0 = max(0, (target_h - h) // 2)
    dst_x0 = max(0, (target_w - w) // 2)
    copy_h = min(h - src_y0, target_h - dst_y0)
    copy_w = min(w - src_x0, target_w - dst_x0)
    if copy_h > 0 and copy_w > 0:
        out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = arr[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]
    return out


def _make_aspect_variant(
    feat: GlyphGeomFeatures,
    sy: float,
    sx: float,
    smooth_sigma: float = 1.0,
    skel_sigma: float = 0.8,
) -> GlyphGeomFeatures:
    """Create a gently aspect-scaled variant centered on the same `(H, W)` canvas."""
    if abs(sy - 1.0) < 1e-4 and abs(sx - 1.0) < 1e-4:
        return feat
    h, w = feat.mask.shape
    m_z = zoom(feat.mask, (sy, sx), order=1)
    s_z = zoom(feat.skel, (sy, sx), order=1)
    m_c = _center_crop_or_pad(m_z.astype(np.float32), h, w)
    s_c = _center_crop_or_pad(s_z.astype(np.float32), h, w)
    return prepare_glyph_features(
        m_c,
        skel=s_c,
        trunc_dist=feat.trunc_dist,
        smooth_sigma=smooth_sigma,
        skel_sigma=skel_sigma,
    )


def _best_shift_fft(
    q_arr: np.ndarray,
    c_arr: np.ndarray,
    max_shift: int = 3,
) -> Tuple[int, int, float]:
    """Find integer shift `(dy, dx) in [-max_shift, max_shift]^2` maximizing correlation.

    Uses direct slice dot-products for small shifts (zero-padded, no wrap-around, much faster
    than padded 128x128 FFT on 64x64 masks) and falls back to padded 2D FFT for larger shifts.
    """
    if max_shift <= 0:
        corr = float(np.sum(q_arr * c_arr))
        return 0, 0, corr

    h, w = q_arr.shape
    if max_shift <= 3:
        best_dy, best_dx = 0, 0
        best_val = -np.inf
        for dy in range(-max_shift, max_shift + 1):
            qy0 = max(0, dy)
            qy1 = min(h, h + dy)
            cy0 = max(0, -dy)
            cy1 = min(h, h - dy)
            qs_row = q_arr[qy0:qy1]
            cs_row = c_arr[cy0:cy1]
            for dx in range(-max_shift, max_shift + 1):
                qx0 = max(0, dx)
                qx1 = min(w, w + dx)
                cx0 = max(0, -dx)
                cx1 = min(w, w - dx)
                val = float(np.sum(qs_row[:, qx0:qx1] * cs_row[:, cx0:cx1]))
                if val > best_val:
                    best_val = val
                    best_dy, best_dx = dy, dx
        return best_dy, best_dx, best_val

    fh = 1 << int(np.ceil(np.log2(h + 2 * max_shift)))
    fw = 1 << int(np.ceil(np.log2(w + 2 * max_shift)))
    fq = np.fft.rfft2(q_arr, s=(fh, fw))
    fc = np.fft.rfft2(c_arr, s=(fh, fw))
    cc = np.fft.irfft2(fq * np.conj(fc), s=(fh, fw))

    ys = np.arange(-max_shift, max_shift + 1) % fh
    xs = np.arange(-max_shift, max_shift + 1) % fw
    sub = cc[np.ix_(ys, xs)]
    flat_idx = int(np.argmax(sub))
    r_i, c_i = divmod(flat_idx, sub.shape[1])
    best_dy = int(r_i - max_shift)
    best_dx = int(c_i - max_shift)
    best_val = float(sub[r_i, c_i])
    return best_dy, best_dx, best_val


def _soft_dice(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    inter = float(np.sum(a * b))
    denom = float(np.sum(a * a) + np.sum(b * b))
    if denom <= eps:
        return 0.0
    return (2.0 * inter) / (denom + eps)


def _soft_iou(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    inter = float(np.sum(np.minimum(a, b)))
    union = float(np.sum(np.maximum(a, b)))
    if union <= eps:
        return 0.0
    return inter / (union + eps)


def _cosine_2d(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return 0.0
    return float(np.sum(a * b)) / (na * nb)


def _patch_soft_iou_grid(
    a: np.ndarray,
    b: np.ndarray,
    rows: int,
    cols: int,
    drop_worst: int = 0,
    eps: float = 1e-6,
) -> float:
    """Compute mean local patch soft-IoU over a `rows x cols` grid (with optional drop-worst)."""
    h, w = a.shape
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    scores: List[float] = []
    for r in range(rows):
        for c in range(cols):
            pa = a[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            pb = b[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            # Skip patches empty in both query and candidate to avoid penalizing/rewarding whitespace.
            if float(np.sum(pa) + np.sum(pb)) <= eps:
                continue
            scores.append(_soft_iou(pa, pb, eps=eps))
    if not scores:
        return 0.0
    if drop_worst > 0 and len(scores) > drop_worst:
        scores.sort()
        scores = scores[drop_worst:]
    return float(np.mean(scores))


def _bidirectional_chamfer_sim(
    q: GlyphGeomFeatures,
    c: GlyphGeomFeatures,
    dy: int,
    dx: int,
) -> float:
    """Truncated bidirectional Chamfer similarity in `[0, 1]` (higher is better)."""
    trunc = max(q.trunc_dist, 1e-6)
    q_fg = q.fg_skel
    c_fg_aligned = _shift_2d(c.fg_skel, dy, dx, fill_value=False)
    dt_q = q.dt_skel
    dt_c_aligned = _shift_2d(c.dt_skel, dy, dx, fill_value=trunc)

    if not np.any(q_fg) or not np.any(c_fg_aligned):
        q_fg = q.fg_mask
        c_fg_aligned = _shift_2d(c.fg_mask, dy, dx, fill_value=False)
        dt_q = q.dt_mask
        dt_c_aligned = _shift_2d(c.dt_mask, dy, dx, fill_value=trunc)

    if not np.any(q_fg) and not np.any(c_fg_aligned):
        return 0.0
    if not np.any(q_fg) or not np.any(c_fg_aligned):
        return 0.0

    d_q2c = float(np.mean(dt_c_aligned[q_fg]))
    d_c2q = float(np.mean(dt_q[c_fg_aligned]))
    chamfer = 0.5 * (d_q2c + d_c2q)
    return float(np.clip(1.0 - chamfer / trunc, 0.0, 1.0))


def score_glyph_pair(
    q: GlyphGeomFeatures,
    c: GlyphGeomFeatures,
    max_shift: int = 3,
    aspect_variants: Optional[Sequence[Tuple[float, float]]] = None,
    drop_worst_patch: int = 0,
) -> Dict[str, float]:
    """Score one `(query, candidate)` pair across shift-aligned geometric features."""
    variants = list(aspect_variants) if aspect_variants else [(1.0, 1.0)]

    best_score = -np.inf
    best_result: Optional[Dict[str, float]] = None

    for sy, sx in variants:
        c_var = _make_aspect_variant(c, sy=sy, sx=sx)
        # Joint correlation proxy on mask + skel for shift alignment
        q_align = q.mask_smooth + 0.5 * q.skel_smooth
        c_align = c_var.mask_smooth + 0.5 * c_var.skel_smooth
        dy, dx, _ = _best_shift_fft(q_align, c_align, max_shift=max_shift)

        c_mask_al = _shift_2d(c_var.mask_smooth, dy, dx, fill_value=0.0)
        c_skel_al = _shift_2d(c_var.skel_smooth, dy, dx, fill_value=0.0)

        m_dice = _soft_dice(q.mask_smooth, c_mask_al)
        s_cos = _cosine_2d(q.skel_smooth, c_skel_al)
        ch_sim = _bidirectional_chamfer_sim(q, c_var, dy=dy, dx=dx)

        quad_sim = _patch_soft_iou_grid(
            q.mask_smooth, c_mask_al, rows=2, cols=2, drop_worst=drop_worst_patch
        )
        h_strip = _patch_soft_iou_grid(
            q.mask_smooth, c_mask_al, rows=1, cols=3, drop_worst=drop_worst_patch
        )
        v_strip = _patch_soft_iou_grid(
            q.mask_smooth, c_mask_al, rows=3, cols=1, drop_worst=drop_worst_patch
        )
        strip_sim = 0.5 * (h_strip + v_strip)

        proxy = 0.35 * m_dice + 0.35 * s_cos + 0.30 * ch_sim
        if proxy > best_score:
            best_score = proxy
            best_result = {
                "mask_dice": float(m_dice),
                "skel_cos": float(s_cos),
                "chamfer_sim": float(ch_sim),
                "patch_quad_sim": float(quad_sim),
                "patch_strip_sim": float(strip_sim),
                "best_dy": float(dy),
                "best_dx": float(dx),
                "best_sy": float(sy),
                "best_sx": float(sx),
            }

    assert best_result is not None
    return best_result


def score_query_against_candidates(
    q_feat: GlyphGeomFeatures,
    cand_feats: Sequence[GlyphGeomFeatures],
    max_shift: int = 3,
    aspect_variants: Optional[Sequence[Tuple[float, float]]] = None,
    drop_worst_patch: int = 0,
    feature_names: Sequence[str] = DEFAULT_FEATURE_NAMES,
) -> np.ndarray:
    """Compute geometric feature matrix `(K, F)` for one query against `K` candidates."""
    k = len(cand_feats)
    f = len(feature_names)
    mat = np.zeros((k, f), dtype=np.float32)
    for i, cf in enumerate(cand_feats):
        res = score_glyph_pair(
            q_feat,
            cf,
            max_shift=max_shift,
            aspect_variants=aspect_variants,
            drop_worst_patch=drop_worst_patch,
        )
        for j, name in enumerate(feature_names):
            mat[i, j] = np.float32(res[name])
    return mat


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return arr
    mu = float(arr.mean())
    sd = float(arr.std())
    if sd < 1e-8:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def _normalize_feature_weights(
    feature_weights: Optional[Sequence[float]],
    n_features: int,
    feature_names: Sequence[str] = DEFAULT_FEATURE_NAMES,
) -> np.ndarray:
    if feature_weights is None:
        w = np.array(
            [DEFAULT_FEATURE_WEIGHTS.get(name, 1.0 / max(n_features, 1)) for name in feature_names],
            dtype=np.float64,
        )
    else:
        w = np.asarray(feature_weights, dtype=np.float64)
    if w.shape[0] != n_features:
        raise ValueError(f"Expected {n_features} feature weights, got {w.shape[0]}")
    s = float(np.sum(np.abs(w)))
    return w / s if s > 1e-8 else np.full(n_features, 1.0 / max(n_features, 1), dtype=np.float64)


def rerank_topk_candidates(
    base_scores: np.ndarray,
    geom_features: np.ndarray,
    geom_weight: float = 0.35,
    feature_weights: Optional[Sequence[float]] = None,
    feature_names: Sequence[str] = DEFAULT_FEATURE_NAMES,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Blend base retriever scores with weighted z-scored pairwise geometric features.

    Returns `(combined_scores, diagnostics)`.
    """
    base = np.asarray(base_scores, dtype=np.float64)
    feats = np.asarray(geom_features, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] != base.shape[0]:
        raise ValueError("geom_features must have shape (K, F) matching base_scores (K,)")

    k, f = feats.shape
    base_z = _zscore_1d(base)
    feat_z = np.zeros_like(feats)
    for j in range(f):
        feat_z[:, j] = _zscore_1d(feats[:, j])

    w_feat = _normalize_feature_weights(feature_weights, n_features=f, feature_names=feature_names)
    geom_raw = feat_z @ w_feat
    geom_z = _zscore_1d(geom_raw)

    wg = float(np.clip(geom_weight, 0.0, 1.0))
    combined = (1.0 - wg) * base_z + wg * geom_z
    diagnostics = {
        "base_z": base_z,
        "geom_z": geom_z,
        "feature_z": feat_z,
        "feature_weights": w_feat,
        "combined_score": combined,
    }
    return combined, diagnostics


def _ranks_for_dataset(
    base_scores_list: Sequence[np.ndarray],
    geom_features_list: Sequence[np.ndarray],
    cand_cps_list: Sequence[np.ndarray],
    target_cps: Sequence[int],
    indices: Sequence[int],
    geom_weight: float,
    feature_weights: np.ndarray,
) -> List[Optional[int]]:
    ranks: List[Optional[int]] = []
    for i in indices:
        comb, _ = rerank_topk_candidates(
            base_scores_list[i],
            geom_features_list[i],
            geom_weight=geom_weight,
            feature_weights=feature_weights,
        )
        order = np.argsort(-comb)
        target = int(target_cps[i])
        cps = cand_cps_list[i]
        rank: Optional[int] = None
        for r, idx in enumerate(order, start=1):
            if int(cps[idx]) == target:
                rank = r
                break
        ranks.append(rank)
    return ranks


def _metric_from_ranks(ranks: Sequence[Optional[int]], metric: str = "MRR") -> float:
    n = len(ranks)
    if n == 0:
        return 0.0
    if metric == "R@1":
        return sum(1 for r in ranks if r is not None and r <= 1) / float(n)
    return float(np.mean([1.0 / r if r is not None else 0.0 for r in ranks]))


def fit_rerank_weights_lobo(
    base_scores_list: Sequence[np.ndarray],
    geom_features_list: Sequence[np.ndarray],
    cand_cps_list: Sequence[np.ndarray],
    target_cps: Sequence[int],
    q_books: Sequence[str],
    geom_weights: Optional[Sequence[float]] = None,
    feature_weight_candidates: Optional[Sequence[Sequence[float]]] = None,
    metric: str = "MRR",
) -> Dict:
    """Leave-one-book-out CV weight calibration for pairwise geometric reranking."""
    n = len(target_cps)
    if n == 0:
        return {
            "metric": metric,
            "recommended_geom_weight": 0.0,
            "recommended_feature_weights": [],
            "per_fold": {},
            "oof_ranks": [],
            "oof_R@1": 0.0,
            "oof_MRR": 0.0,
        }

    f = int(geom_features_list[0].shape[1])
    g_ws = list(geom_weights) if geom_weights is not None else [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80]
    if feature_weight_candidates is None:
        default_w = _normalize_feature_weights(None, n_features=f)
        eq_w = np.full(f, 1.0 / max(f, 1), dtype=np.float64)
        fw_cands = [default_w, eq_w]
    else:
        fw_cands = [_normalize_feature_weights(w, n_features=f) for w in feature_weight_candidates]

    books_arr = [str(b) for b in q_books]
    uniq_books = sorted(set(books_arr))

    # Precompute all-query ranks per candidate config to avoid redundant work across folds.
    configs = [(float(gw), fw) for gw in g_ws for fw in fw_cands]
    all_idx = list(range(n))
    ranks_cache = [
        _ranks_for_dataset(
            base_scores_list,
            geom_features_list,
            cand_cps_list,
            target_cps,
            all_idx,
            geom_weight=gw,
            feature_weights=fw,
        )
        for gw, fw in configs
    ]

    if len(uniq_books) < 2:
        best_c = max(range(len(configs)), key=lambda c: _metric_from_ranks(ranks_cache[c], metric=metric))
        oof_ranks = ranks_cache[best_c]
        return {
            "metric": metric,
            "recommended_geom_weight": configs[best_c][0],
            "recommended_feature_weights": configs[best_c][1].tolist(),
            "per_fold": {},
            "oof_ranks": oof_ranks,
            "oof_R@1": _metric_from_ranks(oof_ranks, metric="R@1"),
            "oof_MRR": _metric_from_ranks(oof_ranks, metric="MRR"),
        }

    oof_ranks: List[Optional[int]] = [None] * n
    per_fold: Dict[str, Dict] = {}
    chosen_gws: List[float] = []
    chosen_fws: List[np.ndarray] = []

    for held_book in uniq_books:
        tr_idx = [i for i, b in enumerate(books_arr) if b != held_book]
        va_idx = [i for i, b in enumerate(books_arr) if b == held_book]
        best_c = max(
            range(len(configs)),
            key=lambda c: _metric_from_ranks([ranks_cache[c][i] for i in tr_idx], metric=metric),
        )
        gw, fw = configs[best_c]
        chosen_gws.append(gw)
        chosen_fws.append(fw)
        va_ranks = [ranks_cache[best_c][i] for i in va_idx]
        for i, r in zip(va_idx, va_ranks):
            oof_ranks[i] = r
        per_fold[held_book] = {
            "n_val": len(va_idx),
            "chosen_geom_weight": float(gw),
            "chosen_feature_weights": fw.tolist(),
            "val_R@1": _metric_from_ranks(va_ranks, metric="R@1"),
            "val_MRR": _metric_from_ranks(va_ranks, metric="MRR"),
        }

    rec_gw = float(np.median(chosen_gws))
    rec_fw = _normalize_feature_weights(np.mean(chosen_fws, axis=0), n_features=f)
    return {
        "metric": metric,
        "recommended_geom_weight": rec_gw,
        "recommended_feature_weights": rec_fw.tolist(),
        "per_fold": per_fold,
        "oof_ranks": oof_ranks,
        "oof_R@1": _metric_from_ranks(oof_ranks, metric="R@1"),
        "oof_MRR": _metric_from_ranks(oof_ranks, metric="MRR"),
    }
