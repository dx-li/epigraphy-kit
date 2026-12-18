#!/usr/bin/env python3
"""Build reproducible, zero-leakage cross-book epigraphy retrieval benchmarks (EpiBench).

Splits a multi-book CODH ZIP archive directory strictly by book ID so that query books
and gallery books are 100% disjoint (zero edition/scan leakage). Produces:
  1. CrossBook-600: 600 stratified cross-book queries (200 each from 3 held-out books,
     1 glyph per unique Unicode headword per book, guaranteed present in the 36-book gallery).
  2. PhysDeg-300: 300 physically degraded queries simulating real-world ceramic/rubbing
     domain shift (nonlinear Thin-Plate-Spline elastic warp, ink pooling, uneven curved
     surface illumination gradient, rotation, partial stroke erosion, and border rim shadows).
  3. NeuralGallery-20K manifest: balanced 20,000-glyph gallery subset (all positive gallery
     instances of query headwords + deterministic random distractors) for apples-to-apples
     comparison against heavyweight vision foundation models (DINOv2, SigLIP, etc.).

All splits and degradations are 100% deterministic (seeded).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, map_coordinates

UNICODE_RE = re.compile(r"U\+([0-9A-Fa-f]{4,6})")

DEFAULT_QUERY_BOOKS = ("TE00002", "TE00004", "TE00005")
EXCLUDED_BOOKS = ("TE00015", "TE00016", "TE00018")


def _book_id_from_zip(zip_path: str) -> str:
    base = os.path.basename(zip_path)
    if base.startswith("codh_"):
        base = base[5:]
    if base.endswith(".zip"):
        base = base[:-4]
    return base


def _tps_warp_gray(img: np.ndarray, rng: np.random.Generator, strength: float = 0.11) -> np.ndarray:
    """Apply a smooth nonlinear Thin-Plate-Spline-like 2D elastic deformation."""
    h, w = img.shape
    # Coarse 4x4 control displacement field smoothed into a diffeomorphic warp
    grid_h, grid_w = 4, 4
    dy_coarse = rng.uniform(-strength * h, strength * h, size=(grid_h, grid_w))
    dx_coarse = rng.uniform(-strength * w, strength * w, size=(grid_h, grid_w))
    # Keep corners modestly anchored so glyph stays inside canvas
    dy_coarse[0, :] *= 0.4
    dy_coarse[-1, :] *= 0.4
    dx_coarse[:, 0] *= 0.4
    dx_coarse[:, -1] *= 0.4

    # Upsample smoothly via bilinear + Gaussian smoothing
    yy = np.linspace(0, grid_h - 1, h)
    xx = np.linspace(0, grid_w - 1, w)
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    dy = map_coordinates(dy_coarse, [grid_y, grid_x], order=3, mode="nearest")
    dx = map_coordinates(dx_coarse, [grid_y, grid_x], order=3, mode="nearest")

    base_y, base_x = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    warped = map_coordinates(
        img.astype(np.float32),
        [base_y + dy, base_x + dx],
        order=1,
        mode="constant",
        cval=float(np.percentile(img, 92)),
    )
    return np.clip(warped, 0, 255).astype(np.uint8)


def _otsu_threshold(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = float(gray.size)
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    best_var = -1.0
    best_t = 128.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0.0:
            continue
        w_f = total - w_b
        if w_f == 0.0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var = var
            best_t = float(t)
    return best_t


def apply_physical_degradation(pil_img: Image.Image, seed: int) -> Image.Image:
    """Apply realistic cross-domain ceramic/rubbing physical degradation.

    Produces clean, human-readable synthetic porcelain/rubbing crops with:
      1. Clean stroke extraction (no paper-box artifact!) onto a uniform ceramic glaze ground,
      2. Nonlinear smooth TPS-like elastic warp (±8–13% local sub-radical shift),
      3. Rotation (±9°),
      4. Realistic underglaze ink pooling (1-2px stroke thickening + subtle cobalt bleed) OR
         rubbing stroke erosion/speckle,
      5. Curved-vessel illumination gradient + vignette + subtle grain,
      6. Optional peripheral dark rim shadow on 35% of crops.
    """
    rng = np.random.default_rng(seed)

    gray = np.array(pil_img.convert("L"), dtype=np.float32)
    # Normalize paper background cleanly to white (~225) while keeping true dark ink strokes
    bg_p85 = float(np.percentile(gray, 85))
    otsu = _otsu_threshold(gray.astype(np.uint8))
    ink_t = min(otsu, bg_p85 - 18.0)
    # Soft normalized ink strength in [0, 1]
    denom = max(15.0, bg_p85 - float(np.percentile(gray, 5)))
    ink_soft = np.clip((ink_t + 12.0 - gray) / denom, 0.0, 1.0)
    # Suppress tiny background paper tint completely
    ink_soft = np.where(gray < ink_t + 8.0, ink_soft, 0.0)

    # Embed on uniform light porcelain glaze canvas with clean margin
    glaze_base = float(rng.uniform(210.0, 238.0))
    stroke_darkness = float(rng.uniform(115.0, 165.0))
    pad = max(18, int(0.22 * max(gray.shape)))
    clean_ink = np.zeros((gray.shape[0] + 2 * pad, gray.shape[1] + 2 * pad), dtype=np.float32)
    clean_ink[pad : pad + gray.shape[0], pad : pad + gray.shape[1]] = ink_soft

    target_long = 224
    scale = target_long / max(clean_ink.shape)
    nw = max(48, int(round(clean_ink.shape[1] * scale)))
    nh = max(48, int(round(clean_ink.shape[0] * scale)))
    im_ink = Image.fromarray(np.clip(clean_ink * 255.0, 0, 255).astype(np.uint8)).resize(
        (nw, nh), Image.Resampling.BICUBIC
    )
    ink_arr = np.array(im_ink, dtype=np.float32) / 255.0

    # 1. Nonlinear elastic warp (±8-13% local sub-radical shift)
    warp_strength = float(rng.uniform(0.08, 0.13))
    warped_u8 = _tps_warp_gray(
        np.clip((1.0 - ink_arr) * 255.0, 0, 255).astype(np.uint8), rng, strength=warp_strength
    )
    ink_arr = np.clip(1.0 - warped_u8.astype(np.float32) / 255.0, 0.0, 1.0)

    # 2. Rotation (±9 degrees)
    angle = float(rng.uniform(-9.0, 9.0))
    rot_u8 = Image.fromarray(np.clip(ink_arr * 255.0, 0, 255).astype(np.uint8)).rotate(
        angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=0
    )
    ink_arr = np.array(rot_u8, dtype=np.float32) / 255.0

    # 3. Underglaze ink pooling (65%) OR rubbing stroke wear (35%)
    ink_bin = ink_arr > 0.30
    if rng.random() < 0.65:
        iters = int(rng.integers(1, 3))
        pooled = binary_dilation(ink_bin, iterations=iters).astype(np.float32)
        bleed = gaussian_filter(pooled, sigma=float(rng.uniform(1.2, 2.2)))
        ink_arr = np.clip(np.maximum(ink_arr, bleed * float(rng.uniform(0.55, 0.85))), 0.0, 1.0)
    else:
        eroded = binary_erosion(ink_bin, iterations=1)
        speckle = rng.random(ink_arr.shape) < 0.12
        wear = ink_bin & (~eroded | speckle)
        ink_arr = np.where(wear, ink_arr * float(rng.uniform(0.15, 0.45)), ink_arr)

    arr = glaze_base - ink_arr * stroke_darkness

    # 4. Curved-vessel illumination gradient + vignette
    h, w = arr.shape
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    gx = float(rng.uniform(-28.0, 28.0))
    gy = float(rng.uniform(-22.0, 22.0))
    vignette = float(rng.uniform(6.0, 22.0)) * (xx * xx + 0.5 * yy * yy)
    arr = arr + gx * xx + gy * yy - vignette

    # 5. 35% chance of a peripheral dark rim/edge shadow along one side
    if rng.random() < 0.35:
        side = int(rng.integers(0, 2))
        curve = 0.07 * (yy ** 2)
        rim = (xx > (0.85 - curve)) if side == 0 else (xx < (-0.85 + curve))
        rim_blur = gaussian_filter(rim.astype(np.float32), sigma=2.0)
        arr = arr - rim_blur * float(rng.uniform(85.0, 135.0))

    # 6. Subtle optical blur + sensor grain
    arr = gaussian_filter(arr, sigma=float(rng.uniform(0.4, 0.9)))
    arr += rng.normal(0.0, float(rng.uniform(2.0, 5.0)), size=arr.shape)
    out = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def build_epibench(
    zips_dir: str,
    out_dir: str,
    per_book: int = 200,
    physdeg_per_book: int = 100,
    neural_gallery_size: int = 20000,
    seed: int = 42,
) -> Dict:
    rng = random.Random(seed)
    out = Path(out_dir)
    q_clean_dir = out / "queries_crossbook"
    q_deg_dir = out / "queries_physdeg"
    q_clean_dir.mkdir(parents=True, exist_ok=True)
    q_deg_dir.mkdir(parents=True, exist_ok=True)

    all_zips = sorted(glob.glob(os.path.join(zips_dir, "codh_TE*.zip")))
    all_zips = [z for z in all_zips if not any(ex in os.path.basename(z) for ex in EXCLUDED_BOOKS)]
    ncsa = os.path.join(zips_dir, "codh_ncsa_full.zip")
    if os.path.exists(ncsa):
        all_zips.append(ncsa)

    query_zips = []
    gallery_zips = []
    for zp in all_zips:
        bid = _book_id_from_zip(zp)
        if bid in DEFAULT_QUERY_BOOKS:
            query_zips.append((bid, zp))
        else:
            gallery_zips.append((bid, zp))

    # Index gallery members
    gallery_entries: List[Tuple[str, str, str, str]] = []  # (book_id, zip_path, member, cp)
    gallery_by_cp: Dict[str, List[int]] = defaultdict(list)
    for bid, zp in gallery_zips:
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                m = UNICODE_RE.search(member)
                if not m:
                    continue
                cp = m.group(1).upper()
                idx = len(gallery_entries)
                gallery_entries.append((bid, zp, member, cp))
                gallery_by_cp[cp].append(idx)

    # Sample stratified queries (1 per unique char per held-out book, guaranteed in gallery)
    crossbook_queries = []
    physdeg_queries = []

    for bid, zp in sorted(query_zips):
        by_cp: Dict[str, List[str]] = defaultdict(list)
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                m = UNICODE_RE.search(member)
                if not m:
                    continue
                cp = m.group(1).upper()
                if cp in gallery_by_cp:
                    by_cp[cp].append(member)

            eligible_cps = sorted(by_cp.keys())
            rng.shuffle(eligible_cps)
            chosen_cps = eligible_cps[:per_book]

            for i, cp in enumerate(chosen_cps):
                member = rng.choice(sorted(by_cp[cp]))
                raw_bytes = zf.read(member)
                pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                qid = f"{bid}_{i:03d}_U+{cp}"
                qpath = q_clean_dir / f"{qid}.png"
                pil.save(qpath)

                char_str = chr(int(cp, 16))
                rec = {
                    "id": qid,
                    "book_id": bid,
                    "member": member,
                    "unicode": f"U+{cp}",
                    "char": char_str,
                    "path": str(qpath),
                    "gallery_positives": len(gallery_by_cp[cp]),
                }
                crossbook_queries.append(rec)

                if i < physdeg_per_book:
                    deg_pil = apply_physical_degradation(pil, seed=seed * 10000 + len(physdeg_queries))
                    dpath = q_deg_dir / f"{qid}_deg.png"
                    deg_pil.save(dpath)
                    drec = dict(rec)
                    drec["id"] = f"{qid}_deg"
                    drec["path"] = str(dpath)
                    physdeg_queries.append(drec)

    # Build deterministic 20K neural-comparison gallery subset containing ALL gallery positives
    # for the 600 query headwords + uniform random distractors from remaining entries
    query_cps = {q["unicode"][2:] for q in crossbook_queries}
    pos_indices = sorted({idx for cp in query_cps for idx in gallery_by_cp[cp]})
    pos_set = set(pos_indices)
    neg_pool = [i for i in range(len(gallery_entries)) if i not in pos_set]
    rng.shuffle(neg_pool)
    need_neg = max(0, neural_gallery_size - len(pos_indices))
    neural_indices = sorted(pos_indices + neg_pool[:need_neg])

    manifest = {
        "seed": seed,
        "query_books": list(DEFAULT_QUERY_BOOKS),
        "gallery_zips": [zp for _, zp in gallery_zips],
        "gallery_total_entries": len(gallery_entries),
        "gallery_unique_chars": len(gallery_by_cp),
        "crossbook_count": len(crossbook_queries),
        "physdeg_count": len(physdeg_queries),
        "crossbook_queries": crossbook_queries,
        "physdeg_queries": physdeg_queries,
    }
    (out / "epibench_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    # Write compact neural gallery list
    with open(out / "neural_gallery_20k.tsv", "w") as f:
        f.write("idx\tbook_id\tzip_path\tmember\tunicode\n")
        for idx in neural_indices:
            bid, zp, member, cp = gallery_entries[idx]
            f.write(f"{idx}\t{bid}\t{zp}\t{member}\tU+{cp}\n")

    print(
        f"Built EpiBench in {out}:\n"
        f"  Gallery: {len(gallery_entries)} entries across {len(gallery_zips)} disjoint books\n"
        f"  CrossBook queries: {len(crossbook_queries)} ({per_book}/book x {len(query_zips)} books)\n"
        f"  PhysDeg queries:   {len(physdeg_queries)} ({physdeg_per_book}/book x {len(query_zips)} books)\n"
        f"  NeuralGallery-20K: {len(neural_indices)} entries ({len(pos_indices)} positives + {need_neg} distractors)"
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build EpiBench cross-book & degradation retrieval benchmark")
    p.add_argument("--zips-dir", required=True, help="Directory containing codh_TE*.zip files")
    p.add_argument("--out-dir", required=True, help="Output directory for queries and manifests")
    p.add_argument("--per-book", type=int, default=200)
    p.add_argument("--physdeg-per-book", type=int, default=100)
    p.add_argument("--neural-gallery-size", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_epibench(
        args.zips_dir,
        args.out_dir,
        per_book=args.per_book,
        physdeg_per_book=args.physdeg_per_book,
        neural_gallery_size=args.neural_gallery_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
