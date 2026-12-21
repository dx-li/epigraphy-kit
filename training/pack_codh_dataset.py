#!/usr/bin/env python3
"""Pack leak-free CODH Tensho EpiBench datasets + CJKVI IDS targets for tinygrad training.

Guarantees:
1. Strictly ZERO overlap with held-out query books (TE00002, TE00004, TE00005).
2. Deduplicates cross-ZIP duplicates (TE00040..47 inside codh_ncsa_full.zip when present).
3. Tracks exact mask_hash -> image_group_id so multi-codepoint aliases sharing an identical
   glyph image are never pushed apart as false hard negatives in SupCon/ArcFace.
4. Uses exact epigraphy-rs BinarizeConfig defaults (bg_sigma_frac=0.25, thr_frac=0.36,
   border_trim=2, letterbox 64x64 pad=4, 1px medial skeleton).
5. Produces:
   - epibench_train64_clean.npz (~43 MB compressed): deduplicated training/gallery glyphs
     + pre-baked whole-family leak-free Val-A split (TE00003 + TE00006..07)
     + cleaned recursive CJKVI IDS multi-hot bit-packed matrix + 12-class IDC layout.
   - epibench_eval64.npz (<2 MB): CrossBook-600 + PhysDeg-300 (raw + chrom-close views).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize


HELD_OUT_BOOKS = {"TE00002", "TE00004", "TE00005"}
VAL_A_BOOKS = {"TE00003", "TE00006", "TE00007"}
NCSA_DUPLICATE_BOOKS = {f"TE000{i}" for i in range(40, 48)}


def book_to_family(book_id: str) -> str:
    """Map CODH Tensho book IDs to their parent paleographic compendium family."""
    if book_id == "TE00001":
        return "金石韻府"
    if book_id == "TE00003":
        return "聯珠篆文"
    if book_id in ("TE00006", "TE00007"):
        return "韻府古篆彙選"
    if book_id in {f"TE000{i:02d}" for i in range(8, 15)}:
        return "偏類六書通"
    if book_id in ("TE00024", "TE00025", "TE00026"):
        return "新撰篆書字典"
    if book_id in {f"TE000{i:02d}" for i in range(27, 39)}:
        return "印篆貫珠"
    if book_id == "TE00039":
        return "説文解字"
    if book_id in {f"TE000{i:02d}" for i in range(40, 44)}:
        return "漢印分韻"
    if book_id in {f"TE000{i:02d}" for i in range(44, 59)}:
        return "朝陽閣字鑑"
    return f"OTHER_{book_id}"


BOOK_RE = re.compile(r"(TE\d{5})")
UNI_RE = re.compile(r"U\+([0-9A-Fa-f]{4,6})")

# Exact epigraphy-rs BinarizeConfig defaults
BG_SIGMA_FRAC = 0.25
INVERTED_BG_THR = 95.0
PERCENTILE = 99.0
MIN_CONTRAST = 20.0
THRESHOLD_MIN = 18.0
THRESHOLD_FRAC = 0.36
BORDER_TRIM = 2
MIN_DIM = 12
CANVAS_SIZE = 64
CANVAS_PAD = 4
RESIZE_BIN_THR = 135
RESIZE_BIN_FALLBACK_THR = 80


def _binarize_lum(lum: np.ndarray) -> Optional[np.ndarray]:
    h, w = lum.shape
    if h < MIN_DIM or w < MIN_DIM:
        return None
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    bg_med = float(np.median(border))
    global_med = float(np.median(lum))
    p05 = float(np.percentile(lum, 5.0))
    p95 = float(np.percentile(lum, 95.0))
    is_inverted = (
        bg_med < INVERTED_BG_THR
        and global_med < INVERTED_BG_THR
        and (p95 - global_med) > (global_med - p05)
    )
    if is_inverted:
        diff = lum - bg_med
    else:
        sigma = max(1.0, max(w, h) * BG_SIGMA_FRAC)
        if sigma >= 4.0 and min(w, h) >= 24:
            sw = max(8, (w + 3) // 4)
            sh = max(8, (h + 3) // 4)
            small = np.asarray(
                Image.fromarray(lum.astype(np.uint8), mode="L").resize((sw, sh), resample=Image.BILINEAR),
                dtype=np.float32,
            )
            bg_small = ndimage.gaussian_filter(small, sigma=sigma / 4.0, mode="nearest")
            bg = np.asarray(
                Image.fromarray(np.clip(bg_small, 0, 255).astype(np.uint8), mode="L").resize(
                    (w, h), resample=Image.BILINEAR
                ),
                dtype=np.float32,
            )
        else:
            bg = ndimage.gaussian_filter(lum, sigma=sigma, mode="nearest")
        diff = bg - lum
    hi = float(np.percentile(diff, PERCENTILE))
    if hi < MIN_CONTRAST:
        return None
    thr = max(THRESHOLD_MIN, hi * THRESHOLD_FRAC)
    mask = diff > thr
    if BORDER_TRIM > 0 and h > 2 * BORDER_TRIM and w > 2 * BORDER_TRIM:
        mask[:BORDER_TRIM, :] = False
        mask[-BORDER_TRIM:, :] = False
        mask[:, :BORDER_TRIM] = False
        mask[:, -BORDER_TRIM:] = False
    if int(mask.sum()) < 12:
        return None
    return mask


def _binarize_chrom_close(rgb: np.ndarray, close_radius: int = 1) -> Optional[np.ndarray]:
    """Chromatic-distance + soft sqrt + morph-close binarizer matching epigraphy-rs v0.17.1."""
    h, w, _ = rgb.shape
    if h < MIN_DIM or w < MIN_DIM:
        return None
    f = rgb.astype(np.float32)
    border = np.concatenate([f[0, :, :], f[-1, :, :], f[:, 0, :], f[:, -1, :]], axis=0)
    bg_rgb = np.median(border, axis=0)
    dist = np.linalg.norm(f - bg_rgb[None, None, :], axis=2)
    lum = f.min(axis=2)
    sigma = max(1.0, max(w, h) * BG_SIGMA_FRAC)
    bg_lum = ndimage.gaussian_filter(lum, sigma=sigma, mode="nearest")
    lum_diff = np.maximum(0.0, bg_lum - lum)
    score = np.maximum(dist, lum_diff)
    hi = float(np.percentile(score, 99.0))
    if hi < 14.0:
        return _binarize_lum(lum)
    norm = np.sqrt(np.clip(score / (hi + 1e-6), 0.0, 1.0))
    mask = norm > 0.50
    if BORDER_TRIM > 0 and h > 2 * BORDER_TRIM and w > 2 * BORDER_TRIM:
        mask[:BORDER_TRIM, :] = False
        mask[-BORDER_TRIM:, :] = False
        mask[:, :BORDER_TRIM] = False
        mask[:, -BORDER_TRIM:] = False
    if close_radius > 0:
        sz = 2 * close_radius + 1
        mask = ndimage.binary_closing(mask, structure=np.ones((sz, sz), dtype=bool))
    if int(mask.sum()) < 12:
        return _binarize_lum(lum)
    return mask


def _mask_to_canvas64_and_skel(mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    ys, xs = np.nonzero(mask)
    if ys.size < 12:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    aspect = float(np.clip(cw / max(ch, 1), 0.1, 10.0))
    aspect_q = int(round(aspect * 1000.0))

    inner = CANVAS_SIZE - 2 * CANVAS_PAD  # 56
    scale = inner / max(cw, ch)
    nw = max(1, min(inner, int(round(cw * scale))))
    nh = max(1, min(inner, int(round(ch * scale))))
    pil_crop = Image.fromarray((crop.astype(np.uint8) * 255), mode="L")
    resized = np.asarray(pil_crop.resize((nw, nh), resample=Image.BILINEAR), dtype=np.uint8)
    bin_resized = resized >= RESIZE_BIN_THR
    if int(bin_resized.sum()) < 8:
        bin_resized = resized >= RESIZE_BIN_FALLBACK_THR
    if int(bin_resized.sum()) < 8:
        return None

    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    oy = (CANVAS_SIZE - nh) // 2
    ox = (CANVAS_SIZE - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = bin_resized

    skel = skeletonize(canvas)
    if int(skel.sum()) < 8:
        skel = canvas.copy()
    return canvas, skel, aspect_q


def _process_zip(zip_path_str: str) -> List[Tuple[str, int, bytes, bytes, int, int]]:
    """Process one gallery ZIP -> list of (book_id, codepoint, mask512, skel512, aspect_q, mask_hash_u64)."""
    zip_path = Path(zip_path_str)
    is_ncsa = zip_path.name == "codh_ncsa_full.zip"
    z_book_m = BOOK_RE.search(zip_path.name)
    default_book = z_book_m.group(1) if z_book_m else ""

    rows: List[Tuple[str, int, bytes, bytes, int, int]] = []
    seen_members = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            low = name.lower()
            if not (low.endswith(".jpg") or low.endswith(".jpeg") or low.endswith(".png")):
                continue
            bm = BOOK_RE.search(name)
            book_id = bm.group(1) if bm else default_book
            if not book_id or book_id in HELD_OUT_BOOKS:
                continue
            if is_ncsa and book_id in NCSA_DUPLICATE_BOOKS:
                continue
            um = UNI_RE.search(name)
            if not um:
                continue
            cp = int(um.group(1), 16)
            key = (book_id, name)
            if key in seen_members:
                continue
            seen_members.add(key)

            try:
                raw = zf.read(info)
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
            except Exception:
                continue
            lum = rgb.min(axis=2)
            mask = _binarize_lum(lum)
            if mask is None:
                continue
            res = _mask_to_canvas64_and_skel(mask)
            if res is None:
                continue
            canvas, skel, aspect_q = res
            mask_bits = np.packbits(canvas.reshape(-1)).tobytes()
            skel_bits = np.packbits(skel.reshape(-1)).tobytes()
            h64 = int.from_bytes(hashlib.blake2b(mask_bits, digest_size=8).digest(), "little")
            rows.append((book_id, cp, mask_bits, skel_bits, aspect_q, h64))
    return rows


def build_cjkvi_ids(
    headword_cps: np.ndarray,
    cjkvi_ids_path: str | Path,
    min_freq: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build cleaned recursive CJKVI IDS multi-hot bit-packed matrix + top-level IDC layout."""
    IDC_CHARS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
    IDC_SET = set(IDC_CHARS)
    IDC_MAP = {c: i + 1 for i, c in enumerate(IDC_CHARS)}  # 0 = atomic/unknown

    PLACEHOLDER_RE = re.compile(r"&[^;]+;|[\u2460-\u2473\u3251-\u325F\u32B1-\u32BF？?\[\]A-Za-z0-9]")

    raw_ids: Dict[str, str] = {}
    with open(cjkvi_ids_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1]
            expr = re.sub(r"\[[^\]]*\]", "", parts[2]).strip()
            if ch and expr:
                raw_ids[ch] = expr

    memo: Dict[str, set] = {}

    def get_recursive_parts(ch: str, depth: int = 0) -> set:
        if ch in memo:
            return memo[ch]
        if depth > 8:
            return set()
        expr = raw_ids.get(ch)
        if not expr or expr == ch:
            return set()
        cleaned = PLACEHOLDER_RE.sub("", expr)
        parts = set()
        for c in cleaned:
            if c in IDC_SET or c.isspace():
                continue
            if c == ch:
                continue
            parts.add(c)
            parts.update(get_recursive_parts(c, depth + 1))
        memo[ch] = parts
        return parts

    comp_freq: Counter = Counter()
    hw_parts: List[set] = []
    idc_op = np.zeros(len(headword_cps), dtype=np.uint8)

    for idx, cp in enumerate(headword_cps):
        ch = chr(int(cp))
        expr = raw_ids.get(ch, "")
        if expr and expr[0] in IDC_MAP:
            idc_op[idx] = IDC_MAP[expr[0]]
        parts = get_recursive_parts(ch)
        hw_parts.append(parts)
        for p in parts:
            comp_freq[p] += 1

    vocab = [c for c, cnt in comp_freq.most_common() if cnt >= min_freq]
    v2i = {c: i for i, c in enumerate(vocab)}
    n_comp = len(vocab)
    n_bytes = (n_comp + 7) // 8
    mat = np.zeros((len(headword_cps), n_comp), dtype=np.uint8)
    for idx, parts in enumerate(hw_parts):
        for p in parts:
            j = v2i.get(p)
            if j is not None:
                mat[idx, j] = 1
    ids_bits = np.packbits(mat, axis=1)
    assert ids_bits.shape == (len(headword_cps), n_bytes)
    return ids_bits, idc_op, vocab


def pack_eval_queries(manifest: dict) -> dict:
    """Pack CrossBook-600 + PhysDeg-300 (raw + chrom-close views) for evaluation."""
    out = {}
    for split, key, do_tri in [
        ("cb", "crossbook_queries", False),
        ("pd", "physdeg_queries", True),
    ]:
        items = manifest[key]
        n = len(items)
        masks = np.zeros((n, 512), dtype=np.uint8)
        skels = np.zeros((n, 512), dtype=np.uint8)
        tri_masks = np.zeros((n, 512), dtype=np.uint8) if do_tri else None
        tri_skels = np.zeros((n, 512), dtype=np.uint8) if do_tri else None
        cps = np.zeros(n, dtype=np.uint32)
        aspects = np.zeros(n, dtype=np.uint16)
        books = []
        qids = []
        valid = np.ones(n, dtype=bool)

        for i, q in enumerate(items):
            cps[i] = int(q["unicode"].replace("U+", ""), 16)
            books.append(q["book_id"])
            qids.append(q["id"])
            with Image.open(q["path"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
            lum = rgb.min(axis=2)
            m = _binarize_lum(lum)
            res = _mask_to_canvas64_and_skel(m) if m is not None else None
            if res is None:
                m2 = _binarize_chrom_close(rgb, close_radius=1)
                res = _mask_to_canvas64_and_skel(m2) if m2 is not None else None
            if res is None:
                valid[i] = False
            else:
                c, s, aq = res
                masks[i] = np.packbits(c.reshape(-1))
                skels[i] = np.packbits(s.reshape(-1))
                aspects[i] = aq

            if do_tri:
                mt = _binarize_chrom_close(rgb, close_radius=1)
                rt = _mask_to_canvas64_and_skel(mt) if mt is not None else None
                if rt is not None:
                    ct, st, _ = rt
                    tri_masks[i] = np.packbits(ct.reshape(-1))
                    tri_skels[i] = np.packbits(st.reshape(-1))
                else:
                    tri_masks[i] = masks[i]
                    tri_skels[i] = skels[i]

        out[f"{split}_mask64_bits"] = masks
        out[f"{split}_skel64_bits"] = skels
        if do_tri:
            out[f"{split}_tri_mask64_bits"] = tri_masks
            out[f"{split}_tri_skel64_bits"] = tri_skels
        out[f"{split}_cp"] = cps
        out[f"{split}_aspect_q"] = aspects
        out[f"{split}_books"] = np.array(books)
        out[f"{split}_ids"] = np.array(qids)
        out[f"{split}_valid"] = valid
        print(f"  Eval {split}: {int(valid.sum())}/{n} valid masks")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pack leak-free CODH Tensho EpiBench datasets + CJKVI IDS targets for EpiNet training."
    )
    p.add_argument(
        "--manifest",
        default="./epibench_data/epibench_manifest.json",
        help="Path to epibench_manifest.json generated by benchmarks/build_epibench.py",
    )
    p.add_argument(
        "--cjkvi-ids",
        default="./cjkvi_ids.txt",
        help="Path to cjkvi-ids ids.txt table for auxiliary radical supervision",
    )
    p.add_argument(
        "--out-dir",
        default="./training_data",
        help="Output directory for epibench_train64_clean.npz and epibench_eval64.npz",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker processes for ZIP unpacking/skeletonization (default: 4)",
    )
    p.add_argument(
        "--min-ids-freq",
        type=int,
        default=10,
        help="Minimum headword frequency for a CJKVI IDS component to be included (default: 10)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    gallery_zips = manifest["gallery_zips"]
    print(f"Packing {len(gallery_zips)} gallery ZIPs (workers={args.workers}, zero held-out overlap)...")

    all_rows: List[Tuple[str, int, bytes, bytes, int, int]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for z_idx, (zp, rows) in enumerate(zip(gallery_zips, ex.map(_process_zip, gallery_zips)), 1):
            all_rows.extend(rows)
            if z_idx % 4 == 0 or z_idx == len(gallery_zips) or z_idx == 1:
                print(
                    f"  [{z_idx:2d}/{len(gallery_zips)}] {Path(zp).name}: +{len(rows)} "
                    f"-> total {len(all_rows)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
            gc.collect()

    n = len(all_rows)
    print(f"Total clean deduplicated gallery glyphs: {n}")

    books_set = sorted({r[0] for r in all_rows})
    assert not (set(books_set) & HELD_OUT_BOOKS), f"LEAK DETECTED: {set(books_set) & HELD_OUT_BOOKS}"
    book_to_idx = {b: i for i, b in enumerate(books_set)}

    fams_set = sorted({book_to_family(b) for b in books_set})
    fam_to_idx = {f: i for i, f in enumerate(fams_set)}

    cps_set = sorted({r[1] for r in all_rows})
    cp_to_label = {cp: i for i, cp in enumerate(cps_set)}
    headword_cps = np.array(cps_set, dtype=np.uint32)

    hash_to_gid: Dict[int, int] = {}
    mask64_bits = np.empty((n, 512), dtype=np.uint8)
    skel64_bits = np.empty((n, 512), dtype=np.uint8)
    label_id = np.empty(n, dtype=np.uint16)
    book_id_arr = np.empty(n, dtype=np.uint8)
    family_id_arr = np.empty(n, dtype=np.uint8)
    aspect_q = np.empty(n, dtype=np.uint16)
    image_group_id = np.empty(n, dtype=np.uint32)
    val_mask = np.empty(n, dtype=bool)

    for i, (bk, cp, mb, sb, aq, h64) in enumerate(all_rows):
        mask64_bits[i] = np.frombuffer(mb, dtype=np.uint8)
        skel64_bits[i] = np.frombuffer(sb, dtype=np.uint8)
        label_id[i] = cp_to_label[cp]
        book_id_arr[i] = book_to_idx[bk]
        family_id_arr[i] = fam_to_idx[book_to_family(bk)]
        aspect_q[i] = aq
        gid = hash_to_gid.get(h64)
        if gid is None:
            gid = len(hash_to_gid)
            hash_to_gid[h64] = gid
        image_group_id[i] = gid
        val_mask[i] = bk in VAL_A_BOOKS

    del all_rows
    gc.collect()

    n_val = int(val_mask.sum())
    n_train = n - n_val
    train_gids = set(image_group_id[~val_mask].tolist())
    val_gids = set(image_group_id[val_mask].tolist())
    overlap_gids = train_gids & val_gids
    print(
        f"Split Val-A: train={n_train} ({100 * n_train / n:.2f}%), "
        f"val={n_val} ({100 * n_val / n:.2f}%), overlap_gids={len(overlap_gids)}"
    )
    print(
        f"Unique classes={len(cps_set)}, unique books={len(books_set)}, "
        f"unique families={len(fams_set)}, unique image_groups={len(hash_to_gid)}"
    )

    ids_bits, idc_op, ids_vocab = build_cjkvi_ids(
        headword_cps, args.cjkvi_ids, min_freq=args.min_ids_freq
    )
    print(f"CJKVI IDS: {len(ids_vocab)} clean recursive components (bits={ids_bits.shape}), 12 IDC classes")

    train_path = out_dir / "epibench_train64_clean.npz"
    np.savez_compressed(
        train_path,
        mask64_bits=mask64_bits,
        skel64_bits=skel64_bits,
        label_id=label_id,
        book_id=book_id_arr,
        family_id=family_id_arr,
        aspect_q=aspect_q,
        image_group_id=image_group_id,
        val_mask=val_mask,
        headword_cp=headword_cps,
        ids_bits=ids_bits,
        ids_num_comp=np.array([len(ids_vocab)], dtype=np.int32),
        idc_op=idc_op,
        ids_vocab=np.array(ids_vocab),
        book_names=np.array(books_set),
        family_names=np.array(fams_set),
    )
    print(f"Saved {train_path} ({train_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")

    eval_data = pack_eval_queries(manifest)
    eval_path = out_dir / "epibench_eval64.npz"
    np.savez_compressed(eval_path, **eval_data)
    print(f"Saved {eval_path} ({eval_path.stat().st_size / 1e6:.2f} MB)")

    eval_cb_hashes = {
        int.from_bytes(
            hashlib.blake2b(eval_data["cb_mask64_bits"][i].tobytes(), digest_size=8).digest(),
            "little",
        )
        for i in range(len(eval_data["cb_mask64_bits"]))
    }
    leak_hashes = set(hash_to_gid.keys()) & eval_cb_hashes
    print(f"Leakage check (train vs CrossBook-600 exact mask hashes): {len(leak_hashes)} overlaps")
    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
