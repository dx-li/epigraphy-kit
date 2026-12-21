#!/usr/bin/env python3
"""Download & pack the 100% permissive Multi-Era Ancient Chinese Epigraphy Corpus on Colab.

Combines (all permissive CC0 / Apache-2.0 / CC BY-SA 4.0; ZERO NC/ND; ZERO TE00002/04/05 leakage):
  0. Base CODH 36-ZIP clean gallery (133,879 glyphs, 46 books) -> exact indices [0..N_base) preserved!
  1. Extra CODH v2 books TE00015/16/18 (+13,390 authentic seal crops)
  2. zhouyongh/hanzi-glyphs (+86,365 CC0/CC-BY ancient SVGs: oracle-bone, bronze, chu, guwen, qin, seal, clerical)
  3. chen-yingfa/CHUBS (+up to 60k balanced Apache-2.0 Warring States Chu bamboo & silk slip crops)
  4. hanhuo-org/hanhuo-shizi-dataset (Apache-2.0 Han Dynasty seals + Western Zhou bronze/stone-drum rubbings)
  5. Unicode Unihan_Variants.txt + OpenCC JP/TW/HK variants -> conservative historical variant canonicalizer!
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import warnings
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, TypeVar

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

try:
    from .pack_codh_dataset import (
        BG_SIGMA_FRAC,
        BORDER_TRIM,
        CANVAS_PAD,
        CANVAS_SIZE,
        HELD_OUT_BOOKS,
        INVERTED_BG_THR,
        MIN_CONTRAST,
        MIN_DIM,
        PERCENTILE,
        RESIZE_BIN_FALLBACK_THR,
        RESIZE_BIN_THR,
        THRESHOLD_FRAC,
        THRESHOLD_MIN,
        _binarize_chrom_close,
        book_to_family,
    )
except ImportError:
    from pack_codh_dataset import (
        BG_SIGMA_FRAC,
        BORDER_TRIM,
        CANVAS_PAD,
        CANVAS_SIZE,
        HELD_OUT_BOOKS,
        INVERTED_BG_THR,
        MIN_CONTRAST,
        MIN_DIM,
        PERCENTILE,
        RESIZE_BIN_FALLBACK_THR,
        RESIZE_BIN_THR,
        THRESHOLD_FRAC,
        THRESHOLD_MIN,
        _binarize_chrom_close,
        book_to_family,
    )

WORK = Path("/content/multiera_work")
OUT_NPZ = Path("/content/epibench_multiera_v2.npz")
BASE_TRAIN_NPZ = Path("/content/epibench_train64_clean.npz")
EXTRA_CODH_NPZ = Path("/content/codh_extra3_64.npz")
EVAL_NPZ = Path("/content/epibench_eval64.npz")
CJKVI_IDS_PATH = Path("/content/cjkvi_ids.txt")

CURATED_EPIGRAPHY_VARIANTS: Tuple[str, ...] = (
    "舉擧㦛举", "寶寳宝", "為爲为", "雞鷄鸡", "德悳", "虎虍",
    "恆恒", "製制", "萬万", "壽寿", "福𥘅", "國囯国", "無无",
    "來来", "歸归", "禮礼", "樂乐", "龍龙", "鳳凤", "龜亀龟",
    "馬马", "鳥鸟", "魚鱼", "車车", "門门", "長长", "見见",
    "貝贝", "書书", "畫画", "雲云", "電电", "風风", "飛飞",
)

_T = TypeVar("_T")


def _mask_to_64_with_aspect(mask: np.ndarray) -> Optional[Tuple[bytes, bytes, int]]:
    ys, xs = np.nonzero(mask)
    if ys.size < 12:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    aspect = float(np.clip(cw / max(ch, 1), 0.1, 10.0))
    aspect_q = int(round(aspect * 1000.0))
    inner = CANVAS_SIZE - 2 * CANVAS_PAD
    scale = inner / max(cw, ch)
    nw = max(1, min(inner, int(round(cw * scale))))
    nh = max(1, min(inner, int(round(ch * scale))))
    pil_crop = Image.fromarray((crop.astype(np.uint8) * 255), mode="L")
    resized = np.asarray(pil_crop.resize((nw, nh), resample=Image.BILINEAR), dtype=np.uint8)
    bin_r = resized >= RESIZE_BIN_THR
    if int(bin_r.sum()) < 8:
        bin_r = resized >= RESIZE_BIN_FALLBACK_THR
    if int(bin_r.sum()) < 8:
        return None
    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    oy = (CANVAS_SIZE - nh) // 2
    ox = (CANVAS_SIZE - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = bin_r
    skel = skeletonize(canvas)
    if int(skel.sum()) < 8:
        skel = canvas.copy()
    return np.packbits(canvas.reshape(-1)).tobytes(), np.packbits(skel.reshape(-1)).tobytes(), aspect_q


def _mask_to_64(mask: np.ndarray) -> Optional[Tuple[bytes, bytes]]:
    res = _mask_to_64_with_aspect(mask)
    if res is None:
        return None
    return res[0], res[1]


def _binarize_real_crop(raw_bytes: bytes) -> Optional[Tuple[bytes, bytes, int]]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.mode == "RGBA":
                # Composite transparent PNG over white
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[3])
                rgb = np.asarray(bg, dtype=np.float32)
            else:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:
        return None
    h, w, _ = rgb.shape
    if h < MIN_DIM or w < MIN_DIM:
        return None
    lum = rgb.min(axis=2)
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    bg_med = float(np.median(border))
    global_med = float(np.median(lum))
    p05 = float(np.percentile(lum, 5.0))
    p95 = float(np.percentile(lum, 95.0))
    is_inv = bg_med < INVERTED_BG_THR and global_med < INVERTED_BG_THR and (p95 - global_med) > (global_med - p05)
    if is_inv:
        diff = lum - bg_med
    else:
        sigma = max(1.0, max(w, h) * BG_SIGMA_FRAC)
        if sigma >= 4.0 and min(w, h) >= 24:
            sw, sh = max(8, (w + 3) // 4), max(8, (h + 3) // 4)
            sm = np.asarray(Image.fromarray(lum.astype(np.uint8), mode="L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
            bg_s = ndimage.gaussian_filter(sm, sigma=sigma / 4.0, mode="nearest")
            bg = np.asarray(Image.fromarray(np.clip(bg_s, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR), dtype=np.float32)
        else:
            bg = ndimage.gaussian_filter(lum, sigma=sigma, mode="nearest")
        diff = bg - lum
    hi = float(np.percentile(diff, PERCENTILE))
    res = None
    if hi >= MIN_CONTRAST:
        thr = max(THRESHOLD_MIN, hi * THRESHOLD_FRAC)
        mask = diff > thr
        if BORDER_TRIM > 0 and h > 2 * BORDER_TRIM and w > 2 * BORDER_TRIM:
            mask[:BORDER_TRIM, :] = False
            mask[-BORDER_TRIM:, :] = False
            mask[:, :BORDER_TRIM] = False
            mask[:, -BORDER_TRIM:] = False
        if int(mask.sum()) >= 12:
            res = _mask_to_64_with_aspect(mask)
    if res is None:
        m_cc = _binarize_chrom_close(rgb, close_radius=1)
        if m_cc is not None:
            res = _mask_to_64_with_aspect(m_cc)
    return res


def _rasterize_svg_batch(items: List[Tuple[str, int, str]]) -> List[Tuple[int, str, bytes, bytes, int]]:
    """Worker: rasterize SVG files via cairosvg into 64x64 mask+skel+aspect_q."""
    import cairosvg
    out = []
    for svg_path, cp, layer in items:
        try:
            png_bytes = cairosvg.svg2png(url=svg_path, output_width=96, output_height=96, background_color="white")
            with Image.open(io.BytesIO(png_bytes)) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)
            mask = gray < 200
            res = _mask_to_64_with_aspect(mask)
            if res is not None:
                out.append((cp, layer, res[0], res[1], res[2]))
        except Exception:
            continue
    return out


def build_variant_map_from_records(
    unihan_lines: Iterable[str],
    jp_lines: Iterable[str] = (),
    curated_groups: Iterable[str] = CURATED_EPIGRAPHY_VARIANTS,
    max_group_size: int = 8,
) -> Dict[int, int]:
    """Build conservative CJK historical variant union-find map without many->1 S/T bridges.

    For ``kSimplifiedVariant`` and ``kTraditionalVariant``, a pair ``(trad, simp)`` is
    merged ONLY when it is strictly bijective (1-to-1) in the parsed records, preventing
    distinct Traditional characters (e.g. 後/后, 髮/發, 干/乾) from being bridged through
    a shared Simplified target.
    """
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Curated high-value ancient epigraphy variant groups
    for grp in curated_groups:
        cps = [ord(c) for c in grp]
        for c in cps[1:]:
            union(cps[0], c)

    # 2. Parse Unihan_Variants.txt records
    t_to_s: Dict[int, Set[int]] = defaultdict(set)
    s_to_t: Dict[int, Set[int]] = defaultdict(set)
    exact_pairs: List[Tuple[int, int]] = []

    for raw in unihan_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        cp_str, field, val = parts[0], parts[1], parts[2]
        if field not in ("kZVariant", "kCompatibilityVariant", "kTraditionalVariant", "kSimplifiedVariant"):
            continue
        if not cp_str.startswith("U+"):
            continue
        src = int(cp_str[2:], 16)
        tokens = [
            int(m.group(1), 16)
            for tok in val.split()
            for m in (re.match(r"U\+([0-9A-Fa-f]{4,6})", tok),)
            if m
        ]
        if not tokens:
            continue
        if field == "kSimplifiedVariant":
            for dst in tokens:
                t_to_s[src].add(dst)
                s_to_t[dst].add(src)
        elif field == "kTraditionalVariant":
            for dst in tokens:
                s_to_t[src].add(dst)
                t_to_s[dst].add(src)
        elif len(tokens) == 1:
            exact_pairs.append((src, tokens[0]))

    for src, dst in exact_pairs:
        union(src, dst)

    # Strictly 1-to-1 Traditional <-> Simplified merges only (blocks many->1 bridges!)
    for trad, simps in t_to_s.items():
        if len(simps) == 1:
            simp = next(iter(simps))
            if len(s_to_t.get(simp, set())) == 1:
                union(trad, simp)

    # 3. OpenCC JPVariants.txt (strict 1-to-1 Shinjitai <-> Traditional)
    for raw in jp_lines:
        parts = raw.strip().split("\t")
        if len(parts) == 2 and len(parts[0]) == 1:
            cands = parts[1].split()
            if len(cands) == 1 and len(cands[0]) == 1:
                union(ord(parts[0]), ord(cands[0]))

    # Collapse roots (cap component size to guarantee zero accidental transitive snowballs)
    groups: Dict[int, List[int]] = defaultdict(list)
    for k in list(parent.keys()):
        groups[find(k)].append(k)
    canon_map: Dict[int, int] = {}
    for root, members in groups.items():
        all_m = set(members) | {root}
        if len(all_m) <= max_group_size:
            rep = min(all_m)
            for m in all_m:
                canon_map[m] = rep
    return canon_map


def check_no_heldout_books(book_names: Iterable[str], source_label: str = "EXTRA_CODH") -> None:
    """Raise ValueError if any held-out evaluation book (TE00002/04/05) leaks into a training source."""
    leaked = sorted(set(book_names) & HELD_OUT_BOOKS)
    if leaked:
        raise ValueError(f"Held-out book leakage detected in {source_label}: {leaked}")


def collect_heldout_hashes(eval_data: Dict[str, np.ndarray]) -> Set[int]:
    """Collect 64-bit blake2b mask hashes from BOTH CrossBook-600 and PhysDeg-300."""
    hashes: Set[int] = set()
    for key in ("cb_mask64_bits", "pd_mask64_bits"):
        if key in eval_data:
            arr = eval_data[key]
            for i in range(len(arr)):
                hashes.add(int.from_bytes(hashlib.blake2b(arr[i].tobytes(), digest_size=8).digest(), "little"))
    return hashes


def sample_chubs_entries(
    entries_by_cp: Dict[int, List[_T]],
    max_per_char: int,
    rng: np.random.Generator,
) -> List[Tuple[int, _T]]:
    """Deterministically sample up to ``max_per_char`` CHUBS entries per char using a seeded RNG.

    Preserves sorted codepoint order and randomly samples without replacement within each char
    (rather than taking the first N crops in ZIP order).
    """
    selected: List[Tuple[int, _T]] = []
    for cp in sorted(entries_by_cp.keys()):
        items = entries_by_cp[cp]
        if len(items) <= max_per_char:
            picks = list(range(len(items)))
        else:
            picks = sorted(int(i) for i in rng.choice(len(items), size=max_per_char, replace=False))
        for idx in picks:
            selected.append((cp, items[idx]))
    return selected


def build_variant_canonicalizer(
    work_dir: Path,
    unihan_path: Optional[Path] = None,
    jp_variants_path: Optional[Path] = None,
) -> Dict[int, int]:
    """Load/download Unihan_Variants.txt + OpenCC JPVariants.txt and build the canonical variant map."""
    # Unihan lines
    unihan_lines: List[str] = []
    u_src = Path(unihan_path) if unihan_path is not None else (work_dir / "Unihan.zip")
    if not u_src.exists():
        print("Downloading Unicode Unihan.zip...", flush=True)
        urllib.request.urlretrieve("https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip", u_src)
    if u_src.suffix.lower() == ".zip":
        with zipfile.ZipFile(u_src, "r") as zf:
            with zf.open("Unihan_Variants.txt") as f:
                unihan_lines = [raw.decode("utf-8", errors="ignore") for raw in f]
    else:
        with open(u_src, "r", encoding="utf-8", errors="ignore") as f:
            unihan_lines = list(f)

    # OpenCC JPVariants lines
    jp_lines: List[str] = []
    if jp_variants_path is not None and Path(jp_variants_path).exists():
        with open(jp_variants_path, "r", encoding="utf-8") as f:
            jp_lines = list(f)
    else:
        jp_url = "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/JPVariants.txt"
        try:
            txt = urllib.request.urlopen(jp_url, timeout=15).read().decode("utf-8")
            jp_lines = txt.splitlines()
        except Exception as e:
            msg = (
                f"WARNING: Failed to fetch OpenCC JPVariants.txt ({e}). "
                f"Label space will omit Japanese Shinjitai bridges; pass --jp-variants-path for reproducible offline builds."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(msg, file=sys.stderr, flush=True)

    canon_map = build_variant_map_from_records(unihan_lines, jp_lines=jp_lines)
    n_groups = len(set(canon_map.values()))
    print(f"Variant canonicalizer ready: {n_groups} clean groups covering {len(canon_map)} codepoints", flush=True)
    return canon_map


def build_cjkvi_ids(
    headword_cps: np.ndarray,
    canon_to_all_cps: Dict[int, List[int]],
    cjkvi_ids_path: Optional[Path] = None,
    min_freq: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    IDC_CHARS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
    IDC_SET = set(IDC_CHARS)
    IDC_MAP = {c: i + 1 for i, c in enumerate(IDC_CHARS)}
    PLACEHOLDER_RE = re.compile(r"&[^;]+;|[\u2460-\u2473\u3251-\u325F\u32B1-\u32BF？?\[\]A-Za-z0-9]")

    ids_path = Path(cjkvi_ids_path) if cjkvi_ids_path is not None else CJKVI_IDS_PATH
    raw_ids: Dict[str, str] = {}
    with open(ids_path, "r", encoding="utf-8") as f:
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

    memo: Dict[str, Set[str]] = {}
    def get_parts(ch: str, depth: int = 0) -> Set[str]:
        if ch in memo:
            return memo[ch]
        if depth > 8:
            return set()
        expr = raw_ids.get(ch)
        if not expr or expr == ch:
            return set()
        cleaned = PLACEHOLDER_RE.sub("", expr)
        pts = set()
        for c in cleaned:
            if c in IDC_SET or c.isspace() or c == ch:
                continue
            pts.add(c)
            pts.update(get_parts(c, depth + 1))
        memo[ch] = pts
        return pts

    comp_freq: Counter = Counter()
    hw_parts: List[Set[str]] = []
    idc_op = np.zeros(len(headword_cps), dtype=np.uint8)
    for idx, cp in enumerate(headword_cps):
        # Union IDS parts across sorted variants; select deterministic mode IDC op (ties -> smallest op id)
        pts: Set[str] = set()
        idc_votes: Counter = Counter()
        for vcp in sorted(set(canon_to_all_cps.get(int(cp), [int(cp)]))):
            ch = chr(vcp)
            expr = raw_ids.get(ch, "")
            if expr and expr[0] in IDC_MAP:
                idc_votes[IDC_MAP[expr[0]]] += 1
            pts.update(get_parts(ch))
        if idc_votes:
            best_op = min(idc_votes.keys(), key=lambda op: (-idc_votes[op], op))
            idc_op[idx] = best_op
        hw_parts.append(pts)
        for p in pts:
            comp_freq[p] += 1

    vocab = [c for c, cnt in comp_freq.most_common() if cnt >= min_freq]
    v2i = {c: i for i, c in enumerate(vocab)}
    n_comp = len(vocab)
    mat = np.zeros((len(headword_cps), n_comp), dtype=np.uint8)
    for idx, pts in enumerate(hw_parts):
        for p in pts:
            j = v2i.get(p)
            if j is not None:
                mat[idx, j] = 1
    return np.packbits(mat, axis=1), idc_op, vocab


def _compute_aspect_q_from_bits(mask_bits: np.ndarray) -> np.ndarray:
    n = len(mask_bits)
    out = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        m = np.unpackbits(mask_bits[i]).reshape(CANVAS_SIZE, CANVAS_SIZE)
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            continue
        ch = int(ys.max()) - int(ys.min()) + 1
        cw = int(xs.max()) - int(xs.min()) + 1
        aspect = float(np.clip(cw / max(ch, 1), 0.1, 10.0))
        out[i] = int(round(aspect * 1000.0))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download & pack the 100% permissive Multi-Era Ancient Chinese Epigraphy Corpus."
    )
    p.add_argument("--work-dir", default=str(WORK), help="Working cache directory for downloads/clones")
    p.add_argument("--out-dir", default=str(OUT_NPZ.parent), help="Output directory for epibench_multiera_v2.npz")
    p.add_argument("--out-name", default=OUT_NPZ.name, help="Output NPZ filename inside --out-dir")
    p.add_argument("--codh-base", default=str(BASE_TRAIN_NPZ), help="Path to base epibench_train64_clean.npz")
    p.add_argument("--extra-codh", default=str(EXTRA_CODH_NPZ), help="Optional path to extra CODH NPZ")
    p.add_argument("--eval-npz", default=str(EVAL_NPZ), help="Path to epibench_eval64.npz for leakage check")
    p.add_argument("--cjkvi-ids", default=str(CJKVI_IDS_PATH), help="Path to cjkvi_ids.txt")
    p.add_argument("--hanzi-dir", default=None, help="Local path to zhouyongh/hanzi-glyphs checkout")
    p.add_argument("--chubs-dir", default=None, help="Local path to CHUBS glyphs.zip or extracted directory")
    p.add_argument("--unihan-path", default=None, help="Local path to Unihan.zip or Unihan_Variants.txt")
    p.add_argument("--jp-variants-path", default=None, help="Local path to OpenCC JPVariants.txt")
    p.add_argument("--chubs-per-char", type=int, default=60, help="Max CHUBS crops sampled per char (default: 60)")
    p.add_argument("--min-ids-freq", type=int, default=10, help="Min frequency for CJKVI IDS components")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for deterministic CHUBS sampling")
    p.add_argument("--workers", type=int, default=max(2, min(8, os.cpu_count() or 2)), help="Worker processes")
    p.add_argument("--skip-hanzi", action="store_true", help="Skip hanzi-glyphs SVG rasterization")
    p.add_argument("--skip-chubs", action="store_true", help="Skip CHUBS bamboo slip packing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / args.out_name
    base_train_npz = Path(args.codh_base)
    extra_codh_npz = Path(args.extra_codh)
    eval_npz = Path(args.eval_npz)
    cjkvi_ids_path = Path(args.cjkvi_ids)
    rng = np.random.default_rng(args.seed)
    n_workers = max(1, int(args.workers))
    print(f"=== Building Multi-Era EpiNet Corpus (workers={n_workers}, seed={args.seed}) ===", flush=True)

    # Load held-out CrossBook-600 + PhysDeg-300 hashes to GUARANTEE 0 exact overlap!
    with np.load(eval_npz) as ev:
        heldout_hashes = collect_heldout_hashes({k: ev[k] for k in ev.files})
    print(f"Loaded {len(heldout_hashes):,} held-out mask hashes (CrossBook + PhysDeg)", flush=True)

    canon_map = build_variant_canonicalizer(
        work_dir,
        unihan_path=Path(args.unihan_path) if args.unihan_path else None,
        jp_variants_path=Path(args.jp_variants_path) if args.jp_variants_path else None,
    )

    # 1. Start with exact 133,879 base CODH gallery (indices 0..N_base preserved for EpiBench eval!)
    base = np.load(base_train_npz)
    n_base = len(base["label_id"])
    base_raw_cp = base["headword_cp"][base["label_id"]].astype(np.uint32)
    base_books = [str(b) for b in base["book_names"]]

    masks_list = [base["mask64_bits"]]
    skels_list = [base["skel64_bits"]]
    raw_cp_list = [base_raw_cp]
    book_id_list = [base["book_id"].astype(np.int32)]
    domain_id_list = [np.zeros(n_base, dtype=np.uint8)]
    aspect_q_list = [
        base["aspect_q"].astype(np.uint16)
        if "aspect_q" in base.files
        else _compute_aspect_q_from_bits(base["mask64_bits"])
    ]

    book_names = list(base_books)
    book_to_id = {b: i for i, b in enumerate(book_names)}

    def get_book_id(name: str) -> int:
        if name not in book_to_id:
            book_to_id[name] = len(book_names)
            book_names.append(name)
        return book_to_id[name]

    family_names: List[str] = (
        [str(f) for f in base["family_names"]]
        if "family_names" in base.files
        else sorted({book_to_family(b) for b in base_books})
    )
    family_to_id = {f: i for i, f in enumerate(family_names)}

    def get_family_id(name: str) -> int:
        if name not in family_to_id:
            family_to_id[name] = len(family_names)
            family_names.append(name)
        return family_to_id[name]

    if "family_id" in base.files:
        base_fids = base["family_id"].astype(np.int32)
    else:
        base_fids = np.array(
            [get_family_id(book_to_family(base_books[int(b)])) for b in base["book_id"]],
            dtype=np.int32,
        )
    family_id_list = [base_fids]

    print(f"[0] Base CODH gallery: {n_base:,} glyphs ({len(book_names)} books, {len(family_names)} families)", flush=True)

    # 2. Extra local CODH books (enforces held-out check TE00002/04/05!)
    if extra_codh_npz.exists():
        ex = np.load(extra_codh_npz)
        n_ex = len(ex["cp"])
        ex_bnames = [str(b) for b in ex["book_names"]]
        check_no_heldout_books(ex_bnames, source_label=str(extra_codh_npz))
        ex_bids = np.array([get_book_id(ex_bnames[int(b)]) for b in ex["book_id"]], dtype=np.int32)
        if "family_id" in ex.files and "family_names" in ex.files:
            ex_fnames = [str(f) for f in ex["family_names"]]
            ex_fids = np.array([get_family_id(ex_fnames[int(fid)]) for fid in ex["family_id"]], dtype=np.int32)
        else:
            ex_fids = np.array([get_family_id(book_to_family(ex_bnames[int(b)])) for b in ex["book_id"]], dtype=np.int32)
        ex_aq = (
            ex["aspect_q"].astype(np.uint16)
            if "aspect_q" in ex.files
            else _compute_aspect_q_from_bits(ex["mask64_bits"])
        )
        masks_list.append(ex["mask64_bits"])
        skels_list.append(ex["skel64_bits"])
        raw_cp_list.append(ex["cp"].astype(np.uint32))
        book_id_list.append(ex_bids)
        family_id_list.append(ex_fids)
        aspect_q_list.append(ex_aq)
        domain_id_list.append(np.full(n_ex, 1, dtype=np.uint8))
        print(f"[1] Extra CODH ({extra_codh_npz.name}): +{n_ex:,} glyphs", flush=True)

    # 3. zhouyongh/hanzi-glyphs (CC0/CC-BY, ancient SVGs across all 7 eras)
    if not args.skip_hanzi:
        hz_dir = Path(args.hanzi_dir) if args.hanzi_dir else (work_dir / "hanzi-glyphs")
        if not hz_dir.exists():
            print("Cloning zhouyongh/hanzi-glyphs...", flush=True)
            subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/zhouyongh/hanzi-glyphs.git", str(hz_dir)])
        ancient_layers = {"oracle-bone", "bronze", "chu", "guwen", "qin", "seal", "clerical"}
        svg_tasks: List[Tuple[str, int, str]] = []
        with open(hz_dir / "glyphs.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                layer = row.get("layer", "").strip()
                if layer not in ancient_layers:
                    continue
                ch = row.get("modern_char", "").strip()
                if len(ch) != 1:
                    continue
                p = hz_dir / "glyphs" / layer / row["path"].strip()
                if p.exists():
                    svg_tasks.append((str(p), ord(ch), layer))
        print(f"Rasterizing {len(svg_tasks):,} ancient SVGs from hanzi-glyphs...", flush=True)
        t_svg = time.time()
        chunk_sz = max(200, len(svg_tasks) // max(1, n_workers * 8))
        batches = [svg_tasks[i : i + chunk_sz] for i in range(0, len(svg_tasks), chunk_sz)]
        hz_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_rasterize_svg_batch, batches):
                hz_rows.extend(res)
        if hz_rows:
            n_hz = len(hz_rows)
            m_hz = np.empty((n_hz, 512), dtype=np.uint8)
            s_hz = np.empty((n_hz, 512), dtype=np.uint8)
            cp_hz = np.empty(n_hz, dtype=np.uint32)
            bk_hz = np.empty(n_hz, dtype=np.int32)
            fm_hz = np.empty(n_hz, dtype=np.int32)
            aq_hz = np.empty(n_hz, dtype=np.uint16)
            layer_counts = Counter()
            for i, (cp, layer, mb, sb, aq) in enumerate(hz_rows):
                m_hz[i] = np.frombuffer(mb, dtype=np.uint8)
                s_hz[i] = np.frombuffer(sb, dtype=np.uint8)
                cp_hz[i] = cp
                bk_hz[i] = get_book_id(f"HZ_{layer}")
                fm_hz[i] = get_family_id(f"HZ_{layer}")
                aq_hz[i] = aq
                layer_counts[layer] += 1
            masks_list.append(m_hz); skels_list.append(s_hz); raw_cp_list.append(cp_hz)
            book_id_list.append(bk_hz); family_id_list.append(fm_hz); aspect_q_list.append(aq_hz)
            domain_id_list.append(np.full(n_hz, 2, dtype=np.uint8))
            print(f"[2] hanzi-glyphs ancient SVGs: +{n_hz:,} in {time.time()-t_svg:.1f}s | {dict(layer_counts)}", flush=True)
            del hz_rows; gc.collect()

    # 4. chen-yingfa/CHUBS (Apache-2.0, Warring States Chu bamboo & silk slips, seeded random sampling)
    if not args.skip_chubs:
        chubs_src: Optional[Path] = Path(args.chubs_dir) if args.chubs_dir else None
        if chubs_src is None:
            from huggingface_hub import hf_hub_download
            print("Downloading chen-yingfa/CHUBS glyphs.zip (Apache-2.0)...", flush=True)
            chubs_src = Path(hf_hub_download("chen-yingfa/CHUBS", "glyphs.zip", repo_type="dataset"))
        chubs_items: List[Tuple[int, bytes]] = []
        if chubs_src.is_file() and chubs_src.suffix.lower() == ".zip":
            entries_by_cp: Dict[int, List[zipfile.ZipInfo]] = defaultdict(list)
            with zipfile.ZipFile(chubs_src, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    low = info.filename.lower()
                    if not (low.endswith(".png") or low.endswith(".jpg") or low.endswith(".jpeg")):
                        continue
                    parts = info.filename.split("/")
                    ch_dir = parts[-2] if len(parts) >= 2 else ""
                    if len(ch_dir) != 1:
                        continue
                    entries_by_cp[ord(ch_dir)].append(info)
                sampled = sample_chubs_entries(entries_by_cp, args.chubs_per_char, rng)
                chubs_items = [(cp, zf.read(info)) for cp, info in sampled]
                n_chubs_chars = len(entries_by_cp)
        else:
            entries_by_cp_p: Dict[int, List[Path]] = defaultdict(list)
            for p in sorted(chubs_src.rglob("*")):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                ch_dir = p.parent.name
                if len(ch_dir) != 1:
                    continue
                entries_by_cp_p[ord(ch_dir)].append(p)
            sampled_p = sample_chubs_entries(entries_by_cp_p, args.chubs_per_char, rng)
            chubs_items = [(cp, p.read_bytes()) for cp, p in sampled_p]
            n_chubs_chars = len(entries_by_cp_p)

        print(f"Processing {len(chubs_items):,} seeded-sampled CHUBS bamboo slip crops...", flush=True)
        t_ch = time.time()
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            ch_res = list(pool.map(_binarize_real_crop, [b for _, b in chubs_items], chunksize=128))
        valid_ch = [(chubs_items[i][0], r[0], r[1], r[2]) for i, r in enumerate(ch_res) if r is not None]
        if valid_ch:
            n_ch = len(valid_ch)
            m_ch = np.empty((n_ch, 512), dtype=np.uint8)
            s_ch = np.empty((n_ch, 512), dtype=np.uint8)
            cp_ch = np.empty(n_ch, dtype=np.uint32)
            aq_ch = np.empty(n_ch, dtype=np.uint16)
            for i, (cp, mb, sb, aq) in enumerate(valid_ch):
                m_ch[i] = np.frombuffer(mb, dtype=np.uint8)
                s_ch[i] = np.frombuffer(sb, dtype=np.uint8)
                cp_ch[i] = cp
                aq_ch[i] = aq
            bk_ch = np.full(n_ch, get_book_id("CHUBS_bamboo"), dtype=np.int32)
            fm_ch = np.full(n_ch, get_family_id("CHUBS_bamboo"), dtype=np.int32)
            masks_list.append(m_ch); skels_list.append(s_ch); raw_cp_list.append(cp_ch)
            book_id_list.append(bk_ch); family_id_list.append(fm_ch); aspect_q_list.append(aq_ch)
            domain_id_list.append(np.full(n_ch, 3, dtype=np.uint8))
            print(f"[3] CHUBS Warring States Bamboo: +{n_ch:,} crops ({n_chubs_chars} chars) in {time.time()-t_ch:.1f}s", flush=True)
            del chubs_items, ch_res, valid_ch; gc.collect()

    # Concatenate all sources cleanly!
    all_masks = np.concatenate(masks_list, axis=0)
    all_skels = np.concatenate(skels_list, axis=0)
    all_raw_cp = np.concatenate(raw_cp_list, axis=0)
    all_book_id = np.concatenate(book_id_list, axis=0)
    all_family_id = np.concatenate(family_id_list, axis=0)
    all_aspect_q = np.concatenate(aspect_q_list, axis=0)
    all_domain_id = np.concatenate(domain_id_list, axis=0)
    del masks_list, skels_list, raw_cp_list, book_id_list, family_id_list, aspect_q_list, domain_id_list
    gc.collect()

    # Compute exact mask hashes -> image_group_id AND drop any accidental held-out hash overlap (outside base 0..n_base)!
    n_tot = len(all_raw_cp)
    keep = np.ones(n_tot, dtype=bool)
    hash_to_gid: Dict[int, int] = {}
    gids = np.empty(n_tot, dtype=np.uint32)
    leaks_dropped = 0
    for i in range(n_tot):
        h64 = int.from_bytes(hashlib.blake2b(all_masks[i].tobytes(), digest_size=8).digest(), "little")
        if i >= n_base and h64 in heldout_hashes:
            keep[i] = False
            leaks_dropped += 1
            continue
        gid = hash_to_gid.get(h64)
        if gid is None:
            gid = len(hash_to_gid)
            hash_to_gid[h64] = gid
        gids[i] = gid

    if leaks_dropped > 0:
        all_masks = all_masks[keep]
        all_skels = all_skels[keep]
        all_raw_cp = all_raw_cp[keep]
        all_book_id = all_book_id[keep]
        all_family_id = all_family_id[keep]
        all_aspect_q = all_aspect_q[keep]
        all_domain_id = all_domain_id[keep]
        gids = gids[keep]
    print(f"Total Multi-Era glyphs: {len(all_raw_cp):,} (base CODH={n_base:,}, extra={len(all_raw_cp)-n_base:,}, leaks_dropped={leaks_dropped})", flush=True)

    # Map raw codepoints -> canonical variant classes!
    canon_cps = np.array([canon_map.get(int(cp), int(cp)) for cp in all_raw_cp], dtype=np.uint32)
    uniq_canon = sorted(set(canon_cps.tolist()))
    c2l = {c: i for i, c in enumerate(uniq_canon)}
    label_id = np.array([c2l[int(c)] for c in canon_cps], dtype=np.int32)
    headword_cp = np.array(uniq_canon, dtype=np.uint32)

    canon_to_all: Dict[int, List[int]] = defaultdict(list)
    for rcp, ccp in zip(all_raw_cp.tolist(), canon_cps.tolist()):
        if rcp not in canon_to_all[ccp]:
            canon_to_all[ccp].append(rcp)

    # Build CJKVI IDS multi-hot matrix over all canonical headwords
    ids_bits, idc_op, ids_vocab = build_cjkvi_ids(
        headword_cp, canon_to_all, cjkvi_ids_path=cjkvi_ids_path, min_freq=args.min_ids_freq
    )
    print(f"Canonical classes: {len(headword_cp):,} (raw unique cps: {len(set(all_raw_cp.tolist())):,}) | CJKVI IDS components: {len(ids_vocab)}", flush=True)

    # Dummy val_mask = False (all-train mode; eval uses exact base[0:n_base] gallery against CrossBook-600 & PhysDeg-300!)
    val_mask = np.zeros(len(all_raw_cp), dtype=bool)

    np.savez_compressed(
        out_npz,
        mask64_bits=all_masks,
        skel64_bits=all_skels,
        label_id=label_id,
        raw_cp=all_raw_cp,
        book_id=all_book_id,
        domain_id=all_domain_id,
        family_id=all_family_id,
        aspect_q=all_aspect_q,
        image_group_id=gids,
        val_mask=val_mask,
        headword_cp=headword_cp,
        n_base_codh=np.array([n_base], dtype=np.int32),
        ids_bits=ids_bits,
        ids_num_comp=np.array([len(ids_vocab)], dtype=np.int32),
        idc_op=idc_op,
        book_names=np.array(book_names),
        family_names=np.array(family_names),
    )
    print(f"Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
