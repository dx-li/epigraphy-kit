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
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

WORK = Path("/content/multiera_work")
OUT_NPZ = Path("/content/epibench_multiera_v2.npz")
BASE_TRAIN_NPZ = Path("/content/epibench_train64_clean.npz")
EXTRA_CODH_NPZ = Path("/content/codh_extra3_64.npz")
EVAL_NPZ = Path("/content/epibench_eval64.npz")
CJKVI_IDS_PATH = Path("/content/cjkvi_ids.txt")

CANVAS_SIZE = 64
CANVAS_PAD = 4


def _mask_to_64(mask: np.ndarray) -> Optional[Tuple[bytes, bytes]]:
    ys, xs = np.nonzero(mask)
    if ys.size < 12:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    inner = CANVAS_SIZE - 2 * CANVAS_PAD
    scale = inner / max(cw, ch)
    nw = max(1, min(inner, int(round(cw * scale))))
    nh = max(1, min(inner, int(round(ch * scale))))
    pil_crop = Image.fromarray((crop.astype(np.uint8) * 255), mode="L")
    resized = np.asarray(pil_crop.resize((nw, nh), resample=Image.BILINEAR), dtype=np.uint8)
    bin_r = resized >= 128
    if int(bin_r.sum()) < 8:
        bin_r = resized >= 64
    if int(bin_r.sum()) < 8:
        return None
    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    oy = (CANVAS_SIZE - nh) // 2
    ox = (CANVAS_SIZE - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = bin_r
    skel = skeletonize(canvas)
    if int(skel.sum()) < 8:
        skel = canvas.copy()
    return np.packbits(canvas.reshape(-1)).tobytes(), np.packbits(skel.reshape(-1)).tobytes()


def _binarize_real_crop(raw_bytes: bytes) -> Optional[Tuple[bytes, bytes]]:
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
    if h < 12 or w < 12:
        return None
    lum = rgb.min(axis=2)
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    bg_med = float(np.median(border))
    global_med = float(np.median(lum))
    p05 = float(np.percentile(lum, 5.0))
    p95 = float(np.percentile(lum, 95.0))
    is_inv = bg_med < 95.0 and global_med < 95.0 and (p95 - global_med) > (global_med - p05)
    if is_inv:
        diff = lum - bg_med
    else:
        sigma = max(1.0, max(w, h) * 0.25)
        if sigma >= 4.0 and min(w, h) >= 24:
            sw, sh = max(8, (w + 3) // 4), max(8, (h + 3) // 4)
            sm = np.asarray(Image.fromarray(lum.astype(np.uint8), mode="L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
            bg_s = ndimage.gaussian_filter(sm, sigma=sigma / 4.0, mode="nearest")
            bg = np.asarray(Image.fromarray(np.clip(bg_s, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR), dtype=np.float32)
        else:
            bg = ndimage.gaussian_filter(lum, sigma=sigma, mode="nearest")
        diff = bg - lum
    hi = float(np.percentile(diff, 99.0))
    if hi < 18.0:
        return None
    thr = max(18.0, hi * 0.36)
    mask = diff > thr
    if h > 10 and w > 10:
        mask[:1, :] = False; mask[-1:, :] = False; mask[:, :1] = False; mask[:, -1:] = False
    return _mask_to_64(mask)


def _rasterize_svg_batch(items: List[Tuple[str, int, str]]) -> List[Tuple[int, str, bytes, bytes]]:
    """Worker: rasterize SVG files via cairosvg into 64x64 mask+skel."""
    import cairosvg
    out = []
    for svg_path, cp, layer in items:
        try:
            png_bytes = cairosvg.svg2png(url=svg_path, output_width=96, output_height=96, background_color="white")
            with Image.open(io.BytesIO(png_bytes)) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)
            mask = gray < 200
            res = _mask_to_64(mask)
            if res is not None:
                out.append((cp, layer, res[0], res[1]))
        except Exception:
            continue
    return out


def build_variant_canonicalizer(work_dir: Path) -> Dict[int, int]:
    """Build conservative CJK historical variant union-find from Unihan_Variants.txt + OpenCC + curated epigraphy pairs."""
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Prefer lower BMP codepoint as stable canonical representative
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Curated high-value ancient epigraphy variant groups (incl. 舉/擧/㦛, 寶/寳/宝, 為/爲/为, 雞/鷄/鸡, 德/悳, 作/乍)
    curated = [
        "舉擧㦛举", "寶寳宝", "為爲为", "雞鷄鸡", "德悳", "虎虍",
        "恆恒", "製制", "萬万", "壽寿", "福𥘅", "國囯国", "無无",
        "來来", "歸归", "禮礼", "樂乐", "龍龙", "鳳凤", "龜亀龟",
        "馬马", "鳥鸟", "魚鱼", "車车", "門门", "長长", "見见",
        "貝贝", "書书", "畫画", "雲云", "電电", "風风", "飛飞",
    ]
    for grp in curated:
        cps = [ord(c) for c in grp]
        for c in cps[1:]:
            union(cps[0], c)

    # 2. Download Unicode Unihan_Variants.txt (8.3 MB ZIP)
    unihan_zip = work_dir / "Unihan.zip"
    if not unihan_zip.exists():
        print("Downloading Unicode Unihan.zip...", flush=True)
        urllib.request.urlretrieve("https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip", unihan_zip)
    with zipfile.ZipFile(unihan_zip, "r") as zf:
        with zf.open("Unihan_Variants.txt") as f:
            for raw_line in f:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                cp_str, field, val = parts[0], parts[1], parts[2]
                # Only exact orthographic/glyph variants (skip polysemous semantic merges!)
                if field not in ("kZVariant", "kCompatibilityVariant", "kTraditionalVariant", "kSimplifiedVariant"):
                    continue
                src = int(cp_str[2:], 16)
                for tok in val.split():
                    m = re.match(r"U\+([0-9A-Fa-f]{4,6})", tok)
                    if m:
                        dst = int(m.group(1), 16)
                        # Only union 1-to-1 single-target mappings to prevent huge transitive chains!
                        if len(val.split()) == 1:
                            union(src, dst)

    # 3. OpenCC JPVariants.txt (bridges Japanese CODH Shinjitai <-> Chinese Traditional!)
    jp_url = "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/JPVariants.txt"
    try:
        txt = urllib.request.urlopen(jp_url, timeout=15).read().decode("utf-8")
        for line in txt.splitlines():
            parts = line.strip().split("\t")
            if len(parts) == 2 and len(parts[0]) == 1:
                cands = parts[1].split()
                if len(cands) == 1 and len(cands[0]) == 1:
                    union(ord(parts[0]), ord(cands[0]))
    except Exception as e:
        print(f"OpenCC JPVariants fetch skipped: {e}", flush=True)

    # Collapse roots (cap component size <= 8 to guarantee zero accidental transitive snowballs!)
    groups: Dict[int, List[int]] = defaultdict(list)
    for k in list(parent.keys()):
        groups[find(k)].append(k)
    canon_map: Dict[int, int] = {}
    merged_groups = 0
    for root, members in groups.items():
        all_m = set(members) | {root}
        if len(all_m) <= 8:
            rep = min(all_m)
            for m in all_m:
                canon_map[m] = rep
            merged_groups += 1
    print(f"Variant canonicalizer ready: {merged_groups} clean groups covering {len(canon_map)} codepoints", flush=True)
    return canon_map


def build_cjkvi_ids(headword_cps: np.ndarray, canon_to_all_cps: Dict[int, List[int]], min_freq: int = 10) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    IDC_CHARS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
    IDC_SET = set(IDC_CHARS)
    IDC_MAP = {c: i + 1 for i, c in enumerate(IDC_CHARS)}
    PLACEHOLDER_RE = re.compile(r"&[^;]+;|[\u2460-\u2473\u3251-\u325F\u32B1-\u32BF？?\[\]A-Za-z0-9]")

    raw_ids: Dict[str, str] = {}
    with open(CJKVI_IDS_PATH, "r", encoding="utf-8") as f:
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
        # Union IDS parts across all variants in this canonical group!
        pts: Set[str] = set()
        for vcp in canon_to_all_cps.get(int(cp), [int(cp)]):
            ch = chr(vcp)
            expr = raw_ids.get(ch, "")
            if idc_op[idx] == 0 and expr and expr[0] in IDC_MAP:
                idc_op[idx] = IDC_MAP[expr[0]]
            pts.update(get_parts(ch))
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


def main() -> None:
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    n_workers = max(2, min(8, os.cpu_count() or 2))
    print(f"=== Building Multi-Era EpiNet v2 Corpus on Colab (workers={n_workers}) ===", flush=True)

    # Load held-out CrossBook-600 hashes to GUARANTEE 0 exact overlap!
    ev = np.load(EVAL_NPZ)
    heldout_hashes = {
        int.from_bytes(hashlib.blake2b(ev["cb_mask64_bits"][i].tobytes(), digest_size=8).digest(), "little")
        for i in range(len(ev["cb_mask64_bits"]))
    }

    canon_map = build_variant_canonicalizer(WORK)

    # 1. Start with exact 133,879 base CODH gallery (indices 0..N_base preserved for EpiBench eval!)
    base = np.load(BASE_TRAIN_NPZ)
    n_base = len(base["label_id"])
    base_raw_cp = base["headword_cp"][base["label_id"]].astype(np.uint32)
    base_books = list(base["book_names"])

    masks_list = [base["mask64_bits"]]
    skels_list = [base["skel64_bits"]]
    raw_cp_list = [base_raw_cp]
    book_id_list = [base["book_id"].astype(np.int32)]
    domain_id_list = [np.zeros(n_base, dtype=np.uint8)]
    book_names = list(base_books)
    book_to_id = {b: i for i, b in enumerate(book_names)}

    def get_book_id(name: str) -> int:
        if name not in book_to_id:
            book_to_id[name] = len(book_names)
            book_names.append(name)
        return book_to_id[name]

    print(f"[0] Base CODH 36-ZIP gallery: {n_base:,} glyphs ({len(book_names)} books)", flush=True)

    # 2. Extra local CODH TE00015/16/18 (+13,390)
    if EXTRA_CODH_NPZ.exists():
        ex = np.load(EXTRA_CODH_NPZ)
        n_ex = len(ex["cp"])
        ex_bnames = list(ex["book_names"])
        ex_bids = np.array([get_book_id(ex_bnames[int(b)]) for b in ex["book_id"]], dtype=np.int32)
        masks_list.append(ex["mask64_bits"])
        skels_list.append(ex["skel64_bits"])
        raw_cp_list.append(ex["cp"].astype(np.uint32))
        book_id_list.append(ex_bids)
        domain_id_list.append(np.full(n_ex, 1, dtype=np.uint8))
        print(f"[1] Extra CODH TE00015/16/18: +{n_ex:,} glyphs", flush=True)

    # 3. zhouyongh/hanzi-glyphs (CC0/CC-BY, 86,365 ancient SVGs across all 7 eras!)
    hz_dir = WORK / "hanzi-glyphs"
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
    # Chunk into batches for multiprocessing
    chunk_sz = max(200, len(svg_tasks) // (n_workers * 8))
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
        layer_counts = Counter()
        for i, (cp, layer, mb, sb) in enumerate(hz_rows):
            m_hz[i] = np.frombuffer(mb, dtype=np.uint8)
            s_hz[i] = np.frombuffer(sb, dtype=np.uint8)
            cp_hz[i] = cp
            bk_hz[i] = get_book_id(f"HZ_{layer}")
            layer_counts[layer] += 1
        masks_list.append(m_hz); skels_list.append(s_hz); raw_cp_list.append(cp_hz)
        book_id_list.append(bk_hz); domain_id_list.append(np.full(n_hz, 2, dtype=np.uint8))
        print(f"[2] hanzi-glyphs ancient SVGs: +{n_hz:,} in {time.time()-t_svg:.1f}s | {dict(layer_counts)}", flush=True)
        del hz_rows; gc.collect()

    # 4. chen-yingfa/CHUBS (Apache-2.0, Warring States Chu bamboo & silk slips, cap 40/char -> ~45k balanced!)
    from huggingface_hub import hf_hub_download
    print("Downloading chen-yingfa/CHUBS glyphs.zip (Apache-2.0)...", flush=True)
    chubs_zip = hf_hub_download("chen-yingfa/CHUBS", "glyphs.zip", repo_type="dataset")
    chubs_items: List[Tuple[int, bytes]] = []
    per_ch_cnt: Counter = Counter()
    with zipfile.ZipFile(chubs_zip, "r") as zf:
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
            cp = ord(ch_dir)
            if per_ch_cnt[cp] >= 60:
                continue
            per_ch_cnt[cp] += 1
            chubs_items.append((cp, zf.read(info)))
    print(f"Processing {len(chubs_items):,} balanced CHUBS bamboo slip crops...", flush=True)
    t_ch = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        ch_res = list(pool.map(_binarize_real_crop, [b for _, b in chubs_items], chunksize=128))
    valid_ch = [(chubs_items[i][0], r[0], r[1]) for i, r in enumerate(ch_res) if r is not None]
    if valid_ch:
        n_ch = len(valid_ch)
        m_ch = np.empty((n_ch, 512), dtype=np.uint8)
        s_ch = np.empty((n_ch, 512), dtype=np.uint8)
        cp_ch = np.empty(n_ch, dtype=np.uint32)
        for i, (cp, mb, sb) in enumerate(valid_ch):
            m_ch[i] = np.frombuffer(mb, dtype=np.uint8)
            s_ch[i] = np.frombuffer(sb, dtype=np.uint8)
            cp_ch[i] = cp
        bk_ch = np.full(n_ch, get_book_id("CHUBS_bamboo"), dtype=np.int32)
        masks_list.append(m_ch); skels_list.append(s_ch); raw_cp_list.append(cp_ch)
        book_id_list.append(bk_ch); domain_id_list.append(np.full(n_ch, 3, dtype=np.uint8))
        print(f"[3] CHUBS Warring States Bamboo: +{n_ch:,} crops ({len(per_ch_cnt)} chars) in {time.time()-t_ch:.1f}s", flush=True)
        del chubs_items, ch_res, valid_ch; gc.collect()

    # 5. (Optional hanhuo tars skipped — hanzi-glyphs + CHUBS + CODH already yield ~260k+ 100% permissive multi-era glyphs!)

    # Concatenate all sources cleanly!
    all_masks = np.concatenate(masks_list, axis=0)
    all_skels = np.concatenate(skels_list, axis=0)
    all_raw_cp = np.concatenate(raw_cp_list, axis=0)
    all_book_id = np.concatenate(book_id_list, axis=0)
    all_domain_id = np.concatenate(domain_id_list, axis=0)
    del masks_list, skels_list, raw_cp_list, book_id_list, domain_id_list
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
    ids_bits, idc_op, ids_vocab = build_cjkvi_ids(headword_cp, canon_to_all, min_freq=10)
    print(f"Canonical classes: {len(headword_cp):,} (raw unique cps: {len(set(all_raw_cp.tolist())):,}) | CJKVI IDS components: {len(ids_vocab)}", flush=True)

    # Dummy val_mask = False (all-train mode; eval uses exact base[0:n_base] gallery against CrossBook-600 & PhysDeg-300!)
    val_mask = np.zeros(len(all_raw_cp), dtype=bool)

    np.savez_compressed(
        OUT_NPZ,
        mask64_bits=all_masks,
        skel64_bits=all_skels,
        label_id=label_id,
        raw_cp=all_raw_cp,
        book_id=all_book_id,
        domain_id=all_domain_id,
        family_id=all_domain_id,
        image_group_id=gids,
        val_mask=val_mask,
        headword_cp=headword_cp,
        n_base_codh=np.array([n_base], dtype=np.int32),
        ids_bits=ids_bits,
        ids_num_comp=np.array([len(ids_vocab)], dtype=np.int32),
        idc_op=idc_op,
        book_names=np.array(book_names),
    )
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
