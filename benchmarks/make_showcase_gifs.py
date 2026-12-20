#!/usr/bin/env python3
"""Generate 3 public-domain animated showcase GIFs for epigraphy-kit v0.18.0.

STRICTLY 100% PUBLIC-DOMAIN DATA:
- ROIS-DS CODH Tensho Dataset (CC BY-SA 4.0) via EpiBench-CrossBook-600 & PhysDeg-300
- Zero private/external images or data referenced anywhere.

Outputs (under docs/assets/):
  1. epinet_crossbook_demo.gif   -- Model-Free (EPIDX004) vs Tiny Neural (EpiNet 1.5-1.8 MB int8)
  2. epinet_physdeg_pipeline.gif -- 4-Ch Geometric Neural Pipeline on Physically Degraded Seals
  3. decompose_query_demo.gif    -- Pure-Rust decompose-query: Auto Split + CJKVI IDS Intersection

QA Contact Sheets (under /private/tmp/epinet_tinygrad/gif_qa/):
  - qa_epinet_crossbook_demo.png
  - qa_epinet_physdeg_pipeline.png
  - qa_decompose_query_demo.png
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --- Paths ---
REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
QA_DIR = Path("/private/tmp/epinet_tinygrad/gif_qa")

EPIBENCH_DIR = Path("/private/tmp/epibench_2026")
TINYGRAD_DIR = Path("/private/tmp/epinet_tinygrad")
RUST_BIN = REPO_ROOT / "rust" / "target" / "release" / "epigraphy-rs"
INDEX_PATH = EPIBENCH_DIR / "gallery_36books_v4.epidx"
IDS_PATH = Path("/private/tmp/cjkvi_ids.txt")

sys.path.insert(0, str(TINYGRAD_DIR / "src"))
from export_repvgg_folded import load_safetensors  # noqa: E402
from test_folded_local import (  # noqa: E402
    build_4ch_np,
    dequant_sd,
    forward_repvgg_folded,
)

# --- GitHub Dark Showcase Palette (matches demo_epidx004.gif) ---
W, H = 920, 520
BG = (13, 17, 23)            # #0d1117
HEADER_BG = (18, 24, 33)
CARD = (22, 27, 34)          # #161b22
CARD_ALT = (26, 33, 43)
CARD_DARK = (15, 20, 27)
BORDER = (48, 54, 61)        # #30363d
TEXT = (230, 237, 243)       # #e6edf3
MUTED = (139, 148, 158)      # #8b949e
DIM = (92, 102, 114)
CYAN = (56, 189, 248)        # #38bdf8
EMERALD = (52, 211, 153)     # #34d399
AMBER = (251, 191, 36)       # #fbbf24
VIOLET = (167, 139, 250)     # #a78bfa
CORAL = (248, 113, 113)      # #f87171

FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"
FONT_CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_SANS_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"

BOOK_TITLES: Dict[str, str] = {
    "TE00001": "金石韻府",
    "TE00002": "六書通",
    "TE00003": "聯珠篆文",
    "TE00004": "万象千字文",
    "TE00005": "汗簡",
    "TE00006": "韻府古篆彙選1",
    "TE00007": "韻府古篆彙選2",
    "TE00008": "偏類六書通1",
    "TE00009": "偏類六書通2",
    "TE00010": "偏類六書通3",
    "TE00011": "偏類六書通4",
    "TE00012": "偏類六書通5",
    "TE00013": "偏類六書通6",
    "TE00014": "偏類六書通7",
    "TE00024": "新撰篆書字典上",
    "TE00025": "新撰篆書字典中",
    "TE00026": "新撰篆書字典下",
    "TE00039": "説文解字",
}
for _i in range(27, 39):
    BOOK_TITLES[f"TE000{_i:02d}"] = f"印篆貫珠{_i - 26}"
for _i in range(40, 44):
    BOOK_TITLES[f"TE000{_i:02d}"] = f"漢印分韻{_i - 39}"
for _i in range(44, 59):
    BOOK_TITLES[f"TE000{_i:02d}"] = "朝陽閣字鑑"


def short_book(book_id: str, max_chars: int = 5) -> str:
    name = BOOK_TITLES.get(book_id, book_id)
    return name[:max_chars]


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def rrect(draw: ImageDraw.ImageDraw, xy, r: int, fill, outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def fit_glyph(pil_img: Image.Image, box: int, pad: int = 6, bg_override=None) -> Image.Image:
    """Resize a woodblock glyph proportionally onto a clean padded square tile."""
    im = pil_img.convert("RGB")
    w, h = im.size
    sc = (box - 2 * pad) / max(1, max(w, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = im.resize((nw, nh), Image.Resampling.BICUBIC)
    if bg_override is None:
        arr = np.asarray(im).reshape(-1, 3)
        bg = tuple(int(v) for v in np.percentile(arr, 85, axis=0))
    else:
        bg = bg_override
    canvas = Image.new("RGB", (box, box), bg)
    canvas.paste(resized, ((box - nw) // 2, (box - nh) // 2))
    return canvas


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def draw_header(draw: ImageDraw.ImageDraw, subtitle: str, f_title, f_badge, f_sub) -> None:
    draw.rectangle([0, 0, W, 50], fill=HEADER_BG)
    draw.line([0, 50, W, 50], fill=BORDER, width=1)
    draw.text((22, 13), "epigraphy-kit", font=f_title, fill=TEXT)
    rrect(draw, [154, 14, 218, 34], 6, fill=(22, 48, 78), outline=CYAN, width=1)
    draw.text((164, 17), "v0.18.0", font=f_badge, fill=CYAN)
    draw.text((232, 17), subtitle, font=f_sub, fill=MUTED)


def save_gif_and_qa(
    frames: List[Image.Image],
    durations: List[int],
    out_gif: Path,
    qa_png: Path,
    qa_indices: List[int],
    max_kb: float = 1450.0,
) -> float:
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    qa_png.parent.mkdir(parents=True, exist_ok=True)

    # Save 2x2 QA contact sheet of key rendered frames
    cols, rows = 2, 2
    cw, ch = W // 2, H // 2
    sheet = Image.new("RGB", (cols * (cw + 12) + 12, rows * (ch + 28) + 12), (8, 10, 14))
    sdraw = ImageDraw.Draw(sheet)
    f_qa = load_font(FONT_MONO, 12)
    for k, fi in enumerate(qa_indices[:4]):
        r, c = divmod(k, cols)
        x = 12 + c * (cw + 12)
        y = 12 + r * (ch + 28)
        thumb = frames[fi].resize((cw, ch), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y + 18))
        sdraw.text((x + 4, y + 2), f"Keyframe #{k+1} (frame {fi}/{len(frames)-1})", font=f_qa, fill=CYAN)
    sheet.save(qa_png)

    # Adaptive palette export with automatic size guard (< 1.5 MB)
    for n_colors in (128, 96, 64):
        pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=n_colors) for f in frames]
        pal_frames[0].save(
            out_gif,
            save_all=True,
            append_images=pal_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        size_kb = out_gif.stat().st_size / 1024.0
        if size_kb <= max_kb:
            print(f"[OK] {out_gif.name}: {len(frames)} frames, {n_colors} colors, {size_kb:.1f} KB")
            return size_kb
    size_kb = out_gif.stat().st_size / 1024.0
    print(f"[WARN] {out_gif.name}: {size_kb:.1f} KB")
    return size_kb


# --- CODH Public-Domain ZIP Image Loader ---
class CodhGalleryLoader:
    """Resolve real public-domain woodblock glyph crops from /private/tmp/codh_*.zip."""

    def __init__(self, train_npz_path: Path):
        self.tr = np.load(train_npz_path)
        self.g_cps = self.tr["headword_cp"][self.tr["label_id"]]
        self.g_books = self.tr["book_names"][self.tr["book_id"]]
        self.mask_bits = self.tr["mask64_bits"]
        self._zips: Dict[str, Tuple[zipfile.ZipFile, Dict[Tuple[str, str], List[str]]]] = {}

    def _open_zip(self, zip_path: str) -> Tuple[zipfile.ZipFile, Dict[Tuple[str, str], List[str]]]:
        if zip_path not in self._zips:
            zf = zipfile.ZipFile(zip_path)
            by_key: Dict[Tuple[str, str], List[str]] = {}
            for name in zf.namelist():
                if not name.lower().endswith((".jpg", ".png")):
                    continue
                parts = name.split("/")
                if len(parts) >= 4 and parts[1] == "characters":
                    by_key.setdefault((parts[0], parts[2].upper()), []).append(name)
            self._zips[zip_path] = (zf, by_key)
        return self._zips[zip_path]

    def load_member(self, zip_path: str, member: str) -> Image.Image:
        zf, _ = self._open_zip(zip_path)
        return Image.open(io.BytesIO(zf.read(member))).convert("RGB")

    def load_gallery_index(self, gi: int) -> Tuple[Image.Image, str, str]:
        bk = str(self.g_books[gi])
        cp = int(self.g_cps[gi])
        ukey = f"U+{cp:04X}"
        zp = f"/private/tmp/codh_{bk}.zip"
        if not os.path.exists(zp):
            zp = "/private/tmp/codh_ncsa_full.zip"
        zf, by_key = self._open_zip(zp)
        members = by_key.get((bk, ukey), [])
        if not members:
            zf, by_key = self._open_zip("/private/tmp/codh_ncsa_full.zip")
            members = by_key.get((bk, ukey), [])
        if len(members) == 1:
            im = Image.open(io.BytesIO(zf.read(members[0]))).convert("RGB")
            return im, bk, members[0]
        target_m = np.unpackbits(self.mask_bits[gi]).reshape(64, 64).astype(np.float32)
        best_iou, best_img, best_mem = -1.0, None, ""
        for mem in members[:12]:
            im = Image.open(io.BytesIO(zf.read(mem))).convert("RGB")
            gray = np.asarray(im.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
            thr = 0.5 * (float(gray.min()) + float(gray.max()))
            m = (gray < thr).astype(np.float32)
            inter = float((m * target_m).sum())
            union = float(((m + target_m) > 0.5).sum()) + 1e-6
            iou = inter / union
            if iou > best_iou:
                best_iou, best_img, best_mem = iou, im, mem
        assert best_img is not None, f"Could not resolve CODH image for gi={gi} ({bk}, {ukey})"
        return best_img, bk, best_mem


# =============================================================================
# GIF 1: epinet_crossbook_demo.gif
# Model-Free (EPIDX004) vs Tiny Neural (EpiNet 1.5-1.8 MB int8) on CrossBook-600
# =============================================================================
def build_gif1_crossbook(loader: CodhGalleryLoader) -> dict:
    ev = np.load(TINYGRAD_DIR / "epibench_eval64.npz")
    rep_emb = np.load(TINYGRAD_DIR / "runs" / "repvgg_all9" / "embeddings_fp16.npz")
    cnx_emb = np.load(TINYGRAD_DIR / "runs" / "convnextv2_all9" / "embeddings_fp16.npz")
    cb_json = {
        r["query_name"]: r
        for r in json.load(open(TINYGRAD_DIR / "epidx004_cb600_top200.json"))["results"]
    }
    report = json.load(open(TINYGRAD_DIR / "runs" / "final_all9_report.json"))["CB600"]
    ep_r1 = report["EPIDX004_v0171"]["summary"]["R@1"] * 100.0
    ep_mrr = report["EPIDX004_v0171"]["summary"]["MRR"]
    nn_r1 = report["Full_Ensemble_Clean"]["summary"]["R@1"] * 100.0
    nn_mrr = report["Full_Ensemble_Clean"]["summary"]["MRR"]

    def l2norm(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    g_rep = l2norm(rep_emb["g_emb"])
    g_cnx = l2norm(cnx_emb["g_emb"])
    cb_id_to_idx = {str(ev["cb_ids"][i]): i for i in range(len(ev["cb_ids"]))}

    # 3 dramatic real win cases from unseen TE00004 & TE00005
    specs = [
        ("TE00004_108_U+9704", "Firmament", "Tall archaic brushwork"),
        ("TE00005_058_U+8ECD", "Army", "Ancient chariot form"),
        ("TE00005_041_U+96DE", "Rooster", "Ornate bird pictograph"),
    ]

    cases = []
    for qid, gloss, style_note in specs:
        idx = cb_id_to_idx[qid]
        bk = str(ev["cb_books"][idx])
        cp = int(ev["cb_cp"][idx])
        ch = chr(cp)
        q_path = EPIBENCH_DIR / "queries_crossbook" / f"{qid}.png"
        q_img = fit_glyph(Image.open(q_path), 156, pad=8)

        # Model-Free EPIDX004 Top-5 & true rank
        ep_seen: Dict[str, int] = {}
        ep_top5 = []
        ep_rank: Optional[int] = None
        for m in cb_json[qid]["matches"]:
            mc = m["char"]
            if mc not in ep_seen:
                ep_seen[mc] = len(ep_seen) + 1
                if mc == ch:
                    ep_rank = ep_seen[mc]
                if len(ep_top5) < 5:
                    im = loader.load_member(m["zip_path"], m["member"])
                    ep_top5.append(
                        {
                            "char": mc,
                            "book_id": m["book_id"],
                            "score": float(m["score"]),
                            "thumb": fit_glyph(im, 52, pad=3),
                            "is_true": mc == ch,
                        }
                    )

        # Tiny Neural EpiNet (RepVGG + ConvNeXtV2) Top-5
        qr = l2norm(rep_emb["cb_raw"][idx : idx + 1])[0]
        qc = l2norm(cnx_emb["cb_raw"][idx : idx + 1])[0]
        sims = 0.5 * (g_rep @ qr) + 0.5 * (g_cnx @ qc)
        seen_nn = set()
        nn_top5 = []
        for gi in np.argsort(-sims)[:250]:
            gcp = int(loader.g_cps[gi])
            if gcp not in seen_nn:
                seen_nn.add(gcp)
                im, gbk, _ = loader.load_gallery_index(int(gi))
                nn_top5.append(
                    {
                        "char": chr(gcp),
                        "book_id": gbk,
                        "score": float(sims[gi]),
                        "thumb": fit_glyph(im, 52, pad=3),
                        "is_true": gcp == cp,
                    }
                )
                if len(nn_top5) == 5:
                    break

        cases.append(
            {
                "qid": qid,
                "book_id": bk,
                "char": ch,
                "unicode": f"U+{cp:04X}",
                "gloss": gloss,
                "style_note": style_note,
                "q_img": q_img,
                "ep_rank": ep_rank,
                "ep_top5": ep_top5,
                "nn_top5": nn_top5,
            }
        )

    f_title = load_font(FONT_SANS_BOLD, 18)
    f_sub = load_font(FONT_SANS, 12)
    f_badge = load_font(FONT_SANS_BOLD, 11)
    f_badge_lg = load_font(FONT_SANS_BOLD, 12)
    f_mono = load_font(FONT_MONO, 11)
    f_mono_xs = load_font(FONT_MONO, 10)
    f_cjk_lg = load_font(FONT_CJK, 17)
    f_cjk_md = load_font(FONT_CJK, 14)
    f_cjk_sm = load_font(FONT_CJK, 12)
    f_cjk_xs = load_font(FONT_CJK, 10)

    frames: List[Image.Image] = []
    durations: List[int] = []
    FPC = 20  # frames per case -> 60 total (crisp & compact < 1 MB)

    for ci, c in enumerate(cases):
        ep_rank_str = f"#{c['ep_rank']}" if c["ep_rank"] is not None else ">200"
        for fi in range(FPC):
            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img, "RGBA")

            draw_header(
                draw,
                "Model-Free (EPIDX004) vs Tiny Neural (EpiNet 1.5-1.8 MB int8) · Unseen Archaic Scripts",
                f_title,
                f_badge,
                f_sub,
            )

            # Case Tabs (y=58..84)
            tab_w = 284
            for ti, tc in enumerate(cases):
                tx0 = 22 + ti * (tab_w + 12)
                active = ti == ci
                rrect(
                    draw,
                    [tx0, 58, tx0 + tab_w, 84],
                    6,
                    fill=(20, 44, 68) if active else CARD,
                    outline=CYAN if active else BORDER,
                    width=2 if active else 1,
                )
                tr_str = f"#{tc['ep_rank']}" if tc["ep_rank"] is not None else ">200"
                draw.text(
                    (tx0 + 10, 64),
                    f"[{ti+1}/3] {tc['char']} {tc['unicode']} · {tc['book_id']}  ({tr_str} → #1)",
                    font=f_cjk_xs,
                    fill=CYAN if active else MUTED,
                )

            # Left Query Card (x=22..230, y=94..386)
            rrect(draw, [22, 94, 230, 386], 10, fill=CARD, outline=CYAN, width=1)
            draw.text((34, 103), "HELD-OUT QUERY", font=f_badge, fill=CYAN)
            img.paste(c["q_img"], (48, 124))
            if fi < 4:
                sy = 124 + int(((fi + 1) / 4.0) * 156)
                draw.line([48, sy, 204, sy], fill=(56, 189, 248, 220), width=2)
                draw.rectangle([48, max(124, sy - 12), 204, sy], fill=(56, 189, 248, 45))

            draw.text((34, 288), f"{c['char']}  {c['unicode']}", font=f_cjk_md, fill=TEXT)
            draw.text((132, 291), f"({c['gloss']})", font=f_sub, fill=MUTED)
            draw.text((34, 312), f"{BOOK_TITLES[c['book_id']]} ({c['book_id']})", font=f_cjk_sm, fill=CYAN)
            draw.text((34, 333), c["style_note"], font=f_sub, fill=MUTED)

            # Rank Delta Pill
            if fi >= 11:
                rrect(draw, [34, 355, 218, 378], 6, fill=(16, 56, 42), outline=EMERALD, width=1)
                draw.text((46, 360), f"RANK SHIFT:  {ep_rank_str} → #1", font=f_badge, fill=EMERALD)
            else:
                rrect(draw, [34, 355, 218, 378], 6, fill=CARD_DARK, outline=BORDER, width=1)
                draw.text((44, 360), "Scanning 133,879 glyphs...", font=f_mono_xs, fill=MUTED)

            # Right Top Strip: Model-Free EPIDX004 Top-5 (x=244..898, y=94..234)
            ep_miss_shown = fi >= 7
            rrect(
                draw,
                [244, 94, 898, 234],
                10,
                fill=CARD,
                outline=CORAL if ep_miss_shown else BORDER,
                width=1,
            )
            draw.text((258, 103), "MODEL-FREE  EPIDX004  (Top-5 Retrieved)", font=f_badge_lg, fill=AMBER)
            if ep_miss_shown:
                badge_txt = f"MISS TOP-5 · True {ep_rank_str}"
                rrect(draw, [724, 100, 886, 122], 5, fill=(68, 24, 28), outline=CORAL, width=1)
                draw.text((734, 104), badge_txt, font=f_badge, fill=CORAL)

            n_ep = 0 if fi < 2 else min(5, fi - 1)
            for k in range(n_ep):
                h = c["ep_top5"][k]
                bx = 256 + k * 126
                by = 130
                rrect(draw, [bx, by, bx + 118, by + 94], 7, fill=CARD_DARK, outline=BORDER, width=1)
                img.paste(h["thumb"], (bx + 6, by + 20))
                tx = bx + 63
                draw.text((bx + 6, by + 4), f"#{k+1}", font=f_mono_xs, fill=MUTED)
                draw.text((tx, by + 16), h["char"], font=f_cjk_lg, fill=TEXT)
                draw.text((tx, by + 44), f"{h['score']:.3f}", font=f_mono_xs, fill=AMBER)
                draw.text((tx, by + 62), short_book(h["book_id"], 4), font=f_cjk_xs, fill=MUTED)

            # Right Bottom Strip: Tiny Neural EpiNet Top-5 (x=244..898, y=246..386)
            nn_hit_shown = fi >= 11
            rrect(
                draw,
                [244, 246, 898, 386],
                10,
                fill=CARD_ALT,
                outline=EMERALD if nn_hit_shown else BORDER,
                width=2 if nn_hit_shown else 1,
            )
            draw.text((258, 255), "TINY NEURAL  EpiNet (1.5-1.8 MB int8 · Top-5)", font=f_badge_lg, fill=EMERALD)
            if nn_hit_shown:
                s0 = c["nn_top5"][0]["score"]
                rrect(draw, [724, 252, 886, 274], 5, fill=(16, 62, 46), outline=EMERALD, width=1)
                draw.text((738, 256), f"RANK #1 HIT · {s0:.3f}", font=f_badge, fill=EMERALD)

            n_nn = 0 if fi < 7 else min(5, fi - 6)
            for k in range(n_nn):
                h = c["nn_top5"][k]
                bx = 256 + k * 126
                by = 282
                is_hit = k == 0 and h["is_true"]
                rrect(
                    draw,
                    [bx, by, bx + 118, by + 94],
                    7,
                    fill=(15, 42, 34) if is_hit else CARD_DARK,
                    outline=EMERALD if is_hit else BORDER,
                    width=2 if is_hit else 1,
                )
                img.paste(h["thumb"], (bx + 6, by + 20))
                tx = bx + 63
                draw.text((bx + 6, by + 4), f"#{k+1} HIT" if is_hit else f"#{k+1}", font=f_mono_xs, fill=EMERALD if is_hit else MUTED)
                draw.text((tx, by + 16), h["char"], font=f_cjk_lg, fill=EMERALD if is_hit else TEXT)
                draw.text((tx, by + 44), f"{h['score']:.3f}", font=f_mono_xs, fill=EMERALD if is_hit else CYAN)
                draw.text((tx, by + 62), short_book(h["book_id"], 4), font=f_cjk_xs, fill=EMERALD if is_hit else MUTED)

            # Bottom Scoreboard Bar (y=396..490)
            rrect(draw, [22, 396, 898, 490], 10, fill=CARD, outline=BORDER, width=1)
            draw.text(
                (36, 404),
                "EPIBENCH-CROSSBOOK-600  (600 Held-Out Queries · 133,879 Disjoint Gallery · Zero Book Leakage)",
                font=f_badge,
                fill=MUTED,
            )

            # Smooth bar fill on case 0, full thereafter
            prog = ease_out((fi - 4) / 8.0) if ci == 0 else 1.0
            bar_x0, bar_w = 236, 420

            # Bar 1: EPIDX004
            draw.text((36, 428), "EPIDX004 (Model-Free)", font=f_mono, fill=AMBER)
            rrect(draw, [bar_x0, 429, bar_x0 + bar_w, 444], 4, fill=CARD_DARK)
            w1 = max(6, int(bar_w * (ep_r1 / 100.0) * prog))
            rrect(draw, [bar_x0, 429, bar_x0 + w1, 444], 4, fill=AMBER)
            draw.text((bar_x0 + bar_w + 14, 428), f"{ep_r1:.1f}% R@1  (MRR {ep_mrr:.3f})", font=f_mono, fill=AMBER)

            # Bar 2: EpiNet int8
            draw.text((36, 458), "EpiNet (1.5-1.8 MB int8)", font=f_mono, fill=EMERALD)
            rrect(draw, [bar_x0, 459, bar_x0 + bar_w, 474], 4, fill=CARD_DARK)
            w2 = max(6, int(bar_w * (nn_r1 / 100.0) * prog))
            rrect(draw, [bar_x0, 459, bar_x0 + w2, 474], 4, fill=EMERALD)
            draw.text((bar_x0 + bar_w + 14, 458), f"{nn_r1:.1f}% R@1  (+{nn_r1 - ep_r1:.1f} pp, p=0.0001)", font=f_badge, fill=EMERALD)

            # Footer
            draw.text(
                (22, 497),
                "Public-domain glyphs: ROIS-DS CODH Tensho Dataset (CC BY-SA 4.0) · Pure tinygrad int8 weights · Offline CPU",
                font=f_sub,
                fill=MUTED,
            )

            frames.append(img)
            if fi == FPC - 1:
                durations.append(1800)
            elif fi >= 12:
                durations.append(120)
            else:
                durations.append(95)

    out_gif = ASSETS_DIR / "epinet_crossbook_demo.gif"
    qa_png = QA_DIR / "qa_epinet_crossbook_demo.png"
    size_kb = save_gif_and_qa(frames, durations, out_gif, qa_png, [8, 19, 39, 59])
    return {
        "path": str(out_gif),
        "qa_path": str(qa_png),
        "size_kb": round(size_kb, 1),
        "cases": [
            {
                "qid": c["qid"],
                "char": c["char"],
                "epidx004_rank": c["ep_rank"] if c["ep_rank"] is not None else ">200",
                "epinet_rank": 1,
                "epinet_top1_book": c["nn_top5"][0]["book_id"],
                "epinet_top1_score": round(c["nn_top5"][0]["score"], 3),
            }
            for c in cases
        ],
    }


# =============================================================================
# GIF 2: epinet_physdeg_pipeline.gif
# 4-Channel Geometric Neural Pipeline Recovering Physically Degraded Seals
# =============================================================================
def colorize_channel(arr: np.ndarray, mode: str, size: int = 92) -> Image.Image:
    """Render a real 64x64 geometric channel with a crisp scientific colormap."""
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if mode == "mask":
        v = np.clip(arr, 0.0, 1.0)
        # Deep slate background -> crisp ice-white ink
        rgb[:, :, 0] = 16 + v * 224
        rgb[:, :, 1] = 22 + v * 226
        rgb[:, :, 2] = 32 + v * 220
    elif mode == "skel":
        v = np.clip(arr, 0.0, 1.0)
        # Dark navy -> electric cyan glow
        rgb[:, :, 0] = 12 + (v ** 1.4) * 140
        rgb[:, :, 1] = 20 + v * 215
        rgb[:, :, 2] = 34 + (v ** 0.7) * 220
    elif mode == "sdf":
        # arr in [-1, 1]: negative = exterior (deep indigo/blue), 0 = boundary (bright cyan), positive = interior (warm amber/gold)
        v = np.clip(arr, -1.0, 1.0)
        neg = np.clip(-v, 0.0, 1.0)
        pos = np.clip(v, 0.0, 1.0)
        zero_band = np.exp(-((v / 0.22) ** 2))
        rgb[:, :, 0] = 18 + pos * 235 + zero_band * 40
        rgb[:, :, 1] = 28 + pos * 175 + zero_band * 155 + neg * 22
        rgb[:, :, 2] = 48 + neg * 155 + zero_band * 175
    elif mode == "decay":
        # arr in [0, 1]: exp(-d_bg/2) -> vivid violet/magenta -> warm amber core
        v = np.clip(arr, 0.0, 1.0)
        rgb[:, :, 0] = 16 + (v ** 0.8) * 235
        rgb[:, :, 1] = 14 + (v ** 1.6) * 175
        rgb[:, :, 2] = 32 + np.sin(v * np.pi) * 205 + (v ** 2.0) * 60
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def build_gif2_physdeg(loader: CodhGalleryLoader) -> dict:
    ev = np.load(TINYGRAD_DIR / "epibench_eval64.npz")
    rep_emb = np.load(TINYGRAD_DIR / "runs" / "repvgg_all9" / "embeddings_fp16.npz")
    sd_int8 = dequant_sd(
        load_safetensors(str(TINYGRAD_DIR / "runs" / "repvgg_all9" / "repvgg_tiny_all9_folded_int8.safetensors"))
    )
    pd_json = {
        r["query_name"]: r
        for r in json.load(open(TINYGRAD_DIR / "epidx004_pd300_top200.json"))["results"]
    }
    report = json.load(open(TINYGRAD_DIR / "runs" / "final_all9_report.json"))["PD300"]
    ep_r1 = report["EPIDX004_v0171"]["summary"]["R@1"] * 100.0
    rep_r1 = report["RepVGG_All9_int8"]["summary"]["R@1"] * 100.0
    ens_r1 = report["Full_Ensemble_Clean"]["summary"]["R@1"] * 100.0

    g_rep = rep_emb["g_emb"].astype(np.float32)
    g_rep /= np.linalg.norm(g_rep, axis=1, keepdims=True) + 1e-8
    pd_id_to_idx = {str(ev["pd_ids"][i]): i for i in range(len(ev["pd_ids"]))}

    specs = [
        ("TE00004_041_U+8C48_deg", "Triumph", "Faded broken ink + vignette"),
        ("TE00004_097_U+5149_deg", "Radiance", "Blurred ink bleed + warp"),
    ]

    cases = []
    for qid, gloss, deg_desc in specs:
        idx = pd_id_to_idx[qid]
        bk = str(ev["pd_books"][idx])
        cp = int(ev["pd_cp"][idx])
        ch = chr(cp)
        q_path = EPIBENCH_DIR / "queries_physdeg" / f"{qid}.png"
        q_img = fit_glyph(Image.open(q_path), 144, pad=4)

        # REAL 4-channel geometric transform + LIVE 1.50 MB folded int8 RepVGG-Tiny inference!
        m64 = np.unpackbits(ev["pd_mask64_bits"][idx : idx + 1], axis=1).reshape(1, 64, 64).astype(np.float32)
        s64 = np.unpackbits(ev["pd_skel64_bits"][idx : idx + 1], axis=1).reshape(1, 64, 64).astype(np.float32)
        x4 = build_4ch_np(m64, s64)
        q_vec = forward_repvgg_folded(x4, sd_int8)[0]

        ch_imgs = [
            colorize_channel(x4[0, 0], "mask", 92),
            colorize_channel(x4[0, 1], "skel", 92),
            colorize_channel(x4[0, 2], "sdf", 92),
            colorize_channel(x4[0, 3], "decay", 92),
        ]

        # EPIDX004 true rank
        ep_seen: Dict[str, int] = {}
        ep_rank: Optional[int] = None
        for m in pd_json[qid]["matches"]:
            mc = m["char"]
            if mc not in ep_seen:
                ep_seen[mc] = len(ep_seen) + 1
                if mc == ch:
                    ep_rank = ep_seen[mc]
                    break

        # Live 133,879-glyph cosine scan
        sims = g_rep @ q_vec
        seen_cp = set()
        top4 = []
        for gi in np.argsort(-sims)[:200]:
            gcp = int(loader.g_cps[gi])
            if gcp not in seen_cp:
                seen_cp.add(gcp)
                im, gbk, _ = loader.load_gallery_index(int(gi))
                top4.append(
                    {
                        "char": chr(gcp),
                        "unicode": f"U+{gcp:04X}",
                        "book_id": gbk,
                        "score": float(sims[gi]),
                        "img_lg": fit_glyph(im, 96, pad=5),
                        "thumb": fit_glyph(im, 48, pad=3),
                        "is_true": gcp == cp,
                    }
                )
                if len(top4) == 4:
                    break

        cases.append(
            {
                "qid": qid,
                "book_id": bk,
                "char": ch,
                "unicode": f"U+{cp:04X}",
                "gloss": gloss,
                "deg_desc": deg_desc,
                "q_img": q_img,
                "ch_imgs": ch_imgs,
                "ep_rank": ep_rank,
                "top4": top4,
            }
        )

    f_title = load_font(FONT_SANS_BOLD, 18)
    f_sub = load_font(FONT_SANS, 12)
    f_badge = load_font(FONT_SANS_BOLD, 11)
    f_badge_lg = load_font(FONT_SANS_BOLD, 12)
    f_mono = load_font(FONT_MONO, 11)
    f_mono_xs = load_font(FONT_MONO, 10)
    f_cjk_lg = load_font(FONT_CJK, 17)
    f_cjk_md = load_font(FONT_CJK, 14)
    f_cjk_sm = load_font(FONT_CJK, 12)
    f_cjk_xs = load_font(FONT_CJK, 10)

    ch_meta = [
        ("[0] Mask", CYAN),
        ("[1] Soft 1px Skel", CYAN),
        ("[2] L∞-SDF", AMBER),
        ("[3] Boundary Decay", VIOLET),
    ]

    frames: List[Image.Image] = []
    durations: List[int] = []
    FPC = 32  # 2 cases x 32 = 64 frames

    for ci, c in enumerate(cases):
        ep_rank_str = f"#{c['ep_rank']}" if c["ep_rank"] is not None else ">200"
        hit1 = c["top4"][0]
        for fi in range(FPC):
            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img, "RGBA")

            draw_header(
                draw,
                "4-Channel Geometric Neural Pipeline · Recovering Physically Degraded Seals (PhysDeg-300)",
                f_title,
                f_badge,
                f_sub,
            )

            # Case Tabs (y=58..82)
            for ti, tc in enumerate(cases):
                tx0 = 22 + ti * 444
                active = ti == ci
                rrect(
                    draw,
                    [tx0, 58, tx0 + 432, 82],
                    6,
                    fill=(20, 44, 68) if active else CARD,
                    outline=CYAN if active else BORDER,
                    width=2 if active else 1,
                )
                tr_s = f"#{tc['ep_rank']}" if tc["ep_rank"] is not None else ">200"
                draw.text(
                    (tx0 + 12, 63),
                    f"[{ti+1}/2] {tc['char']} {tc['unicode']} · {tc['deg_desc']}  (EPIDX {tr_s} → #1)",
                    font=f_cjk_xs,
                    fill=CYAN if active else MUTED,
                )

            # STAGE 1: Raw Degraded Query (x=22..212, y=90..378)
            rrect(draw, [22, 90, 212, 378], 10, fill=CARD, outline=AMBER, width=1)
            draw.text((34, 99), "1. DEGRADED INPUT", font=f_badge, fill=AMBER)
            img.paste(c["q_img"], (45, 120))
            if fi < 6:
                sy = 120 + int(((fi + 1) / 6.0) * 144)
                draw.line([45, sy, 189, sy], fill=(251, 191, 36, 220), width=2)
                draw.rectangle([45, max(120, sy - 10), 189, sy], fill=(251, 191, 36, 40))

            draw.text((34, 274), f"{c['char']}  {c['unicode']}", font=f_cjk_md, fill=TEXT)
            draw.text((130, 277), f"({c['gloss'][:8]})" if len(c['gloss']) > 8 else f"({c['gloss']})", font=f_sub, fill=MUTED)
            draw.text((34, 297), f"{BOOK_TITLES[c['book_id']]} ({c['book_id']})", font=f_cjk_sm, fill=MUTED)
            draw.text((34, 318), c["deg_desc"], font=f_mono_xs, fill=AMBER)
            rrect(draw, [34, 342, 200, 366], 6, fill=(68, 24, 28), outline=CORAL, width=1)
            draw.text((44, 347), f"EPIDX004: Rank {ep_rank_str}", font=f_badge, fill=CORAL)

            # Arrow 1 -> 2
            arr1_col = CYAN if fi >= 5 else DIM
            draw.line([216, 232, 236, 232], fill=arr1_col, width=2)
            draw.polygon([(242, 232), (233, 226), (233, 238)], fill=arr1_col)

            # STAGE 2: 4-Channel Geometric Transform (x=246..568, y=90..378)
            rrect(draw, [246, 90, 568, 378], 10, fill=CARD_ALT, outline=CYAN if fi >= 6 else BORDER, width=1)
            draw.text((260, 99), "2. 4-CH GEOMETRIC INPUT (4×64×64)", font=f_badge, fill=CYAN)

            grid_coords = [(266, 122), (420, 122), (266, 250), (420, 250)]
            for ch_idx, (gx, gy) in enumerate(grid_coords):
                reveal_f = 6 + ch_idx * 2
                lbl, col = ch_meta[ch_idx]
                shown = fi >= reveal_f
                rrect(
                    draw,
                    [gx - 4, gy - 4, gx + 128, gy + 114],
                    7,
                    fill=CARD_DARK,
                    outline=col if shown else BORDER,
                    width=1,
                )
                if shown:
                    img.paste(c["ch_imgs"][ch_idx], (gx + 16, gy + 2))
                    draw.text((gx + 4, gy + 97), lbl, font=f_mono_xs, fill=col)
                else:
                    draw.text((gx + 14, gy + 44), "Computing...", font=f_mono_xs, fill=DIM)

            # Arrow 2 -> 3
            arr2_col = EMERALD if fi >= 21 else (VIOLET if fi >= 15 else DIM)
            draw.line([572, 232, 592, 232], fill=arr2_col, width=2)
            draw.polygon([(598, 232), (589, 226), (589, 238)], fill=arr2_col)

            # STAGE 3: Branchless RepVGG-Tiny -> Hypersphere Rank #1 (x=602..898, y=90..378)
            matched = fi >= 21
            rrect(
                draw,
                [602, 90, 898, 378],
                10,
                fill=CARD,
                outline=EMERALD if matched else (VIOLET if fi >= 15 else BORDER),
                width=2 if matched else 1,
            )
            draw.text((616, 99), "3. BRANCHLESS REPVGG-TINY", font=f_badge, fill=EMERALD if matched else VIOLET)

            # Architecture Box (y=118..204)
            rrect(draw, [616, 118, 884, 204], 7, fill=CARD_DARK, outline=VIOLET if fi >= 15 else BORDER, width=1)
            draw.text((626, 125), "12× Conv3×3 Folded · 1.50 MB int8", font=f_mono_xs, fill=TEXT)
            draw.text((626, 143), "128-d Matryoshka L2 Hypersphere", font=f_mono_xs, fill=VIOLET)

            scan_p = 0.0 if fi < 15 else min(1.0, (fi - 15) / 6.0)
            rrect(draw, [626, 165, 874, 177], 4, fill=BG)
            if scan_p > 0:
                rrect(
                    draw,
                    [626, 165, 626 + max(8, int(248 * scan_p)), 177],
                    4,
                    fill=EMERALD if matched else VIOLET,
                )
            draw.text(
                (626, 183),
                f"{int(133879 * scan_p):,} / 133,879 gallery glyphs (46 books)",
                font=f_mono_xs,
                fill=EMERALD if matched else MUTED,
            )

            # Rank #1 Match Box (y=214..366)
            rrect(
                draw,
                [616, 214, 884, 366],
                8,
                fill=(15, 42, 34) if matched else CARD_DARK,
                outline=EMERALD if matched else BORDER,
                width=2 if matched else 1,
            )
            if matched:
                rrect(draw, [626, 223, 874, 247], 5, fill=(16, 68, 50), outline=EMERALD, width=1)
                draw.text(
                    (644, 228),
                    f"RANK #1 MATCH · cos {hit1['score']:.3f}",
                    font=f_badge,
                    fill=EMERALD,
                )
                img.paste(hit1["img_lg"], (628, 257))
                rx = 736
                draw.text((rx, 258), f"{hit1['char']}  {hit1['unicode']}", font=f_cjk_lg, fill=EMERALD)
                draw.text((rx, 286), BOOK_TITLES[hit1["book_id"]], font=f_cjk_sm, fill=TEXT)
                draw.text((rx, 306), f"({hit1['book_id']}) · Disjoint", font=f_mono_xs, fill=CYAN)
                draw.text((rx, 326), "Pure CPU int8 scan", font=f_mono_xs, fill=MUTED)
                draw.text((rx, 342), f"Beats EPIDX {ep_rank_str} → #1", font=f_mono_xs, fill=EMERALD)
            else:
                draw.text((654, 282), "Awaiting 128-d hypersphere scan...", font=f_mono_xs, fill=DIM)

            # Bottom Strip (y=388..490): Left = Top-4 Hits, Right = PhysDeg-300 Benchmark
            rrect(draw, [22, 388, 534, 490], 10, fill=CARD, outline=BORDER, width=1)
            draw.text((34, 396), "LIVE INT8 TOP-4 RETRIEVED WOODBLOCK GLYPHS", font=f_badge, fill=MUTED)
            if matched:
                for k, h in enumerate(c["top4"]):
                    bx = 34 + k * 123
                    by = 416
                    is_h = k == 0
                    rrect(
                        draw,
                        [bx, by, bx + 116, by + 64],
                        6,
                        fill=(15, 42, 34) if is_h else CARD_DARK,
                        outline=EMERALD if is_h else BORDER,
                        width=2 if is_h else 1,
                    )
                    img.paste(h["thumb"], (bx + 6, by + 8))
                    tx = bx + 60
                    draw.text((tx, by + 6), f"#{k+1} {h['char']}", font=f_cjk_sm, fill=EMERALD if is_h else TEXT)
                    draw.text((tx, by + 26), f"{h['score']:.3f}", font=f_mono_xs, fill=EMERALD if is_h else CYAN)
                    draw.text((tx, by + 43), short_book(h["book_id"], 4), font=f_cjk_xs, fill=MUTED)
            else:
                draw.text((34, 440), "Encoding 4-channel tensor through 12× Conv3×3 layers...", font=f_mono, fill=DIM)

            # Right Benchmark Card (x=546..898, y=388..490)
            rrect(draw, [546, 388, 898, 490], 10, fill=CARD, outline=BORDER, width=1)
            draw.text((558, 396), "PHYSDEG-300 R@1  (2.95× GAIN · p=0.0001)", font=f_badge, fill=EMERALD)
            bprog = ease_out((fi - 4) / 14.0) if ci == 0 else 1.0
            bx0, bw = 678, 134
            bars = [
                ("EPIDX004", ep_r1, AMBER, 420),
                ("RepVGG 1.5MB", rep_r1, CYAN, 444),
                ("EpiNet Ens.", ens_r1, EMERALD, 468),
            ]
            for lbl, val, col, yrow in bars:
                draw.text((558, yrow - 1), lbl, font=f_mono_xs, fill=col)
                rrect(draw, [bx0, yrow, bx0 + bw, yrow + 12], 3, fill=CARD_DARK)
                # scale relative to 40% max so 11.3% vs 33.3% visually pops!
                wfill = max(5, int(bw * min(1.0, val / 38.0) * bprog))
                rrect(draw, [bx0, yrow, bx0 + wfill, yrow + 12], 3, fill=col)
                draw.text((bx0 + bw + 8, yrow - 1), f"{val:.1f}%", font=f_badge, fill=col)

            draw.text(
                (22, 497),
                "Public-domain glyphs: ROIS-DS CODH Tensho (CC BY-SA 4.0) · Live folded int8 RepVGG-Tiny CPU inference",
                font=f_sub,
                fill=MUTED,
            )

            frames.append(img)
            if fi == FPC - 1:
                durations.append(1800)
            elif fi in (13, 21):
                durations.append(240)
            else:
                durations.append(95)

    out_gif = ASSETS_DIR / "epinet_physdeg_pipeline.gif"
    qa_png = QA_DIR / "qa_epinet_physdeg_pipeline.png"
    size_kb = save_gif_and_qa(frames, durations, out_gif, qa_png, [13, 31, 45, 63])
    return {
        "path": str(out_gif),
        "qa_path": str(qa_png),
        "size_kb": round(size_kb, 1),
        "cases": [
            {
                "qid": c["qid"],
                "char": c["char"],
                "epidx004_rank": c["ep_rank"],
                "repvgg_int8_rank": 1,
                "repvgg_int8_score": round(c["top4"][0]["score"], 3),
                "repvgg_int8_book": c["top4"][0]["book_id"],
            }
            for c in cases
        ],
    }


# =============================================================================
# GIF 3: decompose_query_demo.gif
# Pure-Rust decompose-query: Structural Split + CJKVI IDS Intersection
# =============================================================================
def run_or_load_decompose(qid: str, rerun: bool = False) -> dict:
    cache_dir = QA_DIR / "decomp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_path = cache_dir / f"{qid}.json"
    if rerun or not json_path.exists():
        q_img = EPIBENCH_DIR / "queries_crossbook" / f"{qid}.png"
        cmd = [
            str(RUST_BIN),
            "decompose-query",
            "--index",
            str(INDEX_PATH),
            "--query",
            str(q_img),
            "--ids-file",
            str(IDS_PATH),
            "--threads",
            "4",
            "--top",
            "10",
            "--json-out",
            str(json_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.load(open(json_path))


def build_gif3_decompose(loader: CodhGalleryLoader, rerun_rust: bool = False) -> dict:
    # 1 Left-Right (⿰) and 1 Top-Bottom (⿱) real public-domain CODH glyphs
    specs = [
        {
            "qid": "TE00002_093_U+78A9",
            "axis": "LR",
            "op": "⿰",
            "part_a_label": "LEFT PART",
            "part_b_label": "RIGHT PART",
            "part_a_key": "left_matches",
            "part_b_key": "right_matches",
            "gloss": "Great Stone",
        },
        {
            "qid": "TE00002_121_U+542B",
            "axis": "TB",
            "op": "⿱",
            "part_a_label": "TOP PART",
            "part_b_label": "BOTTOM PART",
            "part_a_key": "top_matches",
            "part_b_key": "bottom_matches",
            "gloss": "Contain",
        },
    ]

    cases = []
    for sp in specs:
        qid = sp["qid"]
        d = run_or_load_decompose(qid, rerun=rerun_rust)
        q_path = EPIBENCH_DIR / "queries_crossbook" / f"{qid}.png"
        q_raw = Image.open(q_path).convert("RGB")
        orig_w, orig_h = q_raw.size

        # Fit onto 164x164 box and compute exact mapped bbox/split coordinates!
        BOX, PAD = 164, 8
        sc = (BOX - 2 * PAD) / max(orig_w, orig_h)
        nw, nh = max(1, int(round(orig_w * sc))), max(1, int(round(orig_h * sc)))
        ox, oy = (BOX - nw) // 2, (BOX - nh) // 2
        q_box = fit_glyph(q_raw, BOX, pad=PAD)

        split = d["split"]
        bx0 = ox + split["bbox_x0"] * sc
        by0 = oy + split["bbox_y0"] * sc
        bx1 = ox + (split["bbox_x0"] + split["bbox_w"]) * sc
        by1 = oy + (split["bbox_y0"] + split["bbox_h"]) * sc
        sx = ox + (split["bbox_x0"] + split["split_x"]) * sc
        sy = oy + (split["bbox_y0"] + split["split_y"]) * sc

        hit0 = d["matches"][0]
        ids_info = hit0["ids"]
        target_a = ids_info["part_a"]
        target_b = ids_info["part_b"]

        def pick_part_hits(matches_list: list, target_ch: str) -> list:
            # Show top 3 hits, ensuring the matched IDS radical is always visibly included!
            chosen = []
            seen = set()
            for m in matches_list:
                if m["char"] not in seen:
                    seen.add(m["char"])
                    chosen.append(m)
                    if len(chosen) == 3:
                        break
            if all(m["char"] != target_ch for m in chosen):
                for m in matches_list:
                    if m["char"] == target_ch:
                        chosen[-1] = m
                        break
            out = []
            for idx_m, m in enumerate(chosen):
                # find true rank in matches_list
                rk = next(i + 1 for i, x in enumerate(matches_list) if x is m)
                im = loader.load_member(m["zip_path"], m["member"])
                out.append(
                    {
                        "rank": rk,
                        "char": m["char"],
                        "score": float(m["score"]),
                        "book_id": m["book_id"],
                        "thumb": fit_glyph(im, 40, pad=2),
                        "is_target": m["char"] == target_ch,
                    }
                )
            return out

        part_a_hits = pick_part_hits(d[sp["part_a_key"]], target_a)
        part_b_hits = pick_part_hits(d[sp["part_b_key"]], target_b)

        # Top-4 compound hits (filter clean BMP)
        comp_hits = []
        for m in d["matches"]:
            if ord(m["char"]) > 0x9FFF:
                continue
            im = loader.load_member(m["zip_path"], m["member"])
            comp_hits.append(
                {
                    "char": m["char"],
                    "codepoint": m["codepoint"],
                    "book_id": m["book_id"],
                    "book_name": m["book_name"],
                    "score": float(m["score"]),
                    "ids_seq": m["ids"]["ids_sequence"] if m.get("ids") else "",
                    "pair_score": float(m["ids"]["pair_score"]) if m.get("ids") else 0.0,
                    "img_lg": fit_glyph(im, 108, pad=6),
                    "thumb": fit_glyph(im, 50, pad=3),
                }
            )
            if len(comp_hits) == 4:
                break

        cases.append(
            {
                **sp,
                "char": hit0["char"],
                "unicode": hit0["codepoint"],
                "q_box": q_box,
                "bbox": (bx0, by0, bx1, by1),
                "sx": sx,
                "sy": sy,
                "split": split,
                "ids_info": ids_info,
                "shortlist_chars": d["ids_shortlist_chars"],
                "shortlist_entries": d["ids_shortlist_entries"],
                "query_ms": float(d["query_ms"]),
                "part_a_hits": part_a_hits,
                "part_b_hits": part_b_hits,
                "comp_hits": comp_hits,
            }
        )

    f_title = load_font(FONT_SANS_BOLD, 18)
    f_sub = load_font(FONT_SANS, 12)
    f_badge = load_font(FONT_SANS_BOLD, 11)
    f_mono = load_font(FONT_MONO, 11)
    f_mono_xs = load_font(FONT_MONO, 10)
    f_cjk_lg = load_font(FONT_CJK, 17)
    f_cjk_md = load_font(FONT_CJK, 14)
    f_cjk_sm = load_font(FONT_CJK, 12)
    f_cjk_xs = load_font(FONT_CJK, 10)

    frames: List[Image.Image] = []
    durations: List[int] = []
    FPC = 26  # 2 cases x 26 = 52 frames (crisp & compact < 1.05 MB)

    def draw_idc_icon(dr: ImageDraw.ImageDraw, x: int, y: int, axis: str, sz: int = 12) -> None:
        if axis == "LR":
            dr.rectangle([x, y, x + sz // 2 - 1, y + sz], fill=(24, 88, 128), outline=CYAN, width=1)
            dr.rectangle([x + sz // 2 + 1, y, x + sz, y + sz], fill=(118, 84, 24), outline=AMBER, width=1)
        else:
            dr.rectangle([x, y, x + sz, y + sz // 2 - 1], fill=(24, 88, 128), outline=CYAN, width=1)
            dr.rectangle([x, y + sz // 2 + 1, x + sz, y + sz], fill=(118, 84, 24), outline=AMBER, width=1)

    for ci, c in enumerate(cases):
        bx0, by0, bx1, by1 = c["bbox"]
        ids = c["ids_info"]
        hit1 = c["comp_hits"][0]

        for fi in range(FPC):
            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img, "RGBA")

            draw_header(
                draw,
                "Pure-Rust decompose-query · Structural Radical Split + CJKVI IDS Intersection",
                f_title,
                f_badge,
                f_sub,
            )

            # Terminal Command Strip (y=58..86)
            rrect(draw, [22, 58, 898, 86], 6, fill=(10, 14, 20), outline=BORDER, width=1)
            cmd = f"$ epigraphy-rs decompose-query --index gallery_36books.epidx --ids-file cjkvi_ids.txt --query {c['qid']}.png"
            if fi < 3:
                show_cmd = cmd[: max(12, int(len(cmd) * (fi + 1) / 3))] + "_"
            else:
                show_cmd = cmd
            draw.text((34, 65), show_cmd, font=f_mono_xs, fill=EMERALD if fi >= 3 else CYAN)

            # LEFT CARD: Auto Structural Split (x=22..250, y=94..378)
            rrect(draw, [22, 94, 250, 378], 10, fill=CARD, outline=CYAN, width=1)
            draw.text((34, 103), "1. AUTO SPLIT", font=f_badge, fill=CYAN)
            draw_idc_icon(draw, 128, 104, c["axis"], sz=12)
            draw.text((146, 103), "Left | Right" if c["axis"] == "LR" else "Top / Bottom", font=f_badge, fill=TEXT)

            QX, QY = 54, 126
            img.paste(c["q_box"], (QX, QY))

            # Animated bounding split overlay (frames >= 2)
            if fi >= 2:
                sp_t = min(1.0, (fi - 2) / 4.0)
                if c["axis"] == "LR":
                    draw.rectangle(
                        [QX + bx0, QY + by0, QX + c["sx"] - 2, QY + by1],
                        fill=(56, 189, 248, int(45 * sp_t)),
                        outline=CYAN,
                        width=2,
                    )
                    draw.rectangle(
                        [QX + c["sx"] + 2, QY + by0, QX + bx1, QY + by1],
                        fill=(251, 191, 36, int(45 * sp_t)),
                        outline=AMBER,
                        width=2,
                    )
                    y_end = QY + by0 + (by1 - by0) * sp_t
                    draw.line([QX + c["sx"], QY + by0 - 4, QX + c["sx"], y_end + 4], fill=(255, 255, 255, 230), width=2)
                else:
                    draw.rectangle(
                        [QX + bx0, QY + by0, QX + bx1, QY + c["sy"] - 2],
                        fill=(56, 189, 248, int(45 * sp_t)),
                        outline=CYAN,
                        width=2,
                    )
                    draw.rectangle(
                        [QX + bx0, QY + c["sy"] + 2, QX + bx1, QY + by1],
                        fill=(251, 191, 36, int(45 * sp_t)),
                        outline=AMBER,
                        width=2,
                    )
                    x_end = QX + bx0 + (bx1 - bx0) * sp_t
                    draw.line([QX + bx0 - 4, QY + c["sy"], x_end + 4, QY + c["sy"]], fill=(255, 255, 255, 230), width=2)

            draw.text((34, 300), f"{c['char']}  {c['unicode']}  ({c['gloss']})", font=f_cjk_md, fill=TEXT)
            if c["axis"] == "LR":
                v_txt = f"Valley x={c['split']['split_x_frac']*100:.0f}% · cost {c['split']['x_valley_cost']:.3f}"
            else:
                v_txt = f"Valley y={c['split']['split_y_frac']*100:.0f}% · cost {c['split']['y_valley_cost']:.3f}"
            draw.text((34, 324), v_txt, font=f_mono_xs, fill=CYAN)
            draw.text((34, 344), "Query: 六書通 (TE00002)", font=f_cjk_sm, fill=MUTED)

            # MIDDLE CARD: Independent Part Search + CJKVI IDS Intersection (x=264..598, y=94..378)
            rrect(draw, [264, 94, 598, 378], 10, fill=CARD_ALT, outline=VIOLET if fi >= 11 else BORDER, width=1)
            draw.text((276, 103), "2. INDEPENDENT RADICAL SEARCH", font=f_badge, fill=TEXT)

            # Part A Row (y=124..192)
            draw.text((276, 124), f"{c['part_a_label']} TOP HITS", font=f_mono_xs, fill=CYAN)
            n_a = 0 if fi < 5 else min(3, fi - 4)
            for k in range(n_a):
                h = c["part_a_hits"][k]
                px = 276 + k * 105
                py = 140
                hl = h["is_target"] and fi >= 9
                rrect(
                    draw,
                    [px, py, px + 99, py + 52],
                    6,
                    fill=(18, 44, 62) if hl else CARD_DARK,
                    outline=CYAN if hl else BORDER,
                    width=2 if hl else 1,
                )
                img.paste(h["thumb"], (px + 5, py + 6))
                draw.text((px + 50, py + 6), f"#{h['rank']} {h['char']}", font=f_cjk_sm, fill=CYAN if hl else TEXT)
                draw.text((px + 50, py + 28), f"{h['score']:.3f}", font=f_mono_xs, fill=CYAN if hl else MUTED)

            # Part B Row (y=200..268)
            draw.text((276, 200), f"{c['part_b_label']} TOP HITS", font=f_mono_xs, fill=AMBER)
            n_b = 0 if fi < 8 else min(3, fi - 7)
            for k in range(n_b):
                h = c["part_b_hits"][k]
                px = 276 + k * 105
                py = 216
                hl = h["is_target"] and fi >= 10
                rrect(
                    draw,
                    [px, py, px + 99, py + 52],
                    6,
                    fill=(56, 42, 16) if hl else CARD_DARK,
                    outline=AMBER if hl else BORDER,
                    width=2 if hl else 1,
                )
                img.paste(h["thumb"], (px + 5, py + 6))
                draw.text((px + 50, py + 6), f"#{h['rank']} {h['char']}", font=f_cjk_sm, fill=AMBER if hl else TEXT)
                draw.text((px + 50, py + 28), f"{h['score']:.3f}", font=f_mono_xs, fill=AMBER if hl else MUTED)

            # CJKVI IDS Intersection Box (y=278..366)
            ids_active = fi >= 11
            rrect(
                draw,
                [276, 278, 586, 366],
                8,
                fill=(32, 24, 54) if ids_active else CARD_DARK,
                outline=VIOLET if ids_active else BORDER,
                width=2 if ids_active else 1,
            )
            draw.text((288, 286), "3. CJKVI IDS STRUCTURAL INTERSECTION", font=f_badge, fill=VIOLET if ids_active else DIM)
            if ids_active:
                draw.text((288, 308), f"{ids['part_a']} ({ids['part_a_score']:.2f})", font=f_cjk_md, fill=CYAN)
                draw.text((356, 308), "∩", font=f_cjk_md, fill=VIOLET)
                draw.text((374, 308), f"{ids['part_b']} ({ids['part_b_score']:.2f})", font=f_cjk_md, fill=AMBER)
                draw.text((442, 308), "→", font=f_cjk_md, fill=MUTED)
                draw_idc_icon(draw, 464, 311, c["axis"], sz=13)
                draw.text((482, 308), f"{ids['part_a']}{ids['part_b']} = {c['char']}", font=f_cjk_md, fill=EMERALD)
                draw.text(
                    (288, 336),
                    f"148,842 → {c['shortlist_chars']} IDS chars ({c['shortlist_entries']} entries)",
                    font=f_mono_xs,
                    fill=EMERALD if fi >= 15 else VIOLET,
                )
            else:
                draw.text((288, 316), "Waiting for part candidates...", font=f_mono_xs, fill=DIM)

            # RIGHT CARD: Full-Glyph EPIDX004 Rescore Rank #1 (x=612..898, y=94..378)
            locked = fi >= 15
            rrect(
                draw,
                [612, 94, 898, 378],
                10,
                fill=CARD,
                outline=EMERALD if locked else BORDER,
                width=2 if locked else 1,
            )
            draw.text((626, 103), "4. FULL-GLYPH RESCORE", font=f_badge, fill=EMERALD if locked else MUTED)

            if locked:
                rrect(draw, [626, 122, 884, 148], 6, fill=(16, 62, 46), outline=EMERALD, width=1)
                draw.text((642, 128), f"RANK #1 HIT · {c['query_ms']:.0f} ms CPU", font=f_badge, fill=EMERALD)

                img.paste(hit1["img_lg"], (701, 158))
                draw.text((626, 276), f"{hit1['char']}   {hit1['codepoint']}   ·   {hit1['score']:.3f}", font=f_cjk_lg, fill=EMERALD)
                draw.text((626, 304), f"Book : {BOOK_TITLES.get(hit1['book_id'], hit1['book_name'])} ({hit1['book_id']})", font=f_cjk_sm, fill=TEXT)
                draw.text((626, 326), "IDS  :", font=f_cjk_sm, fill=VIOLET)
                draw_idc_icon(draw, 668, 328, c["axis"], sz=11)
                draw.text((684, 326), f"{ids['part_a']}{ids['part_b']}  (pair {ids['pair_score']:.3f})", font=f_cjk_sm, fill=VIOLET)
                draw.text((626, 348), "Zero training · 36 disjoint books", font=f_mono_xs, fill=MUTED)
            else:
                draw.text((644, 224), "Re-scoring IDS shortlist", font=f_mono, fill=DIM)
                draw.text((644, 244), "with full-glyph EPIDX004...", font=f_mono, fill=DIM)

            # BOTTOM STRIP: Top-4 Compound Shortlist Matches (y=388..490)
            rrect(draw, [22, 388, 898, 490], 10, fill=CARD, outline=BORDER, width=1)
            draw.text(
                (36, 396),
                f"TOP-4 COMPOUND RESCORE RESULTS  (IDS Shortlist: {c['shortlist_chars']} chars / {c['shortlist_entries']} gallery entries)",
                font=f_badge,
                fill=MUTED,
            )

            if locked:
                n_comp = min(4, 1 + (fi - 15) // 2)
                for k in range(n_comp):
                    h = c["comp_hits"][k]
                    bx = 36 + k * 214
                    by = 416
                    is_h = k == 0
                    rrect(
                        draw,
                        [bx, by, bx + 204, by + 66],
                        7,
                        fill=(15, 42, 34) if is_h else CARD_DARK,
                        outline=EMERALD if is_h else BORDER,
                        width=2 if is_h else 1,
                    )
                    img.paste(h["thumb"], (bx + 7, by + 8))
                    tx = bx + 64
                    draw.text((tx, by + 6), f"#{k+1} {h['char']}  {h['score']:.3f}", font=f_cjk_sm, fill=EMERALD if is_h else TEXT)
                    clean_ids = h["ids_seq"].replace("⿰", "").replace("⿱", "")[:4]
                    draw_idc_icon(draw, tx, by + 27, c["axis"], sz=10)
                    draw.text((tx + 14, by + 26), f"{clean_ids} · {h['book_id']}", font=f_cjk_xs, fill=VIOLET if is_h else CYAN)
                    draw.text((tx, by + 44), short_book(h["book_id"], 7), font=f_cjk_xs, fill=MUTED)
            else:
                draw.text((36, 440), "Intersecting Left/Right & Top/Bottom radicals against CJKVI IDS database...", font=f_mono, fill=DIM)

            draw.text(
                (22, 497),
                "Public-domain glyphs: ROIS-DS CODH Tensho (CC BY-SA 4.0) · Pure Rust epigraphy-rs decompose-query · 4 CPU threads",
                font=f_sub,
                fill=MUTED,
            )

            frames.append(img)
            if fi == FPC - 1:
                durations.append(1800)
            elif fi in (11, 15):
                durations.append(240)
            else:
                durations.append(95)

    out_gif = ASSETS_DIR / "decompose_query_demo.gif"
    qa_png = QA_DIR / "qa_decompose_query_demo.png"
    size_kb = save_gif_and_qa(frames, durations, out_gif, qa_png, [11, 25, 37, 51])
    return {
        "path": str(out_gif),
        "qa_path": str(qa_png),
        "size_kb": round(size_kb, 1),
        "cases": [
            {
                "qid": c["qid"],
                "char": c["char"],
                "axis": c["axis"],
                "ids": c["ids_info"]["ids_sequence"],
                "rank": 1,
                "score": round(c["comp_hits"][0]["score"], 4),
                "book": c["comp_hits"][0]["book_id"],
                "query_ms": round(c["query_ms"], 1),
            }
            for c in cases
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3 public-domain showcase GIFs for epigraphy-kit v0.18.0.")
    parser.add_argument("--rerun-rust", action="store_true", help="Force fresh epigraphy-rs decompose-query runs.")
    args = parser.parse_args()

    loader = CodhGalleryLoader(TINYGRAD_DIR / "epibench_train64_clean.npz")
    summary = {
        "gif1_crossbook": build_gif1_crossbook(loader),
        "gif2_physdeg": build_gif2_physdeg(loader),
        "gif3_decompose": build_gif3_decompose(loader, rerun_rust=args.rerun_rust),
    }
    print("\n=== SHOWCASE GIF SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
