#!/usr/bin/env python3
"""Generate v0.20.0 GitHub-Dark showcase GIFs for outside users (100% public-domain data).

STRICTLY 100% PUBLIC-DOMAIN DATA:
- ROIS-DS CODH Tensho Dataset (CC BY-SA 4.0) via EpiBench-CrossBook-600 held-out queries
- Exact verified benchmark numbers from v020_3model_eval.json, v2_followup_analysis.json,
  v2_morph_tta_ablation.json, and docs/BENCHMARKS.md.

Outputs (under docs/assets/):
  1. epinet_v020_architecture.gif -- Animated EpiFourierIDSLoop (1.41 MB int8) walkthrough
  2. epinet_v020_benchmark.gif    -- Animated v0.16->v0.20 progression + 5-ep tournament
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
sys.path.insert(0, str(REPO_ROOT / "training"))

# Palette matches existing GitHub-Dark showcase GIFs
W, H = 920, 520
BG = (13, 17, 23)
HEADER_BG = (18, 24, 33)
CARD = (22, 27, 34)
CARD_ALT = (28, 35, 46)
CARD_DARK = (15, 20, 27)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
DIM = (92, 102, 114)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
VIOLET = (167, 139, 250)
CORAL = (248, 113, 113)

FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"
FONT_CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_SANS_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


F_TITLE = _font(FONT_SANS_BOLD, 19)
F_SUB = _font(FONT_MONO, 11)
F_H2 = _font(FONT_SANS_BOLD, 14)
F_H3 = _font(FONT_SANS_BOLD, 12)
F_BODY = _font(FONT_SANS, 12)
F_BODY_B = _font(FONT_SANS_BOLD, 12)
F_MONO = _font(FONT_MONO, 11)
F_MONO_S = _font(FONT_MONO, 10)
F_MONO_L = _font(FONT_MONO, 15)
F_BIG = _font(FONT_SANS_BOLD, 24)
F_CJK = _font(FONT_CJK, 22)
F_CJK_S = _font(FONT_CJK, 13)


def unpack_64x64(bits: np.ndarray) -> np.ndarray:
    return np.unpackbits(bits.astype(np.uint8)).reshape(64, 64).astype(np.float32)


def compute_6ch_np(mask: np.ndarray, skel: np.ndarray) -> np.ndarray:
    """Pure-NumPy mirror of build_6ch_geometric_input (mask, soft_skel, sdf, decay, grad, topo)."""
    from scipy.ndimage import distance_transform_edt, uniform_filter

    m = (mask > 0.35).astype(np.float32)
    s = (skel > 0.35).astype(np.float32)

    # Soft skeleton smoothing
    k_max = np.zeros_like(s)
    pad = np.pad(s, 1, mode="constant")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            k_max = np.maximum(k_max, pad[1 + dy : 65 + dy, 1 + dx : 65 + dx])
    k_avg = uniform_filter(s, size=3, mode="constant")
    soft_skel = np.clip(0.55 * s + 0.30 * k_max + 0.15 * k_avg, 0.0, 1.0)

    # Bounded SDF & boundary decay
    d_fg = distance_transform_edt(m > 0.5)
    d_bg = distance_transform_edt(m <= 0.5)
    sdf = np.tanh((d_fg - d_bg) / 2.5).astype(np.float32)
    decay = np.exp(-d_bg / 2.0).astype(np.float32)

    # Sobel gradient magnitude (ch 5)
    pm = np.pad(m, 1, mode="edge")
    gx = (
        (pm[:-2, 2:] + 2 * pm[1:-1, 2:] + pm[2:, 2:])
        - (pm[:-2, :-2] + 2 * pm[1:-1, :-2] + pm[2:, :-2])
    )
    gy = (
        (pm[2:, :-2] + 2 * pm[2:, 1:-1] + pm[2:, 2:])
        - (pm[:-2, :-2] + 2 * pm[:-2, 1:-1] + pm[:-2, 2:])
    )
    grad = np.sqrt(gx * gx + gy * gy)
    grad = (grad / (float(grad.max()) + 1e-6)).astype(np.float32)

    # Skeleton topology map: endpoints (deg=1) & junctions (deg>=3) (ch 6)
    ps = np.pad(s, 1, mode="constant")
    nb = np.zeros_like(s)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb += ps[1 + dy : 65 + dy, 1 + dx : 65 + dx]
    topo = np.zeros_like(s)
    topo[(s > 0.5) & (nb <= 1.5)] = 0.65  # endpoints
    topo[(s > 0.5) & (nb >= 2.5)] = 1.00  # junctions
    # Dilate slightly for display clarity while keeping math honest
    pt = np.pad(topo, 1, mode="constant")
    topo_disp = topo.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            topo_disp = np.maximum(topo_disp, 0.7 * pt[1 + dy : 65 + dy, 1 + dx : 65 + dx])

    return np.stack([m, soft_skel, sdf, decay, grad, topo_disp], axis=0)


def haar_dwt_2d(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthonormal 2x2 Haar DWT on a (64,64) image."""
    a = img[0::2, 0::2]
    b = img[0::2, 1::2]
    c = img[1::2, 0::2]
    d = img[1::2, 1::2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a + b - c - d)  # horizontal edges
    hl = 0.5 * (a - b + c - d)  # vertical edges
    hh = 0.5 * (a - b - c + d)  # diagonal / noise
    return ll, lh, hl, hh


def colorize(arr: np.ndarray, mode: str, size: int) -> Image.Image:
    """Colorize a 2D normalized float array into a crisp RGB PIL Image."""
    x = arr.astype(np.float32)
    rgb = np.zeros((x.shape[0], x.shape[1], 3), dtype=np.float32)
    if mode == "mask":
        v = np.clip(x, 0.0, 1.0)
        rgb[..., 0] = 16 + 214 * v
        rgb[..., 1] = 22 + 215 * v
        rgb[..., 2] = 30 + 213 * v
    elif mode == "skel":
        v = np.clip(x, 0.0, 1.0)
        rgb[..., 0] = 15 + 41 * v
        rgb[..., 1] = 20 + 169 * v
        rgb[..., 2] = 27 + 221 * v
    elif mode == "sdf":
        pos = np.clip(x, 0.0, 1.0)
        neg = np.clip(-x, 0.0, 1.0)
        rgb[..., 0] = 20 + 231 * pos + 35 * neg
        rgb[..., 1] = 24 + 167 * pos + 80 * neg
        rgb[..., 2] = 34 + 12 * pos + 190 * neg
    elif mode == "decay":
        v = np.clip(x, 0.0, 1.0)
        rgb[..., 0] = 15 + 37 * v
        rgb[..., 1] = 20 + 191 * v
        rgb[..., 2] = 27 + 126 * v
    elif mode == "grad":
        v = np.clip(x, 0.0, 1.0)
        rgb[..., 0] = 15 + 236 * v
        rgb[..., 1] = 20 + 171 * v
        rgb[..., 2] = 27 + 9 * v
    elif mode == "topo":
        v = np.clip(x, 0.0, 1.0)
        rgb[..., 0] = 15 + 233 * np.clip(v * 1.1, 0, 1)
        rgb[..., 1] = 20 + 93 * (v > 0.7) + 120 * ((v > 0.2) & (v <= 0.7))
        rgb[..., 2] = 27 + 100 * (v > 0.7) + 210 * ((v > 0.2) & (v <= 0.7))
    elif mode == "signed":
        m = float(np.max(np.abs(x))) + 1e-6
        u = x / m
        pos = np.clip(u, 0.0, 1.0)
        neg = np.clip(-u, 0.0, 1.0)
        rgb[..., 0] = 18 + 38 * pos + 228 * neg
        rgb[..., 1] = 22 + 190 * pos + 90 * neg
        rgb[..., 2] = 32 + 220 * pos + 95 * neg
    elif mode == "ll":
        m = float(np.max(x)) + 1e-6
        v = np.clip(x / m, 0.0, 1.0)
        rgb[..., 0] = 16 + 151 * v
        rgb[..., 1] = 22 + 117 * v
        rgb[..., 2] = 32 + 218 * v
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    return img.resize((size, size), Image.NEAREST)


def pick_sample_glyph(eval_npz: Path) -> Tuple[np.ndarray, np.ndarray, int, str]:
    """Pick a clean, visually rich held-out CODH Tensho glyph (prefer complex 12-20% ink)."""
    d = np.load(eval_npz, allow_pickle=True)
    masks = d["cb_mask64_bits"]
    skels = d["cb_skel64_bits"]
    cps = d["cb_cp"]
    books = d["cb_books"]
    valid = d["cb_valid"]

    best_idx = 0
    best_score = -1.0
    # Prefer rich iconic glyphs (like 龍 U+9F8D or balanced multi-radical forms)
    for i in range(len(masks)):
        if not valid[i]:
            continue
        m = unpack_64x64(masks[i])
        cp = int(cps[i])
        if cp == 0x9F8D:
            best_idx = i
            break
        ink = float(m.mean())
        if 0.14 <= ink <= 0.24:
            # Score by vertical+horizontal balance and structure
            s = unpack_64x64(skels[i])
            sc = float(s.sum()) - 25.0 * abs(ink - 0.19)
            if sc > best_score:
                best_score = sc
                best_idx = i
    return (
        unpack_64x64(masks[best_idx]),
        unpack_64x64(skels[best_idx]),
        int(cps[best_idx]),
        str(books[best_idx]),
    )


def new_canvas(title: str, subtitle: str, step_idx: int, total_steps: int, tag: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    # Header bar
    draw.rectangle([0, 0, W, 56], fill=HEADER_BG)
    draw.line([0, 56, W, 56], fill=BORDER, width=1)
    draw.text((22, 11), title, font=F_TITLE, fill=TEXT)
    draw.text((22, 34), subtitle, font=F_SUB, fill=MUTED)

    # Top-right tag pill
    tw = int(draw.textlength(tag, font=F_MONO_S))
    px = W - tw - 38
    draw.rounded_rectangle([px, 16, W - 20, 38], radius=11, fill=CARD_ALT, outline=CYAN, width=1)
    draw.text((px + 9, 20), tag, font=F_MONO_S, fill=CYAN)

    # Footer progress bar + attribution
    draw.line([0, H - 30, W, H - 30], fill=BORDER, width=1)
    draw.text(
        (22, H - 22),
        "epigraphy-kit v0.20.0  ·  Public sample: ROIS-DS CODH Tensho (CC BY-SA 4.0)  ·  Zero test-book leakage",
        font=F_MONO_S,
        fill=DIM,
    )
    # Step dots on bottom right
    dot_x0 = W - 22 - total_steps * 16
    for i in range(total_steps):
        col = CYAN if i == step_idx else (EMERALD if i < step_idx else BORDER)
        draw.ellipse([dot_x0 + i * 16, H - 19, dot_x0 + i * 16 + 8, H - 11], fill=col)
    return img, draw


def card(draw: ImageDraw.ImageDraw, xy: Tuple[int, int, int, int], outline=BORDER, fill=CARD, width=1):
    draw.rounded_rectangle(xy, radius=10, fill=fill, outline=outline, width=width)


def build_arch_frames(mask: np.ndarray, skel: np.ndarray, cp: int, book: str) -> List[Tuple[Image.Image, int]]:
    ch6 = compute_6ch_np(mask, skel)
    ll, lh, hl, hh = haar_dwt_2d(ch6[0])
    ch_char = chr(cp) if 0x2000 <= cp <= 0x2FA1F else f"U+{cp:04X}"
    frames: List[Tuple[Image.Image, int]] = []
    n_steps = 5

    # --- Frame 1: 6-Channel Geometric Input ---
    img, d = new_canvas(
        "EpiFourierIDSLoop (1.41 MB int8) — Step 1/5: 6-Ch Geometric Input",
        f"Real held-out CODH glyph {book} U+{cp:04X} -> thickness- & topology-aware tensor (6×64×64)",
        0, n_steps, "v0.20.0 ARCH",
    )
    card(d, (24, 76, 250, 466))
    d.text((40, 90), "Held-Out Input Glyph", font=F_H2, fill=TEXT)
    d.text((40, 114), f"{book}  ·  U+{cp:04X}", font=F_MONO, fill=MUTED)
    d.text((196, 108), ch_char, font=F_CJK, fill=AMBER)
    raw_im = colorize(ch6[0], "mask", 184)
    img.paste(raw_im, (45, 148))
    d.rectangle([45, 148, 229, 332], outline=BORDER, width=1)
    d.text((40, 348), "Why 6 channels?", font=F_H3, fill=CYAN)
    d.text((40, 370), "Raw ink confounds identity", font=F_BODY, fill=MUTED)
    d.text((40, 388), "with brush/chisel width.", font=F_BODY, fill=MUTED)
    d.text((40, 412), "Skeleton + SDF + Sobel +", font=F_BODY, fill=TEXT)
    d.text((40, 430), "junctions expose structure.", font=F_BODY, fill=TEXT)

    card(d, (272, 76, 896, 466))
    d.text((290, 90), "Computed 6-Channel Tensor  (shape: B × 6 × 64 × 64)", font=F_H2, fill=TEXT)
    ch_specs = [
        (0, "mask", "ch0: mask", "Clean/soft silhouette", TEXT),
        (1, "skel", "ch1: soft_skel", "Smoothed 1px medial axis", CYAN),
        (2, "sdf", "ch2: SDF", "Signed chamfer distance", AMBER),
        (3, "decay", "ch3: decay", "1-3px shift-tolerance halo", EMERALD),
        (4, "grad", "ch4: Sobel grad", "Edge strength (NEW v0.20)", AMBER),
        (5, "topo", "ch5: topology", "Endpoints/junctions (NEW)", CORAL),
    ]
    for idx, (ci, mode, label, desc, col) in enumerate(ch_specs):
        r, c = divmod(idx, 3)
        x0 = 294 + c * 198
        y0 = 128 + r * 165
        d.rounded_rectangle([x0, y0, x0 + 184, y0 + 152], radius=8, fill=CARD_DARK, outline=BORDER)
        tile = colorize(ch6[ci], mode, 108)
        img.paste(tile, (x0 + 38, y0 + 8))
        d.rectangle([x0 + 38, y0 + 8, x0 + 146, y0 + 116], outline=BORDER, width=1)
        d.text((x0 + 10, y0 + 121), label, font=F_H3, fill=col)
        d.text((x0 + 10, y0 + 137), desc, font=F_MONO_S, fill=MUTED)
    frames.append((img, 2600))

    # --- Frame 2: Haar Wavelet + Adaptive Frequency Gate ---
    img, d = new_canvas(
        "EpiFourierIDSLoop — Step 2/5: Haar Wavelets & Spectral Gate",
        "Disentangles coarse layout (LL) from oriented strokes (LH/HL/HH) — zero FFT op required",
        1, n_steps, "41K PARAMS",
    )
    card(d, (24, 76, 618, 466))
    d.text((42, 90), "Real Orthonormal 2D Haar DWT Subbands (32×32)", font=F_H2, fill=TEXT)
    sub_specs = [
        (ll, "ll", "LL · Coarse Layout", "Low-freq enclosure", "Gate: high (~1.4)", VIOLET),
        (lh, "signed", "LH · Horizontal", "Heng bar strokes", "Gate: adaptive", CYAN),
        (hl, "signed", "HL · Vertical", "Shu stem strokes", "Gate: adaptive", EMERALD),
        (hh, "signed", "HH · Diag / Noise", "Diagonal & speckle", "Gate: dampened", CORAL),
    ]
    for idx, (arr, mode, lbl, sub, gate_txt, col) in enumerate(sub_specs):
        r, c = divmod(idx, 2)
        x0 = 42 + c * 282
        y0 = 128 + r * 164
        d.rounded_rectangle([x0, y0, x0 + 266, y0 + 150], radius=8, fill=CARD_DARK, outline=col, width=1)
        tile = colorize(arr, mode, 120)
        img.paste(tile, (x0 + 12, y0 + 15))
        d.rectangle([x0 + 12, y0 + 15, x0 + 132, y0 + 135], outline=BORDER, width=1)
        d.text((x0 + 144, y0 + 24), lbl, font=F_H3, fill=col)
        d.text((x0 + 144, y0 + 48), sub, font=F_BODY, fill=MUTED)
        d.rounded_rectangle([x0 + 144, y0 + 86, x0 + 254, y0 + 112], radius=6, fill=CARD_ALT, outline=BORDER)
        d.text((x0 + 152, y0 + 93), gate_txt, font=F_MONO_S, fill=TEXT)

    card(d, (640, 76, 896, 466))
    d.text((658, 90), "Why Wavelets + DCT?", font=F_H2, fill=CYAN)
    bullets = [
        ("Global field from layer 1", "Real-valued 2D DCT matmul\nC @ X @ C^T mixes all\npositions across the glyph."),
        ("Noise-adaptive gating", "Reads ink density & HF\nenergy; suppresses crack/\nrubbing noise dynamically."),
        ("Pure-Rust friendly", "Fixed 2×2 convs & real\nDCT matrices — zero FFT\nlibrary dependency."),
        ("Resolution path", "32×32 (64 ch) ->\n16×16 (128 ch) ->\n 8×8  (192 ch)"),
    ]
    by = 126
    for h_txt, b_txt in bullets:
        d.text((658, by), f"▸ {h_txt}", font=F_H3, fill=TEXT)
        d.multiline_text((670, by + 18), b_txt, font=F_MONO_S, fill=MUTED, spacing=4)
        by += 82
    frames.append((img, 2600))

    # --- Frames 3a/3b/3c: Weight-Tied Looping Refiner T=1 -> T=2 -> T=3 ---
    loop_notes = [
        (1, "Pass t=1: Coarse global DCT mix + 1st Hopfield lookup", 51.67, 18.33, 0.2578, 0.6105),
        (2, "Pass t=2: Gated input re-injection + motif repair", 52.00, 19.83, 0.2756, 0.6225),
        (3, "Pass t=3: Full convergence (T=3 default shipped!)", 52.33, 21.33, 0.2935, 0.6345),
    ]
    for active_t, desc_t, cb_r1, pd_r1, pd_mrr, cb_mrr in loop_notes:
        img, d = new_canvas(
            f"EpiFourierIDSLoop — Step 3/5: Weight-Tied Loop (t = {active_t} / 3)",
            "Same 312K parameters run T times — deeper reasoning with ZERO extra model weight",
            2, n_steps, f"LOOP T={active_t}",
        )
        # Main loop diagram card
        card(d, (24, 76, 896, 304))
        d.text((44, 92), "Iterative Spectral + Associative Motif Completion  (8×8 Grid, 192 ch)", font=F_H2, fill=TEXT)

        # Boxes inside loop
        b1 = (50, 138, 218, 240)
        b2 = (268, 138, 456, 240)
        b3 = (506, 138, 704, 240)
        b4 = (750, 138, 872, 240)
        c1 = CYAN if active_t == 1 else BORDER
        c2 = EMERALD if active_t >= 2 else BORDER
        c3 = VIOLET if active_t >= 3 else BORDER
        card(d, b1, outline=c1, fill=CARD_ALT if active_t == 1 else CARD_DARK, width=2 if active_t == 1 else 1)
        card(d, b2, outline=c2, fill=CARD_ALT if active_t == 2 else CARD_DARK, width=2 if active_t == 2 else 1)
        card(d, b3, outline=c3, fill=CARD_ALT if active_t == 3 else CARD_DARK, width=2 if active_t == 3 else 1)
        card(d, b4, outline=AMBER, fill=CARD_DARK, width=1)

        d.text((64, 152), "Input Injection", font=F_H3, fill=CYAN)
        d.multiline_text((64, 174), "state + tanh(g)·proj\n+ AdaLN-lite(step t)\n(never forgets 1px)", font=F_MONO_S, fill=MUTED, spacing=4)

        d.text((284, 152), "SpectralDCTBlock", font=F_H3, fill=EMERALD)
        d.multiline_text((284, 174), "Global 8×8 real DCT\n+ paired complex gate\n+ 1×1 GELU FFN", font=F_MONO_S, fill=MUTED, spacing=4)

        d.text((522, 152), "Hopfield Memory", font=F_H3, fill=VIOLET)
        d.multiline_text((522, 174), "128 learned motifs\n4 heads · 2 CCCP iters\n(repairs eroded gaps)", font=F_MONO_S, fill=MUTED, spacing=4)

        d.text((766, 152), f"feat8 out", font=F_H3, fill=AMBER)
        d.multiline_text((766, 174), "192×8×8\nto IDC Head\n& Reranker", font=F_MONO_S, fill=MUTED, spacing=4)

        # Forward arrows
        for ax0, ax1 in [(218, 268), (456, 506), (704, 750)]:
            d.line([ax0 + 4, 189, ax1 - 6, 189], fill=CYAN, width=2)
            d.polygon([(ax1 - 6, 183), (ax1 + 2, 189), (ax1 - 6, 195)], fill=CYAN)
        # Feedback loop arrow underneath
        d.line([605, 240, 605, 272, 134, 272, 134, 244], fill=VIOLET, width=2)
        d.polygon([(128, 248), (134, 239), (140, 248)], fill=VIOLET)
        d.text((280, 255), f"Weight-tied feedback loop   (iteration {active_t} of 3 — zero extra weights)", font=F_MONO_S, fill=VIOLET)

        # Measured T=1 vs T=3 impact card
        card(d, (24, 322, 896, 466))
        d.text((44, 336), "Measured Test-Time Looping Gain on EpiBench (Real Checkpoint, Zero Extra Params)", font=F_H2, fill=TEXT)
        # Note: T=2 is interpolated visually only if clearly labeled; better show EXACT T=1 & T=3 only!
        d.text((44, 362), desc_t, font=F_MONO, fill=CYAN)

        # Two crisp bar panels: T=1 (measured) vs T=3 (measured)
        panels = [
            (44, "Degraded PD300 R@1", 18.33, 21.33, "+3.00 pp (+0.0357 MRR)", EMERALD),
            (470, "CrossBook CB600 MRR", 0.6105, 0.6345, "+0.0240 MRR (+0.66 pp R@1)", CYAN),
        ]
        for px, plabel, v1, v3, delta, col in panels:
            d.text((px, 392), plabel, font=F_H3, fill=TEXT)
            d.text((px + 185, 392), delta, font=F_MONO_S, fill=col)
            scale_max = 28.0 if "PD300" in plabel else 0.80
            # T=1 bar
            d.text((px, 418), "T=1", font=F_MONO_S, fill=MUTED)
            bw1 = int(280 * (v1 / scale_max))
            d.rounded_rectangle([px + 36, 416, px + 36 + 280, 430], radius=4, fill=CARD_DARK, outline=BORDER)
            d.rounded_rectangle([px + 36, 416, px + 36 + bw1, 430], radius=4, fill=DIM)
            txt1 = f"{v1:.2f}%" if "PD300" in plabel else f"{v1:.4f}"
            d.text((px + 324, 416), txt1, font=F_MONO_S, fill=MUTED)
            # T=3 bar (highlighted when active_t == 3)
            d.text((px, 439), "T=3", font=F_MONO_S, fill=TEXT if active_t == 3 else MUTED)
            bw3 = int(280 * (v3 / scale_max)) if active_t == 3 else int(280 * (v1 / scale_max))
            d.rounded_rectangle([px + 36, 437, px + 36 + 280, 451], radius=4, fill=CARD_DARK, outline=BORDER)
            d.rounded_rectangle([px + 36, 437, px + 36 + bw3, 451], radius=4, fill=col if active_t == 3 else (40, 52, 68))
            txt3 = (f"{v3:.2f}%" if "PD300" in plabel else f"{v3:.4f}") if active_t == 3 else "running..."
            d.text((px + 324, 437), txt3, font=F_MONO_S, fill=col if active_t == 3 else DIM)
        frames.append((img, 1050 if active_t < 3 else 1800))

    # --- Frame 4: 12-Class IDC Radical Routing + Pyramid + BNNeck1d ---
    img, d = new_canvas(
        "EpiFourierIDSLoop — Step 4/5: Compositional IDC Radical Head",
        "Learns Chinese character layouts (L|R, T/B, Surround, L|M|R) instead of flat holistic vectors",
        3, n_steps, "441K PARAMS",
    )
    card(d, (24, 76, 474, 466))
    d.text((42, 92), "IDCSpatialRouter: Layout-Aware Soft Masks", font=F_H2, fill=TEXT)
    layouts = [
        ("L | R   Left-Right", "lr", CYAN),
        ("T / B   Top-Bottom", "tb", EMERALD),
        ("[ ]   Surround", "sur", AMBER),
        ("L | M | R  3-Part", "lmr", VIOLET),
    ]
    for idx, (lbl, lmode, col) in enumerate(layouts):
        r, c = divmod(idx, 2)
        x0 = 46 + c * 206
        y0 = 132 + r * 158
        d.rounded_rectangle([x0, y0, x0 + 190, y0 + 144], radius=8, fill=CARD_DARK, outline=BORDER)
        tile = colorize(ch6[0], "mask", 104).convert("RGBA")
        ov = Image.new("RGBA", (104, 104), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if lmode == "lr":
            od.rectangle([0, 0, 52, 104], fill=(56, 189, 248, 85))
            od.rectangle([52, 0, 104, 104], fill=(251, 191, 36, 85))
            od.line([52, 0, 52, 104], fill=(255, 255, 255, 190), width=2)
        elif lmode == "tb":
            od.rectangle([0, 0, 104, 52], fill=(52, 211, 153, 85))
            od.rectangle([0, 52, 104, 104], fill=(167, 139, 250, 85))
            od.line([0, 52, 104, 52], fill=(255, 255, 255, 190), width=2)
        elif lmode == "sur":
            od.rectangle([0, 0, 104, 104], fill=(251, 191, 36, 75))
            od.rectangle([24, 24, 80, 80], fill=(56, 189, 248, 120), outline=(255, 255, 255, 200), width=2)
        else:
            od.rectangle([0, 0, 35, 104], fill=(167, 139, 250, 85))
            od.rectangle([35, 0, 69, 104], fill=(56, 189, 248, 85))
            od.rectangle([69, 0, 104, 104], fill=(52, 211, 153, 85))
            od.line([35, 0, 35, 104], fill=(255, 255, 255, 180), width=1)
            od.line([69, 0, 69, 104], fill=(255, 255, 255, 180), width=1)
        merged = Image.alpha_composite(tile, ov).convert("RGB")
        img.paste(merged, (x0 + 43, y0 + 10))
        d.rectangle([x0 + 43, y0 + 10, x0 + 147, y0 + 114], outline=BORDER, width=1)
        d.text((x0 + 26, y0 + 122), lbl, font=F_H3, fill=col)

    card(d, (498, 76, 896, 466))
    d.text((518, 92), "Head Composition & Stability Fix", font=F_H2, fill=TEXT)
    blocks = [
        ("RadicalTreeMixer (216K)", "Shared radical encoder pulls (r1, r2, r3)\nper soft IDC layout -> op-gated bilinear\n+ MLP tree composition for rare chars.", CYAN),
        ("Signed-GeM Pyramid (123K)", "1×1 global + 2×2 quadrant Signed-GeM\n(p=3, odd-symmetric cube root preserves\nnegative LayerNorm channels safely).", EMERALD),
        ("BNNeck1d(128) -> L2Norm", "Mandatory batch-centering fixes step-1\ncone collapse at 12,896 classes\n(mean_cos: 0.99 -> -0.006!).", AMBER),
        ("Training-Only Losses (0 B edge)", "SubCenterArcFace (K=2) + Cross-Book\nPK SupCon + IDC CE + IDS ASL + Hopfield\ndiversity + delayed EMA (cos=0.862).", VIOLET),
    ]
    by = 128
    for title_b, body_b, col in blocks:
        d.rounded_rectangle([518, by, 876, by + 76], radius=7, fill=CARD_DARK, outline=col, width=1)
        d.text((532, by + 8), title_b, font=F_H3, fill=col)
        d.multiline_text((532, by + 28), body_b, font=F_MONO_S, fill=MUTED, spacing=3)
        by += 83
    frames.append((img, 2800))

    # --- Frame 5: Complete v0.20.0 3-Model Diverse Ensemble ---
    img, d = new_canvas(
        "v0.20.0 Diverse 3-Model Ensemble + Upgraded Retrieval Stack",
        "4.78 MB total int8 weights · Strictly zero-leakage EpiBench (12,895 common headwords)",
        4, n_steps, "65.00% R@1",
    )
    models = [
        ("RepVGG-Tiny v2", "1.50 MB int8", "Branchless 3×3 local edges\n258k multi-era trained\nPure-Rust native engine", CYAN),
        ("ConvNeXtV2-Micro v2", "1.87 MB int8", "7×7 DW + GRN shape bias\n258k multi-era trained\nPure-Rust native engine", EMERALD),
        ("EpiFourierIDSLoop (NEW)", "1.41 MB int8", "Haar + DCT + Loop + Hopfield\n+ 12-class IDC Radical Tree\nPure-Rust native (~25 ms)*", VIOLET),
    ]
    for i, (name, sz, desc, col) in enumerate(models):
        x0 = 24 + i * 296
        card(d, (x0, 82, x0 + 280, 224), outline=col, width=2 if i == 2 else 1)
        d.text((x0 + 16, 98), name, font=F_H2, fill=col)
        d.rounded_rectangle([x0 + 16, 124, x0 + 128, 146], radius=6, fill=CARD_ALT, outline=col)
        d.text((x0 + 24, 128), sz, font=F_MONO_S, fill=TEXT)
        d.multiline_text((x0 + 16, 158), desc, font=F_MONO_S, fill=MUTED, spacing=5)

    # Arrows down to retrieval bar
    for i in range(3):
        cx = 24 + i * 296 + 140
        d.line([cx, 224, cx, 256], fill=CYAN, width=2)
        d.polygon([(cx - 6, 250), (cx, 260), (cx + 6, 250)], fill=CYAN)

    card(d, (24, 262, 896, 336), outline=CYAN)
    d.text((44, 276), "Upgraded Retrieval & Scoring Pipeline  (Python + Pure-Rust Parity)", font=F_H3, fill=CYAN)
    pills = [
        ("Weighted Ens (w6=0.35)", TEXT),
        ("CSLS (4,096 rand anchors)", EMERALD),
        ("Unified FairEB Consensus", AMBER),
        ("Optional PPR Diffusion", VIOLET),
    ]
    px = 44
    for ptxt, pcol in pills:
        pw = int(d.textlength(ptxt, font=F_MONO_S)) + 20
        d.rounded_rectangle([px, 300, px + pw, 324], radius=6, fill=CARD_ALT, outline=pcol)
        d.text((px + 10, 306), ptxt, font=F_MONO_S, fill=pcol)
        px += pw + 12

    # Result strip
    card(d, (24, 352, 450, 454), outline=EMERALD, width=2)
    d.text((44, 366), "CB600 Cross-Book (v0.20.0 Record)", font=F_H3, fill=EMERALD)
    d.text((44, 391), "65.00% R@1", font=F_BIG, fill=TEXT)
    d.text((226, 399), "0.7369 MRR", font=F_MONO_L, fill=EMERALD)
    d.text((44, 428), "+2.50 pp vs v0.19.0 (p = 0.0048) · 3/3 LOBO folds", font=F_MONO_S, fill=MUTED)

    card(d, (470, 352, 896, 454), outline=AMBER, width=1)
    d.text((490, 366), "PD300 Degraded (Honest Recommendation)", font=F_H3, fill=AMBER)
    d.text((490, 391), "39.33% R@1", font=F_BIG, fill=TEXT)
    d.text((672, 399), "0.4645 MRR", font=F_MONO_L, fill=AMBER)
    d.text((490, 428), "v2 + dilate1 + PPR (v6 multi-era fine-tune pending)", font=F_MONO_S, fill=MUTED)

    d.text((24, 466), "*All 3 models (4.78 MB int8) run 100% offline in pure Rust (zero Python/ONNX/FFT libs); v6 cos=0.9999959.", font=F_MONO_S, fill=DIM)
    frames.append((img, 3400))

    return frames


def build_benchmark_frames() -> List[Tuple[Image.Image, int]]:
    frames: List[Tuple[Image.Image, int]] = []
    n_steps = 3

    # --- Frame 1: Evolution v0.16 -> v0.20 (CB600 R@1) ---
    bars = [
        ("EPIDX004 v0.17 (model-free)", 40.00, 0.4930, DIM, "0 MB"),
        ("EpiNet v1 (v0.18, 2-model)", 61.83, 0.7083, MUTED, "3.37 MB"),
        ("EpiNet v2 (v0.19, geo_tta)", 62.50, 0.7241, CYAN, "3.37 MB"),
        ("v0.20 2m + CSLS4096 + FairEB", 63.83, 0.7334, AMBER, "3.37 MB"),
        ("v0.20 3m + EpiFourierIDSLoop", 65.00, 0.7369, EMERALD, "4.78 MB"),
    ]
    for step_reveal in (3, 5):
        img, d = new_canvas(
            "epigraphy-kit Progression — CrossBook-600 Zero-Leakage Retrieval",
            "12,895+ archaic headwords · Held-out TE00002 / TE00004 / TE00005 (0 mask-hash overlap)",
            0 if step_reveal == 3 else 1, n_steps, "v0.17 -> v0.20",
        )
        card(d, (24, 76, 896, 392))
        d.text((44, 92), "Recall@1 (%)  &  MRR Across Releases", font=F_H2, fill=TEXT)
        y = 132
        for idx, (lbl, r1, mrr, col, sz) in enumerate(bars):
            shown = idx < step_reveal
            d.text((44, y + 6), lbl, font=F_BODY_B if idx == 4 and shown else F_BODY, fill=TEXT if shown else DIM)
            bx0, bw_max = 285, 445
            d.rounded_rectangle([bx0, y + 4, bx0 + bw_max, y + 32], radius=6, fill=CARD_DARK, outline=BORDER)
            if shown:
                bw = int(bw_max * (r1 / 75.0))
                d.rounded_rectangle([bx0, y + 4, bx0 + bw, y + 32], radius=6, fill=col)
                d.text((bx0 + bw_max + 14, y + 4), f"{r1:5.2f}%", font=F_MONO_L, fill=col if idx >= 3 else TEXT)
                d.text((bx0 + bw_max + 92, y + 7), f"MRR {mrr:.4f}", font=F_MONO_S, fill=MUTED)
            else:
                d.text((bx0 + 12, y + 10), "evaluating v0.20.0 ...", font=F_MONO_S, fill=DIM)
            d.text((bx0 + 8, y + 36), f"Weights: {sz}", font=F_MONO_S, fill=DIM)
            y += 50

        card(d, (24, 408, 896, 468), outline=EMERALD if step_reveal == 5 else BORDER)
        if step_reveal == 5:
            d.text((44, 420), "Statistical Significance (10,000-resample paired bootstrap, unanimous w6=0.35 on 3/3 LOBO folds):", font=F_H3, fill=EMERALD)
            d.text((44, 442), "v0.20 3-Model vs v0.19 2-Model (geo_tta):  ΔR@1 = +2.50 pp (p = 0.0048)  ·  ΔMRR = +0.0128 [+0.0038, +0.0220] (p = 0.0053)", font=F_MONO_S, fill=TEXT)
        else:
            d.text((44, 430), "Next frame: adding zero-retraining FairEB/CSLS-4096 + EpiFourierIDSLoop (1.41 MB int8)...", font=F_MONO, fill=MUTED)
        frames.append((img, 1800 if step_reveal == 3 else 3000))

    # --- Frame 3: Controlled 5-Epoch Architecture Tournament + Honest PD300 ---
    img, d = new_canvas(
        "Why EpiFourierIDS / Loop Won — Controlled 5-Epoch Tournament",
        "Exact same 132K split, 5 ep × 300 steps, 6-ch input, cosface + BNNeck1d (zero cherry-picking)",
        2, n_steps, "3.4x JUMP",
    )
    card(d, (24, 76, 560, 464))
    d.text((44, 92), "5-Epoch CB600 R@1 (CSLS+EB) & Val-A R@1", font=F_H2, fill=TEXT)
    t_rows = [
        ("EpiNetV4 (1.82M, R1)", 2.83, 2.92, DIM, "colbert: 4.00%"),
        ("EpiIDSComp (1.30M, R2b)", 7.17, 6.41, CYAN, "340 img/s · raw 8.00%"),
        ("EpiFourierNet (1.04M, R2)", 8.50, 6.41, AMBER, "Haar + 2D DCT"),
        ("EpiFourierIDS (1.38M)", 22.67, 21.90, EMERALD, "2.7x-3.4x over parents!"),
    ]
    y = 134
    for lbl, cb, va, col, note in t_rows:
        d.text((44, y), lbl, font=F_H3, fill=col if "IDS (" in lbl else TEXT)
        d.text((290, y + 1), note, font=F_MONO_S, fill=MUTED)
        bw = int(320 * (cb / 26.0))
        d.rounded_rectangle([44, y + 22, 364, y + 46], radius=5, fill=CARD_DARK, outline=BORDER)
        d.rounded_rectangle([44, y + 22, 44 + bw, y + 46], radius=5, fill=col)
        d.text((376, y + 20), f"{cb:5.2f}% CB600", font=F_MONO_S, fill=col if "IDS (" in lbl else TEXT)
        d.text((376, y + 34), f"{va:5.2f}% Val-A", font=F_MONO_S, fill=MUTED)
        y += 72
    d.rounded_rectangle([44, 426, 540, 452], radius=6, fill=CARD_ALT, outline=BORDER)
    d.text((54, 433), "Key fix: BNNeck1d prevents step-1 cone collapse (12.9k classes).", font=F_MONO_S, fill=CYAN)

    card(d, (582, 76, 896, 464))
    d.text((600, 92), "Honest Status & Next Wave", font=F_H2, fill=AMBER)
    notes = [
        ("PD300 Degraded (use v2!)", "v2 + dilate1 + CSLS(4096) +\nFairEB + PPR = 39.33% R@1\n(0.4645 MRR). Current v6 is\nCODH-only 132K (21.67% raw).", AMBER),
        ("Looping works (T=1 -> T=3)", "Zero extra weights:\nPD300: 18.33% -> 21.33% R@1\nCB600 MRR: 0.6105 -> 0.6345", CYAN),
        ("Ready in repo for v0.21", "• 74.2 MB multi-era corpus\n• 7 frontier exp2_* paradigms\n• 123K EpiCrossReranker\n• DINOv2-base dense KD", EMERALD),
    ]
    ny = 132
    for nt, nb, nc in notes:
        d.rounded_rectangle([600, ny, 878, ny + 96], radius=8, fill=CARD_DARK, outline=nc, width=1)
        d.text((614, ny + 10), nt, font=F_H3, fill=nc)
        d.multiline_text((614, ny + 32), nb, font=F_MONO_S, fill=MUTED, spacing=4)
        ny += 106
    frames.append((img, 3400))
    return frames


def save_gif(frames: List[Tuple[Image.Image, int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f, _ in frames]
    durs = [d for _, d in frames]
    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        duration=durs,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")


def save_contact_sheet(frames: List[Tuple[Image.Image, int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    cols = 2
    rows = (n + 1) // 2
    tw, th = 460, 260
    sheet = Image.new("RGB", (cols * tw, rows * th), (8, 10, 14))
    for i, (im, _) in enumerate(frames):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (c * tw, r * th))
    sheet.save(out_path)
    print(f"Saved QA sheet {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval-npz",
        type=Path,
        default=Path("/Users/dxli2/.gemini/antigravity/scratch/epigraphy-kit-data/training_data/epibench_eval64.npz"),
    )
    ap.add_argument(
        "--qa-dir",
        type=Path,
        default=Path("/Users/dxli2/.gemini/antigravity/brain/b7afb0a2-9fdf-40f2-be01-bd99b1db413b/scratch/gif_qa"),
    )
    args = ap.parse_args()

    mask, skel, cp, book = pick_sample_glyph(args.eval_npz)
    print(f"Selected public CODH sample: {book} U+{cp:04X} (ink={mask.mean():.3f})")

    arch_frames = build_arch_frames(mask, skel, cp, book)
    bench_frames = build_benchmark_frames()

    save_gif(arch_frames, ASSETS_DIR / "epinet_v020_architecture.gif")
    save_gif(bench_frames, ASSETS_DIR / "epinet_v020_benchmark.gif")
    save_contact_sheet(arch_frames, args.qa_dir / "qa_v020_architecture.png")
    save_contact_sheet(bench_frames, args.qa_dir / "qa_v020_benchmark.png")


if __name__ == "__main__":
    main()
