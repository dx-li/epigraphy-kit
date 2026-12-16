"""Visual contact-sheet and side-by-side comparison sheet generators."""

from __future__ import annotations

import math
from os import PathLike
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from epigraphy_kit.codh_match import CodhMatch
from epigraphy_kit.corpus_fetch import CorpusMatch
from epigraphy_kit.font_match import FontIndex, FontMatch
from epigraphy_kit.skeleton_match import PartMatch, SplitRegisterResult
from epigraphy_kit.woodblock_scan import ScanHit

_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
)

_SANS_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def load_label_font(
    size: int = 16,
    prefer_cjk: bool = True,
    font_path: PathLike[str] | str | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a readable label font with graceful cross-platform fallback."""
    candidates: list[str] = []
    if font_path is not None:
        candidates.append(str(font_path))
    if prefer_cjk:
        candidates.extend(_CJK_FONT_CANDIDATES)
    candidates.extend(_SANS_FONT_CANDIDATES)

    for candidate in candidates:
        p = Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_woodblock_sheet(
    query_name: str,
    query_image_path: PathLike[str] | str,
    hits: Sequence[ScanHit],
    output_path: PathLike[str] | str,
    query_ink: np.ndarray | None = None,
    title: str | None = None,
    cols: int = 6,
    max_items: int = 30,
) -> Path:
    """Generate a contact sheet showing zoomed glyph detections + vertical column context."""
    items = list(hits[:max_items])
    rows = max(1, math.ceil(len(items) / float(cols)))
    cell_w, cell_h = 220, 220
    sidebar_w = 170
    header_h = 38

    sheet_h = max(rows * cell_h + header_h, 390)
    sheet = Image.new("RGB", (cols * cell_w + sidebar_w, sheet_h), (248, 248, 245))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(13, prefer_cjk=True)
    header_text = title or f"Query: {query_name} | Top {len(items)} Woodblock ZNCC Hits"
    dr.text((12, 10), header_text, fill=(15, 15, 15), font=font)

    with Image.open(query_image_path) as qim_raw:
        qim = qim_raw.convert("RGB").resize((140, 140), Image.Resampling.LANCZOS)
    sheet.paste(qim, (15, 50))

    if query_ink is not None and query_ink.size > 0:
        u8 = np.clip(255.0 - query_ink * 255.0, 0, 255).astype(np.uint8)
        qmask = Image.fromarray(u8).resize((140, 140), Image.Resampling.NEAREST).convert("RGB")
        sheet.paste(qmask, (15, 210))

    page_cache: dict[str, Image.Image] = {}
    try:
        for k, hit in enumerate(items):
            r, c = divmod(k, cols)
            ox = sidebar_w + c * cell_w
            oy = header_h + r * cell_h
            dr.rectangle([ox + 2, oy + 2, ox + cell_w - 4, oy + cell_h - 4], outline=(205, 205, 200), width=1)
            dr.text((ox + 8, oy + 5), f"#{k + 1} {hit.page} ({hit.score:.3f})", fill=(180, 20, 20), font=font)

            if hit.page_path not in page_cache:
                page_cache[hit.page_path] = Image.open(hit.page_path).convert("RGB")
            pg = page_cache[hit.page_path]

            zx0 = max(0, hit.x - 4)
            zy0 = max(0, hit.y - 4)
            zx1 = min(pg.width, hit.x + hit.w + 4)
            zy1 = min(pg.height, hit.y + hit.h + 4)
            if zx1 > zx0 and zy1 > zy0:
                zoom = pg.crop((zx0, zy0, zx1, zy1)).resize((80, 80), Image.Resampling.LANCZOS)
                sheet.paste(zoom, (ox + 8, oy + 26))

            cx0 = max(0, hit.x - 26)
            cx1 = min(pg.width, hit.x + hit.w + 30)
            cy0 = max(0, hit.y - 95)
            cy1 = min(pg.height, hit.y + hit.h + 65)
            if cx1 > cx0 and cy1 > cy0:
                ctx = pg.crop((cx0, cy0, cx1, cy1)).copy()
                cdr = ImageDraw.Draw(ctx)
                cdr.rectangle(
                    [
                        hit.x - cx0 - 1,
                        hit.y - cy0 - 1,
                        hit.x + hit.w - cx0 + 1,
                        hit.y + hit.h - cy0 + 1,
                    ],
                    outline=(220, 30, 30),
                    width=2,
                )
                ctx.thumbnail((118, 188), Image.Resampling.LANCZOS)
                sheet.paste(ctx, (ox + 96, oy + 24))
    finally:
        for pg in page_cache.values():
            pg.close()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_calibration_sheet(
    entries: Sequence[tuple[str, PathLike[str] | str, Sequence[ScanHit]]],
    output_path: PathLike[str] | str,
    top_n: int = 3,
) -> Path:
    """Generate a single-page calibration overview comparing query glyphs against top-N hits."""
    n_cols = max(1, len(entries))
    col_w = max(260, 20 + top_n * 82)
    sheet = Image.new("RGB", (n_cols * col_w, 340), (248, 248, 245))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(13, prefer_cjk=True)

    for col_i, (name, qpath, hits) in enumerate(entries):
        ox = col_i * col_w
        page_label = hits[0].page if hits else "none"
        dr.text((ox + 10, 6), f"{name} -> {page_label}", fill=(20, 20, 20), font=font)
        with Image.open(qpath) as qraw:
            qim = qraw.convert("RGB").resize((80, 80), Image.Resampling.LANCZOS)
        sheet.paste(qim, (ox + 10, 28))

        for k, hit in enumerate(hits[:top_n]):
            with Image.open(hit.page_path) as pg_raw:
                pg = pg_raw.convert("RGB")
            cx0, cy0 = max(0, hit.x - 25), max(0, hit.y - 30)
            cx1, cy1 = min(pg.width, hit.x + hit.w + 25), min(pg.height, hit.y + hit.h + 35)
            ctx = pg.crop((cx0, cy0, cx1, cy1)).copy()
            cdr = ImageDraw.Draw(ctx)
            cdr.rectangle(
                [hit.x - cx0, hit.y - cy0, hit.x + hit.w - cx0, hit.y + hit.h - cy0],
                outline=(220, 30, 30),
                width=2,
            )
            ctx = ctx.resize((76, 100), Image.Resampling.LANCZOS)
            sheet.paste(ctx, (ox + 10 + k * 82, 130))
            dr.text((ox + 10 + k * 82, 114), f"#{k + 1} {hit.score:.3f}", fill=(180, 20, 20), font=font)
            z = pg.crop(
                (
                    max(0, hit.x - 3),
                    max(0, hit.y - 3),
                    min(pg.width, hit.x + hit.w + 3),
                    min(pg.height, hit.y + hit.h + 3),
                )
            ).resize((76, 76), Image.Resampling.LANCZOS)
            sheet.paste(z, (ox + 10 + k * 82, 240))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_font_match_sheet(
    query_name: str,
    query_image_path: PathLike[str] | str,
    matches: Sequence[FontMatch],
    font_index: FontIndex,
    output_path: PathLike[str] | str,
    title: str | None = None,
    cols: int = 6,
) -> Path:
    """Generate a contact sheet comparing a query glyph against top TTF/OTF font matches."""
    rows = max(1, math.ceil(len(matches) / float(cols)))
    cw, ch_cell = 150, 165
    sidebar_w, header_h = 165, 36
    sheet_h = max(rows * ch_cell + header_h, 210)
    sheet = Image.new("RGB", (cols * cw + sidebar_w, sheet_h), (250, 250, 248))
    dr = ImageDraw.Draw(sheet)
    label_font = load_label_font(16, prefer_cjk=True)
    header_font = load_label_font(14, prefer_cjk=True)

    header = title or f"Query: {query_name} | Top {len(matches)} Font Matches ({len(font_index)} indexed)"
    dr.text((12, 10), header, fill=(15, 15, 15), font=header_font)

    with Image.open(query_image_path) as qraw:
        qim = qraw.convert("RGB").resize((136, 136), Image.Resampling.LANCZOS)
    sheet.paste(qim, (14, 48))

    for k, m in enumerate(matches):
        r, c = divmod(k, cols)
        ox = sidebar_w + c * cw
        oy = header_h + r * ch_cell
        dr.rectangle([ox + 2, oy + 2, ox + cw - 4, oy + ch_cell - 4], outline=(210, 210, 205), width=1)
        dr.text((ox + 8, oy + 6), f"#{k + 1} {m.char} ({m.score:.3f})", fill=(180, 20, 20), font=label_font)
        glyph_im = font_index.render_glyph(m.char, size=110)
        sheet.paste(glyph_im, (ox + 20, oy + 40))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_corpus_sheet(
    query_name: str,
    query_image_path: PathLike[str] | str,
    matches: Sequence[CorpusMatch],
    output_path: PathLike[str] | str,
    title: str | None = None,
    cols: int = 6,
) -> Path:
    """Generate a contact sheet comparing a query glyph against matched historical corpus glyphs."""
    rows = max(1, math.ceil(len(matches) / float(cols)))
    cw, ch_cell = 160, 175
    sidebar_w, header_h = 170, 36
    sheet_h = max(rows * ch_cell + header_h, 210)
    sheet = Image.new("RGB", (cols * cw + sidebar_w, sheet_h), (250, 250, 248))
    dr = ImageDraw.Draw(sheet)
    label_font = load_label_font(15, prefer_cjk=True)
    script_font = load_label_font(12, prefer_cjk=False)

    header = title or f"Query: {query_name} | Top {len(matches)} Archaic Corpus Matches"
    dr.text((12, 10), header, fill=(15, 15, 15), font=label_font)

    with Image.open(query_image_path) as qraw:
        qim = qraw.convert("RGB").resize((140, 140), Image.Resampling.LANCZOS)
    sheet.paste(qim, (15, 45))

    for k, m in enumerate(matches):
        r, c = divmod(k, cols)
        ox = sidebar_w + c * cw
        oy = header_h + r * ch_cell
        dr.rectangle([ox + 2, oy + 2, ox + cw - 4, oy + ch_cell - 4], outline=(210, 210, 205), width=1)
        dr.text((ox + 8, oy + 6), f"#{k + 1} {m.char} ({m.score:.3f})", fill=(180, 20, 20), font=label_font)
        dr.text((ox + 8, oy + 28), m.script, fill=(60, 60, 140), font=script_font)
        im_c = m.image.convert("RGB")
        im_c.thumbnail((118, 118), Image.Resampling.LANCZOS)
        sheet.paste(im_c, (ox + (cw - im_c.width) // 2, oy + 48 + (118 - im_c.height) // 2))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_comparison_sheet(
    pairs: Sequence[tuple[str, Image.Image, Image.Image]],
    output_path: PathLike[str] | str,
    title: str = "Glyph Comparison",
    tile_size: int = 160,
) -> Path:
    """Build a side-by-side comparison sheet of ``(label, left_image, right_image)`` rows."""
    row_h = tile_size + 34
    header_h = 36
    width = 2 * tile_size + 48
    height = header_h + max(1, len(pairs)) * row_h + 12

    sheet = Image.new("RGB", (width, height), (250, 250, 248))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(14, prefer_cjk=True)
    dr.text((12, 10), title, fill=(15, 15, 15), font=font)

    for idx, (label, left_im, right_im) in enumerate(pairs):
        oy = header_h + idx * row_h
        dr.text((14, oy + 4), label, fill=(25, 25, 25), font=font)
        left_rgb = left_im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        right_rgb = right_im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        sheet.paste(left_rgb, (14, oy + 26))
        sheet.paste(right_rgb, (tile_size + 30, oy + 26))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_codh_sheet(
    query_name: str,
    query_image_path: PathLike[str] | str,
    matches: Sequence[CodhMatch],
    output_path: PathLike[str] | str,
    query_skeleton: np.ndarray | None = None,
    title: str | None = None,
    cols: int = 6,
    max_items: int = 30,
) -> Path:
    """Generate a labeled visual contact sheet for CODH Tensho skeleton matches."""
    items = list(matches[:max_items])
    rows = max(1, math.ceil(len(items) / float(cols)))
    cw, ch_cell = 165, 185
    sidebar_w, header_h = 175, 38
    sheet_h = max(rows * ch_cell + header_h, 370)

    sheet = Image.new("RGB", (cols * cw + sidebar_w, sheet_h), (248, 248, 245))
    dr = ImageDraw.Draw(sheet)
    label_font = load_label_font(16, prefer_cjk=True)
    book_font = load_label_font(13, prefer_cjk=True)

    header = title or f"Skeleton-Normalized CODH Top {len(items)} | {query_name}"
    dr.text((12, 10), header, fill=(15, 15, 15), font=label_font)

    with Image.open(query_image_path) as qraw:
        qim = qraw.convert("RGB").resize((145, 145), Image.Resampling.LANCZOS)
    sheet.paste(qim, (15, 48))

    if query_skeleton is not None and query_skeleton.size > 0:
        u8 = np.clip(255.0 - np.asarray(query_skeleton, dtype=np.float32) * 255.0, 0, 255).astype(
            np.uint8
        )
        skim = Image.fromarray(u8).resize((145, 145), Image.Resampling.NEAREST).convert("RGB")
        sheet.paste(skim, (15, 205))

    for k, m in enumerate(items):
        r, c = divmod(k, cols)
        ox = sidebar_w + c * cw
        oy = header_h + r * ch_cell
        dr.rectangle([ox + 2, oy + 2, ox + cw - 4, oy + ch_cell - 4], outline=(205, 205, 200), width=1)
        dr.text((ox + 8, oy + 5), f"#{k + 1} {m.char} ({m.score:.3f})", fill=(180, 20, 20), font=label_font)
        dr.text((ox + 8, oy + 28), m.book_name[:14], fill=(30, 30, 140), font=book_font)
        if m.image is not None:
            im_c = m.image.convert("RGB").copy()
            im_c.thumbnail((118, 118), Image.Resampling.LANCZOS)
            sheet.paste(im_c, (ox + (cw - im_c.width) // 2, oy + 54 + (118 - im_c.height) // 2))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def build_split_register_sheet(
    query_name: str,
    query_image_path: PathLike[str] | str,
    result: SplitRegisterResult,
    output_path: PathLike[str] | str,
    image_loader: Callable[[PartMatch], Image.Image | None] | None = None,
    title: str | None = None,
    top_n: int = 8,
) -> Path:
    """Render a 3-band contact sheet showing top Upper, Lower, and Joint split-register hits."""
    bands: list[tuple[str, str, Sequence[PartMatch]]] = [
        ("UPPER REGISTER", "upper_score", result.upper_hits[:top_n]),
        ("LOWER REGISTER", "lower_score", result.lower_hits[:top_n]),
        ("JOINT COMBINED", "joint_score", result.joint_hits[:top_n]),
    ]
    n_cols = max(1, max((len(b[2]) for b in bands), default=1))
    cw, ch_cell = 155, 175
    sidebar_w, header_h = 175, 38
    band_header_h = 26
    total_h = header_h + len(bands) * (band_header_h + ch_cell) + 12
    total_w = sidebar_w + n_cols * cw + 10

    sheet = Image.new("RGB", (total_w, max(total_h, 240)), (248, 248, 245))
    dr = ImageDraw.Draw(sheet)
    header_font = load_label_font(15, prefer_cjk=True)
    sub_font = load_label_font(12, prefer_cjk=True)

    dr.text(
        (12, 10),
        title or f"Split-Register Skeleton Match | {query_name}",
        fill=(15, 15, 15),
        font=header_font,
    )

    with Image.open(query_image_path) as qraw:
        qim = qraw.convert("RGB").resize((145, 145), Image.Resampling.LANCZOS)
    sheet.paste(qim, (15, 52))

    for b_idx, (band_label, score_attr, hits) in enumerate(bands):
        band_y = header_h + b_idx * (band_header_h + ch_cell)
        dr.text((sidebar_w + 6, band_y + 4), band_label, fill=(30, 60, 120), font=header_font)
        row_y = band_y + band_header_h
        for k, m in enumerate(hits):
            ox = sidebar_w + k * cw
            sc = float(getattr(m, score_attr))
            title_lbl = m.char or m.label[:8]
            dr.rectangle(
                [ox + 2, row_y + 2, ox + cw - 4, row_y + ch_cell - 4],
                outline=(205, 205, 200),
                width=1,
            )
            dr.text(
                (ox + 8, row_y + 5),
                f"#{k + 1} {title_lbl} ({sc:.3f})",
                fill=(180, 20, 20),
                font=header_font,
            )
            dr.text(
                (ox + 8, row_y + 26),
                f"U:{m.upper_score:.2f} L:{m.lower_score:.2f}",
                fill=(55, 55, 55),
                font=sub_font,
            )
            if image_loader is not None:
                im_c = image_loader(m)
                if im_c is not None:
                    im_rgb = im_c.convert("RGB").copy()
                    im_rgb.thumbnail((110, 110), Image.Resampling.LANCZOS)
                    sheet.paste(
                        im_rgb,
                        (ox + (cw - im_rgb.width) // 2, row_y + 50 + (110 - im_rgb.height) // 2),
                    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
