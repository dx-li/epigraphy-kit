"""Command-line interface for epigraphy-kit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from epigraphy_kit import __version__
from epigraphy_kit.codh_match import CodhIndex
from epigraphy_kit.corpus_fetch import DEFAULT_SCRIPTS, ZiToolsClient, match_corpus_entries
from epigraphy_kit.font_match import FontIndex
from epigraphy_kit.ids_search import (
    DEFAULT_CJKVI_IDS_URL,
    UNICODE_CJK_BLOCKS,
    IdsIndex,
    format_ids_results,
)
from epigraphy_kit.ink_trace import (
    InkMapConfig,
    LoopOpennessResult,
    StemBarProfile,
    StrokeContinuityResult,
    build_ink_trace_sheet,
    compute_ink_darkness_map,
    detect_horizontal_bars,
    measure_loop_openness,
    render_ink_contours,
    score_stroke_continuity,
)
from epigraphy_kit.overlay_compare import (
    OverlayComparison,
    OverlayConfig,
    build_overlay_comparison_sheet,
    compare_stroke_overlay,
    rank_overlay_codh,
    rank_overlay_folder,
    render_red_cyan_overlay,
)
from epigraphy_kit.preprocess import (
    extract_artifact_ink,
    extract_woodblock_page_ink,
    normalize_square,
    segment_woodblock_page,
)
from epigraphy_kit.rust_bridge import (
    find_rust_binary,
    has_rust_engine,
    run_rust_bench,
    run_rust_match_codh,
    run_rust_segment_scan,
    run_rust_trace_ink,
    run_rust_window_scan,
)
from epigraphy_kit.sheets import (
    build_calibration_sheet,
    build_codh_sheet,
    build_comparison_sheet,
    build_corpus_sheet,
    build_font_match_sheet,
    build_split_register_sheet,
    build_woodblock_sheet,
)
from epigraphy_kit.skeleton_match import (
    PartCandidate,
    PartMatch,
    binarize_color_glyph,
    match_split_register,
)
from epigraphy_kit.wikimedia_pdf import (
    DEFAULT_WIKIMEDIA_USER_AGENT,
    WikimediaCommonsClient,
    parse_page_spec,
)
from epigraphy_kit.woodblock_scan import (
    ScanConfig,
    calibrate_page,
    export_hits_json,
    prepare_query_templates,
    render_pdf_pages,
    scan_woodblock_cooccurrence,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _collect_pages(pages_dir: Path) -> list[Path]:
    return sorted(
        p for p in pages_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _read_char_pool(chars: str | None, chars_file: str | None) -> list[str]:
    raw = chars or ""
    if chars_file:
        raw += Path(chars_file).read_text(encoding="utf-8")
    return list(dict.fromkeys(c for c in raw if not c.isspace()))


def _cmd_extract(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "artifact":
        ink = extract_artifact_ink(in_path)
    else:
        ink = extract_woodblock_page_ink(in_path)

    if args.square_size is not None:
        norm, aspect = normalize_square(ink, size=args.square_size)
        if norm is None:
            raise ValueError("Could not normalize extracted ink: too few foreground pixels.")
        ink_to_save = norm
        print(f"Normalized to {args.square_size}x{args.square_size} (aspect={aspect:.3f})")
    else:
        ink_to_save = ink

    # Save dark ink on white background for intuitive inspection
    out_u8 = np.clip(255.0 - ink_to_save * 255.0, 0, 255).astype(np.uint8)
    extracted_im = Image.fromarray(out_u8, mode="L")
    extracted_im.save(out_path)
    print(f"Saved extracted ink ({ink_to_save.shape[1]}x{ink_to_save.shape[0]}) -> {out_path}")

    if args.comparison_sheet:
        with Image.open(in_path) as raw:
            build_comparison_sheet(
                [(in_path.name, raw.convert("RGB"), extracted_im.convert("RGB"))],
                output_path=args.comparison_sheet,
                title=f"Extraction ({args.mode}): {in_path.name}",
            )
        print(f"Saved comparison sheet -> {args.comparison_sheet}")
    return 0


def _cmd_scan_woodblock(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pdf:
        pages_dir = Path(args.pages_dir) if args.pages_dir else (out_dir / "rendered_pages")
        pages = render_pdf_pages(
            args.pdf,
            pages_dir,
            dpi=args.dpi,
            first_page=args.first_page,
            last_page=args.last_page,
        )
        print(f"Rendered {len(pages)} PDF pages to {pages_dir}")
    else:
        if not args.pages_dir:
            raise ValueError("Provide either --pages-dir or --pdf.")
        pages = _collect_pages(Path(args.pages_dir))

    if not pages:
        raise ValueError("No page images found to scan.")

    query_paths = {Path(q).stem: Path(q) for q in args.queries}
    cfg = ScanConfig(
        heights=tuple(args.heights),
        aspect_factors=tuple(args.aspect_factors),
        min_score=args.min_score,
        ink_mass_ratio=args.ink_mass_ratio,
        max_ink_mass_ratio=args.max_ink_mass_ratio,
        nms_radius=args.nms_radius,
        top_k_global=args.top_k,
        workers=args.workers,
    )

    _, crops = prepare_query_templates(query_paths, cfg)
    compute_cooc = args.cooccurrence_top_k > 0 and (len(query_paths) > 1 or args.cooccurrence)
    results, cooc_pages = scan_woodblock_cooccurrence(
        query_paths,
        pages,
        cfg,
        top_k_pages=args.cooccurrence_top_k if compute_cooc else 0,
        min_query_score=args.cooccurrence_min_score,
    )
    json_path = export_hits_json(
        results,
        out_dir / "scan_summary.json",
        cooccurrence_pages=cooc_pages if compute_cooc else None,
    )

    if compute_cooc and cooc_pages:
        print(f"\n=== TOP {len(cooc_pages)} MULTI-GLYPH CO-OCCURRENCE PAGES ===")
        for rank, page_item in enumerate(cooc_pages[:15], 1):
            top_qs = ", ".join(
                f"{k}={v:.2f}"
                for k, v in sorted(page_item.query_scores.items(), key=lambda kv: -kv[1])[:5]
                if v > 0
            )
            print(
                f"  #{rank:2d} {page_item.page} sum={page_item.total_score:.3f} "
                f"({page_item.matched_queries}/{len(query_paths)} queries) | {top_qs}"
            )

    for qname, hits in results.items():
        print(f"\n=== {qname} (top {min(10, len(hits))}) ===")
        for rank, h in enumerate(hits[:10], 1):
            print(f"  #{rank:2d} {h.page} score={h.score:.4f} box=({h.x},{h.y},{h.w}x{h.h})")
        if not args.no_sheets and hits:
            sheet_path = build_woodblock_sheet(
                query_name=qname,
                query_image_path=query_paths[qname],
                hits=hits,
                output_path=out_dir / f"sheet_{qname}.png",
                query_ink=crops[qname],
                max_items=args.top_k,
            )
            print(f"  Contact sheet -> {sheet_path}")

    print(f"\nSaved JSON summary -> {json_path}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = ScanConfig(
        heights=tuple(args.heights),
        aspect_factors=tuple(args.aspect_factors),
        ink_mass_ratio=args.ink_mass_ratio,
        max_ink_mass_ratio=args.max_ink_mass_ratio,
        nms_radius=args.nms_radius,
        workers=1,
    )
    expected = tuple(args.expected_box) if args.expected_box else None
    result = calibrate_page(
        query_path=args.query,
        page_path=args.page,
        config=cfg,
        expected_box=expected,
        iou_threshold=args.iou_threshold,
        top_k=args.top_k,
    )
    print(
        f"Calibrated {result.query_name} on {Path(result.page_path).name} "
        f"in {result.elapsed_seconds:.3f}s"
    )
    for rank, h in enumerate(result.hits[: args.top_k], 1):
        print(f"  #{rank:2d} score={h.score:.4f} box=({h.x},{h.y},{h.w}x{h.h})")
    if expected is not None:
        print(f"Expected box {expected}: matched_rank={result.matched_rank}, best_iou={result.best_iou:.3f}")

    if args.sheet:
        out_sheet = build_calibration_sheet(
            [(result.query_name, args.query, result.hits)],
            output_path=args.sheet,
            top_n=min(3, len(result.hits)),
        )
        print(f"Saved calibration sheet -> {out_sheet}")
    return 0


def _cmd_match_font(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = FontIndex.from_font(args.font, max_chars=args.max_chars)
    print(f"Indexed {len(index)} glyphs from {args.font}")

    summary: dict[str, list[dict[str, object]]] = {}
    for q in args.queries:
        qpath = Path(q)
        qname = qpath.stem
        matches = index.match(qpath, top_k=args.top_k)
        summary[qname] = [m.to_dict() for m in matches]
        top_preview = ", ".join(f"{m.char}({m.score:.3f})" for m in matches[:10])
        print(f"{qname}: {top_preview}")
        if not args.no_sheets and matches:
            sheet_path = build_font_match_sheet(
                query_name=qname,
                query_image_path=qpath,
                matches=matches,
                font_index=index,
                output_path=out_dir / f"font_{qname}.png",
            )
            print(f"  Contact sheet -> {sheet_path}")

    json_path = out_dir / "font_matches.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved font matches -> {json_path}")
    return 0


def _cmd_fetch_corpus(args: argparse.Namespace) -> int:
    chars = _read_char_pool(args.chars, args.chars_file)
    if not chars:
        raise ValueError("Provide candidate characters via --chars or --chars-file.")

    client = ZiToolsClient(
        cache_dir=args.cache_dir,
        scripts=tuple(args.scripts),
        rate_limit_delay=args.delay,
    )
    entries_by_char = client.fetch_pool(
        chars, max_workers=args.workers, force_refresh=args.force_refresh
    )
    total_entries = sum(len(v) for v in entries_by_char.values())
    print(f"Loaded {total_entries} archaic glyph forms across {len(entries_by_char)} characters.")

    if args.queries:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary: dict[str, list[dict[str, object]]] = {}
        for q in args.queries:
            qpath = Path(q)
            qname = qpath.stem
            matches = match_corpus_entries(
                qpath,
                entries_by_char,
                top_k=args.top_k,
                max_per_char=args.max_per_char,
            )
            summary[qname] = [m.to_dict() for m in matches]
            print(f"\n=== {qname} corpus top {min(10, len(matches))} ===")
            for rank, m in enumerate(matches[:10], 1):
                print(f"  #{rank:2d} {m.char} [{m.script}:{m.glyph_id}] score={m.score:.4f}")
            if not args.no_sheets and matches:
                sheet_path = build_corpus_sheet(
                    query_name=qname,
                    query_image_path=qpath,
                    matches=matches,
                    output_path=out_dir / f"corpus_{qname}.png",
                )
                print(f"  Contact sheet -> {sheet_path}")
        json_path = out_dir / "corpus_matches.json"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved corpus matches -> {json_path}")
    return 0


def _resolve_engine(requested: str) -> str:
    if requested == "python":
        return "python"
    if requested == "rust":
        if not has_rust_engine():
            raise FileNotFoundError(
                "Requested `--engine rust` but compiled `epigraphy-rs` binary was not found. "
                "Build it with `cd rust && cargo build --release` or set EPIGRAPHY_RS_BIN."
            )
        return "rust"
    return "rust" if has_rust_engine() else "python"


def _resolve_query_sheet_path(base_out: Path, query_name: str, total_queries: int) -> Path:
    if total_queries <= 1:
        return base_out
    safe = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in query_name) or "query"
    stem = base_out.stem or "sheet"
    ext = base_out.suffix or ".png"
    return base_out.parent / f"{stem}_{safe}{ext}"


def _render_python_scan_contact_sheet(
    title: str,
    query_path: Path,
    hits: list[dict[str, object]],
    out_path: Path,
    *,
    cols: int = 8,
    limit: int = 48,
    mirror_enabled: bool = False,
) -> Path:
    from PIL import ImageDraw
    from epigraphy_kit.sheets import load_label_font

    cols = max(2, int(cols))
    shown = hits[:limit] if limit > 0 else hits
    tile_w, tile_h, pad, header_h = 140, 178, 12, 34
    total_tiles = 1 + len(shown)
    rows = (total_tiles + cols - 1) // cols
    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = header_h + pad + rows * (tile_h + pad)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (246, 246, 242))
    draw = ImageDraw.Draw(canvas)
    font_hdr = load_label_font(14, prefer_cjk=False)
    font_lbl = load_label_font(11, prefer_cjk=False)

    hdr_text = f"{title} ({len(shown)} HITS)" + (" [B=ORIG R=MIR]" if mirror_enabled else "")
    draw.text((pad, 9), hdr_text, fill=(28, 28, 34), font=font_hdr)

    def _paste_card(
        tx: int,
        ty: int,
        thumb: Image.Image,
        line1: str,
        line2: str,
        score: float,
        border_rgb: tuple[int, int, int],
        accent_rgb: tuple[int, int, int],
    ) -> None:
        draw.rectangle([tx, ty, tx + tile_w - 1, ty + tile_h - 1], fill=(255, 255, 255), outline=border_rgb, width=2)
        box_s = tile_w - 14
        iw, ih = thumb.size
        sc = min(box_s / max(1, iw), box_s / max(1, ih))
        nw, nh = max(1, min(box_s, int(round(iw * sc)))), max(1, min(box_s, int(round(ih * sc))))
        resized = thumb.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas.paste(resized, (tx + 7 + (box_s - nw) // 2, ty + 7 + (box_s - nh) // 2))
        bar_x, bar_y, bar_w = tx + 7, ty + box_s + 12, tile_w - 14
        draw.rectangle([bar_x, bar_y, bar_x + bar_w - 1, bar_y + 4], fill=(232, 232, 228))
        fw = max(0, min(bar_w, int(round(bar_w * max(0.0, min(1.0, score))))))
        if fw > 0:
            draw.rectangle([bar_x, bar_y, bar_x + fw - 1, bar_y + 4], fill=accent_rgb)
        draw.text((tx + 7, bar_y + 8), line1, fill=(28, 28, 34), font=font_lbl)
        draw.text((tx + 7, bar_y + 21), line2, fill=(72, 74, 82), font=font_lbl)

    with Image.open(query_path) as qim:
        q_rgb = qim.convert("RGB")
    _paste_card(
        pad,
        header_h + pad,
        q_rgb,
        "QUERY",
        query_path.stem[-18:],
        1.0,
        (40, 42, 48),
        (195, 45, 40),
    )

    page_cache: dict[str, Image.Image] = {}
    for idx, hit in enumerate(shown):
        t_idx = idx + 1
        r, c = divmod(t_idx, cols)
        tx = pad + c * (tile_w + pad)
        ty = header_h + pad + r * (tile_h + pad)
        p_path = str(hit["page_path"])
        if p_path not in page_cache:
            if len(page_cache) >= 32:
                page_cache.clear()
            with Image.open(p_path) as pim:
                page_cache[p_path] = pim.convert("RGB")
        pg = page_cache[p_path]
        pw, ph = pg.size
        hx, hy, hw, hh = int(hit["x"]), int(hit["y"]), int(hit["w"]), int(hit["h"])  # type: ignore[arg-type]
        cpad = max(4, min(24, int(round(max(hw, hh) * 0.18))))
        x0, y0 = max(0, hx - cpad), max(0, hy - cpad)
        x1, y1 = min(pw, hx + hw + cpad), min(ph, hy + hh + cpad)
        crop = pg.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
        is_mir = bool(hit.get("mirrored", False))
        ang_val = float(hit.get("angle", 0.0))  # type: ignore[arg-type]
        sc_val = float(hit["score"])  # type: ignore[arg-type]
        l1 = f"#{idx + 1:02d} {sc_val:.3f}" + (" [M]" if is_mir else "") + _format_angle_tag(ang_val)
        pg_name = str(hit["page"])
        l2 = f"..{pg_name[-16:]}" if len(pg_name) > 18 else pg_name
        accent = (210, 45, 45) if is_mir else (45, 105, 185)
        _paste_card(tx, ty, crop, l1, l2, sc_val, accent, accent)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _parse_angles_str(spec: str | None) -> list[float]:
    raw = (spec or "0").strip()
    angles: list[float] = []
    for tok in raw.replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        deg = float(tok)
        if not (-180.0 <= deg <= 180.0):
            raise ValueError(f"--angles values must be in [-180, 180], got {deg}")
        norm = 0.0 if abs(deg) < 1e-4 else deg
        if not any(abs(a - norm) < 1e-4 for a in angles):
            angles.append(norm)
    if not angles:
        raise ValueError("Provide at least one angle in --angles (e.g. '0' or '-8,0,8').")
    return angles


def _validate_chamfer_weight(weight: float) -> float:
    w = float(weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"--chamfer-weight must be in [0.0, 1.0], got {w}")
    return w


def _format_angle_tag(angle: float) -> str:
    if abs(angle) <= 1e-3:
        return ""
    rounded = round(angle)
    if abs(angle - rounded) < 1e-3:
        return f" [{int(rounded):+d}°]"
    return f" [{angle:+.1f}°]"


def _rotate_binary_mask_py(mask: np.ndarray, angle_deg: float) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if abs(angle_deg) < 1e-4:
        return arr
    ys, xs = np.where(arr)
    if ys.size == 0:
        return arr
    crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    from scipy import ndimage

    rotated = ndimage.rotate(
        crop.astype(np.float32),
        angle_deg,
        reshape=True,
        order=1,
        mode="constant",
        cval=0.0,
    ) >= 0.45
    rys, rxs = np.where(rotated)
    if rys.size == 0:
        return rotated
    return rotated[int(rys.min()) : int(rys.max()) + 1, int(rxs.min()) : int(rxs.max()) + 1]


def _normalize_mask_py(
    mask: np.ndarray,
    size: int = 48,
    *,
    preserve_aspect: bool = False,
) -> tuple[np.ndarray | None, float]:
    arr = np.asarray(mask, dtype=bool)
    ys, xs = np.where(arr)
    if ys.size < 10:
        return None, 1.0
    if preserve_aspect:
        return normalize_square(arr, size=size)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = arr[y0:y1, x0:x1]
    ch, cw = crop.shape
    aspect = float(cw) / float(max(1, ch))
    pad = max(1, size // 12)
    inner = max(4, size - 2 * pad)
    im = Image.fromarray((crop.astype(np.uint8) * 255)).resize(
        (inner, inner), Image.Resampling.BILINEAR
    )
    canvas = np.zeros((size, size), dtype=np.float32)
    canvas[pad : pad + inner, pad : pad + inner] = np.asarray(im, dtype=np.float32) / 255.0
    return canvas, aspect


def _chamfer_grid_py(norm_canvas: np.ndarray, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage

    fg_src = np.asarray(norm_canvas) > 0.35
    h, w = fg_src.shape
    fg = np.zeros((size, size), dtype=bool)
    ys, xs = np.where(fg_src)
    if ys.size > 0:
        dy = (ys * size) // max(1, h)
        dx = (xs * size) // max(1, w)
        fg[dy, dx] = True
    fg_flat = np.flatnonzero(fg)
    if fg_flat.size == 0:
        return np.full((size * size,), 1000.0, dtype=np.float32), fg_flat
    dt = ndimage.distance_transform_edt(~fg).astype(np.float32).ravel()
    return dt, fg_flat


def _chamfer_similarity_py(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    sigma: float = 3.5,
) -> float:
    dt_a, fg_a = a
    dt_b, fg_b = b
    if fg_a.size == 0 or fg_b.size == 0:
        return 0.0
    mean_ab = float(dt_b[fg_a].mean())
    mean_ba = float(dt_a[fg_b].mean())
    mean_bidir = 0.5 * (mean_ab + mean_ba)
    return float(max(0.0, min(1.0, np.exp(-mean_bidir / max(1e-3, sigma)))))


def _apply_register_weights_2d(arr: np.ndarray, top_weight: float, bot_weight: float) -> np.ndarray:
    tw = max(0.0, float(top_weight))
    bw = max(0.0, float(bot_weight))
    if abs(tw - bw) <= 1e-6:
        return arr
    h = arr.shape[0]
    row_w = np.empty((h, 1), dtype=np.float32)
    mid_lo = int(h * 3 // 7)
    mid_hi = int(h * 4 // 7)
    row_w[:mid_lo, 0] = np.sqrt(tw)
    row_w[mid_lo:mid_hi, 0] = np.sqrt(0.5 * (tw + bw))
    row_w[mid_hi:, 0] = np.sqrt(bw)
    return arr * row_w


def _cmd_match_codh(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _resolve_engine(getattr(args, "engine", "auto"))
    mirror = bool(getattr(args, "mirror", False))
    preserve_aspect = bool(getattr(args, "preserve_aspect", False))
    angles = _parse_angles_str(getattr(args, "angles", "0"))
    chamfer_weight = _validate_chamfer_weight(getattr(args, "chamfer_weight", 0.0))
    top_weight = float(getattr(args, "top_weight", 1.0))
    bot_weight = float(getattr(args, "bot_weight", 1.0))
    explicit_sheet = getattr(args, "sheet_out", None)
    sheet_cols = int(getattr(args, "sheet_cols", 6))
    sheet_limit = int(getattr(args, "sheet_limit", 48))

    if engine == "rust":
        expected_list = list(args.expected or [])
        summary_rs: dict[str, object] = {}
        n_queries = len(args.queries)
        for idx, q in enumerate(args.queries):
            qpath = Path(q)
            qname = qpath.stem
            exp_char = expected_list[idx] if idx < len(expected_list) else None
            if args.no_sheets:
                sheet_out = None
            elif explicit_sheet is not None:
                sheet_out = _resolve_query_sheet_path(Path(explicit_sheet), qname, n_queries)
            else:
                sheet_out = out_dir / f"codh_{qname}.png"
            report = run_rust_match_codh(
                qpath,
                args.zips,
                mode=getattr(args, "mode", "balanced"),
                top_k=args.top_k,
                max_per_char=args.max_per_char,
                chars=args.chars or None,
                chars_file=args.chars_file,
                expected=exp_char,
                color_query=args.color_query,
                mirror=mirror,
                preserve_aspect=preserve_aspect,
                angles=angles,
                chamfer_weight=chamfer_weight,
                top_weight=top_weight,
                bot_weight=bot_weight,
                threads=args.workers if args.workers and args.workers > 0 else 0,
                sheet_out=sheet_out,
                sheet_cols=sheet_cols,
                sheet_limit=sheet_limit,
            )
            matches = report.get("matches", [])
            exp_info = report.get("expected_rank")
            summary_rs[qname] = {
                "engine": "rust",
                "mode": report.get("mode", "balanced"),
                "mirror": report.get("mirror", mirror),
                "preserve_aspect": report.get("preserve_aspect", preserve_aspect),
                "angles": report.get("angles", angles),
                "chamfer_weight": report.get("chamfer_weight", chamfer_weight),
                "top_weight": report.get("top_weight", top_weight),
                "bot_weight": report.get("bot_weight", bot_weight),
                "scanned_entries": report.get("scanned_entries", 0),
                "elapsed_ms": report.get("elapsed_ms", 0.0),
                "glyphs_per_sec": report.get("glyphs_per_sec", 0.0),
                "expected": exp_char,
                "expected_rank": exp_info,
                "matches": matches,
            }
            exp_note = f" (expected '{exp_char}': {exp_info})" if exp_char else ""
            print(
                f"\n=== CODH [rust] {qname}{exp_note} "
                f"({report.get('scanned_entries', 0):,} entries in {report.get('elapsed_ms', 0.0):.1f}ms, "
                f"{report.get('glyphs_per_sec', 0.0):.1f} glyphs/s) ==="
            )
            for rank, m in enumerate(matches[:12], 1):
                mir_tag = " [M]" if m.get("mirrored") else ""
                ang_tag = _format_angle_tag(float(m.get("angle", 0.0)))
                print(
                    f"  #{rank:2d} {m['char']} [{m['book_name']}] score={m['score']:.4f}{mir_tag}{ang_tag}"
                )
            if sheet_out is not None and sheet_out.exists():
                print(f"  Contact sheet -> {sheet_out}")

        json_path = out_dir / "codh_matches.json"
        json_path.write_text(json.dumps(summary_rs, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved CODH matches -> {json_path}")
        return 0

    pool = _read_char_pool(args.chars, args.chars_file)
    char_pool = pool if pool else None

    index = CodhIndex.from_zips(
        args.zips,
        char_pool=char_pool,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )
    print(f"Indexed {len(index):,} skeletonized glyphs from {len(args.zips)} CODH archive(s).")

    expected_list = list(args.expected or [])
    summary: dict[str, object] = {}
    for idx, q in enumerate(args.queries):
        qpath = Path(q)
        qname = qpath.stem
        exp_char = expected_list[idx] if idx < len(expected_list) else None
        matches, exp_info, qthick = index.match_with_calibration(
            qpath,
            top_k=args.top_k,
            max_per_char=args.max_per_char,
            expected_char=exp_char,
            color_mode=args.color_query,
            load_images=not args.no_sheets,
        )
        summary[qname] = {
            "expected": exp_char,
            "expected_rank": exp_info,
            "matches": [m.to_dict() for m in matches],
        }
        exp_note = f" (expected '{exp_char}': {exp_info})" if exp_char else ""
        print(f"\n=== CODH {qname}{exp_note} ===")
        for rank, m in enumerate(matches[:12], 1):
            print(f"  #{rank:2d} {m.char} [{m.book_name}] score={m.score:.4f}")
        if not args.no_sheets and matches:
            sheet_path = build_codh_sheet(
                query_name=qname,
                query_image_path=qpath,
                matches=matches,
                output_path=out_dir / f"codh_{qname}.png",
                query_skeleton=qthick,
                max_items=args.top_k,
            )
            print(f"  Contact sheet -> {sheet_path}")

    json_path = out_dir / "codh_matches.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved CODH matches -> {json_path}")
    return 0


def _cmd_match_parts(args: argparse.Namespace) -> int:
    if not args.zips and not args.candidates_dir:
        raise ValueError("Provide candidate glyphs via --zips or --candidates-dir.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = _read_char_pool(args.chars, args.chars_file)
    char_pool = pool if pool else None

    codh_index: CodhIndex | None = None
    dir_candidates: list[PartCandidate] = []
    dir_paths: dict[str, Path] = {}

    if args.zips:
        codh_index = CodhIndex.from_zips(
            args.zips,
            char_pool=char_pool,
            workers=args.workers,
        )
        print(f"Loaded {len(codh_index):,} CODH archive entries for split-register matching.")
    else:
        cand_files = _collect_pages(Path(args.candidates_dir))
        for cp in cand_files:
            mask = binarize_color_glyph(cp)
            if mask is None:
                continue
            label = cp.stem
            ch = label[0] if len(label) == 1 else ""
            dir_candidates.append(
                PartCandidate(label=label, mask=mask, char=ch, source=cp.parent.name)
            )
            dir_paths[label] = cp
        print(f"Loaded {len(dir_candidates):,} candidate glyph images from {args.candidates_dir}.")

    def _load_part_image(match: PartMatch) -> Image.Image | None:
        if codh_index is not None and "zip_path" in match.metadata and "member" in match.metadata:
            import zipfile

            zp = str(match.metadata["zip_path"])
            mem = str(match.metadata["member"])
            with zipfile.ZipFile(zp, "r") as zf:
                import io

                with Image.open(io.BytesIO(zf.read(mem))) as im:
                    return im.convert("RGB")
        p = dir_paths.get(match.label)
        if p is not None and p.exists():
            with Image.open(p) as im:
                return im.convert("RGB")
        return None

    summary: dict[str, object] = {}
    for q in args.queries:
        qpath = Path(q)
        qname = qpath.stem
        if codh_index is not None:
            res = codh_index.match_split_register(
                qpath,
                upper_frac=args.upper_frac,
                lower_frac=args.lower_frac,
                upper_weight=args.upper_weight,
                lower_weight=args.lower_weight,
                top_k=args.top_k,
                max_per_char=args.max_per_char,
                color_mode=args.color_query,
            )
        else:
            res = match_split_register(
                qpath,
                dir_candidates,
                upper_frac=args.upper_frac,
                lower_frac=args.lower_frac,
                upper_weight=args.upper_weight,
                lower_weight=args.lower_weight,
                top_k=args.top_k,
                max_per_char=args.max_per_char,
                color_mode=args.color_query,
            )
        summary[qname] = res.to_dict()
        print(f"\n=== SPLIT-REGISTER {qname} ===")
        print(
            "  Upper: "
            + ", ".join(f"{h.char or h.label}({h.upper_score:.3f})" for h in res.upper_hits[:6])
        )
        print(
            "  Lower: "
            + ", ".join(f"{h.char or h.label}({h.lower_score:.3f})" for h in res.lower_hits[:6])
        )
        print(
            "  Joint: "
            + ", ".join(f"{h.char or h.label}({h.joint_score:.3f})" for h in res.joint_hits[:6])
        )
        if not args.no_sheets and (res.upper_hits or res.lower_hits or res.joint_hits):
            sheet_path = build_split_register_sheet(
                query_name=qname,
                query_image_path=qpath,
                result=res,
                output_path=out_dir / f"parts_{qname}.png",
                image_loader=_load_part_image,
                top_n=min(8, args.top_k),
            )
            print(f"  Contact sheet -> {sheet_path}")

    json_path = out_dir / "part_matches.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved split-register matches -> {json_path}")
    return 0


def _cmd_ids_search(args: argparse.Namespace) -> int:
    if args.ids_file:
        index = IdsIndex.from_file(args.ids_file)
    else:
        cache_path = (
            Path(args.cache_path)
            if args.cache_path
            else (Path.home() / ".cache" / "epigraphy-kit" / "ids.txt")
        )
        index = IdsIndex.load_or_download(
            cache_path,
            url=args.url,
            force_refresh=args.force_refresh,
        )

    matches = index.search(
        operators=args.operators,
        root_only=not args.anywhere,
        top=args.top,
        bottom=args.bottom,
        left=args.left,
        right=args.right,
        middle=args.middle,
        enclosing=args.enclosing,
        enclosed=args.enclosed,
        contains_all=args.contains_all,
        contains_any=args.contains_any,
        blocks=args.blocks,
        recursive=args.recursive,
        max_depth=args.max_depth,
        limit=args.limit,
    )
    print(f"Matched {len(matches)} character(s) out of {len(index):,} IDS entries.")
    if matches:
        preview = format_ids_results(matches[:25])
        print(preview)
        if len(matches) > 25:
            print(f"... ({len(matches) - 25} more)")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            out_path.write_text(
                json.dumps([m.to_dict() for m in matches], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        else:
            out_path.write_text("".join(m.char for m in matches) + "\n", encoding="utf-8")
        print(f"Saved results -> {out_path}")
    return 0


def _build_trace_sheet_from_rust_outputs(
    source_path: Path,
    contour_path: Path,
    report: dict[str, object],
    output_path: Path,
    scale: int,
) -> Path:
    from PIL import ImageDraw
    from epigraphy_kit.sheets import load_label_font

    with Image.open(contour_path) as cim:
        contour_im = cim.convert("RGB")
    panel_w, panel_h = contour_im.size
    with Image.open(source_path) as sim:
        src_zoom = sim.convert("RGB").resize((panel_w, panel_h), Image.Resampling.NEAREST)

    lines: list[str] = [
        "Bands: white <15% | cream 15-35% | orange 35-50% | red 50-65% | black >65% [rust]"
    ]
    for lp in report.get("loops", []):  # type: ignore[union-attr]
        lines.append(
            f"Loop [{lp['label']}]: min={lp['min_darkness']:.3f} p10={lp['p10_darkness']:.3f} "
            f"({lp['classification']})"
        )
    for ct in report.get("continuities", []):  # type: ignore[union-attr]
        lines.append(
            f"Continuity [{ct['label']}]: bottleneck={ct['bottleneck_darkness']:.3f} "
            f"mean={ct['mean_path_darkness']:.3f} len={ct['path_length']} "
            f"({'CONTINUOUS' if ct['is_continuous'] else 'BROKEN'})"
        )
    sb = report.get("stem_bars")
    if isinstance(sb, dict):
        pitch_txt = f"{sb['mean_pitch']:.1f}px" if sb.get("mean_pitch") is not None else "n/a"
        lines.append(
            f"Stem x={sb['stem_x']} (w={sb['baseline_stem_width']:.1f}px): "
            f"{sb['bar_count']} bars, mean_pitch={pitch_txt}, "
            f"protrudes_above_bar1={sb['stem_protrudes_above_bar1']} "
            f"({sb['protrusion_above_bar1_px']}px)"
        )

    pad = 16
    header_h = 34
    footer_h = 18 + len(lines) * 18
    sheet_w = max(560, panel_w * 2 + pad * 3)
    sheet_h = header_h + panel_h + footer_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (248, 248, 246))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(13, prefer_cjk=True)

    dr.text((pad, 9), f"Ink Forensic Trace [rust]: {source_path.name}", fill=(20, 20, 20), font=font)
    sheet.paste(src_zoom, (pad, header_h))
    sheet.paste(contour_im, (pad * 2 + panel_w, header_h))
    y_text = header_h + panel_h + 10
    for line in lines:
        dr.text((pad, y_text), line, fill=(35, 35, 35), font=font)
        y_text += 18
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def _cmd_trace_ink(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _resolve_engine(getattr(args, "engine", "auto"))

    if engine == "rust":
        contour_path = out_dir / f"{in_path.stem}_contours.png"
        json_path = out_dir / "trace_report.json"
        report = run_rust_trace_ink(
            in_path,
            color=args.color,
            bg_sigma=args.bg_sigma,
            scale=args.scale,
            loop_rois=args.loop_roi,
            ref_rois=args.ref_roi,
            continuities=args.continuity,
            connectivity=args.connectivity,
            stem_roi=args.stem_roi,
            detect_bars=args.detect_bars,
            bar_threshold=args.bar_threshold,
            json_out=json_path,
            contour_out=contour_path,
        )
        print(f"Saved ink contour map [rust] -> {contour_path}")
        if not args.no_sheet:
            sheet_path = _build_trace_sheet_from_rust_outputs(
                in_path,
                contour_path,
                report,
                out_dir / f"{in_path.stem}_trace_sheet.png",
                args.scale,
            )
            print(f"Saved forensic trace sheet -> {sheet_path}")
        print(f"Saved forensic trace JSON -> {json_path}")
        return 0

    cfg = InkMapConfig(
        bg_sigma=args.bg_sigma,
        color_mode=args.color,
    )
    darkness = compute_ink_darkness_map(in_path, cfg)

    ref_rois = [tuple(int(v) for v in r) for r in (args.ref_roi or [])]
    loops: list[LoopOpennessResult] = []
    for idx, roi in enumerate(args.loop_roi or [], 1):
        res = measure_loop_openness(
            darkness,
            tuple(int(v) for v in roi),
            reference_rois=ref_rois or None,
            label=f"loop_{idx}",
        )
        loops.append(res)
        print(
            f"Loop #{idx} {res.roi}: min={res.min_darkness:.4f} p10={res.p10_darkness:.4f} "
            f"-> {res.classification}"
        )

    continuities: list[StrokeContinuityResult] = []
    for idx, pair in enumerate(args.continuity or [], 1):
        x0, y0, x1, y1 = (int(v) for v in pair)
        res = score_stroke_continuity(
            darkness,
            (x0, y0),
            (x1, y1),
            connectivity=args.connectivity,
            label=f"path_{idx}",
        )
        continuities.append(res)
        print(
            f"Continuity #{idx} ({x0},{y0})->({x1},{y1}): "
            f"bottleneck={res.bottleneck_darkness:.4f} mean={res.mean_path_darkness:.4f} "
            f"len={res.path_length} continuous={res.is_continuous}"
        )

    bar_profile: StemBarProfile | None = None
    if args.stem_roi is not None or args.detect_bars:
        stem_roi = tuple(int(v) for v in args.stem_roi) if args.stem_roi is not None else None
        bar_profile = detect_horizontal_bars(
            darkness,
            stem_roi=stem_roi,
            darkness_threshold=args.bar_threshold,
        )
        pitch_str = f"{bar_profile.mean_pitch:.2f}px" if bar_profile.mean_pitch is not None else "n/a"
        print(
            f"Stem x={bar_profile.stem_x} (w={bar_profile.baseline_stem_width:.2f}px): "
            f"{len(bar_profile.bars)} bars, mean_pitch={pitch_str}, "
            f"protrudes_above_bar1={bar_profile.stem_protrudes_above_bar1} "
            f"({bar_profile.protrusion_above_bar1_px}px)"
        )

    contour_path = out_dir / f"{in_path.stem}_contours.png"
    render_ink_contours(
        darkness,
        scale=args.scale,
        overlay_paths=[c.path for c in continuities if c.path] or None,
        overlay_rois=(
            [lp.roi for lp in loops] + ([bar_profile.stem_roi] if bar_profile else [])
        )
        or None,
        overlay_bars=bar_profile.bars if bar_profile else None,
        output_path=contour_path,
    )
    print(f"Saved ink contour map -> {contour_path}")

    if not args.no_sheet:
        sheet_path = build_ink_trace_sheet(
            in_path,
            darkness,
            out_dir / f"{in_path.stem}_trace_sheet.png",
            title=f"Ink Forensic Trace: {in_path.name}",
            loops=loops or None,
            continuities=continuities or None,
            bar_profile=bar_profile,
            scale=args.scale,
        )
        print(f"Saved forensic trace sheet -> {sheet_path}")

    report = {
        "input": str(in_path),
        "shape": [int(darkness.shape[0]), int(darkness.shape[1])],
        "loops": [lp.to_dict() for lp in loops],
        "continuities": [ct.to_dict(include_path=False) for ct in continuities],
        "stem_bars": bar_profile.to_dict() if bar_profile is not None else None,
    }
    json_path = out_dir / "trace_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved forensic trace JSON -> {json_path}")
    return 0


def _cmd_overlay_compare(args: argparse.Namespace) -> int:
    if not args.candidates and not args.candidates_dir and not args.zips:
        raise ValueError("Provide candidates via --candidates, --candidates-dir, or --zips.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qpath = Path(args.query)

    mask_box = tuple(float(v) for v in args.mask_box) if args.mask_box else None
    cfg = OverlayConfig(
        size=args.size,
        blur_sigma=args.blur_sigma,
        split_ratio=args.split_ratio,
        mask_box=mask_box,
        mask_target=args.mask_target,
        rank_by=args.rank_by,
    )

    comparisons: list[OverlayComparison] = []
    if args.candidates:
        for cp_str in args.candidates:
            cp = Path(cp_str)
            label = cp.stem
            ch = label[0] if len(label) == 1 else ""
            comparisons.append(
                compare_stroke_overlay(
                    qpath,
                    cp,
                    label=label,
                    char=ch,
                    source=cp.parent.name,
                    config=cfg,
                    query_color_mode=args.color_query,
                    candidate_color_mode=True,
                )
            )
        comparisons.sort(key=lambda r: r.score.sort_value(cfg.rank_by), reverse=True)
        comparisons = comparisons[: args.top_k]
    elif args.candidates_dir:
        comparisons = rank_overlay_folder(
            qpath,
            args.candidates_dir,
            config=cfg,
            top_k=args.top_k,
            query_color_mode=args.color_query,
            load_images=not args.no_sheet,
        )
    else:
        pool = _read_char_pool(args.chars, args.chars_file)
        comparisons = rank_overlay_codh(
            qpath,
            args.zips,
            char_pool=pool or None,
            config=cfg,
            top_k=args.top_k,
            max_per_char=args.max_per_char,
            query_color_mode=args.color_query,
            load_images=not args.no_sheet,
        )

    print(f"\n=== OVERLAY COMPARE {qpath.stem} (ranked by {cfg.rank_by}) ===")
    for rank, comp in enumerate(comparisons, 1):
        sc = comp.score
        split_txt = ""
        if sc.split_ratio is not None and sc.above_split_cosine is not None and sc.below_split_cosine is not None:
            split_txt = f" above={sc.above_split_cosine:.4f} below={sc.below_split_cosine:.4f}"
        print(
            f"  #{rank:2d} {sc.label} full={sc.full_cosine:.4f} "
            f"bands=({sc.top_cosine:.3f}/{sc.mid_cosine:.3f}/{sc.bot_cosine:.3f}){split_txt}"
        )
        if args.save_individual:
            ov = render_red_cyan_overlay(
                comp.query_strokes,
                comp.candidate_strokes,
                split_ratio=sc.split_ratio,
                mask_box=sc.mask_box,
            )
            ov.save(out_dir / f"overlay_{rank:02d}_{sc.label}.png")

    if not args.no_sheet and comparisons:
        sheet_path = build_overlay_comparison_sheet(
            qpath,
            comparisons,
            out_dir / f"overlay_{qpath.stem}.png",
            query_name=qpath.stem,
            max_items=args.top_k,
        )
        print(f"Saved overlay comparison sheet -> {sheet_path}")

    json_path = out_dir / "overlay_scores.json"
    json_path.write_text(
        json.dumps([c.score.to_dict() for c in comparisons], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved overlay scores JSON -> {json_path}")
    return 0


def _cmd_fetch_wiki_page(args: argparse.Namespace) -> int:
    if not args.category and not args.file:
        raise ValueError("Provide either --category (to list volumes) or --file (to inspect/fetch).")

    client = WikimediaCommonsClient(
        user_agent=args.user_agent,
        rate_limit_delay=args.delay,
    )

    if args.category:
        volumes = client.list_category_volumes(
            args.category,
            pdf_only=not args.all_files,
            limit=args.limit,
            include_metadata=args.include_metadata,
        )
        print(f"Found {len(volumes)} volume(s) in {args.category}:")
        for idx, vol in enumerate(volumes, 1):
            meta = ""
            if vol.page_count is not None:
                meta += f" pages={vol.page_count}"
            if vol.size_bytes is not None:
                meta += f" size={vol.size_bytes / (1024 * 1024):.1f}MB"
            print(f"  {idx:3d}. {vol.title}{meta}")
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(
                json.dumps([v.to_dict() for v in volumes], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Saved volume list JSON -> {jp}")
        return 0

    if args.info_only or not args.pages:
        vol = client.get_volume_info(args.file)
        print(
            f"{vol.title}: pages={vol.page_count}, dim={vol.width}x{vol.height}, "
            f"size={vol.size_bytes} bytes, mime={vol.mime}"
        )
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(vol.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved volume metadata JSON -> {jp}")
        return 0

    pages = parse_page_spec(args.pages)
    if len(pages) == 1 and args.output:
        rendered = [
            client.fetch_page(
                args.file,
                page=pages[0],
                output_path=args.output,
                width=args.width,
                overwrite=args.overwrite,
            )
        ]
    else:
        out_dir = Path(args.out_dir or "wikimedia_pages")
        rendered = client.fetch_pages(
            args.file,
            pages=pages,
            output_dir=out_dir,
            width=args.width,
            overwrite=args.overwrite,
        )

    for item in rendered:
        status = "cached" if item.from_cache else "downloaded"
        print(
            f"Page {item.page} ({item.thumb_width}x{item.thumb_height}, {status}) -> {item.output_path}"
        )

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps([r.to_dict() for r in rendered], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved fetch metadata JSON -> {jp}")
    return 0


def _parse_crop_box_str(spec: str | None) -> tuple[float, float, float, float] | None:
    if not spec:
        return None
    parts = [p for p in spec.replace(":", ",").replace(" ", ",").split(",") if p]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 floats x0,y0,x1,y1 for --crop-box, got {spec!r}")
    x0, y0, x1, y1 = (float(v) for v in parts)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"--crop-box coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {spec!r}")
    return x0, y0, x1, y1


def _cmd_segment_scan(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _resolve_engine(args.engine)
    json_path = out_dir / "segment_scan.json"
    parsed_crop = _parse_crop_box_str(args.crop_box)
    mirror = bool(getattr(args, "mirror", False))
    preserve_aspect = bool(getattr(args, "preserve_aspect", False))
    angles = _parse_angles_str(getattr(args, "angles", "0"))
    chamfer_weight = _validate_chamfer_weight(getattr(args, "chamfer_weight", 0.0))
    top_weight = float(getattr(args, "top_weight", 1.0))
    bot_weight = float(getattr(args, "bot_weight", 1.0))
    sheet_out = getattr(args, "sheet_out", None)
    sheet_cols = int(getattr(args, "sheet_cols", 8))
    sheet_limit = int(getattr(args, "sheet_limit", 48))

    if top_weight < 0.0 or bot_weight < 0.0 or (top_weight + bot_weight) <= 1e-6:
        raise ValueError("Register weights must be >= 0.0 with at least one > 0.0.")

    if engine == "rust":
        report = run_rust_segment_scan(
            args.pages_dir,
            args.queries,
            mode=args.mode,
            top_k=args.top_k,
            color_query=args.color_query,
            mirror=mirror,
            preserve_aspect=preserve_aspect,
            angles=angles,
            chamfer_weight=chamfer_weight,
            top_weight=top_weight,
            bot_weight=bot_weight,
            dilate_radius=args.dilate_radius,
            min_width=args.min_width,
            max_width=args.max_width,
            min_height=args.min_height,
            max_height=args.max_height,
            min_fill=args.min_fill,
            max_fill=args.max_fill,
            min_aspect=args.min_aspect,
            max_aspect=args.max_aspect,
            crop_box=parsed_crop,
            page_from=args.page_from,
            page_to=args.page_to,
            max_per_page=args.max_per_page,
            polarity=args.polarity,
            threads=args.threads,
            json_out=json_path,
            sheet_out=sheet_out,
            sheet_cols=sheet_cols,
            sheet_limit=sheet_limit,
        )
        print(
            f"Scanned {report['pages_scanned']}/{report.get('pages_total_found', report['pages_scanned'])} page(s), "
            f"{report['components_extracted']} component(s) in {report['elapsed_ms']:.1f}ms "
            f"[rust, polarity={report.get('polarity', args.polarity)}, mirror={report.get('mirror', mirror)}, "
            f"aspect={'letterbox' if report.get('preserve_aspect', preserve_aspect) else 'stretch'}, "
            f"chamfer={report.get('chamfer_weight', chamfer_weight):.2f}, "
            f"w={report.get('top_weight', top_weight):.2f}/{report.get('bot_weight', bot_weight):.2f}]"
        )
        for qr in report.get("results", []):
            print(f"=== {qr['query_name']} (top {min(10, len(qr['hits']))}) ===")
            for rank, h in enumerate(qr["hits"][:10], 1):
                fill_txt = f" fill={h['fill_ratio']:.2f}" if "fill_ratio" in h else ""
                mir_tag = " [M]" if h.get("mirrored") else ""
                ang_tag = _format_angle_tag(float(h.get("angle", 0.0)))
                print(
                    f"  #{rank:2d} {h['page']} score={h['score']:.4f}{mir_tag}{ang_tag} "
                    f"box=({h['x']},{h['y']},{h['w']}x{h['h']}){fill_txt}"
                )
        print(f"Saved segment-scan JSON -> {json_path}")
        if sheet_out is not None:
            print(f"Saved segment-scan contact sheet(s) -> {sheet_out}")
        return 0

    # Pure-Python fallback via connected-component / woodblock segmentation + descriptor batch scoring
    import math
    import time
    from scipy import ndimage
    from epigraphy_kit.features import compute_glyph_descriptor, score_descriptor_batch
    from epigraphy_kit.preprocess import extract_artifact_mask, load_grayscale

    t0 = time.perf_counter()
    all_pages = _collect_pages(Path(args.pages_dir))
    if not all_pages:
        raise ValueError(f"No page images found in {args.pages_dir}")

    start_1 = max(1, args.page_from or 1)
    end_1 = args.page_to if args.page_to is not None else len(all_pages)
    if start_1 > end_1:
        raise ValueError(f"Invalid page range: --page-from ({start_1}) > --page-to ({end_1})")
    pages = all_pages[start_1 - 1 : end_1]
    if not pages:
        raise ValueError("No pages matched the requested --page-from / --page-to slice.")

    min_w = args.min_width if args.min_width is not None else 14
    max_w = args.max_width if args.max_width is not None else 220
    min_h = args.min_height if args.min_height is not None else 14
    max_h = args.max_height if args.max_height is not None else 220
    min_fill = args.min_fill if args.min_fill is not None else 0.0
    max_fill = args.max_fill if args.max_fill is not None else 0.65
    min_asp = args.min_aspect if args.min_aspect is not None else 0.25
    max_asp = args.max_aspect if args.max_aspect is not None else 4.0

    seg_records: list[tuple[Path, tuple[int, int, int, int], float, float, int]] = []
    descs_fine = []
    descs_coarse = []
    descs_grad = []
    aspects = []
    cand_chamfers: list[tuple[np.ndarray, np.ndarray]] = []

    for p in pages:
        lum = load_grayscale(p)
        if args.polarity == "light":
            lum = 255.0 - lum
        ph, pw = lum.shape
        off_x, off_y = 0, 0
        if parsed_crop is not None:
            cx0 = min(pw - 1, max(0, int(math.floor(parsed_crop[0] * pw))))
            cy0 = min(ph - 1, max(0, int(math.floor(parsed_crop[1] * ph))))
            cx1 = min(pw, max(cx0 + 1, int(math.ceil(parsed_crop[2] * pw))))
            cy1 = min(ph, max(cy0 + 1, int(math.ceil(parsed_crop[3] * ph))))
            lum = lum[cy0:cy1, cx0:cx1]
            off_x, off_y = cx0, cy0

        bg = ndimage.gaussian_filter(lum, sigma=16.0)
        ink = np.clip((bg - lum - 10.0) / 55.0, 0.0, 1.0)
        clean = ink >= 0.28
        if args.dilate_radius > 0:
            struct = np.ones((2 * args.dilate_radius + 1, 2 * args.dilate_radius + 1), dtype=bool)
            dilated = ndimage.binary_dilation(clean, structure=struct)
        else:
            dilated = clean

        lbl, n_comp = ndimage.label(dilated, structure=np.ones((3, 3), dtype=int))
        slices = ndimage.find_objects(lbl)
        for sl in slices:
            if sl is None:
                continue
            ys, xs = sl
            bw = xs.stop - xs.start
            bh = ys.stop - ys.start
            if bw < min_w or bw > max_w or bh < min_h or bh > max_h:
                continue
            asp = float(bw) / float(bh)
            if asp < min_asp or asp > max_asp:
                continue
            crop = clean[ys, xs]
            ink_px = int(crop.sum())
            if ink_px < 24:
                continue
            fill = float(ink_px) / float(bw * bh)
            if fill < min_fill or fill > max_fill:
                continue
            norm, norm_asp = _normalize_mask_py(crop, size=48, preserve_aspect=preserve_aspect)
            if norm is None:
                continue
            weighted_norm = _apply_register_weights_2d(norm.astype(np.float32), top_weight, bot_weight)
            d = compute_glyph_descriptor(weighted_norm)
            bbox = (off_x + xs.start, off_y + ys.start, off_x + xs.stop, off_y + ys.stop)
            seg_records.append((p, bbox, norm_asp, fill, ink_px))
            descs_fine.append(d.blur_fine)
            descs_coarse.append(d.blur_coarse)
            descs_grad.append(d.grad_orient)
            aspects.append(norm_asp)
            if chamfer_weight > 0.0:
                cand_chamfers.append(_chamfer_grid_py(norm))

    results = []
    for q in args.queries:
        qpath = Path(q)
        qmask = binarize_color_glyph(qpath) if args.color_query else extract_artifact_mask(qpath)
        hits_list = []
        if qmask is not None and seg_records:
            mf = np.vstack(descs_fine)
            mc = np.vstack(descs_coarse)
            mg = np.vstack(descs_grad)
            ma = np.asarray(aspects, dtype=np.float32)

            best_scores = np.full(len(seg_records), -np.inf, dtype=np.float32)
            best_mirrored = np.zeros(len(seg_records), dtype=bool)
            best_angles = np.zeros(len(seg_records), dtype=np.float32)
            best_chamfer = np.zeros(len(seg_records), dtype=np.float32)

            orientations = [(qmask, False)]
            if mirror:
                orientations.append((np.fliplr(qmask), True))

            for base_mask, is_mir in orientations:
                for ang in angles:
                    rmask = _rotate_binary_mask_py(base_mask, ang)
                    qnorm, qasp = _normalize_mask_py(rmask, size=48, preserve_aspect=preserve_aspect)
                    if qnorm is None:
                        continue
                    q_weighted = _apply_register_weights_2d(
                        qnorm.astype(np.float32), top_weight, bot_weight
                    )
                    sc_vec = score_descriptor_batch(mf, mc, mg, ma, q_weighted, qasp)
                    csim_vec: np.ndarray | None = None
                    if chamfer_weight > 0.0:
                        q_cg = _chamfer_grid_py(qnorm)
                        csim_vec = np.asarray(
                            [_chamfer_similarity_py(q_cg, cc) for cc in cand_chamfers],
                            dtype=np.float32,
                        )
                        sc_vec = (1.0 - chamfer_weight) * sc_vec + chamfer_weight * csim_vec
                    better = sc_vec > best_scores
                    best_scores = np.where(better, sc_vec, best_scores)
                    best_mirrored = np.where(better, is_mir, best_mirrored)
                    best_angles = np.where(better, float(ang), best_angles)
                    if csim_vec is not None:
                        best_chamfer = np.where(better, csim_vec, best_chamfer)

            order = np.argsort(-best_scores)
            per_page: dict[str, int] = {}
            for idx in order:
                if not np.isfinite(best_scores[int(idx)]):
                    continue
                p, (x0, y0, x1, y1), asp, fill, ink_px = seg_records[int(idx)]
                p_str = str(p)
                if args.max_per_page > 0 and per_page.get(p_str, 0) >= args.max_per_page:
                    continue
                per_page[p_str] = per_page.get(p_str, 0) + 1
                sc = round(float(best_scores[int(idx)]), 4)
                hit_obj: dict[str, object] = {
                    "page": p.stem,
                    "page_path": p_str,
                    "x": x0,
                    "y": y0,
                    "w": x1 - x0,
                    "h": y1 - y0,
                    "score": sc,
                    "full_score": sc,
                    "top_score": sc,
                    "bot_score": sc,
                    "aspect": round(float(asp), 3),
                    "fill_ratio": round(float(fill), 3),
                    "ink_pixels": ink_px,
                    "mirrored": bool(best_mirrored[int(idx)]),
                    "angle": float(best_angles[int(idx)]),
                }
                if chamfer_weight > 0.0:
                    hit_obj["chamfer_score"] = round(float(best_chamfer[int(idx)]), 4)
                hits_list.append(hit_obj)
                if len(hits_list) >= args.top_k:
                    break
        results.append({"query": str(qpath), "query_name": qpath.stem, "hits": hits_list})

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report_py = {
        "engine": "python",
        "pages_dir": str(args.pages_dir),
        "mode": args.mode,
        "polarity": args.polarity,
        "mirror": mirror,
        "preserve_aspect": preserve_aspect,
        "angles": angles,
        "chamfer_weight": chamfer_weight,
        "top_weight": top_weight,
        "bot_weight": bot_weight,
        "pages_total_found": len(all_pages),
        "pages_scanned": len(pages),
        "components_extracted": len(seg_records),
        "elapsed_ms": elapsed_ms,
        "pages_per_sec": round(len(pages) / max(1e-6, elapsed_ms / 1000.0), 1),
        "results": results,
    }
    json_path.write_text(json.dumps(report_py, indent=2, ensure_ascii=False), encoding="utf-8")
    if sheet_out is not None:
        total_q = len(results)
        for qr in results:
            target = _resolve_query_sheet_path(Path(sheet_out), str(qr["query_name"]), total_q)
            _render_python_scan_contact_sheet(
                f"SEGMENT-SCAN: {qr['query_name']}",
                Path(str(qr["query"])),
                qr["hits"],  # type: ignore[arg-type]
                target,
                cols=sheet_cols,
                limit=sheet_limit,
                mirror_enabled=mirror,
            )
            print(f"Saved segment-scan contact sheet -> {target}")
    print(f"Scanned {len(pages)}/{len(all_pages)} page(s) in {elapsed_ms:.1f}ms [python] -> {json_path}")
    return 0


def _parse_scales_str(spec: str) -> list[tuple[int, int]]:
    scales: list[tuple[int, int]] = []
    for tok in spec.replace(" ", ",").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if "x" not in tok:
            raise ValueError(f"Invalid scale {tok!r}; expected WxH (e.g. 56x64).")
        ws, hs = tok.split("x", 1)
        w, h = int(ws), int(hs)
        if w < 12 or h < 12:
            raise ValueError(f"Scale {tok!r} too small (minimum 12x12).")
        scales.append((w, h))
    if not scales:
        raise ValueError("Provide at least one WxH scale in --scales.")
    return scales


def _bbox_iou_xywh(a: dict[str, object], b: dict[str, object]) -> float:
    ax, ay, aw, ah = int(a["x"]), int(a["y"]), int(a["w"]), int(a["h"])  # type: ignore[arg-type]
    bx, by, bw, bh = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])  # type: ignore[arg-type]
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _cmd_window_scan(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_out) if args.json_out else ((out_dir or Path(".")) / "window_scan.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    engine = _resolve_engine(args.engine)
    parsed_crop = _parse_crop_box_str(args.crop_box)
    scales = _parse_scales_str(args.scales)
    strip_lines = not args.no_strip_lines
    mirror = bool(getattr(args, "mirror", False))
    preserve_aspect = bool(getattr(args, "preserve_aspect", False))
    angles = _parse_angles_str(getattr(args, "angles", "0"))
    chamfer_weight = _validate_chamfer_weight(getattr(args, "chamfer_weight", 0.0))
    top_weight = float(getattr(args, "top_weight", 1.0))
    bot_weight = float(getattr(args, "bot_weight", 1.0))
    sheet_out = getattr(args, "sheet_out", None)
    sheet_cols = int(getattr(args, "sheet_cols", 8))
    sheet_limit = int(getattr(args, "sheet_limit", 48))

    if top_weight < 0.0 or bot_weight < 0.0 or (top_weight + bot_weight) <= 1e-6:
        raise ValueError("Register weights must be >= 0.0 with at least one > 0.0.")

    if engine == "rust":
        report = run_rust_window_scan(
            args.pages_dir,
            args.queries,
            scales=scales,
            stride=args.stride,
            min_fill=args.min_fill,
            max_fill=args.max_fill,
            max_border_ink=args.max_border_ink,
            strip_lines=strip_lines,
            nms_iou=args.nms_iou,
            max_per_page=args.max_per_page,
            crop_box=parsed_crop,
            page_from=args.page_from,
            page_to=args.page_to,
            polarity=args.polarity,
            mode=args.mode,
            color_query=args.color_query,
            mirror=mirror,
            preserve_aspect=preserve_aspect,
            angles=angles,
            chamfer_weight=chamfer_weight,
            top_weight=top_weight,
            bot_weight=bot_weight,
            top_k=args.top_k,
            threads=args.threads,
            json_out=json_path,
            sheet_out=sheet_out,
            sheet_cols=sheet_cols,
            sheet_limit=sheet_limit,
        )
        print(
            f"Window-scanned {report['pages_scanned']}/{report.get('pages_total_found', report['pages_scanned'])} page(s) "
            f"({report['windows_evaluated']} eval / {report['windows_scored']} scored) in {report['elapsed_ms']:.1f}ms "
            f"[rust, polarity={report.get('polarity', args.polarity)}, mirror={report.get('mirror', mirror)}, "
            f"aspect={'letterbox' if report.get('preserve_aspect', preserve_aspect) else 'stretch'}, "
            f"chamfer={report.get('chamfer_weight', chamfer_weight):.2f}, "
            f"w={report.get('top_weight', top_weight):.2f}/{report.get('bot_weight', bot_weight):.2f}]"
        )
        for qr in report.get("results", []):
            print(f"=== {qr['query_name']} (top {min(10, len(qr['hits']))}) ===")
            for rank, h in enumerate(qr["hits"][:10], 1):
                mir_tag = " [M]" if h.get("mirrored") else ""
                ang_tag = _format_angle_tag(float(h.get("angle", 0.0)))
                print(
                    f"  #{rank:2d} {h['page']} score={h['score']:.4f}{mir_tag}{ang_tag} "
                    f"box=({h['x']},{h['y']},{h['w']}x{h['h']}) scale={h['scale_w']}x{h['scale_h']} fill={h['fill_ratio']:.2f}"
                )
        print(f"Saved window-scan JSON -> {json_path}")
        if sheet_out is not None:
            print(f"Saved window-scan contact sheet(s) -> {sheet_out}")
        return 0

    # Pure-Python fallback via 2D NumPy integral image + descriptor scoring + IoU NMS
    import math
    import time
    from scipy import ndimage
    from epigraphy_kit.features import compute_glyph_descriptor, score_descriptor_batch
    from epigraphy_kit.preprocess import extract_artifact_mask, load_grayscale

    t0 = time.perf_counter()
    all_pages = _collect_pages(Path(args.pages_dir))
    if not all_pages:
        raise ValueError(f"No page images found in {args.pages_dir}")

    start_1 = max(1, args.page_from or 1)
    end_1 = args.page_to if args.page_to is not None else len(all_pages)
    if start_1 > end_1:
        raise ValueError(f"Invalid page range: --page-from ({start_1}) > --page-to ({end_1})")
    pages = all_pages[start_1 - 1 : end_1]
    if not pages:
        raise ValueError("No pages matched the requested --page-from / --page-to slice.")

    stride = args.stride if args.stride is not None else max(4, min(min(w, h) for w, h in scales) // 4)
    q_prepared: list[tuple[Path, str, list[tuple[np.ndarray, float, bool, float, tuple[np.ndarray, np.ndarray] | None]]]] = []
    for q in args.queries:
        qpath = Path(q)
        qmask = binarize_color_glyph(qpath) if args.color_query else extract_artifact_mask(qpath)
        if qmask is None:
            raise ValueError(f"Query glyph has too few foreground pixels: {qpath}")
        orientations = [(qmask, False)]
        if mirror:
            orientations.append((np.fliplr(qmask), True))
        variants = []
        for base_mask, is_mir in orientations:
            for ang in angles:
                rmask = _rotate_binary_mask_py(base_mask, ang)
                qnorm, qasp = _normalize_mask_py(rmask, size=48, preserve_aspect=preserve_aspect)
                if qnorm is None:
                    continue
                q_weighted = _apply_register_weights_2d(
                    qnorm.astype(np.float32), top_weight, bot_weight
                )
                q_cg = _chamfer_grid_py(qnorm) if chamfer_weight > 0.0 else None
                variants.append((q_weighted, qasp, is_mir, float(ang), q_cg))
        if not variants:
            raise ValueError(f"Query glyph has too few foreground pixels: {qpath}")
        q_prepared.append((qpath, qpath.stem, variants))

    merged_hits: list[list[dict[str, object]]] = [[] for _ in q_prepared]
    total_eval = 0
    total_scored = 0

    for p in pages:
        lum = load_grayscale(p)
        if args.polarity == "light":
            lum = 255.0 - lum
        ph, pw = lum.shape
        off_x, off_y = 0, 0
        if parsed_crop is not None:
            cx0 = min(pw - 1, max(0, int(math.floor(parsed_crop[0] * pw))))
            cy0 = min(ph - 1, max(0, int(math.floor(parsed_crop[1] * ph))))
            cx1 = min(pw, max(cx0 + 1, int(math.ceil(parsed_crop[2] * pw))))
            cy1 = min(ph, max(cy0 + 1, int(math.ceil(parsed_crop[3] * ph))))
            lum = lum[cy0:cy1, cx0:cx1]
            off_x, off_y = cx0, cy0

        bg = ndimage.gaussian_filter(lum, sigma=16.0)
        ink = np.clip((bg - lum - 10.0) / 55.0, 0.0, 1.0)
        mask = ink >= 0.28
        mh, mw = mask.shape

        # 2D summed-area table
        sat = np.zeros((mh + 1, mw + 1), dtype=np.int32)
        sat[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int32), axis=0), axis=1)

        win_meta: list[tuple[int, int, int, int, int, int, float, float, float, int]] = []
        d_fine, d_coarse, d_grad, d_asp = [], [], [], []
        win_norms: list[np.ndarray] = []

        for sw, sh in scales:
            if sw > mw or sh > mh:
                continue
            win_area = float(sw * sh)
            bw = 2
            border_area = float(sw * sh - max(0, sw - 2 * bw) * max(0, sh - 2 * bw))
            min_iw = max(8, sw // 3)
            min_ih = max(8, sh // 3)
            for y in range(0, mh - sh + 1, stride):
                for x in range(0, mw - sw + 1, stride):
                    total_eval += 1
                    ink_cnt = int(sat[y + sh, x + sw] - sat[y, x + sw] - sat[y + sh, x] + sat[y, x])
                    fill = ink_cnt / win_area
                    if fill < args.min_fill or fill > args.max_fill:
                        continue
                    if sw > 2 * bw and sh > 2 * bw and border_area > 0:
                        inner_cnt = int(
                            sat[y + sh - bw, x + sw - bw]
                            - sat[y + bw, x + sw - bw]
                            - sat[y + sh - bw, x + bw]
                            + sat[y + bw, x + bw]
                        )
                        border_ink = (ink_cnt - inner_cnt) / border_area
                    else:
                        border_ink = 0.0
                    if args.max_border_ink < 0.999 and border_ink > args.max_border_ink:
                        continue
                    crop = mask[y : y + sh, x : x + sw]
                    ys, xs = np.where(crop)
                    if ys.size < 12:
                        continue
                    iy0, iy1 = int(ys.min()), int(ys.max()) + 1
                    ix0, ix1 = int(xs.min()), int(xs.max()) + 1
                    iw, ih = ix1 - ix0, iy1 - iy0
                    if iw < min_iw or ih < min_ih:
                        continue
                    norm, asp = _normalize_mask_py(
                        crop[iy0:iy1, ix0:ix1], size=48, preserve_aspect=preserve_aspect
                    )
                    if norm is None:
                        continue
                    total_scored += 1
                    weighted_norm = _apply_register_weights_2d(norm.astype(np.float32), top_weight, bot_weight)
                    desc = compute_glyph_descriptor(weighted_norm)
                    d_fine.append(desc.blur_fine)
                    d_coarse.append(desc.blur_coarse)
                    d_grad.append(desc.grad_orient)
                    d_asp.append(asp)
                    if chamfer_weight > 0.0:
                        win_norms.append(norm)
                    win_meta.append(
                        (off_x + x + ix0, off_y + y + iy0, iw, ih, sw, sh, asp, fill, border_ink, ink_cnt)
                    )

        if not win_meta:
            continue
        mf = np.vstack(d_fine)
        mc = np.vstack(d_coarse)
        mg = np.vstack(d_grad)
        ma = np.asarray(d_asp, dtype=np.float32)
        cand_chamfer_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for q_idx, (_, _, variants) in enumerate(q_prepared):
            best_scores = np.full(len(win_meta), -np.inf, dtype=np.float32)
            best_mirrored = np.zeros(len(win_meta), dtype=bool)
            best_angles = np.zeros(len(win_meta), dtype=np.float32)
            best_chamfer = np.zeros(len(win_meta), dtype=np.float32)

            for q_weighted, qasp, is_mir, ang, q_cg in variants:
                sc_vec = score_descriptor_batch(mf, mc, mg, ma, q_weighted, qasp)
                csim_vec: np.ndarray | None = None
                if chamfer_weight > 0.0 and q_cg is not None:
                    # Stage B Chamfer: evaluate Chamfer only on candidates passing Stage A margin
                    csim_vec = np.zeros(len(win_meta), dtype=np.float32)
                    stage_thr = -1.0 if chamfer_weight >= 0.99 else 0.05
                    blended = sc_vec * (1.0 - chamfer_weight)
                    for c_idx in range(len(win_meta)):
                        if sc_vec[c_idx] >= stage_thr:
                            cc = cand_chamfer_cache.get(c_idx)
                            if cc is None:
                                cc = _chamfer_grid_py(win_norms[c_idx])
                                cand_chamfer_cache[c_idx] = cc
                            cs = _chamfer_similarity_py(q_cg, cc)
                            csim_vec[c_idx] = cs
                            blended[c_idx] = (1.0 - chamfer_weight) * sc_vec[c_idx] + chamfer_weight * cs
                    sc_vec = blended

                better = sc_vec > best_scores
                best_scores = np.where(better, sc_vec, best_scores)
                best_mirrored = np.where(better, is_mir, best_mirrored)
                best_angles = np.where(better, ang, best_angles)
                if csim_vec is not None:
                    best_chamfer = np.where(better, csim_vec, best_chamfer)

            raw_hits: list[dict[str, object]] = []
            for idx, (hx, hy, hw, hh, sw, sh, asp, fill, bink, icnt) in enumerate(win_meta):
                sc = round(float(best_scores[idx]), 4)
                hit_obj: dict[str, object] = {
                    "page": p.stem,
                    "page_path": str(p),
                    "x": hx,
                    "y": hy,
                    "w": hw,
                    "h": hh,
                    "scale_w": sw,
                    "scale_h": sh,
                    "score": sc,
                    "full_score": sc,
                    "top_score": sc,
                    "bot_score": sc,
                    "aspect": round(float(asp), 3),
                    "fill_ratio": round(float(fill), 3),
                    "border_ink": round(float(bink), 3),
                    "ink_pixels": icnt,
                    "mirrored": bool(best_mirrored[idx]),
                    "angle": float(best_angles[idx]),
                }
                if chamfer_weight > 0.0:
                    hit_obj["chamfer_score"] = round(float(best_chamfer[idx]), 4)
                raw_hits.append(hit_obj)
            raw_hits.sort(key=lambda h: float(h["score"]), reverse=True)  # type: ignore[arg-type]
            kept: list[dict[str, object]] = []
            for cand in raw_hits:
                if any(_bbox_iou_xywh(k, cand) >= args.nms_iou for k in kept):
                    continue
                kept.append(cand)
                if args.max_per_page > 0 and len(kept) >= args.max_per_page:
                    break
            merged_hits[q_idx].extend(kept)

    results = []
    for (qpath, qname, _), hits in zip(q_prepared, merged_hits):
        hits.sort(key=lambda h: float(h["score"]), reverse=True)  # type: ignore[arg-type]
        results.append({"query": str(qpath), "query_name": qname, "hits": hits[: args.top_k]})

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report_py = {
        "engine": "python",
        "pages_dir": str(args.pages_dir),
        "mode": args.mode,
        "polarity": args.polarity,
        "mirror": mirror,
        "preserve_aspect": preserve_aspect,
        "angles": angles,
        "chamfer_weight": chamfer_weight,
        "top_weight": top_weight,
        "bot_weight": bot_weight,
        "scales": [f"{w}x{h}" for w, h in scales],
        "stride": stride,
        "pages_total_found": len(all_pages),
        "pages_scanned": len(pages),
        "windows_evaluated": total_eval,
        "windows_scored": total_scored,
        "elapsed_ms": elapsed_ms,
        "pages_per_sec": round(len(pages) / max(1e-6, elapsed_ms / 1000.0), 1),
        "results": results,
    }
    json_path.write_text(json.dumps(report_py, indent=2, ensure_ascii=False), encoding="utf-8")
    if sheet_out is not None:
        total_q = len(results)
        for qr in results:
            target = _resolve_query_sheet_path(Path(sheet_out), str(qr["query_name"]), total_q)
            _render_python_scan_contact_sheet(
                f"WINDOW-SCAN: {qr['query_name']}",
                Path(str(qr["query"])),
                qr["hits"],  # type: ignore[arg-type]
                target,
                cols=sheet_cols,
                limit=sheet_limit,
                mirror_enabled=mirror,
            )
            print(f"Saved window-scan contact sheet -> {target}")
    print(f"Window-scanned {len(pages)}/{len(all_pages)} page(s) in {elapsed_ms:.1f}ms [python] -> {json_path}")
    return 0


def _cmd_rust_bench(args: argparse.Namespace) -> int:
    bin_path = find_rust_binary()
    if bin_path is None:
        raise FileNotFoundError(
            "Compiled `epigraphy-rs` binary not found. Build it with:\n"
            "  cd rust && cargo build --release"
        )
    rust_report = run_rust_bench(
        n=args.n,
        threads=args.threads,
        rust_bin=bin_path,
    )
    print(
        f"Rust engine ({bin_path}, N={rust_report['n_glyphs']}, {rust_report['threads']} threads):\n"
        f"  Single-thread : {rust_report['single_thread_glyphs_per_sec']:>10.1f} glyphs/sec "
        f"({rust_report['single_thread_ms']:.2f} ms)\n"
        f"  Rayon parallel: {rust_report['parallel_glyphs_per_sec']:>10.1f} glyphs/sec "
        f"({rust_report['parallel_ms']:.2f} ms, {rust_report['parallel_speedup']:.2f}x scaling)"
    )

    payload: dict[str, object] = {"rust": rust_report}
    if args.compare_python:
        import time
        from epigraphy_kit.skeleton_match import (
            SkeletonConfig,
            compute_skeleton_descriptor,
            normalize_stretch_skeleton,
            split_register_masks,
        )

        size = 64
        yy, xx = np.mgrid[0:size, 0:size]
        templates = []
        for seed in range(64):
            img = (238.0 - ((xx + yy) / (2.0 * size)) * 18.0).astype(np.float32)
            sx, sy = seed % 5, (seed // 5) % 5
            img[8 + sy : 12 + sy, 8 + sx : 54 - sx] = 24.0
            img[12 + sy : 54 - sy, 10 + sx : 14 + sx] = 24.0
            img[12 + sy : 54 - sy, 50 - sx : 54 - sx] = 24.0
            img[12 + sy : 54 - sy, 30:34] = 24.0
            for b in range(2 + (seed % 3)):
                by = 20 + b * 11 + (seed % 3)
                if by + 3 < size - 6:
                    img[by : by + 3, 14:50] = 24.0
            templates.append(img)

        cfg = SkeletonConfig()
        py_n = max(1, int(args.python_n))
        t0 = time.perf_counter()
        for i in range(py_n):
            m = binarize_color_glyph(templates[i % 64])
            if m is None:
                continue
            th, _ = normalize_stretch_skeleton(m, cfg)
            if th is not None:
                compute_skeleton_descriptor(th, cfg)
            up, lo = split_register_masks(m)
            if up is not None:
                thu, _ = normalize_stretch_skeleton(up, cfg)
                if thu is not None:
                    compute_skeleton_descriptor(thu, cfg)
            if lo is not None:
                thl, _ = normalize_stretch_skeleton(lo, cfg)
                if thl is not None:
                    compute_skeleton_descriptor(thl, cfg)
        dt = max(1e-6, time.perf_counter() - t0)
        py_gps = py_n / dt
        speedup_st = rust_report["single_thread_glyphs_per_sec"] / py_gps
        speedup_par = rust_report["parallel_glyphs_per_sec"] / py_gps
        payload["python"] = {
            "n_glyphs": py_n,
            "elapsed_ms": round(dt * 1000.0, 2),
            "glyphs_per_sec": round(py_gps, 1),
            "rust_single_thread_speedup": round(speedup_st, 2),
            "rust_parallel_speedup": round(speedup_par, 2),
        }
        print(
            f"Python baseline (N={py_n}, 1 thread): {py_gps:>10.1f} glyphs/sec ({dt * 1000.0:.2f} ms)\n"
            f"  Rust speedup  : {speedup_st:.2f}x (1-thread) | {speedup_par:.2f}x (Rayon parallel)"
        )

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved benchmark JSON -> {jp}")
    return 0


class _EpigraphyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass allowing negative angle lists like `--angles -8,0,8`."""

    @staticmethod
    def _normalize_argv(args: Sequence[str] | None) -> list[str] | None:
        if args is None:
            return None
        items = list(args)
        out: list[str] = []
        i = 0
        while i < len(items):
            tok = items[i]
            if tok == "--angles" and i + 1 < len(items):
                nxt = items[i + 1]
                if nxt.startswith("-") and len(nxt) > 1 and (nxt[1].isdigit() or nxt[1] == "."):
                    out.append(f"--angles={nxt}")
                    i += 2
                    continue
            out.append(tok)
            i += 1
        return out

    def parse_known_args(self, args=None, namespace=None):  # type: ignore[override]
        return super().parse_known_args(self._normalize_argv(args), namespace)


def build_parser() -> argparse.ArgumentParser:
    parser = _EpigraphyArgumentParser(
        prog="epigraphy-kit",
        description=(
            "Historical Chinese epigraphy & woodblock glyph-matching toolkit: "
            "illumination-compensated ink extraction, segmentation-free FFT ZNCC scanning "
            "with multi-glyph co-occurrence, skeleton-normalized 8-orientation CODH matching, "
            "split-register part matching, CJK IDS structural search, native-pixel ink-density "
            "forensics, red-on-cyan stroke overlay comparison, Wikimedia Commons HD plate "
            "fetching, seal font indexing, and cached archaic corpus matching."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. extract
    p_ext = sub.add_parser(
        "extract",
        help="Extract illumination-compensated ink from an artifact photo or woodblock page.",
    )
    p_ext.add_argument("input", help="Path to source image.")
    p_ext.add_argument("-o", "--output", required=True, help="Output PNG path for extracted ink.")
    p_ext.add_argument(
        "--mode",
        choices=("artifact", "page"),
        default="artifact",
        help="Extraction mode: curved/unevenly lit artifact or aged woodblock page.",
    )
    p_ext.add_argument(
        "--square-size",
        type=int,
        default=None,
        help="Optional output size to aspect-preserving square-normalize the extracted glyph.",
    )
    p_ext.add_argument(
        "--comparison-sheet",
        default=None,
        help="Optional path to save a side-by-side raw vs extracted comparison PNG.",
    )
    p_ext.set_defaults(func=_cmd_extract)

    # 2. scan-woodblock
    p_scan = sub.add_parser(
        "scan-woodblock",
        help="Scan woodblock or rubbing pages via 5-channel FFT ZNCC and rank page co-occurrence.",
    )
    p_scan.add_argument("--queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_scan.add_argument("--pages-dir", default=None, help="Directory of woodblock page images.")
    p_scan.add_argument("--pdf", default=None, help="Optional PDF archive to render via pdftoppm.")
    p_scan.add_argument("--dpi", type=int, default=85, help="PDF rendering DPI (default: 85).")
    p_scan.add_argument("--first-page", type=int, default=None, help="First PDF page to render.")
    p_scan.add_argument("--last-page", type=int, default=None, help="Last PDF page to render.")
    p_scan.add_argument("--out-dir", required=True, help="Output directory for JSON and contact sheets.")
    p_scan.add_argument("--heights", type=int, nargs="+", default=[24, 29], help="Template heights in px.")
    p_scan.add_argument(
        "--aspect-factors",
        type=float,
        nargs="+",
        default=[0.88, 1.04],
        help="Aspect tolerance multipliers.",
    )
    p_scan.add_argument("--min-score", type=float, default=0.35, help="Minimum ZNCC score threshold.")
    p_scan.add_argument(
        "--ink-mass-ratio",
        type=float,
        default=0.35,
        help="Minimum window ink mass as fraction of template ink mass.",
    )
    p_scan.add_argument(
        "--max-ink-mass-ratio",
        type=float,
        default=None,
        help="Optional maximum window ink mass multiplier (e.g. 2.2) to reject solid rubbing blocks.",
    )
    p_scan.add_argument("--nms-radius", type=int, default=18, help="Spatial NMS radius in pixels.")
    p_scan.add_argument("--top-k", type=int, default=30, help="Global top-K detections to retain.")
    p_scan.add_argument(
        "--cooccurrence",
        action="store_true",
        help="Always include multi-glyph page co-occurrence rankings (enabled automatically for 2+ queries).",
    )
    p_scan.add_argument(
        "--cooccurrence-top-k",
        type=int,
        default=20,
        help="Number of top co-occurrence pages to report (default: 20; 0 disables).",
    )
    p_scan.add_argument(
        "--cooccurrence-min-score",
        type=float,
        default=0.0,
        help="Minimum per-query hit score to count toward page co-occurrence.",
    )
    p_scan.add_argument("--workers", type=int, default=4, help="Worker processes (default: 4).")
    p_scan.add_argument("--no-sheets", action="store_true", help="Skip contact sheet PNG generation.")
    p_scan.set_defaults(func=_cmd_scan_woodblock)

    # 3. calibrate
    p_cal = sub.add_parser(
        "calibrate",
        help="Run single-page ground-truth calibration on a known query/page pair.",
    )
    p_cal.add_argument("--query", required=True, help="Query glyph image path.")
    p_cal.add_argument("--page", required=True, help="Target woodblock page image path.")
    p_cal.add_argument("--heights", type=int, nargs="+", default=[22, 28, 34], help="Template heights in px.")
    p_cal.add_argument(
        "--aspect-factors",
        type=float,
        nargs="+",
        default=[0.95, 1.05],
        help="Aspect tolerance multipliers.",
    )
    p_cal.add_argument("--ink-mass-ratio", type=float, default=0.35, help="Ink-mass gate ratio.")
    p_cal.add_argument(
        "--max-ink-mass-ratio",
        type=float,
        default=None,
        help="Optional upper ink-mass gate multiplier.",
    )
    p_cal.add_argument("--nms-radius", type=int, default=16, help="NMS radius in pixels.")
    p_cal.add_argument(
        "--expected-box",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional ground-truth bounding box (x y w h) to evaluate rank & IoU.",
    )
    p_cal.add_argument("--iou-threshold", type=float, default=0.25, help="IoU threshold for match.")
    p_cal.add_argument("--top-k", type=int, default=10, help="Number of top page peaks to report.")
    p_cal.add_argument("--sheet", default=None, help="Optional output PNG for visual calibration sheet.")
    p_cal.set_defaults(func=_cmd_calibrate)

    # 4. match-font
    p_font = sub.add_parser(
        "match-font",
        help="Index a TTF/OTF seal or archaic script font and match query glyph images.",
    )
    p_font.add_argument("--font", required=True, help="Path to TrueType/OpenType (.ttf/.otf) font.")
    p_font.add_argument("--queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_font.add_argument("--out-dir", required=True, help="Output directory for JSON and contact sheets.")
    p_font.add_argument("--top-k", type=int, default=24, help="Top matches per query.")
    p_font.add_argument("--max-chars", type=int, default=None, help="Optional limit on indexed chars.")
    p_font.add_argument("--no-sheets", action="store_true", help="Skip contact sheet PNG generation.")
    p_font.set_defaults(func=_cmd_match_font)

    # 5. fetch-corpus
    p_corp = sub.add_parser(
        "fetch-corpus",
        help="Fetch cached archaic glyph forms from zi.tools and optionally match queries.",
    )
    p_corp.add_argument("--chars", default="", help="String of candidate CJK characters to fetch.")
    p_corp.add_argument("--chars-file", default=None, help="UTF-8 text file of candidate characters.")
    p_corp.add_argument("--cache-dir", required=True, help="Local JSON cache directory.")
    p_corp.add_argument("--out-dir", default="corpus_out", help="Output directory for matches & sheets.")
    p_corp.add_argument(
        "--scripts",
        nargs="+",
        default=list(DEFAULT_SCRIPTS),
        help="Script categories to retain (e.g. chuanchao jinwen chujian).",
    )
    p_corp.add_argument("--queries", nargs="*", default=None, help="Optional query glyph image(s) to match.")
    p_corp.add_argument("--top-k", type=int, default=24, help="Top corpus matches per query.")
    p_corp.add_argument("--max-per-char", type=int, default=3, help="Max variants per character in top-K.")
    p_corp.add_argument("--workers", type=int, default=4, help="Polite thread pool size (default: 4).")
    p_corp.add_argument("--delay", type=float, default=0.15, help="Delay between network requests in seconds.")
    p_corp.add_argument("--force-refresh", action="store_true", help="Ignore existing cache files.")
    p_corp.add_argument("--no-sheets", action="store_true", help="Skip contact sheet PNG generation.")
    p_corp.set_defaults(func=_cmd_fetch_corpus)

    # 6. match-codh
    p_codh = sub.add_parser(
        "match-codh",
        help="Stream & match queries against ROIS-DS CODH Tensho ZIP archives via skeleton HOG.",
    )
    p_codh.add_argument("--zips", nargs="+", required=True, help="Path(s) to CODH Tensho TE*.zip archives.")
    p_codh.add_argument("--queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_codh.add_argument("--out-dir", required=True, help="Output directory for JSON and contact sheets.")
    p_codh.add_argument("--chars", default="", help="Optional target CJK character pool string.")
    p_codh.add_argument("--chars-file", default=None, help="Optional UTF-8 file of candidate characters.")
    p_codh.add_argument(
        "--expected",
        nargs="*",
        default=None,
        help="Optional expected calibration char(s) corresponding to --queries.",
    )
    p_codh.add_argument("--top-k", type=int, default=30, help="Top matches per query (default: 30).")
    p_codh.add_argument("--max-per-char", type=int, default=2, help="Max variants per character in top-K.")
    p_codh.add_argument(
        "--color-query",
        action="store_true",
        help="Use min(R,G,B) color binarization for vermilion red seal queries.",
    )
    p_codh.add_argument(
        "--mirror",
        action="store_true",
        help="Score every candidate against both original and horizontally mirrored (`反書`) query.",
    )
    p_codh.add_argument(
        "--preserve-aspect",
        action="store_true",
        help="Preserve glyph aspect ratio via centered letterbox normalization instead of square stretching.",
    )
    p_codh.add_argument(
        "--angles",
        default="0",
        help="Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).",
    )
    p_codh.add_argument(
        "--chamfer-weight",
        type=float,
        default=0.0,
        help="Blend weight in [0.0, 1.0] for bidirectional Chamfer contour similarity (default: 0.0 = disabled).",
    )
    p_codh.add_argument(
        "--top-weight",
        type=float,
        default=1.0,
        help="Upper-register spatial & blend weight (default: 1.0).",
    )
    p_codh.add_argument(
        "--bot-weight",
        type=float,
        default=1.0,
        help="Lower-register spatial & blend weight (default: 1.0).",
    )
    p_codh.add_argument("--workers", type=int, default=4, help="Worker processes/threads (default: 4).")
    p_codh.add_argument("--chunk-size", type=int, default=1200, help="Archive members per worker chunk.")
    p_codh.add_argument(
        "--mode",
        choices=("full", "top", "bot", "balanced"),
        default="balanced",
        help="Register scoring mode when using the Rust engine (default: balanced).",
    )
    p_codh.add_argument(
        "--engine",
        choices=("auto", "rust", "python"),
        default="auto",
        help="Execution engine: auto-detect compiled epigraphy-rs or force rust/python (default: auto).",
    )
    p_codh.add_argument(
        "--sheet-out",
        default=None,
        help="Optional explicit path for visual contact sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for multiple).",
    )
    p_codh.add_argument("--sheet-cols", type=int, default=6, help="Contact-sheet column count (default: 6).")
    p_codh.add_argument("--sheet-limit", type=int, default=48, help="Max hits per contact sheet (default: 48).")
    p_codh.add_argument("--no-sheets", action="store_true", help="Skip contact sheet PNG generation.")
    p_codh.set_defaults(func=_cmd_match_codh)

    # 7. match-parts
    p_parts = sub.add_parser(
        "match-parts",
        help="Split-register (upper/lower overlapping) skeleton matching over CODH ZIPs or an image dir.",
    )
    p_parts.add_argument("--queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_parts.add_argument("--zips", nargs="*", default=None, help="CODH Tensho TE*.zip archive(s).")
    p_parts.add_argument("--candidates-dir", default=None, help="Directory of candidate glyph images.")
    p_parts.add_argument("--chars", default="", help="Optional CJK character pool filter (for --zips).")
    p_parts.add_argument("--chars-file", default=None, help="Optional UTF-8 character pool file.")
    p_parts.add_argument("--out-dir", required=True, help="Output directory for JSON and contact sheets.")
    p_parts.add_argument("--upper-frac", type=float, default=0.55, help="Upper register height fraction.")
    p_parts.add_argument("--lower-frac", type=float, default=0.55, help="Lower register height fraction.")
    p_parts.add_argument("--upper-weight", type=float, default=0.50, help="Joint weight for upper register.")
    p_parts.add_argument("--lower-weight", type=float, default=0.50, help="Joint weight for lower register.")
    p_parts.add_argument("--top-k", type=int, default=12, help="Top hits per register band.")
    p_parts.add_argument("--max-per-char", type=int, default=2, help="Max variants per character per band.")
    p_parts.add_argument(
        "--color-query",
        action="store_true",
        help="Use min(R,G,B) color binarization for vermilion red seal queries.",
    )
    p_parts.add_argument("--workers", type=int, default=4, help="Worker processes (for --zips).")
    p_parts.add_argument("--no-sheets", action="store_true", help="Skip contact sheet PNG generation.")
    p_parts.set_defaults(func=_cmd_match_parts)

    # 8. ids-search
    p_ids = sub.add_parser(
        "ids-search",
        help="Search CJK Unicode characters by structural IDS decomposition (cjkvi-ids ids.txt).",
    )
    p_ids.add_argument("--ids-file", default=None, help="Path to local cjkvi-ids ids.txt file.")
    p_ids.add_argument(
        "--cache-path",
        default=None,
        help="Local cache path for auto-downloading ids.txt (defaults to ~/.cache/epigraphy-kit/ids.txt).",
    )
    p_ids.add_argument("--url", default=DEFAULT_CJKVI_IDS_URL, help="Download URL for ids.txt.")
    p_ids.add_argument("--force-refresh", action="store_true", help="Re-download ids.txt to cache.")
    p_ids.add_argument("--operators", default=None, help="IDC layout operator(s), e.g. '⿱⿳' or '⿸'.")
    p_ids.add_argument(
        "--anywhere",
        action="store_true",
        help="Match --operators anywhere inside the IDS tree rather than only at the root.",
    )
    p_ids.add_argument("--top", default=None, help="Required top component(s) for ⿱/⿳/⿵.")
    p_ids.add_argument("--bottom", default=None, help="Required bottom component(s) for ⿱/⿳/⿶.")
    p_ids.add_argument("--left", default=None, help="Required left component(s) for ⿰/⿲/⿷.")
    p_ids.add_argument("--right", default=None, help="Required right component(s) for ⿰/⿲/⿼.")
    p_ids.add_argument("--middle", default=None, help="Required middle component(s) for ⿲/⿳.")
    p_ids.add_argument("--enclosing", default=None, help="Required outer/enclosing component(s) for ⿸/⿴/etc.")
    p_ids.add_argument("--enclosed", default=None, help="Required inner/enclosed component(s) for ⿸/⿴/etc.")
    p_ids.add_argument("--contains-all", default=None, help="All listed components must appear.")
    p_ids.add_argument("--contains-any", default=None, help="At least one listed component must appear.")
    p_ids.add_argument(
        "--blocks",
        nargs="+",
        default=None,
        help=f"Unicode CJK blocks to include ({', '.join(UNICODE_CJK_BLOCKS.keys())}).",
    )
    p_ids.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively expand component characters through the IDS table.",
    )
    p_ids.add_argument("--max-depth", type=int, default=4, help="Maximum recursive expansion depth.")
    p_ids.add_argument("--limit", type=int, default=None, help="Maximum number of matches to return.")
    p_ids.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path (.txt character pool for --chars-file, or .json for full records).",
    )
    p_ids.set_defaults(func=_cmd_ids_search)

    # 9. trace-ink
    p_trace = sub.add_parser(
        "trace-ink",
        help="Native-pixel ink darkness contours, loop openness, maximin continuity, and stem-bar forensics.",
    )
    p_trace.add_argument("input", help="Path to source glyph/artifact image.")
    p_trace.add_argument("-o", "--out-dir", required=True, help="Output directory for contours, sheet & JSON.")
    p_trace.add_argument("--color", action="store_true", help="Use min(R,G,B) channel for vermilion red ink.")
    p_trace.add_argument("--bg-sigma", type=float, default=None, help="Override Gaussian background sigma.")
    p_trace.add_argument("--scale", type=int, default=4, help="Nearest-neighbor zoom factor (default: 4).")
    p_trace.add_argument(
        "--loop-roi",
        action="append",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Candidate loop ROI (x0 y0 x1 y1) to test enclosed-counter openness. Repeatable.",
    )
    p_trace.add_argument(
        "--ref-roi",
        action="append",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Reference known open-counter ROI (x0 y0 x1 y1) for contrast calibration. Repeatable.",
    )
    p_trace.add_argument(
        "--continuity",
        action="append",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Two native pixel points (x0 y0 x1 y1) to score maximin Dijkstra ink continuity. Repeatable.",
    )
    p_trace.add_argument(
        "--connectivity",
        type=int,
        choices=(4, 8),
        default=8,
        help="Grid connectivity for maximin continuity search (default: 8).",
    )
    p_trace.add_argument(
        "--stem-roi",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Vertical stem ROI (x0 y0 x1 y1) for horizontal crossbar & stem-protrusion analysis.",
    )
    p_trace.add_argument(
        "--detect-bars",
        action="store_true",
        help="Run horizontal crossbar detection across the full image if --stem-roi is omitted.",
    )
    p_trace.add_argument(
        "--bar-threshold",
        type=float,
        default=0.35,
        help="Ink darkness threshold for horizontal bar detection (default: 0.35).",
    )
    p_trace.add_argument("--no-sheet", action="store_true", help="Skip side-by-side forensic trace sheet.")
    p_trace.add_argument(
        "--engine",
        choices=("auto", "rust", "python"),
        default="auto",
        help="Execution engine: auto-detect compiled epigraphy-rs or force rust/python (default: auto).",
    )
    p_trace.set_defaults(func=_cmd_trace_ink)

    # 10. overlay-compare
    p_ov = sub.add_parser(
        "overlay-compare",
        help="Shoulder-split red-on-cyan thinned-stroke overlays, component ablation, and 3-band cosine ranking.",
    )
    p_ov.add_argument("--query", required=True, help="Path to query glyph image.")
    p_ov.add_argument("--candidates", nargs="*", default=None, help="Explicit candidate glyph image path(s).")
    p_ov.add_argument("--candidates-dir", default=None, help="Directory of candidate glyph images.")
    p_ov.add_argument("--zips", nargs="*", default=None, help="CODH Tensho TE*.zip archive(s).")
    p_ov.add_argument("--chars", default="", help="Optional CJK character pool filter (for --zips).")
    p_ov.add_argument("--chars-file", default=None, help="Optional UTF-8 file of candidate characters.")
    p_ov.add_argument("--out-dir", required=True, help="Output directory for overlays, sheet & JSON.")
    p_ov.add_argument(
        "--split-ratio",
        type=float,
        default=None,
        help="Optional horizontal register split ratio in [0.05, 0.95] (e.g. 0.42) for above/below cosine.",
    )
    p_ov.add_argument(
        "--mask-box",
        type=float,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="Optional normalized ablation mask box (x0 y0 x1 y1 in [0, 1]) to zero out a component.",
    )
    p_ov.add_argument(
        "--mask-target",
        choices=("both", "query", "candidate"),
        default="both",
        help="Which glyph(s) receive --mask-box ablation (default: both).",
    )
    p_ov.add_argument(
        "--rank-by",
        choices=("full", "band_mean", "above_split", "below_split", "top", "mid", "bot"),
        default="full",
        help="Cosine similarity metric used to rank candidates (default: full).",
    )
    p_ov.add_argument("--size", type=int, default=96, help="Normalized canvas size (default: 96).")
    p_ov.add_argument("--blur-sigma", type=float, default=2.0, help="Gaussian soft-blur sigma (default: 2.0).")
    p_ov.add_argument("--top-k", type=int, default=12, help="Top candidates to retain (default: 12).")
    p_ov.add_argument("--max-per-char", type=int, default=2, help="Max variants per char for CODH ZIPs.")
    p_ov.add_argument("--color-query", action="store_true", help="Use min(R,G,B) binarization for red seal query.")
    p_ov.add_argument("--save-individual", action="store_true", help="Also save per-candidate overlay PNGs.")
    p_ov.add_argument("--no-sheet", action="store_true", help="Skip composite overlay comparison sheet.")
    p_ov.set_defaults(func=_cmd_overlay_compare)

    # 11. fetch-wiki-page
    p_wiki = sub.add_parser(
        "fetch-wiki-page",
        help="Inspect Wikimedia Commons woodblock PDF categories/volumes and download single HD pages.",
    )
    p_wiki.add_argument("--category", default=None, help="Wikimedia Commons category to list volumes from.")
    p_wiki.add_argument("--all-files", action="store_true", help="Include non-PDF files when listing --category.")
    p_wiki.add_argument(
        "--include-metadata",
        action="store_true",
        help="Query page counts and file sizes when listing --category.",
    )
    p_wiki.add_argument("--limit", type=int, default=50, help="Max volumes to list from --category.")
    p_wiki.add_argument("--file", default=None, help="Wikimedia Commons file title (e.g. 'File:...pdf').")
    p_wiki.add_argument("--info-only", action="store_true", help="Only query volume page count & dimensions.")
    p_wiki.add_argument("--pages", default=None, help="1-based page spec to fetch, e.g. '12' or '12,15-17'.")
    p_wiki.add_argument("--width", type=int, default=2400, help="Requested HD render width in px (default: 2400).")
    p_wiki.add_argument("-o", "--output", default=None, help="Output file path when fetching a single page.")
    p_wiki.add_argument("--out-dir", default=None, help="Output directory when fetching multiple pages.")
    p_wiki.add_argument("--overwrite", action="store_true", help="Re-download even if local output file exists.")
    p_wiki.add_argument("--user-agent", default=DEFAULT_WIKIMEDIA_USER_AGENT, help="Wikimedia API User-Agent.")
    p_wiki.add_argument("--delay", type=float, default=0.25, help="Polite delay between requests in seconds.")
    p_wiki.add_argument("--json-out", default=None, help="Optional path to save JSON metadata report.")
    p_wiki.set_defaults(func=_cmd_fetch_wiki_page)

    # 12. segment-scan
    p_seg = sub.add_parser(
        "segment-scan",
        help="Connected-component woodblock page segmentation + batch 4-orientation descriptor matching (Rust accelerated).",
    )
    p_seg.add_argument("--pages-dir", required=True, help="Directory of woodblock page images.")
    p_seg.add_argument("--queries", "--query", dest="queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_seg.add_argument("--out-dir", required=True, help="Output directory for segment_scan.json.")
    p_seg.add_argument(
        "--mode",
        choices=("full", "top", "bot", "balanced"),
        default="balanced",
        help="Register scoring mode (default: balanced).",
    )
    p_seg.add_argument("--top-k", "--top", dest="top_k", type=int, default=50, help="Top matches per query (default: 50).")
    p_seg.add_argument("--color-query", action="store_true", help="Use min(R,G,B) binarization for vermilion queries.")
    p_seg.add_argument(
        "--mirror",
        action="store_true",
        help="Score every component against both original and horizontally mirrored (`反書`) query.",
    )
    p_seg.add_argument(
        "--preserve-aspect",
        action="store_true",
        help="Preserve glyph aspect ratio via centered letterbox normalization instead of square stretching.",
    )
    p_seg.add_argument(
        "--angles",
        default="0",
        help="Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).",
    )
    p_seg.add_argument(
        "--chamfer-weight",
        type=float,
        default=0.0,
        help="Blend weight in [0.0, 1.0] for bidirectional Chamfer contour similarity (default: 0.0 = disabled).",
    )
    p_seg.add_argument("--top-weight", type=float, default=1.0, help="Upper-register spatial & blend weight (default: 1.0).")
    p_seg.add_argument("--bot-weight", type=float, default=1.0, help="Lower-register spatial & blend weight (default: 1.0).")
    p_seg.add_argument("--dilate-radius", type=int, default=2, help="Morphological dilation radius in px (default: 2).")
    p_seg.add_argument("--min-width", type=int, default=None, help="Minimum component width in px (default: 14).")
    p_seg.add_argument("--max-width", type=int, default=None, help="Maximum component width in px (default: 220).")
    p_seg.add_argument("--min-height", type=int, default=None, help="Minimum component height in px (default: 14).")
    p_seg.add_argument("--max-height", type=int, default=None, help="Maximum component height in px (default: 220).")
    p_seg.add_argument("--min-fill", type=float, default=None, help="Minimum foreground ink fill ratio in bbox (default: 0.0).")
    p_seg.add_argument("--max-fill", type=float, default=None, help="Maximum foreground ink fill ratio in bbox (default: 0.65; e.g. 0.48 rejects solid headword circles).")
    p_seg.add_argument("--min-aspect", type=float, default=None, help="Minimum width/height aspect ratio (default: 0.25).")
    p_seg.add_argument("--max-aspect", type=float, default=None, help="Maximum width/height aspect ratio (default: 4.0).")
    p_seg.add_argument(
        "--crop-box",
        default=None,
        help="Normalized page region `x0,y0,x1,y1` in 0.0..=1.0 to scan (e.g. `0.05,0.08,0.95,0.65`).",
    )
    p_seg.add_argument("--page-from", type=int, default=None, help="1-based start index into sorted pages (inclusive).")
    p_seg.add_argument("--page-to", type=int, default=None, help="1-based end index into sorted pages (inclusive).")
    p_seg.add_argument("--max-per-page", type=int, default=0, help="Cap hits per single page in top-K (0 = unlimited).")
    p_seg.add_argument(
        "--polarity",
        choices=("dark", "light"),
        default="dark",
        help="Ink polarity: `dark` for black-on-white woodblocks (default) or `light` for white-on-black rubbings.",
    )
    p_seg.add_argument("--threads", type=int, default=0, help="Rayon thread count (0 = all logical cores).")
    p_seg.add_argument(
        "--sheet-out",
        default=None,
        help="Optional path to save visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for multiple).",
    )
    p_seg.add_argument("--sheet-cols", type=int, default=8, help="Columns in `--sheet-out` contact sheet (default: 8).")
    p_seg.add_argument("--sheet-limit", type=int, default=48, help="Max hits per query in `--sheet-out` (default: 48).")
    p_seg.add_argument(
        "--engine",
        choices=("auto", "rust", "python"),
        default="auto",
        help="Execution engine (default: auto).",
    )
    p_seg.set_defaults(func=_cmd_segment_scan)

    # 13. window-scan
    p_win = sub.add_parser(
        "window-scan",
        help="Connectedness-independent multi-scale sliding-window woodblock & rubbing matcher (Rust accelerated).",
    )
    p_win.add_argument("--pages-dir", required=True, help="Directory of woodblock or rubbing page images.")
    p_win.add_argument("--queries", "--query", dest="queries", nargs="+", required=True, help="Query glyph image path(s).")
    p_win.add_argument("--out-dir", default=None, help="Output directory for window_scan.json.")
    p_win.add_argument("--json-out", default=None, help="Explicit path to save JSON report (overrides --out-dir/window_scan.json).")
    p_win.add_argument(
        "--scales",
        default="56x64,76x88",
        help="Comma-separated WxH window scales (e.g. `48x56,64x76,84x100`; default: `56x64,76x88`).",
    )
    p_win.add_argument("--stride", type=int, default=None, help="Window stride in pixels (default: adaptive min_dim / 4).")
    p_win.add_argument("--min-fill", type=float, default=0.08, help="Minimum window ink fill ratio (default: 0.08).")
    p_win.add_argument("--max-fill", type=float, default=0.45, help="Maximum window ink fill ratio (default: 0.45).")
    p_win.add_argument(
        "--max-border-ink",
        type=float,
        default=1.0,
        help="Maximum ink ratio on outer 2px border strips (`1.0` = disabled, e.g. `0.35` prefers centered complete glyphs).",
    )
    p_win.add_argument("--no-strip-lines", action="store_true", help="Disable run-length ruling-line removal before scanning.")
    p_win.add_argument("--nms-iou", type=float, default=0.35, help="Per-page IoU threshold for NMS (default: 0.35).")
    p_win.add_argument("--max-per-page", type=int, default=3, help="Max hits per page after NMS (0 = unlimited, default: 3).")
    p_win.add_argument(
        "--crop-box",
        default=None,
        help="Normalized page region `x0,y0,x1,y1` in 0.0..=1.0 to scan.",
    )
    p_win.add_argument("--page-from", type=int, default=None, help="1-based start index into sorted pages (inclusive).")
    p_win.add_argument("--page-to", type=int, default=None, help="1-based end index into sorted pages (inclusive).")
    p_win.add_argument(
        "--polarity",
        choices=("dark", "light"),
        default="dark",
        help="Ink polarity: `dark` (woodblocks, default) or `light` (white-on-black rubbings).",
    )
    p_win.add_argument(
        "--mode",
        choices=("full", "top", "bot", "balanced"),
        default="balanced",
        help="Register scoring mode (default: balanced).",
    )
    p_win.add_argument("--color-query", action="store_true", help="Use min(R,G,B) binarization for vermilion queries.")
    p_win.add_argument(
        "--mirror",
        action="store_true",
        help="Score every window against both original and horizontally mirrored (`反書`) query.",
    )
    p_win.add_argument(
        "--preserve-aspect",
        action="store_true",
        help="Preserve glyph aspect ratio via centered letterbox normalization instead of square stretching.",
    )
    p_win.add_argument(
        "--angles",
        default="0",
        help="Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).",
    )
    p_win.add_argument(
        "--chamfer-weight",
        type=float,
        default=0.0,
        help="Blend weight in [0.0, 1.0] for bidirectional Chamfer contour similarity applied in Stage B (default: 0.0 = disabled).",
    )
    p_win.add_argument("--top-weight", type=float, default=1.0, help="Upper-register spatial & blend weight (default: 1.0).")
    p_win.add_argument("--bot-weight", type=float, default=1.0, help="Lower-register spatial & blend weight (default: 1.0).")
    p_win.add_argument("--top-k", "--top", dest="top_k", type=int, default=50, help="Top matches per query globally (default: 50).")
    p_win.add_argument("--threads", type=int, default=0, help="Rayon thread count (0 = all logical cores).")
    p_win.add_argument(
        "--sheet-out",
        default=None,
        help="Optional path to save visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for multiple).",
    )
    p_win.add_argument("--sheet-cols", type=int, default=8, help="Columns in `--sheet-out` contact sheet (default: 8).")
    p_win.add_argument("--sheet-limit", type=int, default=48, help="Max hits per query in `--sheet-out` (default: 48).")
    p_win.add_argument(
        "--engine",
        choices=("auto", "rust", "python"),
        default="auto",
        help="Execution engine (default: auto).",
    )
    p_win.set_defaults(func=_cmd_window_scan)

    # 14. rust-bench
    p_bench = sub.add_parser(
        "rust-bench",
        help="Run the offline synthetic glyph benchmark on the compiled epigraphy-rs Rust engine (optionally comparing vs Python).",
    )
    p_bench.add_argument("--n", type=int, default=5000, help="Number of synthetic glyphs for Rust bench (default: 5000).")
    p_bench.add_argument("--threads", type=int, default=0, help="Rayon thread count (0 = all logical cores).")
    p_bench.add_argument(
        "--compare-python",
        action="store_true",
        help="Also benchmark the pure-Python pipeline on the same synthetic glyphs and report speedup.",
    )
    p_bench.add_argument("--python-n", type=int, default=200, help="Glyph count for Python baseline when --compare-python is set.")
    p_bench.add_argument("--json-out", default=None, help="Optional path to save JSON benchmark metrics.")
    p_bench.set_defaults(func=_cmd_rust_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
