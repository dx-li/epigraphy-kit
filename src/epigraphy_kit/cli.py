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


def _cmd_match_codh(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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


def _cmd_trace_ink(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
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
    p_codh.add_argument("--workers", type=int, default=4, help="Worker processes (default: 4).")
    p_codh.add_argument("--chunk-size", type=int, default=1200, help="Archive members per worker chunk.")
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
