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
from epigraphy_kit.corpus_fetch import DEFAULT_SCRIPTS, ZiToolsClient, match_corpus_entries
from epigraphy_kit.font_match import FontIndex
from epigraphy_kit.preprocess import (
    extract_artifact_ink,
    extract_woodblock_page_ink,
    normalize_square,
)
from epigraphy_kit.sheets import (
    build_calibration_sheet,
    build_comparison_sheet,
    build_corpus_sheet,
    build_font_match_sheet,
    build_woodblock_sheet,
)
from epigraphy_kit.woodblock_scan import (
    ScanConfig,
    calibrate_page,
    export_hits_json,
    prepare_query_templates,
    render_pdf_pages,
    scan_woodblock_pages,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _collect_pages(pages_dir: Path) -> list[Path]:
    return sorted(
        p for p in pages_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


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
        nms_radius=args.nms_radius,
        top_k_global=args.top_k,
        workers=args.workers,
    )

    _, crops = prepare_query_templates(query_paths, cfg)
    results = scan_woodblock_pages(query_paths, pages, cfg)
    json_path = export_hits_json(results, out_dir / "scan_summary.json")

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
    chars_raw = args.chars or ""
    if args.chars_file:
        chars_raw += Path(args.chars_file).read_text(encoding="utf-8")
    chars = list(dict.fromkeys(c for c in chars_raw if not c.isspace()))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epigraphy-kit",
        description=(
            "Historical Chinese epigraphy & woodblock glyph-matching toolkit: "
            "illumination-compensated ink extraction, segmentation-free FFT ZNCC scanning, "
            "seal font indexing, and cached archaic corpus matching."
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
        help="Scan woodblock dictionary pages via multiprocessing 5-channel FFT ZNCC.",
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
    p_scan.add_argument("--nms-radius", type=int, default=18, help="Spatial NMS radius in pixels.")
    p_scan.add_argument("--top-k", type=int, default=30, help="Global top-K detections to retain.")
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
