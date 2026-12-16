"""End-to-end CLI argument parsing and subcommand execution tests."""

from __future__ import annotations

import json
from pathlib import Path

from epigraphy_kit.cli import main
from tests.conftest import draw_synthetic_glyph, encode_mask_to_b64_png


def test_cli_extract_calibrate_scan_font_and_corpus(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
    synthetic_ttf_path: Path,
) -> None:
    qpath = synthetic_query_and_page["query_path"]
    ppath = synthetic_query_and_page["page_path"]
    ex, ey, ew, eh = synthetic_query_and_page["expected_box"]  # type: ignore[misc]
    assert isinstance(qpath, Path) and isinstance(ppath, Path)

    # 1. extract
    ext_out = tmp_path / "extracted.png"
    comp_out = tmp_path / "compare.png"
    rc = main(
        [
            "extract",
            str(qpath),
            "-o",
            str(ext_out),
            "--mode",
            "artifact",
            "--square-size",
            "48",
            "--comparison-sheet",
            str(comp_out),
        ]
    )
    assert rc == 0
    assert ext_out.exists() and comp_out.exists()

    # 2. calibrate
    cal_sheet = tmp_path / "calib.png"
    rc = main(
        [
            "calibrate",
            "--query",
            str(qpath),
            "--page",
            str(ppath),
            "--heights",
            "26",
            "30",
            "--expected-box",
            str(ex),
            str(ey),
            str(ew),
            str(eh),
            "--sheet",
            str(cal_sheet),
        ]
    )
    assert rc == 0
    assert cal_sheet.exists()

    # 3. scan-woodblock
    pages_dir = tmp_path / "pages_dir"
    pages_dir.mkdir()
    (pages_dir / "p-001.png").write_bytes(ppath.read_bytes())
    scan_out = tmp_path / "scan_out"
    rc = main(
        [
            "scan-woodblock",
            "--queries",
            str(qpath),
            "--pages-dir",
            str(pages_dir),
            "--out-dir",
            str(scan_out),
            "--heights",
            "26",
            "30",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    assert (scan_out / "scan_summary.json").exists()
    assert (scan_out / f"sheet_{qpath.stem}.png").exists()

    # 4. match-font
    font_out = tmp_path / "font_out"
    rc = main(
        [
            "match-font",
            "--font",
            str(synthetic_ttf_path),
            "--queries",
            str(qpath),
            "--out-dir",
            str(font_out),
            "--top-k",
            "5",
        ]
    )
    assert rc == 0
    assert (font_out / "font_matches.json").exists()
    assert (font_out / f"font_{qpath.stem}.png").exists()

    # 5. fetch-corpus (offline via pre-seeded cache!)
    cache_dir = tmp_path / "corpus_cache"
    cache_dir.mkdir()
    target_b64 = encode_mask_to_b64_png(draw_synthetic_glyph("target_arch", size=48))
    (cache_dir / f"{ord('虎'):04x}.json").write_text(
        json.dumps([["chuanchao", "cc001", "", "", target_b64]]),
        encoding="utf-8",
    )
    corpus_out = tmp_path / "corpus_out"
    rc = main(
        [
            "fetch-corpus",
            "--chars",
            "虎",
            "--cache-dir",
            str(cache_dir),
            "--out-dir",
            str(corpus_out),
            "--queries",
            str(qpath),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    assert (corpus_out / "corpus_matches.json").exists()
    assert (corpus_out / f"corpus_{qpath.stem}.png").exists()


def test_cli_v020_ids_codh_parts_and_cooccurrence(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
) -> None:
    from tests.test_codh_match import _build_synthetic_codh_zip_bytes
    from tests.test_ids_search import SAMPLE_IDS_TXT

    qpath = synthetic_query_and_page["query_path"]
    ppath = synthetic_query_and_page["page_path"]
    assert isinstance(qpath, Path) and isinstance(ppath, Path)

    # 1. ids-search -> output .txt candidate pool & .json records
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(SAMPLE_IDS_TXT, encoding="utf-8")
    pool_txt = tmp_path / "candidates.txt"
    pool_json = tmp_path / "candidates.json"

    rc = main(
        [
            "ids-search",
            "--ids-file",
            str(ids_file),
            "--operators",
            "⿱⿸",
            "--blocks",
            "BMP",
            "-o",
            str(pool_txt),
        ]
    )
    assert rc == 0
    assert "富" in pool_txt.read_text(encoding="utf-8")
    assert "虎" in pool_txt.read_text(encoding="utf-8")

    rc = main(
        [
            "ids-search",
            "--ids-file",
            str(ids_file),
            "--operators",
            "⿱",
            "--top",
            "宀",
            "--bottom",
            "田",
            "--recursive",
            "-o",
            str(pool_json),
        ]
    )
    assert rc == 0
    ids_payload = json.loads(pool_json.read_text(encoding="utf-8"))
    assert [row["char"] for row in ids_payload] == ["富"]

    # 2. match-codh using the IDS candidate pool file
    zip_path = tmp_path / "codh_TE00001.zip"
    zip_path.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))
    codh_out = tmp_path / "codh_out"
    rc = main(
        [
            "match-codh",
            "--zips",
            str(zip_path),
            "--queries",
            str(qpath),
            "--chars-file",
            str(pool_txt),
            "--expected",
            "富",
            "--out-dir",
            str(codh_out),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    codh_json = json.loads((codh_out / "codh_matches.json").read_text(encoding="utf-8"))
    assert codh_json[qpath.stem]["matches"][0]["char"] == "富"
    assert codh_json[qpath.stem]["expected_rank"]["rank"] == 1
    assert (codh_out / f"codh_{qpath.stem}.png").exists()

    # 3. match-parts against CODH ZIP
    parts_out = tmp_path / "parts_out"
    rc = main(
        [
            "match-parts",
            "--zips",
            str(zip_path),
            "--queries",
            str(qpath),
            "--out-dir",
            str(parts_out),
            "--top-k",
            "4",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    parts_json = json.loads((parts_out / "part_matches.json").read_text(encoding="utf-8"))
    assert parts_json[qpath.stem]["joint_hits"][0]["char"] == "富"
    assert (parts_out / f"parts_{qpath.stem}.png").exists()

    # 3b. match-parts against a directory of candidate glyph images
    from tests.test_codh_match import _make_seal_jpeg_bytes

    cand_dir = tmp_path / "cand_dir"
    cand_dir.mkdir()
    (cand_dir / "富.png").write_bytes(_make_seal_jpeg_bytes("target_arch", red_ink=True))
    (cand_dir / "德.png").write_bytes(_make_seal_jpeg_bytes("grid_box", red_ink=False))
    parts_dir_out = tmp_path / "parts_dir_out"
    rc = main(
        [
            "match-parts",
            "--candidates-dir",
            str(cand_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(parts_dir_out),
            "--top-k",
            "2",
        ]
    )
    assert rc == 0
    parts_dir_json = json.loads((parts_dir_out / "part_matches.json").read_text(encoding="utf-8"))
    assert parts_dir_json[qpath.stem]["joint_hits"][0]["char"] == "富"
    assert (parts_dir_out / f"parts_{qpath.stem}.png").exists()

    # 4. scan-woodblock with --cooccurrence flag & --max-ink-mass-ratio
    pages_dir = tmp_path / "cooc_pages"
    pages_dir.mkdir()
    (pages_dir / "p-001.png").write_bytes(ppath.read_bytes())
    cooc_out = tmp_path / "cooc_scan_out"
    rc = main(
        [
            "scan-woodblock",
            "--queries",
            str(qpath),
            "--pages-dir",
            str(pages_dir),
            "--out-dir",
            str(cooc_out),
            "--heights",
            "26",
            "30",
            "--max-ink-mass-ratio",
            "2.5",
            "--cooccurrence",
            "--workers",
            "1",
            "--no-sheets",
        ]
    )
    assert rc == 0
    cooc_summary = json.loads((cooc_out / "scan_summary.json").read_text(encoding="utf-8"))
    assert "top_cooccurrence_pages" in cooc_summary
    assert cooc_summary["top_cooccurrence_pages"][0]["page"] == "p-001"
