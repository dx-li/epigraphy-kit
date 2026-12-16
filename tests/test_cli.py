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
