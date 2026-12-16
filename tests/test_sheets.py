"""Tests for visual contact-sheet and comparison-sheet generators."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from epigraphy_kit.corpus_fetch import CorpusMatch
from epigraphy_kit.font_match import FontIndex
from epigraphy_kit.preprocess import extract_artifact_ink
from epigraphy_kit.sheets import (
    build_calibration_sheet,
    build_comparison_sheet,
    build_corpus_sheet,
    build_font_match_sheet,
    build_woodblock_sheet,
    load_label_font,
)
from epigraphy_kit.woodblock_scan import ScanHit


def test_all_sheet_builders_generate_valid_pngs(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
    synthetic_ttf_path: Path,
) -> None:
    assert load_label_font(14) is not None

    qpath = synthetic_query_and_page["query_path"]
    ppath = synthetic_query_and_page["page_path"]
    assert isinstance(qpath, Path) and isinstance(ppath, Path)

    hits = [
        ScanHit(score=0.88, page="p-001", page_path=str(ppath), x=140, y=110, w=28, h=28),
        ScanHit(score=0.42, page="p-001", page_path=str(ppath), x=55, y=50, w=28, h=28),
    ]
    ink = extract_artifact_ink(qpath)

    wb_sheet = build_woodblock_sheet("target", qpath, hits, tmp_path / "wb.png", query_ink=ink)
    cal_sheet = build_calibration_sheet([("target", qpath, hits)], tmp_path / "cal.png", top_n=2)

    font_idx = FontIndex.from_font(synthetic_ttf_path)
    font_matches = font_idx.match(qpath, top_k=3)
    font_sheet = build_font_match_sheet("target", qpath, font_matches, font_idx, tmp_path / "font.png")

    sample_im = Image.open(qpath).convert("L")
    corpus_matches = [
        CorpusMatch(char="虎", script="chuanchao", glyph_id="cc001", score=0.91, aspect=1.0, image=sample_im)
    ]
    corpus_sheet = build_corpus_sheet("target", qpath, corpus_matches, tmp_path / "corpus.png")
    comp_sheet = build_comparison_sheet(
        [("target", Image.open(qpath), Image.open(qpath))], tmp_path / "comp.png"
    )

    for sheet_path in (wb_sheet, cal_sheet, font_sheet, corpus_sheet, comp_sheet):
        assert sheet_path.exists()
        with Image.open(sheet_path) as im:
            assert im.mode == "RGB"
            assert im.width > 100 and im.height > 100
