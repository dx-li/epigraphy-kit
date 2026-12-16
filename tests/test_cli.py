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


def test_cli_v030_trace_ink_overlay_compare_and_fetch_wiki_page(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
    monkeypatch: object,
) -> None:
    import urllib.parse
    import urllib.request

    import numpy as np
    from PIL import Image

    from epigraphy_kit import wikimedia_pdf
    from tests.test_codh_match import _build_synthetic_codh_zip_bytes, _make_seal_jpeg_bytes
    from tests.test_wikimedia_pdf import _make_fake_jpeg_bytes

    qpath = synthetic_query_and_page["query_path"]
    assert isinstance(qpath, Path)

    # 1. trace-ink
    stem_arr = np.full((80, 80), 235, dtype=np.uint8)
    # Central vertical stem + 2 crossbars + open ring
    stem_arr[8:72, 38:42] = 25
    stem_arr[24:28, 24:56] = 25
    stem_arr[46:50, 20:60] = 25
    stem_path = tmp_path / "stem_glyph.png"
    Image.fromarray(stem_arr, mode="L").save(stem_path)

    trace_out = tmp_path / "trace_out"
    rc = main(
        [
            "trace-ink",
            str(stem_path),
            "-o",
            str(trace_out),
            "--loop-roi",
            "10",
            "10",
            "20",
            "20",
            "--ref-roi",
            "60",
            "60",
            "70",
            "70",
            "--continuity",
            "40",
            "12",
            "40",
            "65",
            "--stem-roi",
            "15",
            "4",
            "65",
            "76",
            "--scale",
            "2",
        ]
    )
    assert rc == 0
    assert (trace_out / "stem_glyph_contours.png").exists()
    assert (trace_out / "stem_glyph_trace_sheet.png").exists()
    trace_report = json.loads((trace_out / "trace_report.json").read_text(encoding="utf-8"))
    assert trace_report["loops"][0]["is_open"] is True
    assert trace_report["continuities"][0]["is_continuous"] is True
    assert trace_report["stem_bars"]["bar_count"] == 2
    assert trace_report["stem_bars"]["stem_protrudes_above_bar1"] is True

    # 2. overlay-compare (directory + CODH ZIP)
    cand_dir = tmp_path / "ov_cands"
    cand_dir.mkdir()
    (cand_dir / "富.png").write_bytes(_make_seal_jpeg_bytes("target_arch", red_ink=True))
    (cand_dir / "田.png").write_bytes(_make_seal_jpeg_bytes("grid_box", red_ink=False))
    ov_dir_out = tmp_path / "ov_dir_out"
    rc = main(
        [
            "overlay-compare",
            "--query",
            str(qpath),
            "--candidates-dir",
            str(cand_dir),
            "--out-dir",
            str(ov_dir_out),
            "--split-ratio",
            "0.45",
            "--mask-box",
            "0.0",
            "0.0",
            "1.0",
            "0.15",
            "--save-individual",
        ]
    )
    assert rc == 0
    ov_scores = json.loads((ov_dir_out / "overlay_scores.json").read_text(encoding="utf-8"))
    assert ov_scores[0]["char"] == "富"
    assert ov_scores[0]["above_split_cosine"] is not None
    assert (ov_dir_out / f"overlay_{qpath.stem}.png").exists()
    assert (ov_dir_out / "overlay_01_富.png").exists()

    zip_path = tmp_path / "TE00001.zip"
    zip_path.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))
    ov_codh_out = tmp_path / "ov_codh_out"
    rc = main(
        [
            "overlay-compare",
            "--query",
            str(qpath),
            "--zips",
            str(zip_path),
            "--chars",
            "富德",
            "--rank-by",
            "band_mean",
            "--out-dir",
            str(ov_codh_out),
            "--no-sheet",
        ]
    )
    assert rc == 0
    ov_codh_scores = json.loads((ov_codh_out / "overlay_scores.json").read_text(encoding="utf-8"))
    assert ov_codh_scores[0]["char"] == "富"

    # 3. fetch-wiki-page (100% offline via monkeypatched default HTTP opener)
    fake_jpg = _make_fake_jpeg_bytes(200, 280)

    def mock_http_open(req: urllib.request.Request, timeout: float) -> bytes:
        if "api.php" in req.full_url:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
            if qs.get("list") == ["categorymembers"]:
                return json.dumps(
                    {
                        "query": {
                            "categorymembers": [
                                {"pageid": 1, "title": "File:Zhuanzihui Vol1.pdf"}
                            ]
                        }
                    }
                ).encode("utf-8")
            return json.dumps(
                {
                    "query": {
                        "pages": [
                            {
                                "pageid": 1,
                                "title": "File:Zhuanzihui Vol1.pdf",
                                "imageinfo": [
                                    {
                                        "pagecount": 90,
                                        "size": 50_000_000,
                                        "width": 1600,
                                        "height": 2200,
                                        "mime": "application/pdf",
                                        "thumburl": "https://upload.wikimedia.org/thumb/page12-2400px-Vol1.pdf.jpg",
                                        "thumbwidth": 2400,
                                        "thumbheight": 3300,
                                    }
                                ],
                            }
                        ]
                    }
                }
            ).encode("utf-8")
        return fake_jpg

    monkeypatch.setattr(wikimedia_pdf, "_default_http_open", mock_http_open)  # type: ignore[attr-defined]

    cat_json = tmp_path / "wiki_cat.json"
    rc = main(
        [
            "fetch-wiki-page",
            "--category",
            "Zhuanzihui",
            "--delay",
            "0",
            "--json-out",
            str(cat_json),
        ]
    )
    assert rc == 0
    assert json.loads(cat_json.read_text(encoding="utf-8"))[0]["title"] == "File:Zhuanzihui Vol1.pdf"

    page_out = tmp_path / "wiki_p12.jpg"
    meta_json = tmp_path / "wiki_p12.json"
    rc = main(
        [
            "fetch-wiki-page",
            "--file",
            "File:Zhuanzihui Vol1.pdf",
            "--pages",
            "12",
            "--width",
            "2400",
            "-o",
            str(page_out),
            "--delay",
            "0",
            "--json-out",
            str(meta_json),
        ]
    )
    assert rc == 0
    assert page_out.exists()
    meta_payload = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta_payload[0]["page"] == 12
    assert meta_payload[0]["thumb_width"] == 2400
