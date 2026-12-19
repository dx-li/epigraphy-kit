"""Tests for the v0.4.0 Rust engine bridge (`epigraphy-rs`) and CLI auto/rust/python dispatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from epigraphy_kit import rust_bridge
from epigraphy_kit.cli import main
from tests.test_codh_match import _build_synthetic_codh_zip_bytes


def test_find_rust_binary_env_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "epigraphy-rs"
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    monkeypatch.setenv(rust_bridge.ENV_RUST_BIN, str(fake_bin))
    assert rust_bridge.find_rust_binary() == fake_bin
    assert rust_bridge.has_rust_engine() is True

    # Explicit nonexistent path returns None
    assert rust_bridge.find_rust_binary(tmp_path / "missing_bin") is None


def test_cli_engine_fallback_to_python_when_rust_missing(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rust_bridge, "find_rust_binary", lambda explicit_path=None: None)
    assert rust_bridge.has_rust_engine() is False

    qpath = synthetic_query_and_page["query_path"]
    assert isinstance(qpath, Path)

    zip_path = tmp_path / "TE00001.zip"
    zip_path.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))

    # --engine auto falls back smoothly to Python when Rust binary is absent
    out_auto = tmp_path / "codh_auto"
    rc = main(
        [
            "match-codh",
            "--zips",
            str(zip_path),
            "--queries",
            str(qpath),
            "--out-dir",
            str(out_auto),
            "--engine",
            "auto",
            "--workers",
            "1",
            "--no-sheets",
        ]
    )
    assert rc == 0
    payload = json.loads((out_auto / "codh_matches.json").read_text(encoding="utf-8"))
    assert payload[qpath.stem]["matches"][0]["char"] == "富"

    # --engine rust raises clear FileNotFoundError when binary is absent
    with pytest.raises(FileNotFoundError):
        main(
            [
                "match-codh",
                "--zips",
                str(zip_path),
                "--queries",
                str(qpath),
                "--out-dir",
                str(tmp_path / "codh_fail"),
                "--engine",
                "rust",
            ]
        )


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_rust_bridge_match_codh_and_cli(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
) -> None:
    qpath = synthetic_query_and_page["query_path"]
    assert isinstance(qpath, Path)

    zip_path = tmp_path / "TE00001.zip"
    zip_path.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))

    sheet_path = tmp_path / "direct_sheet.png"
    report = rust_bridge.run_rust_match_codh(
        qpath,
        [zip_path],
        mode="balanced",
        top_k=10,
        expected="富",
        sheet_out=sheet_path,
    )
    assert report["engine"] == "rust"
    assert report["matches"][0]["char"] == "富"
    assert report["expected_rank"]["rank"] == 1
    assert sheet_path.exists()

    # CLI match-codh with --engine rust
    cli_out = tmp_path / "cli_codh_rust"
    rc = main(
        [
            "match-codh",
            "--zips",
            str(zip_path),
            "--queries",
            str(qpath),
            "--expected",
            "富",
            "--mode",
            "balanced",
            "--engine",
            "rust",
            "--out-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_data = json.loads((cli_out / "codh_matches.json").read_text(encoding="utf-8"))
    assert cli_data[qpath.stem]["engine"] == "rust"
    assert cli_data[qpath.stem]["matches"][0]["char"] == "富"
    assert (cli_out / f"codh_{qpath.stem}.png").exists()


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_rust_bridge_trace_ink_and_cli(tmp_path: Path) -> None:
    stem_arr = np.full((80, 80), 235, dtype=np.uint8)
    stem_arr[8:72, 38:42] = 25
    stem_arr[24:28, 24:56] = 25
    stem_arr[46:50, 20:60] = 25
    stem_path = tmp_path / "stem.png"
    Image.fromarray(stem_arr, mode="L").save(stem_path)

    out_dir = tmp_path / "trace_rust"
    rc = main(
        [
            "trace-ink",
            str(stem_path),
            "-o",
            str(out_dir),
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
            "--engine",
            "rust",
        ]
    )
    assert rc == 0
    assert (out_dir / "stem_contours.png").exists()
    assert (out_dir / "stem_trace_sheet.png").exists()
    report = json.loads((out_dir / "trace_report.json").read_text(encoding="utf-8"))
    assert report["engine"] == "rust"
    assert report["loops"][0]["is_open"] is True
    assert report["continuities"][0]["is_continuous"] is True
    assert report["stem_bars"]["bar_count"] == 2
    assert report["stem_bars"]["stem_protrudes_above_bar1"] is True


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_rust_bridge_segment_scan_and_bench(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
) -> None:
    qpath = synthetic_query_and_page["query_path"]
    ppath = synthetic_query_and_page["page_path"]
    assert isinstance(qpath, Path) and isinstance(ppath, Path)

    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    (pages_dir / "p-001.png").write_bytes(ppath.read_bytes())

    seg_out = tmp_path / "seg_rust"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(seg_out),
            "--top-k",
            "10",
            "--engine",
            "rust",
        ]
    )
    assert rc == 0
    seg_data = json.loads((seg_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert seg_data["engine"] == "rust"
    assert seg_data["pages_scanned"] == 1
    assert len(seg_data["results"][0]["hits"]) >= 1

    # Also test pure-Python fallback for segment-scan
    seg_py_out = tmp_path / "seg_py"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(seg_py_out),
            "--engine",
            "python",
        ]
    )
    assert rc == 0
    seg_py_data = json.loads((seg_py_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert seg_py_data["engine"] == "python"

    # Benchmark subcommand with Python comparison
    bench_json = tmp_path / "bench.json"
    rc = main(
        [
            "rust-bench",
            "--n",
            "200",
            "--compare-python",
            "--python-n",
            "20",
            "--json-out",
            str(bench_json),
        ]
    )
    assert rc == 0
    bench_data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench_data["rust"]["parallel_glyphs_per_sec"] > 500.0
    assert bench_data["python"]["rust_parallel_speedup"] > 1.0


def _stamp_arch(arr: np.ndarray, ox: int, oy: int, fg: int) -> None:
    arr[oy : oy + 4, ox : ox + 32] = fg
    arr[oy + 4 : oy + 36, ox : ox + 4] = fg
    arr[oy + 4 : oy + 36, ox + 28 : ox + 32] = fg
    arr[oy + 4 : oy + 36, ox + 14 : ox + 18] = fg
    arr[oy + 18 : oy + 22, ox + 4 : ox + 28] = fg


def _build_v041_filter_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    pages_dir = tmp_path / "v041_pages"
    pages_dir.mkdir()

    # Page 1: upper arch + solid black circle headword + lower-register arch + tiny stub
    p1 = np.full((260, 240), 236, dtype=np.uint8)
    _stamp_arch(p1, 40, 35, 20)
    yy, xx = np.ogrid[:260, :240]
    p1[(xx - 165) ** 2 + (yy - 52) ** 2 <= 16**2] = 15  # solid headword circle
    _stamp_arch(p1, 140, 195, 20)  # lower register, excluded by --crop-box
    p1[110:122, 110:122] = 20  # tiny commentary stub
    Image.fromarray(p1, mode="L").save(pages_dir / "p-001.png")

    # Page 2: two arches (capped to 1 by --max-per-page 1)
    p2 = np.full((260, 240), 236, dtype=np.uint8)
    _stamp_arch(p2, 40, 35, 20)
    _stamp_arch(p2, 150, 35, 20)
    Image.fromarray(p2, mode="L").save(pages_dir / "p-002.png")

    # Page 3: excluded by --page-to 2
    p3 = np.full((260, 240), 236, dtype=np.uint8)
    _stamp_arch(p3, 80, 40, 20)
    Image.fromarray(p3, mode="L").save(pages_dir / "p-003.png")

    # Light-on-dark bronze rubbing page
    rub_dir = tmp_path / "v041_rubbings"
    rub_dir.mkdir()
    rub = np.full((220, 220), 22, dtype=np.uint8)
    _stamp_arch(rub, 90, 80, 236)
    Image.fromarray(rub, mode="L").save(rub_dir / "rub-001.png")

    # Query image
    q = np.full((64, 64), 240, dtype=np.uint8)
    _stamp_arch(q, 16, 14, 20)
    qpath = tmp_path / "arch_q.png"
    Image.fromarray(q, mode="L").save(qpath)
    return pages_dir, rub_dir, qpath


def test_segment_scan_v041_filters_python_engine(tmp_path: Path) -> None:
    pages_dir, rub_dir, qpath = _build_v041_filter_fixtures(tmp_path)

    out_dir = tmp_path / "py_filtered"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(out_dir),
            "--min-width",
            "24",
            "--max-width",
            "80",
            "--min-height",
            "24",
            "--max-height",
            "80",
            "--min-fill",
            "0.10",
            "--max-fill",
            "0.48",
            "--crop-box",
            "0.0,0.0,1.0,0.55",
            "--page-from",
            "1",
            "--page-to",
            "2",
            "--max-per-page",
            "1",
            "--engine",
            "python",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "segment_scan.json").read_text(encoding="utf-8"))
    assert data["engine"] == "python"
    assert data["pages_total_found"] == 3
    assert data["pages_scanned"] == 2
    hits = data["results"][0]["hits"]
    assert len(hits) == 2
    for h in hits:
        assert h["y"] < 145
        assert h["fill_ratio"] <= 0.48
        assert h["w"] >= 24 and h["h"] >= 24
        assert h["page"] != "p-003"

    # Light polarity rubbing test in Python fallback
    rub_out = tmp_path / "py_rub"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(rub_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(rub_out),
            "--polarity",
            "light",
            "--engine",
            "python",
        ]
    )
    assert rc == 0
    rdata = json.loads((rub_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert rdata["polarity"] == "light"
    assert len(rdata["results"][0]["hits"]) >= 1


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_segment_scan_v041_filters_rust_engine(tmp_path: Path) -> None:
    pages_dir, rub_dir, qpath = _build_v041_filter_fixtures(tmp_path)

    out_dir = tmp_path / "rs_filtered"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(qpath),
            "--out-dir",
            str(out_dir),
            "--min-width",
            "24",
            "--max-width",
            "80",
            "--min-height",
            "24",
            "--max-height",
            "80",
            "--min-fill",
            "0.10",
            "--max-fill",
            "0.48",
            "--min-aspect",
            "0.4",
            "--max-aspect",
            "2.0",
            "--crop-box",
            "0.0,0.0,1.0,0.55",
            "--page-from",
            "1",
            "--page-to",
            "2",
            "--max-per-page",
            "1",
            "--engine",
            "rust",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "segment_scan.json").read_text(encoding="utf-8"))
    assert data["engine"] == "rust"
    assert data["pages_total_found"] == 3
    assert data["pages_scanned"] == 2
    hits = data["results"][0]["hits"]
    assert len(hits) == 2
    for h in hits:
        assert h["y"] < 145
        assert h["fill_ratio"] <= 0.48
        assert h["w"] >= 24 and h["h"] >= 24
        assert h["page"] != "p-003"

    # Light polarity rubbing test via Rust bridge
    rdata = rust_bridge.run_rust_segment_scan(
        rub_dir,
        [qpath],
        polarity="light",
        top_k=5,
    )
    assert rdata["polarity"] == "light"
    assert rdata["results"][0]["hits"][0]["score"] > 0.75


def _stamp_detached_3part(arr: np.ndarray, ox: int, oy: int, fg: int) -> None:
    # 44x56 glyph with 8px vertical gaps between roof, arch, and base
    arr[oy : oy + 5, ox + 4 : ox + 40] = fg
    arr[oy : oy + 9, ox + 20 : ox + 24] = fg
    arr[oy + 17 : oy + 21, ox + 6 : ox + 38] = fg
    arr[oy + 21 : oy + 35, ox + 6 : ox + 10] = fg
    arr[oy + 21 : oy + 35, ox + 34 : ox + 38] = fg
    arr[oy + 43 : oy + 47, ox + 10 : ox + 34] = fg
    arr[oy + 52 : oy + 56, ox + 10 : ox + 34] = fg
    arr[oy + 47 : oy + 52, ox + 10 : ox + 14] = fg
    arr[oy + 47 : oy + 52, ox + 30 : ox + 34] = fg


def _build_window_scan_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    pages_dir = tmp_path / "win_pages"
    pages_dir.mkdir()

    p1 = np.full((280, 280), 236, dtype=np.uint8)
    _stamp_detached_3part(p1, 60, 48, 20)
    _stamp_arch(p1, 180, 52, 20)
    Image.fromarray(p1, mode="L").save(pages_dir / "p-001.png")

    p2 = np.full((280, 280), 236, dtype=np.uint8)
    _stamp_detached_3part(p2, 90, 60, 20)
    Image.fromarray(p2, mode="L").save(pages_dir / "p-002.png")

    q1 = np.full((80, 80), 240, dtype=np.uint8)
    _stamp_detached_3part(q1, 18, 12, 20)
    q1_path = tmp_path / "detached_q.png"
    Image.fromarray(q1, mode="L").save(q1_path)

    q2 = np.full((64, 64), 240, dtype=np.uint8)
    _stamp_arch(q2, 16, 14, 20)
    q2_path = tmp_path / "arch_q.png"
    Image.fromarray(q2, mode="L").save(q2_path)

    return pages_dir, q1_path, q2_path


def test_window_scan_v050_python_engine(tmp_path: Path) -> None:
    pages_dir, q1_path, q2_path = _build_window_scan_fixtures(tmp_path)
    out_dir = tmp_path / "win_py"
    rc = main(
        [
            "window-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(q1_path),
            str(q2_path),
            "--out-dir",
            str(out_dir),
            "--scales",
            "56x68,68x80",
            "--stride",
            "12",
            "--min-fill",
            "0.08",
            "--max-fill",
            "0.45",
            "--nms-iou",
            "0.35",
            "--max-per-page",
            "2",
            "--crop-box",
            "0.0,0.0,1.0,0.75",
            "--page-from",
            "1",
            "--page-to",
            "1",
            "--engine",
            "python",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "window_scan.json").read_text(encoding="utf-8"))
    assert data["engine"] == "python"
    assert data["pages_total_found"] == 2
    assert data["pages_scanned"] == 1
    assert len(data["results"]) == 2
    top_hit = data["results"][0]["hits"][0]
    assert top_hit["page"] == "p-001"
    assert top_hit["h"] >= 48


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_window_scan_v050_rust_engine(tmp_path: Path) -> None:
    pages_dir, q1_path, q2_path = _build_window_scan_fixtures(tmp_path)
    out_dir = tmp_path / "win_rs"
    rc = main(
        [
            "window-scan",
            "--pages-dir",
            str(pages_dir),
            "--queries",
            str(q1_path),
            str(q2_path),
            "--out-dir",
            str(out_dir),
            "--scales",
            "56x68,68x80",
            "--stride",
            "8",
            "--min-fill",
            "0.08",
            "--max-fill",
            "0.45",
            "--max-border-ink",
            "0.35",
            "--nms-iou",
            "0.35",
            "--max-per-page",
            "2",
            "--crop-box",
            "0.0,0.0,1.0,0.75",
            "--page-from",
            "1",
            "--page-to",
            "1",
            "--engine",
            "rust",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "window_scan.json").read_text(encoding="utf-8"))
    assert data["engine"] == "rust"
    assert data["pages_total_found"] == 2
    assert data["pages_scanned"] == 1
    assert len(data["results"]) == 2
    top1 = data["results"][0]["hits"][0]
    assert top1["page"] == "p-001"
    assert top1["h"] >= 48
    assert top1["score"] > 0.78
    # Query 2 localized simultaneously in same pass
    top2 = data["results"][1]["hits"][0]
    assert abs(top2["x"] - 180) <= 16
    assert top2["score"] > 0.75


def _stamp_asymmetric_p(arr: np.ndarray, ox: int, oy: int, fg: int, *, flipped: bool = False) -> None:
    glyph = np.zeros((36, 32), dtype=bool)
    glyph[:, :5] = True
    glyph[:5, :] = True
    glyph[4:20, 27:32] = True
    glyph[16:20, :30] = True
    if flipped:
        glyph = np.fliplr(glyph)
    arr[oy : oy + 36, ox : ox + 32][glyph] = fg


def _stamp_compound(
    arr: np.ndarray,
    ox: int,
    oy: int,
    fg: int,
    *,
    upper_roof: bool,
    lower_box: bool,
) -> None:
    if upper_roof:
        arr[oy : oy + 4, ox : ox + 36] = fg
        arr[oy + 4 : oy + 20, ox : ox + 4] = fg
        arr[oy + 4 : oy + 20, ox + 32 : ox + 36] = fg
        arr[oy + 4 : oy + 20, ox + 16 : ox + 20] = fg
    else:
        for i in range(18):
            arr[oy + i, ox + 6 + i : ox + 10 + i] = fg
            arr[oy + i, ox + 25 - i : ox + 29 - i] = fg
    if lower_box:
        arr[oy + 30 : oy + 34, ox + 4 : ox + 32] = fg
        arr[oy + 48 : oy + 52, ox + 4 : ox + 32] = fg
        arr[oy + 30 : oy + 52, ox + 4 : ox + 8] = fg
        arr[oy + 30 : oy + 52, ox + 28 : ox + 32] = fg
        arr[oy + 39 : oy + 43, ox + 8 : ox + 28] = fg
    else:
        for i in range(18):
            arr[oy + 30 + i, ox + 6 + i : ox + 10 + i] = fg
            arr[oy + 30 + i, ox + 25 - i : ox + 29 - i] = fg


def _build_v060_fixtures(tmp_path: Path) -> dict[str, Path]:
    # Asymmetric query + page with mirrored target + distractor
    q_asym = np.full((64, 64), 240, dtype=np.uint8)
    _stamp_asymmetric_p(q_asym, 16, 14, 20, flipped=False)
    q_asym_path = tmp_path / "q_asym.png"
    Image.fromarray(q_asym, mode="L").save(q_asym_path)

    seg_pages = tmp_path / "seg_pages"
    seg_pages.mkdir()
    p_mir = np.full((220, 260), 236, dtype=np.uint8)
    _stamp_asymmetric_p(p_mir, 45, 70, 20, flipped=True)
    for i in range(32):
        p_mir[70 + i, 170 + i : 174 + i] = 20
        p_mir[70 + i, 201 - i : 205 - i] = 20
    Image.fromarray(p_mir, mode="L").save(seg_pages / "p-001.png")

    # Compound upper/lower weighting fixtures
    q_comp = np.full((80, 80), 240, dtype=np.uint8)
    _stamp_compound(q_comp, 22, 14, 20, upper_roof=True, lower_box=True)
    q_comp_path = tmp_path / "q_comp.png"
    Image.fromarray(q_comp, mode="L").save(q_comp_path)

    comp_pages = tmp_path / "comp_pages"
    comp_pages.mkdir()
    p_comp = np.full((220, 280), 236, dtype=np.uint8)
    _stamp_compound(p_comp, 40, 60, 20, upper_roof=True, lower_box=False)
    _stamp_compound(p_comp, 175, 60, 20, upper_roof=False, lower_box=True)
    Image.fromarray(p_comp, mode="L").save(comp_pages / "plate-01.png")

    return {
        "q_asym": q_asym_path,
        "seg_pages": seg_pages,
        "q_comp": q_comp_path,
        "comp_pages": comp_pages,
    }


def test_v060_mirror_weights_and_sheets_python_engine(tmp_path: Path) -> None:
    fx = _build_v060_fixtures(tmp_path)

    # segment-scan --mirror --sheet-out on Python engine
    seg_out = tmp_path / "py_seg"
    seg_sheet = tmp_path / "py_seg_sheet.png"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(fx["seg_pages"]),
            "--queries",
            str(fx["q_asym"]),
            "--mirror",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.8",
            "--sheet-out",
            str(seg_sheet),
            "--sheet-cols",
            "6",
            "--sheet-limit",
            "16",
            "--engine",
            "python",
            "--out-dir",
            str(seg_out),
        ]
    )
    assert rc == 0
    sdata = json.loads((seg_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert sdata["mirror"] is True
    assert sdata["results"][0]["hits"][0]["mirrored"] is True
    assert seg_sheet.exists()

    # window-scan multi-query --sheet-out + --top-weight / --bot-weight on Python engine
    win_out = tmp_path / "py_win"
    win_sheet = tmp_path / "py_win_sheet.png"
    rc = main(
        [
            "window-scan",
            "--pages-dir",
            str(fx["comp_pages"]),
            "--queries",
            str(fx["q_comp"]),
            str(fx["q_asym"]),
            "--scales",
            "52x66",
            "--stride",
            "10",
            "--mirror",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.0",
            "--sheet-out",
            str(win_sheet),
            "--sheet-cols",
            "4",
            "--sheet-limit",
            "12",
            "--engine",
            "python",
            "--out-dir",
            str(win_out),
        ]
    )
    assert rc == 0
    wdata = json.loads((win_out / "window_scan.json").read_text(encoding="utf-8"))
    assert wdata["mirror"] is True
    assert wdata["results"][0]["hits"][0]["x"] < 100
    assert (tmp_path / "py_win_sheet_q_comp.png").exists()
    assert (tmp_path / "py_win_sheet_q_asym.png").exists()


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_v060_mirror_weights_and_sheets_rust_engine(tmp_path: Path) -> None:
    import io
    import zipfile

    fx = _build_v060_fixtures(tmp_path)

    # 1. CODH match-codh with --mirror and --top-weight / --bot-weight via CLI + bridge
    mir_arr = np.full((64, 64), 240, dtype=np.uint8)
    _stamp_asymmetric_p(mir_arr, 16, 14, 20, flipped=True)
    buf = io.BytesIO()
    Image.fromarray(mir_arr, mode="L").save(buf, format="PNG")
    zip_path = tmp_path / "TE00001_mir.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("TE00001/characters/U+53CD/001.png", buf.getvalue())

    codh_sheet = tmp_path / "codh_mir_sheet.png"
    codh_out = tmp_path / "codh_mir_out"
    rc = main(
        [
            "match-codh",
            "--zips",
            str(zip_path),
            "--queries",
            str(fx["q_asym"]),
            "--mirror",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.6",
            "--sheet-out",
            str(codh_sheet),
            "--sheet-cols",
            "4",
            "--sheet-limit",
            "12",
            "--engine",
            "rust",
            "--out-dir",
            str(codh_out),
        ]
    )
    assert rc == 0
    cdata = json.loads((codh_out / "codh_matches.json").read_text(encoding="utf-8"))
    assert cdata["q_asym"]["mirror"] is True
    assert cdata["q_asym"]["matches"][0]["char"] == "反"
    assert cdata["q_asym"]["matches"][0]["mirrored"] is True
    assert codh_sheet.exists()

    # 2. segment-scan --mirror --sheet-out via CLI (Rust)
    seg_sheet = tmp_path / "rs_seg_sheet.png"
    seg_out = tmp_path / "rs_seg"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(fx["seg_pages"]),
            "--queries",
            str(fx["q_asym"]),
            "--mirror",
            "--sheet-out",
            str(seg_sheet),
            "--sheet-cols",
            "8",
            "--sheet-limit",
            "24",
            "--engine",
            "rust",
            "--out-dir",
            str(seg_out),
        ]
    )
    assert rc == 0
    sdata = json.loads((seg_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert sdata["engine"] == "rust"
    assert sdata["mirror"] is True
    assert sdata["results"][0]["hits"][0]["mirrored"] is True
    assert sdata["results"][0]["hits"][0]["score"] > 0.78
    assert seg_sheet.exists()

    # 3. window-scan top-only vs bot-only weights + multi-query --sheet-out via CLI & rust_bridge
    win_out_top = tmp_path / "rs_win_top"
    win_sheet_multi = tmp_path / "rs_win_multi.png"
    rc = main(
        [
            "window-scan",
            "--pages-dir",
            str(fx["comp_pages"]),
            "--queries",
            str(fx["q_comp"]),
            str(fx["q_asym"]),
            "--scales",
            "52x66",
            "--stride",
            "8",
            "--mirror",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.0",
            "--sheet-out",
            str(win_sheet_multi),
            "--sheet-cols",
            "8",
            "--sheet-limit",
            "16",
            "--engine",
            "rust",
            "--out-dir",
            str(win_out_top),
        ]
    )
    assert rc == 0
    wtop = json.loads((win_out_top / "window_scan.json").read_text(encoding="utf-8"))
    assert wtop["results"][0]["hits"][0]["x"] < 100
    assert (tmp_path / "rs_win_multi_q_comp.png").exists()
    assert (tmp_path / "rs_win_multi_q_asym.png").exists()

    # Bot-only weights via direct rust_bridge.run_rust_window_scan -> right glyph (x~175) wins!
    wbot_sheet = tmp_path / "rs_win_bot_single.png"
    wbot = rust_bridge.run_rust_window_scan(
        fx["comp_pages"],
        [fx["q_comp"]],
        scales="52x66",
        stride=8,
        top_weight=0.0,
        bot_weight=1.0,
        sheet_out=wbot_sheet,
        sheet_cols=4,
        sheet_limit=8,
    )
    assert wbot["results"][0]["hits"][0]["x"] > 130
    assert wbot_sheet.exists()


def _build_v070_fixtures(tmp_path: Path) -> dict[str, Path]:
    from scipy import ndimage

    # 1. Narrow vertical frame (14x52) vs wide square frame (48x48)
    narrow = np.zeros((52, 14), dtype=bool)
    narrow[:4, :] = True
    narrow[-4:, :] = True
    narrow[:, :3] = True
    narrow[:, -3:] = True

    wide = np.zeros((48, 48), dtype=bool)
    wide[:4, :] = True
    wide[-4:, :] = True
    wide[:, :4] = True
    wide[:, -4:] = True

    def _mask_img(mask: np.ndarray, pad: int = 8) -> np.ndarray:
        h, w = mask.shape
        out = np.full((h + 2 * pad, w + 2 * pad), 240, dtype=np.uint8)
        out[pad : pad + h, pad : pad + w][mask] = 20
        return out

    q_narrow = tmp_path / "q_narrow.png"
    Image.fromarray(_mask_img(narrow, 8), mode="L").save(q_narrow)

    aspect_pages = tmp_path / "aspect_pages"
    aspect_pages.mkdir()
    ap = np.full((200, 260), 236, dtype=np.uint8)
    ap[60 : 60 + 52, 45 : 45 + 14][narrow] = 20
    ap[60 : 60 + 48, 160 : 160 + 48][wide] = 20
    Image.fromarray(ap, mode="L").save(aspect_pages / "p-aspect.png")

    # 2. Upright arch query + page containing +10° tilted arch + distractor X
    arch = np.zeros((44, 40), dtype=bool)
    arch[:4, :] = True
    arch[4:, :4] = True
    arch[4:, -4:] = True
    arch[4:, 18:22] = True
    arch[20:24, 4:36] = True

    q_arch = tmp_path / "q_arch_v070.png"
    Image.fromarray(_mask_img(arch, 10), mode="L").save(q_arch)

    tilted = ndimage.rotate(arch.astype(np.float32), 10.0, reshape=True, order=1, mode="constant", cval=0.0) >= 0.45
    rys, rxs = np.where(tilted)
    tilted_crop = tilted[int(rys.min()) : int(rys.max()) + 1, int(rxs.min()) : int(rxs.max()) + 1]

    rot_pages = tmp_path / "rot_pages"
    rot_pages.mkdir()
    rp = np.full((220, 260), 236, dtype=np.uint8)
    th, tw = tilted_crop.shape
    rp[65 : 65 + th, 45 : 45 + tw][tilted_crop] = 20
    for i in range(36):
        rp[70 + i, 175 + i : 179 + i] = 20
        rp[70 + i, 210 - i : 214 - i] = 20
    Image.fromarray(rp, mode="L").save(rot_pages / "p-rot.png")

    return {
        "q_narrow": q_narrow,
        "aspect_pages": aspect_pages,
        "q_arch": q_arch,
        "rot_pages": rot_pages,
        "narrow_mask": narrow,
        "wide_mask": wide,
    }


def test_v070_preserve_aspect_angles_and_chamfer_python_engine(tmp_path: Path) -> None:
    from epigraphy_kit.cli import _chamfer_grid_py, _chamfer_similarity_py

    # 1. Chamfer DT symmetry, [0, 1] bounds, and 2px jitter resilience
    base = np.zeros((48, 48), dtype=np.float32)
    base[8:40, 24] = 1.0
    base[24, 8:40] = 1.0
    jitter = np.zeros((48, 48), dtype=np.float32)
    jitter[8:40, 26] = 1.0
    jitter[26, 8:40] = 1.0
    cg_a = _chamfer_grid_py(base)
    cg_b = _chamfer_grid_py(jitter)
    s_ab = _chamfer_similarity_py(cg_a, cg_b)
    s_ba = _chamfer_similarity_py(cg_b, cg_a)
    assert abs(s_ab - s_ba) < 1e-6
    assert 0.0 <= s_ab <= 1.0
    assert s_ab > 0.65

    fx = _build_v070_fixtures(tmp_path)

    # 2. segment-scan --angles -10,0,10 (space-separated leading hyphen) + --preserve-aspect + --chamfer-weight
    seg_out = tmp_path / "py_seg_v070"
    seg_sheet = tmp_path / "py_seg_v070.png"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(fx["rot_pages"]),
            "--queries",
            str(fx["q_arch"]),
            "--preserve-aspect",
            "--angles",
            "-10,0,10",
            "--chamfer-weight",
            "0.35",
            "--sheet-out",
            str(seg_sheet),
            "--engine",
            "python",
            "--out-dir",
            str(seg_out),
        ]
    )
    assert rc == 0
    sdata = json.loads((seg_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert sdata["engine"] == "python"
    assert sdata["preserve_aspect"] is True
    assert sdata["angles"] == [-10.0, 0.0, 10.0]
    assert abs(sdata["chamfer_weight"] - 0.35) < 1e-4
    top_hit = sdata["results"][0]["hits"][0]
    assert top_hit["x"] < 100
    assert abs(top_hit["angle"] - 10.0) < 1e-3
    assert 0.0 <= top_hit["chamfer_score"] <= 1.0
    assert seg_sheet.exists()

    # 3. window-scan --preserve-aspect --angles -10,0,10 --chamfer-weight 0.35 on Python engine
    win_out = tmp_path / "py_win_v070"
    rc = main(
        [
            "window-scan",
            "--pages-dir",
            str(fx["rot_pages"]),
            "--queries",
            str(fx["q_arch"]),
            "--scales",
            "56x60",
            "--stride",
            "10",
            "--preserve-aspect",
            "--angles",
            "-10,0,10",
            "--chamfer-weight",
            "0.35",
            "--engine",
            "python",
            "--out-dir",
            str(win_out),
        ]
    )
    assert rc == 0
    wdata = json.loads((win_out / "window_scan.json").read_text(encoding="utf-8"))
    assert wdata["preserve_aspect"] is True
    assert wdata["results"][0]["hits"][0]["x"] < 100
    assert abs(wdata["results"][0]["hits"][0]["angle"] - 10.0) < 1e-3
    assert 0.0 <= wdata["results"][0]["hits"][0]["chamfer_score"] <= 1.0


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_v070_preserve_aspect_angles_and_chamfer_rust_engine(tmp_path: Path) -> None:
    import io
    import zipfile

    fx = _build_v070_fixtures(tmp_path)

    # 1. CODH match-codh --preserve-aspect + --chamfer-weight 0.35 via CLI (Rust)
    def _png_bytes(path: Path) -> bytes:
        return path.read_bytes()

    wide_img = np.full((64, 64), 240, dtype=np.uint8)
    wide_img[8:56, 8:56][fx["wide_mask"]] = 20
    wbuf = io.BytesIO()
    Image.fromarray(wide_img, mode="L").save(wbuf, format="PNG")

    zip_path = tmp_path / "TE00001_v070.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("TE00001/characters/U+7ACB/001.png", _png_bytes(fx["q_narrow"]))
        zf.writestr("TE00001/characters/U+56DE/002.png", wbuf.getvalue())

    codh_stretch = rust_bridge.run_rust_match_codh(
        fx["q_narrow"],
        [zip_path],
        mode="full",
        preserve_aspect=False,
    )
    codh_out = tmp_path / "rs_codh_v070"
    rc = main(
        [
            "match-codh",
            "--zips",
            str(zip_path),
            "--queries",
            str(fx["q_narrow"]),
            "--mode",
            "full",
            "--preserve-aspect",
            "--angles",
            "-8,0,8",
            "--chamfer-weight",
            "0.35",
            "--engine",
            "rust",
            "--out-dir",
            str(codh_out),
        ]
    )
    assert rc == 0
    cdata = json.loads((codh_out / "codh_matches.json").read_text(encoding="utf-8"))["q_narrow"]
    assert cdata["preserve_aspect"] is True
    assert cdata["angles"] == [-8.0, 0.0, 8.0]
    assert abs(cdata["chamfer_weight"] - 0.35) < 1e-4
    assert cdata["matches"][0]["char"] == "立"
    wide_st = next(m["score"] for m in codh_stretch["matches"] if m["char"] == "回")
    wide_lt = next(m["score"] for m in cdata["matches"] if m["char"] == "回")
    assert wide_lt < wide_st - 0.25

    # 2. segment-scan --angles -10,0,10 --chamfer-weight 0.35 via CLI (Rust)
    seg_out = tmp_path / "rs_seg_v070"
    rc = main(
        [
            "segment-scan",
            "--pages-dir",
            str(fx["rot_pages"]),
            "--queries",
            str(fx["q_arch"]),
            "--angles",
            "-10,0,10",
            "--chamfer-weight",
            "0.35",
            "--engine",
            "rust",
            "--out-dir",
            str(seg_out),
        ]
    )
    assert rc == 0
    sdata = json.loads((seg_out / "segment_scan.json").read_text(encoding="utf-8"))
    assert sdata["engine"] == "rust"
    assert sdata["angles"] == [-10.0, 0.0, 10.0]
    hit_seg = sdata["results"][0]["hits"][0]
    assert hit_seg["x"] < 100
    assert abs(hit_seg["angle"] - 10.0) < 1e-3
    assert 0.0 <= hit_seg["chamfer_score"] <= 1.0

    # 3. window-scan --preserve-aspect --angles -10,0,10 --chamfer-weight 0.35 via CLI + rust_bridge
    wdata = rust_bridge.run_rust_window_scan(
        fx["rot_pages"],
        [fx["q_arch"]],
        scales="56x60",
        stride=8,
        preserve_aspect=True,
        angles=[-10.0, 0.0, 10.0],
        chamfer_weight=0.35,
    )
    assert wdata["preserve_aspect"] is True
    assert wdata["angles"] == [-10.0, 0.0, 10.0]
    assert abs(wdata["chamfer_weight"] - 0.35) < 1e-4
    hit_win = wdata["results"][0]["hits"][0]
    assert hit_win["x"] < 100
    assert abs(hit_win["angle"] - 10.0) < 1e-3
    assert 0.70 < hit_win["chamfer_score"] <= 1.0


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_v090_match_parts_codh_rust_bridge(tmp_path: Path) -> None:
    import io
    import zipfile

    def _make_3reg_png(top: str, mid: str, bot: str) -> bytes:
        arr = np.full((112, 80), 242, dtype=np.uint8)

        def _draw(kind: str, y0: int, y1: int) -> None:
            bh = max(y1 - y0, 8)
            if kind == "crown":
                arr[y0 : y0 + 4, 14:66] = 20
                arr[y0 + 4 : y1, 14:18] = 20
                arr[y0 + 4 : y1, 62:66] = 20
            elif kind == "cross":
                ym = y0 + bh // 2
                arr[ym - 2 : ym + 2, 18:62] = 20
                arr[y0:y1, 38:42] = 20
            elif kind == "x":
                for i in range(bh):
                    fx = 18 + (i * 40) // bh
                    bx = 58 - (i * 40) // bh
                    arr[y0 + i, fx : min(fx + 4, 80)] = 20
                    arr[y0 + i, max(bx, 0) : min(bx + 4, 80)] = 20
            elif kind == "trident":
                arr[y0 : y1 - 4, 18:22] = 20
                arr[y0 : y1 - 4, 38:42] = 20
                arr[y0 : y1 - 4, 58:62] = 20
                arr[y1 - 4 : y1, 18:62] = 20
            else:
                for k in range(3):
                    by = y0 + (k * (bh - 4)) // 2
                    arr[by : by + 4, 16:64] = 20

        _draw(top, 12, 36)
        _draw(mid, 44, 68)
        _draw(bot, 76, 100)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q_path = tmp_path / "q_parts_v090.png"
    q_path.write_bytes(_make_3reg_png("crown", "cross", "trident"))

    zip_path = tmp_path / "TE00001_parts_v090.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        # True character with stylized/corrupted middle register stored as orthodox variant 爲 (U+7232)
        zf.writestr("TE00001/characters/U+7232/001.png", _make_3reg_png("crown", "x", "trident"))
        # Full 3-of-3 match (U+5BCC 富)
        zf.writestr("TE00001/characters/U+5BCC/002.png", _make_3reg_png("crown", "cross", "trident"))
        # Middle-register donor (U+7530 田)
        zf.writestr("TE00001/characters/U+7530/003.png", _make_3reg_png("x", "cross", "x"))
        # Distractor (U+5FB7 德)
        zf.writestr("TE00001/characters/U+5FB7/004.png", _make_3reg_png("bars", "bars", "bars"))

    sheet_path = tmp_path / "parts_v090_sheet.png"
    rep_robust = rust_bridge.match_parts_codh(
        q_path,
        [zip_path],
        parts="0.0:0.38,0.26:0.64,0.54:1.0",
        part_weights=[1.0, 1.0, 1.0],
        agg="robust",
        drop_worst=1,
        slide_tol=0.08,
        chamfer_weight=0.45,
        angles=[-8.0, 0.0, 8.0],
        expected="為",
        zscore_books=True,
        sheet_out=sheet_path,
        sheet_cols=4,
        sheet_limit=12,
    )
    assert rep_robust["engine"] == "rust"
    assert rep_robust["agg"] == "robust"
    assert len(rep_robust["per_part_top"]) == 3
    assert sheet_path.exists()
    assert rep_robust["expected_rank"]["char"] == "爲"
    assert rep_robust["expected_rank"]["codepoint"] == "U+7232"
    assert rep_robust["expected_rank"]["distinct_char_rank"] <= 2

    # In `min` mode, full 3-of-3 match (富) must beat 2-of-3 partial match (爲) decisively
    rep_min = rust_bridge.match_parts_codh(
        q_path,
        [zip_path],
        agg="min",
        angles="0",
    )
    assert rep_min["matches"][0]["char"] == "富"
    assert rep_min["matches"][0]["min_score"] > rep_min["matches"][1]["min_score"] + 0.25


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_v011_multi_aspect_part_warp_and_merge_vgap_rust_bridge(tmp_path: Path) -> None:
    import io
    import zipfile

    # --- Gap 1a: Non-uniform top-vs-bottom proportion warp in match-parts (--part-aspect multi) ---
    def _make_warped_3reg_png(
        top: str, top_w: int, mid: str, mid_w: int, bot: str, bot_w: int
    ) -> bytes:
        w, h = 88, 112
        arr = np.full((h, w), 242, dtype=np.uint8)

        def _draw(kind: str, y0: int, y1: int, bw: int) -> None:
            bh = max(y1 - y0, 8)
            x0 = (w - bw) // 2
            x1 = x0 + bw
            st = 3
            if kind == "crown":
                arr[y0 : y0 + st, x0:x1] = 20
                arr[y0 + st : y1, x0 : x0 + st] = 20
                arr[y0 + st : y1, x1 - st : x1] = 20
                cx = (x0 + x1) // 2
                arr[y0 : y0 + bh // 2, cx - 1 : cx + 2] = 20
            elif kind == "cross":
                ym = y0 + bh // 2
                cx = (x0 + x1) // 2
                arr[ym - 1 : ym + 2, x0:x1] = 20
                arr[y0:y1, cx - 1 : cx + 2] = 20
            elif kind == "trident":
                cx = (x0 + x1) // 2
                arr[y0 : y1 - st, x0 : x0 + st] = 20
                arr[y0 : y1 - st, cx - 1 : cx + 2] = 20
                arr[y0 : y1 - st, x1 - st : x1] = 20
                arr[y1 - st : y1, x0:x1] = 20
            else:
                for i in range(bh):
                    span = max(bw - st, 1)
                    fx = x0 + (i * span) // bh
                    bx = x0 + span - (i * span) // bh
                    arr[y0 + i, fx : min(fx + st, x1)] = 20
                    arr[y0 + i, bx : min(bx + st, x1)] = 20

        _draw(top, 12, 36, top_w)
        _draw(mid, 44, 68, mid_w)
        _draw(bot, 76, 100, bot_w)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q_warp = tmp_path / "q_warp_v011.png"
    q_warp.write_bytes(_make_warped_3reg_png("crown", 20, "cross", 34, "trident", 62))

    zip_warp = tmp_path / "TE00001_v011_warp.zip"
    with zipfile.ZipFile(zip_warp, "w") as zf:
        zf.writestr(
            "TE00001/characters/U+5BCC/001.png",
            _make_warped_3reg_png("crown", 58, "cross", 34, "trident", 22),
        )
        zf.writestr(
            "TE00001/characters/U+5FB7/002.png",
            _make_warped_3reg_png("x", 20, "x", 34, "x", 62),
        )

    rep_parts_lt = rust_bridge.match_parts_codh(
        q_warp,
        [zip_warp],
        part_aspect="letterbox",
        slide_tol=0.0,
        angles="0",
        expected="富",
    )
    rep_parts_ma = rust_bridge.match_parts_codh(
        q_warp,
        [zip_warp],
        part_aspect="multi",
        slide_tol=0.0,
        angles="0",
        zscore_books=True,
        dedup_identical=True,
        expected="富",
    )
    assert rep_parts_lt["part_aspect"] == "letterbox"
    assert rep_parts_ma["part_aspect"] == "multi"
    assert rep_parts_ma["zscore_books"] is True
    assert rep_parts_ma["matches"][0]["char"] == "富"
    assert rep_parts_ma["expected_rank"]["rank"] == 1
    lt_hit = next(h for h in rep_parts_lt["matches"] if h["char"] == "富")
    ma_hit = rep_parts_ma["matches"][0]
    assert ma_hit["part_scores"][0] > lt_hit["part_scores"][0] + 0.15
    assert ma_hit["part_scores"][2] > lt_hit["part_scores"][2] + 0.15
    assert ma_hit["score"] > lt_hit["score"] + 0.12

    # --- Gap 1b: match-codh --multi-aspect rescues narrow woodblock from wide query ---
    def _make_sized_arch_png(gw: int, gh: int) -> bytes:
        pad = 10
        arr = np.full((gh + 2 * pad, gw + 2 * pad), 242, dtype=np.uint8)
        st = max(3, min(5, gw // 10))
        arr[pad : pad + st, pad : pad + gw] = 20
        mx = pad + gw // 2 - st // 2
        arr[pad + st : pad + gh, pad : pad + st] = 20
        arr[pad + st : pad + gh, pad + gw - st : pad + gw] = 20
        arr[pad + st : pad + gh, mx : mx + st] = 20
        my = pad + gh // 2 - st // 2
        arr[my : my + st, pad : pad + gw] = 20
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q_wide = tmp_path / "q_wide_v011.png"
    q_wide.write_bytes(_make_sized_arch_png(54, 60))

    zip_ma = tmp_path / "TE00002_v011_ma.zip"
    with zipfile.ZipFile(zip_ma, "w") as zf:
        zf.writestr("TE00002/characters/U+5BCC/001.png", _make_sized_arch_png(28, 60))
        # Wide distractor X
        x_arr = np.full((64, 64), 242, dtype=np.uint8)
        for i in range(10, 54):
            x_arr[i, i : min(i + 5, 64)] = 20
            x_arr[i, max(58 - i, 0) : max(63 - i, 0)] = 20
        xbuf = io.BytesIO()
        Image.fromarray(x_arr, mode="L").save(xbuf, format="PNG")
        zf.writestr("TE00002/characters/U+5FB7/002.png", xbuf.getvalue())

    codh_lt = rust_bridge.match_codh(q_wide, [zip_ma], mode="full", multi_aspect=False)
    codh_ma = rust_bridge.match_codh(
        q_wide, [zip_ma], mode="full", multi_aspect=True, expected="富"
    )
    assert codh_ma["multi_aspect"] is True
    assert codh_ma["matches"][0]["char"] == "富"
    assert codh_ma["expected_rank"]["rank"] == 1
    lt_s = next(m["score"] for m in codh_lt["matches"] if m["char"] == "富")
    ma_s = codh_ma["matches"][0]["score"]
    assert ma_s > lt_s + 0.15

    # --- Gap 2: segment-scan --merge-vgap 10 --multi-aspect on multi-column page ---
    pages_dir = tmp_path / "v011_vgap_pages"
    pages_dir.mkdir()
    page = np.full((260, 300), 236, dtype=np.uint8)
    # Column dividers at x=16, x=150, x=282 and horizontal borders at y=16, y=145, y=242
    page[16:244, 16:18] = 20
    page[16:244, 150:152] = 20
    page[16:244, 282:284] = 20
    page[16:18, 16:284] = 20
    page[145:147, 16:284] = 20
    page[242:244, 16:284] = 20

    def _stamp_stacked(arr: np.ndarray, ox: int, oy: int, gw: int, gap: int) -> None:
        # Upper crown (gw x 18)
        arr[oy : oy + 4, ox : ox + gw] = 20
        arr[oy + 4 : oy + 18, ox : ox + 3] = 20
        arr[oy + 4 : oy + 18, ox + gw - 3 : ox + gw] = 20
        arr[oy + 4 : oy + 18, ox + gw // 2 - 1 : ox + gw // 2 + 2] = 20
        # Lower box (gw x 22) separated by `gap` px white space
        by = oy + 18 + gap
        arr[by : by + 4, ox : ox + gw] = 20
        arr[by + 18 : by + 22, ox : ox + gw] = 20
        arr[by + 4 : by + 18, ox : ox + 3] = 20
        arr[by + 4 : by + 18, ox + gw - 3 : ox + gw] = 20

    # Column 1 (upper cell): narrow 24x48 stacked glyph with 8px horizontal white gap
    _stamp_stacked(page, 68, 52, 24, 8)
    # Column 2: two boxes separated by horizontal divider at y=145 (must NOT merge!)
    page[121:141, 196:232] = 20
    page[125:137, 200:228] = 236
    page[151:171, 196:232] = 20
    page[155:167, 200:228] = 236
    Image.fromarray(page, mode="L").save(pages_dir / "p-001.png")

    # Wider stacked query (42x48)
    q_stk_arr = np.full((72, 64), 240, dtype=np.uint8)
    _stamp_stacked(q_stk_arr, 11, 12, 42, 8)
    q_stk = tmp_path / "q_stk_v011.png"
    Image.fromarray(q_stk_arr, mode="L").save(q_stk)

    seg_rep = rust_bridge.segment_scan(
        pages_dir,
        [q_stk],
        mode="full",
        dilate_radius=2,
        merge_vgap=10,
        multi_aspect=True,
    )
    assert seg_rep["merge_vgap"] == 10
    assert seg_rep["multi_aspect"] is True
    hits = seg_rep["results"][0]["hits"]
    assert hits[0]["x"] < 140
    assert hits[0]["h"] >= 46
    assert hits[0]["score"] > 0.78
    # Verify Column 2 boxes across horizontal divider y=145 were NOT merged!
    assert not any(h["x"] > 155 and h["y"] < 140 and (h["y"] + h["h"]) > 155 for h in hits)


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs binary not built")
def test_v012_multi_query_match_codh_and_match_parts_bridge(tmp_path: Path) -> None:
    """Verify v0.12.0 multi-query batching in match_codh & match_parts_codh plus per_part_top score field."""
    import io
    import zipfile

    def _make_arch_png() -> bytes:
        arr = np.full((64, 64), 242, dtype=np.uint8)
        arr[8:13, 10:54] = 20
        arr[13:56, 10:15] = 20
        arr[13:56, 49:54] = 20
        arr[13:56, 30:34] = 20
        arr[30:34, 16:48] = 20
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    def _make_cross_png() -> bytes:
        arr = np.full((64, 64), 242, dtype=np.uint8)
        for i in range(10, 54):
            arr[i, i : min(i + 5, 64)] = 20
            arr[i, max(58 - i, 0) : max(63 - i, 0)] = 20
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q1 = tmp_path / "q_arch_v012.png"
    q2 = tmp_path / "q_cross_v012.png"
    q1.write_bytes(_make_arch_png())
    q2.write_bytes(_make_cross_png())

    zpath = tmp_path / "TE00001_v012.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("TE00001/characters/U+5BCC/001.png", _make_arch_png())
        zf.writestr("TE00001/characters/U+5FB7/002.png", _make_cross_png())

    # 1. Multi-query match_codh
    codh_sheet = tmp_path / "codh_multi.png"
    codh_batch = rust_bridge.match_codh(
        [q1, q2],
        [zpath],
        multi_aspect=True,
        expected=["富", "德"],
        sheet_out=codh_sheet,
    )
    assert codh_batch["engine"] == "rust"
    assert len(codh_batch["results"]) == 2
    assert codh_batch["results"][0]["matches"][0]["char"] == "富"
    assert codh_batch["results"][1]["matches"][0]["char"] == "德"
    assert codh_batch["results"][0]["expected_rank"]["rank"] == 1
    assert codh_batch["results"][1]["expected_rank"]["rank"] == 1
    assert (tmp_path / "codh_multi_q_arch_v012.png").is_file()
    assert (tmp_path / "codh_multi_q_cross_v012.png").is_file()

    # 2. Multi-query match_parts_codh + uniform `score` field on per_part_top[*].hits[*]
    parts_sheet = tmp_path / "parts_multi.png"
    parts_batch = rust_bridge.match_parts_codh(
        [q1, q2],
        [zpath],
        angles="0",
        agg="robust",
        drop_worst=1,
        sheet_out=parts_sheet,
    )
    assert parts_batch["engine"] == "rust"
    assert len(parts_batch["results"]) == 2
    assert parts_batch["results"][0]["matches"][0]["char"] == "富"
    assert parts_batch["results"][1]["matches"][0]["char"] == "德"
    for qr in parts_batch["results"]:
        for grp in qr["per_part_top"]:
            assert grp["hits"]
            for h in grp["hits"]:
                assert h["score"] == h["part_score"]
    assert (tmp_path / "parts_multi_q_arch_v012.png").is_file()
    assert (tmp_path / "parts_multi_q_cross_v012.png").is_file()


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs release binary not built")
def test_v0130_dog_min_book_freq_per_char_and_expand_variants_bridge(tmp_path: Path) -> None:
    import io
    import zipfile

    # 1. Pooled-ink 4-bar synthetic image for extract_components(dog=True)
    yy, xx = np.mgrid[0:128, 0:128]
    wash = np.exp(-0.5 * (((xx - 64.0) / 30.0) ** 2 + ((yy - 60.0) / 18.0) ** 2))
    bg = np.clip(np.round(230.0 - 165.0 * wash), 0, 255).astype(np.uint8)
    pooled = np.stack([bg, bg, bg], axis=-1)
    for by in (48, 55, 62, 69):
        pooled[by : by + 3, 40:88] = (18, 18, 18)
    pooled_path = tmp_path / "pooled_bars_v013.png"
    Image.fromarray(pooled, mode="RGB").save(pooled_path)

    comp_no_dog = rust_bridge.extract_components(pooled_path, dog=False)
    assert comp_no_dog["dog"] is False
    assert comp_no_dog["component_count"] == 1

    comp_dog = rust_bridge.extract_components(pooled_path, dog=True)
    assert comp_dog["dog"] is True
    assert comp_dog["component_count"] == 4

    # 2. match_codh + match_parts_codh with dog, min_book_freq, per_char, expand_variants
    def _make_glyph(arch: bool) -> bytes:
        arr = np.full((64, 64), 242, dtype=np.uint8)
        if arch:
            arr[8:13, 10:54] = 20
            arr[13:56, 10:15] = 20
            arr[13:56, 49:54] = 20
            arr[13:56, 30:34] = 20
            arr[30:34, 16:48] = 20
        else:
            for i in range(10, 54):
                arr[i, i : min(i + 5, 64)] = 20
                arr[i, max(58 - i, 0) : max(63 - i, 0)] = 20
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q1 = tmp_path / "q_v013.png"
    q1.write_bytes(_make_glyph(True))

    z1 = tmp_path / "TE00001_v013.zip"
    z2 = tmp_path / "TE00002_v013.zip"
    with zipfile.ZipFile(z1, "w") as zf:
        zf.writestr("TE00001/characters/U+7232/001.png", _make_glyph(True))
        zf.writestr("TE00001/characters/U+7232/002.png", _make_glyph(True))
        zf.writestr("TE00001/characters/U+5BF6/001.png", _make_glyph(False))
        zf.writestr("TE00001/characters/U+5FB7/001.png", _make_glyph(True))
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("TE00002/characters/U+7232/003.png", _make_glyph(True))
        zf.writestr("TE00002/characters/U+5BF6/002.png", _make_glyph(False))

    sheet_path = tmp_path / "codh_balanced_v013.png"
    codh_res = rust_bridge.run_rust_match_codh(
        q1,
        [z1, z2],
        dog=True,
        min_book_freq=2,
        chars="為宝德",
        expand_variants=True,
        per_char=2,
        dedup_identical=False,
        sheet_out=sheet_path,
    )
    assert codh_res["dog"] is True
    assert codh_res["min_book_freq"] == 2
    assert codh_res["per_char"] == 2
    assert [m["char"] for m in codh_res["matches"]] == ["爲", "爲", "寶", "寶"]
    assert sheet_path.is_file()

    parts_res = rust_bridge.match_parts_codh(
        q1,
        [z1, z2],
        dog=True,
        min_book_freq=2,
        chars="為宝德",
        expand_variants=True,
        angles="0",
    )
    assert parts_res["dog"] is True
    assert parts_res["min_book_freq"] == 2
    assert parts_res["headwords_kept"] == 2
    assert all(m["char"] != "德" for m in parts_res["matches"])


def test_rust_bridge_v014_border_drop_close_keep_box_and_parts_presets(tmp_path: Path) -> None:
    import io
    import zipfile

    if not rust_bridge.has_rust_engine():
        pytest.skip("compiled epigraphy-rs binary not available")

    # 1. Components with drop_border_components, close_radius, and keep_box
    arr = np.full((120, 120, 3), (238, 236, 230), dtype=np.uint8)
    arr[0:8, 10:110] = (20, 20, 20)  # border shadow
    arr[26:38, 30:90] = (20, 20, 20)  # upper interior bar
    arr[66:80, 36:84] = (20, 20, 20)  # lower interior block part 1
    arr[82:96, 36:84] = (20, 20, 20)  # lower interior block part 2 (2px gap)
    comp_img = tmp_path / "comp_v014.png"
    Image.fromarray(arr, mode="RGB").save(comp_img)

    insp = rust_bridge.extract_components(
        comp_img,
        drop_border_components=True,
        close_radius=1,
    )
    assert insp["drop_border_components"] is True
    assert insp["close_radius"] == 1
    assert insp["component_count"] == 2

    iso_path = tmp_path / "iso_v014.png"
    iso = rust_bridge.isolate_components(
        comp_img,
        iso_path,
        keep_box=(0.20, 0.50, 0.80, 0.95),
        drop_border_components=True,
        close_radius=1,
        pad=8,
    )
    assert iso_path.is_file()
    assert iso["isolation"]["keep_box_selected_ids"] == [1]
    assert iso["isolation"]["kept_ids"] == [1]

    # 2. match_codh & match_parts_codh with drop_border_components and parts_preset="quad"
    def _make_quad_bytes(alt: bool) -> bytes:
        g = np.full((96, 96), 240, dtype=np.uint8)
        g[12:16, 12:40] = 20
        g[36:40, 12:40] = 20
        g[12:40, 12:16] = 20
        g[12:40, 36:40] = 20
        g[12:40, 68:72] = 20
        g[24:28, 56:84] = 20
        if alt:
            g[56:84, 24:28] = 20
            g[68:72, 12:40] = 20
        else:
            for by in (58, 68, 78):
                g[by : by + 4, 12:40] = 20
        for bx in (58, 68, 78):
            g[56:84, bx : bx + 4] = 20
        buf = io.BytesIO()
        Image.fromarray(g, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    q_path = tmp_path / "q_quad_v014.png"
    q_path.write_bytes(_make_quad_bytes(False))
    z_path = tmp_path / "TE00027_v014.zip"
    with zipfile.ZipFile(z_path, "w") as zf:
        zf.writestr("TE00027/characters/U+5BCC/001.png", _make_quad_bytes(False))
        zf.writestr("TE00039/characters/U+5FB7/002.png", _make_quad_bytes(True))

    codh_out = rust_bridge.run_rust_match_codh(
        q_path,
        [z_path],
        drop_border_components=True,
    )
    assert codh_out["drop_border_components"] is True
    assert codh_out["matches"][0]["book_name"] == "印篆貫珠1"

    parts_out = rust_bridge.match_parts_codh(
        q_path,
        [z_path],
        parts_preset="quad",
        agg="robust",
        drop_worst=1,
        drop_border_components=True,
        angles="0",
    )
    assert parts_out["parts_preset"] == "quad"
    assert parts_out["drop_border_components"] is True
    assert len(parts_out["parts"]) == 4
    assert parts_out["matches"][0]["char"] == "富"


def test_rust_bridge_v015_epidx_build_query_and_border_drop(tmp_path: Path) -> None:
    import io
    import zipfile

    import epigraphy_kit

    # Top-level re-exports
    assert epigraphy_kit.build_rust_index is rust_bridge.build_rust_index
    assert epigraphy_kit.query_rust_index is rust_bridge.query_rust_index

    with pytest.raises(ValueError, match="zip_paths"):
        rust_bridge.build_rust_index([], tmp_path / "empty.epidx")

    if not rust_bridge.has_rust_engine():
        pytest.skip("compiled epigraphy-rs binary not available")

    def _draw_glyph_bytes(kind: str, border_shadow: bool = False) -> bytes:
        g = np.full((96, 96), 240, dtype=np.uint8)
        if kind == "frame_cross":
            # Distinct outer box + inner cross (rich holes + junctions)
            g[18:22, 18:78] = 20
            g[74:78, 18:78] = 20
            g[18:78, 18:22] = 20
            g[18:78, 74:78] = 20
            g[46:50, 22:74] = 20
            g[22:74, 46:50] = 20
        elif kind == "three_bars":
            # Three horizontal bars + vertical spine
            for y in (22, 46, 70):
                g[y : y + 4, 20:76] = 20
            g[22:74, 46:50] = 20
        elif kind == "double_col":
            # Two vertical columns + top cap
            g[20:24, 20:76] = 20
            g[20:78, 28:32] = 20
            g[20:78, 64:68] = 20
        else:
            # Diagonal X-like shape
            for i in range(20, 76):
                g[i - 1 : i + 2, i - 1 : i + 2] = 20
                g[i - 1 : i + 2, 95 - i - 1 : 95 - i + 2] = 20
        if border_shadow:
            # Heavy peripheral border rim shadow along top & left edges
            g[0:9, 0:96] = 15
            g[0:96, 0:9] = 15
        buf = io.BytesIO()
        Image.fromarray(g, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    # Build two disjoint synthetic CODH ZIPs (two books) so multi-book consensus & min_book_freq exercise cleanly
    z1 = tmp_path / "TE00001_v015.zip"
    z2 = tmp_path / "TE00005_v015.zip"
    with zipfile.ZipFile(z1, "w") as zf:
        zf.writestr("TE00001/characters/U+7530/001.png", _draw_glyph_bytes("frame_cross"))  # 田
        zf.writestr("TE00001/characters/U+738B/002.png", _draw_glyph_bytes("three_bars"))  # 王
        zf.writestr("TE00001/characters/U+9580/003.png", _draw_glyph_bytes("double_col"))  # 門
        zf.writestr("TE00001/characters/U+4E42/004.png", _draw_glyph_bytes("diag_x"))  # 乂
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("TE00005/characters/U+7530/005.png", _draw_glyph_bytes("frame_cross"))  # 田
        zf.writestr("TE00005/characters/U+738B/006.png", _draw_glyph_bytes("three_bars"))  # 王
        zf.writestr("TE00005/characters/U+5BF6/007.png", _draw_glyph_bytes("double_col"))  # 寶

    idx_path = tmp_path / "corpus_v015.epidx"
    build_rep = rust_bridge.build_rust_index([z1, z2], idx_path, threads=2)
    assert idx_path.is_file()
    assert build_rep["format"] == "EPIDX004"
    assert build_rep["book_count"] == 2
    assert build_rep["valid_entries"] == 7

    q_clean = tmp_path / "q_clean.png"
    q_clean.write_bytes(_draw_glyph_bytes("frame_cross"))
    q_bars = tmp_path / "q_bars.png"
    q_bars.write_bytes(_draw_glyph_bytes("three_bars"))
    q_rim = tmp_path / "q_rim.png"
    q_rim.write_bytes(_draw_glyph_bytes("frame_cross", border_shadow=True))

    # 1. Single-query full EPIDX004 search with sheet_out + save_mask + expected
    sheet_path = tmp_path / "epidx_sheet.png"
    mask_path = tmp_path / "epidx_mask.png"
    res = rust_bridge.query_rust_index(
        idx_path,
        q_clean,
        top=10,
        max_per_char=2,
        expected="田",
        angles="-8,0,8",
        multi_aspect=True,
        rerank_pool=50,
        fgw_weight=0.32,
        chamfer_weight=0.20,
        elastic_quad_weight=0.20,
        consensus_weight=0.02,
        zscore_books=True,
        save_mask=mask_path,
        sheet_out=sheet_path,
        threads=2,
    )
    assert res["matches"][0]["char"] == "田"
    assert res["expected_rank"]["distinct_char_rank"] == 1
    assert res["matches"][0]["fgw_score"] is not None
    assert res["matches"][0]["chamfer_score"] is not None
    assert res["matches"][0]["elastic_quad_score"] is not None
    assert res["matches"][0]["binarize_mode"] == "raw"
    assert sheet_path.is_file()
    assert mask_path.is_file()

    # 2. Peripheral --drop-border-components + --dual-binarize strips rim shadow and retrieves 田 #1
    res_rim = rust_bridge.query_rust_index(
        idx_path,
        q_rim,
        top=10,
        drop_border_components=True,
        dual_binarize=True,
        angles="0",
        threads=2,
    )
    assert res_rim["dual_binarize"] is True
    assert res_rim["matches"][0]["char"] == "田"
    assert res_rim["matches"][0]["binarize_mode"] in {"raw", "dog"}

    # 3. Ablation flags, partial_ot, min_book_freq, chars + expand_variants + per_char
    res_abl = rust_bridge.query_rust_index(
        idx_path,
        q_bars,
        top=10,
        min_book_freq=2,
        no_hog245=True,
        no_topo=True,
        no_quad=True,
        no_dual_pool=True,
        no_fgw=True,
        no_chamfer=True,
        no_elastic_quad=True,
        no_mass_guard=True,
        no_consensus=True,
        multi_aspect=False,
        angles="0",
        threads=2,
    )
    assert res_abl["min_book_freq"] == 2
    assert res_abl["no_hog245"] is True
    assert res_abl["no_dual_pool"] is True
    assert res_abl["no_fgw"] is True
    assert res_abl["no_chamfer"] is True
    assert res_abl["no_elastic_quad"] is True
    assert res_abl["no_mass_guard"] is True
    assert res_abl["no_consensus"] is True
    assert res_abl["multi_aspect"] is False
    assert all(m["char"] in {"田", "王"} for m in res_abl["matches"])

    res_var = rust_bridge.query_rust_index(
        idx_path,
        q_clean,
        chars="宝田",
        expand_variants=True,
        per_char=2,
        partial_ot=True,
        dedup_identical=False,
        angles="0",
        threads=2,
    )
    assert res_var["partial_ot"] is True
    assert res_var["per_char"] == 2
    assert {m["char"] for m in res_var["matches"]} == {"田", "寶"}

    # 4. Multi-query batch mode
    batch_res = rust_bridge.query_rust_index(
        idx_path,
        [q_clean, q_bars],
        top=5,
        angles="0",
        threads=2,
    )
    assert "results" in batch_res
    assert len(batch_res["results"]) == 2
    assert batch_res["results"][0]["matches"][0]["char"] == "田"
    assert batch_res["results"][1]["matches"][0]["char"] == "王"

    # 5. Indexed elastic part modes: quad and strip (plus invalid mode guard)
    res_quad = rust_bridge.query_rust_index(
        idx_path,
        q_clean,
        mode="quad",
        top=5,
        angles="0",
        threads=2,
    )
    assert res_quad["mode"] == "quad"
    assert res_quad["matches"][0]["char"] == "田"
    assert res_quad["matches"][0].get("chamfer_score") is None
    assert res_quad["matches"][0]["elastic_quad_score"] is not None
    assert res_quad["matches"][0]["fgw_score"] is not None

    res_strip = rust_bridge.query_rust_index(
        idx_path,
        q_bars,
        mode="strip",
        top=5,
        angles="0",
        threads=2,
    )
    assert res_strip["mode"] == "strip"
    assert res_strip["matches"][0]["char"] == "王"
    assert res_strip["matches"][0].get("chamfer_score") is None
    assert res_strip["matches"][0]["elastic_quad_score"] is not None

    # 6. Native in-memory tri-view RRF mode: ensemble (with max_per_char=2, dual_binarize & merge_variants)
    dual_mask_path = tmp_path / "epidx_dual_mask.png"
    dual_sheet_path = tmp_path / "epidx_dual_sheet.png"
    res_ens = rust_bridge.query_rust_index(
        idx_path,
        q_clean,
        mode="ensemble",
        dual_binarize=True,
        merge_variants=True,
        max_per_char=2,
        top=5,
        expected="田",
        angles="0",
        save_mask=dual_mask_path,
        sheet_out=dual_sheet_path,
        threads=2,
    )
    assert res_ens["mode"] == "ensemble"
    assert res_ens["dual_binarize"] is True
    assert res_ens["merge_variants"] is True
    assert res_ens["matches"][0]["char"] == "田"
    assert res_ens["expected_rank"]["distinct_char_rank"] == 1
    assert 0.999 <= res_ens["matches"][0]["score"] <= 1.0
    assert res_ens["matches"][0]["fgw_score"] is not None
    assert res_ens["matches"][0]["chamfer_score"] is not None
    assert res_ens["matches"][0]["elastic_quad_score"] is not None
    assert res_ens["matches"][0]["consensus_boost"] is not None
    assert res_ens["matches"][0]["binarize_mode"] in {"raw", "dog"}
    assert dual_mask_path.is_file()
    assert dual_sheet_path.is_file()
    with Image.open(mask_path) as im_single, Image.open(dual_mask_path) as im_dual:
        assert im_dual.size[1] > im_single.size[1] + 240

    with pytest.raises(ValueError, match="mode must be one of"):
        rust_bridge.query_rust_index(idx_path, q_clean, mode="invalid")


def test_rust_bridge_v017_soft_tri_binarize_close_and_decompose_query(tmp_path: Path) -> None:
    import io
    import zipfile

    import epigraphy_kit

    assert epigraphy_kit.decompose_rust_query is rust_bridge.decompose_rust_query

    if not rust_bridge.has_rust_engine():
        pytest.skip("compiled epigraphy-rs binary not available")

    def _encode_rgb(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    left = np.full((64, 64, 3), (242, 238, 228), dtype=np.uint8)
    left[10:54, 26:38] = (20, 20, 20)
    left[28:36, 14:50] = (20, 20, 20)

    right = np.full((64, 64, 3), (242, 238, 228), dtype=np.uint8)
    right[10:18, 12:52] = (20, 20, 20)
    right[46:54, 12:52] = (20, 20, 20)
    right[10:54, 28:36] = (20, 20, 20)

    comp = np.full((64, 96, 3), (242, 238, 228), dtype=np.uint8)
    comp[10:54, 18:26] = (20, 20, 20)
    comp[28:36, 8:36] = (20, 20, 20)
    comp[10:18, 52:88] = (20, 20, 20)
    comp[46:54, 52:88] = (20, 20, 20)
    comp[10:54, 66:74] = (20, 20, 20)

    z_path = tmp_path / "TE00001_v017.zip"
    with zipfile.ZipFile(z_path, "w") as zf:
        zf.writestr("TE00001/characters/U+6C34/001.png", _encode_rgb(left))
        zf.writestr("TE00001/characters/U+5DE5/001.png", _encode_rgb(right))
        zf.writestr("TE00001/characters/U+6C5F/001.png", _encode_rgb(comp))

    idx_path = tmp_path / "v017.epidx"
    rust_bridge.build_rust_index([z_path], idx_path, threads=2)

    q_path = tmp_path / "q_comp.png"
    q_path.write_bytes(_encode_rgb(comp))
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("U+6C5F\t江\t⿰氵工\n", encoding="utf-8")

    tri_mask = tmp_path / "tri_mask.png"
    res_tri = rust_bridge.query_rust_index(
        idx_path,
        q_path,
        tri_binarize=True,
        close_radius=1,
        angles="0",
        save_mask=tri_mask,
        threads=2,
    )
    assert res_tri["tri_binarize"] is True
    assert res_tri["close_radius"] == 1
    assert res_tri["matches"][0]["char"] == "江"
    assert tri_mask.is_file()

    res_soft = rust_bridge.query_rust_index(
        idx_path,
        q_path,
        soft_binarize=True,
        angles="0",
        threads=2,
    )
    assert res_soft["soft_binarize"] is True
    assert res_soft["matches"][0]["binarize_mode"] == "soft"

    dec_sheet = tmp_path / "dec_sheet.png"
    res_dec = rust_bridge.decompose_rust_query(
        idx_path,
        q_path,
        ids_file=ids_path,
        tri_binarize=True,
        radical_top=10,
        expected="江",
        angles="0",
        sheet_out=dec_sheet,
        threads=2,
    )
    assert res_dec["tri_binarize"] is True
    assert res_dec["matches"][0]["char"] == "江"
    assert res_dec["matches"][0]["ids"]["axis"] == "LR"
    assert res_dec["expected_rank"]["distinct_char_rank"] == 1
    assert dec_sheet.is_file()










