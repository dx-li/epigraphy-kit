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

