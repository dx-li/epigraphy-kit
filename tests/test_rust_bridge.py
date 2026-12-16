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
