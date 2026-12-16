"""Tests for FFT ZNCC woodblock page scanning, calibration, NMS, and JSON export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epigraphy_kit.woodblock_scan import (
    ScanConfig,
    ScanHit,
    box_iou,
    calibrate_page,
    export_hits_json,
    non_max_suppression,
    render_pdf_pages,
    scan_woodblock_pages,
)
from tests.conftest import make_synthetic_woodblock_page


def test_calibrate_finds_planted_glyph_at_rank_1(synthetic_query_and_page: dict[str, object]) -> None:
    query_path = synthetic_query_and_page["query_path"]
    page_path = synthetic_query_and_page["page_path"]
    expected_box = synthetic_query_and_page["expected_box"]
    assert isinstance(query_path, Path)
    assert isinstance(page_path, Path)
    assert isinstance(expected_box, tuple)

    cfg = ScanConfig(heights=(24, 28, 32), aspect_factors=(0.95, 1.05), nms_radius=16)
    result = calibrate_page(
        query_path=query_path,
        page_path=page_path,
        config=cfg,
        expected_box=expected_box,
        iou_threshold=0.45,
        top_k=5,
    )
    assert result.hits
    assert result.matched_rank == 1, f"Expected rank #1, got {result.matched_rank} (hits={result.hits[:3]})"
    assert result.best_iou is not None and result.best_iou >= 0.45
    assert result.hits[0].score > 0.50


def test_scan_woodblock_pages_single_and_multiprocess(
    tmp_path: Path,
    synthetic_query_and_page: dict[str, object],
) -> None:
    query_path = synthetic_query_and_page["query_path"]
    page1_path = synthetic_query_and_page["page_path"]
    expected_box = synthetic_query_and_page["expected_box"]
    assert isinstance(query_path, Path)
    assert isinstance(page1_path, Path)
    assert isinstance(expected_box, tuple)

    # Create a second page containing ONLY distractors (no target_arch)
    page2_img, _ = make_synthetic_woodblock_page(
        planted_pattern="concentric_o",
        planted_pos=(140, 110),
        glyph_size=28,
        seed=202,
    )
    page2_path = tmp_path / "p-002.png"
    page2_img.save(page2_path)

    for workers in (1, 2):
        progress_events: list[tuple[int, int]] = []
        cfg = ScanConfig(heights=(26, 30), aspect_factors=(0.95, 1.05), workers=workers)
        results = scan_woodblock_pages(
            query_paths={"target": query_path},
            page_paths=[page1_path, page2_path],
            config=cfg,
            progress_callback=lambda done, total: progress_events.append((done, total)),
        )
        assert len(progress_events) == 2
        hits = results["target"]
        assert hits
        top = hits[0]
        assert top.page == "p-001"
        assert box_iou((top.x, top.y, top.w, top.h), expected_box) >= 0.40

    out_json = export_hits_json(results, tmp_path / "summary.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "target" in loaded
    assert loaded["target"][0]["page"] == "p-001"


def test_non_max_suppression_deduplicates_per_page() -> None:
    hits = [
        ScanHit(score=0.90, page="p-001", page_path="p-001.png", x=100, y=100, w=28, h=28),
        ScanHit(score=0.85, page="p-001", page_path="p-001.png", x=104, y=105, w=28, h=28),
        ScanHit(score=0.80, page="p-001", page_path="p-001.png", x=200, y=200, w=28, h=28),
        ScanHit(score=0.75, page="p-002", page_path="p-002.png", x=102, y=102, w=28, h=28),
    ]
    kept = non_max_suppression(hits, radius=18)
    assert len(kept) == 3
    assert [h.score for h in kept] == [0.90, 0.80, 0.75]


def test_render_pdf_pages_missing_binary_and_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="pdftoppm is not installed"):
        render_pdf_pages(tmp_path / "missing.pdf", tmp_path / "out")

    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pdftoppm")
    with pytest.raises(FileNotFoundError):
        render_pdf_pages(tmp_path / "missing.pdf", tmp_path / "out")
