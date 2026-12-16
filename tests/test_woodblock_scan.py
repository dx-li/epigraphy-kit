"""Tests for FFT ZNCC woodblock page scanning, calibration, NMS, and JSON export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epigraphy_kit.woodblock_scan import (
    PageCooccurrence,
    ScanConfig,
    ScanHit,
    box_iou,
    calibrate_page,
    export_hits_json,
    non_max_suppression,
    rank_page_cooccurrence,
    render_pdf_pages,
    scan_woodblock_cooccurrence,
    scan_woodblock_pages,
)
from tests.conftest import (
    draw_synthetic_glyph,
    make_curved_artifact_image,
    make_synthetic_woodblock_page,
)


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


def test_rank_page_cooccurrence_and_json_export(tmp_path: Path) -> None:
    hits_by_query = {
        "q1": [
            ScanHit(score=0.72, page="p-001", page_path="p-001.png", x=10, y=10, w=28, h=28),
            ScanHit(score=0.68, page="p-002", page_path="p-002.png", x=20, y=20, w=28, h=28),
            ScanHit(score=0.40, page="p-002", page_path="p-002.png", x=80, y=80, w=28, h=28),
        ],
        "q2": [
            ScanHit(score=0.66, page="p-002", page_path="p-002.png", x=60, y=60, w=28, h=28),
            ScanHit(score=0.20, page="p-003", page_path="p-003.png", x=30, y=30, w=28, h=28),
        ],
    }
    ranked = rank_page_cooccurrence(hits_by_query, min_query_score=0.30, top_k=5)
    assert len(ranked) == 2
    assert isinstance(ranked[0], PageCooccurrence)
    assert ranked[0].page == "p-002"
    assert ranked[0].matched_queries == 2
    assert ranked[0].total_score == pytest.approx(0.68 + 0.66, abs=1e-4)
    assert ranked[1].page == "p-001"
    assert ranked[1].matched_queries == 1

    out_json = export_hits_json(hits_by_query, tmp_path / "cooc.json", cooccurrence_pages=ranked)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "top_cooccurrence_pages" in payload
    assert payload["top_cooccurrence_pages"][0]["page"] == "p-002"


def test_scan_woodblock_cooccurrence_surfaces_multi_glyph_page(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    # Query 1: target_arch; Query 2: diagonal_x
    q1_path = tmp_path / "q_arch.png"
    q2_path = tmp_path / "q_diag.png"
    make_curved_artifact_image(draw_synthetic_glyph("target_arch", size=48), seed=11).save(q1_path)
    make_curved_artifact_image(draw_synthetic_glyph("diagonal_x", size=48), seed=12).save(q2_path)

    # Helper to create a clean synthetic page with specific planted glyphs
    def build_page(glyphs: list[tuple[str, int, int]], seed: int) -> Image.Image:
        rng = np.random.default_rng(seed)
        w, h = 280, 340
        paper = 220.0 + rng.normal(0.0, 2.5, size=(h, w)).astype(np.float32)
        for pat, px, py in glyphs:
            mask = draw_synthetic_glyph(pat, size=48)
            g_arr = (
                np.asarray(
                    Image.fromarray((mask * 255).astype(np.uint8)).resize(
                        (28, 28), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
                / 255.0
            )
            paper[py : py + 28, px : px + 28] -= g_arr * 145.0
        # Add a solid black rubbing blotch on every page to exercise max_ink_mass_ratio gating
        paper[250:282, 200:232] = 20.0
        return Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8), mode="L")

    p1 = tmp_path / "p-001.png"
    p2 = tmp_path / "p-002.png"
    p3 = tmp_path / "p-003.png"
    # p-001 has only target_arch + distractors
    build_page([("target_arch", 60, 70), ("concentric_o", 150, 70)], seed=1).save(p1)
    # p-002 has BOTH target_arch AND diagonal_x (the target multi-glyph vessel inscription!)
    build_page([("target_arch", 70, 90), ("diagonal_x", 160, 140), ("tri_bars", 60, 210)], seed=2).save(p2)
    # p-003 has only distractors
    build_page([("concentric_o", 70, 80), ("grid_box", 150, 150)], seed=3).save(p3)

    cfg = ScanConfig(
        heights=(26, 30),
        aspect_factors=(0.95, 1.05),
        min_score=0.35,
        ink_mass_ratio=0.35,
        max_ink_mass_ratio=2.2,
        workers=1,
    )
    hits, cooc = scan_woodblock_cooccurrence(
        query_paths={"q_arch": q1_path, "q_diag": q2_path},
        page_paths=[p1, p2, p3],
        config=cfg,
        top_k_pages=5,
        min_query_score=0.35,
    )
    assert hits["q_arch"] and hits["q_diag"]
    assert cooc
    assert cooc[0].page == "p-002"
    assert cooc[0].matched_queries == 2
    assert cooc[0].total_score > (cooc[1].total_score if len(cooc) > 1 else 0.0)
