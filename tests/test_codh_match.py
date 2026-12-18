"""Offline tests for CODH Tensho ZIP archive streaming, matching, calibration, and sheets."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from epigraphy_kit.codh_match import (
    CodhIndex,
    parse_codh_member,
    resolve_codh_book_label,
)
from epigraphy_kit.sheets import build_codh_sheet, build_split_register_sheet
from tests.conftest import draw_synthetic_glyph, make_curved_artifact_image


def _make_seal_jpeg_bytes(pattern: str, red_ink: bool = False) -> bytes:
    mask = draw_synthetic_glyph(pattern, size=48)
    ink = (200, 32, 26) if red_ink else (24, 24, 24)
    paper = (240, 235, 220)
    canvas = np.empty((72, 72, 3), dtype=np.uint8)
    canvas[:] = paper
    resized = (
        np.asarray(
            Image.fromarray((mask * 255).astype(np.uint8)).resize((52, 52), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    for c in range(3):
        patch = canvas[10:62, 10:62, c].astype(np.float32)
        canvas[10:62, 10:62, c] = np.clip(patch * (1.0 - resized) + ink[c] * resized, 0, 255).astype(
            np.uint8
        )
    buf = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_codh_zip_bytes(book_id: str = "TE00001") -> bytes:
    entries = [
        ("U+5BCC", "target_arch", True),   # 富 (vermilion red seal ink)
        ("U+5FB7", "grid_box", False),     # 德 (black woodblock ink)
        ("U+864E", "fork_trident", True),  # 虎 (vermilion red seal ink)
        ("U+9577", "diagonal_x", False),   # 長
        ("U+5FE0", "concentric_o", False), # 忠
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{book_id}/README.txt", "Synthetic CODH test archive")
        zf.writestr(f"__MACOSX/{book_id}/characters/._U+5BCC_001.png", b"junk")
        for cp, pattern, is_red in entries:
            member = f"{book_id}/characters/{cp}/{cp}_001.png"
            zf.writestr(member, _make_seal_jpeg_bytes(pattern, red_ink=is_red))
    return buf.getvalue()


def test_parse_codh_member_and_book_labels() -> None:
    parsed = parse_codh_member("TE00001/characters/U+5BCC/U+5BCC_0001.jpg")
    assert parsed == ("富", "U+5BCC", "TE00001")

    parsed_ext = parse_codh_member("characters/U+20001_02.png", fallback_book_id="TE00024")
    assert parsed_ext == ("\U00020001", "U+20001", "TE00024")

    assert parse_codh_member("__MACOSX/TE00001/characters/._U+5BCC.jpg") is None
    assert parse_codh_member("TE00001/metadata.csv") is None

    assert resolve_codh_book_label("TE00001") == "金石韻府"
    assert resolve_codh_book_label("TE00008") == "偏類六書通1"
    assert resolve_codh_book_label("TE00014") == "偏類六書通7"
    assert resolve_codh_book_label("TE00015") == "偏類六書通(二)1"
    assert resolve_codh_book_label("TE00024") == "新撰篆書字典上"
    assert resolve_codh_book_label("TE00027") == "印篆貫珠1"
    assert resolve_codh_book_label("TE00038") == "印篆貫珠12"
    assert resolve_codh_book_label("TE00039") == "説文解字"
    assert resolve_codh_book_label("TE00040") == "漢印分韻1"
    assert resolve_codh_book_label("TE00052") == "朝陽閣字鑑(52)"
    assert resolve_codh_book_label("TE00058") == "朝陽閣字鑑(58)"
    assert resolve_codh_book_label("CUSTOM99") == "CUSTOM99"


def test_codh_in_memory_zip_full_and_targeted_pool() -> None:
    zbytes = _build_synthetic_codh_zip_bytes("TE00001")

    # Full-archive in-memory stream
    index = CodhIndex.from_zip_bytes(zbytes, source_name="codh_TE00001.zip")
    assert len(index) == 5

    # Match curved artifact photo of target_arch -> should rank vermilion-red 富 #1!
    query_im = make_curved_artifact_image(draw_synthetic_glyph("target_arch", size=48), seed=19)
    matches, exp_info, qthick = index.match_with_calibration(
        query_im, top_k=5, expected_char="富"
    )
    assert matches
    assert matches[0].char == "富"
    assert matches[0].book_name == "金石韻府"
    assert matches[0].image is not None
    assert exp_info is not None and exp_info["rank"] == 1
    assert qthick.shape == (48, 48)

    # Query-time char_pool filtering
    pool_matches = index.match(query_im, top_k=5, char_pool="德虎", load_images=False)
    assert {m.char for m in pool_matches} == {"德", "虎"}
    assert all(m.image is None for m in pool_matches)

    # Index-time targeted char_pool streaming (only decodes requested U+XXXX entries)
    small_index = CodhIndex.from_zip_bytes(zbytes, source_name="codh_TE00001.zip", char_pool="富虎")
    assert len(small_index) == 2
    assert {e.char for e in small_index.entries} == {"富", "虎"}


def test_codh_disk_zips_multiprocess_sheets_and_split_register(tmp_path: Path) -> None:
    z1 = tmp_path / "codh_TE00001.zip"
    z2 = tmp_path / "codh_TE00024.zip"
    z1.write_bytes(_build_synthetic_codh_zip_bytes("TE00001"))
    z2.write_bytes(_build_synthetic_codh_zip_bytes("TE00024"))

    query_im = make_curved_artifact_image(draw_synthetic_glyph("fork_trident", size=48), seed=31)
    query_path = tmp_path / "query_tiger.png"
    query_im.save(query_path)

    for workers in (1, 2):
        progress: list[tuple[int, int, int]] = []
        index = CodhIndex.from_zips(
            [z1, z2],
            workers=workers,
            chunk_size=3,
            progress_callback=lambda done, total, cnt: progress.append((done, total, cnt)),
        )
        assert len(index) == 10
        assert progress and progress[-1][0] == progress[-1][1]

        matches, _, qthick = index.match_with_calibration(query_path, top_k=6, max_per_char=2)
        assert matches[0].char == "虎"

    # Visual CODH contact sheet
    sheet_path = build_codh_sheet(
        query_name="query_tiger",
        query_image_path=query_path,
        matches=matches,
        output_path=tmp_path / "codh_sheet.png",
        query_skeleton=qthick,
    )
    assert sheet_path.exists()
    with Image.open(sheet_path) as im:
        assert im.size[0] > 400 and im.size[1] >= 370

    # Split-register part matching over CODH archive + 3-band sheet
    part_res = index.match_split_register(query_path, top_k=4, max_per_char=1)
    assert part_res.joint_hits[0].char == "虎"
    parts_sheet = build_split_register_sheet(
        query_name="query_tiger",
        query_image_path=query_path,
        result=part_res,
        output_path=tmp_path / "parts_sheet.png",
        top_n=4,
    )
    assert parts_sheet.exists()
