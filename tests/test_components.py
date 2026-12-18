"""Tests for v0.10.0 topological ink-component inspection and Voronoi halo-preserving isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import epigraphy_kit
from epigraphy_kit import extract_components, isolate_components, rust_bridge

BG_RGB = (238, 232, 220)
INK_RGB = (22, 20, 18)
HALO_RGB = (155, 150, 142)


def _make_nested_arch_array(
    *,
    with_halo: bool = True,
    with_bridge: bool = False,
    with_dust: bool = True,
) -> np.ndarray:
    """Create a synthetic 180x200 RGB glyph with an outer arch enclosing a detached inner cross
    plus two upper horizontal bars, optional soft gray halos, an optional vertical ink bridge,
    and an optional 2x2 dust speck below ``min_area``."""
    arr = np.empty((200, 180, 3), dtype=np.uint8)
    arr[:, :] = BG_RGB

    if with_halo:
        # Soft gray halo around the outer arch
        arr[62:81, 27:153] = HALO_RGB
        arr[62:178, 27:46] = HALO_RGB
        arr[62:178, 134:153] = HALO_RGB
        # Soft gray halo around the inner detached cross
        arr[92:158, 83:97] = HALO_RGB
        arr[117:133, 69:111] = HALO_RGB

    # Top bar 1 (90 x 10 = 900 px)
    arr[22:32, 45:135] = INK_RGB
    # Top bar 2 (70 x 8 = 560 px)
    arr[42:50, 55:125] = INK_RGB

    # Outer U-arch (top crossbar + left & right legs)
    arr[65:78, 30:150] = INK_RGB
    arr[78:175, 30:43] = INK_RGB
    arr[78:175, 137:150] = INK_RGB

    # Detached inner radical (cross tucked inside the arch)
    arr[95:155, 86:94] = INK_RGB
    arr[120:130, 72:108] = INK_RGB

    # Optional accidental vertical bridge connecting arch top to inner radical
    if with_bridge:
        arr[78:95, 88:92] = INK_RGB

    # Optional 2x2 dust speck (area = 4 < default min_area = 20)
    if with_dust:
        arr[12:14, 12:14] = INK_RGB

    return arr


def test_public_exports_and_version() -> None:
    assert epigraphy_kit.__version__ == "0.11.0"
    assert hasattr(epigraphy_kit, "extract_components")
    assert hasattr(epigraphy_kit, "isolate_components")
    assert epigraphy_kit.extract_components is rust_bridge.extract_components
    assert epigraphy_kit.isolate_components is rust_bridge.isolate_components


def test_isolate_components_validates_keep_erase_args(tmp_path: Path) -> None:
    img_path = tmp_path / "dummy.png"
    iso_path = tmp_path / "iso.png"
    Image.fromarray(_make_nested_arch_array()).save(img_path)

    with pytest.raises(ValueError, match="exactly one"):
        isolate_components(img_path, iso_path)

    with pytest.raises(ValueError, match="exactly one"):
        isolate_components(img_path, iso_path, keep=[1], erase=[2])


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs binary not built")
def test_extract_components_inspect_map_and_json_schema(tmp_path: Path) -> None:
    arr = _make_nested_arch_array(with_halo=True, with_bridge=False, with_dust=True)
    img_path = tmp_path / "nested.png"
    map_path = tmp_path / "nested_map.png"
    json_path = tmp_path / "nested_comp.json"
    Image.fromarray(arr).save(img_path)

    report = extract_components(
        img_path,
        min_area=20,
        map_out=map_path,
        json_out=json_path,
    )

    assert json_path.is_file()
    disk_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert disk_report == report

    assert report["engine"] == "rust"
    assert report["width"] == 180
    assert report["height"] == 200
    assert report["threshold_auto"] is True
    assert 0 < report["threshold"] < 255
    assert report["background_rgb"] == list(BG_RGB)
    assert report["component_count"] == 4

    comps = report["components"]
    assert len(comps) == 4
    # Sorted descending by area, 1-based IDs
    assert [c["id"] for c in comps] == [1, 2, 3, 4]
    areas = [c["area"] for c in comps]
    assert areas == sorted(areas, reverse=True)
    for c in comps:
        x0, y0, x1, y1 = c["bbox"]
        cx, cy = c["centroid"]
        assert 0 <= x0 < x1 <= 180
        assert 0 <= y0 < y1 <= 200
        assert x0 <= cx <= x1
        assert y0 <= cy <= y1

    # C1 = outer arch, C2 = top bar 1, C3 = inner cross, C4 = top bar 2
    assert comps[0]["bbox"] == [30, 65, 150, 175]
    assert comps[2]["bbox"] == [72, 95, 108, 155]

    # Map PNG rendered with same dimensions and distinct colors for C1 vs C3
    assert map_path.is_file()
    map_arr = np.asarray(Image.open(map_path).convert("RGB"))
    assert map_arr.shape == (200, 180, 3)
    c1_color = tuple(int(v) for v in map_arr[120, 35])
    c3_color = tuple(int(v) for v in map_arr[150, 90])
    assert c1_color != c3_color
    assert c1_color != BG_RGB
    assert c3_color != BG_RGB


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs binary not built")
def test_bridge_cutting_horizontal_and_vertical(tmp_path: Path) -> None:
    # Horizontal cut splits accidental vertical bridge between arch and inner cross
    bridged_arr = _make_nested_arch_array(with_halo=False, with_bridge=True, with_dust=False)
    bridged_path = tmp_path / "bridged.png"
    Image.fromarray(bridged_arr).save(bridged_path)

    merged = extract_components(bridged_path, min_area=20)
    assert merged["component_count"] == 3

    split = extract_components(
        bridged_path,
        min_area=20,
        cut_lines=["h:86:60:120"],
    )
    assert split["component_count"] == 4
    assert split["cut_lines"] == ["h:86:60:120"]

    # Vertical cut splits a horizontal bridge between two side-by-side vertical pillars
    v_arr = np.empty((120, 160, 3), dtype=np.uint8)
    v_arr[:, :] = BG_RGB
    v_arr[20:100, 25:40] = INK_RGB   # left pillar
    v_arr[20:100, 115:130] = INK_RGB  # right pillar
    v_arr[58:62, 40:115] = INK_RGB    # accidental horizontal bridge
    v_path = tmp_path / "v_bridged.png"
    Image.fromarray(v_arr).save(v_path)

    assert extract_components(v_path, min_area=20)["component_count"] == 1
    v_split = extract_components(v_path, min_area=20, cut_lines=["v:78:40:80"])
    assert v_split["component_count"] == 2
    assert v_split["cut_lines"] == ["v:78:40:80"]


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs binary not built")
def test_voronoi_halo_preserving_keep_and_erase_isolation(tmp_path: Path) -> None:
    arr = _make_nested_arch_array(with_halo=True, with_bridge=False, with_dust=True)
    img_path = tmp_path / "nested_halo.png"
    Image.fromarray(arr).save(img_path)

    # 1. Keep ONLY C3 (the detached inner cross tucked inside the arch)
    iso_keep_path = tmp_path / "keep_inner.png"
    rep_keep = isolate_components(
        img_path,
        iso_keep_path,
        keep=[3],
        halo_radius=45.0,
        pad=25,
    )
    assert iso_keep_path.is_file()
    iso = rep_keep["isolation"]
    assert iso["kept_ids"] == [3]
    assert iso["erased_ids"] == [1, 2, 4]
    assert iso["crop_bbox"] == [47, 70, 133, 180]
    assert iso["pixels_erased"] > 0

    iso_arr = np.asarray(Image.open(iso_keep_path).convert("RGB"))
    assert iso_arr.shape == (110, 86, 3)

    # Outer arch top bar & its gray halo intrude into local y=0..10: must be wiped to BG_RGB
    assert tuple(int(v) for v in iso_arr[4, 43]) == BG_RGB
    assert tuple(int(v) for v in iso_arr[9, 43]) == BG_RGB

    # Kept inner cross core (orig y=125, x=90 -> local y=55, x=43) untouched
    assert tuple(int(v) for v in iso_arr[55, 43]) == INK_RGB
    # Kept inner cross soft gray halo (orig y=100, x=84 -> local y=30, x=37) untouched!
    assert tuple(int(v) for v in iso_arr[30, 37]) == HALO_RGB

    # 2. Keep multiple components via string syntax ("2,3")
    iso_multi_path = tmp_path / "keep_multi.png"
    rep_multi = isolate_components(
        img_path,
        iso_multi_path,
        keep="2,3",
        pad=10,
    )
    assert iso_multi_path.is_file()
    assert rep_multi["isolation"]["kept_ids"] == [2, 3]
    assert rep_multi["isolation"]["erased_ids"] == [1, 4]

    # 3. Erase ONLY C3 (inner cross) -> outer arch & top bars remain untouched
    iso_erase_path = tmp_path / "erase_inner.png"
    rep_erase = isolate_components(
        img_path,
        iso_erase_path,
        erase=[3],
        halo_radius=45.0,
        pad=10,
    )
    assert iso_erase_path.is_file()
    erase_iso = rep_erase["isolation"]
    assert erase_iso["kept_ids"] == [1, 2, 4]
    assert erase_iso["erased_ids"] == [3]

    erase_arr = np.asarray(Image.open(iso_erase_path).convert("RGB"))
    cx0, cy0, _, _ = erase_iso["crop_bbox"]
    # Inner cross center wiped cleanly to background RGB
    assert tuple(int(v) for v in erase_arr[125 - cy0, 90 - cx0]) == BG_RGB
    # Outer arch left leg preserved pixel-identical
    assert tuple(int(v) for v in erase_arr[120 - cy0, 35 - cx0]) == INK_RGB

    # 4. Out-of-range component ID raises RuntimeError from epigraphy-rs
    with pytest.raises(RuntimeError, match="invalid component ID"):
        isolate_components(img_path, tmp_path / "bad.png", keep=[99])


@pytest.mark.skipif(not rust_bridge.has_rust_engine(), reason="epigraphy-rs binary not built")
def test_vermilion_color_ink_and_manual_threshold(tmp_path: Path) -> None:
    arr = np.empty((100, 100, 3), dtype=np.uint8)
    arr[:, :] = (242, 238, 228)
    # Two vermilion red strokes (high R, low G/B)
    arr[20:80, 20:30] = (210, 35, 28)
    arr[20:80, 65:75] = (210, 35, 28)
    seal_path = tmp_path / "vermilion.png"
    Image.fromarray(arr).save(seal_path)

    rep = extract_components(seal_path, color_ink=True, threshold=120)
    assert rep["threshold"] == 120
    assert rep["threshold_auto"] is False
    assert rep["color_ink"] is True
    assert rep["component_count"] == 2
