"""Unit tests for EpiNet v3 data pipeline, augmentations, and corpus builder helpers."""

from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_multiera_corpus as bmc  # noqa: E402
import epinet_data  # noqa: E402
import pack_codh_dataset as pcd  # noqa: E402


def _make_cross_glyph() -> tuple[np.ndarray, np.ndarray]:
    """Create a 64x64 glyph with a thick mask and 1px skeleton cross."""
    m = np.zeros((64, 64), dtype=np.float32)
    s = np.zeros((64, 64), dtype=np.float32)
    m[30:35, 10:54] = 1.0
    m[10:54, 30:35] = 1.0
    s[32, 12:52] = 1.0
    s[12:52, 32] = 1.0
    return m, s


def _make_1px_diag_glyph() -> tuple[np.ndarray, np.ndarray]:
    m = np.zeros((64, 64), dtype=np.float32)
    s = np.zeros((64, 64), dtype=np.float32)
    for t in range(12, 52):
        m[t - 1 : t + 2, t - 1 : t + 2] = 1.0
        s[t, t] = 1.0
    return m, s


def _build_mini_npz(
    tmp_path: Path,
    *,
    label_id: np.ndarray,
    book_id: np.ndarray,
    domain_id: np.ndarray,
    image_group_id: np.ndarray,
    ids_bits_raw: np.ndarray,
    family_id: np.ndarray | None = None,
) -> Path:
    n = len(label_id)
    num_classes = ids_bits_raw.shape[0]
    num_comp = ids_bits_raw.shape[1]
    m, s = _make_cross_glyph()
    mb = np.packbits((m > 0.5).reshape(-1))
    sb = np.packbits((s > 0.5).reshape(-1))
    npz_path = tmp_path / "mini_v3.npz"
    np.savez_compressed(
        npz_path,
        mask64_bits=np.tile(mb, (n, 1)),
        skel64_bits=np.tile(sb, (n, 1)),
        label_id=label_id.astype(np.int32),
        book_id=book_id.astype(np.int32),
        domain_id=domain_id.astype(np.uint8),
        family_id=(family_id if family_id is not None else book_id).astype(np.int32),
        image_group_id=image_group_id.astype(np.int32),
        val_mask=np.zeros(n, dtype=bool),
        headword_cp=np.array([0x4E00 + c for c in range(num_classes)], dtype=np.uint32),
        ids_bits=np.packbits(ids_bits_raw.astype(np.uint8), axis=1),
        ids_num_comp=np.array([num_comp], dtype=np.int32),
        idc_op=np.zeros(num_classes, dtype=np.uint8),
    )
    return npz_path


# ---------------------------------------------------------------------------
# 1. Bilinear warp skeleton preservation
# ---------------------------------------------------------------------------
def test_bilinear_warp_preserves_1px_skeleton_connectivity() -> None:
    _, skel = _make_1px_diag_glyph()
    imgs = np.stack([skel, skel], axis=0)[None]  # (1, 2, 64, 64)
    # Rotate by 22.5 degrees (where nearest-neighbor fractures 1px lines)
    ang = np.deg2rad(22.5)
    ca, sa = np.cos(ang), np.sin(ang)
    gx = (ca * epinet_data._GX64 + sa * epinet_data._GY64)[None]
    gy = (-sa * epinet_data._GX64 + ca * epinet_data._GY64)[None]

    warped_bl = epinet_data._bilinear_sample_batch(imgs, gx, gy)
    s_bl = warped_bl[0, 1] >= 0.30

    # 8-connected components should remain a single connected stroke
    _, n_comp = ndimage.label(s_bl, structure=np.ones((3, 3), dtype=bool))
    assert n_comp == 1, f"Expected 1 connected component after bilinear warp, got {n_comp}"
    assert s_bl.sum() >= skel.sum() * 0.9


# ---------------------------------------------------------------------------
# 2. Per-image morphological bleed/erode axis diversity
# ---------------------------------------------------------------------------
def test_per_image_morph_axis_diversity() -> None:
    # Create a batch of isolated dots; dilating with axis=0 (cross), 1 (horiz), 2 (vert)
    # produces distinct aspect signatures across images in a SINGLE batch!
    B = 64
    dot = np.zeros((64, 64), dtype=np.float32)
    dot[30:34, 30:34] = 1.0
    m = np.tile(dot, (B, 1, 1))
    s = m.copy()

    # Force tier >= 1 behavior by running morph logic directly with per-image axes
    rng = np.random.default_rng(123)
    out = np.zeros_like(m)
    axes = rng.integers(0, 3, size=B)
    for ax in (0, 1, 2):
        sub = np.where(axes == ax)[0]
        if sub.size > 0:
            out[sub] = epinet_data._morph_op_batch(m[sub], 1, ax)

    # Check horizontal-only (1x3), vertical-only (3x1), and isotropic cross all appeared
    has_horiz_only = False
    has_vert_only = False
    has_cross = False
    for i in range(B):
        h_grown = out[i, 31, 29] > 0.5
        v_grown = out[i, 29, 31] > 0.5
        if h_grown and not v_grown:
            has_horiz_only = True
        elif v_grown and not h_grown:
            has_vert_only = True
        elif h_grown and v_grown:
            has_cross = True
    assert has_horiz_only and has_vert_only and has_cross

    # Also smoke-test augment_batch_np directly with a seeded batch and confirm binary outputs
    m_full, s_full = _make_cross_glyph()
    m_aug, s_aug = epinet_data.augment_batch_np(
        np.tile(m_full, (B, 1, 1)),
        np.tile(s_full, (B, 1, 1)),
        np.random.default_rng(999),
        mode="student",
    )
    assert np.all((m_aug == 0.0) | (m_aug == 1.0))
    assert np.all((s_aug == 0.0) | (s_aug == 1.0))


# ---------------------------------------------------------------------------
# 3. Skip-band m/s alignment
# ---------------------------------------------------------------------------
def test_skip_band_masks_both_mask_and_skeleton() -> None:
    B = 16
    m = np.zeros((B, 64, 64), dtype=np.float32)
    m[:, 12:52, 12:52] = 1.0
    s = m.copy()

    epinet_data._apply_skip_bands(m, s, np.arange(B), np.random.default_rng(2025))
    # Every pixel dropped by skip-band must match identically across mask and skeleton
    np.testing.assert_array_equal(m, s)
    # Confirm skip-bands actually erased ink on every sample
    assert np.all(m.sum(axis=(1, 2)) < 40 * 40)


# ---------------------------------------------------------------------------
# 4. Neighbor-glyph border bleed helper
# ---------------------------------------------------------------------------
def test_neighbor_glyph_border_bleed() -> None:
    rng = np.random.default_rng(7)
    m = np.zeros((4, 64, 64), dtype=np.float32)
    m[:, 16:48, 28:36] = 1.0  # centered strokes, padding borders all zero
    epinet_data._add_neighbor_border_bleed(m, np.array([0, 1, 2, 3]), rng)
    for i in range(4):
        border_sum = (
            m[i, :6, :].sum()
            + m[i, -6:, :].sum()
            + m[i, :, :6].sum()
            + m[i, :, -6:].sum()
        )
        assert border_sum > 0.0, f"Expected neighbor bleed on border of glyph {i}"

    # Fallback on B=1 empty neighbor
    m_empty = np.zeros((1, 64, 64), dtype=np.float32)
    epinet_data._add_neighbor_border_bleed(m_empty, np.array([0]), np.random.default_rng(3))
    assert m_empty.sum() > 0.0


# ---------------------------------------------------------------------------
# 5. Domain-balanced, book-balanced, image_group_id-deduplicated PK sampling
# ---------------------------------------------------------------------------
def test_domain_balanced_deduplicated_pk_sampling(tmp_path: Path) -> None:
    # Class 0: domain 2 has 7 distinct books (1 sample each, unique gids 0..6)
    #          domain 3 has 1 book with 4 samples (unique gids 7..10)
    # Class 1: 5 samples across 1 book/domain, ALL sharing gid=100 (duplicates!)
    # Class 2: 2 unique gids (200, 201)
    lbls, bks, doms, gids = [], [], [], []
    # Class 0
    for b in range(7):
        lbls.append(0); bks.append(b); doms.append(2); gids.append(b)
    for k in range(4):
        lbls.append(0); bks.append(10); doms.append(3); gids.append(7 + k)
    # Class 1 (5 duplicate rows with same image_group_id=100)
    for _ in range(5):
        lbls.append(1); bks.append(0); doms.append(0); gids.append(100)
    # Class 2 (2 unique)
    for k in range(2):
        lbls.append(2); bks.append(k); doms.append(0); gids.append(200 + k)

    ids_raw = np.zeros((3, 8), dtype=np.uint8)
    npz_path = _build_mini_npz(
        tmp_path,
        label_id=np.array(lbls),
        book_id=np.array(bks),
        domain_id=np.array(doms),
        image_group_id=np.array(gids),
        ids_bits_raw=ids_raw,
    )
    ds = epinet_data.EpiBenchDataset(str(npz_path), use_all_train=True)

    # Deduplicated class_counts: class 0 -> 11, class 1 -> 1 (not 5!), class 2 -> 2
    assert ds.class_counts[0] == 11
    assert ds.class_counts[1] == 1
    assert ds.class_counts[2] == 2

    # compute_dynamic_margins uses deduplicated counts: class 1 (count=1) gets largest margin
    margins = ds.compute_dynamic_margins(m_min=0.20, m_max=0.40)
    assert margins[1] > margins[2] > margins[0]

    # Sample K=4 for class 0 repeatedly: MUST get 2 from domain 2 (distinct books) + 2 from domain 3 (unique gids)
    rng = np.random.default_rng(42)
    for _ in range(10):
        # Pick only class 0 via high-level sampler when P=1
        old_probs = ds.class_probs.copy()
        ds.class_probs = np.array([1.0, 0.0, 0.0])
        idx = ds.sample_pk_indices(P=1, K=4, rng=rng)
        ds.class_probs = old_probs
        sel_doms = ds.domain_id[idx]
        sel_bks = ds.book_id[idx]
        sel_gids = ds.image_group_id[idx]
        assert int((sel_doms == 2).sum()) == 2
        assert int((sel_doms == 3).sum()) == 2
        assert len(set(sel_gids.tolist())) == 4
        assert len(set(sel_bks[sel_doms == 2].tolist())) == 2


# ---------------------------------------------------------------------------
# 6. Radical cluster helper and hard-negative sampling
# ---------------------------------------------------------------------------
def test_radical_cluster_sampling(tmp_path: Path) -> None:
    num_classes = 10
    # 3 classes share component 0; 3 classes share component 1; 4 classes isolated
    ids_raw = np.zeros((num_classes, 8), dtype=np.uint8)
    ids_raw[[0, 1, 2], 0] = 1
    ids_raw[[3, 4, 5], 1] = 1
    lbls = np.repeat(np.arange(num_classes), 2)
    bks = np.tile([0, 1], num_classes)
    doms = np.zeros(len(lbls), dtype=np.uint8)
    gids = np.arange(len(lbls))

    npz_path = _build_mini_npz(
        tmp_path,
        label_id=lbls,
        book_id=bks,
        domain_id=doms,
        image_group_id=gids,
        ids_bits_raw=ids_raw,
    )
    ds = epinet_data.EpiBenchDataset(str(npz_path), use_all_train=True)
    assert ds.hard_neg_prob == 0.0
    assert set(ds.radical_clusters.keys()) == {0, 1}
    np.testing.assert_array_equal(ds.radical_clusters[0], np.array([0, 1, 2]))
    np.testing.assert_array_equal(ds.radical_clusters[1], np.array([3, 4, 5]))

    # With hard_neg_prob=1.0 and P=3, every batch MUST be one complete radical cluster
    rng = np.random.default_rng(17)
    for _ in range(10):
        idx = ds.sample_pk_indices(P=3, K=2, rng=rng, hard_neg_prob=1.0)
        chosen = sorted(set(ds.label_id[idx].tolist()))
        assert chosen in ([0, 1, 2], [3, 4, 5])


# ---------------------------------------------------------------------------
# 7. Unihan many->1 bridge prevention + build_multiera_corpus helpers
# ---------------------------------------------------------------------------
def test_unihan_many_to_one_bridge_prevented() -> None:
    # 干 (U+5E72) and 乾 (U+4E7E) both simplify to 干 (U+5E72): MUST NOT bridge 干 and 乾!
    # Also simulate 發 (U+767C) and 髮 (U+9AEA) -> 发 (U+53D1): MUST NOT bridge 發 and 髮!
    # Meanwhile 學 (U+5B78) <-> 学 (U+5B66) is strictly 1-to-1: MUST merge!
    unihan_lines = [
        "U+767C\tkSimplifiedVariant\tU+53D1",
        "U+9AEA\tkSimplifiedVariant\tU+53D1",
        "U+53D1\tkTraditionalVariant\tU+767C U+9AEA",
        "U+5B78\tkSimplifiedVariant\tU+5B66",
        "U+5B66\tkTraditionalVariant\tU+5B78",
    ]
    cmap = bmc.build_variant_map_from_records(unihan_lines, curated_groups=())
    assert cmap.get(0x767C, 0x767C) != cmap.get(0x9AEA, 0x9AEA)
    assert cmap.get(0x5B78) == cmap.get(0x5B66)


def test_extra_codh_heldout_check_and_dual_mask_hash_leakage() -> None:
    with pytest.raises(ValueError, match="TE00002"):
        bmc.check_no_heldout_books(["TE00015", "TE00002"], source_label="extra")
    # Clean books pass
    bmc.check_no_heldout_books(["TE00015", "TE00016", "TE00018"], source_label="extra")

    cb = np.zeros((2, 512), dtype=np.uint8)
    cb[0, 0] = 0xAA
    pd = np.zeros((2, 512), dtype=np.uint8)
    pd[0, 0] = 0x55
    hashes = bmc.collect_heldout_hashes({"cb_mask64_bits": cb, "pd_mask64_bits": pd})
    h_cb = int.from_bytes(hashlib.blake2b(cb[0].tobytes(), digest_size=8).digest(), "little")
    h_pd = int.from_bytes(hashlib.blake2b(pd[0].tobytes(), digest_size=8).digest(), "little")
    assert h_cb in hashes and h_pd in hashes


def test_chubs_seeded_sampling_and_deterministic_idc(tmp_path: Path) -> None:
    entries = {0x4E00: list(range(100))}
    s1 = bmc.sample_chubs_entries(entries, max_per_char=10, rng=np.random.default_rng(7))
    s2 = bmc.sample_chubs_entries(entries, max_per_char=10, rng=np.random.default_rng(7))
    assert s1 == s2
    assert len(s1) == 10
    # Must not simply be the first 10 items [0..9]
    vals = [v for _, v in s1]
    assert vals != list(range(10))

    # Deterministic idc_op selects mode across sorted variants regardless of input order
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(
        "U+4E00\t甲\t⿱日丨\n"
        "U+4E01\t乙\t⿰亻木\n"
        "U+4E02\t丙\t⿰亻水\n",
        encoding="utf-8",
    )
    hw = np.array([ord("甲")], dtype=np.uint32)
    _, op1, _ = bmc.build_cjkvi_ids(hw, {ord("甲"): [ord("甲"), ord("乙"), ord("丙")]}, cjkvi_ids_path=ids_file, min_freq=1)
    _, op2, _ = bmc.build_cjkvi_ids(hw, {ord("甲"): [ord("丙"), ord("甲"), ord("乙")]}, cjkvi_ids_path=ids_file, min_freq=1)
    assert int(op1[0]) == int(op2[0]) == 1  # ⿰ appears twice (mode), so IDC_MAP["⿰"] == 1


def test_aligned_binarization_constants_and_jpvariants_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bmc.RESIZE_BIN_THR == pcd.RESIZE_BIN_THR == 135
    assert bmc.BORDER_TRIM == pcd.BORDER_TRIM == 2
    assert bmc.MIN_CONTRAST == pcd.MIN_CONTRAST == 20.0

    # Local dummy Unihan_Variants.txt so no network needed
    unihan_txt = tmp_path / "Unihan_Variants.txt"
    unihan_txt.write_text("# empty\n", encoding="utf-8")

    def fail_urlopen(*args, **kwargs):
        raise OSError("network disabled in test")

    monkeypatch.setattr(bmc.urllib.request, "urlopen", fail_urlopen)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bmc.build_variant_canonicalizer(tmp_path, unihan_path=unihan_txt, jp_variants_path=None)
    assert any("JPVariants.txt" in str(w.message) for w in rec)
