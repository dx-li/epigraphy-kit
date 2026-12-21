"""Lightweight offline tests for the EpiNet training, export, augmentation & eval pipeline.

Runs in < 2s on CPU with pure NumPy/SciPy (does NOT require tinygrad or GPUs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import epinet_data  # noqa: E402
import epinet_eval  # noqa: E402
import eval_hybrid_fusion  # noqa: E402
import export_epinet  # noqa: E402
import train_epinet  # noqa: E402

try:
    import tinygrad  # noqa: F401
    _HAS_TINYGRAD = True
except ImportError:
    _HAS_TINYGRAD = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _conv2d_nchw_ref(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int, pad: int) -> np.ndarray:
    """Minimal pure-NumPy 2D convolution for exact RepVGG folding verification."""
    B, C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    oH = (H + 2 * pad - kH) // stride + 1
    oW = (W + 2 * pad - kW) // stride + 1
    out = np.zeros((B, C_out, oH, oW), dtype=np.float64)
    for oy in range(oH):
        for ox in range(oW):
            patch = xp[:, :, oy * stride : oy * stride + kH, ox * stride : ox * stride + kW]
            out[:, :, oy, ox] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
    if b is not None:
        out += b[None, :, None, None]
    return out


def _make_synthetic_glyph(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic 64x64 stroke glyph mask and thin medial skeleton."""
    m = np.zeros((64, 64), dtype=np.float32)
    s = np.zeros((64, 64), dtype=np.float32)
    # Cross + frame strokes with rich ink mass (>200 px)
    m[12:52, 29:35] = 1.0
    m[29:35, 12:52] = 1.0
    m[12:17, 16:48] = 1.0
    m[47:52, 16:48] = 1.0
    s[12:52, 32] = 1.0
    s[32, 12:52] = 1.0
    s[14, 16:48] = 1.0
    s[49, 16:48] = 1.0
    # Slight random shift per sample
    dy = int(rng.integers(-3, 4))
    dx = int(rng.integers(-3, 4))
    m = np.roll(np.roll(m, dy, axis=0), dx, axis=1)
    s = np.roll(np.roll(s, dy, axis=0), dx, axis=1)
    return m, s


# ---------------------------------------------------------------------------
# 1. safetensors I/O, RepVGG branch folding & per-channel int8 quantization
# ---------------------------------------------------------------------------
def test_safetensors_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    sd = {
        "a.f32": rng.standard_normal((8, 4, 3, 3)).astype(np.float32),
        "b.f16": rng.standard_normal((16,)).astype(np.float16),
        "c.i8": rng.integers(-127, 127, size=(32, 16), dtype=np.int8),
        "d.u8": rng.integers(0, 255, size=(4, 8), dtype=np.uint8),
        "e.i32": np.array([1, 2, 3, 4], dtype=np.int32),
    }
    p = tmp_path / "roundtrip.safetensors"
    export_epinet.save_safetensors(sd, p)
    loaded = export_epinet.load_safetensors(p)

    assert set(loaded.keys()) == set(sd.keys())
    for k, arr in sd.items():
        assert loaded[k].dtype == arr.dtype
        assert loaded[k].shape == arr.shape
        np.testing.assert_array_equal(loaded[k], arr)


def test_repvgg_branch_folding_exact_equivalence() -> None:
    rng = np.random.default_rng(42)
    sd = {
        # stem: in=4 -> out=8, stride=1 (no identity because in_c != out_c)
        "backbone.stem.rbr_3x3.weight": rng.standard_normal((8, 4, 3, 3)).astype(np.float32) * 0.2,
        "backbone.stem.rbr_3x3.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
        "backbone.stem.rbr_1x1.weight": rng.standard_normal((8, 4, 1, 1)).astype(np.float32) * 0.2,
        "backbone.stem.norm.weight": np.ones((8,), dtype=np.float32),
        # blocks.0: in=8 -> out=8, stride=2 (NO identity despite in_c == out_c!)
        "backbone.blocks.0.rbr_3x3.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.2,
        "backbone.blocks.0.rbr_3x3.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
        "backbone.blocks.0.rbr_1x1.weight": rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.2,
        # blocks.1: in=8 -> out=8, stride=1 (HAS identity branch!)
        "backbone.blocks.1.rbr_3x3.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.2,
        "backbone.blocks.1.rbr_3x3.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
        "backbone.blocks.1.rbr_1x1.weight": rng.standard_normal((8, 8, 1, 1)).astype(np.float32) * 0.2,
    }
    assert export_epinet.is_repvgg_state_dict(sd)
    folded = export_epinet.fold_repvgg_state_dict(sd)
    assert not export_epinet.is_repvgg_state_dict(folded)
    assert "backbone.stem.norm.weight" in folded

    # Check stem (stride=1, no identity)
    x_stem = rng.standard_normal((2, 4, 8, 8)).astype(np.float64)
    y_unfused = _conv2d_nchw_ref(
        x_stem, sd["backbone.stem.rbr_3x3.weight"], sd["backbone.stem.rbr_3x3.bias"], stride=1, pad=1
    ) + _conv2d_nchw_ref(x_stem, sd["backbone.stem.rbr_1x1.weight"], None, stride=1, pad=0)
    y_folded = _conv2d_nchw_ref(
        x_stem, folded["backbone.stem.conv3x3.weight"], folded["backbone.stem.conv3x3.bias"], stride=1, pad=1
    )
    assert float(np.max(np.abs(y_unfused - y_folded))) < 1e-5

    # Check blocks.0 (stride=2, in==out, NO identity)
    x_b0 = rng.standard_normal((2, 8, 8, 8)).astype(np.float64)
    y0_unfused = _conv2d_nchw_ref(
        x_b0, sd["backbone.blocks.0.rbr_3x3.weight"], sd["backbone.blocks.0.rbr_3x3.bias"], stride=2, pad=1
    ) + _conv2d_nchw_ref(x_b0, sd["backbone.blocks.0.rbr_1x1.weight"], None, stride=2, pad=0)
    y0_folded = _conv2d_nchw_ref(
        x_b0, folded["backbone.blocks.0.conv3x3.weight"], folded["backbone.blocks.0.conv3x3.bias"], stride=2, pad=1
    )
    assert float(np.max(np.abs(y0_unfused - y0_folded))) < 1e-5

    # Check blocks.1 (stride=1, in==out, HAS identity)
    x_b1 = rng.standard_normal((2, 8, 6, 6)).astype(np.float64)
    y1_unfused = (
        _conv2d_nchw_ref(
            x_b1, sd["backbone.blocks.1.rbr_3x3.weight"], sd["backbone.blocks.1.rbr_3x3.bias"], stride=1, pad=1
        )
        + _conv2d_nchw_ref(x_b1, sd["backbone.blocks.1.rbr_1x1.weight"], None, stride=1, pad=0)
        + x_b1
    )
    y1_folded = _conv2d_nchw_ref(
        x_b1, folded["backbone.blocks.1.conv3x3.weight"], folded["backbone.blocks.1.conv3x3.bias"], stride=1, pad=1
    )
    assert float(np.max(np.abs(y1_unfused - y1_folded))) < 1e-5


def test_per_channel_int8_quantization_repvgg_and_convnextv2(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # Generic ConvNeXtV2-style state dict
    cnv_sd = {
        "backbone.stem_c1.weight": rng.standard_normal((32, 4, 3, 3)).astype(np.float32) * 0.3,
        "backbone.stem_c1.bias": rng.standard_normal((32,)).astype(np.float32) * 0.05,
        "backbone.stages.0.0.dwconv.weight": rng.standard_normal((32, 1, 7, 7)).astype(np.float32) * 0.2,
        "backbone.stages.0.0.pwconv1.weight": rng.standard_normal((96, 32, 1, 1)).astype(np.float32) * 0.15,
        "backbone.stages.0.0.norm.weight": np.ones((1, 32, 1, 1), dtype=np.float32),
        "neck.fc.weight": rng.standard_normal((128, 320)).astype(np.float32) * 0.1,
        "neck.bn.running_mean": np.zeros((1, 128), dtype=np.float32),
    }
    assert not export_epinet.is_repvgg_state_dict(cnv_sd)

    q_sd = export_epinet.quantize_model_int8_per_channel(cnv_sd)
    assert q_sd["backbone.stem_c1.weight"].dtype == np.int8
    assert q_sd["backbone.stem_c1.weight.scale"].dtype == np.float16
    assert q_sd["backbone.stem_c1.weight.scale"].shape == (32,)
    assert q_sd["neck.fc.weight"].dtype == np.int8
    assert q_sd["neck.fc.weight.scale"].shape == (128,)
    assert q_sd["backbone.stem_c1.bias"].dtype == np.float16
    assert q_sd["backbone.stages.0.0.norm.weight"].dtype == np.float16
    assert q_sd["neck.bn.running_mean"].dtype == np.float16

    dq = export_epinet.dequantize_model_int8(q_sd)
    for k in ("backbone.stem_c1.weight", "backbone.stages.0.0.dwconv.weight", "neck.fc.weight"):
        max_abs = float(np.max(np.abs(cnv_sd[k])))
        err = float(np.max(np.abs(cnv_sd[k] - dq[k])))
        assert err < 0.015 * max_abs + 1e-4

    # Full CLI export_checkpoint roundtrip for ConvNeXtV2 (no _folded suffix)
    in_cnv = tmp_path / "cnv.safetensors"
    export_epinet.save_safetensors(cnv_sd, in_cnv)
    written_cnv = export_epinet.export_checkpoint(in_cnv, tmp_path / "cnv_out", arch="auto", formats=("int8",))
    assert written_cnv["int8"].name == "cnv_out_int8.safetensors"
    assert written_cnv["int8"].stat().st_size < in_cnv.stat().st_size

    # Full CLI export_checkpoint roundtrip for RepVGG (_folded suffix)
    rep_sd = {
        "backbone.stem.rbr_3x3.weight": rng.standard_normal((32, 4, 3, 3)).astype(np.float32) * 0.2,
        "backbone.stem.rbr_3x3.bias": np.zeros((32,), dtype=np.float32),
        "backbone.stem.rbr_1x1.weight": rng.standard_normal((32, 4, 1, 1)).astype(np.float32) * 0.2,
        "neck.fc.weight": rng.standard_normal((128, 320)).astype(np.float32) * 0.1,
    }
    in_rep = tmp_path / "rep.safetensors"
    export_epinet.save_safetensors(rep_sd, in_rep)
    written_rep = export_epinet.export_checkpoint(in_rep, tmp_path / "rep_out", arch="auto", formats=("int8", "fp16"))
    assert written_rep["int8"].name == "rep_out_folded_int8.safetensors"
    assert written_rep["fp16"].name == "rep_out_folded_fp16.safetensors"
    loaded_rep_i8 = export_epinet.load_safetensors(written_rep["int8"])
    assert "backbone.stem.conv3x3.weight" in loaded_rep_i8
    assert "backbone.stem.rbr_3x3.weight" not in loaded_rep_i8


# ---------------------------------------------------------------------------
# 2. Retrieval metrics, int8 embedding quantization, CSLS, EB consensus & fusion
# ---------------------------------------------------------------------------
def test_epinet_eval_metrics_and_quantization() -> None:
    rng = np.random.default_rng(99)
    # 10 strictly orthonormal headword centers, 3 gallery entries each (across 3 books)
    dim = 64
    centers = np.eye(10, dim, dtype=np.float32)

    g_emb = []
    g_cps = []
    g_books = []
    for hw in range(10):
        for bk in range(3):
            v = centers[hw] + rng.standard_normal(dim).astype(np.float32) * 0.08
            v /= np.linalg.norm(v)
            g_emb.append(v)
            g_cps.append(0x4E00 + hw)
            g_books.append(bk)
    g_emb_arr = np.stack(g_emb)
    g_cps_arr = np.array(g_cps, dtype=np.uint32)
    g_books_arr = np.array(g_books, dtype=np.int32)

    # Int8 absmax quantization roundtrip preserves >0.999 cosine
    q8, s8 = epinet_eval.quantize_int8_absmax(g_emb_arr)
    assert q8.dtype == np.int8
    dq8 = epinet_eval.dequantize_int8_l2(q8, s8)
    cos_sim = np.sum(g_emb_arr * dq8, axis=1)
    assert float(cos_sim.min()) > 0.999

    # Queries: exact centers with slight noise -> perfect R@1=1.0, MRR=1.0
    q_emb = centers + rng.standard_normal((10, dim)).astype(np.float32) * 0.05
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    q_cps = np.array([0x4E00 + hw for hw in range(10)], dtype=np.uint32)

    res_raw = epinet_eval.eval_retrieval_headword_ranks(q_emb, q_cps, g_emb_arr, g_cps_arr)
    assert res_raw["R@1"] == pytest.approx(1.0)
    assert res_raw["MRR"] == pytest.approx(1.0)

    res_csls_eb = epinet_eval.eval_retrieval_headword_ranks(
        q_emb, q_cps, g_emb_arr, g_cps_arr, g_books=g_books_arr, use_csls=True, csls_k=3, use_eb_consensus=True
    )
    assert res_csls_eb["R@1"] == pytest.approx(1.0)

    # Verify headword deduplication: 3 gallery copies of wrong class 0 ahead of target class 1 -> target is rank 2 (not rank 4!)
    q_dedup = np.array([centers[0] * 0.8 + centers[1] * 0.2], dtype=np.float32)
    res_dedup = epinet_eval.eval_retrieval_headword_ranks(
        q_dedup, np.array([0x4E01], dtype=np.uint32), g_emb_arr, g_cps_arr
    )
    assert res_dedup["ranks"] == [2]
    assert res_dedup["MRR"] == pytest.approx(0.5)

    # Alpha-QE & Gallery DBA keep unit L2 norms
    q_qe = epinet_eval.apply_alpha_qe(q_emb, g_emb_arr, alpha=3.0, k=3)
    np.testing.assert_allclose(np.linalg.norm(q_qe, axis=1), 1.0, atol=1e-5)
    g_dba = eval_hybrid_fusion.unsupervised_gallery_dba(g_emb_arr, alpha=3.0, k=3, weight=0.35)
    np.testing.assert_allclose(np.linalg.norm(g_dba, axis=1), 1.0, atol=1e-5)


def test_hybrid_fusion_zscore_and_rrf() -> None:
    # Target 0x5000 is rank #2 in both neural & EPIDX004, while each system has a distinct rank #1 distractor -> fusion puts target #1!
    neural_list = [{0x5001: (1, 0.90), 0x5000: (2, 0.88), 0x5003: (3, 0.50), 0x5006: (4, 0.45)}]
    epidx_list = [{0x5002: (1, 0.85), 0x5000: (2, 0.83), 0x5004: (3, 0.40), 0x5005: (4, 0.38)}]
    q_cps = np.array([0x5000], dtype=np.uint32)

    ranks_z = eval_hybrid_fusion.fuse_neural_and_epidx(neural_list, epidx_list, q_cps, w_neural=0.5, mode="zscore")
    ranks_rrf = eval_hybrid_fusion.fuse_neural_and_epidx(neural_list, epidx_list, q_cps, w_neural=0.5, mode="rrf")
    assert ranks_z == [1]
    assert ranks_rrf == [1]


# ---------------------------------------------------------------------------
# 3. 3-tier PhysDeg augmentation, TTA views, and Cross-Book PK dataset/loader
# ---------------------------------------------------------------------------
def test_physdeg_3tier_augmentation_and_tta() -> None:
    rng = np.random.default_rng(2026)
    B = 24
    masks, skels = zip(*[_make_synthetic_glyph(rng) for _ in range(B)])
    m_arr = np.stack(masks)
    s_arr = np.stack(skels)

    # Clean mode (EMA teacher)
    m_cln, s_cln = epinet_data.augment_batch_np(m_arr, s_arr, np.random.default_rng(11), mode="clean")
    assert m_cln.shape == (B, 64, 64) and s_cln.shape == (B, 64, 64)
    assert m_cln.min() >= 0.0 and m_cln.max() <= 1.0

    # Student 3-tier PhysDeg mode — deterministic given seed, non-empty ink preserved
    m_stu1, s_stu1 = epinet_data.augment_batch_np(m_arr, s_arr, np.random.default_rng(77), mode="student")
    m_stu2, s_stu2 = epinet_data.augment_batch_np(m_arr, s_arr, np.random.default_rng(77), mode="student")
    np.testing.assert_array_equal(m_stu1, m_stu2)
    np.testing.assert_array_equal(s_stu1, s_stu2)
    assert m_stu1.shape == (B, 64, 64) and s_stu1.shape == (B, 64, 64)
    assert m_stu1.min() >= 0.0 and m_stu1.max() <= 1.0
    assert s_stu1.min() >= 0.0 and s_stu1.max() <= 1.0
    # Degradation actually modifies inputs relative to clean masks
    assert not np.array_equal(m_stu1, m_arr)
    # Non-empty survival guard holds across batch
    assert np.all(m_stu1.sum(axis=(1, 2)) >= 16.0)

    # Deterministic 6-view TTA (2x canonical + 4 geometric perturbations)
    views = epinet_eval.make_tta_views(m_arr[:4], s_arr[:4])
    assert len(views) == 6
    for vm, vs in views:
        assert vm.shape == (4, 64, 64) and vs.shape == (4, 64, 64)
        assert vm.min() >= 0.0 and vm.max() <= 1.0


def test_epibench_dataset_and_pk_prefetch_loader(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    num_classes = 8
    rows_m, rows_s, lbls, bks, fams, gids, val_m = [], [], [], [], [], [], []
    # Imbalanced class counts across 3 books so dynamic margins & cross-book PK are exercised
    for c in range(num_classes):
        n_copies = 2 if c < 4 else 6
        for j in range(n_copies):
            m, s = _make_synthetic_glyph(rng)
            rows_m.append(np.packbits((m > 0.5).reshape(-1)))
            rows_s.append(np.packbits((s > 0.5).reshape(-1)))
            lbls.append(c)
            bks.append(j % 3)
            fams.append(j % 2)
            gids.append(len(lbls))
            val_m.append(False)

    ids_raw = (rng.random((num_classes, 16)) < 0.25).astype(np.uint8)
    npz_path = tmp_path / "mini_train64.npz"
    np.savez_compressed(
        npz_path,
        mask64_bits=np.stack(rows_m),
        skel64_bits=np.stack(rows_s),
        label_id=np.array(lbls, dtype=np.uint16),
        book_id=np.array(bks, dtype=np.uint8),
        family_id=np.array(fams, dtype=np.uint8),
        image_group_id=np.array(gids, dtype=np.uint32),
        val_mask=np.array(val_m, dtype=bool),
        headword_cp=np.array([0x4E00 + c for c in range(num_classes)], dtype=np.uint32),
        ids_bits=np.packbits(ids_raw, axis=1),
        ids_num_comp=np.array([16], dtype=np.int32),
        idc_op=np.arange(num_classes, dtype=np.uint8) % 12,
    )

    ds = epinet_data.EpiBenchDataset(str(npz_path), use_all_train=True)
    margins = ds.compute_dynamic_margins(m_min=0.18, m_max=0.32)
    # Rarer classes (0..3, count=2) must get strictly larger margin than frequent classes (4..7, count=6)
    assert margins[0] > margins[4]
    assert margins.min() == pytest.approx(0.18, abs=1e-4)
    assert margins.max() == pytest.approx(0.32, abs=1e-4)

    loader = epinet_data.PrefetchPKLoader(
        ds=ds, P=4, K=2, steps_per_epoch=3, dual_view=True, aug_mode="student", seed=7
    )
    batches = list(loader.iter_epoch(1))
    assert len(batches) == 3
    m_stu, s_stu, m_cln, s_cln, lbl, bk, grp, ids_t, idc_t = batches[0]
    assert m_stu.shape == (8, 1, 64, 64)
    assert s_stu.shape == (8, 1, 64, 64)
    assert m_cln.shape == (8, 1, 64, 64)
    assert s_cln.shape == (8, 1, 64, 64)
    assert lbl.shape == (8,)
    assert ids_t.shape == (8, 16)
    assert idc_t.shape == (8,)
    # Exactly P=4 distinct classes with K=2 samples each
    uniq, cnts = np.unique(lbl, return_counts=True)
    assert len(uniq) == 4 and np.all(cnts == 2)


# ---------------------------------------------------------------------------
# 4. EpiNet v3 training helpers, hardened RepVGG export & tinygrad checks
# ---------------------------------------------------------------------------
def test_train_epinet_v3_defaults_and_schedules(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train_epinet.py"])
    args = train_epinet.parse_args()
    assert args.label_smoothing == pytest.approx(0.01)
    assert args.w_ids == pytest.approx(0.035)
    assert args.pool_mode == "quad"
    assert args.gem_p == pytest.approx(3.0)
    assert args.supcon_queue == 0
    assert args.w_ema == pytest.approx(0.0)
    assert args.w_kd == pytest.approx(0.0)
    assert args.in_ch is None
    assert args.sdf_steps is None

    # Proportional margin ramp: max(1, int(epochs * 0.16))
    assert train_epinet.compute_margin_scale(1, 3, 50) == pytest.approx(0.0)
    assert train_epinet.compute_margin_scale(3, 3, 50) == pytest.approx(0.0)
    # 50 * 0.16 = 8 epochs ramp
    assert train_epinet.compute_margin_scale(7, 3, 50) == pytest.approx(4.0 / 8.0)
    assert train_epinet.compute_margin_scale(11, 3, 50) == pytest.approx(1.0)
    assert train_epinet.compute_margin_scale(20, 3, 50) == pytest.approx(1.0)
    # Small total_epochs clamps ramp >= 1
    assert train_epinet.compute_margin_scale(2, 1, 4) == pytest.approx(1.0)

    # EMA decay warmup: min(ema_d, (1 + t) / (10 + t))
    assert train_epinet.compute_ema_decay(0.995, 0) == pytest.approx(0.1)
    assert train_epinet.compute_ema_decay(0.995, 10) == pytest.approx(11.0 / 20.0)
    assert train_epinet.compute_ema_decay(0.995, 10000) == pytest.approx(0.995)


def test_adamw_param_group_splitting() -> None:
    class _FakeParam:
        def __init__(self, shape):
            self.shape = shape

    named = [
        ("backbone.stem_c1.weight", _FakeParam((32, 4, 3, 3))),
        ("backbone.stem_c1.bias", _FakeParam((32,))),
        ("backbone.stem_n1.weight", _FakeParam((1, 32, 1, 1))),
        ("backbone.stem_n1.bias", _FakeParam((1, 32, 1, 1))),
        ("backbone.downsamples.1.0.weight", _FakeParam((1, 32, 1, 1))),
        ("backbone.downsamples.1.1.weight", _FakeParam((64, 32, 2, 2))),
        ("backbone.stages.0.0.grn.gamma", _FakeParam((1, 96, 1, 1))),
        ("backbone.stages.0.0.grn.beta", _FakeParam((1, 96, 1, 1))),
        ("backbone.blocks.0.norm.weight", _FakeParam((32,))),
        ("neck.fc.weight", _FakeParam((128, 2560))),
        ("neck.bn.weight", _FakeParam((1, 128))),
        ("neck.bn.bias", _FakeParam((1, 128))),
        ("arc_head.weight", _FakeParam((25790, 128))),
        ("ids_head.ids_fc.weight", _FakeParam((512, 128))),
        ("ids_head.ids_fc.bias", _FakeParam((512,))),
    ]
    decay, nodecay = train_epinet.split_adamw_param_groups(named)
    decay_names = {n for n, p in named if p in decay}
    nodecay_names = {n for n, p in named if p in nodecay}
    assert decay_names == {
        "backbone.stem_c1.weight",
        "backbone.downsamples.1.1.weight",
        "neck.fc.weight",
        "ids_head.ids_fc.weight",
    }
    assert "arc_head.weight" in nodecay_names
    assert "backbone.downsamples.1.0.weight" in nodecay_names
    assert "backbone.stages.0.0.grn.gamma" in nodecay_names
    assert "neck.bn.weight" in nodecay_names
    assert len(decay) + len(nodecay) == len(named)


def test_embedding_queue_ring_buffer() -> None:
    q = train_epinet.EmbeddingQueue(capacity=5, dim=3)
    assert np.all(q.labels == -1)
    assert q.filled == 0

    e1 = np.ones((3, 3), dtype=np.float32) * np.arange(1, 4, dtype=np.float32)[:, None]
    q.enqueue(e1, np.array([10, 11, 12], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32), np.array([100, 101, 102], dtype=np.int32))
    assert q.filled == 3
    np.testing.assert_array_equal(q.labels, [10, 11, 12, -1, -1])

    # Wrap-around enqueue of 4 items (overwrites slots 3, 4, 0, 1)
    e2 = np.ones((4, 3), dtype=np.float32) * 9.0
    q.enqueue(e2, np.array([20, 21, 22, 23], dtype=np.int32), np.array([3, 3, 3, 3], dtype=np.int32), np.array([200, 201, 202, 203], dtype=np.int32))
    assert q.filled == 5
    np.testing.assert_array_equal(q.labels, [22, 23, 12, 20, 21])

    # Overflow enqueue (n >= capacity) keeps last `capacity` entries
    e3 = np.zeros((7, 3), dtype=np.float32)
    q.enqueue(e3, np.arange(7, dtype=np.int32), np.zeros(7, dtype=np.int32), np.zeros(7, dtype=np.int32))
    assert q.filled == 5
    np.testing.assert_array_equal(q.labels, [2, 3, 4, 5, 6])


def test_load_teacher_embeddings(tmp_path: Path) -> None:
    raw = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    p = tmp_path / "teacher.npz"
    np.savez_compressed(p, train_emb=raw)
    loaded = train_epinet.load_teacher_embeddings(str(p))
    assert loaded.shape == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(loaded, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(loaded[0], [0.6, 0.8], atol=1e-6)

    p_bad = tmp_path / "bad.npz"
    np.savez_compressed(p_bad, unrelated=raw)
    with pytest.raises(KeyError):
        train_epinet.load_teacher_embeddings(str(p_bad))


def test_repvgg_fold_hardened_guards() -> None:
    rng = np.random.default_rng(17)
    w3 = rng.standard_normal((4, 4, 3, 3)).astype(np.float32) * 0.1
    b3 = np.zeros((4,), dtype=np.float32)
    w1 = rng.standard_normal((4, 4, 1, 1)).astype(np.float32) * 0.1
    sd = {
        "backbone.blocks.0.rbr_3x3.weight": w3,
        "backbone.blocks.0.rbr_3x3.bias": b3,
        "backbone.blocks.0.rbr_1x1.weight": w1,
    }
    # Explicit has_id_map overrides blocks.0 default
    folded_id = export_epinet.fold_repvgg_state_dict(sd, has_id_map={"backbone.blocks.0": True})
    folded_noid = export_epinet.fold_repvgg_state_dict(sd, has_id_map={"backbone.blocks.0": False})
    diff = folded_id["backbone.blocks.0.conv3x3.weight"] - folded_noid["backbone.blocks.0.conv3x3.weight"]
    expected = np.zeros_like(diff)
    for c in range(4):
        expected[c, c, 1, 1] = 1.0
    np.testing.assert_allclose(diff, expected, atol=1e-6)

    # Embedded tensor flag works and is stripped from folded output
    sd_flag = dict(sd)
    sd_flag["backbone.blocks.0.has_id"] = np.array([1], dtype=np.uint8)
    folded_flag = export_epinet.fold_repvgg_state_dict(sd_flag)
    assert "backbone.blocks.0.has_id" not in folded_flag
    np.testing.assert_allclose(
        folded_flag["backbone.blocks.0.conv3x3.weight"],
        folded_id["backbone.blocks.0.conv3x3.weight"],
        atol=1e-6,
    )

    # Shape guard catches mismatched 1x1 weight or invalid has_id=True when c_out != c_in
    with pytest.raises(ValueError, match="1x1"):
        export_epinet.fold_repvgg_state_dict({
            "b.rbr_3x3.weight": w3,
            "b.rbr_3x3.bias": b3,
            "b.rbr_1x1.weight": np.zeros((4, 3, 1, 1), dtype=np.float32),
        })
    with pytest.raises(ValueError, match="c_out==c_in"):
        export_epinet.fold_repvgg_state_dict(
            {
                "b.rbr_3x3.weight": np.zeros((8, 4, 3, 3), dtype=np.float32),
                "b.rbr_3x3.bias": np.zeros((8,), dtype=np.float32),
                "b.rbr_1x1.weight": np.zeros((8, 4, 1, 1), dtype=np.float32),
            },
            has_id_map={"b": True},
        )


def test_epinet_models_static_v3_checks() -> None:
    src = (TRAINING_DIR / "epinet_models.py").read_text()
    # Confirm MRL 64-d ::self.K slice bug is removed
    assert ":: self.K" not in src and "::self.K" not in src
    # Confirm hidden * 0.10 magic factor is removed from AuxiliaryIDSHead
    assert "ids_loss = (loss_pos + loss_neg).sum(axis=1).mean()\n" in src
    assert "mean() * 0.10" not in src
    # Confirm v3 APIs are present
    for sym in (
        "def build_6ch_geometric_input(",
        "def gem_pool2d(",
        "def ema_cosine_distill_loss(",
        "def rkd_kl_distill_loss(",
        'pool_mode: str = "quad"',
        "queue_emb: Optional[Tensor] = None",
    ):
        assert sym in src, f"Missing expected v3 symbol: {sym}"


@pytest.mark.skipif(not _HAS_TINYGRAD, reason="tinygrad not installed")
def test_tinygrad_epinet_v3_modules() -> None:
    from tinygrad import Tensor, dtypes
    import epinet_models

    # 1. SubCenterArcFaceHead MRL 64-d must use ALL K sub-centers
    head = epinet_models.SubCenterArcFaceHead(emb_dim=128, num_classes=4, K=2, scale=10.0, margin=0.0)
    w = np.zeros((8, 128), dtype=np.float32)
    w[0, 0] = 1.0  # class 0 sub-center 0
    w[1, 1] = 1.0  # class 0 sub-center 1 (higher cosine!)
    w[2, 2] = 1.0
    head.weight = Tensor(w)
    emb = np.zeros((1, 128), dtype=np.float32)
    emb[0, 1] = 1.0
    lbl = Tensor([0], dtype=dtypes.int32)
    loss_a = float(head.logits_and_loss(Tensor(emb), lbl, mrl_dim=64, label_smoothing=0.0).numpy())
    assert loss_a < 0.05  # matched sub-center 1!

    # 2. 4-ch & 6-ch geometric inputs
    m = Tensor(np.zeros((2, 1, 64, 64), dtype=np.float32))
    s = Tensor(np.zeros((2, 1, 64, 64), dtype=np.float32))
    assert epinet_models.build_4ch_geometric_input(m, s).shape == (2, 4, 64, 64)
    assert epinet_models.build_6ch_geometric_input(m, s).shape == (2, 6, 64, 64)

    # 3. QuadrantGeMNeck pool modes
    feat4 = Tensor.randn(2, 16, 4, 4)
    feat6 = Tensor.randn(2, 16, 6, 6)
    for mode in ("quad", "pyramid", "pyramid_gem"):
        neck = epinet_models.QuadrantGeMNeck(16, emb_dim=32, pool_mode=mode)
        assert neck(feat4, training=False).shape == (2, 32)
        assert neck(feat6, training=False).shape == (2, 32)

    # 4. SupCon queue & distillation losses
    e_norm = epinet_models.l2_norm(Tensor.randn(4, 16))
    lbls = Tensor([0, 0, 1, 1], dtype=dtypes.int32)
    bks = Tensor([0, 1, 0, 1], dtype=dtypes.int32)
    grps = Tensor([0, 1, 2, 3], dtype=dtypes.int32)
    q_e = epinet_models.l2_norm(Tensor.randn(6, 16))
    q_l = Tensor([0, 1, -1, -1, -1, -1], dtype=dtypes.int32)
    q_b = Tensor([2, 2, -1, -1, -1, -1], dtype=dtypes.int32)
    q_g = Tensor([10, 11, -1, -1, -1, -1], dtype=dtypes.int32)
    sc = epinet_models.cross_book_supcon_loss(e_norm, lbls, bks, grps, queue_emb=q_e, queue_labels=q_l, queue_books=q_b, queue_groups=q_g)
    assert np.isfinite(float(sc.numpy()))
    assert float(epinet_models.ema_cosine_distill_loss(e_norm, e_norm).numpy()) == pytest.approx(0.0, abs=1e-5)
    assert float(epinet_models.rkd_kl_distill_loss(e_norm, e_norm).numpy()) == pytest.approx(0.0, abs=1e-4)
