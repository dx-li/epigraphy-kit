"""Lightweight CPU unit tests (<10s) for EpiCapsuleSlots."""

from __future__ import annotations

import math
import os

os.environ.setdefault("DEV", "CPU")

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from training.epinet_models import SubCenterArcFaceHead, l2_norm
from training.exp2_slot_capsule import (
  EpiCapsuleSlots,
  build_pose_features,
  extract_slot_poses,
  slot_compactness_and_coverage_loss,
)


def _gaussian_blob(
  h: int,
  w: int,
  cx: float,
  cy: float,
  sx: float,
  sy: float,
  theta: float = 0.0,
) -> np.ndarray:
  ys = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
  xs = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
  yy, xx = np.meshgrid(ys, xs, indexing="ij")
  dx = xx - cx
  dy = yy - cy
  c, s = math.cos(theta), math.sin(theta)
  xr = c * dx + s * dy
  yr = -s * dx + c * dy
  return np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)).astype(np.float32)


def test_default_param_count_under_1_8m() -> None:
  model = EpiCapsuleSlots(in_ch=6, emb_dim=128, n_slots=6, slot_dim=64, n_iters=4)
  breakdown = model.param_breakdown()
  assert 0 < breakdown["total"] < 1_800_000, f"Expected <1.8M params, got {breakdown}"
  assert breakdown["total"] == model.param_count()


def test_forward_shapes_partition_and_determinism() -> None:
  model = EpiCapsuleSlots(
    in_ch=6,
    emb_dim=128,
    n_slots=6,
    slot_dim=32,
    n_iters=4,
    dims=(8, 8, 12, 12),
    depths=(1, 1, 1, 1),
    fpn_dim=16,
    rel_dim=32,
    rel_layers=1,
    rel_heads=4,
  )
  # Check exact 64x64 -> 16x16 FPN grid shapes, partition invariant, and eval determinism.
  x = Tensor.randn(2, 6, 64, 64).realize()
  out1 = model(x, training=False)
  out2 = model(x, training=False)
  Tensor.realize(
    out1["emb"],
    out1["slot_ids"],
    out1["slot_poses"],
    out1["slot_masks"],
    out1["dustbin_mask"],
    out2["emb"],
  )

  expected_keys = {"emb", "slot_ids", "slot_poses", "slot_masks", "dustbin_mask"}
  assert expected_keys.issubset(out1.keys())

  assert out1["emb"].shape == (2, 128)
  assert out1["slot_ids"].shape == (2, 6, 32)
  assert out1["slot_poses"].shape == (2, 6, 6)
  assert out1["slot_masks"].shape == (2, 6, 16, 16)
  assert out1["dustbin_mask"].shape == (2, 16, 16)

  # Unit L2 embedding norm.
  norms = out1["emb"].square().sum(axis=-1).sqrt().numpy()
  np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-4)

  # Exact competitive partition invariant: sum_k slot_masks + dustbin_mask == 1.0 at every pixel.
  sm = out1["slot_masks"].numpy()
  dm = out1["dustbin_mask"].numpy()
  np.testing.assert_allclose(sm.sum(axis=1) + dm, np.ones((2, 16, 16), dtype=np.float32), atol=1e-5)

  # Pose capsule bounds.
  poses = out1["slot_poses"].numpy()
  assert np.all(np.isfinite(poses))
  assert np.all((poses[:, :, :2] >= 0.0) & (poses[:, :, :2] <= 1.0))
  assert np.all((poses[:, :, 2:4] >= 0.0) & (poses[:, :, 2:4] <= 0.51))
  assert np.all(poses[:, :, 4] ** 2 + poses[:, :, 5] ** 2 <= 1.0 + 1e-5)

  # Non-negativity.
  assert float(sm.min()) >= 0.0
  assert float(dm.min()) >= 0.0

  # Deterministic eval output (critical for gallery/query retrieval parity).
  np.testing.assert_allclose(out1["emb"].numpy(), out2["emb"].numpy(), atol=1e-6)


def test_spatial_moment_pose_tracks_translated_stretched_rotated_blobs() -> None:
  h, w = 32, 32
  specs = [
    # (cx, cy, sx, sy, theta_rad)
    (0.30, 0.40, 0.11, 0.05, 0.0),           # horizontal bar shifted upper-left
    (0.72, 0.65, 0.045, 0.12, 0.0),          # vertical bar shifted lower-right
    (0.50, 0.50, 0.12, 0.04, math.pi / 4.0), # +45 deg diagonal stroke
    (0.28, 0.72, 0.08, 0.08, 0.0),           # isotropic circle -> (cos2t, sin2t) ~ (0, 0)
  ]
  masks_np = np.stack([_gaussian_blob(h, w, *s) for s in specs], axis=0)[None, ...]
  poses = extract_slot_poses(Tensor(masks_np)).numpy()[0]  # (4, 6)

  for i, (cx, cy, sx, sy, theta) in enumerate(specs):
    got_cx, got_cy, got_sx, got_sy, got_c2, got_s2 = poses[i]
    np.testing.assert_allclose([got_cx, got_cy], [cx, cy], atol=0.02, err_msg=f"centroid slot {i}")
    # Exact axis-aligned marginal std devs of a rotated 2D Gaussian ellipse.
    c, s = math.cos(theta), math.sin(theta)
    exp_sx = math.sqrt((sx * c) ** 2 + (sy * s) ** 2)
    exp_sy = math.sqrt((sx * s) ** 2 + (sy * c) ** 2)
    np.testing.assert_allclose([got_sx, got_sy], [exp_sx, exp_sy], atol=0.02, err_msg=f"spread slot {i}")
    if i < 3:
      # True principal axis angle for ellipse with sx > sy is theta; if sy > sx, theta + pi/2.
      eff_theta = theta if sx >= sy else theta + math.pi / 2.0
      exp_c2, exp_s2 = math.cos(2.0 * eff_theta), math.sin(2.0 * eff_theta)
      np.testing.assert_allclose([got_c2, got_s2], [exp_c2, exp_s2], atol=0.05, err_msg=f"ori slot {i}")
    else:
      assert math.hypot(got_c2, got_s2) < 0.05, f"Isotropic blob should have ~0 orientation vector, got {(got_c2, got_s2)}"

  # Empty all-zero slot must stay finite and default safely to center (0.5, 0.5).
  zero_pose = extract_slot_poses(Tensor.zeros(1, 1, 16, 16)).numpy()[0, 0]
  assert np.all(np.isfinite(zero_pose))
  np.testing.assert_allclose(zero_pose[:2], [0.5, 0.5], atol=1e-4)


def test_pairwise_pose_translation_and_anisotropic_scale_invariance() -> None:
  base = np.array(
    [[
      [0.30, 0.45, 0.08, 0.14, -0.9, 0.4],
      [0.62, 0.48, 0.10, 0.06, 0.8, -0.6],
      [0.62, 0.48, 0.03, 0.02, 0.8, -0.6],  # nested inside slot 1
    ]],
    dtype=np.float32,
  )
  mass = Tensor([[0.25, 0.40, 0.15]], dtype=dtypes.float32)

  # Apply global translation + anisotropic aspect stretch (ax=1.25, ay=0.75).
  warped = base.copy()
  ax, ay, tx, ty = 1.25, 0.75, 0.11, -0.09
  warped[:, :, 0] = base[:, :, 0] * ax + tx
  warped[:, :, 1] = base[:, :, 1] * ay + ty
  warped[:, :, 2] = base[:, :, 2] * ax
  warped[:, :, 3] = base[:, :, 3] * ay

  _, pair_base = build_pose_features(Tensor(base), slot_mass=mass)
  _, pair_warped = build_pose_features(Tensor(warped), slot_mass=mass)
  pb, pw = pair_base.numpy(), pair_warped.numpy()
  np.testing.assert_allclose(pb, pw, atol=0.05)

  # Slot 2 nested inside slot 1 must have much higher containment than reverse.
  nest_2_in_1 = pb[0, 2, 1, 5]
  nest_1_in_2 = pb[0, 1, 2, 5]
  assert nest_2_in_1 > 0.85 and nest_1_in_2 < 0.25


def test_bnneck1d_prevents_cone_collapse_isotropy() -> None:
  rng = np.random.default_rng(7)
  model = EpiCapsuleSlots(
    in_ch=6,
    emb_dim=128,
    n_slots=6,
    slot_dim=32,
    n_iters=3,
    dims=(8, 12, 16, 16),
    depths=(1, 1, 1, 1),
    fpn_dim=16,
    rel_dim=32,
    rel_layers=1,
    rel_heads=4,
  )
  # Use varied batch inputs; without BNNeck1d, random ReLU/GELU+Linear stacks have high mean_cos.
  x = Tensor(rng.standard_normal((12, 6, 32, 32)).astype(np.float32))
  out = model(x, training=True)
  emb = out["emb"].numpy()
  sim = emb @ emb.T
  off_diag = sim[~np.eye(12, dtype=bool)]
  mean_cos = float(off_diag.mean())
  assert abs(mean_cos) < 0.15, f"Expected near-isotropic BNNeck1d embeddings, got mean_cos={mean_cos:.4f}"

  # Pending running-stat updates must be exposed cleanly for trainers.
  updates = model.bn_updates()
  assert len(updates) == 2


def test_relational_head_permutation_invariance() -> None:
  rng = np.random.default_rng(9)
  model = EpiCapsuleSlots(
    in_ch=6,
    emb_dim=64,
    n_slots=4,
    slot_dim=16,
    n_iters=2,
    dims=(8, 8, 8, 8),
    depths=(1, 1, 1, 1),
    fpn_dim=16,
    rel_dim=32,
    rel_layers=1,
    rel_heads=4,
  )
  perm = [2, 0, 3, 1]
  slot_ids = rng.standard_normal((2, 4, 16)).astype(np.float32)
  slot_poses = np.array(
    [
      [[0.2, 0.3, 0.08, 0.12, -0.9, 0.2], [0.7, 0.5, 0.10, 0.06, 0.8, 0.3],
       [0.7, 0.5, 0.04, 0.03, 0.7, -0.4], [0.4, 0.8, 0.14, 0.05, 0.95, 0.1]],
      [[0.3, 0.2, 0.12, 0.05, 0.9, 0.1], [0.5, 0.6, 0.07, 0.11, -0.8, 0.2],
       [0.8, 0.7, 0.05, 0.05, 0.0, 0.0], [0.2, 0.7, 0.06, 0.09, -0.7, -0.5]],
    ],
    dtype=np.float32,
  )
  raw_masks = rng.uniform(0.0, 0.2, size=(2, 4, 8, 8)).astype(np.float32)
  dustbin = np.clip(1.0 - raw_masks.sum(axis=1), 0.0, 1.0).astype(np.float32)
  feat = rng.standard_normal((2, 16, 8, 8)).astype(np.float32)

  e1 = model.rel_head(
    Tensor(slot_ids), Tensor(slot_poses), Tensor(raw_masks), Tensor(dustbin), Tensor(feat), training=False
  )
  e2 = model.rel_head(
    Tensor(slot_ids[:, perm]),
    Tensor(slot_poses[:, perm]),
    Tensor(raw_masks[:, perm]),
    Tensor(dustbin),
    Tensor(feat),
    training=False,
  )
  Tensor.realize(e1, e2)
  np.testing.assert_allclose(e1.numpy(), e2.numpy(), atol=1e-5)


def test_end_to_end_loss_and_grad_flow() -> None:
  model = EpiCapsuleSlots(
    in_ch=6,
    emb_dim=128,
    n_slots=5,
    slot_dim=32,
    n_iters=3,
    dims=(8, 12, 16, 16),
    depths=(1, 1, 1, 1),
    fpn_dim=16,
    rel_dim=32,
    rel_layers=1,
    rel_heads=4,
  )
  head = SubCenterArcFaceHead(emb_dim=128, num_classes=6, K=2)
  # Capture trainable model params BEFORE forward (forward populates BNNeck1d._pending_updates).
  trainable_model = [p for p in get_parameters(model) if getattr(p, "requires_grad", None) is not False]
  trainable_head = [p for p in get_parameters(head) if getattr(p, "requires_grad", None) is not False]
  for p in trainable_model + trainable_head:
    p.requires_grad = True

  # Synthetic 2-sample batch with foreground stroke masks in channel 0.
  x_np = np.random.default_rng(123).standard_normal((2, 6, 32, 32)).astype(np.float32) * 0.2
  fg_np = np.zeros((2, 1, 32, 32), dtype=np.float32)
  fg_np[0, 0, 6:26, 6:13] = 1.0
  fg_np[0, 0, 6:26, 18:26] = 1.0
  fg_np[1, 0, 8:15, 6:26] = 1.0
  fg_np[1, 0, 18:26, 10:22] = 1.0
  x_np[:, 0:1] = fg_np

  x = Tensor(x_np)
  fg_mask = Tensor(fg_np)
  labels = Tensor([1, 4], dtype=dtypes.int32)

  out = model(x, training=True)
  metric_loss = head.logits_and_loss(l2_norm(out["emb"]), labels)
  slot_losses = slot_compactness_and_coverage_loss(
    slot_masks=out["slot_masks"],
    dustbin_mask=out["dustbin_mask"],
    slot_poses=out["slot_poses"],
    slot_ids=out["slot_ids"],
    fg_mask=fg_mask,
  )
  total = metric_loss + 0.5 * slot_losses["total"]
  total.backward()

  # Realize all losses and trainable grads together in one batch (avoids repeated CPU compiles).
  missing = [i for i, p in enumerate(trainable_model) if p.grad is None]
  assert not missing, f"Trainable parameters with grad=None: {missing}"
  Tensor.realize(metric_loss, *slot_losses.values(), *(p.grad for p in trainable_model))

  for k, v in slot_losses.items():
    val = float(v.numpy())
    assert np.isfinite(val) and val >= 0.0, f"Bad slot loss {k}={val}"
  assert np.isfinite(float(metric_loss.numpy()))

  # Verify gradients flow through backbone, slot attention, dustbin, GRU, relational head, and BNNeck.
  checks = {
    "backbone.stem_3x3.weight": model.backbone.stem_3x3.weight,
    "backbone.stem_h.weight": model.backbone.stem_h.weight,
    "backbone.stem_v.weight": model.backbone.stem_v.weight,
    "slot_attn.slot_init": model.slot_attn.slot_init,
    "slot_attn.dustbin_init": model.slot_attn.dustbin_init,
    "slot_attn.dustbin_bias": model.slot_attn.dustbin_bias,
    "slot_attn.gru.w_ih.weight": model.slot_attn.gru.w_ih.weight,
    "slot_attn.gru.w_hh.weight": model.slot_attn.gru.w_hh.weight,
    "slot_attn.to_q.weight": model.slot_attn.to_q.weight,
    "slot_attn.to_k.weight": model.slot_attn.to_k.weight,
    "slot_attn.to_v.weight": model.slot_attn.to_v.weight,
    "rel_head.rel_fc1.weight": model.rel_head.rel_fc1.weight,
    "rel_head.blocks[0].rel_bias.weight": model.rel_head.blocks[0].rel_bias.weight,
    "rel_head.blocks[0].rel_val.weight": model.rel_head.blocks[0].rel_val.weight,
    "rel_head.head_fc.weight": model.rel_head.head_fc.weight,
    "rel_head.bn.weight": model.rel_head.bn.weight,
  }
  for name, tensor in checks.items():
    assert tensor.grad is not None, f"Missing grad for {name}"
    g_np = tensor.grad.numpy()
    assert np.all(np.isfinite(g_np)), f"Non-finite grad for {name}"
    assert float(np.abs(g_np).sum()) > 0.0, f"Zero grad for {name}"
