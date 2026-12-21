"""Tiny CPU unit tests (<2s) for EpiIDSComp compositional IDC-routed encoder."""

from __future__ import annotations

import os

os.environ.setdefault("DEV", "CPU")

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from training.epinet_models import SubCenterArcFaceHead
from training.exp_ids_comp import (
    IDC_CLASSES,
    NUM_IDC_CLASSES,
    NUM_SLOTS,
    SLOT_ACTIVE_NP,
    EpiIDSComp,
    build_idc_layout_masks_np,
    compute_ids_comp_loss,
)


def test_canonical_layout_mask_normalization() -> None:
    masks = build_idc_layout_masks_np(h=8, w=8)
    assert masks.shape == (NUM_IDC_CLASSES, NUM_SLOTS, 8, 8)
    assert len(IDC_CLASSES) == 12
    assert np.all(masks >= 0.0)

    sums = masks.sum(axis=(2, 3))
    np.testing.assert_allclose(sums, SLOT_ACTIVE_NP, atol=1e-5)

    # Sanity check key spatial orientations
    # ⿰ (1): slot 0 mass left of center, slot 1 mass right of center
    assert masks[1, 0, :, :4].sum() > masks[1, 0, :, 4:].sum()
    assert masks[1, 1, :, 4:].sum() > masks[1, 1, :, :4].sum()
    # ⿱ (2): slot 0 mass top half, slot 1 mass bottom half
    assert masks[2, 0, :4, :].sum() > masks[2, 0, 4:, :].sum()
    assert masks[2, 1, 4:, :].sum() > masks[2, 1, :4, :].sum()
    # ⿴ (5): outer ring has more border mass than inner core
    border = np.ones((8, 8), dtype=bool)
    border[2:6, 2:6] = False
    assert masks[5, 0][border].sum() > masks[5, 1][border].sum()


def test_default_param_count_under_3m() -> None:
    model = EpiIDSComp(in_ch=4, emb_dim=128, slot_dim=128, num_radicals=0)
    n_params = model.param_count()
    assert 0 < n_params < 3_000_000, f"Expected <3M params, got {n_params:,}"


def test_forward_shapes_and_router_normalization() -> None:
    model = EpiIDSComp(
        in_ch=4,
        emb_dim=128,
        slot_dim=64,
        dims=(16, 24, 32, 32),
        depths=(1, 1, 1, 1),
        expand=2,
        num_radicals=16,
    )
    x = Tensor.randn(2, 4, 32, 32)
    emb, aux = model(x, return_structure=True)

    assert emb.shape == (2, 128)
    assert aux["op_logits"].shape == (2, 12)
    assert aux["op_probs"].shape == (2, 12)
    assert aux["radical_slots"].shape == (2, 3, 64)
    assert aux["routed_masks"].shape == (2, 3, 4, 4)
    assert aux["slot_active"].shape == (2, 3)
    assert aux["slot_rad_logits"].shape == (2, 3, 16)

    # Unit L2 norm on embeddings
    norms = emb.square().sum(axis=-1).sqrt().numpy()
    np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-4)

    # Soft IDC probs sum to 1
    p_sums = aux["op_probs"].sum(axis=-1).numpy()
    np.testing.assert_allclose(p_sums, np.ones(2, dtype=np.float32), atol=1e-4)

    # Routed spatial masks preserve sum == slot_active per sample & slot
    m_sums = aux["routed_masks"].sum(axis=(2, 3)).numpy()
    s_act = aux["slot_active"].numpy()
    np.testing.assert_allclose(m_sums, s_act, atol=1e-4)


def test_multitask_loss_and_idc_router_grad_flow() -> None:
    model = EpiIDSComp(
        in_ch=4,
        emb_dim=128,
        slot_dim=32,
        dims=(8, 12, 16, 16),
        depths=(1, 1, 1, 1),
        expand=2,
        num_radicals=8,
    )
    head = SubCenterArcFaceHead(emb_dim=128, num_classes=6, K=2)

    params = list(get_parameters(model)) + list(get_parameters(head))
    for p in params:
        p.requires_grad = True

    x = Tensor.randn(2, 4, 32, 32)
    labels = Tensor([1, 4], dtype=dtypes.int32)
    idc_targets = Tensor([1, 5], dtype=dtypes.int32)  # ⿰ and ⿴
    slot_rad_np = np.zeros((2, 3, 8), dtype=np.float32)
    slot_rad_np[0, 0, 2] = 1.0
    slot_rad_np[0, 1, 5] = 1.0
    slot_rad_np[1, 0, 1] = 1.0
    slot_rad_np[1, 1, 7] = 1.0
    slot_rad_targets = Tensor(slot_rad_np)
    slot_mask = Tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

    emb, aux = model(x, return_structure=True)
    losses = compute_ids_comp_loss(
        emb_norm=emb,
        aux=aux,
        idc_targets=idc_targets,
        slot_rad_targets=slot_rad_targets,
        slot_mask=slot_mask,
        labels=labels,
        subcenter_head=head,
        slot_loss_type="asl",
    )
    total = losses["total"]
    total.backward()

    for k in ("total", "metric", "idc", "slot_rad"):
        val = float(losses[k].numpy())
        assert np.isfinite(val) and val >= 0.0, f"Bad loss {k}={val}"

    # Verify gradients reach IDC router, shared radical projector, tree mixer, and backbone
    router_w_grad = model.router.op_fc2.weight.grad
    rad_proj_grad = model.router.rad_proj.weight.grad
    op_table_grad = model.mixer.op_table.grad
    assert router_w_grad is not None and float(router_w_grad.abs().sum().numpy()) > 0.0
    assert rad_proj_grad is not None and float(rad_proj_grad.abs().sum().numpy()) > 0.0
    assert op_table_grad is not None and float(op_table_grad.abs().sum().numpy()) > 0.0
