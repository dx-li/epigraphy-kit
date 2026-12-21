"""Unit tests for EpiDEQFlow (DEQ Implicit-Depth Encoder + Rectified-Flow Canonicalizer)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(REPO_ROOT), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp2_deq_flow import (  # noqa: E402
    DEQBlock,
    EpiDEQFlow,
    LatentRectifiedFlow,
    _dwconv_spectral_norm,
    _spectral_norm_matrix,
    _trainable_params,
    compute_deq_flow_loss,
)


def _compact_model(solver: str = "damped", grad_steps: int = 1, phantom_gamma: float = 1.0) -> EpiDEQFlow:
    return EpiDEQFlow(
        in_ch=6,
        img_size=64,
        dims=(16, 24, 32),
        emb_dim=128,
        pool_mode="quad_gem",
        use_deq16=False,
        deq_iters=4,
        deq_expand=2,
        deq_solver=solver,
        deq_grad_steps=grad_steps,
        deq_phantom_gamma=phantom_gamma,
        cond_dim=16,
        flow_hidden=32,
        flow_blocks=1,
        flow_steps=2,
    )


def test_param_budget_and_shapes() -> None:
    Tensor.manual_seed(42)
    model = EpiDEQFlow(in_ch=6, emb_dim=128, pool_mode="pyramid_gem")
    bd = model.param_breakdown()
    assert bd["total"] < 2_000_000, f"EpiDEQFlow exceeded 2M param budget: {bd}"
    assert bd["deq8"] > 0 and bd["deq16"] > 0 and bd["rectified_flow"] > 0 and bd["bn_neck"] == 256

    x = Tensor.randn(2, 6, 64, 64)
    with Context(TRAINING=0):
        out = model(x, training=False, deq_iters=2, deq16_iters=1, flow_steps=2)

    g = out["global_emb"].numpy()
    pf = out["pre_flow_emb"].numpy()
    assert g.shape == (2, 128) and pf.shape == (2, 128)
    assert out["feat8"].shape == (2, 192, 8, 8)
    assert out["deq_residual"].shape == (2,)
    assert out["flow_disp"].shape == (2,)
    assert out["ambiguity_score"].shape == (2,)
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(out["ambiguity_score"].numpy()))
    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(pf, axis=-1), 1.0, atol=1e-4)
    amb = out["ambiguity_score"].numpy()
    assert np.all((amb > 0.0) & (amb < 1.0))


def test_deq_residual_strictly_decreases_and_spectral_bound() -> None:
    Tensor.manual_seed(11)
    deq = DEQBlock(dim=24, expand=2, contraction_max=0.80, damping=0.85, solver="damped")
    # Verify actual spectral norms <= 1.0
    pw1_sn = _spectral_norm_matrix(deq.pw1_w, deq._u_pw1, n_iters=deq.sn_iters, margin=deq.sn_margin).numpy()
    pw2_sn = _spectral_norm_matrix(deq.pw2_w, deq._u_pw2, n_iters=deq.sn_iters, margin=deq.sn_margin).numpy()
    assert np.linalg.svd(pw1_sn, compute_uv=False)[0] <= 1.01
    assert np.linalg.svd(pw2_sn, compute_uv=False)[0] <= 1.01
    dw3_sn = _dwconv_spectral_norm(deq.dw3_w).numpy()
    assert np.max(np.sum(np.abs(dw3_sn), axis=(1, 2, 3))) <= 1.0 + 1e-5

    x_inj = Tensor.randn(2, 24, 8, 8)
    residuals = []
    with Context(TRAINING=0):
        for k in range(1, 7):
            _, res, _ = deq(x_inj, deq_iters=k, solver="damped")
            residuals.append(float(res.mean().numpy()))

    assert all(np.isfinite(r) and r > 0.0 for r in residuals), f"Bad residuals: {residuals}"
    for i in range(len(residuals) - 1):
        assert residuals[i + 1] < residuals[i], f"Residual did not strictly decrease: {residuals}"

    # Verify Anderson-2 solver also converges sharply and stays finite
    with Context(TRAINING=0):
        _, res_aa1, _ = deq(x_inj, deq_iters=1, solver="anderson2")
        _, res_aa6, _ = deq(x_inj, deq_iters=6, solver="anderson2")
    r_aa1, r_aa6 = float(res_aa1.mean().numpy()), float(res_aa6.mean().numpy())
    assert np.isfinite(r_aa1) and np.isfinite(r_aa6) and r_aa6 < r_aa1


def test_phantom_gradient_and_bnneck_isotropy() -> None:
    Tensor.manual_seed(7)
    model = _compact_model(solver="damped", grad_steps=2, phantom_gamma=0.5)
    x_deg = Tensor.randn(4, 6, 64, 64)
    x_cln = Tensor.randn(4, 6, 64, 64)
    is_deg = Tensor([1.0, 0.0, 1.0, 0.0], dtype=dtypes.float32)

    with Context(TRAINING=1):
        out_cln = model(x_cln, training=True, deq_iters=3, flow_steps=2)
        out_deg = model(x_deg, training=True, deq_iters=3, flow_steps=2)
        aux_loss, _ = compute_deq_flow_loss(
            model,
            out_deg=out_deg,
            out_clean=out_cln,
            is_degraded=is_deg,
            w_flow=1.0,
            w_res=0.1,
            w_amb=0.1,
        )
        g = out_deg["global_emb"]
        loss = aux_loss + g.square().mean() * 0.1
        loss.backward()

    sim_t = g @ g.T
    mean_cos_t = (sim_t.sum() - 4.0) / 12.0
    probes = {
        "stem_x_inj": model.stem.down2_c.weight,
        "deq_proj_in": model.deq8.proj_in.weight,
        "deq_inj_mid": model.deq8.inj_mid.weight,
        "deq_gate": model.deq8.gate_proj.weight,
        "deq_dw3": model.deq8.dw3_w,
        "deq_dw_h": model.deq8.dw_h_w,
        "deq_dw_v": model.deq8.dw_v_w,
        "deq_pw1": model.deq8.pw1_w,
        "deq_pw2": model.deq8.pw2_w,
        "deq_rho": model.deq8.raw_rho,
        "bn_neck": model.neck.bn.weight,
        "cond_proj": model.cond_proj.weight,
        "flow_t_fc1": model.flow.t_fc1.weight,
        "flow_cond": model.flow.cond_proj.weight,
        "flow_in": model.flow.in_proj.weight,
        "flow_blk_ada": model.flow.blocks[0].ada_proj.weight,
        "flow_out": model.flow.out_proj.weight,
        "amb_fc": model.amb_fc2.weight,
    }
    grads = [p.grad.abs().max() for p in probes.values()]
    Tensor.realize(loss, mean_cos_t, *grads)

    assert np.isfinite(float(loss.numpy()))
    mean_cos = float(mean_cos_t.numpy())
    assert abs(mean_cos) < 0.35, f"Unexpected cone collapse at init: mean_cos={mean_cos}"
    for name, gv in zip(probes.keys(), grads):
        val = float(gv.numpy())
        assert np.isfinite(val) and val > 0.0, f"Bad gradient in {name}: {val}"

    # Verify x_inj directly gets non-zero finite phantom gradient on standalone DEQBlock
    deq = DEQBlock(dim=16, expand=2, solver="damped", grad_steps=1, phantom_gamma=1.0)
    x_inj = Tensor.randn(2, 16, 8, 8)
    x_inj.requires_grad = True
    with Context(TRAINING=1):
        h_star, _, _ = deq(x_inj, deq_iters=5)
        h_star.square().mean().backward()
    assert x_inj.grad is not None and deq.pw1_w.grad is not None
    xg = float(x_inj.grad.abs().max().numpy())
    pg = float(deq.pw1_w.grad.abs().max().numpy())
    assert np.isfinite(xg) and xg > 0.0
    assert np.isfinite(pg) and pg > 0.0


def test_rectified_flow_trains_and_canonicalizes() -> None:
    Tensor.manual_seed(123)
    rng = np.random.default_rng(123)
    dim, cond_dim, n = 16, 8, 16
    u_clean_np = rng.normal(0.0, 1.0, (n, dim)).astype(np.float32)
    shift_np = np.full((1, dim), 1.5, dtype=np.float32) + rng.normal(0.0, 0.15, (n, dim)).astype(np.float32)
    u_deg_np = u_clean_np + shift_np
    cond_np = rng.normal(0.0, 1.0, (n, cond_dim)).astype(np.float32)

    u_clean = Tensor(u_clean_np)
    u_deg = Tensor(u_deg_np)
    cond = Tensor(cond_np)

    flow = LatentRectifiedFlow(dim=dim, cond_dim=cond_dim, hidden_dim=32, n_blocks=2, default_steps=2)
    opt = nn.optim.AdamW(_trainable_params(flow), lr=2e-2, weight_decay=0.0)

    with Context(TRAINING=0):
        u0_err = float((u_deg - u_clean).square().mean().sqrt().numpy())
        u_pre_e, disp_pre = flow.canonicalize(u_deg, cond=cond, steps=2, method="euler")
        pre_err = float((u_pre_e - u_clean).square().mean().sqrt().numpy())
        assert np.isfinite(float(disp_pre.mean().numpy()))

    losses = []
    with Context(TRAINING=1):
        for step in range(25):
            opt.zero_grad()
            t_fixed = Tensor(np.full((n, 1), ((step % 5) + 0.5) / 5.0, dtype=np.float32))
            loss = flow.flow_matching_loss(u_clean, u_deg, cond=cond, t=t_fixed, detach_targets=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.numpy()))

    assert np.isfinite(losses[0]) and np.isfinite(losses[-1])
    assert losses[-1] < losses[0] * 0.25, f"Flow matching loss failed to drop cleanly: {losses[0]} -> {losses[-1]}"

    with Context(TRAINING=0):
        u_eu, disp_eu = flow.canonicalize(u_deg, cond=cond, steps=2, method="euler")
        u_he, disp_he = flow.canonicalize(u_deg, cond=cond, steps=2, method="heun")
        err_eu = float((u_eu - u_clean).square().mean().sqrt().numpy())
        err_he = float((u_he - u_clean).square().mean().sqrt().numpy())

    assert err_eu < u0_err * 0.45 and err_eu < pre_err * 0.45, f"Euler transport failed: {u0_err} -> {err_eu}"
    assert err_he < u0_err * 0.45, f"Heun transport failed: {u0_err} -> {err_he}"
    assert float(disp_eu.mean().numpy()) > 0.5 and float(disp_he.mean().numpy()) > 0.5

    # Verify 3D token-map compatibility (B, P, D)
    u_tok = Tensor.randn(2, 4, dim)
    cond_tok = Tensor.randn(2, cond_dim)
    with Context(TRAINING=0):
        u_tok_out, disp_tok = flow.canonicalize(u_tok, cond=cond_tok, steps=2, method="euler")
    assert u_tok_out.shape == (2, 4, dim) and disp_tok.shape == (2,)
    assert np.all(np.isfinite(u_tok_out.numpy()))
