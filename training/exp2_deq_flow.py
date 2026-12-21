"""EpiDEQFlow: Deep Equilibrium Implicit-Depth Encoder + Rectified-Flow Latent Canonicalizer.

Architectural thesis (Round 3 Frontier Architecture):
  Every degraded rubbing (PD300) and archaic edition (TE00005 Hanjian) is a corrupted or
  evolved transport off the clean canonical seal-script manifold. Instead of static
  feed-forward depth, EpiDEQFlow combines:

  1. Implicit Deep-Equilibrium Feature Solver (`DEQBlock`):
     - Finds the fixed point h* = f_theta(h*, x_inj) on 16x16 and 8x8 spatial feature maps
       using strictly contractive spectral-bounded residual updates:
         * Exact per-channel L1 kernel normalization for multi-scale depthwise convs
           (3x3 local, 1x7 horizontal stroke, 7x1 vertical stroke) + global avg pool
           (convex combination => ||J_spatial||_2 <= 1.0).
         * Power-iteration spectral normalization (with safety margin) on 1x1 channel MLPs
           + globally 1-Lipschitz silu_lip(z) = silu(z) / 1.10.
         * Input-conditioned gate x_g = sigmoid(W_g x_inj) (zero d/dh) + learned
           contraction factor rho = contraction_max * sigmoid(raw_rho) < 1.0.
     - Supports damped fixed-point iteration (provably monotone residual decrease!) and
       closed-form 2-iterate Anderson acceleration (`solver='anderson2'`).
     - Backpropagates via 1-step Jacobian-Free Backprop (JFB) or k-step Phantom Gradient
       (O(1) backward memory independent of `deq_iters`), exposing `deq_iters` dynamically
       for test-time scaling while logging exact RMS residual ||f(h*) - h*||_RMS.

  2. Rectified-Flow Latent Canonicalizer (`LatentRectifiedFlow`):
     - Time-conditioned, AdaLN-modulated velocity field v_theta(u_t, t, cond) weight-tied
       across ODE steps, trained with straight-line Flow Matching:
         u_t = (1 - t) * u_clean + t * u_deg,   target v* = u_clean - u_deg.
     - Integrates from t=1 (degraded/archaic) to t=0 (clean canonical manifold) in
       K = 1..4 Euler or Heun (RK2) steps. Works on both 2D embeddings (B, D) and 3D
       token maps (B, P, D).

  3. Built-in Epigraphic Ambiguity / Degradation Score:
     - Combines DEQ fixed-point residual ||f(h*) - h*||_RMS and flow trajectory
       displacement ||u_canon - u_0||_2 into a calibrated uncertainty score in (0, 1)
       for adaptive test-time looping and hybrid EPIDX004 gating.

  4. Stability & Export:
     - Native `BNNeck1d(emb_dim)` right before `l2_norm` (#126 cone-collapse fix).
     - Pure tinygrad 0.14 (CUDA/Metal/CPU/@TinyJit safe, zero `.numpy()` sync inside graphs).
     - Total parameter budget ~1.68M (< 2.0M).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from epinet_models import BNNeck1d, LayerNorm2d, l2_norm  # noqa: E402


# ---------------------------------------------------------------------------
# Stateless Helpers & Spectral-Bounded Primitives
# ---------------------------------------------------------------------------
def _silu_lip(x: Tensor) -> Tensor:
    """Globally 1-Lipschitz C^inf activation: max_x |d/dx silu(x)| ~= 1.09984 < 1.10."""
    return x.silu() * (1.0 / 1.10)


def _signed_gem_pool2d(x: Tensor, p: float = 3.0, eps: float = 1e-6) -> Tensor:
    """Signed odd-symmetric GeM spatial pooling over (H, W) for signed norm features."""
    if p == 3.0:
        m = (x * x * x).mean(axis=(2, 3))
        return m * (m.square() + eps).pow(-1.0 / 3.0)
    return x.clamp(eps, 1e4).pow(p).mean(axis=(2, 3)).clamp(eps, 1e12).pow(1.0 / p)


def _split_thirds(n: int) -> List[Tuple[int, int]]:
    """Balanced 3-way spatial split for 1x3 and 3x1 radical strips."""
    if n <= 3:
        return [(0, min(1, n)), (min(1, n - 1), min(2, n)), (max(0, n - 1), n)]
    if n == 4:
        return [(0, 2), (1, 3), (2, 4)]
    s1 = n // 3
    s2 = (2 * n) // 3
    return [(0, s1), (s1, s2), (s2, n)]


def _make_det_unit_vec(dim: int, phase: float = 0.0) -> Tensor:
    """Deterministic unit vector buffer for power-iteration spectral normalization."""
    vals = [math.sin((i + 1.0) * 1.61803398875 + phase) + 0.5 * math.cos((i + 1.0) * 0.754877666 + phase) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in vals) + 1e-12)
    t = Tensor([v / norm for v in vals], dtype=dtypes.float32)
    t.requires_grad = False
    return t


def _spectral_norm_matrix(
    w: Tensor,
    u0: Tensor,
    n_iters: int = 5,
    margin: float = 1.08,
    eps: float = 1e-6,
) -> Tensor:
    """Differentiable spectral normalization guaranteeing ||W_sn||_2 <= 1.0 (stateless, zero sync).

    Power iteration runs on detached tensors; only the final Rayleigh quotient connects
    to `w` (Miyato et al. / Danskin's theorem), keeping backward graphs tiny and exact.
    """
    u = u0.detach()
    w_det = w.detach()
    v = u @ w_det
    v = v * (v.square().sum() + eps).rsqrt()
    for _ in range(n_iters):
        u = w_det @ v
        u = u * (u.square().sum() + eps).rsqrt()
        v = u @ w_det
        v = v * (v.square().sum() + eps).rsqrt()
    u = w_det @ v
    u = u * (u.square().sum() + eps).rsqrt()
    sigma = (u * (w @ v)).sum()
    denom = (sigma * margin).maximum(1.0)
    return w / denom


def _dwconv_spectral_norm(w: Tensor) -> Tensor:
    """Exact per-channel Young's inequality bound: ||DWConv_k||_2 <= max_c sum |k_c|."""
    l1 = w.abs().sum(axis=(1, 2, 3), keepdim=True)
    return w / l1.maximum(1.0)


def _init_conv_weight(out_c: int, in_c: int, kh: int, kw: int, scale: float = 1.0) -> Tensor:
    fan_in = in_c * kh * kw
    bound = scale / math.sqrt(max(1, fan_in))
    return Tensor.uniform(out_c, in_c, kh, kw, low=-bound, high=bound, dtype=dtypes.float32)


def _init_linear(in_dim: int, out_dim: int, bias: bool = True, scale: float = 1.0) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    if scale != 1.0:
        layer.weight = layer.weight * scale
        if bias and layer.bias is not None:
            layer.bias = Tensor.zeros(out_dim, dtype=dtypes.float32)
    return layer


def _is_trainable(t: Tensor) -> bool:
    return getattr(t, "requires_grad", True) is not False


def _trainable_params(obj: Any) -> List[Tensor]:
    return [p for p in get_parameters(obj) if _is_trainable(p)]


def _count_trainable(obj: Any) -> int:
    return sum(p.numel() for p in _trainable_params(obj))


def _compute_input_stats(x: Tensor) -> Tensor:
    """Zero-parameter stateless glyph ink & edge-energy degradation summary (B, 5)."""
    m = x[:, 0:1, :, :]
    m_mean = m.mean(axis=(2, 3))
    m_var = (m - m_mean.reshape(x.shape[0], 1, 1, 1)).square().mean(axis=(2, 3))
    m_std = (m_var + 1e-6).sqrt()
    m_abs = m.abs().mean(axis=(2, 3))
    s_mean = x[:, 1:2, :, :].mean(axis=(2, 3)) if x.shape[1] > 1 else m_mean
    # Anisotropic gradient energy (sensitive to blur/erosion vs crisp stroke edges)
    dx = (m[:, :, :, 1:] - m[:, :, :, :-1]).square().mean(axis=(2, 3))
    dy = (m[:, :, 1:, :] - m[:, :, :-1, :]).square().mean(axis=(2, 3))
    edge_e = (dx + dy + 1e-6).sqrt()
    return m_mean.cat(m_std, m_abs, s_mean, edge_e, dim=1)


# ---------------------------------------------------------------------------
# Building Blocks: Stateless Norm, Anisotropic Stem & DEQ Equilibrium Solver
# ---------------------------------------------------------------------------
class LayerNormLast:
    """Stateless LayerNorm over the last dimension (supports (B, D) and (B, P, D))."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = Tensor.ones(dim, dtype=dtypes.float32)
        self.bias = Tensor.zeros(dim, dtype=dtypes.float32)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


class AnisoLocalMixBlock:
    """Lightweight anisotropic stroke mixer (3x3 + 1x7 + 7x1 DW convs + inverted MLP)."""

    def __init__(self, dim: int, expand: int = 2):
        self.dw3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        s = self.dw3(x) + self.dw_h(x) + self.dw_v(x)
        y = self.pw2(self.pw1(self.norm(s)).gelu())
        return r + y


class DEQGlyphStem:
    """Stride-1 3x3 glyph stem preserving 1px strokes down to 16x16 and 8x8 grids."""

    def __init__(self, in_ch: int = 6, dims: Tuple[int, int, int] = (48, 96, 192)):
        d0, d1, d2 = dims
        self.stem_c1 = nn.Conv2d(in_ch, d0, kernel_size=3, stride=1, padding=1)
        self.stem_n1 = LayerNorm2d(d0)
        self.stem_c2 = nn.Conv2d(d0, d0, kernel_size=3, stride=2, padding=1)
        self.stem_n2 = LayerNorm2d(d0)

        self.down1_dw = nn.Conv2d(d0, d0, kernel_size=3, stride=2, padding=1, groups=d0)
        self.down1_pw = nn.Conv2d(d0, d1, kernel_size=1)
        self.down1_n = LayerNorm2d(d1)
        self.stage1 = AnisoLocalMixBlock(d1, expand=2)

        self.down2_c = nn.Conv2d(d1, d2, kernel_size=3, stride=2, padding=1)
        self.down2_n = LayerNorm2d(d2)

    def to_16(self, x: Tensor) -> Tensor:
        h = self.stem_n1(self.stem_c1(x)).gelu()  # H
        h = self.stem_n2(self.stem_c2(h)).gelu()  # H/2
        h = self.down1_n(self.down1_pw(self.down1_dw(h))).gelu()  # H/4 (16x16 for 64x64)
        return self.stage1(h)

    def to_8(self, h16: Tensor) -> Tensor:
        return self.down2_n(self.down2_c(h16)).gelu()  # H/8 (8x8 for 64x64)


class DEQBlock:
    """Strictly contractive Implicit Deep-Equilibrium Spatial Feature Solver.

    Solves h* = f_theta(h*, x_inj) where:
        m  = 0.35 * DW3_sn(h) + 0.25 * DW1x7_sn(h) + 0.25 * DW7x1_sn(h) + 0.15 * GlobalAvg(h)
        u  = PW2_sn(silu_lip(PW1_sn(m) + inj_mid(x_inj)))
        f(h, x_inj) = proj_in(x_inj) + rho * (sigmoid(gate_proj(x_inj)) * u)

    Contractivity proof (global, for all h, x_inj, and training steps):
        ||d m / d h||_2 <= 0.35 + 0.25 + 0.25 + 0.15 = 1.0
        ||PW1_sn||_2 <= 1.0,  ||silu_lip'||_inf <= 1.0,  ||PW2_sn||_2 <= 1.0
        ||sigmoid(gate_proj(x_inj))||_inf < 1.0,  d gate / d h = 0
        0 < rho = contraction_max * sigmoid(raw_rho) < contraction_max < 1.0
      => ||d f(h, x_inj) / d h||_2 <= contraction_max < 1.0 strictly!

    Under damped fixed-point updates h_{k+1} = (1 - beta) h_k + beta f(h_k):
        ||f(h_{k+1}) - h_{k+1}||_2 <= (1 - beta * (1 - rho)) ||f(h_k) - h_k||_2
    which guarantees strictly monotonically decreasing residual across every iteration!

    Backward pass uses 1-step Jacobian-Free Backprop (grad_steps=1, phantom_gamma=1.0)
    or k-step Phantom Gradient (constant O(grad_steps) memory regardless of deq_iters).
    """

    def __init__(
        self,
        dim: int,
        expand: int = 3,
        contraction_max: float = 0.80,
        damping: float = 0.85,
        default_iters: int = 6,
        solver: str = "damped",
        grad_steps: int = 1,
        phantom_gamma: float = 1.0,
        sn_iters: int = 5,
        sn_margin: float = 1.08,
    ):
        if not (0.0 < contraction_max < 1.0):
            raise ValueError(f"contraction_max must be in (0, 1), got {contraction_max}")
        if not (0.0 < damping <= 1.0):
            raise ValueError(f"damping must be in (0, 1], got {damping}")
        if solver not in ("damped", "anderson2"):
            raise ValueError(f"solver must be 'damped' or 'anderson2', got {solver!r}")
        if grad_steps < 1:
            raise ValueError(f"grad_steps must be >= 1, got {grad_steps}")

        mid = dim * expand
        self.dim = dim
        self.mid = mid
        self.contraction_max = contraction_max
        self.damping = damping
        self.default_iters = default_iters
        self.solver = solver
        self.grad_steps = grad_steps
        self.phantom_gamma = phantom_gamma
        self.sn_iters = sn_iters
        self.sn_margin = sn_margin

        # Input injection pathway (evaluated once outside the fixed-point loop)
        self.proj_in = nn.Conv2d(dim, dim, kernel_size=1)
        self.inj_mid = nn.Conv2d(dim, mid, kernel_size=1)
        self.gate_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.gate_proj.bias = Tensor.full((dim,), 0.5, dtype=dtypes.float32)

        # Weight-tied multi-scale depthwise spatial mixing kernels (spectral-bounded via L1)
        self.dw3_w = _init_conv_weight(dim, 1, 3, 3, scale=1.0)
        self.dw3_b = Tensor.zeros(dim, dtype=dtypes.float32)
        self.dw_h_w = _init_conv_weight(dim, 1, 1, 7, scale=1.0)
        self.dw_h_b = Tensor.zeros(dim, dtype=dtypes.float32)
        self.dw_v_w = _init_conv_weight(dim, 1, 7, 1, scale=1.0)
        self.dw_v_b = Tensor.zeros(dim, dtype=dtypes.float32)

        # Weight-tied 1x1 channel MLP (spectral-bounded via power iteration)
        self.pw1_w = Tensor.uniform(mid, dim, low=-1.0 / math.sqrt(dim), high=1.0 / math.sqrt(dim), dtype=dtypes.float32)
        self.pw1_b = Tensor.zeros(mid, dtype=dtypes.float32)
        self.pw2_w = Tensor.uniform(dim, mid, low=-1.0 / math.sqrt(mid), high=1.0 / math.sqrt(mid), dtype=dtypes.float32)
        self.pw2_b = Tensor.zeros(dim, dtype=dtypes.float32)

        # Deterministic power-iteration seed vectors (non-trainable buffers)
        self._u_pw1 = _make_det_unit_vec(mid, phase=0.37)
        self._u_pw2 = _make_det_unit_vec(dim, phase=1.91)

        # Learnable per-channel contraction factor rho = contraction_max * sigmoid(raw_rho)
        self.raw_rho = Tensor.full((1, dim, 1, 1), 0.5, dtype=dtypes.float32)

    def _effective_weights(self) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dw3_sn = _dwconv_spectral_norm(self.dw3_w)
        dw_h_sn = _dwconv_spectral_norm(self.dw_h_w)
        dw_v_sn = _dwconv_spectral_norm(self.dw_v_w)
        pw1_sn = _spectral_norm_matrix(self.pw1_w, self._u_pw1, n_iters=self.sn_iters, margin=self.sn_margin)
        pw2_sn = _spectral_norm_matrix(self.pw2_w, self._u_pw2, n_iters=self.sn_iters, margin=self.sn_margin)
        rho = self.raw_rho.sigmoid() * self.contraction_max
        return dw3_sn, dw_h_sn, dw_v_sn, pw1_sn, pw2_sn, rho

    def _apply_f(
        self,
        h: Tensor,
        x_base: Tensor,
        x_bias: Tensor,
        x_g: Tensor,
        dw3_w: Tensor,
        dw3_b: Tensor,
        dw_h_w: Tensor,
        dw_h_b: Tensor,
        dw_v_w: Tensor,
        dw_v_b: Tensor,
        pw1_w: Tensor,
        pw1_b: Tensor,
        pw2_w: Tensor,
        pw2_b: Tensor,
        rho: Tensor,
    ) -> Tensor:
        s3 = h.conv2d(dw3_w, dw3_b, padding=1, groups=self.dim)
        sh = h.conv2d(dw_h_w, dw_h_b, padding=(0, 3), groups=self.dim)
        sv = h.conv2d(dw_v_w, dw_v_b, padding=(3, 0), groups=self.dim)
        sg = h.mean(axis=(2, 3), keepdim=True)
        m = 0.35 * s3 + 0.25 * sh + 0.25 * sv + 0.15 * sg

        a = m.conv2d(pw1_w.reshape(self.mid, self.dim, 1, 1), pw1_b) + x_bias
        a = _silu_lip(a)
        u = a.conv2d(pw2_w.reshape(self.dim, self.mid, 1, 1), pw2_b)
        return x_base + rho * (x_g * u)

    @staticmethod
    def _rms_residual(f_h: Tensor, h: Tensor) -> Tensor:
        return ((f_h - h).square().mean(axis=(1, 2, 3)) + 1e-12).sqrt()

    def __call__(
        self,
        x_inj: Tensor,
        deq_iters: Optional[int] = None,
        solver: Optional[str] = None,
        grad_steps: Optional[int] = None,
        return_history: bool = False,
    ) -> Tuple[Tensor, Tensor, List[Tensor]]:
        n_iters = self.default_iters if deq_iters is None else deq_iters
        if n_iters < 0:
            raise ValueError(f"deq_iters must be >= 0, got {n_iters}")
        use_solver = self.solver if solver is None else solver
        if use_solver not in ("damped", "anderson2"):
            raise ValueError(f"solver must be 'damped' or 'anderson2', got {use_solver!r}")
        g_steps = self.grad_steps if grad_steps is None else grad_steps
        if g_steps < 1:
            raise ValueError(f"grad_steps must be >= 1, got {g_steps}")

        # Precompute injection features and spectral-normalized weights once
        x_base = self.proj_in(x_inj)
        x_bias = self.inj_mid(x_inj)
        x_g = self.gate_proj(x_inj).sigmoid()
        dw3_sn, dw_h_sn, dw_v_sn, pw1_sn, pw2_sn, rho = self._effective_weights()

        # Detached copies for zero-unroll forward fixed-point solve
        xb_d = x_base.detach()
        xbi_d = x_bias.detach()
        xg_d = x_g.detach()
        dw3_d, dw3_bd = dw3_sn.detach(), self.dw3_b.detach()
        dwh_d, dwh_bd = dw_h_sn.detach(), self.dw_h_b.detach()
        dwv_d, dwv_bd = dw_v_sn.detach(), self.dw_v_b.detach()
        pw1_d, pw1_bd = pw1_sn.detach(), self.pw1_b.detach()
        pw2_d, pw2_bd = pw2_sn.detach(), self.pw2_b.detach()
        rho_d = rho.detach()

        def _f_det(h_in: Tensor) -> Tensor:
            return self._apply_f(
                h_in, xb_d, xbi_d, xg_d,
                dw3_d, dw3_bd, dwh_d, dwh_bd, dwv_d, dwv_bd,
                pw1_d, pw1_bd, pw2_d, pw2_bd, rho_d,
            )

        beta = self.damping
        history: List[Tensor] = []
        h_curr = xb_d.contiguous()

        if n_iters > 0:
            if use_solver == "damped":
                for _ in range(n_iters):
                    f_k = _f_det(h_curr)
                    if return_history:
                        history.append(self._rms_residual(f_k, h_curr).detach())
                    h_curr = ((1.0 - beta) * h_curr + beta * f_k).detach().contiguous()
            else:
                # Closed-form 2-iterate Anderson acceleration (per-sample adaptive mixing)
                f_prev = _f_det(h_curr)
                g_prev = (f_prev - h_curr).detach()
                if return_history:
                    history.append(self._rms_residual(f_prev, h_curr).detach())
                h_prev = h_curr
                h_curr = ((1.0 - beta) * h_prev + beta * f_prev).detach().contiguous()

                for _ in range(1, n_iters):
                    f_curr = _f_det(h_curr)
                    g_curr = (f_curr - h_curr).detach()
                    if return_history:
                        history.append(self._rms_residual(f_curr, h_curr).detach())
                    dg = g_curr - g_prev
                    num = (g_curr * dg).sum(axis=(1, 2, 3), keepdim=True)
                    den = dg.square().sum(axis=(1, 2, 3), keepdim=True) + 1e-6
                    alpha = (num / den).clamp(0.0, 0.85)
                    h_bar = (1.0 - alpha) * h_curr + alpha * h_prev
                    f_bar = (1.0 - alpha) * f_curr + alpha * f_prev
                    h_next = ((1.0 - beta) * h_bar + beta * f_bar).detach().contiguous()
                    h_prev, g_prev = h_curr, g_curr
                    h_curr = h_next

        h_star_det = h_curr.detach()

        # 1-step JFB or k-step Phantom Gradient attachment (O(grad_steps) backward memory)
        def _f_grad(h_in: Tensor) -> Tensor:
            return self._apply_f(
                h_in, x_base, x_bias, x_g,
                dw3_sn, self.dw3_b, dw_h_sn, self.dw_h_b, dw_v_sn, self.dw_v_b,
                pw1_sn, self.pw1_b, pw2_sn, self.pw2_b, rho,
            )

        f_first = _f_grad(h_star_det)
        res_final = self._rms_residual(f_first.detach(), h_star_det)
        history.append(res_final)

        if g_steps == 1 and self.phantom_gamma == 1.0:
            h_out = f_first
        else:
            gam = self.phantom_gamma
            h_p = (1.0 - gam) * h_star_det + gam * f_first
            for _ in range(g_steps - 1):
                f_p = _f_grad(h_p)
                h_p = (1.0 - gam) * h_p + gam * f_p
            h_out = h_p

        return h_out, res_final, history


# ---------------------------------------------------------------------------
# Rectified-Flow Latent Canonicalizer
# ---------------------------------------------------------------------------
class _AdaLNFlowBlock:
    """AdaLN-modulated residual MLP block conditioned on (time, epigraphic context)."""

    def __init__(self, hidden_dim: int, mod_dim: int):
        self.norm = LayerNormLast(hidden_dim)
        self.ada_proj = _init_linear(mod_dim, hidden_dim * 3, bias=True, scale=0.5)
        self.fc1 = _init_linear(hidden_dim, hidden_dim, bias=True)
        self.fc2 = _init_linear(hidden_dim, hidden_dim, bias=True)

    def __call__(self, h: Tensor, mod: Tensor) -> Tensor:
        # mod: (B, mod_dim) or (B, 1, mod_dim)
        s_s_g = self.ada_proj(mod.silu())
        d = h.shape[-1]
        shift = s_s_g[..., :d]
        scale = s_s_g[..., d : 2 * d]
        gate = s_s_g[..., 2 * d :].tanh()
        y = self.norm(h) * (1.0 + scale) + shift
        y = self.fc2(self.fc1(y).silu())
        return h + gate * y


class LatentRectifiedFlow:
    """Time-conditioned weight-tied velocity field for straight-line Flow Matching.

    Interpolation convention:
        u_t = (1 - t) * u_clean + t * u_deg      (t=0: clean canonical, t=1: degraded)
        v*  = u_clean - u_deg                    (points from degraded -> clean)

    Inference integrates backward in t (from t=1.0 -> t=0.0) in K=1..4 Euler/Heun steps.
    Supports both 2D glyph embeddings (B, D) and 3D pooled token maps (B, P, D).
    """

    def __init__(
        self,
        dim: int = 128,
        cond_dim: int = 64,
        hidden_dim: int = 192,
        n_blocks: int = 2,
        time_freqs: int = 16,
        out_init_scale: float = 0.05,
        default_steps: int = 2,
        default_method: str = "heun",
    ):
        if default_method not in ("euler", "heun"):
            raise ValueError(f"default_method must be 'euler' or 'heun', got {default_method!r}")
        self.dim = dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.time_freqs = time_freqs
        self.default_steps = default_steps
        self.default_method = default_method

        # Deterministic log-spaced sinusoidal frequencies for scalar t in [0, 1]
        freq_vals = [
            2.0 * math.pi * math.exp((i / max(1, time_freqs - 1)) * math.log(16.0))
            for i in range(time_freqs)
        ]
        self._freqs = Tensor(freq_vals, dtype=dtypes.float32).reshape(1, time_freqs)
        self._freqs.requires_grad = False

        mod_dim = min(128, hidden_dim)
        self.t_fc1 = _init_linear(time_freqs * 2, mod_dim, bias=True)
        self.t_fc2 = _init_linear(mod_dim, mod_dim, bias=True)
        self.cond_proj = _init_linear(cond_dim, mod_dim, bias=True) if cond_dim > 0 else None

        self.in_proj = _init_linear(dim, hidden_dim, bias=True)
        self.blocks = [_AdaLNFlowBlock(hidden_dim, mod_dim) for _ in range(n_blocks)]
        self.out_norm = LayerNormLast(hidden_dim)
        # Small output init keeps step-0 displacement tiny so BNNeck1d isotropy is preserved
        # while maintaining non-zero gradients into every upstream block on step 1.
        self.out_proj = _init_linear(hidden_dim, dim, bias=True, scale=out_init_scale)

    def _prepare_t(self, t: Union[float, int, Tensor], batch_size: int) -> Tensor:
        if isinstance(t, (int, float)):
            return Tensor.full((batch_size, 1), float(t), dtype=dtypes.float32)
        if t.ndim == 0:
            return t.reshape(1, 1).expand(batch_size, 1)
        if t.ndim == 1:
            return t.reshape(batch_size, 1)
        return t.reshape(batch_size, 1)

    def _time_embed(self, t_col: Tensor) -> Tensor:
        ang = t_col * self._freqs
        emb = ang.sin().cat(ang.cos(), dim=-1)
        return self.t_fc2(self.t_fc1(emb).silu())

    def velocity(
        self,
        u_t: Tensor,
        t: Union[float, int, Tensor],
        cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict canonicalizing velocity v_theta(u_t, t, cond) pointing toward u_clean."""
        B = u_t.shape[0]
        t_col = self._prepare_t(t, B)
        mod = self._time_embed(t_col)
        if self.cond_proj is not None and cond is not None:
            mod = mod + self.cond_proj(cond)
        if u_t.ndim == 3:
            mod = mod.reshape(B, 1, -1)

        h = self.in_proj(u_t)
        for blk in self.blocks:
            h = blk(h, mod)
        return self.out_proj(self.out_norm(h))

    def canonicalize(
        self,
        u_0: Tensor,
        cond: Optional[Tensor] = None,
        steps: Optional[int] = None,
        method: Optional[str] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Transport degraded latent u_0 from t=1.0 toward clean canonical manifold t=0.0.

        Returns:
            u_canon: canonicalized latent of same shape as u_0
            disp:    per-sample L2 trajectory displacement ||u_canon - u_0||_2 (shape (B,))
        """
        n_steps = self.default_steps if steps is None else steps
        if n_steps < 0:
            raise ValueError(f"flow steps must be >= 0, got {n_steps}")
        use_method = self.default_method if method is None else method
        if use_method not in ("euler", "heun"):
            raise ValueError(f"flow method must be 'euler' or 'heun', got {use_method!r}")

        if n_steps == 0:
            return u_0, Tensor.zeros(u_0.shape[0], dtype=dtypes.float32)

        dt = 1.0 / float(n_steps)
        u = u_0
        for k in range(n_steps):
            t_cur = 1.0 - k * dt
            if use_method == "euler":
                v = self.velocity(u, t_cur, cond)
                u = u + dt * v
            else:
                t_next = max(0.0, t_cur - dt)
                v1 = self.velocity(u, t_cur, cond)
                u_pred = u + dt * v1
                v2 = self.velocity(u_pred, t_next, cond)
                u = u + (0.5 * dt) * (v1 + v2)

        diff = u - u_0
        sum_axes = tuple(range(1, diff.ndim))
        disp = (diff.square().sum(axis=sum_axes) + 1e-12).sqrt()
        return u, disp

    def flow_matching_loss(
        self,
        u_clean: Tensor,
        u_deg: Tensor,
        cond: Optional[Tensor] = None,
        t: Optional[Tensor] = None,
        detach_targets: bool = True,
    ) -> Tensor:
        """Straight-line Rectified Flow Matching MSE loss: E[||v_theta(u_t, t, cond) - (u_clean - u_deg)||^2]."""
        uc = u_clean.detach() if detach_targets else u_clean
        ud = u_deg.detach() if detach_targets else u_deg
        B = uc.shape[0]
        if t is None:
            t_col = Tensor.rand(B, 1, dtype=dtypes.float32)
        else:
            t_col = self._prepare_t(t, B)

        t_bcast = t_col.reshape(B, 1, 1) if uc.ndim == 3 else t_col
        u_t = (1.0 - t_bcast) * uc + t_bcast * ud
        v_target = uc - ud
        v_pred = self.velocity(u_t, t_col, cond)
        return (v_pred - v_target).square().mean()


# ---------------------------------------------------------------------------
# Signed-GeM Spatial Pyramid Neck + Native BNNeck1d
# ---------------------------------------------------------------------------
class _SignedPyramidNeck:
    """Spatial pooling (1x1 + 2x2 [+ 1x3 + 3x1]) with Signed GeM -> Linear -> BNNeck1d."""

    def __init__(self, in_dim: int, emb_dim: int = 128, pool_mode: str = "pyramid_gem", gem_p: float = 3.0):
        if pool_mode not in ("quad_gem", "pyramid_gem"):
            raise ValueError(f"pool_mode must be 'quad_gem' or 'pyramid_gem', got {pool_mode!r}")
        self.pool_mode = pool_mode
        self.gem_p = gem_p
        n_regions = 5 if pool_mode == "quad_gem" else 11
        self.fc = nn.Linear(in_dim * n_regions * 2, emb_dim, bias=False)
        self.bn = BNNeck1d(emb_dim)

    def __call__(self, feat: Tensor, training: bool = True) -> Tensor:
        h, w = feat.shape[2], feat.shape[3]
        hm, wm = h // 2, w // 2
        regions = [
            feat,
            feat[:, :, :hm, :wm],
            feat[:, :, :hm, wm:],
            feat[:, :, hm:, :wm],
            feat[:, :, hm:, wm:],
        ]
        if self.pool_mode == "pyramid_gem":
            for y0, y1 in _split_thirds(h):
                regions.append(feat[:, :, y0:y1, :])
            for x0, x1 in _split_thirds(w):
                regions.append(feat[:, :, :, x0:x1])

        pooled: List[Tensor] = []
        for r in regions:
            pooled.append(r.mean(axis=(2, 3)))
            pooled.append(_signed_gem_pool2d(r, p=self.gem_p))
        cat = pooled[0].cat(*pooled[1:], dim=1)
        return self.bn(self.fc(cat), training=training)


# ---------------------------------------------------------------------------
# Full Model: EpiDEQFlow
# ---------------------------------------------------------------------------
class EpiDEQFlow:
    """EpiDEQFlow: Implicit Deep-Equilibrium Encoder + Rectified-Flow Latent Canonicalizer.

    Default config (`in_ch=6, img_size=64, dims=(48, 96, 192), emb_dim=128`) is ~1.68M params
    (strictly < 2.0M) with native `BNNeck1d(128)` before `l2_norm` and calibrated ambiguity output.
    """

    def __init__(
        self,
        in_ch: int = 6,
        img_size: int = 64,
        dims: Tuple[int, int, int] = (48, 96, 192),
        emb_dim: int = 128,
        pool_mode: str = "pyramid_gem",
        use_deq16: bool = True,
        deq16_iters: int = 3,
        deq_iters: int = 6,
        deq_expand: int = 3,
        deq_solver: str = "damped",
        deq_grad_steps: int = 1,
        deq_phantom_gamma: float = 1.0,
        contraction_max: float = 0.80,
        damping: float = 0.85,
        cond_dim: int = 64,
        flow_hidden: int = 192,
        flow_blocks: int = 2,
        flow_steps: int = 2,
        flow_method: str = "heun",
        flow_out_scale: float = 0.05,
    ):
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        self.in_ch = in_ch
        self.img_size = img_size
        self.dims = dims
        self.emb_dim = emb_dim
        self.pool_mode = pool_mode
        self.use_deq16 = use_deq16
        self.deq16_iters = deq16_iters
        self.deq_iters = deq_iters
        self.flow_steps = flow_steps
        self.flow_method = flow_method

        # 1. Stride-1 anisotropic glyph stem -> 16x16 and 8x8 maps
        self.stem = DEQGlyphStem(in_ch=in_ch, dims=dims)

        # 2. Implicit Deep-Equilibrium Feature Solvers (16x16 fine + 8x8 holistic)
        self.deq16 = (
            DEQBlock(
                dim=dims[1],
                expand=2,
                contraction_max=contraction_max,
                damping=damping,
                default_iters=deq16_iters,
                solver=deq_solver,
                grad_steps=deq_grad_steps,
                phantom_gamma=deq_phantom_gamma,
            )
            if use_deq16
            else None
        )
        self.deq8 = DEQBlock(
            dim=dims[2],
            expand=deq_expand,
            contraction_max=contraction_max,
            damping=damping,
            default_iters=deq_iters,
            solver=deq_solver,
            grad_steps=deq_grad_steps,
            phantom_gamma=deq_phantom_gamma,
        )
        self.final_norm = LayerNorm2d(dims[2])

        # 3. Signed-GeM spatial pyramid neck + native BNNeck1d before l2_norm
        self.neck = _SignedPyramidNeck(in_dim=dims[2], emb_dim=emb_dim, pool_mode=pool_mode)

        # 4. Epigraphic context projector for Rectified Flow conditioning
        #    [avg(feat8), avg(|feat8 - x_inj8|), input_stats(5), log1p(res8), log1p(res16)]
        self.cond_in_dim = dims[2] * 2 + 7
        self.cond_proj = _init_linear(self.cond_in_dim, cond_dim, bias=True)

        # 5. Rectified-Flow Latent Canonicalizer operating in BNNeck1d Euclidean space
        self.flow = LatentRectifiedFlow(
            dim=emb_dim,
            cond_dim=cond_dim,
            hidden_dim=flow_hidden,
            n_blocks=flow_blocks,
            out_init_scale=flow_out_scale,
            default_steps=flow_steps,
            default_method=flow_method,
        )

        # 6. Calibrated Epigraphic Ambiguity / Degradation Score Head
        #    Takes [deq8_res, deq16_res, flow_disp, input_stats(5)] -> ambiguity logit
        self.amb_fc1 = _init_linear(8, 16, bias=True)
        self.amb_fc2 = _init_linear(16, 1, bias=True)

    def __call__(
        self,
        x: Tensor,
        training: bool = False,
        deq_iters: Optional[int] = None,
        deq16_iters: Optional[int] = None,
        flow_steps: Optional[int] = None,
        solver: Optional[str] = None,
        flow_method: Optional[str] = None,
        return_history: bool = False,
    ) -> Dict[str, Any]:
        # Stage 1: Stride-1 anisotropic stem -> 16x16
        h16 = self.stem.to_16(x)
        if self.deq16 is not None:
            d16_it = self.deq16_iters if deq16_iters is None else deq16_iters
            h16, res16, _ = self.deq16(h16, deq_iters=d16_it, solver=solver, return_history=False)
        else:
            res16 = Tensor.zeros(x.shape[0], dtype=dtypes.float32)

        # Stage 2: Downsample -> 8x8 + primary Deep-Equilibrium Feature Solver
        x_inj8 = self.stem.to_8(h16)
        h8_star, res8, res8_hist = self.deq8(
            x_inj8,
            deq_iters=deq_iters,
            solver=solver,
            return_history=return_history,
        )
        feat8 = self.final_norm(h8_star)

        # Stage 3: Spatial Pyramid Signed-GeM + native BNNeck1d (prevents cone collapse!)
        u_bn = self.neck(feat8, training=training)
        pre_flow_emb = l2_norm(u_bn)

        # Stage 4: Context conditioning + Rectified-Flow Latent Canonicalization
        in_stats = _compute_input_stats(x)
        feat_avg = feat8.mean(axis=(2, 3))
        delta_avg = (h8_star - x_inj8).abs().mean(axis=(2, 3))
        res_feats = (res8.reshape(-1, 1) + 1.0).log().cat((res16.reshape(-1, 1) + 1.0).log(), dim=1)
        cond_raw = feat_avg.cat(delta_avg, in_stats, res_feats, dim=1)
        cond = self.cond_proj(cond_raw).silu()

        f_steps = self.flow_steps if flow_steps is None else flow_steps
        u_canon, flow_disp = self.flow.canonicalize(
            u_bn,
            cond=cond,
            steps=f_steps,
            method=flow_method,
        )
        global_emb = l2_norm(u_canon)

        # Stage 5: Calibrated Epigraphic Ambiguity / Degradation Score
        amb_in = res8.reshape(-1, 1).cat(res16.reshape(-1, 1), flow_disp.reshape(-1, 1), in_stats, dim=1)
        amb_logit = self.amb_fc2(self.amb_fc1(amb_in).silu()).reshape(-1)
        amb_score = amb_logit.sigmoid()

        return {
            "global_emb": global_emb,
            "pre_flow_emb": pre_flow_emb,
            "u_bn": u_bn,
            "u_canon": u_canon,
            "cond": cond,
            "feat8": feat8,
            "deq_residual": res8,
            "deq16_residual": res16,
            "deq_residuals": res8_hist,
            "flow_disp": flow_disp,
            "ambiguity_logit": amb_logit,
            "ambiguity_score": amb_score,
        }

    def bn_updates(self) -> List[Tensor]:
        return self.neck.bn._pending_updates

    def trainable_parameters(self) -> List[Tensor]:
        return _trainable_params(self)

    def param_count(self) -> int:
        return sum(p.numel() for p in get_parameters(self))

    def param_breakdown(self) -> Dict[str, int]:
        bd = {
            "stem": _count_trainable(self.stem),
            "deq16": _count_trainable(self.deq16) if self.deq16 is not None else 0,
            "deq8": _count_trainable(self.deq8),
            "final_norm": _count_trainable(self.final_norm),
            "pyramid_neck": _count_trainable(self.neck.fc),
            "bn_neck": _count_trainable(self.neck.bn.weight) + _count_trainable(self.neck.bn.bias),
            "cond_proj": _count_trainable(self.cond_proj),
            "rectified_flow": _count_trainable(self.flow),
            "ambiguity_head": _count_trainable(self.amb_fc1) + _count_trainable(self.amb_fc2),
        }
        bd["trainable_total"] = sum(bd.values())
        bd["total"] = self.param_count()
        return bd


def compute_deq_flow_loss(
    model: EpiDEQFlow,
    out_deg: Dict[str, Any],
    out_clean: Optional[Dict[str, Any]] = None,
    u_clean: Optional[Tensor] = None,
    is_degraded: Optional[Tensor] = None,
    w_flow: float = 1.0,
    w_res: float = 0.05,
    w_amb: float = 0.10,
    t: Optional[Tensor] = None,
    detach_targets: bool = True,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Auxiliary losses for EpiDEQFlow: Rectified Flow Matching + DEQ residual + ambiguity BCE."""
    total = Tensor(0.0, dtype=dtypes.float32)
    parts: Dict[str, Tensor] = {}

    if w_flow > 0.0 and (out_clean is not None or u_clean is not None):
        uc = u_clean if u_clean is not None else out_clean["u_bn"]
        l_flow = model.flow.flow_matching_loss(
            u_clean=uc,
            u_deg=out_deg["u_bn"],
            cond=out_deg["cond"],
            t=t,
            detach_targets=detach_targets,
        )
        total = total + w_flow * l_flow
        parts["flow_fm"] = l_flow

    if w_res > 0.0:
        l_res = out_deg["deq_residual"].mean() + 0.5 * out_deg["deq16_residual"].mean()
        total = total + w_res * l_res
        parts["deq_res"] = l_res

    if w_amb > 0.0 and is_degraded is not None:
        logits = out_deg["ambiguity_logit"]
        tgt = is_degraded.cast(dtypes.float32).reshape(-1)
        # Numerically stable BCE with logits
        l_amb = (logits.maximum(0.0) - logits * tgt + (1.0 + (-logits.abs()).exp()).log()).mean()
        total = total + w_amb * l_amb
        parts["ambiguity_bce"] = l_amb

    parts["aux_total"] = total
    return total, parts
