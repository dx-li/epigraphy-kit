"""EpiTopoGNN: Hybrid CNN + Differentiable Skeleton-Topology Graph Neural Network.

Creative Thesis
---------------
A clean woodblock seal glyph (CB600) and a degraded bronze rubbing (PD300) differ
dramatically in stroke thickness, ink bleed, missing fragments, and nonlinear
elastic warp, **yet share the exact same underlying stroke topology graph**:
endpoints (deg=1), junctions (deg>=3), high-curvature bends, and topological
cycles (Betti numbers beta_0 / beta_1).

Pure CNNs bind local features to rigid pixel neighborhoods that drift under
elastic warps and stroke-width shifts. ``EpiTopoGNN`` lifts a high-resolution
CNN feature map directly into a canonical **N-node differentiable stroke graph**
anchored by skeleton/junction topology priors, then propagates messages across
all node pairs using **translation-invariant relative geometry**
``(dx, dy, dist, cos theta, sin theta, log(1 + dist))`` as additive attention
biases.

Architecture (tinygrad 0.14+, <1.1M params default, strictly <3M)
-----------------------------------------------------------------
1. ``HighResCNNStem``: Stride-1 residual CNN preserving 1-px skeleton fidelity,
   producing a high-res feature map ``(B, C, H_f, W_f)`` and max-pooled topology
   prior ``(B, 1, H_f, W_f)``.
2. ``SoftStrokeGraph``: Differentiable soft spatial attention extracting ``N``
   canonical stroke nodes ``(B, N, D)`` and continuous normalized coordinates
   ``(B, N, 2)`` weighted by learned salience logits + skeleton/junction map.
3. ``TopoMPNN`` (2-3 layers): Edge-biased Graph Transformer whose multi-head
   attention is biased by pairwise relative geometry ``(dx, dy, dist, angle)``,
   making message passing exactly translation-invariant and elastic-warp tolerant.
4. Dual Output + Differentiable Matchers:
   - Global L2-normalized ``128-d`` embedding (attention-pooled graph + CNN residual).
   - Node descriptors ``(B, N, 64)`` (L2-normalized) for Stage-2 structural reranking.
   - Differentiable ``sinkhorn_node_match_score`` (log-domain OT) and
     ``soft_chamfer_match_score`` (symmetric LogSumExp MaxSim), plus NumPy
     Stage-2 reranking helpers.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _l2_normalize(x: Tensor, axis: int = -1, eps: float = 1e-6) -> Tensor:
    denom = (x.square().sum(axis=axis, keepdim=True) + eps).sqrt()
    return x / denom


def _group_count(ch: int, target: int = 8) -> int:
    for g in (target, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


def _count_params(module: object) -> int:
    return int(sum(int(p.numel()) for p in get_parameters(module)))


def _make_norm_grid(height: int, width: int, device: Optional[str] = None) -> Tuple[Tensor, Tensor]:
    """Return fixed normalized (x, y) coordinate grids flattened to (1, 1, H*W)."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    gx = Tensor(xx.reshape(1, 1, height * width), device=device, dtype=dtypes.float32)
    gy = Tensor(yy.reshape(1, 1, height * width), device=device, dtype=dtypes.float32)
    return gx, gy


def compute_relative_edge_features(coords: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute strictly translation-invariant pairwise edge features.

    Args:
        coords: ``(B, N, 2)`` tensor of ``(x, y)`` node coordinates.

    Returns:
        ``(B, N, N, 6)`` tensor with channels:
        ``[dx, dy, dist, cos_theta, sin_theta, log1p(dist)]``.
    """
    # Pairwise displacement vector from node i -> node j
    xi = coords[:, :, None, 0]  # (B, N, 1)
    yi = coords[:, :, None, 1]
    xj = coords[:, None, :, 0]  # (B, 1, N)
    yj = coords[:, None, :, 1]

    dx = xj - xi
    dy = yj - yi
    dist = (dx.square() + dy.square() + eps).sqrt()
    inv_dist = 1.0 / (dist + eps)
    cos_t = dx * inv_dist
    sin_t = dy * inv_dist
    log_d = (1.0 + dist).log()

    return Tensor.stack(dx, dy, dist, cos_t, sin_t, log_d, dim=-1)


def derive_topo_prior(x: Tensor, topo_map: Optional[Tensor] = None) -> Tensor:
    """Extract or derive a ``(B, 1, H, W)`` skeleton/junction topology heatmap.

    Priority:
      1. Explicit ``topo_map`` if provided.
      2. Channel 5 (``skel_topo``) if input has >= 6 channels.
      3. Zero-parameter soft skeleton contrast/degree proxy from channel 1
         (``soft_skel``) if input has >= 2 channels, else channel 0.
    """
    if topo_map is not None:
        return topo_map.clamp(0.0, 1.0)
    in_ch = int(x.shape[1])
    if in_ch >= 6:
        return x[:, 5:6, :, :].clamp(0.0, 1.0)
    src = x[:, 1:2, :, :] if in_ch >= 2 else x[:, 0:1, :, :]
    src = src.clamp(0.0, 1.0)
    # Soft local degree response highlights endpoints & junctions without losing continuity
    nbr_avg = src.avg_pool2d(kernel_size=3, stride=1, padding=1)
    # Junctions have high mass; endpoints have strong local peak-to-mean contrast
    contrast = (src - nbr_avg).relu()
    return (0.6 * src + 0.8 * contrast + 0.3 * nbr_avg).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. Compact High-Resolution CNN Stem
# ---------------------------------------------------------------------------
class _ResBlock(object):
    """Stateless GroupNorm residual block preserving crisp stroke edges."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False)
            self.skip_gn = nn.GroupNorm(_group_count(out_ch), out_ch)
        else:
            self.skip = None
            self.skip_gn = None

    def __call__(self, x: Tensor) -> Tensor:
        h = self.gn1(self.conv1(x)).silu()
        h = self.gn2(self.conv2(h))
        s = x if self.skip is None else self.skip_gn(self.skip(x))
        return (h + s).silu()


class HighResCNNStem(object):
    """Compact CNN stem preserving 1-px skeleton fidelity before optional 2x downsample.

    With ``feat_stride=2`` (default):
      - Input ``(B, C_in, 64, 64)`` undergoes two full-resolution stride-1 residual
        blocks so 1-px endpoints/junctions are captured natively, then one stride-2
        block downsamples to ``(B, feat_ch, 32, 32)``.
      - The topology prior map is **max-pooled** (not averaged) to ``(B, 1, 32, 32)``
        so 1-px junction peaks survive downsampling intact.
    """

    def __init__(
        self,
        in_ch: int = 6,
        base_ch: int = 48,
        feat_ch: int = 96,
        feat_stride: int = 2,
    ):
        if feat_stride not in (1, 2):
            raise ValueError(f"feat_stride must be 1 or 2, got {feat_stride}")
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.feat_ch = feat_ch
        self.feat_stride = feat_stride

        self.stem = nn.Conv2d(in_ch, base_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_gn = nn.GroupNorm(_group_count(base_ch), base_ch)
        self.block1 = _ResBlock(base_ch, base_ch, stride=1)
        self.block2 = _ResBlock(base_ch, base_ch, stride=1)
        self.stage2_down = _ResBlock(base_ch, feat_ch, stride=feat_stride)
        self.stage2_ref1 = _ResBlock(feat_ch, feat_ch, stride=1)
        self.stage2_ref2 = _ResBlock(feat_ch, feat_ch, stride=1)

    def __call__(
        self,
        x: Tensor,
        topo_map: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        topo_hr = derive_topo_prior(x, topo_map=topo_map)
        h = self.stem_gn(self.stem(x)).silu()
        h = self.block1(h)
        h = self.block2(h)
        h = self.stage2_down(h)
        h = self.stage2_ref1(h)
        h = self.stage2_ref2(h)

        if self.feat_stride == 2:
            topo_f = topo_hr.max_pool2d(kernel_size=2, stride=2)
        else:
            topo_f = topo_hr
        return h, topo_f


# ---------------------------------------------------------------------------
# 2. Differentiable Soft-Node Graph Extractor
# ---------------------------------------------------------------------------
class SoftStrokeGraph(object):
    """Extracts N canonical stroke nodes via topology-modulated soft spatial attention.

    For each node ``n in {0..N-1}``:
      ``attn_n = softmax(salience_logits_n + topo_gain_n * topo_prior)`` over ``H_f * W_f``
      ``coord_n = sum_{p} attn_n(p) * (x_p, y_p)``   (continuous, differentiable)
      ``feat_n  = LayerNorm(Linear(sum_{p} attn_n(p) * F(p)))``
    """

    def __init__(
        self,
        in_ch: int = 96,
        num_nodes: int = 16,
        node_dim: int = 128,
        salience_hidden: int = 48,
    ):
        self.in_ch = in_ch
        self.num_nodes = num_nodes
        self.node_dim = node_dim

        self.sal_conv1 = nn.Conv2d(in_ch, salience_hidden, kernel_size=3, stride=1, padding=1, bias=False)
        self.sal_gn1 = nn.GroupNorm(_group_count(salience_hidden), salience_hidden)
        self.sal_conv2 = nn.Conv2d(salience_hidden, num_nodes, kernel_size=1, stride=1, padding=0, bias=True)
        # Learnable per-node gain coupling the skeleton/junction heatmap to attention logits
        self.topo_gain = Tensor.ones(1, num_nodes, 1, 1) * 2.0

        self.feat_proj = nn.Linear(in_ch, node_dim)
        self.feat_ln = nn.LayerNorm(node_dim)
        # Tiny projection for soft per-node topology mass (fraction of attention on skeleton)
        self.topo_proj = nn.Linear(1, node_dim, bias=False)

        self._grid_cache: Dict[Tuple[int, int], Tuple[Tensor, Tensor]] = {}

    def _get_grid(self, h: int, w: int, device: Optional[str] = None) -> Tuple[Tensor, Tensor]:
        key = (h, w, device)
        if key not in self._grid_cache:
            self._grid_cache[key] = _make_norm_grid(h, w, device=device)
        return self._grid_cache[key]

    def __call__(
        self,
        feat: Tensor,
        topo_prior: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        b, c, h, w = feat.shape
        hw = h * w

        # Topology-modulated salience logits -> spatial softmax over H_f * W_f
        sal = self.sal_gn1(self.sal_conv1(feat)).silu()
        logits = self.sal_conv2(sal) + self.topo_gain * topo_prior  # (B, N, H, W)
        attn = logits.reshape(b, self.num_nodes, hw).softmax(axis=-1)  # (B, N, HW)

        # Differentiable canonical (x, y) node coordinates in [0, 1]
        gx, gy = self._get_grid(h, w, device=feat.device)
        cx = (attn * gx).sum(axis=-1)  # (B, N)
        cy = (attn * gy).sum(axis=-1)  # (B, N)
        coords = Tensor.stack(cx, cy, dim=-1)  # (B, N, 2)

        # Attention-pooled local CNN features: (B, N, HW) @ (B, HW, C) -> (B, N, C)
        feat_flat = feat.reshape(b, c, hw).permute(0, 2, 1)
        pooled = attn.matmul(feat_flat)  # (B, N, C)

        # Soft skeleton mass captured by each node
        topo_flat = topo_prior.reshape(b, hw, 1)
        topo_mass = attn.matmul(topo_flat)  # (B, N, 1)

        nodes = self.feat_ln(self.feat_proj(pooled) + self.topo_proj(topo_mass))
        return nodes, coords, attn


def node_diversity_loss(attn: Tensor, eps: float = 1e-6) -> Tensor:
    """Encourage the N soft stroke nodes to attend to distinct spatial regions.

    Computes the mean squared off-diagonal cosine overlap between node attention
    maps: ``(B, N, HW)``.
    """
    n = int(attn.shape[1])
    normed = _l2_normalize(attn, axis=-1, eps=eps)
    gram = normed.matmul(normed.permute(0, 2, 1))  # (B, N, N)
    eye = Tensor.eye(n, dtype=gram.dtype).reshape(1, n, n)
    off = gram * (1.0 - eye)
    return off.square().sum() / (float(attn.shape[0]) * float(max(n * (n - 1), 1)))


# ---------------------------------------------------------------------------
# 3. Topology-Aware Edge-Biased Graph Transformer (TopoMPNN)
# ---------------------------------------------------------------------------
class TopoMPNNLayer(object):
    """Single edge-biased multi-head graph attention + residual FFN layer.

    Edge biases are computed solely from relative geometry ``(dx, dy, dist,
    cos theta, sin theta, log1p(dist))`` so message passing is strictly
    translation-invariant and tolerant to elastic warps.
    """

    def __init__(
        self,
        node_dim: int = 128,
        num_heads: int = 4,
        edge_dim: int = 6,
        edge_hidden: int = 32,
        ffn_mult: int = 2,
    ):
        if node_dim % num_heads != 0:
            raise ValueError(f"node_dim ({node_dim}) must be divisible by num_heads ({num_heads})")
        self.node_dim = node_dim
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.norm1 = nn.LayerNorm(node_dim)
        self.qkv = nn.Linear(node_dim, 3 * node_dim, bias=True)
        self.out_proj = nn.Linear(node_dim, node_dim, bias=True)

        # Pairwise relative-geometry edge bias network
        self.edge_fc1 = nn.Linear(edge_dim, edge_hidden, bias=True)
        self.edge_fc2 = nn.Linear(edge_hidden, num_heads, bias=True)

        self.norm2 = nn.LayerNorm(node_dim)
        ffn_dim = node_dim * ffn_mult
        self.ffn1 = nn.Linear(node_dim, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, node_dim, bias=True)

    def compute_edge_bias(self, edge_feats: Tensor) -> Tensor:
        """Map ``(B, N, N, edge_dim)`` relative geometry to ``(B, H, N, N)`` biases."""
        h = self.edge_fc1(edge_feats).silu()
        bias = self.edge_fc2(h)  # (B, N, N, H)
        return bias.permute(0, 3, 1, 2)  # (B, H, N, N)

    def __call__(self, nodes: Tensor, edge_feats: Tensor) -> Tensor:
        b, n, d = nodes.shape
        x = self.norm1(nodes)
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # (B, H, N, d_h)
        k = qkv[:, :, 1, :, :].permute(0, 2, 1, 3)
        v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)

        attn_logits = q.matmul(k.permute(0, 1, 3, 2)) * self.scale
        edge_bias = self.compute_edge_bias(edge_feats)
        attn = (attn_logits + edge_bias).softmax(axis=-1)

        msg = attn.matmul(v).permute(0, 2, 1, 3).reshape(b, n, d)
        nodes = nodes + self.out_proj(msg)

        # Residual Pre-LN FFN
        nodes = nodes + self.ffn2(self.ffn1(self.norm2(nodes)).silu())
        return nodes


class TopoMPNN(object):
    """Stack of ``num_layers`` topology-aware edge-biased Graph Transformer layers."""

    def __init__(
        self,
        num_layers: int = 3,
        node_dim: int = 128,
        num_heads: int = 4,
        edge_dim: int = 6,
        edge_hidden: int = 32,
        ffn_mult: int = 2,
    ):
        self.num_layers = num_layers
        self.layers = [
            TopoMPNNLayer(
                node_dim=node_dim,
                num_heads=num_heads,
                edge_dim=edge_dim,
                edge_hidden=edge_hidden,
                ffn_mult=ffn_mult,
            )
            for _ in range(num_layers)
        ]
        self.final_norm = nn.LayerNorm(node_dim)

    def __call__(self, nodes: Tensor, coords: Tensor) -> Tuple[Tensor, Tensor]:
        edge_feats = compute_relative_edge_features(coords)
        h = nodes
        for layer in self.layers:
            h = layer(h, edge_feats)
        return self.final_norm(h), edge_feats


# ---------------------------------------------------------------------------
# 4. Full Hybrid EpiTopoGNN Model
# ---------------------------------------------------------------------------
class EpiTopoGNN(object):
    """Hybrid CNN + Differentiable Skeleton-Topology Graph Neural Network.

    Outputs a dict containing:
      - ``global_emb``: ``(B, global_dim)`` L2-normalized embedding (graph + CNN residual)
      - ``node_desc``:  ``(B, N, node_desc_dim)`` L2-normalized node descriptors
      - ``coords``:     ``(B, N, 2)`` differentiable normalized node coordinates
      - ``attn``:       ``(B, N, H_f*W_f)`` spatial node assignment weights
      - ``edge_feats``: ``(B, N, N, 6)`` translation-invariant relative geometry
      - ``graph_pool``: ``(B, node_dim)`` attention-pooled graph representation
    """

    def __init__(
        self,
        in_ch: int = 6,
        base_ch: int = 48,
        feat_ch: int = 96,
        feat_stride: int = 2,
        num_nodes: int = 16,
        node_dim: int = 128,
        node_desc_dim: int = 64,
        global_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
    ):
        self.in_ch = in_ch
        self.num_nodes = num_nodes
        self.node_dim = node_dim
        self.node_desc_dim = node_desc_dim
        self.global_dim = global_dim

        self.cnn_stem = HighResCNNStem(
            in_ch=in_ch,
            base_ch=base_ch,
            feat_ch=feat_ch,
            feat_stride=feat_stride,
        )
        self.graph_extractor = SoftStrokeGraph(
            in_ch=feat_ch,
            num_nodes=num_nodes,
            node_dim=node_dim,
        )
        self.mpnn = TopoMPNN(
            num_layers=num_layers,
            node_dim=node_dim,
            num_heads=num_heads,
        )

        # Attention pooling over refined graph nodes + CNN global residual fusion
        self.graph_pool_score = nn.Linear(node_dim, 1, bias=True)
        self.cnn_res_proj = nn.Linear(feat_ch, node_dim, bias=True)
        self.global_fuse = nn.Linear(node_dim * 2, global_dim, bias=True)
        self.global_ln = nn.LayerNorm(global_dim)

        # Per-node descriptor head for Stage-2 structural reranking
        self.node_desc_head = nn.Linear(node_dim, node_desc_dim, bias=True)

    def param_breakdown(self) -> Dict[str, int]:
        bd = {
            "cnn_stem": _count_params(self.cnn_stem),
            "graph_extractor": _count_params(self.graph_extractor),
            "mpnn": _count_params(self.mpnn),
            "heads": (
                _count_params(self.graph_pool_score)
                + _count_params(self.cnn_res_proj)
                + _count_params(self.global_fuse)
                + _count_params(self.global_ln)
                + _count_params(self.node_desc_head)
            ),
        }
        bd["total"] = sum(bd.values())
        return bd

    def __call__(
        self,
        x: Tensor,
        topo_map: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        feat, topo_f = self.cnn_stem(x, topo_map=topo_map)
        nodes0, coords, attn = self.graph_extractor(feat, topo_f)
        nodes, edge_feats = self.mpnn(nodes0, coords)

        # Attention-pooled graph descriptor
        pool_w = self.graph_pool_score(nodes).softmax(axis=1)  # (B, N, 1)
        graph_pool = (nodes * pool_w).sum(axis=1)  # (B, node_dim)

        # CNN global residual (spatial average pool)
        cnn_gap = feat.mean(axis=(2, 3))  # (B, feat_ch)
        cnn_res = self.cnn_res_proj(cnn_gap)  # (B, node_dim)

        global_raw = self.global_ln(self.global_fuse(graph_pool.cat(cnn_res, dim=-1)))
        global_emb = _l2_normalize(global_raw, axis=-1)

        node_desc = _l2_normalize(self.node_desc_head(nodes), axis=-1)

        return {
            "global_emb": global_emb,
            "node_desc": node_desc,
            "coords": coords,
            "attn": attn,
            "edge_feats": edge_feats,
            "graph_pool": graph_pool,
        }


# ---------------------------------------------------------------------------
# 5. Differentiable Node-Graph Matchers (tinygrad + NumPy reranking helpers)
# ---------------------------------------------------------------------------
def soft_chamfer_match_score(
    q_nodes: Tensor,
    g_nodes: Tensor,
    tau: float = 0.15,
    symmetric: bool = True,
) -> Tensor:
    """Differentiable Soft-Chamfer (LogSumExp MaxSim) node-graph similarity.

    Args:
        q_nodes: ``(B, N, D)`` L2-normalized query node descriptors.
        g_nodes: ``(B, M, D)`` L2-normalized gallery node descriptors.
        tau: temperature controlling sharpness of soft-max matching.
        symmetric: if True, average both directions (q->g and g->q).

    Returns:
        ``(B,)`` similarity score in roughly ``[-1, 1]`` (higher is better).
    """
    sim = q_nodes.matmul(g_nodes.permute(0, 2, 1))  # (B, N, M)
    inv_t = 1.0 / max(float(tau), 1e-4)
    # Smooth max along gallery axis for each query node
    q2g = (sim * inv_t).logsumexp(axis=-1) * tau - tau * float(np.log(int(g_nodes.shape[1])))
    s_q2g = q2g.mean(axis=-1)
    if not symmetric:
        return s_q2g
    g2q = (sim * inv_t).logsumexp(axis=-2) * tau - tau * float(np.log(int(q_nodes.shape[1])))
    s_g2q = g2q.mean(axis=-1)
    return 0.5 * (s_q2g + s_g2q)


def sinkhorn_node_match_score(
    q_nodes: Tensor,
    g_nodes: Tensor,
    q_coords: Optional[Tensor] = None,
    g_coords: Optional[Tensor] = None,
    iters: int = 5,
    tau: float = 0.15,
    geo_weight: float = 0.0,
) -> Tensor:
    """Differentiable log-domain Sinkhorn optimal-transport graph matcher.

    Computes a soft doubly-stochastic transport plan ``P`` over the ``(N, M)``
    pairwise node similarity matrix (optionally augmented with relative
    positional agreement when ``q_coords`` and ``g_coords`` are given), and
    returns the expected matched similarity ``sum_{i,j} P_ij * S_ij / N``.

    Args:
        q_nodes: ``(B, N, D)`` L2-normalized query node descriptors.
        g_nodes: ``(B, M, D)`` L2-normalized gallery node descriptors.
        q_coords: optional ``(B, N, 2)`` query node coordinates.
        g_coords: optional ``(B, M, 2)`` gallery node coordinates.
        iters: number of log-Sinkhorn normalization iterations.
        tau: entropic regularization temperature.
        geo_weight: weight subtracting normalized coordinate distance penalty.

    Returns:
        ``(B,)`` optimal-transport similarity score (higher is better).
    """
    sim = q_nodes.matmul(g_nodes.permute(0, 2, 1))  # (B, N, M)
    cost = sim
    if geo_weight > 0.0 and q_coords is not None and g_coords is not None:
        diff = q_coords[:, :, None, :] - g_coords[:, None, :, :]
        dist = (diff.square().sum(axis=-1) + 1e-6).sqrt()
        cost = cost - float(geo_weight) * dist

    inv_t = 1.0 / max(float(tau), 1e-4)
    log_p = cost * inv_t
    # Uniform marginals: log(1/N) and log(1/M) -> doubly-stochastic scaling
    n = float(q_nodes.shape[1])
    m = float(g_nodes.shape[1])
    log_r = -float(np.log(max(n, 1.0)))
    log_c = -float(np.log(max(m, 1.0)))
    for _ in range(max(int(iters), 1)):
        log_p = log_p - log_p.logsumexp(axis=-1, keepdim=True) + log_r
        log_p = log_p - log_p.logsumexp(axis=-2, keepdim=True) + log_c

    plan = log_p.exp()
    return (plan * sim).sum(axis=(-1, -2))


def sinkhorn_match_numpy(
    q_nodes: np.ndarray,
    g_nodes: np.ndarray,
    iters: int = 5,
    tau: float = 0.15,
) -> np.ndarray:
    """Fast vectorized NumPy log-Sinkhorn matcher for Stage-2 reranking.

    Args:
        q_nodes: ``(N, D)`` L2-normalized query node descriptors.
        g_nodes: ``(K, M, D)`` L2-normalized candidate node descriptors.

    Returns:
        ``(K,)`` float32 similarity scores.
    """
    q = np.asarray(q_nodes, dtype=np.float32)
    g = np.asarray(g_nodes, dtype=np.float32)
    if g.ndim == 2:
        g = g[None, :, :]
    sim = np.einsum("nd,kmd->knm", q, g)
    inv_t = 1.0 / max(float(tau), 1e-4)
    log_p = sim * inv_t
    n = float(q.shape[0])
    m = float(g.shape[1])
    log_r = -float(np.log(max(n, 1.0)))
    log_c = -float(np.log(max(m, 1.0)))
    for _ in range(max(int(iters), 1)):
        mx = np.max(log_p, axis=-1, keepdims=True)
        log_p = log_p - (mx + np.log(np.sum(np.exp(log_p - mx), axis=-1, keepdims=True))) + log_r
        mx = np.max(log_p, axis=-2, keepdims=True)
        log_p = log_p - (mx + np.log(np.sum(np.exp(log_p - mx), axis=-2, keepdims=True))) + log_c
    plan = np.exp(log_p)
    return np.sum(plan * sim, axis=(-1, -2)).astype(np.float32)


def soft_chamfer_match_numpy(
    q_nodes: np.ndarray,
    g_nodes: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Fast vectorized NumPy Chamfer/MaxSim matcher for Stage-2 reranking.

    Args:
        q_nodes: ``(N, D)`` L2-normalized query node descriptors.
        g_nodes: ``(K, M, D)`` L2-normalized candidate node descriptors.

    Returns:
        ``(K,)`` float32 similarity scores.
    """
    q = np.asarray(q_nodes, dtype=np.float32)
    g = np.asarray(g_nodes, dtype=np.float32)
    if g.ndim == 2:
        g = g[None, :, :]
    sim = np.einsum("nd,kmd->knm", q, g)
    q2g = np.mean(np.max(sim, axis=-1), axis=-1)
    if not symmetric:
        return q2g.astype(np.float32)
    g2q = np.mean(np.max(sim, axis=-2), axis=-1)
    return (0.5 * (q2g + g2q)).astype(np.float32)


def rerank_with_topo_matcher(
    q_global: np.ndarray,
    g_global: np.ndarray,
    q_nodes: np.ndarray,
    g_nodes: np.ndarray,
    top_k: int = 32,
    w_graph: float = 0.5,
    mode: str = "sinkhorn",
    sinkhorn_iters: int = 5,
    tau: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-stage retrieval: global cosine prefilter + node-graph structural rerank.

    Args:
        q_global: ``(Q, D_g)`` L2-normalized query global embeddings.
        g_global: ``(G, D_g)`` L2-normalized gallery global embeddings.
        q_nodes:  ``(Q, N, D_n)`` query node descriptors.
        g_nodes:  ``(G, M, D_n)`` gallery node descriptors.
        top_k:    number of candidates per query to structurally rerank.
        w_graph:  blend weight for the graph-matching score.
        mode:     ``"sinkhorn"`` or ``"chamfer"``.

    Returns:
        ``(indices, scores)`` both of shape ``(Q, K)`` sorted descending.
    """
    q_g = np.asarray(q_global, dtype=np.float32)
    g_g = np.asarray(g_global, dtype=np.float32)
    num_q = q_g.shape[0]
    k = min(int(top_k), g_g.shape[0])
    cos_all = q_g @ g_g.T  # (Q, G)

    out_idx = np.zeros((num_q, k), dtype=np.int32)
    out_scr = np.zeros((num_q, k), dtype=np.float32)

    for i in range(num_q):
        cand_idx = np.argsort(-cos_all[i])[:k]
        cand_cos = cos_all[i, cand_idx]
        if mode == "sinkhorn":
            g_scr = sinkhorn_match_numpy(q_nodes[i], g_nodes[cand_idx], iters=sinkhorn_iters, tau=tau)
        elif mode == "chamfer":
            g_scr = soft_chamfer_match_numpy(q_nodes[i], g_nodes[cand_idx], symmetric=True)
        else:
            raise ValueError(f"Unknown mode: {mode!r} (expected 'sinkhorn' or 'chamfer')")
        fused = (1.0 - w_graph) * cand_cos + w_graph * g_scr
        order = np.argsort(-fused)
        out_idx[i] = cand_idx[order]
        out_scr[i] = fused[order]

    return out_idx, out_scr


__all__ = [
    "EpiTopoGNN",
    "HighResCNNStem",
    "SoftStrokeGraph",
    "TopoMPNN",
    "TopoMPNNLayer",
    "compute_relative_edge_features",
    "derive_topo_prior",
    "node_diversity_loss",
    "rerank_with_topo_matcher",
    "sinkhorn_match_numpy",
    "sinkhorn_node_match_score",
    "soft_chamfer_match_numpy",
    "soft_chamfer_match_score",
]
