"""EpiVectorNet: Hybrid Continuous-Curve Stroke-Sequence + Soft-Mask Dual-Modal Encoder.

Architectural Thesis
--------------------
On real EpiBench (see PD300 failure cliff), low-ink glyphs drop to 26.0% R@1 vs 62.6%
for high-ink glyphs (+36.6 pp). Pixel CNNs confound stroke *identity* with stroke
*thickness* and binarization bleed. Ancient Chinese calligraphy is fundamentally a
collection of oriented 1D curves joined at endpoints and junctions: once traced into
vector stroke segments

    (x0, y0, xm, ym, x1, y1, dx, dy, len, curv, deg0, deg1, loop_flag, chord_ratio)

stroke thickness disappears completely from the geometric representation.

Components (tinygrad 0.14+, CUDA/Metal/CPU safe, <1.8M params)
--------------------------------------------------------------
1. ``tokenize_mask_to_strokes`` (pure NumPy):
   Fast Zhang-Suen thinning + junction super-node clustering + spur pruning +
   sliding-window sharp-bend splitting (>60 deg) into up to ``S=32`` thickness-invariant
   14-D stroke tokens ordered top-left -> bottom-right. Handles thin/thick/blank/noisy/
   loop/T-junction glyphs gracefully.
2. ``StrokeLoopEncoder``:
   Multi-frequency continuous Fourier curve embedding (``sin/cos 2^k pi p``) +
   strictly translation-invariant pairwise relative-stroke geometric edge bias
   (``dx, dy, center_dist, min_endpoint_dist, soft_connect, cos/sin angle diff,
   soft_cross, log_len_ratio, is_self``) + ``R`` weight-tied masked Transformer loops.
3. ``EpiVectorNet``:
   Dual-stream fusion between a lightweight stride-1 soft-mask/SDF CNN anchor branch
   (for severely eroded glyphs with broken connectivity) and ``StrokeLoopEncoder`` via
   bidirectional masked cross-attention, followed by native ``BNNeck1d(emb_dim)`` before
   ``l2_norm`` (cone-collapse fix). Emits:
       - ``emb``:           ``(B, 128)`` L2-normalized global embedding
       - ``stroke_tokens``: ``(B, S, 64)`` L2-normalized valid tokens (0 on padding)
       - ``stroke_mask``:   ``(B, S)`` float32 mask in ``{0.0, 1.0}``
4. ``masked_stroke_maxsim`` (+ matrix & rerank helpers):
   Stage-2 masked stroke-to-stroke MaxSim / symmetric Chamfer late-interaction scorer.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn.state import get_parameters

try:
    from .epinet_models import BNNeck1d, GRN, LayerNorm2d, l2_norm
except ImportError:
    from epinet_models import BNNeck1d, GRN, LayerNorm2d, l2_norm  # type: ignore[no-redef]


STROKE_DIM = 14
EDGE_FEAT_DIM = 10


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Skeleton-to-Stroke-Chain Tokenizer
# ---------------------------------------------------------------------------
_NBR8_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, 0),   # P2 N
    (-1, 1),   # P3 NE
    (0, 1),    # P4 E
    (1, 1),    # P5 SE
    (1, 0),    # P6 S
    (1, -1),   # P7 SW
    (0, -1),   # P8 W
    (-1, -1),  # P9 NW
)


def zhang_suen_thin(mask: np.ndarray, max_iters: Optional[int] = None) -> np.ndarray:
    """Fast vectorized pure-NumPy Zhang-Suen morphological thinning.

    Preserves 8-connectivity and reduces strokes of arbitrary width to a 1-px
    medial skeleton without external dependencies.
    """
    fg = np.asarray(mask, dtype=bool)
    if fg.ndim != 2 or not fg.any():
        return np.zeros_like(fg, dtype=bool)

    h, w = fg.shape
    if max_iters is None:
        max_iters = max(h, w)

    # 1-px zero-padded working buffer so neighbor views need no bounds checks
    buf = np.zeros((h + 2, w + 2), dtype=np.uint8)
    buf[1:-1, 1:-1] = fg.astype(np.uint8)

    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p1 = buf[1:-1, 1:-1]
            p2 = buf[0:-2, 1:-1]
            p3 = buf[0:-2, 2:]
            p4 = buf[1:-1, 2:]
            p5 = buf[2:, 2:]
            p6 = buf[2:, 1:-1]
            p7 = buf[2:, 0:-2]
            p8 = buf[1:-1, 0:-2]
            p9 = buf[0:-2, 0:-2]

            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond = (p1 == 1) & (b >= 2) & (b <= 6) & (a == 1)
            if step == 0:
                cond &= ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond &= ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            if cond.any():
                p1[cond] = 0
                changed = True
        if not changed:
            break

    return buf[1:-1, 1:-1].astype(bool)


def _neighbor_degree_map(skel: np.ndarray) -> np.ndarray:
    """Compute 8-neighbor count for every pixel of a boolean skeleton mask."""
    h, w = skel.shape
    pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = skel.astype(np.uint8)
    deg = (
        pad[0:-2, 0:-2] + pad[0:-2, 1:-1] + pad[0:-2, 2:]
        + pad[1:-1, 0:-2] + pad[1:-1, 2:]
        + pad[2:, 0:-2] + pad[2:, 1:-1] + pad[2:, 2:]
    )
    return deg * pad[1:-1, 1:-1]


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = pts[1:] - pts[:-1]
    return float(np.sqrt((diffs * diffs).sum(axis=1)).sum())


def _split_chain_at_bends(
    pts: np.ndarray,
    deg0: int,
    deg1: int,
    is_closed: bool,
    bend_deg: float,
    bend_window: int,
) -> List[Tuple[np.ndarray, int, int, bool]]:
    """Split a polyline chain at sharp bends exceeding ``bend_deg`` degrees.

    Uses a sliding chord window ``k`` so 1-px stairsteps never trigger false splits,
    and greedy non-maximum suppression so rounded corners split once at their apex.
    """
    n = len(pts)
    if n < 3:
        return [(pts, deg0, deg1, is_closed)]

    k = min(bend_window, max(2, (n - 1) // 3))
    cos_thresh = math.cos(math.radians(bend_deg))
    nms_radius = max(3, k)

    if is_closed:
        # Remove duplicated closing point if present before circular evaluation
        ring = pts[:-1] if (n > 2 and np.allclose(pts[0], pts[-1])) else pts
        m = len(ring)
        if m < 2 * k + 1:
            closed_pts = np.vstack([ring, ring[:1]])
            return [(closed_pts, deg0, deg1, True)]

        idx = np.arange(m)
        v_in = ring[idx] - ring[(idx - k) % m]
        v_out = ring[(idx + k) % m] - ring[idx]
        n_in = np.linalg.norm(v_in, axis=1)
        n_out = np.linalg.norm(v_out, axis=1)
        denom = n_in * n_out
        cos_a = np.ones(m, dtype=np.float64)
        ok = denom > 1e-8
        cos_a[ok] = np.clip((v_in[ok] * v_out[ok]).sum(axis=1) / denom[ok], -1.0, 1.0)
        angles = np.arccos(cos_a)

        # Greedy circular NMS for sharpest corners exceeding bend_deg
        cand = np.where(cos_a < cos_thresh)[0]
        if len(cand) == 0:
            # Smooth closed loop (circle/oval): canonicalize start at (min y, min x)
            order = np.lexsort((ring[:, 0], ring[:, 1]))
            rolled = np.roll(ring, -int(order[0]), axis=0)
            closed_pts = np.vstack([rolled, rolled[:1]])
            return [(closed_pts, deg0, deg1, True)]

        cand = cand[np.argsort(-angles[cand])]
        peaks: List[int] = []
        for c in cand:
            ci = int(c)
            if all(min((ci - p) % m, (p - ci) % m) >= nms_radius for p in peaks):
                peaks.append(ci)
        peaks.sort()

        if len(peaks) == 1:
            # Single sharp apex (e.g., teardrop): keep as closed loop anchored at apex
            rolled = np.roll(ring, -peaks[0], axis=0)
            closed_pts = np.vstack([rolled, rolled[:1]])
            j_deg = max(deg0, 2)
            return [(closed_pts, j_deg, j_deg, True)]

        out: List[Tuple[np.ndarray, int, int, bool]] = []
        num_p = len(peaks)
        for idx_p in range(num_p):
            s = peaks[idx_p]
            e = peaks[(idx_p + 1) % num_p]
            if s < e:
                seg = ring[s : e + 1]
            else:
                seg = np.vstack([ring[s:], ring[: e + 1]])
            # Interior split vertices have degree 2; preserve junction degree if index 0
            d_start = deg0 if (deg0 >= 3 and s == 0) else 2
            d_end = deg1 if (deg1 >= 3 and e == 0) else 2
            out.append((seg, d_start, d_end, False))
        return out

    # Open chain
    if n < 2 * k + 1:
        return [(pts, deg0, deg1, False)]

    inner = np.arange(k, n - k)
    v_in = pts[inner] - pts[inner - k]
    v_out = pts[inner + k] - pts[inner]
    n_in = np.linalg.norm(v_in, axis=1)
    n_out = np.linalg.norm(v_out, axis=1)
    denom = n_in * n_out
    cos_a = np.ones(len(inner), dtype=np.float64)
    ok = denom > 1e-8
    cos_a[ok] = np.clip((v_in[ok] * v_out[ok]).sum(axis=1) / denom[ok], -1.0, 1.0)
    angles = np.arccos(cos_a)

    cand = np.where(cos_a < cos_thresh)[0]
    if len(cand) == 0:
        return [(pts, deg0, deg1, False)]

    cand = cand[np.argsort(-angles[cand])]
    splits: List[int] = []
    for c in cand:
        ci = int(inner[int(c)])
        if all(abs(ci - p) >= nms_radius for p in splits):
            splits.append(ci)
    splits.sort()

    cuts = [0] + splits + [n - 1]
    out = []
    for i in range(len(cuts) - 1):
        s, e = cuts[i], cuts[i + 1]
        d_s = deg0 if i == 0 else 2
        d_e = deg1 if i == len(cuts) - 2 else 2
        out.append((pts[s : e + 1], d_s, d_e, False))
    return out


def _encode_stroke_segment(
    pts_xy: np.ndarray,
    deg0: int,
    deg1: int,
    is_closed: bool,
    w_scale: float,
    h_scale: float,
    diag_scale: float,
) -> Optional[np.ndarray]:
    """Encode a polyline ``(L, 2)`` in ``(x, y)`` pixel coords into a 14-D stroke token."""
    if len(pts_xy) < 2:
        return None

    pts = np.empty_like(pts_xy, dtype=np.float64)
    pts[:, 0] = pts_xy[:, 0] / w_scale
    pts[:, 1] = pts_xy[:, 1] / h_scale

    diffs = pts[1:] - pts[:-1]
    seg_lens = np.sqrt((diffs * diffs).sum(axis=1))
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    arc_len = float(cum[-1])
    if arc_len < 1e-6:
        return None

    # Also compute pixel-space diagonal-normalized length (handles non-square H != W)
    px_diffs = pts_xy[1:] - pts_xy[:-1]
    px_arc_len = float(np.sqrt((px_diffs * px_diffs).sum(axis=1)).sum())
    len_norm = px_arc_len / diag_scale

    def _interp_at(target_s: float) -> np.ndarray:
        if target_s <= 0.0:
            return pts[0]
        if target_s >= arc_len:
            return pts[-1]
        idx = int(np.searchsorted(cum, target_s, side="right")) - 1
        idx = max(0, min(idx, len(pts) - 2))
        span = cum[idx + 1] - cum[idx]
        t = 0.0 if span < 1e-12 else (target_s - cum[idx]) / span
        return pts[idx] * (1.0 - t) + pts[idx + 1] * t

    p0 = pts[0]
    p1 = pts[-1]
    pm = _interp_at(0.5 * arc_len)
    chord = p1 - p0
    chord_len = float(np.hypot(chord[0], chord[1]))

    loop_flag = 1.0 if (is_closed or chord_len < 1e-5) else 0.0
    if loop_flag > 0.5:
        # Canonicalize closed-loop traversal deterministically by comparing quarter points
        pq_fwd = _interp_at(0.25 * arc_len)
        pq_rev = _interp_at(0.75 * arc_len)
        if (pq_rev[0], pq_rev[1]) > (pq_fwd[0], pq_fwd[1]):
            pts = pts[::-1]
            cum = np.concatenate(([0.0], np.cumsum(np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1)))))
            pq = _interp_at(0.25 * arc_len)
            pm = _interp_at(0.5 * arc_len)
        else:
            pq = pq_fwd
        dvec = pq - p0
        dn = float(np.hypot(dvec[0], dvec[1]))
        dx, dy = (dvec[0] / dn, dvec[1] / dn) if dn > 1e-8 else (1.0, 0.0)
        # Closed-loop curvature magnitude: signed sagitta against tangent direction
        rel_m = pm - p0
        cross_m = dx * rel_m[1] - dy * rel_m[0]
        curv = float(np.clip(cross_m / (0.5 * arc_len + 1e-6), -1.0, 1.0))
        if abs(curv) < 0.05:
            curv = 0.6366  # 2/pi nominal circle curvature fallback
        chord_ratio = 0.0
        d0_use, d1_use = deg0, deg1
    else:
        # Primary-axis canonical reading-order orientation (immune to 1px perpendicular jitter!)
        if abs(chord[0]) >= abs(chord[1]):
            flip = p0[0] > p1[0] or (abs(p0[0] - p1[0]) < 1e-9 and p0[1] > p1[1])
        else:
            flip = p0[1] > p1[1] or (abs(p0[1] - p1[1]) < 1e-9 and p0[0] > p1[0])
        if flip:
            p0, p1 = p1, p0
            d0_use, d1_use = deg1, deg0
            chord = p1 - p0
        else:
            d0_use, d1_use = deg0, deg1
        dx = float(chord[0] / chord_len)
        dy = float(chord[1] / chord_len)
        # Signed sagitta ratio relative to canonical unit chord direction
        rel_m = pm - p0
        cross_m = dx * rel_m[1] - dy * rel_m[0]
        curv = float(np.clip(cross_m / (0.5 * arc_len + 1e-6), -1.0, 1.0))
        chord_ratio = float(np.clip(chord_len / (arc_len + 1e-6), 0.0, 1.0))

    tok = np.array(
        [
            float(np.clip(p0[0], 0.0, 1.0)),
            float(np.clip(p0[1], 0.0, 1.0)),
            float(np.clip(pm[0], 0.0, 1.0)),
            float(np.clip(pm[1], 0.0, 1.0)),
            float(np.clip(p1[0], 0.0, 1.0)),
            float(np.clip(p1[1], 0.0, 1.0)),
            float(dx),
            float(dy),
            float(len_norm),
            float(curv),
            float(min(max(d0_use, 0), 4) / 4.0),
            float(min(max(d1_use, 0), 4) / 4.0),
            float(loop_flag),
            float(chord_ratio),
        ],
        dtype=np.float32,
    )
    return tok


def _extract_skeleton_chains(
    skel: np.ndarray,
    prune_spur_px: float = 2.5,
) -> List[Tuple[np.ndarray, int, int, bool]]:
    """Trace a 1-px boolean skeleton into topologically clean chains.

    Merges adjacent ``deg >= 3`` pixels into single junction super-nodes, prunes
    short dead-end spurs anchored to junctions, merges any junctions that collapse
    to ``deg == 2``, and traces pure closed loops.
    """
    h, w = skel.shape
    deg = _neighbor_degree_map(skel)
    # Remove isolated 1-px salt noise immediately
    active = skel & (deg >= 1)
    if not active.any():
        return []

    deg = _neighbor_degree_map(active)
    is_junc_px = active & (deg >= 3)
    is_end_px = active & (deg == 1)

    node_map = np.full((h, w), -1, dtype=np.int32)
    node_coords: List[Tuple[float, float]] = []
    node_is_junc: List[bool] = []
    node_pixels: List[List[Tuple[int, int]]] = []

    # 1. Cluster 8-connected junction pixels into super-nodes
    j_ys, j_xs = np.where(is_junc_px)
    for y0, x0 in zip(j_ys.tolist(), j_xs.tolist()):
        if node_map[y0, x0] != -1:
            continue
        nid = len(node_coords)
        comp: List[Tuple[int, int]] = []
        q: deque[Tuple[int, int]] = deque([(y0, x0)])
        node_map[y0, x0] = nid
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in _NBR8_OFFSETS:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and is_junc_px[ny, nx] and node_map[ny, nx] == -1:
                    node_map[ny, nx] = nid
                    q.append((ny, nx))
        mean_y = sum(p[0] for p in comp) / len(comp)
        mean_x = sum(p[1] for p in comp) / len(comp)
        node_coords.append((mean_x, mean_y))
        node_is_junc.append(True)
        node_pixels.append(comp)

    # 2. Assign endpoint nodes
    e_ys, e_xs = np.where(is_end_px)
    for y0, x0 in zip(e_ys.tolist(), e_xs.tolist()):
        if node_map[y0, x0] != -1:
            continue
        nid = len(node_coords)
        node_map[y0, x0] = nid
        node_coords.append((float(x0), float(y0)))
        node_is_junc.append(False)
        node_pixels.append([(y0, x0)])

    # Helper to gather 8-neighbors that are active skeleton pixels
    def _nbrs(y: int, x: int) -> List[Tuple[int, int]]:
        out = []
        for dy, dx in _NBR8_OFFSETS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and active[ny, nx]:
                out.append((ny, nx))
        return out

    # Track visited interior pixels and direct node-node connections
    visited_interior = np.zeros((h, w), dtype=bool)
    visited_direct: set[Tuple[int, int]] = set()
    # Edge list: (u_node, v_node, pts_xy, is_closed)
    edges: List[Tuple[int, int, np.ndarray, bool]] = []

    # 3. Trace chains starting at every node (junction or endpoint)
    for u in range(len(node_coords)):
        ux, uy = node_coords[u]
        for py, px in node_pixels[u]:
            for ny, nx in _nbrs(py, px):
                vn = int(node_map[ny, nx])
                if vn == u:
                    continue
                if vn >= 0:
                    # Direct 1-px connection between two distinct nodes
                    key = (min(u, vn), max(u, vn))
                    if key not in visited_direct:
                        visited_direct.add(key)
                        vx, vy = node_coords[vn]
                        pts = np.array([[ux, uy], [vx, vy]], dtype=np.float64)
                        edges.append((u, vn, pts, False))
                    continue

                if visited_interior[ny, nx]:
                    continue

                # Walk along interior deg==2 pixels until hitting a node
                chain: List[Tuple[float, float]] = [(ux, uy)]
                prev_y, prev_x = py, px
                cy, cx = ny, nx
                visited_interior[cy, cx] = True
                chain.append((float(cx), float(cy)))
                end_node = -1
                interior_count = 1
                valid_chain = True

                while True:
                    cands = _nbrs(cy, cx)
                    # Prefer unvisited node (other than u, or u only after >=2 interior steps)
                    next_node = -1
                    next_int: List[Tuple[int, int]] = []
                    for wy, wx in cands:
                        if wy == prev_y and wx == prev_x:
                            continue
                        wn = int(node_map[wy, wx])
                        if wn >= 0:
                            if wn == u and interior_count < 2:
                                continue
                            # Prefer another node immediately if adjacent
                            if next_node == -1 or wn != u:
                                next_node = wn
                        elif not visited_interior[wy, wx]:
                            next_int.append((wy, wx))

                    if next_int and (next_node == -1 or (next_node == u and interior_count < 3)):
                        # Follow interior path (prefer straightest step if ambiguous)
                        if len(next_int) > 1:
                            vy0, vx0 = cy - prev_y, cx - prev_x
                            next_int.sort(
                                key=lambda p: -((p[0] - cy) * vy0 + (p[1] - cx) * vx0)
                            )
                        wy, wx = next_int[0]
                        visited_interior[wy, wx] = True
                        prev_y, prev_x = cy, cx
                        cy, cx = wy, wx
                        chain.append((float(cx), float(cy)))
                        interior_count += 1
                    elif next_node >= 0:
                        end_node = next_node
                        vx, vy = node_coords[end_node]
                        chain.append((vx, vy))
                        break
                    else:
                        # Dead-end interior pixel (e.g. redundant corner bump touching start node)
                        if interior_count == 1:
                            valid_chain = False
                        else:
                            end_node = -1
                        break

                if not valid_chain:
                    continue
                pts = np.asarray(chain, dtype=np.float64)
                is_closed = end_node == u and len(pts) >= 4
                edges.append((u, end_node, pts, is_closed))

    # 4. Trace pure closed loops (remaining unvisited interior pixels)
    rem_ys, rem_xs = np.where(active & (node_map == -1) & (~visited_interior))
    for y0, x0 in zip(rem_ys.tolist(), rem_xs.tolist()):
        if visited_interior[y0, x0]:
            continue
        ring: List[Tuple[float, float]] = [(float(x0), float(y0))]
        visited_interior[y0, x0] = True
        prev_y, prev_x = -999, -999
        cy, cx = y0, x0
        while True:
            nxt: List[Tuple[int, int]] = []
            for wy, wx in _nbrs(cy, cx):
                if (wy == prev_y and wx == prev_x) or node_map[wy, wx] != -1:
                    continue
                if not visited_interior[wy, wx]:
                    nxt.append((wy, wx))
            if not nxt:
                break
            if len(nxt) > 1 and prev_y != -999:
                vy0, vx0 = cy - prev_y, cx - prev_x
                nxt.sort(key=lambda p: -((p[0] - cy) * vy0 + (p[1] - cx) * vx0))
            wy, wx = nxt[0]
            visited_interior[wy, wx] = True
            prev_y, prev_x = cy, cx
            cy, cx = wy, wx
            ring.append((float(cx), float(cy)))
        if len(ring) >= 3:
            ring_arr = np.asarray(ring, dtype=np.float64)
            closed_arr = np.vstack([ring_arr, ring_arr[:1]])
            edges.append((-1, -1, closed_arr, True))

    if not edges:
        return []

    # 5. Iterative pruning of short junction-attached dead-end spurs
    if prune_spur_px > 0.0:
        changed = True
        while changed and len(edges) > 1:
            changed = False
            inc: Dict[int, List[int]] = {}
            for ei, (u, v, _, is_c) in enumerate(edges):
                if u >= 0:
                    inc.setdefault(u, []).append(ei)
                if v >= 0:
                    inc.setdefault(v, []).append(ei)

            keep = [True] * len(edges)
            for ei, (u, v, pts, is_c) in enumerate(edges):
                if is_c or u < 0 or v < 0:
                    continue
                u_j, v_j = node_is_junc[u], node_is_junc[v]
                if u_j == v_j:
                    continue
                j_node = u if u_j else v
                # Only prune if junction keeps >= 2 other incident edge ends
                if len(inc.get(j_node, [])) >= 3 and _polyline_length(pts) <= prune_spur_px:
                    keep[ei] = False
                    changed = True
            if changed:
                edges = [e for e, k in zip(edges, keep) if k]

    # 6. Recount surviving node degrees & merge any junction collapsed to deg == 2
    def _incident_counts(cur_edges: List[Tuple[int, int, np.ndarray, bool]]) -> Dict[int, List[int]]:
        inc: Dict[int, List[int]] = {}
        for ei, (u, v, _, _) in enumerate(cur_edges):
            if u >= 0:
                inc.setdefault(u, []).append(ei)
            if v >= 0 and v != u:
                inc.setdefault(v, []).append(ei)
        return inc

    merged = True
    while merged:
        merged = False
        inc = _incident_counts(edges)
        for nid, elist in inc.items():
            if not node_is_junc[nid] or len(elist) != 2:
                continue
            i0, i1 = elist[0], elist[1]
            u0, v0, p0, c0 = edges[i0]
            u1, v1, p1, c1 = edges[i1]
            if c0 or c1 or u0 == v0 or u1 == v1:
                continue
            # Orient p0 to end at nid, p1 to start at nid
            if u0 == nid:
                p0 = p0[::-1]
                other0 = v0
            else:
                other0 = u0
            if v1 == nid:
                p1 = p1[::-1]
                other1 = u1
            else:
                other1 = v1
            comb = np.vstack([p0, p1[1:]])
            new_closed = (other0 >= 0 and other0 == other1 and len(comb) >= 4)
            hi, lo = max(i0, i1), min(i0, i1)
            edges.pop(hi)
            edges.pop(lo)
            edges.append((other0, other1, comb, new_closed))
            merged = True
            break

    # Final true degrees per node (self-loop contributes 2 to its node)
    final_deg: Dict[int, int] = {}
    for u, v, _, _ in edges:
        if u >= 0:
            final_deg[u] = final_deg.get(u, 0) + 1
        if v >= 0:
            final_deg[v] = final_deg.get(v, 0) + 1

    out: List[Tuple[np.ndarray, int, int, bool]] = []
    for u, v, pts, is_c in edges:
        if is_c and u < 0 and v < 0:
            d0 = d1 = 2
        else:
            d0 = final_deg.get(u, 1) if u >= 0 else 1
            d1 = final_deg.get(v, 1) if v >= 0 else 1
        out.append((pts, d0, d1, is_c))
    return out


def tokenize_mask_to_strokes(
    mask: np.ndarray,
    skel: Optional[np.ndarray] = None,
    max_strokes: int = 32,
    threshold: float = 0.35,
    bend_deg: float = 60.0,
    bend_window: int = 4,
    min_len_px: float = 1.5,
    prune_spur_px: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a 2D glyph mask (or precomputed skeleton) into ordered vector stroke tokens.

    Args:
        mask: 2D array ``(H, W)`` in ``[0, 1]`` (or uint8 ``[0, 255]`` / bool).
        skel: Optional precomputed 2D skeleton mask of shape ``(H, W)``.
        max_strokes: Maximum number of output tokens ``S`` (default ``32``).
        threshold: Foreground threshold after scaling uint8 masks to ``[0, 1]``.
        bend_deg: Sharp-bend split threshold in degrees (default ``60.0``).
        bend_window: Sliding chord window radius in pixels for bend angle estimation.
        min_len_px: Minimum arc length in pixels to retain an open stroke segment.
        prune_spur_px: Max length in pixels of junction-attached dead-end spurs to prune.

    Returns:
        tokens: ``(max_strokes, 14)`` float32 array with columns:
            ``[x0, y0, xm, ym, x1, y1, dx, dy, len, curv, deg0, deg1, loop_flag, chord_ratio]``
        valid_mask: ``(max_strokes,)`` float32 array in ``{0.0, 1.0}``.
    """
    tokens = np.zeros((max_strokes, STROKE_DIM), dtype=np.float32)
    valid_mask = np.zeros((max_strokes,), dtype=np.float32)

    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2 or max_strokes <= 0:
        return tokens, valid_mask

    h, w = arr.shape
    if h == 0 or w == 0:
        return tokens, valid_mask

    if arr.dtype == np.bool_:
        fg = arr
    else:
        arr_f = arr.astype(np.float32, copy=False)
        if arr.dtype == np.uint8 and arr_f.max() > 1.0:
            arr_f = arr_f * (1.0 / 255.0)
        fg = arr_f > threshold

    if skel is not None:
        s_arr = np.asarray(skel)
        if s_arr.ndim == 3 and s_arr.shape[0] == 1:
            s_arr = s_arr[0]
        if s_arr.dtype == np.bool_:
            skel_bin = s_arr
        else:
            sf = s_arr.astype(np.float32, copy=False)
            if s_arr.dtype == np.uint8 and sf.max() > 1.0:
                sf = sf * (1.0 / 255.0)
            skel_bin = sf > threshold
    else:
        if not fg.any():
            return tokens, valid_mask
        skel_bin = zhang_suen_thin(fg)

    if not skel_bin.any():
        return tokens, valid_mask

    raw_chains = _extract_skeleton_chains(skel_bin, prune_spur_px=prune_spur_px)
    if not raw_chains:
        return tokens, valid_mask

    w_scale = float(max(w - 1, 1))
    h_scale = float(max(h - 1, 1))
    diag_scale = math.hypot(h_scale, w_scale)

    encoded: List[np.ndarray] = []
    for pts, d0, d1, is_closed in raw_chains:
        segs = _split_chain_at_bends(
            pts,
            deg0=d0,
            deg1=d1,
            is_closed=is_closed,
            bend_deg=bend_deg,
            bend_window=bend_window,
        )
        for seg_pts, sd0, sd1, seg_closed in segs:
            if not seg_closed and _polyline_length(seg_pts) < min_len_px:
                continue
            tok = _encode_stroke_segment(
                seg_pts,
                deg0=sd0,
                deg1=sd1,
                is_closed=seg_closed,
                w_scale=w_scale,
                h_scale=h_scale,
                diag_scale=diag_scale,
            )
            if tok is not None:
                encoded.append(tok)

    if not encoded:
        return tokens, valid_mask

    # If over budget, keep longest strokes before deterministic reading-order sort
    if len(encoded) > max_strokes:
        encoded.sort(key=lambda t: float(t[8]), reverse=True)
        encoded = encoded[:max_strokes]

    # Deterministic spatial reading order: top-left -> bottom-right
    encoded.sort(
        key=lambda t: (
            round(float((t[1] + t[3] + t[5]) / 3.0), 4),
            round(float((t[0] + t[2] + t[4]) / 3.0), 4),
            round(float(t[1]), 4),
            round(float(t[0]), 4),
            -float(t[8]),
        )
    )

    k = len(encoded)
    tokens[:k] = np.stack(encoded, axis=0)
    valid_mask[:k] = 1.0
    return tokens, valid_mask


def tokenize_batch_to_strokes(
    masks: np.ndarray,
    skels: Optional[np.ndarray] = None,
    max_strokes: int = 32,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch wrapper around :func:`tokenize_mask_to_strokes`.

    Accepts ``(B, H, W)`` or ``(B, 1, H, W)`` masks and returns
    ``(tokens (B, S, 14), valid_mask (B, S))`` as float32 arrays.
    """
    m = np.asarray(masks)
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    b = int(m.shape[0])
    s_in = None
    if skels is not None:
        s_in = np.asarray(skels)
        if s_in.ndim == 4 and s_in.shape[1] == 1:
            s_in = s_in[:, 0]

    out_tok = np.zeros((b, max_strokes, STROKE_DIM), dtype=np.float32)
    out_msk = np.zeros((b, max_strokes), dtype=np.float32)
    for i in range(b):
        ti, mi = tokenize_mask_to_strokes(
            m[i],
            skel=None if s_in is None else s_in[i],
            max_strokes=max_strokes,
            **kwargs,
        )
        out_tok[i] = ti
        out_msk[i] = mi
    return out_tok, out_msk


# ---------------------------------------------------------------------------
# 2. Tinygrad Primitives & Geometric Relation Ops
# ---------------------------------------------------------------------------
class LayerNorm1d:
    """Stateless feature-wise LayerNorm over the last axis (@TinyJit safe)."""

    def __init__(self, d: int, eps: float = 1e-6):
        self.weight = Tensor.ones(d)
        self.bias = Tensor.zeros(d)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        u = x.mean(axis=-1, keepdim=True)
        v = (x - u).square().mean(axis=-1, keepdim=True)
        return (x - u) * (v + self.eps).rsqrt() * self.weight + self.bias


def _as_bool_mask(stroke_mask: Tensor) -> Tensor:
    if stroke_mask.dtype == dtypes.bool:
        return stroke_mask
    return stroke_mask > 0.5


def compute_stroke_pair_features(tokens: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute strictly translation-invariant pairwise stroke geometric features.

    Args:
        tokens: ``(B, S, 14)`` zero-masked stroke tokens.

    Returns:
        ``(B, S, S, 10)`` tensor:
            ``[dcx, dcy, center_dist, min_ep_dist, soft_connect,
               cos_angle_diff, sin_angle_diff, soft_cross, log_len_ratio, is_self]``
    """
    b, s, _ = tokens.shape
    x0 = tokens[:, :, 0]
    y0 = tokens[:, :, 1]
    xm = tokens[:, :, 2]
    ym = tokens[:, :, 3]
    x1 = tokens[:, :, 4]
    y1 = tokens[:, :, 5]
    dx = tokens[:, :, 6]
    dy = tokens[:, :, 7]
    ln = tokens[:, :, 8]

    cx = (x0 + xm + x1) * (1.0 / 3.0)
    cy = (y0 + ym + y1) * (1.0 / 3.0)

    dcx = cx[:, None, :] - cx[:, :, None]  # (B, S, S)
    dcy = cy[:, None, :] - cy[:, :, None]
    center_dist = (dcx.square() + dcy.square() + eps).sqrt()

    # Minimum Euclidean distance among all 4 endpoint pairs (i -> j)
    d00 = ((x0[:, None, :] - x0[:, :, None]).square() + (y0[:, None, :] - y0[:, :, None]).square() + eps).sqrt()
    d01 = ((x1[:, None, :] - x0[:, :, None]).square() + (y1[:, None, :] - y0[:, :, None]).square() + eps).sqrt()
    d10 = ((x0[:, None, :] - x1[:, :, None]).square() + (y0[:, None, :] - y1[:, :, None]).square() + eps).sqrt()
    d11 = ((x1[:, None, :] - x1[:, :, None]).square() + (y1[:, None, :] - y1[:, :, None]).square() + eps).sqrt()
    min_ep_dist = d00.minimum(d01).minimum(d10).minimum(d11)
    soft_connect = (-min_ep_dist * (1.0 / 0.06)).exp()

    # Undirected angle alignment & perpendicularity in [0, 1]
    dot = dx[:, :, None] * dx[:, None, :] + dy[:, :, None] * dy[:, None, :]
    crs = dx[:, :, None] * dy[:, None, :] - dy[:, :, None] * dx[:, None, :]
    cos_diff = dot.abs()
    sin_diff = crs.abs()

    # Smooth differentiable segment-crossing indicator using unit chord signed distances
    # s1/s2: signed distances of j's endpoints from line through i
    s1 = dx[:, :, None] * (y0[:, None, :] - y0[:, :, None]) - dy[:, :, None] * (x0[:, None, :] - x0[:, :, None])
    s2 = dx[:, :, None] * (y1[:, None, :] - y0[:, :, None]) - dy[:, :, None] * (x1[:, None, :] - x0[:, :, None])
    # s3/s4: signed distances of i's endpoints from line through j
    s3 = dx[:, None, :] * (y0[:, :, None] - y0[:, None, :]) - dy[:, None, :] * (x0[:, :, None] - x0[:, None, :])
    s4 = dx[:, None, :] * (y1[:, :, None] - y0[:, None, :]) - dy[:, None, :] * (x1[:, :, None] - x0[:, None, :])
    straddle_j = (-(s1 * 25.0).tanh() * (s2 * 25.0).tanh()).relu()
    straddle_i = (-(s3 * 25.0).tanh() * (s4 * 25.0).tanh()).relu()
    soft_cross = straddle_i * straddle_j

    log_len_ratio = ((ln[:, None, :] + 0.05) / (ln[:, :, None] + 0.05)).log()
    eye = Tensor.eye(s, dtype=dtypes.float32).to(tokens.device).reshape(1, s, s).expand(b, s, s)

    return Tensor.stack(
        dcx,
        dcy,
        center_dist,
        min_ep_dist,
        soft_connect,
        cos_diff,
        sin_diff,
        soft_cross,
        log_len_ratio,
        eye,
        dim=-1,
    )


def _masked_softmax(logits: Tensor, valid_k_bool: Tensor, valid_k_f: Tensor) -> Tensor:
    """Exact masked softmax along last axis; guarantees 0.0 weight on padded keys and no NaN."""
    masked_logits = valid_k_bool.where(logits, -1e4)
    w = masked_logits.softmax(axis=-1) * valid_k_f
    denom = w.sum(axis=-1, keepdim=True).clamp(1e-8, 1e9)
    return w / denom


# ---------------------------------------------------------------------------
# 3. Fourier-Feature Curve Encoder + Weight-Tied Looping Stroke Transformer
# ---------------------------------------------------------------------------
class _StrokeSelfAttnBlock:
    """Shared Pre-LN multi-head self-attention + FFN block with geometric edge bias."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, ffn_expand: int = 3):
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = LayerNorm1d(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = LayerNorm1d(d_model)
        hidden = d_model * ffn_expand
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def __call__(
        self,
        x: Tensor,
        edge_bias: Tensor,
        valid_q_bool: Tensor,
        valid_k_bool: Tensor,
        valid_k_f: Tensor,
    ) -> Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, s, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, S, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        logits = (q @ k.transpose(-1, -2)) * self.scale + edge_bias
        attn = _masked_softmax(logits, valid_k_bool, valid_k_f)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(b, s, d)
        x = x + self.out_proj(out)
        x = valid_q_bool.where(x, 0.0)

        ffn = self.fc2(self.fc1(self.norm2(x)).gelu())
        x = x + ffn
        return valid_q_bool.where(x, 0.0)


class StrokeLoopEncoder:
    """Continuous Fourier-feature stroke curve encoder + R weight-tied Transformer loops."""

    def __init__(
        self,
        stroke_dim: int = STROKE_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_freqs: int = 4,
        num_loops: int = 3,
        ffn_expand: int = 3,
        edge_hidden: int = 32,
    ):
        self.stroke_dim = stroke_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_freqs = n_freqs
        self.num_loops = num_loops

        # Fixed non-trainable Fourier frequency bands: [2^0, ..., 2^{K-1}] * pi
        freq_vals = np.array([(2.0 ** k) * math.pi for k in range(n_freqs)], dtype=np.float32)
        self.freqs = Tensor(freq_vals.reshape(1, 1, 1, n_freqs))
        self.freqs.requires_grad = False

        # Continuous Fourier features applied to 8 coord/direction dims: (x0,y0,xm,ym,x1,y1,dx,dy)
        fourier_in_dim = stroke_dim + 8 * 2 * n_freqs
        self.in_fc1 = nn.Linear(fourier_in_dim, d_model)
        self.in_norm = LayerNorm1d(d_model)
        self.in_fc2 = nn.Linear(d_model, d_model)

        # Translation-invariant pairwise structural edge bias MLP
        self.edge_fc1 = nn.Linear(EDGE_FEAT_DIM, edge_hidden)
        self.edge_fc2 = nn.Linear(edge_hidden, n_heads)

        # Weight-tied Transformer loop block + tiny per-loop step embeddings & edge scales
        self.loop_block = _StrokeSelfAttnBlock(d_model=d_model, n_heads=n_heads, ffn_expand=ffn_expand)
        self.loop_emb = Tensor.randn(num_loops, d_model) * 0.02
        self.loop_edge_scale = Tensor.ones(num_loops, n_heads)
        self.final_norm = LayerNorm1d(d_model)

    def __call__(self, stroke_tokens: Tensor, stroke_mask: Tensor) -> Tensor:
        b, s, _ = stroke_tokens.shape
        valid_bool = _as_bool_mask(stroke_mask)  # (B, S)
        valid_q = valid_bool.reshape(b, s, 1)
        valid_k = valid_bool.reshape(b, 1, 1, s)
        valid_k_f = valid_k.cast(dtypes.float32)

        # Zero out padded tokens immediately so arbitrary junk values never leak
        tok = valid_q.where(stroke_tokens, 0.0)

        # Map 2D coords [0, 1] -> [-1, 1]; keep unit directions (dx, dy) in [-1, 1]
        coords = tok[:, :, :6] * 2.0 - 1.0
        dirs = tok[:, :, 6:8]
        cont = coords.cat(dirs, dim=-1).reshape(b, s, 8, 1)  # (B, S, 8, 1)
        phases = cont * self.freqs  # (B, S, 8, K)
        fourier = phases.sin().cat(phases.cos(), dim=-1).reshape(b, s, 8 * 2 * self.n_freqs)
        feat = tok.cat(fourier, dim=-1)

        h = self.in_fc2(self.in_norm(self.in_fc1(feat)).gelu())
        h = valid_q.where(h, 0.0)

        # Pairwise geometric edge bias computed once and modulated per loop
        edge_feat = compute_stroke_pair_features(tok)  # (B, S, S, 10)
        edge_bias_base = self.edge_fc2(self.edge_fc1(edge_feat).gelu()).permute(0, 3, 1, 2)  # (B, H, S, S)

        for r in range(self.num_loops):
            step_e = self.loop_emb[r].reshape(1, 1, self.d_model)
            e_scale = self.loop_edge_scale[r].reshape(1, self.n_heads, 1, 1)
            h = valid_q.where(h + step_e, 0.0)
            h = self.loop_block(h, edge_bias_base * e_scale, valid_q, valid_k, valid_k_f).contiguous()

        return valid_q.where(self.final_norm(h), 0.0)


# ---------------------------------------------------------------------------
# 4. Lightweight Stride-1 Visual Anchor CNN Branch + Cross-Attention Fusion
# ---------------------------------------------------------------------------
class _AnisoAnchorBlock:
    """Lightweight ConvNeXtV2-style anisotropic block (7x7 / 1x5 / 5x1 DW + GRN)."""

    def __init__(self, dim: int, expand: int = 3, aniso: bool = False):
        self.aniso = aniso
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        if aniso:
            self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim)
            self.dw_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim)
        else:
            self.dw_h = None
            self.dw_v = None
        self.norm = LayerNorm2d(dim)
        hidden = dim * expand
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.grn = GRN(hidden)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def __call__(self, x: Tensor) -> Tensor:
        r = x
        y = self.dw(x)
        if self.aniso and self.dw_h is not None and self.dw_v is not None:
            y = y + self.dw_h(x) + self.dw_v(x)
        y = self.norm(y)
        y = self.grn(self.pw1(y).gelu())
        y = self.pw2(y)
        return r + y


class VisualAnchorCNN:
    """Stride-1 2D soft-mask/SDF anchor encoder outputting ``(B, out_dim, H/8, W/8)``."""

    def __init__(
        self,
        in_ch: int = 4,
        dims: Tuple[int, int, int, int] = (32, 48, 96, 128),
        depths: Tuple[int, int, int] = (2, 2, 3),
    ):
        self.out_dim = dims[3]
        # Stride-1 stem preserves 1-px strokes at native 64x64 resolution
        self.stem_c1 = nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_n1 = LayerNorm2d(dims[0])
        self.stem_c2 = nn.Conv2d(dims[0], dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_n2 = LayerNorm2d(dims[0])

        self.ds1 = (LayerNorm2d(dims[0]), nn.Conv2d(dims[0], dims[1], kernel_size=3, stride=2, padding=1))
        self.st1 = [_AnisoAnchorBlock(dims[1], expand=2, aniso=True) for _ in range(depths[0])]

        self.ds2 = (LayerNorm2d(dims[1]), nn.Conv2d(dims[1], dims[2], kernel_size=3, stride=2, padding=1))
        self.st2 = [_AnisoAnchorBlock(dims[2], expand=3, aniso=True) for _ in range(depths[1])]

        self.ds3 = (LayerNorm2d(dims[2]), nn.Conv2d(dims[2], dims[3], kernel_size=3, stride=2, padding=1))
        self.st3 = [_AnisoAnchorBlock(dims[3], expand=3, aniso=False) for _ in range(depths[2])]

        self.final_norm = LayerNorm2d(dims[3])

        # Resolution-agnostic 2D Fourier positional projection for anchor grid
        self.pos_freqs = Tensor(
            np.array([(2.0 ** k) * math.pi for k in range(3)], dtype=np.float32).reshape(1, 1, 3)
        )
        self.pos_freqs.requires_grad = False
        self.pos_proj = nn.Linear(2 * 2 * 3, dims[3])

    def anchor_pos_emb(self, h: int, w: int, device) -> Tensor:
        xs = Tensor.arange(w, dtype=dtypes.float32).to(device) * (2.0 / max(w - 1, 1)) - 1.0
        ys = Tensor.arange(h, dtype=dtypes.float32).to(device) * (2.0 / max(h - 1, 1)) - 1.0
        gx = xs.reshape(1, w).expand(h, w).reshape(h * w, 1)
        gy = ys.reshape(h, 1).expand(h, w).reshape(h * w, 1)
        xy = gx.cat(gy, dim=-1).reshape(h * w, 2, 1)
        ph = xy * self.pos_freqs
        enc = ph.sin().cat(ph.cos(), dim=-1).reshape(1, h * w, 2 * 2 * 3)
        return self.pos_proj(enc)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.stem_n1(self.stem_c1(x)).gelu()
        x = self.stem_n2(self.stem_c2(x)).gelu()
        for ds, st in ((self.ds1, self.st1), (self.ds2, self.st2), (self.ds3, self.st3)):
            x = ds[1](ds[0](x))
            for blk in st:
                x = blk(x)
        return self.final_norm(x)


class _CrossAttnBlock:
    """Pre-LN multi-head cross-attention + FFN with optional exact key/query masking."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, ffn_expand: int = 2):
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_q = LayerNorm1d(d_model)
        self.norm_kv = LayerNorm1d(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, d_model * 2)
        self.out_proj = nn.Linear(d_model, d_model)
        self.gate = Tensor.full((1, 1, d_model), 0.5)

        self.norm_ffn = LayerNorm1d(d_model)
        hidden = d_model * ffn_expand
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def __call__(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        q_mask: Optional[Tensor] = None,
        k_mask: Optional[Tensor] = None,
    ) -> Tensor:
        b, nq, d = q_in.shape
        nk = kv_in.shape[1]

        q = self.q_proj(self.norm_q(q_in)).reshape(b, nq, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(self.norm_kv(kv_in)).reshape(b, nk, 2, self.n_heads, self.head_dim)
        k = kv[:, :, 0].permute(0, 2, 1, 3)
        v = kv[:, :, 1].permute(0, 2, 1, 3)

        logits = (q @ k.transpose(-1, -2)) * self.scale  # (B, H, Nq, Nk)
        if k_mask is not None:
            kb = _as_bool_mask(k_mask).reshape(b, 1, 1, nk)
            attn = _masked_softmax(logits, kb, kb.cast(dtypes.float32))
        else:
            attn = logits.softmax(axis=-1)

        out = (attn @ v).permute(0, 2, 1, 3).reshape(b, nq, d)
        x = q_in + self.gate.tanh() * self.out_proj(out)

        if q_mask is not None:
            qb = _as_bool_mask(q_mask).reshape(b, nq, 1)
            x = qb.where(x, 0.0)
            x = x + self.fc2(self.fc1(self.norm_ffn(x)).gelu())
            return qb.where(x, 0.0)
        return x + self.fc2(self.fc1(self.norm_ffn(x)).gelu())


# ---------------------------------------------------------------------------
# 5. Complete Dual-Modal Architecture: EpiVectorNet
# ---------------------------------------------------------------------------
class EpiVectorNet:
    """Hybrid Continuous-Curve Stroke-Sequence + Soft-Mask/SDF Dual-Modal Encoder.

    Forward signature:
        ``emb, stroke_desc, stroke_mask = model(img, stroke_tokens, stroke_mask, training=False)``

    Outputs:
        - ``emb``: ``(B, emb_dim)`` L2-normalized embedding after native ``BNNeck1d``.
        - ``stroke_desc``: ``(B, S, stroke_out_dim)`` L2-normalized on valid tokens,
          strictly ``0.0`` on padded tokens (ready for Stage-2 MaxSim reranking).
        - ``stroke_mask``: ``(B, S)`` float32 validity mask in ``{0.0, 1.0}``.
    """

    def __init__(
        self,
        in_ch: int = 4,
        emb_dim: int = 128,
        d_model: int = 128,
        stroke_out_dim: int = 64,
        n_heads: int = 4,
        n_freqs: int = 4,
        num_loops: int = 3,
        ffn_expand: int = 3,
        cnn_dims: Tuple[int, int, int, int] = (32, 48, 96, 128),
        cnn_depths: Tuple[int, int, int] = (2, 2, 3),
    ):
        if cnn_dims[3] != d_model:
            raise ValueError(f"cnn_dims[3]={cnn_dims[3]} must equal d_model={d_model}")
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.stroke_out_dim = stroke_out_dim

        # Stream 1: Thickness-invariant Fourier Curve + Looped Stroke Transformer
        self.stroke_encoder = StrokeLoopEncoder(
            stroke_dim=STROKE_DIM,
            d_model=d_model,
            n_heads=n_heads,
            n_freqs=n_freqs,
            num_loops=num_loops,
            ffn_expand=ffn_expand,
        )

        # Stream 2: Stride-1 Soft-Mask / SDF Visual Anchor CNN
        self.cnn_anchor = VisualAnchorCNN(in_ch=in_ch, dims=cnn_dims, depths=cnn_depths)

        # Bidirectional masked cross-attention fusion
        self.s2v_cross = _CrossAttnBlock(d_model=d_model, n_heads=n_heads, ffn_expand=2)
        self.v2s_cross = _CrossAttnBlock(d_model=d_model, n_heads=n_heads, ffn_expand=2)

        # Masked stroke attention pooling (query + key)
        self.stroke_pool_q = Tensor.randn(1, 1, d_model) * 0.02
        self.stroke_pool_k = nn.Linear(d_model, d_model)

        # Global fusion neck: visual (1x1 + 2x2 avg/max = 10*d) + stroke (mean + max + attn = 3*d)
        fuse_in = d_model * 10 + d_model * 3
        self.head_fc = nn.Linear(fuse_in, emb_dim, bias=False)
        self.bn_neck = BNNeck1d(emb_dim)

        # Per-stroke descriptor projection for Stage-2 masked MaxSim reranking
        self.stroke_desc_proj = nn.Linear(d_model, stroke_out_dim)

    def _masked_stroke_pool(self, h: Tensor, valid_bool: Tensor) -> Tensor:
        b, s, d = h.shape
        qb = valid_bool.reshape(b, s, 1)
        qf = qb.cast(dtypes.float32)
        count = qf.sum(axis=1)  # (B, 1)
        has_any = count > 0.5

        h_clean = qb.where(h, 0.0)
        mean_p = h_clean.sum(axis=1) / count.clamp(1.0, 1e6)
        max_p = has_any.where(qb.where(h_clean, -1e4).max(axis=1), 0.0)

        # Single-query masked attention pooling
        keys = self.stroke_pool_k(h_clean)  # (B, S, D)
        logits = (self.stroke_pool_q * keys).sum(axis=-1) * (1.0 / math.sqrt(d))  # (B, S)
        kb = valid_bool.reshape(b, s)
        attn = _masked_softmax(logits, kb, kb.cast(dtypes.float32)).reshape(b, s, 1)
        attn_p = (attn * h_clean).sum(axis=1)

        return mean_p.cat(max_p, attn_p, dim=-1)  # (B, 3*D)

    def _quad_visual_pool(self, feat: Tensor) -> Tensor:
        # feat: (B, C, H, W) — works for 8x8 (64x64), 12x12 (96x96), etc.
        h, w = feat.shape[2], feat.shape[3]
        hm, wm = max(1, h // 2), max(1, w // 2)
        regions = (
            feat,
            feat[:, :, :hm, :wm],
            feat[:, :, :hm, wm:],
            feat[:, :, hm:, :wm],
            feat[:, :, hm:, wm:],
        )
        pooled: List[Tensor] = []
        for r in regions:
            pooled.append(r.mean(axis=(2, 3)))
            pooled.append(r.max(axis=(2, 3)))
        return pooled[0].cat(*pooled[1:], dim=1)  # (B, 10*C)

    def forward_pre_bn(
        self,
        img: Tensor,
        stroke_tokens: Tensor,
        stroke_mask: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        b = img.shape[0]
        s = stroke_tokens.shape[1]
        valid_bool = _as_bool_mask(stroke_mask)
        valid_f = valid_bool.cast(dtypes.float32)

        # 1. Parallel streams
        s_feat = self.stroke_encoder(stroke_tokens, valid_bool)  # (B, S, D)
        v_map = self.cnn_anchor(img)                             # (B, D, Ha, Wa)
        ha, wa = v_map.shape[2], v_map.shape[3]
        v_tok = v_map.reshape(b, self.d_model, ha * wa).permute(0, 2, 1)  # (B, Ha*Wa, D)
        v_tok = v_tok + self.cnn_anchor.anchor_pos_emb(ha, wa, device=img.device)

        # 2. Bidirectional masked cross-attention fusion
        s_fused = self.s2v_cross(s_feat, v_tok, q_mask=valid_bool, k_mask=None)
        v_fused = self.v2s_cross(v_tok, s_feat, q_mask=None, k_mask=valid_bool)
        v_fused_map = v_fused.permute(0, 2, 1).reshape(b, self.d_model, ha, wa)

        # 3. Pool both streams & fuse -> pre-BN embedding
        v_pool = self._quad_visual_pool(v_fused_map)
        s_pool = self._masked_stroke_pool(s_fused, valid_bool)
        pre_bn = self.head_fc(v_pool.cat(s_pool, dim=-1))

        # 4. Per-stroke descriptor head for Stage-2 MaxSim (exact 0 on padding)
        sb = valid_bool.reshape(b, s, 1)
        raw_desc = self.stroke_desc_proj(s_fused)
        desc_norm = l2_norm(raw_desc)
        stroke_desc = sb.where(desc_norm, 0.0)
        return pre_bn, stroke_desc, valid_f

    def __call__(
        self,
        img: Tensor,
        stroke_tokens: Tensor,
        stroke_mask: Tensor,
        training: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        pre_bn, stroke_desc, valid_f = self.forward_pre_bn(img, stroke_tokens, stroke_mask)
        emb = l2_norm(self.bn_neck(pre_bn, training=training))
        return emb, stroke_desc, valid_f

    def bn_updates(self) -> List[Tensor]:
        return self.bn_neck._pending_updates

    def trainable_parameters(self) -> List[Tensor]:
        """Return trainable parameter tensors (excludes requires_grad=False buffers)."""
        return [p for p in get_parameters(self) if getattr(p, "requires_grad", None) is not False]

    def non_trainable_buffers(self) -> List[Tensor]:
        """Return fixed/running-stat buffers excluded from optimizer updates."""
        return [p for p in get_parameters(self) if getattr(p, "requires_grad", None) is False]

    def param_breakdown(self) -> Dict[str, int]:
        def _cnt_train(mod) -> int:
            return int(
                sum(
                    int(p.numel())
                    for p in get_parameters(mod)
                    if getattr(p, "requires_grad", None) is not False
                )
            )

        bd = {
            "stroke_encoder": _cnt_train(self.stroke_encoder),
            "cnn_anchor": _cnt_train(self.cnn_anchor),
            "s2v_cross": _cnt_train(self.s2v_cross),
            "v2s_cross": _cnt_train(self.v2s_cross),
            "stroke_pool": _cnt_train([self.stroke_pool_q, self.stroke_pool_k]),
            "head_fc": _cnt_train(self.head_fc),
            "bn_neck": _cnt_train([self.bn_neck.weight, self.bn_neck.bias]),
            "stroke_desc_proj": _cnt_train(self.stroke_desc_proj),
        }
        bd["trainable"] = sum(bd.values())
        bd["buffers"] = int(sum(int(p.numel()) for p in self.non_trainable_buffers()))
        bd["total"] = bd["trainable"] + bd["buffers"]
        return bd

    def param_count(self, include_buffers: bool = False) -> int:
        bd = self.param_breakdown()
        return bd["total"] if include_buffers else bd["trainable"]


# ---------------------------------------------------------------------------
# 6. Stage-2 Masked Stroke-to-Stroke MaxSim Reranking (NumPy)
# ---------------------------------------------------------------------------
def _safe_unit_norm(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    m_b = np.asarray(mask) > 0.5
    nrm = np.linalg.norm(x_f, axis=-1, keepdims=True)
    out = np.where(m_b[..., None], x_f / np.maximum(nrm, 1e-8), 0.0)
    return out.astype(np.float32, copy=False)


def _masked_maxsim_pair(
    q: np.ndarray,
    qm: np.ndarray,
    g: np.ndarray,
    gm: np.ndarray,
    symmetric: bool,
) -> float:
    nq = int(qm.sum())
    ng = int(gm.sum())
    if nq == 0 or ng == 0:
        return 0.0
    sim = q @ g.T  # (S_q, S_g)
    q2g_sim = np.where(gm[None, :], sim, -1e9)
    q2g = float(q2g_sim.max(axis=1)[qm].mean())
    if not symmetric:
        return q2g
    g2q_sim = np.where(qm[:, None], sim, -1e9)
    g2q = float(g2q_sim.max(axis=0)[gm].mean())
    return 0.5 * (q2g + g2q)


def masked_stroke_maxsim(
    q_tokens: np.ndarray,
    q_mask: np.ndarray,
    g_tokens: np.ndarray,
    g_mask: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Compute masked Stage-2 stroke-to-stroke MaxSim (symmetric Chamfer by default).

    Padded stroke tokens have literally zero influence on the similarity score, and
    pairs where either glyph has zero valid strokes return ``0.0``.

    Supports:
      - single pair:   ``(S, D)`` vs ``(S, D)``       -> scalar ``np.float32``
      - 1-vs-N pool:   ``(S, D)`` vs ``(N, S, D)``    -> ``(N,)`` float32
      - batched pairs: ``(B, S, D)`` vs ``(B, S, D)`` -> ``(B,)`` float32
    """
    qb = np.asarray(q_mask) > 0.5
    gb = np.asarray(g_mask) > 0.5
    qn = _safe_unit_norm(q_tokens, qb)
    gn = _safe_unit_norm(g_tokens, gb)

    if qn.ndim == 2 and gn.ndim == 2:
        return np.float32(_masked_maxsim_pair(qn, qb, gn, gb, symmetric=symmetric))

    if qn.ndim == 2 and gn.ndim == 3:
        n = gn.shape[0]
        nq = int(qb.sum())
        if nq == 0:
            return np.zeros((n,), dtype=np.float32)
        sim = np.einsum("md,nkd->nmk", qn, gn)  # (N, S_q, S_g)
        ng = gb.sum(axis=1)  # (N,)
        has_g = ng > 0
        q2g_sim = np.where(gb[:, None, :], sim, -1e9)
        q2g = (q2g_sim.max(axis=2) * qb[None, :]).sum(axis=1) / float(nq)
        if symmetric:
            g2q_sim = np.where(qb[None, :, None], sim, -1e9)
            g2q = (g2q_sim.max(axis=1) * gb).sum(axis=1) / np.maximum(ng, 1).astype(np.float32)
            out = 0.5 * (q2g + g2q)
        else:
            out = q2g
        return np.where(has_g, out, 0.0).astype(np.float32)

    if qn.ndim == 3 and gn.ndim == 3 and qn.shape[0] == gn.shape[0]:
        sim = np.einsum("bmd,bkd->bmk", qn, gn)
        nq = qb.sum(axis=1)
        ng = gb.sum(axis=1)
        valid = (nq > 0) & (ng > 0)
        q2g_sim = np.where(gb[:, None, :], sim, -1e9)
        q2g = (q2g_sim.max(axis=2) * qb).sum(axis=1) / np.maximum(nq, 1).astype(np.float32)
        if symmetric:
            g2q_sim = np.where(qb[:, :, None], sim, -1e9)
            g2q = (g2q_sim.max(axis=1) * gb).sum(axis=1) / np.maximum(ng, 1).astype(np.float32)
            out = 0.5 * (q2g + g2q)
        else:
            out = q2g
        return np.where(valid, out, 0.0).astype(np.float32)

    raise ValueError(f"Unsupported shapes for masked_stroke_maxsim: q={qn.shape}, g={gn.shape}")


def masked_stroke_maxsim_matrix(
    q_tokens: np.ndarray,
    q_mask: np.ndarray,
    g_tokens: np.ndarray,
    g_mask: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Compute full ``(N_q, N_g)`` masked stroke MaxSim similarity matrix."""
    n_q = int(q_tokens.shape[0])
    n_g = int(g_tokens.shape[0])
    out = np.empty((n_q, n_g), dtype=np.float32)
    for i in range(n_q):
        out[i] = masked_stroke_maxsim(
            q_tokens[i], q_mask[i], g_tokens, g_mask, symmetric=symmetric
        )
    return out


def rerank_with_stroke_maxsim(
    q_global: np.ndarray,
    g_global: np.ndarray,
    q_tokens: np.ndarray,
    q_mask: np.ndarray,
    g_tokens: np.ndarray,
    g_mask: np.ndarray,
    top_k: int = 50,
    w_stroke: float = 0.45,
    symmetric: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-stage retrieval: fast global cosine -> Stage-2 masked stroke MaxSim rerank."""
    qg = np.asarray(q_global, dtype=np.float32)
    qg = qg / np.maximum(np.linalg.norm(qg, axis=1, keepdims=True), 1e-8)
    gg = np.asarray(g_global, dtype=np.float32)
    gg = gg / np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-8)

    n_q = qg.shape[0]
    k_eff = min(top_k, gg.shape[0])
    out_idx = np.empty((n_q, k_eff), dtype=np.int32)
    out_scr = np.empty((n_q, k_eff), dtype=np.float32)

    sims = qg @ gg.T
    for i in range(n_q):
        cand = np.argpartition(sims[i], -k_eff)[-k_eff:]
        s_glob = sims[i, cand]
        s_stk = masked_stroke_maxsim(
            q_tokens[i], q_mask[i], g_tokens[cand], g_mask[cand], symmetric=symmetric
        )
        fused = (1.0 - w_stroke) * s_glob + w_stroke * s_stk
        order = np.argsort(-fused)
        out_idx[i] = cand[order]
        out_scr[i] = fused[order]
    return out_idx, out_scr
