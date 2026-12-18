//! Pure-Rust Unbalanced Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`) structural matcher.
//!
//! Represents each normalized 64×64 glyph skeleton as a compact attributed stroke graph
//! (`<= 24` topological landmarks + Farthest-Point-Sampled stroke nodes, `283` bytes serialized)
//! equipped with a `4-bit` nibble-packed hybrid Geodesic–Euclidean structural distance matrix $C_{ij}$.
//!
//! Computes elastic topological similarity via a zero-allocation stack-resident entropic
//! Unbalanced Fused Gromov-Wasserstein solver using the Peyré–Cuturi–Solomon rank-2
//! gradient decomposition and underflow-safe KL-relaxed Sinkhorn scaling.

use crate::preprocess::BinaryMask;
use crate::topo::{
    compute_stroke_tangent_field, extract_holes, prepare_topo_canvas_and_skeleton,
    rutovitz_crossing_number, TOPO_CANVAS_SIZE,
};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI};

/// Maximum number of attributed stroke nodes per glyph graph.
pub const MAX_FGW_NODES: usize = 24;
/// Number of upper-triangular entries in the `24 × 24` structural distance matrix (`24 * 23 / 2 = 276`).
pub const FGW_DIST_UPPER_LEN: usize = MAX_FGW_NODES * (MAX_FGW_NODES - 1) / 2;
/// Packed `4-bit` nibble byte count for `dist_upper` (`276 / 2 = 138` bytes).
pub const FGW_DIST_PACKED_LEN: usize = FGW_DIST_UPPER_LEN / 2;
/// Quantization step for `4-bit` structural distances (`0..=15` representing `[0.0, 2.25]`).
pub const FGW_DIST_STEP: f32 = 0.15;
/// Fixed serialized byte size of a `StrokeGraph` (`1 + 24*6 + 138 = 283` bytes).
pub const STROKE_GRAPH_BYTES: usize = 1 + MAX_FGW_NODES * 6 + FGW_DIST_PACKED_LEN;
const FGW_MAT_CAP: usize = MAX_FGW_NODES * MAX_FGW_NODES;

/// Stroke node role codes stored in `nodes[i][4]`.
pub const ROLE_STROKE: i8 = 0;
pub const ROLE_ENDPOINT: i8 = 1;
pub const ROLE_JUNCTION: i8 = 2;
pub const ROLE_LOOP: i8 = 3;

const MAX_LOOP_NODES: usize = 4;
const MAX_JUNCTION_NODES: usize = 9;
const MAX_LANDMARK_NODES: usize = 18;
const LANDMARK_MERGE_DIST_SQ: f32 = 3.5 * 3.5;
const FPS_MIN_DIST_SQ: f32 = 4.0;

/// Compact attributed stroke graph (`<= 24` nodes, `283` bytes serialized).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrokeGraph {
    /// Active node count (`0..=24`).
    pub n: u8,
    /// Per-node quantized attributes: `[x_q, y_q, cos2t_q, sin2t_q, role_code, comp_id]`.
    pub nodes: [[i8; 6]; MAX_FGW_NODES],
    /// Upper triangle of hybrid Geodesic–Euclidean structural distance matrix packed into
    /// `4-bit` nibbles (`138` bytes, values `0..=15` representing `[0.0, 2.25]` in `0.15` steps).
    pub dist_upper: [u8; FGW_DIST_PACKED_LEN],
}

impl Default for StrokeGraph {
    fn default() -> Self {
        Self {
            n: 0,
            nodes: [[0i8; 6]; MAX_FGW_NODES],
            dist_upper: [0u8; FGW_DIST_PACKED_LEN],
        }
    }
}

/// Upper-triangle flat index for `i < j < MAX_FGW_NODES`.
#[inline]
pub const fn upper_tri_idx(i: usize, j: usize) -> usize {
    i * MAX_FGW_NODES - (i * (i + 1)) / 2 + (j - i - 1)
}

impl StrokeGraph {
    /// Store a `4-bit` quantized distance (`0..=15`) at upper-triangle entry `(i, j)` (`i < j`).
    #[inline]
    pub fn set_dist_q(&mut self, i: usize, j: usize, q: u8) {
        debug_assert!(i < j && j < MAX_FGW_NODES);
        let k = upper_tri_idx(i, j);
        let q4 = q.min(15);
        let slot = &mut self.dist_upper[k >> 1];
        if (k & 1) == 0 {
            *slot = (*slot & 0xF0) | q4;
        } else {
            *slot = (*slot & 0x0F) | (q4 << 4);
        }
    }

    /// Retrieve the symmetric dequantized hybrid structural distance $C_{ij} \in [0.0, 2.25]$.
    #[inline]
    pub fn dist(&self, i: usize, j: usize) -> f32 {
        match i.cmp(&j) {
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Less => {
                let k = upper_tri_idx(i, j);
                let b = self.dist_upper[k >> 1];
                let q = if (k & 1) == 0 { b & 0x0F } else { b >> 4 };
                q as f32 * FGW_DIST_STEP
            }
            std::cmp::Ordering::Greater => {
                let k = upper_tri_idx(j, i);
                let b = self.dist_upper[k >> 1];
                let q = if (k & 1) == 0 { b & 0x0F } else { b >> 4 };
                q as f32 * FGW_DIST_STEP
            }
        }
    }

    /// Serialize into a fixed-size `283`-byte array.
    pub fn to_bytes(&self, out: &mut [u8; STROKE_GRAPH_BYTES]) {
        out[0] = self.n;
        let mut pos = 1;
        for node in &self.nodes {
            for &v in node {
                out[pos] = v as u8;
                pos += 1;
            }
        }
        out[pos..pos + FGW_DIST_PACKED_LEN].copy_from_slice(&self.dist_upper);
    }

    /// Deserialize from a fixed-size `283`-byte slice.
    pub fn from_bytes(src: &[u8; STROKE_GRAPH_BYTES]) -> Self {
        let n = src[0].min(MAX_FGW_NODES as u8);
        let mut nodes = [[0i8; 6]; MAX_FGW_NODES];
        let mut pos = 1;
        for node in &mut nodes {
            for v in node.iter_mut() {
                *v = src[pos] as i8;
                pos += 1;
            }
        }
        let mut dist_upper = [0u8; FGW_DIST_PACKED_LEN];
        dist_upper.copy_from_slice(&src[pos..pos + FGW_DIST_PACKED_LEN]);
        Self {
            n,
            nodes,
            dist_upper,
        }
    }

    /// Return a tight-stretched copy of this `StrokeGraph` whose node coordinates `[x_q, y_q]`,
    /// stroke tangents `(cos 2θ, sin 2θ)`, and hybrid structural distance matrix `dist_upper`
    /// are re-normalized independently along X and Y into `[-0.875, +0.875]^2` (matching a
    /// full-canvas `64×64` pad-4 square glyph).
    ///
    /// Runs in ~200 nanoseconds on the stack with zero heap allocations, enabling aspect-aligned
    /// Stage 2 `U-SG-FGW` matching across narrow woodblock columns and square seals at zero
    /// extra index byte cost.
    pub fn tight_stretch(&self) -> Self {
        let n = (self.n as usize).min(MAX_FGW_NODES);
        if n == 0 {
            return Self::default();
        }

        let mut min_x = i8::MAX;
        let mut max_x = i8::MIN;
        let mut min_y = i8::MAX;
        let mut max_y = i8::MIN;
        for i in 0..n {
            let x = self.nodes[i][0];
            let y = self.nodes[i][1];
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }

        // Target half-extent matches 64x64 pad=4 canvas: (32 - 4) / 32 * 127 = 111.125
        const TARGET_HALF: f32 = 111.125;
        const INV127: f32 = 1.0 / 127.0;

        let span_x = (max_x as f32) - (min_x as f32);
        let span_y = (max_y as f32) - (min_y as f32);
        let mid_x = 0.5 * ((min_x as f32) + (max_x as f32));
        let mid_y = 0.5 * ((min_y as f32) + (max_y as f32));
        let sx = if span_x >= 16.0 {
            (2.0 * TARGET_HALF) / span_x
        } else {
            1.0
        };
        let sy = if span_y >= 16.0 {
            (2.0 * TARGET_HALF) / span_y
        } else {
            1.0
        };

        let mut out = Self {
            n: n as u8,
            nodes: self.nodes,
            dist_upper: [0u8; FGW_DIST_PACKED_LEN],
        };

        let mut orig_xy = [(0.0f32, 0.0f32); MAX_FGW_NODES];
        let mut st_xy = [(0.0f32, 0.0f32); MAX_FGW_NODES];
        for i in 0..n {
            let nd = self.nodes[i];
            let ox = (nd[0] as f32) * INV127;
            let oy = (nd[1] as f32) * INV127;
            orig_xy[i] = (ox, oy);

            let nx_q = (((nd[0] as f32) - mid_x) * sx)
                .round()
                .clamp(-127.0, 127.0) as i8;
            let ny_q = (((nd[1] as f32) - mid_y) * sy)
                .round()
                .clamp(-127.0, 127.0) as i8;
            st_xy[i] = ((nx_q as f32) * INV127, (ny_q as f32) * INV127);

            let (c2_new, s2_new) = if nd[4] == ROLE_LOOP || (nd[2] == 0 && nd[3] == 0) {
                (nd[2], nd[3])
            } else {
                let c2 = (nd[2] as f32) * INV127;
                let s2 = (nd[3] as f32) * INV127;
                let theta = 0.5 * s2.atan2(c2);
                let tx = theta.cos() * sx;
                let ty = theta.sin() * sy;
                let theta_st = ty.atan2(tx);
                let two_t = 2.0 * theta_st;
                (
                    (two_t.cos() * 127.0).round().clamp(-127.0, 127.0) as i8,
                    (two_t.sin() * 127.0).round().clamp(-127.0, 127.0) as i8,
                )
            };

            out.nodes[i] = [nx_q, ny_q, c2_new, s2_new, nd[4], nd[5]];
        }

        for i in 0..n {
            let (oxi, oyi) = orig_xy[i];
            let (sxi, syi) = st_xy[i];
            let ci = self.nodes[i][5];
            for j in (i + 1)..n {
                let (oxj, oyj) = orig_xy[j];
                let (sxj, syj) = st_xy[j];
                let d_e_orig = (oxi - oxj).hypot(oyi - oyj) * 0.5;
                let d_e_st = (sxi - sxj).hypot(syi - syj) * 0.5;

                let c_st = if ci != self.nodes[j][5] {
                    1.09 * d_e_st + 0.135
                } else {
                    let c_orig = self.dist(i, j);
                    (c_orig + (d_e_st - d_e_orig)).clamp(0.0, 2.25)
                };
                let q = (c_st / FGW_DIST_STEP).clamp(0.0, 15.0).round() as u8;
                out.set_dist_q(i, j, q);
            }
        }

        out
    }
}

/// Hyperparameters for the Unbalanced Stroke-Graph FGW (`U-SG-FGW`) solver.
#[derive(Clone, Copy, Debug)]
pub struct FgwConfig {
    /// Trade-off in `[0, 1]` between node feature cost `M` (`1 - alpha`) and GW structural cost (`alpha`).
    pub alpha: f32,
    /// Entropic regularization temperature `eps > 0`.
    pub eps: f32,
    /// Symmetric KL marginal relaxation parameter `tau > 0` (when `partial_query == false`).
    pub tau: f32,
    /// Number of outer Frank-Wolfe / mirror-descent GW linearization iterations.
    pub outer_iters: usize,
    /// Number of inner Unbalanced Sinkhorn scaling iterations per outer step.
    pub sinkhorn_iters: usize,
    /// Similarity decay bandwidth `sigma > 0` mapping `total_cost` to `exp(-total_cost / sigma)`.
    pub sigma: f32,
    /// When `true`, uses asymmetric KL relaxation (`tau_q = 0.90, tau_c = 0.20`) so a sub-glyph
    /// query can align cleanly onto a matching radical inside a larger candidate glyph.
    pub partial_query: bool,
}

impl Default for FgwConfig {
    fn default() -> Self {
        Self {
            alpha: 0.45,
            eps: 0.015,
            tau: 0.35,
            outer_iters: 4,
            sinkhorn_iters: 10,
            sigma: 0.24,
            partial_query: false,
        }
    }
}

/// Smooth skeleton-complexity hubness guard computed from `32×32` skeleton `popcnt` mass ratio.
///
/// Applies zero penalty (`1.0`) for up to `±20%` stroke mass variation (`|ln(r)| <= 0.18`),
/// and smoothly suppresses dense multi-stroke hubs matching sparse/open queries.
#[inline]
pub fn skel_mass_guard(mass_a: u32, mass_b: u32) -> f32 {
    let r = (mass_a.max(1) as f32) / (mass_b.max(1) as f32);
    let excess = (r.ln().abs() - 0.18).max(0.0);
    (-0.50 * excess * excess).exp()
}

#[derive(Clone, Copy)]
struct RawNode {
    x: f32,
    y: f32,
    cos2t: f32,
    sin2t: f32,
    role: i8,
    comp_id: i8,
    anchor: usize,
}

/// Extract a compact attributed `StrokeGraph` from a pre-normalized `64×64` `(canvas, skel)`.
pub fn extract_stroke_graph_from_prepared(canvas: &BinaryMask, skel: &BinaryMask) -> StrokeGraph {
    let w = canvas.width;
    let h = canvas.height;
    if w == 0 || h == 0 || w * h > 4096 {
        return StrokeGraph::default();
    }

    // 1. Collect skeleton pixels and label 8-connected components
    let n_pix = w * h;
    let mut comp_map = vec![0u8; n_pix];
    let mut skel_pixels: Vec<(usize, usize)> = Vec::with_capacity(256);
    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(64);
    let mut comp_counter = 0u8;

    for sy in 0..h {
        let row = sy * w;
        for sx in 0..w {
            let sidx = row + sx;
            if skel.data[sidx] == 0 {
                continue;
            }
            skel_pixels.push((sx, sy));
            if comp_map[sidx] != 0 {
                continue;
            }
            comp_counter = comp_counter.saturating_add(1).min(126);
            comp_map[sidx] = comp_counter;
            queue.clear();
            queue.push_back((sx, sy));
            while let Some((x, y)) = queue.pop_front() {
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let nrow = ny * w;
                    for nx in x_lo..=x_hi {
                        let ni = nrow + nx;
                        if skel.data[ni] != 0 && comp_map[ni] == 0 {
                            comp_map[ni] = comp_counter;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
        }
    }

    if skel_pixels.is_empty() {
        return StrokeGraph::default();
    }

    // 2. Smooth pure-skeleton tangent field (cos 2*theta, sin 2*theta) at every pixel
    let field = compute_stroke_tangent_field(skel, 1.15);
    let sample = |ix: isize, iy: isize| -> f32 {
        let cx = ix.clamp(0, w as isize - 1) as usize;
        let cy = iy.clamp(0, h as isize - 1) as usize;
        field.data[cy * w + cx]
    };
    let tangent_at = |x: usize, y: usize| -> (f32, f32) {
        let xi = x as isize;
        let yi = y as isize;
        let tl = sample(xi - 1, yi - 1);
        let tc = sample(xi, yi - 1);
        let tr = sample(xi + 1, yi - 1);
        let ml = sample(xi - 1, yi);
        let mr = sample(xi + 1, yi);
        let bl = sample(xi - 1, yi + 1);
        let bc = sample(xi, yi + 1);
        let br = sample(xi + 1, yi + 1);
        let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
        let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
        if gx * gx + gy * gy < 1e-10 {
            (0.0, 0.0)
        } else {
            let theta = (gy.atan2(gx) + FRAC_PI_2).rem_euclid(PI);
            let two_t = 2.0 * theta;
            (two_t.cos(), two_t.sin())
        }
    };

    let mut raw_nodes: Vec<RawNode> = Vec::with_capacity(MAX_FGW_NODES);

    // 3a. Loop centroid nodes (up to 4, largest area first)
    let mut holes = extract_holes(canvas);
    holes.sort_by(|a, b| {
        b.area
            .cmp(&a.area)
            .then_with(|| a.cy.total_cmp(&b.cy))
            .then_with(|| a.cx.total_cmp(&b.cx))
    });
    for hl in holes.iter().take(MAX_LOOP_NODES) {
        // Snap loop centroid to nearest skeleton pixel as geodesic anchor
        let mut best_d2 = f32::INFINITY;
        let mut best_anchor = skel_pixels[0].1 * w + skel_pixels[0].0;
        for &(sx, sy) in &skel_pixels {
            let dx = sx as f32 + 0.5 - hl.cx;
            let dy = sy as f32 + 0.5 - hl.cy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_anchor = sy * w + sx;
            }
        }
        let cid = comp_map[best_anchor].saturating_sub(1).min(126) as i8;
        raw_nodes.push(RawNode {
            x: hl.cx,
            y: hl.cy,
            cos2t: 0.0,
            sin2t: 0.0,
            role: ROLE_LOOP,
            comp_id: cid,
            anchor: best_anchor,
        });
    }

    // 3b. Classify skeleton junctions (CN >= 3) and endpoints (CN == 1 or 0)
    let mut junctions: Vec<(u8, usize, usize)> = Vec::new();
    let mut endpoints: Vec<(usize, usize)> = Vec::new();
    for &(sx, sy) in &skel_pixels {
        let cn = rutovitz_crossing_number(skel, sx, sy);
        if cn >= 3 {
            junctions.push((cn, sx, sy));
        } else if cn <= 1 {
            endpoints.push((sx, sy));
        }
    }
    // Prioritize X-crossings (CN >= 4) over T-junctions (CN == 3), then row-major deterministic order
    junctions.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)).then_with(|| a.1.cmp(&b.1)));

    let mut junc_added = 0usize;
    let landmark_start = raw_nodes.len();
    for &(_, sx, sy) in &junctions {
        if junc_added >= MAX_JUNCTION_NODES || raw_nodes.len() >= MAX_LANDMARK_NODES {
            break;
        }
        let xf = sx as f32 + 0.5;
        let yf = sy as f32 + 0.5;
        let too_close = raw_nodes[landmark_start..].iter().any(|nd| {
            let dx = nd.x - xf;
            let dy = nd.y - yf;
            dx * dx + dy * dy < LANDMARK_MERGE_DIST_SQ
        });
        if too_close {
            continue;
        }
        let (c2, s2) = tangent_at(sx, sy);
        let anchor = sy * w + sx;
        let cid = comp_map[anchor].saturating_sub(1).min(126) as i8;
        raw_nodes.push(RawNode {
            x: xf,
            y: yf,
            cos2t: c2,
            sin2t: s2,
            role: ROLE_JUNCTION,
            comp_id: cid,
            anchor,
        });
        junc_added += 1;
    }

    for &(sx, sy) in &endpoints {
        if raw_nodes.len() >= MAX_LANDMARK_NODES {
            break;
        }
        let xf = sx as f32 + 0.5;
        let yf = sy as f32 + 0.5;
        let too_close = raw_nodes[landmark_start..].iter().any(|nd| {
            let dx = nd.x - xf;
            let dy = nd.y - yf;
            dx * dx + dy * dy < LANDMARK_MERGE_DIST_SQ
        });
        if too_close {
            continue;
        }
        let (c2, s2) = tangent_at(sx, sy);
        let anchor = sy * w + sx;
        let cid = comp_map[anchor].saturating_sub(1).min(126) as i8;
        raw_nodes.push(RawNode {
            x: xf,
            y: yf,
            cos2t: c2,
            sin2t: s2,
            role: ROLE_ENDPOINT,
            comp_id: cid,
            anchor,
        });
    }

    // 3c. Fill up to MAX_FGW_NODES via Farthest-Point Sampling (FPS) on skeleton pixels
    let mut min_d2 = vec![f32::INFINITY; skel_pixels.len()];
    if !raw_nodes.is_empty() {
        for (pi, &(sx, sy)) in skel_pixels.iter().enumerate() {
            let xf = sx as f32 + 0.5;
            let yf = sy as f32 + 0.5;
            let mut best = f32::INFINITY;
            for nd in &raw_nodes {
                let dx = xf - nd.x;
                let dy = yf - nd.y;
                let d2 = dx * dx + dy * dy;
                if d2 < best {
                    best = d2;
                }
            }
            min_d2[pi] = best;
        }
    }

    while raw_nodes.len() < MAX_FGW_NODES {
        let best_pi = if raw_nodes.is_empty() {
            // Seed with pixel nearest skeleton midpoint
            skel_pixels.len() / 2
        } else {
            let mut idx = 0usize;
            let mut best_d2 = -1.0f32;
            for (pi, &d2) in min_d2.iter().enumerate() {
                if d2 > best_d2 {
                    best_d2 = d2;
                    idx = pi;
                }
            }
            if best_d2 < FPS_MIN_DIST_SQ {
                break;
            }
            idx
        };

        let (sx, sy) = skel_pixels[best_pi];
        let xf = sx as f32 + 0.5;
        let yf = sy as f32 + 0.5;
        let (c2, s2) = tangent_at(sx, sy);
        let anchor = sy * w + sx;
        let cid = comp_map[anchor].saturating_sub(1).min(126) as i8;
        raw_nodes.push(RawNode {
            x: xf,
            y: yf,
            cos2t: c2,
            sin2t: s2,
            role: ROLE_STROKE,
            comp_id: cid,
            anchor,
        });

        for (pi, &(px, py)) in skel_pixels.iter().enumerate() {
            let dx = px as f32 + 0.5 - xf;
            let dy = py as f32 + 0.5 - yf;
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2[pi] {
                min_d2[pi] = d2;
            }
        }
    }

    // 4. Quantize node attributes
    let n = raw_nodes.len();
    let mut graph = StrokeGraph {
        n: n as u8,
        ..Default::default()
    };
    let half_w = (w as f32) * 0.5;
    let half_h = (h as f32) * 0.5;
    let mut norm_xy = [(0.0f32, 0.0f32); MAX_FGW_NODES];
    for (i, nd) in raw_nodes.iter().enumerate() {
        let xn = ((nd.x / half_w) - 1.0).clamp(-1.0, 1.0);
        let yn = ((nd.y / half_h) - 1.0).clamp(-1.0, 1.0);
        norm_xy[i] = (xn, yn);
        graph.nodes[i] = [
            (xn * 127.0).round().clamp(-127.0, 127.0) as i8,
            (yn * 127.0).round().clamp(-127.0, 127.0) as i8,
            (nd.cos2t * 127.0).round().clamp(-127.0, 127.0) as i8,
            (nd.sin2t * 127.0).round().clamp(-127.0, 127.0) as i8,
            nd.role,
            nd.comp_id,
        ];
    }

    // 5. Fast 8-connected geodesic shortest-path BFS along skeleton for hybrid C_ij
    const INF_GEO: u16 = u16::MAX;
    let mut geo_dist = vec![INF_GEO; n_pix];
    let mut touched: Vec<usize> = Vec::with_capacity(skel_pixels.len());
    let mut bfs_q: VecDeque<usize> = VecDeque::with_capacity(128);
    let canvas_scale = TOPO_CANVAS_SIZE as f32;

    for i in 0..n {
        if i + 1 >= n {
            break;
        }
        // Reset only previously touched skeleton pixels
        for &idx in &touched {
            geo_dist[idx] = INF_GEO;
        }
        touched.clear();
        bfs_q.clear();

        let src = raw_nodes[i].anchor;
        geo_dist[src] = 0;
        touched.push(src);
        bfs_q.push_back(src);

        while let Some(u) = bfs_q.pop_front() {
            let du = geo_dist[u];
            let ux = u % w;
            let uy = u / w;
            let y_lo = uy.saturating_sub(1);
            let y_hi = (uy + 1).min(h - 1);
            let x_lo = ux.saturating_sub(1);
            let x_hi = (ux + 1).min(w - 1);
            for ny in y_lo..=y_hi {
                let nrow = ny * w;
                for nx in x_lo..=x_hi {
                    if nx == ux && ny == uy {
                        continue;
                    }
                    let ni = nrow + nx;
                    if skel.data[ni] == 0 {
                        continue;
                    }
                    let step: u16 = if nx != ux && ny != uy { 14 } else { 10 };
                    let cand = du.saturating_add(step);
                    if cand < geo_dist[ni] {
                        if geo_dist[ni] == INF_GEO {
                            touched.push(ni);
                        }
                        geo_dist[ni] = cand;
                        bfs_q.push_back(ni);
                    }
                }
            }
        }

        let (xi, yi) = norm_xy[i];
        for j in (i + 1)..n {
            let (xj, yj) = norm_xy[j];
            let d_e = (xi - xj).hypot(yi - yj) * 0.5;
            let d_px = geo_dist[raw_nodes[j].anchor];
            let c = if d_px < INF_GEO {
                let d_geo = (d_px as f32 / 10.0) / canvas_scale;
                0.55 * d_e + 0.45 * d_geo.min(2.0)
            } else {
                0.55 * d_e + 0.45 * (1.20 * d_e + 0.30)
            };
            let q = (c / FGW_DIST_STEP).clamp(0.0, 15.0).round() as u8;
            graph.set_dist_q(i, j, q);
        }
    }

    graph
}

/// Extract a compact `StrokeGraph` directly from a raw binary glyph mask.
pub fn extract_stroke_graph(mask: &BinaryMask) -> Option<StrokeGraph> {
    let (canvas, skel, _) = prepare_topo_canvas_and_skeleton(mask)?;
    Some(extract_stroke_graph_from_prepared(&canvas, &skel))
}

/// Unpack a `StrokeGraph`'s `4-bit` upper-triangle distance matrix into dense `C` and `C^2` (`n × n`).
#[inline]
fn unpack_cost_matrix(g: &StrokeGraph, c: &mut [f32; FGW_MAT_CAP], c_sq: &mut [f32; FGW_MAT_CAP]) {
    let n = g.n as usize;
    for i in 0..n {
        c[i * n + i] = 0.0;
        c_sq[i * n + i] = 0.0;
        for j in (i + 1)..n {
            let d = g.dist(i, j);
            let d2 = d * d;
            c[i * n + j] = d;
            c[j * n + i] = d;
            c_sq[i * n + j] = d2;
            c_sq[j * n + i] = d2;
        }
    }
}

/// Fast pure-Rust `exp2(x)` for finite `x` clamped to `[-120.0, 120.0]` (`< 2e-4` relative error).
#[inline(always)]
fn fast_exp2_f32(x: f32) -> f32 {
    let xc = x.clamp(-120.0, 120.0);
    let xi = xc.floor();
    let f = xc - xi;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_1 + f * 0.011_122_2)));
    let scale = f32::from_bits(((xi as i32 + 127) as u32) << 23);
    p * scale
}

/// 4-way unrolled SIMD-friendly `f32` dot product (breaks FP-add loop-carried dependency).
#[inline(always)]
fn dot4_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let ac = a.chunks_exact(4);
    let bc = b.chunks_exact(4);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}

/// Fast pure-Rust `exp(x)` for `x <= 0.0` (`< 2e-4` relative error, auto-vectorizable).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    fast_exp2_f32(x * std::f32::consts::LOG2_E)
}

/// Fast pure-Rust `log2(x)` for strictly positive finite `x` (`< 2e-4` absolute error).
#[inline(always)]
fn fast_log2_pos_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (0.333_333_34 + y2 * 0.2));
    e + ln_m * std::f32::consts::LOG2_E
}

/// Fast pure-Rust `x.powf(p)` for strictly positive finite `x` and `p in (0, 1]`.
#[inline(always)]
fn fast_powf_pos_f32(x: f32, p: f32) -> f32 {
    fast_exp2_f32(p * fast_log2_pos_f32(x))
}

/// Compute the Peyré–Cuturi–Solomon rank-2 GW gradient matrix $G(T)$ (`n1 × n2`) on stack buffers:
/// $G(T) = (C_1^2)(T \mathbf{1})\mathbf{1}^\top + \mathbf{1}(T^\top \mathbf{1})^\top (C_2^2)^\top - 2 C_1 T C_2^\top$.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_gw_gradient(
    n1: usize,
    n2: usize,
    c1: &[f32; FGW_MAT_CAP],
    c1_sq: &[f32; FGW_MAT_CAP],
    c2: &[f32; FGW_MAT_CAP],
    c2_sq: &[f32; FGW_MAT_CAP],
    t_plan: &[f32; FGW_MAT_CAP],
    h_tmp: &mut [f32; FGW_MAT_CAP],
    g_out: &mut [f32; FGW_MAT_CAP],
) {
    let mut p = [0.0f32; MAX_FGW_NODES];
    let mut q = [0.0f32; MAX_FGW_NODES];
    for (i, pi) in p.iter_mut().enumerate().take(n1) {
        let row = &t_plan[i * n2..i * n2 + n2];
        let mut s = 0.0f32;
        for (&v, qj) in row.iter().zip(q[..n2].iter_mut()) {
            s += v;
            *qj += v;
        }
        *pi = s;
    }

    let mut const1 = [0.0f32; MAX_FGW_NODES];
    for (i, c1i) in const1.iter_mut().enumerate().take(n1) {
        let row = &c1_sq[i * n1..i * n1 + n1];
        let mut s = 0.0f32;
        for (&r, &pk) in row.iter().zip(p[..n1].iter()) {
            s += r * pk;
        }
        *c1i = s;
    }

    let mut const2 = [0.0f32; MAX_FGW_NODES];
    for (j, c2j) in const2.iter_mut().enumerate().take(n2) {
        let row = &c2_sq[j * n2..j * n2 + n2];
        let mut s = 0.0f32;
        for (&r, &ql) in row.iter().zip(q[..n2].iter()) {
            s += r * ql;
        }
        *c2j = s;
    }

    // H = C1 * T (n1 x n2), bounds-check-free zip FMA
    for i in 0..n1 {
        let c1_row = &c1[i * n1..i * n1 + n1];
        let h_row = &mut h_tmp[i * n2..i * n2 + n2];
        h_row.fill(0.0);
        for (k, &cik) in c1_row.iter().enumerate() {
            if cik == 0.0 {
                continue;
            }
            let t_row = &t_plan[k * n2..k * n2 + n2];
            for (hj, &tj) in h_row.iter_mut().zip(t_row.iter()) {
                *hj += cik * tj;
            }
        }
    }

    // G[i, j] = const1[i] + const2[j] - 2 * dot(H_row[i], C2_row[j]) (C2 is symmetric)
    for (i, &c1i) in const1.iter().enumerate().take(n1) {
        let h_row = &h_tmp[i * n2..i * n2 + n2];
        let g_row = &mut g_out[i * n2..i * n2 + n2];
        for (j, (g_cell, &c2j)) in g_row.iter_mut().zip(const2[..n2].iter()).enumerate() {
            let c2_row = &c2[j * n2..j * n2 + n2];
            let dot = dot4_f32(h_row, c2_row);
            *g_cell = (c1i + c2j - 2.0 * dot).max(0.0);
        }
    }
}

/// Compute Unbalanced Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`) similarity in `(0, 1]`.
///
/// Runs entirely on fixed-size stack arrays with zero heap allocations.
pub fn usg_fgw_similarity(g1: &StrokeGraph, g2: &StrokeGraph, cfg: &FgwConfig) -> f32 {
    let n1 = (g1.n as usize).min(MAX_FGW_NODES);
    let n2 = (g2.n as usize).min(MAX_FGW_NODES);
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }

    let mut c1 = [0.0f32; FGW_MAT_CAP];
    let mut c1_sq = [0.0f32; FGW_MAT_CAP];
    let mut c2 = [0.0f32; FGW_MAT_CAP];
    let mut c2_sq = [0.0f32; FGW_MAT_CAP];
    unpack_cost_matrix(g1, &mut c1, &mut c1_sq);
    unpack_cost_matrix(g2, &mut c2, &mut c2_sq);

    // Build node feature cost matrix M (n1 x n2)
    let mut m_cost = [0.0f32; FGW_MAT_CAP];
    let inv127 = 1.0f32 / 127.0;
    for i in 0..n1 {
        let a = g1.nodes[i];
        let x1 = a[0] as f32 * inv127;
        let y1 = a[1] as f32 * inv127;
        let cos1 = a[2] as f32 * inv127;
        let sin1 = a[3] as f32 * inv127;
        let r1 = a[4];
        let m_row = &mut m_cost[i * n2..i * n2 + n2];
        for (j, m_cell) in m_row.iter_mut().enumerate().take(n2) {
            let b = g2.nodes[j];
            let x2 = b[0] as f32 * inv127;
            let y2 = b[1] as f32 * inv127;
            let cos2 = b[2] as f32 * inv127;
            let sin2 = b[3] as f32 * inv127;
            let r2 = b[4];

            let dx = x1 - x2;
            let dy = y1 - y2;
            let d_xy = (dx * dx + dy * dy) * 0.25;

            let d_orient = if r1 == ROLE_LOOP || r2 == ROLE_LOOP {
                0.15
            } else {
                let dc = cos1 - cos2;
                let ds = sin1 - sin2;
                0.25 * (dc * dc + ds * ds)
            };

            let d_role = if r1 == r2 {
                0.0
            } else if (r1 == ROLE_LOOP) != (r2 == ROLE_LOOP) {
                0.75
            } else {
                0.35
            };

            *m_cell = 0.36 * d_xy + 0.40 * d_orient + 0.24 * d_role;
        }
    }

    let a_val = 1.0f32 / n1 as f32;
    let b_val = 1.0f32 / n2 as f32;
    let inv_geom_n = (a_val * b_val).sqrt();

    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let one_m_alpha = 1.0 - alpha;
    let eps = cfg.eps.max(1e-3);
    let (tau_q, tau_c) = if cfg.partial_query {
        (0.65f32, 0.14f32)
    } else {
        (cfg.tau.max(1e-3), cfg.tau.max(1e-3))
    };
    let rho_q = tau_q / (tau_q + eps);
    let rho_c = tau_c / (tau_c + eps);

    // Initialize coupling T = a (x) b
    let mut t_plan = [0.0f32; FGW_MAT_CAP];
    let init_val = a_val * b_val;
    for v in &mut t_plan[..n1 * n2] {
        *v = init_val;
    }

    let mut g_grad = [0.0f32; FGW_MAT_CAP];
    let mut h_tmp = [0.0f32; FGW_MAT_CAP];
    let mut k_mat = [0.0f32; FGW_MAT_CAP];
    let mut u = [1.0f32; MAX_FGW_NODES];
    let mut v = [1.0f32; MAX_FGW_NODES];
    let mut ktu_buf = [0.0f32; MAX_FGW_NODES];
    let neg_inv_eps = -1.0 / eps;

    let outer = cfg.outer_iters.max(1);
    let inner = cfg.sinkhorn_iters.max(1);

    for iter in 0..outer {
        if iter == 0 {
            // Iter 0: feature-guided OT warm start so GW gradient starts near true correspondence
            for (k_cell, &mc) in k_mat[..n1 * n2].iter_mut().zip(m_cost[..n1 * n2].iter()) {
                let expo = (mc * neg_inv_eps).clamp(-45.0, 0.0);
                *k_cell = fast_exp_f32(expo) * inv_geom_n;
            }
        } else {
            compute_gw_gradient(
                n1,
                n2,
                &c1,
                &c1_sq,
                &c2,
                &c2_sq,
                &t_plan,
                &mut h_tmp,
                &mut g_grad,
            );

            let mut cur_mass = 0.0f32;
            for &tv in &t_plan[..n1 * n2] {
                cur_mass += tv;
            }
            let alpha_inv_m = alpha / cur_mass.max(1e-6);

            // Reference-scaled Gibbs kernel K_ij = exp(-L_ij / eps) / sqrt(n1 * n2)
            // ensures exact unit transported mass (m = 1.0) on identical zero-cost diagonals.
            for ((k_cell, &mc), &gg) in k_mat[..n1 * n2]
                .iter_mut()
                .zip(m_cost[..n1 * n2].iter())
                .zip(g_grad[..n1 * n2].iter())
            {
                let l_val = one_m_alpha * mc + alpha_inv_m * gg;
                let expo = (l_val * neg_inv_eps).clamp(-45.0, 0.0);
                *k_cell = fast_exp_f32(expo) * inv_geom_n;
            }
        }

        u[..n1].fill(1.0);
        v[..n2].fill(1.0);
        for _ in 0..inner {
            for (i, ui) in u.iter_mut().enumerate().take(n1) {
                let k_row = &k_mat[i * n2..i * n2 + n2];
                let kv = dot4_f32(k_row, &v[..n2]);
                *ui = fast_powf_pos_f32(a_val / kv.max(1e-30), rho_q);
            }
            // Row-major K^T * u accumulation for contiguous SIMD FMA
            ktu_buf[..n2].fill(0.0);
            for (i, &ui) in u.iter().enumerate().take(n1) {
                let k_row = &k_mat[i * n2..i * n2 + n2];
                for (acc, &kij) in ktu_buf[..n2].iter_mut().zip(k_row.iter()) {
                    *acc += kij * ui;
                }
            }
            for (vj, &ktu) in v[..n2].iter_mut().zip(ktu_buf[..n2].iter()) {
                *vj = fast_powf_pos_f32(b_val / ktu.max(1e-30), rho_c);
            }
        }

        // Update coupling with damping after the warm-start step for smooth GW convergence
        let step_w = if iter == 0 { 1.0f32 } else { 0.70f32 };
        let keep_w = 1.0 - step_w;
        for (i, &ui) in u.iter().enumerate().take(n1) {
            let k_row = &k_mat[i * n2..i * n2 + n2];
            let t_row = &mut t_plan[i * n2..i * n2 + n2];
            let s_ui = step_w * ui;
            for ((t_cell, &kij), &vj) in t_row.iter_mut().zip(k_row.iter()).zip(v[..n2].iter()) {
                *t_cell = keep_w * *t_cell + s_ui * kij * vj;
            }
        }
    }

    // Recompute exact GW gradient at final coupling T
    compute_gw_gradient(
        n1,
        n2,
        &c1,
        &c1_sq,
        &c2,
        &c2_sq,
        &t_plan,
        &mut h_tmp,
        &mut g_grad,
    );

    let mut mass = 0.0f32;
    let mut feat_sum = 0.0f32;
    let mut gw_sum = 0.0f32;
    for idx in 0..(n1 * n2) {
        let tij = t_plan[idx];
        mass += tij;
        feat_sum += m_cost[idx] * tij;
        gw_sum += g_grad[idx] * tij;
    }

    if !mass.is_finite() || mass < 1e-8 {
        return 0.0;
    }

    let feat_cost = (feat_sum / mass).max(0.0);
    let gw_cost = (0.5 * gw_sum / (mass * mass)).max(0.0);
    let mass_deficit = (1.0 - mass).max(0.0);
    let mass_pen = 0.20 * mass_deficit * mass_deficit;
    let total_cost = one_m_alpha * feat_cost + alpha * gw_cost + mass_pen;

    let sigma = cfg.sigma.max(1e-4);
    let sim = (-total_cost / sigma).exp();
    if sim.is_finite() {
        sim.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_structured_glyph(shift_lower_x: isize) -> BinaryMask {
        // Two-part character: enclosed upper box + lower vertical-and-branches stem
        let mut m = BinaryMask::zeros(64, 64);
        // Upper enclosed box (x: 16..48, y: 8..28)
        for x in 16..48 {
            for y in 8..11 {
                m.set(x, y, true);
            }
            for y in 25..28 {
                m.set(x, y, true);
            }
        }
        for y in 8..28 {
            for x in 16..19 {
                m.set(x, y, true);
            }
            for x in 45..48 {
                m.set(x, y, true);
            }
        }
        // Lower stem + horizontal crossbar + legs (optionally shifted horizontally)
        let sx = |x: isize| (x + shift_lower_x).clamp(4, 59) as usize;
        for y in 28..56 {
            for dx in -1..=1 {
                m.set(sx(32 + dx), y, true);
            }
        }
        for x in 16..48 {
            for dy in 0..3 {
                m.set(sx(x), 40 + dy, true);
            }
        }
        for i in 0..14isize {
            for dx in 0..2 {
                m.set(sx(30 - i + dx), (42 + i) as usize, true);
                m.set(sx(34 + i - dx), (42 + i) as usize, true);
            }
        }
        m
    }

    fn make_dense_crosshatch_glyph() -> BinaryMask {
        let mut m = BinaryMask::zeros(64, 64);
        for k in 0..4 {
            let pos = 10 + k * 14;
            for t in 8..56 {
                for d in 0..3 {
                    if pos + d < 60 {
                        m.set(t, pos + d, true);
                        m.set(pos + d, t, true);
                    }
                }
            }
        }
        m
    }

    #[test]
    fn test_fgw_identical_graph_high_similarity_and_serialization() {
        assert_eq!(MAX_FGW_NODES, 24);
        assert_eq!(FGW_DIST_PACKED_LEN, 138);
        assert_eq!(STROKE_GRAPH_BYTES, 283);

        let mask = make_structured_glyph(0);
        let g = extract_stroke_graph(&mask).unwrap();
        assert!(g.n >= 12 && g.n <= MAX_FGW_NODES as u8);

        let mut buf = [0u8; STROKE_GRAPH_BYTES];
        g.to_bytes(&mut buf);
        let g2 = StrokeGraph::from_bytes(&buf);
        assert_eq!(g, g2);

        let sim = usg_fgw_similarity(&g, &g2, &FgwConfig::default());
        assert!(
            sim > 0.95,
            "identical stroke graph must score > 0.95, got {sim:.4}"
        );
    }

    #[test]
    fn test_fgw_elastic_warp_beats_unrelated_crosshatch() {
        let base = make_structured_glyph(0);
        // Elastically shift the lower radical right by ~16% of width while preserving topology
        let warped = make_structured_glyph(9);
        let unrelated = make_dense_crosshatch_glyph();

        let g_base = extract_stroke_graph(&base).unwrap();
        let g_warp = extract_stroke_graph(&warped).unwrap();
        let g_unrel = extract_stroke_graph(&unrelated).unwrap();

        let cfg = FgwConfig::default();
        let sim_warp = usg_fgw_similarity(&g_base, &g_warp, &cfg);
        let sim_unrel = usg_fgw_similarity(&g_base, &g_unrel, &cfg);

        assert!(
            sim_warp > sim_unrel + 0.12,
            "elastic warp ({sim_warp:.4}) must significantly beat dense crosshatch ({sim_unrel:.4})"
        );
    }

    #[test]
    fn test_fgw_missing_strokes_unbalanced_resilience() {
        let full = make_structured_glyph(0);
        let mut partial = full.clone();
        // Erase ~15% of strokes (right leg below y=44)
        for y in 44..60 {
            for x in 36..58 {
                partial.set(x, y, false);
            }
        }
        let g_full = extract_stroke_graph(&full).unwrap();
        let g_part = extract_stroke_graph(&partial).unwrap();

        let sim = usg_fgw_similarity(&g_full, &g_part, &FgwConfig::default());
        assert!(sim.is_finite());
        assert!(
            sim > 0.70,
            "missing ~15% of strokes must remain high (>0.70), got {sim:.4}"
        );

        let p_cfg = FgwConfig {
            partial_query: true,
            ..Default::default()
        };
        let sim_partial_ot = usg_fgw_similarity(&g_part, &g_full, &p_cfg);
        assert!(sim_partial_ot.is_finite() && sim_partial_ot > 0.70);
    }

    #[test]
    fn test_fgw_speed_300_pairs() {
        let g1 = extract_stroke_graph(&make_structured_glyph(0)).unwrap();
        let g2 = extract_stroke_graph(&make_structured_glyph(6)).unwrap();
        let cfg = FgwConfig::default();

        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..300 {
            acc += usg_fgw_similarity(&g1, &g2, &cfg);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("300 U-SG-FGW pairs (24-node 4-bit): {elapsed_ms:.2} ms");
        assert!(acc > 0.0);

        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 35.0,
            "300 U-SG-FGW pairs took {elapsed_ms:.2} ms (budget < 35 ms)"
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed_ms < 2500.0,
            "300 U-SG-FGW pairs took {elapsed_ms:.2} ms in debug build"
        );
    }

    #[test]
    fn test_skel_mass_guard_thresholds_and_symmetry() {
        // Ratio 1.15 -> |ln(1.15)| ≈ 0.1398 <= 0.18 -> exact 1.0
        let g_near = skel_mass_guard(115, 100);
        assert!(
            (g_near - 1.0).abs() < 1e-6,
            "ratio 1.15 must return 1.0, got {g_near:.6}"
        );
        assert!((g_near - skel_mass_guard(100, 115)).abs() < 1e-6);

        // Ratio 2.5 -> strongly suppressed (< 0.80) and symmetric
        let g_far = skel_mass_guard(250, 100);
        assert!(
            g_far < 0.80,
            "ratio 2.5 must be < 0.80, got {g_far:.6}"
        );
        assert!((g_far - skel_mass_guard(100, 250)).abs() < 1e-6);
    }

    #[test]
    fn test_stroke_graph_tight_stretch_aligns_narrow_and_square_glyphs() {
        // Build a square ~0.92-aspect 4-window glyph and a narrow ~0.46-aspect woodblock column
        // version, then verify tight_stretch boosts U-SG-FGW alignment substantially.
        let draw_box_cross = |w_box: usize, h_box: usize| -> BinaryMask {
            let mut m = BinaryMask::zeros(64, 64);
            let x0 = (64 - w_box) / 2;
            let y0 = (64 - h_box) / 2;
            let x1 = x0 + w_box;
            let y1 = y0 + h_box;
            let xm = (x0 + x1) / 2;
            let ym = (y0 + y1) / 2;
            for y in y0..y1 {
                for x in x0..x0 + 3 {
                    m.set(x, y, true);
                }
                for x in x1 - 3..x1 {
                    m.set(x, y, true);
                }
                for x in xm - 1..xm + 2 {
                    m.set(x, y, true);
                }
            }
            for x in x0..x1 {
                for y in y0..y0 + 3 {
                    m.set(x, y, true);
                }
                for y in ym - 1..ym + 2 {
                    m.set(x, y, true);
                }
                for y in y1 - 3..y1 {
                    m.set(x, y, true);
                }
            }
            m
        };

        let square = draw_box_cross(48, 52); // aspect ≈ 0.92
        let narrow = draw_box_cross(24, 52); // aspect ≈ 0.46

        let g_sq = extract_stroke_graph(&square).unwrap();
        let g_na = extract_stroke_graph(&narrow).unwrap();
        let cfg = FgwConfig::default();

        let sim_lb = usg_fgw_similarity(&g_sq, &g_na, &cfg);
        let g_sq_st = g_sq.tight_stretch();
        let g_na_st = g_na.tight_stretch();
        let sim_st = usg_fgw_similarity(&g_sq_st, &g_na_st, &cfg);

        // Self-identity under tight_stretch remains very high
        let self_st = usg_fgw_similarity(&g_sq, &g_sq_st, &cfg);
        assert!(
            self_st > 0.90,
            "tight_stretch on already-square glyph should stay > 0.90, got {self_st:.4}"
        );
        assert!(
            sim_st > sim_lb + 0.02 && sim_st > 0.85,
            "tight_stretch must boost narrow-vs-square FGW alignment (st={sim_st:.4} vs lb={sim_lb:.4})"
        );
    }
}
