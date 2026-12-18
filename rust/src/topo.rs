//! Multi-scale continuous 8-orientation pure-skeleton stroke-field pyramid, explicit topological
//! invariants (enclosed loops $\beta_1$, Rutovitz skeleton junction degrees, connected components
//! $\beta_0$, center-referenced log-polar radial shape context), elastic sub-part descriptors
//! (4 quadrants + 3 horizontal strips), compact 128-byte `32×32` 1-bit skeleton bitmap, and
//! symmetric `i8` / `4-bit` (`i4`) quantization for edge-ready SIMD scoring.

use crate::preprocess::{
    gaussian_blur_f32, mask_hash_fnv1a, normalize_square_letterbox, normalize_square_stretch,
    skeletonize, tight_bbox, BBox, BinaryMask, GrayImageF32, ThinningMethod,
};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI};

/// Normalized glyph canvas width/height for `TopoSignature` and `StrokeGraph`.
pub const TOPO_CANVAS_SIZE: usize = 64;
/// Padding around tight glyph bounding box inside the 64×64 letterboxed canvas.
pub const TOPO_CANVAS_PAD: usize = 4;
/// Number of undirected stroke tangent orientation bins in `[0, PI)`.
pub const ORIENT_BINS: usize = 8;
/// Spatial pyramid descriptor dimensionality: `(2*2 + 4*4 + 6*6) * 8 = 448`.
pub const PYRAMID_DIM: usize = (2 * 2 + 4 * 4 + 6 * 6) * ORIENT_BINS;
/// Explicit topological + log-polar shape context + global geometry dimensionality (`16 + 20 + 32 + 4 = 72`).
pub const TOPO_DIM: usize = 72;
/// Spatial grid side length (`3×3 = 9` cells) for tight-square quadrant & strip sub-parts.
pub const PART_GRID: usize = 3;
/// Number of sub-part channels (`1` thinned density + `4` Sobel orientation bins).
pub const PART_CHANNELS: usize = 5;
/// Sub-part spatial cell count (`3 * 3 = 9`).
pub const PART_CELLS: usize = PART_GRID * PART_GRID;
/// Sub-part descriptor dimensionality (`5 * 3 * 3 = 45`: `0.45` density + `0.55` 4-orient).
pub const PART_DESC_DIM: usize = PART_CHANNELS * PART_CELLS;
/// Number of overlapping quadrant sub-parts.
pub const QUAD_PARTS: usize = 4;
/// Concatenated quadrant descriptor dimensionality (`4 * 45 = 180`).
pub const QUAD_DIM: usize = QUAD_PARTS * PART_DESC_DIM;
/// Number of overlapping horizontal strip sub-parts.
pub const STRIP_PARTS: usize = 3;
/// Concatenated horizontal strip descriptor dimensionality (`3 * 45 = 135`).
pub const STRIP_DIM: usize = STRIP_PARTS * PART_DESC_DIM;
/// Width/height of the compact `32×32` 1-bit packed skeleton bitmap for Stage 2 Chamfer reranking.
pub const SKEL32_SIZE: usize = 32;
/// Packed byte length of the `32×32` 1-bit skeleton bitmap (`32 * 32 / 8 = 128` bytes).
pub const SKEL32_BYTES: usize = (SKEL32_SIZE * SKEL32_SIZE) / 8;
/// Packed `4-bit` (`i4`, 2 values/byte) byte length of `pyramid` (`448 / 2 = 224` bytes).
pub const PYRAMID_I4_BYTES: usize = PYRAMID_DIM / 2;
/// Packed `4-bit` (`i4`, 2 values/byte) byte length of `topo` (`72 / 2 = 36` bytes).
pub const TOPO_I4_BYTES: usize = TOPO_DIM / 2;
/// Packed `4-bit` (`u4`, 2 values/byte) byte length of a single `45-d` sub-part descriptor
/// (`(45 + 1) / 2 = 23`, padded to `24` bytes for 4-byte alignment; last 3 nibbles zero-padded).
pub const PART_DESC_I4_BYTES: usize = 24;
/// Packed `4-bit` (`u4`) byte length of `quad` (`4 * 24 = 96` bytes).
pub const QUAD_I4_BYTES: usize = QUAD_PARTS * PART_DESC_I4_BYTES;
/// Packed `4-bit` (`u4`) byte length of `strip` (`3 * 24 = 72` bytes).
pub const STRIP_I4_BYTES: usize = STRIP_PARTS * PART_DESC_I4_BYTES;
/// Shift-tolerant `5×7×7` thinned-density + 4-orientation Sobel HOG dimensionality (`245`).
pub const HOG245_DIM: usize = crate::descriptor::DESC_DIM;
/// Packed `4-bit` (`u4`, 2 values/byte) byte length of `hog245` (`(245 + 1) / 2 = 123`, padded to
/// `124` bytes for 4-byte alignment; the last 3 nibbles are zero-padded).
pub const HOG245_U4_BYTES: usize = 124;
/// Total packed `4-bit` coarse descriptor bytes (`224 + 36 + 96 + 72 + 124 = 552` bytes).
pub const COARSE_I4_TOTAL_BYTES: usize =
    PYRAMID_I4_BYTES + TOPO_I4_BYTES + QUAD_I4_BYTES + STRIP_I4_BYTES + HOG245_U4_BYTES;

/// Gentle aspect-ratio compatibility factor guarding tight-stretched descriptors and Stage 2
/// dual-aspect matching:
/// `exp(-0.18 * max(|ln(a_q / a_c)| - 0.72, 0.0)^2)`.
///
/// Zero penalty (`1.0`) up to `exp(0.72) ≈ 2.05×` aspect difference (e.g., narrow `0.45`-aspect
/// woodblock column vs square `0.85`-aspect seal), while cleanly rejecting extreme `一` vs `丨`
/// aspect mismatches.
#[inline]
pub fn aspect_compat(a_q: f32, a_c: f32) -> f32 {
    let r = a_q.max(0.05) / a_c.max(0.05);
    let excess = (r.ln().abs() - 0.72).max(0.0);
    (-0.18 * excess * excess).exp()
}

const MIN_HOLE_AREA: usize = 4;
const PART_CANVAS_SIZE: usize = 32;
const PART_CANVAS_PAD: usize = 2;
const MIN_PART_PIXELS: usize = 4;

/// Extracted enclosed background loop ($\beta_1$ hole) inside a normalized binary glyph canvas.
#[derive(Clone, Debug)]
pub struct HoleInfo {
    pub cx: f32,
    pub cy: f32,
    pub area: usize,
    /// Bounding-box fill ratio `area / (bw * bh)` in `(0, 1]`.
    pub compactness: f32,
    pub pixels: Vec<(usize, usize)>,
}

/// Complete training-free topological + multi-scale oriented stroke-field glyph signature.
#[derive(Clone, Debug)]
pub struct TopoSignature {
    /// Unit-L2 8-orientation soft-binned spatial pyramid (`2×2 + 4×4 + 6×6 = 448-d`, letterbox).
    pub pyramid: [f32; PYRAMID_DIM],
    /// Unit-L2 zero-mean `5×7×7` thinned-density (`0.45`) + 4-orientation Sobel HOG (`0.55`, `245-d`, tight-stretched).
    pub hog245: [f32; HOG245_DIM],
    /// Unit-L2 topological + log-polar radial shape context descriptor (`72-d`, letterbox).
    pub topo: [f32; TOPO_DIM],
    /// 4 overlapping quadrant `5×3×3` zero-mean unit descriptors (`180-d`, tight-stretched `32×32`).
    pub quad: [f32; QUAD_DIM],
    /// Bitmask (`bits 0..3`) of non-empty quadrants.
    pub quad_mask: u8,
    /// 3 overlapping horizontal strip `5×3×3` zero-mean unit descriptors (`135-d`, tight-stretched `32×32`).
    pub strip: [f32; STRIP_DIM],
    /// Bitmask (`bits 0..2`) of non-empty horizontal strips.
    pub strip_mask: u8,
    /// Compact `32×32` 1-bit skeleton bitmap (`2×2` max-pooled from normalized `64×64` skeleton, `128` bytes).
    pub skel32_bits: [u8; SKEL32_BYTES],
    /// Original tight-bbox aspect ratio (`width / height`).
    pub aspect: f32,
    /// Deterministic 64-bit FNV-1a hash of the normalized 64×64 binary canvas.
    pub mask_hash: u64,
}

/// Symmetric `i8`-quantized `TopoSignature` for compact storage and fast `i32` MAC scoring.
#[derive(Clone, Debug)]
pub struct QuantizedTopoSignature {
    pub pyramid_q: [i8; PYRAMID_DIM],
    pub pyramid_scale: f32,
    pub topo_q: [i8; TOPO_DIM],
    pub topo_scale: f32,
    pub quad_q: [i8; QUAD_DIM],
    pub quad_scales: [f32; QUAD_PARTS],
    pub quad_mask: u8,
    pub strip_q: [i8; STRIP_DIM],
    pub strip_scales: [f32; STRIP_PARTS],
    pub strip_mask: u8,
    pub skel32_bits: [u8; SKEL32_BYTES],
    pub aspect: f32,
    pub mask_hash: u64,
}

/// Compact `4-bit` packed quantized `TopoSignature` (`552` B coarse descriptors including `124` B
/// `u4` tight-stretched `hog245` + `96` B `quad` + `72` B `strip` + `128` B `32×32` skeleton bitmap)
/// for edge-ready `EPIDX004` storage.
#[derive(Clone, Debug)]
pub struct QuantizedTopoSignatureI4 {
    pub pyramid_q: [u8; PYRAMID_I4_BYTES],
    pub pyramid_scale: f32,
    pub hog245_u4: [u8; HOG245_U4_BYTES],
    pub hog245_scale: f32,
    pub topo_q: [u8; TOPO_I4_BYTES],
    pub topo_scale: f32,
    pub quad_q: [u8; QUAD_I4_BYTES],
    pub quad_scales: [f32; QUAD_PARTS],
    pub quad_mask: u8,
    pub strip_q: [u8; STRIP_I4_BYTES],
    pub strip_scales: [f32; STRIP_PARTS],
    pub strip_mask: u8,
    pub skel32_bits: [u8; SKEL32_BYTES],
    pub aspect: f32,
    pub mask_hash: u64,
}

/// Normalize a binary mask to a `64×64` aspect-preserving letterboxed canvas (`pad = 4`)
/// and compute its 1-px Zhang-Suen skeleton.
pub fn prepare_topo_canvas_and_skeleton(mask: &BinaryMask) -> Option<(BinaryMask, BinaryMask, f32)> {
    let (canvas, aspect) = normalize_square_letterbox(
        mask,
        TOPO_CANVAS_SIZE,
        TOPO_CANVAS_PAD,
        12,
        135.0 / 255.0,
    )?;
    let mut skel = skeletonize(&canvas, ThinningMethod::ZhangSuen);
    if skel.count_ones() < 8 {
        skel = canvas.clone();
    }
    Some((canvas, skel, aspect))
}

/// Normalize a binary mask to a `64×64` aspect-stretched canvas (`pad = 4`) and compute its
/// 1-px Zhang-Suen skeleton (used by `--multi-aspect` queries to absorb width/height drift).
pub fn prepare_topo_canvas_and_skeleton_stretched(
    mask: &BinaryMask,
) -> Option<(BinaryMask, BinaryMask, f32)> {
    let (canvas, aspect) = normalize_square_stretch(
        mask,
        TOPO_CANVAS_SIZE,
        TOPO_CANVAS_PAD,
        12,
        135.0 / 255.0,
    )?;
    let mut skel = skeletonize(&canvas, ThinningMethod::ZhangSuen);
    if skel.count_ones() < 8 {
        skel = canvas.clone();
    }
    Some((canvas, skel, aspect))
}

/// Downsample a normalized `64×64` 1-px skeleton to `32×32` using `2×2` max-pooling
/// (guaranteeing 1-px strokes never vanish) and pack 8 bits per byte (`128` bytes total).
pub fn pack_skel64_to_32_bits(skel: &BinaryMask) -> [u8; SKEL32_BYTES] {
    let mut bits = [0u8; SKEL32_BYTES];
    let w = skel.width;
    let h = skel.height;
    if w == 0 || h == 0 {
        return bits;
    }
    if w == TOPO_CANVAS_SIZE && h == TOPO_CANVAS_SIZE {
        for dy in 0..SKEL32_SIZE {
            let r0 = (dy * 2) * w;
            let r1 = r0 + w;
            let dst_row = dy * SKEL32_SIZE;
            for dx in 0..SKEL32_SIZE {
                let sx = dx * 2;
                if (skel.data[r0 + sx]
                    | skel.data[r0 + sx + 1]
                    | skel.data[r1 + sx]
                    | skel.data[r1 + sx + 1])
                    != 0
                {
                    let idx = dst_row + dx;
                    bits[idx >> 3] |= 1u8 << (idx & 7);
                }
            }
        }
    } else {
        for sy in 0..h {
            let dy = (sy * SKEL32_SIZE) / h;
            let dst_row = dy * SKEL32_SIZE;
            let row = &skel.data[sy * w..(sy + 1) * w];
            for (sx, &px) in row.iter().enumerate() {
                if px != 0 {
                    let dx = (sx * SKEL32_SIZE) / w;
                    let idx = dst_row + dx;
                    bits[idx >> 3] |= 1u8 << (idx & 7);
                }
            }
        }
    }
    bits
}

/// Unpack a `128`-byte packed `32×32` skeleton bitmap into a reusable `32×32` `BinaryMask`
/// without heap allocation when `dst` is already sized `32×32`.
#[inline]
pub fn unpack_skel32_bits_into(bits: &[u8; SKEL32_BYTES], dst: &mut BinaryMask) {
    if dst.width != SKEL32_SIZE || dst.height != SKEL32_SIZE || dst.data.len() != SKEL32_SIZE * SKEL32_SIZE {
        dst.width = SKEL32_SIZE;
        dst.height = SKEL32_SIZE;
        dst.data.resize(SKEL32_SIZE * SKEL32_SIZE, 0);
    }
    for (byte_idx, &b) in bits.iter().enumerate() {
        let base = byte_idx << 3;
        let dst_chunk = &mut dst.data[base..base + 8];
        if b == 0 {
            dst_chunk.fill(0);
        } else {
            for (bit, slot) in dst_chunk.iter_mut().enumerate() {
                *slot = (b >> bit) & 1;
            }
        }
    }
}

/// Unpack a `128`-byte packed `32×32` skeleton bitmap into a fresh `32×32` `BinaryMask`.
pub fn unpack_skel32_bits(bits: &[u8; SKEL32_BYTES]) -> BinaryMask {
    let mut mask = BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE);
    unpack_skel32_bits_into(bits, &mut mask);
    mask
}

/// Compute the pure thickness-invariant skeleton tangent field `1.00 * gaussian_blur(skel, skel_sigma)`.
pub fn compute_stroke_tangent_field(skel: &BinaryMask, skel_sigma: f32) -> GrayImageF32 {
    gaussian_blur_f32(&skel.to_f32(), skel_sigma)
}

/// Compute the Rutovitz 8-neighbor crossing number `CN = 0.5 * sum_{k=0..7} |p_k - p_{(k+1)%8}|`
/// for a skeleton pixel `(x, y)`.
///
/// - `CN == 1`: stroke endpoint
/// - `CN == 2`: interior stroke continuation
/// - `CN == 3`: T-junction / bifurcation
/// - `CN >= 4`: X-crossing / multi-branch junction
#[inline]
pub fn rutovitz_crossing_number(skel: &BinaryMask, x: usize, y: usize) -> u8 {
    const OFFSETS: [(isize, isize); 8] = [
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
    ];
    let w = skel.width as isize;
    let h = skel.height as isize;
    let mut ring = [0u8; 8];
    for (k, &(dx, dy)) in OFFSETS.iter().enumerate() {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx >= 0 && nx < w && ny >= 0 && ny < h {
            ring[k] = u8::from(skel.data[ny as usize * skel.width + nx as usize] != 0);
        }
    }
    let mut transitions = 0u8;
    for k in 0..8 {
        if ring[k] != ring[(k + 1) & 7] {
            transitions += 1;
        }
    }
    transitions / 2
}

/// Extract enclosed background holes ($\beta_1$) on a binary canvas via 4-connected border
/// flood-fill, ignoring tiny pinholes with `area < 4` pixels.
pub fn extract_holes(canvas: &BinaryMask) -> Vec<HoleInfo> {
    let w = canvas.width;
    let h = canvas.height;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut visited = vec![0u8; w * h];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(w * 2 + h * 2);

    // Seed 4-connected flood-fill from all 4 image borders on background (0) pixels
    for x in 0..w {
        if canvas.data[x] == 0 && visited[x] == 0 {
            visited[x] = 1;
            queue.push_back((x, 0));
        }
        let bot = (h - 1) * w + x;
        if canvas.data[bot] == 0 && visited[bot] == 0 {
            visited[bot] = 1;
            queue.push_back((x, h - 1));
        }
    }
    for y in 0..h {
        let left = y * w;
        if canvas.data[left] == 0 && visited[left] == 0 {
            visited[left] = 1;
            queue.push_back((0, y));
        }
        let right = y * w + (w - 1);
        if canvas.data[right] == 0 && visited[right] == 0 {
            visited[right] = 1;
            queue.push_back((w - 1, y));
        }
    }

    while let Some((x, y)) = queue.pop_front() {
        if x > 0 {
            let ni = y * w + (x - 1);
            if canvas.data[ni] == 0 && visited[ni] == 0 {
                visited[ni] = 1;
                queue.push_back((x - 1, y));
            }
        }
        if x + 1 < w {
            let ni = y * w + (x + 1);
            if canvas.data[ni] == 0 && visited[ni] == 0 {
                visited[ni] = 1;
                queue.push_back((x + 1, y));
            }
        }
        if y > 0 {
            let ni = (y - 1) * w + x;
            if canvas.data[ni] == 0 && visited[ni] == 0 {
                visited[ni] = 1;
                queue.push_back((x, y - 1));
            }
        }
        if y + 1 < h {
            let ni = (y + 1) * w + x;
            if canvas.data[ni] == 0 && visited[ni] == 0 {
                visited[ni] = 1;
                queue.push_back((x, y + 1));
            }
        }
    }

    // Label remaining unvisited interior 0-pixels as enclosed holes
    let mut holes = Vec::new();
    for sy in 1..h.saturating_sub(1) {
        let row = sy * w;
        for sx in 1..w.saturating_sub(1) {
            let sidx = row + sx;
            if canvas.data[sidx] != 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            queue.push_back((sx, sy));
            let mut pixels = Vec::with_capacity(16);
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some((x, y)) = queue.pop_front() {
                pixels.push((x, y));
                sum_x += x as f32 + 0.5;
                sum_y += y as f32 + 0.5;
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

                if x > 0 {
                    let ni = y * w + (x - 1);
                    if canvas.data[ni] == 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x - 1, y));
                    }
                }
                if x + 1 < w {
                    let ni = y * w + (x + 1);
                    if canvas.data[ni] == 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x + 1, y));
                    }
                }
                if y > 0 {
                    let ni = (y - 1) * w + x;
                    if canvas.data[ni] == 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y - 1));
                    }
                }
                if y + 1 < h {
                    let ni = (y + 1) * w + x;
                    if canvas.data[ni] == 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y + 1));
                    }
                }
            }

            if pixels.len() >= MIN_HOLE_AREA {
                let area = pixels.len();
                let bw = (max_x - min_x + 1) as f32;
                let bh = (max_y - min_y + 1) as f32;
                let compactness = (area as f32 / (bw * bh).max(1.0)).clamp(0.0, 1.0);
                holes.push(HoleInfo {
                    cx: sum_x / area as f32,
                    cy: sum_y / area as f32,
                    area,
                    compactness,
                    pixels,
                });
            }
        }
    }

    holes
}

/// L2-normalize a slice in-place. Leaves an all-zero slice unchanged.
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) {
    let mut norm_sq = 0.0f64;
    for &x in v.iter() {
        norm_sq += (x as f64) * (x as f64);
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Accumulate an oriented gradient vote `(mag, b0, b1, w0, w1)` into a `grid × grid × 8`
/// histogram using bilinear interpolation across cell centers.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_bilinear_grid(
    hist: &mut [f32],
    grid: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mag: f32,
    b0: usize,
    b1: usize,
    w0: f32,
    w1: f32,
) {
    let g_f = grid as f32;
    let max_idx = (grid - 1) as f32;
    let u = (((x as f32 + 0.5) * g_f / w as f32) - 0.5).clamp(0.0, max_idx);
    let v = (((y as f32 + 0.5) * g_f / h as f32) - 0.5).clamp(0.0, max_idx);

    let ix0 = u.floor() as usize;
    let iy0 = v.floor() as usize;
    let ix1 = (ix0 + 1).min(grid - 1);
    let iy1 = (iy0 + 1).min(grid - 1);
    let fx = u - ix0 as f32;
    let fy = v - iy0 as f32;

    let m0 = mag * w0;
    let m1 = mag * w1;

    let wt00 = (1.0 - fx) * (1.0 - fy);
    let wt10 = fx * (1.0 - fy);
    let wt01 = (1.0 - fx) * fy;
    let wt11 = fx * fy;

    let c00 = (iy0 * grid + ix0) * ORIENT_BINS;
    hist[c00 + b0] += m0 * wt00;
    hist[c00 + b1] += m1 * wt00;

    let c10 = (iy0 * grid + ix1) * ORIENT_BINS;
    hist[c10 + b0] += m0 * wt10;
    hist[c10 + b1] += m1 * wt10;

    let c01 = (iy1 * grid + ix0) * ORIENT_BINS;
    hist[c01 + b0] += m0 * wt01;
    hist[c01 + b1] += m1 * wt01;

    let c11 = (iy1 * grid + ix1) * ORIENT_BINS;
    hist[c11 + b0] += m0 * wt11;
    hist[c11 + b1] += m1 * wt11;
}

/// Accumulate an isotropic skeleton spatial density vote `val` uniformly across all 8 bins
/// of a `grid × grid × 8` histogram using bilinear spatial interpolation.
#[inline]
fn accumulate_bilinear_uniform(
    hist: &mut [f32],
    grid: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    val_per_bin: f32,
) {
    let g_f = grid as f32;
    let max_idx = (grid - 1) as f32;
    let u = (((x as f32 + 0.5) * g_f / w as f32) - 0.5).clamp(0.0, max_idx);
    let v = (((y as f32 + 0.5) * g_f / h as f32) - 0.5).clamp(0.0, max_idx);

    let ix0 = u.floor() as usize;
    let iy0 = v.floor() as usize;
    let ix1 = (ix0 + 1).min(grid - 1);
    let iy1 = (iy0 + 1).min(grid - 1);
    let fx = u - ix0 as f32;
    let fy = v - iy0 as f32;

    let d00 = val_per_bin * (1.0 - fx) * (1.0 - fy);
    let d10 = val_per_bin * fx * (1.0 - fy);
    let d01 = val_per_bin * (1.0 - fx) * fy;
    let d11 = val_per_bin * fx * fy;

    let c00 = (iy0 * grid + ix0) * ORIENT_BINS;
    let c10 = (iy0 * grid + ix1) * ORIENT_BINS;
    let c01 = (iy1 * grid + ix0) * ORIENT_BINS;
    let c11 = (iy1 * grid + ix1) * ORIENT_BINS;

    for b in 0..ORIENT_BINS {
        hist[c00 + b] += d00;
        hist[c10 + b] += d10;
        hist[c01 + b] += d01;
        hist[c11 + b] += d11;
    }
}

/// Compute the 448-d continuous 8-orientation soft-binned spatial pyramid (`2×2`, `4×4`, `6×6`)
/// from the pure-skeleton tangent field (`1.00 * blur(skel, 1.15)`) plus a small thickness-invariant
/// skeleton spatial density weight (`blur(skel, 1.3)`).
fn compute_oriented_pyramid(field: &GrayImageF32, density: &GrayImageF32) -> [f32; PYRAMID_DIM] {
    let w = field.width;
    let h = field.height;
    let mut g2 = [0.0f32; 2 * 2 * ORIENT_BINS];
    let mut g4 = [0.0f32; 4 * 4 * ORIENT_BINS];
    let mut g6 = [0.0f32; 6 * 6 * ORIENT_BINS];

    if w < 3 || h < 3 {
        return [0.0f32; PYRAMID_DIM];
    }

    let scale_bin = ORIENT_BINS as f32 / PI;
    let dens_per_bin_scale = 0.60f32 / ORIENT_BINS as f32;
    let sample = |ix: isize, iy: isize| -> f32 {
        let cx = ix.clamp(0, w as isize - 1) as usize;
        let cy = iy.clamp(0, h as isize - 1) as usize;
        field.data[cy * w + cx]
    };

    for y in 0..h {
        let yi = y as isize;
        let row = y * w;
        for x in 0..w {
            let xi = x as isize;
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
            let mag = gx.hypot(gy);
            if mag >= 1e-6 {
                let theta = (gy.atan2(gx) + FRAC_PI_2).rem_euclid(PI);
                let bin_f = theta * scale_bin;
                let b_floor = bin_f.floor();
                let b0 = (b_floor as usize) % ORIENT_BINS;
                let b1 = (b0 + 1) % ORIENT_BINS;
                let w1 = bin_f - b_floor;
                let w0 = 1.0 - w1;

                accumulate_bilinear_grid(&mut g2, 2, x, y, w, h, mag, b0, b1, w0, w1);
                accumulate_bilinear_grid(&mut g4, 4, x, y, w, h, mag, b0, b1, w0, w1);
                accumulate_bilinear_grid(&mut g6, 6, x, y, w, h, mag, b0, b1, w0, w1);
            }

            let d = density.data[row + x];
            if d >= 1e-4 {
                let dv = d * dens_per_bin_scale;
                accumulate_bilinear_uniform(&mut g2, 2, x, y, w, h, dv);
                accumulate_bilinear_uniform(&mut g4, 4, x, y, w, h, dv);
                accumulate_bilinear_uniform(&mut g6, 6, x, y, w, h, dv);
            }
        }
    }

    l2_normalize_in_place(&mut g2);
    l2_normalize_in_place(&mut g4);
    l2_normalize_in_place(&mut g6);

    let mut out = [0.0f32; PYRAMID_DIM];
    let mut offset = 0;
    for &v in &g2 {
        out[offset] = v * 0.48;
        offset += 1;
    }
    for &v in &g4 {
        out[offset] = v * 0.60;
        offset += 1;
    }
    for &v in &g6 {
        out[offset] = v * 0.64;
        offset += 1;
    }
    l2_normalize_in_place(&mut out);
    out
}

/// Zero-mean & L2-normalize a contiguous block to target L2 weight (matching `descriptor.rs`).
#[inline]
fn normalize_zero_mean_block(slice: &mut [f32], weight: f32) {
    if slice.is_empty() {
        return;
    }
    let mean = slice.iter().copied().sum::<f32>() / slice.len() as f32;
    let mut sq = 0.0f32;
    for v in slice.iter_mut() {
        *v -= mean;
        sq += *v * *v;
    }
    let norm = sq.sqrt();
    if norm > 1e-6 {
        let scale = weight / norm;
        for v in slice.iter_mut() {
            *v *= scale;
        }
    } else {
        slice.fill(0.0);
    }
}

/// Compute a zero-mean unit-L2 `5 × 3×3 = 45-d` (`0.45 * thinned_density + 0.55 * 4-orient`)
/// sub-part descriptor on a `32×32` tight-stretched canvas (`normalize_square_stretch`).
fn compute_part_hog_45(sub_mask: &BinaryMask) -> Option<[f32; PART_DESC_DIM]> {
    if sub_mask.count_ones() < MIN_PART_PIXELS {
        return None;
    }
    let (canvas, _) = normalize_square_stretch(
        sub_mask,
        PART_CANVAS_SIZE,
        PART_CANVAS_PAD,
        MIN_PART_PIXELS,
        135.0 / 255.0,
    )?;
    let mut skel = skeletonize(&canvas, ThinningMethod::ZhangSuen);
    if skel.count_ones() < MIN_PART_PIXELS {
        skel = canvas.clone();
    }
    let blurred = gaussian_blur_f32(&skel.to_f32(), 1.0);
    let w = blurred.width;
    let h = blurred.height;
    if w < 3 || h < 3 {
        return None;
    }

    let mut out = [0.0f32; PART_DESC_DIM];
    let mut cell_counts = [0.0f32; PART_CELLS];
    let inv_quarter_pi = 4.0f32 / PI;

    for y in 0..h {
        let cy = (y * PART_GRID) / h;
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let row_m = &blurred.data[ym * w..(ym + 1) * w];
        let row_c = &blurred.data[y * w..(y + 1) * w];
        let row_p = &blurred.data[yp * w..(yp + 1) * w];

        for x in 0..w {
            let cx = (x * PART_GRID) / w;
            let cell = cy * PART_GRID + cx;
            cell_counts[cell] += 1.0;

            out[cell] += row_c[x];

            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);

            let gx = (row_m[xp] + 2.0 * row_c[xp] + row_p[xp])
                - (row_m[xm] + 2.0 * row_c[xm] + row_p[xm]);
            let gy = (row_p[xm] + 2.0 * row_p[x] + row_p[xp])
                - (row_m[xm] + 2.0 * row_m[x] + row_m[xp]);

            let mag = gx.hypot(gy);
            if mag > 1e-6 {
                let mut ang = gy.atan2(gx);
                if ang < 0.0 {
                    ang += PI;
                }
                if ang >= PI {
                    ang -= PI;
                }
                let bin_f = ang * inv_quarter_pi;
                let b0 = (bin_f.floor() as usize) & 3;
                let b1 = (b0 + 1) & 3;
                let frac = bin_f - bin_f.floor();
                out[(1 + b0) * PART_CELLS + cell] += (1.0 - frac) * mag;
                out[(1 + b1) * PART_CELLS + cell] += frac * mag;
            }
        }
    }

    for cell in 0..PART_CELLS {
        let inv_c = if cell_counts[cell] > 0.0 {
            1.0 / cell_counts[cell]
        } else {
            0.0
        };
        for ch in 0..PART_CHANNELS {
            out[ch * PART_CELLS + cell] *= inv_c;
        }
    }

    normalize_zero_mean_block(&mut out[0..PART_CELLS], 0.45);
    normalize_zero_mean_block(&mut out[PART_CELLS..PART_DESC_DIM], 0.55);

    let norm_sq: f32 = out.iter().map(|&v| v * v).sum();
    let norm = norm_sq.sqrt();
    if norm <= 1e-6 {
        return None;
    }
    let inv = 1.0 / norm;
    for v in &mut out {
        *v *= inv;
    }
    Some(out)
}

/// Crop a fractional `[x0..x1] × [y0..y1]` sub-region from a tight-cropped glyph mask.
fn crop_fractional(mask: &BinaryMask, x0f: f32, y0f: f32, x1f: f32, y1f: f32) -> BinaryMask {
    let w = mask.width;
    let h = mask.height;
    let x0 = ((x0f * w as f32).floor() as usize).min(w.saturating_sub(1));
    let y0 = ((y0f * h as f32).floor() as usize).min(h.saturating_sub(1));
    let x1 = ((x1f * w as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((y1f * h as f32).ceil() as usize).clamp(y0 + 1, h);
    mask.crop(BBox { x0, y0, x1, y1 })
}

/// Compute the 72-d topological + log-polar shape context + global geometry descriptor.
fn compute_topo_invariants(canvas: &BinaryMask, skel: &BinaryMask, aspect: f32) -> [f32; TOPO_DIM] {
    let w = canvas.width;
    let h = canvas.height;
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let area_f = (w * h).max(1) as f32;

    // 1. Enclosed Loop / Hole Profile (16-d)
    let holes = extract_holes(canvas);
    let mut loop_block = [0.0f32; 16];
    if !holes.is_empty() {
        let beta1 = holes.len();
        let total_hole_area: usize = holes.iter().map(|hl| hl.area).sum();
        let largest_hole_area: usize = holes.iter().map(|hl| hl.area).max().unwrap_or(0);
        let mean_compactness: f32 =
            holes.iter().map(|hl| hl.compactness).sum::<f32>() / beta1 as f32;

        loop_block[0] = (1.0 + beta1 as f32).ln() / 2.5;
        loop_block[1] = (total_hole_area as f32 / area_f).sqrt();

        let cell_area = area_f / 9.0;
        let mut grid3 = [0usize; 9];
        let mut band_counts = [0usize; 3];
        for hl in &holes {
            let band = (((hl.cy / hf) * 3.0).floor() as usize).min(2);
            band_counts[band] += 1;
            for &(px, py) in &hl.pixels {
                let gx = (px * 3 / w).min(2);
                let gy = (py * 3 / h).min(2);
                grid3[gy * 3 + gx] += 1;
            }
        }
        for i in 0..9 {
            loop_block[2 + i] = (grid3[i] as f32 / cell_area).sqrt();
        }
        for b in 0..3 {
            loop_block[11 + b] = (band_counts[b] as f32 / 3.0).min(1.0);
        }
        loop_block[14] = (largest_hole_area as f32 / area_f).sqrt();
        loop_block[15] = mean_compactness;
    }

    // 2. Skeleton Junction-Degree & Component Profile (20-d)
    let mut junc_block = [0.0f32; 20];
    let mut ep_quad = [0usize; 4];
    let mut t_quad = [0usize; 4];
    let mut x_quad = [0usize; 4];
    let mut ep_total = 0usize;
    let mut t_total = 0usize;
    let mut x_total = 0usize;

    let mut skel_pts: Vec<(f32, f32)> = Vec::with_capacity(256);
    let mut sum_sx = 0.0f32;
    let mut sum_sy = 0.0f32;

    for y in 0..h {
        let row = y * w;
        let qy = usize::from(y * 2 >= h);
        for x in 0..w {
            if skel.data[row + x] == 0 {
                continue;
            }
            let xf = x as f32 + 0.5;
            let yf = y as f32 + 0.5;
            skel_pts.push((xf, yf));
            sum_sx += xf;
            sum_sy += yf;

            let cn = rutovitz_crossing_number(skel, x, y);
            let qx = usize::from(x * 2 >= w);
            let qidx = qy * 2 + qx;
            match cn {
                1 => {
                    ep_quad[qidx] += 1;
                    ep_total += 1;
                }
                3 => {
                    t_quad[qidx] += 1;
                    t_total += 1;
                }
                c if c >= 4 => {
                    x_quad[qidx] += 1;
                    x_total += 1;
                }
                _ => {}
            }
        }
    }

    for q in 0..4 {
        junc_block[q] = (ep_quad[q] as f32 / 6.0).min(1.0);
        junc_block[5 + q] = (t_quad[q] as f32 / 6.0).min(1.0);
        junc_block[10 + q] = (x_quad[q] as f32 / 4.0).min(1.0);
    }
    junc_block[4] = (ep_total as f32 / 20.0).min(1.0);
    junc_block[9] = (t_total as f32 / 20.0).min(1.0);
    junc_block[14] = (x_total as f32 / 12.0).min(1.0);

    // Connected components (beta_0) of skeleton (8-connected)
    let mut visited = vec![0u8; w * h];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(64);
    let mut comp_quad = [0usize; 4];
    let mut beta0 = 0usize;
    for sy in 0..h {
        let row = sy * w;
        for sx in 0..w {
            let sidx = row + sx;
            if skel.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            queue.push_back((sx, sy));
            let mut csum_x = 0.0f32;
            let mut csum_y = 0.0f32;
            let mut cnt = 0usize;
            while let Some((x, y)) = queue.pop_front() {
                csum_x += x as f32 + 0.5;
                csum_y += y as f32 + 0.5;
                cnt += 1;
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let nrow = ny * w;
                    for nx in x_lo..=x_hi {
                        let ni = nrow + nx;
                        if skel.data[ni] != 0 && visited[ni] == 0 {
                            visited[ni] = 1;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            beta0 += 1;
            let ccx = csum_x / cnt.max(1) as f32;
            let ccy = csum_y / cnt.max(1) as f32;
            let qidx = usize::from(ccy * 2.0 >= hf) * 2 + usize::from(ccx * 2.0 >= wf);
            comp_quad[qidx] += 1;
        }
    }
    let comp_denom = (beta0.max(1) as f32).min(4.0);
    for q in 0..4 {
        junc_block[15 + q] = (comp_quad[q] as f32 / comp_denom).min(1.0);
    }
    junc_block[19] = (1.0 + beta0 as f32).ln() / 2.5;

    // 3. Center-Referenced Log-Polar Radial Shape Context (32-d = 4 rings x 8 angular sectors)
    let mut sc_block = [0.0f32; 32];
    let n_pts = skel_pts.len();
    let (cx, cy) = if n_pts > 0 {
        (sum_sx / n_pts as f32, sum_sy / n_pts as f32)
    } else {
        (wf * 0.5, hf * 0.5)
    };
    if n_pts > 0 {
        let mut r_sq_sum = 0.0f32;
        for &(px, py) in &skel_pts {
            let dx = px - cx;
            let dy = py - cy;
            r_sq_sum += dx * dx + dy * dy;
        }
        let r_rms = (r_sq_sum / n_pts as f32).sqrt().max(1.0);
        let ang_scale = 8.0 / (2.0 * PI);
        for &(px, py) in &skel_pts {
            let dx = px - cx;
            let dy = py - cy;
            let r_norm = dx.hypot(dy) / r_rms;
            let ring = if r_norm < 0.45 {
                0usize
            } else if r_norm < 0.90 {
                1usize
            } else if r_norm < 1.50 {
                2usize
            } else {
                3usize
            };
            let ang = dy.atan2(dx).rem_euclid(2.0 * PI);
            let sec_f = ang * ang_scale;
            let s_floor = sec_f.floor();
            let s0 = (s_floor as usize) % 8;
            let s1 = (s0 + 1) % 8;
            let w1 = sec_f - s_floor;
            let w0 = 1.0 - w1;
            sc_block[ring * 8 + s0] += w0;
            sc_block[ring * 8 + s1] += w1;
        }
    }

    // 4. Global Geometry (4-d, thickness-invariant skeleton density)
    let fill_ratio = skel.count_ones() as f32 / area_f;
    let mut glob_block = [
        aspect.max(1e-3).ln().clamp(-1.5, 1.5) / 1.5,
        fill_ratio.sqrt(),
        ((cx / wf) - 0.5) * 2.0,
        ((cy / hf) - 0.5) * 2.0,
    ];

    l2_normalize_in_place(&mut loop_block);
    l2_normalize_in_place(&mut junc_block);
    l2_normalize_in_place(&mut sc_block);
    l2_normalize_in_place(&mut glob_block);

    let mut out = [0.0f32; TOPO_DIM];
    let mut off = 0;
    for &v in &loop_block {
        out[off] = v * 0.48;
        off += 1;
    }
    for &v in &junc_block {
        out[off] = v * 0.45;
        off += 1;
    }
    for &v in &sc_block {
        out[off] = v * 0.68;
        off += 1;
    }
    for &v in &glob_block {
        out[off] = v * 0.30;
        off += 1;
    }
    l2_normalize_in_place(&mut out);
    out
}

/// Extract a complete `TopoSignature` from a pre-normalized `64×64` letterbox `(canvas, skel, aspect)`,
/// an optional pre-computed tight-stretched `64×64` skeleton (`skel_stretched`, used for aspect-normalized
/// `hog245`), and the raw mask (used for tight-cropped `5×3×3` tight-square quadrant & strip sub-parts).
pub fn extract_topo_signature_from_prepared_with_stretched(
    raw_mask: &BinaryMask,
    canvas: &BinaryMask,
    skel: &BinaryMask,
    skel_stretched: Option<&BinaryMask>,
    aspect: f32,
) -> TopoSignature {
    let skel_f = skel.to_f32();
    let field = gaussian_blur_f32(&skel_f, 1.15);
    let density = gaussian_blur_f32(&skel_f, 1.3);
    let pyramid = compute_oriented_pyramid(&field, &density);
    let hog245 = if let Some(st) = skel_stretched {
        crate::descriptor::compute_245_from_skeleton(st)
    } else if (aspect - 1.0).abs() <= 1e-4 {
        crate::descriptor::compute_245_from_skeleton(skel)
    } else {
        match prepare_topo_canvas_and_skeleton_stretched(raw_mask) {
            Some((_, skel_st, _)) => crate::descriptor::compute_245_from_skeleton(&skel_st),
            None => crate::descriptor::compute_245_from_skeleton(skel),
        }
    };
    let topo = compute_topo_invariants(canvas, skel, aspect);
    let skel32_bits = pack_skel64_to_32_bits(skel);
    let mask_hash = mask_hash_fnv1a(canvas);

    let tight = match tight_bbox(raw_mask) {
        Some(bb) => raw_mask.crop(bb),
        None => canvas.clone(),
    };

    // 4 overlapping quadrants (5 × 3×3 = 45-d tight-stretched)
    const QUAD_BOXES: [(f32, f32, f32, f32); QUAD_PARTS] = [
        (0.00, 0.00, 0.55, 0.55),
        (0.45, 0.00, 1.00, 0.55),
        (0.00, 0.45, 0.55, 1.00),
        (0.45, 0.45, 1.00, 1.00),
    ];
    let mut quad = [0.0f32; QUAD_DIM];
    let mut quad_mask = 0u8;
    for (idx, &(x0, y0, x1, y1)) in QUAD_BOXES.iter().enumerate() {
        let sub = crop_fractional(&tight, x0, y0, x1, y1);
        if let Some(desc) = compute_part_hog_45(&sub) {
            let start = idx * PART_DESC_DIM;
            quad[start..start + PART_DESC_DIM].copy_from_slice(&desc);
            quad_mask |= 1u8 << idx;
        }
    }

    // 3 overlapping horizontal strips (5 × 3×3 = 45-d tight-stretched)
    const STRIP_BOXES: [(f32, f32); STRIP_PARTS] = [(0.00, 0.42), (0.29, 0.71), (0.58, 1.00)];
    let mut strip = [0.0f32; STRIP_DIM];
    let mut strip_mask = 0u8;
    for (idx, &(y0, y1)) in STRIP_BOXES.iter().enumerate() {
        let sub = crop_fractional(&tight, 0.0, y0, 1.0, y1);
        if let Some(desc) = compute_part_hog_45(&sub) {
            let start = idx * PART_DESC_DIM;
            strip[start..start + PART_DESC_DIM].copy_from_slice(&desc);
            strip_mask |= 1u8 << idx;
        }
    }

    TopoSignature {
        pyramid,
        hog245,
        topo,
        quad,
        quad_mask,
        strip,
        strip_mask,
        skel32_bits,
        aspect,
        mask_hash,
    }
}

/// Extract a complete `TopoSignature` from a pre-normalized `64×64` `(canvas, skel, aspect)`
/// plus the raw mask (computes stretched `hog245` and tight-stretched `5×3×3` sub-parts).
pub fn extract_topo_signature_from_prepared(
    raw_mask: &BinaryMask,
    canvas: &BinaryMask,
    skel: &BinaryMask,
    aspect: f32,
) -> TopoSignature {
    extract_topo_signature_from_prepared_with_stretched(raw_mask, canvas, skel, None, aspect)
}

/// Extract the 5 shift-tolerant (`DEFAULT_SHIFTS = [(0,0), (-2,0), (2,0), (0,-2), (0,2)]`)
/// `245-d` thinned-density + 4-orientation Sobel HOG query descriptors from a normalized `64×64`
/// 1-px skeleton.
pub fn extract_hog245_shifts(skel: &BinaryMask) -> [[f32; HOG245_DIM]; 5] {
    crate::descriptor::compute_245_shifts_from_skeleton(skel)
}

/// Extract a complete `TopoSignature` from a raw binary glyph mask.
pub fn extract_topo_signature(mask: &BinaryMask) -> Option<TopoSignature> {
    let (canvas, skel, aspect) = prepare_topo_canvas_and_skeleton(mask)?;
    Some(extract_topo_signature_from_prepared(
        mask, &canvas, &skel, aspect,
    ))
}

/// Symmetrically quantize a floating-point slice into `i8` (`[-127, 127]`), returning the
/// dequantization scale `s` such that `src[i] ≈ dst[i] as f32 * s`.
#[inline]
pub fn quantize_slice_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-9 {
        dst.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (s * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Quantize a full `TopoSignature` into compact `i8` blocks with per-block `f32` scales.
pub fn quantize_topo_signature(sig: &TopoSignature) -> QuantizedTopoSignature {
    let mut pyramid_q = [0i8; PYRAMID_DIM];
    let pyramid_scale = quantize_slice_i8(&sig.pyramid, &mut pyramid_q);

    let mut topo_q = [0i8; TOPO_DIM];
    let topo_scale = quantize_slice_i8(&sig.topo, &mut topo_q);

    let mut quad_q = [0i8; QUAD_DIM];
    let mut quad_scales = [0.0f32; QUAD_PARTS];
    for (p, scale_slot) in quad_scales.iter_mut().enumerate().take(QUAD_PARTS) {
        let off = p * PART_DESC_DIM;
        if sig.quad_mask & (1u8 << p) != 0 {
            *scale_slot = quantize_slice_i8(
                &sig.quad[off..off + PART_DESC_DIM],
                &mut quad_q[off..off + PART_DESC_DIM],
            );
        }
    }

    let mut strip_q = [0i8; STRIP_DIM];
    let mut strip_scales = [0.0f32; STRIP_PARTS];
    for (p, scale_slot) in strip_scales.iter_mut().enumerate().take(STRIP_PARTS) {
        let off = p * PART_DESC_DIM;
        if sig.strip_mask & (1u8 << p) != 0 {
            *scale_slot = quantize_slice_i8(
                &sig.strip[off..off + PART_DESC_DIM],
                &mut strip_q[off..off + PART_DESC_DIM],
            );
        }
    }

    QuantizedTopoSignature {
        pyramid_q,
        pyramid_scale,
        topo_q,
        topo_scale,
        quad_q,
        quad_scales,
        quad_mask: sig.quad_mask,
        strip_q,
        strip_scales,
        strip_mask: sig.strip_mask,
        skel32_bits: sig.skel32_bits,
        aspect: sig.aspect,
        mask_hash: sig.mask_hash,
    }
}

/// Symmetrically quantize an even-length floating-point vector into packed `4-bit` (`i4`, signed
/// `[-7, +7]`, 2 values per byte: low nibble `v0 & 0x0F`, high nibble `(v1 & 0x0F) << 4`),
/// returning the dequantization scale `s` such that `src[i] ≈ q[i] as f32 * s`.
///
/// Evaluates three clip ratios (`1.00`, `0.85`, `0.72` of `max_abs`) to pick the highest-cosine
/// `i4` representation and sets `s = ||src||_2 / ||q||_2` so unit vectors retain exact unit L2 norm.
#[inline]
pub fn quantize_unit_f32_to_i4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
    debug_assert_eq!(src.len() % 2, 0);
    debug_assert_eq!(src.len() / 2, dst.len());

    let mut max_abs = 0.0f32;
    let mut src_norm_sq = 0.0f64;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        src_norm_sq += (v as f64) * (v as f64);
    }
    if max_abs < 1e-9 || src_norm_sq < 1e-18 {
        dst.fill(0);
        return 0.0;
    }

    const CLIP_RATIOS: [f32; 5] = [1.00, 0.84, 0.70, 0.58, 0.48];
    let mut best_cos = -1.0f64;
    let mut best_inv = 7.0f32 / max_abs;
    let mut best_q_norm = 0.0f64;

    for &ratio in &CLIP_RATIOS {
        let clip = (max_abs * ratio).max(1e-9);
        let inv = 7.0f32 / clip;
        let mut dot_qs = 0.0f64;
        let mut q_norm_sq = 0.0f64;
        for &v in src {
            let q = (v * inv).round().clamp(-7.0, 7.0) as i32;
            let qf = q as f64;
            dot_qs += qf * (v as f64);
            q_norm_sq += qf * qf;
        }
        if q_norm_sq > 0.0 {
            let q_norm = q_norm_sq.sqrt();
            let cos = dot_qs / q_norm;
            if cos > best_cos {
                best_cos = cos;
                best_inv = inv;
                best_q_norm = q_norm;
            }
        }
    }

    if best_q_norm <= 0.0 {
        dst.fill(0);
        return 0.0;
    }

    for (out_b, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let v0 = (pair[0] * best_inv).round().clamp(-7.0, 7.0) as i8;
        let v1 = (pair[1] * best_inv).round().clamp(-7.0, 7.0) as i8;
        *out_b = ((v0 as u8) & 0x0F) | (((v1 as u8) & 0x0F) << 4);
    }

    (src_norm_sq.sqrt() / best_q_norm) as f32
}

/// Fast 8-way unrolled dot product between a packed `4-bit` (`i4`) candidate vector and an
/// unquantized `f32` query vector, scaled by `scale`.
#[inline]
pub fn dot_i4_packed_f32(packed: &[u8], scale: f32, query: &[f32]) -> f32 {
    debug_assert_eq!(packed.len() * 2, query.len());
    if scale == 0.0 {
        return 0.0;
    }
    let mut acc = [0.0f32; 8];
    let pc = packed.chunks_exact(4);
    let qc = query.chunks_exact(8);
    let pr = pc.remainder();
    let qr = qc.remainder();
    for (pb, q) in pc.zip(qc) {
        let b0 = pb[0];
        let b1 = pb[1];
        let b2 = pb[2];
        let b3 = pb[3];
        acc[0] += (((b0 << 4) as i8) >> 4) as f32 * q[0];
        acc[1] += ((b0 as i8) >> 4) as f32 * q[1];
        acc[2] += (((b1 << 4) as i8) >> 4) as f32 * q[2];
        acc[3] += ((b1 as i8) >> 4) as f32 * q[3];
        acc[4] += (((b2 << 4) as i8) >> 4) as f32 * q[4];
        acc[5] += ((b2 as i8) >> 4) as f32 * q[5];
        acc[6] += (((b3 << 4) as i8) >> 4) as f32 * q[6];
        acc[7] += ((b3 as i8) >> 4) as f32 * q[7];
    }
    let mut sum =
        (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&b, q) in pr.iter().zip(qr.chunks_exact(2)) {
        let v0 = (((b << 4) as i8) >> 4) as f32;
        let v1 = ((b as i8) >> 4) as f32;
        sum += v0 * q[0] + v1 * q[1];
    }
    sum * scale
}

/// Dequantize a packed `4-bit` (`i4`) vector directly into `dst`, multiplied by `scale`.
#[inline]
pub fn dequantize_i4_packed_into(packed: &[u8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(packed.len() * 2, dst.len());
    for (&b, out) in packed.iter().zip(dst.chunks_exact_mut(2)) {
        out[0] = ((((b << 4) as i8) >> 4) as f32) * scale;
        out[1] = (((b as i8) >> 4) as f32) * scale;
    }
}

/// Quantize an even-length non-negative unit vector (`>= 0.0`) into packed unsigned `4-bit` (`u4`,
/// `[0..=15]`, 2 values per byte: low nibble `v0 & 0x0F`, high nibble `(v1 & 0x0F) << 4`),
/// giving 2.14× finer precision than signed `i4` on non-negative HOG pyramids at identical size.
#[inline]
pub fn quantize_nonneg_f32_to_u4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
    debug_assert_eq!(src.len() % 2, 0);
    debug_assert_eq!(src.len() / 2, dst.len());

    let mut max_val = 0.0f32;
    let mut src_norm_sq = 0.0f64;
    for &v in src {
        let vp = v.max(0.0);
        if vp > max_val {
            max_val = vp;
        }
        src_norm_sq += (vp as f64) * (vp as f64);
    }
    if max_val < 1e-9 || src_norm_sq < 1e-18 {
        dst.fill(0);
        return 0.0;
    }

    const CLIP_RATIOS: [f32; 5] = [1.00, 0.85, 0.72, 0.60, 0.50];
    let mut best_cos = -1.0f64;
    let mut best_inv = 15.0f32 / max_val;
    let mut best_q_norm = 0.0f64;

    for &ratio in &CLIP_RATIOS {
        let clip = (max_val * ratio).max(1e-9);
        let inv = 15.0f32 / clip;
        let mut dot_qs = 0.0f64;
        let mut q_norm_sq = 0.0f64;
        for &v in src {
            let vp = v.max(0.0);
            let q = (vp * inv).round().clamp(0.0, 15.0) as u32;
            let qf = q as f64;
            dot_qs += qf * (vp as f64);
            q_norm_sq += qf * qf;
        }
        if q_norm_sq > 0.0 {
            let q_norm = q_norm_sq.sqrt();
            let cos = dot_qs / q_norm;
            if cos > best_cos {
                best_cos = cos;
                best_inv = inv;
                best_q_norm = q_norm;
            }
        }
    }

    if best_q_norm <= 0.0 {
        dst.fill(0);
        return 0.0;
    }

    for (out_b, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let v0 = (pair[0].max(0.0) * best_inv).round().clamp(0.0, 15.0) as u8;
        let v1 = (pair[1].max(0.0) * best_inv).round().clamp(0.0, 15.0) as u8;
        *out_b = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
    }

    (src_norm_sq.sqrt() / best_q_norm) as f32
}

/// Fast 8-way unrolled dot product between a packed unsigned `4-bit` (`u4`) candidate vector and
/// an unquantized `f32` query vector, scaled by `scale`.
#[inline]
pub fn dot_u4_packed_f32(packed: &[u8], scale: f32, query: &[f32]) -> f32 {
    debug_assert_eq!(packed.len() * 2, query.len());
    if scale == 0.0 {
        return 0.0;
    }
    let mut acc = [0.0f32; 8];
    let pc = packed.chunks_exact(4);
    let qc = query.chunks_exact(8);
    let pr = pc.remainder();
    let qr = qc.remainder();
    for (pb, q) in pc.zip(qc) {
        let b0 = pb[0];
        let b1 = pb[1];
        let b2 = pb[2];
        let b3 = pb[3];
        acc[0] += (b0 & 0x0F) as f32 * q[0];
        acc[1] += (b0 >> 4) as f32 * q[1];
        acc[2] += (b1 & 0x0F) as f32 * q[2];
        acc[3] += (b1 >> 4) as f32 * q[3];
        acc[4] += (b2 & 0x0F) as f32 * q[4];
        acc[5] += (b2 >> 4) as f32 * q[5];
        acc[6] += (b3 & 0x0F) as f32 * q[6];
        acc[7] += (b3 >> 4) as f32 * q[7];
    }
    let mut sum =
        (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&b, q) in pr.iter().zip(qr.chunks_exact(2)) {
        sum += (b & 0x0F) as f32 * q[0] + (b >> 4) as f32 * q[1];
    }
    sum * scale
}

/// Dequantize a packed unsigned `4-bit` (`u4`) vector directly into `dst`, multiplied by `scale`.
#[inline]
pub fn dequantize_u4_packed_into(packed: &[u8], scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(packed.len() * 2, dst.len());
    for (&b, out) in packed.iter().zip(dst.chunks_exact_mut(2)) {
        out[0] = ((b & 0x0F) as f32) * scale;
        out[1] = ((b >> 4) as f32) * scale;
    }
}

/// Generic affine unsigned `4-bit` (`u4`, `[0..=15]`) quantization of a zero-mean unit-L2 vector
/// into packed `u4` bytes (`dst.len() >= (src.len() + 1) / 2`), zero-padding any trailing nibbles
/// and padding bytes.
///
/// Because every query vector is zero-mean (`sum(q) == 0`), the affine lower offset cancels
/// identically in dot products (`dot(q, lo + s * u) = s * dot(q, u)`), allowing all 16 unsigned
/// levels `[0..=15]` to span `[min, max]` with a single `f32` scale factor.
pub fn quantize_zero_mean_f32_to_u4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
    debug_assert!(dst.len() * 2 >= src.len());
    dst.fill(0);
    if src.is_empty() {
        return 0.0;
    }

    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let mut sum_v = 0.0f64;
    let mut src_norm_sq = 0.0f64;
    for &v in src {
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
        let vf = v as f64;
        sum_v += vf;
        src_norm_sq += vf * vf;
    }
    let span = max_val - min_val;
    if span < 1e-9 || src_norm_sq < 1e-18 {
        return 0.0;
    }

    const LO_SHIFTS: [f32; 2] = [0.00, 0.04];
    const HI_RATIOS: [f32; 5] = [1.00, 0.90, 0.80, 0.70, 0.60];
    let n_f = src.len() as f64;

    let mut best_cos = f64::NEG_INFINITY;
    let mut best_lo = min_val;
    let mut best_inv = 15.0f32 / span;
    let mut best_q_norm = 0.0f64;

    for &lo_frac in &LO_SHIFTS {
        let lo = min_val + span * lo_frac;
        for &hi_frac in &HI_RATIOS {
            let hi = min_val + span * hi_frac;
            if hi <= lo + 1e-9 {
                continue;
            }
            let inv = 15.0f32 / (hi - lo);
            let mut sum_q = 0.0f64;
            let mut sum_q2 = 0.0f64;
            let mut dot_qs = 0.0f64;
            for &v in src {
                let q = ((v - lo) * inv).round().clamp(0.0, 15.0) as u32;
                let qf = q as f64;
                sum_q += qf;
                sum_q2 += qf * qf;
                dot_qs += qf * (v as f64);
            }
            let var_q = sum_q2 - (sum_q * sum_q) / n_f;
            if var_q > 1e-12 {
                let q_norm = var_q.sqrt();
                let dot_centered = dot_qs - (sum_q / n_f) * sum_v;
                let cos = dot_centered / q_norm;
                if cos > best_cos {
                    best_cos = cos;
                    best_lo = lo;
                    best_inv = inv;
                    best_q_norm = q_norm;
                }
            }
        }
    }

    if best_q_norm <= 0.0 {
        return 0.0;
    }

    let pairs = src.len() / 2;
    for (i, pair) in src[..pairs * 2].chunks_exact(2).enumerate() {
        let v0 = ((pair[0] - best_lo) * best_inv).round().clamp(0.0, 15.0) as u8;
        let v1 = ((pair[1] - best_lo) * best_inv).round().clamp(0.0, 15.0) as u8;
        dst[i] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
    }
    if src.len() % 2 == 1 {
        let last = ((src[src.len() - 1] - best_lo) * best_inv)
            .round()
            .clamp(0.0, 15.0) as u8;
        dst[pairs] = last & 0x0F;
    }

    (src_norm_sq.sqrt() / best_q_norm) as f32
}

/// Affine unsigned `4-bit` (`u4`, `[0..=15]`) quantization of a zero-mean unit-L2 `245-d`
/// `hog245` descriptor into `124` bytes (last 3 nibbles padded with `0`).
pub fn quantize_hog245_to_u4_packed(
    src: &[f32; HOG245_DIM],
    dst: &mut [u8; HOG245_U4_BYTES],
) -> f32 {
    quantize_zero_mean_f32_to_u4_packed(src, dst)
}

/// Affine unsigned `4-bit` (`u4`, `[0..=15]`) quantization of a zero-mean unit-L2 `45-d`
/// `5 × 3×3` sub-part descriptor into `24` bytes (last 3 nibbles padded with `0`).
pub fn quantize_part45_to_u4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
    debug_assert_eq!(src.len(), PART_DESC_DIM);
    debug_assert_eq!(dst.len(), PART_DESC_I4_BYTES);
    quantize_zero_mean_f32_to_u4_packed(src, dst)
}

/// Fast unrolled dot product between a `24`-byte `u4`-packed `45-d` sub-part descriptor
/// (last 3 nibbles zero-padded) and a zero-mean `45-d` `f32` query vector, scaled by `scale`.
#[inline]
pub fn dot_u4_packed_45_f32(packed: &[u8], scale: f32, query: &[f32]) -> f32 {
    debug_assert_eq!(packed.len(), PART_DESC_I4_BYTES);
    debug_assert_eq!(query.len(), PART_DESC_DIM);
    if scale == 0.0 {
        return 0.0;
    }
    let mut acc = [0.0f32; 8];
    for (pb, q) in packed[..20].chunks_exact(4).zip(query[..40].chunks_exact(8)) {
        let b0 = pb[0];
        let b1 = pb[1];
        let b2 = pb[2];
        let b3 = pb[3];
        acc[0] += (b0 & 0x0F) as f32 * q[0];
        acc[1] += (b0 >> 4) as f32 * q[1];
        acc[2] += (b1 & 0x0F) as f32 * q[2];
        acc[3] += (b1 >> 4) as f32 * q[3];
        acc[4] += (b2 & 0x0F) as f32 * q[4];
        acc[5] += (b2 >> 4) as f32 * q[5];
        acc[6] += (b3 & 0x0F) as f32 * q[6];
        acc[7] += (b3 >> 4) as f32 * q[7];
    }
    let mut sum =
        (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    let b20 = packed[20];
    let b21 = packed[21];
    let b22 = packed[22];
    sum += (b20 & 0x0F) as f32 * query[40]
        + (b20 >> 4) as f32 * query[41]
        + (b21 & 0x0F) as f32 * query[42]
        + (b21 >> 4) as f32 * query[43]
        + (b22 & 0x0F) as f32 * query[44];
    sum * scale
}

/// Unpack a `124`-byte `u4`-packed `245-d` candidate descriptor ONCE into a stack `[f32; 248]`
/// buffer and compute all 5 shifted query dot products in a single cache-hot pass, returning
/// the maximum similarity across the 5 shifts.
#[inline]
pub fn max_dot_u4_shifts_245(
    shifts: &[[f32; HOG245_DIM]; 5],
    cand_u4: &[u8; HOG245_U4_BYTES],
    scale: f32,
) -> f32 {
    if scale == 0.0 {
        return 0.0;
    }
    let mut unpacked = [0.0f32; 248];
    for (dst, &b) in unpacked.chunks_exact_mut(2).zip(cand_u4.iter()) {
        dst[0] = (b & 0x0F) as f32;
        dst[1] = (b >> 4) as f32;
    }

    let u_head = &unpacked[..240];
    let u_tail = &unpacked[240..245];

    let mut best_raw = f32::NEG_INFINITY;
    for q in shifts {
        let mut acc = [0.0f32; 8];
        for (uc, qc) in u_head.chunks_exact(8).zip(q[..240].chunks_exact(8)) {
            acc[0] += uc[0] * qc[0];
            acc[1] += uc[1] * qc[1];
            acc[2] += uc[2] * qc[2];
            acc[3] += uc[3] * qc[3];
            acc[4] += uc[4] * qc[4];
            acc[5] += uc[5] * qc[5];
            acc[6] += uc[6] * qc[6];
            acc[7] += uc[7] * qc[7];
        }
        let mut sum =
            (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        sum += u_tail[0] * q[240]
            + u_tail[1] * q[241]
            + u_tail[2] * q[242]
            + u_tail[3] * q[243]
            + u_tail[4] * q[244];
        if sum > best_raw {
            best_raw = sum;
        }
    }
    best_raw * scale
}

/// Quantize a full `TopoSignature` into compact `4-bit` packed blocks (`552` bytes coarse:
/// unsigned `u4` for `pyramid`/`hog245`/`quad`/`strip`, signed `i4` for `topo`) plus
/// the `128`-byte `32×32` skeleton bitmap.
pub fn quantize_topo_signature_i4(sig: &TopoSignature) -> QuantizedTopoSignatureI4 {
    let mut pyramid_q = [0u8; PYRAMID_I4_BYTES];
    let pyramid_scale = quantize_nonneg_f32_to_u4_packed(&sig.pyramid, &mut pyramid_q);

    let mut hog245_u4 = [0u8; HOG245_U4_BYTES];
    let hog245_scale = quantize_hog245_to_u4_packed(&sig.hog245, &mut hog245_u4);

    let mut topo_q = [0u8; TOPO_I4_BYTES];
    let topo_scale = quantize_unit_f32_to_i4_packed(&sig.topo, &mut topo_q);

    let mut quad_q = [0u8; QUAD_I4_BYTES];
    let mut quad_scales = [0.0f32; QUAD_PARTS];
    for (p, scale_slot) in quad_scales.iter_mut().enumerate().take(QUAD_PARTS) {
        if sig.quad_mask & (1u8 << p) != 0 {
            let src_off = p * PART_DESC_DIM;
            let dst_off = p * PART_DESC_I4_BYTES;
            *scale_slot = quantize_part45_to_u4_packed(
                &sig.quad[src_off..src_off + PART_DESC_DIM],
                &mut quad_q[dst_off..dst_off + PART_DESC_I4_BYTES],
            );
        }
    }

    let mut strip_q = [0u8; STRIP_I4_BYTES];
    let mut strip_scales = [0.0f32; STRIP_PARTS];
    for (p, scale_slot) in strip_scales.iter_mut().enumerate().take(STRIP_PARTS) {
        if sig.strip_mask & (1u8 << p) != 0 {
            let src_off = p * PART_DESC_DIM;
            let dst_off = p * PART_DESC_I4_BYTES;
            *scale_slot = quantize_part45_to_u4_packed(
                &sig.strip[src_off..src_off + PART_DESC_DIM],
                &mut strip_q[dst_off..dst_off + PART_DESC_I4_BYTES],
            );
        }
    }

    QuantizedTopoSignatureI4 {
        pyramid_q,
        pyramid_scale,
        hog245_u4,
        hog245_scale,
        topo_q,
        topo_scale,
        quad_q,
        quad_scales,
        quad_mask: sig.quad_mask,
        strip_q,
        strip_scales,
        strip_mask: sig.strip_mask,
        skel32_bits: sig.skel32_bits,
        aspect: sig.aspect,
        mask_hash: sig.mask_hash,
    }
}

/// Auto-vectorized 8-way unrolled `f32` dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
        acc[4] += x[4] * y[4];
        acc[5] += x[5] * y[5];
        acc[6] += x[6] * y[6];
        acc[7] += x[7] * y[7];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}

/// Auto-vectorized 8-way unrolled `i8` dot product accumulated in `i32`, scaled by `scale_a * scale_b`.
#[inline]
pub fn dot_i8_scaled(a: &[i8], scale_a: f32, b: &[i8], scale_b: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let s = scale_a * scale_b;
    if s == 0.0 {
        return 0.0;
    }
    let mut acc = [0i32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        acc[0] += i32::from(x[0]) * i32::from(y[0]);
        acc[1] += i32::from(x[1]) * i32::from(y[1]);
        acc[2] += i32::from(x[2]) * i32::from(y[2]);
        acc[3] += i32::from(x[3]) * i32::from(y[3]);
        acc[4] += i32::from(x[4]) * i32::from(y[4]);
        acc[5] += i32::from(x[5]) * i32::from(y[5]);
        acc[6] += i32::from(x[6]) * i32::from(y[6]);
        acc[7] += i32::from(x[7]) * i32::from(y[7]);
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += i32::from(x) * i32::from(y);
    }
    (sum as f32) * s
}

/// Robust `(K-1)`-of-`K` sub-part cosine aggregation over `n_parts` (`<= 4`) active parts (`f32`).
///
/// Active parts are those non-empty in either query or candidate (missing on one side contributes `0.0`).
/// When `>= 3` parts are active, drops the single lowest-scoring part to tolerate one occluded or
/// damaged radical; otherwise returns the mean over active parts.
#[inline]
pub fn robust_part_score_f32(
    q: &[f32],
    q_mask: u8,
    c: &[f32],
    c_mask: u8,
    n_parts: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut min_s = f32::INFINITY;
    let mut active = 0usize;
    for p in 0..n_parts {
        let bit = 1u8 << p;
        let q_has = (q_mask & bit) != 0;
        let c_has = (c_mask & bit) != 0;
        if !q_has && !c_has {
            continue;
        }
        let s = if q_has && c_has {
            let off = p * PART_DESC_DIM;
            dot_f32(&q[off..off + PART_DESC_DIM], &c[off..off + PART_DESC_DIM]).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        sum += s;
        if s < min_s {
            min_s = s;
        }
        active += 1;
    }
    if active == 0 {
        0.0
    } else if active >= 3 {
        (sum - min_s) / (active - 1) as f32
    } else {
        sum / active as f32
    }
}

/// Robust `(K-1)`-of-`K` sub-part cosine aggregation on quantized `i8` descriptors.
#[inline]
pub fn robust_part_score_i8(
    q_q: &[i8],
    q_scales: &[f32],
    q_mask: u8,
    c_q: &[i8],
    c_scales: &[f32],
    c_mask: u8,
    n_parts: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut min_s = f32::INFINITY;
    let mut active = 0usize;
    for p in 0..n_parts {
        let bit = 1u8 << p;
        let q_has = (q_mask & bit) != 0;
        let c_has = (c_mask & bit) != 0;
        if !q_has && !c_has {
            continue;
        }
        let s = if q_has && c_has {
            let off = p * PART_DESC_DIM;
            dot_i8_scaled(
                &q_q[off..off + PART_DESC_DIM],
                q_scales[p],
                &c_q[off..off + PART_DESC_DIM],
                c_scales[p],
            )
            .clamp(-1.0, 1.0)
        } else {
            0.0
        };
        sum += s;
        if s < min_s {
            min_s = s;
        }
        active += 1;
    }
    if active == 0 {
        0.0
    } else if active >= 3 {
        (sum - min_s) / (active - 1) as f32
    } else {
        sum / active as f32
    }
}

/// Robust 3-of-4 quadrant similarity between two `TopoSignature`s.
#[inline]
pub fn robust_quad_score(q: &TopoSignature, c: &TopoSignature) -> f32 {
    robust_part_score_f32(&q.quad, q.quad_mask, &c.quad, c.quad_mask, QUAD_PARTS)
}

/// Robust 2-of-3 horizontal strip similarity between two `TopoSignature`s.
#[inline]
pub fn robust_strip_score(q: &TopoSignature, c: &TopoSignature) -> f32 {
    robust_part_score_f32(&q.strip, q.strip_mask, &c.strip, c.strip_mask, STRIP_PARTS)
}

/// Robust 3-of-4 quadrant similarity between quantized `i8` descriptors.
#[inline]
pub fn robust_quad_score_i8(
    q_q: &[i8],
    q_scales: &[f32; QUAD_PARTS],
    q_mask: u8,
    c_q: &[i8],
    c_scales: &[f32; QUAD_PARTS],
    c_mask: u8,
) -> f32 {
    robust_part_score_i8(q_q, q_scales, q_mask, c_q, c_scales, c_mask, QUAD_PARTS)
}

/// Robust 2-of-3 horizontal strip similarity between quantized `i8` descriptors.
#[inline]
pub fn robust_strip_score_i8(
    q_q: &[i8],
    q_scales: &[f32; STRIP_PARTS],
    q_mask: u8,
    c_q: &[i8],
    c_scales: &[f32; STRIP_PARTS],
    c_mask: u8,
) -> f32 {
    robust_part_score_i8(q_q, q_scales, q_mask, c_q, c_scales, c_mask, STRIP_PARTS)
}

/// Robust `(K-1)`-of-`K` sub-part cosine aggregation between an `f32` query and packed `u4` candidate.
#[inline]
pub fn robust_part_score_i4_f32(
    q_f32: &[f32],
    q_mask: u8,
    c_u4: &[u8],
    c_scales: &[f32],
    c_mask: u8,
    n_parts: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut min_s = f32::INFINITY;
    let mut active = 0usize;
    for (p, &c_scale) in c_scales.iter().enumerate().take(n_parts) {
        let bit = 1u8 << p;
        let q_has = (q_mask & bit) != 0;
        let c_has = (c_mask & bit) != 0;
        if !q_has && !c_has {
            continue;
        }
        let s = if q_has && c_has {
            let q_off = p * PART_DESC_DIM;
            let c_off = p * PART_DESC_I4_BYTES;
            dot_u4_packed_45_f32(
                &c_u4[c_off..c_off + PART_DESC_I4_BYTES],
                c_scale,
                &q_f32[q_off..q_off + PART_DESC_DIM],
            )
            .clamp(-1.0, 1.0)
        } else {
            0.0
        };
        sum += s;
        if s < min_s {
            min_s = s;
        }
        active += 1;
    }
    if active == 0 {
        0.0
    } else if active >= 3 {
        (sum - min_s) / (active - 1) as f32
    } else {
        sum / active as f32
    }
}

/// Robust 3-of-4 quadrant similarity between an `f32` query and packed `i4` candidate.
#[inline]
pub fn robust_quad_score_i4_f32(
    q_f32: &[f32],
    q_mask: u8,
    c_i4: &[u8],
    c_scales: &[f32; QUAD_PARTS],
    c_mask: u8,
) -> f32 {
    robust_part_score_i4_f32(q_f32, q_mask, c_i4, c_scales, c_mask, QUAD_PARTS)
}

/// Robust 2-of-3 horizontal strip similarity between an `f32` query and packed `i4` candidate.
#[inline]
pub fn robust_strip_score_i4_f32(
    q_f32: &[f32],
    q_mask: u8,
    c_i4: &[u8],
    c_scales: &[f32; STRIP_PARTS],
    c_mask: u8,
) -> f32 {
    robust_part_score_i4_f32(q_f32, q_mask, c_i4, c_scales, c_mask, STRIP_PARTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_box_with_cross(size: usize, add_bottom_bar: bool) -> BinaryMask {
        // Draws a 田-like 4-loop glyph (or 2-loop upper-only variant)
        let mut m = BinaryMask::zeros(size, size);
        let lo = 8;
        let hi = size - 8;
        let mid = size / 2;
        for y in lo..hi {
            for x in lo..lo + 3 {
                m.set(x, y, true);
            }
            for x in hi - 3..hi {
                m.set(x, y, true);
            }
            for x in mid - 1..mid + 2 {
                m.set(x, y, true);
            }
        }
        for x in lo..hi {
            for y in lo..lo + 3 {
                m.set(x, y, true);
            }
            for y in mid - 1..mid + 2 {
                m.set(x, y, true);
            }
            if add_bottom_bar {
                for y in hi - 3..hi {
                    m.set(x, y, true);
                }
            }
        }
        m
    }

    fn draw_open_cross(size: usize) -> BinaryMask {
        let mut m = BinaryMask::zeros(size, size);
        let mid = size / 2;
        for y in 8..size - 8 {
            for x in mid - 2..mid + 2 {
                m.set(x, y, true);
            }
        }
        for x in 8..size - 8 {
            for y in mid - 2..mid + 2 {
                m.set(x, y, true);
            }
        }
        m
    }

    #[test]
    fn test_extract_holes_distinguishes_four_loop_vs_open_cross() {
        let grid4 = draw_box_with_cross(64, true);
        let open_cross = draw_open_cross(64);
        let h4 = extract_holes(&grid4);
        let h0 = extract_holes(&open_cross);
        assert_eq!(h4.len(), 4, "4-window box must have 4 enclosed holes");
        assert_eq!(h0.len(), 0, "open cross must have 0 enclosed holes");
    }

    #[test]
    fn test_topo_signature_self_similarity_discrimination_and_quantization() {
        let grid4 = draw_box_with_cross(64, true);
        let cross = draw_open_cross(64);
        let sig_grid = extract_topo_signature(&grid4).unwrap();
        let sig_cross = extract_topo_signature(&cross).unwrap();

        let self_pyr = dot_f32(&sig_grid.pyramid, &sig_grid.pyramid);
        let self_topo = dot_f32(&sig_grid.topo, &sig_grid.topo);
        let cross_pyr = dot_f32(&sig_grid.pyramid, &sig_cross.pyramid);
        let cross_topo = dot_f32(&sig_grid.topo, &sig_cross.topo);

        assert!((self_pyr - 1.0).abs() < 1e-4);
        assert!((self_topo - 1.0).abs() < 1e-4);
        assert!(self_pyr > cross_pyr + 0.15);
        assert!(self_topo > cross_topo + 0.25);

        // Quantization fidelity check
        let q_grid = quantize_topo_signature(&sig_grid);
        let q_cross = quantize_topo_signature(&sig_cross);

        let q_self_pyr = dot_i8_scaled(
            &q_grid.pyramid_q,
            q_grid.pyramid_scale,
            &q_grid.pyramid_q,
            q_grid.pyramid_scale,
        );
        let q_cross_pyr = dot_i8_scaled(
            &q_grid.pyramid_q,
            q_grid.pyramid_scale,
            &q_cross.pyramid_q,
            q_cross.pyramid_scale,
        );
        let q_cross_topo = dot_i8_scaled(
            &q_grid.topo_q,
            q_grid.topo_scale,
            &q_cross.topo_q,
            q_cross.topo_scale,
        );
        assert!(
            (q_self_pyr - self_pyr).abs() < 0.005,
            "self pyramid quantization drift too high: {q_self_pyr} vs {self_pyr}"
        );
        assert!(
            (q_cross_pyr - cross_pyr).abs() < 0.005,
            "cross pyramid quantization drift too high: {q_cross_pyr} vs {cross_pyr}"
        );
        assert!(
            (q_cross_topo - cross_topo).abs() < 0.005,
            "cross topo quantization drift too high: {q_cross_topo} vs {cross_topo}"
        );
    }

    #[test]
    fn test_robust_quad_tolerates_single_occluded_quadrant() {
        let full = draw_box_with_cross(64, true);
        let mut damaged = full.clone();
        // Erase the entire bottom-right quadrant of the glyph
        for y in 36..64 {
            for x in 36..64 {
                damaged.set(x, y, false);
            }
        }
        let s_full = extract_topo_signature(&full).unwrap();
        let s_dmg = extract_topo_signature(&damaged).unwrap();
        let rq = robust_quad_score(&s_full, &s_dmg);
        assert!(
            rq > 0.80,
            "robust 3-of-4 quadrant score should survive single damaged quadrant, got {rq:.4}"
        );
    }

    #[test]
    fn test_i4_packed_quantization_cosine_accuracy_on_random_unit_vectors() {
        assert_eq!(PART_DESC_DIM, 45);
        assert_eq!(PART_DESC_I4_BYTES, 24);
        assert_eq!(QUAD_I4_BYTES, 96);
        assert_eq!(STRIP_I4_BYTES, 72);
        assert_eq!(COARSE_I4_TOTAL_BYTES, 552);

        // Deterministic xorshift64 PRNG (zero extra dependencies)
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Approximate centered Gaussian via sum of 4 uniforms in [-1, 1]
            let u0 = ((state & 0xFFFF) as f32 / 32767.5) - 1.0;
            let u1 = (((state >> 16) & 0xFFFF) as f32 / 32767.5) - 1.0;
            let u2 = (((state >> 32) & 0xFFFF) as f32 / 32767.5) - 1.0;
            let u3 = (((state >> 48) & 0xFFFF) as f32 / 32767.5) - 1.0;
            u0 + u1 + u2 + u3
        };

        let dim = PYRAMID_DIM; // 448-d
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(24);
        for _ in 0..24 {
            let mut v = vec![0.0f32; dim];
            for x in &mut v {
                *x = next_f32();
            }
            l2_normalize_in_place(&mut v);
            vecs.push(v);
        }

        let mut max_self_err = 0.0f32;
        let mut all_cross_errs: Vec<f32> = Vec::with_capacity(vecs.len() * vecs.len());
        let mut sum_err = 0.0f32;
        let mut packed = vec![0u8; dim / 2];

        for (i, a) in vecs.iter().enumerate() {
            let scale = quantize_unit_f32_to_i4_packed(a, &mut packed);
            // Verify self-dot accuracy
            let exact_self = dot_f32(a, a);
            let approx_self = dot_i4_packed_f32(&packed, scale, a);
            let err_self = (approx_self - exact_self).abs();
            max_self_err = max_self_err.max(err_self);

            // Verify cross-dot accuracy across random unit vectors
            for (j, b) in vecs.iter().enumerate() {
                if i == j {
                    continue;
                }
                let exact = dot_f32(a, b);
                let approx = dot_i4_packed_f32(&packed, scale, b);
                let err = (approx - exact).abs();
                all_cross_errs.push(err);
                sum_err += err;
            }
        }
        all_cross_errs.sort_by(|a, b| a.total_cmp(b));
        let mean_err = sum_err / all_cross_errs.len() as f32;
        let p99_idx = ((all_cross_errs.len() as f32) * 0.99) as usize;
        let p99_err = all_cross_errs[p99_idx.min(all_cross_errs.len() - 1)];

        assert!(
            max_self_err < 0.010,
            "i4 packed self-cosine max error too high: {max_self_err:.5} (budget < 0.010)"
        );
        assert!(
            mean_err < 0.006,
            "i4 packed cross-cosine mean error too high: {mean_err:.5} (budget < 0.006)"
        );
        assert!(
            p99_err < 0.015,
            "i4 packed cross-cosine p99 error too high: p99={p99_err:.5} mean={mean_err:.5} (budget < 0.015)"
        );

        // Also verify real TopoSignature 4-bit quantization accuracy (u4 pyramid + i4 topo)
        let sig_grid = extract_topo_signature(&draw_box_with_cross(64, true)).unwrap();
        let sig_cross = extract_topo_signature(&draw_open_cross(64)).unwrap();
        let q4_grid = quantize_topo_signature_i4(&sig_grid);
        let q4_cross = quantize_topo_signature_i4(&sig_cross);
        let exact_gc = dot_f32(&sig_grid.pyramid, &sig_cross.pyramid);
        let approx_gc = dot_u4_packed_f32(&q4_cross.pyramid_q, q4_cross.pyramid_scale, &sig_grid.pyramid);
        let exact_gg = dot_f32(&sig_grid.pyramid, &sig_grid.pyramid);
        let approx_gg = dot_u4_packed_f32(&q4_grid.pyramid_q, q4_grid.pyramid_scale, &sig_grid.pyramid);
        let exact_tg = dot_f32(&sig_grid.topo, &sig_cross.topo);
        let approx_tg = dot_i4_packed_f32(&q4_cross.topo_q, q4_cross.topo_scale, &sig_grid.topo);
        assert!(
            (approx_gg - exact_gg).abs() < 0.010,
            "real TopoSignature 4-bit self-dot error too high: {approx_gg:.5} vs {exact_gg:.5}"
        );
        assert!(
            (approx_gc - exact_gc).abs() < 0.010,
            "real TopoSignature 4-bit cross-dot error too high: {approx_gc:.5} vs {exact_gc:.5}"
        );
        assert!(
            (approx_tg - exact_tg).abs() < 0.015,
            "real TopoSignature i4 topo cross-dot error too high: {approx_tg:.5} vs {exact_tg:.5}"
        );
    }

    #[test]
    fn test_pure_skeleton_thickness_invariance_and_skel32_roundtrip() {
        // Draw the same cross+box glyph with thin (2px) vs thick (7px) strokes
        let draw_with_width = |stroke_w: usize| -> BinaryMask {
            let mut m = BinaryMask::zeros(96, 96);
            let half = stroke_w / 2;
            let lo = 16usize;
            let hi = 80usize;
            let mid = 48usize;
            for y in lo..hi {
                for &cx in &[lo, mid, hi - 1] {
                    for dx in 0..stroke_w {
                        let x = (cx + dx).saturating_sub(half).min(95);
                        m.set(x, y, true);
                    }
                }
            }
            for x in lo..hi {
                for &cy in &[lo, mid, hi - 1] {
                    for dy in 0..stroke_w {
                        let y = (cy + dy).saturating_sub(half).min(95);
                        m.set(x, y, true);
                    }
                }
            }
            m
        };

        let thin = draw_with_width(2);
        let thick = draw_with_width(7);
        let s_thin = extract_topo_signature(&thin).unwrap();
        let s_thick = extract_topo_signature(&thick).unwrap();

        let pyr_sim = dot_f32(&s_thin.pyramid, &s_thick.pyramid);
        assert!(
            pyr_sim > 0.90,
            "pure-skeleton TopoPyramid must remain thickness-invariant (>0.90), got {pyr_sim:.4}"
        );

        // Verify 128-byte packed 32x32 skeleton bitmap never loses strokes and roundtrips cleanly
        let unpacked = unpack_skel32_bits(&s_thin.skel32_bits);
        assert_eq!(unpacked.width, SKEL32_SIZE);
        assert_eq!(unpacked.height, SKEL32_SIZE);
        assert!(
            unpacked.count_ones() >= 40,
            "2x2 max-pooled 32x32 skeleton must preserve 1px strokes, got {}",
            unpacked.count_ones()
        );
    }

    #[test]
    fn test_hog245_u4_shift_recovery_and_quantization_drift() {
        assert_eq!(HOG245_DIM, 245);
        assert_eq!(HOG245_U4_BYTES, 124);

        let grid4 = draw_box_with_cross(64, true);
        let open_cross = draw_open_cross(64);
        let (_, skel_grid, _) = prepare_topo_canvas_and_skeleton(&grid4).unwrap();
        let (_, skel_cross, _) = prepare_topo_canvas_and_skeleton(&open_cross).unwrap();

        // Build a 2px-shifted copy of `skel_grid` (dx = +2, dy = 0)
        let mut skel_shifted = BinaryMask::zeros(skel_grid.width, skel_grid.height);
        for y in 0..skel_grid.height {
            for x in 0..skel_grid.width.saturating_sub(2) {
                if skel_grid.get(x, y) {
                    skel_shifted.set(x + 2, y, true);
                }
            }
        }

        let cand_shifted_f32 = crate::descriptor::compute_245_from_skeleton(&skel_shifted);
        let mut cand_shifted_u4 = [0u8; HOG245_U4_BYTES];
        let cand_shifted_scale =
            quantize_hog245_to_u4_packed(&cand_shifted_f32, &mut cand_shifted_u4);

        // Last 3 nibbles must be zero-padded
        assert_eq!(cand_shifted_u4[122] >> 4, 0, "high nibble of byte 122 must be 0");
        assert_eq!(cand_shifted_u4[123], 0, "byte 123 padding must be 0");

        let q_shifts = extract_hog245_shifts(&skel_grid);
        let exact_shifted = q_shifts
            .iter()
            .map(|q| dot_f32(q, &cand_shifted_f32))
            .fold(f32::NEG_INFINITY, f32::max);
        let approx_shifted = max_dot_u4_shifts_245(&q_shifts, &cand_shifted_u4, cand_shifted_scale);
        let drift_shifted = (approx_shifted - exact_shifted).abs();

        assert!(
            approx_shifted > 0.90,
            "max_dot_u4_shifts_245 must recover > 0.90 similarity on a 2px-shifted skeleton, got {approx_shifted:.5} (exact {exact_shifted:.5})"
        );
        assert!(
            drift_shifted < 0.012,
            "hog245 u4 quantization drift on 2px-shifted skeleton too high: {drift_shifted:.5} (approx={approx_shifted:.5}, exact={exact_shifted:.5})"
        );

        // Also check cross-glyph quantization drift (< 0.012) and strong discrimination
        let sig_cross = extract_topo_signature(&open_cross).unwrap();
        let q4_cross = quantize_topo_signature_i4(&sig_cross);
        let exact_cross = q_shifts
            .iter()
            .map(|q| dot_f32(q, &sig_cross.hog245))
            .fold(f32::NEG_INFINITY, f32::max);
        let approx_cross =
            max_dot_u4_shifts_245(&q_shifts, &q4_cross.hog245_u4, q4_cross.hog245_scale);
        let drift_cross = (approx_cross - exact_cross).abs();
        assert!(
            drift_cross < 0.012,
            "hog245 u4 cross-glyph quantization drift too high: {drift_cross:.5} (approx={approx_cross:.5}, exact={exact_cross:.5})"
        );
        assert!(
            approx_shifted > approx_cross + 0.25,
            "shifted same-glyph score ({approx_shifted:.4}) must strongly exceed cross-glyph ({approx_cross:.4})"
        );

        // Unshifted self-similarity quantization drift check
        let sig_grid = extract_topo_signature(&grid4).unwrap();
        let q4_grid = quantize_topo_signature_i4(&sig_grid);
        let exact_self = q_shifts
            .iter()
            .map(|q| dot_f32(q, &sig_grid.hog245))
            .fold(f32::NEG_INFINITY, f32::max);
        let approx_self = max_dot_u4_shifts_245(&q_shifts, &q4_grid.hog245_u4, q4_grid.hog245_scale);
        assert!(
            (approx_self - exact_self).abs() < 0.012,
            "hog245 u4 self-dot drift too high: approx={approx_self:.5} vs exact={exact_self:.5}"
        );
        let _ = skel_cross;
    }

    #[test]
    fn test_dual_aspect_hog245_part45_and_aspect_compat() {
        // 1. aspect_compat: neutral (1.0) up to ~2.05x (0.45 vs 0.85 -> 1.89x), penalizes extreme 一 vs 丨
        assert!((aspect_compat(0.45, 0.85) - 1.0).abs() < 1e-6);
        assert!((aspect_compat(0.85, 0.45) - 1.0).abs() < 1e-6);
        assert!((aspect_compat(1.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(
            aspect_compat(4.5, 0.22) < 0.45,
            "extreme horizontal vs vertical aspect mismatch must be penalized, got {}",
            aspect_compat(4.5, 0.22)
        );

        // 2. Narrow 0.45-aspect glyph (26x58) vs square 0.90-aspect glyph (52x58) of same 4-window structure
        let draw_rect_grid = |w_box: usize, h_box: usize| -> BinaryMask {
            let mut m = BinaryMask::zeros(72, 72);
            let x0 = (72 - w_box) / 2;
            let y0 = (72 - h_box) / 2;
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

        let narrow = draw_rect_grid(26, 58); // aspect ≈ 0.45
        let square = draw_rect_grid(52, 58); // aspect ≈ 0.90
        let sig_n = extract_topo_signature(&narrow).unwrap();
        let sig_s = extract_topo_signature(&square).unwrap();
        let q4_n = quantize_topo_signature_i4(&sig_n);
        let q4_s = quantize_topo_signature_i4(&sig_s);

        // Verify last 3 nibbles of each 24-byte part45 block are zero-padded
        for p in 0..QUAD_PARTS {
            let off = p * PART_DESC_I4_BYTES;
            assert_eq!(q4_s.quad_q[off + 22] >> 4, 0);
            assert_eq!(q4_s.quad_q[off + 23], 0);
        }
        for p in 0..STRIP_PARTS {
            let off = p * PART_DESC_I4_BYTES;
            assert_eq!(q4_s.strip_q[off + 22] >> 4, 0);
            assert_eq!(q4_s.strip_q[off + 23], 0);
        }

        // Stretched HOG245 must align narrow 0.45 and square 0.90 closely
        let (_, skel_s_st, _) = prepare_topo_canvas_and_skeleton_stretched(&square).unwrap();
        let q_shifts = extract_hog245_shifts(&skel_s_st);
        let hog_sim = max_dot_u4_shifts_245(&q_shifts, &q4_n.hog245_u4, q4_n.hog245_scale);
        assert!(
            hog_sim > 0.85,
            "stretched hog245 must align narrow 0.45 and square 0.90 (>0.85), got {hog_sim:.4}"
        );

        // Tight-square 45-d quad & strip must also align closely and quantize with drift < 0.015
        let exact_q = robust_quad_score(&sig_s, &sig_n);
        let approx_q = robust_quad_score_i4_f32(
            &sig_s.quad,
            sig_s.quad_mask,
            &q4_n.quad_q,
            &q4_n.quad_scales,
            q4_n.quad_mask,
        );
        assert!(
            exact_q > 0.85,
            "tight-square 45-d quad must align narrow vs square (>0.85), got {exact_q:.4}"
        );
        assert!(
            (approx_q - exact_q).abs() < 0.015,
            "45-d quad u4 quantization drift too high: approx={approx_q:.5} vs exact={exact_q:.5}"
        );

        let exact_st = robust_strip_score(&sig_s, &sig_n);
        let approx_st = robust_strip_score_i4_f32(
            &sig_s.strip,
            sig_s.strip_mask,
            &q4_n.strip_q,
            &q4_n.strip_scales,
            q4_n.strip_mask,
        );
        assert!(
            exact_st > 0.85,
            "tight-square 45-d strip must align narrow vs square (>0.85), got {exact_st:.4}"
        );
        assert!(
            (approx_st - exact_st).abs() < 0.015,
            "45-d strip u4 quantization drift too high: approx={approx_st:.5} vs exact={exact_st:.5}"
        );
    }
}
