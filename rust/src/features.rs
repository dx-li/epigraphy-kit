//! Pure-Rust geometric & contour similarity primitives for v0.8.0+:
//! - Bilinear binary-mask rotation with zero-clipping canvas expansion and tight re-cropping
//! - Comma-separated rotation angle parsing (`--angles -8,0,8`)
//! - Ultra-fast 4-orientation (`0°, 45°, 90°, 135°`) 2-pass Chamfer (3-4) 2D distance transform
//!   on a 32×32 skeleton grid with foreground-density-ratio hubness guard and zero heap allocation
//!   in candidate scoring hot loops.

use crate::preprocess::{tight_bbox, BinaryMask};
use anyhow::{anyhow, Result};

/// Grid dimension (`32 x 32`) for the fast 2-pass Chamfer (3-4) distance transform.
pub const CHAMFER_SIZE: usize = 32;
/// Total pixel count (`1024`) in a single orientation plane of a `ChamferGrid`.
pub const CHAMFER_LEN: usize = CHAMFER_SIZE * CHAMFER_SIZE;
/// Number of undirected tangent orientation planes (`0°, 45°, 90°, 135°`).
pub const CHAMFER_BINS: usize = 4;
/// Default exponential decay sigma (in grid pixels) mapping bidirectional Chamfer distance to `[0, 1]`.
pub const CHAMFER_SIGMA: f32 = 3.5;

const CHAMFER_INF: u16 = 30_000;
const CHAMFER_ORTHO: u16 = 3;
const CHAMFER_DIAG: u16 = 4;
/// Penalty (in 3-4 Chamfer integer units = 16.0 grid pixels) when neither the same nor an
/// adjacent (`±45°`) orientation bin matches.
const CHAMFER_MISSING_PENALTY: u16 = 48;
/// Circular angular transition cost (in 3-4 Chamfer integer units = 3.0 grid pixels) for
/// matching an adjacent `±45°` tangent bin (prevents staircase-pixel cliff effects on slightly
/// slanted hand-carved strokes while keeping orthogonal `90°` strokes strongly separated).
const CHAMFER_ADJ_PENALTY: u16 = 9;

/// Parse a comma- or whitespace-separated list of rotation angles in degrees (e.g. `"-8,0,8"`).
pub fn parse_angles(spec: &str) -> Result<Vec<f32>> {
    let mut angles: Vec<f32> = Vec::new();
    for token in spec.split(|c: char| c == ',' || c.is_whitespace()) {
        let t = token.trim();
        if t.is_empty() {
            continue;
        }
        let deg: f32 = t
            .parse()
            .map_err(|_| anyhow!("invalid rotation angle `{t}` in --angles `{spec}`"))?;
        if !deg.is_finite() || !(-180.0..=180.0).contains(&deg) {
            return Err(anyhow!(
                "rotation angle must be finite and in [-180, 180], got {deg}"
            ));
        }
        let normalized = if deg.abs() < 1e-4 { 0.0 } else { deg };
        if !angles.iter().any(|&a| (a - normalized).abs() < 1e-4) {
            angles.push(normalized);
        }
    }
    if angles.is_empty() {
        return Err(anyhow!("provide at least one angle in --angles (e.g. `0` or `-8,0,8`)"));
    }
    Ok(angles)
}

/// Validate `--chamfer-weight`: must be finite and in `[0.0, 1.0]`.
pub fn validate_chamfer_weight(weight: f32) -> Result<()> {
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err(anyhow!(
            "--chamfer-weight must be a finite number in [0.0, 1.0], got {weight}"
        ));
    }
    Ok(())
}

/// Format a non-zero rotation angle as a compact annotation tag (e.g. `" [+8°]"` or `" [-8°]"`).
/// Returns an empty string when `angle` is effectively zero.
pub fn format_angle_tag(angle: f32) -> String {
    if angle.abs() <= 1e-3 {
        return String::new();
    }
    let rounded = angle.round();
    if (angle - rounded).abs() < 1e-3 {
        format!(" [{:+}°]", rounded as i32)
    } else {
        format!(" [{:+.1}°]", angle)
    }
}

/// Format a non-zero rotation angle concisely for contact-sheet labels (e.g. `"+8°"` or `"-8°"`).
pub fn format_angle_short(angle: f32) -> String {
    if angle.abs() <= 1e-3 {
        return String::new();
    }
    let rounded = angle.round();
    if (angle - rounded).abs() < 1e-3 {
        format!("{:+}°", rounded as i32)
    } else {
        format!("{:+.1}°", angle)
    }
}

/// Rotate a binary glyph mask counter-clockwise by `angle_deg` degrees using bilinear
/// inverse sampling on an expanded canvas (preventing any border clipping), then tightly
/// re-crop to the rotated foreground bounding box.
pub fn rotate_binary_mask(mask: &BinaryMask, angle_deg: f32) -> BinaryMask {
    if angle_deg.abs() < 1e-4 {
        return mask.clone();
    }
    let bbox = match tight_bbox(mask) {
        Some(b) => b,
        None => return mask.clone(),
    };
    let crop = mask.crop(bbox);
    let cw = crop.width;
    let ch = crop.height;
    if cw == 0 || ch == 0 {
        return mask.clone();
    }

    let theta = angle_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    // Expanded canvas guarantees zero stroke clipping at any rotation angle
    let out_w = ((cw as f32 * cos_t.abs() + ch as f32 * sin_t.abs()).ceil() as usize) + 4;
    let out_h = ((cw as f32 * sin_t.abs() + ch as f32 * cos_t.abs()).ceil() as usize) + 4;

    let scx = (cw as f32 - 1.0) * 0.5;
    let scy = (ch as f32 - 1.0) * 0.5;
    let dcx = (out_w as f32 - 1.0) * 0.5;
    let dcy = (out_h as f32 - 1.0) * 0.5;

    let mut rotated = BinaryMask::zeros(out_w, out_h);

    for y in 0..out_h {
        let dy = y as f32 - dcy;
        let dst_row = &mut rotated.data[y * out_w..(y + 1) * out_w];
        for (x, dst_px) in dst_row.iter_mut().enumerate() {
            let dx = x as f32 - dcx;
            // Inverse of CCW rotation in image coordinates (x right, y down)
            let sx = scx + dx * cos_t - dy * sin_t;
            let sy = scy + dx * sin_t + dy * cos_t;

            if sx < -0.5 || sy < -0.5 || sx > (cw as f32 - 0.5) || sy > (ch as f32 - 0.5) {
                continue;
            }

            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let sample = |ix: isize, iy: isize| -> f32 {
                if ix < 0 || iy < 0 || ix >= cw as isize || iy >= ch as isize {
                    0.0
                } else if crop.data[iy as usize * cw + ix as usize] != 0 {
                    1.0
                } else {
                    0.0
                }
            };

            let v00 = sample(x0, y0);
            let v10 = sample(x0 + 1, y0);
            let v01 = sample(x0, y0 + 1);
            let v11 = sample(x0 + 1, y0 + 1);

            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            let val = top + (bot - top) * fy;
            if val >= 0.45 {
                *dst_px = 1;
            }
        }
    }

    match tight_bbox(&rotated) {
        Some(tb) => rotated.crop(tb),
        None => rotated,
    }
}

/// Zero-allocation Zhang-Suen thinning pass on a `32×32` binary mask (at most `max_iters` passes),
/// collapsing `2–3px` upscaled strokes back to crisp `1px` skeletons so stretched Chamfer density
/// and orientation bins match native square `32×32` skeletons.
fn thin_32x32_in_place(data: &mut [u8], max_iters: usize) {
    debug_assert_eq!(data.len(), CHAMFER_LEN);
    let mut to_remove = [0u8; CHAMFER_LEN];

    for _ in 0..max_iters {
        let mut changed = false;
        for step in 0..2 {
            to_remove.fill(0);
            for y in 1..(CHAMFER_SIZE - 1) {
                let r_up = (y - 1) * CHAMFER_SIZE;
                let r_c = y * CHAMFER_SIZE;
                let r_dn = (y + 1) * CHAMFER_SIZE;
                for x in 1..(CHAMFER_SIZE - 1) {
                    if data[r_c + x] == 0 {
                        continue;
                    }
                    let p2 = data[r_up + x];
                    let p3 = data[r_up + x + 1];
                    let p4 = data[r_c + x + 1];
                    let p5 = data[r_dn + x + 1];
                    let p6 = data[r_dn + x];
                    let p7 = data[r_dn + x - 1];
                    let p8 = data[r_c + x - 1];
                    let p9 = data[r_up + x - 1];

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = u8::from(p2 == 0 && p3 == 1)
                        + u8::from(p3 == 0 && p4 == 1)
                        + u8::from(p4 == 0 && p5 == 1)
                        + u8::from(p5 == 0 && p6 == 1)
                        + u8::from(p6 == 0 && p7 == 1)
                        + u8::from(p7 == 0 && p8 == 1)
                        + u8::from(p8 == 0 && p9 == 1)
                        + u8::from(p9 == 0 && p2 == 1);
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0
                    } else {
                        (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0
                    };
                    if cond {
                        to_remove[r_c + x] = 1;
                    }
                }
            }
            for i in 0..CHAMFER_LEN {
                if to_remove[i] != 0 {
                    data[i] = 0;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Stretch a `32×32` binary mask slice into a `32×32` buffer (`[2..30] × [2..30]`) with zero
/// heap allocation.
fn stretch_mask_32x32_slice(src: &[u8], dst: &mut [u8; CHAMFER_LEN]) {
    if src.len() != CHAMFER_LEN {
        dst.fill(0);
        return;
    }

    let mut min_x = CHAMFER_SIZE;
    let mut min_y = CHAMFER_SIZE;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;
    for y in 0..CHAMFER_SIZE {
        let row = &src[y * CHAMFER_SIZE..(y + 1) * CHAMFER_SIZE];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                found = true;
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
        }
    }

    if !found {
        dst.fill(0);
        return;
    }

    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    if bw < 4 || bh < 4 {
        dst.copy_from_slice(src);
        return;
    }

    if min_x == 2 && max_x == 29 && min_y == 2 && max_y == 29 {
        dst.copy_from_slice(src);
        thin_32x32_in_place(dst, 4);
        return;
    }

    dst.fill(0);
    const PAD: usize = 2;
    const INNER: usize = CHAMFER_SIZE - 2 * PAD; // 28

    let mut sx_lo = [0usize; INNER];
    let mut sx_hi = [0usize; INNER];
    for dx in 0..INNER {
        let lo = min_x + (dx * bw) / INNER;
        let hi = (min_x + ((dx + 1) * bw).saturating_sub(1) / INNER)
            .max(lo)
            .min(max_x);
        sx_lo[dx] = lo;
        sx_hi[dx] = hi;
    }

    for dy in 0..INNER {
        let sy_lo = min_y + (dy * bh) / INNER;
        let sy_hi = (min_y + ((dy + 1) * bh).saturating_sub(1) / INNER)
            .max(sy_lo)
            .min(max_y);
        let dst_row = (PAD + dy) * CHAMFER_SIZE + PAD;
        for dx in 0..INNER {
            let x_lo = sx_lo[dx];
            let x_hi = sx_hi[dx];
            let mut hit = 0u8;
            'probe: for sy in sy_lo..=sy_hi {
                let srow = sy * CHAMFER_SIZE;
                for sx in x_lo..=x_hi {
                    if src[srow + sx] != 0 {
                        hit = 1;
                        break 'probe;
                    }
                }
            }
            dst[dst_row + dx] = hit;
        }
    }

    // Uniformly thin to crisp 1-px skeleton on both narrow and square masks so stretched
    // Chamfer orientation bins & foreground density match 1-to-1 (zero heap allocation).
    thin_32x32_in_place(dst, 4);
}

/// Stretch a `32×32` unpacked binary skeleton mask in-place into `dst` (`[2..30] × [2..30]`)
/// with zero heap allocation (when `dst` is already `32×32`).
///
/// Uses inverse nearest-neighbor + downscale max-pooling followed by zero-alloc Zhang-Suen
/// thinning when upscaling, so narrow glyphs snap cleanly onto `[2..30] × [2..30]` as crisp
/// 1-px skeletons with matching foreground density and unbroken horizontal strokes. Degenerate
/// `< 4px` slivers are copied verbatim to avoid expanding 1D lines into solid squares.
pub fn stretch_mask_32x32(src: &BinaryMask, dst: &mut BinaryMask) {
    if dst.width != CHAMFER_SIZE
        || dst.height != CHAMFER_SIZE
        || dst.data.len() != CHAMFER_LEN
    {
        dst.width = CHAMFER_SIZE;
        dst.height = CHAMFER_SIZE;
        dst.data.resize(CHAMFER_LEN, 0);
    }

    if src.width != CHAMFER_SIZE || src.height != CHAMFER_SIZE || src.data.len() != CHAMFER_LEN {
        dst.data.fill(0);
        return;
    }

    let dst_arr: &mut [u8; CHAMFER_LEN] = dst
        .data
        .as_mut_slice()
        .try_into()
        .expect("dst.data length resized to CHAMFER_LEN");
    stretch_mask_32x32_slice(&src.data, dst_arr);
}

/// Fixed-size stack/reusable 4-orientation (`0°, 45°, 90°, 135°`) `32 x 32` Chamfer (3-4)
/// distance transform & foreground index buffer.
///
/// Reusing a single `ChamferGrid` per worker thread performs **zero heap allocations**
/// across millions of candidate evaluations (`4 × 1024 × 2 = 8 KB` distance planes).
#[derive(Clone, Debug)]
pub struct ChamferGrid {
    /// 2-pass Chamfer (3-4) distances in units of `1/3` grid pixel per orientation bin.
    pub dist: [[u16; CHAMFER_LEN]; CHAMFER_BINS],
    /// Compact lists of foreground pixel indices (`0..CHAMFER_LEN`) per orientation bin.
    pub fg_indices: [[u16; CHAMFER_LEN]; CHAMFER_BINS],
    /// Number of valid entries in each `fg_indices[bin]`.
    pub fg_lens: [usize; CHAMFER_BINS],
    /// Number of unique occupied foreground cells on the `32 x 32` grid (for density-ratio guard).
    pub unique_fg: usize,
}

impl Default for ChamferGrid {
    fn default() -> Self {
        Self::new()
    }
}

/// Run an in-place 2-pass 3-4 Chamfer distance transform on a single `32 x 32` plane.
#[inline]
fn run_chamfer_2pass(plane: &mut [u16; CHAMFER_LEN]) {
    // Pass 1 (forward): top-left -> bottom-right
    for y in 0..CHAMFER_SIZE {
        let row = y * CHAMFER_SIZE;
        let prev_row = row.wrapping_sub(CHAMFER_SIZE);
        for x in 0..CHAMFER_SIZE {
            let idx = row + x;
            let mut d = plane[idx];
            if d == 0 {
                continue;
            }
            if x > 0 {
                let cand = plane[idx - 1].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
            }
            if y > 0 {
                let cand = plane[prev_row + x].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
                if x > 0 {
                    let cand = plane[prev_row + x - 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
                if x + 1 < CHAMFER_SIZE {
                    let cand = plane[prev_row + x + 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
            }
            plane[idx] = d;
        }
    }

    // Pass 2 (backward): bottom-right -> top-left
    for y in (0..CHAMFER_SIZE).rev() {
        let row = y * CHAMFER_SIZE;
        let next_row = row + CHAMFER_SIZE;
        for x in (0..CHAMFER_SIZE).rev() {
            let idx = row + x;
            let mut d = plane[idx];
            if d == 0 {
                continue;
            }
            if x + 1 < CHAMFER_SIZE {
                let cand = plane[idx + 1].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
            }
            if y + 1 < CHAMFER_SIZE {
                let cand = plane[next_row + x].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
                if x + 1 < CHAMFER_SIZE {
                    let cand = plane[next_row + x + 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
                if x > 0 {
                    let cand = plane[next_row + x - 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
            }
            plane[idx] = d;
        }
    }
}

impl ChamferGrid {
    /// Create an empty reusable 4-orientation `ChamferGrid` buffer (no heap allocations).
    #[inline]
    pub fn new() -> Self {
        Self {
            dist: [[CHAMFER_INF; CHAMFER_LEN]; CHAMFER_BINS],
            fg_indices: [[0u16; CHAMFER_LEN]; CHAMFER_BINS],
            fg_lens: [0; CHAMFER_BINS],
            unique_fg: 0,
        }
    }

    /// Total oriented foreground samples across all 4 tangent bins.
    #[inline]
    pub fn total_fg(&self) -> usize {
        self.fg_lens[0] + self.fg_lens[1] + self.fg_lens[2] + self.fg_lens[3]
    }

    /// Build a 4-orientation `ChamferGrid` directly from a normalized binary skeleton/foreground mask.
    pub fn from_mask(mask: &BinaryMask) -> Self {
        let mut grid = Self::new();
        grid.build_from_mask(mask);
        grid
    }

    /// Populate this reusable buffer in-place from a normalized binary skeleton/foreground mask
    /// using 3×3 neighborhood tangent binning (`0°, 45°, 90°, 135°`) and 4 ultra-fast 2-pass
    /// Chamfer (3-4) distance transforms (`O(4 * 32 * 32)`, zero heap allocation).
    pub fn build_from_mask(&mut self, mask: &BinaryMask) {
        for bin in 0..CHAMFER_BINS {
            self.dist[bin].fill(CHAMFER_INF);
            self.fg_lens[bin] = 0;
        }
        self.unique_fg = 0;

        let w = mask.width;
        let h = mask.height;
        if w == 0 || h == 0 {
            return;
        }

        let mut unique_occ = [0u8; CHAMFER_LEN];

        // Classify each foreground skeleton pixel into tangent bins from its 3x3 neighborhood
        // and project onto the 32x32 grid so thin 1px strokes never drop out.
        for sy in 0..h {
            let dy = (sy * CHAMFER_SIZE) / h;
            let dst_row = dy * CHAMFER_SIZE;
            let row_c = &mask.data[sy * w..(sy + 1) * w];
            let has_up = sy > 0;
            let has_dn = sy + 1 < h;
            let row_u = if has_up {
                &mask.data[(sy - 1) * w..sy * w]
            } else {
                row_c
            };
            let row_d = if has_dn {
                &mask.data[(sy + 1) * w..(sy + 2) * w]
            } else {
                row_c
            };

            for sx in 0..w {
                if row_c[sx] == 0 {
                    continue;
                }
                let dx = (sx * CHAMFER_SIZE) / w;
                let dst_idx = dst_row + dx;
                unique_occ[dst_idx] = 1;

                let has_l = sx > 0;
                let has_r = sx + 1 < w;

                let l = u8::from(has_l && row_c[sx - 1] != 0);
                let r = u8::from(has_r && row_c[sx + 1] != 0);
                let u = u8::from(has_up && row_u[sx] != 0);
                let d = u8::from(has_dn && row_d[sx] != 0);
                let tr = u8::from(has_up && has_r && row_u[sx + 1] != 0);
                let bl = u8::from(has_dn && has_l && row_d[sx - 1] != 0);
                let tl = u8::from(has_up && has_l && row_u[sx - 1] != 0);
                let br = u8::from(has_dn && has_r && row_d[sx + 1] != 0);

                let h_vote = l + r;       // 0° horizontal
                let d45_vote = tr + bl;   // 45° diagonal (/)
                let v_vote = u + d;       // 90° vertical
                let d135_vote = tl + br;  // 135° diagonal (\)

                let neighbors = h_vote + d45_vote + v_vote + d135_vote;
                // Ignore solid-interior pixels (neighbors >= 7) so unthinned blobs cannot flood all 4 bins
                if neighbors == 0 || neighbors >= 7 {
                    continue;
                }

                let votes = [h_vote, d45_vote, v_vote, d135_vote];
                let max_v = h_vote.max(d45_vote).max(v_vote).max(d135_vote);
                let tie_count = votes.iter().filter(|&&v| v == max_v).count();
                if tie_count <= 2 {
                    for (bin, &vote) in votes.iter().enumerate() {
                        if vote == max_v {
                            self.dist[bin][dst_idx] = 0;
                        }
                    }
                }
            }
        }

        let mut ufg = 0usize;
        for &occ in &unique_occ {
            ufg += occ as usize;
        }
        self.unique_fg = ufg;
        if ufg == 0 {
            return;
        }

        // Collect compact foreground indices and compute 2-pass Chamfer DT per orientation bin
        let mut any_oriented = false;
        for bin in 0..CHAMFER_BINS {
            let mut len = 0usize;
            for idx in 0..CHAMFER_LEN {
                if self.dist[bin][idx] == 0 {
                    self.fg_indices[bin][len] = idx as u16;
                    len += 1;
                }
            }
            self.fg_lens[bin] = len;
            if len > 0 {
                any_oriented = true;
                run_chamfer_2pass(&mut self.dist[bin]);
            }
        }

        // Defensive fallback for degenerate isolated single-pixel masks
        if !any_oriented {
            let mut len = 0usize;
            for (idx, &occ) in unique_occ.iter().enumerate() {
                if occ != 0 {
                    self.dist[0][idx] = 0;
                    self.fg_indices[0][len] = idx as u16;
                    len += 1;
                }
            }
            self.fg_lens[0] = len;
            if len > 0 {
                run_chamfer_2pass(&mut self.dist[0]);
            }
        }
    }
}

/// Symmetric foreground-density-ratio hubness guard shared by rigid and elastic Chamfer.
///
/// Neutral (`1.0`) up to ~1.33× stroke-length difference, smoothly tapering and strongly clamping
/// extreme (>2.2×) dense-blob hubness mismatches.
#[inline]
fn chamfer_density_guard(unique_a: usize, unique_b: usize) -> f32 {
    let min_fg = unique_a.min(unique_b) as f32;
    let max_fg = unique_a.max(unique_b).max(1) as f32;
    let fg_ratio = (min_fg / max_fg).clamp(0.0, 1.0);
    if fg_ratio >= 0.75 {
        1.0
    } else if fg_ratio >= (1.0 / 2.2) {
        let low = (1.0f32 / 2.2).sqrt();
        let t = (fg_ratio - (1.0 / 2.2)) / (0.75 - (1.0 / 2.2));
        low + t * (1.0 - low)
    } else {
        fg_ratio.sqrt() * (fg_ratio * 2.2).sqrt()
    }
}

/// Symmetric bidirectional 4-orientation Chamfer contour similarity in `[0.0, 1.0]`
/// with a foreground-density-ratio hubness guard.
///
/// Computes orientation-matched bidirectional 3-4 Chamfer distance across the 4 tangent
/// planes (`0°, 45°, 90°, 135°`), maps `exp(-mean_bidir_dist / sigma)`, and applies a
/// symmetric foreground-density-ratio guard so dense blobs cannot cheat sparse queries.
#[inline]
pub fn chamfer_similarity(a: &ChamferGrid, b: &ChamferGrid, sigma: f32) -> f32 {
    let tot_a = a.total_fg();
    let tot_b = b.total_fg();
    if tot_a == 0 || tot_b == 0 || a.unique_fg == 0 || b.unique_fg == 0 {
        return 0.0;
    }

    let mut sum_ab = 0u32;
    let mut sum_ba = 0u32;

    for bin in 0..CHAMFER_BINS {
        let prev_bin = (bin + CHAMFER_BINS - 1) & 3;
        let next_bin = (bin + 1) & 3;

        let la = a.fg_lens[bin];
        if la > 0 {
            let b_has_same = b.fg_lens[bin] > 0;
            let b_has_prev = b.fg_lens[prev_bin] > 0;
            let b_has_next = b.fg_lens[next_bin] > 0;
            if b_has_same || b_has_prev || b_has_next {
                let d_same = &b.dist[bin];
                let d_prev = &b.dist[prev_bin];
                let d_next = &b.dist[next_bin];
                for &idx in &a.fg_indices[bin][..la] {
                    let i = idx as usize;
                    let mut best = CHAMFER_MISSING_PENALTY;
                    if b_has_same {
                        best = best.min(d_same[i]);
                    }
                    if b_has_prev {
                        best = best.min(d_prev[i].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    if b_has_next {
                        best = best.min(d_next[i].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    sum_ab += best as u32;
                }
            } else {
                sum_ab += (la as u32) * (CHAMFER_MISSING_PENALTY as u32);
            }
        }

        let lb = b.fg_lens[bin];
        if lb > 0 {
            let a_has_same = a.fg_lens[bin] > 0;
            let a_has_prev = a.fg_lens[prev_bin] > 0;
            let a_has_next = a.fg_lens[next_bin] > 0;
            if a_has_same || a_has_prev || a_has_next {
                let d_same = &a.dist[bin];
                let d_prev = &a.dist[prev_bin];
                let d_next = &a.dist[next_bin];
                for &idx in &b.fg_indices[bin][..lb] {
                    let i = idx as usize;
                    let mut best = CHAMFER_MISSING_PENALTY;
                    if a_has_same {
                        best = best.min(d_same[i]);
                    }
                    if a_has_prev {
                        best = best.min(d_prev[i].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    if a_has_next {
                        best = best.min(d_next[i].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    sum_ba += best as u32;
                }
            } else {
                sum_ba += (lb as u32) * (CHAMFER_MISSING_PENALTY as u32);
            }
        }
    }

    // Divide by 3.0 to convert from 3-4 Chamfer integer units back to grid pixels
    let mean_ab = (sum_ab as f32) / (3.0 * tot_a as f32);
    let mean_ba = (sum_ba as f32) / (3.0 * tot_b as f32);
    let mean_bidir = 0.5 * (mean_ab + mean_ba);
    let base_sim = (-mean_bidir / sigma.max(1e-3)).exp().clamp(0.0, 1.0);
    let density_guard = chamfer_density_guard(a.unique_fg, b.unique_fg);

    (base_sim * density_guard).clamp(0.0, 1.0)
}

/// 9 local elastic shift offsets `(dy, dx) ∈ {-3, 0, +3} × {-3, 0, +3}` on the `32×32` grid.
const ELASTIC_QUAD_SHIFTS: [(isize, isize); 9] = [
    (-3, -3),
    (-3, 0),
    (-3, 3),
    (0, -3),
    (0, 0),
    (0, 3),
    (3, -3),
    (3, 0),
    (3, 3),
];

/// Accumulate directed oriented Chamfer sums over all 9 elastic shifts for the 4 overlapping
/// `2×2` quadrants (`TL: 0..18×0..18`, `TR: 14..32×0..18`, `BL: 0..18×14..32`, `BR: 14..32×14..32`)
/// in a single zero-allocation pass over `src`'s foreground points.
#[inline]
fn accumulate_quad_shift_sums(
    src: &ChamferGrid,
    dst: &ChamferGrid,
) -> ([u32; 4], [[u32; 9]; 4]) {
    let mut counts = [0u32; 4];
    let mut sums = [[0u32; 9]; 4];

    for bin in 0..CHAMFER_BINS {
        let len = src.fg_lens[bin];
        if len == 0 {
            continue;
        }
        let prev_bin = (bin + CHAMFER_BINS - 1) & 3;
        let next_bin = (bin + 1) & 3;
        let dst_has_same = dst.fg_lens[bin] > 0;
        let dst_has_prev = dst.fg_lens[prev_bin] > 0;
        let dst_has_next = dst.fg_lens[next_bin] > 0;
        let has_any = dst_has_same || dst_has_prev || dst_has_next;
        let d_same = &dst.dist[bin];
        let d_prev = &dst.dist[prev_bin];
        let d_next = &dst.dist[next_bin];

        for &idx in &src.fg_indices[bin][..len] {
            let x = (idx as usize) & (CHAMFER_SIZE - 1);
            let y = (idx as usize) >> 5;
            let in_l = x < 18;
            let in_r = x >= 14;
            let in_t = y < 18;
            let in_b = y >= 14;

            let mut vals = [CHAMFER_MISSING_PENALTY as u32; 9];
            if has_any {
                let xi = x as isize;
                let yi = y as isize;
                for (si, &(dy, dx)) in ELASTIC_QUAD_SHIFTS.iter().enumerate() {
                    let sx = (xi + dx).clamp(0, (CHAMFER_SIZE - 1) as isize) as usize;
                    let sy = (yi + dy).clamp(0, (CHAMFER_SIZE - 1) as isize) as usize;
                    let di = (sy << 5) | sx;
                    let mut best = CHAMFER_MISSING_PENALTY;
                    if dst_has_same {
                        best = best.min(d_same[di]);
                    }
                    if dst_has_prev {
                        best = best.min(d_prev[di].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    if dst_has_next {
                        best = best.min(d_next[di].saturating_add(CHAMFER_ADJ_PENALTY));
                    }
                    vals[si] = best as u32;
                }
            }

            if in_t {
                if in_l {
                    counts[0] += 1;
                    for (acc, &v) in sums[0].iter_mut().zip(vals.iter()) {
                        *acc += v;
                    }
                }
                if in_r {
                    counts[1] += 1;
                    for (acc, &v) in sums[1].iter_mut().zip(vals.iter()) {
                        *acc += v;
                    }
                }
            }
            if in_b {
                if in_l {
                    counts[2] += 1;
                    for (acc, &v) in sums[2].iter_mut().zip(vals.iter()) {
                        *acc += v;
                    }
                }
                if in_r {
                    counts[3] += 1;
                    for (acc, &v) in sums[3].iter_mut().zip(vals.iter()) {
                        *acc += v;
                    }
                }
            }
        }
    }

    (counts, sums)
}

/// Fast elastic sliding `2×2` quadrant 4-orientation Chamfer similarity in `[0.0, 1.0]`.
///
/// Reuses the already-built `32×32` 4-orientation distance planes with zero heap allocations:
/// - Evaluates 4 overlapping quadrants (`TL: 0..18×0..18`, `TR: 14..32×0..18`, `BL: 0..18×14..32`,
///   `BR: 14..32×14..32`), independently minimizing directed distance over 9 local shifts
///   `(dy, dx) ∈ {-3, 0, +3} × {-3, 0, +3}` per quadrant.
/// - Aggregates via robust drop-worst-1 (mean of top 3 when all 4 quadrants are valid),
///   tolerating one pooled or degraded corner.
/// - Applies the same symmetric foreground-mass ratio hubness guard as [`chamfer_similarity`].
#[inline]
pub fn elastic_quad_chamfer_similarity(q: &ChamferGrid, c: &ChamferGrid, sigma: f32) -> f32 {
    if q.total_fg() == 0 || c.total_fg() == 0 || q.unique_fg == 0 || c.unique_fg == 0 {
        return 0.0;
    }

    let (cnt_q, sums_q2c) = accumulate_quad_shift_sums(q, c);
    let (cnt_c, sums_c2q) = accumulate_quad_shift_sums(c, q);
    let inv_sigma = 1.0 / sigma.max(1e-3);

    let mut quad_sims = [0.0f32; 4];
    let mut valid_count = 0usize;
    for qi in 0..4 {
        if cnt_q[qi] < 2 || cnt_c[qi] < 2 {
            continue;
        }
        let min_q2c = sums_q2c[qi].iter().copied().min().unwrap_or(0);
        let min_c2q = sums_c2q[qi].iter().copied().min().unwrap_or(0);
        // Convert from 3-4 Chamfer integer units (3 units == 1 grid pixel) back to grid pixels
        let d_q2c = (min_q2c as f32) / (3.0 * cnt_q[qi] as f32);
        let d_c2q = (min_c2q as f32) / (3.0 * cnt_c[qi] as f32);
        let d_bi = 0.5 * (d_q2c + d_c2q);
        quad_sims[valid_count] = (-d_bi * inv_sigma).exp().clamp(0.0, 1.0);
        valid_count += 1;
    }

    let base_sim = match valid_count {
        0 => return chamfer_similarity(q, c, sigma),
        4 => {
            quad_sims.sort_by(|a, b| a.total_cmp(b));
            (quad_sims[1] + quad_sims[2] + quad_sims[3]) / 3.0
        }
        n => quad_sims[..n].iter().sum::<f32>() / n as f32,
    };

    let density_guard = chamfer_density_guard(q.unique_fg, c.unique_fg);
    (base_sim * density_guard).clamp(0.0, 1.0)
}

// --- Independent Tight-Cropped 16x16 Quadrant Chamfer ---

const QUAD16_SIZE: usize = 16;
const QUAD16_LEN: usize = QUAD16_SIZE * QUAD16_SIZE;
const QUAD16_MISSING_PENALTY: u16 = 24;
const QUAD16_ADJ_PENALTY: u16 = 6;
const TIGHT_QUAD_SIGMA: f32 = 2.2;
const TIGHT_QUAD_ORIGINS: [(usize, usize); 4] = [(0, 0), (14, 0), (0, 14), (14, 14)];
const QUAD16_SHIFTS: [(isize, isize); 9] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// Zero-allocation Zhang-Suen thinning pass on a `16×16` binary quadrant mask.
fn thin_16x16_in_place(data: &mut [u8; QUAD16_LEN], max_iters: usize) {
    let mut to_remove = [0u8; QUAD16_LEN];
    for _ in 0..max_iters {
        let mut changed = false;
        for step in 0..2 {
            to_remove.fill(0);
            for y in 1..(QUAD16_SIZE - 1) {
                let r_up = (y - 1) * QUAD16_SIZE;
                let r_c = y * QUAD16_SIZE;
                let r_dn = (y + 1) * QUAD16_SIZE;
                for x in 1..(QUAD16_SIZE - 1) {
                    if data[r_c + x] == 0 {
                        continue;
                    }
                    let p2 = data[r_up + x];
                    let p3 = data[r_up + x + 1];
                    let p4 = data[r_c + x + 1];
                    let p5 = data[r_dn + x + 1];
                    let p6 = data[r_dn + x];
                    let p7 = data[r_dn + x - 1];
                    let p8 = data[r_c + x - 1];
                    let p9 = data[r_up + x - 1];

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = u8::from(p2 == 0 && p3 == 1)
                        + u8::from(p3 == 0 && p4 == 1)
                        + u8::from(p4 == 0 && p5 == 1)
                        + u8::from(p5 == 0 && p6 == 1)
                        + u8::from(p6 == 0 && p7 == 1)
                        + u8::from(p7 == 0 && p8 == 1)
                        + u8::from(p8 == 0 && p9 == 1)
                        + u8::from(p9 == 0 && p2 == 1);
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0
                    } else {
                        (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0
                    };
                    if cond {
                        to_remove[r_c + x] = 1;
                    }
                }
            }
            for i in 0..QUAD16_LEN {
                if to_remove[i] != 0 {
                    data[i] = 0;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Run an in-place 2-pass 3-4 Chamfer distance transform on a single `16×16` orientation plane.
#[inline]
fn run_chamfer_2pass_16(plane: &mut [u16; QUAD16_LEN]) {
    for y in 0..QUAD16_SIZE {
        let row = y * QUAD16_SIZE;
        let prev_row = row.wrapping_sub(QUAD16_SIZE);
        for x in 0..QUAD16_SIZE {
            let idx = row + x;
            let mut d = plane[idx];
            if d == 0 {
                continue;
            }
            if x > 0 {
                let cand = plane[idx - 1].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
            }
            if y > 0 {
                let cand = plane[prev_row + x].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
                if x > 0 {
                    let cand = plane[prev_row + x - 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
                if x + 1 < QUAD16_SIZE {
                    let cand = plane[prev_row + x + 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
            }
            plane[idx] = d;
        }
    }

    for y in (0..QUAD16_SIZE).rev() {
        let row = y * QUAD16_SIZE;
        let next_row = row + QUAD16_SIZE;
        for x in (0..QUAD16_SIZE).rev() {
            let idx = row + x;
            let mut d = plane[idx];
            if d == 0 {
                continue;
            }
            if x + 1 < QUAD16_SIZE {
                let cand = plane[idx + 1].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
            }
            if y + 1 < QUAD16_SIZE {
                let cand = plane[next_row + x].saturating_add(CHAMFER_ORTHO);
                if cand < d {
                    d = cand;
                }
                if x + 1 < QUAD16_SIZE {
                    let cand = plane[next_row + x + 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
                if x > 0 {
                    let cand = plane[next_row + x - 1].saturating_add(CHAMFER_DIAG);
                    if cand < d {
                        d = cand;
                    }
                }
            }
            plane[idx] = d;
        }
    }
}

/// Compact stack-allocated `16×16` 4-orientation Chamfer grid for one tight-cropped quadrant
/// (`4 × 256 × 2 = 2 KB` distance planes, zero heap allocations).
#[derive(Clone, Debug)]
struct QuadChamfer16 {
    dist: [[u16; QUAD16_LEN]; CHAMFER_BINS],
    fg_indices: [[u8; QUAD16_LEN]; CHAMFER_BINS],
    fg_lens: [u16; CHAMFER_BINS],
    unique_fg: u16,
    valid: bool,
}

impl QuadChamfer16 {
    #[inline]
    fn new() -> Self {
        Self {
            dist: [[CHAMFER_INF; QUAD16_LEN]; CHAMFER_BINS],
            fg_indices: [[0u8; QUAD16_LEN]; CHAMFER_BINS],
            fg_lens: [0; CHAMFER_BINS],
            unique_fg: 0,
            valid: false,
        }
    }

    #[inline]
    fn total_fg(&self) -> usize {
        self.fg_lens[0] as usize
            + self.fg_lens[1] as usize
            + self.fg_lens[2] as usize
            + self.fg_lens[3] as usize
    }

    fn build_from_quadrant(&mut self, stretched32: &[u8; CHAMFER_LEN], qx0: usize, qy0: usize) {
        self.valid = false;
        self.unique_fg = 0;
        self.fg_lens = [0; CHAMFER_BINS];

        let mut min_x = 18usize;
        let mut min_y = 18usize;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut fg_count = 0usize;
        for ly in 0..18 {
            let row = (qy0 + ly) * CHAMFER_SIZE + qx0;
            for lx in 0..18 {
                if stretched32[row + lx] != 0 {
                    fg_count += 1;
                    if lx < min_x {
                        min_x = lx;
                    }
                    if lx > max_x {
                        max_x = lx;
                    }
                    if ly < min_y {
                        min_y = ly;
                    }
                    if ly > max_y {
                        max_y = ly;
                    }
                }
            }
        }

        if fg_count < 3 {
            return;
        }

        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;

        // Stretch-normalize the quadrant's own tight crop into [1..15] x [1..15] (14x14 inner box).
        // For degenerate 1-2px thin axes (pure horizontal/vertical strokes), center along that axis
        // instead of inflating a 1px line into a solid 14px slab.
        let (x0_dst, span_x) = if bw >= 3 {
            (1usize, 14usize)
        } else {
            ((QUAD16_SIZE - bw) / 2, bw)
        };
        let (y0_dst, span_y) = if bh >= 3 {
            (1usize, 14usize)
        } else {
            ((QUAD16_SIZE - bh) / 2, bh)
        };

        let mut sx_lo = [0usize; 14];
        let mut sx_hi = [0usize; 14];
        for dx in 0..span_x {
            let lo = min_x + (dx * bw) / span_x;
            let hi = (min_x + ((dx + 1) * bw).saturating_sub(1) / span_x)
                .max(lo)
                .min(max_x);
            sx_lo[dx] = lo;
            sx_hi[dx] = hi;
        }

        let mut mask16 = [0u8; QUAD16_LEN];
        for dy in 0..span_y {
            let sy_lo = min_y + (dy * bh) / span_y;
            let sy_hi = (min_y + ((dy + 1) * bh).saturating_sub(1) / span_y)
                .max(sy_lo)
                .min(max_y);
            let dst_row = (y0_dst + dy) * QUAD16_SIZE + x0_dst;
            for dx in 0..span_x {
                let x_lo = sx_lo[dx];
                let x_hi = sx_hi[dx];
                let mut hit = 0u8;
                'probe: for sy in sy_lo..=sy_hi {
                    let srow = (qy0 + sy) * CHAMFER_SIZE + qx0;
                    for sx in x_lo..=x_hi {
                        if stretched32[srow + sx] != 0 {
                            hit = 1;
                            break 'probe;
                        }
                    }
                }
                mask16[dst_row + dx] = hit;
            }
        }

        thin_16x16_in_place(&mut mask16, 5);

        for bin in 0..CHAMFER_BINS {
            self.dist[bin].fill(CHAMFER_INF);
        }

        let mut ufg = 0u16;
        for y in 0..QUAD16_SIZE {
            let row_c = y * QUAD16_SIZE;
            let has_up = y > 0;
            let has_dn = y + 1 < QUAD16_SIZE;
            let row_u = if has_up { (y - 1) * QUAD16_SIZE } else { row_c };
            let row_d = if has_dn { (y + 1) * QUAD16_SIZE } else { row_c };
            for x in 0..QUAD16_SIZE {
                let idx = row_c + x;
                if mask16[idx] == 0 {
                    continue;
                }
                ufg += 1;

                let has_l = x > 0;
                let has_r = x + 1 < QUAD16_SIZE;
                let l = u8::from(has_l && mask16[row_c + x - 1] != 0);
                let r = u8::from(has_r && mask16[row_c + x + 1] != 0);
                let u = u8::from(has_up && mask16[row_u + x] != 0);
                let d = u8::from(has_dn && mask16[row_d + x] != 0);
                let tr = u8::from(has_up && has_r && mask16[row_u + x + 1] != 0);
                let bl = u8::from(has_dn && has_l && mask16[row_d + x - 1] != 0);
                let tl = u8::from(has_up && has_l && mask16[row_u + x - 1] != 0);
                let br = u8::from(has_dn && has_r && mask16[row_d + x + 1] != 0);

                let h_vote = l + r;
                let d45_vote = tr + bl;
                let v_vote = u + d;
                let d135_vote = tl + br;
                let neighbors = h_vote + d45_vote + v_vote + d135_vote;
                if neighbors == 0 || neighbors >= 7 {
                    continue;
                }
                let votes = [h_vote, d45_vote, v_vote, d135_vote];
                let max_v = h_vote.max(d45_vote).max(v_vote).max(d135_vote);
                let tie_count = votes.iter().filter(|&&v| v == max_v).count();
                if tie_count <= 2 {
                    for (bin, &vote) in votes.iter().enumerate() {
                        if vote == max_v {
                            self.dist[bin][idx] = 0;
                        }
                    }
                }
            }
        }

        self.unique_fg = ufg;
        if ufg == 0 {
            return;
        }

        let mut any_oriented = false;
        for bin in 0..CHAMFER_BINS {
            let mut len = 0usize;
            for idx in 0..QUAD16_LEN {
                if self.dist[bin][idx] == 0 {
                    self.fg_indices[bin][len] = idx as u8;
                    len += 1;
                }
            }
            self.fg_lens[bin] = len as u16;
            if len > 0 {
                any_oriented = true;
                run_chamfer_2pass_16(&mut self.dist[bin]);
            }
        }

        if !any_oriented {
            let mut len = 0usize;
            for (idx, &v) in mask16.iter().enumerate() {
                if v != 0 {
                    self.dist[0][idx] = 0;
                    self.fg_indices[0][len] = idx as u8;
                    len += 1;
                }
            }
            self.fg_lens[0] = len as u16;
            if len > 0 {
                run_chamfer_2pass_16(&mut self.dist[0]);
            }
        }

        self.valid = self.total_fg() > 0;
    }
}

/// Directed minimum `±1px` shifted 4-orientation Chamfer distance (in grid pixels) on `16×16`.
#[inline]
fn quad16_directed_min_dist(src: &QuadChamfer16, dst: &QuadChamfer16) -> f32 {
    let tot = src.total_fg();
    if tot == 0 {
        return QUAD16_MISSING_PENALTY as f32 / 3.0;
    }
    let mut sums = [0u32; 9];
    for bin in 0..CHAMFER_BINS {
        let len = src.fg_lens[bin] as usize;
        if len == 0 {
            continue;
        }
        let prev_bin = (bin + CHAMFER_BINS - 1) & 3;
        let next_bin = (bin + 1) & 3;
        let dst_has_same = dst.fg_lens[bin] > 0;
        let dst_has_prev = dst.fg_lens[prev_bin] > 0;
        let dst_has_next = dst.fg_lens[next_bin] > 0;
        if !(dst_has_same || dst_has_prev || dst_has_next) {
            let pen = (len as u32) * (QUAD16_MISSING_PENALTY as u32);
            for acc in &mut sums {
                *acc += pen;
            }
            continue;
        }
        let d_same = &dst.dist[bin];
        let d_prev = &dst.dist[prev_bin];
        let d_next = &dst.dist[next_bin];
        for &idx_u8 in &src.fg_indices[bin][..len] {
            let xi = (idx_u8 as usize & (QUAD16_SIZE - 1)) as isize;
            let yi = (idx_u8 as usize >> 4) as isize;
            for (si, &(dy, dx)) in QUAD16_SHIFTS.iter().enumerate() {
                let sx = (xi + dx).clamp(0, (QUAD16_SIZE - 1) as isize) as usize;
                let sy = (yi + dy).clamp(0, (QUAD16_SIZE - 1) as isize) as usize;
                let di = (sy << 4) | sx;
                let mut best = QUAD16_MISSING_PENALTY;
                if dst_has_same {
                    best = best.min(d_same[di]);
                }
                if dst_has_prev {
                    best = best.min(d_prev[di].saturating_add(QUAD16_ADJ_PENALTY));
                }
                if dst_has_next {
                    best = best.min(d_next[di].saturating_add(QUAD16_ADJ_PENALTY));
                }
                sums[si] += best as u32;
            }
        }
    }
    let min_sum = sums.iter().copied().min().unwrap_or(0);
    (min_sum as f32) / (3.0 * tot as f32)
}

#[inline]
fn quad16_pair_similarity(q: &QuadChamfer16, c: &QuadChamfer16) -> f32 {
    let d_q2c = quad16_directed_min_dist(q, c);
    let d_c2q = quad16_directed_min_dist(c, q);
    let d_bi = 0.5 * (d_q2c + d_c2q);
    let base = (-d_bi / TIGHT_QUAD_SIGMA).exp().clamp(0.0, 1.0);

    // Mild per-quadrant foreground-count guard: neutral up to ~1.8x density ratio so a slightly
    // chipped or shortened local stroke is not penalized, while suppressing dense-blob hubness.
    let min_fg = q.unique_fg.min(c.unique_fg) as f32;
    let max_fg = q.unique_fg.max(c.unique_fg).max(1) as f32;
    let r = (min_fg / max_fg).clamp(0.0, 1.0);
    let fg_guard = if r >= 0.55 {
        1.0
    } else if r >= 0.30 {
        0.80 + (r - 0.30) * (0.20 / 0.25)
    } else {
        0.80 * (r / 0.30).sqrt()
    };

    (base * fg_guard).clamp(0.0, 1.0)
}

/// Reusable stack-friendly precomputed representation of 4 independently tight-cropped `16×16`
/// quadrant 4-orientation Chamfer grids (`TL, TR, BL, BR`), with zero heap allocations.
#[derive(Clone, Debug)]
pub struct TightQuadChamfer {
    quads: [QuadChamfer16; 4],
}

impl Default for TightQuadChamfer {
    fn default() -> Self {
        Self::new()
    }
}

impl TightQuadChamfer {
    /// Create an empty reusable `TightQuadChamfer` buffer (zero heap allocation).
    pub fn new() -> Self {
        Self {
            quads: [
                QuadChamfer16::new(),
                QuadChamfer16::new(),
                QuadChamfer16::new(),
                QuadChamfer16::new(),
            ],
        }
    }

    /// Build from an arbitrary `32×32` skeleton mask by first tight-stretching to `[2..30]×[2..30]`.
    pub fn from_skel32(skel32: &BinaryMask) -> Self {
        let mut out = Self::new();
        out.build_from_skel32(skel32);
        out
    }

    /// Build from a `32×32` skeleton mask already stretched via [`stretch_mask_32x32`].
    pub fn from_stretched_mask(stretched32: &BinaryMask) -> Self {
        let mut out = Self::new();
        out.build_from_stretched_mask(stretched32);
        out
    }

    /// Populate in-place from a raw `32×32` skeleton mask (zero heap allocation).
    pub fn build_from_skel32(&mut self, skel32: &BinaryMask) {
        if skel32.width != CHAMFER_SIZE
            || skel32.height != CHAMFER_SIZE
            || skel32.data.len() != CHAMFER_LEN
        {
            for q in &mut self.quads {
                q.valid = false;
            }
            return;
        }
        let mut stretched = [0u8; CHAMFER_LEN];
        stretch_mask_32x32_slice(&skel32.data, &mut stretched);
        self.build_from_stretched_slice(&stretched);
    }

    /// Populate in-place from a `32×32` skeleton mask already stretched via [`stretch_mask_32x32`].
    pub fn build_from_stretched_mask(&mut self, stretched32: &BinaryMask) {
        if stretched32.width != CHAMFER_SIZE
            || stretched32.height != CHAMFER_SIZE
            || stretched32.data.len() != CHAMFER_LEN
        {
            for q in &mut self.quads {
                q.valid = false;
            }
            return;
        }
        let arr: &[u8; CHAMFER_LEN] = stretched32
            .data
            .as_slice()
            .try_into()
            .expect("stretched32 length checked == CHAMFER_LEN");
        self.build_from_stretched_slice(arr);
    }

    fn build_from_stretched_slice(&mut self, stretched32: &[u8; CHAMFER_LEN]) {
        for (qi, &(qx0, qy0)) in TIGHT_QUAD_ORIGINS.iter().enumerate() {
            self.quads[qi].build_from_quadrant(stretched32, qx0, qy0);
        }
    }
}

/// Score two precomputed [`TightQuadChamfer`] buffers via robust drop-worst-1 aggregation.
#[inline]
pub fn tight_quad_chamfer_similarity_grids(q: &TightQuadChamfer, c: &TightQuadChamfer) -> f32 {
    let mut sims = [0.0f32; 4];
    let mut valid_count = 0usize;
    for qi in 0..4 {
        if q.quads[qi].valid && c.quads[qi].valid {
            sims[valid_count] = quad16_pair_similarity(&q.quads[qi], &c.quads[qi]);
            valid_count += 1;
        }
    }
    match valid_count {
        0 => 0.0,
        4 => {
            sims.sort_by(|a, b| a.total_cmp(b));
            (sims[1] + sims[2] + sims[3]) / 3.0
        }
        n => sims[..n].iter().sum::<f32>() / n as f32,
    }
}

/// Independent tight-cropped `16×16` quadrant 4-orientation Chamfer similarity in `[0.0, 1.0]`.
///
/// Tight-stretches both `32×32` skeleton masks to `[2..30] × [2..30]`, slices each into 4
/// overlapping `18×18` quadrants (`TL, TR, BL, BR`), independently tight-crops and stretches
/// each populated quadrant (`>= 3` pixels) into a `16×16` 4-orientation Chamfer grid (`2 KB`
/// distance planes on stack), scores bidirectional Chamfer with `±1px` local shift tolerance and
/// a mild per-quadrant foreground-count guard, and aggregates via robust drop-worst-1 (mean of
/// top 3 when all 4 quadrants are valid).
pub fn tight_quad_chamfer_similarity(q_skel32: &BinaryMask, c_skel32: &BinaryMask) -> f32 {
    let tq = TightQuadChamfer::from_skel32(q_skel32);
    let tc = TightQuadChamfer::from_skel32(c_skel32);
    tight_quad_chamfer_similarity_grids(&tq, &tc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_angles_and_formatting() {
        assert_eq!(parse_angles("0").unwrap(), vec![0.0]);
        assert_eq!(parse_angles("-8,0,8").unwrap(), vec![-8.0, 0.0, 8.0]);
        assert_eq!(parse_angles("-10, -5, 0, 5, 10").unwrap(), vec![-10.0, -5.0, 0.0, 5.0, 10.0]);
        assert_eq!(parse_angles("0, -0.0, 8, 8.0").unwrap(), vec![0.0, 8.0]);
        assert!(parse_angles("").is_err());
        assert!(parse_angles("200").is_err());
        assert!(parse_angles("abc").is_err());

        assert_eq!(format_angle_tag(0.0), "");
        assert_eq!(format_angle_tag(8.0), " [+8°]");
        assert_eq!(format_angle_tag(-8.0), " [-8°]");
        assert_eq!(format_angle_tag(7.5), " [+7.5°]");
        assert_eq!(format_angle_short(0.0), "");
        assert_eq!(format_angle_short(8.0), "+8°");
        assert_eq!(format_angle_short(-10.0), "-10°");
    }

    #[test]
    fn test_rotate_binary_mask_no_clipping_and_tight_recrop() {
        let mut bar = BinaryMask::zeros(48, 48);
        // Vertical bar spanning nearly full height
        for y in 2..46 {
            for x in 22..26 {
                bar.set(x, y, true);
            }
        }
        let rot = rotate_binary_mask(&bar, 15.0);
        let tb = tight_bbox(&rot).unwrap();
        assert_eq!(tb.x0, 0);
        assert_eq!(tb.y0, 0);
        assert_eq!(tb.width(), rot.width);
        assert_eq!(tb.height(), rot.height);
        // Rotated bar must span horizontally (tilted) and preserve foreground mass
        assert!(rot.width >= 10);
        assert!(rot.height >= 38);
        assert!(rot.count_ones() >= 120);
    }

    #[test]
    fn test_chamfer_symmetry_bounds_and_jitter_resilience() {
        // Two 48x48 masks: base cross, 2px jittered cross, and distant corner dot
        let mut base = BinaryMask::zeros(48, 48);
        let mut jittered = BinaryMask::zeros(48, 48);
        let mut distant = BinaryMask::zeros(48, 48);

        for i in 8..40 {
            base.set(24, i, true);
            base.set(i, 24, true);

            // Shift horizontal bar down by 2px and vertical bar right by 2px
            jittered.set(26, i, true);
            jittered.set(i, 26, true);
        }
        for y in 2..8 {
            for x in 2..8 {
                distant.set(x, y, true);
            }
        }

        let g_base = ChamferGrid::from_mask(&base);
        let g_jit = ChamferGrid::from_mask(&jittered);
        let g_dist = ChamferGrid::from_mask(&distant);

        // Self-similarity == 1.0
        let self_sim = chamfer_similarity(&g_base, &g_base, CHAMFER_SIGMA);
        assert!((self_sim - 1.0).abs() < 1e-6);

        // Exact symmetry
        let s_ab = chamfer_similarity(&g_base, &g_jit, CHAMFER_SIGMA);
        let s_ba = chamfer_similarity(&g_jit, &g_base, CHAMFER_SIGMA);
        assert!((s_ab - s_ba).abs() < 1e-6);

        let s_ad = chamfer_similarity(&g_base, &g_dist, CHAMFER_SIGMA);
        let s_da = chamfer_similarity(&g_dist, &g_base, CHAMFER_SIGMA);
        assert!((s_ad - s_da).abs() < 1e-6);

        // Bounded in [0, 1] and resilient to 2px jitter
        assert!((0.0..=1.0).contains(&s_ab));
        assert!((0.0..=1.0).contains(&s_ad));
        assert!(
            s_ab > 0.65,
            "2px jittered cross should retain high Chamfer similarity, got {s_ab:.4}"
        );
        assert!(
            s_ab > s_ad + 0.35,
            "jittered cross ({s_ab:.4}) should strongly beat distant shape ({s_ad:.4})"
        );
    }

    #[test]
    fn test_4orientation_chamfer_separates_orthogonal_strokes_and_blocks_dense_blob_hubness() {
        // 1. Pure horizontal bar vs pure vertical bar: orthogonal tangents must score very low
        let mut hbar = BinaryMask::zeros(64, 64);
        let mut vbar = BinaryMask::zeros(64, 64);
        for i in 12..52 {
            hbar.set(i, 32, true);
            vbar.set(32, i, true);
        }
        let g_h = ChamferGrid::from_mask(&hbar);
        let g_v = ChamferGrid::from_mask(&vbar);
        assert!(g_h.fg_lens[0] > 10 && g_h.fg_lens[2] == 0);
        assert!(g_v.fg_lens[2] > 10 && g_v.fg_lens[0] == 0);
        let s_hv = chamfer_similarity(&g_h, &g_v, CHAMFER_SIGMA);
        assert!(
            s_hv < 0.05,
            "orthogonal 0° vs 90° strokes should score near 0 in 4-orientation Chamfer, got {s_hv:.4}"
        );

        // 2. Dense noise-mesh hubness attack: dense scribble covering the grid must NOT beat
        //    a clean slightly-jittered match of a sparse cross!
        let mut sparse_q = BinaryMask::zeros(64, 64);
        let mut sparse_jit = BinaryMask::zeros(64, 64);
        for i in 10..54 {
            sparse_q.set(32, i, true);
            sparse_q.set(i, 32, true);
            sparse_jit.set(34, i, true);
            sparse_jit.set(i, 34, true);
        }

        // Dense grid-mesh blob covering every 3rd row & column (high foreground density)
        let mut dense_blob = BinaryMask::zeros(64, 64);
        for y in 6..58 {
            for x in 6..58 {
                if y % 3 == 0 || x % 3 == 0 {
                    dense_blob.set(x, y, true);
                }
            }
        }

        let g_q = ChamferGrid::from_mask(&sparse_q);
        let g_jit = ChamferGrid::from_mask(&sparse_jit);
        let g_blob = ChamferGrid::from_mask(&dense_blob);

        let s_true = chamfer_similarity(&g_q, &g_jit, CHAMFER_SIGMA);
        let s_blob = chamfer_similarity(&g_q, &g_blob, CHAMFER_SIGMA);
        assert!(
            s_true > 0.70 && s_blob < 0.35 && s_true > s_blob + 0.40,
            "dense blob ({s_blob:.4}) must NOT hijack sparse query over jittered match ({s_true:.4})"
        );
    }

    #[test]
    fn test_elastic_quad_chamfer_warp_resilience_and_hubness_guard() {
        // Construct a 32x32 skeleton with distinct corner motifs in all 4 quadrants:
        // Q0 (TL): horizontal bar, Q1 (TR): vertical bar, Q2 (BL): vertical bar, Q3 (BR): horizontal bar
        let draw_quad_glyph = |shifts: [(isize, isize); 4]| -> BinaryMask {
            let mut m = BinaryMask::zeros(32, 32);
            let put = |m: &mut BinaryMask, x: isize, y: isize| {
                if (0..32).contains(&x) && (0..32).contains(&y) {
                    m.set(x as usize, y as usize, true);
                }
            };
            // Q0 (TL): horizontal bar at y=7, x=4..12
            let (dy0, dx0) = shifts[0];
            for x in 4..12isize {
                put(&mut m, x + dx0, 7 + dy0);
            }
            // Q1 (TR): vertical bar at x=24, y=4..12
            let (dy1, dx1) = shifts[1];
            for y in 4..12isize {
                put(&mut m, 24 + dx1, y + dy1);
            }
            // Q2 (BL): vertical bar at x=7, y=20..28
            let (dy2, dx2) = shifts[2];
            for y in 20..28isize {
                put(&mut m, 7 + dx2, y + dy2);
            }
            // Q3 (BR): horizontal bar at y=24, x=20..28
            let (dy3, dx3) = shifts[3];
            for x in 20..28isize {
                put(&mut m, x + dx3, 24 + dy3);
            }
            m
        };

        let base = draw_quad_glyph([(0, 0), (0, 0), (0, 0), (0, 0)]);
        // Independently shift each quadrant by ±3 px in opposing directions
        let warped = draw_quad_glyph([(3, 3), (3, -3), (-3, 3), (-3, -3)]);

        // Unrelated dense crosshatch distractor flooding all 4 quadrants
        let mut dense_distractor = BinaryMask::zeros(32, 32);
        for y in 2..30 {
            for x in 2..30 {
                if y % 3 == 0 || x % 3 == 0 {
                    dense_distractor.set(x, y, true);
                }
            }
        }

        let g_base = ChamferGrid::from_mask(&base);
        let g_warp = ChamferGrid::from_mask(&warped);
        let g_dense = ChamferGrid::from_mask(&dense_distractor);

        // 1. Identical masks must score > 0.95 (exact 1.0)
        let s_ident = elastic_quad_chamfer_similarity(&g_base, &g_base, CHAMFER_SIGMA);
        assert!(
            s_ident > 0.95,
            "identical mask elastic quad similarity must exceed 0.95, got {s_ident:.4}"
        );

        // Symmetry check
        let s_eq_ab = elastic_quad_chamfer_similarity(&g_base, &g_warp, CHAMFER_SIGMA);
        let s_eq_ba = elastic_quad_chamfer_similarity(&g_warp, &g_base, CHAMFER_SIGMA);
        assert!((s_eq_ab - s_eq_ba).abs() < 1e-6);

        // 2. Independently ±3px shifted quadrants must score significantly higher in elastic quad
        //    than rigid Chamfer AND strongly beat the unrelated dense crosshatch distractor
        let s_rigid = chamfer_similarity(&g_base, &g_warp, CHAMFER_SIGMA);
        let s_dense = elastic_quad_chamfer_similarity(&g_base, &g_dense, CHAMFER_SIGMA);
        assert!(
            s_eq_ab > s_rigid + 0.25,
            "elastic quad ({s_eq_ab:.4}) must significantly beat rigid Chamfer ({s_rigid:.4}) on ±3px independently shifted quadrants"
        );
        assert!(
            s_eq_ab > s_dense + 0.40,
            "elastic quad on warped glyph ({s_eq_ab:.4}) must strongly separate from dense crosshatch distractor ({s_dense:.4})"
        );
    }

    #[test]
    fn test_stretch_mask_32x32_aligns_narrow_and_square_glyphs() {
        // Narrow 0.45-aspect 32x32 skeleton (x in 10..22, y in 2..30) vs square 32x32 skeleton (x in 2..30, y in 2..30)
        let draw_box_cross_32 = |x0: usize, x1: usize| -> BinaryMask {
            let mut m = BinaryMask::zeros(32, 32);
            let xm = (x0 + x1) / 2;
            for y in 2..30 {
                m.set(x0, y, true);
                m.set(x1, y, true);
                m.set(xm, y, true);
            }
            for x in x0..=x1 {
                m.set(x, 2, true);
                m.set(x, 16, true);
                m.set(x, 29, true);
            }
            m
        };

        let narrow = draw_box_cross_32(10, 22);
        let square = draw_box_cross_32(2, 29);

        let g_narrow_lb = ChamferGrid::from_mask(&narrow);
        let g_square_lb = ChamferGrid::from_mask(&square);
        let sim_lb = chamfer_similarity(&g_narrow_lb, &g_square_lb, CHAMFER_SIGMA);

        let mut narrow_st = BinaryMask::zeros(32, 32);
        let mut square_st = BinaryMask::zeros(32, 32);
        stretch_mask_32x32(&narrow, &mut narrow_st);
        stretch_mask_32x32(&square, &mut square_st);

        let tb = tight_bbox(&narrow_st).unwrap();
        assert!(
            tb.x0 <= 3 && tb.y0 <= 3 && tb.x1 >= 29 && tb.y1 >= 29,
            "stretched narrow mask must fill [2..30]x[2..30] (within 1px thinning), got {:?}",
            tb
        );

        let g_narrow_st = ChamferGrid::from_mask(&narrow_st);
        let g_square_st = ChamferGrid::from_mask(&square_st);
        let sim_st = chamfer_similarity(&g_narrow_st, &g_square_st, CHAMFER_SIGMA);
        let equad_st = elastic_quad_chamfer_similarity(&g_narrow_st, &g_square_st, CHAMFER_SIGMA);

        assert!(
            sim_st > sim_lb + 0.25 && sim_st > 0.85,
            "stretch_mask_32x32 must snap narrow skeleton onto square skeleton (st={sim_st:.4} vs lb={sim_lb:.4})"
        );
        assert!(
            equad_st > 0.85,
            "elastic quad Chamfer on tight-stretched masks must exceed 0.85, got {equad_st:.4}"
        );
    }

    #[test]
    fn test_tight_quad_chamfer_tolerates_deleted_quadrant_and_narrow_aspect() {
        // Synthetic 4-quadrant 32x32 glyph spanning [2..30]x[2..30] with distinct corner motifs:
        // TL: L-bracket, TR: inverted L-bracket, BL: horizontal+vertical corner, BR: box corner.
        let draw_4quad = |x0: usize, x1: usize, delete_br: bool, corrupt_br: bool| -> BinaryMask {
            let mut m = BinaryMask::zeros(32, 32);
            let xm = (x0 + x1) / 2;
            let qx_l_end = (x0 + (xm - x0) * 3 / 4).max(x0 + 2);
            let qx_r_start = (xm + (x1 - xm) / 4).min(x1.saturating_sub(2));

            // TL (y in 2..13, x in x0..=qx_l_end): top bar + left stem + inner hook
            for x in x0..=qx_l_end {
                m.set(x, 2, true);
                m.set(x, 8, true);
            }
            for y in 2..=13 {
                m.set(x0, y, true);
            }

            // TR (y in 2..13, x in qx_r_start..=x1): top bar + right stem + mid vertical
            for x in qx_r_start..=x1 {
                m.set(x, 2, true);
            }
            for y in 2..=13 {
                m.set(x1, y, true);
                m.set(qx_r_start, y, true);
            }

            // BL (y in 18..=29, x in x0..=qx_l_end): left stem + bottom bar + mid bar
            for y in 18..=29 {
                m.set(x0, y, true);
            }
            for x in x0..=qx_l_end {
                m.set(x, 29, true);
                m.set(x, 22, true);
            }

            // BR (y in 18..=29, x in qx_r_start..=x1)
            if !delete_br {
                if corrupt_br {
                    // Replace BR with an unrelated diagonal X stub (keeps >= 3 px so all 4 quads valid)
                    for k in 0..6 {
                        let px = (qx_r_start + k).min(x1);
                        let py = (20 + k).min(29);
                        m.set(px, py, true);
                    }
                } else {
                    for x in qx_r_start..=x1 {
                        m.set(x, 19, true);
                        m.set(x, 29, true);
                    }
                    for y in 19..=29 {
                        m.set(x1, y, true);
                    }
                }
            }
            m
        };

        let full = draw_4quad(2, 29, false, false);
        // Completely delete BR quadrant AND narrow aspect ratio to ~0.50 (width 15 vs height 28)
        let narrow_deleted_br = draw_4quad(9, 23, true, false);
        // Corrupt BR quadrant AND narrow aspect ratio to ~0.50 (tests drop-worst-1 with 4 valid quads)
        let narrow_corrupt_br = draw_4quad(9, 23, false, true);

        // Unrelated dense glyph filling all 4 quadrants with crosshatch mesh
        let mut dense_unrelated = BinaryMask::zeros(32, 32);
        for y in 2..30 {
            for x in 2..30 {
                if y % 3 == 0 || x % 3 == 0 {
                    dense_unrelated.set(x, y, true);
                }
            }
        }

        let s_self = tight_quad_chamfer_similarity(&full, &full);
        assert!(
            (s_self - 1.0).abs() < 1e-6,
            "self-similarity must be 1.0, got {s_self:.4}"
        );

        let s_del_ab = tight_quad_chamfer_similarity(&full, &narrow_deleted_br);
        let s_del_ba = tight_quad_chamfer_similarity(&narrow_deleted_br, &full);
        assert!(
            (s_del_ab - s_del_ba).abs() < 1e-6,
            "tight_quad_chamfer_similarity must be symmetric ({s_del_ab:.4} vs {s_del_ba:.4})"
        );
        assert!(
            s_del_ab > 0.78,
            "deleted BR quadrant + 0.50 narrowed aspect must still score > 0.78, got {s_del_ab:.4}"
        );

        let s_corrupt = tight_quad_chamfer_similarity(&full, &narrow_corrupt_br);
        assert!(
            s_corrupt > 0.78,
            "drop-worst-1 with corrupted BR quadrant + 0.50 aspect must score > 0.78, got {s_corrupt:.4}"
        );

        let s_dense = tight_quad_chamfer_similarity(&full, &dense_unrelated);
        assert!(
            s_dense < 0.50,
            "unrelated dense glyph must score < 0.50, got {s_dense:.4}"
        );
    }
}
