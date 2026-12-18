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

    // Symmetric foreground-density-ratio guard: neutral up to ~1.33x stroke-length difference,
    // smoothly tapering and strongly clamping extreme (>2.2x) dense-blob hubness mismatches.
    let min_fg = a.unique_fg.min(b.unique_fg) as f32;
    let max_fg = a.unique_fg.max(b.unique_fg).max(1) as f32;
    let fg_ratio = (min_fg / max_fg).clamp(0.0, 1.0);
    let density_guard = if fg_ratio >= 0.75 {
        1.0
    } else if fg_ratio >= (1.0 / 2.2) {
        let low = (1.0f32 / 2.2).sqrt();
        let t = (fg_ratio - (1.0 / 2.2)) / (0.75 - (1.0 / 2.2));
        low + t * (1.0 - low)
    } else {
        fg_ratio.sqrt() * (fg_ratio * 2.2).sqrt()
    };

    (base_sim * density_guard).clamp(0.0, 1.0)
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
}
