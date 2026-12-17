//! Pure-Rust geometric & contour similarity primitives for v0.7.0+:
//! - Bilinear binary-mask rotation with zero-clipping canvas expansion and tight re-cropping
//! - Comma-separated rotation angle parsing (`--angles -8,0,8`)
//! - Ultra-fast 2-pass Chamfer (3-4) 2D distance transform on a 32×32 skeleton grid
//!   with zero heap allocation in candidate scoring hot loops.

use crate::preprocess::{tight_bbox, BinaryMask};
use anyhow::{anyhow, Result};

/// Grid dimension (`32 x 32`) for the fast 2-pass Chamfer (3-4) distance transform.
pub const CHAMFER_SIZE: usize = 32;
/// Total pixel count (`1024`) in a `ChamferGrid`.
pub const CHAMFER_LEN: usize = CHAMFER_SIZE * CHAMFER_SIZE;
/// Default exponential decay sigma (in grid pixels) mapping bidirectional Chamfer distance to `[0, 1]`.
pub const CHAMFER_SIGMA: f32 = 3.5;

const CHAMFER_INF: u16 = 30_000;
const CHAMFER_ORTHO: u16 = 3;
const CHAMFER_DIAG: u16 = 4;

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
        for x in 0..out_w {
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
                dst_row[x] = 1;
            }
        }
    }

    match tight_bbox(&rotated) {
        Some(tb) => rotated.crop(tb),
        None => rotated,
    }
}

/// Fixed-size stack/reusable `32 x 32` Chamfer (3-4) distance transform & foreground index list.
///
/// Reusing a single `ChamferGrid` per worker thread performs **zero heap allocations**
/// across millions of candidate evaluations.
#[derive(Clone, Debug)]
pub struct ChamferGrid {
    /// 2-pass Chamfer (3-4) distances in units of `1/3` grid pixel.
    pub dist: [u16; CHAMFER_LEN],
    /// Compact list of foreground pixel indices (`0..CHAMFER_LEN`).
    pub fg_indices: [u16; CHAMFER_LEN],
    /// Number of valid entries in `fg_indices`.
    pub fg_len: usize,
}

impl Default for ChamferGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl ChamferGrid {
    /// Create an empty reusable `ChamferGrid` buffer (no heap allocations).
    #[inline]
    pub fn new() -> Self {
        Self {
            dist: [CHAMFER_INF; CHAMFER_LEN],
            fg_indices: [0u16; CHAMFER_LEN],
            fg_len: 0,
        }
    }

    /// Build a `ChamferGrid` directly from a normalized binary skeleton or foreground mask.
    pub fn from_mask(mask: &BinaryMask) -> Self {
        let mut grid = Self::new();
        grid.build_from_mask(mask);
        grid
    }

    /// Populate this reusable buffer in-place from a normalized binary skeleton/foreground mask
    /// using an ultra-fast 2-pass Chamfer (3-4) distance transform (`O(32*32)`, zero allocation).
    pub fn build_from_mask(&mut self, mask: &BinaryMask) {
        self.dist.fill(CHAMFER_INF);
        self.fg_len = 0;

        let w = mask.width;
        let h = mask.height;
        if w == 0 || h == 0 {
            return;
        }

        // Downsample onto 32x32 grid via pixel projection so thin 1px skeleton strokes never drop out
        if w == CHAMFER_SIZE && h == CHAMFER_SIZE {
            for idx in 0..CHAMFER_LEN {
                if mask.data[idx] != 0 {
                    self.dist[idx] = 0;
                }
            }
        } else {
            for sy in 0..h {
                let dy = (sy * CHAMFER_SIZE) / h;
                let dst_row = dy * CHAMFER_SIZE;
                let src_row = &mask.data[sy * w..(sy + 1) * w];
                for sx in 0..w {
                    if src_row[sx] != 0 {
                        let dx = (sx * CHAMFER_SIZE) / w;
                        self.dist[dst_row + dx] = 0;
                    }
                }
            }
        }

        // Collect compact foreground indices
        for idx in 0..CHAMFER_LEN {
            if self.dist[idx] == 0 {
                self.fg_indices[self.fg_len] = idx as u16;
                self.fg_len += 1;
            }
        }
        if self.fg_len == 0 {
            return;
        }

        // Pass 1 (forward): top-left -> bottom-right
        for y in 0..CHAMFER_SIZE {
            let row = y * CHAMFER_SIZE;
            let prev_row = row.wrapping_sub(CHAMFER_SIZE);
            for x in 0..CHAMFER_SIZE {
                let idx = row + x;
                let mut d = self.dist[idx];
                if d == 0 {
                    continue;
                }
                if x > 0 {
                    let cand = self.dist[idx - 1].saturating_add(CHAMFER_ORTHO);
                    if cand < d {
                        d = cand;
                    }
                }
                if y > 0 {
                    let cand = self.dist[prev_row + x].saturating_add(CHAMFER_ORTHO);
                    if cand < d {
                        d = cand;
                    }
                    if x > 0 {
                        let cand = self.dist[prev_row + x - 1].saturating_add(CHAMFER_DIAG);
                        if cand < d {
                            d = cand;
                        }
                    }
                    if x + 1 < CHAMFER_SIZE {
                        let cand = self.dist[prev_row + x + 1].saturating_add(CHAMFER_DIAG);
                        if cand < d {
                            d = cand;
                        }
                    }
                }
                self.dist[idx] = d;
            }
        }

        // Pass 2 (backward): bottom-right -> top-left
        for y in (0..CHAMFER_SIZE).rev() {
            let row = y * CHAMFER_SIZE;
            let next_row = row + CHAMFER_SIZE;
            for x in (0..CHAMFER_SIZE).rev() {
                let idx = row + x;
                let mut d = self.dist[idx];
                if d == 0 {
                    continue;
                }
                if x + 1 < CHAMFER_SIZE {
                    let cand = self.dist[idx + 1].saturating_add(CHAMFER_ORTHO);
                    if cand < d {
                        d = cand;
                    }
                }
                if y + 1 < CHAMFER_SIZE {
                    let cand = self.dist[next_row + x].saturating_add(CHAMFER_ORTHO);
                    if cand < d {
                        d = cand;
                    }
                    if x + 1 < CHAMFER_SIZE {
                        let cand = self.dist[next_row + x + 1].saturating_add(CHAMFER_DIAG);
                        if cand < d {
                            d = cand;
                        }
                    }
                    if x > 0 {
                        let cand = self.dist[next_row + x - 1].saturating_add(CHAMFER_DIAG);
                        if cand < d {
                            d = cand;
                        }
                    }
                }
                self.dist[idx] = d;
            }
        }
    }
}

/// Symmetric bidirectional Chamfer contour similarity in `[0.0, 1.0]`.
///
/// Computes `exp(-mean_bidir_dist / sigma)` where `mean_bidir_dist` is the symmetric average
/// of the mean 3-4 Chamfer distance from `a`'s foreground pixels to `b` and from `b`'s
/// foreground pixels to `a`.
#[inline]
pub fn chamfer_similarity(a: &ChamferGrid, b: &ChamferGrid, sigma: f32) -> f32 {
    if a.fg_len == 0 || b.fg_len == 0 {
        return 0.0;
    }

    let mut sum_ab = 0u32;
    for &idx in &a.fg_indices[..a.fg_len] {
        sum_ab += b.dist[idx as usize] as u32;
    }

    let mut sum_ba = 0u32;
    for &idx in &b.fg_indices[..b.fg_len] {
        sum_ba += a.dist[idx as usize] as u32;
    }

    // Divide by 3.0 to convert from 3-4 Chamfer integer units back to grid pixels
    let mean_ab = (sum_ab as f32) / (3.0 * a.fg_len as f32);
    let mean_ba = (sum_ba as f32) / (3.0 * b.fg_len as f32);
    let mean_bidir = 0.5 * (mean_ab + mean_ba);
    (-mean_bidir / sigma.max(1e-3)).exp().clamp(0.0, 1.0)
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
}
