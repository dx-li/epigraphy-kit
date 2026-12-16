//! Fast 4-orientation Sobel HOG + thinned density spatial grid descriptor (`5 x 7 x 7 = 245-d`)
//! with upper/lower register sub-vectors, optional 3-band split-register descriptors,
//! shift-tolerant query sets, and auto-vectorized dot-product cosine scoring.

use crate::preprocess::{
    dilate_binary_cross, gaussian_blur_f32, normalize_square_stretch, shift_f32, skeletonize,
    tight_bbox, BBox, BinaryMask, GrayImageF32, ThinningMethod,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

pub const DESC_GRID: usize = 7;
pub const DESC_CHANNELS: usize = 5;
pub const DESC_CELLS: usize = DESC_GRID * DESC_GRID;
pub const DESC_DIM: usize = DESC_CHANNELS * DESC_CELLS; // 5 * 7 * 7 = 245

/// Default 5-point shift offsets `(dy, dx)` for alignment-tolerant query scoring.
pub const DEFAULT_SHIFTS: [(isize, isize); 5] = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)];

/// Ranking mode for CODH and woodblock matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatchMode {
    Full,
    Top,
    Bot,
    Balanced,
}

impl MatchMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            MatchMode::Full => "full",
            MatchMode::Top => "top",
            MatchMode::Bot => "bot",
            MatchMode::Balanced => "balanced",
        }
    }
}

/// Parameters controlling skeleton normalization and 245-d descriptor extraction.
#[derive(Clone, Debug)]
pub struct DescriptorConfig {
    pub size: usize,
    pub pad: usize,
    pub dilate_iters: usize,
    pub resize_threshold: f32,
    pub min_pixels: usize,
    pub min_skeleton_pixels: usize,
    pub blur_sigma: f32,
    pub density_weight: f32,
    pub orient_weight: f32,
    pub upper_frac: f32,
    pub lower_frac: f32,
    pub thinning: ThinningMethod,
    pub compute_3band: bool,
    pub aspect_tolerance: f32,
    pub aspect_penalty: f32,
}

impl Default for DescriptorConfig {
    fn default() -> Self {
        Self {
            size: 48,
            pad: 4,
            dilate_iters: 1,
            resize_threshold: 90.0 / 255.0,
            min_pixels: 12,
            min_skeleton_pixels: 8,
            blur_sigma: 1.4,
            density_weight: 0.45,
            orient_weight: 0.55,
            upper_frac: 0.55,
            lower_frac: 0.55,
            thinning: ThinningMethod::ZhangSuen,
            compute_3band: false,
            aspect_tolerance: 1.8,
            aspect_penalty: 0.06,
        }
    }
}

/// Complete `5 x 7 x 7 = 245-d` descriptor bundle for a glyph.
#[derive(Clone, Debug)]
pub struct GlyphDescriptor245 {
    pub full: [f32; DESC_DIM],
    pub top: [f32; DESC_DIM],
    pub bot: [f32; DESC_DIM],
    pub has_top: bool,
    pub has_bot: bool,
    pub bands: Option<[[f32; DESC_DIM]; 3]>,
    pub aspect: f32,
}

/// Precomputed shifted query descriptors for alignment-tolerant matching.
#[derive(Clone, Debug)]
pub struct QueryDescriptors {
    pub full_shifts: Vec<[f32; DESC_DIM]>,
    pub top_shifts: Vec<[f32; DESC_DIM]>,
    pub bot_shifts: Vec<[f32; DESC_DIM]>,
    pub has_top: bool,
    pub has_bot: bool,
    pub bands: Option<[[f32; DESC_DIM]; 3]>,
    pub aspect: f32,
}

/// Detailed score breakdown across full and split registers.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub score: f32,
    pub full_score: f32,
    pub top_score: f32,
    pub bot_score: f32,
}

/// SIMD-friendly unrolled dot product over 245-element descriptor vectors.
#[inline]
pub fn dot_245(a: &[f32; DESC_DIM], b: &[f32; DESC_DIM]) -> f32 {
    let mut acc = [0.0f32; 8];
    let a_chunks = a.chunks_exact(8);
    let b_chunks = b.chunks_exact(8);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (ac, bc) in a_chunks.zip(b_chunks) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
        acc[4] += ac[4] * bc[4];
        acc[5] += ac[5] * bc[5];
        acc[6] += ac[6] * bc[6];
        acc[7] += ac[7] * bc[7];
    }

    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        sum += av * bv;
    }
    sum
}

/// Cosine similarity between two arbitrary slices (for non-normalized vectors).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let av = a[i] as f64;
        let bv = b[i] as f64;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Prepare a thick thinned skeleton canvas (`size x size` float32 in `{0.0, 1.0}`) from a binary mask.
pub fn prepare_thick_skeleton(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<(GrayImageF32, f32)> {
    let (canvas, aspect) = normalize_square_stretch(
        mask,
        cfg.size,
        cfg.pad,
        cfg.min_pixels,
        cfg.resize_threshold,
    )?;
    let mut skel = skeletonize(&canvas, cfg.thinning);
    if skel.count_ones() < cfg.min_skeleton_pixels {
        skel = canvas;
    }
    let thick = if cfg.dilate_iters > 0 {
        dilate_binary_cross(&skel, cfg.dilate_iters)
    } else {
        skel
    };
    Some((thick.to_f32(), aspect))
}

/// Compute a single unit-L2-norm `5 x 7 x 7 = 245-d` descriptor from a thick skeleton canvas.
///
/// Channel 0: smoothed thinned stroke density pooled on a `7 x 7` spatial grid.
/// Channels 1..4: 4 undirected Sobel gradient orientation bins (`0°, 45°, 90°, 135°`)
/// with soft linear angular voting, pooled on a `7 x 7` spatial grid.
pub fn compute_descriptor_from_canvas(
    thick: &GrayImageF32,
    cfg: &DescriptorConfig,
) -> [f32; DESC_DIM] {
    let w = thick.width;
    let h = thick.height;
    let mut out = [0.0f32; DESC_DIM];
    if w < 3 || h < 3 {
        return out;
    }

    let blurred = gaussian_blur_f32(thick, cfg.blur_sigma);
    let mut cell_counts = [0.0f32; DESC_CELLS];

    let inv_quarter_pi = 4.0f32 / PI;

    for y in 0..h {
        let cy = (y * DESC_GRID) / h;
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let row_m = &blurred.data[ym * w..(ym + 1) * w];
        let row_c = &blurred.data[y * w..(y + 1) * w];
        let row_p = &blurred.data[yp * w..(yp + 1) * w];

        for x in 0..w {
            let cx = (x * DESC_GRID) / w;
            let cell = cy * DESC_GRID + cx;
            cell_counts[cell] += 1.0;

            let val = row_c[x];
            out[cell] += val;

            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);

            // Standard 3x3 Sobel gradients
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
                let bin_f = ang * inv_quarter_pi; // in [0, 4)
                let b0 = (bin_f.floor() as usize) & 3;
                let b1 = (b0 + 1) & 3;
                let frac = bin_f - bin_f.floor();
                let w0 = (1.0 - frac) * mag;
                let w1 = frac * mag;

                out[(1 + b0) * DESC_CELLS + cell] += w0;
                out[(1 + b1) * DESC_CELLS + cell] += w1;
            }
        }
    }

    // Average per spatial cell
    for cell in 0..DESC_CELLS {
        let inv_c = if cell_counts[cell] > 0.0 {
            1.0 / cell_counts[cell]
        } else {
            0.0
        };
        for ch in 0..DESC_CHANNELS {
            out[ch * DESC_CELLS + cell] *= inv_c;
        }
    }

    // Zero-mean & L2-normalize channel 0 (thinned density)
    normalize_block(&mut out[0..DESC_CELLS], cfg.density_weight);
    // Zero-mean & L2-normalize channels 1..4 (4-orientation Sobel HOG) jointly
    normalize_block(&mut out[DESC_CELLS..DESC_DIM], cfg.orient_weight);

    // Final unit L2 normalization of the 245-d vector
    let norm = dot_245(&out, &out).sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

#[inline]
fn normalize_block(slice: &mut [f32], weight: f32) {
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

/// Crop a horizontal band `[y_frac_lo, y_frac_hi]` from a tightly cropped mask.
fn crop_vertical_band(mask: &BinaryMask, bbox: BBox, y_frac_lo: f32, y_frac_hi: f32) -> BinaryMask {
    let ch = bbox.height();
    let y_start = ((ch as f32 * y_frac_lo).floor() as usize).min(ch.saturating_sub(1));
    let y_end = ((ch as f32 * y_frac_hi).ceil() as usize)
        .max(y_start + 1)
        .min(ch);
    mask.crop(BBox {
        x0: bbox.x0,
        y0: bbox.y0 + y_start,
        x1: bbox.x1,
        y1: bbox.y0 + y_end,
    })
}

/// Compute full + top/bottom register (+ optional 3-band) `245-d` descriptors from a binary glyph mask.
pub fn compute_glyph_descriptor(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<GlyphDescriptor245> {
    let bbox = tight_bbox(mask)?;
    let (full_canvas, aspect) = prepare_thick_skeleton(mask, cfg)?;
    let full = compute_descriptor_from_canvas(&full_canvas, cfg);

    // Overlapping upper & lower registers
    let top_mask = crop_vertical_band(mask, bbox, 0.0, cfg.upper_frac);
    let bot_mask = crop_vertical_band(mask, bbox, 1.0 - cfg.lower_frac, 1.0);

    let (top, has_top) = match prepare_thick_skeleton(&top_mask, cfg) {
        Some((canvas, _)) => (compute_descriptor_from_canvas(&canvas, cfg), true),
        None => ([0.0f32; DESC_DIM], false),
    };

    let (bot, has_bot) = match prepare_thick_skeleton(&bot_mask, cfg) {
        Some((canvas, _)) => (compute_descriptor_from_canvas(&canvas, cfg), true),
        None => ([0.0f32; DESC_DIM], false),
    };

    let bands = if cfg.compute_3band {
        let b0 = crop_vertical_band(mask, bbox, 0.0, 0.38);
        let b1 = crop_vertical_band(mask, bbox, 0.31, 0.69);
        let b2 = crop_vertical_band(mask, bbox, 0.62, 1.0);
        let v0 = prepare_thick_skeleton(&b0, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        let v1 = prepare_thick_skeleton(&b1, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        let v2 = prepare_thick_skeleton(&b2, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        Some([v0, v1, v2])
    } else {
        None
    };

    Some(GlyphDescriptor245 {
        full,
        top,
        bot,
        has_top,
        has_bot,
        bands,
        aspect,
    })
}

/// Build shift-tolerant query descriptors for fast scoring against large candidate sets.
pub fn build_query_descriptors(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<QueryDescriptors> {
    let bbox = tight_bbox(mask)?;
    let (full_canvas, aspect) = prepare_thick_skeleton(mask, cfg)?;

    let full_shifts: Vec<[f32; DESC_DIM]> = DEFAULT_SHIFTS
        .iter()
        .map(|&(dy, dx)| {
            let shifted = shift_f32(&full_canvas, dy, dx);
            compute_descriptor_from_canvas(&shifted, cfg)
        })
        .collect();

    let top_mask = crop_vertical_band(mask, bbox, 0.0, cfg.upper_frac);
    let bot_mask = crop_vertical_band(mask, bbox, 1.0 - cfg.lower_frac, 1.0);

    let (top_shifts, has_top) = match prepare_thick_skeleton(&top_mask, cfg) {
        Some((canvas, _)) => (
            DEFAULT_SHIFTS
                .iter()
                .map(|&(dy, dx)| compute_descriptor_from_canvas(&shift_f32(&canvas, dy, dx), cfg))
                .collect(),
            true,
        ),
        None => (Vec::new(), false),
    };

    let (bot_shifts, has_bot) = match prepare_thick_skeleton(&bot_mask, cfg) {
        Some((canvas, _)) => (
            DEFAULT_SHIFTS
                .iter()
                .map(|&(dy, dx)| compute_descriptor_from_canvas(&shift_f32(&canvas, dy, dx), cfg))
                .collect(),
            true,
        ),
        None => (Vec::new(), false),
    };

    let bands = if cfg.compute_3band {
        let b0 = crop_vertical_band(mask, bbox, 0.0, 0.38);
        let b1 = crop_vertical_band(mask, bbox, 0.31, 0.69);
        let b2 = crop_vertical_band(mask, bbox, 0.62, 1.0);
        let v0 = prepare_thick_skeleton(&b0, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        let v1 = prepare_thick_skeleton(&b1, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        let v2 = prepare_thick_skeleton(&b2, cfg)
            .map(|(c, _)| compute_descriptor_from_canvas(&c, cfg))
            .unwrap_or([0.0; DESC_DIM]);
        Some([v0, v1, v2])
    } else {
        None
    };

    Some(QueryDescriptors {
        full_shifts,
        top_shifts,
        bot_shifts,
        has_top,
        has_bot,
        bands,
        aspect,
    })
}

#[inline]
fn best_shift_dot(shifts: &[[f32; DESC_DIM]], cand: &[f32; DESC_DIM]) -> f32 {
    let mut best = -1.0f32;
    for q in shifts {
        let s = dot_245(q, cand);
        if s > best {
            best = s;
        }
    }
    best
}

/// Score a candidate glyph against precomputed shifted query descriptors.
#[inline]
pub fn score_candidate(
    query: &QueryDescriptors,
    cand: &GlyphDescriptor245,
    mode: MatchMode,
    aspect_tolerance: f32,
    aspect_penalty: f32,
) -> ScoreBreakdown {
    let full_raw = best_shift_dot(&query.full_shifts, &cand.full);
    let top_raw = if query.has_top && cand.has_top {
        best_shift_dot(&query.top_shifts, &cand.top)
    } else {
        -1.0
    };
    let bot_raw = if query.has_bot && cand.has_bot {
        best_shift_dot(&query.bot_shifts, &cand.bot)
    } else {
        -1.0
    };

    let qasp = query.aspect.max(1e-3);
    let casp = cand.aspect.max(1e-3);
    let ar = (casp / qasp).max(qasp / casp);
    let penalty = (ar - aspect_tolerance).max(0.0) * aspect_penalty;

    let score = match mode {
        MatchMode::Full => full_raw - penalty,
        MatchMode::Top => top_raw,
        MatchMode::Bot => bot_raw,
        MatchMode::Balanced => {
            let t = if top_raw > -0.99 { top_raw } else { full_raw };
            let b = if bot_raw > -0.99 { bot_raw } else { full_raw };
            0.40 * full_raw + 0.30 * t + 0.30 * b - penalty * 0.5
        }
    };

    ScoreBreakdown {
        score,
        full_score: full_raw,
        top_score: top_raw,
        bot_score: bot_raw,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_arch_glyph(size: usize) -> BinaryMask {
        let mut m = BinaryMask::zeros(size, size);
        // Roof horizontal bar
        for y in 6..10 {
            for x in 8..size - 8 {
                m.set(x, y, true);
            }
        }
        // Left & right walls
        for y in 10..size - 6 {
            for x in 8..12 {
                m.set(x, y, true);
            }
            for x in size - 12..size - 8 {
                m.set(x, y, true);
            }
        }
        // Center vertical stem + inner crossbar
        for y in 12..size - 6 {
            for x in size / 2 - 2..size / 2 + 2 {
                m.set(x, y, true);
            }
        }
        for y in size / 2 - 2..size / 2 + 2 {
            for x in 14..size - 14 {
                m.set(x, y, true);
            }
        }
        m
    }

    fn make_synthetic_diagonal_glyph(size: usize) -> BinaryMask {
        let mut m = BinaryMask::zeros(size, size);
        for i in 6..size - 6 {
            for d in 0..4 {
                if i + d < size {
                    m.set(i + d, i, true);
                    m.set(size - 1 - i, i + d, true);
                }
            }
        }
        m
    }

    #[test]
    fn test_descriptor_dimension_and_unit_norm() {
        let cfg = DescriptorConfig {
            compute_3band: true,
            ..Default::default()
        };
        let mask = make_synthetic_arch_glyph(64);
        let desc = compute_glyph_descriptor(&mask, &cfg).unwrap();
        assert_eq!(desc.full.len(), 245);
        let n_full = dot_245(&desc.full, &desc.full).sqrt();
        assert!((n_full - 1.0).abs() < 1e-4, "full norm = {n_full}");
        assert!(desc.has_top && desc.has_bot);
        assert!(desc.bands.is_some());
    }

    #[test]
    fn test_self_similarity_beats_distinct_glyph() {
        let cfg = DescriptorConfig::default();
        let arch = make_synthetic_arch_glyph(64);
        let diag = make_synthetic_diagonal_glyph(64);

        let q = build_query_descriptors(&arch, &cfg).unwrap();
        let d_same = compute_glyph_descriptor(&arch, &cfg).unwrap();
        let d_diff = compute_glyph_descriptor(&diag, &cfg).unwrap();

        let s_same = score_candidate(&q, &d_same, MatchMode::Balanced, 1.8, 0.06);
        let s_diff = score_candidate(&q, &d_diff, MatchMode::Balanced, 1.8, 0.06);
        assert!(
            s_same.score > 0.95 && s_same.score > s_diff.score + 0.3,
            "same={:?}, diff={:?}",
            s_same,
            s_diff
        );
    }
}
