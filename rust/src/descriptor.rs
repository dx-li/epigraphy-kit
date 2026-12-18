//! Fast 4-orientation Sobel HOG + thinned density spatial grid descriptor (`5 x 7 x 7 = 245-d`)
//! with upper/lower register sub-vectors, optional 3-band split-register descriptors,
//! shift-tolerant query sets, and auto-vectorized dot-product cosine scoring.

use crate::features::{
    chamfer_similarity, rotate_binary_mask, validate_chamfer_weight, ChamferGrid, CHAMFER_SIGMA,
};
use crate::preprocess::{
    dilate_binary_cross, gaussian_blur_f32, mask_hash_fnv1a, normalize_square_letterbox,
    normalize_square_stretch, shift_f32, skeletonize, tight_bbox, BBox, BinaryMask, GrayImageF32,
    ThinningMethod,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

pub const DESC_GRID: usize = 7;
pub const DESC_CHANNELS: usize = 5;
pub const DESC_CELLS: usize = DESC_GRID * DESC_GRID;
pub const DESC_DIM: usize = DESC_CHANNELS * DESC_CELLS; // 5 * 7 * 7 = 245

/// Default 5-point shift offsets `(dy, dx)` for alignment-tolerant query scoring.
pub const DEFAULT_SHIFTS: [(isize, isize); 5] = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)];

/// Stretch-score discount factor used in `--multi-aspect` (`max(letterbox, 0.96 * stretch)`),
/// slightly favoring natural-aspect matches when scores are equal while rescuing narrow woodblock
/// entries matched against wider hand-copied queries.
pub const MULTI_ASPECT_STRETCH_FACTOR: f32 = 0.96;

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
    /// Spatial & register weight for the upper half (default `1.0`).
    pub top_weight: f32,
    /// Spatial & register weight for the lower half (default `1.0`).
    pub bot_weight: f32,
    /// When `true`, letterbox-normalize glyph masks preserving true aspect ratio instead of stretching.
    pub preserve_aspect: bool,
    /// Blending weight in `[0.0, 1.0]` for bidirectional Chamfer contour similarity (default `0.0` = disabled).
    pub chamfer_weight: f32,
}

impl Default for DescriptorConfig {
    fn default() -> Self {
        Self {
            size: 64,
            pad: 4,
            dilate_iters: 1,
            resize_threshold: 135.0 / 255.0,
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
            top_weight: 1.0,
            bot_weight: 1.0,
            preserve_aspect: true,
            chamfer_weight: 0.0,
        }
    }
}

impl DescriptorConfig {
    /// Validate that `top_weight` and `bot_weight` are finite, non-negative, and not both zero,
    /// and that `chamfer_weight` is finite and within `[0.0, 1.0]`.
    pub fn validate_weights(&self) -> Result<()> {
        validate_register_weights(self.top_weight, self.bot_weight)?;
        validate_chamfer_weight(self.chamfer_weight)
    }
}

/// Validate upper/lower register weights: both must be finite, >= 0.0, and sum > 0.0.
pub fn validate_register_weights(top_weight: f32, bot_weight: f32) -> Result<()> {
    if !top_weight.is_finite() || !bot_weight.is_finite() {
        return Err(anyhow!(
            "register weights must be finite numbers, got top_weight={top_weight}, bot_weight={bot_weight}"
        ));
    }
    if top_weight < 0.0 || bot_weight < 0.0 {
        return Err(anyhow!(
            "register weights must be >= 0.0, got top_weight={top_weight}, bot_weight={bot_weight}"
        ));
    }
    if top_weight + bot_weight <= 1e-6 {
        return Err(anyhow!(
            "at least one of --top-weight or --bot-weight must be > 0.0"
        ));
    }
    Ok(())
}

/// Return true if upper/lower register weighting deviates from uniform (`top_weight == bot_weight`).
#[inline]
pub fn has_custom_register_weights(top_weight: f32, bot_weight: f32) -> bool {
    (top_weight - bot_weight).abs() > 1e-6
}

/// Map `(top_weight, bot_weight)` onto the 7 spatial rows of the `7 x 7` descriptor grid.
///
/// Rows `0..3` receive `top_weight`, middle row `3` receives `0.5 * (top_weight + bot_weight)`,
/// and rows `4..7` receive `bot_weight`.
#[inline]
pub fn spatial_row_weights(top_weight: f32, bot_weight: f32) -> [f32; DESC_GRID] {
    let tw = top_weight.max(0.0);
    let bw = bot_weight.max(0.0);
    let mid = 0.5 * (tw + bw);
    [tw, tw, tw, mid, bw, bw, bw]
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
    /// Deterministic 64-bit FNV-1a hash of the normalized binary mask canvas (`size x size`).
    pub mask_hash: u64,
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

/// Precomputed shifted query descriptors for both original and optional mirrored (`反書`) orientations.
#[derive(Clone, Debug)]
pub struct DualQueryDescriptors {
    pub orig: QueryDescriptors,
    pub mirrored: Option<QueryDescriptors>,
}

/// Single precomputed query variant (specific orientation + rotation angle + optional Chamfer DT).
#[derive(Clone, Debug)]
pub struct QueryVariant {
    pub desc: QueryDescriptors,
    pub mirrored: bool,
    pub angle: f32,
    pub chamfer: Option<ChamferGrid>,
}

/// Full precomputed bank of query variants covering all requested `--angles` and optional `--mirror`.
#[derive(Clone, Debug)]
pub struct QueryDescriptorSet {
    pub variants: Vec<QueryVariant>,
}

/// Detailed score breakdown across full and split registers.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub score: f32,
    pub full_score: f32,
    pub top_score: f32,
    pub bot_score: f32,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_score: Option<f32>,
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

/// Prepare the normalized binary canvas (`size x size`), its 1px binary thinned skeleton,
/// and the dilated thick skeleton canvas (`size x size` float32 in `{0.0, 1.0}`), honoring
/// `cfg.preserve_aspect`.
pub fn prepare_canvas_skeleton_and_thick(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<(BinaryMask, BinaryMask, GrayImageF32, f32)> {
    let (canvas, aspect) = if cfg.preserve_aspect {
        normalize_square_letterbox(
            mask,
            cfg.size,
            cfg.pad,
            cfg.min_pixels,
            cfg.resize_threshold,
        )?
    } else {
        normalize_square_stretch(
            mask,
            cfg.size,
            cfg.pad,
            cfg.min_pixels,
            cfg.resize_threshold,
        )?
    };
    let mut skel = skeletonize(&canvas, cfg.thinning);
    if skel.count_ones() < cfg.min_skeleton_pixels {
        skel = canvas.clone();
    }
    let thick = if cfg.dilate_iters > 0 {
        dilate_binary_cross(&skel, cfg.dilate_iters)
    } else {
        skel.clone()
    };
    Some((canvas, skel, thick.to_f32(), aspect))
}

/// Prepare both the 1px binary thinned skeleton and the dilated thick skeleton canvas
/// (`size x size` float32 in `{0.0, 1.0}`) from a binary mask, honoring `cfg.preserve_aspect`.
pub fn prepare_skeleton_and_thick(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<(BinaryMask, GrayImageF32, f32)> {
    prepare_canvas_skeleton_and_thick(mask, cfg).map(|(_, skel, thick, aspect)| (skel, thick, aspect))
}

/// Prepare a thick thinned skeleton canvas (`size x size` float32 in `{0.0, 1.0}`) from a binary mask.
pub fn prepare_thick_skeleton(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<(GrayImageF32, f32)> {
    prepare_skeleton_and_thick(mask, cfg).map(|(_, thick, aspect)| (thick, aspect))
}

/// Compute a single unit-L2-norm `5 x 7 x 7 = 245-d` descriptor from a thick skeleton canvas
/// with uniform spatial grid weights.
///
/// Channel 0: smoothed thinned stroke density pooled on a `7 x 7` spatial grid.
/// Channels 1..4: 4 undirected Sobel gradient orientation bins (`0°, 45°, 90°, 135°`)
/// with soft linear angular voting, pooled on a `7 x 7` spatial grid.
pub fn compute_descriptor_from_canvas(
    thick: &GrayImageF32,
    cfg: &DescriptorConfig,
) -> [f32; DESC_DIM] {
    compute_descriptor_from_canvas_weighted(thick, cfg, None)
}

/// Compute the default `5 x 7 x 7 = 245-d` thinned-density (`0.45`) + 4-orientation Sobel HOG
/// (`0.55`) descriptor directly from a pre-normalized `64×64` 1-px skeleton (`dilate_iters = 1`,
/// `blur_sigma = 1.4`).
pub(crate) fn compute_245_from_skeleton(skel: &BinaryMask) -> [f32; DESC_DIM] {
    let cfg = DescriptorConfig::default();
    let thick = if cfg.dilate_iters > 0 {
        dilate_binary_cross(skel, cfg.dilate_iters).to_f32()
    } else {
        skel.to_f32()
    };
    compute_descriptor_from_canvas(&thick, &cfg)
}

/// Compute the 5 shift-tolerant (`DEFAULT_SHIFTS`) `245-d` thinned-density + 4-orientation Sobel
/// HOG descriptors directly from a pre-normalized `64×64` 1-px skeleton.
pub(crate) fn compute_245_shifts_from_skeleton(skel: &BinaryMask) -> [[f32; DESC_DIM]; 5] {
    let cfg = DescriptorConfig::default();
    let thick = if cfg.dilate_iters > 0 {
        dilate_binary_cross(skel, cfg.dilate_iters).to_f32()
    } else {
        skel.to_f32()
    };
    let mut out = [[0.0f32; DESC_DIM]; 5];
    for (dst, &(dy, dx)) in out.iter_mut().zip(DEFAULT_SHIFTS.iter()) {
        if dy == 0 && dx == 0 {
            *dst = compute_descriptor_from_canvas(&thick, &cfg);
        } else {
            let shifted = shift_f32(&thick, dy, dx);
            *dst = compute_descriptor_from_canvas(&shifted, &cfg);
        }
    }
    out
}

/// Compute a full-glyph `245-d` descriptor applying `cfg.top_weight` / `cfg.bot_weight`
/// spatial row weights to the `7 x 7` grid when custom register weights are configured.
///
/// When `top_weight == bot_weight` (default `1.0 / 1.0`), this is identical to
/// `compute_descriptor_from_canvas`.
pub fn compute_full_descriptor_from_canvas(
    thick: &GrayImageF32,
    cfg: &DescriptorConfig,
) -> [f32; DESC_DIM] {
    if has_custom_register_weights(cfg.top_weight, cfg.bot_weight) {
        let rw = spatial_row_weights(cfg.top_weight, cfg.bot_weight);
        compute_descriptor_from_canvas_weighted(thick, cfg, Some(&rw))
    } else {
        compute_descriptor_from_canvas_weighted(thick, cfg, None)
    }
}

/// Compute a `5 x 7 x 7 = 245-d` descriptor with optional per-row spatial weights `[f32; 7]`.
///
/// Row weights apply weighted mean centering and `sqrt(w_row)` cell scaling before L2 normalization,
/// so the dot product of two weighted unit descriptors equals their exact weighted Pearson cosine.
pub fn compute_descriptor_from_canvas_weighted(
    thick: &GrayImageF32,
    cfg: &DescriptorConfig,
    row_weights: Option<&[f32; DESC_GRID]>,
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

    // Zero-mean & L2-normalize channel 0 (thinned density) and channels 1..4 (Sobel HOG)
    if let Some(rw) = row_weights {
        normalize_block_weighted(&mut out[0..DESC_CELLS], cfg.density_weight, rw);
        normalize_block_weighted(&mut out[DESC_CELLS..DESC_DIM], cfg.orient_weight, rw);
    } else {
        normalize_block(&mut out[0..DESC_CELLS], cfg.density_weight);
        normalize_block(&mut out[DESC_CELLS..DESC_DIM], cfg.orient_weight);
    }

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

#[inline]
fn normalize_block_weighted(slice: &mut [f32], weight: f32, row_weights: &[f32; DESC_GRID]) {
    if slice.is_empty() {
        return;
    }
    let n_ch = slice.len() / DESC_CELLS;
    debug_assert_eq!(n_ch * DESC_CELLS, slice.len());

    let mut w_sum = 0.0f32;
    let mut val_sum = 0.0f32;
    for ch in 0..n_ch {
        let base = ch * DESC_CELLS;
        for (cy, &rw) in row_weights.iter().enumerate() {
            if rw <= 0.0 {
                continue;
            }
            let row_base = base + cy * DESC_GRID;
            for cx in 0..DESC_GRID {
                val_sum += rw * slice[row_base + cx];
                w_sum += rw;
            }
        }
    }
    if w_sum <= 1e-9 {
        slice.fill(0.0);
        return;
    }
    let mean = val_sum / w_sum;

    let mut sq = 0.0f32;
    for ch in 0..n_ch {
        let base = ch * DESC_CELLS;
        for (cy, &rw) in row_weights.iter().enumerate() {
            let sqrt_rw = if rw > 0.0 { rw.sqrt() } else { 0.0 };
            let row_base = base + cy * DESC_GRID;
            for cx in 0..DESC_GRID {
                let v = if rw > 0.0 {
                    sqrt_rw * (slice[row_base + cx] - mean)
                } else {
                    0.0
                };
                slice[row_base + cx] = v;
                sq += v * v;
            }
        }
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

/// Compute full + top/bottom register (+ optional 3-band) `245-d` descriptors from a binary glyph mask,
/// optionally populating a reusable `ChamferGrid` scratch buffer from the full thinned skeleton with
/// zero heap allocation.
pub fn compute_glyph_descriptor_with_chamfer(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
    chamfer_out: Option<&mut ChamferGrid>,
) -> Option<GlyphDescriptor245> {
    let bbox = tight_bbox(mask)?;
    let (norm_canvas, full_skel, full_canvas, aspect) =
        prepare_canvas_skeleton_and_thick(mask, cfg)?;
    let mask_hash = mask_hash_fnv1a(&norm_canvas);
    if let Some(cgrid) = chamfer_out {
        cgrid.build_from_mask(&full_skel);
    }
    let full = compute_full_descriptor_from_canvas(&full_canvas, cfg);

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
        mask_hash,
    })
}

/// Compute full + top/bottom register (+ optional 3-band) `245-d` descriptors from a binary glyph mask.
pub fn compute_glyph_descriptor(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
) -> Option<GlyphDescriptor245> {
    compute_glyph_descriptor_with_chamfer(mask, cfg, None)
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
            compute_full_descriptor_from_canvas(&shifted, cfg)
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

/// Precompute original and (when `mirror == true`) horizontally mirrored (`反書`) query descriptors once.
///
/// Avoids any redundant flipping or thinning inside candidate scanning hot loops.
pub fn build_dual_query_descriptors(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
    mirror: bool,
) -> Option<DualQueryDescriptors> {
    let orig = build_query_descriptors(mask, cfg)?;
    let mirrored = if mirror {
        let flipped = mask.flip_horizontal();
        build_query_descriptors(&flipped, cfg)
    } else {
        None
    };
    Some(DualQueryDescriptors { orig, mirrored })
}

/// Precompute all rotated (and optionally horizontally mirrored) query descriptors + Chamfer DTs
/// ONCE before candidate scanning.
pub fn build_query_descriptor_set(
    mask: &BinaryMask,
    cfg: &DescriptorConfig,
    mirror: bool,
    angles: &[f32],
) -> Option<QueryDescriptorSet> {
    let angle_list: &[f32] = if angles.is_empty() { &[0.0] } else { angles };
    let need_chamfer = cfg.chamfer_weight > 0.0;

    let mut orientations: Vec<(BinaryMask, bool)> = Vec::with_capacity(if mirror { 2 } else { 1 });
    orientations.push((mask.clone(), false));
    if mirror {
        orientations.push((mask.flip_horizontal(), true));
    }

    let mut variants = Vec::with_capacity(orientations.len() * angle_list.len());
    for (base_mask, is_mirrored) in &orientations {
        for &ang in angle_list {
            let norm_ang = if ang.abs() < 1e-4 { 0.0 } else { ang };
            let rot_mask = if norm_ang == 0.0 {
                base_mask.clone()
            } else {
                rotate_binary_mask(base_mask, norm_ang)
            };
            if let Some(desc) = build_query_descriptors(&rot_mask, cfg) {
                let chamfer = if need_chamfer {
                    prepare_skeleton_and_thick(&rot_mask, cfg)
                        .map(|(skel, _, _)| ChamferGrid::from_mask(&skel))
                } else {
                    None
                };
                variants.push(QueryVariant {
                    desc,
                    mirrored: *is_mirrored,
                    angle: norm_ang,
                    chamfer,
                });
            }
        }
    }

    if variants.is_empty() {
        None
    } else {
        Some(QueryDescriptorSet { variants })
    }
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

/// Score a candidate glyph against precomputed shifted query descriptors (default uniform `1.0/1.0` weights).
#[inline]
pub fn score_candidate(
    query: &QueryDescriptors,
    cand: &GlyphDescriptor245,
    mode: MatchMode,
    aspect_tolerance: f32,
    aspect_penalty: f32,
) -> ScoreBreakdown {
    score_candidate_weighted(
        query,
        cand,
        mode,
        aspect_tolerance,
        aspect_penalty,
        1.0,
        1.0,
        false,
    )
}

/// Score a candidate glyph against precomputed shifted query descriptors with decoupled upper/lower weights.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn score_candidate_weighted(
    query: &QueryDescriptors,
    cand: &GlyphDescriptor245,
    mode: MatchMode,
    aspect_tolerance: f32,
    aspect_penalty: f32,
    top_weight: f32,
    bot_weight: f32,
    mirrored: bool,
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
            let tw = top_weight.max(0.0);
            let bw = bot_weight.max(0.0);
            let wsum = tw + bw;
            let (wt, wb) = if wsum > 1e-6 {
                (0.60 * (tw / wsum), 0.60 * (bw / wsum))
            } else {
                (0.30, 0.30)
            };
            0.40 * full_raw + wt * t + wb * b - penalty * 0.5
        }
    };

    ScoreBreakdown {
        score,
        full_score: full_raw,
        top_score: top_raw,
        bot_score: bot_raw,
        mirrored,
        angle: 0.0,
        chamfer_score: None,
    }
}

/// Score a candidate against both original and optional precomputed mirrored (`反書`) query descriptors,
/// keeping the higher score and tagging `mirrored = true/false`.
#[inline]
pub fn score_candidate_dual(
    query: &DualQueryDescriptors,
    cand: &GlyphDescriptor245,
    mode: MatchMode,
    cfg: &DescriptorConfig,
) -> ScoreBreakdown {
    let orig_bd = score_candidate_weighted(
        &query.orig,
        cand,
        mode,
        cfg.aspect_tolerance,
        cfg.aspect_penalty,
        cfg.top_weight,
        cfg.bot_weight,
        false,
    );
    if let Some(ref mir_q) = query.mirrored {
        let mir_bd = score_candidate_weighted(
            mir_q,
            cand,
            mode,
            cfg.aspect_tolerance,
            cfg.aspect_penalty,
            cfg.top_weight,
            cfg.bot_weight,
            true,
        );
        if mir_bd.score > orig_bd.score {
            return mir_bd;
        }
    }
    orig_bd
}

/// Score a candidate against a full precomputed `QueryDescriptorSet` (all angles × original/mirrored)
/// with optional bidirectional Chamfer contour blending, returning the highest-scoring variant.
#[inline]
pub fn score_candidate_set(
    query_set: &QueryDescriptorSet,
    cand: &GlyphDescriptor245,
    cand_chamfer: Option<&ChamferGrid>,
    mode: MatchMode,
    cfg: &DescriptorConfig,
) -> ScoreBreakdown {
    let w_chamfer = cfg.chamfer_weight.clamp(0.0, 1.0);
    let mut best = ScoreBreakdown {
        score: f32::NEG_INFINITY,
        full_score: -1.0,
        top_score: -1.0,
        bot_score: -1.0,
        mirrored: false,
        angle: 0.0,
        chamfer_score: None,
    };

    for v in &query_set.variants {
        let mut bd = score_candidate_weighted(
            &v.desc,
            cand,
            mode,
            cfg.aspect_tolerance,
            cfg.aspect_penalty,
            cfg.top_weight,
            cfg.bot_weight,
            v.mirrored,
        );
        bd.angle = v.angle;
        if w_chamfer > 0.0 {
            if let (Some(ref qc), Some(cc)) = (&v.chamfer, cand_chamfer) {
                let csim = chamfer_similarity(qc, cc, CHAMFER_SIGMA);
                bd.score = (1.0 - w_chamfer) * bd.score + w_chamfer * csim;
                bd.chamfer_score = Some(csim);
            }
        }
        if bd.score > best.score {
            best = bd;
        }
    }

    if !best.score.is_finite() {
        best.score = -1.0;
    }
    best
}

/// Combine aspect-preserving letterbox and aspect-stretched (`stretch`) score breakdowns via
/// `max(letterbox, MULTI_ASPECT_STRETCH_FACTOR * stretch)` (for positive stretch scores).
#[inline]
pub fn merge_multi_aspect_score(
    letterbox: ScoreBreakdown,
    mut stretch: ScoreBreakdown,
) -> ScoreBreakdown {
    let scaled_stretch = if stretch.score > 0.0 {
        MULTI_ASPECT_STRETCH_FACTOR * stretch.score
    } else {
        stretch.score
    };
    if scaled_stretch > letterbox.score {
        stretch.score = scaled_stretch;
        stretch
    } else {
        letterbox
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

    fn make_asymmetric_glyph(size: usize) -> BinaryMask {
        // Strongly left-right asymmetric glyph: left vertical spine + diagonal stroke (45°)
        // + upper-right hook, so mirroring reverses both spatial mass and diagonal Sobel bin!
        let mut m = BinaryMask::zeros(size, size);
        // Left vertical spine
        for y in 6..size - 6 {
            for x in 10..15 {
                m.set(x, y, true);
            }
        }
        // Top-left to bottom-right diagonal leg
        for i in 0..size - 16 {
            for d in 0..4 {
                m.set(12 + i + d, 8 + i, true);
            }
        }
        // Middle bar extending only right
        for y in size / 2 - 2..size / 2 + 2 {
            for x in 10..size - 12 {
                m.set(x, y, true);
            }
        }
        m
    }

    fn make_compound_glyph(size: usize, upper_roof: bool, lower_box: bool) -> BinaryMask {
        let mut m = BinaryMask::zeros(size, size);
        if upper_roof {
            // Distinct upper horizontal roof + center vertical crest
            for y in 6..10 {
                for x in 8..size - 8 {
                    m.set(x, y, true);
                }
            }
            for y in 10..26 {
                for x in 8..12 {
                    m.set(x, y, true);
                }
                for x in size - 12..size - 8 {
                    m.set(x, y, true);
                }
                for x in size / 2 - 2..size / 2 + 2 {
                    m.set(x, y, true);
                }
            }
        } else {
            // Distinct upper X diagonals
            for i in 0..20 {
                for d in 0..4 {
                    m.set(12 + i + d, 6 + i, true);
                    m.set(size - 13 - i - d, 6 + i, true);
                }
            }
        }

        if lower_box {
            // Distinct lower closed box with center crossbar
            for y in 36..40 {
                for x in 12..size - 12 {
                    m.set(x, y, true);
                }
            }
            for y in 54..58 {
                for x in 12..size - 12 {
                    m.set(x, y, true);
                }
            }
            for y in 36..58 {
                for x in 12..16 {
                    m.set(x, y, true);
                }
                for x in size - 16..size - 12 {
                    m.set(x, y, true);
                }
            }
            for y in 45..49 {
                for x in 16..size - 16 {
                    m.set(x, y, true);
                }
            }
        } else {
            // Distinct lower V-chevron
            for i in 0..20 {
                for d in 0..4 {
                    m.set(12 + i + d, 36 + i, true);
                    m.set(size - 13 - i - d, 36 + i, true);
                }
            }
        }
        m
    }

    #[test]
    fn test_dual_mirror_scoring_matches_reversed_asymmetric_glyph() {
        let cfg = DescriptorConfig::default();
        let orig = make_asymmetric_glyph(64);
        let rev = orig.flip_horizontal();

        let q_no_mirror = build_dual_query_descriptors(&orig, &cfg, false).unwrap();
        let q_mirror = build_dual_query_descriptors(&orig, &cfg, true).unwrap();
        let d_rev = compute_glyph_descriptor(&rev, &cfg).unwrap();
        let d_orig = compute_glyph_descriptor(&orig, &cfg).unwrap();

        let s_nomir = score_candidate_dual(&q_no_mirror, &d_rev, MatchMode::Balanced, &cfg);
        let s_mir_rev = score_candidate_dual(&q_mirror, &d_rev, MatchMode::Balanced, &cfg);
        let s_mir_orig = score_candidate_dual(&q_mirror, &d_orig, MatchMode::Balanced, &cfg);

        assert!(!s_nomir.mirrored);
        assert!(s_mir_rev.mirrored, "mirrored candidate should report mirrored=true");
        assert!(!s_mir_orig.mirrored, "original candidate should report mirrored=false");
        assert!(
            s_mir_rev.score > 0.90 && s_mir_rev.score > s_nomir.score + 0.35,
            "s_nomir={:?}, s_mir_rev={:?}",
            s_nomir,
            s_mir_rev
        );
    }

    #[test]
    fn test_decoupled_top_bot_register_weights() {
        // Query: roof on top + box on bottom
        // Cand A: same roof on top, DIFFERENT chevron on bottom
        // Cand B: DIFFERENT X on top, same box on bottom
        let query = make_compound_glyph(64, true, true);
        let cand_same_top = make_compound_glyph(64, true, false);
        let cand_same_bot = make_compound_glyph(64, false, true);

        // Top-heavy weighting (1.0 / 0.0) should strongly prefer cand_same_top in BOTH Full and Balanced modes
        let cfg_top = DescriptorConfig {
            top_weight: 1.0,
            bot_weight: 0.0,
            ..Default::default()
        };
        let q_top = build_dual_query_descriptors(&query, &cfg_top, false).unwrap();
        let dt_a = compute_glyph_descriptor(&cand_same_top, &cfg_top).unwrap();
        let dt_b = compute_glyph_descriptor(&cand_same_bot, &cfg_top).unwrap();
        let st_a_bal = score_candidate_dual(&q_top, &dt_a, MatchMode::Balanced, &cfg_top);
        let st_b_bal = score_candidate_dual(&q_top, &dt_b, MatchMode::Balanced, &cfg_top);
        let st_a_full = score_candidate_dual(&q_top, &dt_a, MatchMode::Full, &cfg_top);
        let st_b_full = score_candidate_dual(&q_top, &dt_b, MatchMode::Full, &cfg_top);
        assert!(
            st_a_bal.score > st_b_bal.score + 0.25,
            "top-weighted balanced failed: A={:?} B={:?}",
            st_a_bal,
            st_b_bal
        );
        assert!(
            st_a_full.score > st_b_full.score + 0.25,
            "top-weighted full failed: A={:?} B={:?}",
            st_a_full,
            st_b_full
        );

        // Bottom-heavy weighting (0.0 / 1.0) should strongly prefer cand_same_bot in BOTH Full and Balanced modes
        let cfg_bot = DescriptorConfig {
            top_weight: 0.0,
            bot_weight: 1.0,
            ..Default::default()
        };
        let q_bot = build_dual_query_descriptors(&query, &cfg_bot, false).unwrap();
        let db_a = compute_glyph_descriptor(&cand_same_top, &cfg_bot).unwrap();
        let db_b = compute_glyph_descriptor(&cand_same_bot, &cfg_bot).unwrap();
        let sb_a_bal = score_candidate_dual(&q_bot, &db_a, MatchMode::Balanced, &cfg_bot);
        let sb_b_bal = score_candidate_dual(&q_bot, &db_b, MatchMode::Balanced, &cfg_bot);
        let sb_a_full = score_candidate_dual(&q_bot, &db_a, MatchMode::Full, &cfg_bot);
        let sb_b_full = score_candidate_dual(&q_bot, &db_b, MatchMode::Full, &cfg_bot);
        assert!(
            sb_b_bal.score > sb_a_bal.score + 0.25,
            "bot-weighted balanced failed: A={:?} B={:?}",
            sb_a_bal,
            sb_b_bal
        );
        assert!(
            sb_b_full.score > sb_a_full.score + 0.25,
            "bot-weighted full failed: A={:?} B={:?}",
            sb_a_full,
            sb_b_full
        );

        // Invalid weights rejected
        assert!(validate_register_weights(-0.1, 1.0).is_err());
        assert!(validate_register_weights(0.0, 0.0).is_err());
        assert!(validate_register_weights(1.0, 0.3).is_ok());
    }

    #[test]
    fn test_preserve_aspect_separates_narrow_tall_bar_from_wide_square_bar() {
        // Tall narrow rectangular frame (12x56, aspect ~0.21) vs wide square frame (52x52, aspect 1.0)
        let mut narrow = BinaryMask::zeros(64, 64);
        for y in 4..60 {
            for x in 26..38 {
                if !(8..56).contains(&y) || !(29..35).contains(&x) {
                    narrow.set(x, y, true);
                }
            }
        }
        let mut wide = BinaryMask::zeros(64, 64);
        for y in 6..58 {
            for x in 6..58 {
                if !(10..54).contains(&y) || !(10..54).contains(&x) {
                    wide.set(x, y, true);
                }
            }
        }

        // Without preserve_aspect, both frames stretch to the same 40x40 square canvas -> high full cosine!
        let cfg_stretch = DescriptorConfig {
            preserve_aspect: false,
            aspect_penalty: 0.0,
            ..Default::default()
        };
        let q_st = build_query_descriptor_set(&narrow, &cfg_stretch, false, &[0.0]).unwrap();
        let d_st = compute_glyph_descriptor(&wide, &cfg_stretch).unwrap();
        let s_st = score_candidate_set(&q_st, &d_st, None, MatchMode::Full, &cfg_stretch);

        // With preserve_aspect, narrow stays centered narrow while wide fills the canvas -> much lower score!
        let cfg_letter = DescriptorConfig {
            preserve_aspect: true,
            aspect_penalty: 0.0,
            ..Default::default()
        };
        let q_lt = build_query_descriptor_set(&narrow, &cfg_letter, false, &[0.0]).unwrap();
        let d_lt_self = compute_glyph_descriptor(&narrow, &cfg_letter).unwrap();
        let d_lt_wide = compute_glyph_descriptor(&wide, &cfg_letter).unwrap();
        let s_lt_self = score_candidate_set(&q_lt, &d_lt_self, None, MatchMode::Full, &cfg_letter);
        let s_lt_wide = score_candidate_set(&q_lt, &d_lt_wide, None, MatchMode::Full, &cfg_letter);

        assert!(s_lt_self.score > 0.95);
        assert!(
            s_lt_wide.score < s_st.score - 0.30,
            "preserve_aspect should sharply separate narrow vs wide frames: stretch={:.4}, letterbox={:.4}",
            s_st.score,
            s_lt_wide.score
        );
    }

    #[test]
    fn test_multi_angle_rotation_recovers_tilted_glyph_and_exact_angle() {
        let cfg = DescriptorConfig::default();
        let base = make_synthetic_arch_glyph(64);
        let tilted = rotate_binary_mask(&base, 10.0);

        let q_zero = build_query_descriptor_set(&base, &cfg, false, &[0.0]).unwrap();
        let q_multi = build_query_descriptor_set(&base, &cfg, false, &[-10.0, 0.0, 10.0]).unwrap();
        let d_tilted = compute_glyph_descriptor(&tilted, &cfg).unwrap();

        let s_zero = score_candidate_set(&q_zero, &d_tilted, None, MatchMode::Balanced, &cfg);
        let s_multi = score_candidate_set(&q_multi, &d_tilted, None, MatchMode::Balanced, &cfg);

        assert!(
            (s_multi.angle - 10.0).abs() < 1e-3,
            "expected matched angle +10°, got {:?}",
            s_multi
        );
        assert!(
            s_multi.score > s_zero.score + 0.05 && s_multi.score > 0.85,
            "multi-angle ({:.4}) should beat 0-only ({:.4})",
            s_multi.score,
            s_zero.score
        );
    }

    #[test]
    fn test_chamfer_blend_rewards_jittered_strokes() {
        let cfg = DescriptorConfig {
            chamfer_weight: 0.35,
            ..Default::default()
        };
        let arch = make_synthetic_arch_glyph(64);
        let diag = make_synthetic_diagonal_glyph(64);

        // Jitter inner strokes of arch by 2px
        let mut arch_jit = BinaryMask::zeros(64, 64);
        for y in 6..10 {
            for x in 8..56 {
                arch_jit.set(x, y, true);
            }
        }
        for y in 10..58 {
            for x in 10..14 {
                arch_jit.set(x, y, true);
            }
            for x in 50..54 {
                arch_jit.set(x, y, true);
            }
            for x in 32..36 {
                arch_jit.set(x, y, true);
            }
        }
        for y in 32..36 {
            for x in 14..50 {
                arch_jit.set(x, y, true);
            }
        }

        let q = build_query_descriptor_set(&arch, &cfg, false, &[0.0]).unwrap();
        let mut c_jit = ChamferGrid::new();
        let d_jit = compute_glyph_descriptor_with_chamfer(&arch_jit, &cfg, Some(&mut c_jit)).unwrap();
        let mut c_diag = ChamferGrid::new();
        let d_diag = compute_glyph_descriptor_with_chamfer(&diag, &cfg, Some(&mut c_diag)).unwrap();

        let s_jit = score_candidate_set(&q, &d_jit, Some(&c_jit), MatchMode::Balanced, &cfg);
        let s_diag = score_candidate_set(&q, &d_diag, Some(&c_diag), MatchMode::Balanced, &cfg);

        assert!(s_jit.chamfer_score.is_some());
        assert!(s_diag.chamfer_score.is_some());
        let cs_jit = s_jit.chamfer_score.unwrap();
        let cs_diag = s_diag.chamfer_score.unwrap();
        assert!((0.0..=1.0).contains(&cs_jit));
        assert!((0.0..=1.0).contains(&cs_diag));
        assert!(cs_jit > 0.70, "jittered arch chamfer should be high, got {cs_jit:.4}");
        assert!(s_jit.score > s_diag.score + 0.30);
    }
}
