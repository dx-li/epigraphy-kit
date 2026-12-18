//! Connectedness-independent multi-scale sliding-window woodblock & rubbing matcher.
//!
//! Solves the classic woodblock dictionary segmentation dilemma where connected-component
//! labeling either splits detached archaic radicals or merges glyphs into adjacent
//! regular-script (*kaishu*) commentary. Uses a 2D integral image (summed-area table)
//! for O(1) window ink-fill and outer-border rejection, computes 245-d Sobel HOG +
//! thinned-density descriptors once per surviving window across all queries, and applies
//! per-page IoU Non-Maximum Suppression (NMS).

use crate::codh::extract_query_mask_from_path_with_preprocess;
use crate::descriptor::{
    build_query_descriptor_set, compute_descriptor_from_canvas,
    compute_full_descriptor_from_canvas, dot_245, prepare_skeleton_and_thick,
    prepare_thick_skeleton, score_candidate_set, DescriptorConfig, GlyphDescriptor245, MatchMode,
    QueryDescriptorSet, ScoreBreakdown, DESC_DIM,
};
use crate::features::ChamferGrid;
use crate::preprocess::{
    extract_grayscale, extract_woodblock_page_ink, load_image_path, tight_bbox, BBox,
    BinarizeConfig, BinaryMask, GrayImageF32, PreprocessConfig,
};
use crate::segment::{
    collect_page_images, remove_grid_lines, slice_pages_1based, InkPolarity, NormalizedCropBox,
};
use crate::sheet::{render_woodblock_contact_sheet, resolve_query_sheet_path, SheetHitItem};
use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// 2D summed-area table (integral image) over a binary mask for O(1) rectangle ink sums.
#[derive(Clone, Debug)]
pub struct IntegralImage {
    pub width: usize,
    pub height: usize,
    stride: usize,
    data: Vec<u32>,
}

impl IntegralImage {
    /// Build a `(height + 1) x (width + 1)` integral image in `O(W * H)`.
    pub fn from_mask(mask: &BinaryMask) -> Self {
        let w = mask.width;
        let h = mask.height;
        let stride = w + 1;
        let mut data = vec![0u32; (h + 1) * stride];

        for y in 0..h {
            let src_row = &mask.data[y * w..(y + 1) * w];
            let prev_off = y * stride;
            let curr_off = (y + 1) * stride;
            let mut row_sum = 0u32;
            for x in 0..w {
                row_sum += u32::from(src_row[x] != 0);
                data[curr_off + x + 1] = data[prev_off + x + 1] + row_sum;
            }
        }

        Self {
            width: w,
            height: h,
            stride,
            data,
        }
    }

    /// Return the exact foreground pixel count in half-open box `[x0, x1) x [y0, y1)` in O(1).
    #[inline]
    pub fn rect_sum(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> u32 {
        if x1 <= x0 || y1 <= y0 {
            return 0;
        }
        let s = self.stride;
        let a = self.data[y0 * s + x0];
        let b = self.data[y0 * s + x1];
        let c = self.data[y1 * s + x0];
        let d = self.data[y1 * s + x1];
        d + a - b - c
    }

    /// Compute the foreground ink ratio along the 2-pixel outer border frame of `[x0, x1) x [y0, y1)` in O(1).
    #[inline]
    pub fn border_ink_ratio(&self, x0: usize, y0: usize, x1: usize, y1: usize, bw: usize) -> f32 {
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        if w <= 2 * bw || h <= 2 * bw || bw == 0 {
            return 0.0;
        }
        let total = self.rect_sum(x0, y0, x1, y1);
        let inner = self.rect_sum(x0 + bw, y0 + bw, x1 - bw, y1 - bw);
        let border_ink = total.saturating_sub(inner);
        let border_area = (w * h) - ((w - 2 * bw) * (h - 2 * bw));
        border_ink as f32 / border_area.max(1) as f32
    }
}

/// Parse a comma-separated list of `WxH` window scales (e.g. `"48x56,64x76,84x100"`).
pub fn parse_scales(spec: &str) -> Result<Vec<(usize, usize)>> {
    let mut scales = Vec::new();
    for token in spec.split(|c: char| c == ',' || c.is_whitespace()) {
        let t = token.trim();
        if t.is_empty() {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        let (ws, hs) = lower
            .split_once('x')
            .ok_or_else(|| anyhow!("invalid scale `{t}`, expected `WxH` (e.g. `56x64`)"))?;
        let w: usize = ws.parse()?;
        let h: usize = hs.parse()?;
        if w < 12 || h < 12 {
            return Err(anyhow!("scale `{t}` is too small (minimum 12x12)"));
        }
        scales.push((w, h));
    }
    if scales.is_empty() {
        return Err(anyhow!("provide at least one WxH scale in --scales"));
    }
    Ok(scales)
}

/// Configuration for multi-scale sliding-window woodblock scanning.
#[derive(Clone, Debug)]
pub struct WindowScanConfig {
    pub scales: Vec<(usize, usize)>,
    pub stride: Option<usize>,
    pub min_fill: f32,
    pub max_fill: f32,
    pub max_border_ink: f32,
    pub border_strip_px: usize,
    pub strip_lines: bool,
    pub nms_iou: f32,
    pub max_per_page: usize,
    pub crop_box: Option<NormalizedCropBox>,
    pub page_from: Option<usize>,
    pub page_to: Option<usize>,
    pub polarity: InkPolarity,
    pub mode: MatchMode,
    pub top_k: usize,
    pub color_query: bool,
    /// When true, score each window against both original and horizontally mirrored (`反書`) query.
    pub mirror: bool,
    /// Query rotation angles in degrees to precompute once before scanning (default: `[0.0]`).
    pub angles: Vec<f32>,
    pub bg_sigma: f32,
    pub noise_floor: f32,
    pub contrast_scale: f32,
    pub ink_threshold: f32,
    pub margin_px: usize,
    pub min_hline_frac: f32,
    pub min_vline_frac: f32,
    pub min_hline_px: usize,
    pub min_vline_px: usize,
    pub descriptor: DescriptorConfig,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for WindowScanConfig {
    fn default() -> Self {
        Self {
            scales: vec![(56, 64), (76, 88)],
            stride: None,
            min_fill: 0.08,
            max_fill: 0.45,
            max_border_ink: 1.0,
            border_strip_px: 2,
            strip_lines: true,
            nms_iou: 0.35,
            max_per_page: 3,
            crop_box: None,
            page_from: None,
            page_to: None,
            polarity: InkPolarity::Dark,
            mode: MatchMode::Balanced,
            top_k: 50,
            color_query: false,
            mirror: false,
            angles: vec![0.0],
            bg_sigma: 16.0,
            noise_floor: 10.0,
            contrast_scale: 55.0,
            ink_threshold: 0.28,
            margin_px: 8,
            min_hline_frac: 0.22,
            min_vline_frac: 0.18,
            min_hline_px: 60,
            min_vline_px: 70,
            descriptor: DescriptorConfig::default(),
            binarize: BinarizeConfig::default(),
            preprocess: PreprocessConfig::default(),
        }
    }
}

impl WindowScanConfig {
    /// Resolve the effective window stride (either explicit `--stride` or `min_dim / 4`, min 4px).
    pub fn effective_stride(&self) -> usize {
        if let Some(s) = self.stride {
            return s.max(1);
        }
        let min_dim = self
            .scales
            .iter()
            .map(|&(w, h)| w.min(h))
            .min()
            .unwrap_or(48);
        (min_dim / 4).max(4)
    }
}

/// Single matched sliding-window detection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowHit {
    pub page: String,
    pub page_path: String,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub scale_w: usize,
    pub scale_h: usize,
    pub score: f32,
    pub full_score: f32,
    pub top_score: f32,
    pub bot_score: f32,
    pub aspect: f32,
    pub fill_ratio: f32,
    pub border_ink: f32,
    pub ink_pixels: usize,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_score: Option<f32>,
}

/// Per-query top sliding-window hits.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryWindowResults {
    pub query: String,
    pub query_name: String,
    pub hits: Vec<WindowHit>,
}

/// Complete JSON report returned by `scan_woodblock_windows`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowScanReport {
    pub engine: String,
    pub pages_dir: String,
    pub mode: String,
    pub polarity: String,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub preserve_aspect: bool,
    #[serde(default)]
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
    #[serde(default)]
    pub angles: Vec<f32>,
    #[serde(default)]
    pub chamfer_weight: f32,
    pub top_weight: f32,
    pub bot_weight: f32,
    pub scales: Vec<String>,
    pub stride: usize,
    pub pages_total_found: usize,
    pub pages_scanned: usize,
    pub windows_evaluated: usize,
    pub windows_scored: usize,
    pub elapsed_ms: f64,
    pub pages_per_sec: f64,
    pub results: Vec<QueryWindowResults>,
}

/// Intersection-over-Union of two axis-aligned `(x, y, w, h)` boxes.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bbox_iou(ax: usize, ay: usize, aw: usize, ah: usize, bx: usize, by: usize, bw: usize, bh: usize) -> f32 {
    let x0 = ax.max(bx);
    let y0 = ay.max(by);
    let x1 = (ax + aw).min(bx + bw);
    let y1 = (ay + ah).min(by + bh);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = ((x1 - x0) * (y1 - y0)) as f32;
    let union = (aw * ah + bw * bh) as f32 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Greedy per-page Non-Maximum Suppression sorted by descending score.
pub fn nms_window_hits(mut hits: Vec<WindowHit>, iou_threshold: f32, max_keep: usize) -> Vec<WindowHit> {
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<WindowHit> = Vec::new();
    for cand in hits {
        let overlaps = kept.iter().any(|k| {
            bbox_iou(k.x, k.y, k.w, k.h, cand.x, cand.y, cand.w, cand.h) >= iou_threshold
        });
        if overlaps {
            continue;
        }
        kept.push(cand);
        if max_keep > 0 && kept.len() >= max_keep {
            break;
        }
    }
    kept
}

fn crop_gray_f32(img: &GrayImageF32, bbox: BBox) -> GrayImageF32 {
    let w = bbox.width();
    let h = bbox.height();
    let mut data = Vec::with_capacity(w * h);
    for y in bbox.y0..bbox.y1 {
        let start = y * img.width + bbox.x0;
        data.extend_from_slice(&img.data[start..start + w]);
    }
    GrayImageF32::from_vec(w, h, data)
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

/// Fast single-pass scoring of one surviving window against all queries (and optional
/// rotated/mirrored variants), applying Chamfer distance ONLY in Stage B so Stage A
/// fast HOG/density rejection stays blazing fast.
fn score_window_against_queries(
    crop: &BinaryMask,
    inner_bbox: BBox,
    queries: &[(PathBuf, String, QueryDescriptorSet)],
    cfg: &WindowScanConfig,
    chamfer_scratch: &mut ChamferGrid,
) -> Option<Vec<ScoreBreakdown>> {
    let dcfg = &cfg.descriptor;
    let use_chamfer = dcfg.chamfer_weight > 0.0;
    let stage_a_thr = if use_chamfer {
        if dcfg.chamfer_weight >= 0.99 {
            -1.0
        } else {
            0.05
        }
    } else {
        0.08
    };

    match cfg.mode {
        MatchMode::Full => {
            let (full_skel, full_canvas, aspect) = prepare_skeleton_and_thick(crop, dcfg)?;
            let full = compute_full_descriptor_from_canvas(&full_canvas, dcfg);
            let dummy = GlyphDescriptor245 {
                full,
                top: [0.0; DESC_DIM],
                bot: [0.0; DESC_DIM],
                has_top: false,
                has_bot: false,
                bands: None,
                aspect,
                mask_hash: 0,
            };
            if !use_chamfer {
                return Some(
                    queries
                        .iter()
                        .map(|(_, _, q)| score_candidate_set(q, &dummy, None, MatchMode::Full, dcfg))
                        .collect(),
                );
            }
            // Stage A fast HOG filter before computing Chamfer DT in Stage B
            let best_full = queries
                .iter()
                .flat_map(|(_, _, q)| q.variants.iter())
                .map(|v| best_shift_dot(&v.desc.full_shifts, &full))
                .fold(f32::NEG_INFINITY, f32::max);
            let cand_chamfer = if best_full >= stage_a_thr {
                chamfer_scratch.build_from_mask(&full_skel);
                Some(&*chamfer_scratch)
            } else {
                None
            };
            Some(
                queries
                    .iter()
                    .map(|(_, _, q)| {
                        if cand_chamfer.is_some() {
                            score_candidate_set(q, &dummy, cand_chamfer, MatchMode::Full, dcfg)
                        } else {
                            let mut bd = score_candidate_set(q, &dummy, None, MatchMode::Full, dcfg);
                            bd.score *= 1.0 - dcfg.chamfer_weight.clamp(0.0, 1.0);
                            bd
                        }
                    })
                    .collect(),
            )
        }
        MatchMode::Top => {
            let top_mask = crop_vertical_band(crop, inner_bbox, 0.0, dcfg.upper_frac);
            let (top_canvas, _) = prepare_thick_skeleton(&top_mask, dcfg)?;
            let top = compute_descriptor_from_canvas(&top_canvas, dcfg);
            let aspect = inner_bbox.width() as f32 / inner_bbox.height().max(1) as f32;
            let dummy = GlyphDescriptor245 {
                full: [0.0; DESC_DIM],
                top,
                bot: [0.0; DESC_DIM],
                has_top: true,
                has_bot: false,
                bands: None,
                aspect,
                mask_hash: 0,
            };
            if !use_chamfer {
                return Some(
                    queries
                        .iter()
                        .map(|(_, _, q)| score_candidate_set(q, &dummy, None, MatchMode::Top, dcfg))
                        .collect(),
                );
            }
            let best_top = queries
                .iter()
                .flat_map(|(_, _, q)| q.variants.iter())
                .filter(|v| v.desc.has_top)
                .map(|v| best_shift_dot(&v.desc.top_shifts, &top))
                .fold(f32::NEG_INFINITY, f32::max);
            let cand_chamfer = if best_top >= stage_a_thr {
                prepare_skeleton_and_thick(crop, dcfg).map(|(skel, _, _)| {
                    chamfer_scratch.build_from_mask(&skel);
                    &*chamfer_scratch
                })
            } else {
                None
            };
            Some(
                queries
                    .iter()
                    .map(|(_, _, q)| {
                        if cand_chamfer.is_some() {
                            score_candidate_set(q, &dummy, cand_chamfer, MatchMode::Top, dcfg)
                        } else {
                            let mut bd = score_candidate_set(q, &dummy, None, MatchMode::Top, dcfg);
                            bd.score *= 1.0 - dcfg.chamfer_weight.clamp(0.0, 1.0);
                            bd
                        }
                    })
                    .collect(),
            )
        }
        MatchMode::Bot => {
            let bot_mask = crop_vertical_band(crop, inner_bbox, 1.0 - dcfg.lower_frac, 1.0);
            let (bot_canvas, _) = prepare_thick_skeleton(&bot_mask, dcfg)?;
            let bot = compute_descriptor_from_canvas(&bot_canvas, dcfg);
            let aspect = inner_bbox.width() as f32 / inner_bbox.height().max(1) as f32;
            let dummy = GlyphDescriptor245 {
                full: [0.0; DESC_DIM],
                top: [0.0; DESC_DIM],
                bot,
                has_top: false,
                has_bot: true,
                bands: None,
                aspect,
                mask_hash: 0,
            };
            if !use_chamfer {
                return Some(
                    queries
                        .iter()
                        .map(|(_, _, q)| score_candidate_set(q, &dummy, None, MatchMode::Bot, dcfg))
                        .collect(),
                );
            }
            let best_bot = queries
                .iter()
                .flat_map(|(_, _, q)| q.variants.iter())
                .filter(|v| v.desc.has_bot)
                .map(|v| best_shift_dot(&v.desc.bot_shifts, &bot))
                .fold(f32::NEG_INFINITY, f32::max);
            let cand_chamfer = if best_bot >= stage_a_thr {
                prepare_skeleton_and_thick(crop, dcfg).map(|(skel, _, _)| {
                    chamfer_scratch.build_from_mask(&skel);
                    &*chamfer_scratch
                })
            } else {
                None
            };
            Some(
                queries
                    .iter()
                    .map(|(_, _, q)| {
                        if cand_chamfer.is_some() {
                            score_candidate_set(q, &dummy, cand_chamfer, MatchMode::Bot, dcfg)
                        } else {
                            let mut bd = score_candidate_set(q, &dummy, None, MatchMode::Bot, dcfg);
                            bd.score *= 1.0 - dcfg.chamfer_weight.clamp(0.0, 1.0);
                            bd
                        }
                    })
                    .collect(),
            )
        }
        MatchMode::Balanced => {
            // Stage A: compute full thinned descriptor once (respecting spatial top/bot weights)
            let (full_skel, full_canvas, aspect) = prepare_skeleton_and_thick(crop, dcfg)?;
            let full = compute_full_descriptor_from_canvas(&full_canvas, dcfg);

            let full_scores: Vec<(f32, bool, f32)> = queries
                .iter()
                .map(|(_, _, q)| {
                    let mut best = (f32::NEG_INFINITY, false, 0.0f32);
                    for v in &q.variants {
                        let s = best_shift_dot(&v.desc.full_shifts, &full);
                        if s > best.0 {
                            best = (s, v.mirrored, v.angle);
                        }
                    }
                    if !best.0.is_finite() {
                        best.0 = -1.0;
                    }
                    best
                })
                .collect();
            let best_full = full_scores
                .iter()
                .map(|&(s, _, _)| s)
                .fold(f32::NEG_INFINITY, f32::max);

            // Fast early exit if window has near-zero structural correlation with every query
            // (skips BOTH register thinning AND Stage B Chamfer DT!)
            if best_full < stage_a_thr {
                let scale = if use_chamfer {
                    1.0 - dcfg.chamfer_weight.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                return Some(
                    full_scores
                        .into_iter()
                        .map(|(fs, mirrored, angle)| ScoreBreakdown {
                            score: fs * scale,
                            full_score: fs,
                            top_score: -1.0,
                            bot_score: -1.0,
                            mirrored,
                            angle,
                            chamfer_score: None,
                        })
                        .collect(),
                );
            }

            // Stage B: compute top & bot thinned descriptors (positive-weight registers only)
            // and build candidate Chamfer DT once across all queries/angles/mirrors
            let (top, has_top) = if dcfg.top_weight > 0.0 {
                let top_mask = crop_vertical_band(crop, inner_bbox, 0.0, dcfg.upper_frac);
                match prepare_thick_skeleton(&top_mask, dcfg) {
                    Some((c, _)) => (compute_descriptor_from_canvas(&c, dcfg), true),
                    None => ([0.0; DESC_DIM], false),
                }
            } else {
                ([0.0; DESC_DIM], false)
            };
            let (bot, has_bot) = if dcfg.bot_weight > 0.0 {
                let bot_mask = crop_vertical_band(crop, inner_bbox, 1.0 - dcfg.lower_frac, 1.0);
                match prepare_thick_skeleton(&bot_mask, dcfg) {
                    Some((c, _)) => (compute_descriptor_from_canvas(&c, dcfg), true),
                    None => ([0.0; DESC_DIM], false),
                }
            } else {
                ([0.0; DESC_DIM], false)
            };
            let cand_chamfer = if use_chamfer {
                chamfer_scratch.build_from_mask(&full_skel);
                Some(&*chamfer_scratch)
            } else {
                None
            };
            let desc = GlyphDescriptor245 {
                full,
                top,
                bot,
                has_top,
                has_bot,
                bands: None,
                aspect,
                mask_hash: 0,
            };
            Some(
                queries
                    .iter()
                    .map(|(_, _, q)| {
                        score_candidate_set(q, &desc, cand_chamfer, MatchMode::Balanced, dcfg)
                    })
                    .collect(),
            )
        }
    }
}

/// Scan a directory of woodblock or rubbing pages using connectedness-independent
/// multi-scale sliding windows with integral-image O(1) filtering and per-page IoU NMS.
pub fn scan_woodblock_windows(
    pages_dir: &Path,
    query_paths: &[PathBuf],
    cfg: &WindowScanConfig,
) -> Result<WindowScanReport> {
    let t0 = Instant::now();
    cfg.descriptor.validate_weights()?;
    cfg.preprocess.validate()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }
    if cfg.scales.is_empty() {
        return Err(anyhow!("provide at least one WxH scale in --scales"));
    }

    let all_pages = collect_page_images(pages_dir)?;
    let pages_total_found = all_pages.len();
    if pages_total_found == 0 {
        return Err(anyhow!(
            "no page images found in directory: {}",
            pages_dir.display()
        ));
    }

    let pages = slice_pages_1based(&all_pages, cfg.page_from, cfg.page_to)?;
    if pages.is_empty() {
        return Err(anyhow!(
            "no pages remained after applying --page-from/{:?} --page-to/{:?} to {} found pages",
            cfg.page_from,
            cfg.page_to,
            pages_total_found
        ));
    }

    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };
    let mut queries: Vec<(PathBuf, String, QueryDescriptorSet)> =
        Vec::with_capacity(query_paths.len());
    for qp in query_paths {
        let qmask = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &cfg.preprocess,
        )?;
        let qdesc =
            build_query_descriptor_set(&qmask, &cfg.descriptor, cfg.mirror, &effective_angles)
                .ok_or_else(|| anyhow!("query glyph has too few pixels: {}", qp.display()))?;
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();
        queries.push((qp.clone(), qname, qdesc));
    }

    let stride = cfg.effective_stride();
    let eval_counter = AtomicUsize::new(0);
    let scored_counter = AtomicUsize::new(0);

    let page_maps: Vec<HashMap<usize, Vec<WindowHit>>> = pages
        .par_iter()
        .map(|page_path| {
            let mut per_query_raw: Vec<Vec<WindowHit>> = vec![Vec::new(); queries.len()];
            let img = match load_image_path(page_path) {
                Ok(im) => im,
                Err(_) => return HashMap::new(),
            };
            let mut lum = extract_grayscale(&img);
            if cfg.polarity == InkPolarity::Light {
                for v in &mut lum.data {
                    *v = 255.0 - *v;
                }
            }

            let (offset_x, offset_y, margin) = if let Some(cbox) = cfg.crop_box {
                let px_box = cbox.to_pixel_bbox(lum.width, lum.height);
                lum = crop_gray_f32(&lum, px_box);
                (px_box.x0, px_box.y0, 0usize)
            } else {
                (0usize, 0usize, cfg.margin_px)
            };

            let ink = extract_woodblock_page_ink(
                &lum,
                cfg.bg_sigma,
                cfg.noise_floor,
                cfg.contrast_scale,
                margin,
                margin,
                margin,
                margin,
            );
            let w = ink.width;
            let h = ink.height;
            let raw_bin = BinaryMask::from_vec(
                w,
                h,
                ink.data
                    .iter()
                    .map(|&v| u8::from(v >= cfg.ink_threshold))
                    .collect(),
            );

            let mask = if cfg.strip_lines {
                let min_hline = cfg
                    .min_hline_px
                    .max((w as f32 * cfg.min_hline_frac) as usize);
                let min_vline = cfg
                    .min_vline_px
                    .max((h as f32 * cfg.min_vline_frac) as usize);
                remove_grid_lines(&raw_bin, min_hline, min_vline)
            } else {
                raw_bin
            };

            let sat = IntegralImage::from_mask(&mask);
            let page_name = page_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("page")
                .to_string();
            let page_str = page_path.to_string_lossy().to_string();

            let mut local_eval = 0usize;
            let mut local_scored = 0usize;
            let mut chamfer_scratch = ChamferGrid::new();

            for &(sw, sh) in &cfg.scales {
                if sw > w || sh > h {
                    continue;
                }
                let win_area = (sw * sh) as f32;
                let min_inner_w = (sw / 3).max(8);
                let min_inner_h = (sh / 3).max(8);

                let mut y = 0usize;
                while y + sh <= h {
                    let mut x = 0usize;
                    while x + sw <= w {
                        local_eval += 1;

                        // O(1) foreground fill-ratio rejection
                        let ink_cnt = sat.rect_sum(x, y, x + sw, y + sh);
                        let fill = ink_cnt as f32 / win_area;
                        if fill < cfg.min_fill || fill > cfg.max_fill {
                            x += stride;
                            continue;
                        }

                        // Optional O(1) outer border ink rejection
                        let border_ink = if cfg.max_border_ink < 0.999 {
                            let bi = sat.border_ink_ratio(
                                x,
                                y,
                                x + sw,
                                y + sh,
                                cfg.border_strip_px,
                            );
                            if bi > cfg.max_border_ink {
                                x += stride;
                                continue;
                            }
                            bi
                        } else {
                            sat.border_ink_ratio(x, y, x + sw, y + sh, cfg.border_strip_px)
                        };

                        let crop = mask.crop(BBox {
                            x0: x,
                            y0: y,
                            x1: x + sw,
                            y1: y + sh,
                        });
                        let inner_bbox = match tight_bbox(&crop) {
                            Some(b) => b,
                            None => {
                                x += stride;
                                continue;
                            }
                        };
                        if inner_bbox.width() < min_inner_w || inner_bbox.height() < min_inner_h {
                            x += stride;
                            continue;
                        }

                        local_scored += 1;
                        if let Some(breakdowns) = score_window_against_queries(
                            &crop,
                            inner_bbox,
                            &queries,
                            cfg,
                            &mut chamfer_scratch,
                        ) {
                            let hit_x = offset_x + x + inner_bbox.x0;
                            let hit_y = offset_y + y + inner_bbox.y0;
                            let hit_w = inner_bbox.width();
                            let hit_h = inner_bbox.height();
                            let aspect = hit_w as f32 / hit_h.max(1) as f32;

                            for (q_idx, bd) in breakdowns.into_iter().enumerate() {
                                per_query_raw[q_idx].push(WindowHit {
                                    page: page_name.clone(),
                                    page_path: page_str.clone(),
                                    x: hit_x,
                                    y: hit_y,
                                    w: hit_w,
                                    h: hit_h,
                                    scale_w: sw,
                                    scale_h: sh,
                                    score: (bd.score * 10000.0).round() / 10000.0,
                                    full_score: (bd.full_score * 10000.0).round() / 10000.0,
                                    top_score: (bd.top_score * 10000.0).round() / 10000.0,
                                    bot_score: (bd.bot_score * 10000.0).round() / 10000.0,
                                    aspect: (aspect * 1000.0).round() / 1000.0,
                                    fill_ratio: (fill * 1000.0).round() / 1000.0,
                                    border_ink: (border_ink * 1000.0).round() / 1000.0,
                                    ink_pixels: ink_cnt as usize,
                                    mirrored: bd.mirrored,
                                    angle: bd.angle,
                                    chamfer_score: bd
                                        .chamfer_score
                                        .map(|c| (c * 10000.0).round() / 10000.0),
                                });
                            }
                        }

                        x += stride;
                    }
                    y += stride;
                }
            }

            eval_counter.fetch_add(local_eval, Ordering::Relaxed);
            scored_counter.fetch_add(local_scored, Ordering::Relaxed);

            // Per-page IoU NMS + per-page cap
            let mut local_map: HashMap<usize, Vec<WindowHit>> = HashMap::new();
            for (q_idx, raw_hits) in per_query_raw.into_iter().enumerate() {
                if !raw_hits.is_empty() {
                    let suppressed = nms_window_hits(raw_hits, cfg.nms_iou, cfg.max_per_page);
                    local_map.insert(q_idx, suppressed);
                }
            }
            local_map
        })
        .collect();

    let mut merged: Vec<Vec<WindowHit>> = vec![Vec::new(); queries.len()];
    for map in page_maps {
        for (q_idx, hits) in map {
            merged[q_idx].extend(hits);
        }
    }

    let mut results = Vec::with_capacity(queries.len());
    for ((qp, qname, _), mut hits) in queries.into_iter().zip(merged.into_iter()) {
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(cfg.top_k);
        results.push(QueryWindowResults {
            query: qp.to_string_lossy().to_string(),
            query_name: qname,
            hits,
        });
    }

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let pages_scanned = pages.len();
    let pps = if elapsed_secs > 1e-6 {
        pages_scanned as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(WindowScanReport {
        engine: "rust".to_string(),
        pages_dir: pages_dir.to_string_lossy().to_string(),
        mode: cfg.mode.as_str().to_string(),
        polarity: cfg.polarity.as_str().to_string(),
        mirror: cfg.mirror,
        preserve_aspect: cfg.descriptor.preserve_aspect,
        dog: cfg.preprocess.dog,
        drop_border_components: cfg.preprocess.drop_border_components,
        angles: effective_angles,
        chamfer_weight: cfg.descriptor.chamfer_weight,
        top_weight: cfg.descriptor.top_weight,
        bot_weight: cfg.descriptor.bot_weight,
        scales: cfg.scales.iter().map(|(w, h)| format!("{w}x{h}")).collect(),
        stride,
        pages_total_found,
        pages_scanned,
        windows_evaluated: eval_counter.load(Ordering::Relaxed),
        windows_scored: scored_counter.load(Ordering::Relaxed),
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        pages_per_sec: (pps * 10.0).round() / 10.0,
        results,
    })
}

/// Render visual contact-sheet PNG(s) from a `WindowScanReport`.
///
/// Writes exact `out_path` when the report contains 1 query, or `<stem>_<query_name>.<ext>`
/// per query when multiple queries were scanned.
pub fn render_window_contact_sheets(
    report: &WindowScanReport,
    out_path: &Path,
    cols: usize,
    limit: usize,
) -> Result<Vec<PathBuf>> {
    let total_queries = report.results.len();
    let mut written = Vec::with_capacity(total_queries);
    for qr in &report.results {
        let target = resolve_query_sheet_path(out_path, &qr.query_name, total_queries);
        let items: Vec<SheetHitItem<'_>> = qr
            .hits
            .iter()
            .map(|h| SheetHitItem {
                page: &h.page,
                page_path: &h.page_path,
                x: h.x,
                y: h.y,
                w: h.w,
                h: h.h,
                score: h.score,
                mirrored: h.mirrored,
                angle: h.angle,
            })
            .collect();
        let title = format!("WINDOW-SCAN: {}", qr.query_name);
        render_woodblock_contact_sheet(
            &title,
            Path::new(&qr.query),
            &items,
            &target,
            cols,
            limit,
            report.mirror,
        )?;
        written.push(target);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{scan_woodblock_segments, SegmentScanConfig};
    use image::{GrayImage, Luma};
    use tempfile::tempdir;

    /// Draw a realistic 3-part detached archaic glyph (`44 x 56`) with 7-pixel vertical gaps
    /// between its upper roof, middle arch, and lower detached base — so connected-component
    /// labeling with default dilate_radius=2 splits it into 3 separate fragments!
    fn draw_detached_3part_glyph(img: &mut GrayImage, ox: u32, oy: u32, fg: u8) {
        // Part 1: Upper roof bar (y = 0..5, x = 4..40) + central crest
        for y in 0..5 {
            for x in 4..40 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 0..9 {
            for x in 20..24 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        // Gap of 8px (y = 9..17)
        // Part 2: Middle inverted-U arch (y = 17..35, x = 6..38)
        for y in 17..21 {
            for x in 6..38 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 21..35 {
            for x in 6..10 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
            for x in 34..38 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        // Gap of 8px (y = 35..43)
        // Part 3: Lower detached base box (y = 43..56, x = 10..34)
        for y in 43..47 {
            for x in 10..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 52..56 {
            for x in 10..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 47..52 {
            for x in 10..14 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
            for x in 30..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
    }

    fn draw_distractor_cross(img: &mut GrayImage, ox: u32, oy: u32, fg: u8) {
        for i in 0..42u32 {
            for d in 0..4u32 {
                img.put_pixel(ox + (i + d).min(43), oy + i, Luma([fg]));
                img.put_pixel(ox + 43 - (i + d).min(43), oy + i, Luma([fg]));
            }
        }
    }

    #[test]
    fn test_integral_image_exact_sums_and_border_ratio() {
        let mut mask = BinaryMask::zeros(20, 20);
        for y in 4..14 {
            for x in 5..15 {
                mask.set(x, y, true);
            }
        }
        let sat = IntegralImage::from_mask(&mask);
        assert_eq!(sat.rect_sum(5, 4, 15, 14), 100);
        assert_eq!(sat.rect_sum(0, 0, 20, 20), 100);
        assert_eq!(sat.rect_sum(0, 0, 5, 20), 0);
        // Box [3, 17) x [2, 16) has empty 2px border around the 10x10 square
        assert!((sat.border_ink_ratio(3, 2, 17, 16, 2) - 0.0).abs() < 1e-6);
        // Box [5, 15) x [4, 14) is solid ink so border ratio is 1.0
        assert!((sat.border_ink_ratio(5, 4, 15, 14, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_window_scan_finds_detached_multipart_glyph_and_applies_nms_and_filters() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        // Page 1: detached 3-part target glyph at (60, 48), distractor X at (175, 50),
        // solid circle at (175, 160), and lower-register distractor excluded by crop-box
        let mut p1 = GrayImage::from_pixel(280, 280, Luma([236]));
        draw_detached_3part_glyph(&mut p1, 60, 48, 20);
        draw_distractor_cross(&mut p1, 175, 50, 20);
        for dy in -22i32..=22 {
            for dx in -22i32..=22 {
                if dx * dx + dy * dy <= 22 * 22 {
                    p1.put_pixel((195 + dx) as u32, (185 + dy) as u32, Luma([15]));
                }
            }
        }
        p1.save(pages_dir.join("p-001.png")).unwrap();

        // Page 2: outside --page-to 1 slice
        let mut p2 = GrayImage::from_pixel(280, 280, Luma([236]));
        draw_detached_3part_glyph(&mut p2, 100, 60, 20);
        p2.save(pages_dir.join("p-002.png")).unwrap();

        // Standalone queries: query 1 = detached 3-part glyph, query 2 = distractor X
        let mut q1 = GrayImage::from_pixel(80, 80, Luma([240]));
        draw_detached_3part_glyph(&mut q1, 18, 12, 20);
        let q1_path = dir.path().join("detached_q.png");
        q1.save(&q1_path).unwrap();

        let mut q2 = GrayImage::from_pixel(80, 80, Luma([240]));
        draw_distractor_cross(&mut q2, 18, 18, 20);
        let q2_path = dir.path().join("cross_q.png");
        q2.save(&q2_path).unwrap();

        // Verify segment-scan with default dilate_radius=2 splits the 3-part glyph (no component >= 50px tall!)
        let seg_report =
            scan_woodblock_segments(&pages_dir, &[q1_path.clone()], &SegmentScanConfig::default())
                .unwrap();
        let max_seg_h = seg_report.results[0]
            .hits
            .iter()
            .filter(|h| h.page == "p-001" && h.x < 120)
            .map(|h| h.h)
            .max()
            .unwrap_or(0);
        assert!(
            max_seg_h < 36,
            "expected segment-scan to split detached 3-part glyph, got max_h={max_seg_h}"
        );

        // Now run window-scan across both queries simultaneously with page-to=1 and crop-box!
        let wcfg = WindowScanConfig {
            scales: vec![(56, 68), (68, 80)],
            stride: Some(8),
            min_fill: 0.08,
            max_fill: 0.45,
            max_border_ink: 0.35,
            nms_iou: 0.35,
            max_per_page: 2,
            crop_box: Some(NormalizedCropBox::new(0.0, 0.0, 1.0, 0.75).unwrap()),
            page_from: Some(1),
            page_to: Some(1),
            ..Default::default()
        };
        let report =
            scan_woodblock_windows(&pages_dir, &[q1_path, q2_path], &wcfg).unwrap();

        assert_eq!(report.pages_total_found, 2);
        assert_eq!(report.pages_scanned, 1);
        assert_eq!(report.results.len(), 2);

        // Query 1 (detached 3-part glyph) must localize the WHOLE glyph at (60, 48, ~44x56)!
        let q1_hits = &report.results[0].hits;
        assert!(!q1_hits.is_empty());
        assert!(q1_hits.len() <= 2, "max_per_page=2 violated: {}", q1_hits.len());
        let top1 = &q1_hits[0];
        assert_eq!(top1.page, "p-001");
        assert!(
            (top1.x as isize - 60).abs() <= 12 && (top1.y as isize - 48).abs() <= 12,
            "window-scan failed to localize detached glyph: {top1:?}"
        );
        assert!(
            top1.h >= 48,
            "window-scan should capture full detached glyph height (~56px), got {}",
            top1.h
        );
        assert!(top1.score > 0.78, "detached glyph score too low: {}", top1.score);

        // Query 2 (cross X) must localize the cross at (175, 50) in the exact same single pass!
        let top2 = &report.results[1].hits[0];
        assert!(
            (top2.x as isize - 175).abs() <= 16 && (top2.y as isize - 50).abs() <= 16,
            "multi-query window-scan failed on query 2: {top2:?}"
        );
        assert!(top2.score > 0.75, "query 2 score too low: {}", top2.score);
    }

    fn draw_asymmetric_detached(img: &mut GrayImage, ox: u32, oy: u32, fg: u8, mirrored: bool) {
        let w = 44u32;
        let put = |im: &mut GrayImage, lx: u32, ly: u32| {
            let x = if mirrored { w - 1 - lx } else { lx };
            im.put_pixel(ox + x, oy + ly, Luma([fg]));
        };
        // Upper asymmetric L-crest on left + right bar
        for y in 0..5 {
            for x in 2..40 {
                put(img, x, y);
            }
        }
        for y in 0..14 {
            for x in 2..7 {
                put(img, x, y);
            }
        }
        // Lower detached P-loop on left-to-right
        for y in 22..54 {
            for x in 4..9 {
                put(img, x, y);
            }
        }
        for y in 22..27 {
            for x in 4..38 {
                put(img, x, y);
            }
        }
        for y in 26..40 {
            for x in 33..38 {
                put(img, x, y);
            }
        }
        for y in 36..41 {
            for x in 4..38 {
                put(img, x, y);
            }
        }
    }

    #[test]
    fn test_window_scan_mirror_weights_and_contact_sheets() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        let mut p1 = GrayImage::from_pixel(280, 240, Luma([236]));
        // Mirrored (反書) detached glyph on left, distractor cross on right
        draw_asymmetric_detached(&mut p1, 48, 60, 20, true);
        draw_distractor_cross(&mut p1, 180, 65, 20);
        p1.save(pages_dir.join("p-001.png")).unwrap();

        let mut q1 = GrayImage::from_pixel(80, 80, Luma([240]));
        draw_asymmetric_detached(&mut q1, 18, 12, 20, false);
        let q1_path = dir.path().join("asym_det.png");
        q1.save(&q1_path).unwrap();

        let mut q2 = GrayImage::from_pixel(80, 80, Luma([240]));
        draw_distractor_cross(&mut q2, 18, 18, 20);
        let q2_path = dir.path().join("cross_det.png");
        q2.save(&q2_path).unwrap();

        let mut wcfg = WindowScanConfig {
            scales: vec![(56, 68)],
            stride: Some(8),
            min_fill: 0.08,
            max_fill: 0.45,
            mirror: true,
            ..Default::default()
        };
        wcfg.descriptor.top_weight = 1.0;
        wcfg.descriptor.bot_weight = 0.5;

        let report =
            scan_woodblock_windows(&pages_dir, &[q1_path, q2_path], &wcfg).unwrap();
        assert!(report.mirror);
        assert!((report.top_weight - 1.0).abs() < 1e-6);
        assert!((report.bot_weight - 0.5).abs() < 1e-6);

        let top1 = &report.results[0].hits[0];
        assert!(top1.mirrored, "expected mirrored hit on query 1: {top1:?}");
        assert!(
            (top1.x as isize - 48).abs() <= 14 && top1.score > 0.78,
            "unexpected mirrored window hit: {top1:?}"
        );

        // Multi-query contact sheet writes <stem>_<query_name>.png for each query
        let sheet_base = dir.path().join("win_sheet.png");
        let written = render_window_contact_sheets(&report, &sheet_base, 8, 48).unwrap();
        assert_eq!(written.len(), 2);
        assert!(dir.path().join("win_sheet_asym_det.png").exists());
        assert!(dir.path().join("win_sheet_cross_det.png").exists());
    }
}
