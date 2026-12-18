//! Multi-part / sub-component segment matching (`match-parts`) for CODH *Tensho* archives.
//!
//! Decomposes a query glyph into 2–6 configurable fractional sub-part boxes (default 3 overlapping
//! vertical registers: Top Crown `0.0:0.38`, Middle Waist `0.26:0.64`, Lower Base `0.54:1.0`),
//! precomputes rotated `245-d` Sobel HOG + thinned density descriptors and 4-orientation
//! `ChamferGrid`s for each query part, and evaluates sliding vertical alignment offsets across
//! every candidate glyph in parallel via `rayon` with zero-allocation Chamfer scratch buffers.
//!
//! Supports three aggregation modes (`mean`, `robust` / drop-worst-K, and `min`), per-part
//! weighting, optional whole-glyph blending, per-book z-score normalization, duplicate-glyph
//! collapsing, variant-alias `--expected` calibration, independent `per_part_top` donor lists,
//! and native Rust contact sheets with per-part score readouts.

use crate::codh::{
    extract_query_mask_from_path, extract_query_mask_from_path_with_preprocess,
    filter_members_by_min_book_freq, find_book_id, is_zero_usize, parse_codh_member,
    resolve_codh_book_label, ParsedCodhMember,
};
use crate::descriptor::{
    compute_descriptor_from_canvas, dot_245, prepare_canvas_skeleton_and_thick, DescriptorConfig,
    DEFAULT_SHIFTS, DESC_DIM,
};
use crate::features::{
    chamfer_similarity, rotate_binary_mask, validate_chamfer_weight, ChamferGrid, CHAMFER_SIGMA,
};
use crate::preprocess::{
    binarize_glyph, extract_min_rgb, load_image_bytes, load_image_path, mask_hash_fnv1a,
    remove_dust_specks, shift_f32, tight_bbox, BBox, BinarizeConfig, BinaryMask, PreprocessConfig,
    ThinningMethod,
};
use crate::sheet::{
    draw_ascii_text, paste_tile_card, render_mask_skeleton_preview, resolve_query_sheet_path,
    COLOR_BG, COLOR_MIRROR_BORDER, COLOR_ORIG_BORDER, COLOR_QUERY_ACCENT, COLOR_QUERY_BORDER,
    COLOR_TEXT,
};
use crate::variants::chars_equivalent;
use anyhow::{anyhow, Context, Result};
use image::{Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zip::ZipArchive;

/// Default 3 overlapping vertical registers: Top Crown, Middle Waist, Lower Base.
pub const DEFAULT_PARTS_SPEC: &str = "0.0:0.38,0.26:0.64,0.54:1.0";
/// Default query rotation angles for multi-part matching.
pub const DEFAULT_PART_ANGLES: [f32; 3] = [-8.0, 0.0, 8.0];
/// Minimum supported part count.
pub const MIN_PARTS: usize = 2;
/// Maximum supported part count.
pub const MAX_PARTS: usize = 6;
/// Normalized square canvas size for individual sub-parts (`48 x 48`).
pub const PART_CANVAS_SIZE: usize = 48;
/// Default padding on `48 x 48` sub-part canvases.
pub const PART_CANVAS_PAD: usize = 3;
/// Stretch-score discount factor per sub-part in `--part-aspect multi` (`max(letterbox, 0.97 * stretch)`).
pub const PART_MULTI_ASPECT_STRETCH_FACTOR: f32 = 0.97;

/// Distinct divider colors for up to 6 part boxes on contact-sheet query tiles.
const PART_COLORS: [Rgb<u8>; 6] = [
    Rgb([215, 55, 45]),  // P1: crimson
    Rgb([40, 110, 210]), // P2: cobalt blue
    Rgb([32, 155, 80]),  // P3: forest green
    Rgb([155, 65, 195]), // P4: violet
    Rgb([220, 128, 28]), // P5: amber
    Rgb([24, 150, 160]), // P6: teal
];

/// Fractional sub-part bounding box in `[0.0, 1.0]` relative to a glyph's tight ink bounding box.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl PartBox {
    /// Construct and validate a fractional `PartBox`.
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Result<Self> {
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(anyhow!(
                "part box coordinates must be finite, got ({x0}, {y0}, {x1}, {y1})"
            ));
        }
        if !(0.0..=1.0).contains(&x0)
            || !(0.0..=1.0).contains(&y0)
            || !(0.0..=1.0).contains(&x1)
            || !(0.0..=1.0).contains(&y1)
        {
            return Err(anyhow!(
                "part box coordinates must lie in [0.0, 1.0], got ({x0}, {y0}, {x1}, {y1})"
            ));
        }
        if x1 - x0 < 0.05 || y1 - y0 < 0.05 {
            return Err(anyhow!(
                "part box width and height must be >= 0.05, got ({x0}:{y0}:{x1}:{y1})"
            ));
        }
        Ok(Self { x0, y0, x1, y1 })
    }

    /// Return a compact human-readable label for this part box.
    pub fn label(&self, idx: usize) -> String {
        if self.x0.abs() < 1e-4 && (self.x1 - 1.0).abs() < 1e-4 {
            format!("P{} ({:.2}:{:.2})", idx + 1, self.y0, self.y1)
        } else {
            format!(
                "P{} ({:.2},{:.2}:{:.2},{:.2})",
                idx + 1,
                self.x0,
                self.y0,
                self.x1,
                self.y1
            )
        }
    }
}

/// Multi-layout sub-part preset (`--parts-preset <strips3|quad|cols2|rows2>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartPreset {
    /// 3 overlapping horizontal bands: top / middle / bottom (default).
    Strips3,
    /// 2x2 overlapping quadrants: TL / TR / BL / BR (for complex multi-column / 2-tier archaic characters).
    Quad,
    /// 2 overlapping vertical halves: left / right (for semantic-phonetic compounds).
    Cols2,
    /// 2 overlapping horizontal halves: top / bottom.
    Rows2,
}

impl PartPreset {
    pub fn as_str(&self) -> &'static str {
        match self {
            PartPreset::Strips3 => "strips3",
            PartPreset::Quad => "quad",
            PartPreset::Cols2 => "cols2",
            PartPreset::Rows2 => "rows2",
        }
    }

    /// Parse a preset name (`strips3`, `quad`, `cols2`, `rows2`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "strips3" => Ok(PartPreset::Strips3),
            "quad" => Ok(PartPreset::Quad),
            "cols2" => Ok(PartPreset::Cols2),
            "rows2" => Ok(PartPreset::Rows2),
            other => Err(anyhow!(
                "invalid --parts-preset `{other}`: expected `strips3`, `quad`, `cols2`, or `rows2`"
            )),
        }
    }

    /// Return the canonical fractional [`PartBox`] layout for this preset.
    pub fn part_boxes(&self) -> Vec<PartBox> {
        match self {
            PartPreset::Strips3 => default_part_boxes(),
            PartPreset::Quad => vec![
                PartBox {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.55,
                    y1: 0.55,
                },
                PartBox {
                    x0: 0.45,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 0.55,
                },
                PartBox {
                    x0: 0.0,
                    y0: 0.45,
                    x1: 0.55,
                    y1: 1.0,
                },
                PartBox {
                    x0: 0.45,
                    y0: 0.45,
                    x1: 1.0,
                    y1: 1.0,
                },
            ],
            PartPreset::Cols2 => vec![
                PartBox {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.56,
                    y1: 1.0,
                },
                PartBox {
                    x0: 0.44,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 1.0,
                },
            ],
            PartPreset::Rows2 => vec![
                PartBox {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 0.56,
                },
                PartBox {
                    x0: 0.0,
                    y0: 0.44,
                    x1: 1.0,
                    y1: 1.0,
                },
            ],
        }
    }
}

/// Default 3 overlapping vertical part registers (`0.0:0.38,0.26:0.64,0.54:1.0`).
pub fn default_part_boxes() -> Vec<PartBox> {
    vec![
        PartBox {
            x0: 0.0,
            y0: 0.0,
            x1: 1.0,
            y1: 0.38,
        },
        PartBox {
            x0: 0.0,
            y0: 0.26,
            x1: 1.0,
            y1: 0.64,
        },
        PartBox {
            x0: 0.0,
            y0: 0.54,
            x1: 1.0,
            y1: 1.0,
        },
    ]
}

/// Parse a comma-separated list of 2–6 fractional part boxes (`y0:y1` or `x0:y0:x1:y1`).
pub fn parse_part_boxes(spec: &str) -> Result<Vec<PartBox>> {
    let mut boxes = Vec::new();
    for raw_item in spec.split([',', ';']) {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let toks: Vec<&str> = item.split(':').map(str::trim).collect();
        let pb = match toks.len() {
            2 => {
                let y0: f32 = toks[0].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[0])
                })?;
                let y1: f32 = toks[1].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[1])
                })?;
                PartBox::new(0.0, y0, 1.0, y1)?
            }
            4 => {
                let x0: f32 = toks[0].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[0])
                })?;
                let y0: f32 = toks[1].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[1])
                })?;
                let x1: f32 = toks[2].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[2])
                })?;
                let y1: f32 = toks[3].parse().map_err(|_| {
                    anyhow!("invalid float `{}` in --parts `{spec}`", toks[3])
                })?;
                PartBox::new(x0, y0, x1, y1)?
            }
            _ => {
                return Err(anyhow!(
                    "expected `y0:y1` or `x0:y0:x1:y1` in --parts, got `{item}`"
                ));
            }
        };
        boxes.push(pb);
    }
    if boxes.len() < MIN_PARTS || boxes.len() > MAX_PARTS {
        return Err(anyhow!(
            "--parts must specify between {} and {} parts, got {}",
            MIN_PARTS,
            MAX_PARTS,
            boxes.len()
        ));
    }
    Ok(boxes)
}

/// Parse comma-separated per-part weights matching `expected_len`.
pub fn parse_part_weights(spec: &str, expected_len: usize) -> Result<Vec<f32>> {
    let mut weights = Vec::new();
    for raw in spec.split(|c: char| c == ',' || c.is_whitespace()) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let w: f32 = t
            .parse()
            .map_err(|_| anyhow!("invalid float `{t}` in --part-weights `{spec}`"))?;
        if !w.is_finite() || w < 0.0 {
            return Err(anyhow!(
                "--part-weights values must be finite and >= 0.0, got {w}"
            ));
        }
        weights.push(w);
    }
    if weights.len() != expected_len {
        return Err(anyhow!(
            "--part-weights count ({}) must match --parts count ({expected_len})",
            weights.len()
        ));
    }
    let sum: f32 = weights.iter().copied().sum();
    if sum <= 1e-6 {
        return Err(anyhow!(
            "at least one value in --part-weights must be > 0.0"
        ));
    }
    Ok(weights)
}

/// Ranking / aggregation mode across individual sub-part scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartAggMode {
    /// Weighted arithmetic mean across all N parts.
    Mean,
    /// Drop the `drop_worst` lowest-scoring parts and average the remaining parts.
    Robust,
    /// Strict bottleneck score (`min_p part_score[p]`) requiring every part to match.
    Min,
}

impl PartAggMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PartAggMode::Mean => "mean",
            PartAggMode::Robust => "robust",
            PartAggMode::Min => "min",
        }
    }
}

/// Per-part aspect-ratio normalization mode for `match-parts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartAspectMode {
    /// Aspect-preserving centered letterbox normalization per part.
    Letterbox,
    /// Independent tight-crop + square stretching per part (invariant to top-vs-bottom width warp).
    Stretch,
    /// Evaluate both letterbox and stretch per tight-cropped part, taking `max(letterbox, 0.97 * stretch)`.
    Multi,
}

impl PartAspectMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PartAspectMode::Letterbox => "letterbox",
            PartAspectMode::Stretch => "stretch",
            PartAspectMode::Multi => "multi",
        }
    }
}

/// Compute `(mean_score, robust_score, min_score)` from per-part scores and weights.
pub fn aggregate_part_scores(
    part_scores: &[f32],
    part_weights: &[f32],
    drop_worst: usize,
) -> (f32, f32, f32) {
    let n = part_scores.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }

    let mut active: Vec<(usize, f32, f32)> = Vec::with_capacity(n);
    for (i, &score) in part_scores.iter().enumerate() {
        let w = part_weights.get(i).copied().unwrap_or(1.0).max(0.0);
        if w > 0.0 {
            active.push((i, score, w));
        }
    }
    if active.is_empty() {
        for (i, &s) in part_scores.iter().enumerate() {
            active.push((i, s, 1.0));
        }
    }

    let mut w_sum = 0.0f32;
    let mut ws_sum = 0.0f32;
    let mut min_s = f32::INFINITY;
    for &(_, s, w) in &active {
        w_sum += w;
        ws_sum += w * s;
        if s < min_s {
            min_s = s;
        }
    }
    let mean_score = if w_sum > 1e-6 { ws_sum / w_sum } else { 0.0 };
    let min_score = if min_s.is_finite() { min_s } else { 0.0 };

    // Robust score: drop the `k` lowest-scoring active parts and take the weighted average of the rest
    let k = drop_worst.min(active.len().saturating_sub(1));
    let robust_score = if k == 0 {
        mean_score
    } else {
        active.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut rw_sum = 0.0f32;
        let mut rws_sum = 0.0f32;
        for &(_, s, w) in &active[k..] {
            rw_sum += w;
            rws_sum += w * s;
        }
        if rw_sum > 1e-6 {
            rws_sum / rw_sum
        } else {
            mean_score
        }
    };

    (mean_score, robust_score, min_score)
}

/// Configuration for multi-part CODH ZIP scanning (`match-parts`).
#[derive(Clone, Debug)]
pub struct PartsScanConfig {
    pub parts_preset: Option<PartPreset>,
    pub parts: Vec<PartBox>,
    pub part_weights: Vec<f32>,
    pub agg: PartAggMode,
    pub drop_worst: usize,
    pub slide_tol: f32,
    pub whole_weight: f32,
    pub chamfer_weight: f32,
    pub angles: Vec<f32>,
    pub mirror: bool,
    pub preserve_aspect: bool,
    pub part_aspect: PartAspectMode,
    pub color_query: bool,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    pub top_k: usize,
    pub max_per_char: usize,
    /// When `> 1`, filter out CODH entries whose Unicode headword appears in fewer than `min_book_freq` distinct books/ZIPs.
    pub min_book_freq: usize,
    pub per_part_top_k: usize,
    pub thinning: ThinningMethod,
    pub save_mask: Option<PathBuf>,
    pub chunk_size: usize,
    pub min_fill_ratio: f32,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub min_bbox_dim: usize,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for PartsScanConfig {
    fn default() -> Self {
        let parts = default_part_boxes();
        let n = parts.len();
        Self {
            parts_preset: Some(PartPreset::Strips3),
            parts,
            part_weights: vec![1.0; n],
            agg: PartAggMode::Mean,
            drop_worst: 1,
            slide_tol: 0.08,
            whole_weight: 0.0,
            chamfer_weight: 0.45,
            angles: DEFAULT_PART_ANGLES.to_vec(),
            mirror: false,
            preserve_aspect: true,
            part_aspect: PartAspectMode::Multi,
            color_query: false,
            dedup_identical: true,
            zscore_books: false,
            top_k: 50,
            max_per_char: 2,
            min_book_freq: 0,
            per_part_top_k: 15,
            thinning: ThinningMethod::ZhangSuen,
            save_mask: None,
            chunk_size: 192,
            min_fill_ratio: 0.015,
            max_fill_ratio: 0.68,
            min_aspect: 0.14,
            max_aspect: 7.0,
            min_bbox_dim: 8,
            binarize: BinarizeConfig::default(),
            preprocess: PreprocessConfig::default(),
        }
    }
}

impl PartsScanConfig {
    /// Return `drop_worst` safely clamped to `< self.parts.len()`.
    #[inline]
    pub fn effective_drop_worst(&self) -> usize {
        self.drop_worst.min(self.parts.len().saturating_sub(1))
    }

    /// Return the human-readable preset name (`strips3`, `quad`, `cols2`, `rows2`, or `custom`).
    pub fn parts_preset_label(&self) -> &'static str {
        match self.parts_preset {
            Some(p) => p.as_str(),
            None => "custom",
        }
    }

    /// Validate all numerical parameters and bounds before scanning.
    pub fn validate(&self) -> Result<()> {
        if self.parts.len() < MIN_PARTS || self.parts.len() > MAX_PARTS {
            return Err(anyhow!(
                "parts count must be in {}..={}, got {}",
                MIN_PARTS,
                MAX_PARTS,
                self.parts.len()
            ));
        }
        if self.part_weights.len() != self.parts.len() {
            return Err(anyhow!(
                "part_weights length ({}) must match parts length ({})",
                self.part_weights.len(),
                self.parts.len()
            ));
        }
        let wsum: f32 = self.part_weights.iter().copied().sum();
        if self.part_weights.iter().any(|&w| !w.is_finite() || w < 0.0) || wsum <= 1e-6 {
            return Err(anyhow!(
                "part_weights must be finite, non-negative, and sum > 0.0"
            ));
        }
        if !self.slide_tol.is_finite() || !(0.0..=0.45).contains(&self.slide_tol) {
            return Err(anyhow!(
                "--slide-tol must be finite and in [0.0, 0.45], got {}",
                self.slide_tol
            ));
        }
        if !self.whole_weight.is_finite() || !(0.0..=1.0).contains(&self.whole_weight) {
            return Err(anyhow!(
                "--whole-weight must be finite and in [0.0, 1.0], got {}",
                self.whole_weight
            ));
        }
        self.preprocess.validate()?;
        validate_chamfer_weight(self.chamfer_weight)
    }

    fn part_descriptor_config_with_aspect(&self, preserve_aspect: bool) -> DescriptorConfig {
        DescriptorConfig {
            size: PART_CANVAS_SIZE,
            pad: PART_CANVAS_PAD,
            dilate_iters: 1,
            resize_threshold: 135.0 / 255.0,
            min_pixels: 6,
            min_skeleton_pixels: 5,
            thinning: self.thinning,
            preserve_aspect,
            chamfer_weight: self.chamfer_weight,
            ..Default::default()
        }
    }

    fn part_descriptor_config(&self) -> DescriptorConfig {
        let preserve = match self.part_aspect {
            PartAspectMode::Letterbox | PartAspectMode::Multi => true,
            PartAspectMode::Stretch => false,
        };
        self.part_descriptor_config_with_aspect(preserve)
    }

    fn whole_descriptor_config(&self) -> DescriptorConfig {
        DescriptorConfig {
            size: 64,
            pad: 4,
            dilate_iters: 1,
            resize_threshold: 135.0 / 255.0,
            thinning: self.thinning,
            preserve_aspect: self.preserve_aspect && self.part_aspect != PartAspectMode::Stretch,
            chamfer_weight: self.chamfer_weight,
            ..Default::default()
        }
    }

    fn whole_stretch_descriptor_config(&self) -> DescriptorConfig {
        let mut c = self.whole_descriptor_config();
        c.preserve_aspect = false;
        c
    }
}

/// Precomputed query variant (specific angle + orientation) for one sub-part or whole glyph.
#[derive(Clone, Debug)]
struct QueryPartVariant {
    shifts: Vec<[f32; DESC_DIM]>,
    chamfer: Option<ChamferGrid>,
    angle: f32,
    mirrored: bool,
}

/// Precomputed query descriptor bank for all configured sub-parts + whole glyph.
#[derive(Clone, Debug)]
pub struct QueryPartsModel {
    parts: Vec<Vec<QueryPartVariant>>,
    parts_stretch: Vec<Vec<QueryPartVariant>>,
    whole_variants: Vec<QueryPartVariant>,
    whole_stretch_variants: Vec<QueryPartVariant>,
}

/// Single ranked multi-part CODH match entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartMatchHit {
    pub char: String,
    pub codepoint: String,
    pub book_id: String,
    pub book_name: String,
    pub zip_path: String,
    pub member: String,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
    pub mean_score: f32,
    pub robust_score: f32,
    pub min_score: f32,
    pub whole_score: f32,
    pub part_scores: Vec<f32>,
    pub part_shifts: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub part_angles: Vec<f32>,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub aspect: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(skip)]
    pub mask_hash: u64,
    #[serde(skip)]
    pub part_z_scores: Vec<f32>,
}

/// Single top-matching character entry for an individual sub-part (`per_part_top`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerPartTopHit {
    pub char: String,
    pub codepoint: String,
    pub book_id: String,
    pub book_name: String,
    pub zip_path: String,
    pub member: String,
    /// Alias of `part_score` so scripts inspecting `hits[*]["score"]` work uniformly across all subcommands.
    #[serde(default)]
    pub score: f32,
    pub part_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
    pub shift: f32,
    pub angle: f32,
    #[serde(default)]
    pub mirrored: bool,
    pub overall_score: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
}

/// Independent top-K donor characters for a single query sub-part.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerPartTopGroup {
    pub part_index: usize,
    pub part_label: String,
    pub box_spec: PartBox,
    pub hits: Vec<PerPartTopHit>,
}

/// Variant-alias-aware expected calibration rank info for `match-parts`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartsExpectedRankInfo {
    pub char: String,
    pub codepoint: String,
    pub rank: usize,
    pub raw_rank: usize,
    pub distinct_char_rank: usize,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
    pub mean_score: f32,
    pub robust_score: f32,
    pub min_score: f32,
    pub whole_score: f32,
    pub part_scores: Vec<f32>,
    pub part_shifts: Vec<f32>,
    pub book_id: String,
    pub book_name: String,
    #[serde(default)]
    pub mirrored: bool,
}

/// Complete JSON-serializable report returned by `scan_codh_parts`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartsScanReport {
    pub engine: String,
    pub query: String,
    pub agg: String,
    #[serde(default)]
    pub parts_preset: String,
    pub parts: Vec<PartBox>,
    pub part_weights: Vec<f32>,
    pub drop_worst: usize,
    pub slide_tol: f32,
    pub whole_weight: f32,
    pub chamfer_weight: f32,
    pub angles: Vec<f32>,
    pub mirror: bool,
    pub preserve_aspect: bool,
    #[serde(default)]
    pub part_aspect: String,
    #[serde(default)]
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_book_freq: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub entries_before_freq_filter: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub headwords_kept: usize,
    pub duplicates_collapsed: usize,
    pub scanned_entries: usize,
    pub valid_glyphs: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub glyphs_per_sec: f64,
    pub expected_rank: Option<PartsExpectedRankInfo>,
    pub matches: Vec<PartMatchHit>,
    pub per_part_top: Vec<PerPartTopGroup>,
}

/// Per-query match results within a multi-query `match-parts` batch report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryPartsResult {
    pub query: String,
    pub query_name: String,
    #[serde(default)]
    pub duplicates_collapsed: usize,
    pub expected_rank: Option<PartsExpectedRankInfo>,
    pub matches: Vec<PartMatchHit>,
    pub per_part_top: Vec<PerPartTopGroup>,
}

/// Complete JSON-serializable report returned by `scan_codh_parts_batch` (2+ queries).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartsBatchScanReport {
    pub engine: String,
    pub agg: String,
    #[serde(default)]
    pub parts_preset: String,
    pub parts: Vec<PartBox>,
    pub part_weights: Vec<f32>,
    pub drop_worst: usize,
    pub slide_tol: f32,
    pub whole_weight: f32,
    pub chamfer_weight: f32,
    pub angles: Vec<f32>,
    pub mirror: bool,
    pub preserve_aspect: bool,
    #[serde(default)]
    pub part_aspect: String,
    #[serde(default)]
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_book_freq: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub entries_before_freq_filter: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub headwords_kept: usize,
    pub scanned_entries: usize,
    pub valid_glyphs: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub glyphs_per_sec: f64,
    pub results: Vec<QueryPartsResult>,
}

/// Convert a fractional box `(x0, y0, x1, y1)` in `[0, 1]` into a clamped pixel `BBox` inside `bbox`.
#[inline]
fn fractional_sub_bbox(bbox: BBox, x0: f32, y0: f32, x1: f32, y1: f32) -> BBox {
    let bw = bbox.width().max(1);
    let bh = bbox.height().max(1);
    let xs = ((bw as f32 * x0).floor() as usize).min(bw - 1);
    let xe = ((bw as f32 * x1).ceil() as usize).max(xs + 1).min(bw);
    let ys = ((bh as f32 * y0).floor() as usize).min(bh - 1);
    let ye = ((bh as f32 * y1).ceil() as usize).max(ys + 1).min(bh);
    BBox {
        x0: bbox.x0 + xs,
        y0: bbox.y0 + ys,
        x1: bbox.x0 + xe,
        y1: bbox.y0 + ye,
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

fn build_mask_variants(
    crop: &BinaryMask,
    desc_cfg: &DescriptorConfig,
    angles: &[f32],
    mirrored: bool,
) -> Vec<QueryPartVariant> {
    let use_chamfer = desc_cfg.chamfer_weight > 0.0;
    let mut variants = Vec::with_capacity(angles.len());
    for &ang in angles {
        let norm_ang = if ang.abs() < 1e-4 { 0.0 } else { ang };
        let rot = if norm_ang == 0.0 {
            crop.clone()
        } else {
            rotate_binary_mask(crop, norm_ang)
        };
        if let Some((_, skel, thick, _)) = prepare_canvas_skeleton_and_thick(&rot, desc_cfg) {
            let shifts: Vec<[f32; DESC_DIM]> = DEFAULT_SHIFTS
                .iter()
                .map(|&(dy, dx)| compute_descriptor_from_canvas(&shift_f32(&thick, dy, dx), desc_cfg))
                .collect();
            let chamfer = if use_chamfer {
                Some(ChamferGrid::from_mask(&skel))
            } else {
                None
            };
            variants.push(QueryPartVariant {
                shifts,
                chamfer,
                angle: norm_ang,
                mirrored,
            });
        }
    }
    variants
}

/// Precompute query descriptors & 4-orientation Chamfer grids for all configured sub-parts
/// and the whole glyph across all requested rotation angles (and optional horizontal mirror).
pub fn build_query_parts_model(
    raw_query_mask: &BinaryMask,
    cfg: &PartsScanConfig,
) -> Result<QueryPartsModel> {
    cfg.validate()?;
    let query_mask = remove_dust_specks(raw_query_mask);
    let q_bbox = tight_bbox(&query_mask)
        .ok_or_else(|| anyhow!("query glyph mask has no foreground pixels"))?;
    let tight_query = query_mask.crop(q_bbox);

    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };
    let part_cfg = cfg.part_descriptor_config();
    let part_stretch_cfg = cfg.part_descriptor_config_with_aspect(false);
    let whole_cfg = cfg.whole_descriptor_config();
    let whole_stretch_cfg = cfg.whole_stretch_descriptor_config();
    let is_multi = cfg.part_aspect == PartAspectMode::Multi;

    let mut orientations: Vec<(BinaryMask, bool)> = Vec::with_capacity(if cfg.mirror { 2 } else { 1 });
    orientations.push((tight_query.clone(), false));
    if cfg.mirror {
        orientations.push((tight_query.flip_horizontal(), true));
    }

    let mut whole_variants = Vec::new();
    let mut whole_stretch_variants = Vec::new();
    for (omask, is_mir) in &orientations {
        whole_variants.extend(build_mask_variants(
            omask,
            &whole_cfg,
            &effective_angles,
            *is_mir,
        ));
        if is_multi {
            whole_stretch_variants.extend(build_mask_variants(
                omask,
                &whole_stretch_cfg,
                &effective_angles,
                *is_mir,
            ));
        }
    }
    if whole_variants.is_empty() {
        return Err(anyhow!(
            "query glyph has too few pixels to compute whole-glyph descriptor"
        ));
    }

    let mut parts_bank = Vec::with_capacity(cfg.parts.len());
    let mut parts_stretch_bank = if is_multi {
        Vec::with_capacity(cfg.parts.len())
    } else {
        Vec::new()
    };
    for (pidx, pbox) in cfg.parts.iter().enumerate() {
        let mut p_vars = Vec::new();
        let mut p_st_vars = Vec::new();
        for (omask, is_mir) in &orientations {
            let obbox = BBox {
                x0: 0,
                y0: 0,
                x1: omask.width,
                y1: omask.height,
            };
            let sub_box = fractional_sub_bbox(obbox, pbox.x0, pbox.y0, pbox.x1, pbox.y1);
            let raw_crop = omask.crop(sub_box);
            // Tight-crop this fractional band independently to its own ink bounding box
            let part_crop = match tight_bbox(&raw_crop) {
                Some(tb) => raw_crop.crop(tb),
                None => continue,
            };
            p_vars.extend(build_mask_variants(
                &part_crop,
                &part_cfg,
                &effective_angles,
                *is_mir,
            ));
            if is_multi {
                p_st_vars.extend(build_mask_variants(
                    &part_crop,
                    &part_stretch_cfg,
                    &effective_angles,
                    *is_mir,
                ));
            }
        }
        if p_vars.is_empty() && p_st_vars.is_empty() {
            return Err(anyhow!(
                "query part {} ({}) has too few foreground ink pixels to compute descriptor",
                pidx + 1,
                pbox.label(pidx)
            ));
        }
        parts_bank.push(p_vars);
        if is_multi {
            parts_stretch_bank.push(p_st_vars);
        }
    }

    Ok(QueryPartsModel {
        parts: parts_bank,
        parts_stretch: parts_stretch_bank,
        whole_variants,
        whole_stretch_variants,
    })
}

/// Score a single candidate binary mask (descriptor + optional pre-built ChamferGrid) against a
/// query variant bank, returning `(best_score, best_angle, best_mirrored)`.
#[inline]
fn score_against_variants(
    variants: &[QueryPartVariant],
    cand_desc: &[f32; DESC_DIM],
    cand_chamfer: Option<&ChamferGrid>,
    chamfer_weight: f32,
) -> (f32, f32, bool) {
    let w_ch = chamfer_weight.clamp(0.0, 1.0);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_angle = 0.0f32;
    let mut best_mirrored = false;

    for v in variants {
        let hog = best_shift_dot(&v.shifts, cand_desc);
        let blended = if w_ch > 0.0 {
            if let (Some(ref qc), Some(cc)) = (&v.chamfer, cand_chamfer) {
                let csim = chamfer_similarity(qc, cc, CHAMFER_SIGMA);
                (1.0 - w_ch) * hog + w_ch * csim
            } else {
                hog
            }
        } else {
            hog
        };
        if blended > best_score {
            best_score = blended;
            best_angle = v.angle;
            best_mirrored = v.mirrored;
        }
    }

    if !best_score.is_finite() {
        (0.0, 0.0, false)
    } else {
        (best_score, best_angle, best_mirrored)
    }
}

/// Candidate part scoring output for a single glyph mask.
#[derive(Clone, Debug)]
pub struct CandidatePartsScore {
    pub score: f32,
    pub mean_score: f32,
    pub robust_score: f32,
    pub min_score: f32,
    pub whole_score: f32,
    pub part_scores: Vec<f32>,
    pub part_shifts: Vec<f32>,
    pub part_angles: Vec<f32>,
    pub mirrored: bool,
    pub aspect: f32,
    pub mask_hash: u64,
}

/// Evaluate a single tightly cropped candidate part mask against a query variant bank.
#[inline]
fn eval_part_mask_variants(
    cand_part: &BinaryMask,
    variants: &[QueryPartVariant],
    desc_cfg: &DescriptorConfig,
    use_chamfer: bool,
    chamfer_weight: f32,
    chamfer_scratch: &mut ChamferGrid,
) -> (f32, f32, bool) {
    if variants.is_empty() {
        return (0.0, 0.0, false);
    }
    match prepare_canvas_skeleton_and_thick(cand_part, desc_cfg) {
        Some((_, skel, thick, _)) => {
            let pdesc = compute_descriptor_from_canvas(&thick, desc_cfg);
            if use_chamfer {
                chamfer_scratch.build_from_mask(&skel);
                score_against_variants(variants, &pdesc, Some(chamfer_scratch), chamfer_weight)
            } else {
                score_against_variants(variants, &pdesc, None, 0.0)
            }
        }
        None => (0.0, 0.0, false),
    }
}

/// Score a single cleaned candidate glyph mask against a precomputed `QueryPartsModel`,
/// reusing `chamfer_scratch` with zero heap allocations inside the Chamfer transform.
pub fn score_candidate_parts(
    model: &QueryPartsModel,
    cand_mask: &BinaryMask,
    cfg: &PartsScanConfig,
    part_cfg: &DescriptorConfig,
    whole_cfg: &DescriptorConfig,
    chamfer_scratch: &mut ChamferGrid,
) -> Option<CandidatePartsScore> {
    let cand_bbox = tight_bbox(cand_mask)?;
    let use_chamfer = cfg.chamfer_weight > 0.0;
    let is_multi = cfg.part_aspect == PartAspectMode::Multi && !model.parts_stretch.is_empty();
    let mut part_stretch_cfg = part_cfg.clone();
    part_stretch_cfg.preserve_aspect = false;

    // 1. Whole-glyph descriptor + deterministic mask_hash for deduplication
    let (norm_whole, whole_skel, whole_thick, aspect) =
        prepare_canvas_skeleton_and_thick(cand_mask, whole_cfg)?;
    let mask_hash = mask_hash_fnv1a(&norm_whole);
    let whole_desc = compute_descriptor_from_canvas(&whole_thick, whole_cfg);
    let (mut whole_score, _whole_ang, mut whole_mir) = if use_chamfer {
        chamfer_scratch.build_from_mask(&whole_skel);
        score_against_variants(
            &model.whole_variants,
            &whole_desc,
            Some(chamfer_scratch),
            cfg.chamfer_weight,
        )
    } else {
        score_against_variants(&model.whole_variants, &whole_desc, None, 0.0)
    };
    if is_multi && cfg.whole_weight > 0.0 && !model.whole_stretch_variants.is_empty() {
        let mut whole_st_cfg = whole_cfg.clone();
        whole_st_cfg.preserve_aspect = false;
        let (ws_st, _wa_st, wm_st) = eval_part_mask_variants(
            cand_mask,
            &model.whole_stretch_variants,
            &whole_st_cfg,
            use_chamfer,
            cfg.chamfer_weight,
            chamfer_scratch,
        );
        let ws_scaled = if ws_st > 0.0 {
            crate::descriptor::MULTI_ASPECT_STRETCH_FACTOR * ws_st
        } else {
            ws_st
        };
        if ws_scaled > whole_score {
            whole_score = ws_scaled;
            whole_mir = wm_st;
        }
    }

    // 2. Vertical shift offsets per part
    let shift_offsets: [f32; 3] = [-cfg.slide_tol, 0.0, cfg.slide_tol];
    let n_shifts = if cfg.slide_tol > 1e-4 { 3 } else { 1 };

    let n_parts = cfg.parts.len();
    let mut part_scores = Vec::with_capacity(n_parts);
    let mut part_shifts = Vec::with_capacity(n_parts);
    let mut part_angles = Vec::with_capacity(n_parts);
    let mut mirror_votes = 0usize;

    for (pidx, pbox) in cfg.parts.iter().enumerate() {
        let mut best_p = f32::NEG_INFINITY;
        let mut best_dy = 0.0f32;
        let mut best_ang = 0.0f32;
        let mut best_mir = false;

        // Track already-evaluated pixel row intervals to skip duplicate clamped boxes
        let mut seen_px_rows: [(usize, usize); 3] = [(usize::MAX, usize::MAX); 3];
        let mut seen_len = 0usize;

        let iter_shifts: &[f32] = if n_shifts == 3 {
            &shift_offsets
        } else {
            &shift_offsets[1..2]
        };

        let slide_horizontal =
            pbox.y0 <= 1e-4 && pbox.y1 >= 1.0 - 1e-4 && (pbox.x1 - pbox.x0) < 0.99;

        for &delta in iter_shifts {
            let sub_px = if slide_horizontal {
                let sx0 = (pbox.x0 + delta).clamp(0.0, 1.0);
                let sx1 = (pbox.x1 + delta).clamp(0.0, 1.0);
                if sx1 - sx0 < 0.05 {
                    continue;
                }
                fractional_sub_bbox(cand_bbox, sx0, pbox.y0, sx1, pbox.y1)
            } else {
                let sy0 = (pbox.y0 + delta).clamp(0.0, 1.0);
                let sy1 = (pbox.y1 + delta).clamp(0.0, 1.0);
                if sy1 - sy0 < 0.05 {
                    continue;
                }
                fractional_sub_bbox(cand_bbox, pbox.x0, sy0, pbox.x1, sy1)
            };
            let row_key = if slide_horizontal {
                (sub_px.x0, sub_px.x1)
            } else {
                (sub_px.y0, sub_px.y1)
            };
            if seen_px_rows[..seen_len].contains(&row_key) {
                continue;
            }
            seen_px_rows[seen_len] = row_key;
            seen_len += 1;

            let raw_cand_part = cand_mask.crop(sub_px);
            // Tight-crop this candidate band independently to its own ink bounding box
            let cand_part = match tight_bbox(&raw_cand_part) {
                Some(tb) => raw_cand_part.crop(tb),
                None => continue,
            };

            let (s_lt, ang_lt, mir_lt) = eval_part_mask_variants(
                &cand_part,
                &model.parts[pidx],
                part_cfg,
                use_chamfer,
                cfg.chamfer_weight,
                chamfer_scratch,
            );
            let (s, ang, mir) = if is_multi {
                let (s_st, ang_st, mir_st) = eval_part_mask_variants(
                    &cand_part,
                    &model.parts_stretch[pidx],
                    &part_stretch_cfg,
                    use_chamfer,
                    cfg.chamfer_weight,
                    chamfer_scratch,
                );
                let s_st_scaled = if s_st > 0.0 {
                    PART_MULTI_ASPECT_STRETCH_FACTOR * s_st
                } else {
                    s_st
                };
                if s_st_scaled > s_lt {
                    (s_st_scaled, ang_st, mir_st)
                } else {
                    (s_lt, ang_lt, mir_lt)
                }
            } else {
                (s_lt, ang_lt, mir_lt)
            };

            if s > best_p {
                best_p = s;
                best_dy = delta;
                best_ang = ang;
                best_mir = mir;
            }
        }

        if !best_p.is_finite() {
            best_p = 0.0;
        }
        if best_mir {
            mirror_votes += 1;
        }
        part_scores.push(best_p);
        part_shifts.push(best_dy);
        part_angles.push(best_ang);
    }

    let (mean_score, robust_score, min_score) =
        aggregate_part_scores(&part_scores, &cfg.part_weights, cfg.effective_drop_worst());

    let base_agg = match cfg.agg {
        PartAggMode::Mean => mean_score,
        PartAggMode::Robust => robust_score,
        PartAggMode::Min => min_score,
    };
    let final_score = if cfg.whole_weight > 0.0 {
        (1.0 - cfg.whole_weight) * base_agg + cfg.whole_weight * whole_score
    } else {
        base_agg
    };

    let mirrored = if cfg.mirror {
        mirror_votes * 2 > n_parts || (mirror_votes * 2 == n_parts && whole_mir)
    } else {
        false
    };

    Some(CandidatePartsScore {
        score: final_score,
        mean_score,
        robust_score,
        min_score,
        whole_score,
        part_scores,
        part_shifts,
        part_angles,
        mirrored,
        aspect,
        mask_hash,
    })
}

/// Score a single cleaned candidate glyph mask against multiple precomputed `QueryPartsModel`s
/// in one pass, extracting each candidate sub-part descriptor and Chamfer grid only once.
pub fn score_candidate_parts_batch(
    models: &[QueryPartsModel],
    cand_mask: &BinaryMask,
    cfg: &PartsScanConfig,
    part_cfg: &DescriptorConfig,
    whole_cfg: &DescriptorConfig,
    chamfer_scratch: &mut ChamferGrid,
) -> Option<Vec<CandidatePartsScore>> {
    let nq = models.len();
    if nq == 0 {
        return Some(Vec::new());
    }
    if nq == 1 {
        return score_candidate_parts(
            &models[0],
            cand_mask,
            cfg,
            part_cfg,
            whole_cfg,
            chamfer_scratch,
        )
        .map(|s| vec![s]);
    }

    let cand_bbox = tight_bbox(cand_mask)?;
    let use_chamfer = cfg.chamfer_weight > 0.0;
    let is_multi_mode = cfg.part_aspect == PartAspectMode::Multi;
    let any_parts_stretch = is_multi_mode && models.iter().any(|m| !m.parts_stretch.is_empty());
    let mut part_stretch_cfg = part_cfg.clone();
    part_stretch_cfg.preserve_aspect = false;

    // 1. Whole-glyph descriptor + mask_hash computed ONCE for all queries
    let (norm_whole, whole_skel, whole_thick, aspect) =
        prepare_canvas_skeleton_and_thick(cand_mask, whole_cfg)?;
    let mask_hash = mask_hash_fnv1a(&norm_whole);
    let whole_desc = compute_descriptor_from_canvas(&whole_thick, whole_cfg);
    if use_chamfer {
        chamfer_scratch.build_from_mask(&whole_skel);
    }
    let mut whole_scores = Vec::with_capacity(nq);
    let mut whole_mirs = Vec::with_capacity(nq);
    for m in models {
        let (ws, _wa, wm) = score_against_variants(
            &m.whole_variants,
            &whole_desc,
            if use_chamfer {
                Some(chamfer_scratch)
            } else {
                None
            },
            if use_chamfer { cfg.chamfer_weight } else { 0.0 },
        );
        whole_scores.push(ws);
        whole_mirs.push(wm);
    }

    if is_multi_mode
        && cfg.whole_weight > 0.0
        && models.iter().any(|m| !m.whole_stretch_variants.is_empty())
    {
        let mut whole_st_cfg = whole_cfg.clone();
        whole_st_cfg.preserve_aspect = false;
        if let Some((_, ws_skel, ws_thick, _)) =
            prepare_canvas_skeleton_and_thick(cand_mask, &whole_st_cfg)
        {
            let ws_desc = compute_descriptor_from_canvas(&ws_thick, &whole_st_cfg);
            if use_chamfer {
                chamfer_scratch.build_from_mask(&ws_skel);
            }
            for (q, m) in models.iter().enumerate() {
                if !m.whole_stretch_variants.is_empty() {
                    let (ws_st, _wa_st, wm_st) = score_against_variants(
                        &m.whole_stretch_variants,
                        &ws_desc,
                        if use_chamfer {
                            Some(chamfer_scratch)
                        } else {
                            None
                        },
                        if use_chamfer { cfg.chamfer_weight } else { 0.0 },
                    );
                    let ws_scaled = if ws_st > 0.0 {
                        crate::descriptor::MULTI_ASPECT_STRETCH_FACTOR * ws_st
                    } else {
                        ws_st
                    };
                    if ws_scaled > whole_scores[q] {
                        whole_scores[q] = ws_scaled;
                        whole_mirs[q] = wm_st;
                    }
                }
            }
        }
    }

    // 2. Per-part sliding alignment: extract each candidate sub-part descriptor & Chamfer ONCE
    let shift_offsets: [f32; 3] = [-cfg.slide_tol, 0.0, cfg.slide_tol];
    let n_shifts = if cfg.slide_tol > 1e-4 { 3 } else { 1 };
    let n_parts = cfg.parts.len();

    let mut all_part_scores: Vec<Vec<f32>> =
        (0..nq).map(|_| Vec::with_capacity(n_parts)).collect();
    let mut all_part_shifts: Vec<Vec<f32>> =
        (0..nq).map(|_| Vec::with_capacity(n_parts)).collect();
    let mut all_part_angles: Vec<Vec<f32>> =
        (0..nq).map(|_| Vec::with_capacity(n_parts)).collect();
    let mut mirror_votes = vec![0usize; nq];

    let mut best_p = vec![f32::NEG_INFINITY; nq];
    let mut best_dy = vec![0.0f32; nq];
    let mut best_ang = vec![0.0f32; nq];
    let mut best_mir = vec![false; nq];
    let mut shift_res = vec![(0.0f32, 0.0f32, false); nq];

    for (pidx, pbox) in cfg.parts.iter().enumerate() {
        best_p.fill(f32::NEG_INFINITY);
        best_dy.fill(0.0);
        best_ang.fill(0.0);
        best_mir.fill(false);

        let mut seen_px_rows: [(usize, usize); 3] = [(usize::MAX, usize::MAX); 3];
        let mut seen_len = 0usize;

        let iter_shifts: &[f32] = if n_shifts == 3 {
            &shift_offsets
        } else {
            &shift_offsets[1..2]
        };

        let slide_horizontal =
            pbox.y0 <= 1e-4 && pbox.y1 >= 1.0 - 1e-4 && (pbox.x1 - pbox.x0) < 0.99;

        for &delta in iter_shifts {
            let sub_px = if slide_horizontal {
                let sx0 = (pbox.x0 + delta).clamp(0.0, 1.0);
                let sx1 = (pbox.x1 + delta).clamp(0.0, 1.0);
                if sx1 - sx0 < 0.05 {
                    continue;
                }
                fractional_sub_bbox(cand_bbox, sx0, pbox.y0, sx1, pbox.y1)
            } else {
                let sy0 = (pbox.y0 + delta).clamp(0.0, 1.0);
                let sy1 = (pbox.y1 + delta).clamp(0.0, 1.0);
                if sy1 - sy0 < 0.05 {
                    continue;
                }
                fractional_sub_bbox(cand_bbox, pbox.x0, sy0, pbox.x1, sy1)
            };
            let row_key = if slide_horizontal {
                (sub_px.x0, sub_px.x1)
            } else {
                (sub_px.y0, sub_px.y1)
            };
            if seen_px_rows[..seen_len].contains(&row_key) {
                continue;
            }
            seen_px_rows[seen_len] = row_key;
            seen_len += 1;

            let raw_cand_part = cand_mask.crop(sub_px);
            let cand_part = match tight_bbox(&raw_cand_part) {
                Some(tb) => raw_cand_part.crop(tb),
                None => continue,
            };

            shift_res.fill((0.0, 0.0, false));
            if let Some((_, skel, thick, _)) =
                prepare_canvas_skeleton_and_thick(&cand_part, part_cfg)
            {
                let pdesc = compute_descriptor_from_canvas(&thick, part_cfg);
                if use_chamfer {
                    chamfer_scratch.build_from_mask(&skel);
                }
                let ch_ref = if use_chamfer {
                    Some(&*chamfer_scratch)
                } else {
                    None
                };
                let ch_w = if use_chamfer { cfg.chamfer_weight } else { 0.0 };
                for (q, m) in models.iter().enumerate() {
                    if !m.parts[pidx].is_empty() {
                        shift_res[q] =
                            score_against_variants(&m.parts[pidx], &pdesc, ch_ref, ch_w);
                    }
                }
            }

            if any_parts_stretch {
                if let Some((_, skel_st, thick_st, _)) =
                    prepare_canvas_skeleton_and_thick(&cand_part, &part_stretch_cfg)
                {
                    let pdesc_st = compute_descriptor_from_canvas(&thick_st, &part_stretch_cfg);
                    if use_chamfer {
                        chamfer_scratch.build_from_mask(&skel_st);
                    }
                    let ch_ref = if use_chamfer {
                        Some(&*chamfer_scratch)
                    } else {
                        None
                    };
                    let ch_w = if use_chamfer { cfg.chamfer_weight } else { 0.0 };
                    for (q, m) in models.iter().enumerate() {
                        if !m.parts_stretch.is_empty() && !m.parts_stretch[pidx].is_empty() {
                            let (s_st, ang_st, mir_st) = score_against_variants(
                                &m.parts_stretch[pidx],
                                &pdesc_st,
                                ch_ref,
                                ch_w,
                            );
                            let s_st_scaled = if s_st > 0.0 {
                                PART_MULTI_ASPECT_STRETCH_FACTOR * s_st
                            } else {
                                s_st
                            };
                            if s_st_scaled > shift_res[q].0 {
                                shift_res[q] = (s_st_scaled, ang_st, mir_st);
                            }
                        }
                    }
                }
            }

            for q in 0..nq {
                let (s, ang, mir) = shift_res[q];
                if s > best_p[q] {
                    best_p[q] = s;
                    best_dy[q] = delta;
                    best_ang[q] = ang;
                    best_mir[q] = mir;
                }
            }
        }

        for q in 0..nq {
            let p_score = if best_p[q].is_finite() {
                best_p[q]
            } else {
                0.0
            };
            if best_mir[q] {
                mirror_votes[q] += 1;
            }
            all_part_scores[q].push(p_score);
            all_part_shifts[q].push(best_dy[q]);
            all_part_angles[q].push(best_ang[q]);
        }
    }

    let mut out = Vec::with_capacity(nq);
    for q in 0..nq {
        let p_scores = std::mem::take(&mut all_part_scores[q]);
        let p_shifts = std::mem::take(&mut all_part_shifts[q]);
        let p_angles = std::mem::take(&mut all_part_angles[q]);
        let (mean_score, robust_score, min_score) =
            aggregate_part_scores(&p_scores, &cfg.part_weights, cfg.effective_drop_worst());

        let base_agg = match cfg.agg {
            PartAggMode::Mean => mean_score,
            PartAggMode::Robust => robust_score,
            PartAggMode::Min => min_score,
        };
        let final_score = if cfg.whole_weight > 0.0 {
            (1.0 - cfg.whole_weight) * base_agg + cfg.whole_weight * whole_scores[q]
        } else {
            base_agg
        };

        let mirrored = if cfg.mirror {
            mirror_votes[q] * 2 > n_parts || (mirror_votes[q] * 2 == n_parts && whole_mirs[q])
        } else {
            false
        };

        out.push(CandidatePartsScore {
            score: final_score,
            mean_score,
            robust_score,
            min_score,
            whole_score: whole_scores[q],
            part_scores: p_scores,
            part_shifts: p_shifts,
            part_angles: p_angles,
            mirrored,
            aspect,
            mask_hash,
        });
    }

    Some(out)
}

fn passes_parts_quality_filter(mask: &BinaryMask, cfg: &PartsScanConfig) -> bool {
    let bbox = match tight_bbox(mask) {
        Some(b) => b,
        None => return false,
    };
    let bw = bbox.width();
    let bh = bbox.height();
    if bw < cfg.min_bbox_dim || bh < cfg.min_bbox_dim {
        return false;
    }
    let aspect = bw as f32 / bh as f32;
    if aspect < cfg.min_aspect || aspect > cfg.max_aspect {
        return false;
    }
    let ones = mask.count_ones();
    let fill = ones as f32 / (bw * bh).max(1) as f32;
    if fill < cfg.min_fill_ratio || fill > cfg.max_fill_ratio {
        return false;
    }
    true
}

#[inline]
fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

#[inline]
fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// Apply per-book z-score normalization (`>= min_book_glyphs` valid glyphs, global fallback for
/// smaller books) to overall `score` and every individual `part_scores[p]`.
pub fn apply_per_book_part_zscores(hits: &mut [PartMatchHit], min_book_glyphs: usize) {
    if hits.is_empty() {
        return;
    }
    let n_parts = hits[0].part_scores.len();

    // Helper closure-style computation per channel: overall score + each part p
    let compute_z_channel = |vals: &[f32], books: &[&str]| -> Vec<f32> {
        let mut book_stats: HashMap<&str, (usize, f64, f64)> = HashMap::new();
        let mut g_n = 0usize;
        let mut g_sum = 0.0f64;
        let mut g_sq = 0.0f64;

        for (&v, &bid) in vals.iter().zip(books.iter()) {
            let s = v as f64;
            g_n += 1;
            g_sum += s;
            g_sq += s * s;
            let entry = book_stats.entry(bid).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += s;
            entry.2 += s * s;
        }
        let g_mean = g_sum / g_n.max(1) as f64;
        let g_std = ((g_sq / g_n.max(1) as f64) - g_mean * g_mean)
            .max(0.0)
            .sqrt();

        let mut book_params: HashMap<&str, (f64, f64)> = HashMap::with_capacity(book_stats.len());
        for (bid, (n, sum, sq)) in book_stats {
            if n >= min_book_glyphs {
                let mean = sum / n as f64;
                let std = ((sq / n as f64) - mean * mean).max(0.0).sqrt();
                if std > 1e-6 {
                    book_params.insert(bid, (mean, std));
                    continue;
                }
            }
            book_params.insert(bid, (g_mean, g_std));
        }

        vals.iter()
            .zip(books.iter())
            .map(|(&v, &bid)| {
                let (mean, std) = book_params.get(bid).copied().unwrap_or((g_mean, g_std));
                let z = if std > 1e-6 {
                    ((v as f64 - mean) / std) as f32
                } else {
                    0.0
                };
                round4(z)
            })
            .collect()
    };

    let books: Vec<&str> = hits.iter().map(|h| h.book_id.as_str()).collect();
    let overall_vals: Vec<f32> = hits.iter().map(|h| h.score).collect();
    let overall_z = compute_z_channel(&overall_vals, &books);

    let mut per_part_z: Vec<Vec<f32>> = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        let pvals: Vec<f32> = hits
            .iter()
            .map(|h| h.part_scores.get(p).copied().unwrap_or(0.0))
            .collect();
        per_part_z.push(compute_z_channel(&pvals, &books));
    }

    for (idx, h) in hits.iter_mut().enumerate() {
        h.z_score = Some(overall_z[idx]);
        h.part_z_scores = (0..n_parts).map(|p| per_part_z[p][idx]).collect();
    }
}

/// Deduplicate sorted `PartMatchHit`s with identical 64-bit normalized mask hash OR identical
/// quantized `(whole_score, part_scores)` tuple, recording collapsed aliases.
pub fn deduplicate_identical_part_hits(
    hits: Vec<PartMatchHit>,
) -> (Vec<PartMatchHit>, Vec<Vec<char>>, usize) {
    let mut kept: Vec<PartMatchHit> = Vec::with_capacity(hits.len());
    let mut alias_chars: Vec<Vec<char>> = Vec::with_capacity(hits.len());
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();
    let mut seen_scores: HashMap<(i32, Vec<i32>), usize> = HashMap::new();
    let mut collapsed = 0usize;

    for hit in hits {
        let q_key = (
            (hit.whole_score * 10000.0).round() as i32,
            hit.part_scores
                .iter()
                .map(|&s| (s * 10000.0).round() as i32)
                .collect::<Vec<i32>>(),
        );

        let existing = if hit.mask_hash != 0 {
            seen_hash
                .get(&hit.mask_hash)
                .copied()
                .or_else(|| seen_scores.get(&q_key).copied())
        } else {
            seen_scores.get(&q_key).copied()
        };

        if let Some(keeper_idx) = existing {
            collapsed += 1;
            let alias_tag = format!("{}[{}]", hit.char, hit.book_id);
            let keeper = &mut kept[keeper_idx];
            if !keeper.aliases.contains(&alias_tag) {
                keeper.aliases.push(alias_tag);
            }
            if let Some(ch) = hit.char.chars().next() {
                if !alias_chars[keeper_idx].contains(&ch) {
                    alias_chars[keeper_idx].push(ch);
                }
            }
        } else {
            let idx = kept.len();
            if hit.mask_hash != 0 {
                seen_hash.insert(hit.mask_hash, idx);
            }
            seen_scores.insert(q_key, idx);
            kept.push(hit);
            alias_chars.push(Vec::new());
        }
    }

    (kept, alias_chars, collapsed)
}

struct PreparedPartsQueryMeta {
    query_path: PathBuf,
    query_name: String,
    expected: Option<char>,
}

/// Scan one or more CODH *Tensho* ZIP archives in parallel for a single query glyph using multi-part segment matching.
pub fn scan_codh_parts(
    query_path: &Path,
    zip_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_char: Option<char>,
    cfg: &PartsScanConfig,
) -> Result<PartsScanReport> {
    let mut batch = scan_codh_parts_batch(
        &[query_path.to_path_buf()],
        zip_paths,
        char_pool,
        &[expected_char],
        cfg,
    )?;
    let single = batch
        .results
        .pop()
        .ok_or_else(|| anyhow!("internal error: batch parts scan returned empty results"))?;
    Ok(PartsScanReport {
        engine: batch.engine,
        query: single.query,
        agg: batch.agg,
        parts_preset: batch.parts_preset,
        parts: batch.parts,
        part_weights: batch.part_weights,
        drop_worst: batch.drop_worst,
        slide_tol: batch.slide_tol,
        whole_weight: batch.whole_weight,
        chamfer_weight: batch.chamfer_weight,
        angles: batch.angles,
        mirror: batch.mirror,
        preserve_aspect: batch.preserve_aspect,
        part_aspect: batch.part_aspect,
        dog: batch.dog,
        drop_border_components: batch.drop_border_components,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        min_book_freq: batch.min_book_freq,
        entries_before_freq_filter: batch.entries_before_freq_filter,
        headwords_kept: batch.headwords_kept,
        duplicates_collapsed: single.duplicates_collapsed,
        scanned_entries: batch.scanned_entries,
        valid_glyphs: batch.valid_glyphs,
        filtered_out: batch.filtered_out,
        elapsed_ms: batch.elapsed_ms,
        glyphs_per_sec: batch.glyphs_per_sec,
        expected_rank: single.expected_rank,
        matches: single.matches,
        per_part_top: single.per_part_top,
    })
}

/// Scan one or more CODH *Tensho* ZIP archives in a single parallel pass across one or more
/// query glyphs using multi-part segment matching, decoding and describing each candidate glyph
/// and its sub-parts once and scoring all queries simultaneously.
pub fn scan_codh_parts_batch(
    query_paths: &[PathBuf],
    zip_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_chars: &[Option<char>],
    cfg: &PartsScanConfig,
) -> Result<PartsBatchScanReport> {
    let t0 = Instant::now();
    cfg.validate()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }

    let part_cfg = cfg.part_descriptor_config();
    let whole_cfg = cfg.whole_descriptor_config();
    let total_queries = query_paths.len();

    let mut metas: Vec<PreparedPartsQueryMeta> = Vec::with_capacity(total_queries);
    let mut models: Vec<QueryPartsModel> = Vec::with_capacity(total_queries);
    for (q_idx, qp) in query_paths.iter().enumerate() {
        let query_mask = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &cfg.preprocess,
        )?;
        let query_mask = remove_dust_specks(&query_mask);
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();

        if let Some(ref mask_base) = cfg.save_mask {
            if let Some((norm_canvas, skel, _, _)) =
                prepare_canvas_skeleton_and_thick(&query_mask, &whole_cfg)
            {
                let target = resolve_query_sheet_path(mask_base, &qname, total_queries);
                render_mask_skeleton_preview(&qname, &norm_canvas, &skel, &target)?;
            }
        }

        let model = build_query_parts_model(&query_mask, cfg)?;
        models.push(model);
        metas.push(PreparedPartsQueryMeta {
            query_path: qp.clone(),
            query_name: qname,
            expected: expected_chars.get(q_idx).copied().flatten(),
        });
    }

    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };

    // Phase 1: Enumerate all matching ZIP entries + optional corpus book-frequency filter
    let mut members_by_zip: Vec<(PathBuf, Vec<ParsedCodhMember>)> = Vec::with_capacity(zip_paths.len());

    for zp in zip_paths {
        let file = File::open(zp)
            .with_context(|| format!("CODH ZIP archive not found: {}", zp.display()))?;
        let mut archive = ZipArchive::new(BufReader::new(file))
            .with_context(|| format!("invalid ZIP archive: {}", zp.display()))?;
        let fname = zp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let fallback_book = find_book_id(fname);

        let mut members = Vec::new();
        for i in 0..archive.len() {
            let name = match archive.by_index_raw(i) {
                Ok(entry) => entry.name().to_string(),
                Err(_) => continue,
            };
            let (ch, codepoint, book_id) = match parse_codh_member(&name, fallback_book.as_deref())
            {
                Some(parsed) => parsed,
                None => continue,
            };
            if let Some(pool) = char_pool {
                if !pool.contains(&ch) {
                    continue;
                }
            }
            members.push(ParsedCodhMember {
                zip_path: zp.clone(),
                member: name,
                ch,
                codepoint,
                book_id,
            });
        }
        members_by_zip.push((zp.clone(), members));
    }

    let (filtered_by_zip, freq_stats) =
        filter_members_by_min_book_freq(members_by_zip, cfg.min_book_freq);
    let total_entries = freq_stats.kept_entries;
    let csize = cfg.chunk_size.max(1);
    let mut chunks: Vec<(PathBuf, Vec<ParsedCodhMember>)> = Vec::new();
    for (zp, members) in filtered_by_zip {
        for slice in members.chunks(csize) {
            chunks.push((zp.clone(), slice.to_vec()));
        }
    }

    // Phase 2: Parallel rayon scan with zero-allocation per-worker ChamferGrid scratch
    let valid_counter = AtomicUsize::new(0);
    let filtered_counter = AtomicUsize::new(0);

    let chunk_hits: Vec<Vec<Vec<PartMatchHit>>> = chunks
        .par_iter()
        .map(|(zp, entries)| {
            let file = match File::open(zp) {
                Ok(f) => f,
                Err(_) => return vec![Vec::new(); total_queries],
            };
            let mut archive = match ZipArchive::new(BufReader::new(file)) {
                Ok(a) => a,
                Err(_) => return vec![Vec::new(); total_queries],
            };
            let mut raw_buf = Vec::with_capacity(16 * 1024);
            let mut local_hits: Vec<Vec<PartMatchHit>> = (0..total_queries)
                .map(|_| Vec::with_capacity(entries.len()))
                .collect();
            let mut chamfer_scratch = ChamferGrid::new();

            for entry in entries {
                raw_buf.clear();
                {
                    let mut zf = match archive.by_name(&entry.member) {
                        Ok(f) => f,
                        Err(_) => {
                            filtered_counter.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };
                    if zf.read_to_end(&mut raw_buf).is_err() {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                }

                let img = match load_image_bytes(&raw_buf) {
                    Ok(im) => im,
                    Err(_) => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                let lum = extract_min_rgb(&img);
                let mask = match binarize_glyph(&lum, &cfg.binarize) {
                    Some(m) => m,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                if !passes_parts_quality_filter(&mask, cfg) {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                let scored_vec = match score_candidate_parts_batch(
                    &models,
                    &mask,
                    cfg,
                    &part_cfg,
                    &whole_cfg,
                    &mut chamfer_scratch,
                ) {
                    Some(s) => s,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };

                valid_counter.fetch_add(1, Ordering::Relaxed);
                let ch_str = entry.ch.to_string();
                let book_name = resolve_codh_book_label(&entry.book_id);
                let zip_str = entry.zip_path.to_string_lossy().to_string();

                for (q_idx, scored) in scored_vec.into_iter().enumerate() {
                    local_hits[q_idx].push(PartMatchHit {
                        char: ch_str.clone(),
                        codepoint: entry.codepoint.clone(),
                        book_id: entry.book_id.clone(),
                        book_name: book_name.clone(),
                        zip_path: zip_str.clone(),
                        member: entry.member.clone(),
                        score: round4(scored.score),
                        z_score: None,
                        mean_score: round4(scored.mean_score),
                        robust_score: round4(scored.robust_score),
                        min_score: round4(scored.min_score),
                        whole_score: round4(scored.whole_score),
                        part_scores: scored.part_scores.into_iter().map(round4).collect(),
                        part_shifts: scored.part_shifts.into_iter().map(round3).collect(),
                        part_angles: scored.part_angles,
                        mirrored: scored.mirrored,
                        aspect: round3(scored.aspect),
                        aliases: Vec::new(),
                        mask_hash: scored.mask_hash,
                        part_z_scores: Vec::new(),
                    });
                }
            }
            local_hits
        })
        .collect();

    let mut per_query_hits: Vec<Vec<PartMatchHit>> = vec![Vec::new(); total_queries];
    for chunk in chunk_hits {
        for (q_idx, hits) in chunk.into_iter().enumerate() {
            per_query_hits[q_idx].extend(hits);
        }
    }

    // Phase 3: Per-query z-score normalization, deterministic sorting, dedup, per_part_top, truncation
    let results: Vec<QueryPartsResult> = metas
        .into_par_iter()
        .zip(per_query_hits.into_par_iter())
        .map(|(meta, mut all_hits)| {
            if cfg.zscore_books && !all_hits.is_empty() {
                apply_per_book_part_zscores(&mut all_hits, 30);
            }

            if cfg.zscore_books {
                all_hits.sort_by(|a, b| {
                    let za = a.z_score.unwrap_or(f32::NEG_INFINITY);
                    let zb = b.z_score.unwrap_or(f32::NEG_INFINITY);
                    zb.total_cmp(&za)
                        .then_with(|| b.score.total_cmp(&a.score))
                        .then_with(|| a.book_id.cmp(&b.book_id))
                        .then_with(|| a.member.cmp(&b.member))
                });
            } else {
                all_hits.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| b.mean_score.total_cmp(&a.mean_score))
                        .then_with(|| a.book_id.cmp(&b.book_id))
                        .then_with(|| a.member.cmp(&b.member))
                });
            }

            let (deduped_hits, alias_char_lists, duplicates_collapsed) = if cfg.dedup_identical {
                deduplicate_identical_part_hits(all_hits)
            } else {
                let n = all_hits.len();
                (all_hits, vec![Vec::new(); n], 0usize)
            };

            let expected_rank = meta.expected.and_then(|target| {
                let mut seen_distinct: HashSet<&str> = HashSet::new();
                for (idx, h) in deduped_hits.iter().enumerate() {
                    let primary_match = h
                        .char
                        .chars()
                        .next()
                        .map(|c| chars_equivalent(c, target))
                        .unwrap_or(false);
                    let alias_match = alias_char_lists[idx]
                        .iter()
                        .any(|&ac| chars_equivalent(ac, target));
                    if primary_match || alias_match {
                        let raw_rank = idx + 1;
                        let distinct_char_rank = seen_distinct.len() + 1;
                        return Some(PartsExpectedRankInfo {
                            char: h.char.clone(),
                            codepoint: h.codepoint.clone(),
                            rank: distinct_char_rank,
                            raw_rank,
                            distinct_char_rank,
                            score: h.score,
                            z_score: h.z_score,
                            mean_score: h.mean_score,
                            robust_score: h.robust_score,
                            min_score: h.min_score,
                            whole_score: h.whole_score,
                            part_scores: h.part_scores.clone(),
                            part_shifts: h.part_shifts.clone(),
                            book_id: h.book_id.clone(),
                            book_name: h.book_name.clone(),
                            mirrored: h.mirrored,
                        });
                    }
                    seen_distinct.insert(h.char.as_str());
                }
                None
            });

            let per_part_limit = cfg.per_part_top_k.max(1);
            let mut per_part_top = Vec::with_capacity(cfg.parts.len());
            for (pidx, &pbox) in cfg.parts.iter().enumerate() {
                let mut order: Vec<usize> = (0..deduped_hits.len()).collect();
                if cfg.zscore_books {
                    order.sort_by(|&ia, &ib| {
                        let ha = &deduped_hits[ia];
                        let hb = &deduped_hits[ib];
                        let za = ha
                            .part_z_scores
                            .get(pidx)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        let zb = hb
                            .part_z_scores
                            .get(pidx)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        let sa = ha.part_scores.get(pidx).copied().unwrap_or(0.0);
                        let sb = hb.part_scores.get(pidx).copied().unwrap_or(0.0);
                        zb.total_cmp(&za)
                            .then_with(|| sb.total_cmp(&sa))
                            .then_with(|| ha.book_id.cmp(&hb.book_id))
                            .then_with(|| ha.member.cmp(&hb.member))
                    });
                } else {
                    order.sort_by(|&ia, &ib| {
                        let ha = &deduped_hits[ia];
                        let hb = &deduped_hits[ib];
                        let sa = ha.part_scores.get(pidx).copied().unwrap_or(0.0);
                        let sb = hb.part_scores.get(pidx).copied().unwrap_or(0.0);
                        sb.total_cmp(&sa)
                            .then_with(|| hb.score.total_cmp(&ha.score))
                            .then_with(|| ha.book_id.cmp(&hb.book_id))
                            .then_with(|| ha.member.cmp(&hb.member))
                    });
                }

                let mut p_hits = Vec::with_capacity(per_part_limit.min(deduped_hits.len()));
                let mut seen_chars: HashSet<&str> = HashSet::new();
                for idx in order {
                    let h = &deduped_hits[idx];
                    if !seen_chars.insert(h.char.as_str()) {
                        continue;
                    }
                    let pscore = h.part_scores.get(pidx).copied().unwrap_or(0.0);
                    p_hits.push(PerPartTopHit {
                        char: h.char.clone(),
                        codepoint: h.codepoint.clone(),
                        book_id: h.book_id.clone(),
                        book_name: h.book_name.clone(),
                        zip_path: h.zip_path.clone(),
                        member: h.member.clone(),
                        score: pscore,
                        part_score: pscore,
                        z_score: if cfg.zscore_books {
                            h.part_z_scores.get(pidx).copied()
                        } else {
                            None
                        },
                        shift: h.part_shifts.get(pidx).copied().unwrap_or(0.0),
                        angle: h.part_angles.get(pidx).copied().unwrap_or(0.0),
                        mirrored: h.mirrored,
                        overall_score: h.score,
                        aliases: h.aliases.clone(),
                    });
                    if p_hits.len() >= per_part_limit {
                        break;
                    }
                }

                per_part_top.push(PerPartTopGroup {
                    part_index: pidx,
                    part_label: pbox.label(pidx),
                    box_spec: pbox,
                    hits: p_hits,
                });
            }

            let mut selected = Vec::with_capacity(cfg.top_k.min(deduped_hits.len()));
            let mut counts: HashMap<String, usize> = HashMap::new();
            for hit in deduped_hits {
                if cfg.max_per_char > 0 {
                    let cnt = counts.entry(hit.char.clone()).or_insert(0);
                    if *cnt >= cfg.max_per_char {
                        continue;
                    }
                    *cnt += 1;
                }
                selected.push(hit);
                if selected.len() >= cfg.top_k {
                    break;
                }
            }

            QueryPartsResult {
                query: meta.query_path.to_string_lossy().to_string(),
                query_name: meta.query_name,
                duplicates_collapsed,
                expected_rank,
                matches: selected,
                per_part_top,
            }
        })
        .collect();

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let valid_glyphs = valid_counter.load(Ordering::Relaxed);
    let filtered_out = filtered_counter.load(Ordering::Relaxed);
    let gps = if elapsed_secs > 1e-6 {
        total_entries as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(PartsBatchScanReport {
        engine: "rust".to_string(),
        agg: cfg.agg.as_str().to_string(),
        parts_preset: cfg.parts_preset_label().to_string(),
        parts: cfg.parts.clone(),
        part_weights: cfg.part_weights.clone(),
        drop_worst: cfg.effective_drop_worst(),
        slide_tol: cfg.slide_tol,
        whole_weight: cfg.whole_weight,
        chamfer_weight: cfg.chamfer_weight,
        angles: effective_angles,
        mirror: cfg.mirror,
        preserve_aspect: cfg.preserve_aspect && cfg.part_aspect != PartAspectMode::Stretch,
        part_aspect: cfg.part_aspect.as_str().to_string(),
        dog: cfg.preprocess.dog,
        drop_border_components: cfg.preprocess.drop_border_components,
        dedup_identical: cfg.dedup_identical,
        zscore_books: cfg.zscore_books,
        min_book_freq: if cfg.min_book_freq > 1 {
            cfg.min_book_freq
        } else {
            0
        },
        entries_before_freq_filter: if cfg.min_book_freq > 1 {
            freq_stats.total_entries_before
        } else {
            0
        },
        headwords_kept: if cfg.min_book_freq > 1 {
            freq_stats.kept_headwords
        } else {
            0
        },
        scanned_entries: total_entries,
        valid_glyphs,
        filtered_out,
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        glyphs_per_sec: (gps * 10.0).round() / 10.0,
        results,
    })
}

/// Format a score in `[0, 1]` compactly as `.72` (or `1.0` for `>= 0.995`).
fn fmt_compact_score(v: f32) -> String {
    if v >= 0.995 {
        "1.0".to_string()
    } else if v < 0.0 {
        ".00".to_string()
    } else {
        let cents = (v * 100.0).round().clamp(0.0, 99.0) as u32;
        format!(".{:02}", cents)
    }
}

/// Format per-part scores compactly for contact-sheet tile line 2 (e.g. `P1:.72 P2:.65 P3:.78`).
pub fn format_part_scores_compact(part_scores: &[f32]) -> String {
    let n = part_scores.len();
    if n <= 3 {
        part_scores
            .iter()
            .enumerate()
            .map(|(i, &s)| format!("P{}:{}", i + 1, fmt_compact_score(s)))
            .collect::<Vec<_>>()
            .join(" ")
    } else if n == 4 {
        part_scores
            .iter()
            .enumerate()
            .map(|(i, &s)| format!("{}:{}", i + 1, fmt_compact_score(s)))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        part_scores
            .iter()
            .map(|&s| fmt_compact_score(s))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Overlay colored part box dividers on a query RGB image (mapped onto its tight ink bbox).
fn annotate_query_with_parts(
    q_rgb: &RgbImage,
    q_mask_bbox: Option<BBox>,
    parts: &[PartBox],
) -> RgbImage {
    let mut out = q_rgb.clone();
    let (w, h) = out.dimensions();
    if w < 4 || h < 4 {
        return out;
    }

    let (bx0, by0, bw, bh) = match q_mask_bbox {
        Some(b) => (
            b.x0 as u32,
            b.y0 as u32,
            b.width().max(1) as u32,
            b.height().max(1) as u32,
        ),
        None => (0, 0, w, h),
    };

    let thick = (w.max(h) / 48).clamp(1, 3);
    for (idx, p) in parts.iter().enumerate() {
        let col = PART_COLORS[idx % PART_COLORS.len()];
        let x0 = (bx0 + (bw as f32 * p.x0).round() as u32).min(w - 1);
        let x1 = (bx0 + (bw as f32 * p.x1).round() as u32)
            .clamp(x0 + 1, w)
            .saturating_sub(1);
        let y0 = (by0 + (bh as f32 * p.y0).round() as u32).min(h - 1);
        let y1 = (by0 + (bh as f32 * p.y1).round() as u32)
            .clamp(y0 + 1, h)
            .saturating_sub(1);

        // Dashed top/bottom horizontal boundary lines + solid side bracket ticks
        for x in x0..=x1 {
            if (x / (thick * 2 + 2)) % 2 == 0 {
                for dt in 0..thick {
                    let py_top = (y0 + dt).min(h - 1);
                    let py_bot = y1.saturating_sub(dt);
                    out.put_pixel(x, py_top, col);
                    out.put_pixel(x, py_bot, col);
                }
            }
        }
        for y in y0..=y1 {
            for dt in 0..thick {
                let px_l = (x0 + dt).min(w - 1);
                let px_r = x1.saturating_sub(dt);
                out.put_pixel(px_l, y, col);
                out.put_pixel(px_r, y, col);
            }
        }
    }
    out
}

/// Render a native Rust contact sheet for `match-parts` showing the part-annotated query glyph
/// plus top matched CODH glyphs with compact per-part score readouts (`P1:.72 P2:.65 P3:.78`).
pub fn render_parts_contact_sheet(
    query_path: &Path,
    report: &PartsScanReport,
    out_path: &Path,
    cols: usize,
    limit: usize,
    color_query: bool,
) -> Result<()> {
    render_parts_contact_sheet_inner(
        query_path,
        &report.agg,
        &report.parts,
        report.slide_tol,
        report.zscore_books,
        &report.matches,
        out_path,
        cols,
        limit,
        color_query,
    )
}

/// Render per-query visual contact sheets for a `PartsBatchScanReport`.
///
/// Writes exact `out_path` when the report contains 1 query, or `<stem>_<query_name>.<ext>`
/// per query when multiple queries were scanned (matching `segment-scan`'s convention).
pub fn render_parts_contact_sheets(
    report: &PartsBatchScanReport,
    out_path: &Path,
    cols: usize,
    limit: usize,
    color_query: bool,
) -> Result<Vec<PathBuf>> {
    let total_queries = report.results.len();
    let mut written = Vec::with_capacity(total_queries);
    for qr in &report.results {
        let target = resolve_query_sheet_path(out_path, &qr.query_name, total_queries);
        render_parts_contact_sheet_inner(
            Path::new(&qr.query),
            &report.agg,
            &report.parts,
            report.slide_tol,
            report.zscore_books,
            &qr.matches,
            &target,
            cols,
            limit,
            color_query,
        )?;
        written.push(target);
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn render_parts_contact_sheet_inner(
    query_path: &Path,
    agg: &str,
    parts: &[PartBox],
    slide_tol: f32,
    zscore_books: bool,
    all_matches: &[PartMatchHit],
    out_path: &Path,
    cols: usize,
    limit: usize,
    color_query: bool,
) -> Result<()> {
    let cols = cols.max(2);
    let hits = if limit > 0 {
        &all_matches[..all_matches.len().min(limit)]
    } else {
        all_matches
    };

    let tile_w = 152u32;
    let tile_h = 194u32;
    let pad = 12u32;
    let header_h = 34u32;

    let total_tiles = 1 + hits.len();
    let rows = (total_tiles + cols - 1) / cols;
    let sheet_w = pad + (cols as u32) * (tile_w + pad);
    let sheet_h = header_h + pad + (rows as u32) * (tile_h + pad);

    let mut canvas = RgbImage::from_pixel(sheet_w, sheet_h, COLOR_BG);

    let z_flag = if zscore_books { " Z" } else { "" };
    let header = format!(
        "EPIGRAPHY-RS MATCH-PARTS [{}{} N={}] ({} HITS)",
        agg.to_ascii_uppercase(),
        z_flag,
        parts.len(),
        hits.len()
    );
    draw_ascii_text(&mut canvas, pad, 10, &header, COLOR_TEXT, 2);

    // Tile 0: Query glyph overlaid with colored part dividers
    let q_img = load_image_path(query_path)?;
    let q_bbox = extract_query_mask_from_path(query_path, color_query, &BinarizeConfig::default())
        .ok()
        .and_then(|m| tight_bbox(&remove_dust_specks(&m)));
    let q_annotated = annotate_query_with_parts(&q_img.to_rgb8(), q_bbox, parts);
    let q_line2 = format!(
        "{}P {} SLIDE={:.2}",
        parts.len(),
        agg.to_ascii_uppercase(),
        slide_tol
    );
    paste_tile_card(
        &mut canvas,
        pad,
        header_h + pad,
        tile_w,
        tile_h,
        &q_annotated,
        "QUERY (PARTS)",
        Some(&q_line2),
        1.0,
        COLOR_QUERY_BORDER,
        COLOR_QUERY_ACCENT,
    );

    // Cache open ZIP archives while rendering hit thumbnails
    let mut zip_cache: HashMap<String, ZipArchive<BufReader<File>>> = HashMap::new();
    for (idx, hit) in hits.iter().enumerate() {
        let tile_idx = idx + 1;
        let r = (tile_idx / cols) as u32;
        let c = (tile_idx % cols) as u32;
        let tx = pad + c * (tile_w + pad);
        let ty = header_h + pad + r * (tile_h + pad);

        if !zip_cache.contains_key(&hit.zip_path) {
            if let Ok(f) = File::open(&hit.zip_path) {
                if let Ok(a) = ZipArchive::new(BufReader::new(f)) {
                    zip_cache.insert(hit.zip_path.clone(), a);
                }
            }
        }

        let thumb = zip_cache
            .get_mut(&hit.zip_path)
            .and_then(|a| a.by_name(&hit.member).ok())
            .and_then(|mut zf| {
                let mut buf = Vec::new();
                zf.read_to_end(&mut buf).ok()?;
                load_image_bytes(&buf).ok().map(|im| im.to_rgb8())
            })
            .unwrap_or_else(|| RgbImage::from_pixel(64, 64, Rgb([225, 225, 225])));

        let mir_tag = if hit.mirrored { " M" } else { "" };
        let line1 = if let Some(z) = hit.z_score {
            format!("#{:02} {} Z{:+.1}{}", idx + 1, hit.codepoint, z, mir_tag)
        } else {
            format!(
                "#{:02} {} {:.2}{}",
                idx + 1,
                hit.codepoint,
                hit.score,
                mir_tag
            )
        };
        let line2 = format_part_scores_compact(&hit.part_scores);
        let accent = if hit.mirrored {
            COLOR_MIRROR_BORDER
        } else {
            COLOR_ORIG_BORDER
        };

        paste_tile_card(
            &mut canvas,
            tx,
            ty,
            tile_w,
            tile_h,
            &thumb,
            &line1,
            Some(&line2),
            hit.score.clamp(0.0, 1.0),
            accent,
            accent,
        );
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to save parts contact sheet: {}", out_path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageOutputFormat;
    use std::io::{Cursor, Write};
    use tempfile::tempdir;
    use zip::write::FileOptions;
    use zip::ZipWriter;

    /// Render a 3-register synthetic compound glyph (Top, Middle, Bottom) into a BinaryMask.
    /// Each register (`top`, `mid`, `bot`) selects a distinct geometric motif:
    /// - `"crown"`: horizontal roof bar + 2 hanging eaves
    /// - `"cross"`: central `+` cross inside brackets
    /// - `"x"`: diagonal `X`
    /// - `"frame"`: hollow rectangular box
    /// - `"trident"`: 3 vertical prongs + base bar
    /// - `"bars"`: 3 stacked horizontal bars
    fn make_3register_mask(top: &str, mid: &str, bot: &str, mid_y_shift: isize) -> BinaryMask {
        let w = 64usize;
        let h = 96usize;
        let mut m = BinaryMask::zeros(w, h);

        let draw_motif = |m: &mut BinaryMask, kind: &str, y0: usize, y1: usize| {
            let bh = y1.saturating_sub(y0).max(8);
            match kind {
                "crown" => {
                    for y in y0..y0 + 4 {
                        for x in 8..56 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y0 + 4..y1 {
                        for x in 8..12 {
                            m.set(x, y, true);
                        }
                        for x in 52..56 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y0..y0 + bh / 2 {
                        for x in 30..34 {
                            m.set(x, y, true);
                        }
                    }
                }
                "cross" => {
                    let ym = y0 + bh / 2;
                    for y in ym.saturating_sub(2)..(ym + 2).min(y1) {
                        for x in 12..52 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y0..y1 {
                        for x in 30..34 {
                            m.set(x, y, true);
                        }
                    }
                }
                "x" => {
                    for i in 0..bh {
                        let y = y0 + i;
                        let fx = 12 + (i * 36) / bh.max(1);
                        let bx = 48usize.saturating_sub((i * 36) / bh.max(1));
                        for d in 0..4 {
                            if fx + d < w {
                                m.set(fx + d, y, true);
                            }
                            if bx + d < w {
                                m.set(bx + d, y, true);
                            }
                        }
                    }
                }
                "frame" => {
                    for y in y0..y0 + 4 {
                        for x in 12..52 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y1.saturating_sub(4)..y1 {
                        for x in 12..52 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y0..y1 {
                        for x in 12..16 {
                            m.set(x, y, true);
                        }
                        for x in 48..52 {
                            m.set(x, y, true);
                        }
                    }
                }
                "trident" => {
                    for y in y0..y1.saturating_sub(4) {
                        for x in 12..16 {
                            m.set(x, y, true);
                        }
                        for x in 30..34 {
                            m.set(x, y, true);
                        }
                        for x in 48..52 {
                            m.set(x, y, true);
                        }
                    }
                    for y in y1.saturating_sub(4)..y1 {
                        for x in 12..52 {
                            m.set(x, y, true);
                        }
                    }
                }
                "bars" => {
                    for k in 0..3 {
                        let by = y0 + (k * (bh.saturating_sub(4))) / 2;
                        for y in by..(by + 4).min(y1) {
                            for x in 10..54 {
                                m.set(x, y, true);
                            }
                        }
                    }
                }
                _ => {}
            }
        };

        draw_motif(&mut m, top, 6, 30);
        let my0 = (35isize + mid_y_shift).clamp(24, 48) as usize;
        let my1 = (my0 + 24).min(72);
        draw_motif(&mut m, mid, my0, my1);
        draw_motif(&mut m, bot, 66, 90);
        m
    }

    fn mask_to_png_bytes(mask: &BinaryMask) -> Vec<u8> {
        let pad = 8usize;
        let w = (mask.width + 2 * pad) as u32;
        let h = (mask.height + 2 * pad) as u32;
        let mut img = RgbImage::from_pixel(w, h, Rgb([242, 238, 228]));
        for y in 0..mask.height {
            for x in 0..mask.width {
                if mask.get(x, y) {
                    img.put_pixel((x + pad) as u32, (y + pad) as u32, Rgb([20, 20, 20]));
                }
            }
        }
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn test_parse_part_boxes_and_weights() {
        let defs = parse_part_boxes(DEFAULT_PARTS_SPEC).unwrap();
        assert_eq!(defs.len(), 3);
        assert_eq!(defs[0], PartBox { x0: 0.0, y0: 0.0, x1: 1.0, y1: 0.38 });
        assert_eq!(defs[1], PartBox { x0: 0.0, y0: 0.26, x1: 1.0, y1: 0.64 });
        assert_eq!(defs[2], PartBox { x0: 0.0, y0: 0.54, x1: 1.0, y1: 1.0 });

        // Explicit 4-coordinate boxes + mixed 2/4 syntax (up to 6 parts)
        let custom = parse_part_boxes("0.0:0.0:0.5:0.5, 0.5:0.0:1.0:0.5, 0.5:1.0").unwrap();
        assert_eq!(custom.len(), 3);
        assert_eq!(custom[0].x1, 0.5);
        assert_eq!(custom[1].x0, 0.5);
        assert_eq!(custom[2].x0, 0.0);
        assert_eq!(custom[2].x1, 1.0);

        // Validation errors: <2 parts, >6 parts, out of range, inverted bounds
        assert!(parse_part_boxes("0.0:1.0").is_err());
        assert!(parse_part_boxes("0:0.2,0.1:0.3,0.2:0.4,0.3:0.5,0.4:0.6,0.5:0.7,0.6:0.8").is_err());
        assert!(parse_part_boxes("0.0:1.2,0.5:1.0").is_err());
        assert!(parse_part_boxes("0.6:0.4,0.5:1.0").is_err());
        assert!(parse_part_boxes("0.0:0.02,0.5:1.0").is_err());

        // Part weights parsing
        let w = parse_part_weights("1.5, 0.5, 1.0", 3).unwrap();
        assert_eq!(w, vec![1.5, 0.5, 1.0]);
        assert!(parse_part_weights("1.0,1.0", 3).is_err());
        assert!(parse_part_weights("0.0,0.0,0.0", 3).is_err());
        assert!(parse_part_weights("-1.0,1.0,1.0", 3).is_err());

        // Compact readout formatter
        assert_eq!(
            format_part_scores_compact(&[0.724, 0.651, 0.782]),
            "P1:.72 P2:.65 P3:.78"
        );
    }

    #[test]
    fn test_aggregate_part_scores_mean_robust_min() {
        // True glyph with 1 corrupted part (P2=0.18) vs uniform mediocre distractor (0.70 each)
        let corrupted_true = [0.92, 0.18, 0.88];
        let mediocre_dist = [0.70, 0.70, 0.70];
        let weights = [1.0, 1.0, 1.0];

        let (m_true, r_true, min_true) = aggregate_part_scores(&corrupted_true, &weights, 1);
        let (m_dist, r_dist, min_dist) = aggregate_part_scores(&mediocre_dist, &weights, 1);

        // Mean: uniform mediocre distractor (0.70) beats 1-corrupted-part glyph (0.66)!
        assert!(m_dist > m_true + 0.03);
        // Robust (drop-worst-1): true glyph (0.90) crushes distractor (0.70)!
        assert!((r_true - 0.90).abs() < 1e-5);
        assert!((r_dist - 0.70).abs() < 1e-5);
        assert!(r_true > r_dist + 0.19);
        // Min: rejects partial match!
        assert!((min_true - 0.18).abs() < 1e-5);
        assert!(min_dist > min_true + 0.50);
    }

    #[test]
    fn test_sliding_offset_alignment_invariance() {
        // Query has crown + cross + trident; candidate has the middle cross shifted down by +8px (~8.5% height)
        let q_mask = make_3register_mask("crown", "cross", "trident", 0);
        let shifted_cand = make_3register_mask("crown", "cross", "trident", 8);

        let cfg_noslide = PartsScanConfig {
            slide_tol: 0.0,
            angles: vec![0.0],
            chamfer_weight: 0.45,
            ..Default::default()
        };
        let cfg_slide = PartsScanConfig {
            slide_tol: 0.10,
            angles: vec![0.0],
            chamfer_weight: 0.45,
            ..Default::default()
        };

        let model_no = build_query_parts_model(&q_mask, &cfg_noslide).unwrap();
        let model_yes = build_query_parts_model(&q_mask, &cfg_slide).unwrap();
        let mut scratch = ChamferGrid::new();

        let s_no = score_candidate_parts(
            &model_no,
            &shifted_cand,
            &cfg_noslide,
            &cfg_noslide.part_descriptor_config(),
            &cfg_noslide.whole_descriptor_config(),
            &mut scratch,
        )
        .unwrap();
        let s_yes = score_candidate_parts(
            &model_yes,
            &shifted_cand,
            &cfg_slide,
            &cfg_slide.part_descriptor_config(),
            &cfg_slide.whole_descriptor_config(),
            &mut scratch,
        )
        .unwrap();

        assert!(
            s_yes.part_scores[1] >= s_no.part_scores[1] + 0.03,
            "sliding offset should improve shifted middle part score: slide={:.4} vs noslide={:.4}",
            s_yes.part_scores[1],
            s_no.part_scores[1]
        );
        assert!(
            s_yes.part_shifts[1] > 0.0,
            "expected positive vertical shift for downward-shifted middle part, got {}",
            s_yes.part_shifts[1]
        );
    }

    #[test]
    fn test_robust_recovers_corrupted_part_and_min_rejects_partial_and_variant_alias() {
        let dir = tempdir().unwrap();

        // Query: crown + cross + trident
        let q_mask = make_3register_mask("crown", "cross", "trident", 0);
        let q_path = dir.path().join("q_compound.png");
        std::fs::write(&q_path, mask_to_png_bytes(&q_mask)).unwrap();

        // Candidate A (true character stored as orthodox variant 爲 U+7232):
        //   Part 1 (crown) EXACT, Part 2 (x) CORRUPTED/stylized, Part 3 (trident) EXACT
        let cand_corrupted = make_3register_mask("crown", "x", "trident", 0);

        // Candidate B (full 3-part match, U+5BCC 富): all 3 parts match cleanly
        let cand_full = make_3register_mask("crown", "cross", "trident", 0);

        // Candidate C (mediocre uniform distractor, U+5FB7 德): bars + frame + bars
        let cand_distractor = make_3register_mask("bars", "frame", "bars", 0);

        // Candidate D (single-part donor for Part 2 middle cross, U+7530 田): x + cross + x
        let cand_mid_donor = make_3register_mask("x", "cross", "x", 0);

        // ZIP 1 (corrupted true 爲 vs mediocre distractor 德 vs mid donor 田) -> tests `robust` + variant alias!
        let zip_robust = dir.path().join("TE00001_robust.zip");
        {
            let f = File::create(&zip_robust).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+7232/001.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_corrupted)).unwrap();
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_distractor)).unwrap();
            zw.start_file("TE00001/characters/U+7530/003.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_mid_donor)).unwrap();
            zw.finish().unwrap();
        }

        let cfg_robust = PartsScanConfig {
            agg: PartAggMode::Robust,
            drop_worst: 1,
            angles: vec![0.0],
            chamfer_weight: 0.45,
            top_k: 10,
            ..Default::default()
        };
        // Query with `--expected 為` (U+70BA) -> must resolve to orthodox `爲` (U+7232) at rank #1!
        let rep_robust =
            scan_codh_parts(&q_path, &[zip_robust], None, Some('為'), &cfg_robust).unwrap();
        assert_eq!(rep_robust.matches[0].char, "爲");
        assert!(
            rep_robust.matches[0].robust_score > 0.80,
            "robust score of 2-of-3 match should be >0.80, got {:.4}",
            rep_robust.matches[0].robust_score
        );
        assert!(
            rep_robust.matches[0].robust_score > rep_robust.matches[1].robust_score + 0.20,
            "robust mode should cleanly separate 2-of-3 match ({:.4}) from distractor ({:.4})",
            rep_robust.matches[0].robust_score,
            rep_robust.matches[1].robust_score
        );
        assert!(
            rep_robust.matches[0].robust_score > rep_robust.matches[0].mean_score + 0.10,
            "robust score should strongly exceed mean score when 1 part is corrupted"
        );
        let exp = rep_robust
            .expected_rank
            .as_ref()
            .expect("variant alias 為 -> 爲 must be found");
        assert_eq!(exp.char, "爲");
        assert_eq!(exp.codepoint, "U+7232");
        assert_eq!(exp.distinct_char_rank, 1);

        // Per-part top for Part 2 (index 1, middle cross) must rank `田` #1!
        assert_eq!(rep_robust.per_part_top.len(), 3);
        assert_eq!(
            rep_robust.per_part_top[1].hits[0].char, "田",
            "Part 2 donor list should discover 田 (exact middle cross) at #1"
        );

        // Contact sheet rendering
        let sheet_path = dir.path().join("parts_sheet.png");
        render_parts_contact_sheet(&q_path, &rep_robust, &sheet_path, 4, 12, false).unwrap();
        assert!(sheet_path.exists());

        // ZIP 2 (full 3-part match 富 vs corrupted 2-of-3 match 爲) -> `min` mode strictly favors 富!
        let zip_min = dir.path().join("TE00002_min.zip");
        {
            let f = File::create(&zip_min).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00002/characters/U+7232/001.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_corrupted)).unwrap();
            zw.start_file("TE00002/characters/U+5BCC/002.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_full)).unwrap();
            zw.finish().unwrap();
        }
        let cfg_min = PartsScanConfig {
            agg: PartAggMode::Min,
            angles: vec![0.0],
            chamfer_weight: 0.45,
            top_k: 10,
            ..Default::default()
        };
        let rep_min = scan_codh_parts(&q_path, &[zip_min], None, None, &cfg_min).unwrap();
        assert_eq!(rep_min.matches[0].char, "富");
        assert!(
            rep_min.matches[0].min_score > rep_min.matches[1].min_score + 0.30,
            "min mode must strongly reject 2-of-3 partial match ({:.4}) vs full 3-of-3 ({:.4})",
            rep_min.matches[1].min_score,
            rep_min.matches[0].min_score
        );
    }

    /// Render a 3-register glyph where each register has an independent pixel width (`top_w`,
    /// `mid_w`, `bot_w`) centered inside a 72x96 canvas — directly testing non-uniform
    /// top-vs-bottom proportion warp (e.g. narrow top + wide flared base vs wide top + narrow base).
    fn make_warped_3register_mask(
        top: &str,
        top_w: usize,
        mid: &str,
        mid_w: usize,
        bot: &str,
        bot_w: usize,
    ) -> BinaryMask {
        let w = 72usize;
        let h = 96usize;
        let mut m = BinaryMask::zeros(w, h);

        let draw_sized_motif =
            |m: &mut BinaryMask, kind: &str, y0: usize, y1: usize, bw: usize| {
                let bh = y1.saturating_sub(y0).max(8);
                let x0 = (w.saturating_sub(bw)) / 2;
                let x1 = (x0 + bw).min(w);
                let st = 3usize;
                match kind {
                    "crown" => {
                        for y in y0..y0 + st {
                            for x in x0..x1 {
                                m.set(x, y, true);
                            }
                        }
                        for y in y0 + st..y1 {
                            for dx in 0..st {
                                m.set(x0 + dx, y, true);
                                m.set(x1.saturating_sub(st) + dx, y, true);
                            }
                        }
                        let cx = (x0 + x1) / 2;
                        for y in y0..y0 + bh / 2 {
                            for dx in 0..st {
                                m.set(cx.saturating_sub(1) + dx, y, true);
                            }
                        }
                    }
                    "cross" => {
                        let ym = y0 + bh / 2;
                        let cx = (x0 + x1) / 2;
                        for y in ym.saturating_sub(1)..(ym + 2).min(y1) {
                            for x in x0..x1 {
                                m.set(x, y, true);
                            }
                        }
                        for y in y0..y1 {
                            for dx in 0..st {
                                m.set(cx.saturating_sub(1) + dx, y, true);
                            }
                        }
                    }
                    "trident" => {
                        let cx = (x0 + x1) / 2;
                        for y in y0..y1.saturating_sub(st) {
                            for dx in 0..st {
                                m.set(x0 + dx, y, true);
                                m.set(cx.saturating_sub(1) + dx, y, true);
                                m.set(x1.saturating_sub(st) + dx, y, true);
                            }
                        }
                        for y in y1.saturating_sub(st)..y1 {
                            for x in x0..x1 {
                                m.set(x, y, true);
                            }
                        }
                    }
                    "x" => {
                        for i in 0..bh {
                            let y = y0 + i;
                            let span = bw.saturating_sub(st);
                            let fx = x0 + (i * span) / bh.max(1);
                            let bx = x0 + span.saturating_sub((i * span) / bh.max(1));
                            for d in 0..st {
                                if fx + d < x1 {
                                    m.set(fx + d, y, true);
                                }
                                if bx + d < x1 {
                                    m.set(bx + d, y, true);
                                }
                            }
                        }
                    }
                    "bars" => {
                        for k in 0..3 {
                            let by = y0 + (k * bh.saturating_sub(st)) / 2;
                            for y in by..(by + st).min(y1) {
                                for x in x0..x1 {
                                    m.set(x, y, true);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            };

        draw_sized_motif(&mut m, top, 6, 30, top_w);
        draw_sized_motif(&mut m, mid, 36, 60, mid_w);
        draw_sized_motif(&mut m, bot, 66, 90, bot_w);
        m
    }

    #[test]
    fn test_part_aspect_multi_solves_non_uniform_top_bottom_proportion_warp() {
        let dir = tempdir().unwrap();

        // Query: NARROW top crown (20px) + medium cross (34px) + WIDE flared trident base (62px)
        let q_mask = make_warped_3register_mask("crown", 20, "cross", 34, "trident", 62);
        let q_path = dir.path().join("q_warped.png");
        std::fs::write(&q_path, mask_to_png_bytes(&q_mask)).unwrap();

        // True counterpart (woodblock): WIDE top crown (58px) + medium cross (34px) + NARROW trident base (22px)
        let true_counterpart = make_warped_3register_mask("crown", 58, "cross", 34, "trident", 22);
        // Distractor: SAME silhouette widths (narrow 20 top, wide 62 bot) but WRONG internal motifs!
        let silhouette_distractor = make_warped_3register_mask("x", 20, "bars", 34, "x", 62);

        let zip_path = dir.path().join("TE00001_warp.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&true_counterpart)).unwrap();
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&silhouette_distractor))
                .unwrap();
            zw.finish().unwrap();
        }

        let cfg_letter = PartsScanConfig {
            part_aspect: PartAspectMode::Letterbox,
            angles: vec![0.0],
            slide_tol: 0.0,
            chamfer_weight: 0.45,
            top_k: 10,
            ..Default::default()
        };
        let cfg_multi = PartsScanConfig {
            part_aspect: PartAspectMode::Multi,
            angles: vec![0.0],
            slide_tol: 0.0,
            chamfer_weight: 0.45,
            top_k: 10,
            ..Default::default()
        };

        let rep_lt = scan_codh_parts(&q_path, &[zip_path.clone()], None, Some('富'), &cfg_letter)
            .unwrap();
        let rep_ma =
            scan_codh_parts(&q_path, &[zip_path], None, Some('富'), &cfg_multi).unwrap();

        assert_eq!(rep_lt.part_aspect, "letterbox");
        assert_eq!(rep_ma.part_aspect, "multi");

        let hit_lt = rep_lt.matches.iter().find(|h| h.char == "富").unwrap();
        let hit_ma = rep_ma.matches.iter().find(|h| h.char == "富").unwrap();

        assert_eq!(rep_ma.matches[0].char, "富");
        assert_eq!(rep_ma.expected_rank.as_ref().unwrap().rank, 1);
        assert!(
            hit_ma.part_scores[0] > hit_lt.part_scores[0] + 0.15,
            "multi part-aspect should rescue narrow-vs-wide top crown: multi={:.4} vs letterbox={:.4}",
            hit_ma.part_scores[0],
            hit_lt.part_scores[0]
        );
        assert!(
            hit_ma.part_scores[2] > hit_lt.part_scores[2] + 0.15,
            "multi part-aspect should rescue wide-vs-narrow lower base: multi={:.4} vs letterbox={:.4}",
            hit_ma.part_scores[2],
            hit_lt.part_scores[2]
        );
        assert!(
            hit_ma.score > hit_lt.score + 0.12,
            "overall multi part-aspect score ({:.4}) should strongly exceed letterbox ({:.4})",
            hit_ma.score,
            hit_lt.score
        );
    }

    #[test]
    fn test_parts_batch_multi_query_and_per_part_score_field() {
        let dir = tempdir().unwrap();
        let m1 = make_3register_mask("crown", "cross", "trident", 0);
        let m2 = make_3register_mask("bars", "x", "frame", 0);
        let q1 = dir.path().join("glyph_a.png");
        let q2 = dir.path().join("glyph_b.png");
        std::fs::write(&q1, mask_to_png_bytes(&m1)).unwrap();
        std::fs::write(&q2, mask_to_png_bytes(&m2)).unwrap();

        let zip_path = dir.path().join("TE00001_parts_batch.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&m1)).unwrap();
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&m2)).unwrap();
            zw.finish().unwrap();
        }

        let cfg = PartsScanConfig {
            agg: PartAggMode::Robust,
            drop_worst: 1,
            angles: vec![0.0],
            slide_tol: 0.08,
            chamfer_weight: 0.45,
            part_aspect: PartAspectMode::Multi,
            top_k: 10,
            ..Default::default()
        };

        let s1 = scan_codh_parts(&q1, &[zip_path.clone()], None, Some('富'), &cfg).unwrap();
        let s2 = scan_codh_parts(&q2, &[zip_path.clone()], None, Some('德'), &cfg).unwrap();
        let batch = scan_codh_parts_batch(
            &[q1.clone(), q2.clone()],
            &[zip_path],
            None,
            &[Some('富'), Some('德')],
            &cfg,
        )
        .unwrap();

        assert_eq!(batch.scanned_entries, 2);
        assert_eq!(batch.results.len(), 2);
        assert_eq!(batch.results[0].query_name, "glyph_a");
        assert_eq!(batch.results[1].query_name, "glyph_b");
        assert_eq!(batch.results[0].matches[0].char, "富");
        assert_eq!(batch.results[1].matches[0].char, "德");
        assert_eq!(batch.results[0].matches[0].score, s1.matches[0].score);
        assert_eq!(batch.results[1].matches[0].score, s2.matches[0].score);
        assert_eq!(batch.results[0].expected_rank.as_ref().unwrap().rank, 1);
        assert_eq!(batch.results[1].expected_rank.as_ref().unwrap().rank, 1);

        // Verify per_part_top[*].hits[*] emits `score` equal to `part_score`
        for grp in &s1.per_part_top {
            assert!(!grp.hits.is_empty());
            for hit in &grp.hits {
                assert_eq!(hit.score, hit.part_score);
            }
        }
        for qr in &batch.results {
            for grp in &qr.per_part_top {
                assert!(!grp.hits.is_empty());
                for hit in &grp.hits {
                    assert_eq!(hit.score, hit.part_score);
                }
            }
        }

        let sheet_base = dir.path().join("parts_batch.png");
        let written = render_parts_contact_sheets(&batch, &sheet_base, 4, 12, false).unwrap();
        assert_eq!(written.len(), 2);
        assert_eq!(written[0], dir.path().join("parts_batch_glyph_a.png"));
        assert_eq!(written[1], dir.path().join("parts_batch_glyph_b.png"));
        assert!(written[0].exists());
        assert!(written[1].exists());
    }

    /// Build a 2x2 quadrant glyph (`96x96`) placing distinct geometric motifs in TL, TR, BL, BR.
    fn make_quad_mask(tl: &str, tr: &str, bl: &str, br: &str) -> BinaryMask {
        let mut m = BinaryMask::zeros(96, 96);
        let draw_cell = |m: &mut BinaryMask, kind: &str, x0: usize, y0: usize, x1: usize, y1: usize| {
            let cx = (x0 + x1) / 2;
            let cy = (y0 + y1) / 2;
            let w = x1 - x0;
            let h = y1 - y0;
            match kind {
                "box" => {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if y < y0 + 4 || y + 4 >= y1 || x < x0 + 4 || x + 4 >= x1 {
                                m.set(x, y, true);
                            }
                        }
                    }
                }
                "cross" => {
                    for y in y0..y1 {
                        for x in (cx - 2)..=(cx + 2) {
                            m.set(x, y, true);
                        }
                    }
                    for y in (cy - 2)..=(cy + 2) {
                        for x in x0..x1 {
                            m.set(x, y, true);
                        }
                    }
                }
                "diag" => {
                    for i in 0..w.min(h) {
                        for t in 0..4 {
                            let x = (x0 + i + t).min(x1 - 1);
                            let y = (y0 + i).min(y1 - 1);
                            m.set(x, y, true);
                        }
                    }
                }
                "bars" => {
                    for k in 0..3 {
                        let by = y0 + 4 + k * (h / 3);
                        for y in by..(by + 3).min(y1) {
                            for x in x0..x1 {
                                m.set(x, y, true);
                            }
                        }
                    }
                }
                _ => {}
            }
        };
        draw_cell(&mut m, tl, 8, 8, 42, 42);
        draw_cell(&mut m, tr, 54, 8, 88, 42);
        draw_cell(&mut m, bl, 8, 54, 42, 88);
        draw_cell(&mut m, br, 54, 54, 88, 88);
        m
    }

    #[test]
    fn test_parts_presets_all_four_layouts_and_safe_drop_worst_clamping() {
        assert_eq!(PartPreset::Strips3.part_boxes(), default_part_boxes());
        assert_eq!(PartPreset::Quad.part_boxes().len(), 4);
        assert_eq!(PartPreset::Cols2.part_boxes().len(), 2);
        assert_eq!(PartPreset::Rows2.part_boxes().len(), 2);
        assert_eq!(PartPreset::parse("QUAD").unwrap(), PartPreset::Quad);
        assert!(PartPreset::parse("unknown").is_err());

        let dir = tempdir().unwrap();
        let q_quad = make_quad_mask("box", "cross", "diag", "bars");
        // Candidate 1 matches 3 of 4 quadrants (TL, TR, BR identical; BL altered)
        let cand_quad_match = make_quad_mask("box", "cross", "box", "bars");
        // Candidate 2 is completely different
        let cand_other = make_quad_mask("diag", "bars", "cross", "box");

        let q_path = dir.path().join("q_quad.png");
        std::fs::write(&q_path, mask_to_png_bytes(&q_quad)).unwrap();

        let zip_path = dir.path().join("TE00001_presets.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_quad_match)).unwrap();
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&mask_to_png_bytes(&cand_other)).unwrap();
            zw.finish().unwrap();
        }

        for &(preset, expected_parts, req_drop, expected_drop) in &[
            (PartPreset::Strips3, 3usize, 1usize, 1usize),
            (PartPreset::Quad, 4usize, 1usize, 1usize),
            (PartPreset::Cols2, 2usize, 5usize, 1usize), // safely clamped to < 2
            (PartPreset::Rows2, 2usize, 2usize, 1usize), // safely clamped to < 2
        ] {
            let boxes = preset.part_boxes();
            let n = boxes.len();
            let cfg = PartsScanConfig {
                parts_preset: Some(preset),
                parts: boxes,
                part_weights: vec![1.0; n],
                agg: PartAggMode::Robust,
                drop_worst: req_drop,
                slide_tol: 0.08,
                angles: vec![0.0],
                part_aspect: PartAspectMode::Multi,
                top_k: 10,
                ..Default::default()
            };
            let rep = scan_codh_parts(&q_path, &[zip_path.clone()], None, Some('富'), &cfg)
                .unwrap();
            assert_eq!(rep.parts_preset, preset.as_str());
            assert_eq!(rep.parts.len(), expected_parts);
            assert_eq!(rep.drop_worst, expected_drop);
            assert_eq!(rep.per_part_top.len(), expected_parts);
            assert_eq!(
                rep.matches[0].char, "富",
                "preset {} should rank the matching compound #1",
                preset.as_str()
            );
            assert_eq!(rep.matches[0].part_scores.len(), expected_parts);
        }
    }
}
