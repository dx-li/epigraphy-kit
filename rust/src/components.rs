//! Topological ink-component inspection and Voronoi halo-preserving surgical isolation.
//!
//! When archaic Chinese seal or bronze characters have *nested or interlocking* structure
//! (for example, an inner radical tucked inside an enclosing arch or surround), simple
//! horizontal Y-band slicing chops connected strokes in half.
//!
//! This module provides two complementary workflows via `epigraphy-rs components`:
//!
//! 1. **Inspect mode (default):** extracts dark ink (via auto-Otsu or an explicit threshold,
//!    with optional `min(R,G,B)` vermilion ink support), applies optional horizontal/vertical
//!    bridge cuts (`--cut-line`), labels 8-connected components (`>= --min-area`), and emits
//!    both a structured JSON summary (`--json-out`) and a color-coded component map PNG with
//!    `C1`, `C2`, ... labels (`--map-out`).
//! 2. **Surgical isolation mode (`--keep` or `--erase`):** computes exact linear-time 2D
//!    squared Euclidean distance transforms (Meijster et al., 2000) to the kept and erased
//!    component sets, replacing only pixels closer to an erased component within
//!    `--halo-radius` with the border-median background RGB. This cleanly wipes unwanted
//!    strokes and their anti-aliased halos while preserving 100% of the kept component's
//!    original grayscale/color ink and natural stroke edges, then writes a tightly padded
//!    crop (`--pad`) to `--iso-out`.

use crate::preprocess::{
    apply_dog_depool, close_binary_box, drop_border_touching_components, gaussian_blur_f32,
    load_image_path, median_f32, percentile_f32, BinaryMask, GrayImageF32, PreprocessConfig,
};
pub use crate::preprocess::otsu_threshold_u8;
use crate::sheet::draw_ascii_text;
use anyhow::{anyhow, bail, Context, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};
use std::path::Path;

/// Orientation of a pre-labeling bridge cut line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutOrientation {
    Horizontal,
    Vertical,
}

/// Optional horizontal or vertical bridge cut applied to the binary ink mask before labeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutLine {
    pub orientation: CutOrientation,
    /// Fixed coordinate: row `y` for horizontal cuts, column `x` for vertical cuts.
    pub pos: usize,
    /// Inclusive start coordinate along the orthogonal axis.
    pub start: usize,
    /// Inclusive end coordinate along the orthogonal axis.
    pub end: usize,
    /// Line thickness in pixels (default `1`, centered at `pos`).
    pub thickness: usize,
}

impl CutLine {
    /// Parse a cut-line specification.
    ///
    /// Accepted formats:
    /// - `h:<y>:<x0>:<x1>` (or `h:<y>:<x0>:<x1>:<thickness>`) — horizontal cut at row `y`
    /// - `v:<x>:<y0>:<y1>` (or `v:<x>:<y0>:<y1>:<thickness>`) — vertical cut at column `x`
    /// - `<y>:<x0>:<x1>` — shorthand horizontal cut at row `y`
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        let parts: Vec<&str> = trimmed.split(':').collect();
        if parts.len() < 3 || parts.len() > 5 {
            bail!(
                "invalid --cut-line `{spec}`: expected `h:y:x0:x1`, `v:x:y0:y1`, or `y:x0:x1` (optional `:thickness`)"
            );
        }

        let (orientation, num_parts) = match parts[0].to_ascii_lowercase().as_str() {
            "h" | "horiz" | "horizontal" => (CutOrientation::Horizontal, &parts[1..]),
            "v" | "vert" | "vertical" => (CutOrientation::Vertical, &parts[1..]),
            _ => {
                if parts.len() != 3 {
                    bail!(
                        "invalid --cut-line `{spec}`: prefix must be `h` or `v` (or 3-part shorthand `y:x0:x1`)"
                    );
                }
                (CutOrientation::Horizontal, &parts[..])
            }
        };

        if num_parts.len() < 3 || num_parts.len() > 4 {
            bail!(
                "invalid --cut-line `{spec}`: expected 3 numeric coordinates (plus optional thickness)"
            );
        }

        let pos: usize = num_parts[0]
            .trim()
            .parse()
            .with_context(|| format!("invalid position in --cut-line `{spec}`"))?;
        let a: usize = num_parts[1]
            .trim()
            .parse()
            .with_context(|| format!("invalid start coordinate in --cut-line `{spec}`"))?;
        let b: usize = num_parts[2]
            .trim()
            .parse()
            .with_context(|| format!("invalid end coordinate in --cut-line `{spec}`"))?;
        let thickness: usize = if num_parts.len() == 4 {
            let t: usize = num_parts[3]
                .trim()
                .parse()
                .with_context(|| format!("invalid thickness in --cut-line `{spec}`"))?;
            if t == 0 {
                bail!("invalid --cut-line `{spec}`: thickness must be >= 1");
            }
            t
        } else {
            1
        };

        Ok(Self {
            orientation,
            pos,
            start: a.min(b),
            end: a.max(b),
            thickness,
        })
    }

    /// Canonical string representation for JSON reports.
    pub fn format_spec(&self) -> String {
        let prefix = match self.orientation {
            CutOrientation::Horizontal => 'h',
            CutOrientation::Vertical => 'v',
        };
        if self.thickness <= 1 {
            format!("{prefix}:{}:{}:{}", self.pos, self.start, self.end)
        } else {
            format!(
                "{prefix}:{}:{}:{}:{}",
                self.pos, self.start, self.end, self.thickness
            )
        }
    }
}

/// Region-of-interest selector (`--keep-box x0,y0,x1,y1`) for automatic sub-glyph component selection.
///
/// Automatically interprets coordinates in `[0.0, 1.0]` as normalized fractions of `(width, height)`
/// and coordinates with `x1 > 1.0 || y1 > 1.0` as absolute pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub normalized: bool,
}

impl KeepBox {
    /// Parse `x0,y0,x1,y1` (comma-, colon-, or whitespace-separated) into a [`KeepBox`].
    ///
    /// If all four coordinates lie in `[0.0, 1.0]` (and `x1 <= 1.0 && y1 <= 1.0`), interprets them
    /// as normalized fractions of `(width, height)`; otherwise interprets them as pixel coordinates.
    pub fn parse(spec: &str) -> Result<Self> {
        let parts: Vec<&str> = spec
            .split(|c: char| c == ',' || c == ':' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() != 4 {
            bail!(
                "invalid --keep-box `{spec}`: expected 4 numbers `x0,y0,x1,y1` (normalized 0..1 or pixels)"
            );
        }
        let x0: f64 = parts[0]
            .parse()
            .with_context(|| format!("invalid x0 in --keep-box `{spec}`"))?;
        let y0: f64 = parts[1]
            .parse()
            .with_context(|| format!("invalid y0 in --keep-box `{spec}`"))?;
        let x1: f64 = parts[2]
            .parse()
            .with_context(|| format!("invalid x1 in --keep-box `{spec}`"))?;
        let y1: f64 = parts[3]
            .parse()
            .with_context(|| format!("invalid y1 in --keep-box `{spec}`"))?;

        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            bail!("invalid --keep-box `{spec}`: coordinates must be finite");
        }
        if x0 < 0.0 || y0 < 0.0 || x1 <= x0 || y1 <= y0 {
            bail!(
                "invalid --keep-box `{spec}`: requires 0 <= x0 < x1 and 0 <= y0 < y1"
            );
        }

        let normalized = x0 <= 1.0 && y0 <= 1.0 && x1 <= 1.0 && y1 <= 1.0;
        Ok(Self {
            x0,
            y0,
            x1,
            y1,
            normalized,
        })
    }

    /// Resolve this box to pixel coordinates `[x0, y0, x1, y1]` for an image of size `(width, height)`.
    pub fn to_pixel_rect(&self, width: usize, height: usize) -> [f64; 4] {
        if self.normalized {
            let wf = width as f64;
            let hf = height as f64;
            [self.x0 * wf, self.y0 * hf, self.x1 * wf, self.y1 * hf]
        } else {
            [self.x0, self.y0, self.x1, self.y1]
        }
    }

    /// Return true if `comp` matches this box: either its centroid lies inside `[x0, x1] x [y0, y1]`
    /// OR its bounding box overlaps this box by at least `50%` of the component's bounding-box area.
    pub fn matches_component(&self, comp: &ComponentInfo, width: usize, height: usize) -> bool {
        let [bx0, by0, bx1, by1] = self.to_pixel_rect(width, height);
        let [cx, cy] = comp.centroid;
        if cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1 {
            return true;
        }
        let cx0 = comp.bbox[0] as f64;
        let cy0 = comp.bbox[1] as f64;
        let cx1 = comp.bbox[2] as f64;
        let cy1 = comp.bbox[3] as f64;
        let comp_area = (cx1 - cx0).max(0.0) * (cy1 - cy0).max(0.0);
        if comp_area <= 0.0 {
            return false;
        }
        let ox0 = cx0.max(bx0);
        let oy0 = cy0.max(by0);
        let ox1 = cx1.min(bx1);
        let oy1 = cy1.min(by1);
        let overlap = (ox1 - ox0).max(0.0) * (oy1 - oy0).max(0.0);
        overlap >= 0.5 * comp_area
    }

    /// Canonical string representation for JSON reports.
    pub fn format_spec(&self) -> String {
        if self.normalized {
            format!("{:.4},{:.4},{:.4},{:.4}", self.x0, self.y0, self.x1, self.y1)
        } else {
            format!("{},{},{},{}", self.x0, self.y0, self.x1, self.y1)
        }
    }
}

/// Configuration for connected-component extraction and optional Voronoi isolation.
#[derive(Clone, Debug)]
pub struct ComponentConfig {
    /// Explicit dark-ink threshold in `0..=255` (`px < threshold` is ink). `None` uses auto thresholding.
    pub threshold: Option<u8>,
    /// Use local Gaussian/box background subtraction (`background - gray`) before thresholding
    /// (default: `true`; automatically disabled if explicit `threshold` is `Some(...)`).
    pub local_bg: bool,
    /// Apply Difference-of-Gaussians stroke ridge de-pooling before thresholding (`--dog` / `--ridge`).
    pub dog: bool,
    /// Small Gaussian sigma for DoG de-pooling (default: `1.2`).
    pub dog_sigma_small: f32,
    /// Large Gaussian sigma for DoG de-pooling (default: `12.0`).
    pub dog_sigma_large: f32,
    /// Drop 8-connected components touching the image boundary when interior ink remains `>= 15%`.
    pub drop_border_components: bool,
    /// Optional morphological closing radius (`u32`, default `0`) applied to the binary mask before
    /// connected-component labeling to heal tiny `1..2*R` px brushstroke grain gaps.
    pub close_radius: u32,
    /// Use vermilion-aware `min(R, G, B)` intensity instead of Rec. 601 grayscale luma.
    pub color_ink: bool,
    /// Minimum pixel area to keep a connected component (default: `20`).
    pub min_area: usize,
    /// Optional bridge cut lines applied to the binary mask before connected-component labeling.
    pub cut_lines: Vec<CutLine>,
    /// Optional 1-based component IDs to keep (all other components are erased unless combined with `--keep-box`).
    pub keep_ids: Option<Vec<usize>>,
    /// Optional region box(es) selecting components automatically by centroid or `>= 50%` bbox overlap.
    pub keep_boxes: Vec<KeepBox>,
    /// Optional 1-based component IDs to erase/drop (when combined with `--keep-box`, subtracted from kept set).
    pub erase_ids: Option<Vec<usize>>,
    /// Maximum Euclidean distance (in pixels) around erased strokes for Voronoi halo fill (default: `45.0`).
    pub halo_radius: f32,
    /// Crop margin padding in pixels around the kept components' union bounding box (default: `40`).
    pub pad: usize,
}

impl Default for ComponentConfig {
    fn default() -> Self {
        Self {
            threshold: None,
            local_bg: true,
            dog: false,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            drop_border_components: false,
            close_radius: 0,
            color_ink: false,
            min_area: 20,
            cut_lines: Vec::new(),
            keep_ids: None,
            keep_boxes: Vec::new(),
            erase_ids: None,
            halo_radius: 45.0,
            pad: 40,
        }
    }
}

/// Metadata for a single 8-connected ink component.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ComponentInfo {
    /// 1-based component identifier (`1` = largest component `C1`, sorted by area descending).
    pub id: usize,
    /// Number of foreground ink pixels in this component.
    pub area: usize,
    /// Half-open bounding box `[x0, y0, x1, y1]` (`width = x1 - x0`, `height = y1 - y0`).
    pub bbox: [usize; 4],
    /// Centroid `[cx, cy]` in pixel coordinates.
    pub centroid: [f64; 2],
}

/// Summary of a surgical Voronoi halo-preserving isolation pass.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct IsolationSummary {
    pub kept_ids: Vec<usize>,
    pub erased_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keep_box_selected_ids: Vec<usize>,
    pub halo_radius: f32,
    pub pad: usize,
    /// Half-open crop box `[x0, y0, x1, y1]` in original image coordinates.
    pub crop_bbox: [usize; 4],
    pub out_width: usize,
    pub out_height: usize,
    pub pixels_erased: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iso_out: Option<String>,
}

/// Serializable JSON report returned by `epigraphy-rs components`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentsReport {
    pub engine: String,
    pub image: String,
    pub width: usize,
    pub height: usize,
    pub threshold: u8,
    pub threshold_auto: bool,
    #[serde(default)]
    pub local_bg: bool,
    #[serde(default)]
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
    #[serde(default)]
    pub close_radius: u32,
    pub color_ink: bool,
    pub min_area: usize,
    pub background_rgb: [u8; 3],
    pub cut_lines: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keep_boxes: Vec<String>,
    pub component_count: usize,
    pub components: Vec<ComponentInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isolation: Option<IsolationSummary>,
}

/// Full in-memory output of [`analyze_components`], including label grid and optional rendered outputs.
#[derive(Clone, Debug)]
pub struct ComponentAnalysis {
    pub report: ComponentsReport,
    /// Per-pixel 1-based component label (`0` = background or filtered dust).
    pub labels: Vec<u32>,
    /// Optional color-coded component map with `C1`, `C2`, ... labels.
    pub map_image: Option<RgbImage>,
    /// Optional tightly cropped Voronoi-isolated image.
    pub isolated_image: Option<RgbImage>,
}

/// Parse a comma-separated list of 1-based component IDs (e.g. `"2,5"` or `"3"`).
pub fn parse_id_list(spec: &str) -> Result<Vec<usize>> {
    let mut set = BTreeSet::new();
    for tok in spec.split(',') {
        let s = tok.trim();
        if s.is_empty() {
            continue;
        }
        // Also tolerate optional leading `C` / `c` (e.g., `C2,C5`).
        let num_str = s.strip_prefix('C').or_else(|| s.strip_prefix('c')).unwrap_or(s);
        let id: usize = num_str
            .parse()
            .with_context(|| format!("invalid component ID `{s}` in `{spec}`"))?;
        if id == 0 {
            bail!("component IDs are 1-based; got `0` in `{spec}`");
        }
        set.insert(id);
    }
    if set.is_empty() {
        bail!("component ID list `{spec}` must contain at least one 1-based ID");
    }
    Ok(set.into_iter().collect())
}

/// Compute single-channel `u8` intensity (`min(R,G,B)` for vermilion ink, or Rec. 601 luma).
pub fn compute_intensity_u8(rgb: &RgbImage, color_ink: bool) -> Vec<u8> {
    let raw = rgb.as_raw();
    let mut out = Vec::with_capacity(raw.len() / 3);
    if color_ink {
        for px in raw.chunks_exact(3) {
            out.push(px[0].min(px[1]).min(px[2]));
        }
    } else {
        for px in raw.chunks_exact(3) {
            let luma = (0.299 * (px[0] as f32) + 0.587 * (px[1] as f32) + 0.114 * (px[2] as f32))
                .round()
                .clamp(0.0, 255.0) as u8;
            out.push(luma);
        }
    }
    out
}

/// Estimate the background RGB via per-channel median over border pixels.
///
/// Prefers non-ink border pixels (`intensity >= threshold`) whenever at least 16 such pixels
/// exist, falling back to all border pixels otherwise.
pub fn estimate_border_median_rgb(
    rgb: &RgbImage,
    intensity: &[u8],
    threshold: u8,
) -> [u8; 3] {
    let (w_u32, h_u32) = rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    if w == 0 || h == 0 {
        return [255, 255, 255];
    }

    let band = (w.min(h) / 25).clamp(1, 16);
    let mut bg_r = Vec::new();
    let mut bg_g = Vec::new();
    let mut bg_b = Vec::new();
    let mut all_r = Vec::new();
    let mut all_g = Vec::new();
    let mut all_b = Vec::new();

    for y in 0..h {
        let on_y_border = y < band || y >= h.saturating_sub(band);
        for x in 0..w {
            let on_x_border = x < band || x >= w.saturating_sub(band);
            if !on_y_border && !on_x_border {
                continue;
            }
            let idx = y * w + x;
            let px = rgb.get_pixel(x as u32, y as u32).0;
            all_r.push(px[0]);
            all_g.push(px[1]);
            all_b.push(px[2]);
            if intensity[idx] >= threshold {
                bg_r.push(px[0]);
                bg_g.push(px[1]);
                bg_b.push(px[2]);
            }
        }
    }

    let median = |vals: &mut Vec<u8>| -> u8 {
        if vals.is_empty() {
            return 255;
        }
        let mid = vals.len() / 2;
        vals.select_nth_unstable(mid);
        vals[mid]
    };

    if bg_r.len() >= 16 {
        [median(&mut bg_r), median(&mut bg_g), median(&mut bg_b)]
    } else {
        [median(&mut all_r), median(&mut all_g), median(&mut all_b)]
    }
}

/// Estimate border-median RGB using a precomputed binary ink mask (`mask[idx] == 0` is background).
fn estimate_border_median_rgb_from_mask(rgb: &RgbImage, mask: &[u8]) -> [u8; 3] {
    let (w_u32, h_u32) = rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    if w == 0 || h == 0 {
        return [255, 255, 255];
    }

    let band = (w.min(h) / 25).clamp(1, 16);
    let mut bg_r = Vec::new();
    let mut bg_g = Vec::new();
    let mut bg_b = Vec::new();
    let mut all_r = Vec::new();
    let mut all_g = Vec::new();
    let mut all_b = Vec::new();

    for y in 0..h {
        let on_y_border = y < band || y >= h.saturating_sub(band);
        for x in 0..w {
            let on_x_border = x < band || x >= w.saturating_sub(band);
            if !on_y_border && !on_x_border {
                continue;
            }
            let idx = y * w + x;
            let px = rgb.get_pixel(x as u32, y as u32).0;
            all_r.push(px[0]);
            all_g.push(px[1]);
            all_b.push(px[2]);
            if mask[idx] == 0 {
                bg_r.push(px[0]);
                bg_g.push(px[1]);
                bg_b.push(px[2]);
            }
        }
    }

    let median = |vals: &mut Vec<u8>| -> u8 {
        if vals.is_empty() {
            return 255;
        }
        let mid = vals.len() / 2;
        vals.select_nth_unstable(mid);
        vals[mid]
    };

    if bg_r.len() >= 16 {
        [median(&mut bg_r), median(&mut bg_g), median(&mut bg_b)]
    } else {
        [median(&mut all_r), median(&mut all_g), median(&mut all_b)]
    }
}

/// Extract dark-ink binary mask using two-pass substrate-masked local Gaussian/box background
/// subtraction (`background - gray`), preventing curved-vessel illumination/shadow gradients
/// from merging into foreground ink components.
///
/// Returns `(binary_mask, contrast_threshold_u8, raw_diff, sigma)`.
fn extract_local_bg_mask(
    intensity: &[u8],
    w: usize,
    h: usize,
) -> (Vec<u8>, u8, Vec<f32>, f32) {
    let n = w * h;
    let lum = GrayImageF32::from_vec(w, h, intensity.iter().map(|&v| v as f32).collect());
    let sigma = (w.max(h) as f32 * 0.18).max(4.0);

    // Pass 1: coarse local background via fast O(W*H) 3-pass box Gaussian
    let bg0 = gaussian_blur_f32(&lum, sigma);
    let diff0: Vec<f32> = bg0
        .data
        .iter()
        .zip(lum.data.iter())
        .map(|(&b, &l)| b - l)
        .collect();

    // Pass 2: substrate-masked normalized convolution so thick strokes don't pull down local bg
    let p99 = percentile_f32(&diff0, 99.0);
    let bg = if p99 > 4.0 {
        let thr0 = p99 * 0.25;
        let sub_mask: Vec<f32> = diff0
            .iter()
            .map(|&d| if d < thr0 { 1.0 } else { 0.0 })
            .collect();
        let mask_mean = sub_mask.iter().copied().sum::<f32>() / (n.max(1) as f32);
        if mask_mean > 0.15 {
            let masked_lum = GrayImageF32::from_vec(
                w,
                h,
                lum.data
                    .iter()
                    .zip(sub_mask.iter())
                    .map(|(&l, &m)| l * m)
                    .collect(),
            );
            let mask_img = GrayImageF32::from_vec(w, h, sub_mask);
            let num = gaussian_blur_f32(&masked_lum, sigma);
            let den = gaussian_blur_f32(&mask_img, sigma);
            let bg_data: Vec<f32> = num
                .data
                .iter()
                .zip(den.data.iter())
                .zip(bg0.data.iter())
                .map(|((&nv, &dv), &b0)| if dv > 1e-4 { nv / dv } else { b0 })
                .collect();
            GrayImageF32::from_vec(w, h, bg_data)
        } else {
            bg0
        }
    } else {
        bg0
    };

    let diff: Vec<f32> = bg
        .data
        .iter()
        .zip(lum.data.iter())
        .map(|(&b, &l)| (b - l).max(0.0))
        .collect();

    let max_diff = diff.iter().copied().fold(0.0f32, f32::max);
    if max_diff < 12.0 {
        return (vec![0u8; n], 0, diff, sigma);
    }

    // Mild geometric illumination-contrast balancing so both multiplicative and additive shadows
    // preserve ink in darker vessel zones without shifting flat-paper behavior.
    let bg_med = median_f32(&bg.data).max(40.0);
    let flat_u8: Vec<u8> = diff
        .iter()
        .zip(bg.data.iter())
        .map(|(&d, &b)| {
            let adj = d * (bg_med / b.max(40.0)).sqrt();
            (255.0 - adj.clamp(0.0, 255.0)).round() as u8
        })
        .collect();

    let otsu_flat = otsu_threshold_u8(&flat_u8);
    let eff_flat_thr = otsu_flat.min(255 - 12);
    let diff_thr = 255u8.saturating_sub(eff_flat_thr);

    let mask: Vec<u8> = flat_u8
        .iter()
        .map(|&v| if v < eff_flat_thr { 1u8 } else { 0u8 })
        .collect();

    (mask, diff_thr, diff, sigma)
}

/// Estimate a smooth per-pixel local RGB background surface via substrate-masked normalized
/// Gaussian convolution, excluding ink and anti-aliased ink halos so erased strokes blend
/// seamlessly into curved-vessel illumination gradients.
fn compute_local_bg_rgb(
    src_rgb: &RgbImage,
    mask: &[u8],
    diff: &[f32],
    sigma: f32,
    fallback_rgb: [u8; 3],
) -> RgbImage {
    let (w_u32, h_u32) = src_rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let n = w * h;

    let mut sub_w: Vec<f32> = mask
        .iter()
        .zip(diff.iter())
        .map(|(&m, &d)| if m == 0 && d < 12.0 { 1.0 } else { 0.0 })
        .collect();
    let sub_mean = sub_w.iter().copied().sum::<f32>() / (n.max(1) as f32);
    if sub_mean < 0.05 {
        sub_w = mask.iter().map(|&m| if m == 0 { 1.0 } else { 0.0 }).collect();
    }

    let raw = src_rgb.as_raw();
    let mut r_w = Vec::with_capacity(n);
    let mut g_w = Vec::with_capacity(n);
    let mut b_w = Vec::with_capacity(n);
    for (i, px) in raw.chunks_exact(3).enumerate() {
        let wi = sub_w[i];
        r_w.push((px[0] as f32) * wi);
        g_w.push((px[1] as f32) * wi);
        b_w.push((px[2] as f32) * wi);
    }

    let den = gaussian_blur_f32(&GrayImageF32::from_vec(w, h, sub_w), sigma);
    let r_num = gaussian_blur_f32(&GrayImageF32::from_vec(w, h, r_w), sigma);
    let g_num = gaussian_blur_f32(&GrayImageF32::from_vec(w, h, g_w), sigma);
    let b_num = gaussian_blur_f32(&GrayImageF32::from_vec(w, h, b_w), sigma);

    let mut out = RgbImage::new(w_u32, h_u32);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let dv = den.data[idx];
            let px = if dv > 1e-4 {
                Rgb([
                    (r_num.data[idx] / dv).round().clamp(0.0, 255.0) as u8,
                    (g_num.data[idx] / dv).round().clamp(0.0, 255.0) as u8,
                    (b_num.data[idx] / dv).round().clamp(0.0, 255.0) as u8,
                ])
            } else {
                Rgb(fallback_rgb)
            };
            out.put_pixel(x as u32, y as u32, px);
        }
    }
    out
}

/// Apply pre-labeling bridge cut lines to a binary ink mask (`0` = background, `1` = ink).
pub fn apply_cut_lines(mask: &mut [u8], width: usize, height: usize, cut_lines: &[CutLine]) {
    if width == 0 || height == 0 {
        return;
    }
    for cut in cut_lines {
        let half = cut.thickness / 2;
        let extra = cut.thickness.saturating_sub(half);
        match cut.orientation {
            CutOrientation::Horizontal => {
                if cut.start >= width {
                    continue;
                }
                let x0 = cut.start;
                let x1 = cut.end.min(width - 1);
                let y_lo = cut.pos.saturating_sub(half);
                let y_hi = cut.pos.saturating_add(extra).min(height);
                for y in y_lo..y_hi {
                    let row = y * width;
                    for x in x0..=x1 {
                        mask[row + x] = 0;
                    }
                }
            }
            CutOrientation::Vertical => {
                if cut.start >= height {
                    continue;
                }
                let y0 = cut.start;
                let y1 = cut.end.min(height - 1);
                let x_lo = cut.pos.saturating_sub(half);
                let x_hi = cut.pos.saturating_add(extra).min(width);
                for y in y0..=y1 {
                    let row = y * width;
                    for x in x_lo..x_hi {
                        mask[row + x] = 0;
                    }
                }
            }
        }
    }
}

/// Label 8-connected components in `mask`, filtering out components with `area < min_area`,
/// and renumbering surviving components `1..=K` sorted by area descending (ties by `(y0, x0)`).
pub fn label_components_8conn(
    mask: &[u8],
    width: usize,
    height: usize,
    min_area: usize,
) -> (Vec<u32>, Vec<ComponentInfo>) {
    let n = width * height;
    let mut raw_labels = vec![0u32; n];
    let mut raw_comps: Vec<(u32, usize, [usize; 4], f64, f64)> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut next_raw: u32 = 0;

    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if mask[start] == 0 || raw_labels[start] != 0 {
                continue;
            }
            next_raw += 1;
            let lbl = next_raw;
            raw_labels[start] = lbl;
            queue.push_back(start);

            let mut area = 0usize;
            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;

            while let Some(idx) = queue.pop_front() {
                let cx = idx % width;
                let cy = idx / width;
                area += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                sum_x += cx as f64;
                sum_y += cy as f64;

                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(height - 1);
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(width - 1);
                for ny in y_lo..=y_hi {
                    let row = ny * width;
                    for nx in x_lo..=x_hi {
                        let nidx = row + nx;
                        if mask[nidx] != 0 && raw_labels[nidx] == 0 {
                            raw_labels[nidx] = lbl;
                            queue.push_back(nidx);
                        }
                    }
                }
            }

            if area >= min_area {
                raw_comps.push((
                    lbl,
                    area,
                    [min_x, min_y, max_x + 1, max_y + 1],
                    sum_x / (area as f64),
                    sum_y / (area as f64),
                ));
            }
        }
    }

    // Sort descending by area, breaking ties deterministically by (y0, x0).
    raw_comps.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.2[1].cmp(&b.2[1]))
            .then_with(|| a.2[0].cmp(&b.2[0]))
    });

    let mut remap = vec![0u32; (next_raw as usize) + 1];
    let mut components = Vec::with_capacity(raw_comps.len());
    for (idx, (raw_lbl, area, bbox, cx, cy)) in raw_comps.into_iter().enumerate() {
        let new_id = idx + 1;
        remap[raw_lbl as usize] = new_id as u32;
        components.push(ComponentInfo {
            id: new_id,
            area,
            bbox,
            centroid: [
                (cx * 100.0).round() / 100.0,
                (cy * 100.0).round() / 100.0,
            ],
        });
    }

    let mut labels = vec![0u32; n];
    for i in 0..n {
        let rl = raw_labels[i] as usize;
        if rl != 0 {
            labels[i] = remap[rl];
        }
    }

    (labels, components)
}

/// Exact linear-time `O(W * H)` 2D squared Euclidean distance transform (Meijster et al., 2000).
///
/// For each pixel `(x, y)`, returns the exact squared Euclidean distance to the nearest seed pixel
/// (`seeds[idx] != 0`). If `seeds` contains no non-zero pixels, every entry is `u64::MAX`.
pub fn exact_squared_edt(seeds: &[u8], width: usize, height: usize) -> Vec<u64> {
    let n = width * height;
    if n == 0 {
        return Vec::new();
    }
    debug_assert_eq!(seeds.len(), n);

    let inf_1d = (width + height) as i64;
    let mut g = vec![inf_1d; n];

    // Pass 1: exact 1D vertical distance per column.
    let mut has_any_seed = false;
    for x in 0..width {
        if seeds[x] != 0 {
            g[x] = 0;
            has_any_seed = true;
        }
        for y in 1..height {
            let idx = y * width + x;
            if seeds[idx] != 0 {
                g[idx] = 0;
                has_any_seed = true;
            } else {
                let prev = g[(y - 1) * width + x];
                if prev < inf_1d {
                    g[idx] = prev + 1;
                }
            }
        }
        for y in (0..height.saturating_sub(1)).rev() {
            let idx = y * width + x;
            let below = g[(y + 1) * width + x];
            if below + 1 < g[idx] {
                g[idx] = below + 1;
            }
        }
    }

    if !has_any_seed {
        return vec![u64::MAX; n];
    }

    // Pass 2: exact 1D horizontal parabolic lower envelope per row.
    let mut dt_sq = vec![u64::MAX; n];
    let mut s: Vec<i64> = Vec::with_capacity(width);
    let mut t: Vec<i64> = Vec::with_capacity(width);
    let w_i64 = width as i64;

    for y in 0..height {
        let row = y * width;
        s.clear();
        t.clear();

        for u in 0..w_i64 {
            let gu = g[row + u as usize];
            if gu >= inf_1d {
                continue;
            }
            let fu = gu * gu;
            while let Some(&si) = s.last() {
                let gi = g[row + si as usize];
                let fi = gi * gi;
                let sep = (u * u - si * si + fu - fi).div_euclid(2 * (u - si));
                let next_t = sep + 1;
                if next_t <= *t.last().unwrap() {
                    s.pop();
                    t.pop();
                } else {
                    if next_t < w_i64 {
                        s.push(u);
                        t.push(next_t);
                    }
                    break;
                }
            }
            if s.is_empty() {
                s.push(u);
                t.push(0);
            }
        }

        if s.is_empty() {
            continue;
        }
        let mut k = 0usize;
        for x in 0..w_i64 {
            while k + 1 < s.len() && t[k + 1] <= x {
                k += 1;
            }
            let si = s[k];
            let dx = x - si;
            let gi = g[row + si as usize];
            dt_sq[row + x as usize] = (dx * dx + gi * gi) as u64;
        }
    }

    dt_sq
}

/// High-contrast categorical color palette for `--map-out` component maps.
const COMPONENT_PALETTE: [[u8; 3]; 12] = [
    [214, 39, 40],   // C1: Crimson
    [31, 119, 180],  // C2: Royal Blue
    [44, 160, 44],   // C3: Emerald
    [255, 127, 14],  // C4: Vivid Orange
    [148, 103, 189], // C5: Purple
    [23, 162, 184],  // C6: Teal
    [227, 74, 159],  // C7: Magenta
    [156, 140, 24],  // C8: Olive Gold
    [63, 81, 181],   // C9: Indigo
    [230, 85, 13],   // C10: Vermilion Orange
    [0, 137, 123],   // C11: Deep Cyan-Green
    [140, 86, 75],   // C12: Umber
];

#[inline]
fn palette_color(id: usize) -> Rgb<u8> {
    let idx = id.saturating_sub(1) % COMPONENT_PALETTE.len();
    Rgb(COMPONENT_PALETTE[idx])
}

/// Render a color-coded connected-component map PNG with `C1`, `C2`, ... badges and cut-line guides.
pub fn render_component_map(
    src_rgb: &RgbImage,
    labels: &[u32],
    components: &[ComponentInfo],
    cut_lines: &[CutLine],
) -> RgbImage {
    let (w_u32, h_u32) = src_rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let mut canvas = RgbImage::new(w_u32, h_u32);

    // Base canvas: gently washed-out original image (25% original + 75% white) for spatial context,
    // with labeled ink components painted in vivid categorical palette colors.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lbl = labels[row + x] as usize;
            let px = if lbl > 0 {
                palette_color(lbl)
            } else {
                let orig = src_rgb.get_pixel(x as u32, y as u32).0;
                Rgb([
                    ((orig[0] as u16 + 3 * 250) / 4) as u8,
                    ((orig[1] as u16 + 3 * 250) / 4) as u8,
                    ((orig[2] as u16 + 3 * 250) / 4) as u8,
                ])
            };
            canvas.put_pixel(x as u32, y as u32, px);
        }
    }

    // Draw dashed magenta guides for any user-specified cut lines.
    let cut_color = Rgb([210, 30, 160]);
    for cut in cut_lines {
        match cut.orientation {
            CutOrientation::Horizontal => {
                if cut.pos < h && cut.start < w {
                    let y = cut.pos as u32;
                    let x1 = cut.end.min(w - 1);
                    for x in cut.start..=x1 {
                        if (x / 4) % 2 == 0 {
                            canvas.put_pixel(x as u32, y, cut_color);
                        }
                    }
                }
            }
            CutOrientation::Vertical => {
                if cut.pos < w && cut.start < h {
                    let x = cut.pos as u32;
                    let y1 = cut.end.min(h - 1);
                    for y in cut.start..=y1 {
                        if (y / 4) % 2 == 0 {
                            canvas.put_pixel(x, y as u32, cut_color);
                        }
                    }
                }
            }
        }
    }

    // Draw crisp light-framed `C1`, `C2`, ... badges near each component's centroid.
    let text_scale = (w.min(h) / 220).clamp(1, 3) as u32;
    let pad_px = 2u32 * text_scale;
    for comp in components {
        let color = palette_color(comp.id);

        // Subtle 1px bounding box around each component.
        let bx0 = comp.bbox[0] as u32;
        let by0 = comp.bbox[1] as u32;
        let bx1 = (comp.bbox[2].saturating_sub(1)).min(w.saturating_sub(1)) as u32;
        let by1 = (comp.bbox[3].saturating_sub(1)).min(h.saturating_sub(1)) as u32;
        for x in bx0..=bx1 {
            if x % 3 != 2 {
                canvas.put_pixel(x, by0, color);
                canvas.put_pixel(x, by1, color);
            }
        }
        for y in by0..=by1 {
            if y % 3 != 2 {
                canvas.put_pixel(bx0, y, color);
                canvas.put_pixel(bx1, y, color);
            }
        }

        let tag = format!("C{}", comp.id);
        let text_w = (tag.len() as u32) * 6 * text_scale - text_scale;
        let text_h = 7 * text_scale;
        let box_w = text_w + 2 * pad_px + 2;
        let box_h = text_h + 2 * pad_px + 2;

        let cx = comp.centroid[0].round().max(0.0) as u32;
        let cy = comp.centroid[1].round().max(0.0) as u32;
        let max_lx = w_u32.saturating_sub(box_w);
        let max_ly = h_u32.saturating_sub(box_h);
        let lx = cx.saturating_sub(box_w / 2).min(max_lx);
        let ly = cy.saturating_sub(box_h / 2).min(max_ly);

        for y in ly..(ly + box_h).min(h_u32) {
            for x in lx..(lx + box_w).min(w_u32) {
                let is_border =
                    x == lx || y == ly || x + 1 == lx + box_w || y + 1 == ly + box_h;
                let fill = if is_border {
                    color
                } else {
                    Rgb([255, 255, 252])
                };
                canvas.put_pixel(x, y, fill);
            }
        }
        draw_ascii_text(
            &mut canvas,
            lx + 1 + pad_px,
            ly + 1 + pad_px,
            &tag,
            color,
            text_scale,
        );
    }

    canvas
}

/// Select 1-based component IDs matching any [`KeepBox`] (centroid inside box OR bbox overlap >= 50%).
pub fn select_components_by_boxes(
    components: &[ComponentInfo],
    keep_boxes: &[KeepBox],
    width: usize,
    height: usize,
) -> Vec<usize> {
    if keep_boxes.is_empty() {
        return Vec::new();
    }
    let mut selected = BTreeSet::new();
    for comp in components {
        if keep_boxes
            .iter()
            .any(|kb| kb.matches_component(comp, width, height))
        {
            selected.insert(comp.id);
        }
    }
    selected.into_iter().collect()
}

struct ResolvedIsolationSets {
    kept_ids: Vec<usize>,
    erased_ids: Vec<usize>,
    box_selected_ids: Vec<usize>,
}

/// Resolve `--keep`, `--keep-box`, and `--erase`/`--drop` into disjoint sorted kept/erased IDs.
fn resolve_isolation_sets(
    components: &[ComponentInfo],
    keep_ids: Option<&[usize]>,
    keep_boxes: &[KeepBox],
    erase_ids: Option<&[usize]>,
    width: usize,
    height: usize,
) -> Result<Option<ResolvedIsolationSets>> {
    let has_boxes = !keep_boxes.is_empty();
    if !has_boxes && keep_ids.is_some() && erase_ids.is_some() {
        bail!("--keep and --erase are mutually exclusive unless combined with --keep-box");
    }
    let total = components.len();
    if keep_ids.is_none() && erase_ids.is_none() && !has_boxes {
        return Ok(None);
    }
    if total == 0 {
        bail!("cannot isolate components: no components >= min_area were detected");
    }

    let validate = |ids: &[usize], flag: &str| -> Result<BTreeSet<usize>> {
        let mut set = BTreeSet::new();
        for &id in ids {
            if id == 0 || id > total {
                bail!(
                    "invalid component ID {id} in {flag}: valid component IDs are 1..={total}"
                );
            }
            set.insert(id);
        }
        if set.is_empty() {
            bail!("{flag} must specify at least one component ID");
        }
        Ok(set)
    };

    if has_boxes {
        let box_selected = select_components_by_boxes(components, keep_boxes, width, height);
        let mut kept_set: BTreeSet<usize> = box_selected.iter().copied().collect();
        if let Some(k) = keep_ids {
            kept_set.extend(validate(k, "--keep")?);
        }
        if let Some(e) = erase_ids {
            let drop_set = validate(e, "--erase/--drop")?;
            for id in drop_set {
                kept_set.remove(&id);
            }
        }
        if kept_set.is_empty() {
            bail!(
                "--keep-box selected {:?} (after combining with --keep/--drop, no components remained)",
                box_selected
            );
        }
        let erased_set: BTreeSet<usize> = (1..=total).filter(|id| !kept_set.contains(id)).collect();
        return Ok(Some(ResolvedIsolationSets {
            kept_ids: kept_set.into_iter().collect(),
            erased_ids: erased_set.into_iter().collect(),
            box_selected_ids: box_selected,
        }));
    }

    let (kept_set, erased_set) = if let Some(k) = keep_ids {
        let ks = validate(k, "--keep")?;
        let es: BTreeSet<usize> = (1..=total).filter(|id| !ks.contains(id)).collect();
        (ks, es)
    } else if let Some(e) = erase_ids {
        let es = validate(e, "--erase")?;
        let ks: BTreeSet<usize> = (1..=total).filter(|id| !es.contains(id)).collect();
        if ks.is_empty() {
            bail!("--erase removed every detected component; at least one component must remain");
        }
        (ks, es)
    } else {
        unreachable!()
    };

    Ok(Some(ResolvedIsolationSets {
        kept_ids: kept_set.into_iter().collect(),
        erased_ids: erased_set.into_iter().collect(),
        box_selected_ids: Vec::new(),
    }))
}

/// Run Voronoi halo-preserving surgical isolation on `src_rgb`.
///
/// Pixels strictly closer (in exact Euclidean distance) to the erased component mask than to the
/// kept component mask, and within `halo_radius` pixels of the erased mask, are replaced with
/// `background_rgb`. All other pixels — including 100% of the kept component's grayscale/color
/// strokes and their natural anti-aliased edges — remain untouched.
#[allow(clippy::too_many_arguments)]
pub fn voronoi_isolate(
    src_rgb: &RgbImage,
    labels: &[u32],
    components: &[ComponentInfo],
    kept_ids: &[usize],
    erased_ids: &[usize],
    background_rgb: [u8; 3],
    halo_radius: f32,
    pad: usize,
) -> Result<(RgbImage, IsolationSummary)> {
    voronoi_isolate_with_local_bg(
        src_rgb,
        labels,
        components,
        kept_ids,
        erased_ids,
        background_rgb,
        None,
        halo_radius,
        pad,
    )
}

/// Run Voronoi halo-preserving surgical isolation on `src_rgb`, optionally filling erased
/// strokes with a per-pixel local RGB background surface instead of a uniform border median.
#[allow(clippy::too_many_arguments)]
pub fn voronoi_isolate_with_local_bg(
    src_rgb: &RgbImage,
    labels: &[u32],
    components: &[ComponentInfo],
    kept_ids: &[usize],
    erased_ids: &[usize],
    background_rgb: [u8; 3],
    local_bg_rgb: Option<&RgbImage>,
    halo_radius: f32,
    pad: usize,
) -> Result<(RgbImage, IsolationSummary)> {
    if kept_ids.is_empty() {
        bail!("cannot isolate: kept_ids is empty");
    }
    if !halo_radius.is_finite() || halo_radius < 0.0 {
        bail!("--halo-radius must be a finite non-negative number, got {halo_radius}");
    }

    let (w_u32, h_u32) = src_rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let n = w * h;

    let mut is_kept = vec![false; components.len() + 1];
    let mut is_erased = vec![false; components.len() + 1];
    for &id in kept_ids {
        if id == 0 || id > components.len() {
            return Err(anyhow!("kept component ID {id} out of range 1..={}", components.len()));
        }
        is_kept[id] = true;
    }
    for &id in erased_ids {
        if id == 0 || id > components.len() {
            return Err(anyhow!("erased component ID {id} out of range 1..={}", components.len()));
        }
        is_erased[id] = true;
    }

    // Union bounding box of all kept components, expanded by `pad` and clamped to image bounds.
    let mut ux0 = w;
    let mut uy0 = h;
    let mut ux1 = 0usize;
    let mut uy1 = 0usize;
    for &id in kept_ids {
        let bb = components[id - 1].bbox;
        ux0 = ux0.min(bb[0]);
        uy0 = uy0.min(bb[1]);
        ux1 = ux1.max(bb[2]);
        uy1 = uy1.max(bb[3]);
    }
    let cx0 = ux0.saturating_sub(pad);
    let cy0 = uy0.saturating_sub(pad);
    let cx1 = (ux1.saturating_add(pad)).min(w);
    let cy1 = (uy1.saturating_add(pad)).min(h);
    let cw = cx1.saturating_sub(cx0).max(1);
    let ch = cy1.saturating_sub(cy0).max(1);

    let mut kept_mask = vec![0u8; n];
    let mut erased_mask = vec![0u8; n];
    for i in 0..n {
        let lbl = labels[i] as usize;
        if lbl != 0 {
            if is_kept[lbl] {
                kept_mask[i] = 1;
            } else if is_erased[lbl] {
                erased_mask[i] = 1;
            }
        }
    }

    let dist_keep_sq = exact_squared_edt(&kept_mask, w, h);
    let dist_erase_sq = exact_squared_edt(&erased_mask, w, h);
    let halo_sq_f64 = (halo_radius as f64) * (halo_radius as f64);
    let halo_sq = if halo_sq_f64 >= (u64::MAX as f64) {
        u64::MAX
    } else {
        halo_sq_f64.floor() as u64
    };

    let bg_px = Rgb(background_rgb);
    let mut out = RgbImage::new(cw as u32, ch as u32);
    let mut pixels_erased = 0usize;

    for dy in 0..ch {
        let sy = cy0 + dy;
        let row = sy * w;
        for dx in 0..cw {
            let sx = cx0 + dx;
            let idx = row + sx;
            let de = dist_erase_sq[idx];
            let dk = dist_keep_sq[idx];
            if de != u64::MAX && de <= halo_sq && de < dk {
                let fill = match local_bg_rgb {
                    Some(lbg) => *lbg.get_pixel(sx as u32, sy as u32),
                    None => bg_px,
                };
                out.put_pixel(dx as u32, dy as u32, fill);
                pixels_erased += 1;
            } else {
                out.put_pixel(dx as u32, dy as u32, *src_rgb.get_pixel(sx as u32, sy as u32));
            }
        }
    }

    let summary = IsolationSummary {
        kept_ids: kept_ids.to_vec(),
        erased_ids: erased_ids.to_vec(),
        keep_box_selected_ids: Vec::new(),
        halo_radius,
        pad,
        crop_bbox: [cx0, cy0, cx1, cy1],
        out_width: cw,
        out_height: ch,
        pixels_erased,
        iso_out: None,
    };

    Ok((out, summary))
}

/// Analyze connected ink components in an in-memory `RgbImage` and optionally render the
/// component map and Voronoi-isolated crop.
pub fn analyze_components_rgb(
    src_rgb: &RgbImage,
    image_label: &str,
    cfg: &ComponentConfig,
    render_map: bool,
) -> Result<ComponentAnalysis> {
    let (w_u32, h_u32) = src_rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    if w == 0 || h == 0 {
        bail!("input image has zero dimensions");
    }

    let pre_cfg = PreprocessConfig {
        dog: cfg.dog,
        dog_sigma_small: cfg.dog_sigma_small,
        dog_sigma_large: cfg.dog_sigma_large,
        drop_border_components: cfg.drop_border_components,
        ..Default::default()
    };
    pre_cfg.validate()?;

    let intensity = compute_intensity_u8(src_rgb, cfg.color_ink);
    let use_local_bg = cfg.local_bg && cfg.threshold.is_none();

    let (mut mask, threshold, threshold_auto, background_rgb, local_bg_meta) = if cfg.dog {
        let lum = GrayImageF32::from_vec(w, h, intensity.iter().map(|&v| v as f32).collect());
        let dog_lum = apply_dog_depool(&lum, cfg.dog_sigma_small, cfg.dog_sigma_large);
        let dog_u8: Vec<u8> = dog_lum
            .data
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        let (thr, auto) = match cfg.threshold {
            Some(t) => (t, false),
            None => {
                let diff: Vec<f32> = dog_lum.data.iter().map(|&v| (255.0 - v).max(0.0)).collect();
                let p99 = percentile_f32(&diff, 99.0);
                let ridge_cap = (255.0 - (p99 * 0.30).max(12.0))
                    .round()
                    .clamp(0.0, 243.0) as u8;
                (otsu_threshold_u8(&dog_u8).min(ridge_cap), true)
            }
        };
        let m: Vec<u8> = dog_u8
            .iter()
            .map(|&v| if v < thr { 1u8 } else { 0u8 })
            .collect();
        let bg_rgb = estimate_border_median_rgb_from_mask(src_rgb, &m);
        let meta = if use_local_bg {
            let diff: Vec<f32> = dog_lum.data.iter().map(|&v| (255.0 - v).max(0.0)).collect();
            let sigma = (w.max(h) as f32 * 0.18).max(4.0);
            Some((diff, sigma))
        } else {
            None
        };
        (m, thr, auto, bg_rgb, meta)
    } else if use_local_bg {
        let (m, diff_thr, diff, sigma) = extract_local_bg_mask(&intensity, w, h);
        let bg_rgb = estimate_border_median_rgb_from_mask(src_rgb, &m);
        (m, diff_thr, true, bg_rgb, Some((diff, sigma)))
    } else {
        let (thr, auto) = match cfg.threshold {
            Some(t) => (t, false),
            None => (otsu_threshold_u8(&intensity), true),
        };
        let bg_rgb = estimate_border_median_rgb(src_rgb, &intensity, thr);
        let m: Vec<u8> = intensity
            .iter()
            .map(|&v| if v < thr { 1u8 } else { 0u8 })
            .collect();
        (m, thr, auto, bg_rgb, None)
    };

    let raw_mask_for_bg = if local_bg_meta.is_some()
        && (cfg.keep_ids.is_some() || cfg.erase_ids.is_some() || !cfg.keep_boxes.is_empty())
    {
        Some(mask.clone())
    } else {
        None
    };

    if cfg.drop_border_components {
        let bm = BinaryMask::from_vec(w, h, mask);
        mask = drop_border_touching_components(&bm).data;
    }

    if cfg.close_radius > 0 {
        let bm = BinaryMask::from_vec(w, h, mask);
        mask = close_binary_box(&bm, cfg.close_radius as usize).data;
    }

    apply_cut_lines(&mut mask, w, h, &cfg.cut_lines);

    let (labels, components) = label_components_8conn(&mask, w, h, cfg.min_area);

    let map_image = if render_map {
        Some(render_component_map(
            src_rgb,
            &labels,
            &components,
            &cfg.cut_lines,
        ))
    } else {
        None
    };

    let (isolated_image, isolation) = match resolve_isolation_sets(
        &components,
        cfg.keep_ids.as_deref(),
        &cfg.keep_boxes,
        cfg.erase_ids.as_deref(),
        w,
        h,
    )? {
        Some(ResolvedIsolationSets {
            kept_ids,
            erased_ids,
            box_selected_ids,
        }) => {
            let local_bg_surface = match (&local_bg_meta, &raw_mask_for_bg) {
                (Some((diff, sigma)), Some(rmask)) => Some(compute_local_bg_rgb(
                    src_rgb,
                    rmask,
                    diff,
                    *sigma,
                    background_rgb,
                )),
                _ => None,
            };
            let (iso_img, mut summary) = voronoi_isolate_with_local_bg(
                src_rgb,
                &labels,
                &components,
                &kept_ids,
                &erased_ids,
                background_rgb,
                local_bg_surface.as_ref(),
                cfg.halo_radius,
                cfg.pad,
            )?;
            summary.keep_box_selected_ids = box_selected_ids;
            (Some(iso_img), Some(summary))
        }
        None => (None, None),
    };

    let report = ComponentsReport {
        engine: "rust".to_string(),
        image: image_label.to_string(),
        width: w,
        height: h,
        threshold,
        threshold_auto,
        local_bg: use_local_bg,
        dog: cfg.dog,
        drop_border_components: cfg.drop_border_components,
        close_radius: cfg.close_radius,
        color_ink: cfg.color_ink,
        min_area: cfg.min_area,
        background_rgb,
        cut_lines: cfg.cut_lines.iter().map(CutLine::format_spec).collect(),
        keep_boxes: cfg.keep_boxes.iter().map(KeepBox::format_spec).collect(),
        component_count: components.len(),
        components,
        isolation,
    };

    Ok(ComponentAnalysis {
        report,
        labels,
        map_image,
        isolated_image,
    })
}

/// Load an image from disk, run component analysis, and save optional `--map-out` and `--iso-out` PNGs.
pub fn run_components_pipeline(
    image_path: &Path,
    cfg: &ComponentConfig,
    map_out: Option<&Path>,
    iso_out: Option<&Path>,
) -> Result<ComponentsReport> {
    if iso_out.is_some()
        && cfg.keep_ids.is_none()
        && cfg.erase_ids.is_none()
        && cfg.keep_boxes.is_empty()
    {
        bail!("--iso-out requires --keep <IDS>, --keep-box <x0,y0,x1,y1>, or --erase <IDS>");
    }

    let dyn_img = load_image_path(image_path)?;
    let rgb = dyn_img.to_rgb8();
    let label = image_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image");

    let mut analysis = analyze_components_rgb(&rgb, label, cfg, map_out.is_some())?;

    if let (Some(mp), Some(map_img)) = (map_out, analysis.map_image.as_ref()) {
        if let Some(parent) = mp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        map_img
            .save(mp)
            .with_context(|| format!("failed to save component map PNG: {}", mp.display()))?;
    }

    if let (Some(ip), Some(iso_img)) = (iso_out, analysis.isolated_image.as_ref()) {
        if let Some(parent) = ip.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        iso_img
            .save(ip)
            .with_context(|| format!("failed to save isolated PNG: {}", ip.display()))?;
        if let Some(iso_summary) = analysis.report.isolation.as_mut() {
            iso_summary.iso_out = Some(ip.display().to_string());
        }
    }

    Ok(analysis.report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic nested/interlocking archaic glyph:
    /// - Warm paper background `[238, 232, 220]`
    /// - C1 (largest): U-shaped outer arch enclosing the center (`x in 30..150, y in 65..175`)
    /// - C2 (inner detached shape tucked *inside* the arch): vertical cross/radical (`x in 72..108, y in 95..155`)
    /// - C3: upper horizontal bar 1 (`x in 45..135, y in 22..32`)
    /// - C4: upper horizontal bar 2 (`x in 55..125, y in 42..50`)
    /// - Optional soft gray halo around both the arch and inner radical (to verify Voronoi preservation)
    /// - Optional 4px dust speck below `min_area`
    /// - Optional vertical bridge joining the outer arch top to the inner radical
    fn make_nested_arch_glyph(with_halo: bool, with_bridge: bool, with_dust: bool) -> RgbImage {
        let w = 180u32;
        let h = 200u32;
        let bg = Rgb([238, 232, 220]);
        let ink = Rgb([22, 20, 18]);
        let halo = Rgb([155, 150, 142]); // lighter than Otsu threshold (~130) so it's a fuzzy edge halo
        let mut img = RgbImage::from_pixel(w, h, bg);

        let draw_rect = |img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, col: Rgb<u8>| {
            for y in y0..y1 {
                for x in x0..x1 {
                    img.put_pixel(x, y, col);
                }
            }
        };

        // Optional soft halo painted underneath strokes first
        if with_halo {
            // Arch halo (3px border around arch)
            draw_rect(&mut img, 27, 62, 153, 81, halo);
            draw_rect(&mut img, 27, 62, 46, 178, halo);
            draw_rect(&mut img, 134, 62, 153, 178, halo);
            // Inner radical halo (3px border around inner cross)
            draw_rect(&mut img, 83, 92, 97, 158, halo);
            draw_rect(&mut img, 69, 117, 111, 133, halo);
        }

        // Top bar 1 (90 x 10 = 900 px)
        draw_rect(&mut img, 45, 22, 135, 32, ink);
        // Top bar 2 (70 x 8 = 560 px)
        draw_rect(&mut img, 55, 42, 125, 50, ink);

        // Outer arch (top crossbar + left/right legs)
        draw_rect(&mut img, 30, 65, 150, 78, ink);
        draw_rect(&mut img, 30, 78, 43, 175, ink);
        draw_rect(&mut img, 137, 78, 150, 175, ink);

        // Detached inner radical (cross tucked inside the arch)
        draw_rect(&mut img, 86, 95, 94, 155, ink);
        draw_rect(&mut img, 72, 120, 108, 130, ink);

        // Optional accidental ink bridge connecting arch top (y=78) to inner radical top (y=95)
        if with_bridge {
            draw_rect(&mut img, 88, 78, 92, 95, ink);
        }

        // Optional tiny 2x2 dust speck (area=4 < min_area=20)
        if with_dust {
            draw_rect(&mut img, 12, 12, 14, 14, ink);
        }

        img
    }

    #[test]
    fn test_cut_line_parsing() {
        let h1 = CutLine::parse("h:475:0:760").unwrap();
        assert_eq!(h1.orientation, CutOrientation::Horizontal);
        assert_eq!((h1.pos, h1.start, h1.end, h1.thickness), (475, 0, 760, 1));
        assert_eq!(h1.format_spec(), "h:475:0:760");

        let v1 = CutLine::parse("V:600:400:100:3").unwrap();
        assert_eq!(v1.orientation, CutOrientation::Vertical);
        assert_eq!((v1.pos, v1.start, v1.end, v1.thickness), (600, 100, 400, 3));
        assert_eq!(v1.format_spec(), "v:600:100:400:3");

        let shorthand = CutLine::parse("86:60:120").unwrap();
        assert_eq!(shorthand.orientation, CutOrientation::Horizontal);
        assert_eq!(
            (shorthand.pos, shorthand.start, shorthand.end, shorthand.thickness),
            (86, 60, 120, 1)
        );

        assert!(CutLine::parse("x:10:0:50").is_err());
        assert!(CutLine::parse("h:10:0:50:0").is_err());
        assert!(CutLine::parse("10:20").is_err());
    }

    #[test]
    fn test_parse_id_list() {
        assert_eq!(parse_id_list("5, 2, 5, C1").unwrap(), vec![1, 2, 5]);
        assert!(parse_id_list("0,1").is_err());
        assert!(parse_id_list("").is_err());
        assert!(parse_id_list("abc").is_err());
    }

    #[test]
    fn test_exact_squared_edt_matches_bruteforce() {
        let w = 23usize;
        let h = 19usize;
        let mut seeds = vec![0u8; w * h];
        let pts = [(2, 3), (17, 1), (11, 9), (0, 18), (22, 17), (10, 10), (11, 10)];
        for &(x, y) in &pts {
            seeds[y * w + x] = 1;
        }

        let got = exact_squared_edt(&seeds, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = u64::MAX;
                for &(sx, sy) in &pts {
                    let dx = (x as i64) - (sx as i64);
                    let dy = (y as i64) - (sy as i64);
                    best = best.min((dx * dx + dy * dy) as u64);
                }
                assert_eq!(
                    got[y * w + x],
                    best,
                    "EDT mismatch at ({x}, {y}): got {}, expected {best}",
                    got[y * w + x]
                );
            }
        }

        // Empty seed mask -> u64::MAX everywhere
        let empty = vec![0u8; w * h];
        let got_empty = exact_squared_edt(&empty, w, h);
        assert!(got_empty.iter().all(|&d| d == u64::MAX));
    }

    #[test]
    fn test_nested_arch_inspect_bridge_cut_and_voronoi_isolation() {
        // 1. Clean nested arch + detached inner radical + 2 top bars + dust speck
        let img = make_nested_arch_glyph(true, false, true);
        let cfg = ComponentConfig::default();
        let analysis = analyze_components_rgb(&img, "nested.png", &cfg, true).unwrap();
        let rep = &analysis.report;

        assert_eq!(rep.width, 180);
        assert_eq!(rep.height, 200);
        assert!(rep.threshold_auto);
        assert_eq!(rep.background_rgb, [238, 232, 220]);
        assert_eq!(rep.component_count, 4, "dust speck must be filtered out");

        // Components sorted by area descending:
        // C1 = outer arch, C2 = top bar 1 (900), C3 = inner cross (760), C4 = top bar 2 (560)
        assert_eq!(rep.components[0].id, 1);
        assert_eq!(rep.components[0].bbox, [30, 65, 150, 175]);
        assert_eq!(rep.components[1].bbox, [45, 22, 135, 32]);
        assert_eq!(rep.components[2].bbox, [72, 95, 108, 155]);
        assert_eq!(rep.components[3].bbox, [55, 42, 125, 50]);
        for i in 1..rep.components.len() {
            assert!(rep.components[i - 1].area >= rep.components[i].area);
        }

        // Component map rendered cleanly with same dimensions and distinct component colors
        let map_img = analysis.map_image.as_ref().unwrap();
        assert_eq!(map_img.dimensions(), (180, 200));
        // A pixel on C1's left leg (35, 120) should be palette color 1 (crimson)
        assert_eq!(*map_img.get_pixel(35, 120), Rgb(COMPONENT_PALETTE[0]));
        // A pixel on C3's inner vertical stem near bottom (90, 150) should be palette color 3 (emerald)
        assert_eq!(*map_img.get_pixel(90, 150), Rgb(COMPONENT_PALETTE[2]));

        // 2. Bridge cutting: with a vertical ink bridge connecting C1 and C3, they merge (3 components),
        //    and a horizontal --cut-line splits them back into 4 components!
        let bridged = make_nested_arch_glyph(false, true, false);
        let merged = analyze_components_rgb(&bridged, "bridged.png", &cfg, false).unwrap();
        assert_eq!(merged.report.component_count, 3);

        let cut_cfg = ComponentConfig {
            cut_lines: vec![CutLine::parse("h:86:60:120").unwrap()],
            ..Default::default()
        };
        let split = analyze_components_rgb(&bridged, "bridged.png", &cut_cfg, false).unwrap();
        assert_eq!(split.report.component_count, 4);
        assert_eq!(split.report.cut_lines, vec!["h:86:60:120".to_string()]);

        // 3. Voronoi halo-preserving isolation: keep ONLY C3 (inner cross) with pad=25, halo_radius=45.
        let iso_cfg = ComponentConfig {
            keep_ids: Some(vec![3]),
            halo_radius: 45.0,
            pad: 25,
            ..Default::default()
        };
        let iso_res = analyze_components_rgb(&img, "nested.png", &iso_cfg, false).unwrap();
        let iso_img = iso_res.isolated_image.as_ref().unwrap();
        let iso_sum = iso_res.report.isolation.as_ref().unwrap();

        assert_eq!(iso_sum.kept_ids, vec![3]);
        assert_eq!(iso_sum.erased_ids, vec![1, 2, 4]);
        // Inner cross bbox = [72, 95, 108, 155], padded by 25 => [47, 70, 133, 180] => 86 x 110
        assert_eq!(iso_sum.crop_bbox, [47, 70, 133, 180]);
        assert_eq!(iso_img.dimensions(), (86, 110));
        assert!(iso_sum.pixels_erased > 0);

        // Inside the crop, the outer arch's top crossbar passes through y=70..78 (local dy=0..8)
        // AND its gray halo extends to y=80 (local dy=10): ALL must be cleanly erased to background_rgb!
        for dy in 0..10u32 {
            assert_eq!(
                *iso_img.get_pixel(43, dy),
                Rgb([238, 232, 220]),
                "erased outer arch & halo at local (43, {dy}) should be background_rgb"
            );
        }

        // Meanwhile, the kept inner cross ink (original (90, 125) => local (43, 55))
        // AND its immediate soft gray halo (original (84, 100) => local (37, 30))
        // must be 100% untouched!
        assert_eq!(*iso_img.get_pixel(43, 55), *img.get_pixel(90, 125));
        assert_eq!(
            *iso_img.get_pixel(37, 30),
            Rgb([155, 150, 142]),
            "kept component's soft anti-aliased halo must be preserved untouched"
        );

        // 4. --erase mode: erasing only C3 (inner cross) keeps C1, C2, C4 untouched!
        let erase_cfg = ComponentConfig {
            erase_ids: Some(vec![3]),
            halo_radius: 45.0,
            pad: 10,
            ..Default::default()
        };
        let erase_res = analyze_components_rgb(&img, "nested.png", &erase_cfg, false).unwrap();
        let erase_img = erase_res.isolated_image.as_ref().unwrap();
        let erase_sum = erase_res.report.isolation.as_ref().unwrap();
        assert_eq!(erase_sum.kept_ids, vec![1, 2, 4]);
        assert_eq!(erase_sum.erased_ids, vec![3]);
        // Original (90, 125) was the center of the inner cross; in cropped coords:
        let lx = (90 - erase_sum.crop_bbox[0]) as u32;
        let ly = (125 - erase_sum.crop_bbox[1]) as u32;
        assert_eq!(*erase_img.get_pixel(lx, ly), Rgb([238, 232, 220]));
        // Original (35, 120) was C1's left leg -> preserved untouched!
        let ax = (35 - erase_sum.crop_bbox[0]) as u32;
        let ay = (120 - erase_sum.crop_bbox[1]) as u32;
        assert_eq!(*erase_img.get_pixel(ax, ay), *img.get_pixel(35, 120));
    }

    #[test]
    fn test_vermilion_red_ink_detection() {
        // Vermilion red seal strokes on cream paper: high R, low G/B
        let mut img = RgbImage::from_pixel(100, 100, Rgb([242, 238, 228]));
        for y in 20..80 {
            for x in 20..30 {
                img.put_pixel(x, y, Rgb([210, 35, 28]));
            }
            for x in 65..75 {
                img.put_pixel(x, y, Rgb([210, 35, 28]));
            }
        }
        let cfg = ComponentConfig {
            color_ink: true,
            ..Default::default()
        };
        let res = analyze_components_rgb(&img, "seal.png", &cfg, false).unwrap();
        assert_eq!(res.report.component_count, 2);
        assert_eq!(res.report.background_rgb, [242, 238, 228]);
    }

    #[test]
    fn test_local_bg_handles_curved_vessel_shadow_gradient_and_local_voronoi_fill() {
        // Synthetic curved ceramic/metal vessel (220x180) with steep horizontal shadow gradient:
        // left glaze ~[236, 232, 224] darkening smoothly to right shadow ~[88, 86, 82].
        let w = 220u32;
        let h = 180u32;
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let t = (x as f32) / ((w - 1) as f32);
                let r = (236.0 * (1.0 - t) + 88.0 * t).round() as u8;
                let g = (232.0 * (1.0 - t) + 86.0 * t).round() as u8;
                let b = (224.0 * (1.0 - t) + 82.0 * t).round() as u8;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }

        // Left radical C1 (in bright zone: x in 42..62, y in 40..135; area = 1900)
        for y in 40..135 {
            for x in 42..62 {
                img.put_pixel(x, y, Rgb([28, 26, 24]));
            }
        }
        // Right radical C2 (in shadowed zone: x in 152..168, y in 48..132; area = 1344)
        for y in 48..132 {
            for x in 152..168 {
                img.put_pixel(x, y, Rgb([14, 14, 14]));
            }
        }

        // Legacy global Otsu is fooled by the curved-vessel shadow gradient and merges
        // the shadowed right half into foreground!
        let global_cfg = ComponentConfig {
            local_bg: false,
            ..Default::default()
        };
        let global_res = analyze_components_rgb(&img, "curved.png", &global_cfg, false).unwrap();
        assert!(!global_res.report.local_bg);
        assert!(
            global_res.report.components[0].area > 5000,
            "global Otsu should be fooled by shadow gradient (got area {})",
            global_res.report.components[0].area
        );

        // Default --local-bg cleanly extracts EXACTLY the 2 ink radicals with zero shadow bleed!
        let local_cfg = ComponentConfig::default();
        assert!(local_cfg.local_bg);
        let local_res = analyze_components_rgb(&img, "curved.png", &local_cfg, false).unwrap();
        assert!(local_res.report.local_bg);
        assert_eq!(local_res.report.component_count, 2);
        assert_eq!(local_res.report.components[0].bbox, [42, 40, 62, 135]);
        assert_eq!(local_res.report.components[1].bbox, [152, 48, 168, 132]);

        // Voronoi isolation keeping C1 and erasing shadowed C2 fills erased C2 with
        // the smooth local shadowed background (~[120..145]) instead of bright glaze,
        // while keeping C1's original ink pixels untouched!
        let iso_cfg = ComponentConfig {
            keep_ids: Some(vec![1]),
            halo_radius: 45.0,
            pad: 120, // wide enough to include erased C2 location
            ..Default::default()
        };
        let iso_res = analyze_components_rgb(&img, "curved.png", &iso_cfg, false).unwrap();
        let iso_img = iso_res.isolated_image.as_ref().unwrap();
        let iso_sum = iso_res.report.isolation.as_ref().unwrap();
        let cx0 = iso_sum.crop_bbox[0];
        let cy0 = iso_sum.crop_bbox[1];

        // Kept C1 pixel (50, 80) untouched
        assert_eq!(
            *iso_img.get_pixel((50 - cx0) as u32, (80 - cy0) as u32),
            Rgb([28, 26, 24])
        );
        // Erased C2 pixel (160, 90) filled with local shadowed glaze (~127 at x=160), not black ink!
        let erased_px = iso_img.get_pixel((160 - cx0) as u32, (90 - cy0) as u32).0;
        let expected_r =
            (236.0f32 * (1.0 - 160.0 / 219.0) + 88.0f32 * (160.0 / 219.0)).round() as i32;
        assert!(
            (erased_px[0] as i32 - expected_r).abs() <= 14,
            "erased C2 pixel {:?} should match local shadowed glaze ~{expected_r}",
            erased_px
        );
    }

    #[test]
    fn test_components_dog_separates_four_pooled_parallel_bars() {
        // 4 closely spaced dark horizontal bars embedded in a smooth darkish pooled-ink wash
        // (realistic underglaze/wet-brush bleed) on bright substrate.
        // Without --dog, standard local-bg thresholding fuses all 4 bars into 1 blob.
        // With --dog, all 4 bars separate cleanly into 4 distinct labeled components!
        let mut img = RgbImage::from_pixel(128, 128, Rgb([230, 228, 222]));
        // Smooth Gaussian-feathered pooled-ink wash centered on the 4-bar cluster
        for y in 0..128u32 {
            for x in 0..128u32 {
                let dx = (x as f32 - 64.0) / 30.0;
                let dy = (y as f32 - 60.0) / 18.0;
                let pool = (-0.5 * (dx * dx + dy * dy)).exp();
                let v = (230.0 - 165.0 * pool).round().clamp(0.0, 255.0) as u8;
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        // 4 closely spaced dark horizontal bars inside the pooled wash
        for &by in &[48u32, 55, 62, 69] {
            for y in by..(by + 3) {
                for x in 40..88 {
                    img.put_pixel(x, y, Rgb([18, 18, 18]));
                }
            }
        }

        let no_dog = analyze_components_rgb(&img, "pooled.png", &ComponentConfig::default(), false)
            .unwrap();
        assert!(!no_dog.report.dog);
        assert_eq!(
            no_dog.report.component_count, 1,
            "pooled bars should fuse into 1 blob without --dog"
        );

        let dog_cfg = ComponentConfig {
            dog: true,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            ..Default::default()
        };
        let with_dog = analyze_components_rgb(&img, "pooled.png", &dog_cfg, false).unwrap();
        assert!(with_dog.report.dog);
        assert_eq!(
            with_dog.report.component_count, 4,
            "expected --dog to separate pooled bars into 4 components, got {:?}",
            with_dog.report.components
        );
    }

    #[test]
    fn test_components_close_radius_fuses_2px_grain_gaps() {
        // Two ink bar fragments separated by a 2px vertical grain gap (y in 40..48 and y in 50..58)
        // on clean substrate: without closing -> 2 components; with --close-radius 1 -> 1 component.
        let mut img = RgbImage::from_pixel(100, 100, Rgb([240, 238, 232]));
        for y in 30..48 {
            for x in 35..65 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        for y in 50..68 {
            for x in 35..65 {
                img.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }

        let raw = analyze_components_rgb(&img, "gapped.png", &ComponentConfig::default(), false)
            .unwrap();
        assert_eq!(raw.report.close_radius, 0);
        assert_eq!(raw.report.component_count, 2);

        let closed_cfg = ComponentConfig {
            close_radius: 1,
            ..Default::default()
        };
        let closed = analyze_components_rgb(&img, "gapped.png", &closed_cfg, false).unwrap();
        assert_eq!(closed.report.close_radius, 1);
        assert_eq!(
            closed.report.component_count, 1,
            "close_radius=1 should heal the 2px gap into 1 component"
        );
    }

    #[test]
    fn test_components_keep_box_normalized_pixel_and_combined_with_keep_drop() {
        // Nested arch glyph (180x200):
        // C1 = outer arch [30, 65, 150, 175], centroid ~(90, 118)
        // C2 = top bar 1 [45, 22, 135, 32], centroid ~(90, 27)
        // C3 = inner cross [72, 95, 108, 155], centroid ~(90, 125)
        // C4 = top bar 2 [55, 42, 125, 50], centroid ~(90, 46)
        let img = make_nested_arch_glyph(false, false, false);

        // 1. Normalized keep-box covering the top half (y in 0.0..0.30) -> selects C2 and C4!
        let kb_norm = KeepBox::parse("0.15,0.05,0.85,0.30").unwrap();
        assert!(kb_norm.normalized);
        let cfg_norm = ComponentConfig {
            keep_boxes: vec![kb_norm],
            pad: 10,
            ..Default::default()
        };
        let res_norm = analyze_components_rgb(&img, "nested.png", &cfg_norm, false).unwrap();
        let iso_norm = res_norm.report.isolation.as_ref().unwrap();
        assert_eq!(iso_norm.keep_box_selected_ids, vec![2, 4]);
        assert_eq!(iso_norm.kept_ids, vec![2, 4]);
        assert_eq!(iso_norm.erased_ids, vec![1, 3]);

        // 2. Pixel keep-box covering only the inner cross region [68, 90, 112, 160]
        // Note: C1's centroid is at (90, ~112) which is inside [68, 112]x[90, 160], so let's
        // test a tight pixel box around top bar 2: [50, 38, 130, 54] -> selects ONLY C4!
        let kb_px = KeepBox::parse("50,38,130,54").unwrap();
        assert!(!kb_px.normalized);
        let cfg_px = ComponentConfig {
            keep_boxes: vec![kb_px],
            pad: 10,
            ..Default::default()
        };
        let res_px = analyze_components_rgb(&img, "nested.png", &cfg_px, false).unwrap();
        let iso_px = res_px.report.isolation.as_ref().unwrap();
        assert_eq!(iso_px.keep_box_selected_ids, vec![4]);
        assert_eq!(iso_px.kept_ids, vec![4]);

        // 3. Combine --keep-box (selects C2, C4) + --keep 3 (adds C3) + --drop/--erase 4 (drops C4)
        // -> final kept_ids = [2, 3]!
        let cfg_combo = ComponentConfig {
            keep_boxes: vec![kb_norm],
            keep_ids: Some(vec![3]),
            erase_ids: Some(vec![4]),
            pad: 10,
            ..Default::default()
        };
        let res_combo = analyze_components_rgb(&img, "nested.png", &cfg_combo, false).unwrap();
        let iso_combo = res_combo.report.isolation.as_ref().unwrap();
        assert_eq!(iso_combo.keep_box_selected_ids, vec![2, 4]);
        assert_eq!(iso_combo.kept_ids, vec![2, 3]);
        assert_eq!(iso_combo.erased_ids, vec![1, 4]);

        // 4. --drop-border-components in components drops a dark border shadow while keeping interior glyph
        let mut bordered = RgbImage::from_pixel(120, 120, Rgb([238, 236, 230]));
        for y in 0..100 {
            for x in 0..10 {
                bordered.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        for y in 35..85 {
            for x in 45..85 {
                bordered.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        let no_drop = analyze_components_rgb(&bordered, "b.png", &ComponentConfig::default(), false)
            .unwrap();
        assert_eq!(no_drop.report.component_count, 2);

        let with_drop = analyze_components_rgb(
            &bordered,
            "b.png",
            &ComponentConfig {
                drop_border_components: true,
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert!(with_drop.report.drop_border_components);
        assert_eq!(with_drop.report.component_count, 1);
        assert!(with_drop.report.components[0].bbox[0] >= 40);
    }
}
