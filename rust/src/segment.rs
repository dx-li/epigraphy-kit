//! Fast connected-component woodblock page glyph segmenter with run-length grid-line
//! removal, morphological dilation, box-size/fill/region/polarity filters, component
//! extraction, and parallel `rayon` 4-orientation descriptor matching against query glyphs.

use crate::codh::extract_query_mask_from_path_with_preprocess;
use crate::descriptor::{
    build_query_descriptor_set, compute_glyph_descriptor_with_chamfer, merge_multi_aspect_score,
    prepare_canvas_skeleton_and_thick, score_candidate_set, DescriptorConfig, MatchMode,
    QueryDescriptorSet, ScoreBreakdown,
};
use crate::features::ChamferGrid;
use crate::preprocess::{
    dilate_binary_box, extract_grayscale, extract_woodblock_page_ink, load_image_path,
    remove_dust_specks, tight_bbox, BBox, BinarizeConfig, BinaryMask, GrayImageF32,
    PreprocessConfig,
};
use crate::sheet::{
    render_mask_skeleton_preview, render_woodblock_contact_sheet, resolve_query_sheet_path,
    SheetHitItem,
};
use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use walkdir::WalkDir;

const PAGE_EXTENSIONS: [&str; 7] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"];

/// Ink polarity for woodblock scans (`Dark`: black ink on light paper) vs rubbings (`Light`: white ink on dark ground).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InkPolarity {
    Dark,
    Light,
}

impl InkPolarity {
    pub fn as_str(&self) -> &'static str {
        match self {
            InkPolarity::Dark => "dark",
            InkPolarity::Light => "light",
        }
    }
}

/// Normalized `[x0, y0, x1, y1]` page crop region with each coordinate in `0.0..=1.0`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedCropBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl NormalizedCropBox {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&x0)
            || !(0.0..=1.0).contains(&y0)
            || !(0.0..=1.0).contains(&x1)
            || !(0.0..=1.0).contains(&y1)
        {
            return Err(anyhow!(
                "crop-box values must lie in [0.0, 1.0], got ({x0}, {y0}, {x1}, {y1})"
            ));
        }
        if x0 >= x1 || y0 >= y1 {
            return Err(anyhow!(
                "crop-box requires x0 < x1 and y0 < y1, got ({x0}, {y0}, {x1}, {y1})"
            ));
        }
        Ok(Self { x0, y0, x1, y1 })
    }

    pub fn to_pixel_bbox(&self, width: usize, height: usize) -> BBox {
        let px0 = ((self.x0 * width as f32).floor() as usize).min(width.saturating_sub(1));
        let py0 = ((self.y0 * height as f32).floor() as usize).min(height.saturating_sub(1));
        let px1 = ((self.x1 * width as f32).ceil() as usize)
            .clamp(px0 + 1, width);
        let py1 = ((self.y1 * height as f32).ceil() as usize)
            .clamp(py0 + 1, height);
        BBox {
            x0: px0,
            y0: py0,
            x1: px1,
            y1: py1,
        }
    }
}

/// Configuration for woodblock page segmentation and component matching.
#[derive(Clone, Debug)]
pub struct SegmentScanConfig {
    pub bg_sigma: f32,
    pub noise_floor: f32,
    pub contrast_scale: f32,
    pub margin_px: usize,
    pub ink_threshold: f32,
    pub min_hline_frac: f32,
    pub min_vline_frac: f32,
    pub min_hline_px: usize,
    pub min_vline_px: usize,
    pub dilate_radius: usize,
    /// Maximum vertical white gap in pixels to merge vertically aligned stacked radicals (`0` = disabled).
    pub merge_vgap: usize,
    pub min_width: usize,
    pub max_width: usize,
    pub min_height: usize,
    pub max_height: usize,
    pub min_ink_pixels: usize,
    pub min_fill_ratio: f32,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub crop_box: Option<NormalizedCropBox>,
    pub page_from: Option<usize>,
    pub page_to: Option<usize>,
    pub max_per_page: usize,
    pub polarity: InkPolarity,
    pub mode: MatchMode,
    pub top_k: usize,
    pub color_query: bool,
    /// When true, score every component against both original and horizontally mirrored (`反書`) query.
    pub mirror: bool,
    /// When true, evaluate both letterbox and aspect-stretched normalization per component,
    /// taking `max(letterbox_score, 0.96 * stretch_score)`.
    pub multi_aspect: bool,
    /// Query rotation angles in degrees to precompute once before scanning (default: `[0.0]`).
    pub angles: Vec<f32>,
    /// Optional map from page stem (e.g. `plate001`) to headword label (e.g. `為`), loaded from `--manifest <TSV>`.
    pub manifest: Option<HashMap<String, String>>,
    /// Optional path to dump side-by-side normalized mask + 1px skeleton preview PNG(s) for each query.
    pub save_mask: Option<PathBuf>,
    pub descriptor: DescriptorConfig,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for SegmentScanConfig {
    fn default() -> Self {
        Self {
            bg_sigma: 16.0,
            noise_floor: 10.0,
            contrast_scale: 55.0,
            margin_px: 8,
            ink_threshold: 0.28,
            min_hline_frac: 0.22,
            min_vline_frac: 0.18,
            min_hline_px: 60,
            min_vline_px: 70,
            dilate_radius: 2,
            merge_vgap: 0,
            min_width: 14,
            max_width: 220,
            min_height: 14,
            max_height: 220,
            min_ink_pixels: 24,
            min_fill_ratio: 0.0,
            max_fill_ratio: 0.65,
            min_aspect: 0.25,
            max_aspect: 4.0,
            crop_box: None,
            page_from: None,
            page_to: None,
            max_per_page: 0,
            polarity: InkPolarity::Dark,
            mode: MatchMode::Balanced,
            top_k: 50,
            color_query: false,
            mirror: false,
            multi_aspect: false,
            angles: vec![0.0],
            manifest: None,
            save_mask: None,
            descriptor: DescriptorConfig::default(),
            binarize: BinarizeConfig::default(),
            preprocess: PreprocessConfig::default(),
        }
    }
}

/// Load a tab-separated headword manifest (`--manifest <TSV>`) mapping page stems to headwords.
///
/// Accepts either:
/// - 3+ columns: `<filename>\t<stem>\t<headword>[\t...]` (indexes both `<stem>` and file stem of `<filename>`)
/// - 2 columns: `<stem_or_filename>\t<headword>`
pub fn load_headword_manifest(path: &Path) -> Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read manifest TSV: {}", path.display()))?;
    let mut map = HashMap::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 3 {
            let c0 = cols[0].trim();
            let c1 = cols[1].trim();
            let hw = cols[2].trim();
            if hw.is_empty() {
                continue;
            }
            if line_idx == 0 && matches!(hw.to_ascii_lowercase().as_str(), "headword" | "char" | "character" | "label") {
                continue;
            }
            if !c1.is_empty() {
                map.insert(c1.to_string(), hw.to_string());
            }
            if let Some(stem0) = Path::new(c0).file_stem().and_then(|s| s.to_str()) {
                if !stem0.is_empty() {
                    map.entry(stem0.to_string()).or_insert_with(|| hw.to_string());
                }
            }
        } else if cols.len() == 2 {
            let c0 = cols[0].trim();
            let hw = cols[1].trim();
            if c0.is_empty() || hw.is_empty() {
                continue;
            }
            if line_idx == 0 && matches!(hw.to_ascii_lowercase().as_str(), "headword" | "char" | "character" | "label") {
                continue;
            }
            map.insert(c0.to_string(), hw.to_string());
            if let Some(stem0) = Path::new(c0).file_stem().and_then(|s| s.to_str()) {
                if !stem0.is_empty() {
                    map.entry(stem0.to_string()).or_insert_with(|| hw.to_string());
                }
            }
        }
    }
    Ok(map)
}

/// A segmented candidate glyph region on a woodblock page (bbox in original full-page coordinates).
#[derive(Clone, Debug)]
pub struct SegmentedComponent {
    pub bbox: BBox,
    pub ink_pixels: usize,
    pub fill_ratio: f32,
    pub mask: BinaryMask,
}

/// Single matched glyph hit from `segment-scan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentHit {
    pub page: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headword: Option<String>,
    pub page_path: String,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub score: f32,
    pub full_score: f32,
    pub top_score: f32,
    pub bot_score: f32,
    pub aspect: f32,
    pub fill_ratio: f32,
    pub ink_pixels: usize,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_score: Option<f32>,
}

/// Per-query top hits returned by `segment-scan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuerySegmentResults {
    pub query: String,
    pub query_name: String,
    pub hits: Vec<SegmentHit>,
}

/// Complete JSON report returned by `scan_woodblock_segments`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentScanReport {
    pub engine: String,
    pub pages_dir: String,
    pub mode: String,
    pub polarity: String,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub preserve_aspect: bool,
    #[serde(default)]
    pub multi_aspect: bool,
    #[serde(default)]
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
    #[serde(default)]
    pub merge_vgap: usize,
    #[serde(default)]
    pub angles: Vec<f32>,
    #[serde(default)]
    pub chamfer_weight: f32,
    pub top_weight: f32,
    pub bot_weight: f32,
    pub pages_total_found: usize,
    pub pages_scanned: usize,
    pub components_extracted: usize,
    pub elapsed_ms: f64,
    pub pages_per_sec: f64,
    pub results: Vec<QuerySegmentResults>,
}

/// Detect and remove long straight horizontal and vertical woodblock ruling/border lines
/// via run-length opening, returning `(clean_mask, hline_mask, vline_mask)`.
pub fn detect_and_remove_grid_lines(
    mask: &BinaryMask,
    min_hline_len: usize,
    min_vline_len: usize,
) -> (BinaryMask, BinaryMask, BinaryMask) {
    let w = mask.width;
    let h = mask.height;
    let mut is_hline = vec![0u8; w * h];
    let mut is_vline = vec![0u8; w * h];

    // Horizontal ruling-line detection
    if min_hline_len > 0 && w >= min_hline_len {
        for y in 0..h {
            let row = &mask.data[y * w..(y + 1) * w];
            let mut x = 0usize;
            while x < w {
                if row[x] == 0 {
                    x += 1;
                    continue;
                }
                let start = x;
                while x < w && row[x] != 0 {
                    x += 1;
                }
                if x - start >= min_hline_len {
                    for lx in start..x {
                        is_hline[y * w + lx] = 1;
                    }
                }
            }
        }
    }

    // Vertical ruling-line detection
    if min_vline_len > 0 && h >= min_vline_len {
        for x in 0..w {
            let mut y = 0usize;
            while y < h {
                if mask.data[y * w + x] == 0 {
                    y += 1;
                    continue;
                }
                let start = y;
                while y < h && mask.data[y * w + x] != 0 {
                    y += 1;
                }
                if y - start >= min_vline_len {
                    for ly in start..y {
                        is_vline[ly * w + x] = 1;
                    }
                }
            }
        }
    }

    let data = mask
        .data
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            if m != 0 && is_hline[i] == 0 && is_vline[i] == 0 {
                1u8
            } else {
                0u8
            }
        })
        .collect();

    (
        BinaryMask {
            width: w,
            height: h,
            data,
        },
        BinaryMask {
            width: w,
            height: h,
            data: is_hline,
        },
        BinaryMask {
            width: w,
            height: h,
            data: is_vline,
        },
    )
}

/// Remove long straight horizontal and vertical woodblock ruling/border lines via run-length opening.
///
/// Only contiguous runs longer than `min_hline_len` (horizontal) or `min_vline_len` (vertical)
/// are erased, preserving shorter glyph strokes.
pub fn remove_grid_lines(
    mask: &BinaryMask,
    min_hline_len: usize,
    min_vline_len: usize,
) -> BinaryMask {
    detect_and_remove_grid_lines(mask, min_hline_len, min_vline_len).0
}

#[inline]
fn union_bbox(a: BBox, b: BBox) -> BBox {
    BBox {
        x0: a.x0.min(b.x0),
        y0: a.y0.min(b.y0),
        x1: a.x1.max(b.x1),
        y1: a.y1.max(b.y1),
    }
}

/// Return true if merging vertically stacked boxes `a` (above) and `b` (below) would cross
/// a detected horizontal ruling line, a vertical column divider line, or a full-column
/// horizontal divider bar in the gap strip between them.
fn crosses_divider_line(
    a: BBox,
    b: BBox,
    hline_mask: &BinaryMask,
    vline_mask: &BinaryMask,
    raw_bin: &BinaryMask,
) -> bool {
    let w = raw_bin.width;
    let h = raw_bin.height;
    let ov_x0 = a.x0.max(b.x0);
    let ov_x1 = a.x1.min(b.x1);
    if ov_x1 <= ov_x0 {
        return true;
    }
    let ov_w = ov_x1 - ov_x0;

    // 1. Detected horizontal ruling line passing through the vertical strip between A and B
    let strip_y0 = a.y1.saturating_sub(1).min(h);
    let strip_y1 = (b.y0 + 1).min(h);
    for y in strip_y0..strip_y1 {
        let mut hcount = 0usize;
        for x in ov_x0..ov_x1 {
            if hline_mask.get(x, y) {
                hcount += 1;
            }
        }
        if hcount * 2 >= ov_w {
            return true;
        }
    }

    // 2. Detected vertical column divider line separating horizontal centers of A and B
    let cx_a = (a.x0 + a.x1) / 2;
    let cx_b = (b.x0 + b.x1) / 2;
    let x_lo = cx_a.min(cx_b);
    let x_hi = cx_a.max(cx_b).min(w.saturating_sub(1));
    let span_y0 = a.y0.min(h);
    let span_y1 = b.y1.min(h);
    let span_h = span_y1.saturating_sub(span_y0).max(1);
    if x_lo < x_hi {
        for x in x_lo..=x_hi {
            let mut vcount = 0usize;
            for y in span_y0..span_y1 {
                if vline_mask.get(x, y) {
                    vcount += 1;
                }
            }
            if vcount * 2 >= span_h {
                return true;
            }
        }
    }

    // 3. Column-width horizontal divider bar in raw_bin strictly inside the white gap (even if < min_hline)
    let u_x0 = a.x0.min(b.x0);
    let u_x1 = a.x1.max(b.x1);
    let u_w = u_x1.saturating_sub(u_x0);
    for y in a.y1.min(h)..b.y0.min(h) {
        let mut ov_ink = 0usize;
        for x in ov_x0..ov_x1 {
            if raw_bin.get(x, y) {
                ov_ink += 1;
            }
        }
        if ov_ink * 10 >= ov_w * 8 {
            let mut run_l = ov_x0;
            while run_l > 0 && raw_bin.get(run_l - 1, y) {
                run_l -= 1;
            }
            let mut run_r = ov_x1;
            while run_r < w && raw_bin.get(run_r, y) {
                run_r += 1;
            }
            if run_l < u_x0 && run_r > u_x1 && (run_r - run_l) >= u_w + 6 {
                return true;
            }
        }
    }

    false
}

#[derive(Clone, Copy, Debug)]
struct RawFragment {
    local_bbox: BBox,
    tight_bbox: BBox,
}

fn can_merge_vertical(
    a: &RawFragment,
    b: &RawFragment,
    cfg: &SegmentScanConfig,
    hline_mask: &BinaryMask,
    vline_mask: &BinaryMask,
    raw_bin: &BinaryMask,
) -> bool {
    if b.tight_bbox.y0 < a.tight_bbox.y1 {
        return false;
    }
    let vgap = b.tight_bbox.y0 - a.tight_bbox.y1;
    if vgap > cfg.merge_vgap {
        return false;
    }
    let ov_x0 = a.tight_bbox.x0.max(b.tight_bbox.x0);
    let ov_x1 = a.tight_bbox.x1.min(b.tight_bbox.x1);
    if ov_x1 <= ov_x0 {
        return false;
    }
    let ov_w = ov_x1 - ov_x0;
    let min_w = a.tight_bbox.width().min(b.tight_bbox.width()).max(1);
    if (ov_w as f32) < 0.45 * (min_w as f32) {
        return false;
    }
    let u_local = union_bbox(a.local_bbox, b.local_bbox);
    if u_local.width() > cfg.max_width || u_local.height() > cfg.max_height {
        return false;
    }
    !crosses_divider_line(a.tight_bbox, b.tight_bbox, hline_mask, vline_mask, raw_bin)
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

/// Segment candidate glyph components from a single woodblock or rubbing page image.
pub fn segment_page_components(
    page_path: &Path,
    cfg: &SegmentScanConfig,
) -> Result<Vec<SegmentedComponent>> {
    let img = load_image_path(page_path)?;
    let mut lum = extract_grayscale(&img);

    // Invert grayscale for white-on-black bronze/stone rubbings (`--polarity light`)
    if cfg.polarity == InkPolarity::Light {
        for v in &mut lum.data {
            *v = 255.0 - *v;
        }
    }

    // Optional normalized page crop region (remember offset so output bboxes stay in full-page coords)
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

    let min_hline = cfg
        .min_hline_px
        .max((w as f32 * cfg.min_hline_frac) as usize);
    let min_vline = cfg
        .min_vline_px
        .max((h as f32 * cfg.min_vline_frac) as usize);
    let (clean, hline_mask, vline_mask) = detect_and_remove_grid_lines(&raw_bin, min_hline, min_vline);

    // Dilate to bridge split radicals into unified glyph bounding boxes
    let dilated = if cfg.dilate_radius > 0 {
        dilate_binary_box(&clean, cfg.dilate_radius)
    } else {
        clean.clone()
    };

    // Fast 8-connected component labeling via BFS
    let mut visited = vec![0u8; w * h];
    let mut queue = VecDeque::with_capacity(256);
    let mut components = Vec::new();
    let mut seen_bboxes: HashSet<(usize, usize, usize, usize)> = HashSet::new();
    let mut raw_fragments: Vec<RawFragment> = Vec::new();

    let sub_min_w = cfg.min_width.min(6).max(4);
    let sub_min_h = cfg.min_height.min(4).max(3);
    let sub_min_ink = cfg.min_ink_pixels.min(8).max(4);

    let try_emit_bbox = |local_bbox: BBox,
                         seen: &mut HashSet<(usize, usize, usize, usize)>,
                         out: &mut Vec<SegmentedComponent>| {
        let bw = local_bbox.width();
        let bh = local_bbox.height();
        if bw < cfg.min_width
            || bw > cfg.max_width
            || bh < cfg.min_height
            || bh > cfg.max_height
        {
            return;
        }
        let aspect = bw as f32 / bh as f32;
        if aspect < cfg.min_aspect || aspect > cfg.max_aspect {
            return;
        }
        let key = (local_bbox.x0, local_bbox.y0, local_bbox.x1, local_bbox.y1);
        if !seen.insert(key) {
            return;
        }
        let crop = remove_dust_specks(&clean.crop(local_bbox));
        let ink_pixels = crop.count_ones();
        if ink_pixels < cfg.min_ink_pixels {
            return;
        }
        let fill = ink_pixels as f32 / (bw * bh) as f32;
        if fill < cfg.min_fill_ratio || fill > cfg.max_fill_ratio {
            return;
        }
        let full_bbox = BBox {
            x0: local_bbox.x0 + offset_x,
            y0: local_bbox.y0 + offset_y,
            x1: local_bbox.x1 + offset_x,
            y1: local_bbox.y1 + offset_y,
        };
        out.push(SegmentedComponent {
            bbox: full_bbox,
            ink_pixels,
            fill_ratio: fill,
            mask: crop,
        });
    };

    for sy in 0..h {
        for sx in 0..w {
            let sidx = sy * w + sx;
            if dilated.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            queue.push_back((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some((x, y)) = queue.pop_front() {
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

                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let row_off = ny * w;
                    for nx in x_lo..=x_hi {
                        let ni = row_off + nx;
                        if dilated.data[ni] != 0 && visited[ni] == 0 {
                            visited[ni] = 1;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let local_bbox = BBox {
                x0: min_x,
                y0: min_y,
                x1: max_x + 1,
                y1: max_y + 1,
            };
            let bw = local_bbox.width();
            let bh = local_bbox.height();
            if bw > cfg.max_width || bh > cfg.max_height {
                continue;
            }

            // Emit original tight component if it passes all filters
            try_emit_bbox(local_bbox, &mut seen_bboxes, &mut components);

            // Also record valid sub-radical fragments when vertical radical merging is enabled
            if cfg.merge_vgap > 0 && bw >= sub_min_w && bh >= sub_min_h {
                let raw_crop = clean.crop(local_bbox);
                if raw_crop.count_ones() >= sub_min_ink {
                    if let Some(rel_tb) = tight_bbox(&raw_crop) {
                        let abs_tb = BBox {
                            x0: local_bbox.x0 + rel_tb.x0,
                            y0: local_bbox.y0 + rel_tb.y0,
                            x1: local_bbox.x0 + rel_tb.x1,
                            y1: local_bbox.y0 + rel_tb.y1,
                        };
                        raw_fragments.push(RawFragment {
                            local_bbox,
                            tight_bbox: abs_tb,
                        });
                    }
                }
            }
        }
    }

    // Column-safe vertical radical merging (--merge-vgap): emit 2-stack (A+B) and transitive
    // 3-stack (A+B+C) union boxes as additional deduplicated candidates while keeping originals.
    if cfg.merge_vgap > 0 && raw_fragments.len() >= 2 {
        raw_fragments.sort_by_key(|f| {
            (
                f.tight_bbox.y0,
                f.tight_bbox.x0,
                f.tight_bbox.y1,
                f.tight_bbox.x1,
            )
        });
        let n = raw_fragments.len();
        let mut next_below: Vec<Vec<usize>> = vec![Vec::new(); n];

        for i in 0..n {
            let a = &raw_fragments[i];
            let max_y0 = a.tight_bbox.y1.saturating_add(cfg.merge_vgap);
            for (j, b) in raw_fragments.iter().enumerate().skip(i + 1) {
                if b.tight_bbox.y0 > max_y0 {
                    break;
                }
                if can_merge_vertical(a, b, cfg, &hline_mask, &vline_mask, &raw_bin) {
                    next_below[i].push(j);
                    let u_ab = union_bbox(a.local_bbox, b.local_bbox);
                    try_emit_bbox(u_ab, &mut seen_bboxes, &mut components);
                }
            }
        }

        // Transitive 3-stack merges (A + B + C) when height & width remain within bounds
        for i in 0..n {
            let a = &raw_fragments[i];
            for &j in &next_below[i] {
                let b = &raw_fragments[j];
                let u_ab_local = union_bbox(a.local_bbox, b.local_bbox);
                let u_ab_tight = union_bbox(a.tight_bbox, b.tight_bbox);
                for &k in &next_below[j] {
                    let c = &raw_fragments[k];
                    let u_abc_local = union_bbox(u_ab_local, c.local_bbox);
                    if u_abc_local.width() > cfg.max_width || u_abc_local.height() > cfg.max_height
                    {
                        continue;
                    }
                    // Ensure C aligns horizontally with the combined (A+B) column span as well
                    let ov_x0 = u_ab_tight.x0.max(c.tight_bbox.x0);
                    let ov_x1 = u_ab_tight.x1.min(c.tight_bbox.x1);
                    if ov_x1 <= ov_x0 {
                        continue;
                    }
                    let ov_w = ov_x1 - ov_x0;
                    let min_w = u_ab_tight.width().min(c.tight_bbox.width()).max(1);
                    if (ov_w as f32) < 0.45 * (min_w as f32) {
                        continue;
                    }
                    try_emit_bbox(u_abc_local, &mut seen_bboxes, &mut components);
                }
            }
        }
    }

    Ok(components)
}

/// Collect sorted page image paths from a directory.
pub fn collect_page_images(pages_dir: &Path) -> Result<Vec<PathBuf>> {
    if !pages_dir.is_dir() {
        return Err(anyhow!(
            "pages directory does not exist: {}",
            pages_dir.display()
        ));
    }
    let mut paths: Vec<PathBuf> = WalkDir::new(pages_dir)
        .max_depth(2)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|ext| PAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
                .unwrap_or(false)
        })
        .collect();
    paths.sort();
    Ok(paths)
}

/// Apply optional 1-based inclusive `[page_from, page_to]` slice to sorted pages.
pub fn slice_pages_1based(
    pages: &[PathBuf],
    page_from: Option<usize>,
    page_to: Option<usize>,
) -> Result<Vec<PathBuf>> {
    if pages.is_empty() {
        return Ok(Vec::new());
    }
    let start_1 = page_from.unwrap_or(1).max(1);
    let end_1 = page_to.unwrap_or(pages.len());
    if start_1 > end_1 {
        return Err(anyhow!(
            "invalid page range: --page-from ({start_1}) > --page-to ({end_1})"
        ));
    }
    let start_idx = (start_1 - 1).min(pages.len());
    let end_idx = end_1.min(pages.len());
    Ok(pages[start_idx..end_idx].to_vec())
}

/// Scan a directory of woodblock pages in parallel, extracting candidate components and matching
/// them against one or more query glyphs via 4-orientation descriptors.
pub fn scan_woodblock_segments(
    pages_dir: &Path,
    query_paths: &[PathBuf],
    cfg: &SegmentScanConfig,
) -> Result<SegmentScanReport> {
    let t0 = Instant::now();
    cfg.descriptor.validate_weights()?;
    cfg.preprocess.validate()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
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

    // Prepare rotated + optionally mirrored query descriptors (+ Chamfer DTs) once per query
    let primary_desc_cfg = if cfg.multi_aspect {
        let mut c = cfg.descriptor.clone();
        c.preserve_aspect = true;
        c
    } else {
        cfg.descriptor.clone()
    };
    let stretch_desc_cfg = if cfg.multi_aspect {
        let mut c = cfg.descriptor.clone();
        c.preserve_aspect = false;
        Some(c)
    } else {
        None
    };

    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };
    let use_chamfer = cfg.descriptor.chamfer_weight > 0.0;
    let mut queries: Vec<(PathBuf, String, QueryDescriptorSet, Option<QueryDescriptorSet>)> =
        Vec::with_capacity(query_paths.len());
    let total_queries = query_paths.len();
    for qp in query_paths {
        let qmask = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &cfg.preprocess,
        )?;
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();
        if let Some(ref mask_base) = cfg.save_mask {
            if let Some((norm_canvas, skel, _, _)) =
                prepare_canvas_skeleton_and_thick(&qmask, &primary_desc_cfg)
            {
                let target = resolve_query_sheet_path(mask_base, &qname, total_queries);
                render_mask_skeleton_preview(&qname, &norm_canvas, &skel, &target)?;
            }
        }
        let qdesc =
            build_query_descriptor_set(&qmask, &primary_desc_cfg, cfg.mirror, &effective_angles)
                .ok_or_else(|| anyhow!("query glyph has too few pixels: {}", qp.display()))?;
        let qdesc_st = stretch_desc_cfg
            .as_ref()
            .and_then(|scfg| build_query_descriptor_set(&qmask, scfg, cfg.mirror, &effective_angles));
        queries.push((qp.clone(), qname, qdesc, qdesc_st));
    }

    let comp_counter = AtomicUsize::new(0);

    // Parallel page segmentation + batch descriptor scoring
    let page_hit_maps: Vec<HashMap<usize, Vec<SegmentHit>>> = pages
        .par_iter()
        .map(|page_path| {
            let mut local_map: HashMap<usize, Vec<SegmentHit>> = HashMap::new();
            let comps = match segment_page_components(page_path, cfg) {
                Ok(c) => c,
                Err(_) => return local_map,
            };
            comp_counter.fetch_add(comps.len(), Ordering::Relaxed);

            let page_name = page_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("page")
                .to_string();
            let page_headword = cfg
                .manifest
                .as_ref()
                .and_then(|m| m.get(&page_name).cloned());
            let page_str = page_path.to_string_lossy().to_string();
            let mut chamfer_scratch = ChamferGrid::new();
            let mut comp_scores: Vec<ScoreBreakdown> = Vec::with_capacity(queries.len());

            for comp in comps {
                let desc = match compute_glyph_descriptor_with_chamfer(
                    &comp.mask,
                    &primary_desc_cfg,
                    if use_chamfer {
                        Some(&mut chamfer_scratch)
                    } else {
                        None
                    },
                ) {
                    Some(d) => d,
                    None => continue,
                };
                comp_scores.clear();
                for (_, _, qdesc, _) in &queries {
                    let bd = score_candidate_set(
                        qdesc,
                        &desc,
                        if use_chamfer {
                            Some(&chamfer_scratch)
                        } else {
                            None
                        },
                        cfg.mode,
                        &primary_desc_cfg,
                    );
                    comp_scores.push(bd);
                }

                if let Some(ref scfg) = stretch_desc_cfg {
                    if let Some(desc_st) = compute_glyph_descriptor_with_chamfer(
                        &comp.mask,
                        scfg,
                        if use_chamfer {
                            Some(&mut chamfer_scratch)
                        } else {
                            None
                        },
                    ) {
                        for (q_idx, (_, _, _, qdesc_st_opt)) in queries.iter().enumerate() {
                            if let Some(ref qdesc_st) = qdesc_st_opt {
                                let bd_st = score_candidate_set(
                                    qdesc_st,
                                    &desc_st,
                                    if use_chamfer {
                                        Some(&chamfer_scratch)
                                    } else {
                                        None
                                    },
                                    cfg.mode,
                                    scfg,
                                );
                                comp_scores[q_idx] =
                                    merge_multi_aspect_score(comp_scores[q_idx], bd_st);
                            }
                        }
                    }
                }

                for (q_idx, &bd) in comp_scores.iter().enumerate() {
                    local_map.entry(q_idx).or_default().push(SegmentHit {
                        page: page_name.clone(),
                        headword: page_headword.clone(),
                        page_path: page_str.clone(),
                        x: comp.bbox.x0,
                        y: comp.bbox.y0,
                        w: comp.bbox.width(),
                        h: comp.bbox.height(),
                        score: (bd.score * 10000.0).round() / 10000.0,
                        full_score: (bd.full_score * 10000.0).round() / 10000.0,
                        top_score: (bd.top_score * 10000.0).round() / 10000.0,
                        bot_score: (bd.bot_score * 10000.0).round() / 10000.0,
                        aspect: (desc.aspect * 1000.0).round() / 1000.0,
                        fill_ratio: (comp.fill_ratio * 1000.0).round() / 1000.0,
                        ink_pixels: comp.ink_pixels,
                        mirrored: bd.mirrored,
                        angle: bd.angle,
                        chamfer_score: bd.chamfer_score.map(|c| (c * 10000.0).round() / 10000.0),
                    });
                }
            }
            local_map
        })
        .collect();

    let mut merged: Vec<Vec<SegmentHit>> = vec![Vec::new(); queries.len()];
    for map in page_hit_maps {
        for (q_idx, hits) in map {
            merged[q_idx].extend(hits);
        }
    }

    let mut results = Vec::with_capacity(queries.len());
    for ((qp, qname, _, _), mut hits) in queries.into_iter().zip(merged.into_iter()) {
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        let final_hits = if cfg.max_per_page > 0 {
            let mut kept = Vec::with_capacity(cfg.top_k.min(hits.len()));
            let mut per_page: HashMap<String, usize> = HashMap::new();
            for h in hits {
                let cnt = per_page.entry(h.page_path.clone()).or_insert(0);
                if *cnt >= cfg.max_per_page {
                    continue;
                }
                *cnt += 1;
                kept.push(h);
                if kept.len() >= cfg.top_k {
                    break;
                }
            }
            kept
        } else {
            hits.truncate(cfg.top_k);
            hits
        };
        results.push(QuerySegmentResults {
            query: qp.to_string_lossy().to_string(),
            query_name: qname,
            hits: final_hits,
        });
    }

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let pages_scanned = pages.len();
    let components_extracted = comp_counter.load(Ordering::Relaxed);
    let pps = if elapsed_secs > 1e-6 {
        pages_scanned as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(SegmentScanReport {
        engine: "rust".to_string(),
        pages_dir: pages_dir.to_string_lossy().to_string(),
        mode: cfg.mode.as_str().to_string(),
        polarity: cfg.polarity.as_str().to_string(),
        mirror: cfg.mirror,
        preserve_aspect: primary_desc_cfg.preserve_aspect,
        multi_aspect: cfg.multi_aspect,
        dog: cfg.preprocess.dog,
        drop_border_components: cfg.preprocess.drop_border_components,
        merge_vgap: cfg.merge_vgap,
        angles: effective_angles,
        chamfer_weight: cfg.descriptor.chamfer_weight,
        top_weight: cfg.descriptor.top_weight,
        bot_weight: cfg.descriptor.bot_weight,
        pages_total_found,
        pages_scanned,
        components_extracted,
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        pages_per_sec: (pps * 10.0).round() / 10.0,
        results,
    })
}

/// Render visual contact-sheet PNG(s) from a `SegmentScanReport`.
///
/// Writes exact `out_path` when the report contains 1 query, or `<stem>_<query_name>.<ext>`
/// per query when multiple queries were scanned.
pub fn render_segment_contact_sheets(
    report: &SegmentScanReport,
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
        let title = format!("SEGMENT-SCAN: {}", qr.query_name);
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
    use image::{GrayImage, Luma};
    use tempfile::tempdir;

    fn draw_arch(img: &mut GrayImage, ox: u32, oy: u32, fg: u8) {
        for y in 0..4 {
            for x in 0..32 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 4..36 {
            for x in 0..4 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
                img.put_pixel(ox + 28 + x, oy + y, Luma([fg]));
            }
            for x in 14..18 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 18..22 {
            for x in 4..28 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
    }

    fn draw_small_kaishu_stub(img: &mut GrayImage, ox: u32, oy: u32, fg: u8) {
        // 16x16 small regular-script commentary stub
        for x in 0..16 {
            img.put_pixel(ox + x, oy + 2, Luma([fg]));
            img.put_pixel(ox + x, oy + 13, Luma([fg]));
        }
        for y in 2..14 {
            img.put_pixel(ox + 7, oy + y, Luma([fg]));
            img.put_pixel(ox + 8, oy + y, Luma([fg]));
        }
    }

    fn draw_solid_headword_circle(img: &mut GrayImage, cx: i32, cy: i32, r: i32, fg: u8) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    img.put_pixel((cx + dx) as u32, (cy + dy) as u32, Luma([fg]));
                }
            }
        }
    }

    fn draw_x_glyph(img: &mut GrayImage, ox: u32, oy: u32, fg: u8) {
        for i in 0..32u32 {
            for d in 0..4u32 {
                img.put_pixel(ox + (i + d).min(34), oy + i, Luma([fg]));
                img.put_pixel(ox + 34 - (i + d).min(34), oy + i, Luma([fg]));
            }
        }
    }

    #[test]
    fn test_grid_line_removal_and_woodblock_segment_scan() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        let mut page = GrayImage::from_pixel(260, 260, Luma([236]));
        for x in 20..240 {
            for t in 0..2 {
                page.put_pixel(x, 20 + t, Luma([25]));
                page.put_pixel(x, 238 + t, Luma([25]));
            }
        }
        for y in 20..240 {
            for t in 0..2 {
                page.put_pixel(20 + t, y, Luma([25]));
                page.put_pixel(130 + t, y, Luma([25]));
                page.put_pixel(238 + t, y, Luma([25]));
            }
        }
        draw_arch(&mut page, 55, 90, 20);
        draw_x_glyph(&mut page, 170, 90, 20);

        let page_path = pages_dir.join("p-001.png");
        page.save(&page_path).unwrap();

        let mut query = GrayImage::from_pixel(64, 64, Luma([240]));
        draw_arch(&mut query, 16, 14, 20);
        let query_path = dir.path().join("arch_query.png");
        query.save(&query_path).unwrap();

        let cfg = SegmentScanConfig::default();
        let report = scan_woodblock_segments(&pages_dir, &[query_path], &cfg).unwrap();
        assert_eq!(report.pages_scanned, 1);
        assert!(report.components_extracted >= 2);
        let hits = &report.results[0].hits;
        assert!(!hits.is_empty());
        assert!(
            (hits[0].x as isize - 55).abs() <= 10 && (hits[0].y as isize - 90).abs() <= 10,
            "unexpected top hit bbox: {:?}",
            hits[0]
        );
        assert!(hits[0].score > 0.75, "top hit score too low: {}", hits[0].score);
    }

    #[test]
    fn test_filters_crop_box_fill_size_page_range_max_per_page_and_light_polarity() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        // Page 1: upper archaic glyph (y=40), solid black circle headword (y=40, x=175), lower kaishu caption (y=210)
        let mut p1 = GrayImage::from_pixel(260, 280, Luma([236]));
        draw_arch(&mut p1, 45, 40, 20);
        draw_solid_headword_circle(&mut p1, 180, 58, 18, 15);
        draw_small_kaishu_stub(&mut p1, 60, 215, 20);
        draw_arch(&mut p1, 160, 205, 20); // lower-register distractor excluded by crop-box
        p1.save(pages_dir.join("p-001.png")).unwrap();

        // Page 2: two identical arch glyphs to test --max-per-page 1
        let mut p2 = GrayImage::from_pixel(260, 280, Luma([236]));
        draw_arch(&mut p2, 45, 45, 20);
        draw_arch(&mut p2, 160, 45, 20);
        p2.save(pages_dir.join("p-002.png")).unwrap();

        // Page 3: outside --page-to 2 slice
        let mut p3 = GrayImage::from_pixel(260, 280, Luma([236]));
        draw_arch(&mut p3, 80, 50, 20);
        p3.save(pages_dir.join("p-003.png")).unwrap();

        let mut query = GrayImage::from_pixel(64, 64, Luma([240]));
        draw_arch(&mut query, 16, 14, 20);
        let qpath = dir.path().join("q.png");
        query.save(&qpath).unwrap();

        let cfg = SegmentScanConfig {
            min_width: 24,
            max_width: 80,
            min_height: 24,
            max_height: 80,
            max_fill_ratio: 0.48, // rejects solid circle headword (fill ~0.78)
            crop_box: Some(NormalizedCropBox::new(0.0, 0.0, 1.0, 0.55).unwrap()),
            page_from: Some(1),
            page_to: Some(2),
            max_per_page: 1,
            ..Default::default()
        };
        let report = scan_woodblock_segments(&pages_dir, &[qpath.clone()], &cfg).unwrap();
        assert_eq!(report.pages_total_found, 3);
        assert_eq!(report.pages_scanned, 2);
        let hits = &report.results[0].hits;
        // Max 1 hit per page across 2 scanned pages -> exactly 2 hits, both in upper register (y < 154)
        assert_eq!(hits.len(), 2, "hits={hits:?}");
        for h in hits {
            assert!(h.y < 154, "hit outside upper crop-box: {h:?}");
            assert!(h.fill_ratio <= 0.48, "solid circle not filtered: {h:?}");
            assert!(h.w >= 24 && h.h >= 24, "small stub not filtered: {h:?}");
            assert_ne!(h.page, "p-003", "page 3 should be excluded by page_to=2");
        }

        // Now test white-on-black rubbing (`--polarity light`)
        let rub_dir = dir.path().join("rubbings");
        std::fs::create_dir_all(&rub_dir).unwrap();
        let mut rub = GrayImage::from_pixel(220, 220, Luma([24]));
        draw_arch(&mut rub, 90, 80, 235);
        rub.save(rub_dir.join("rub-001.png")).unwrap();

        let rub_cfg = SegmentScanConfig {
            polarity: InkPolarity::Light,
            ..Default::default()
        };
        let rub_report = scan_woodblock_segments(&rub_dir, &[qpath], &rub_cfg).unwrap();
        assert_eq!(rub_report.polarity, "light");
        assert!(!rub_report.results[0].hits.is_empty());
        let top_rub = &rub_report.results[0].hits[0];
        assert!(
            (top_rub.x as isize - 90).abs() <= 10 && (top_rub.y as isize - 80).abs() <= 10,
            "unexpected rubbing hit: {top_rub:?}"
        );
        assert!(top_rub.score > 0.75, "rubbing score too low: {}", top_rub.score);
    }

    fn draw_asymmetric_p(img: &mut GrayImage, ox: u32, oy: u32, fg: u8, mirrored: bool) {
        let w = 32u32;
        let put = |im: &mut GrayImage, lx: u32, ly: u32| {
            let x = if mirrored { w - 1 - lx } else { lx };
            im.put_pixel(ox + x, oy + ly, Luma([fg]));
        };
        for y in 0..36 {
            for x in 0..5 {
                put(img, x, y);
            }
        }
        for y in 0..5 {
            for x in 0..32 {
                put(img, x, y);
            }
        }
        for y in 4..20 {
            for x in 27..32 {
                put(img, x, y);
            }
        }
        for y in 16..20 {
            for x in 0..30 {
                put(img, x, y);
            }
        }
    }

    #[test]
    fn test_segment_scan_mirror_and_contact_sheet() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        let mut page = GrayImage::from_pixel(240, 220, Luma([236]));
        // Mirrored (反書) target glyph on left, distractor X on right
        draw_asymmetric_p(&mut page, 40, 80, 20, true);
        draw_x_glyph(&mut page, 160, 80, 20);
        page.save(pages_dir.join("p-001.png")).unwrap();

        let mut query = GrayImage::from_pixel(64, 64, Luma([240]));
        draw_asymmetric_p(&mut query, 16, 14, 20, false);
        let qpath = dir.path().join("asym_q.png");
        query.save(&qpath).unwrap();

        let cfg = SegmentScanConfig {
            mirror: true,
            top_k: 10,
            ..Default::default()
        };
        let report = scan_woodblock_segments(&pages_dir, &[qpath], &cfg).unwrap();
        assert!(report.mirror);
        let top = &report.results[0].hits[0];
        assert!(top.mirrored, "expected top hit to match mirrored orientation: {top:?}");
        assert!(
            (top.x as isize - 40).abs() <= 10 && top.score > 0.80,
            "unexpected mirrored top hit: {top:?}"
        );

        let sheet_path = dir.path().join("seg_sheet.png");
        let written = render_segment_contact_sheets(&report, &sheet_path, 4, 16).unwrap();
        assert_eq!(written, vec![sheet_path.clone()]);
        assert!(sheet_path.exists());
    }

    #[test]
    fn test_manifest_tsv_loading_and_headword_labeling() {
        let dir = tempdir().unwrap();
        let manifest_path = dir.path().join("manifest.tsv");
        std::fs::write(
            &manifest_path,
            "# comment line\nplate001.jpg\tplate001\t為\t/entry/plate001.htm\nplate002.jpg\tplate002\t長\nshort_key\t德\n",
        )
        .unwrap();

        let map = load_headword_manifest(&manifest_path).unwrap();
        assert_eq!(map.get("plate001").map(String::as_str), Some("為"));
        assert_eq!(map.get("plate002").map(String::as_str), Some("長"));
        assert_eq!(map.get("short_key").map(String::as_str), Some("德"));

        // Verify end-to-end propagation into SegmentHit JSON + save_mask preview
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();
        let mut page = GrayImage::from_pixel(220, 220, Luma([236]));
        draw_arch(&mut page, 60, 70, 20);
        page.save(pages_dir.join("plate001.png")).unwrap();

        let mut query = GrayImage::from_pixel(64, 64, Luma([240]));
        draw_arch(&mut query, 16, 14, 20);
        let qpath = dir.path().join("glyph_q.png");
        query.save(&qpath).unwrap();

        let mask_preview = dir.path().join("glyph_mask.png");
        let cfg = SegmentScanConfig {
            manifest: Some(map),
            save_mask: Some(mask_preview.clone()),
            ..Default::default()
        };
        let report = scan_woodblock_segments(&pages_dir, &[qpath], &cfg).unwrap();
        assert!(mask_preview.exists());
        let top = &report.results[0].hits[0];
        assert_eq!(top.page, "plate001");
        assert_eq!(top.headword.as_deref(), Some("為"));
    }

    fn draw_stacked_radical_glyph(img: &mut GrayImage, ox: u32, oy: u32, gap_px: u32, fg: u8) {
        // Upper crown (36x18): roof bar + side eaves + center crest
        for y in 0..4 {
            for x in 0..36 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 4..18 {
            for x in 0..4 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
                img.put_pixel(ox + 32 + x, oy + y, Luma([fg]));
            }
            for x in 16..20 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        // Lower box with inner bar (36x22) separated by `gap_px` horizontal white gap
        let by = oy + 18 + gap_px;
        for y in 0..4 {
            for x in 2..34 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
        }
        for y in 18..22 {
            for x in 2..34 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
        }
        for y in 4..18 {
            for x in 2..6 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
                img.put_pixel(ox + 28 + x, by + y, Luma([fg]));
            }
        }
        for y in 9..13 {
            for x in 6..30 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
        }
    }

    fn draw_3stack_glyph(img: &mut GrayImage, ox: u32, oy: u32, gap_px: u32, fg: u8) {
        // Top bar (32x12)
        for y in 0..4 {
            for x in 0..32 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 4..12 {
            for x in 14..18 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        // Middle frame (32x14)
        let my = oy + 12 + gap_px;
        for y in 0..4 {
            for x in 2..30 {
                img.put_pixel(ox + x, my + y, Luma([fg]));
                img.put_pixel(ox + x, my + 10 + y, Luma([fg]));
            }
        }
        for y in 4..10 {
            for x in 2..6 {
                img.put_pixel(ox + x, my + y, Luma([fg]));
                img.put_pixel(ox + 24 + x, my + y, Luma([fg]));
            }
        }
        // Bottom trident (32x14)
        let by = my + 14 + gap_px;
        for y in 0..10 {
            for x in 2..6 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
            for x in 14..18 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
            for x in 26..30 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
        }
        for y in 10..14 {
            for x in 2..30 {
                img.put_pixel(ox + x, by + y, Luma([fg]));
            }
        }
    }

    #[test]
    fn test_merge_vgap_merges_stacked_radicals_without_crossing_dividers() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        // Synthetic 3-column woodblock page (360x300) with solid vertical column dividers
        // at x=120 and x=240, plus a horizontal register divider at y=155 across all columns.
        let mut page = GrayImage::from_pixel(360, 300, Luma([236]));
        for y in 16..284 {
            for t in 0..2 {
                page.put_pixel(16 + t, y, Luma([20]));
                page.put_pixel(120 + t, y, Luma([20]));
                page.put_pixel(240 + t, y, Luma([20]));
                page.put_pixel(342 + t, y, Luma([20]));
            }
        }
        for x in 16..344 {
            for t in 0..2 {
                page.put_pixel(x, 16 + t, Luma([20]));
                page.put_pixel(x, 155 + t, Luma([20]));
                page.put_pixel(x, 282 + t, Luma([20]));
            }
        }

        // Column 1 (upper cell): 2-stack glyph split by an 8px white gap (total height 48px at x=50, y=46)
        draw_stacked_radical_glyph(&mut page, 50, 46, 8, 20);

        // Column 2 (upper cell): 3-stack glyph split by two 7px white gaps (total height 54px at x=164, y=44)
        draw_3stack_glyph(&mut page, 164, 44, 7, 20);

        // Column 3: Two separate small boxes separated by the horizontal ruling line at y=155
        // (top box ends at y=151, bottom box starts at y=159 -> 8px gap WITH divider line at y=155!)
        for y in 131..151 {
            for x in 272..308 {
                if !(135..147).contains(&y) || !(276..304).contains(&x) {
                    page.put_pixel(x, y, Luma([20]));
                }
            }
        }
        for y in 159..179 {
            for x in 272..308 {
                if !(163..175).contains(&y) || !(276..304).contains(&x) {
                    page.put_pixel(x, y, Luma([20]));
                }
            }
        }

        let page_path = pages_dir.join("p-001.png");
        page.save(&page_path).unwrap();

        // Query: complete 2-stack glyph + complete 3-stack glyph
        let mut q2 = GrayImage::from_pixel(64, 80, Luma([240]));
        draw_stacked_radical_glyph(&mut q2, 14, 16, 8, 20);
        let q2_path = dir.path().join("q2_stack.png");
        q2.save(&q2_path).unwrap();

        let mut q3 = GrayImage::from_pixel(64, 80, Luma([240]));
        draw_3stack_glyph(&mut q3, 16, 13, 7, 20);
        let q3_path = dir.path().join("q3_stack.png");
        q3.save(&q3_path).unwrap();

        // 1. Without --merge-vgap (default 0, dilate_radius=2): 2-stack & 3-stack glyphs stay shattered
        let cfg_nomerge = SegmentScanConfig {
            dilate_radius: 2,
            merge_vgap: 0,
            max_height: 90,
            ..Default::default()
        };
        let comps_no = segment_page_components(&page_path, &cfg_nomerge).unwrap();
        assert!(
            !comps_no
                .iter()
                .any(|c| c.bbox.x0 >= 30 && c.bbox.x1 <= 115 && c.bbox.height() >= 44),
            "without merge_vgap, 8px-gapped stacked glyph should stay split"
        );

        // 2. With --merge-vgap 10: merges 2-stack AND 3-stack glyphs while respecting dividers!
        let cfg_merge = SegmentScanConfig {
            dilate_radius: 2,
            merge_vgap: 10,
            max_height: 90,
            ..Default::default()
        };
        let comps_yes = segment_page_components(&page_path, &cfg_merge).unwrap();
        // Original halves are preserved AND merged 2-stack (h ~ 48-52) is emitted
        assert!(
            comps_yes
                .iter()
                .any(|c| c.bbox.x0 >= 40 && c.bbox.x1 <= 96 && c.bbox.height() >= 46 && c.bbox.height() <= 58),
            "expected merged 2-stack candidate in Column 1"
        );
        // 3-stack transitive merge (h ~ 54-58) is emitted in Column 2
        assert!(
            comps_yes
                .iter()
                .any(|c| c.bbox.x0 >= 154 && c.bbox.x1 <= 206 && c.bbox.height() >= 52 && c.bbox.height() <= 64),
            "expected merged 3-stack candidate in Column 2"
        );
        // Column 3 boxes across horizontal divider y=155 MUST NOT be merged!
        assert!(
            !comps_yes
                .iter()
                .any(|c| c.bbox.x0 >= 250 && c.bbox.y0 < 150 && c.bbox.y1 > 160),
            "merge_vgap must NOT merge components across a horizontal divider line!"
        );
        // No component should span across a vertical column divider line (x=120 or x=240)
        assert!(
            !comps_yes
                .iter()
                .any(|c| (c.bbox.x0 < 116 && c.bbox.x1 > 125) || (c.bbox.x0 < 236 && c.bbox.x1 > 245)),
            "merge_vgap must NOT merge across vertical column divider lines!"
        );

        // End-to-end scan_woodblock_segments must retrieve both the 2-stack and 3-stack glyphs at #1!
        let report =
            scan_woodblock_segments(&pages_dir, &[q2_path, q3_path], &cfg_merge).unwrap();
        assert_eq!(report.merge_vgap, 10);
        let top2 = &report.results[0].hits[0];
        let top3 = &report.results[1].hits[0];
        assert!(
            top2.score > 0.85 && top2.h >= 46 && (top2.x as isize - 50).abs() <= 6,
            "unexpected top 2-stack hit: {top2:?}"
        );
        assert!(
            top3.score > 0.85 && top3.h >= 52 && (top3.x as isize - 164).abs() <= 6,
            "unexpected top 3-stack hit: {top3:?}"
        );
    }

    #[test]
    fn test_segment_scan_multi_aspect_recovers_narrow_glyph_from_wide_query() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        // Draw a tall narrow arch glyph (22x52, aspect ~0.42) on a woodblock page
        let mut page = GrayImage::from_pixel(220, 220, Luma([236]));
        let draw_sized_arch = |img: &mut GrayImage, ox: u32, oy: u32, gw: u32, gh: u32| {
            let st = (gw / 8).clamp(3, 5);
            for y in 0..st {
                for x in 0..gw {
                    img.put_pixel(ox + x, oy + y, Luma([20]));
                }
            }
            let mx = gw / 2 - st / 2;
            for y in st..gh {
                for dx in 0..st {
                    img.put_pixel(ox + dx, oy + y, Luma([20]));
                    img.put_pixel(ox + gw - st + dx, oy + y, Luma([20]));
                    img.put_pixel(ox + mx + dx, oy + y, Luma([20]));
                }
            }
            let my = gh / 2 - st / 2;
            for y in my..my + st {
                for x in 0..gw {
                    img.put_pixel(ox + x, oy + y, Luma([20]));
                }
            }
        };
        draw_sized_arch(&mut page, 45, 70, 22, 52);
        draw_x_glyph(&mut page, 145, 80, 20);
        page.save(pages_dir.join("p-001.png")).unwrap();

        // Wider hand-painted query (48x52, aspect ~0.92)
        let mut query = GrayImage::from_pixel(72, 72, Luma([240]));
        draw_sized_arch(&mut query, 12, 10, 48, 52);
        let qpath = dir.path().join("wide_q.png");
        query.save(&qpath).unwrap();

        let cfg_lt = SegmentScanConfig {
            mode: MatchMode::Full,
            multi_aspect: false,
            ..Default::default()
        };
        let cfg_ma = SegmentScanConfig {
            mode: MatchMode::Full,
            multi_aspect: true,
            ..Default::default()
        };
        let rep_lt = scan_woodblock_segments(&pages_dir, &[qpath.clone()], &cfg_lt).unwrap();
        let rep_ma = scan_woodblock_segments(&pages_dir, &[qpath], &cfg_ma).unwrap();

        assert!(rep_ma.multi_aspect);
        let arch_lt = rep_lt.results[0]
            .hits
            .iter()
            .find(|h| h.x < 100)
            .unwrap()
            .score;
        let arch_ma = rep_ma.results[0]
            .hits
            .iter()
            .find(|h| h.x < 100)
            .unwrap()
            .score;
        assert!(rep_ma.results[0].hits[0].x < 100);
        assert!(
            arch_ma > arch_lt + 0.15,
            "segment-scan multi_aspect should rescue narrow glyph: multi={arch_ma:.4} vs letterbox={arch_lt:.4}"
        );
    }
}
