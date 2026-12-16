//! Fast connected-component woodblock page glyph segmenter with run-length grid-line
//! removal, morphological dilation, component extraction, and parallel `rayon`
//! 4-orientation descriptor matching against query glyphs.

use crate::codh::extract_query_mask_from_path;
use crate::descriptor::{
    build_query_descriptors, compute_glyph_descriptor, score_candidate, DescriptorConfig,
    MatchMode, QueryDescriptors,
};
use crate::preprocess::{
    dilate_binary_box, extract_grayscale, extract_woodblock_page_ink, load_image_path, BBox,
    BinarizeConfig, BinaryMask,
};
use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use walkdir::WalkDir;

const PAGE_EXTENSIONS: [&str; 7] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"];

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
    pub min_comp_dim: usize,
    pub max_comp_dim: usize,
    pub min_ink_pixels: usize,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub mode: MatchMode,
    pub top_k: usize,
    pub color_query: bool,
    pub descriptor: DescriptorConfig,
    pub binarize: BinarizeConfig,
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
            min_comp_dim: 14,
            max_comp_dim: 220,
            min_ink_pixels: 24,
            max_fill_ratio: 0.65,
            min_aspect: 0.25,
            max_aspect: 4.0,
            mode: MatchMode::Balanced,
            top_k: 50,
            color_query: false,
            descriptor: DescriptorConfig::default(),
            binarize: BinarizeConfig::default(),
        }
    }
}

/// A segmented candidate glyph region on a woodblock page.
#[derive(Clone, Debug)]
pub struct SegmentedComponent {
    pub bbox: BBox,
    pub ink_pixels: usize,
    pub mask: BinaryMask,
}

/// Single matched glyph hit from `segment-scan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentHit {
    pub page: String,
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
    pub ink_pixels: usize,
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
    pub pages_scanned: usize,
    pub components_extracted: usize,
    pub elapsed_ms: f64,
    pub pages_per_sec: f64,
    pub results: Vec<QuerySegmentResults>,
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
    let w = mask.width;
    let h = mask.height;
    let mut is_line = vec![0u8; w * h];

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
                        is_line[y * w + lx] = 1;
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
                        is_line[ly * w + x] = 1;
                    }
                }
            }
        }
    }

    let data = mask
        .data
        .iter()
        .zip(is_line.iter())
        .map(|(&m, &l)| if m != 0 && l == 0 { 1u8 } else { 0u8 })
        .collect();

    BinaryMask {
        width: w,
        height: h,
        data,
    }
}

/// Segment candidate glyph components from a single woodblock page image.
pub fn segment_page_components(
    page_path: &Path,
    cfg: &SegmentScanConfig,
) -> Result<Vec<SegmentedComponent>> {
    let img = load_image_path(page_path)?;
    let lum = extract_grayscale(&img);
    let ink = extract_woodblock_page_ink(
        &lum,
        cfg.bg_sigma,
        cfg.noise_floor,
        cfg.contrast_scale,
        cfg.margin_px,
        cfg.margin_px,
        cfg.margin_px,
        cfg.margin_px,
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
        .min(((w as f32 * cfg.min_hline_frac) as usize).max(24));
    let min_vline = cfg
        .min_vline_px
        .min(((h as f32 * cfg.min_vline_frac) as usize).max(24));
    let clean = remove_grid_lines(&raw_bin, min_hline, min_vline);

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

            let bbox = BBox {
                x0: min_x,
                y0: min_y,
                x1: max_x + 1,
                y1: max_y + 1,
            };
            let bw = bbox.width();
            let bh = bbox.height();
            if bw < cfg.min_comp_dim
                || bh < cfg.min_comp_dim
                || bw > cfg.max_comp_dim
                || bh > cfg.max_comp_dim
            {
                continue;
            }
            let aspect = bw as f32 / bh as f32;
            if aspect < cfg.min_aspect || aspect > cfg.max_aspect {
                continue;
            }

            // Extract sharp, un-dilated ink crop inside bbox
            let crop = clean.crop(bbox);
            let ink_pixels = crop.count_ones();
            if ink_pixels < cfg.min_ink_pixels {
                continue;
            }
            let fill = ink_pixels as f32 / (bw * bh) as f32;
            if fill > cfg.max_fill_ratio {
                continue;
            }

            components.push(SegmentedComponent {
                bbox,
                ink_pixels,
                mask: crop,
            });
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

/// Scan a directory of woodblock pages in parallel, extracting candidate components and matching
/// them against one or more query glyphs via 4-orientation descriptors.
pub fn scan_woodblock_segments(
    pages_dir: &Path,
    query_paths: &[PathBuf],
    cfg: &SegmentScanConfig,
) -> Result<SegmentScanReport> {
    let t0 = Instant::now();
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }

    let pages = collect_page_images(pages_dir)?;
    if pages.is_empty() {
        return Err(anyhow!(
            "no page images found in directory: {}",
            pages_dir.display()
        ));
    }

    // Prepare shifted query descriptors for all query glyphs
    let mut queries: Vec<(PathBuf, String, QueryDescriptors)> = Vec::with_capacity(query_paths.len());
    for qp in query_paths {
        let qmask = extract_query_mask_from_path(qp, cfg.color_query, &cfg.binarize)?;
        let qdesc = build_query_descriptors(&qmask, &cfg.descriptor)
            .ok_or_else(|| anyhow!("query glyph has too few pixels: {}", qp.display()))?;
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();
        queries.push((qp.clone(), qname, qdesc));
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
            let page_str = page_path.to_string_lossy().to_string();

            for comp in comps {
                let desc = match compute_glyph_descriptor(&comp.mask, &cfg.descriptor) {
                    Some(d) => d,
                    None => continue,
                };
                for (q_idx, (_, _, qdesc)) in queries.iter().enumerate() {
                    let bd = score_candidate(
                        qdesc,
                        &desc,
                        cfg.mode,
                        cfg.descriptor.aspect_tolerance,
                        cfg.descriptor.aspect_penalty,
                    );
                    local_map.entry(q_idx).or_default().push(SegmentHit {
                        page: page_name.clone(),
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
                        ink_pixels: comp.ink_pixels,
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
    for ((qp, qname, _), mut hits) in queries.into_iter().zip(merged.into_iter()) {
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(cfg.top_k);
        results.push(QuerySegmentResults {
            query: qp.to_string_lossy().to_string(),
            query_name: qname,
            hits,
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
        pages_scanned,
        components_extracted,
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        pages_per_sec: (pps * 10.0).round() / 10.0,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};
    use tempfile::tempdir;

    fn draw_arch(img: &mut GrayImage, ox: u32, oy: u32) {
        // 32x36 arch glyph
        for y in 0..4 {
            for x in 0..32 {
                img.put_pixel(ox + x, oy + y, Luma([20]));
            }
        }
        for y in 4..36 {
            for x in 0..4 {
                img.put_pixel(ox + x, oy + y, Luma([20]));
                img.put_pixel(ox + 28 + x, oy + y, Luma([20]));
            }
            for x in 14..18 {
                img.put_pixel(ox + x, oy + y, Luma([20]));
            }
        }
        for y in 18..22 {
            for x in 4..28 {
                img.put_pixel(ox + x, oy + y, Luma([20]));
            }
        }
    }

    fn draw_x_glyph(img: &mut GrayImage, ox: u32, oy: u32) {
        for i in 0..32u32 {
            for d in 0..4u32 {
                img.put_pixel(ox + (i + d).min(34), oy + i, Luma([20]));
                img.put_pixel(ox + 34 - (i + d).min(34), oy + i, Luma([20]));
            }
        }
    }

    #[test]
    fn test_grid_line_removal_and_woodblock_segment_scan() {
        let dir = tempdir().unwrap();
        let pages_dir = dir.path().join("pages");
        std::fs::create_dir_all(&pages_dir).unwrap();

        // Build a synthetic ruled woodblock page (260x260) with border frame, vertical divider, and 2 glyphs
        let mut page = GrayImage::from_pixel(260, 260, Luma([236]));
        // Top & bottom border lines
        for x in 20..240 {
            for t in 0..2 {
                page.put_pixel(x, 20 + t, Luma([25]));
                page.put_pixel(x, 238 + t, Luma([25]));
            }
        }
        // Vertical frame & column divider lines
        for y in 20..240 {
            for t in 0..2 {
                page.put_pixel(20 + t, y, Luma([25]));
                page.put_pixel(130 + t, y, Luma([25]));
                page.put_pixel(238 + t, y, Luma([25]));
            }
        }
        // Target arch glyph in left column (x=55, y=90) and distractor X glyph in right column (x=170, y=90)
        draw_arch(&mut page, 55, 90);
        draw_x_glyph(&mut page, 170, 90);

        let page_path = pages_dir.join("p-001.png");
        page.save(&page_path).unwrap();

        // Standalone query image
        let mut query = GrayImage::from_pixel(64, 64, Luma([240]));
        draw_arch(&mut query, 16, 14);
        let query_path = dir.path().join("arch_query.png");
        query.save(&query_path).unwrap();

        let cfg = SegmentScanConfig::default();
        let report = scan_woodblock_segments(&pages_dir, &[query_path], &cfg).unwrap();
        assert_eq!(report.pages_scanned, 1);
        assert!(report.components_extracted >= 2);
        let hits = &report.results[0].hits;
        assert!(!hits.is_empty());
        // Top hit must localize the target arch glyph around (55, 90)
        assert!(
            (hits[0].x as isize - 55).abs() <= 10 && (hits[0].y as isize - 90).abs() <= 10,
            "unexpected top hit bbox: {:?}",
            hits[0]
        );
        assert!(hits[0].score > 0.75, "top hit score too low: {}", hits[0].score);
    }
}
