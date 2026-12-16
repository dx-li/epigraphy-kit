//! Native-pixel two-pass ink-darkness maps, 5-band false-color contour rendering,
//! Dijkstra maximin (widest-path) stroke-continuity scoring, enclosed-loop openness
//! measurement, and vertical-stem horizontal crossbar & protrusion detection.

use crate::preprocess::{
    extract_grayscale, extract_min_rgb, gaussian_blur_f32, load_image_path, median_f32,
    percentile_f32, GrayImageF32,
};
use anyhow::{anyhow, Context, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::path::Path;

/// 5-band false-color contour thresholds & RGB colors matching Python `DEFAULT_CONTOUR_BANDS`.
pub const CONTOUR_BANDS: [(f32, [u8; 3]); 5] = [
    (0.15, [255, 255, 255]), // white (<15%): bare substrate / open counter
    (0.35, [255, 240, 195]), // cream (15-35%): faint halo / wash
    (0.50, [245, 155, 45]),  // orange (35-50%): weak stroke bridge / pooled wash
    (0.65, [215, 45, 40]),   // red (50-65%): medium stroke body
    (1.01, [15, 15, 15]),    // black (>65%): stroke core
];

/// Configuration for native-pixel background-normalized ink darkness mapping.
#[derive(Clone, Debug)]
pub struct InkMapConfig {
    pub bg_sigma: Option<f32>,
    pub bg_sigma_frac: f32,
    pub substrate_mask_frac: f32,
    pub core_percentile: f64,
    pub min_contrast: f32,
    pub color_mode: bool,
}

impl Default for InkMapConfig {
    fn default() -> Self {
        Self {
            bg_sigma: None,
            bg_sigma_frac: 0.18,
            substrate_mask_frac: 0.25,
            core_percentile: 99.5,
            min_contrast: 8.0,
            color_mode: false,
        }
    }
}

/// Axis-aligned ROI `[x0, y0, x1, y1]` (half-open pixel coordinates).
pub type Roi = [usize; 4];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopOpennessResult {
    pub label: String,
    pub roi: Roi,
    pub min_darkness: f32,
    pub min_xy: [usize; 2],
    pub p10_darkness: f32,
    pub mean_darkness: f32,
    pub max_darkness: f32,
    pub is_open: bool,
    pub classification: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_min_darkness: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_delta: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openness_ratio: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrokeContinuityResult {
    pub label: String,
    pub start: [usize; 2],
    pub end: [usize; 2],
    pub bottleneck_darkness: f32,
    pub bottleneck_xy: [usize; 2],
    pub mean_path_darkness: f32,
    pub path_length: usize,
    pub is_continuous: bool,
    #[serde(skip)]
    pub path: Vec<[usize; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HorizontalBar {
    pub index: usize,
    pub y_center: f32,
    pub y_top: usize,
    pub y_bottom: usize,
    pub thickness: usize,
    pub x_left: usize,
    pub x_right: usize,
    pub width: usize,
    pub left_wing: usize,
    pub right_wing: usize,
    pub mean_darkness: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StemBarProfile {
    pub stem_roi: Roi,
    pub stem_x: usize,
    pub baseline_stem_width: f32,
    pub bar_count: usize,
    pub bars: Vec<HorizontalBar>,
    pub pitches: Vec<f32>,
    pub mean_pitch: Option<f32>,
    pub protrusion_above_bar1_px: usize,
    pub stem_protrudes_above_bar1: bool,
    pub protrusion_below_last_bar_px: usize,
    pub stem_protrudes_below_last_bar: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InkTraceReport {
    pub engine: String,
    pub input: String,
    pub shape: [usize; 2],
    pub loops: Vec<LoopOpennessResult>,
    pub continuities: Vec<StrokeContinuityResult>,
    pub stem_bars: Option<StemBarProfile>,
}

#[inline]
fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

#[inline]
fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn clamp_roi(roi: Roi, height: usize, width: usize) -> Roi {
    let x0 = roi[0].min(width.saturating_sub(1));
    let y0 = roi[1].min(height.saturating_sub(1));
    let x1 = roi[2].min(width).max((x0 + 1).min(width));
    let y1 = roi[3].min(height).max((y0 + 1).min(height));
    [x0, y0, x1, y1]
}

/// Compute a native-pixel two-pass masked Gaussian ink darkness map in `[0, 1]`.
pub fn compute_ink_darkness_map(lum: &GrayImageF32, cfg: &InkMapConfig) -> Result<GrayImageF32> {
    let w = lum.width;
    let h = lum.height;
    if w == 0 || h == 0 {
        return Err(anyhow!("input image is empty"));
    }

    let sigma = cfg
        .bg_sigma
        .unwrap_or_else(|| (w.max(h) as f32 * cfg.bg_sigma_frac).max(3.0));

    let bg0 = gaussian_blur_f32(lum, sigma);
    let diff0: Vec<f32> = bg0
        .data
        .iter()
        .zip(lum.data.iter())
        .map(|(&b, &l)| b - l)
        .collect();

    let p99 = percentile_f32(&diff0, 99.0);
    let (bg, bg_mask): (GrayImageF32, Vec<f32>) = if p99 > 4.0 {
        let thr = p99 * cfg.substrate_mask_frac;
        let mask: Vec<f32> = diff0
            .iter()
            .map(|&d| if d < thr { 1.0 } else { 0.0 })
            .collect();
        let mask_mean = mask.iter().copied().sum::<f32>() / mask.len() as f32;
        if mask_mean > 0.15 {
            let masked_lum = GrayImageF32::from_vec(
                w,
                h,
                lum.data
                    .iter()
                    .zip(mask.iter())
                    .map(|(&l, &m)| l * m)
                    .collect(),
            );
            let mask_img = GrayImageF32::from_vec(w, h, mask.clone());
            let num = gaussian_blur_f32(&masked_lum, sigma);
            let den = gaussian_blur_f32(&mask_img, sigma);
            let bg_data = num
                .data
                .iter()
                .zip(den.data.iter())
                .map(|(&n, &d)| n / (d + 1e-6))
                .collect();
            (GrayImageF32::from_vec(w, h, bg_data), mask)
        } else {
            (bg0, vec![1.0; w * h])
        }
    } else {
        (bg0, vec![1.0; w * h])
    };

    let raw_diff: Vec<f32> = bg
        .data
        .iter()
        .zip(lum.data.iter())
        .map(|(&b, &l)| b - l)
        .collect();

    let substrate_vals: Vec<f32> = raw_diff
        .iter()
        .zip(bg_mask.iter())
        .filter_map(|(&rd, &m)| if m > 0.5 { Some(rd) } else { None })
        .collect();
    let floor = if substrate_vals.is_empty() {
        0.0
    } else {
        median_f32(&substrate_vals)
    };

    let diff: Vec<f32> = raw_diff.iter().map(|&rd| (rd - floor).max(0.0)).collect();
    let core = percentile_f32(&diff, cfg.core_percentile);
    if core < cfg.min_contrast {
        return Ok(GrayImageF32::zeros(w, h));
    }

    let inv_core = 1.0 / core;
    let norm_data = diff.iter().map(|&d| (d * inv_core).clamp(0.0, 1.0)).collect();
    Ok(GrayImageF32::from_vec(w, h, norm_data))
}

/// Convenience loader: load an image from disk and compute its ink darkness map.
pub fn compute_ink_darkness_from_path(path: &Path, cfg: &InkMapConfig) -> Result<GrayImageF32> {
    let img = load_image_path(path)?;
    let lum = if cfg.color_mode {
        extract_min_rgb(&img)
    } else {
        extract_grayscale(&img)
    };
    compute_ink_darkness_map(&lum, cfg)
}

/// Measure enclosed-counter / loop openness inside `loop_roi`.
pub fn measure_loop_openness(
    darkness: &GrayImageF32,
    loop_roi: Roi,
    reference_rois: &[Roi],
    open_threshold: f32,
    pooled_threshold: f32,
    label: &str,
) -> LoopOpennessResult {
    let roi = clamp_roi(loop_roi, darkness.height, darkness.width);
    let [x0, y0, x1, y1] = roi;

    let mut vals = Vec::with_capacity((x1 - x0) * (y1 - y0));
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let mut min_xy = [x0, y0];
    let mut sum = 0.0f64;

    for y in y0..y1 {
        for x in x0..x1 {
            let v = darkness.get(x, y);
            vals.push(v);
            sum += v as f64;
            if v < min_val {
                min_val = v;
                min_xy = [x, y];
            }
            if v > max_val {
                max_val = v;
            }
        }
    }

    let p10 = percentile_f32(&vals, 10.0);
    let mean_val = (sum / vals.len().max(1) as f64) as f32;

    let (ref_min_darkness, contrast_delta, openness_ratio) = if !reference_rois.is_empty() {
        let mut rmins = Vec::with_capacity(reference_rois.len());
        for &rroi in reference_rois {
            let [rx0, ry0, rx1, ry1] = clamp_roi(rroi, darkness.height, darkness.width);
            let mut rm = f32::INFINITY;
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    rm = rm.min(darkness.get(x, y));
                }
            }
            rmins.push(rm);
        }
        let rmed = median_f32(&rmins);
        let delta = min_val - rmed;
        let ratio = (1.0 - min_val) / (1.0 - rmed).max(1e-6);
        (Some(round4(rmed)), Some(round4(delta)), Some(round4(ratio)))
    } else {
        (None, None, None)
    };

    let (classification, is_open) = if min_val <= open_threshold {
        ("open_counter".to_string(), true)
    } else if min_val <= pooled_threshold {
        ("semi_open".to_string(), false)
    } else {
        ("pooled_ink".to_string(), false)
    };

    LoopOpennessResult {
        label: label.to_string(),
        roi,
        min_darkness: round4(min_val),
        min_xy,
        p10_darkness: round4(p10),
        mean_darkness: round4(mean_val),
        max_darkness: round4(max_val),
        is_open,
        classification,
        ref_min_darkness,
        contrast_delta,
        openness_ratio,
    }
}

#[derive(Clone, Copy, Debug)]
struct MaximinState {
    bottleneck: f32,
    steps: u32,
    x: usize,
    y: usize,
}

impl PartialEq for MaximinState {
    fn eq(&self, other: &Self) -> bool {
        self.bottleneck.to_bits() == other.bottleneck.to_bits()
            && self.steps == other.steps
            && self.x == other.x
            && self.y == other.y
    }
}

impl Eq for MaximinState {}

impl Ord for MaximinState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap on bottleneck, tie-break by fewer steps
        self.bottleneck
            .total_cmp(&other.bottleneck)
            .then_with(|| other.steps.cmp(&self.steps))
    }
}

impl PartialOrd for MaximinState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Dijkstra maximin (widest-path) stroke-continuity search between two native pixel coordinates.
pub fn score_stroke_continuity(
    darkness: &GrayImageF32,
    start: [usize; 2],
    end: [usize; 2],
    connectivity: u8,
    continuous_threshold: f32,
    roi: Option<Roi>,
    label: &str,
) -> Result<StrokeContinuityResult> {
    if connectivity != 4 && connectivity != 8 {
        return Err(anyhow!("connectivity must be 4 or 8, got {connectivity}"));
    }
    let w = darkness.width;
    let h = darkness.height;
    let [sx, sy] = start;
    let [ex, ey] = end;
    if sx >= w || sy >= h {
        return Err(anyhow!("start {start:?} out of bounds for {w}x{h}"));
    }
    if ex >= w || ey >= h {
        return Err(anyhow!("end {end:?} out of bounds for {w}x{h}"));
    }

    let [rx0, ry0, rx1, ry1] = match roi {
        Some(r) => {
            let c = clamp_roi(r, h, w);
            if !(c[0] <= sx && sx < c[2] && c[1] <= sy && sy < c[3]
                && c[0] <= ex && ex < c[2] && c[1] <= ey && ey < c[3])
            {
                return Err(anyhow!("start and end must lie inside roi"));
            }
            c
        }
        None => [0, 0, w, h],
    };

    if sx == ex && sy == ey {
        let v = darkness.get(sx, sy);
        return Ok(StrokeContinuityResult {
            label: label.to_string(),
            start,
            end,
            bottleneck_darkness: round4(v),
            bottleneck_xy: start,
            mean_path_darkness: round4(v),
            path_length: 1,
            is_continuous: v >= continuous_threshold,
            path: vec![start],
        });
    }

    let sub_w = rx1 - rx0;
    let sub_h = ry1 - ry0;
    let lsx = sx - rx0;
    let lsy = sy - ry0;
    let lex = ex - rx0;
    let ley = ey - ry0;

    let mut best_bn = vec![-1.0f32; sub_w * sub_h];
    let mut best_steps = vec![u32::MAX; sub_w * sub_h];
    let mut parent = vec![-1i32; sub_w * sub_h];

    let start_val = darkness.get(sx, sy);
    best_bn[lsy * sub_w + lsx] = start_val;
    best_steps[lsy * sub_w + lsx] = 0;

    let dirs_8: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];
    let neighbors = if connectivity == 8 {
        &dirs_8[..]
    } else {
        &dirs_8[..4]
    };

    let mut heap = BinaryHeap::new();
    heap.push(MaximinState {
        bottleneck: start_val,
        steps: 0,
        x: lsx,
        y: lsy,
    });

    while let Some(cur) = heap.pop() {
        let cidx = cur.y * sub_w + cur.x;
        if cur.bottleneck < best_bn[cidx] - 1e-7 {
            continue;
        }
        if (cur.bottleneck - best_bn[cidx]).abs() <= 1e-7 && cur.steps > best_steps[cidx] {
            continue;
        }
        if cur.x == lex && cur.y == ley {
            break;
        }

        let next_steps = cur.steps + 1;
        for &(dy, dx) in neighbors {
            let ny = cur.y as isize + dy;
            let nx = cur.x as isize + dx;
            if ny < 0 || ny >= sub_h as isize || nx < 0 || nx >= sub_w as isize {
                continue;
            }
            let nyu = ny as usize;
            let nxu = nx as usize;
            let nidx = nyu * sub_w + nxu;
            let cand_bn = cur.bottleneck.min(darkness.get(rx0 + nxu, ry0 + nyu));
            let prev_bn = best_bn[nidx];
            if cand_bn > prev_bn + 1e-7
                || ((cand_bn - prev_bn).abs() <= 1e-7 && next_steps < best_steps[nidx])
            {
                best_bn[nidx] = cand_bn;
                best_steps[nidx] = next_steps;
                parent[nidx] = cidx as i32;
                heap.push(MaximinState {
                    bottleneck: cand_bn,
                    steps: next_steps,
                    x: nxu,
                    y: nyu,
                });
            }
        }
    }

    let mut path_rev = Vec::new();
    let mut cx = lex;
    let mut cy = ley;
    loop {
        path_rev.push([rx0 + cx, ry0 + cy]);
        if cx == lsx && cy == lsy {
            break;
        }
        let p = parent[cy * sub_w + cx];
        if p < 0 {
            break;
        }
        let pu = p as usize;
        cy = pu / sub_w;
        cx = pu % sub_w;
    }
    path_rev.reverse();

    let mut min_v = f32::INFINITY;
    let mut min_pt = path_rev[0];
    let mut sum_v = 0.0f64;
    for &pt in &path_rev {
        let v = darkness.get(pt[0], pt[1]);
        sum_v += v as f64;
        if v < min_v {
            min_v = v;
            min_pt = pt;
        }
    }
    let mean_v = (sum_v / path_rev.len().max(1) as f64) as f32;

    Ok(StrokeContinuityResult {
        label: label.to_string(),
        start,
        end,
        bottleneck_darkness: round4(min_v),
        bottleneck_xy: min_pt,
        mean_path_darkness: round4(mean_v),
        path_length: path_rev.len(),
        is_continuous: min_v >= continuous_threshold,
        path: path_rev,
    })
}

/// Detect horizontal crossbars along a vertical stem ROI and measure stem protrusion.
#[allow(clippy::too_many_arguments)]
pub fn detect_horizontal_bars(
    darkness: &GrayImageF32,
    stem_roi: Option<Roi>,
    darkness_threshold: f32,
    min_bar_width_ratio: f32,
    min_bar_width_px: usize,
    min_bar_height_px: usize,
    merge_gap_px: usize,
    min_protrusion_px: usize,
) -> StemBarProfile {
    let w = darkness.width;
    let h = darkness.height;
    let roi = stem_roi
        .map(|r| clamp_roi(r, h, w))
        .unwrap_or([0, 0, w, h]);
    let [x0, y0, x1, y1] = roi;
    let roi_h = y1 - y0;
    let roi_w = x1 - x0;

    // Identify dominant vertical stem column within stem_roi
    let mut best_col = x0;
    let mut best_score = f32::NEG_INFINITY;
    for x in x0..x1 {
        let mut dark_cnt = 0usize;
        let mut sum_v = 0.0f32;
        for y in y0..y1 {
            let v = darkness.get(x, y);
            if v >= darkness_threshold {
                dark_cnt += 1;
            }
            sum_v += v;
        }
        let sc = (dark_cnt as f32 / roi_h.max(1) as f32) * 0.6
            + (sum_v / roi_h.max(1) as f32) * 0.4;
        if sc > best_score {
            best_score = sc;
            best_col = x;
        }
    }
    let stem_x = best_col;
    let _ = roi_w;

    // Measure contiguous horizontal ink run intersecting stem_x on each row
    let mut row_runs: Vec<Option<(usize, usize, usize, f32)>> = Vec::with_capacity(roi_h);
    let mut stem_present = vec![false; roi_h];

    for (idx, y) in (y0..y1).enumerate() {
        let seed_x = if darkness.get(stem_x, y) >= darkness_threshold {
            Some(stem_x)
        } else if stem_x > x0 && darkness.get(stem_x - 1, y) >= darkness_threshold {
            Some(stem_x - 1)
        } else if stem_x + 1 < x1 && darkness.get(stem_x + 1, y) >= darkness_threshold {
            Some(stem_x + 1)
        } else {
            None
        };

        let sx = match seed_x {
            Some(v) => v,
            None => {
                row_runs.push(None);
                continue;
            }
        };

        stem_present[idx] = true;
        let mut lx = sx;
        while lx > x0 && darkness.get(lx - 1, y) >= darkness_threshold {
            lx -= 1;
        }
        let mut rx = sx + 1;
        while rx < x1 && darkness.get(rx, y) >= darkness_threshold {
            rx += 1;
        }
        let run_w = rx - lx;
        let mut mean_d = 0.0f32;
        for x in lx..rx {
            mean_d += darkness.get(x, y);
        }
        mean_d /= run_w.max(1) as f32;
        row_runs.push(Some((lx, rx, run_w, mean_d)));
    }

    let present_widths: Vec<f32> = row_runs
        .iter()
        .filter_map(|r| r.map(|(_, _, rw, _)| rw as f32))
        .collect();
    if present_widths.is_empty() {
        return StemBarProfile {
            stem_roi: roi,
            stem_x,
            baseline_stem_width: 0.0,
            bar_count: 0,
            bars: Vec::new(),
            pitches: Vec::new(),
            mean_pitch: None,
            protrusion_above_bar1_px: 0,
            stem_protrudes_above_bar1: false,
            protrusion_below_last_bar_px: 0,
            stem_protrudes_below_last_bar: false,
        };
    }

    let baseline_stem_width = percentile_f32(&present_widths, 25.0).max(1.0);
    let width_thresh = (min_bar_width_px as f32).max(baseline_stem_width * min_bar_width_ratio);

    let mut bar_flags: Vec<bool> = row_runs
        .iter()
        .map(|r| matches!(r, Some((_, _, rw, _)) if (*rw as f32) >= width_thresh))
        .collect();

    // Bridge tiny vertical gaps within a single thick bar
    if merge_gap_px > 0 && bar_flags.len() > 2 {
        let true_indices: Vec<usize> = bar_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| if f { Some(i) } else { None })
            .collect();
        for win in true_indices.windows(2) {
            let gap = win[1] - win[0] - 1;
            if gap > 0 && gap <= merge_gap_px {
                for f in &mut bar_flags[win[0] + 1..win[1]] {
                    *f = true;
                }
            }
        }
    }

    let mut bars = Vec::new();
    let n_rows = row_runs.len();
    let mut i = 0usize;
    while i < n_rows {
        if !bar_flags[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n_rows && bar_flags[j] {
            j += 1;
        }
        let thickness = j - i;
        if thickness >= min_bar_height_px {
            let valid_runs: Vec<(usize, usize, usize, f32)> =
                row_runs[i..j].iter().filter_map(|&r| r).collect();
            if !valid_runs.is_empty() {
                let xl = valid_runs.iter().map(|r| r.0).min().unwrap();
                let xr = valid_runs.iter().map(|r| r.1).max().unwrap();
                let mean_d =
                    valid_runs.iter().map(|r| r.3).sum::<f32>() / valid_runs.len() as f32;
                let y_top = y0 + i;
                let y_bottom = y0 + j;
                let y_center = (y_top + y_bottom - 1) as f32 / 2.0;
                bars.push(HorizontalBar {
                    index: bars.len() + 1,
                    y_center: round2(y_center),
                    y_top,
                    y_bottom,
                    thickness,
                    x_left: xl,
                    x_right: xr,
                    width: xr - xl,
                    left_wing: stem_x.saturating_sub(xl),
                    right_wing: xr.saturating_sub(1).saturating_sub(stem_x),
                    mean_darkness: round4(mean_d),
                });
            }
        }
        i = j;
    }

    let pitches: Vec<f32> = bars
        .windows(2)
        .map(|w| round2(w[1].y_center - w[0].y_center))
        .collect();
    let mean_pitch = if pitches.is_empty() {
        None
    } else {
        Some(round2(pitches.iter().sum::<f32>() / pitches.len() as f32))
    };

    let mut protrusion_above = 0usize;
    let mut protrusion_below = 0usize;
    if let (Some(first), Some(last)) = (bars.first(), bars.last()) {
        let mut k = (first.y_top - y0) as isize - 1;
        while k >= 0 && stem_present[k as usize] {
            protrusion_above += 1;
            k -= 1;
        }
        let mut k = last.y_bottom - y0;
        while k < n_rows && stem_present[k] {
            protrusion_below += 1;
            k += 1;
        }
    }

    StemBarProfile {
        stem_roi: roi,
        stem_x,
        baseline_stem_width: round2(baseline_stem_width),
        bar_count: bars.len(),
        bars,
        pitches,
        mean_pitch,
        protrusion_above_bar1_px: protrusion_above,
        stem_protrudes_above_bar1: protrusion_above >= min_protrusion_px,
        protrusion_below_last_bar_px: protrusion_below,
        stem_protrudes_below_last_bar: protrusion_below >= min_protrusion_px,
    }
}

/// Render a 5-band false-color contour PNG with optional ROI boxes, Dijkstra paths, and crossbars.
pub fn render_ink_contours(
    darkness: &GrayImageF32,
    scale: usize,
    overlay_rois: &[Roi],
    overlay_paths: &[&[[usize; 2]]],
    overlay_bars: &[HorizontalBar],
    out_path: &Path,
) -> Result<()> {
    let sc = scale.max(1);
    let out_w = (darkness.width * sc) as u32;
    let out_h = (darkness.height * sc) as u32;
    let mut img = RgbImage::new(out_w, out_h);

    for y in 0..darkness.height {
        for x in 0..darkness.width {
            let v = darkness.get(x, y);
            let mut color = CONTOUR_BANDS[4].1;
            for &(upper, rgb) in &CONTOUR_BANDS {
                if v < upper {
                    color = rgb;
                    break;
                }
            }
            let px = Rgb(color);
            let bx = (x * sc) as u32;
            let by = (y * sc) as u32;
            for dy in 0..sc as u32 {
                for dx in 0..sc as u32 {
                    img.put_pixel(bx + dx, by + dy, px);
                }
            }
        }
    }

    // Draw ROI rectangles (green)
    let stroke_w = (sc / 2).max(1) as i32;
    for &[x0, y0, x1, y1] in overlay_rois {
        let rx0 = (x0 * sc) as i32;
        let ry0 = (y0 * sc) as i32;
        let rx1 = ((x1 * sc).saturating_sub(1)).max(x0 * sc) as i32;
        let ry1 = ((y1 * sc).saturating_sub(1)).max(y0 * sc) as i32;
        draw_rect_outline(&mut img, rx0, ry0, rx1, ry1, stroke_w, Rgb([0, 150, 70]));
    }

    // Draw detected crossbars (blue)
    for bar in overlay_bars {
        let yc = ((bar.y_center + 0.5) * sc as f32).round() as i32;
        let lx = (bar.x_left * sc) as i32;
        let rx = (bar.x_right * sc) as i32;
        draw_thick_line(&mut img, lx, yc, rx, yc, stroke_w, Rgb([0, 120, 220]));
    }

    // Draw Dijkstra paths (cyan) + endpoints (royal blue)
    for &path in overlay_paths {
        for win in path.windows(2) {
            let p0x = ((win[0][0] as f32 + 0.5) * sc as f32) as i32;
            let p0y = ((win[0][1] as f32 + 0.5) * sc as f32) as i32;
            let p1x = ((win[1][0] as f32 + 0.5) * sc as f32) as i32;
            let p1y = ((win[1][1] as f32 + 0.5) * sc as f32) as i32;
            draw_thick_line(&mut img, p0x, p0y, p1x, p1y, stroke_w, Rgb([0, 210, 235]));
        }
        if let (Some(first), Some(last)) = (path.first(), path.last()) {
            let r = ((sc / 2) + 1).max(2) as i32;
            for pt in [first, last] {
                let cx = ((pt[0] as f32 + 0.5) * sc as f32) as i32;
                let cy = ((pt[1] as f32 + 0.5) * sc as f32) as i32;
                draw_filled_disk(&mut img, cx, cy, r, Rgb([30, 80, 240]));
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    img.save(out_path)
        .with_context(|| format!("failed to save ink contour PNG: {}", out_path.display()))?;
    Ok(())
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    width: i32,
    color: Rgb<u8>,
) {
    draw_thick_line(img, x0, y0, x1, y0, width, color);
    draw_thick_line(img, x0, y1, x1, y1, width, color);
    draw_thick_line(img, x0, y0, x0, y1, width, color);
    draw_thick_line(img, x1, y0, x1, y1, width, color);
}

fn draw_thick_line(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    width: i32,
    color: Rgb<u8>,
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    let r = (width / 2).max(0);
    let (w, h) = (img.width() as i32, img.height() as i32);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let cy = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let px = cx + dx;
                let py = cy + dy;
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

fn draw_filled_disk(img: &mut RgbImage, cx: i32, cy: i32, r: i32, color: Rgb<u8>) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                let px = cx + dx;
                let py = cy + dy;
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_ink_darkness_loop_continuity_and_crossbars() {
        // Synthetic 80x80 glyph with vertical stem, 2 crossbars, and open substrate corner
        let mut lum = GrayImageF32::from_vec(80, 80, vec![235.0; 80 * 80]);
        for y in 8..72 {
            for x in 38..42 {
                lum.set(x, y, 25.0);
            }
        }
        for y in 24..28 {
            for x in 24..56 {
                lum.set(x, y, 25.0);
            }
        }
        for y in 46..50 {
            for x in 20..60 {
                lum.set(x, y, 25.0);
            }
        }

        let dark = compute_ink_darkness_map(&lum, &InkMapConfig::default()).unwrap();
        assert!(dark.get(40, 40) > 0.8);
        assert!(dark.get(12, 12) < 0.15);

        let lp = measure_loop_openness(&dark, [10, 10, 20, 20], &[[60, 60, 70, 70]], 0.20, 0.35, "open");
        assert!(lp.is_open);
        assert_eq!(lp.classification, "open_counter");

        let cont_ok = score_stroke_continuity(&dark, [40, 12], [40, 65], 8, 0.35, None, "stem").unwrap();
        assert!(cont_ok.is_continuous);
        assert!(cont_ok.bottleneck_darkness > 0.8);

        let cont_broken = score_stroke_continuity(&dark, [12, 12], [40, 40], 8, 0.35, None, "gap").unwrap();
        assert!(!cont_broken.is_continuous);

        let profile = detect_horizontal_bars(&dark, Some([15, 4, 65, 76]), 0.35, 1.6, 5, 1, 1, 2);
        assert_eq!(profile.bar_count, 2);
        assert!(profile.stem_protrudes_above_bar1);
        assert!(profile.stem_protrudes_below_last_bar);

        let dir = tempdir().unwrap();
        let out_png = dir.path().join("contours.png");
        render_ink_contours(
            &dark,
            2,
            &[lp.roi, profile.stem_roi],
            &[&cont_ok.path],
            &profile.bars,
            &out_png,
        )
        .unwrap();
        assert!(out_png.exists());
    }
}
