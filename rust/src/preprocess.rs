//! Illumination-compensated ink extraction, vermilion-aware `min(R,G,B)` channel loading,
//! adaptive percentile normalization, tight-bbox square resizing, and pure-Rust
//! Zhang-Suen / Guo-Hall morphological skeletonization.

use anyhow::{Context, Result};
use image::DynamicImage;
use std::collections::VecDeque;
use std::path::Path;

/// 2D single-channel floating-point image stored in row-major order.
#[derive(Clone, Debug)]
pub struct GrayImageF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl GrayImageF32 {
    #[inline]
    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    #[inline]
    pub fn from_vec(width: usize, height: usize, data: Vec<f32>) -> Self {
        assert_eq!(width * height, data.len());
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, val: f32) {
        self.data[y * self.width + x] = val;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.data.iter().map(|&v| v as f64).sum();
        (sum / self.data.len() as f64) as f32
    }
}

/// 2D binary foreground mask (`0` = background, `1` = foreground) in row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryMask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl BinaryMask {
    #[inline]
    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; width * height],
        }
    }

    #[inline]
    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(width * height, data.len());
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.width + x] != 0
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, val: bool) {
        self.data[y * self.width + x] = if val { 1 } else { 0 };
    }

    pub fn count_ones(&self) -> usize {
        self.data.iter().map(|&v| (v != 0) as usize).sum()
    }

    pub fn to_f32(&self) -> GrayImageF32 {
        let data = self
            .data
            .iter()
            .map(|&v| if v != 0 { 1.0f32 } else { 0.0f32 })
            .collect();
        GrayImageF32 {
            width: self.width,
            height: self.height,
            data,
        }
    }

    pub fn crop(&self, bbox: BBox) -> BinaryMask {
        let w = bbox.width();
        let h = bbox.height();
        let mut out = BinaryMask::zeros(w, h);
        for y in 0..h {
            let src_start = (bbox.y0 + y) * self.width + bbox.x0;
            let dst_start = y * w;
            out.data[dst_start..dst_start + w]
                .copy_from_slice(&self.data[src_start..src_start + w]);
        }
        out
    }

    /// Return a horizontally mirrored (`反書`, left-right flipped) copy of the mask.
    pub fn flip_horizontal(&self) -> BinaryMask {
        let w = self.width;
        let h = self.height;
        let mut out = BinaryMask::zeros(w, h);
        for y in 0..h {
            let src_row = &self.data[y * w..(y + 1) * w];
            let dst_row = &mut out.data[y * w..(y + 1) * w];
            for x in 0..w {
                dst_row[w - 1 - x] = src_row[x];
            }
        }
        out
    }
}

/// Half-open 2D bounding box `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BBox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl BBox {
    #[inline]
    pub fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub fn area(&self) -> usize {
        self.width() * self.height()
    }
}

/// Thinning algorithm selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinningMethod {
    ZhangSuen,
    GuoHall,
}

/// Preprocessing configuration for stroke de-pooling (`--dog` / `--ridge`), dynamic-range-compressed
/// chromatic binarization (`--soft-binarize`), optional border-touching shadow rejection
/// (`--drop-border-components`), and optional morphological box closing (`--close-radius`).
///
/// DoG suppresses broad pooled ink blobs and uneven background illumination while preserving
/// closely spaced dark stroke ridges (common in underglaze porcelain, wet brush, or heavy rubbings).
/// `drop_border_components` discards 8-connected components touching the image boundary when
/// interior ink remains `>= 15%` of pre-drop total ink.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreprocessConfig {
    pub dog: bool,
    pub dog_sigma_small: f32,
    pub dog_sigma_large: f32,
    pub drop_border_components: bool,
    pub soft_binarize: bool,
    pub close_radius: usize,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            dog: false,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            drop_border_components: false,
            soft_binarize: false,
            close_radius: 0,
        }
    }
}

impl PreprocessConfig {
    /// Validate DoG sigma parameters when DoG de-pooling is enabled.
    pub fn validate(&self) -> Result<()> {
        if !self.dog {
            return Ok(());
        }
        if !self.dog_sigma_small.is_finite() || self.dog_sigma_small <= 0.0 {
            anyhow::bail!(
                "--dog-sigma-small must be finite and > 0.0, got {}",
                self.dog_sigma_small
            );
        }
        if !self.dog_sigma_large.is_finite() || self.dog_sigma_large <= self.dog_sigma_small {
            anyhow::bail!(
                "--dog-sigma-large ({}) must be finite and > --dog-sigma-small ({})",
                self.dog_sigma_large,
                self.dog_sigma_small
            );
        }
        Ok(())
    }
}

/// Configuration for vermilion-aware glyph binarization (CODH & seal glyphs).
#[derive(Clone, Debug)]
pub struct BinarizeConfig {
    pub bg_sigma_frac: f32,
    pub inverted_bg_threshold: f32,
    pub percentile: f64,
    pub min_contrast: f32,
    pub threshold_min: f32,
    pub threshold_frac: f32,
    pub border_trim: usize,
    pub min_dim: usize,
    pub dog: bool,
    pub dog_sigma_small: f32,
    pub dog_sigma_large: f32,
    pub drop_border_components: bool,
}

impl Default for BinarizeConfig {
    fn default() -> Self {
        Self {
            bg_sigma_frac: 0.25,
            inverted_bg_threshold: 95.0,
            percentile: 99.0,
            min_contrast: 20.0,
            threshold_min: 18.0,
            threshold_frac: 0.36,
            border_trim: 2,
            min_dim: 12,
            dog: false,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            drop_border_components: false,
        }
    }
}

/// Configuration for curved/unevenly lit artifact ink extraction.
#[derive(Clone, Debug)]
pub struct ArtifactExtractConfig {
    pub bg_sigma_frac: f32,
    pub border_frac: f32,
    pub percentile: f64,
    pub threshold_min: f32,
    pub threshold_frac: f32,
    pub min_area_px: usize,
    pub min_area_frac: f32,
    pub filter_edge_components: bool,
    pub edge_y_max_frac: f32,
    pub edge_y_min_frac: f32,
    pub edge_x_max_frac: f32,
    pub edge_x_min_frac: f32,
    pub dog: bool,
    pub dog_sigma_small: f32,
    pub dog_sigma_large: f32,
    pub drop_border_components: bool,
}

impl Default for ArtifactExtractConfig {
    fn default() -> Self {
        Self {
            bg_sigma_frac: 0.18,
            border_frac: 0.04,
            percentile: 99.2,
            threshold_min: 18.0,
            threshold_frac: 0.28,
            min_area_px: 12,
            min_area_frac: 0.0012,
            filter_edge_components: true,
            edge_y_max_frac: 0.85,
            edge_y_min_frac: 0.10,
            edge_x_max_frac: 0.90,
            edge_x_min_frac: 0.10,
            dog: false,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            drop_border_components: false,
        }
    }
}

/// Load an image from disk.
pub fn load_image_path(path: &Path) -> Result<DynamicImage> {
    image::open(path).with_context(|| format!("failed to open image: {}", path.display()))
}

/// Load an image from raw encoded bytes (PNG/JPEG/TIFF/BMP).
pub fn load_image_bytes(bytes: &[u8]) -> Result<DynamicImage> {
    image::load_from_memory(bytes).context("failed to decode image bytes")
}

/// Extract vermilion-aware `min(R, G, B)` intensity in `[0, 255]`.
///
/// Red vermilion seal ink (high R, low G and B) maps to low intensity just like black ink,
/// eliminating contrast collapse under standard Rec. 601 grayscale conversion.
pub fn extract_min_rgb(img: &DynamicImage) -> GrayImageF32 {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw = rgb.as_raw();
    let mut data = Vec::with_capacity((w * h) as usize);
    for px in raw.chunks_exact(3) {
        let m = px[0].min(px[1]).min(px[2]);
        data.push(m as f32);
    }
    GrayImageF32 {
        width: w as usize,
        height: h as usize,
        data,
    }
}

/// Extract standard Rec. 601 grayscale luma (`0.299 R + 0.587 G + 0.114 B`) in `[0, 255]`.
pub fn extract_grayscale(img: &DynamicImage) -> GrayImageF32 {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw = rgb.as_raw();
    let mut data = Vec::with_capacity((w * h) as usize);
    for px in raw.chunks_exact(3) {
        let luma = 0.299 * (px[0] as f32) + 0.587 * (px[1] as f32) + 0.114 * (px[2] as f32);
        data.push(luma);
    }
    GrayImageF32 {
        width: w as usize,
        height: h as usize,
        data,
    }
}

/// Extract per-pixel Euclidean positive color drop from a local Gaussian-blurred RGB background:
///
/// `d(x, y) = sqrt(sum_{c in R,G,B} max(0, bg_c(x, y) - I_c(x, y))^2)`
///
/// Captures vermilion, cobalt, sepia, and black inks at full 3-channel SNR rather than collapsing
/// to a single channel via `min(R, G, B)` or Rec. 601 luma.
pub fn extract_chroma_drop_rgb(img: &DynamicImage, sigma_frac: f32) -> GrayImageF32 {
    let rgb = img.to_rgb8();
    let (w_u32, h_u32) = rgb.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let n = w * h;
    if n == 0 {
        return GrayImageF32::zeros(w, h);
    }

    let raw = rgb.as_raw();
    let mut r_data = Vec::with_capacity(n);
    let mut g_data = Vec::with_capacity(n);
    let mut b_data = Vec::with_capacity(n);
    for px in raw.chunks_exact(3) {
        r_data.push(px[0] as f32);
        g_data.push(px[1] as f32);
        b_data.push(px[2] as f32);
    }

    let sigma = (w.max(h) as f32 * sigma_frac).max(1.0);
    let r_img = GrayImageF32::from_vec(w, h, r_data);
    let g_img = GrayImageF32::from_vec(w, h, g_data);
    let b_img = GrayImageF32::from_vec(w, h, b_data);
    let bg_r = gaussian_blur_f32(&r_img, sigma);
    let bg_g = gaussian_blur_f32(&g_img, sigma);
    let bg_b = gaussian_blur_f32(&b_img, sigma);

    let mut d_data = Vec::with_capacity(n);
    for i in 0..n {
        let dr = (bg_r.data[i] - r_img.data[i]).max(0.0);
        let dg = (bg_g.data[i] - g_img.data[i]).max(0.0);
        let db = (bg_b.data[i] - b_img.data[i]).max(0.0);
        d_data.push((dr * dr + dg * dg + db * db).sqrt());
    }
    GrayImageF32::from_vec(w, h, d_data)
}

/// Compute linear-interpolated percentile (`q` in `[0, 100]`), matching `numpy.percentile`.
pub fn percentile_f32(values: &[f32], q: f64) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut buf: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if buf.is_empty() {
        return 0.0;
    }
    let n = buf.len();
    if n == 1 {
        return buf[0];
    }
    let q_clamped = q.clamp(0.0, 100.0) / 100.0;
    let pos = q_clamped * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;

    let cmp = |a: &f32, b: &f32| a.total_cmp(b);
    let (_, lo_val, _) = buf.select_nth_unstable_by(lo, cmp);
    let v_lo = *lo_val;
    if lo == hi {
        return v_lo;
    }
    let (_, hi_val, _) = buf.select_nth_unstable_by(hi, cmp);
    let v_hi = *hi_val;
    v_lo + (v_hi - v_lo) * frac
}

/// Compute median of a slice of `f32`.
#[inline]
pub fn median_f32(values: &[f32]) -> f32 {
    percentile_f32(values, 50.0)
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let max_i = (len - 1) as isize;
    while i < 0 || i > max_i {
        if i < 0 {
            i = -i - 1;
        }
        if i > max_i {
            i = 2 * max_i - i + 1;
        }
    }
    i as usize
}

/// Fast separable 2D Gaussian filter with reflect boundary conditions.
///
/// Uses an exact 1D Gaussian kernel truncated at `4 * sigma` for small kernels (`sigma < 4.0`),
/// and switches to a 3-pass sliding box-filter Gaussian approximation (`O(W*H)` independent
/// of sigma) when `sigma >= 4.0` to make local background subtraction blazingly fast.
pub fn gaussian_blur_f32(img: &GrayImageF32, sigma: f32) -> GrayImageF32 {
    let w = img.width;
    let h = img.height;
    if w == 0 || h == 0 || sigma <= 0.05 {
        return img.clone();
    }

    if sigma >= 4.0 {
        return gaussian_blur_box_approx(img, sigma);
    }

    let radius = ((4.0 * sigma).ceil() as usize).max(1);
    let ksize = 2 * radius + 1;
    let mut kernel = vec![0.0f32; ksize];
    let inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f32;
        let v = (-d * d * inv_2sig2).exp();
        *slot = v;
        ksum += v;
    }
    let inv_sum = 1.0 / ksum;
    for k in &mut kernel {
        *k *= inv_sum;
    }

    // Horizontal pass
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row_off = y * w;
        let src_row = &img.data[row_off..row_off + w];
        let dst_row = &mut tmp[row_off..row_off + w];

        // Interior fast path without reflection
        let x_interior_start = radius.min(w);
        let x_interior_end = w.saturating_sub(radius);

        for (x, dst_px) in dst_row.iter_mut().enumerate().take(x_interior_start) {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let sx = reflect_index(x as isize + k as isize - radius as isize, w);
                acc += src_row[sx] * kv;
            }
            *dst_px = acc;
        }
        if x_interior_start < x_interior_end {
            for (x, dst_px) in dst_row
                .iter_mut()
                .enumerate()
                .take(x_interior_end)
                .skip(x_interior_start)
            {
                let base = x - radius;
                let mut acc = 0.0f32;
                for (k, &kv) in kernel.iter().enumerate() {
                    acc += src_row[base + k] * kv;
                }
                *dst_px = acc;
            }
        }
        for (x, dst_px) in dst_row
            .iter_mut()
            .enumerate()
            .skip(x_interior_end.max(x_interior_start))
        {
            let mut acc = 0.0f32;
            for (k, &kv) in kernel.iter().enumerate() {
                let sx = reflect_index(x as isize + k as isize - radius as isize, w);
                acc += src_row[sx] * kv;
            }
            *dst_px = acc;
        }
    }

    // Vertical pass
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let dst_row = &mut out[y * w..(y + 1) * w];
        for (k, &kv) in kernel.iter().enumerate() {
            let sy = reflect_index(y as isize + k as isize - radius as isize, h);
            let src_row = &tmp[sy * w..(sy + 1) * w];
            for (dst_px, &src_px) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst_px += src_px * kv;
            }
        }
    }

    GrayImageF32 {
        width: w,
        height: h,
        data: out,
    }
}

/// 3-pass sliding-window box filter approximating a Gaussian of std `sigma` in O(W*H).
fn gaussian_blur_box_approx(img: &GrayImageF32, sigma: f32) -> GrayImageF32 {
    let n = 3.0f32;
    let w_ideal = ((12.0 * sigma * sigma / n) + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - n * (wl * wl) as f32 - 4.0 * n * wl as f32 - 3.0 * n)
        / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round().clamp(0.0, n) as usize;
    let radii = [
        if 0 < m { wl / 2 } else { wu / 2 },
        if 1 < m { wl / 2 } else { wu / 2 },
        if 2 < m { wl / 2 } else { wu / 2 },
    ];

    let mut cur = img.clone();
    let mut tmp = vec![0.0f32; img.width * img.height];
    for &r in &radii {
        if r == 0 {
            continue;
        }
        box_blur_h(&cur.data, &mut tmp, img.width, img.height, r);
        box_blur_v(&tmp, &mut cur.data, img.width, img.height, r);
    }
    cur
}

fn box_blur_h(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as f32;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        let mut acc = 0.0f32;
        for dx in -(r as isize)..=(r as isize) {
            acc += row[reflect_index(dx, w)];
        }
        out[0] = acc * inv;
        for (x, out_px) in out.iter_mut().enumerate().skip(1) {
            let add_idx = reflect_index(x as isize + r as isize, w);
            let sub_idx = reflect_index(x as isize - r as isize - 1, w);
            acc += row[add_idx] - row[sub_idx];
            *out_px = acc * inv;
        }
    }
}

fn box_blur_v(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as f32;
    let mut acc = vec![0.0f32; w];
    for dy in -(r as isize)..=(r as isize) {
        let sy = reflect_index(dy, h);
        let row = &src[sy * w..(sy + 1) * w];
        for x in 0..w {
            acc[x] += row[x];
        }
    }
    for x in 0..w {
        dst[x] = acc[x] * inv;
    }
    for y in 1..h {
        let add_y = reflect_index(y as isize + r as isize, h);
        let sub_y = reflect_index(y as isize - r as isize - 1, h);
        let add_row = &src[add_y * w..(add_y + 1) * w];
        let sub_row = &src[sub_y * w..(sub_y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            acc[x] += add_row[x] - sub_row[x];
            out[x] = acc[x] * inv;
        }
    }
}

/// Difference-of-Gaussians (DoG) stroke ridge de-pooling with sublinear scale-adaptive sigma scaling.
///
/// Inverts grayscale luminance (`ink = 255.0 - gray`) so dark ink strokes have higher values
/// than bright background, scales `(sigma_small, sigma_large)` sublinearly above the canonical
/// `220px` reference resolution (`res_scale = (max(w, h) / 220.0).max(1.0).sqrt()`) so wide brush
/// strokes in high-resolution macro photographs keep solid filled cores while keeping `sigma_small`
/// crisp enough to separate tightly pooled parallel ink bars, takes the positive ridge response
/// `resp = (blur_small - blur_large).max(0.0)`, normalizes `[0, max_resp]` to `[0, 255]`, and
/// inverts back to standard dark-ink-on-white grayscale (`255.0 - norm_resp`) so downstream
/// Otsu/adaptive thresholding, skeletonization, and `--save-mask` operate seamlessly while
/// suppressing broad pooled ink blobs and illumination gradients.
pub fn apply_dog_depool(lum: &GrayImageF32, sigma_small: f32, sigma_large: f32) -> GrayImageF32 {
    let w = lum.width;
    let h = lum.height;
    let n = w * h;
    if n == 0 {
        return GrayImageF32::zeros(w, h);
    }

    let res_scale = (w.max(h) as f32 / 220.0).max(1.0).sqrt();
    let eff_small = sigma_small * res_scale;
    let eff_large = sigma_large * res_scale;

    let inv = GrayImageF32 {
        width: w,
        height: h,
        data: lum.data.iter().map(|&v| 255.0 - v).collect(),
    };
    let blur_small = gaussian_blur_f32(&inv, eff_small);
    let blur_large = gaussian_blur_f32(&inv, eff_large);

    let mut resp = Vec::with_capacity(n);
    let mut max_resp = 0.0f32;
    for (&s, &l) in blur_small.data.iter().zip(blur_large.data.iter()) {
        let r = (s - l).max(0.0);
        if r > max_resp {
            max_resp = r;
        }
        resp.push(r);
    }

    if max_resp <= 1e-3 {
        return GrayImageF32::from_vec(w, h, vec![255.0; n]);
    }

    let scale = 255.0 / max_resp;
    let out: Vec<f32> = resp
        .into_iter()
        .map(|r| (255.0 - r * scale).clamp(0.0, 255.0))
        .collect();

    GrayImageF32 {
        width: w,
        height: h,
        data: out,
    }
}

/// Compute Otsu's optimal dark-vs-light threshold `t` (using `px < threshold` as foreground).
///
/// When multiple consecutive thresholds tie for maximum between-class variance (as happens on
/// clean bimodal or synthetic images), returns the midpoint of the optimal plateau so anti-aliased
/// stroke edges are cleanly separated from the background.
pub fn otsu_threshold_u8(intensity: &[u8]) -> u8 {
    if intensity.is_empty() {
        return 128;
    }
    let mut hist = [0u64; 256];
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &v in intensity {
        hist[v as usize] += 1;
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if min_v == max_v {
        return min_v;
    }

    let total = intensity.len() as f64;
    let mut sum_total = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_total += (i as f64) * (c as f64);
    }

    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_first = 0usize;
    let mut best_last = 0usize;

    for (t, &c) in hist.iter().enumerate().take(255) {
        w_bg += c as f64;
        if w_bg <= 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg <= 0.0 {
            break;
        }
        sum_bg += (t as f64) * (c as f64);
        let m_bg = sum_bg / w_bg;
        let m_fg = (sum_total - sum_bg) / w_fg;
        let diff = m_bg - m_fg;
        let between_var = w_bg * w_fg * diff * diff;
        let eps = best_var.abs() * 1e-12 + 1e-9;
        if between_var > best_var + eps {
            best_var = between_var;
            best_first = t;
            best_last = t;
        } else if (between_var - best_var).abs() <= eps {
            best_last = t;
        }
    }

    let t_mid = (best_first + best_last) / 2;
    (t_mid + 1).min(255) as u8
}

/// Binarize a color or grayscale glyph using `min(R,G,B)` intensity.
///
/// Automatically detects inverted white-on-black rubbings vs dark-on-light paper.
pub fn binarize_glyph(lum: &GrayImageF32, cfg: &BinarizeConfig) -> Option<BinaryMask> {
    let w = lum.width;
    let h = lum.height;
    if h < cfg.min_dim || w < cfg.min_dim {
        return None;
    }

    let (diff, thr): (Vec<f32>, f32) = if cfg.dog {
        let dog_lum = apply_dog_depool(lum, cfg.dog_sigma_small, cfg.dog_sigma_large);
        let dog_u8: Vec<u8> = dog_lum
            .data
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        let diff: Vec<f32> = dog_lum.data.iter().map(|&v| 255.0 - v).collect();
        let hi = percentile_f32(&diff, cfg.percentile);
        if hi < cfg.min_contrast {
            return None;
        }
        let otsu = otsu_threshold_u8(&dog_u8).min(255u8.saturating_sub(cfg.threshold_min as u8));
        let otsu_diff_thr = 255.0 - (otsu as f32);
        let thr = cfg.threshold_min.max(otsu_diff_thr.max(hi * cfg.threshold_frac));
        (diff, thr)
    } else {
        let mut border = Vec::with_capacity(2 * w + 2 * h);
        border.extend_from_slice(&lum.data[0..w]);
        border.extend_from_slice(&lum.data[(h - 1) * w..h * w]);
        for y in 0..h {
            border.push(lum.data[y * w]);
            border.push(lum.data[y * w + (w - 1)]);
        }
        let bg_med = median_f32(&border);
        let global_med = median_f32(&lum.data);
        let p05 = percentile_f32(&lum.data, 5.0);
        let p95 = percentile_f32(&lum.data, 95.0);
        // Only treat the glyph as an inverted white-on-black rubbing when BOTH the
        // border and overall majority background are dark AND the intensity tail is
        // right-skewed (bright minority strokes on dark ground). Prevents false
        // inversion on tight crops where dark strokes touch the 1px border or on
        // dimly lit/cool-toned ceramic glazes.
        let is_inverted = bg_med < cfg.inverted_bg_threshold
            && global_med < cfg.inverted_bg_threshold
            && (p95 - global_med) > (global_med - p05);

        let diff: Vec<f32> = if is_inverted {
            lum.data.iter().map(|&v| v - bg_med).collect()
        } else {
            let sigma = (w.max(h) as f32 * cfg.bg_sigma_frac).max(1.0);
            let bg = gaussian_blur_f32(lum, sigma);
            bg.data
                .iter()
                .zip(lum.data.iter())
                .map(|(&b, &l)| b - l)
                .collect()
        };
        let hi = percentile_f32(&diff, cfg.percentile);
        if hi < cfg.min_contrast {
            return None;
        }
        let thr = cfg.threshold_min.max(hi * cfg.threshold_frac);
        (diff, thr)
    };

    let mut data: Vec<u8> = diff
        .iter()
        .map(|&v| if v > thr { 1u8 } else { 0u8 })
        .collect();

    if cfg.drop_border_components {
        let pre = BinaryMask {
            width: w,
            height: h,
            data,
        };
        data = drop_border_touching_components(&pre).data;
    }

    if cfg.border_trim > 0 && h > 16 && w > 16 {
        let bt = cfg.border_trim.min(h / 2).min(w / 2);
        for y in 0..bt {
            for x in 0..w {
                data[y * w + x] = 0;
                data[(h - 1 - y) * w + x] = 0;
            }
        }
        for y in 0..h {
            for x in 0..bt {
                data[y * w + x] = 0;
                data[y * w + (w - 1 - x)] = 0;
            }
        }
    }

    let mask = BinaryMask {
        width: w,
        height: h,
        data,
    };
    Some(remove_dust_specks(&mask))
}

/// Chromatic-distance + dynamic-range-compressed soft ink binarization.
///
/// Computes the full 3-channel positive color drop `d = extract_chroma_drop_rgb(img, cfg.bg_sigma_frac)`,
/// applies square-root dynamic-range compression `s = sqrt(d)` so heavy pooled ink blotches do not
/// push the global threshold above faint dry-stamped strokes, thresholds at:
///
/// `thr = max(med(s) + 3.5 * max(MAD(s), 0.4), hi_99 * 0.36, sqrt(18.0))`
///
/// (honoring `cfg.percentile`, `cfg.threshold_frac`, `cfg.threshold_min`, `cfg.drop_border_components`,
/// and `cfg.border_trim`), and strips isolated dust specks.
pub fn binarize_soft_chroma(img: &DynamicImage, cfg: &BinarizeConfig) -> Option<BinaryMask> {
    let d_img = extract_chroma_drop_rgb(img, cfg.bg_sigma_frac);
    let w = d_img.width;
    let h = d_img.height;
    if h < cfg.min_dim || w < cfg.min_dim {
        return None;
    }

    let s: Vec<f32> = d_img.data.iter().map(|&d| d.max(0.0).sqrt()).collect();
    let hi_99 = percentile_f32(&s, cfg.percentile);
    let floor_thr = cfg.threshold_min.max(0.0).sqrt();
    if hi_99 < floor_thr {
        return None;
    }

    let med = median_f32(&s);
    let abs_dev: Vec<f32> = s.iter().map(|&v| (v - med).abs()).collect();
    let mad = median_f32(&abs_dev);
    let mad_thr = med + 3.5 * mad.max(0.4);
    let pct_thr = hi_99 * cfg.threshold_frac;
    let thr = mad_thr.max(pct_thr).max(floor_thr);

    let mut data: Vec<u8> = s
        .iter()
        .map(|&v| if v > thr { 1u8 } else { 0u8 })
        .collect();

    if cfg.drop_border_components {
        let pre = BinaryMask {
            width: w,
            height: h,
            data,
        };
        data = drop_border_touching_components(&pre).data;
    }

    if cfg.border_trim > 0 && h > 16 && w > 16 {
        let bt = cfg.border_trim.min(h / 2).min(w / 2);
        for y in 0..bt {
            for x in 0..w {
                data[y * w + x] = 0;
                data[(h - 1 - y) * w + x] = 0;
            }
        }
        for y in 0..h {
            for x in 0..bt {
                data[y * w + x] = 0;
                data[y * w + (w - 1 - x)] = 0;
            }
        }
    }

    let mask = remove_dust_specks(&BinaryMask {
        width: w,
        height: h,
        data,
    });
    if mask.count_ones() == 0 {
        return None;
    }
    Some(mask)
}

/// Remove tiny isolated dust specks (`< max(6, 0.5% of total ink)`) via 4-connected
/// component filtering so stray 1–5px noise cannot distort `tight_bbox`.
///
/// Preserves genuine diacritics/dots (`>= max(6, 0.5% of total ink)`) and acts as a
/// no-op if every component is below the threshold (preventing accidental mask erasure).
pub fn remove_dust_specks(mask: &BinaryMask) -> BinaryMask {
    let w = mask.width;
    let h = mask.height;
    let total_ink = mask.count_ones();
    if w == 0 || h == 0 || total_ink == 0 {
        return mask.clone();
    }

    let min_comp = 6usize.max(((total_ink as f32) * 0.005).floor() as usize);
    let mut visited = vec![0u8; w * h];
    let mut out = BinaryMask::zeros(w, h);
    let mut queue = VecDeque::with_capacity(64);
    let mut coords = Vec::with_capacity(64);
    let mut kept_any = false;

    for sy in 0..h {
        let row_off = sy * w;
        for sx in 0..w {
            let sidx = row_off + sx;
            if mask.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            coords.clear();
            queue.push_back((sx, sy));

            while let Some((x, y)) = queue.pop_front() {
                coords.push((x, y));
                if x > 0 {
                    let ni = y * w + (x - 1);
                    if mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x - 1, y));
                    }
                }
                if x + 1 < w {
                    let ni = y * w + (x + 1);
                    if mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x + 1, y));
                    }
                }
                if y > 0 {
                    let ni = (y - 1) * w + x;
                    if mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y - 1));
                    }
                }
                if y + 1 < h {
                    let ni = (y + 1) * w + x;
                    if mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y + 1));
                    }
                }
            }

            if coords.len() >= min_comp {
                kept_any = true;
                for &(x, y) in &coords {
                    out.data[y * w + x] = 1;
                }
            }
        }
    }

    if kept_any {
        out
    } else {
        mask.clone()
    }
}

/// Minimum surviving interior ink fraction (`15%`) required to drop border-touching components.
pub const BORDER_DROP_MIN_INTERIOR_FRAC: f64 = 0.15;

/// Discard **peripheral** 8-connected foreground components touching the image boundary
/// (`x == 0 || y == 0 || x == w - 1 || y == h - 1`), while preserving legitimate glyph
/// strokes that merely graze the crop edge and cross through the central glyph core.
///
/// A border-touching component is classified as a peripheral artifact only if:
/// - Its normalized centroid lies in the outer 18% frame (`cx < 0.18 || cx > 0.82 || cy < 0.18 || cy > 0.82`)
///   OR at least `58%` of its pixels lie within the outer 16% border band, AND
/// - It does **not** cross through the central core (spanning `>= 55%` of height with
///   horizontal extent overlapping `[0.35, 0.65]`, or spanning `>= 55%` of width with
///   vertical extent overlapping `[0.35, 0.65]`).
///
/// An additional safety guard keeps the original mask unchanged if dropping peripheral
/// components would leave less than `15%` (`BORDER_DROP_MIN_INTERIOR_FRAC`) of the
/// pre-drop total ink.
pub fn drop_border_touching_components(mask: &BinaryMask) -> BinaryMask {
    let w = mask.width;
    let h = mask.height;
    let total_ink = mask.count_ones();
    if w == 0 || h == 0 || total_ink == 0 {
        return mask.clone();
    }

    let wf = w as f64;
    let hf = h as f64;
    let mut visited = vec![0u8; w * h];
    let mut out = BinaryMask::zeros(w, h);
    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(64);
    let mut coords: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut kept_ink = 0usize;
    let mut dropped_any = false;

    for sy in 0..h {
        let row_off = sy * w;
        for sx in 0..w {
            let sidx = row_off + sx;
            if mask.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            coords.clear();
            queue.push_back((sx, sy));
            let mut touches_border = false;
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut periph_px = 0usize;

            while let Some((x, y)) = queue.pop_front() {
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    touches_border = true;
                }
                let xf = (x as f64 + 0.5) / wf;
                let yf = (y as f64 + 0.5) / hf;
                sum_x += xf;
                sum_y += yf;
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
                if !(0.16..=0.84).contains(&xf) || !(0.16..=0.84).contains(&yf) {
                    periph_px += 1;
                }
                coords.push((x, y));

                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let nrow = ny * w;
                    for nx in x_lo..=x_hi {
                        let ni = nrow + nx;
                        if mask.data[ni] != 0 && visited[ni] == 0 {
                            visited[ni] = 1;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let drop_component = if touches_border {
                let n = coords.len().max(1) as f64;
                let cx = sum_x / n;
                let cy = sum_y / n;
                let periph_frac = periph_px as f64 / n;

                let min_x_n = min_x as f64 / wf;
                let max_x_n = (max_x + 1) as f64 / wf;
                let min_y_n = min_y as f64 / hf;
                let max_y_n = (max_y + 1) as f64 / hf;
                let span_x = max_x_n - min_x_n;
                let span_y = max_y_n - min_y_n;

                let is_peripheral = !(0.18..=0.82).contains(&cx)
                    || !(0.18..=0.82).contains(&cy)
                    || periph_frac >= 0.58;
                let crosses_core = (span_y >= 0.55 && min_x_n < 0.65 && max_x_n > 0.35)
                    || (span_x >= 0.55 && min_y_n < 0.65 && max_y_n > 0.35);

                is_peripheral && !crosses_core
            } else {
                false
            };

            if drop_component {
                dropped_any = true;
            } else {
                kept_ink += coords.len();
                for &(x, y) in &coords {
                    out.data[y * w + x] = 1;
                }
            }
        }
    }

    if !dropped_any {
        return mask.clone();
    }

    if kept_ink > 0 && (kept_ink as f64) >= (total_ink as f64) * BORDER_DROP_MIN_INTERIOR_FRAC {
        out
    } else {
        mask.clone()
    }
}

/// Compute a deterministic 64-bit FNV-1a hash of a binary mask (dimensions + binary pixels).
///
/// Used to detect identical normalized glyph masks across duplicate archives and multi-codepoint aliases.
#[inline]
pub fn mask_hash_fnv1a(mask: &BinaryMask) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;
    let mut h = FNV_OFFSET;
    for b in (mask.width as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    for b in (mask.height as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    for &px in &mask.data {
        h ^= u64::from(px != 0);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Extract a cleaned foreground ink mask from an unevenly lit artifact photograph.
pub fn extract_artifact_mask(lum: &GrayImageF32, cfg: &ArtifactExtractConfig) -> BinaryMask {
    let w = lum.width;
    let h = lum.height;
    if w == 0 || h == 0 {
        return BinaryMask::zeros(w, h);
    }

    let (diff, dog_otsu_thr): (Vec<f32>, Option<f32>) = if cfg.dog {
        let dog_lum = apply_dog_depool(lum, cfg.dog_sigma_small, cfg.dog_sigma_large);
        let dog_u8: Vec<u8> = dog_lum
            .data
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        let otsu = otsu_threshold_u8(&dog_u8).min(255u8.saturating_sub(cfg.threshold_min as u8));
        let otsu_diff = 255.0 - (otsu as f32);
        let diff: Vec<f32> = dog_lum.data.iter().map(|&v| 255.0 - v).collect();
        (diff, Some(otsu_diff))
    } else {
        let sigma = (w.max(h) as f32 * cfg.bg_sigma_frac).max(1.0);
        let bg = gaussian_blur_f32(lum, sigma);
        let diff: Vec<f32> = bg
            .data
            .iter()
            .zip(lum.data.iter())
            .map(|(&b, &l)| b - l)
            .collect();
        (diff, None)
    };

    let by = if cfg.border_frac > 0.0 {
        ((h as f32 * cfg.border_frac) as usize).max(1)
    } else {
        0
    };
    let bx = if cfg.border_frac > 0.0 {
        ((w as f32 * cfg.border_frac) as usize).max(1)
    } else {
        0
    };
    let y_end = h.saturating_sub(by).max((by + 1).min(h));
    let x_end = w.saturating_sub(bx).max((bx + 1).min(w));

    let mut valid_vals = Vec::with_capacity((y_end.saturating_sub(by)) * (x_end.saturating_sub(bx)));
    for y in by..y_end {
        for x in bx..x_end {
            valid_vals.push(diff[y * w + x]);
        }
    }
    if valid_vals.is_empty() {
        return BinaryMask::zeros(w, h);
    }

    let hi = percentile_f32(&valid_vals, cfg.percentile);
    let base_thr = cfg.threshold_min.max(hi * cfg.threshold_frac);
    let thr = match dog_otsu_thr {
        Some(ot) => base_thr.max(ot),
        None => base_thr,
    };

    let mut raw_mask = BinaryMask::zeros(w, h);
    if cfg.drop_border_components {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                if diff[row + x] > thr {
                    raw_mask.data[row + x] = 1;
                }
            }
        }
        raw_mask = drop_border_touching_components(&raw_mask);
        // Zero outer border margins to match standard artifact extraction domain
        for y in 0..by {
            raw_mask.data[y * w..(y + 1) * w].fill(0);
        }
        for y in y_end..h {
            raw_mask.data[y * w..(y + 1) * w].fill(0);
        }
        for y in by..y_end {
            let row = &mut raw_mask.data[y * w..(y + 1) * w];
            row[..bx].fill(0);
            row[x_end..].fill(0);
        }
    } else {
        for y in by..y_end {
            for x in bx..x_end {
                if diff[y * w + x] > thr {
                    raw_mask.set(x, y, true);
                }
            }
        }
    }

    // 4-connected component filtering (matching scipy.ndimage.label default)
    let min_area = cfg
        .min_area_px
        .max((w as f32 * h as f32 * cfg.min_area_frac) as usize);
    let mut visited = vec![0u8; w * h];
    let mut clean = BinaryMask::zeros(w, h);
    let mut queue = VecDeque::new();
    let mut coords = Vec::new();

    for sy in by..y_end {
        for sx in bx..x_end {
            let sidx = sy * w + sx;
            if raw_mask.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            coords.clear();
            queue.push_back((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut sum_y: usize = 0;

            while let Some((x, y)) = queue.pop_front() {
                coords.push((x, y));
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                sum_y += y;

                if x > 0 {
                    let ni = y * w + (x - 1);
                    if raw_mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x - 1, y));
                    }
                }
                if x + 1 < w {
                    let ni = y * w + (x + 1);
                    if raw_mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x + 1, y));
                    }
                }
                if y > 0 {
                    let ni = (y - 1) * w + x;
                    if raw_mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y - 1));
                    }
                }
                if y + 1 < h {
                    let ni = (y + 1) * w + x;
                    if raw_mask.data[ni] != 0 && visited[ni] == 0 {
                        visited[ni] = 1;
                        queue.push_back((x, y + 1));
                    }
                }
            }

            if coords.len() < min_area {
                continue;
            }
            if cfg.filter_edge_components {
                let hf = h as f32;
                let wf = w as f32;
                if (min_y as f32) > hf * cfg.edge_y_max_frac
                    || (max_y as f32) < hf * cfg.edge_y_min_frac
                {
                    continue;
                }
                if (min_x as f32) > wf * cfg.edge_x_max_frac
                    || (max_x as f32) < wf * cfg.edge_x_min_frac
                {
                    continue;
                }
                let mean_y = sum_y as f32 / coords.len() as f32;
                if mean_y > hf * 0.88 && max_y + by + 2 >= h {
                    continue;
                }
            }

            for &(x, y) in &coords {
                clean.set(x, y, true);
            }
        }
    }

    remove_dust_specks(&clean)
}

/// Extract continuous `[0, 1]` ink intensity map from an aged woodblock page.
#[allow(clippy::too_many_arguments)]
pub fn extract_woodblock_page_ink(
    lum: &GrayImageF32,
    bg_sigma: f32,
    noise_floor: f32,
    contrast_scale: f32,
    margin_top: usize,
    margin_bottom: usize,
    margin_left: usize,
    margin_right: usize,
) -> GrayImageF32 {
    let w = lum.width;
    let h = lum.height;
    let bg = gaussian_blur_f32(lum, bg_sigma);
    let inv_scale = 1.0 / contrast_scale.max(1e-6);
    let mut data: Vec<f32> = bg
        .data
        .iter()
        .zip(lum.data.iter())
        .map(|(&b, &l)| ((b - l - noise_floor) * inv_scale).clamp(0.0, 1.0))
        .collect();

    let mt = margin_top.min(h);
    let mb = margin_bottom.min(h);
    let ml = margin_left.min(w);
    let mr = margin_right.min(w);

    for y in 0..mt {
        data[y * w..(y + 1) * w].fill(0.0);
    }
    for y in h.saturating_sub(mb)..h {
        data[y * w..(y + 1) * w].fill(0.0);
    }
    for y in 0..h {
        let row = &mut data[y * w..(y + 1) * w];
        row[..ml].fill(0.0);
        row[w.saturating_sub(mr)..].fill(0.0);
    }

    GrayImageF32 {
        width: w,
        height: h,
        data,
    }
}

/// Compute tight foreground bounding box of a binary mask.
pub fn tight_bbox(mask: &BinaryMask) -> Option<BBox> {
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;

    for y in 0..mask.height {
        let row = &mask.data[y * mask.width..(y + 1) * mask.width];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                found = true;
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
            }
        }
    }

    if !found {
        return None;
    }
    Some(BBox {
        x0: min_x,
        y0: min_y,
        x1: max_x + 1,
        y1: max_y + 1,
    })
}

/// Center-aligned bilinear resize of a `GrayImageF32`.
pub fn resize_bilinear_f32(src: &GrayImageF32, dst_w: usize, dst_h: usize) -> GrayImageF32 {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return GrayImageF32::zeros(dst_w, dst_h);
    }
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }

    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let max_x = (src.width - 1) as f32;
    let max_y = (src.height - 1) as f32;

    // Precompute x interpolation tables
    let mut x0_tbl = Vec::with_capacity(dst_w);
    let mut x1_tbl = Vec::with_capacity(dst_w);
    let mut fx_tbl = Vec::with_capacity(dst_w);
    for x in 0..dst_w {
        let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src.width - 1);
        x0_tbl.push(x0);
        x1_tbl.push(x1);
        fx_tbl.push(sx - x0 as f32);
    }

    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src.height - 1);
        let fy = sy - y0 as f32;
        let row0 = &src.data[y0 * src.width..(y0 + 1) * src.width];
        let row1 = &src.data[y1 * src.width..(y1 + 1) * src.width];
        let dst_row = &mut out[y * dst_w..(y + 1) * dst_w];
        for x in 0..dst_w {
            let x0 = x0_tbl[x];
            let x1 = x1_tbl[x];
            let fx = fx_tbl[x];
            let top = row0[x0] + (row0[x1] - row0[x0]) * fx;
            let bot = row1[x0] + (row1[x1] - row1[x0]) * fx;
            dst_row[x] = top + (bot - top) * fy;
        }
    }

    GrayImageF32 {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Tight-crop a binary mask, center on a padded square canvas preserving aspect ratio,
/// and bilinear-resize to `size x size`. Returns `(normalized_f32, original_aspect)`.
pub fn normalize_square_preserve_aspect(
    mask: &BinaryMask,
    size: usize,
    pad_frac: f32,
    min_pixels: usize,
) -> Option<(GrayImageF32, f32)> {
    if mask.count_ones() < min_pixels {
        return None;
    }
    let bbox = tight_bbox(mask)?;
    let cw = bbox.width();
    let ch = bbox.height();
    let aspect = cw as f32 / ch.max(1) as f32;

    let side = cw.max(ch);
    let pad = ((side as f32 * pad_frac) as usize).max(1);
    let canvas_side = side + 2 * pad;
    let mut canvas = GrayImageF32::zeros(canvas_side, canvas_side);
    let oy = (canvas_side - ch) / 2;
    let ox = (canvas_side - cw) / 2;

    for y in 0..ch {
        let src_off = (bbox.y0 + y) * mask.width + bbox.x0;
        let dst_off = (oy + y) * canvas_side + ox;
        for x in 0..cw {
            if mask.data[src_off + x] != 0 {
                canvas.data[dst_off + x] = 1.0;
            }
        }
    }

    let resized = resize_bilinear_f32(&canvas, size, size);
    Some((resized, aspect))
}

/// Tight-crop a binary mask, aspect-stretch into `(size - 2*pad) x (size - 2*pad)`
/// inside a `size x size` canvas, and threshold back to binary.
pub fn normalize_square_stretch(
    mask: &BinaryMask,
    size: usize,
    pad: usize,
    min_pixels: usize,
    resize_threshold: f32,
) -> Option<(BinaryMask, f32)> {
    if mask.count_ones() < min_pixels {
        return None;
    }
    let bbox = tight_bbox(mask)?;
    let cw = bbox.width();
    let ch = bbox.height();
    let aspect = cw as f32 / ch.max(1) as f32;

    let crop = mask.crop(bbox).to_f32();
    let inner = size.saturating_sub(2 * pad).max(4);
    let resized = resize_bilinear_f32(&crop, inner, inner);

    let mut out = BinaryMask::zeros(size, size);
    let mut count = 0usize;
    for y in 0..inner {
        let src_row = &resized.data[y * inner..(y + 1) * inner];
        let dst_off = (pad + y) * size + pad;
        for (x, &val) in src_row.iter().enumerate() {
            if val > resize_threshold {
                out.data[dst_off + x] = 1;
                count += 1;
            }
        }
    }
    if count < min_pixels {
        return None;
    }
    Some((out, aspect))
}

/// Tight-crop a binary mask, uniformly scale to fit inside `(size - 2*pad) x (size - 2*pad)`
/// while preserving the glyph's true aspect ratio, center on a clean `size x size` canvas
/// (letterbox padding), and threshold back to binary.
pub fn normalize_square_letterbox(
    mask: &BinaryMask,
    size: usize,
    pad: usize,
    min_pixels: usize,
    resize_threshold: f32,
) -> Option<(BinaryMask, f32)> {
    if mask.count_ones() < min_pixels {
        return None;
    }
    let bbox = tight_bbox(mask)?;
    let cw = bbox.width();
    let ch = bbox.height();
    let aspect = cw as f32 / ch.max(1) as f32;

    let inner = size.saturating_sub(2 * pad).max(4);
    let max_dim = cw.max(ch).max(1) as f32;
    let scale = inner as f32 / max_dim;
    let nw = ((cw as f32 * scale).round() as usize).clamp(1, inner);
    let nh = ((ch as f32 * scale).round() as usize).clamp(1, inner);

    let crop = mask.crop(bbox).to_f32();
    let resized = resize_bilinear_f32(&crop, nw, nh);

    let ox = pad + (inner - nw) / 2;
    let oy = pad + (inner - nh) / 2;
    let mut out = BinaryMask::zeros(size, size);
    let mut count = 0usize;
    for y in 0..nh {
        let src_row = &resized.data[y * nw..(y + 1) * nw];
        let dst_off = (oy + y) * size + ox;
        for (x, &val) in src_row.iter().enumerate() {
            if val > resize_threshold {
                out.data[dst_off + x] = 1;
                count += 1;
            }
        }
    }
    let min_req = min_pixels.min((nw * nh).max(1)).max(4.min(min_pixels));
    if count < min_req {
        return None;
    }
    Some((out, aspect))
}

/// Fast pure-Rust Zhang-Suen morphological skeletonization.
///
/// Thins foreground shapes to 1-pixel topological centerlines with zero per-iteration
/// heap allocation.
pub fn skeletonize_zhang_suen(mask: &BinaryMask) -> BinaryMask {
    let w = mask.width;
    let h = mask.height;
    if w < 3 || h < 3 {
        return mask.clone();
    }

    let pw = w + 2;
    let ph = h + 2;
    let mut img = vec![0u8; pw * ph];
    for y in 0..h {
        let src = &mask.data[y * w..(y + 1) * w];
        let dst = &mut img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
        for x in 0..w {
            dst[x] = u8::from(src[x] != 0);
        }
    }

    let mut to_remove: Vec<usize> = Vec::with_capacity(w * h / 4);

    loop {
        let mut changed = false;
        for step in 0..2 {
            to_remove.clear();
            for y in 1..=h {
                let r_prev = (y - 1) * pw;
                let r_curr = y * pw;
                let r_next = (y + 1) * pw;
                for x in 1..=w {
                    let idx = r_curr + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[r_prev + x];
                    let p3 = img[r_prev + x + 1];
                    let p4 = img[r_curr + x + 1];
                    let p5 = img[r_next + x + 1];
                    let p6 = img[r_next + x];
                    let p7 = img[r_next + x - 1];
                    let p8 = img[r_curr + x - 1];
                    let p9 = img[r_prev + x - 1];

                    let neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&neighbors) {
                        continue;
                    }

                    let transitions = ((p2 == 0) & (p3 != 0)) as u8
                        + ((p3 == 0) & (p4 != 0)) as u8
                        + ((p4 == 0) & (p5 != 0)) as u8
                        + ((p5 == 0) & (p6 != 0)) as u8
                        + ((p6 == 0) & (p7 != 0)) as u8
                        + ((p7 == 0) & (p8 != 0)) as u8
                        + ((p8 == 0) & (p9 != 0)) as u8
                        + ((p9 == 0) & (p2 != 0)) as u8;
                    if transitions != 1 {
                        continue;
                    }

                    let ok = if step == 0 {
                        (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0
                    } else {
                        (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0
                    };

                    if ok {
                        to_remove.push(idx);
                    }
                }
            }

            if !to_remove.is_empty() {
                for &idx in &to_remove {
                    img[idx] = 0;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = BinaryMask::zeros(w, h);
    for y in 0..h {
        let src = &img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
        out.data[y * w..(y + 1) * w].copy_from_slice(src);
    }
    out
}

/// Fast pure-Rust Guo-Hall morphological skeletonization.
///
/// Produces crisp 1-pixel skeletons with fewer diagonal staircase pixels than Zhang-Suen.
pub fn skeletonize_guo_hall(mask: &BinaryMask) -> BinaryMask {
    let w = mask.width;
    let h = mask.height;
    if w < 3 || h < 3 {
        return mask.clone();
    }

    let pw = w + 2;
    let ph = h + 2;
    let mut img = vec![0u8; pw * ph];
    for y in 0..h {
        let src = &mask.data[y * w..(y + 1) * w];
        let dst = &mut img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
        for x in 0..w {
            dst[x] = u8::from(src[x] != 0);
        }
    }

    let mut to_remove: Vec<usize> = Vec::with_capacity(w * h / 4);

    loop {
        let mut changed = false;
        for step in 0..2 {
            to_remove.clear();
            for y in 1..=h {
                let r_prev = (y - 1) * pw;
                let r_curr = y * pw;
                let r_next = (y + 1) * pw;
                for x in 1..=w {
                    let idx = r_curr + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[r_prev + x];
                    let p3 = img[r_prev + x + 1];
                    let p4 = img[r_curr + x + 1];
                    let p5 = img[r_next + x + 1];
                    let p6 = img[r_next + x];
                    let p7 = img[r_next + x - 1];
                    let p8 = img[r_curr + x - 1];
                    let p9 = img[r_prev + x - 1];

                    let c = ((p2 == 0) & ((p3 | p4) != 0)) as u8
                        + ((p4 == 0) & ((p5 | p6) != 0)) as u8
                        + ((p6 == 0) & ((p7 | p8) != 0)) as u8
                        + ((p8 == 0) & ((p9 | p2) != 0)) as u8;
                    if c != 1 {
                        continue;
                    }

                    let n1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8);
                    let n2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9);
                    let n = n1.min(n2);
                    if !(2..=3).contains(&n) {
                        continue;
                    }

                    let m = if step == 0 {
                        (p6 | p7 | (1 - p9)) & p8
                    } else {
                        (p2 | p3 | (1 - p5)) & p4
                    };

                    if m == 0 {
                        to_remove.push(idx);
                    }
                }
            }

            if !to_remove.is_empty() {
                for &idx in &to_remove {
                    img[idx] = 0;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = BinaryMask::zeros(w, h);
    for y in 0..h {
        let src = &img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
        out.data[y * w..(y + 1) * w].copy_from_slice(src);
    }
    out
}

/// Dispatch morphological thinning to Zhang-Suen or Guo-Hall.
pub fn skeletonize(mask: &BinaryMask, method: ThinningMethod) -> BinaryMask {
    match method {
        ThinningMethod::ZhangSuen => skeletonize_zhang_suen(mask),
        ThinningMethod::GuoHall => skeletonize_guo_hall(mask),
    }
}

/// 4-connected cross binary dilation (matches `scipy.ndimage.binary_dilation` default).
pub fn dilate_binary_cross(mask: &BinaryMask, iters: usize) -> BinaryMask {
    if iters == 0 || mask.width == 0 || mask.height == 0 {
        return mask.clone();
    }
    let w = mask.width;
    let h = mask.height;
    let mut cur = mask.data.clone();
    let mut next = vec![0u8; w * h];

    for _ in 0..iters {
        next.copy_from_slice(&cur);
        for y in 0..h {
            let row_off = y * w;
            for x in 0..w {
                if cur[row_off + x] != 0 {
                    if x > 0 {
                        next[row_off + x - 1] = 1;
                    }
                    if x + 1 < w {
                        next[row_off + x + 1] = 1;
                    }
                    if y > 0 {
                        next[(y - 1) * w + x] = 1;
                    }
                    if y + 1 < h {
                        next[(y + 1) * w + x] = 1;
                    }
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }

    BinaryMask {
        width: w,
        height: h,
        data: cur,
    }
}

/// Square `(2*radius + 1) x (2*radius + 1)` binary dilation (separable horizontal + vertical).
pub fn dilate_binary_box(mask: &BinaryMask, radius: usize) -> BinaryMask {
    if radius == 0 || mask.width == 0 || mask.height == 0 {
        return mask.clone();
    }
    let w = mask.width;
    let h = mask.height;
    let mut horiz = vec![0u8; w * h];
    for y in 0..h {
        let row = &mask.data[y * w..(y + 1) * w];
        let dst = &mut horiz[y * w..(y + 1) * w];
        let mut count = 0usize;
        let init_end = radius.min(w - 1);
        for &val in row.iter().take(init_end + 1) {
            count += usize::from(val != 0);
        }
        for x in 0..w {
            if x > radius {
                count -= usize::from(row[x - radius - 1] != 0);
            }
            if x > 0 && x + radius < w {
                count += usize::from(row[x + radius] != 0);
            }
            dst[x] = u8::from(count > 0);
        }
    }

    let mut out = vec![0u8; w * h];
    let mut col_counts = vec![0usize; w];
    let init_y_end = radius.min(h - 1);
    for y in 0..=init_y_end {
        let row = &horiz[y * w..(y + 1) * w];
        for x in 0..w {
            col_counts[x] += usize::from(row[x] != 0);
        }
    }
    for y in 0..h {
        if y > radius {
            let sub_row = &horiz[(y - radius - 1) * w..(y - radius) * w];
            for x in 0..w {
                col_counts[x] -= usize::from(sub_row[x] != 0);
            }
        }
        if y > 0 && y + radius < h {
            let add_row = &horiz[(y + radius) * w..(y + radius + 1) * w];
            for x in 0..w {
                col_counts[x] += usize::from(add_row[x] != 0);
            }
        }
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = u8::from(col_counts[x] > 0);
        }
    }

    BinaryMask {
        width: w,
        height: h,
        data: out,
    }
}

/// Square `(2*radius + 1) x (2*radius + 1)` binary erosion (separable horizontal + vertical)
/// with clamped image-boundary support matching [`dilate_binary_box`].
pub fn erode_binary_box(mask: &BinaryMask, radius: usize) -> BinaryMask {
    if radius == 0 || mask.width == 0 || mask.height == 0 {
        return mask.clone();
    }
    let w = mask.width;
    let h = mask.height;
    let mut horiz = vec![0u8; w * h];
    for y in 0..h {
        let row = &mask.data[y * w..(y + 1) * w];
        let dst = &mut horiz[y * w..(y + 1) * w];
        let mut zero_count = 0usize;
        let init_end = radius.min(w - 1);
        for &val in row.iter().take(init_end + 1) {
            zero_count += usize::from(val == 0);
        }
        for x in 0..w {
            if x > radius {
                zero_count -= usize::from(row[x - radius - 1] == 0);
            }
            if x > 0 && x + radius < w {
                zero_count += usize::from(row[x + radius] == 0);
            }
            dst[x] = u8::from(zero_count == 0);
        }
    }

    let mut out = vec![0u8; w * h];
    let mut col_zeros = vec![0usize; w];
    let init_y_end = radius.min(h - 1);
    for y in 0..=init_y_end {
        let row = &horiz[y * w..(y + 1) * w];
        for x in 0..w {
            col_zeros[x] += usize::from(row[x] == 0);
        }
    }
    for y in 0..h {
        if y > radius {
            let sub_row = &horiz[(y - radius - 1) * w..(y - radius) * w];
            for x in 0..w {
                col_zeros[x] -= usize::from(sub_row[x] == 0);
            }
        }
        if y > 0 && y + radius < h {
            let add_row = &horiz[(y + radius) * w..(y + radius + 1) * w];
            for x in 0..w {
                col_zeros[x] += usize::from(add_row[x] == 0);
            }
        }
        let dst = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = u8::from(col_zeros[x] == 0);
        }
    }

    BinaryMask {
        width: w,
        height: h,
        data: out,
    }
}

/// Square `(2*radius + 1) x (2*radius + 1)` morphological closing (`erode(dilate(mask, R), R)`),
/// healing tiny `1..2*R` pixel grain gaps inside strokes without inflating outer stroke thickness.
pub fn close_binary_box(mask: &BinaryMask, radius: usize) -> BinaryMask {
    if radius == 0 || mask.width == 0 || mask.height == 0 {
        return mask.clone();
    }
    let dilated = dilate_binary_box(mask, radius);
    erode_binary_box(&dilated, radius)
}

/// Shift a `GrayImageF32` by `(dy, dx)` with zero-padding on vacated edges.
pub fn shift_f32(img: &GrayImageF32, dy: isize, dx: isize) -> GrayImageF32 {
    if dy == 0 && dx == 0 {
        return img.clone();
    }
    let w = img.width;
    let h = img.height;
    let mut out = GrayImageF32::zeros(w, h);
    for y in 0..h {
        let sy = y as isize - dy;
        if sy < 0 || sy >= h as isize {
            continue;
        }
        let syu = sy as usize;
        for x in 0..w {
            let sx = x as isize - dx;
            if sx < 0 || sx >= w as isize {
                continue;
            }
            out.data[y * w + x] = img.data[syu * w + sx as usize];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_min_rgb_vermilion_matches_black() {
        let mut red_img = RgbImage::from_pixel(32, 32, Rgb([245, 240, 230]));
        let mut blk_img = RgbImage::from_pixel(32, 32, Rgb([245, 240, 230]));
        for y in 8..24 {
            for x in 14..18 {
                red_img.put_pixel(x, y, Rgb([215, 22, 18]));
                blk_img.put_pixel(x, y, Rgb([18, 18, 18]));
            }
        }
        let r_lum = extract_min_rgb(&DynamicImage::ImageRgb8(red_img));
        let b_lum = extract_min_rgb(&DynamicImage::ImageRgb8(blk_img));
        let r_mask = binarize_glyph(&r_lum, &BinarizeConfig::default()).unwrap();
        let b_mask = binarize_glyph(&b_lum, &BinarizeConfig::default()).unwrap();
        assert!(r_mask.count_ones() >= 50);
        assert_eq!(r_mask.count_ones(), b_mask.count_ones());
    }

    #[test]
    fn test_zhang_suen_and_guo_hall_thin_thick_cross() {
        let mut mask = BinaryMask::zeros(48, 48);
        for y in 8..40 {
            for x in 21..27 {
                mask.set(x, y, true);
            }
        }
        for y in 21..27 {
            for x in 8..40 {
                mask.set(x, y, true);
            }
        }
        let orig = mask.count_ones();
        let zs = skeletonize_zhang_suen(&mask);
        let gh = skeletonize_guo_hall(&mask);
        assert!(zs.count_ones() > 30 && zs.count_ones() < orig / 3);
        assert!(gh.count_ones() > 30 && gh.count_ones() < orig / 3);
        // Center intersection stays foreground
        assert!(zs.get(23, 23) || zs.get(24, 24) || zs.get(23, 24) || zs.get(24, 23));
    }

    #[test]
    fn test_percentile_and_normalize_square() {
        let vals = [0.0f32, 10.0, 20.0, 30.0, 40.0];
        assert!((percentile_f32(&vals, 50.0) - 20.0).abs() < 1e-5);
        assert!((percentile_f32(&vals, 25.0) - 10.0).abs() < 1e-5);
        assert!((percentile_f32(&vals, 90.0) - 36.0).abs() < 1e-5);

        let mut mask = BinaryMask::zeros(60, 40);
        for y in 10..30 {
            for x in 15..45 {
                mask.set(x, y, true);
            }
        }
        let (norm, asp) = normalize_square_preserve_aspect(&mask, 48, 0.08, 10).unwrap();
        assert_eq!(norm.width, 48);
        assert_eq!(norm.height, 48);
        assert!((asp - 1.5).abs() < 0.05);
    }

    #[test]
    fn test_binary_mask_flip_horizontal() {
        let mut m = BinaryMask::zeros(6, 4);
        m.set(0, 1, true);
        m.set(1, 2, true);
        let flipped = m.flip_horizontal();
        assert!(flipped.get(5, 1));
        assert!(flipped.get(4, 2));
        assert!(!flipped.get(0, 1));
        assert_eq!(flipped.flip_horizontal(), m);
    }

    #[test]
    fn test_remove_dust_specks_cleans_noise_preserves_dots_and_fallback() {
        // Main glyph body (600 px) + genuine dot diacritic (16 px, > 0.5% = 3 px and >= 6 px)
        // + 1px & 3px corner dust specks that would distort tight_bbox.
        let mut m = BinaryMask::zeros(80, 80);
        for y in 20..50 {
            for x in 20..40 {
                m.set(x, y, true);
            }
        }
        // Genuine 4x4 diacritic dot above glyph
        for y in 12..16 {
            for x in 28..32 {
                m.set(x, y, true);
            }
        }
        // Isolated 1px and 3px dust specks at far corners
        m.set(1, 1, true);
        m.set(78, 78, true);
        m.set(78, 77, true);
        m.set(77, 78, true);

        let dirty_bb = tight_bbox(&m).unwrap();
        assert_eq!(dirty_bb.x0, 1);
        assert_eq!(dirty_bb.y0, 1);
        assert_eq!(dirty_bb.x1, 79);

        let cleaned = remove_dust_specks(&m);
        let clean_bb = tight_bbox(&cleaned).unwrap();
        assert_eq!(clean_bb.x0, 20);
        assert_eq!(clean_bb.y0, 12); // Diacritic dot preserved!
        assert_eq!(clean_bb.x1, 40);
        assert_eq!(clean_bb.y1, 50);
        assert!(!cleaned.get(1, 1));
        assert!(!cleaned.get(78, 78));
        assert!(cleaned.get(29, 13));

        // Safety fallback: if ALL components are tiny (<6 px), keep original mask intact
        let mut tiny = BinaryMask::zeros(16, 16);
        tiny.set(4, 4, true);
        tiny.set(4, 5, true);
        tiny.set(10, 10, true);
        assert_eq!(remove_dust_specks(&tiny), tiny);
    }

    #[test]
    fn test_mask_hash_fnv1a_deterministic_and_sensitive() {
        let mut a = BinaryMask::zeros(64, 64);
        for y in 10..50 {
            a.set(32, y, true);
        }
        let mut b = a.clone();
        assert_eq!(mask_hash_fnv1a(&a), mask_hash_fnv1a(&b));
        b.set(10, 10, true);
        assert_ne!(mask_hash_fnv1a(&a), mask_hash_fnv1a(&b));
    }

    #[test]
    fn test_dog_depool_separates_four_parallel_bars_in_pooled_ink() {
        // Synthetic pooled-ink torture test: 4 closely spaced dark parallel horizontal bars
        // (3px thick, 4px gap) sitting inside a darkish pooled ink halo (lum = 75) on bright
        // ceramic substrate (lum = 230). Without DoG, standard extraction fuses all 4 bars into
        // a single solid blob; with DoG (--dog), all 4 bars separate cleanly into 4 ridges.
        let w = 128usize;
        let h = 128usize;
        let mut lum = GrayImageF32::from_vec(w, h, vec![230.0; w * h]);
        // Broad darkish pooled ink halo around the bars (typical underglaze bleed)
        for y in 42..86 {
            for x in 34..94 {
                lum.set(x, y, 75.0);
            }
        }
        // 4 dark parallel horizontal bars inside the pooled region: y = 48..51, 55..58, 62..65, 69..72
        let bar_ys = [48usize, 55, 62, 69];
        let gap_ys = [52usize, 59, 66];
        for &by in &bar_ys {
            for y in by..(by + 3) {
                for x in 40..88 {
                    lum.set(x, y, 18.0);
                }
            }
        }

        // Verify raw extraction fuses the gaps between bars into a blob
        let raw_mask = extract_artifact_mask(&lum, &ArtifactExtractConfig::default());
        for &gy in &gap_ys {
            assert!(
                raw_mask.get(64, gy),
                "expected pooled gap at y={gy} to fuse without DoG"
            );
        }

        // Verify DoG ridge output is dark on all 4 bars and bright in gaps & outer background
        let dog_lum = apply_dog_depool(&lum, 1.2, 12.0);
        for &by in &bar_ys {
            assert!(
                dog_lum.get(64, by + 1) < 175.0,
                "bar center at y={} should be dark ridge, got {}",
                by + 1,
                dog_lum.get(64, by + 1)
            );
        }
        for &gy in &gap_ys {
            assert!(
                dog_lum.get(64, gy) > 200.0,
                "gap at y={gy} should be suppressed by DoG, got {}",
                dog_lum.get(64, gy)
            );
        }
        assert!(dog_lum.get(6, 6) > 240.0, "outer background should stay white");

        // Verify artifact mask with DoG separates all 4 parallel bars cleanly
        let dog_cfg = ArtifactExtractConfig {
            dog: true,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            ..Default::default()
        };
        let dog_mask = extract_artifact_mask(&lum, &dog_cfg);
        for &by in &bar_ys {
            assert!(
                dog_mask.get(64, by + 1),
                "bar at y={} should be foreground under DoG",
                by + 1
            );
        }
        for &gy in &gap_ys {
            assert!(
                !dog_mask.get(64, gy),
                "gap at y={gy} should be cleanly separated under DoG"
            );
        }

        // Also verify flat blank image returns uniform 255.0
        let flat = GrayImageF32::from_vec(32, 32, vec![180.0; 32 * 32]);
        let flat_dog = apply_dog_depool(&flat, 1.2, 12.0);
        assert!(flat_dog.data.iter().all(|&v| (v - 255.0).abs() < 1e-4));
    }

    #[test]
    fn test_scale_adaptive_dog_preserves_solid_cores_on_high_res_wide_strokes() {
        // 480x480 macro-resolution image containing 30px-wide dark vertical and horizontal strokes
        // (lum = 20) on a light ceramic background (lum = 230).
        // Sublinear scale-adaptive DoG scales sigmas by sqrt(480/220) ≈ 1.48x to ~(1.77, 17.7),
        // preserving solid filled cores while keeping sigma_small crisp on pooled parallel bars.
        let w = 480usize;
        let h = 480usize;
        let mut lum = GrayImageF32::from_vec(w, h, vec![230.0; w * h]);
        // 30px-wide vertical stem: x in 225..255, y in 80..400
        for y in 80..400 {
            for x in 225..255 {
                lum.set(x, y, 20.0);
            }
        }
        // 30px-wide horizontal crossbar: x in 100..380, y in 225..255
        for y in 225..255 {
            for x in 100..380 {
                lum.set(x, y, 20.0);
            }
        }

        let dog_lum = apply_dog_depool(&lum, 1.2, 12.0);
        // Core of the 30px vertical stem (away from intersection, y=140) must be darker than its edges
        let v_core = dog_lum.get(240, 140);
        let v_edge_l = dog_lum.get(226, 140);
        let v_edge_r = dog_lum.get(254, 140);
        assert!(
            v_core < 115.0 && v_core <= v_edge_l + 5.0 && v_core <= v_edge_r + 5.0,
            "scale-adaptive DoG must keep 30px vertical stroke core solid (core={v_core:.1}, edges={v_edge_l:.1}/{v_edge_r:.1})"
        );
        // Core of the 30px horizontal crossbar (away from intersection, x=140) must also be solid
        let h_core = dog_lum.get(140, 240);
        let h_edge_t = dog_lum.get(140, 226);
        let h_edge_b = dog_lum.get(140, 254);
        assert!(
            h_core < 115.0 && h_core <= h_edge_t + 5.0 && h_core <= h_edge_b + 5.0,
            "scale-adaptive DoG must keep 30px horizontal stroke core solid (core={h_core:.1}, edges={h_edge_t:.1}/{h_edge_b:.1})"
        );
        assert!(
            dog_lum.get(20, 20) > 240.0,
            "far background must remain white, got {}",
            dog_lum.get(20, 20)
        );

        // Verify downstream binarize_glyph and extract_artifact_mask with --dog keep solid cores
        let bcfg = BinarizeConfig {
            dog: true,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            ..Default::default()
        };
        let bmask = binarize_glyph(&lum, &bcfg).unwrap();
        for x in 230..250 {
            assert!(
                bmask.get(x, 140),
                "binarize_glyph --dog hollowed vertical stroke core at x={x}"
            );
        }
        for y in 230..250 {
            assert!(
                bmask.get(140, y),
                "binarize_glyph --dog hollowed horizontal stroke core at y={y}"
            );
        }

        let acfg = ArtifactExtractConfig {
            dog: true,
            dog_sigma_small: 1.2,
            dog_sigma_large: 12.0,
            ..Default::default()
        };
        let amask = extract_artifact_mask(&lum, &acfg);
        for x in 230..250 {
            assert!(
                amask.get(x, 140),
                "extract_artifact_mask --dog hollowed vertical stroke core at x={x}"
            );
        }
        for y in 230..250 {
            assert!(
                amask.get(140, y),
                "extract_artifact_mask --dog hollowed horizontal stroke core at y={y}"
            );
        }
    }

    #[test]
    fn test_drop_border_components_rejects_shadow_and_guards_full_bleed_glyph() {
        // Case A: Dark border shadow band touching left & top edges + interior glyph
        // -> border shadow dropped cleanly, interior glyph preserved intact.
        let mut mask = BinaryMask::zeros(64, 64);
        // Dark border shadow along left edge (x in 0..8, y in 0..50 -> 400 px)
        for y in 0..50 {
            for x in 0..8 {
                mask.set(x, y, true);
            }
        }
        // Interior glyph (20x20 square at x in 24..44, y in 20..40 -> 400 px, 50% >= 15%)
        for y in 20..40 {
            for x in 24..44 {
                mask.set(x, y, true);
            }
        }
        let cleaned = drop_border_touching_components(&mask);
        assert_eq!(cleaned.count_ones(), 400);
        assert!(!cleaned.get(0, 10), "left border shadow must be dropped");
        assert!(!cleaned.get(7, 25), "border shadow interior must be dropped");
        assert!(cleaned.get(30, 30), "interior glyph must be preserved");
        let bb = tight_bbox(&cleaned).unwrap();
        assert_eq!((bb.x0, bb.y0, bb.x1, bb.y1), (24, 20, 44, 40));

        // Case A2: End-to-end through binarize_glyph and extract_artifact_mask with dark border shadow
        let mut lum = GrayImageF32::from_vec(80, 80, vec![235.0; 80 * 80]);
        // Dark border shadow touching top edge (y in 0..10, x in 10..70)
        for y in 0..10 {
            for x in 10..70 {
                lum.set(x, y, 25.0);
            }
        }
        // Clean interior glyph cross (x in 30..50, y in 30..50)
        for y in 28..56 {
            for x in 37..43 {
                lum.set(x, y, 20.0);
            }
        }
        for y in 39..45 {
            for x in 26..54 {
                lum.set(x, y, 20.0);
            }
        }
        let bcfg = BinarizeConfig {
            drop_border_components: true,
            ..Default::default()
        };
        let bmask = binarize_glyph(&lum, &bcfg).unwrap();
        let bbb = tight_bbox(&bmask).unwrap();
        assert!(
            bbb.y0 >= 24,
            "border shadow at top should be dropped in binarize_glyph, got y0={}",
            bbb.y0
        );
        let acfg = ArtifactExtractConfig {
            drop_border_components: true,
            ..Default::default()
        };
        let amask = extract_artifact_mask(&lum, &acfg);
        let abb = tight_bbox(&amask).unwrap();
        assert!(
            abb.y0 >= 24,
            "border shadow at top should be dropped in extract_artifact_mask, got y0={}",
            abb.y0
        );

        // Case B: Single full-bleed glyph touching border -> safety guard (<15% interior ink)
        // keeps the full-bleed glyph intact!
        let mut full_bleed = BinaryMask::zeros(64, 64);
        // Main glyph spanning x in 0..50, y in 10..54 (touches x=0)
        for y in 10..54 {
            for x in 0..50 {
                if !(16..48).contains(&y) || x < 6 || (22..28).contains(&x) {
                    full_bleed.set(x, y, true);
                }
            }
        }
        // Plus a tiny 2x2 interior dot (< 15% of total ink)
        full_bleed.set(55, 30, true);
        full_bleed.set(56, 30, true);
        full_bleed.set(55, 31, true);
        full_bleed.set(56, 31, true);

        let guarded = drop_border_touching_components(&full_bleed);
        assert_eq!(
            guarded, full_bleed,
            "safety guard must keep full-bleed glyph intact when interior ink < 15%"
        );
    }

    #[test]
    fn test_drop_border_components_drops_rim_shadow_and_preserves_central_grazing_stroke() {
        // 100x100 canvas containing:
        // (a) A thin curved rim shadow touching the right border (x in 92..100, y in 10..90)
        // (b) A tall central vertical stroke spanning 78% of height (y in 0..78, x in 46..52)
        //     whose top tip barely grazes y == 0
        // (c) An interior radical component (x in 18..36, y in 26..72) supplying >30% interior ink
        let mut mask = BinaryMask::zeros(100, 100);

        // (a) Thin curved rim shadow along right border (x=94..100, slightly curved)
        for y in 10..90 {
            let dy = (y as f64 - 50.0) / 40.0;
            let curve_shift = (dy * dy * 4.0).round() as usize;
            let x_start = 94usize.saturating_sub(curve_shift);
            let x_end = (x_start + 5).min(100);
            for x in x_start..x_end {
                mask.set(x, y, true);
            }
            // Ensure edge contact on x == 99 near top/bottom curve
            if !(22..=78).contains(&y) {
                for x in 96..100 {
                    mask.set(x, y, true);
                }
            }
        }

        // (b) Tall central vertical stroke grazing y == 0 (y in 0..78, x in 47..53)
        for y in 0..78 {
            for x in 47..53 {
                mask.set(x, y, true);
            }
        }

        // (c) Detached interior radical component on the left (x in 18..36, y in 26..72)
        for y in 26..72 {
            for x in 18..24 {
                mask.set(x, y, true);
            }
            if (44..50).contains(&y) {
                for x in 18..36 {
                    mask.set(x, y, true);
                }
            }
        }

        let cleaned = drop_border_touching_components(&mask);
        // (a) Right-edge curved rim shadow MUST be dropped
        assert!(
            !cleaned.get(99, 15) && !cleaned.get(95, 50) && !cleaned.get(99, 85),
            "right-edge peripheral rim shadow must be dropped"
        );
        // (b) Tall central stroke grazing y == 0 MUST be preserved intact
        assert!(
            cleaned.get(49, 0) && cleaned.get(49, 40) && cleaned.get(49, 75),
            "tall central stroke grazing y == 0 must be preserved"
        );
        // (c) Interior radical MUST be preserved
        assert!(
            cleaned.get(20, 46) && cleaned.get(32, 46),
            "interior glyph radical must be preserved"
        );
    }

    #[test]
    fn test_close_binary_box_heals_small_gaps_without_inflating_outer_bbox() {
        // Two 10x10 blocks separated by a 2px gap (x in 10..20 and x in 22..32)
        let mut m = BinaryMask::zeros(48, 32);
        for y in 10..20 {
            for x in 10..20 {
                m.set(x, y, true);
            }
            for x in 22..32 {
                m.set(x, y, true);
            }
        }
        assert!(!m.get(20, 15));
        assert!(!m.get(21, 15));

        let closed = close_binary_box(&m, 1);
        assert!(closed.get(20, 15), "2px gap should heal with radius=1 closing");
        assert!(closed.get(21, 15), "2px gap should heal with radius=1 closing");
        // Outer bounding box stays exact [10, 10, 32, 20]
        let bb = tight_bbox(&closed).unwrap();
        assert_eq!((bb.x0, bb.y0, bb.x1, bb.y1), (10, 10, 32, 20));
    }

    #[test]
    fn test_extract_chroma_drop_rgb_and_soft_binarize_recover_faint_strokes_beside_pooled_ink() {
        // 96x96 warm-paper canvas (235, 228, 214) containing:
        // (1) Heavy pooled dark cobalt/black ink blotch on the left (x in 16..34, y in 20..76 -> rgb [15, 18, 28])
        // (2) Faint dry-stamped vermilion/sepia vertical stroke on the right (x in 64..70, y in 20..76 -> rgb [205, 182, 168])
        // In linear min(R,G,B), the heavy blotch pushes hi_99 ~ 200 -> thr ~ 72, wiping out the faint stroke (drop ~ 46).
        // Under sqrt-compressed 3-channel chroma drop (binarize_soft_chroma), BOTH strokes survive cleanly!
        let mut rgb = RgbImage::from_pixel(96, 96, Rgb([235, 228, 214]));
        for y in 20..76 {
            for x in 16..34 {
                rgb.put_pixel(x, y, Rgb([15, 18, 28]));
            }
            for x in 64..70 {
                rgb.put_pixel(x, y, Rgb([205, 182, 168]));
            }
        }
        let dyn_img = DynamicImage::ImageRgb8(rgb);

        let d_map = extract_chroma_drop_rgb(&dyn_img, 0.25);
        assert!(
            d_map.get(25, 48) > 250.0,
            "heavy dark ink should have high 3-channel drop, got {}",
            d_map.get(25, 48)
        );
        assert!(
            d_map.get(67, 48) > 45.0,
            "faint chromatic stroke should gain full 3-channel SNR, got {}",
            d_map.get(67, 48)
        );

        let raw_mask = binarize_glyph(&extract_min_rgb(&dyn_img), &BinarizeConfig::default()).unwrap();
        let soft_mask = binarize_soft_chroma(&dyn_img, &BinarizeConfig::default()).unwrap();

        // Linear binarization loses the faint dry-stamped stroke due to the pooled blotch
        assert!(
            !raw_mask.get(67, 48),
            "expected linear raw binarization to drop faint stroke next to heavy blotch"
        );
        // Soft chromatic sqrt-compressed binarization retains BOTH strokes cleanly
        assert!(
            soft_mask.get(25, 48),
            "soft chroma must keep heavy left stroke"
        );
        assert!(
            soft_mask.get(67, 48),
            "soft chroma must recover faint dry-stamped right stroke"
        );
        assert!(
            !soft_mask.get(48, 48),
            "clean interior background must stay zero"
        );

        // Uniform blank canvas returns None cleanly
        let blank = DynamicImage::ImageRgb8(RgbImage::from_pixel(48, 48, Rgb([230, 225, 215])));
        assert!(binarize_soft_chroma(&blank, &BinarizeConfig::default()).is_none());
    }

    #[test]
    fn test_binarize_glyph_no_false_inversion_on_tight_dim_crop_and_preserves_rubbings() {
        // Case 1: Tightly cropped glyph on a dim/cool glaze (bg=135) where dark strokes (lum=45)
        // cover >60% of the 1px outer border (pushing border median < 95 while interior is light).
        let mut tight = GrayImageF32::from_vec(64, 64, vec![135.0; 64 * 64]);
        for x in 0..64 {
            tight.set(x, 0, 45.0);
            tight.set(x, 63, 45.0);
        }
        for y in 0..64 {
            tight.set(0, y, 45.0);
            tight.set(63, y, 45.0);
        }
        // Interior cross stroke
        for y in 16..48 {
            for x in 29..35 {
                tight.set(x, y, 45.0);
            }
        }
        let m_tight = binarize_glyph(&tight, &BinarizeConfig::default()).unwrap();
        assert!(m_tight.get(32, 32), "interior dark stroke must be foreground");
        assert!(!m_tight.get(16, 16), "cool glaze background must NOT invert to foreground");

        // Case 2: Very dimly lit gray substrate (bg=86 < 95) with dark ink (lum=16):
        // left-skewed tail (global_med - p05 >> p95 - global_med) must NOT invert.
        let mut dim = GrayImageF32::from_vec(64, 64, vec![86.0; 64 * 64]);
        for y in 16..48 {
            for x in 28..36 {
                dim.set(x, y, 16.0);
            }
        }
        let m_dim = binarize_glyph(&dim, &BinarizeConfig::default()).unwrap();
        assert!(m_dim.get(32, 32), "dark stroke on dim gray ground must be foreground");
        assert!(!m_dim.get(10, 10), "dim gray ground must stay background");

        // Case 3: Genuine white-on-black stone rubbing (black ground=30, white stroke=220)
        // MUST still invert cleanly.
        let mut rub = GrayImageF32::from_vec(64, 64, vec![30.0; 64 * 64]);
        for y in 16..48 {
            for x in 28..36 {
                rub.set(x, y, 220.0);
            }
        }
        let m_rub = binarize_glyph(&rub, &BinarizeConfig::default()).unwrap();
        assert!(m_rub.get(32, 32), "white carved rubbing stroke must be foreground");
        assert!(!m_rub.get(10, 10), "black rubbing paper must stay background");
    }
}
