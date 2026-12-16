//! Parallel `rayon` ROIS-DS CODH *Tensho* ZIP archive scanner and native Rust contact-sheet renderer.

use crate::descriptor::{
    build_query_descriptors, compute_glyph_descriptor, score_candidate, DescriptorConfig,
    MatchMode, QueryDescriptors,
};
use crate::preprocess::{
    binarize_glyph, extract_artifact_mask, extract_grayscale, extract_min_rgb, load_image_bytes,
    load_image_path, tight_bbox, ArtifactExtractConfig, BinarizeConfig, BinaryMask,
};
use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zip::ZipArchive;

const IMAGE_EXTENSIONS: [&str; 7] = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"];

/// Resolve a ROIS-DS CODH Tensho dataset identifier (e.g. `TE00001`) to its readable title.
pub fn resolve_codh_book_label(book_id: &str) -> String {
    match book_id {
        "TE00001" => "金石韻府".to_string(),
        "TE00002" => "摭古遺文".to_string(),
        "TE00003" => "聯珠篆文".to_string(),
        "TE00004" => "万象千字文".to_string(),
        "TE00005" => "汗簡".to_string(),
        "TE00006" => "韻府古篆彙選1".to_string(),
        "TE00007" => "韻府古篆彙選2".to_string(),
        "TE00024" => "新撰篆書字典上".to_string(),
        "TE00025" => "新撰篆書字典中".to_string(),
        "TE00026" => "新撰篆書字典下".to_string(),
        "TE00040" => "漢印分韻1".to_string(),
        "TE00041" => "漢印分韻2".to_string(),
        "TE00042" => "漢印分韻3".to_string(),
        "TE00043" => "漢印分韻4".to_string(),
        _ => {
            if book_id.len() == 7 && (book_id.starts_with("TE0004") || book_id.starts_with("TE0005"))
            {
                format!("朝陽閣字鑑({})", &book_id[5..7])
            } else {
                book_id.to_string()
            }
        }
    }
}

/// Parsed metadata for a CODH ZIP member entry.
#[derive(Clone, Debug)]
pub struct ParsedCodhMember {
    pub zip_path: PathBuf,
    pub member: String,
    pub ch: char,
    pub codepoint: String,
    pub book_id: String,
}

fn find_unicode_codepoint(s: &str) -> Option<(char, String)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 5 < bytes.len() {
        if bytes[i] == b'U' && bytes[i + 1] == b'+' {
            let start = i + 2;
            let mut end = start;
            while end < bytes.len() && end - start < 6 && bytes[end].is_ascii_hexdigit() {
                end += 1;
            }
            if end - start >= 4 {
                if let Ok(cp) = u32::from_str_radix(&s[start..end], 16) {
                    if let Some(ch) = char::from_u32(cp) {
                        return Some((ch, format!("U+{cp:04X}")));
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn find_book_id(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 6 < bytes.len() {
        if bytes[i] == b'T'
            && bytes[i + 1] == b'E'
            && bytes[i + 2..i + 7].iter().all(|b| b.is_ascii_digit())
        {
            return Some(s[i..i + 7].to_string());
        }
        i += 1;
    }
    None
}

/// Extract `(char, codepoint, book_id)` from a CODH ZIP archive member path.
pub fn parse_codh_member(
    member: &str,
    fallback_book_id: Option<&str>,
) -> Option<(char, String, String)> {
    if member.ends_with('/') || member.contains("__MACOSX") {
        return None;
    }
    let base = member.rsplit('/').next().unwrap_or(member);
    if base.is_empty() || base.starts_with('.') {
        return None;
    }
    let lower = base.to_ascii_lowercase();
    if !IMAGE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext)) {
        return None;
    }

    let (ch, codepoint) = find_unicode_codepoint(base).or_else(|| find_unicode_codepoint(member))?;
    let book_id = find_book_id(member)
        .or_else(|| fallback_book_id.map(str::to_string))
        .unwrap_or_else(|| "UNKNOWN".to_string());

    Some((ch, codepoint, book_id))
}

/// Single ranked CODH match entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodhHit {
    pub char: String,
    pub codepoint: String,
    pub book_id: String,
    pub book_name: String,
    pub zip_path: String,
    pub member: String,
    pub score: f32,
    pub full_score: f32,
    pub top_score: f32,
    pub bot_score: f32,
    pub aspect: f32,
}

/// Calibration rank info for an optional expected character.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpectedRankInfo {
    pub char: String,
    pub codepoint: String,
    pub rank: usize,
    pub score: f32,
    pub book_id: String,
    pub book_name: String,
}

/// Complete JSON-serializable report returned by `scan_codh_zips`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodhScanReport {
    pub engine: String,
    pub query: String,
    pub mode: String,
    pub scanned_entries: usize,
    pub valid_glyphs: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub glyphs_per_sec: f64,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<CodhHit>,
}

/// Configuration for parallel CODH ZIP scanning.
#[derive(Clone, Debug)]
pub struct CodhScanConfig {
    pub mode: MatchMode,
    pub top_k: usize,
    pub max_per_char: usize,
    pub color_query: bool,
    pub chunk_size: usize,
    pub min_fill_ratio: f32,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub min_bbox_dim: usize,
    pub descriptor: DescriptorConfig,
    pub binarize: BinarizeConfig,
}

impl Default for CodhScanConfig {
    fn default() -> Self {
        Self {
            mode: MatchMode::Balanced,
            top_k: 50,
            max_per_char: 2,
            color_query: false,
            chunk_size: 256,
            min_fill_ratio: 0.015,
            max_fill_ratio: 0.68,
            min_aspect: 0.14,
            max_aspect: 7.0,
            min_bbox_dim: 8,
            descriptor: DescriptorConfig::default(),
            binarize: BinarizeConfig::default(),
        }
    }
}

/// Filter out solid ink blobs and degenerate thin slivers.
fn passes_glyph_quality_filter(mask: &BinaryMask, cfg: &CodhScanConfig) -> bool {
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

/// Extract query binary mask from an image file path.
pub fn extract_query_mask_from_path(
    query_path: &Path,
    color_mode: bool,
    bin_cfg: &BinarizeConfig,
) -> Result<BinaryMask> {
    let img = load_image_path(query_path)?;
    if color_mode {
        let lum = extract_min_rgb(&img);
        binarize_glyph(&lum, bin_cfg)
            .ok_or_else(|| anyhow!("failed to binarize color query glyph: {}", query_path.display()))
    } else {
        let lum = extract_grayscale(&img);
        let mask = extract_artifact_mask(&lum, &ArtifactExtractConfig::default());
        if mask.count_ones() >= 12 {
            Ok(mask)
        } else {
            // Fall back to min-RGB adaptive binarization for clean black-on-white query crops
            let lum_min = extract_min_rgb(&img);
            binarize_glyph(&lum_min, bin_cfg)
                .ok_or_else(|| anyhow!("no foreground ink found in query: {}", query_path.display()))
        }
    }
}

/// Scan one or more CODH *Tensho* ZIP archives in parallel across all CPU cores using `rayon`.
pub fn scan_codh_zips(
    query_path: &Path,
    zip_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_char: Option<char>,
    cfg: &CodhScanConfig,
) -> Result<CodhScanReport> {
    let t0 = Instant::now();

    let query_mask = extract_query_mask_from_path(query_path, cfg.color_query, &cfg.binarize)?;
    let query_desc: QueryDescriptors = build_query_descriptors(&query_mask, &cfg.descriptor)
        .ok_or_else(|| anyhow!("query glyph has too few pixels to compute descriptor"))?;

    // Phase 1: Enumerate all matching ZIP entries
    let mut chunks: Vec<(PathBuf, Vec<ParsedCodhMember>)> = Vec::new();
    let mut total_entries = 0usize;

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
        total_entries += members.len();
        let csize = cfg.chunk_size.max(1);
        for slice in members.chunks(csize) {
            chunks.push((zp.clone(), slice.to_vec()));
        }
    }

    // Phase 2: Parallel scan across all CPU cores (each worker opens its own buffered ZipArchive)
    let valid_counter = AtomicUsize::new(0);
    let filtered_counter = AtomicUsize::new(0);

    let chunk_hits: Vec<Vec<CodhHit>> = chunks
        .par_iter()
        .map(|(zp, entries)| {
            let file = match File::open(zp) {
                Ok(f) => f,
                Err(_) => return Vec::new(),
            };
            let mut archive = match ZipArchive::new(BufReader::new(file)) {
                Ok(a) => a,
                Err(_) => return Vec::new(),
            };
            let mut raw_buf = Vec::with_capacity(16 * 1024);
            let mut local_hits = Vec::with_capacity(entries.len());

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
                if !passes_glyph_quality_filter(&mask, cfg) {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let desc = match compute_glyph_descriptor(&mask, &cfg.descriptor) {
                    Some(d) => d,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };

                valid_counter.fetch_add(1, Ordering::Relaxed);
                let bd = score_candidate(
                    &query_desc,
                    &desc,
                    cfg.mode,
                    cfg.descriptor.aspect_tolerance,
                    cfg.descriptor.aspect_penalty,
                );
                local_hits.push(CodhHit {
                    char: entry.ch.to_string(),
                    codepoint: entry.codepoint.clone(),
                    book_id: entry.book_id.clone(),
                    book_name: resolve_codh_book_label(&entry.book_id),
                    zip_path: entry.zip_path.to_string_lossy().to_string(),
                    member: entry.member.clone(),
                    score: (bd.score * 10000.0).round() / 10000.0,
                    full_score: (bd.full_score * 10000.0).round() / 10000.0,
                    top_score: (bd.top_score * 10000.0).round() / 10000.0,
                    bot_score: (bd.bot_score * 10000.0).round() / 10000.0,
                    aspect: (desc.aspect * 1000.0).round() / 1000.0,
                });
            }
            local_hits
        })
        .collect();

    let mut all_hits: Vec<CodhHit> = chunk_hits.into_iter().flatten().collect();
    all_hits.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Optional calibration rank check
    let expected_rank = expected_char.and_then(|target| {
        let target_s = target.to_string();
        all_hits
            .iter()
            .enumerate()
            .find(|(_, h)| h.char == target_s)
            .map(|(idx, h)| ExpectedRankInfo {
                char: h.char.clone(),
                codepoint: h.codepoint.clone(),
                rank: idx + 1,
                score: h.score,
                book_id: h.book_id.clone(),
                book_name: h.book_name.clone(),
            })
    });

    // Apply max_per_char deduplication & top_k truncation
    let mut selected = Vec::with_capacity(cfg.top_k.min(all_hits.len()));
    let mut counts: HashMap<String, usize> = HashMap::new();
    for hit in all_hits {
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

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let valid_glyphs = valid_counter.load(Ordering::Relaxed);
    let filtered_out = filtered_counter.load(Ordering::Relaxed);
    let gps = if elapsed_secs > 1e-6 {
        total_entries as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(CodhScanReport {
        engine: "rust".to_string(),
        query: query_path.to_string_lossy().to_string(),
        mode: cfg.mode.as_str().to_string(),
        scanned_entries: total_entries,
        valid_glyphs,
        filtered_out,
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        glyphs_per_sec: (gps * 10.0).round() / 10.0,
        expected_rank,
        matches: selected,
    })
}

/// Render a visual contact-sheet PNG directly in Rust (query + top matched glyphs from ZIPs).
pub fn render_codh_contact_sheet(
    query_path: &Path,
    hits: &[CodhHit],
    out_path: &Path,
    cols: usize,
) -> Result<()> {
    let cols = cols.max(2);
    let tile_w = 128u32;
    let tile_h = 158u32;
    let pad = 12u32;
    let header_h = 34u32;

    let total_tiles = 1 + hits.len();
    let rows = (total_tiles + cols - 1) / cols;
    let sheet_w = pad + (cols as u32) * (tile_w + pad);
    let sheet_h = header_h + pad + (rows as u32) * (tile_h + pad);

    let mut canvas = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([246, 246, 242]));

    // Header text
    draw_ascii_text(
        &mut canvas,
        pad,
        10,
        &format!("EPIGRAPHY-RS CODH MATCH ({} HITS)", hits.len()),
        Rgb([25, 25, 30]),
        2,
    );

    // Tile 0: Query glyph
    let q_img = load_image_path(query_path)?;
    paste_tile(
        &mut canvas,
        pad,
        header_h + pad,
        tile_w,
        tile_h,
        &q_img.to_rgb8(),
        "QUERY",
        1.0,
        Rgb([195, 45, 40]),
    );

    // Cache open ZIP archives while rendering matched thumbnails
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

        let label = format!("#{} {} {:.2}", idx + 1, hit.codepoint, hit.score);
        paste_tile(
            &mut canvas,
            tx,
            ty,
            tile_w,
            tile_h,
            &thumb,
            &label,
            hit.score.clamp(0.0, 1.0),
            Rgb([40, 95, 165]),
        );
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to save contact sheet: {}", out_path.display()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn paste_tile(
    canvas: &mut RgbImage,
    tx: u32,
    ty: u32,
    tw: u32,
    th: u32,
    thumb: &RgbImage,
    label: &str,
    score: f32,
    accent: Rgb<u8>,
) {
    // White card background + 1px border
    for y in ty..ty + th {
        for x in tx..tx + tw {
            let is_border = x == tx || x == tx + tw - 1 || y == ty || y == ty + th - 1;
            let color = if is_border {
                Rgb([205, 205, 200])
            } else {
                Rgb([255, 255, 255])
            };
            canvas.put_pixel(x, y, color);
        }
    }

    // Fit thumbnail aspect-preserving inside top (tw - 8) x (tw - 8) box
    let box_s = tw - 12;
    let (iw, ih) = thumb.dimensions();
    let scale = (box_s as f32 / iw.max(1) as f32).min(box_s as f32 / ih.max(1) as f32);
    let nw = ((iw as f32 * scale).round() as u32).clamp(1, box_s);
    let nh = ((ih as f32 * scale).round() as u32).clamp(1, box_s);
    let resized = image::imageops::resize(thumb, nw, nh, FilterType::Triangle);

    let ox = tx + 6 + (box_s - nw) / 2;
    let oy = ty + 6 + (box_s - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
        }
    }

    // Score bar
    let bar_x = tx + 6;
    let bar_y = ty + box_s + 12;
    let bar_w = tw - 12;
    let fill_w = ((bar_w as f32 * score.clamp(0.0, 1.0)).round() as u32).min(bar_w);
    for y in bar_y..bar_y + 5 {
        for x in 0..bar_w {
            let c = if x < fill_w {
                accent
            } else {
                Rgb([232, 232, 228])
            };
            canvas.put_pixel(bar_x + x, y, c);
        }
    }

    // Label text
    draw_ascii_text(canvas, tx + 6, bar_y + 10, label, Rgb([30, 30, 35]), 1);
}

/// Minimal 5x7 bitmap ASCII renderer for dependency-free contact-sheet labels.
pub(crate) fn draw_ascii_text(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    text: &str,
    color: Rgb<u8>,
    scale: u32,
) {
    let sc = scale.max(1);
    let (w, h) = img.dimensions();
    let mut cx = x0;
    for ch in text.chars() {
        let glyph = ascii_glyph_5x7(ch.to_ascii_uppercase());
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5u32 {
                if (bits >> (4 - col_idx)) & 1 != 0 {
                    for dy in 0..sc {
                        for dx in 0..sc {
                            let px = cx + col_idx * sc + dx;
                            let py = y0 + (row_idx as u32) * sc + dy;
                            if px < w && py < h {
                                img.put_pixel(px, py, color);
                            }
                        }
                    }
                }
            }
        }
        cx = cx.saturating_add(6 * sc);
    }
}

fn ascii_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageOutputFormat;
    use std::io::{Cursor, Write};
    use tempfile::tempdir;
    use zip::write::FileOptions;
    use zip::ZipWriter;

    fn make_glyph_png(kind: &str, red: bool) -> Vec<u8> {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
        let ink = if red {
            Rgb([210, 24, 20])
        } else {
            Rgb([22, 22, 22])
        };
        match kind {
            "arch" => {
                for y in 8..13 {
                    for x in 10..54 {
                        img.put_pixel(x, y, ink);
                    }
                }
                for y in 13..56 {
                    for x in 10..15 {
                        img.put_pixel(x, y, ink);
                    }
                    for x in 49..54 {
                        img.put_pixel(x, y, ink);
                    }
                    for x in 30..34 {
                        img.put_pixel(x, y, ink);
                    }
                }
                for y in 30..34 {
                    for x in 16..48 {
                        img.put_pixel(x, y, ink);
                    }
                }
            }
            "cross_x" => {
                for i in 10..54 {
                    for d in 0..5 {
                        img.put_pixel(i + d, i, ink);
                        img.put_pixel(63 - i - d, i, ink);
                    }
                }
            }
            _ => {
                // Solid blob (should be filtered or low-scoring)
                for y in 10..54 {
                    for x in 10..54 {
                        img.put_pixel(x, y, ink);
                    }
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
    fn test_parse_codh_member_and_book_names() {
        let parsed = parse_codh_member("TE00001/characters/U+5BCC/TE00001_001.jpg", None).unwrap();
        assert_eq!(parsed.0, '富');
        assert_eq!(parsed.1, "U+5BCC");
        assert_eq!(parsed.2, "TE00001");
        assert_eq!(resolve_codh_book_label("TE00001"), "金石韻府");
        assert_eq!(resolve_codh_book_label("TE00048"), "朝陽閣字鑑(48)");
        assert!(parse_codh_member("__MACOSX/._U+5BCC.jpg", None).is_none());
    }

    #[test]
    fn test_parallel_codh_zip_scan_and_contact_sheet() {
        let dir = tempdir().unwrap();
        let query_path = dir.path().join("query.png");
        std::fs::write(&query_path, make_glyph_png("arch", false)).unwrap();

        let zip_path = dir.path().join("TE00001.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            // Red vermilion target glyph should still match #1!
            zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("arch", true)).unwrap();

            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x", false)).unwrap();

            zw.start_file("TE00001/characters/U+7530/003.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("blob", false)).unwrap();

            zw.finish().unwrap();
        }

        let cfg = CodhScanConfig {
            mode: MatchMode::Balanced,
            top_k: 10,
            ..Default::default()
        };
        let report =
            scan_codh_zips(&query_path, &[zip_path], None, Some('富'), &cfg).unwrap();
        assert_eq!(report.scanned_entries, 3);
        assert!(report.filtered_out >= 1); // solid blob filtered out
        assert!(!report.matches.is_empty());
        assert_eq!(report.matches[0].char, "富");
        assert_eq!(report.matches[0].book_name, "金石韻府");
        assert_eq!(report.expected_rank.as_ref().unwrap().rank, 1);

        let sheet_path = dir.path().join("sheet.png");
        render_codh_contact_sheet(&query_path, &report.matches, &sheet_path, 4).unwrap();
        assert!(sheet_path.exists());
    }
}
