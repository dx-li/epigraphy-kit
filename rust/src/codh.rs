//! Parallel `rayon` ROIS-DS CODH *Tensho* ZIP archive scanner and native Rust contact-sheet renderer.

use crate::descriptor::{
    build_query_descriptor_set, compute_glyph_descriptor_with_chamfer, score_candidate_set,
    DescriptorConfig, MatchMode, QueryDescriptorSet,
};
use crate::features::{format_angle_short, ChamferGrid};
use crate::preprocess::{
    binarize_glyph, extract_artifact_mask, extract_grayscale, extract_min_rgb, load_image_bytes,
    load_image_path, tight_bbox, ArtifactExtractConfig, BinarizeConfig, BinaryMask,
};
use crate::sheet::{
    draw_ascii_text, paste_tile_card, COLOR_BG, COLOR_MIRROR_BORDER, COLOR_ORIG_BORDER,
    COLOR_QUERY_ACCENT, COLOR_QUERY_BORDER, COLOR_TEXT,
};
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
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_score: Option<f32>,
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
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
}

/// Complete JSON-serializable report returned by `scan_codh_zips`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodhScanReport {
    pub engine: String,
    pub query: String,
    pub mode: String,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub preserve_aspect: bool,
    #[serde(default)]
    pub angles: Vec<f32>,
    #[serde(default)]
    pub chamfer_weight: f32,
    pub top_weight: f32,
    pub bot_weight: f32,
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
    /// When true, score every candidate against both original and horizontally mirrored (`反書`) query.
    pub mirror: bool,
    /// Query rotation angles in degrees to precompute once before scanning (default: `[0.0]`).
    pub angles: Vec<f32>,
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
            mirror: false,
            angles: vec![0.0],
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
    cfg.descriptor.validate_weights()?;

    let query_mask = extract_query_mask_from_path(query_path, cfg.color_query, &cfg.binarize)?;
    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };
    let query_desc: QueryDescriptorSet =
        build_query_descriptor_set(&query_mask, &cfg.descriptor, cfg.mirror, &effective_angles)
            .ok_or_else(|| anyhow!("query glyph has too few pixels to compute descriptor"))?;
    let use_chamfer = cfg.descriptor.chamfer_weight > 0.0;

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
                if !passes_glyph_quality_filter(&mask, cfg) {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let desc = match compute_glyph_descriptor_with_chamfer(
                    &mask,
                    &cfg.descriptor,
                    if use_chamfer {
                        Some(&mut chamfer_scratch)
                    } else {
                        None
                    },
                ) {
                    Some(d) => d,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };

                valid_counter.fetch_add(1, Ordering::Relaxed);
                let bd = score_candidate_set(
                    &query_desc,
                    &desc,
                    if use_chamfer {
                        Some(&chamfer_scratch)
                    } else {
                        None
                    },
                    cfg.mode,
                    &cfg.descriptor,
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
                    mirrored: bd.mirrored,
                    angle: bd.angle,
                    chamfer_score: bd.chamfer_score.map(|c| (c * 10000.0).round() / 10000.0),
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
                mirrored: h.mirrored,
                angle: h.angle,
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
        mirror: cfg.mirror,
        preserve_aspect: cfg.descriptor.preserve_aspect,
        angles: effective_angles,
        chamfer_weight: cfg.descriptor.chamfer_weight,
        top_weight: cfg.descriptor.top_weight,
        bot_weight: cfg.descriptor.bot_weight,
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
    let tile_w = 136u32;
    let tile_h = 166u32;
    let pad = 12u32;
    let header_h = 34u32;

    let total_tiles = 1 + hits.len();
    let rows = (total_tiles + cols - 1) / cols;
    let sheet_w = pad + (cols as u32) * (tile_w + pad);
    let sheet_h = header_h + pad + (rows as u32) * (tile_h + pad);

    let mut canvas = RgbImage::from_pixel(sheet_w, sheet_h, COLOR_BG);

    let any_mirrored = hits.iter().any(|h| h.mirrored);
    let header = if any_mirrored {
        format!("EPIGRAPHY-RS CODH ({} HITS) [B=ORIG R=MIR]", hits.len())
    } else {
        format!("EPIGRAPHY-RS CODH MATCH ({} HITS)", hits.len())
    };
    draw_ascii_text(&mut canvas, pad, 10, &header, COLOR_TEXT, 2);

    // Tile 0: Query glyph
    let q_img = load_image_path(query_path)?;
    paste_tile_card(
        &mut canvas,
        pad,
        header_h + pad,
        tile_w,
        tile_h,
        &q_img.to_rgb8(),
        "QUERY",
        None,
        1.0,
        COLOR_QUERY_BORDER,
        COLOR_QUERY_ACCENT,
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

        let ang_s = format_angle_short(hit.angle);
        let label = match (hit.mirrored, ang_s.is_empty()) {
            (true, true) => format!("#{} {} {:.2} M", idx + 1, hit.codepoint, hit.score),
            (false, true) => format!("#{} {} {:.2}", idx + 1, hit.codepoint, hit.score),
            (true, false) => format!("#{} {} {:.2} M {}", idx + 1, hit.codepoint, hit.score, ang_s),
            (false, false) => format!("#{} {} {:.2} {}", idx + 1, hit.codepoint, hit.score, ang_s),
        };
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
            &label,
            None,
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
        .with_context(|| format!("failed to save contact sheet: {}", out_path.display()))?;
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

    fn make_asymmetric_png(flipped: bool) -> Vec<u8> {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
        let ink = Rgb([22, 22, 22]);
        for y in 8..56 {
            for x in 10..15 {
                img.put_pixel(x, y, ink);
            }
        }
        for y in 8..13 {
            for x in 10..54 {
                img.put_pixel(x, y, ink);
            }
        }
        for y in 12..32 {
            for x in 49..54 {
                img.put_pixel(x, y, ink);
            }
        }
        for y in 30..34 {
            for x in 10..52 {
                img.put_pixel(x, y, ink);
            }
        }
        let final_img = if flipped {
            image::imageops::flip_horizontal(&img)
        } else {
            img
        };
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(final_img)
            .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn test_codh_zip_mirror_scan_detects_reversed_glyph() {
        let dir = tempdir().unwrap();
        let query_path = dir.path().join("asym_q.png");
        std::fs::write(&query_path, make_asymmetric_png(false)).unwrap();

        let zip_path = dir.path().join("TE00001.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            // Target character U+53CD (反) stored horizontally mirrored!
            zw.start_file("TE00001/characters/U+53CD/001.png", opts)
                .unwrap();
            zw.write_all(&make_asymmetric_png(true)).unwrap();
            // Distractor
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x", false)).unwrap();
            zw.finish().unwrap();
        }

        let cfg = CodhScanConfig {
            mirror: true,
            top_k: 5,
            ..Default::default()
        };
        let report =
            scan_codh_zips(&query_path, &[zip_path], None, Some('反'), &cfg).unwrap();
        assert!(report.mirror);
        assert_eq!(report.matches[0].char, "反");
        assert!(report.matches[0].mirrored);
        assert!(report.matches[0].score > 0.88);
        assert!(report.expected_rank.as_ref().unwrap().mirrored);
    }
}
