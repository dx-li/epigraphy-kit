//! Parallel `rayon` ROIS-DS CODH *Tensho* ZIP archive scanner and native Rust contact-sheet renderer.

use crate::descriptor::{
    build_query_descriptor_set, compute_glyph_descriptor_with_chamfer, merge_multi_aspect_score,
    prepare_canvas_skeleton_and_thick, score_candidate_set, DescriptorConfig, MatchMode,
    QueryDescriptorSet, ScoreBreakdown,
};
use crate::features::{format_angle_short, ChamferGrid};
use crate::preprocess::{
    binarize_glyph, extract_artifact_mask, extract_grayscale, extract_min_rgb, load_image_bytes,
    load_image_path, tight_bbox, ArtifactExtractConfig, BinarizeConfig, BinaryMask,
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

pub(crate) fn find_book_id(s: &str) -> Option<String> {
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(skip)]
    pub mask_hash: u64,
}

/// Calibration rank info for an optional expected character (variant-alias aware).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpectedRankInfo {
    pub char: String,
    pub codepoint: String,
    /// Distinct-character rank (1-based, post-dedup; equals position when `--max-per-char 1`).
    pub rank: usize,
    /// Raw 1-based rank among all deduped hits before `--max-per-char` filtering.
    #[serde(default)]
    pub raw_rank: usize,
    /// Distinct-character 1-based rank (number of distinct characters ahead + 1).
    #[serde(default)]
    pub distinct_char_rank: usize,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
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
    pub multi_aspect: bool,
    #[serde(default)]
    pub angles: Vec<f32>,
    #[serde(default)]
    pub chamfer_weight: f32,
    pub top_weight: f32,
    pub bot_weight: f32,
    #[serde(default)]
    pub dedup_identical: bool,
    #[serde(default)]
    pub zscore_books: bool,
    #[serde(default)]
    pub duplicates_collapsed: usize,
    pub scanned_entries: usize,
    pub valid_glyphs: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub glyphs_per_sec: f64,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<CodhHit>,
}

/// Per-query match results within a multi-query `match-codh` batch report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryCodhResult {
    pub query: String,
    pub query_name: String,
    #[serde(default)]
    pub duplicates_collapsed: usize,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<CodhHit>,
}

/// Complete JSON-serializable report returned by `scan_codh_zips_batch` (2+ queries).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodhBatchScanReport {
    pub engine: String,
    pub mode: String,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub preserve_aspect: bool,
    #[serde(default)]
    pub multi_aspect: bool,
    #[serde(default)]
    pub angles: Vec<f32>,
    #[serde(default)]
    pub chamfer_weight: f32,
    pub top_weight: f32,
    pub bot_weight: f32,
    #[serde(default)]
    pub dedup_identical: bool,
    #[serde(default)]
    pub zscore_books: bool,
    pub scanned_entries: usize,
    pub valid_glyphs: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub glyphs_per_sec: f64,
    pub results: Vec<QueryCodhResult>,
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
    /// When true, evaluate both letterbox and aspect-stretched normalization per candidate,
    /// taking `max(letterbox_score, 0.96 * stretch_score)`.
    pub multi_aspect: bool,
    /// Query rotation angles in degrees to precompute once before scanning (default: `[0.0]`).
    pub angles: Vec<f32>,
    /// Deduplicate hits with identical normalized mask hash or identical quantized score tuple (default: `true`).
    pub dedup_identical: bool,
    /// Normalize scores per book_id via z-score (`(score - mean) / std` for books with >= 30 valid glyphs) and rank by z-score.
    pub zscore_books: bool,
    /// Optional path to dump a side-by-side PNG of the preprocessed normalized mask + 1px skeleton.
    pub save_mask: Option<PathBuf>,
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
            multi_aspect: false,
            angles: vec![0.0],
            dedup_identical: true,
            zscore_books: false,
            save_mask: None,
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

struct PreparedCodhQuery {
    query_path: PathBuf,
    query_name: String,
    expected: Option<char>,
    desc: QueryDescriptorSet,
    desc_stretch: Option<QueryDescriptorSet>,
}

/// Scan one or more CODH *Tensho* ZIP archives in parallel for a single query glyph.
pub fn scan_codh_zips(
    query_path: &Path,
    zip_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_char: Option<char>,
    cfg: &CodhScanConfig,
) -> Result<CodhScanReport> {
    let mut batch = scan_codh_zips_batch(
        &[query_path.to_path_buf()],
        zip_paths,
        char_pool,
        &[expected_char],
        cfg,
    )?;
    let single = batch
        .results
        .pop()
        .ok_or_else(|| anyhow!("internal error: batch CODH scan returned empty results"))?;
    Ok(CodhScanReport {
        engine: batch.engine,
        query: single.query,
        mode: batch.mode,
        mirror: batch.mirror,
        preserve_aspect: batch.preserve_aspect,
        multi_aspect: batch.multi_aspect,
        angles: batch.angles,
        chamfer_weight: batch.chamfer_weight,
        top_weight: batch.top_weight,
        bot_weight: batch.bot_weight,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        duplicates_collapsed: single.duplicates_collapsed,
        scanned_entries: batch.scanned_entries,
        valid_glyphs: batch.valid_glyphs,
        filtered_out: batch.filtered_out,
        elapsed_ms: batch.elapsed_ms,
        glyphs_per_sec: batch.glyphs_per_sec,
        expected_rank: single.expected_rank,
        matches: single.matches,
    })
}

/// Scan one or more CODH *Tensho* ZIP archives in a single parallel pass across one or more
/// query glyphs, decoding and describing each ZIP entry once and scoring all queries simultaneously.
pub fn scan_codh_zips_batch(
    query_paths: &[PathBuf],
    zip_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_chars: &[Option<char>],
    cfg: &CodhScanConfig,
) -> Result<CodhBatchScanReport> {
    let t0 = Instant::now();
    cfg.descriptor.validate_weights()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }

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

    let total_queries = query_paths.len();
    let mut prepared_queries: Vec<PreparedCodhQuery> = Vec::with_capacity(total_queries);
    for (q_idx, qp) in query_paths.iter().enumerate() {
        let query_mask = extract_query_mask_from_path(qp, cfg.color_query, &cfg.binarize)?;
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();
        if let Some(ref mask_base) = cfg.save_mask {
            if let Some((norm_canvas, skel, _, _)) =
                prepare_canvas_skeleton_and_thick(&query_mask, &primary_desc_cfg)
            {
                let target = resolve_query_sheet_path(mask_base, &qname, total_queries);
                render_mask_skeleton_preview(&qname, &norm_canvas, &skel, &target)?;
            }
        }
        let desc = build_query_descriptor_set(
            &query_mask,
            &primary_desc_cfg,
            cfg.mirror,
            &effective_angles,
        )
        .ok_or_else(|| {
            anyhow!(
                "query glyph has too few pixels to compute descriptor: {}",
                qp.display()
            )
        })?;
        let desc_stretch = stretch_desc_cfg.as_ref().and_then(|scfg| {
            build_query_descriptor_set(&query_mask, scfg, cfg.mirror, &effective_angles)
        });
        let expected = expected_chars.get(q_idx).copied().flatten();
        prepared_queries.push(PreparedCodhQuery {
            query_path: qp.clone(),
            query_name: qname,
            expected,
            desc,
            desc_stretch,
        });
    }
    let has_any_stretch = prepared_queries.iter().any(|q| q.desc_stretch.is_some());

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

    // Phase 2: Single-pass parallel scan across all CPU cores (each entry decoded & described ONCE)
    let valid_counter = AtomicUsize::new(0);
    let filtered_counter = AtomicUsize::new(0);

    let chunk_hits: Vec<Vec<Vec<CodhHit>>> = chunks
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
            let mut local_hits: Vec<Vec<CodhHit>> = (0..total_queries)
                .map(|_| Vec::with_capacity(entries.len()))
                .collect();
            let mut chamfer_scratch = ChamferGrid::new();
            let mut entry_scores: Vec<ScoreBreakdown> = Vec::with_capacity(total_queries);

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
                    &primary_desc_cfg,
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
                entry_scores.clear();
                for pq in &prepared_queries {
                    let bd = score_candidate_set(
                        &pq.desc,
                        &desc,
                        if use_chamfer {
                            Some(&chamfer_scratch)
                        } else {
                            None
                        },
                        cfg.mode,
                        &primary_desc_cfg,
                    );
                    entry_scores.push(bd);
                }

                if has_any_stretch {
                    if let Some(ref scfg) = stretch_desc_cfg {
                        if let Some(desc_st) = compute_glyph_descriptor_with_chamfer(
                            &mask,
                            scfg,
                            if use_chamfer {
                                Some(&mut chamfer_scratch)
                            } else {
                                None
                            },
                        ) {
                            for (q_idx, pq) in prepared_queries.iter().enumerate() {
                                if let Some(ref qst) = pq.desc_stretch {
                                    let bd_st = score_candidate_set(
                                        qst,
                                        &desc_st,
                                        if use_chamfer {
                                            Some(&chamfer_scratch)
                                        } else {
                                            None
                                        },
                                        cfg.mode,
                                        scfg,
                                    );
                                    entry_scores[q_idx] =
                                        merge_multi_aspect_score(entry_scores[q_idx], bd_st);
                                }
                            }
                        }
                    }
                }

                let ch_str = entry.ch.to_string();
                let book_name = resolve_codh_book_label(&entry.book_id);
                let zip_str = entry.zip_path.to_string_lossy().to_string();
                let aspect_r = (desc.aspect * 1000.0).round() / 1000.0;

                for (q_idx, &bd) in entry_scores.iter().enumerate() {
                    local_hits[q_idx].push(CodhHit {
                        char: ch_str.clone(),
                        codepoint: entry.codepoint.clone(),
                        book_id: entry.book_id.clone(),
                        book_name: book_name.clone(),
                        zip_path: zip_str.clone(),
                        member: entry.member.clone(),
                        score: (bd.score * 10000.0).round() / 10000.0,
                        z_score: None,
                        full_score: (bd.full_score * 10000.0).round() / 10000.0,
                        top_score: (bd.top_score * 10000.0).round() / 10000.0,
                        bot_score: (bd.bot_score * 10000.0).round() / 10000.0,
                        aspect: aspect_r,
                        mirrored: bd.mirrored,
                        angle: bd.angle,
                        chamfer_score: bd.chamfer_score.map(|c| (c * 10000.0).round() / 10000.0),
                        aliases: Vec::new(),
                        mask_hash: desc.mask_hash,
                    });
                }
            }
            local_hits
        })
        .collect();

    let mut per_query_hits: Vec<Vec<CodhHit>> = vec![Vec::new(); total_queries];
    for chunk in chunk_hits {
        for (q_idx, hits) in chunk.into_iter().enumerate() {
            per_query_hits[q_idx].extend(hits);
        }
    }

    // Phase 3: Per-query z-score normalization, deterministic sorting, dedup, and truncation (parallel across queries)
    let results: Vec<QueryCodhResult> = prepared_queries
        .into_par_iter()
        .zip(per_query_hits.into_par_iter())
        .map(|(pq, mut all_hits)| {
            if cfg.zscore_books && !all_hits.is_empty() {
                apply_per_book_zscores(&mut all_hits, 30);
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
                        .then_with(|| a.book_id.cmp(&b.book_id))
                        .then_with(|| a.member.cmp(&b.member))
                });
            }

            let (deduped_hits, alias_char_lists, duplicates_collapsed) = if cfg.dedup_identical {
                deduplicate_identical_hits(all_hits)
            } else {
                let n = all_hits.len();
                (all_hits, vec![Vec::new(); n], 0usize)
            };

            let expected_rank = pq.expected.and_then(|target| {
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
                        return Some(ExpectedRankInfo {
                            char: h.char.clone(),
                            codepoint: h.codepoint.clone(),
                            rank: distinct_char_rank,
                            raw_rank,
                            distinct_char_rank,
                            score: h.score,
                            z_score: h.z_score,
                            book_id: h.book_id.clone(),
                            book_name: h.book_name.clone(),
                            mirrored: h.mirrored,
                            angle: h.angle,
                        });
                    }
                    seen_distinct.insert(h.char.as_str());
                }
                None
            });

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

            QueryCodhResult {
                query: pq.query_path.to_string_lossy().to_string(),
                query_name: pq.query_name,
                duplicates_collapsed,
                expected_rank,
                matches: selected,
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

    Ok(CodhBatchScanReport {
        engine: "rust".to_string(),
        mode: cfg.mode.as_str().to_string(),
        mirror: cfg.mirror,
        preserve_aspect: primary_desc_cfg.preserve_aspect,
        multi_aspect: cfg.multi_aspect,
        angles: effective_angles,
        chamfer_weight: cfg.descriptor.chamfer_weight,
        top_weight: cfg.descriptor.top_weight,
        bot_weight: cfg.descriptor.bot_weight,
        dedup_identical: cfg.dedup_identical,
        zscore_books: cfg.zscore_books,
        scanned_entries: total_entries,
        valid_glyphs,
        filtered_out,
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        glyphs_per_sec: (gps * 10.0).round() / 10.0,
        results,
    })
}

/// Compute per-book `(mean, std)` across all valid glyphs in each `book_id` (when a book has
/// `>= min_book_glyphs` valid glyphs, falling back to global `(mean, std)` for smaller books)
/// and populate `hit.z_score` on every hit.
pub fn apply_per_book_zscores(hits: &mut [CodhHit], min_book_glyphs: usize) {
    if hits.is_empty() {
        return;
    }
    let mut book_stats: HashMap<String, (usize, f64, f64)> = HashMap::new();
    let mut g_n = 0usize;
    let mut g_sum = 0.0f64;
    let mut g_sq = 0.0f64;

    for h in hits.iter() {
        let s = h.score as f64;
        g_n += 1;
        g_sum += s;
        g_sq += s * s;
        let entry = book_stats
            .entry(h.book_id.clone())
            .or_insert((0usize, 0.0f64, 0.0f64));
        entry.0 += 1;
        entry.1 += s;
        entry.2 += s * s;
    }

    let g_mean = g_sum / g_n.max(1) as f64;
    let g_std = ((g_sq / g_n.max(1) as f64) - g_mean * g_mean)
        .max(0.0)
        .sqrt();

    let mut book_params: HashMap<String, (f64, f64)> = HashMap::with_capacity(book_stats.len());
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

    for h in hits.iter_mut() {
        let (mean, std) = book_params
            .get(&h.book_id)
            .copied()
            .unwrap_or((g_mean, g_std));
        let z = if std > 1e-6 {
            ((h.score as f64 - mean) / std) as f32
        } else {
            0.0
        };
        h.z_score = Some((z * 10000.0).round() / 10000.0);
    }
}

/// Deduplicate sorted CODH hits with identical 64-bit normalized mask hash OR identical
/// quantized `(full_score, top_score, bot_score, chamfer_score)` tuple, keeping the first
/// (highest-priority) entry and recording collapsed aliases in `aliases`.
pub fn deduplicate_identical_hits(hits: Vec<CodhHit>) -> (Vec<CodhHit>, Vec<Vec<char>>, usize) {
    let mut kept: Vec<CodhHit> = Vec::with_capacity(hits.len());
    let mut alias_chars: Vec<Vec<char>> = Vec::with_capacity(hits.len());
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();
    let mut seen_scores: HashMap<(i32, i32, i32, i32), usize> = HashMap::new();
    let mut collapsed = 0usize;

    for hit in hits {
        let q_scores = (
            (hit.full_score * 10000.0).round() as i32,
            (hit.top_score * 10000.0).round() as i32,
            (hit.bot_score * 10000.0).round() as i32,
            hit.chamfer_score
                .map(|c| (c * 10000.0).round() as i32)
                .unwrap_or(i32::MIN),
        );

        let existing = if hit.mask_hash != 0 {
            seen_hash
                .get(&hit.mask_hash)
                .copied()
                .or_else(|| seen_scores.get(&q_scores).copied())
        } else {
            seen_scores.get(&q_scores).copied()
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
            seen_scores.insert(q_scores, idx);
            kept.push(hit);
            alias_chars.push(Vec::new());
        }
    }

    (kept, alias_chars, collapsed)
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

/// Render per-query visual contact sheets for a `CodhBatchScanReport`.
///
/// Writes exact `out_path` when the report contains 1 query, or `<stem>_<query_name>.<ext>`
/// per query when multiple queries were scanned (matching `segment-scan`'s convention).
pub fn render_codh_contact_sheets(
    report: &CodhBatchScanReport,
    out_path: &Path,
    cols: usize,
    limit: usize,
) -> Result<Vec<PathBuf>> {
    let total_queries = report.results.len();
    let mut written = Vec::with_capacity(total_queries);
    for qr in &report.results {
        let target = resolve_query_sheet_path(out_path, &qr.query_name, total_queries);
        let slice = if limit > 0 {
            &qr.matches[..qr.matches.len().min(limit)]
        } else {
            &qr.matches[..]
        };
        render_codh_contact_sheet(Path::new(&qr.query), slice, &target, cols)?;
        written.push(target);
    }
    Ok(written)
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

    #[test]
    fn test_codh_dedup_identical_variant_alias_and_distinct_rank() {
        let dir = tempdir().unwrap();
        let query_path = dir.path().join("q_arch.png");
        std::fs::write(&query_path, make_glyph_png("arch", false)).unwrap();

        let zip_path = dir.path().join("TE00008.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            // Two identical mirror-archive copies of distractor U+5217 (列) and multi-codepoint U+8FE3 (迣)
            // using the exact same arch PNG so they rank #1, plus 2 extra distinct variants of distractor X
            zw.start_file("TE00008/characters/U+5217/001.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("arch", false)).unwrap();
            zw.start_file("TE00015/characters/U+5217/001.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("arch", false)).unwrap();
            zw.start_file("TE00008/characters/U+8FE3/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("arch", false)).unwrap();

            // Target stored as orthodox CODH variant 爲 (U+7232), queried with `--expected 為` (U+70BA)
            zw.start_file("TE00032/characters/U+7232/003.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x", false)).unwrap();
            zw.finish().unwrap();
        }

        let mask_out = dir.path().join("query_mask.png");
        let cfg = CodhScanConfig {
            dedup_identical: true,
            max_per_char: 1,
            top_k: 10,
            save_mask: Some(mask_out.clone()),
            ..Default::default()
        };
        let report =
            scan_codh_zips(&query_path, &[zip_path], None, Some('為'), &cfg).unwrap();
        assert!(mask_out.exists(), "save_mask should write preview PNG");
        assert!(report.dedup_identical);
        assert_eq!(report.duplicates_collapsed, 2);
        assert_eq!(report.matches.len(), 2);
        assert_eq!(report.matches[0].aliases.len(), 2);

        let exp = report
            .expected_rank
            .as_ref()
            .expect("expected 為 should match orthodox variant 爲 (U+7232)");
        assert_eq!(exp.char, "爲");
        assert_eq!(exp.codepoint, "U+7232");
        assert_eq!(exp.raw_rank, 2);
        assert_eq!(exp.distinct_char_rank, 2);
        assert_eq!(exp.rank, 2);
    }

    #[test]
    fn test_apply_per_book_zscores_neutralizes_book_inflation() {
        let make_hit = |ch: &str, book: &str, score: f32| CodhHit {
            char: ch.to_string(),
            codepoint: "U+4E00".to_string(),
            book_id: book.to_string(),
            book_name: book.to_string(),
            zip_path: String::new(),
            member: format!("{book}_{ch}.png"),
            score,
            z_score: None,
            full_score: score,
            top_score: score,
            bot_score: score,
            aspect: 1.0,
            mirrored: false,
            angle: 0.0,
            chamfer_score: None,
            aliases: Vec::new(),
            mask_hash: 0,
        };

        // Book A (inflated red-ink book): 35 glyphs centered around 0.65 ± 0.03, top glyph at 0.72 (+2.3σ)
        // Book B (black woodblock book): 35 glyphs centered around 0.55 ± 0.03, true match at 0.70 (+5.0σ!)
        let mut hits = Vec::new();
        for i in 0..34 {
            let delta = ((i % 7) as f32 - 3.0) * 0.01;
            hits.push(make_hit("甲", "TE00001", 0.65 + delta));
            hits.push(make_hit("乙", "TE00032", 0.55 + delta));
        }
        hits.push(make_hit("假", "TE00001", 0.72));
        hits.push(make_hit("爲", "TE00032", 0.70));

        apply_per_book_zscores(&mut hits, 30);
        hits.sort_by(|a, b| {
            b.z_score
                .unwrap_or(f32::NEG_INFINITY)
                .total_cmp(&a.z_score.unwrap_or(f32::NEG_INFINITY))
        });

        // Raw score of 假 (0.72) > 爲 (0.70), but per-book z-score puts 爲 #1!
        assert_eq!(hits[0].char, "爲");
        assert!(hits[0].z_score.unwrap() > hits[1].z_score.unwrap() + 1.0);
    }

    fn make_sized_arch_png(glyph_w: u32, glyph_h: u32) -> Vec<u8> {
        let pad = 10u32;
        let cw = glyph_w + 2 * pad;
        let ch = glyph_h + 2 * pad;
        let mut img = RgbImage::from_pixel(cw, ch, Rgb([242, 238, 228]));
        let ink = Rgb([20, 20, 20]);
        let st = (glyph_w / 10).clamp(3, 5);
        // Roof bar
        for y in 0..st {
            for x in 0..glyph_w {
                img.put_pixel(pad + x, pad + y, ink);
            }
        }
        // Left, center, right vertical legs
        let mid_x = glyph_w / 2 - st / 2;
        for y in st..glyph_h {
            for dx in 0..st {
                img.put_pixel(pad + dx, pad + y, ink);
                img.put_pixel(pad + glyph_w - st + dx, pad + y, ink);
                img.put_pixel(pad + mid_x + dx, pad + y, ink);
            }
        }
        // Middle crossbar
        let mid_y = glyph_h / 2 - st / 2;
        for y in mid_y..mid_y + st {
            for x in 0..glyph_w {
                img.put_pixel(pad + x, pad + y, ink);
            }
        }
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn test_codh_multi_aspect_recovers_narrow_woodblock_from_wide_query() {
        let dir = tempdir().unwrap();
        // Hand-painted wider query (54x60, aspect 0.90)
        let query_path = dir.path().join("wide_arch_q.png");
        std::fs::write(&query_path, make_sized_arch_png(54, 60)).unwrap();

        let zip_path = dir.path().join("TE00001_aspect.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            // Tall narrow woodblock version of the SAME glyph (28x60, aspect 0.47)
            zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
                .unwrap();
            zw.write_all(&make_sized_arch_png(28, 60)).unwrap();
            // Wide square distractor X (aspect ~1.0)
            zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x", false)).unwrap();
            zw.finish().unwrap();
        }

        let cfg_letter = CodhScanConfig {
            mode: MatchMode::Full,
            multi_aspect: false,
            top_k: 10,
            ..Default::default()
        };
        let cfg_multi = CodhScanConfig {
            mode: MatchMode::Full,
            multi_aspect: true,
            top_k: 10,
            ..Default::default()
        };

        let rep_lt = scan_codh_zips(&query_path, &[zip_path.clone()], None, Some('富'), &cfg_letter)
            .unwrap();
        let rep_ma = scan_codh_zips(&query_path, &[zip_path], None, Some('富'), &cfg_multi).unwrap();

        assert!(!rep_lt.multi_aspect);
        assert!(rep_ma.multi_aspect);
        let score_lt = rep_lt
            .matches
            .iter()
            .find(|h| h.char == "富")
            .unwrap()
            .score;
        let score_ma = rep_ma
            .matches
            .iter()
            .find(|h| h.char == "富")
            .unwrap()
            .score;
        assert_eq!(rep_ma.matches[0].char, "富");
        assert_eq!(rep_ma.expected_rank.as_ref().unwrap().rank, 1);
        assert!(
            score_ma > score_lt + 0.15,
            "multi_aspect should substantially rescue narrow woodblock match: multi={score_ma:.4} vs letterbox={score_lt:.4}"
        );
    }

    #[test]
    fn test_codh_batch_multi_query_matches_single_query_and_sheets() {
        let dir = tempdir().unwrap();
        let q1 = dir.path().join("q_arch.png");
        let q2 = dir.path().join("q_cross.png");
        std::fs::write(&q1, make_glyph_png("arch", false)).unwrap();
        std::fs::write(&q2, make_glyph_png("cross_x", false)).unwrap();

        let zip_path = dir.path().join("TE00001_batch.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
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
            multi_aspect: true,
            top_k: 10,
            ..Default::default()
        };
        let single1 = scan_codh_zips(&q1, &[zip_path.clone()], None, Some('富'), &cfg).unwrap();
        let single2 = scan_codh_zips(&q2, &[zip_path.clone()], None, Some('德'), &cfg).unwrap();
        let batch = scan_codh_zips_batch(
            &[q1.clone(), q2.clone()],
            &[zip_path],
            None,
            &[Some('富'), Some('德')],
            &cfg,
        )
        .unwrap();

        assert_eq!(batch.scanned_entries, 3);
        assert_eq!(batch.valid_glyphs, single1.valid_glyphs);
        assert_eq!(batch.results.len(), 2);
        assert_eq!(batch.results[0].query_name, "q_arch");
        assert_eq!(batch.results[1].query_name, "q_cross");
        assert_eq!(batch.results[0].matches[0].char, "富");
        assert_eq!(batch.results[1].matches[0].char, "德");
        assert_eq!(batch.results[0].matches[0].score, single1.matches[0].score);
        assert_eq!(batch.results[1].matches[0].score, single2.matches[0].score);
        assert_eq!(batch.results[0].expected_rank.as_ref().unwrap().rank, 1);
        assert_eq!(batch.results[1].expected_rank.as_ref().unwrap().rank, 1);

        let sheet_base = dir.path().join("batch_sheet.png");
        let written = render_codh_contact_sheets(&batch, &sheet_base, 4, 12).unwrap();
        assert_eq!(written.len(), 2);
        assert_eq!(written[0], dir.path().join("batch_sheet_q_arch.png"));
        assert_eq!(written[1], dir.path().join("batch_sheet_q_cross.png"));
        assert!(written[0].exists());
        assert!(written[1].exists());
    }
}
