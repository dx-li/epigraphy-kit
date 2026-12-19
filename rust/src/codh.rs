//! Parallel `rayon` ROIS-DS CODH *Tensho* ZIP archive scanner and native Rust contact-sheet renderer.

use crate::descriptor::{
    build_query_descriptor_set, compute_glyph_descriptor_with_chamfer, merge_multi_aspect_score,
    prepare_canvas_skeleton_and_thick, score_candidate_set, DescriptorConfig, MatchMode,
    QueryDescriptorSet, ScoreBreakdown,
};
use crate::features::{format_angle_short, ChamferGrid};
use crate::preprocess::{
    binarize_glyph, binarize_soft_chroma, close_binary_box, extract_artifact_mask,
    extract_grayscale, extract_min_rgb, load_image_bytes, load_image_path, tight_bbox,
    ArtifactExtractConfig, BinarizeConfig, BinaryMask, PreprocessConfig,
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

/// Resolve a ROIS-DS CODH Tensho dataset identifier (e.g. `TE00001`–`TE00058`) to its readable title.
pub fn resolve_codh_book_label(book_id: &str) -> String {
    match book_id {
        "TE00001" => "金石韻府".to_string(),
        "TE00002" => "摭古遺文".to_string(),
        "TE00003" => "聯珠篆文".to_string(),
        "TE00004" => "万象千字文".to_string(),
        "TE00005" => "汗簡".to_string(),
        "TE00006" => "韻府古篆彙選1".to_string(),
        "TE00007" => "韻府古篆彙選2".to_string(),
        "TE00008" => "偏類六書通1".to_string(),
        "TE00009" => "偏類六書通2".to_string(),
        "TE00010" => "偏類六書通3".to_string(),
        "TE00011" => "偏類六書通4".to_string(),
        "TE00012" => "偏類六書通5".to_string(),
        "TE00013" => "偏類六書通6".to_string(),
        "TE00014" => "偏類六書通7".to_string(),
        "TE00015" => "偏類六書通(二)1".to_string(),
        "TE00016" => "偏類六書通(二)2".to_string(),
        "TE00017" => "偏類六書通(二)3".to_string(),
        "TE00018" => "偏類六書通(二)4".to_string(),
        "TE00019" => "偏類六書通(二)5".to_string(),
        "TE00020" => "偏類六書通(二)6".to_string(),
        "TE00021" => "偏類六書通(二)7".to_string(),
        "TE00024" => "新撰篆書字典上".to_string(),
        "TE00025" => "新撰篆書字典中".to_string(),
        "TE00026" => "新撰篆書字典下".to_string(),
        "TE00027" => "印篆貫珠1".to_string(),
        "TE00028" => "印篆貫珠2".to_string(),
        "TE00029" => "印篆貫珠3".to_string(),
        "TE00030" => "印篆貫珠4".to_string(),
        "TE00031" => "印篆貫珠5".to_string(),
        "TE00032" => "印篆貫珠6".to_string(),
        "TE00033" => "印篆貫珠7".to_string(),
        "TE00034" => "印篆貫珠8".to_string(),
        "TE00035" => "印篆貫珠9".to_string(),
        "TE00036" => "印篆貫珠10".to_string(),
        "TE00037" => "印篆貫珠11".to_string(),
        "TE00038" => "印篆貫珠12".to_string(),
        "TE00039" => "説文解字".to_string(),
        "TE00040" => "漢印分韻1".to_string(),
        "TE00041" => "漢印分韻2".to_string(),
        "TE00042" => "漢印分韻3".to_string(),
        "TE00043" => "漢印分韻4".to_string(),
        _ => {
            if let Some(num_str) = book_id.strip_prefix("TE") {
                if num_str.len() == 5 {
                    if let Ok(num) = num_str.parse::<u32>() {
                        if (44..=58).contains(&num) {
                            return format!("朝陽閣字鑑({:02})", num);
                        }
                    }
                }
            }
            book_id.to_string()
        }
    }
}

/// Alias for [`resolve_codh_book_label`]: resolve a ROIS-DS CODH Tensho ID to its CJK book title.
#[inline]
pub fn codh_book_title(book_id: &str) -> String {
    resolve_codh_book_label(book_id)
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

#[inline]
pub(crate) fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Summary statistics from corpus book-frequency filtering (`--min-book-freq`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BookFreqFilterStats {
    pub min_book_freq: usize,
    pub total_entries_before: usize,
    pub kept_entries: usize,
    pub total_headwords_before: usize,
    pub kept_headwords: usize,
}

/// Filter enumerated CODH ZIP members so only Unicode headwords appearing in at least
/// `min_book_freq` distinct source books/ZIPs remain.
///
/// When `min_book_freq <= 1`, returns all members unchanged.
pub fn filter_members_by_min_book_freq(
    members_by_zip: Vec<(PathBuf, Vec<ParsedCodhMember>)>,
    min_book_freq: usize,
) -> (Vec<(PathBuf, Vec<ParsedCodhMember>)>, BookFreqFilterStats) {
    let mut headword_books: HashMap<char, HashSet<String>> = HashMap::new();
    let mut total_entries_before = 0usize;
    for (_, members) in &members_by_zip {
        total_entries_before += members.len();
        for m in members {
            let book_key = if m.book_id != "UNKNOWN" {
                m.book_id.clone()
            } else {
                m.zip_path.to_string_lossy().to_string()
            };
            headword_books.entry(m.ch).or_default().insert(book_key);
        }
    }
    let total_headwords_before = headword_books.len();

    if min_book_freq <= 1 {
        let stats = BookFreqFilterStats {
            min_book_freq,
            total_entries_before,
            kept_entries: total_entries_before,
            total_headwords_before,
            kept_headwords: total_headwords_before,
        };
        return (members_by_zip, stats);
    }

    let kept_chars: HashSet<char> = headword_books
        .into_iter()
        .filter_map(|(ch, books)| (books.len() >= min_book_freq).then_some(ch))
        .collect();
    let kept_headwords = kept_chars.len();

    let mut kept_entries = 0usize;
    let filtered: Vec<(PathBuf, Vec<ParsedCodhMember>)> = members_by_zip
        .into_iter()
        .filter_map(|(zp, members)| {
            let kept: Vec<ParsedCodhMember> = members
                .into_iter()
                .filter(|m| kept_chars.contains(&m.ch))
                .collect();
            if kept.is_empty() {
                None
            } else {
                kept_entries += kept.len();
                Some((zp, kept))
            }
        })
        .collect();

    let stats = BookFreqFilterStats {
        min_book_freq,
        total_entries_before,
        kept_entries,
        total_headwords_before,
        kept_headwords,
    };
    (filtered, stats)
}

/// Group already-ranked CODH hits by Unicode headword, keeping up to `per_char` top-scoring
/// entries per distinct headword, ordering headwords by their best entry's rank, and emitting
/// a contiguous character-grouped list (capped at `top_k` when `top_k > 0`).
pub fn select_balanced_per_char_hits(
    hits: Vec<CodhHit>,
    per_char: usize,
    top_k: usize,
) -> Vec<CodhHit> {
    if per_char == 0 || hits.is_empty() {
        return if top_k > 0 {
            hits.into_iter().take(top_k).collect()
        } else {
            hits
        };
    }

    let mut char_order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<CodhHit>> = HashMap::new();
    for hit in hits {
        let ch = hit.char.clone();
        if let Some(bucket) = groups.get_mut(&ch) {
            if bucket.len() < per_char {
                bucket.push(hit);
            }
        } else {
            char_order.push(ch.clone());
            let mut bucket = Vec::with_capacity(per_char);
            bucket.push(hit);
            groups.insert(ch, bucket);
        }
    }

    let total_est = char_order.len().saturating_mul(per_char);
    let cap = if top_k > 0 { top_k.min(total_est) } else { total_est };
    let mut out = Vec::with_capacity(cap);
    for ch in char_order {
        if let Some(bucket) = groups.remove(&ch) {
            for hit in bucket {
                out.push(hit);
                if top_k > 0 && out.len() >= top_k {
                    return out;
                }
            }
        }
    }
    out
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
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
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
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_book_freq: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub entries_before_freq_filter: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub headwords_kept: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub per_char: usize,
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
    pub dog: bool,
    #[serde(default)]
    pub drop_border_components: bool,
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
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_book_freq: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub entries_before_freq_filter: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub headwords_kept: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub per_char: usize,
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
    /// When `> 0`, emit a character-grouped balanced gallery with up to `per_char` top entries per distinct headword.
    pub per_char: usize,
    /// When `> 1`, filter out CODH entries whose Unicode headword appears in fewer than `min_book_freq` distinct books/ZIPs.
    pub min_book_freq: usize,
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
    pub preprocess: PreprocessConfig,
}

impl Default for CodhScanConfig {
    fn default() -> Self {
        Self {
            mode: MatchMode::Balanced,
            top_k: 50,
            max_per_char: 2,
            per_char: 0,
            min_book_freq: 0,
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
            preprocess: PreprocessConfig::default(),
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
    extract_query_mask_from_path_with_preprocess(
        query_path,
        color_mode,
        bin_cfg,
        &PreprocessConfig::default(),
    )
}

/// Extract query binary mask from an image file path with optional DoG stroke de-pooling,
/// dynamic-range-compressed chromatic soft binarization (`soft_binarize`), border-component
/// rejection, and morphological box closing (`close_radius`).
pub fn extract_query_mask_from_path_with_preprocess(
    query_path: &Path,
    color_mode: bool,
    bin_cfg: &BinarizeConfig,
    preprocess: &PreprocessConfig,
) -> Result<BinaryMask> {
    preprocess.validate()?;
    let img = load_image_path(query_path)?;
    let mut bcfg = bin_cfg.clone();
    if preprocess.dog {
        bcfg.dog = true;
        bcfg.dog_sigma_small = preprocess.dog_sigma_small;
        bcfg.dog_sigma_large = preprocess.dog_sigma_large;
    }
    if preprocess.drop_border_components {
        bcfg.drop_border_components = true;
    }
    let mask = if preprocess.soft_binarize {
        binarize_soft_chroma(&img, &bcfg).ok_or_else(|| {
            anyhow!(
                "failed to soft-binarize query glyph: {}",
                query_path.display()
            )
        })?
    } else if color_mode {
        let lum = extract_min_rgb(&img);
        binarize_glyph(&lum, &bcfg).ok_or_else(|| {
            anyhow!(
                "failed to binarize color query glyph: {}",
                query_path.display()
            )
        })?
    } else {
        let lum = extract_grayscale(&img);
        let mut acfg = ArtifactExtractConfig::default();
        if preprocess.dog {
            acfg.dog = true;
            acfg.dog_sigma_small = preprocess.dog_sigma_small;
            acfg.dog_sigma_large = preprocess.dog_sigma_large;
        }
        if preprocess.drop_border_components {
            acfg.drop_border_components = true;
        }
        let m = extract_artifact_mask(&lum, &acfg);
        if m.count_ones() >= 12 {
            m
        } else {
            // Fall back to min-RGB adaptive binarization for clean black-on-white query crops
            let lum_min = extract_min_rgb(&img);
            binarize_glyph(&lum_min, &bcfg).ok_or_else(|| {
                anyhow!("no foreground ink found in query: {}", query_path.display())
            })?
        }
    };

    if preprocess.close_radius > 0 {
        Ok(close_binary_box(&mask, preprocess.close_radius))
    } else {
        Ok(mask)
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
        dog: batch.dog,
        drop_border_components: batch.drop_border_components,
        angles: batch.angles,
        chamfer_weight: batch.chamfer_weight,
        top_weight: batch.top_weight,
        bot_weight: batch.bot_weight,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        min_book_freq: batch.min_book_freq,
        entries_before_freq_filter: batch.entries_before_freq_filter,
        headwords_kept: batch.headwords_kept,
        per_char: batch.per_char,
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
    cfg.preprocess.validate()?;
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
        let query_mask = extract_query_mask_from_path_with_preprocess(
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

            let selected = if cfg.per_char > 0 {
                select_balanced_per_char_hits(deduped_hits, cfg.per_char, cfg.top_k)
            } else {
                let cap = if cfg.top_k > 0 {
                    cfg.top_k.min(deduped_hits.len())
                } else {
                    deduped_hits.len()
                };
                let mut out = Vec::with_capacity(cap);
                let mut counts: HashMap<String, usize> = HashMap::new();
                for hit in deduped_hits {
                    if cfg.max_per_char > 0 {
                        let cnt = counts.entry(hit.char.clone()).or_insert(0);
                        if *cnt >= cfg.max_per_char {
                            continue;
                        }
                        *cnt += 1;
                    }
                    out.push(hit);
                    if cfg.top_k > 0 && out.len() >= cfg.top_k {
                        break;
                    }
                }
                out
            };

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
        dog: cfg.preprocess.dog,
        drop_border_components: cfg.preprocess.drop_border_components,
        angles: effective_angles,
        chamfer_weight: cfg.descriptor.chamfer_weight,
        top_weight: cfg.descriptor.top_weight,
        bot_weight: cfg.descriptor.bot_weight,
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
        per_char: cfg.per_char,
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
        assert_eq!(resolve_codh_book_label("TE00005"), "汗簡");
        assert_eq!(resolve_codh_book_label("TE00006"), "韻府古篆彙選1");
        assert_eq!(resolve_codh_book_label("TE00007"), "韻府古篆彙選2");
        for i in 8..=14 {
            let id = format!("TE{i:05}");
            let title = codh_book_title(&id);
            assert_eq!(title, format!("偏類六書通{}", i - 7));
            assert_ne!(title, id);
        }
        for i in 15..=21 {
            let id = format!("TE{i:05}");
            let title = codh_book_title(&id);
            assert_eq!(title, format!("偏類六書通(二){}", i - 14));
            assert_ne!(title, id);
        }
        for i in 27..=38 {
            let id = format!("TE{i:05}");
            let title = codh_book_title(&id);
            assert_eq!(title, format!("印篆貫珠{}", i - 26));
            assert_ne!(title, id);
        }
        assert_eq!(codh_book_title("TE00039"), "説文解字");
        assert_eq!(codh_book_title("TE00040"), "漢印分韻1");
        assert_eq!(codh_book_title("TE00044"), "朝陽閣字鑑(44)");
        assert_eq!(resolve_codh_book_label("TE00048"), "朝陽閣字鑑(48)");
        assert_eq!(codh_book_title("TE00058"), "朝陽閣字鑑(58)");
        assert_eq!(codh_book_title("TE00099"), "TE00099");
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

    #[test]
    fn test_filter_members_by_min_book_freq() {
        let m = |zip: &str, book: &str, ch: char, id: &str| ParsedCodhMember {
            zip_path: PathBuf::from(zip),
            member: format!("{book}/U+{:04X}/{id}.png", ch as u32),
            ch,
            codepoint: format!("U+{:04X}", ch as u32),
            book_id: book.to_string(),
        };

        // '富' appears in 3 distinct books (TE00001, TE00002, TE00003)
        // '德' appears 4 times, but only in 1 book (TE00001) -> filtered out when min_book_freq=2
        // '寶' appears in 2 distinct books (TE00001, TE00002) -> kept at 2, filtered at 3
        let input = vec![
            (
                PathBuf::from("TE00001.zip"),
                vec![
                    m("TE00001.zip", "TE00001", '富', "01"),
                    m("TE00001.zip", "TE00001", '德', "01"),
                    m("TE00001.zip", "TE00001", '德', "02"),
                    m("TE00001.zip", "TE00001", '德', "03"),
                    m("TE00001.zip", "TE00001", '德', "04"),
                    m("TE00001.zip", "TE00001", '寶', "01"),
                ],
            ),
            (
                PathBuf::from("TE00002.zip"),
                vec![
                    m("TE00002.zip", "TE00002", '富', "02"),
                    m("TE00002.zip", "TE00002", '寶', "02"),
                ],
            ),
            (
                PathBuf::from("TE00003.zip"),
                vec![m("TE00003.zip", "TE00003", '富', "03")],
            ),
        ];

        // min_book_freq = 2 keeps '富' (3 books) and '寶' (2 books), drops '德' (1 book, 4 entries)
        let (kept2, stats2) = filter_members_by_min_book_freq(input.clone(), 2);
        assert_eq!(stats2.total_entries_before, 9);
        assert_eq!(stats2.kept_entries, 5);
        assert_eq!(stats2.total_headwords_before, 3);
        assert_eq!(stats2.kept_headwords, 2);
        let chars2: HashSet<char> = kept2
            .iter()
            .flat_map(|(_, v)| v.iter().map(|e| e.ch))
            .collect();
        assert!(chars2.contains(&'富'));
        assert!(chars2.contains(&'寶'));
        assert!(!chars2.contains(&'德'));

        // min_book_freq = 3 keeps only '富' (3 entries across 1 headword)
        let (kept3, stats3) = filter_members_by_min_book_freq(input, 3);
        assert_eq!(stats3.kept_entries, 3);
        assert_eq!(stats3.kept_headwords, 1);
        assert!(kept3.iter().all(|(_, v)| v.iter().all(|e| e.ch == '富')));
    }

    #[test]
    fn test_select_balanced_per_char_hits_prevents_monopolization() {
        let mk_hit = |ch: &str, cp: &str, idx: usize, score: f32| CodhHit {
            char: ch.to_string(),
            codepoint: cp.to_string(),
            book_id: "TE00001".to_string(),
            book_name: "金石韻府".to_string(),
            zip_path: "TE00001.zip".to_string(),
            member: format!("{cp}_{idx}.png"),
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
            mask_hash: idx as u64,
        };

        // Noisy char 'A' has 10 high-scoring entries before 'B' and 'C' even appear
        let mut hits = Vec::new();
        for i in 0..10 {
            hits.push(mk_hit("富", "U+5BCC", i, 0.95 - (i as f32) * 0.005));
        }
        hits.push(mk_hit("德", "U+5FB7", 10, 0.88));
        hits.push(mk_hit("德", "U+5FB7", 11, 0.85));
        hits.push(mk_hit("德", "U+5FB7", 12, 0.72));
        hits.push(mk_hit("寶", "U+5BF6", 13, 0.86));
        hits.push(mk_hit("寶", "U+5BF6", 14, 0.81));

        // Sort descending by score (matching scan_codh_zips_batch)
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));

        // per_char = 2, top_k = 0 (unlimited): should emit 2x'富', 2x'德', 2x'寶' in best-char order!
        let balanced = select_balanced_per_char_hits(hits.clone(), 2, 0);
        assert_eq!(balanced.len(), 6);
        let chars: Vec<&str> = balanced.iter().map(|h| h.char.as_str()).collect();
        assert_eq!(chars, vec!["富", "富", "德", "德", "寶", "寶"]);
        assert!(balanced[0].score > balanced[1].score);
        assert!(balanced[2].score > balanced[3].score);
        assert!(balanced[4].score > balanced[5].score);

        // With explicit top_k = 4, caps cleanly at first 4 grouped slots (2x'富', 2x'德')
        let capped = select_balanced_per_char_hits(hits, 2, 4);
        assert_eq!(capped.len(), 4);
        let capped_chars: Vec<&str> = capped.iter().map(|h| h.char.as_str()).collect();
        assert_eq!(capped_chars, vec!["富", "富", "德", "德"]);
    }
}
