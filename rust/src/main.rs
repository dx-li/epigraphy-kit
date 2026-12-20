//! `epigraphy-rs` CLI: High-performance Rust engine for historical Chinese epigraphy.

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use epigraphy_core::codh::{
    render_codh_contact_sheet, render_codh_contact_sheets, scan_codh_zips, scan_codh_zips_batch,
    CodhScanConfig,
};
use epigraphy_core::components::{
    parse_id_list, run_components_pipeline, ComponentConfig, CutLine, KeepBox,
};
use epigraphy_core::decompose::{run_decompose_query, DecomposeQueryConfig};
use epigraphy_core::descriptor::{
    build_query_descriptors, compute_glyph_descriptor, score_candidate, DescriptorConfig,
    MatchMode,
};
use epigraphy_core::epidx::{
    build_epidx_index, query_epidx_index, query_epidx_index_batch, query_neural_only,
    query_neural_only_batch, render_index_contact_sheet_with_options, render_index_contact_sheets,
    BuildIndexConfig, IndexQueryMode, QueryIndexConfig, DEFAULT_CHAMFER_WEIGHT,
    DEFAULT_CONSENSUS_WEIGHT, DEFAULT_ELASTIC_QUAD_WEIGHT, DEFAULT_FGW_WEIGHT, DEFAULT_KREC_WEIGHT,
    DEFAULT_RERANK_POOL,
};
use epigraphy_core::epinet::{
    build_neural_index, BuildNeuralIndexConfig, DEFAULT_NEURAL_WEIGHT,
};
use epigraphy_core::features::{format_angle_tag, parse_angles};
use epigraphy_core::ink_trace::{
    compute_ink_darkness_from_path, detect_horizontal_bars, measure_loop_openness,
    render_ink_contours, score_stroke_continuity, InkMapConfig, InkTraceReport, Roi,
};
use epigraphy_core::parts::{
    format_part_scores_compact, parse_part_boxes, parse_part_weights, render_parts_contact_sheet,
    render_parts_contact_sheets, scan_codh_parts, scan_codh_parts_batch, PartAggMode,
    PartAspectMode, PartPreset, PartsScanConfig,
};
use epigraphy_core::preprocess::{
    binarize_glyph, BinarizeConfig, BinaryMask, GrayImageF32, PreprocessConfig, ThinningMethod,
};
use epigraphy_core::rerank::DEFAULT_CONSENSUS_K_REF;
use epigraphy_core::segment::{
    load_headword_manifest, render_segment_contact_sheets, scan_woodblock_segments, InkPolarity,
    NormalizedCropBox, SegmentScanConfig,
};
use epigraphy_core::variants::expand_variants_ordered;
use epigraphy_core::window_scan::{
    parse_scales, render_window_contact_sheets, scan_woodblock_windows, WindowScanConfig,
};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "epigraphy-rs",
    version,
    about = "High-performance Rust epigraphy engine: parallel CODH ZIP scanning, skeletonization, 245-d Sobel HOG, ink forensics, and woodblock segmentation."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ModeArg {
    Full,
    Top,
    Bot,
    Balanced,
}

impl From<ModeArg> for MatchMode {
    fn from(m: ModeArg) -> Self {
        match m {
            ModeArg::Full => MatchMode::Full,
            ModeArg::Top => MatchMode::Top,
            ModeArg::Bot => MatchMode::Bot,
            ModeArg::Balanced => MatchMode::Balanced,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ThinningArg {
    ZhangSuen,
    GuoHall,
}

impl From<ThinningArg> for ThinningMethod {
    fn from(t: ThinningArg) -> Self {
        match t {
            ThinningArg::ZhangSuen => ThinningMethod::ZhangSuen,
            ThinningArg::GuoHall => ThinningMethod::GuoHall,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PolarityArg {
    Dark,
    Light,
}

impl From<PolarityArg> for InkPolarity {
    fn from(p: PolarityArg) -> Self {
        match p {
            PolarityArg::Dark => InkPolarity::Dark,
            PolarityArg::Light => InkPolarity::Light,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum AggArg {
    Mean,
    #[value(alias = "top-k")]
    Robust,
    Min,
}

impl From<AggArg> for PartAggMode {
    fn from(a: AggArg) -> Self {
        match a {
            AggArg::Mean => PartAggMode::Mean,
            AggArg::Robust => PartAggMode::Robust,
            AggArg::Min => PartAggMode::Min,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PartAspectArg {
    Letterbox,
    Stretch,
    Multi,
}

impl From<PartAspectArg> for PartAspectMode {
    fn from(a: PartAspectArg) -> Self {
        match a {
            PartAspectArg::Letterbox => PartAspectMode::Letterbox,
            PartAspectArg::Stretch => PartAspectMode::Stretch,
            PartAspectArg::Multi => PartAspectMode::Multi,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PartPresetArg {
    Strips3,
    Quad,
    Cols2,
    Rows2,
}

impl From<PartPresetArg> for PartPreset {
    fn from(p: PartPresetArg) -> Self {
        match p {
            PartPresetArg::Strips3 => PartPreset::Strips3,
            PartPresetArg::Quad => PartPreset::Quad,
            PartPresetArg::Cols2 => PartPreset::Cols2,
            PartPresetArg::Rows2 => PartPreset::Rows2,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Parallel rayon CODH Tensho ZIP scanner with 245-d Sobel HOG + thinned density matching.
    #[command(
        after_help = "JSON output schema (--json-out):\n  Single --query: { matches: [{ char, codepoint, book_id, book_name, score, ... }], expected_rank, ... }\n  Multi  --query: { results: [{ query, query_name, matches: [...], expected_rank, ... }], ... }"
    )]
    MatchCodh {
        /// One or more query glyph image paths (repeatable: `--query Q1 --query Q2` or `--query Q1 Q2`).
        #[arg(long, num_args = 1.., required = true)]
        query: Vec<PathBuf>,
        /// One or more CODH Tensho ZIP archives.
        #[arg(long, num_args = 1.., required = true)]
        zips: Vec<PathBuf>,
        /// Scoring register mode.
        #[arg(long, value_enum, default_value_t = ModeArg::Balanced)]
        mode: ModeArg,
        /// Number of top matches to return (default: 50, or all matched_chars * --per-char when --per-char > 0 with --chars).
        #[arg(long)]
        top: Option<usize>,
        /// Maximum variants per Unicode character (0 disables deduplication).
        #[arg(long, default_value_t = 2)]
        max_per_char: usize,
        /// Balanced per-character gallery quota: collect up to K top entries per distinct headword, grouped by character (0 = disabled).
        #[arg(long, default_value_t = 0)]
        per_char: usize,
        /// Filter out CODH entries whose headword appears in fewer than N distinct source books/ZIPs (0 or 1 = disabled).
        #[arg(long, default_value_t = 0)]
        min_book_freq: usize,
        /// Optional target CJK character pool string.
        #[arg(long)]
        chars: Option<String>,
        /// Optional UTF-8 text file containing candidate CJK characters.
        #[arg(long)]
        chars_file: Option<PathBuf>,
        /// Expand --chars / --chars-file using standard CJK orthographic/Kangxi/traditional/simplified variant groups.
        #[arg(long)]
        expand_variants: bool,
        /// Optional expected calibration character to report rank for.
        #[arg(long)]
        expected: Option<String>,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop 8-connected components touching the query image boundary (guarded: only when interior ink >= 15%).
        #[arg(long)]
        drop_border_components: bool,
        /// Score every candidate against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Preserve glyph aspect ratio via centered letterbox normalization (default since v0.8.0; kept for compatibility).
        #[arg(long, conflicts_with_all = ["stretch", "multi_aspect"])]
        preserve_aspect: bool,
        /// Opt out of aspect-preserving letterbox normalization and use legacy square stretching.
        #[arg(long, conflicts_with = "multi_aspect")]
        stretch: bool,
        /// Evaluate both letterbox and aspect-stretched normalization per candidate, taking `max(letterbox, 0.96 * stretch)`.
        #[arg(long)]
        multi_aspect: bool,
        /// Deduplicate identical normalized masks / quantized score tuples (default: true).
        #[arg(long, conflicts_with = "no_dedup")]
        dedup_identical: bool,
        /// Disable duplicate-glyph deduplication across mirror archives and multi-codepoint aliases.
        #[arg(long)]
        no_dedup: bool,
        /// Normalize scores per book via z-score (`(score - mean) / std` for books with >= 30 valid glyphs) and rank by z-score.
        #[arg(long)]
        zscore_books: bool,
        /// Optional path to save a side-by-side PNG of the preprocessed normalized query mask + 1px skeleton.
        #[arg(long)]
        save_mask: Option<PathBuf>,
        /// Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).
        #[arg(long, default_value = "0", allow_hyphen_values = true)]
        angles: String,
        /// Blend weight in `[0.0, 1.0]` for bidirectional Chamfer contour similarity (default: `0.0` = disabled).
        #[arg(long, default_value_t = 0.0)]
        chamfer_weight: f32,
        /// Upper-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        top_weight: f32,
        /// Lower-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        bot_weight: f32,
        /// Morphological thinning algorithm.
        #[arg(long, value_enum, default_value_t = ThinningArg::ZhangSuen)]
        thinning: ThinningArg,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON match report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for 2+ queries).
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 6).
        #[arg(long, default_value_t = 6)]
        sheet_cols: usize,
        /// Maximum hits to render in `--sheet-out` contact sheet (default: 48, or all selected hits when --per-char > 0).
        #[arg(long)]
        sheet_limit: Option<usize>,
    },

    /// Multi-part / sub-component CODH Tensho ZIP matcher with sliding alignment and robust (N-1)-of-N aggregation.
    #[command(
        after_help = "JSON output schema (--json-out):\n  Single --query: { parts_preset, parts, matches: [{ char, score, part_scores, ... }], per_part_top: [{ part_label, hits: [...] }], ... }\n  Multi  --query: { parts_preset, parts, results: [{ query, query_name, matches: [...], per_part_top: [...] }], ... }"
    )]
    MatchParts {
        /// One or more query glyph image paths (repeatable: `--query Q1 --query Q2` or `--query Q1 Q2`).
        #[arg(long, num_args = 1.., required = true)]
        query: Vec<PathBuf>,
        /// One or more CODH Tensho ZIP archives.
        #[arg(long, num_args = 1.., required = true)]
        zips: Vec<PathBuf>,
        /// Multi-layout part preset: `strips3` (3 horizontal bands, default), `quad` (2x2 quadrants), `cols2` (left/right halves), or `rows2` (top/bottom halves).
        #[arg(long, value_enum, conflicts_with = "parts")]
        parts_preset: Option<PartPresetArg>,
        /// Custom comma-separated fractional part boxes (`y0:y1` or `x0:y0:x1:y1`, 2–6 parts; overrides `--parts-preset`).
        #[arg(long)]
        parts: Option<String>,
        /// Optional comma-separated per-part weights matching `--parts` count (default: all 1.0).
        #[arg(long)]
        part_weights: Option<String>,
        /// Part score aggregation mode: `mean` (default), `robust` (or `top-k`), or `min`.
        #[arg(long, value_enum, default_value_t = AggArg::Mean)]
        agg: AggArg,
        /// Number of lowest-scoring parts dropped in `robust`/`top-k` mode (default: 1).
        #[arg(long, default_value_t = 1)]
        drop_worst: usize,
        /// Sliding vertical alignment tolerance in `[0.0, 0.45]` (evaluates `{-tol, 0, +tol}`, default: 0.08).
        #[arg(long, default_value_t = 0.08)]
        slide_tol: f32,
        /// Optional blend weight in `[0.0, 1.0]` for whole-glyph similarity (default: 0.0).
        #[arg(long, default_value_t = 0.0)]
        whole_weight: f32,
        /// Blend weight in `[0.0, 1.0]` for 4-orientation Chamfer contour similarity (default: 0.45).
        #[arg(long, default_value_t = 0.45)]
        chamfer_weight: f32,
        /// Comma-separated query rotation angles in degrees (default: `-8,0,8`).
        #[arg(long, default_value = "-8,0,8", allow_hyphen_values = true)]
        angles: String,
        /// Number of top overall matches to return.
        #[arg(long, default_value_t = 50)]
        top: usize,
        /// Maximum variants per Unicode character (0 disables deduplication).
        #[arg(long, default_value_t = 2)]
        max_per_char: usize,
        /// Number of distinct donor characters to report per part in `per_part_top` (default: 15).
        #[arg(long, default_value_t = 15)]
        per_part_top: usize,
        /// Filter out CODH entries whose headword appears in fewer than N distinct source books/ZIPs (0 or 1 = disabled).
        #[arg(long, default_value_t = 0)]
        min_book_freq: usize,
        /// Optional target CJK character pool string.
        #[arg(long)]
        chars: Option<String>,
        /// Optional UTF-8 text file containing candidate CJK characters.
        #[arg(long)]
        chars_file: Option<PathBuf>,
        /// Expand --chars / --chars-file using standard CJK orthographic/Kangxi/traditional/simplified variant groups.
        #[arg(long)]
        expand_variants: bool,
        /// Optional expected calibration character (variant-alias aware).
        #[arg(long)]
        expected: Option<String>,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop 8-connected components touching the query image boundary (guarded: only when interior ink >= 15%).
        #[arg(long)]
        drop_border_components: bool,
        /// Score every candidate against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Per-part aspect normalization mode: `multi` (default: max(letterbox, 0.97*stretch)), `letterbox`, or `stretch`.
        #[arg(long, value_enum)]
        part_aspect: Option<PartAspectArg>,
        /// Preserve part aspect ratio via centered letterbox normalization (shorthand for `--part-aspect letterbox`).
        #[arg(long, conflicts_with_all = ["stretch", "part_aspect"])]
        preserve_aspect: bool,
        /// Opt out of aspect-preserving letterbox normalization and use square stretching (shorthand for `--part-aspect stretch`).
        #[arg(long, conflicts_with = "part_aspect")]
        stretch: bool,
        /// Deduplicate identical normalized masks / quantized score tuples (default: true).
        #[arg(long, conflicts_with = "no_dedup")]
        dedup_identical: bool,
        /// Disable duplicate-glyph deduplication across mirror archives and multi-codepoint aliases.
        #[arg(long)]
        no_dedup: bool,
        /// Normalize scores per book via z-score (`>= 30` valid glyphs) and rank by z-score.
        #[arg(long)]
        zscore_books: bool,
        /// Optional path to save a side-by-side PNG of the preprocessed normalized query mask + 1px skeleton.
        #[arg(long)]
        save_mask: Option<PathBuf>,
        /// Morphological thinning algorithm.
        #[arg(long, value_enum, default_value_t = ThinningArg::ZhangSuen)]
        thinning: ThinningArg,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON match report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for 2+ queries).
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 6).
        #[arg(long, default_value_t = 6)]
        sheet_cols: usize,
        /// Maximum hits to render in `--sheet-out` contact sheet (default: 48).
        #[arg(long, default_value_t = 48)]
        sheet_limit: usize,
    },

    /// Native-pixel ink-darkness contours, loop openness, Dijkstra maximin continuity, and crossbar detection.
    TraceInk {
        /// Path to source glyph/artifact image.
        #[arg(long)]
        image: PathBuf,
        /// Use min(R,G,B) channel for vermilion red ink.
        #[arg(long)]
        color: bool,
        /// Override Gaussian background sigma.
        #[arg(long)]
        bg_sigma: Option<f32>,
        /// Nearest-neighbor zoom factor for contour PNG.
        #[arg(long, default_value_t = 4)]
        scale: usize,
        /// Candidate loop ROI as `x0,y0,x1,y1` (repeatable).
        #[arg(long = "loop-roi")]
        loop_rois: Vec<String>,
        /// Reference open-counter ROI as `x0,y0,x1,y1` (repeatable).
        #[arg(long = "ref-roi")]
        ref_rois: Vec<String>,
        /// Continuity test endpoints as `x0,y0,x1,y1` (repeatable).
        #[arg(long = "continuity")]
        continuities: Vec<String>,
        /// Grid connectivity for Dijkstra maximin search (4 or 8).
        #[arg(long, default_value_t = 8)]
        connectivity: u8,
        /// Vertical stem ROI as `x0,y0,x1,y1` for crossbar & protrusion detection.
        #[arg(long)]
        stem_roi: Option<String>,
        /// Run horizontal crossbar detection over the full image if --stem-roi is omitted.
        #[arg(long)]
        detect_bars: bool,
        /// Ink darkness threshold for horizontal bar detection.
        #[arg(long, default_value_t = 0.35)]
        bar_threshold: f32,
        /// Optional path to write JSON forensic trace report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write 5-band false-color contour PNG.
        #[arg(long)]
        contour_out: Option<PathBuf>,
    },

        /// Fast connected-component woodblock page segmenter and batch 4-orientation descriptor matcher.
    #[command(
        after_help = "JSON output schema (--json-out):\n  { results: [{ query, query_name, hits: [{ page, headword?, x, y, w, h, score, ... }] }], ... }"
    )]
    SegmentScan {
        /// Directory containing woodblock page images.
        #[arg(long)]
        pages_dir: PathBuf,
        /// One or more query glyph image paths.
        #[arg(long, num_args = 1.., required = true)]
        query: Vec<PathBuf>,
        /// Scoring register mode.
        #[arg(long, value_enum, default_value_t = ModeArg::Balanced)]
        mode: ModeArg,
        /// Top matches per query.
        #[arg(long, default_value_t = 50)]
        top: usize,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop 8-connected components touching the query image boundary (guarded: only when interior ink >= 15%).
        #[arg(long)]
        drop_border_components: bool,
        /// Score every component against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Preserve glyph aspect ratio via centered letterbox normalization (default since v0.8.0; kept for compatibility).
        #[arg(long, conflicts_with_all = ["stretch", "multi_aspect"])]
        preserve_aspect: bool,
        /// Opt out of aspect-preserving letterbox normalization and use legacy square stretching.
        #[arg(long, conflicts_with = "multi_aspect")]
        stretch: bool,
        /// Evaluate both letterbox and aspect-stretched normalization per component, taking `max(letterbox, 0.96 * stretch)`.
        #[arg(long)]
        multi_aspect: bool,
        /// Optional tab-separated manifest (`stem\theadword` or `file\tstem\theadword`) to label hits with CJK headwords.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Optional path to save side-by-side PNG(s) of each query's preprocessed normalized mask + 1px skeleton.
        #[arg(long)]
        save_mask: Option<PathBuf>,
        /// Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).
        #[arg(long, default_value = "0", allow_hyphen_values = true)]
        angles: String,
        /// Blend weight in `[0.0, 1.0]` for bidirectional Chamfer contour similarity (default: `0.0` = disabled).
        #[arg(long, default_value_t = 0.0)]
        chamfer_weight: f32,
        /// Upper-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        top_weight: f32,
        /// Lower-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        bot_weight: f32,
        /// Morphological dilation radius in pixels to connect split radicals.
        #[arg(long, default_value_t = 2)]
        dilate_radius: usize,
        /// Maximum vertical white gap in pixels to merge vertically aligned stacked radicals (`0` = disabled, e.g. `10`).
        #[arg(long, default_value_t = 0)]
        merge_vgap: usize,
        /// Minimum candidate component width in pixels (default: 14).
        #[arg(long)]
        min_width: Option<u32>,
        /// Maximum candidate component width in pixels (default: 220).
        #[arg(long)]
        max_width: Option<u32>,
        /// Minimum candidate component height in pixels (default: 14).
        #[arg(long)]
        min_height: Option<u32>,
        /// Maximum candidate component height in pixels (default: 220).
        #[arg(long)]
        max_height: Option<u32>,
        /// Minimum foreground ink fill ratio inside component bbox (default: 0.0).
        #[arg(long)]
        min_fill: Option<f32>,
        /// Maximum foreground ink fill ratio inside component bbox (default: 0.65; e.g. 0.48 rejects solid headword circles).
        #[arg(long)]
        max_fill: Option<f32>,
        /// Minimum component width/height aspect ratio (default: 0.25).
        #[arg(long)]
        min_aspect: Option<f32>,
        /// Maximum component width/height aspect ratio (default: 4.0).
        #[arg(long)]
        max_aspect: Option<f32>,
        /// Normalized page region `x0,y0,x1,y1` in 0.0..=1.0 to scan (e.g. `0.05,0.08,0.95,0.65`).
        #[arg(long)]
        crop_box: Option<String>,
        /// Optional 1-based starting index into sorted pages (inclusive).
        #[arg(long)]
        page_from: Option<usize>,
        /// Optional 1-based ending index into sorted pages (inclusive).
        #[arg(long)]
        page_to: Option<usize>,
        /// Optional maximum number of hits per page in top-K (0 = unlimited).
        #[arg(long, default_value_t = 0)]
        max_per_page: usize,
        /// Ink polarity: `dark` for black-on-white woodblocks (default) or `light` for white-on-black rubbings.
        #[arg(long, value_enum, default_value_t = PolarityArg::Dark)]
        polarity: PolarityArg,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON scan report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for multiple queries).
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 8).
        #[arg(long, default_value_t = 8)]
        sheet_cols: usize,
        /// Maximum hits rendered per query in `--sheet-out` contact sheet (default: 48).
        #[arg(long, default_value_t = 48)]
        sheet_limit: usize,
    },

        /// Connectedness-independent multi-scale sliding-window woodblock & rubbing matcher.
    #[command(
        after_help = "JSON output schema (--json-out):\n  { results: [{ query, query_name, hits: [{ page, x, y, w, h, scale_w, scale_h, score, ... }] }], ... }"
    )]
    WindowScan {
        /// Directory containing woodblock or rubbing page images.
        #[arg(long)]
        pages_dir: PathBuf,
        /// One or more query glyph image paths (scored simultaneously in a single pass).
        #[arg(long, num_args = 1.., required = true)]
        query: Vec<PathBuf>,
        /// Comma-separated `WxH` window scales (e.g. `48x56,64x76,84x100`).
        #[arg(long, default_value = "56x64,76x88")]
        scales: String,
        /// Sliding-window stride in pixels (default: adaptive `min_dim / 4`).
        #[arg(long)]
        stride: Option<u32>,
        /// Minimum window foreground ink fill ratio (default: 0.08).
        #[arg(long, default_value_t = 0.08)]
        min_fill: f32,
        /// Maximum window foreground ink fill ratio (default: 0.45).
        #[arg(long, default_value_t = 0.45)]
        max_fill: f32,
        /// Maximum ink ratio on outer 2px border strips (`1.0` = disabled, e.g. `0.35` prefers centered complete glyphs).
        #[arg(long, default_value_t = 1.0)]
        max_border_ink: f32,
        /// Strip long horizontal/vertical ruling lines before scanning (default: true).
        #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = clap::ArgAction::Set)]
        strip_lines: bool,
        /// Per-page IoU threshold for Non-Maximum Suppression (default: 0.35).
        #[arg(long, default_value_t = 0.35)]
        nms_iou: f32,
        /// Maximum hits retained per single page after NMS (0 = unlimited, default: 3).
        #[arg(long, default_value_t = 3)]
        max_per_page: usize,
        /// Normalized page region `x0,y0,x1,y1` in 0.0..=1.0 to scan.
        #[arg(long)]
        crop_box: Option<String>,
        /// Optional 1-based starting index into sorted pages (inclusive).
        #[arg(long)]
        page_from: Option<usize>,
        /// Optional 1-based ending index into sorted pages (inclusive).
        #[arg(long)]
        page_to: Option<usize>,
        /// Ink polarity: `dark` for black-on-white woodblocks (default) or `light` for white-on-black rubbings.
        #[arg(long, value_enum, default_value_t = PolarityArg::Dark)]
        polarity: PolarityArg,
        /// Scoring register mode.
        #[arg(long, value_enum, default_value_t = ModeArg::Balanced)]
        mode: ModeArg,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop 8-connected components touching the query image boundary (guarded: only when interior ink >= 15%).
        #[arg(long)]
        drop_border_components: bool,
        /// Score every window against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Preserve glyph aspect ratio via centered letterbox normalization (default since v0.8.0; kept for compatibility).
        #[arg(long, conflicts_with = "stretch")]
        preserve_aspect: bool,
        /// Opt out of aspect-preserving letterbox normalization and use legacy square stretching.
        #[arg(long)]
        stretch: bool,
        /// Comma-separated query rotation angles in degrees (e.g. `-8,0,8`; default: `0`).
        #[arg(long, default_value = "0", allow_hyphen_values = true)]
        angles: String,
        /// Blend weight in `[0.0, 1.0]` for bidirectional Chamfer contour similarity applied in Stage B (default: `0.0` = disabled).
        #[arg(long, default_value_t = 0.0)]
        chamfer_weight: f32,
        /// Upper-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        top_weight: f32,
        /// Lower-register spatial & blend weight (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        bot_weight: f32,
        /// Top matches per query globally.
        #[arg(long, default_value_t = 50)]
        top: usize,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON scan report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG (exact path for 1 query; `<stem>_<query_name>.<ext>` for multiple queries).
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 8).
        #[arg(long, default_value_t = 8)]
        sheet_cols: usize,
        /// Maximum hits rendered per query in `--sheet-out` contact sheet (default: 48).
        #[arg(long, default_value_t = 48)]
        sheet_limit: usize,
    },

    /// Topological ink-component inspection and Voronoi halo-preserving surgical isolation.
    #[command(
        after_help = "JSON output schema (--json-out):\n  { width, height, component_count, components: [{ id, area, bbox: [x0,y0,x1,y1], centroid: [cx,cy] }], isolation?: { kept_ids, erased_ids, keep_box_selected_ids?, crop_bbox, ... } }"
    )]
    Components {
        /// Path to the input glyph image.
        #[arg(long)]
        image: PathBuf,
        /// Optional dark-ink threshold in `0..=255` (`px < threshold` is ink; overrides `--local-bg` and auto-Otsu).
        #[arg(long)]
        threshold: Option<u8>,
        /// Use local Gaussian/box background subtraction (`background - gray`) before thresholding (default since v0.12.0; immune to curved-vessel shadow gradients).
        #[arg(long, conflicts_with_all = ["global_threshold", "threshold"])]
        local_bg: bool,
        /// Disable local background subtraction and use legacy global Otsu thresholding.
        #[arg(long)]
        global_threshold: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop 8-connected components touching the image boundary (guarded: only when interior ink >= 15%).
        #[arg(long)]
        drop_border_components: bool,
        /// Morphological closing radius in pixels applied before labeling to heal tiny 1–2px brushstroke grain gaps (default: 0).
        #[arg(long, default_value_t = 0)]
        close_radius: u32,
        /// Use vermilion-aware `min(R,G,B)` intensity instead of grayscale luma.
        #[arg(long)]
        color_ink: bool,
        /// Minimum pixel area for a connected component to be kept (default: 20).
        #[arg(long, default_value_t = 20)]
        min_area: usize,
        /// Optional horizontal/vertical bridge cut line (`h:y:x0:x1`, `v:x:y0:y1`, or `y:x0:x1`; repeatable).
        #[arg(long = "cut-line")]
        cut_lines: Vec<String>,
        /// Optional path to write color-coded connected-component map PNG with `C1`, `C2`, ... labels.
        #[arg(long)]
        map_out: Option<PathBuf>,
        /// Optional path to write component metadata JSON report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Comma-separated 1-based component IDs to keep (e.g. `2,5`); erases all others via Voronoi halo fill.
        #[arg(long)]
        keep: Option<String>,
        /// Region box `x0,y0,x1,y1` (normalized `[0..1]` or pixel coords; repeatable) selecting all components with centroid inside or >=50% bbox overlap; unions with `--keep` and subtracts `--erase`/`--drop`.
        #[arg(long = "keep-box")]
        keep_boxes: Vec<String>,
        /// Comma-separated 1-based component IDs to erase/drop (alias `--drop`; when combined with `--keep-box`, subtracted from selected components).
        #[arg(long, alias = "drop")]
        erase: Option<String>,
        /// Maximum Euclidean distance in pixels around erased strokes for Voronoi halo fill (default: 45).
        #[arg(long, default_value_t = 45.0)]
        halo_radius: f32,
        /// Tight-crop padding in pixels around kept components (default: 40).
        #[arg(long, default_value_t = 40)]
        pad: usize,
        /// Output path for the tightly cropped Voronoi-isolated PNG (requires `--keep`, `--keep-box`, or `--erase`).
        #[arg(long)]
        iso_out: Option<PathBuf>,
    },

    /// Build a deflate-compressed edge-ready `.epidx` index (`EPIDX004`) from one or more CODH Tensho ZIP archives.
    #[command(
        after_help = "JSON output schema (--json-out):\n  { engine, format, out_path, zip_count, book_count, scanned_entries, valid_entries, filtered_out, elapsed_ms, entries_per_sec, index_bytes, index_mb }"
    )]
    BuildIndex {
        /// One or more CODH Tensho ZIP archives to index in parallel.
        #[arg(long, num_args = 1.., required = true)]
        zips: Vec<PathBuf>,
        /// Output `.epidx` binary index path.
        #[arg(long, alias = "index", required = true)]
        out: PathBuf,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write build summary JSON report.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Build a compact `.epin` (`EPIN0001`) neural embedding sidecar index from one or more CODH Tensho ZIP archives.
    #[command(
        after_help = "JSON output schema (--json-out):\n  { engine, format, arch, model_path, out_path, zip_count, book_count, scanned_entries, valid_entries, duplicates_skipped, filtered_out, elapsed_ms, entries_per_sec, index_bytes, index_mb }"
    )]
    BuildNeuralIndex {
        /// Path to an EpiNet `.safetensors` model (`RepVGG-Tiny` or `ConvNeXtV2-Micro`).
        #[arg(long, required = true)]
        model: PathBuf,
        /// One or more CODH Tensho ZIP archives to index in parallel.
        #[arg(long = "zips", alias = "zip", num_args = 1.., required = true)]
        zips: Vec<PathBuf>,
        /// Output `.epin` binary neural sidecar index path.
        #[arg(long, required = true)]
        out: PathBuf,
        /// Deduplicate identical normalized 64×64 masks per codepoint (e.g. overlapping `TE00040..47` volumes).
        #[arg(long)]
        dedup_identical: bool,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write build summary JSON report.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Multi-stage training-free query against a `.epidx` binary index (optionally fused with pure-Rust EpiNet `.epin` neural sidecars or `--neural-only`).
    #[command(
        after_help = "JSON output schema (--json-out):\n  Single --query: { matches: [{ char, codepoint, book_id, book_name, score, coarse_score, fgw_score, chamfer_score, elastic_quad_score, consensus_boost, hog245_score, neural_score, binarize_mode, angle, mirrored, ... }], expected_rank, ... }\n  Multi  --query: { results: [{ query, query_name, matches: [...], expected_rank, ... }], ... }"
    )]
    QueryIndex {
        /// Path to the prebuilt `.epidx` binary index (optional when `--neural-only` is set).
        #[arg(long, required_unless_present = "neural_only")]
        index: Option<PathBuf>,
        /// One or more query glyph image paths (repeatable: `--query Q1 --query Q2` or `--query Q1 Q2`).
        #[arg(long, num_args = 1.., required = true)]
        query: Vec<PathBuf>,
        /// Indexed retrieval mode (`balanced` = full EPIDX004 pipeline, `quad` = drop-worst-1 elastic quadrant mode, `strip` = drop-worst-1 horizontal 3-strip mode, `ensemble` = in-memory tri-view RRF fusion of balanced + quad + strip).
        #[arg(long, value_enum, default_value_t = IndexQueryMode::Balanced)]
        mode: IndexQueryMode,
        /// Number of top matches to return (default: 50, or all matched_chars * --per-char when --per-char > 0 with --chars).
        #[arg(long)]
        top: Option<usize>,
        /// Maximum variants per Unicode character (0 disables deduplication).
        #[arg(long, default_value_t = 2)]
        max_per_char: usize,
        /// Balanced per-character gallery quota: collect up to K top entries per distinct headword, grouped by character (0 = disabled).
        #[arg(long, default_value_t = 0)]
        per_char: usize,
        /// Filter out entries whose headword appears in fewer than N distinct source books (0 or 1 = disabled).
        #[arg(long, default_value_t = 0)]
        min_book_freq: usize,
        /// Optional target CJK character pool string.
        #[arg(long)]
        chars: Option<String>,
        /// Optional UTF-8 text file containing candidate CJK characters.
        #[arg(long)]
        chars_file: Option<PathBuf>,
        /// Expand --chars / --chars-file using standard CJK orthographic/Kangxi/traditional/simplified variant groups.
        #[arg(long)]
        expand_variants: bool,
        /// Merge orthographic CJK variant groups (e.g. `寶`/`寳`/`宝`, `為`/`爲`/`为`) into one canonical headword for `--min-book-freq`, Stage 3 consensus, `--max-per-char`/`--per-char`, and `--mode ensemble` while preserving exact source-book citations.
        #[arg(long)]
        merge_variants: bool,
        /// Optional expected calibration character to report rank for.
        #[arg(long)]
        expected: Option<String>,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Extract and score against BOTH standard RAW (Otsu/local-bg) and DoG de-pooled query variants in a single index pass.
        #[arg(long)]
        dual_binarize: bool,
        /// Use chromatic-distance + sqrt dynamic-range-compressed soft ink binarization (`binarize_soft_chroma`) on the query.
        #[arg(long)]
        soft_binarize: bool,
        /// Extract and score against ALL THREE query regimes (`raw` + `dog` + `soft` chromatic) in a single index pass (zero index size change).
        #[arg(long)]
        tri_binarize: bool,
        /// Optional square morphological closing radius `R` applied to query mask(s) to bridge `1..2*R` px dry-stamp grain gaps (default: 0 = disabled).
        #[arg(long, default_value_t = 0)]
        close_radius: usize,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop peripheral 8-connected components touching the query image boundary.
        #[arg(long)]
        drop_border_components: bool,
        /// Score every candidate against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Extract both letterbox and aspect-stretched (`0.96×`) query variants (default: true).
        #[arg(long, conflicts_with = "no_multi_aspect")]
        multi_aspect: bool,
        /// Opt out of multi-aspect query normalization (letterbox only).
        #[arg(long)]
        no_multi_aspect: bool,
        /// Comma-separated query rotation angles in degrees (default: `-8,0,8`).
        #[arg(long, default_value = "-8,0,8", allow_hyphen_values = true)]
        angles: String,
        /// Deduplicate identical normalized masks (default: true).
        #[arg(long, conflicts_with = "no_dedup")]
        dedup_identical: bool,
        /// Disable duplicate-glyph deduplication.
        #[arg(long)]
        no_dedup: bool,
        /// Normalize Stage 1 coarse scores per book via z-score (`>= 30` entries per book).
        #[arg(long)]
        zscore_books: bool,
        /// Optional path to save a side-by-side PNG of the preprocessed normalized query mask + 1px skeleton.
        #[arg(long)]
        save_mask: Option<PathBuf>,
        /// Ablation: disable 5-shift-tolerant 245-d thinned-density + 4-orient HOG channel.
        #[arg(long)]
        no_hog245: bool,
        /// Ablation: disable 72-d topological + log-polar invariants.
        #[arg(long)]
        no_topo: bool,
        /// Ablation: disable elastic quadrant & horizontal strip sub-part scores.
        #[arg(long)]
        no_quad: bool,
        /// Ablation: disable Stage 1 dual-pool (`global ∪ part`) recall union.
        #[arg(long)]
        no_dual_pool: bool,
        /// Ablation: skip Stage 2 U-SG-FGW structural reranking.
        #[arg(long)]
        no_fgw: bool,
        /// Ablation: skip Stage 2 rigid 32×32 4-orientation Chamfer contour reranking.
        #[arg(long)]
        no_chamfer: bool,
        /// Ablation: skip Stage 2 elastic sliding 2×2 quadrant Chamfer reranking.
        #[arg(long)]
        no_elastic_quad: bool,
        /// Ablation: disable skeleton-complexity (`popcnt`) hubness guard on Stage 2 U-SG-FGW.
        #[arg(long)]
        no_mass_guard: bool,
        /// Ablation: skip Stage 3 Cross-Edition Multi-Book Consensus.
        #[arg(long)]
        no_consensus: bool,
        /// Opt-in ablation: enable alpha-QE query expansion (default: false).
        #[arg(long, conflicts_with = "no_qe")]
        qe: bool,
        /// Disable alpha-QE query expansion (default; kept for ablation script compatibility).
        #[arg(long)]
        no_qe: bool,
        /// Opt-in ablation: enable k-Reciprocal Jaccard corpus-manifold reranking (default: false).
        #[arg(long, conflicts_with = "no_krec")]
        krec: bool,
        /// Disable k-Reciprocal Jaccard reranking (default; kept for ablation script compatibility).
        #[arg(long)]
        no_krec: bool,
        /// Enable asymmetric partial U-SG-FGW (`tau_q = 0.65, tau_c = 0.14`) for sub-glyph queries.
        #[arg(long)]
        partial_ot: bool,
        /// Top-M candidate pool size forwarded from Stage 1 to Stage 2 & Stage 3 reranking (default: 500).
        #[arg(long, default_value_t = DEFAULT_RERANK_POOL)]
        rerank_pool: usize,
        /// Blend weight in `[0.0, 1.0]` for Stage 2 U-SG-FGW structural similarity (default: 0.32).
        #[arg(long, default_value_t = DEFAULT_FGW_WEIGHT)]
        fgw_weight: f32,
        /// Blend weight in `[0.0, 1.0]` for Stage 2 rigid 4-orientation Chamfer similarity (default: 0.20).
        #[arg(long, default_value_t = DEFAULT_CHAMFER_WEIGHT)]
        chamfer_weight: f32,
        /// Blend weight in `[0.0, 1.0]` for Stage 2 elastic sliding 2×2 quadrant Chamfer similarity (default: 0.20).
        #[arg(long, default_value_t = DEFAULT_ELASTIC_QUAD_WEIGHT)]
        elastic_quad_weight: f32,
        /// Weight in `[0.0, 1.0]` for Stage 3 Frequency-Fair Multi-Book Consensus boost (default: 0.02).
        #[arg(long, default_value_t = DEFAULT_CONSENSUS_WEIGHT)]
        consensus_weight: f32,
        /// Empirical-Bayes reference book count `k_ref` for frequency-fair multi-book consensus (default: 8.0).
        #[arg(long, default_value_t = DEFAULT_CONSENSUS_K_REF)]
        consensus_k_ref: f32,
        /// Blend weight in `[0.0, 1.0]` for opt-in k-Reciprocal Jaccard similarity (default: 0.20).
        #[arg(long, default_value_t = DEFAULT_KREC_WEIGHT)]
        krec_weight: f32,
        /// Optional EpiNet `.safetensors` model path(s) (repeatable: pass 1 pair for single model or 2 pairs for 2-model diversity ensemble).
        #[arg(long = "neural-model", num_args = 1..)]
        neural_model: Vec<PathBuf>,
        /// Optional `.epin` (`EPIN0001`) neural sidecar index path(s), paired 1:1 with `--neural-model`.
        #[arg(long = "neural-index", num_args = 1..)]
        neural_index: Vec<PathBuf>,
        /// Per-query z-score fusion weight in `[0.0, 1.0]` for EpiNet vs `EPIDX004` (default: 0.78).
        #[arg(long, default_value_t = DEFAULT_NEURAL_WEIGHT)]
        neural_weight: f32,
        /// Skip `EPIDX004` Stage 1/2 completely for pure ~5 ms neural search (requires `--neural-model` & `--neural-index`).
        #[arg(long)]
        neural_only: bool,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON match report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG.
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 6).
        #[arg(long, default_value_t = 6)]
        sheet_cols: usize,
        /// Maximum hits to render in `--sheet-out` contact sheet (default: 48, or all selected hits when --per-char > 0).
        #[arg(long)]
        sheet_limit: Option<usize>,
    },

    /// Automatic compound radical decomposition (`Left | Right` and `Top / Bottom`) + optional CJKVI IDS intersection and full-glyph EPIDX004 re-scoring.
    DecomposeQuery {
        /// Path to the prebuilt `.epidx` binary index.
        #[arg(long, required = true)]
        index: PathBuf,
        /// Path to the query glyph image.
        #[arg(long, required = true)]
        query: PathBuf,
        /// Optional CJKVI `ids.txt` file (`U+XXXX\tCHAR\tIDS`) for structural radical intersection.
        #[arg(long)]
        ids_file: Option<PathBuf>,
        /// Number of top compound matches to return (default: 50).
        #[arg(long, default_value_t = 50)]
        top: usize,
        /// Number of top radical candidates retained per half (`Left`, `Right`, `Top`, `Bottom`; default: 25).
        #[arg(long, default_value_t = 25)]
        radical_top: usize,
        /// Maximum variants per Unicode character in final compound ranking (default: 2).
        #[arg(long, default_value_t = 2)]
        max_per_char: usize,
        /// Optional expected calibration character to report rank for.
        #[arg(long)]
        expected: Option<String>,
        /// Use min(R,G,B) binarization for vermilion red seal queries.
        #[arg(long)]
        color_query: bool,
        /// Apply Difference-of-Gaussians (DoG) stroke ridge de-pooling to query before thresholding.
        #[arg(long, alias = "ridge")]
        dog: bool,
        /// Small Gaussian sigma for DoG stroke de-pooling (default: 1.2).
        #[arg(long, default_value_t = 1.2)]
        dog_sigma_small: f32,
        /// Large Gaussian sigma for DoG stroke de-pooling (default: 12.0).
        #[arg(long, default_value_t = 12.0)]
        dog_sigma_large: f32,
        /// Drop peripheral 8-connected components touching the query image boundary.
        #[arg(long)]
        drop_border_components: bool,
        /// Use chromatic-distance + sqrt dynamic-range-compressed soft ink binarization on the query.
        #[arg(long)]
        soft_binarize: bool,
        /// Extract and query BOTH standard RAW and DoG query masks.
        #[arg(long)]
        dual_binarize: bool,
        /// Extract and query ALL THREE regimes (`raw` + `dog` + `soft`).
        #[arg(long)]
        tri_binarize: bool,
        /// Optional square morphological closing radius `R` applied to query mask(s) (default: 0).
        #[arg(long, default_value_t = 0)]
        close_radius: usize,
        /// Merge orthographic CJK variant groups into canonical headwords.
        #[arg(long)]
        merge_variants: bool,
        /// Score every candidate against both original and horizontally mirrored (`反書`) query.
        #[arg(long)]
        mirror: bool,
        /// Comma-separated query rotation angles in degrees (default: `-8,0,8`).
        #[arg(long, default_value = "-8,0,8", allow_hyphen_values = true)]
        angles: String,
        /// Normalize Stage 1 coarse scores per book via z-score on half queries.
        #[arg(long)]
        zscore_books: bool,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write JSON decomposition + compound match report.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional path to write visual contact-sheet PNG of ranked compound candidates.
        #[arg(long)]
        sheet_out: Option<PathBuf>,
        /// Number of columns in `--sheet-out` contact sheet (default: 6).
        #[arg(long, default_value_t = 6)]
        sheet_cols: usize,
        /// Maximum hits to render in `--sheet-out` contact sheet (default: 48).
        #[arg(long, default_value_t = 48)]
        sheet_limit: usize,
    },

    /// Built-in offline synthetic benchmark reporting single- and multi-threaded glyphs/sec.
    Bench {
        /// Number of synthetic glyphs to process.
        #[arg(long, default_value_t = 5000)]
        n: usize,
        /// Number of rayon worker threads (0 = all logical cores).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Optional path to write benchmark JSON metrics.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

fn configure_rayon_threads(threads: usize) {
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}

fn parse_quad(spec: &str) -> Result<Roi> {
    let parts: Vec<&str> = spec
        .split(|c: char| c == ',' || c == ':' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 4 {
        return Err(anyhow!(
            "expected 4 integers `x0,y0,x1,y1`, got `{spec}`"
        ));
    }
    Ok([
        parts[0].parse::<usize>()?,
        parts[1].parse::<usize>()?,
        parts[2].parse::<usize>()?,
        parts[3].parse::<usize>()?,
    ])
}

fn parse_crop_box(spec: &str) -> Result<NormalizedCropBox> {
    let parts: Vec<&str> = spec
        .split(|c: char| c == ',' || c == ':' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 4 {
        return Err(anyhow!(
            "expected 4 floats `x0,y0,x1,y1` in 0.0..=1.0, got `{spec}`"
        ));
    }
    NormalizedCropBox::new(
        parts[0].parse::<f32>()?,
        parts[1].parse::<f32>()?,
        parts[2].parse::<f32>()?,
        parts[3].parse::<f32>()?,
    )
}

fn load_char_pool(
    chars: Option<&str>,
    chars_file: Option<&Path>,
    expand_variants: bool,
) -> Result<Option<HashSet<char>>> {
    let mut raw = String::new();
    if let Some(c) = chars {
        raw.push_str(c);
    }
    if let Some(p) = chars_file {
        let content = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read chars file: {}", p.display()))?;
        raw.push_str(&content);
    }
    let mut ordered_in: Vec<char> = Vec::new();
    let mut seen_in: HashSet<char> = HashSet::new();
    for ch in raw.chars().filter(|c| !c.is_whitespace()) {
        if seen_in.insert(ch) {
            ordered_in.push(ch);
        }
    }
    if ordered_in.is_empty() {
        return Ok(None);
    }
    if expand_variants {
        let expanded = expand_variants_ordered(&ordered_in);
        let preview: String = expanded.iter().take(64).collect();
        let suffix = if expanded.len() > 64 { "..." } else { "" };
        println!(
            "expand_variants: {} -> {} chars [{}{}]",
            ordered_in.len(),
            expanded.len(),
            preview,
            suffix
        );
        Ok(Some(expanded.into_iter().collect()))
    } else {
        Ok(Some(seen_in))
    }
}

fn parse_expected_chars(expected: Option<&str>, num_queries: usize) -> Vec<Option<char>> {
    let chars: Vec<char> = expected
        .unwrap_or_default()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != ',')
        .collect();
    if chars.is_empty() {
        return vec![None; num_queries];
    }
    if chars.len() == 1 {
        return vec![Some(chars[0]); num_queries];
    }
    (0..num_queries).map(|i| chars.get(i).copied()).collect()
}

fn write_json<T: Serialize>(path: &Path, payload: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let text = serde_json::to_string_pretty(payload)?;
    std::fs::write(path, text)
        .with_context(|| format!("failed to write JSON: {}", path.display()))?;
    Ok(())
}

#[derive(Debug, Serialize)]
struct BenchReport {
    engine: String,
    version: String,
    n_glyphs: usize,
    threads: usize,
    single_thread_ms: f64,
    single_thread_glyphs_per_sec: f64,
    parallel_ms: f64,
    parallel_glyphs_per_sec: f64,
    parallel_speedup: f64,
    mean_score: f32,
}

fn make_synthetic_bench_glyph(seed: usize) -> GrayImageF32 {
    let size = 64usize;
    let mut img = GrayImageF32::from_vec(size, size, vec![238.0; size * size]);
    // Gentle diagonal illumination gradient
    for y in 0..size {
        for x in 0..size {
            let grad = ((x + y) as f32 / (2.0 * size as f32)) * 18.0;
            img.set(x, y, 238.0 - grad);
        }
    }
    let shift_x = seed % 5;
    let shift_y = (seed / 5) % 5;
    let bars = 2 + (seed % 3);

    // Outer roof + walls
    for y in (8 + shift_y)..(12 + shift_y) {
        for x in (8 + shift_x)..(54 - shift_x) {
            img.set(x, y, 24.0);
        }
    }
    for y in (12 + shift_y)..(54 - shift_y) {
        for x in (10 + shift_x)..(14 + shift_x) {
            img.set(x, y, 24.0);
        }
        for x in (50 - shift_x)..(54 - shift_x) {
            img.set(x, y, 24.0);
        }
        for x in 30..34 {
            img.set(x, y, 24.0);
        }
    }
    // Variable horizontal crossbars
    for b in 0..bars {
        let by = 20 + b * 11 + (seed % 3);
        if by + 3 < size - 6 {
            for y in by..by + 3 {
                for x in 14..50 {
                    img.set(x, y, 24.0);
                }
            }
        }
    }
    img
}

fn run_bench(n: usize, threads: usize, json_out: Option<&Path>) -> Result<()> {
    configure_rayon_threads(threads);
    let active_threads = rayon::current_num_threads();

    // Generate 64 distinct synthetic glyph templates (cycled to N) so memory stays tiny
    // while every single iteration executes the full binarize -> skeleton -> 245-d HOG -> score pipeline.
    let templates: Vec<GrayImageF32> = (0..64).map(make_synthetic_bench_glyph).collect();
    let bin_cfg = BinarizeConfig::default();
    let desc_cfg = DescriptorConfig::default();

    let qmask: BinaryMask = binarize_glyph(&templates[0], &bin_cfg)
        .ok_or_else(|| anyhow!("failed to binarize synthetic benchmark query"))?;
    let qdesc = build_query_descriptors(&qmask, &desc_cfg)
        .ok_or_else(|| anyhow!("failed to build synthetic benchmark query descriptor"))?;

    // Warmup
    for i in 0..16 {
        if let Some(m) = binarize_glyph(&templates[i % templates.len()], &bin_cfg) {
            if let Some(d) = compute_glyph_descriptor(&m, &desc_cfg) {
                let _ = score_candidate(&qdesc, &d, MatchMode::Balanced, 1.8, 0.06);
            }
        }
    }

    // 1. Single-threaded benchmark (use smaller slice when n > 2000 for snappy wall time, scaled accurately)
    let st_n = n.min(1000).max(1);
    let t_st = Instant::now();
    let mut st_sum = 0.0f64;
    for i in 0..st_n {
        let img = &templates[i % templates.len()];
        if let Some(m) = binarize_glyph(img, &bin_cfg) {
            if let Some(d) = compute_glyph_descriptor(&m, &desc_cfg) {
                let bd = score_candidate(&qdesc, &d, MatchMode::Balanced, 1.8, 0.06);
                st_sum += bd.score as f64;
            }
        }
    }
    let st_secs = t_st.elapsed().as_secs_f64();
    let st_gps = st_n as f64 / st_secs.max(1e-9);

    // 2. Multi-threaded rayon benchmark on full N glyphs
    let t_par = Instant::now();
    let par_sum: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            let img = &templates[i % templates.len()];
            if let Some(m) = binarize_glyph(img, &bin_cfg) {
                if let Some(d) = compute_glyph_descriptor(&m, &desc_cfg) {
                    let bd = score_candidate(&qdesc, &d, MatchMode::Balanced, 1.8, 0.06);
                    return bd.score as f64;
                }
            }
            0.0
        })
        .sum();
    let par_secs = t_par.elapsed().as_secs_f64();
    let par_gps = n as f64 / par_secs.max(1e-9);
    let _ = st_sum;

    let report = BenchReport {
        engine: "rust".to_string(),
        version: epigraphy_core::version().to_string(),
        n_glyphs: n,
        threads: active_threads,
        single_thread_ms: (st_secs * 1000.0 * 100.0).round() / 100.0,
        single_thread_glyphs_per_sec: (st_gps * 10.0).round() / 10.0,
        parallel_ms: (par_secs * 1000.0 * 100.0).round() / 100.0,
        parallel_glyphs_per_sec: (par_gps * 10.0).round() / 10.0,
        parallel_speedup: ((par_gps / st_gps.max(1e-9)) * 100.0).round() / 100.0,
        mean_score: ((par_sum / n.max(1) as f64) * 10000.0).round() as f32 / 10000.0,
    };

    println!(
        "epigraphy-rs bench (v{}, N={} glyphs, {} threads):",
        report.version, report.n_glyphs, report.threads
    );
    println!(
        "  Single-thread : {:>10.1} glyphs/sec ({:.2} ms for {} glyphs)",
        report.single_thread_glyphs_per_sec, report.single_thread_ms, st_n
    );
    println!(
        "  Rayon parallel: {:>10.1} glyphs/sec ({:.2} ms for {} glyphs, {:.2}x scaling)",
        report.parallel_glyphs_per_sec, report.parallel_ms, report.n_glyphs, report.parallel_speedup
    );

    if let Some(jp) = json_out {
        write_json(jp, &report)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::MatchCodh {
            query,
            zips,
            mode,
            top,
            max_per_char,
            per_char,
            min_book_freq,
            chars,
            chars_file,
            expand_variants,
            expected,
            color_query,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            mirror,
            preserve_aspect,
            stretch,
            multi_aspect,
            dedup_identical,
            no_dedup,
            zscore_books,
            save_mask,
            angles,
            chamfer_weight,
            top_weight,
            bot_weight,
            thinning,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let _ = (preserve_aspect, dedup_identical);
            let effective_preserve_aspect = if multi_aspect { true } else { !stretch };
            let effective_dedup = !no_dedup;
            let pool = load_char_pool(chars.as_deref(), chars_file.as_deref(), expand_variants)?;
            let parsed_angles = parse_angles(&angles)?;
            let effective_top = match top {
                Some(t) => t,
                None if per_char > 0 && pool.is_some() => 0,
                None => 50,
            };
            let effective_sheet_limit = match sheet_limit {
                Some(lim) => lim,
                None if per_char > 0 => 0,
                None => 48,
            };
            let mut cfg = CodhScanConfig {
                mode: mode.into(),
                top_k: effective_top,
                max_per_char,
                per_char,
                min_book_freq,
                color_query,
                mirror,
                multi_aspect,
                angles: parsed_angles,
                dedup_identical: effective_dedup,
                zscore_books,
                save_mask,
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    ..Default::default()
                },
                ..Default::default()
            };
            cfg.descriptor.thinning = thinning.into();
            cfg.descriptor.top_weight = top_weight;
            cfg.descriptor.bot_weight = bot_weight;
            cfg.descriptor.preserve_aspect = effective_preserve_aspect;
            cfg.descriptor.chamfer_weight = chamfer_weight;

            if query.len() == 1 {
                let single_query = &query[0];
                let expected_ch = expected.as_deref().and_then(|s| s.chars().next());
                let report =
                    scan_codh_zips(single_query, &zips, pool.as_ref(), expected_ch, &cfg)?;
                if report.min_book_freq > 1 {
                    println!(
                        "min_book_freq={} -> kept {}/{} entries across {} headwords",
                        report.min_book_freq,
                        report.scanned_entries,
                        report.entries_before_freq_filter,
                        report.headwords_kept
                    );
                }
                let aspect_label = if report.multi_aspect {
                    "multi"
                } else if report.preserve_aspect {
                    "letterbox"
                } else {
                    "stretch"
                };
                println!(
                    "Scanned {} CODH entries ({} valid, {} filtered, {} deduped) in {:.1} ms ({:.1} glyphs/sec) [mode={}, mirror={}, aspect={}, dog={}, per_char={}, chamfer={:.2}, zscore={}, w={:.2}/{:.2}]",
                    report.scanned_entries,
                    report.valid_glyphs,
                    report.filtered_out,
                    report.duplicates_collapsed,
                    report.elapsed_ms,
                    report.glyphs_per_sec,
                    report.mode,
                    report.mirror,
                    aspect_label,
                    report.dog,
                    report.per_char,
                    report.chamfer_weight,
                    report.zscore_books,
                    report.top_weight,
                    report.bot_weight
                );
                for (rank, h) in report.matches.iter().take(12).enumerate() {
                    let mir_tag = if h.mirrored { " [M]" } else { "" };
                    let ang_tag = format_angle_tag(h.angle);
                    let z_tag = h
                        .z_score
                        .map(|z| format!(" z={:+.2}", z))
                        .unwrap_or_default();
                    let alias_tag = if h.aliases.is_empty() {
                        String::new()
                    } else {
                        format!(" aliases=[{}]", h.aliases.join(","))
                    };
                    println!(
                        "  #{:2} {} ({}) [{}] score={:.4}{}{}{} (full={:.3} top={:.3} bot={:.3}){}",
                        rank + 1,
                        h.char,
                        h.codepoint,
                        h.book_name,
                        h.score,
                        z_tag,
                        mir_tag,
                        ang_tag,
                        h.full_score,
                        h.top_score,
                        h.bot_score,
                        alias_tag
                    );
                }
                if let Some(exp) = &report.expected_rank {
                    let mir_tag = if exp.mirrored { " [M]" } else { "" };
                    let ang_tag = format_angle_tag(exp.angle);
                    let z_tag = exp
                        .z_score
                        .map(|z| format!(" z={:+.2}", z))
                        .unwrap_or_default();
                    println!(
                        "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4}{}{}{} [{}]",
                        exp.char,
                        exp.codepoint,
                        exp.distinct_char_rank,
                        exp.raw_rank,
                        exp.score,
                        z_tag,
                        mir_tag,
                        ang_tag,
                        exp.book_name
                    );
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    let slice = if effective_sheet_limit > 0 {
                        &report.matches[..report.matches.len().min(effective_sheet_limit)]
                    } else {
                        &report.matches[..]
                    };
                    render_codh_contact_sheet(single_query, slice, sp, sheet_cols)?;
                    println!("Saved contact sheet -> {}", sp.display());
                }
            } else {
                let expected_chars = parse_expected_chars(expected.as_deref(), query.len());
                let report = scan_codh_zips_batch(
                    &query,
                    &zips,
                    pool.as_ref(),
                    &expected_chars,
                    &cfg,
                )?;
                if report.min_book_freq > 1 {
                    println!(
                        "min_book_freq={} -> kept {}/{} entries across {} headwords",
                        report.min_book_freq,
                        report.scanned_entries,
                        report.entries_before_freq_filter,
                        report.headwords_kept
                    );
                }
                let aspect_label = if report.multi_aspect {
                    "multi"
                } else if report.preserve_aspect {
                    "letterbox"
                } else {
                    "stretch"
                };
                println!(
                    "Batch-scanned {} CODH entries across {} queries ({} valid, {} filtered) in {:.1} ms ({:.1} glyphs/sec) [mode={}, mirror={}, aspect={}, dog={}, per_char={}, chamfer={:.2}, zscore={}, w={:.2}/{:.2}]",
                    report.scanned_entries,
                    report.results.len(),
                    report.valid_glyphs,
                    report.filtered_out,
                    report.elapsed_ms,
                    report.glyphs_per_sec,
                    report.mode,
                    report.mirror,
                    aspect_label,
                    report.dog,
                    report.per_char,
                    report.chamfer_weight,
                    report.zscore_books,
                    report.top_weight,
                    report.bot_weight
                );
                for qr in &report.results {
                    println!(
                        "=== {} (top {}, {} deduped) ===",
                        qr.query_name,
                        qr.matches.len().min(10),
                        qr.duplicates_collapsed
                    );
                    for (rank, h) in qr.matches.iter().take(10).enumerate() {
                        let mir_tag = if h.mirrored { " [M]" } else { "" };
                        let ang_tag = format_angle_tag(h.angle);
                        let z_tag = h
                            .z_score
                            .map(|z| format!(" z={:+.2}", z))
                            .unwrap_or_default();
                        let alias_tag = if h.aliases.is_empty() {
                            String::new()
                        } else {
                            format!(" aliases=[{}]", h.aliases.join(","))
                        };
                        println!(
                            "  #{:2} {} ({}) [{}] score={:.4}{}{}{} (full={:.3} top={:.3} bot={:.3}){}",
                            rank + 1,
                            h.char,
                            h.codepoint,
                            h.book_name,
                            h.score,
                            z_tag,
                            mir_tag,
                            ang_tag,
                            h.full_score,
                            h.top_score,
                            h.bot_score,
                            alias_tag
                        );
                    }
                    if let Some(exp) = &qr.expected_rank {
                        let mir_tag = if exp.mirrored { " [M]" } else { "" };
                        let ang_tag = format_angle_tag(exp.angle);
                        let z_tag = exp
                            .z_score
                            .map(|z| format!(" z={:+.2}", z))
                            .unwrap_or_default();
                        println!(
                            "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4}{}{}{} [{}]",
                            exp.char,
                            exp.codepoint,
                            exp.distinct_char_rank,
                            exp.raw_rank,
                            exp.score,
                            z_tag,
                            mir_tag,
                            ang_tag,
                            exp.book_name
                        );
                    }
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved batch JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    let written = render_codh_contact_sheets(
                        &report,
                        sp,
                        sheet_cols,
                        effective_sheet_limit,
                    )?;
                    for wp in written {
                        println!("Saved contact sheet -> {}", wp.display());
                    }
                }
            }
        }

        Commands::MatchParts {
            query,
            zips,
            parts_preset,
            parts,
            part_weights,
            agg,
            drop_worst,
            slide_tol,
            whole_weight,
            chamfer_weight,
            angles,
            top,
            max_per_char,
            per_part_top,
            min_book_freq,
            chars,
            chars_file,
            expand_variants,
            expected,
            color_query,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            mirror,
            part_aspect,
            preserve_aspect,
            stretch,
            dedup_identical,
            no_dedup,
            zscore_books,
            save_mask,
            thinning,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let _ = dedup_identical;
            let effective_part_aspect = match part_aspect {
                Some(pa) => pa.into(),
                None if stretch => PartAspectMode::Stretch,
                None if preserve_aspect => PartAspectMode::Letterbox,
                None => PartAspectMode::Multi,
            };
            let effective_preserve_aspect = effective_part_aspect != PartAspectMode::Stretch;
            let effective_dedup = !no_dedup;
            let pool = load_char_pool(chars.as_deref(), chars_file.as_deref(), expand_variants)?;
            let (resolved_preset, parsed_parts) = match parts.as_deref() {
                Some(spec) => (None, parse_part_boxes(spec)?),
                None => {
                    let preset: PartPreset = parts_preset
                        .map(Into::into)
                        .unwrap_or(PartPreset::Strips3);
                    (Some(preset), preset.part_boxes())
                }
            };
            let parsed_weights = match part_weights.as_deref() {
                Some(spec) => parse_part_weights(spec, parsed_parts.len())?,
                None => vec![1.0; parsed_parts.len()],
            };
            let parsed_angles = parse_angles(&angles)?;

            let cfg = PartsScanConfig {
                parts_preset: resolved_preset,
                parts: parsed_parts,
                part_weights: parsed_weights,
                agg: agg.into(),
                drop_worst,
                slide_tol,
                whole_weight,
                chamfer_weight,
                angles: parsed_angles,
                mirror,
                preserve_aspect: effective_preserve_aspect,
                part_aspect: effective_part_aspect,
                color_query,
                dedup_identical: effective_dedup,
                zscore_books,
                top_k: top,
                max_per_char,
                min_book_freq,
                per_part_top_k: per_part_top,
                thinning: thinning.into(),
                save_mask,
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    ..Default::default()
                },
                ..Default::default()
            };

            if query.len() == 1 {
                let single_query = &query[0];
                let expected_ch = expected.as_deref().and_then(|s| s.chars().next());
                let report =
                    scan_codh_parts(single_query, &zips, pool.as_ref(), expected_ch, &cfg)?;
                if report.min_book_freq > 1 {
                    println!(
                        "min_book_freq={} -> kept {}/{} entries across {} headwords",
                        report.min_book_freq,
                        report.scanned_entries,
                        report.entries_before_freq_filter,
                        report.headwords_kept
                    );
                }
                println!(
                    "Part-scanned {} CODH entries ({} valid, {} filtered, {} deduped) in {:.1} ms ({:.1} glyphs/sec) [parts={}, agg={}, aspect={}, dog={}, drop={}, slide={:.2}, chamfer={:.2}, whole_w={:.2}, zscore={}]",
                    report.scanned_entries,
                    report.valid_glyphs,
                    report.filtered_out,
                    report.duplicates_collapsed,
                    report.elapsed_ms,
                    report.glyphs_per_sec,
                    report.parts.len(),
                    report.agg,
                    report.part_aspect,
                    report.dog,
                    report.drop_worst,
                    report.slide_tol,
                    report.chamfer_weight,
                    report.whole_weight,
                    report.zscore_books
                );
                for (rank, h) in report.matches.iter().take(15).enumerate() {
                    let mir_tag = if h.mirrored { " [M]" } else { "" };
                    let z_tag = h
                        .z_score
                        .map(|z| format!(" z={:+.2}", z))
                        .unwrap_or_default();
                    let parts_str = format_part_scores_compact(&h.part_scores);
                    let alias_tag = if h.aliases.is_empty() {
                        String::new()
                    } else {
                        format!(" aliases=[{}]", h.aliases.join(","))
                    };
                    println!(
                        "  #{:2} {} ({}) [{}] score={:.4}{}{} ({}; mean={:.3} rob={:.3} min={:.3} whole={:.3}){}",
                        rank + 1,
                        h.char,
                        h.codepoint,
                        h.book_name,
                        h.score,
                        z_tag,
                        mir_tag,
                        parts_str,
                        h.mean_score,
                        h.robust_score,
                        h.min_score,
                        h.whole_score,
                        alias_tag
                    );
                }
                if let Some(exp) = &report.expected_rank {
                    let z_tag = exp
                        .z_score
                        .map(|z| format!(" z={:+.2}", z))
                        .unwrap_or_default();
                    let parts_str = format_part_scores_compact(&exp.part_scores);
                    println!(
                        "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4}{} ({}) [{}]",
                        exp.char,
                        exp.codepoint,
                        exp.distinct_char_rank,
                        exp.raw_rank,
                        exp.score,
                        z_tag,
                        parts_str,
                        exp.book_name
                    );
                }
                for grp in &report.per_part_top {
                    let preview: Vec<String> = grp
                        .hits
                        .iter()
                        .take(8)
                        .map(|h| format!("{}({:.2})", h.char, h.part_score))
                        .collect();
                    println!("  Top {}: {}", grp.part_label, preview.join(" "));
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    render_parts_contact_sheet(
                        single_query,
                        &report,
                        sp,
                        sheet_cols,
                        sheet_limit,
                        color_query,
                    )?;
                    println!("Saved parts contact sheet -> {}", sp.display());
                }
            } else {
                let expected_chars = parse_expected_chars(expected.as_deref(), query.len());
                let report = scan_codh_parts_batch(
                    &query,
                    &zips,
                    pool.as_ref(),
                    &expected_chars,
                    &cfg,
                )?;
                if report.min_book_freq > 1 {
                    println!(
                        "min_book_freq={} -> kept {}/{} entries across {} headwords",
                        report.min_book_freq,
                        report.scanned_entries,
                        report.entries_before_freq_filter,
                        report.headwords_kept
                    );
                }
                println!(
                    "Batch part-scanned {} CODH entries across {} queries ({} valid, {} filtered) in {:.1} ms ({:.1} glyphs/sec) [parts={}, agg={}, aspect={}, dog={}, drop={}, slide={:.2}, chamfer={:.2}, whole_w={:.2}, zscore={}]",
                    report.scanned_entries,
                    report.results.len(),
                    report.valid_glyphs,
                    report.filtered_out,
                    report.elapsed_ms,
                    report.glyphs_per_sec,
                    report.parts.len(),
                    report.agg,
                    report.part_aspect,
                    report.dog,
                    report.drop_worst,
                    report.slide_tol,
                    report.chamfer_weight,
                    report.whole_weight,
                    report.zscore_books
                );
                for qr in &report.results {
                    println!(
                        "=== {} (top {}, {} deduped) ===",
                        qr.query_name,
                        qr.matches.len().min(10),
                        qr.duplicates_collapsed
                    );
                    for (rank, h) in qr.matches.iter().take(10).enumerate() {
                        let mir_tag = if h.mirrored { " [M]" } else { "" };
                        let z_tag = h
                            .z_score
                            .map(|z| format!(" z={:+.2}", z))
                            .unwrap_or_default();
                        let parts_str = format_part_scores_compact(&h.part_scores);
                        let alias_tag = if h.aliases.is_empty() {
                            String::new()
                        } else {
                            format!(" aliases=[{}]", h.aliases.join(","))
                        };
                        println!(
                            "  #{:2} {} ({}) [{}] score={:.4}{}{} ({}; mean={:.3} rob={:.3} min={:.3} whole={:.3}){}",
                            rank + 1,
                            h.char,
                            h.codepoint,
                            h.book_name,
                            h.score,
                            z_tag,
                            mir_tag,
                            parts_str,
                            h.mean_score,
                            h.robust_score,
                            h.min_score,
                            h.whole_score,
                            alias_tag
                        );
                    }
                    if let Some(exp) = &qr.expected_rank {
                        let z_tag = exp
                            .z_score
                            .map(|z| format!(" z={:+.2}", z))
                            .unwrap_or_default();
                        let parts_str = format_part_scores_compact(&exp.part_scores);
                        println!(
                            "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4}{} ({}) [{}]",
                            exp.char,
                            exp.codepoint,
                            exp.distinct_char_rank,
                            exp.raw_rank,
                            exp.score,
                            z_tag,
                            parts_str,
                            exp.book_name
                        );
                    }
                    for grp in &qr.per_part_top {
                        let preview: Vec<String> = grp
                            .hits
                            .iter()
                            .take(6)
                            .map(|h| format!("{}({:.2})", h.char, h.part_score))
                            .collect();
                        println!("  Top {}: {}", grp.part_label, preview.join(" "));
                    }
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved batch parts JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    let written = render_parts_contact_sheets(
                        &report,
                        sp,
                        sheet_cols,
                        sheet_limit,
                        color_query,
                    )?;
                    for wp in written {
                        println!("Saved parts contact sheet -> {}", wp.display());
                    }
                }
            }
        }

        Commands::TraceInk {
            image,
            color,
            bg_sigma,
            scale,
            loop_rois,
            ref_rois,
            continuities,
            connectivity,
            stem_roi,
            detect_bars,
            bar_threshold,
            json_out,
            contour_out,
        } => {
            let cfg = InkMapConfig {
                bg_sigma,
                color_mode: color,
                ..Default::default()
            };
            let darkness = compute_ink_darkness_from_path(&image, &cfg)?;

            let parsed_refs: Vec<Roi> = ref_rois
                .iter()
                .map(|s| parse_quad(s))
                .collect::<Result<Vec<_>>>()?;

            let mut loops = Vec::new();
            for (i, s) in loop_rois.iter().enumerate() {
                let roi = parse_quad(s)?;
                let res = measure_loop_openness(
                    &darkness,
                    roi,
                    &parsed_refs,
                    0.20,
                    0.35,
                    &format!("loop_{}", i + 1),
                );
                println!(
                    "Loop #{} {:?}: min={:.4} p10={:.4} -> {}",
                    i + 1,
                    res.roi,
                    res.min_darkness,
                    res.p10_darkness,
                    res.classification
                );
                loops.push(res);
            }

            let mut cont_results = Vec::new();
            for (i, s) in continuities.iter().enumerate() {
                let q = parse_quad(s)?;
                let res = score_stroke_continuity(
                    &darkness,
                    [q[0], q[1]],
                    [q[2], q[3]],
                    connectivity,
                    0.35,
                    None,
                    &format!("path_{}", i + 1),
                )?;
                println!(
                    "Continuity #{} ({},{})->({},{}): bottleneck={:.4} mean={:.4} len={} continuous={}",
                    i + 1,
                    q[0],
                    q[1],
                    q[2],
                    q[3],
                    res.bottleneck_darkness,
                    res.mean_path_darkness,
                    res.path_length,
                    res.is_continuous
                );
                cont_results.push(res);
            }

            let stem_bars = if stem_roi.is_some() || detect_bars {
                let sroi = match stem_roi.as_deref() {
                    Some(s) => Some(parse_quad(s)?),
                    None => None,
                };
                let prof =
                    detect_horizontal_bars(&darkness, sroi, bar_threshold, 1.6, 5, 1, 1, 2);
                println!(
                    "Stem x={} (w={:.2}px): {} bars, protrudes_above_bar1={} ({}px)",
                    prof.stem_x,
                    prof.baseline_stem_width,
                    prof.bar_count,
                    prof.stem_protrudes_above_bar1,
                    prof.protrusion_above_bar1_px
                );
                Some(prof)
            } else {
                None
            };

            if let Some(cp) = &contour_out {
                let mut all_rois: Vec<Roi> = loops.iter().map(|l| l.roi).collect();
                if let Some(sb) = &stem_bars {
                    all_rois.push(sb.stem_roi);
                }
                let path_slices: Vec<&[[usize; 2]]> =
                    cont_results.iter().map(|c| c.path.as_slice()).collect();
                let bar_slice = stem_bars.as_ref().map(|s| s.bars.as_slice()).unwrap_or(&[]);
                render_ink_contours(&darkness, scale, &all_rois, &path_slices, bar_slice, cp)?;
                println!("Saved ink contour PNG -> {}", cp.display());
            }

            let report = InkTraceReport {
                engine: "rust".to_string(),
                input: image.to_string_lossy().to_string(),
                shape: [darkness.height, darkness.width],
                loops,
                continuities: cont_results,
                stem_bars,
            };
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved trace JSON -> {}", jp.display());
            }
        }

        Commands::SegmentScan {
            pages_dir,
            query,
            mode,
            top,
            color_query,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            mirror,
            preserve_aspect,
            stretch,
            multi_aspect,
            manifest,
            save_mask,
            angles,
            chamfer_weight,
            top_weight,
            bot_weight,
            dilate_radius,
            merge_vgap,
            min_width,
            max_width,
            min_height,
            max_height,
            min_fill,
            max_fill,
            min_aspect,
            max_aspect,
            crop_box,
            page_from,
            page_to,
            max_per_page,
            polarity,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let _ = preserve_aspect;
            let effective_preserve_aspect = if multi_aspect { true } else { !stretch };
            let parsed_angles = parse_angles(&angles)?;
            let loaded_manifest = match manifest.as_deref() {
                Some(mp) => Some(load_headword_manifest(mp)?),
                None => None,
            };
            let mut cfg = SegmentScanConfig {
                mode: mode.into(),
                top_k: top,
                color_query,
                mirror,
                multi_aspect,
                angles: parsed_angles,
                manifest: loaded_manifest,
                save_mask,
                dilate_radius,
                merge_vgap,
                page_from,
                page_to,
                max_per_page,
                polarity: polarity.into(),
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    ..Default::default()
                },
                ..Default::default()
            };
            cfg.descriptor.top_weight = top_weight;
            cfg.descriptor.bot_weight = bot_weight;
            cfg.descriptor.preserve_aspect = effective_preserve_aspect;
            cfg.descriptor.chamfer_weight = chamfer_weight;
            if let Some(v) = min_width {
                cfg.min_width = v as usize;
            }
            if let Some(v) = max_width {
                cfg.max_width = v as usize;
            }
            if let Some(v) = min_height {
                cfg.min_height = v as usize;
            }
            if let Some(v) = max_height {
                cfg.max_height = v as usize;
            }
            if let Some(v) = min_fill {
                cfg.min_fill_ratio = v;
            }
            if let Some(v) = max_fill {
                cfg.max_fill_ratio = v;
            }
            if let Some(v) = min_aspect {
                cfg.min_aspect = v;
            }
            if let Some(v) = max_aspect {
                cfg.max_aspect = v;
            }
            if let Some(spec) = crop_box.as_deref() {
                cfg.crop_box = Some(parse_crop_box(spec)?);
            }

            let report = scan_woodblock_segments(&pages_dir, &query, &cfg)?;
            let aspect_label = if report.multi_aspect {
                "multi"
            } else if report.preserve_aspect {
                "letterbox"
            } else {
                "stretch"
            };
            println!(
                "Scanned {}/{} page(s), {} candidate components in {:.1} ms ({:.1} pages/sec, polarity={}, mirror={}, aspect={}, merge_vgap={}, chamfer={:.2}, w={:.2}/{:.2})",
                report.pages_scanned,
                report.pages_total_found,
                report.components_extracted,
                report.elapsed_ms,
                report.pages_per_sec,
                report.polarity,
                report.mirror,
                aspect_label,
                report.merge_vgap,
                report.chamfer_weight,
                report.top_weight,
                report.bot_weight
            );
            for qr in &report.results {
                println!("=== {} (top {}) ===", qr.query_name, qr.hits.len().min(10));
                for (rank, h) in qr.hits.iter().take(10).enumerate() {
                    let mir_tag = if h.mirrored { " [M]" } else { "" };
                    let ang_tag = format_angle_tag(h.angle);
                    let hw_tag = h
                        .headword
                        .as_deref()
                        .map(|hw| format!(" [{hw}]"))
                        .unwrap_or_default();
                    println!(
                        "  #{:2} {}{} score={:.4}{}{} box=({},{},{}x{}) fill={:.2}",
                        rank + 1,
                        h.page,
                        hw_tag,
                        h.score,
                        mir_tag,
                        ang_tag,
                        h.x,
                        h.y,
                        h.w,
                        h.h,
                        h.fill_ratio
                    );
                }
            }
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved segment-scan JSON -> {}", jp.display());
            }
            if let Some(sp) = &sheet_out {
                let written = render_segment_contact_sheets(&report, sp, sheet_cols, sheet_limit)?;
                for wp in written {
                    println!("Saved segment-scan contact sheet -> {}", wp.display());
                }
            }
        }

        Commands::WindowScan {
            pages_dir,
            query,
            scales,
            stride,
            min_fill,
            max_fill,
            max_border_ink,
            strip_lines,
            nms_iou,
            max_per_page,
            crop_box,
            page_from,
            page_to,
            polarity,
            mode,
            color_query,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            mirror,
            preserve_aspect,
            stretch,
            angles,
            chamfer_weight,
            top_weight,
            bot_weight,
            top,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let _ = preserve_aspect;
            let effective_preserve_aspect = !stretch;
            let parsed_scales = parse_scales(&scales)?;
            let parsed_angles = parse_angles(&angles)?;
            let parsed_crop = match crop_box.as_deref() {
                Some(spec) => Some(parse_crop_box(spec)?),
                None => None,
            };
            let mut cfg = WindowScanConfig {
                scales: parsed_scales,
                stride: stride.map(|s| s as usize),
                min_fill,
                max_fill,
                max_border_ink,
                strip_lines,
                nms_iou,
                max_per_page,
                crop_box: parsed_crop,
                page_from,
                page_to,
                polarity: polarity.into(),
                mode: mode.into(),
                top_k: top,
                color_query,
                mirror,
                angles: parsed_angles,
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    ..Default::default()
                },
                ..Default::default()
            };
            cfg.descriptor.top_weight = top_weight;
            cfg.descriptor.bot_weight = bot_weight;
            cfg.descriptor.preserve_aspect = effective_preserve_aspect;
            cfg.descriptor.chamfer_weight = chamfer_weight;

            let report = scan_woodblock_windows(&pages_dir, &query, &cfg)?;
            println!(
                "Window-scanned {}/{} page(s) (scales={}, stride={}, {} evaluated / {} scored) in {:.1} ms ({:.1} pages/sec, polarity={}, mirror={}, aspect={}, chamfer={:.2}, w={:.2}/{:.2})",
                report.pages_scanned,
                report.pages_total_found,
                report.scales.join(","),
                report.stride,
                report.windows_evaluated,
                report.windows_scored,
                report.elapsed_ms,
                report.pages_per_sec,
                report.polarity,
                report.mirror,
                if report.preserve_aspect { "letterbox" } else { "stretch" },
                report.chamfer_weight,
                report.top_weight,
                report.bot_weight
            );
            for qr in &report.results {
                println!("=== {} (top {}) ===", qr.query_name, qr.hits.len().min(10));
                for (rank, h) in qr.hits.iter().take(10).enumerate() {
                    let mir_tag = if h.mirrored { " [M]" } else { "" };
                    let ang_tag = format_angle_tag(h.angle);
                    println!(
                        "  #{:2} {} score={:.4}{}{} box=({},{},{}x{}) scale={}x{} fill={:.2}",
                        rank + 1,
                        h.page,
                        h.score,
                        mir_tag,
                        ang_tag,
                        h.x,
                        h.y,
                        h.w,
                        h.h,
                        h.scale_w,
                        h.scale_h,
                        h.fill_ratio
                    );
                }
            }
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved window-scan JSON -> {}", jp.display());
            }
            if let Some(sp) = &sheet_out {
                let written = render_window_contact_sheets(&report, sp, sheet_cols, sheet_limit)?;
                for wp in written {
                    println!("Saved window-scan contact sheet -> {}", wp.display());
                }
            }
        }

        Commands::Components {
            image,
            threshold,
            local_bg,
            global_threshold,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            close_radius,
            color_ink,
            min_area,
            cut_lines,
            map_out,
            json_out,
            keep,
            keep_boxes,
            erase,
            halo_radius,
            pad,
            iso_out,
        } => {
            let _ = local_bg;
            let effective_local_bg = !global_threshold && threshold.is_none();
            let parsed_cuts: Vec<CutLine> = cut_lines
                .iter()
                .map(|s| CutLine::parse(s))
                .collect::<Result<Vec<_>>>()?;
            let parsed_keep_boxes: Vec<KeepBox> = keep_boxes
                .iter()
                .map(|s| KeepBox::parse(s))
                .collect::<Result<Vec<_>>>()?;
            let keep_ids = match keep.as_deref() {
                Some(spec) => Some(parse_id_list(spec)?),
                None => None,
            };
            let erase_ids = match erase.as_deref() {
                Some(spec) => Some(parse_id_list(spec)?),
                None => None,
            };
            let cfg = ComponentConfig {
                threshold,
                local_bg: effective_local_bg,
                dog,
                dog_sigma_small,
                dog_sigma_large,
                drop_border_components,
                close_radius,
                color_ink,
                min_area,
                cut_lines: parsed_cuts,
                keep_ids,
                keep_boxes: parsed_keep_boxes,
                erase_ids,
                halo_radius,
                pad,
            };

            let report = run_components_pipeline(
                &image,
                &cfg,
                map_out.as_deref(),
                iso_out.as_deref(),
            )?;

            let thr_mode = if report.dog {
                "dog"
            } else if report.local_bg {
                "local-bg"
            } else if report.threshold_auto {
                "auto-otsu"
            } else {
                "manual"
            };
            println!(
                "Image {} ({}x{}): threshold={} ({}), bg_rgb={:?}, {} component(s) (min_area={})",
                report.image,
                report.width,
                report.height,
                report.threshold,
                thr_mode,
                report.background_rgb,
                report.component_count,
                report.min_area,
            );
            for comp in &report.components {
                println!(
                    "  C{:<2} area={:<6} bbox=[{},{},{},{}] centroid=({:.1},{:.1})",
                    comp.id,
                    comp.area,
                    comp.bbox[0],
                    comp.bbox[1],
                    comp.bbox[2],
                    comp.bbox[3],
                    comp.centroid[0],
                    comp.centroid[1],
                );
            }
            if let Some(iso) = &report.isolation {
                if !iso.keep_box_selected_ids.is_empty() {
                    println!("keep-box selected IDs: {:?}", iso.keep_box_selected_ids);
                }
                println!(
                    "Isolated keep={:?} erase={:?} -> {}x{} crop={:?} (erased_px={}, halo_r={:.1}, pad={})",
                    iso.kept_ids,
                    iso.erased_ids,
                    iso.out_width,
                    iso.out_height,
                    iso.crop_bbox,
                    iso.pixels_erased,
                    iso.halo_radius,
                    iso.pad,
                );
            }
            if let Some(mp) = &map_out {
                println!("Saved component map -> {}", mp.display());
            }
            if let Some(ip) = &iso_out {
                println!("Saved isolated PNG -> {}", ip.display());
            }
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved components JSON -> {}", jp.display());
            }
        }

        Commands::BuildIndex {
            zips,
            out,
            threads,
            json_out,
        } => {
            configure_rayon_threads(threads);
            let cfg = BuildIndexConfig::default();
            let report = build_epidx_index(&zips, &out, &cfg)?;
            println!(
                "Built {} index -> {} ({} valid / {} scanned, {} filtered, {} books) in {:.1} ms ({:.1} entries/sec, {:.2} MB)",
                report.format,
                report.out_path,
                report.valid_entries,
                report.scanned_entries,
                report.filtered_out,
                report.book_count,
                report.elapsed_ms,
                report.entries_per_sec,
                report.index_mb
            );
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved build-index JSON -> {}", jp.display());
            }
        }

        Commands::BuildNeuralIndex {
            model,
            zips,
            out,
            dedup_identical,
            threads,
            json_out,
        } => {
            configure_rayon_threads(threads);
            let cfg = BuildNeuralIndexConfig {
                dedup_identical,
                ..Default::default()
            };
            let report = build_neural_index(&model, &zips, &out, &cfg)?;
            println!(
                "Built {} [{}] index -> {} ({} valid / {} scanned, {} deduped, {} filtered, {} books) in {:.1} ms ({:.1} entries/sec, {:.2} MB)",
                report.format,
                report.arch,
                report.out_path,
                report.valid_entries,
                report.scanned_entries,
                report.duplicates_skipped,
                report.filtered_out,
                report.book_count,
                report.elapsed_ms,
                report.entries_per_sec,
                report.index_mb
            );
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved build-neural-index JSON -> {}", jp.display());
            }
        }

        Commands::QueryIndex {
            index,
            query,
            mode,
            top,
            max_per_char,
            per_char,
            min_book_freq,
            chars,
            chars_file,
            expand_variants,
            merge_variants,
            expected,
            color_query,
            dog,
            dual_binarize,
            soft_binarize,
            tri_binarize,
            close_radius,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            mirror,
            multi_aspect,
            no_multi_aspect,
            angles,
            dedup_identical,
            no_dedup,
            zscore_books,
            save_mask,
            no_hog245,
            no_topo,
            no_quad,
            no_dual_pool,
            no_fgw,
            no_chamfer,
            no_elastic_quad,
            no_mass_guard,
            no_consensus,
            qe,
            no_qe,
            krec,
            no_krec,
            partial_ot,
            rerank_pool,
            fgw_weight,
            chamfer_weight,
            elastic_quad_weight,
            consensus_weight,
            consensus_k_ref,
            krec_weight,
            neural_model,
            neural_index,
            neural_weight,
            neural_only,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let _ = (dedup_identical, multi_aspect, no_qe, no_krec);
            let pool = load_char_pool(chars.as_deref(), chars_file.as_deref(), expand_variants)?;
            let parsed_angles = parse_angles(&angles)?;
            let effective_top = match top {
                Some(t) => t,
                None if per_char > 0 && pool.is_some() => 0,
                None => 50,
            };
            let effective_sheet_limit = match sheet_limit {
                Some(lim) => lim,
                None if per_char > 0 => 0,
                None => 48,
            };
            let cfg = QueryIndexConfig {
                mode,
                top_k: effective_top,
                max_per_char,
                per_char,
                min_book_freq,
                merge_variants,
                color_query,
                mirror,
                multi_aspect: !no_multi_aspect,
                angles: parsed_angles,
                dedup_identical: !no_dedup,
                zscore_books,
                save_mask,
                dual_binarize,
                tri_binarize,
                no_hog245,
                no_topo,
                no_quad,
                no_dual_pool,
                no_fgw,
                no_chamfer,
                no_elastic_quad,
                no_mass_guard,
                no_consensus,
                qe,
                krec,
                partial_ot,
                rerank_pool,
                fgw_weight,
                chamfer_weight,
                elastic_quad_weight,
                consensus_weight,
                consensus_k_ref,
                krec_weight,
                neural_models: neural_model,
                neural_indices: neural_index,
                neural_weight,
                neural_only,
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    soft_binarize,
                    close_radius,
                },
                ..Default::default()
            };

            if query.len() == 1 {
                let single_query = &query[0];
                let expected_ch = expected.as_deref().and_then(|s| s.chars().next());
                let report = if cfg.neural_only {
                    query_neural_only(single_query, pool.as_ref(), expected_ch, &cfg)?
                } else {
                    let index_path = index
                        .as_deref()
                        .ok_or_else(|| anyhow!("--index is required unless --neural-only is set"))?;
                    query_epidx_index(index_path, single_query, pool.as_ref(), expected_ch, &cfg)?
                };
                if report.min_book_freq > 1 {
                    println!(
                        "min_book_freq={} -> kept {}/{} entries across {} headwords",
                        report.min_book_freq,
                        report.active_entries,
                        report.entries_before_freq_filter,
                        report.headwords_kept
                    );
                }
                println!(
                    "Queried {}/{} indexed glyphs in {:.2} ms (load {:.1} ms, total {:.1} ms) [mode={}, multi_aspect={}, dual_bin={}, tri_bin={}, soft_bin={}, close_r={}, merge_var={}, dual_pool={}, hog245={}, fgw={}, mass_guard={}, chamfer={}, equad={}, consensus={}, qe={}, krec={}, topo={}, quad={}, partial_ot={}, pool={}]",
                    report.active_entries,
                    report.indexed_entries,
                    report.query_ms,
                    report.load_ms,
                    report.elapsed_ms,
                    report.mode.as_str(),
                    report.multi_aspect,
                    report.dual_binarize,
                    report.tri_binarize,
                    report.soft_binarize,
                    report.close_radius,
                    report.merge_variants,
                    matches!(report.mode, IndexQueryMode::Balanced | IndexQueryMode::Ensemble)
                        && !report.no_dual_pool
                        && !report.no_quad,
                    !report.no_hog245,
                    !report.no_fgw,
                    !report.no_mass_guard,
                    !report.no_chamfer,
                    !report.no_elastic_quad,
                    !report.no_consensus,
                    report.qe,
                    report.krec,
                    !report.no_topo,
                    !report.no_quad,
                    report.partial_ot,
                    report.rerank_pool
                );
                let show_bin = report.dual_binarize || report.tri_binarize || report.soft_binarize;
                for (rank, h) in report.matches.iter().take(12).enumerate() {
                    let mir_tag = if h.mirrored { " [M]" } else { "" };
                    let ang_tag = format_angle_tag(h.angle);
                    let bin_tag = if show_bin {
                        h.binarize_mode
                            .as_deref()
                            .map(|m| format!(" [{m}]"))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let fgw_tag = h
                        .fgw_score
                        .map(|v| format!(" fgw={v:.3}"))
                        .unwrap_or_default();
                    let cham_tag = h
                        .chamfer_score
                        .map(|v| format!(" cham={v:.3}"))
                        .unwrap_or_default();
                    let equad_tag = h
                        .elastic_quad_score
                        .map(|v| format!(" equad={v:.3}"))
                        .unwrap_or_default();
                    let cons_tag = h
                        .consensus_boost
                        .map(|v| format!(" cons={v:+.3}"))
                        .unwrap_or_default();
                    let krec_tag = h
                        .krec_score
                        .map(|v| format!(" krec={v:.3}"))
                        .unwrap_or_default();
                    let neural_tag = h
                        .neural_score
                        .map(|v| format!(" neural={v:.3}"))
                        .unwrap_or_default();
                    println!(
                        "  #{:2} {} ({}) [{}] score={:.4}{}{}{} (coarse={:.3}{}{}{}{}{}{})",
                        rank + 1,
                        h.char,
                        h.codepoint,
                        h.book_name,
                        h.score,
                        mir_tag,
                        ang_tag,
                        bin_tag,
                        h.coarse_score,
                        fgw_tag,
                        cham_tag,
                        equad_tag,
                        cons_tag,
                        krec_tag,
                        neural_tag
                    );
                }
                if let Some(exp) = &report.expected_rank {
                    println!(
                        "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4} [{}]",
                        exp.char,
                        exp.codepoint,
                        exp.distinct_char_rank,
                        exp.raw_rank,
                        exp.score,
                        exp.book_name
                    );
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    let slice = if effective_sheet_limit > 0 {
                        &report.matches[..report.matches.len().min(effective_sheet_limit)]
                    } else {
                        &report.matches[..]
                    };
                    render_index_contact_sheet_with_options(
                        single_query,
                        slice,
                        sp,
                        sheet_cols,
                        show_bin,
                    )?;
                    println!("Saved contact sheet -> {}", sp.display());
                }
            } else {
                let expected_chars = parse_expected_chars(expected.as_deref(), query.len());
                let report = if cfg.neural_only {
                    query_neural_only_batch(&query, pool.as_ref(), &expected_chars, &cfg)?
                } else {
                    let index_path = index
                        .as_deref()
                        .ok_or_else(|| anyhow!("--index is required unless --neural-only is set"))?;
                    query_epidx_index_batch(
                        index_path,
                        &query,
                        pool.as_ref(),
                        &expected_chars,
                        &cfg,
                    )?
                };
                let ms_per_q = report.query_ms / (report.results.len().max(1) as f64);
                println!(
                    "Batch-queried {} queries over {}/{} indexed glyphs in {:.1} ms ({:.2} ms/query, load {:.1} ms)",
                    report.results.len(),
                    report.active_entries,
                    report.indexed_entries,
                    report.query_ms,
                    ms_per_q,
                    report.load_ms
                );
                for qr in &report.results {
                    if let Some(top1) = qr.matches.first() {
                        println!(
                            "  [{}] #1 {} ({}) [{}] score={:.4}",
                            qr.query_name, top1.char, top1.codepoint, top1.book_name, top1.score
                        );
                    }
                }
                if let Some(jp) = &json_out {
                    write_json(jp, &report)?;
                    println!("Saved batch JSON report -> {}", jp.display());
                }
                if let Some(sp) = &sheet_out {
                    let written =
                        render_index_contact_sheets(&report, sp, sheet_cols, effective_sheet_limit)?;
                    println!("Saved {} contact sheet(s)", written.len());
                }
            }
        }

        Commands::DecomposeQuery {
            index,
            query,
            ids_file,
            top,
            radical_top,
            max_per_char,
            expected,
            color_query,
            dog,
            dog_sigma_small,
            dog_sigma_large,
            drop_border_components,
            soft_binarize,
            dual_binarize,
            tri_binarize,
            close_radius,
            merge_variants,
            mirror,
            angles,
            zscore_books,
            threads,
            json_out,
            sheet_out,
            sheet_cols,
            sheet_limit,
        } => {
            configure_rayon_threads(threads);
            let parsed_angles = parse_angles(&angles)?;
            let expected_ch = expected.as_deref().and_then(|s| s.chars().next());
            let cfg = DecomposeQueryConfig {
                top_k: top,
                radical_top,
                max_per_char,
                color_query,
                dual_binarize,
                tri_binarize,
                merge_variants,
                mirror,
                multi_aspect: true,
                angles: parsed_angles,
                zscore_books,
                ids_file,
                expected: expected_ch,
                preprocess: PreprocessConfig {
                    dog,
                    dog_sigma_small,
                    dog_sigma_large,
                    drop_border_components,
                    soft_binarize,
                    close_radius,
                },
                ..Default::default()
            };
            let report = run_decompose_query(&index, &query, &cfg)?;
            println!(
                "Decomposed {} ({}x{}, split_x={} [{:.2}, valley={:.3}], split_y={} [{:.2}, valley={:.3}]) in {:.1} ms (load {:.1} ms)",
                query.display(),
                report.split.bbox_w,
                report.split.bbox_h,
                report.split.split_x,
                report.split.split_x_frac,
                report.split.x_valley_cost,
                report.split.split_y,
                report.split.split_y_frac,
                report.split.y_valley_cost,
                report.query_ms,
                report.load_ms
            );
            let fmt_top = |hits: &[epigraphy_core::epidx::IndexHit]| -> String {
                hits.iter()
                    .take(8)
                    .map(|h| format!("{}({:.2})", h.char, h.score))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            println!("  Left   top: {}", fmt_top(&report.left_matches));
            println!("  Right  top: {}", fmt_top(&report.right_matches));
            println!("  Top    top: {}", fmt_top(&report.top_matches));
            println!("  Bottom top: {}", fmt_top(&report.bottom_matches));
            if report.ids_file.is_some() {
                println!(
                    "  IDS shortlist: {} headwords ({} entries) -> {} ranked compound hits",
                    report.ids_shortlist_chars,
                    report.ids_shortlist_entries,
                    report.matches.len()
                );
                for (rank, ch) in report.matches.iter().take(12).enumerate() {
                    let h = &ch.hit;
                    let ids_tag = ch
                        .ids
                        .as_ref()
                        .map(|ev| {
                            format!(
                                " [{} {}={}({:.2})+{}({:.2})]",
                                ev.axis,
                                ev.ids_sequence,
                                ev.part_a,
                                ev.part_a_score,
                                ev.part_b,
                                ev.part_b_score
                            )
                        })
                        .unwrap_or_default();
                    println!(
                        "  #{:2} {} ({}) [{}] score={:.4}{}",
                        rank + 1,
                        h.char,
                        h.codepoint,
                        h.book_name,
                        h.score,
                        ids_tag
                    );
                }
                if let Some(exp) = &report.expected_rank {
                    println!(
                        "  Expected '{}' ({}): distinct_rank=#{} raw_rank=#{} score={:.4} [{}]",
                        exp.char,
                        exp.codepoint,
                        exp.distinct_char_rank,
                        exp.raw_rank,
                        exp.score,
                        exp.book_name
                    );
                }
            }
            if let Some(jp) = &json_out {
                write_json(jp, &report)?;
                println!("Saved decompose-query JSON report -> {}", jp.display());
            }
            if let Some(sp) = &sheet_out {
                let raw_hits: Vec<epigraphy_core::epidx::IndexHit> = if !report.matches.is_empty() {
                    report.matches.iter().map(|m| m.hit.clone()).collect()
                } else {
                    let mut combined = Vec::new();
                    combined.extend(report.left_matches.iter().take(6).cloned());
                    combined.extend(report.right_matches.iter().take(6).cloned());
                    combined.extend(report.top_matches.iter().take(6).cloned());
                    combined.extend(report.bottom_matches.iter().take(6).cloned());
                    combined
                };
                let slice = if sheet_limit > 0 {
                    &raw_hits[..raw_hits.len().min(sheet_limit)]
                } else {
                    &raw_hits[..]
                };
                let show_bin = report.dual_binarize || report.tri_binarize || report.soft_binarize;
                render_index_contact_sheet_with_options(&query, slice, sp, sheet_cols, show_bin)?;
                println!("Saved decompose-query contact sheet -> {}", sp.display());
            }
        }

        Commands::Bench {
            n,
            threads,
            json_out,
        } => {
            run_bench(n, threads, json_out.as_deref())?;
        }
    }

    Ok(())
}
