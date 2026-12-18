//! Compressed edge-ready binary epigraphy index (`EPIDX003`), parallel `build-index`, and
//! multi-stage training-free `query-index` retrieval engine:
//! - **Stage 1 (Coarse):** Contiguous `4-bit` packed pure-skeleton `TopoSignature` scan
//!   (`496 B` coarse descriptors: 124 B `u4` 5-shift-tolerant `245-d` thinned-density + 4-orient
//!   HOG + 448-d 8-orientation pyramid + 72-d topological invariants + robust 3-of-4 quadrant &
//!   2-of-3 horizontal strip sub-parts) across all requested rotation angles, multi-aspect
//!   (`letterbox` + `0.96× stretched`), & optional mirror orientation.
//! - **Stage 2 (Hybrid Structural + Contour):** Pure-Rust `24`-node `4-bit` Unbalanced
//!   Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`) + exact `32×32` 4-orientation
//!   bidirectional Chamfer (unpacked from `128 B` `skel32_bits`, zero JPEG decoding) on Top-$M$.
//! - **Stage 3 (Cross-Edition Consensus):** Zero-drift Cross-Edition Multi-Book Consensus
//!   (default ON) with optional opt-in $\alpha$-QE and $k$-Reciprocal Jaccard for ablation.

use crate::codh::{
    extract_query_mask_from_path_with_preprocess, find_book_id, is_zero_usize, parse_codh_member,
    resolve_codh_book_label, ExpectedRankInfo, ParsedCodhMember,
};
use crate::features::{
    chamfer_similarity, format_angle_short, rotate_binary_mask, ChamferGrid, CHAMFER_SIGMA,
};
use crate::fgw::{
    extract_stroke_graph_from_prepared, usg_fgw_similarity, FgwConfig, StrokeGraph,
    STROKE_GRAPH_BYTES,
};
use crate::preprocess::{
    binarize_glyph, extract_min_rgb, load_image_bytes, load_image_path, tight_bbox,
    BinarizeConfig, BinaryMask, PreprocessConfig,
};
use crate::rerank::{
    alpha_qe_rerank, apply_multibook_consensus, k_reciprocal_jaccard_scores, DEFAULT_KREC_K1,
    DEFAULT_KREC_K2, DEFAULT_KREC_TEMP, DEFAULT_QE_ALPHA, DEFAULT_QE_K,
};
use crate::sheet::{
    draw_ascii_text, paste_tile_card, render_mask_skeleton_preview, resolve_query_sheet_path,
    COLOR_BG, COLOR_MIRROR_BORDER, COLOR_ORIG_BORDER, COLOR_QUERY_ACCENT, COLOR_QUERY_BORDER,
    COLOR_TEXT,
};
use crate::topo::{
    dequantize_i4_packed_into, dequantize_u4_packed_into, dot_i4_packed_f32, dot_u4_packed_f32,
    extract_hog245_shifts, extract_topo_signature_from_prepared, l2_normalize_in_place,
    max_dot_u4_shifts_245, prepare_topo_canvas_and_skeleton,
    prepare_topo_canvas_and_skeleton_stretched, quantize_topo_signature_i4,
    robust_quad_score_i4_f32, robust_strip_score_i4_f32, unpack_skel32_bits,
    unpack_skel32_bits_into, QuantizedTopoSignatureI4, TopoSignature, HOG245_DIM, HOG245_U4_BYTES,
    PYRAMID_DIM, PYRAMID_I4_BYTES, QUAD_I4_BYTES, QUAD_PARTS, SKEL32_BYTES, SKEL32_SIZE,
    STRIP_I4_BYTES, STRIP_PARTS, TOPO_DIM, TOPO_I4_BYTES,
};
use crate::variants::chars_equivalent;
use anyhow::{anyhow, Context, Result};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use image::{Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zip::ZipArchive;

/// Binary file magic header for compressed edge-ready `.epidx` version 3.
pub const EPIDX_MAGIC: [u8; 8] = *b"EPIDX003";
const EPIDX_COMP_NONE: u8 = 0;
const EPIDX_COMP_DEFLATE: u8 = 1;
const EPIDX_DEFLATE_LEVEL: u32 = 3;

/// Default reranking pool size $M$ passed from Stage 1 to Stage 2 & Stage 3.
pub const DEFAULT_RERANK_POOL: usize = 500;
/// Default blend weight for Stage 2 `U-SG-FGW` structural similarity.
pub const DEFAULT_FGW_WEIGHT: f32 = 0.35;
/// Default blend weight for Stage 2 4-orientation bidirectional Chamfer similarity.
pub const DEFAULT_CHAMFER_WEIGHT: f32 = 0.25;
/// Default weight for Stage 3 Cross-Edition Multi-Book Consensus boost.
pub const DEFAULT_CONSENSUS_WEIGHT: f32 = 0.02;
/// Default blend weight for opt-in `k-Reciprocal` Jaccard similarity (`--krec`).
pub const DEFAULT_KREC_WEIGHT: f32 = 0.20;

const MULTI_ASPECT_STRETCH_SCALE: f32 = 0.96;
const COMBINED_MANIFOLD_DIM: usize = PYRAMID_DIM + TOPO_DIM;

thread_local! {
    static SCRATCH_CHAMFER: RefCell<(BinaryMask, ChamferGrid)> = RefCell::new((
        BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE),
        ChamferGrid::new(),
    ));
}

/// In-memory structure-of-arrays representation of a `.epidx` (`EPIDX003`) binary glyph index.
#[derive(Clone, Debug)]
pub struct EpidxIndex {
    pub books: Vec<(String, String)>,
    pub zips: Vec<String>,
    pub member_pool: Vec<u8>,
    pub book_idx: Vec<u16>,
    pub zip_idx: Vec<u16>,
    pub codepoint: Vec<u32>,
    pub member_offset: Vec<u32>,
    pub member_len: Vec<u16>,
    pub aspect_q: Vec<u16>,
    pub mask_hash: Vec<u64>,
    pub pyramid_q: Vec<u8>,
    pub pyramid_scale: Vec<f32>,
    pub hog245_u4: Vec<u8>,
    pub hog245_scale: Vec<f32>,
    pub topo_q: Vec<u8>,
    pub topo_scale: Vec<f32>,
    pub quad_q: Vec<u8>,
    pub quad_scales: Vec<[f32; QUAD_PARTS]>,
    pub quad_mask: Vec<u8>,
    pub strip_q: Vec<u8>,
    pub strip_scales: Vec<[f32; STRIP_PARTS]>,
    pub strip_mask: Vec<u8>,
    pub skel32_bits: Vec<[u8; SKEL32_BYTES]>,
    pub graphs: Vec<StrokeGraph>,
}

impl EpidxIndex {
    /// Fixed per-entry in-memory byte footprint (excluding variable-length ZIP member strings).
    pub const fn fixed_bytes_per_entry() -> usize {
        // metadata (24 B) + 4-bit coarse descriptors (496 B: pyramid 224 + hog245 124 + topo 36 + quad 64 + strip 48)
        // + scales/masks (42 B) + 32x32 skeleton bitmap (128 B) + 24-node StrokeGraph (283 B) = 973 B
        2 + 2
            + 4
            + 4
            + 2
            + 2
            + 8
            + PYRAMID_I4_BYTES
            + 4
            + HOG245_U4_BYTES
            + 4
            + TOPO_I4_BYTES
            + 4
            + QUAD_I4_BYTES
            + QUAD_PARTS * 4
            + 1
            + STRIP_I4_BYTES
            + STRIP_PARTS * 4
            + 1
            + SKEL32_BYTES
            + STROKE_GRAPH_BYTES
    }

    /// Estimated total heap RAM usage of this loaded index in bytes.
    pub fn estimated_ram_bytes(&self) -> usize {
        self.len() * Self::fixed_bytes_per_entry() + self.member_pool.len()
    }

    /// Number of indexed glyph entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.codepoint.len()
    }

    /// True if the index contains zero entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codepoint.is_empty()
    }

    /// Borrow the UTF-8 ZIP member path string for entry `idx`.
    #[inline]
    pub fn member_str(&self, idx: usize) -> &str {
        let start = self.member_offset[idx] as usize;
        let end = start + self.member_len[idx] as usize;
        std::str::from_utf8(&self.member_pool[start..end]).unwrap_or("")
    }

    /// Return the dequantized tight-bbox aspect ratio for entry `idx`.
    #[inline]
    pub fn aspect(&self, idx: usize) -> f32 {
        (self.aspect_q[idx] as f32 * 0.001).max(0.05)
    }

    /// Return the Unicode scalar character for entry `idx`.
    #[inline]
    pub fn char_at(&self, idx: usize) -> char {
        char::from_u32(self.codepoint[idx]).unwrap_or('\u{FFFD}')
    }

    fn write_payload<W: Write>(&self, w: &mut W) -> Result<()> {
        let n = self.len();
        let n_u32 = u32::try_from(n).context("index entry count exceeds u32::MAX")?;
        w.write_all(&n_u32.to_le_bytes())?;

        // Book table
        let book_count = u32::try_from(self.books.len()).context("book count exceeds u32::MAX")?;
        w.write_all(&book_count.to_le_bytes())?;
        for (bid, bname) in &self.books {
            write_str_u32(w, bid)?;
            write_str_u32(w, bname)?;
        }

        // ZIP path table
        let zip_count = u32::try_from(self.zips.len()).context("zip count exceeds u32::MAX")?;
        w.write_all(&zip_count.to_le_bytes())?;
        for zp in &self.zips {
            write_str_u32(w, zp)?;
        }

        // Member UTF-8 string pool
        let pool_len = self.member_pool.len() as u64;
        w.write_all(&pool_len.to_le_bytes())?;
        w.write_all(&self.member_pool)?;

        // Per-entry metadata arrays
        write_u16_slice(w, &self.book_idx)?;
        write_u16_slice(w, &self.zip_idx)?;
        write_u32_slice(w, &self.codepoint)?;
        write_u32_slice(w, &self.member_offset)?;
        write_u16_slice(w, &self.member_len)?;
        write_u16_slice(w, &self.aspect_q)?;
        write_u64_slice(w, &self.mask_hash)?;

        // Contiguous 4-bit packed descriptor arrays (496 B/entry)
        w.write_all(&self.pyramid_q)?;
        write_f32_slice(w, &self.pyramid_scale)?;
        w.write_all(&self.hog245_u4)?;
        write_f32_slice(w, &self.hog245_scale)?;
        w.write_all(&self.topo_q)?;
        write_f32_slice(w, &self.topo_scale)?;
        w.write_all(&self.quad_q)?;
        write_f32_arrays(w, &self.quad_scales)?;
        w.write_all(&self.quad_mask)?;
        w.write_all(&self.strip_q)?;
        write_f32_arrays(w, &self.strip_scales)?;
        w.write_all(&self.strip_mask)?;

        // Compact 32x32 1-bit skeleton bitmaps (128 B/entry)
        for bits in &self.skel32_bits {
            w.write_all(bits)?;
        }

        // 24-node 4-bit StrokeGraphs (283 B/entry)
        let mut gbuf = [0u8; STROKE_GRAPH_BYTES];
        for g in &self.graphs {
            g.to_bytes(&mut gbuf);
            w.write_all(&gbuf)?;
        }

        Ok(())
    }

    fn read_payload<R: Read>(r: &mut R) -> Result<Self> {
        let n = read_u32(r)? as usize;

        let book_count = read_u32(r)? as usize;
        let mut books = Vec::with_capacity(book_count);
        for _ in 0..book_count {
            let bid = read_str_u32(r)?;
            let bname = read_str_u32(r)?;
            books.push((bid, bname));
        }

        let zip_count = read_u32(r)? as usize;
        let mut zips = Vec::with_capacity(zip_count);
        for _ in 0..zip_count {
            zips.push(read_str_u32(r)?);
        }

        let pool_len = read_u64(r)? as usize;
        let mut member_pool = vec![0u8; pool_len];
        r.read_exact(&mut member_pool)?;

        let book_idx = read_u16_vec(r, n)?;
        let zip_idx = read_u16_vec(r, n)?;
        let codepoint = read_u32_vec(r, n)?;
        let member_offset = read_u32_vec(r, n)?;
        let member_len = read_u16_vec(r, n)?;
        let aspect_q = read_u16_vec(r, n)?;
        let mask_hash = read_u64_vec(r, n)?;

        // Validate indices and string-pool slices for safety
        for i in 0..n {
            if (book_idx[i] as usize) >= books.len() {
                return Err(anyhow!("corrupt .epidx: book_idx out of bounds at entry {i}"));
            }
            if (zip_idx[i] as usize) >= zips.len() {
                return Err(anyhow!("corrupt .epidx: zip_idx out of bounds at entry {i}"));
            }
            let end = (member_offset[i] as usize).saturating_add(member_len[i] as usize);
            if end > member_pool.len() {
                return Err(anyhow!(
                    "corrupt .epidx: member slice out of bounds at entry {i}"
                ));
            }
        }

        let pyramid_q = read_u8_vec(r, n * PYRAMID_I4_BYTES)?;
        let pyramid_scale = read_f32_vec(r, n)?;
        let hog245_u4 = read_u8_vec(r, n * HOG245_U4_BYTES)?;
        let hog245_scale = read_f32_vec(r, n)?;
        let topo_q = read_u8_vec(r, n * TOPO_I4_BYTES)?;
        let topo_scale = read_f32_vec(r, n)?;
        let quad_q = read_u8_vec(r, n * QUAD_I4_BYTES)?;
        let quad_scales = read_f32_arrays::<QUAD_PARTS>(r, n)?;
        let quad_mask = read_u8_vec(r, n)?;
        let strip_q = read_u8_vec(r, n * STRIP_I4_BYTES)?;
        let strip_scales = read_f32_arrays::<STRIP_PARTS>(r, n)?;
        let strip_mask = read_u8_vec(r, n)?;

        let mut skel32_bits = Vec::with_capacity(n);
        let mut sbuf = [0u8; SKEL32_BYTES];
        for _ in 0..n {
            r.read_exact(&mut sbuf)?;
            skel32_bits.push(sbuf);
        }

        let mut graphs = Vec::with_capacity(n);
        let mut gbuf = [0u8; STROKE_GRAPH_BYTES];
        for _ in 0..n {
            r.read_exact(&mut gbuf)?;
            graphs.push(StrokeGraph::from_bytes(&gbuf));
        }

        Ok(Self {
            books,
            zips,
            member_pool,
            book_idx,
            zip_idx,
            codepoint,
            member_offset,
            member_len,
            aspect_q,
            mask_hash,
            pyramid_q,
            pyramid_scale,
            hog245_u4,
            hog245_scale,
            topo_q,
            topo_scale,
            quad_q,
            quad_scales,
            quad_mask,
            strip_q,
            strip_scales,
            strip_mask,
            skel32_bits,
            graphs,
        })
    }

    /// Save this index to a deflate-compressed `.epidx` (`EPIDX003`) binary file.
    pub fn save_to_path(&self, path: &Path) -> Result<u64> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)
            .with_context(|| format!("failed to create .epidx file: {}", path.display()))?;
        let mut raw_w = BufWriter::with_capacity(1 << 20, file);
        raw_w.write_all(&EPIDX_MAGIC)?;
        raw_w.write_all(&[EPIDX_COMP_DEFLATE])?;

        let mut enc = DeflateEncoder::new(raw_w, Compression::new(EPIDX_DEFLATE_LEVEL));
        self.write_payload(&mut enc)?;
        let mut raw_w = enc.finish()?;
        raw_w.flush()?;
        drop(raw_w);

        let meta = std::fs::metadata(path)?;
        Ok(meta.len())
    }

    /// Load a `.epidx` (`EPIDX003`) binary index from disk, transparently decompressing deflate payloads.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open .epidx index: {}", path.display()))?;
        let mut raw_r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 8];
        raw_r
            .read_exact(&mut magic)
            .with_context(|| format!("truncated .epidx header: {}", path.display()))?;
        if magic != EPIDX_MAGIC {
            return Err(anyhow!(
                "invalid .epidx header magic in {} (expected EPIDX003)",
                path.display()
            ));
        }

        let mut comp_flag = [0u8; 1];
        raw_r
            .read_exact(&mut comp_flag)
            .with_context(|| format!("truncated .epidx compression header: {}", path.display()))?;

        match comp_flag[0] {
            EPIDX_COMP_NONE => Self::read_payload(&mut raw_r),
            EPIDX_COMP_DEFLATE => {
                let mut dec = BufReader::with_capacity(1 << 20, DeflateDecoder::new(raw_r));
                Self::read_payload(&mut dec)
            }
            other => Err(anyhow!(
                "unsupported .epidx compression flag {other} in {}",
                path.display()
            )),
        }
    }
}

// --- Safe chunked little-endian binary I/O helpers ---

fn write_str_u32<W: Write>(w: &mut W, s: &str) -> Result<()> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len()).context("string length exceeds u32::MAX")?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_str_u32<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).context("invalid UTF-8 string in .epidx")
}

fn read_u8_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<u8>> {
    let mut raw = vec![0u8; len];
    r.read_exact(&mut raw)?;
    Ok(raw)
}

fn write_u16_slice<W: Write>(w: &mut W, data: &[u16]) -> Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for chunk in data.chunks(32768) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_u16_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<u16>> {
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn write_u32_slice<W: Write>(w: &mut W, data: &[u32]) -> Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for chunk in data.chunks(16384) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_u32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<u32>> {
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_u64_slice<W: Write>(w: &mut W, data: &[u64]) -> Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for chunk in data.chunks(8192) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_u64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<u64>> {
    let mut raw = vec![0u8; len * 8];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for chunk in data.chunks(16384) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_f32_arrays<W: Write, const K: usize>(w: &mut W, data: &[[f32; K]]) -> Result<()> {
    let mut buf = Vec::with_capacity(65536);
    let chunk_elems = (65536 / (4 * K)).max(1);
    for chunk in data.chunks(chunk_elems) {
        buf.clear();
        for arr in chunk {
            for &v in arr {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_f32_arrays<const K: usize>(r: &mut impl Read, len: usize) -> Result<Vec<[f32; K]>> {
    let mut raw = vec![0u8; len * K * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(K * 4) {
        let mut arr = [0.0f32; K];
        for (dst, c) in arr.iter_mut().zip(chunk.chunks_exact(4)) {
            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        out.push(arr);
    }
    Ok(out)
}

// --- Build Index ---

/// Configuration for `build-index`.
#[derive(Clone, Debug)]
pub struct BuildIndexConfig {
    pub chunk_size: usize,
    pub min_fill_ratio: f32,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub min_bbox_dim: usize,
    pub binarize: BinarizeConfig,
}

impl Default for BuildIndexConfig {
    fn default() -> Self {
        Self {
            chunk_size: 256,
            min_fill_ratio: 0.015,
            max_fill_ratio: 0.68,
            min_aspect: 0.14,
            max_aspect: 7.0,
            min_bbox_dim: 8,
            binarize: BinarizeConfig::default(),
        }
    }
}

/// Summary report emitted by `build_epidx_index`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuildIndexReport {
    pub engine: String,
    pub format: String,
    pub out_path: String,
    pub zip_count: usize,
    pub book_count: usize,
    pub scanned_entries: usize,
    pub valid_entries: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub entries_per_sec: f64,
    pub index_bytes: u64,
    pub index_mb: f64,
}

fn passes_index_quality_filter(mask: &BinaryMask, cfg: &BuildIndexConfig) -> bool {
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

struct BuiltGlyphItem {
    zip_idx: u16,
    book_id: String,
    codepoint: u32,
    member: String,
    qsig: QuantizedTopoSignatureI4,
    graph: StrokeGraph,
}

/// Build a compact `.epidx` binary index in parallel from one or more CODH *Tensho* ZIP archives.
pub fn build_epidx_index(
    zip_paths: &[PathBuf],
    out_path: &Path,
    cfg: &BuildIndexConfig,
) -> Result<BuildIndexReport> {
    let t0 = Instant::now();
    if zip_paths.is_empty() {
        return Err(anyhow!("provide at least one --zips archive for build-index"));
    }

    let mut zip_strings: Vec<String> = Vec::with_capacity(zip_paths.len());
    let mut chunks: Vec<(u16, PathBuf, Vec<ParsedCodhMember>)> = Vec::new();
    let mut total_scanned = 0usize;
    let csize = cfg.chunk_size.max(1);

    for (z_idx, zp) in zip_paths.iter().enumerate() {
        let z_idx_u16 = u16::try_from(z_idx).context("zip archive count exceeds u16::MAX")?;
        zip_strings.push(zp.to_string_lossy().to_string());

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
            members.push(ParsedCodhMember {
                zip_path: zp.clone(),
                member: name,
                ch,
                codepoint,
                book_id,
            });
        }
        total_scanned += members.len();
        for slice in members.chunks(csize) {
            chunks.push((z_idx_u16, zp.clone(), slice.to_vec()));
        }
    }

    let filtered_counter = AtomicUsize::new(0);
    let chunk_items: Vec<Vec<BuiltGlyphItem>> = chunks
        .par_iter()
        .map(|(z_idx, zp, entries)| {
            let file = match File::open(zp) {
                Ok(f) => f,
                Err(_) => return Vec::new(),
            };
            let mut archive = match ZipArchive::new(BufReader::new(file)) {
                Ok(a) => a,
                Err(_) => return Vec::new(),
            };
            let mut raw_buf = Vec::with_capacity(16 * 1024);
            let mut out = Vec::with_capacity(entries.len());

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
                if !passes_index_quality_filter(&mask, cfg) {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let (canvas, skel, aspect) = match prepare_topo_canvas_and_skeleton(&mask) {
                    Some(p) => p,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                let sig = extract_topo_signature_from_prepared(&mask, &canvas, &skel, aspect);
                let qsig = quantize_topo_signature_i4(&sig);
                let graph = extract_stroke_graph_from_prepared(&canvas, &skel);
                if graph.n == 0 {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                out.push(BuiltGlyphItem {
                    zip_idx: *z_idx,
                    book_id: entry.book_id.clone(),
                    codepoint: entry.ch as u32,
                    member: entry.member.clone(),
                    qsig,
                    graph,
                });
            }
            out
        })
        .collect();

    let mut all_items: Vec<BuiltGlyphItem> = chunk_items.into_iter().flatten().collect();
    // Deterministic index ordering
    all_items.sort_by(|a, b| {
        a.book_id
            .cmp(&b.book_id)
            .then_with(|| a.codepoint.cmp(&b.codepoint))
            .then_with(|| a.member.cmp(&b.member))
    });

    let n = all_items.len();
    let mut book_map: HashMap<String, u16> = HashMap::new();
    let mut books: Vec<(String, String)> = Vec::new();
    let mut member_pool: Vec<u8> = Vec::with_capacity(n * 44);
    let mut book_idx = Vec::with_capacity(n);
    let mut zip_idx = Vec::with_capacity(n);
    let mut codepoint = Vec::with_capacity(n);
    let mut member_offset = Vec::with_capacity(n);
    let mut member_len = Vec::with_capacity(n);
    let mut aspect_q = Vec::with_capacity(n);
    let mut mask_hash = Vec::with_capacity(n);

    let mut pyramid_q = Vec::with_capacity(n * PYRAMID_I4_BYTES);
    let mut pyramid_scale = Vec::with_capacity(n);
    let mut hog245_u4 = Vec::with_capacity(n * HOG245_U4_BYTES);
    let mut hog245_scale = Vec::with_capacity(n);
    let mut topo_q = Vec::with_capacity(n * TOPO_I4_BYTES);
    let mut topo_scale = Vec::with_capacity(n);
    let mut quad_q = Vec::with_capacity(n * QUAD_I4_BYTES);
    let mut quad_scales = Vec::with_capacity(n);
    let mut quad_mask = Vec::with_capacity(n);
    let mut strip_q = Vec::with_capacity(n * STRIP_I4_BYTES);
    let mut strip_scales = Vec::with_capacity(n);
    let mut strip_mask = Vec::with_capacity(n);
    let mut skel32_bits = Vec::with_capacity(n);
    let mut graphs = Vec::with_capacity(n);

    for item in all_items {
        let bidx = if let Some(&existing) = book_map.get(&item.book_id) {
            existing
        } else {
            let new_id = u16::try_from(books.len()).context("distinct book count exceeds u16::MAX")?;
            let bname = resolve_codh_book_label(&item.book_id);
            books.push((item.book_id.clone(), bname));
            book_map.insert(item.book_id, new_id);
            new_id
        };

        let mbytes = item.member.as_bytes();
        let mlen = u16::try_from(mbytes.len()).context("ZIP member path exceeds 65535 bytes")?;
        let moff = u32::try_from(member_pool.len()).context("member string pool exceeds 4 GiB")?;
        member_pool.extend_from_slice(mbytes);

        book_idx.push(bidx);
        zip_idx.push(item.zip_idx);
        codepoint.push(item.codepoint);
        member_offset.push(moff);
        member_len.push(mlen);
        aspect_q.push((item.qsig.aspect.clamp(0.0, 65.0) * 1000.0).round() as u16);
        mask_hash.push(item.qsig.mask_hash);

        pyramid_q.extend_from_slice(&item.qsig.pyramid_q);
        pyramid_scale.push(item.qsig.pyramid_scale);
        hog245_u4.extend_from_slice(&item.qsig.hog245_u4);
        hog245_scale.push(item.qsig.hog245_scale);
        topo_q.extend_from_slice(&item.qsig.topo_q);
        topo_scale.push(item.qsig.topo_scale);
        quad_q.extend_from_slice(&item.qsig.quad_q);
        quad_scales.push(item.qsig.quad_scales);
        quad_mask.push(item.qsig.quad_mask);
        strip_q.extend_from_slice(&item.qsig.strip_q);
        strip_scales.push(item.qsig.strip_scales);
        strip_mask.push(item.qsig.strip_mask);
        skel32_bits.push(item.qsig.skel32_bits);
        graphs.push(item.graph);
    }

    let index = EpidxIndex {
        books,
        zips: zip_strings,
        member_pool,
        book_idx,
        zip_idx,
        codepoint,
        member_offset,
        member_len,
        aspect_q,
        mask_hash,
        pyramid_q,
        pyramid_scale,
        hog245_u4,
        hog245_scale,
        topo_q,
        topo_scale,
        quad_q,
        quad_scales,
        quad_mask,
        strip_q,
        strip_scales,
        strip_mask,
        skel32_bits,
        graphs,
    };

    let index_bytes = index.save_to_path(out_path)?;
    let elapsed_secs = t0.elapsed().as_secs_f64();
    let eps = if elapsed_secs > 1e-6 {
        n as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(BuildIndexReport {
        engine: "rust".to_string(),
        format: "EPIDX003".to_string(),
        out_path: out_path.to_string_lossy().to_string(),
        zip_count: zip_paths.len(),
        book_count: index.books.len(),
        scanned_entries: total_scanned,
        valid_entries: n,
        filtered_out: filtered_counter.load(Ordering::Relaxed),
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        entries_per_sec: (eps * 10.0).round() / 10.0,
        index_bytes,
        index_mb: ((index_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
    })
}

// --- Query Index ---

/// Configuration and ablation controls for `query-index`.
#[derive(Clone, Debug)]
pub struct QueryIndexConfig {
    pub top_k: usize,
    pub max_per_char: usize,
    pub per_char: usize,
    pub min_book_freq: usize,
    pub color_query: bool,
    pub mirror: bool,
    /// Evaluate both letterbox and aspect-stretched (`0.96×`) query variants (default: `true`).
    pub multi_aspect: bool,
    pub angles: Vec<f32>,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    pub save_mask: Option<PathBuf>,
    /// Ablation: disable 5-shift-tolerant `245-d` thinned-density + 4-orient HOG channel.
    pub no_hog245: bool,
    /// Ablation: disable 72-d topological invariants.
    pub no_topo: bool,
    /// Ablation: disable elastic quadrant & horizontal strip sub-parts.
    pub no_quad: bool,
    /// Ablation: skip Stage 2 `U-SG-FGW` structural reranking.
    pub no_fgw: bool,
    /// Ablation: skip Stage 2 4-orientation bidirectional Chamfer reranking.
    pub no_chamfer: bool,
    /// Ablation: skip Stage 3 Cross-Edition Multi-Book Consensus.
    pub no_consensus: bool,
    /// Opt-in ablation: enable `alpha-QE` query expansion (default: `false`).
    pub qe: bool,
    /// Opt-in ablation: enable `k-Reciprocal` Jaccard reranking (default: `false`).
    pub krec: bool,
    /// Enable asymmetric partial `U-SG-FGW` for sub-glyph / single-radical queries.
    pub partial_ot: bool,
    /// Number of Top-`M` Stage 1 candidates forwarded to Stage 2 & Stage 3 reranking (default: `500`).
    pub rerank_pool: usize,
    /// Blending weight in `[0, 1]` for Stage 2 `U-SG-FGW` structural similarity (default: `0.35`).
    pub fgw_weight: f32,
    /// Blending weight in `[0, 1]` for Stage 2 4-orientation Chamfer similarity (default: `0.25`).
    pub chamfer_weight: f32,
    /// Weight in `[0, 1]` for Stage 3 Cross-Edition Multi-Book Consensus log-boost (default: `0.02`).
    pub consensus_weight: f32,
    /// Blending weight in `[0, 1]` for opt-in `k-Reciprocal` Jaccard similarity (default: `0.20`).
    pub krec_weight: f32,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for QueryIndexConfig {
    fn default() -> Self {
        Self {
            top_k: 50,
            max_per_char: 2,
            per_char: 0,
            min_book_freq: 0,
            color_query: false,
            mirror: false,
            multi_aspect: true,
            angles: vec![-8.0, 0.0, 8.0],
            dedup_identical: true,
            zscore_books: false,
            save_mask: None,
            no_hog245: false,
            no_topo: false,
            no_quad: false,
            no_fgw: false,
            no_chamfer: false,
            no_consensus: false,
            qe: false,
            krec: false,
            partial_ot: false,
            rerank_pool: DEFAULT_RERANK_POOL,
            fgw_weight: DEFAULT_FGW_WEIGHT,
            chamfer_weight: DEFAULT_CHAMFER_WEIGHT,
            consensus_weight: DEFAULT_CONSENSUS_WEIGHT,
            krec_weight: DEFAULT_KREC_WEIGHT,
            binarize: BinarizeConfig::default(),
            preprocess: PreprocessConfig::default(),
        }
    }
}

impl QueryIndexConfig {
    pub fn validate(&self) -> Result<()> {
        self.preprocess.validate()?;
        if !self.fgw_weight.is_finite() || !(0.0..=1.0).contains(&self.fgw_weight) {
            return Err(anyhow!(
                "--fgw-weight must be finite and in [0.0, 1.0], got {}",
                self.fgw_weight
            ));
        }
        if !self.chamfer_weight.is_finite() || !(0.0..=1.0).contains(&self.chamfer_weight) {
            return Err(anyhow!(
                "--chamfer-weight must be finite and in [0.0, 1.0], got {}",
                self.chamfer_weight
            ));
        }
        if !self.consensus_weight.is_finite() || !(0.0..=1.0).contains(&self.consensus_weight) {
            return Err(anyhow!(
                "--consensus-weight must be finite and in [0.0, 1.0], got {}",
                self.consensus_weight
            ));
        }
        if !self.krec_weight.is_finite() || !(0.0..=1.0).contains(&self.krec_weight) {
            return Err(anyhow!(
                "--krec-weight must be finite and in [0.0, 1.0], got {}",
                self.krec_weight
            ));
        }
        Ok(())
    }
}

/// Single ranked glyph match returned by `query-index` (`match-codh`-compatible schema).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexHit {
    pub char: String,
    pub codepoint: String,
    pub book_id: String,
    pub book_name: String,
    pub zip_path: String,
    pub member: String,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_score: Option<f32>,
    pub coarse_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hog245_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fgw_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consensus_boost: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub krec_score: Option<f32>,
    pub aspect: f32,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub angle: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(skip)]
    pub mask_hash: u64,
}

/// Per-query result inside a multi-query `query-index` batch report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryIndexResult {
    pub query: String,
    pub query_name: String,
    #[serde(default)]
    pub duplicates_collapsed: usize,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<IndexHit>,
}

/// Single-query JSON report returned by `query_epidx_index` (`match-codh`-compatible schema).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexQueryReport {
    pub engine: String,
    pub index: String,
    pub query: String,
    pub mirror: bool,
    pub multi_aspect: bool,
    pub dog: bool,
    pub drop_border_components: bool,
    pub angles: Vec<f32>,
    pub no_hog245: bool,
    pub no_topo: bool,
    pub no_quad: bool,
    pub no_fgw: bool,
    pub no_chamfer: bool,
    pub no_consensus: bool,
    pub qe: bool,
    pub krec: bool,
    pub partial_ot: bool,
    pub rerank_pool: usize,
    pub fgw_weight: f32,
    pub chamfer_weight: f32,
    pub consensus_weight: f32,
    pub krec_weight: f32,
    pub dedup_identical: bool,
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
    pub indexed_entries: usize,
    pub active_entries: usize,
    pub load_ms: f64,
    pub query_ms: f64,
    pub elapsed_ms: f64,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<IndexHit>,
}

/// Multi-query JSON report returned by `query_epidx_index_batch`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexBatchQueryReport {
    pub engine: String,
    pub index: String,
    pub mirror: bool,
    pub multi_aspect: bool,
    pub dog: bool,
    pub drop_border_components: bool,
    pub angles: Vec<f32>,
    pub no_hog245: bool,
    pub no_topo: bool,
    pub no_quad: bool,
    pub no_fgw: bool,
    pub no_chamfer: bool,
    pub no_consensus: bool,
    pub qe: bool,
    pub krec: bool,
    pub partial_ot: bool,
    pub rerank_pool: usize,
    pub fgw_weight: f32,
    pub chamfer_weight: f32,
    pub consensus_weight: f32,
    pub krec_weight: f32,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_book_freq: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub entries_before_freq_filter: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub headwords_kept: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub per_char: usize,
    pub indexed_entries: usize,
    pub active_entries: usize,
    pub load_ms: f64,
    pub query_ms: f64,
    pub elapsed_ms: f64,
    pub results: Vec<QueryIndexResult>,
}

struct PreparedQueryVariant {
    sig: TopoSignature,
    hog245_shifts: [[f32; HOG245_DIM]; 5],
    graph: StrokeGraph,
    chamfer: ChamferGrid,
    mirrored: bool,
    angle: f32,
    score_scale: f32,
}

struct PreparedIndexQuery {
    query_path: PathBuf,
    query_name: String,
    expected: Option<char>,
    variants: Vec<PreparedQueryVariant>,
}

/// Build the `520-d` unit-L2 combined manifold vector (`pyramid + topo`) from a `TopoSignature`.
fn build_manifold_vec_f32(sig: &TopoSignature, no_topo: bool) -> Vec<f32> {
    let mut v = vec![0.0f32; COMBINED_MANIFOLD_DIM];
    let w_pyr = 0.82f32;
    let w_topo = if no_topo { 0.0f32 } else { 0.57f32 };
    for (dst, &src) in v[..PYRAMID_DIM].iter_mut().zip(sig.pyramid.iter()) {
        *dst = src * w_pyr;
    }
    if w_topo > 0.0 {
        for (dst, &src) in v[PYRAMID_DIM..].iter_mut().zip(sig.topo.iter()) {
            *dst = src * w_topo;
        }
    }
    l2_normalize_in_place(&mut v);
    v
}

/// Dequantize entry `idx` from `EpidxIndex` directly into a `520-d` unit-L2 manifold slice.
fn fill_manifold_vec_from_index(
    index: &EpidxIndex,
    idx: usize,
    no_topo: bool,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), COMBINED_MANIFOLD_DIM);
    let w_pyr = 0.82f32 * index.pyramid_scale[idx];
    let p_off = idx * PYRAMID_I4_BYTES;
    dequantize_u4_packed_into(
        &index.pyramid_q[p_off..p_off + PYRAMID_I4_BYTES],
        w_pyr,
        &mut dst[..PYRAMID_DIM],
    );
    if no_topo {
        dst[PYRAMID_DIM..].fill(0.0);
    } else {
        let w_topo = 0.57f32 * index.topo_scale[idx];
        let t_off = idx * TOPO_I4_BYTES;
        dequantize_i4_packed_into(
            &index.topo_q[t_off..t_off + TOPO_I4_BYTES],
            w_topo,
            &mut dst[PYRAMID_DIM..],
        );
    }
    l2_normalize_in_place(dst);
}

#[inline]
fn score_coarse_entry(
    pv: &PreparedQueryVariant,
    index: &EpidxIndex,
    idx: usize,
    no_hog245: bool,
    no_topo: bool,
    no_quad: bool,
) -> f32 {
    let qv = &pv.sig;

    let (w_hog245, s_hog245) = if no_hog245 {
        (0.0f32, 0.0f32)
    } else {
        let h_off = idx * HOG245_U4_BYTES;
        let cand_u4: &[u8; HOG245_U4_BYTES] = index.hog245_u4[h_off..h_off + HOG245_U4_BYTES]
            .try_into()
            .expect("hog245_u4 slice length matches HOG245_U4_BYTES");
        let s = max_dot_u4_shifts_245(&pv.hog245_shifts, cand_u4, index.hog245_scale[idx]);
        (0.44f32, s)
    };

    let p_off = idx * PYRAMID_I4_BYTES;
    let s_pyr = dot_u4_packed_f32(
        &index.pyramid_q[p_off..p_off + PYRAMID_I4_BYTES],
        index.pyramid_scale[idx],
        &qv.pyramid,
    );

    let (w_topo, s_topo) = if no_topo {
        (0.0f32, 0.0f32)
    } else {
        let t_off = idx * TOPO_I4_BYTES;
        let s = dot_i4_packed_f32(
            &index.topo_q[t_off..t_off + TOPO_I4_BYTES],
            index.topo_scale[idx],
            &qv.topo,
        );
        (0.16f32, s)
    };

    let (w_quad, s_quad, w_strip, s_strip) = if no_quad {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    } else {
        let q_off = idx * QUAD_I4_BYTES;
        let sq = robust_quad_score_i4_f32(
            &qv.quad,
            qv.quad_mask,
            &index.quad_q[q_off..q_off + QUAD_I4_BYTES],
            &index.quad_scales[idx],
            index.quad_mask[idx],
        );
        let st_off = idx * STRIP_I4_BYTES;
        let ss = robust_strip_score_i4_f32(
            &qv.strip,
            qv.strip_mask,
            &index.strip_q[st_off..st_off + STRIP_I4_BYTES],
            &index.strip_scales[idx],
            index.strip_mask[idx],
        );
        (0.10f32, sq, 0.08f32, ss)
    };

    let w_pyr = 0.22f32;
    let w_sum = w_hog245 + w_pyr + w_topo + w_quad + w_strip;
    let raw = (w_hog245 * s_hog245
        + w_pyr * s_pyr
        + w_topo * s_topo
        + w_quad * s_quad
        + w_strip * s_strip)
        / w_sum;

    let c_asp = index.aspect(idx);
    let q_asp = qv.aspect.max(0.05);
    let asp_ratio = (q_asp / c_asp).max(c_asp / q_asp);
    let asp_pen = if asp_ratio > 1.85 {
        ((asp_ratio - 1.85) * 0.05).min(0.15)
    } else {
        0.0
    };

    let s = raw - asp_pen;
    if s > 0.0 {
        s * pv.score_scale
    } else {
        s
    }
}

fn deduplicate_identical_index_hits(hits: Vec<IndexHit>) -> (Vec<IndexHit>, Vec<Vec<char>>, usize) {
    let mut kept: Vec<IndexHit> = Vec::with_capacity(hits.len());
    let mut alias_chars: Vec<Vec<char>> = Vec::with_capacity(hits.len());
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();
    let mut collapsed = 0usize;

    for hit in hits {
        let existing = if hit.mask_hash != 0 {
            seen_hash.get(&hit.mask_hash).copied()
        } else {
            None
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
            kept.push(hit);
            alias_chars.push(Vec::new());
        }
    }

    (kept, alias_chars, collapsed)
}

fn select_balanced_per_char_index_hits(
    hits: Vec<IndexHit>,
    per_char: usize,
    top_k: usize,
) -> Vec<IndexHit> {
    if per_char == 0 || hits.is_empty() {
        return if top_k > 0 {
            hits.into_iter().take(top_k).collect()
        } else {
            hits
        };
    }

    let mut char_order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<IndexHit>> = HashMap::new();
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

fn execute_single_prepared_query(
    pq: &PreparedIndexQuery,
    index: &EpidxIndex,
    active_indices: &[usize],
    cfg: &QueryIndexConfig,
    parallel_inner: bool,
) -> QueryIndexResult {
    let n_active = active_indices.len();
    if n_active == 0 || pq.variants.is_empty() {
        return QueryIndexResult {
            query: pq.query_path.to_string_lossy().to_string(),
            query_name: pq.query_name.clone(),
            duplicates_collapsed: 0,
            expected_rank: None,
            matches: Vec::new(),
        };
    }

    // Stage 1: Linear coarse scan across all active entries, taking max over angles/aspect/mirror
    let score_one = |&entry_idx: &usize| -> (f32, u8) {
        let mut best_s = f32::NEG_INFINITY;
        let mut best_v = 0u8;
        for (vi, pv) in pq.variants.iter().enumerate() {
            let s = score_coarse_entry(
                pv,
                index,
                entry_idx,
                cfg.no_hog245,
                cfg.no_topo,
                cfg.no_quad,
            );
            if s > best_s {
                best_s = s;
                best_v = vi as u8;
            }
        }
        (best_s, best_v)
    };

    let raw_scores: Vec<(f32, u8)> = if parallel_inner {
        active_indices.par_iter().map(score_one).collect()
    } else {
        active_indices.iter().map(score_one).collect()
    };

    // Optional per-book z-score calibration across all active entries
    let (cal_scores, z_scores): (Vec<f32>, Option<Vec<f32>>) = if cfg.zscore_books {
        let n_books = index.books.len();
        let mut b_cnt = vec![0usize; n_books];
        let mut b_sum = vec![0.0f64; n_books];
        let mut b_sq = vec![0.0f64; n_books];
        let mut g_sum = 0.0f64;
        let mut g_sq = 0.0f64;

        for (&eidx, &(s, _)) in active_indices.iter().zip(raw_scores.iter()) {
            let sf = s as f64;
            g_sum += sf;
            g_sq += sf * sf;
            let b = index.book_idx[eidx] as usize;
            b_cnt[b] += 1;
            b_sum[b] += sf;
            b_sq[b] += sf * sf;
        }
        let g_mean = g_sum / n_active as f64;
        let g_std = ((g_sq / n_active as f64) - g_mean * g_mean)
            .max(0.0)
            .sqrt()
            .max(1e-6);

        let mut b_params: Vec<(f64, f64)> = Vec::with_capacity(n_books);
        for b in 0..n_books {
            if b_cnt[b] >= 30 {
                let m = b_sum[b] / b_cnt[b] as f64;
                let sd = ((b_sq[b] / b_cnt[b] as f64) - m * m).max(0.0).sqrt();
                if sd > 1e-6 {
                    b_params.push((m, sd));
                    continue;
                }
            }
            b_params.push((g_mean, g_std));
        }

        let mut zs = Vec::with_capacity(n_active);
        let mut cals = Vec::with_capacity(n_active);
        for (&eidx, &(s, _)) in active_indices.iter().zip(raw_scores.iter()) {
            let (bm, bsd) = b_params[index.book_idx[eidx] as usize];
            let z = ((s as f64 - bm) / bsd) as f32;
            zs.push(z);
            cals.push((g_mean + z as f64 * g_std) as f32);
        }
        (cals, Some(zs))
    } else {
        (raw_scores.iter().map(|&(s, _)| s).collect(), None)
    };

    // Select Top-M pool in O(N) via partial selection
    let pool_m = cfg.rerank_pool.max(cfg.top_k).max(1).min(n_active);
    let mut order: Vec<usize> = (0..n_active).collect();
    if pool_m < n_active {
        order.select_nth_unstable_by(pool_m, |&a, &b| {
            cal_scores[b]
                .total_cmp(&cal_scores[a])
                .then_with(|| active_indices[a].cmp(&active_indices[b]))
        });
        order.truncate(pool_m);
    }
    order.sort_by(|&a, &b| {
        cal_scores[b]
            .total_cmp(&cal_scores[a])
            .then_with(|| active_indices[a].cmp(&active_indices[b]))
    });

    // Stage 2: Hybrid Elastic (24-node U-SG-FGW) + Contour (32x32 4-orientation Chamfer) on Top-M
    let use_fgw = !cfg.no_fgw && cfg.fgw_weight > 0.0;
    let use_chamfer = !cfg.no_chamfer && cfg.chamfer_weight > 0.0;
    let fgw_cfg = FgwConfig {
        partial_query: cfg.partial_ot,
        ..Default::default()
    };
    let stage2_aux: Vec<(Option<f32>, Option<f32>)> = if use_fgw || use_chamfer {
        let compute_stage2 = |&pos: &usize| -> (Option<f32>, Option<f32>) {
            let eidx = active_indices[pos];
            let vidx = raw_scores[pos].1 as usize;
            let pv = &pq.variants[vidx];
            let s_fgw = if use_fgw {
                Some(usg_fgw_similarity(&pv.graph, &index.graphs[eidx], &fgw_cfg))
            } else {
                None
            };
            let s_chamfer = if use_chamfer {
                let s = SCRATCH_CHAMFER.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let (ref mut mask32, ref mut grid) = *guard;
                    unpack_skel32_bits_into(&index.skel32_bits[eidx], mask32);
                    grid.build_from_mask(mask32);
                    chamfer_similarity(&pv.chamfer, grid, CHAMFER_SIGMA)
                });
                Some(s)
            } else {
                None
            };
            (s_fgw, s_chamfer)
        };
        if parallel_inner {
            order.par_iter().map(compute_stage2).collect()
        } else {
            order.iter().map(compute_stage2).collect()
        }
    } else {
        vec![(None, None); order.len()]
    };

    // Optional opt-in ablation: alpha-QE & k-Reciprocal Jaccard (default OFF)
    let use_qe = cfg.qe;
    let use_krec = cfg.krec && cfg.krec_weight > 0.0;
    let (qe_scores, krec_scores): (Option<Vec<f32>>, Option<Vec<f32>>) = if use_qe || use_krec {
        let m = order.len();
        let lead_var = raw_scores[order[0]].1 as usize;
        let q_vec = build_manifold_vec_f32(&pq.variants[lead_var].sig, cfg.no_topo);

        let mut cand_flat = vec![0.0f32; m * COMBINED_MANIFOLD_DIM];
        let mut pool_coarse = Vec::with_capacity(m);
        for (i, &pos) in order.iter().enumerate() {
            let eidx = active_indices[pos];
            fill_manifold_vec_from_index(
                index,
                eidx,
                cfg.no_topo,
                &mut cand_flat[i * COMBINED_MANIFOLD_DIM..(i + 1) * COMBINED_MANIFOLD_DIM],
            );
            pool_coarse.push(cal_scores[pos]);
        }

        let (q_for_krec, qe_out) = if use_qe {
            let (q_exp, s_qe) = alpha_qe_rerank(
                &q_vec,
                &cand_flat,
                COMBINED_MANIFOLD_DIM,
                &pool_coarse,
                DEFAULT_QE_K,
                DEFAULT_QE_ALPHA,
            );
            (q_exp, Some(s_qe))
        } else {
            (q_vec, None)
        };

        let krec_out = if use_krec {
            Some(k_reciprocal_jaccard_scores(
                &q_for_krec,
                &cand_flat,
                COMBINED_MANIFOLD_DIM,
                DEFAULT_KREC_K1,
                DEFAULT_KREC_K2,
                DEFAULT_KREC_TEMP,
            ))
        } else {
            None
        };

        (qe_out, krec_out)
    } else {
        (None, None)
    };

    // Fuse Stage 2 scores cleanly:
    // w_c = (1.0 - w_fgw - w_chamfer).max(0.15)
    // s_stage2 = (w_c * s_coarse + w_fgw * s_fgw + w_chamfer * s_chamfer) / (w_c + w_fgw + w_chamfer)
    let w_fgw = if use_fgw {
        cfg.fgw_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let w_chamfer = if use_chamfer {
        cfg.chamfer_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let w_c = (1.0 - w_fgw - w_chamfer).max(0.15);
    let w_s2_total = w_c + w_fgw + w_chamfer;

    let mut stage2_scores: Vec<f32> = Vec::with_capacity(order.len());
    let mut pool_cps: Vec<u32> = Vec::with_capacity(order.len());
    let mut pool_books: Vec<u16> = Vec::with_capacity(order.len());
    for (i, &pos) in order.iter().enumerate() {
        let eidx = active_indices[pos];
        let c_score = cal_scores[pos];
        let base_coarse = match &qe_scores {
            Some(sq) => 0.75 * c_score + 0.25 * sq[i],
            None => c_score,
        };
        let (fgw_s, cham_s) = stage2_aux[i];
        let mut s_s2 = (w_c * base_coarse
            + w_fgw * fgw_s.unwrap_or(0.0)
            + w_chamfer * cham_s.unwrap_or(0.0))
            / w_s2_total;

        if let Some(ref ks) = krec_scores {
            let w_k = cfg.krec_weight.clamp(0.0, 1.0);
            s_s2 = (1.0 - w_k) * s_s2 + w_k * ks[i];
        }

        stage2_scores.push(s_s2);
        pool_cps.push(index.codepoint[eidx]);
        pool_books.push(index.book_idx[eidx]);
    }

    // Stage 3: Cross-Edition Multi-Book Consensus (default ON, zero query drift)
    let use_consensus = !cfg.no_consensus && cfg.consensus_weight > 0.0;
    let (final_scores, consensus_boosts): (Vec<f32>, Option<Vec<f32>>) = if use_consensus {
        let (fs, bs) =
            apply_multibook_consensus(&pool_cps, &pool_books, &stage2_scores, cfg.consensus_weight);
        (fs, Some(bs))
    } else {
        (stage2_scores, None)
    };

    let mut pool_hits: Vec<IndexHit> = Vec::with_capacity(order.len());
    for (i, &pos) in order.iter().enumerate() {
        let eidx = active_indices[pos];
        let vidx = raw_scores[pos].1 as usize;
        let pv = &pq.variants[vidx];
        let c_score = cal_scores[pos];
        let hog245_s = if cfg.no_hog245 {
            None
        } else {
            let h_off = eidx * HOG245_U4_BYTES;
            let cand_u4: &[u8; HOG245_U4_BYTES] = index.hog245_u4[h_off..h_off + HOG245_U4_BYTES]
                .try_into()
                .expect("hog245_u4 slice length matches HOG245_U4_BYTES");
            Some(max_dot_u4_shifts_245(
                &pv.hog245_shifts,
                cand_u4,
                index.hog245_scale[eidx],
            ))
        };
        let (fgw_s, cham_s) = stage2_aux[i];
        let krec_s = krec_scores.as_ref().map(|v| v[i]);
        let cons_b = consensus_boosts.as_ref().map(|v| v[i]);
        let fused = final_scores[i];

        let ch = index.char_at(eidx);
        let b_idx = index.book_idx[eidx] as usize;
        let z_idx = index.zip_idx[eidx] as usize;
        let (ref bid, ref bname) = index.books[b_idx];

        pool_hits.push(IndexHit {
            char: ch.to_string(),
            codepoint: format!("U+{:04X}", index.codepoint[eidx]),
            book_id: bid.clone(),
            book_name: bname.clone(),
            zip_path: index.zips[z_idx].clone(),
            member: index.member_str(eidx).to_string(),
            score: (fused * 10000.0).round() / 10000.0,
            z_score: z_scores
                .as_ref()
                .map(|zs| (zs[pos] * 10000.0).round() / 10000.0),
            coarse_score: (c_score * 10000.0).round() / 10000.0,
            hog245_score: hog245_s.map(|v| (v * 10000.0).round() / 10000.0),
            fgw_score: fgw_s.map(|v| (v * 10000.0).round() / 10000.0),
            chamfer_score: cham_s.map(|v| (v * 10000.0).round() / 10000.0),
            consensus_boost: cons_b.map(|v| (v * 10000.0).round() / 10000.0),
            krec_score: krec_s.map(|v| (v * 10000.0).round() / 10000.0),
            aspect: (index.aspect(eidx) * 1000.0).round() / 1000.0,
            mirrored: pv.mirrored,
            angle: pv.angle,
            aliases: Vec::new(),
            mask_hash: index.mask_hash[eidx],
        });
    }

    pool_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.book_id.cmp(&b.book_id))
            .then_with(|| a.member.cmp(&b.member))
    });

    let (deduped_hits, alias_char_lists, duplicates_collapsed) = if cfg.dedup_identical {
        deduplicate_identical_index_hits(pool_hits)
    } else {
        let n = pool_hits.len();
        (pool_hits, vec![Vec::new(); n], 0usize)
    };

    // Compute expected calibration rank (checking Top-M reranked pool first, then full active corpus if outside Top-M)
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

        // Fallback: find best matching target outside Top-M in Stage 1 coarse scan
        let mut best_pos: Option<usize> = None;
        let mut best_s = f32::NEG_INFINITY;
        for (pos, &eidx) in active_indices.iter().enumerate() {
            if chars_equivalent(index.char_at(eidx), target) && cal_scores[pos] > best_s {
                best_s = cal_scores[pos];
                best_pos = Some(pos);
            }
        }
        best_pos.map(|pos| {
            let mut ahead_raw = 0usize;
            let mut ahead_chars: HashSet<u32> = HashSet::new();
            for (p2, &e2) in active_indices.iter().enumerate() {
                if cal_scores[p2] > best_s {
                    ahead_raw += 1;
                    ahead_chars.insert(index.codepoint[e2]);
                }
            }
            let eidx = active_indices[pos];
            let vidx = raw_scores[pos].1 as usize;
            let pv = &pq.variants[vidx];
            let ch = index.char_at(eidx);
            let (ref bid, ref bname) = index.books[index.book_idx[eidx] as usize];
            ExpectedRankInfo {
                char: ch.to_string(),
                codepoint: format!("U+{:04X}", index.codepoint[eidx]),
                rank: ahead_chars.len() + 1,
                raw_rank: ahead_raw + 1,
                distinct_char_rank: ahead_chars.len() + 1,
                score: (best_s * 10000.0).round() / 10000.0,
                z_score: z_scores
                    .as_ref()
                    .map(|zs| (zs[pos] * 10000.0).round() / 10000.0),
                book_id: bid.clone(),
                book_name: bname.clone(),
                mirrored: pv.mirrored,
                angle: pv.angle,
            }
        })
    });

    let selected = if cfg.per_char > 0 {
        select_balanced_per_char_index_hits(deduped_hits, cfg.per_char, cfg.top_k)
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

    QueryIndexResult {
        query: pq.query_path.to_string_lossy().to_string(),
        query_name: pq.query_name.clone(),
        duplicates_collapsed,
        expected_rank,
        matches: selected,
    }
}

/// Query a `.epidx` binary index with one or more glyph images.
pub fn query_epidx_index_batch(
    index_path: &Path,
    query_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_chars: &[Option<char>],
    cfg: &QueryIndexConfig,
) -> Result<IndexBatchQueryReport> {
    let t_total = Instant::now();
    cfg.validate()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }

    let t_load = Instant::now();
    let index = EpidxIndex::load_from_path(index_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_query = Instant::now();
    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };

    // Pre-filter index entries by char_pool and min_book_freq
    let mut pre_indices: Vec<usize> = Vec::with_capacity(index.len());
    for i in 0..index.len() {
        if let Some(pool) = char_pool {
            if !pool.contains(&index.char_at(i)) {
                continue;
            }
        }
        pre_indices.push(i);
    }
    let entries_before_freq_filter = pre_indices.len();

    let (active_indices, headwords_kept): (Vec<usize>, usize) = if cfg.min_book_freq > 1 {
        let mut cp_books: HashMap<u32, HashSet<u16>> = HashMap::new();
        for &i in &pre_indices {
            cp_books
                .entry(index.codepoint[i])
                .or_default()
                .insert(index.book_idx[i]);
        }
        let kept_cps: HashSet<u32> = cp_books
            .into_iter()
            .filter_map(|(cp, bset)| (bset.len() >= cfg.min_book_freq).then_some(cp))
            .collect();
        let hw_kept = kept_cps.len();
        let filtered: Vec<usize> = pre_indices
            .into_iter()
            .filter(|&i| kept_cps.contains(&index.codepoint[i]))
            .collect();
        (filtered, hw_kept)
    } else {
        (pre_indices, 0)
    };

    // Prepare all query variants (angles x optional mirror)
    let total_queries = query_paths.len();
    let mut prepared_queries: Vec<PreparedIndexQuery> = Vec::with_capacity(total_queries);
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
            if let Some((norm_canvas, skel, _)) = prepare_topo_canvas_and_skeleton(&query_mask) {
                let target = resolve_query_sheet_path(mask_base, &qname, total_queries);
                render_mask_skeleton_preview(&qname, &norm_canvas, &skel, &target)?;
            }
        }

        let aspect_mult = if cfg.multi_aspect { 2 } else { 1 };
        let mut variants: Vec<PreparedQueryVariant> =
            Vec::with_capacity(effective_angles.len() * if cfg.mirror { 2 } else { 1 } * aspect_mult);
        let mirror_flags: &[bool] = if cfg.mirror { &[false, true] } else { &[false] };

        for &mirrored in mirror_flags {
            let base_mask = if mirrored {
                query_mask.flip_horizontal()
            } else {
                query_mask.clone()
            };
            for &angle in &effective_angles {
                let rot_mask = if angle.abs() < 1e-4 {
                    base_mask.clone()
                } else {
                    rotate_binary_mask(&base_mask, angle)
                };
                if let Some((canvas, skel, aspect)) = prepare_topo_canvas_and_skeleton(&rot_mask) {
                    let sig =
                        extract_topo_signature_from_prepared(&rot_mask, &canvas, &skel, aspect);
                    let hog245_shifts = if cfg.no_hog245 {
                        [[0.0f32; HOG245_DIM]; 5]
                    } else {
                        extract_hog245_shifts(&skel)
                    };
                    let graph = extract_stroke_graph_from_prepared(&canvas, &skel);
                    let chamfer = ChamferGrid::from_mask(&unpack_skel32_bits(&sig.skel32_bits));
                    variants.push(PreparedQueryVariant {
                        sig,
                        hog245_shifts,
                        graph,
                        chamfer,
                        mirrored,
                        angle,
                        score_scale: 1.0,
                    });
                }
                if cfg.multi_aspect {
                    if let Some((canvas_s, skel_s, aspect_s)) =
                        prepare_topo_canvas_and_skeleton_stretched(&rot_mask)
                    {
                        let sig = extract_topo_signature_from_prepared(
                            &rot_mask, &canvas_s, &skel_s, aspect_s,
                        );
                        let hog245_shifts = if cfg.no_hog245 {
                            [[0.0f32; HOG245_DIM]; 5]
                        } else {
                            extract_hog245_shifts(&skel_s)
                        };
                        let graph = extract_stroke_graph_from_prepared(&canvas_s, &skel_s);
                        let chamfer = ChamferGrid::from_mask(&unpack_skel32_bits(&sig.skel32_bits));
                        variants.push(PreparedQueryVariant {
                            sig,
                            hog245_shifts,
                            graph,
                            chamfer,
                            mirrored,
                            angle,
                            score_scale: MULTI_ASPECT_STRETCH_SCALE,
                        });
                    }
                }
            }
        }

        if variants.is_empty() {
            return Err(anyhow!(
                "query glyph has too few pixels to compute signature: {}",
                qp.display()
            ));
        }

        prepared_queries.push(PreparedIndexQuery {
            query_path: qp.clone(),
            query_name: qname,
            expected: expected_chars.get(q_idx).copied().flatten(),
            variants,
        });
    }

    // Saturate cores optimally: parallelize across queries when batch >= threads, else parallelize inside each query!
    let n_threads = rayon::current_num_threads().max(1);
    let results: Vec<QueryIndexResult> = if total_queries >= n_threads {
        prepared_queries
            .par_iter()
            .map(|pq| execute_single_prepared_query(pq, &index, &active_indices, cfg, false))
            .collect()
    } else {
        prepared_queries
            .iter()
            .map(|pq| execute_single_prepared_query(pq, &index, &active_indices, cfg, true))
            .collect()
    };

    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    Ok(IndexBatchQueryReport {
        engine: "rust".to_string(),
        index: index_path.to_string_lossy().to_string(),
        mirror: cfg.mirror,
        multi_aspect: cfg.multi_aspect,
        dog: cfg.preprocess.dog,
        drop_border_components: cfg.preprocess.drop_border_components,
        angles: effective_angles,
        no_hog245: cfg.no_hog245,
        no_topo: cfg.no_topo,
        no_quad: cfg.no_quad,
        no_fgw: cfg.no_fgw,
        no_chamfer: cfg.no_chamfer,
        no_consensus: cfg.no_consensus,
        qe: cfg.qe,
        krec: cfg.krec,
        partial_ot: cfg.partial_ot,
        rerank_pool: cfg.rerank_pool,
        fgw_weight: cfg.fgw_weight,
        chamfer_weight: cfg.chamfer_weight,
        consensus_weight: cfg.consensus_weight,
        krec_weight: cfg.krec_weight,
        dedup_identical: cfg.dedup_identical,
        zscore_books: cfg.zscore_books,
        min_book_freq: if cfg.min_book_freq > 1 {
            cfg.min_book_freq
        } else {
            0
        },
        entries_before_freq_filter: if cfg.min_book_freq > 1 {
            entries_before_freq_filter
        } else {
            0
        },
        headwords_kept: if cfg.min_book_freq > 1 {
            headwords_kept
        } else {
            0
        },
        per_char: cfg.per_char,
        indexed_entries: index.len(),
        active_entries: active_indices.len(),
        load_ms: (load_ms * 100.0).round() / 100.0,
        query_ms: (query_ms * 100.0).round() / 100.0,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
        results,
    })
}

/// Query a `.epidx` binary index for a single query glyph image.
pub fn query_epidx_index(
    index_path: &Path,
    query_path: &Path,
    char_pool: Option<&HashSet<char>>,
    expected_char: Option<char>,
    cfg: &QueryIndexConfig,
) -> Result<IndexQueryReport> {
    let mut batch = query_epidx_index_batch(
        index_path,
        &[query_path.to_path_buf()],
        char_pool,
        &[expected_char],
        cfg,
    )?;
    let single = batch
        .results
        .pop()
        .ok_or_else(|| anyhow!("internal error: batch index query returned empty results"))?;
    Ok(IndexQueryReport {
        engine: batch.engine,
        index: batch.index,
        query: single.query,
        mirror: batch.mirror,
        multi_aspect: batch.multi_aspect,
        dog: batch.dog,
        drop_border_components: batch.drop_border_components,
        angles: batch.angles,
        no_hog245: batch.no_hog245,
        no_topo: batch.no_topo,
        no_quad: batch.no_quad,
        no_fgw: batch.no_fgw,
        no_chamfer: batch.no_chamfer,
        no_consensus: batch.no_consensus,
        qe: batch.qe,
        krec: batch.krec,
        partial_ot: batch.partial_ot,
        rerank_pool: batch.rerank_pool,
        fgw_weight: batch.fgw_weight,
        chamfer_weight: batch.chamfer_weight,
        consensus_weight: batch.consensus_weight,
        krec_weight: batch.krec_weight,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        min_book_freq: batch.min_book_freq,
        entries_before_freq_filter: batch.entries_before_freq_filter,
        headwords_kept: batch.headwords_kept,
        per_char: batch.per_char,
        duplicates_collapsed: single.duplicates_collapsed,
        indexed_entries: batch.indexed_entries,
        active_entries: batch.active_entries,
        load_ms: batch.load_ms,
        query_ms: batch.query_ms,
        elapsed_ms: batch.elapsed_ms,
        expected_rank: single.expected_rank,
        matches: single.matches,
    })
}

/// Render a visual contact-sheet PNG directly in Rust for `query-index` matches.
pub fn render_index_contact_sheet(
    query_path: &Path,
    hits: &[IndexHit],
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
        format!("EPIGRAPHY-RS EPIDX ({} HITS) [B=ORIG R=MIR]", hits.len())
    } else {
        format!("EPIGRAPHY-RS EPIDX MATCH ({} HITS)", hits.len())
    };
    draw_ascii_text(&mut canvas, pad, 10, &header, COLOR_TEXT, 2);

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

/// Render per-query contact sheets for a `query-index` batch report.
pub fn render_index_contact_sheets(
    report: &IndexBatchQueryReport,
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
        render_index_contact_sheet(Path::new(&qr.query), slice, &target, cols)?;
        written.push(target);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageOutputFormat;
    use std::io::Cursor;
    use tempfile::tempdir;
    use zip::write::FileOptions;
    use zip::ZipWriter;

    fn make_glyph_png(kind: &str) -> Vec<u8> {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([245, 240, 232]));
        let ink = Rgb([20, 20, 20]);
        match kind {
            "window4" => {
                for y in 8..56 {
                    for x in 10..14 {
                        img.put_pixel(x, y, ink);
                    }
                    for x in 50..54 {
                        img.put_pixel(x, y, ink);
                    }
                    for x in 30..34 {
                        img.put_pixel(x, y, ink);
                    }
                }
                for x in 10..54 {
                    for y in 8..12 {
                        img.put_pixel(x, y, ink);
                    }
                    for y in 30..34 {
                        img.put_pixel(x, y, ink);
                    }
                    for y in 52..56 {
                        img.put_pixel(x, y, ink);
                    }
                }
            }
            "cross_x" => {
                for i in 10..54 {
                    for d in 0..4 {
                        img.put_pixel(i + d, i, ink);
                        img.put_pixel(63 - i - d, i, ink);
                    }
                }
            }
            _ => {
                for y in 8..13 {
                    for x in 12..52 {
                        img.put_pixel(x, y, ink);
                    }
                }
                for y in 8..56 {
                    for x in 30..34 {
                        img.put_pixel(x, y, ink);
                    }
                }
                for y in 51..56 {
                    for x in 12..52 {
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
    fn test_epidx_build_load_and_multistage_query_roundtrip() {
        let dir = tempdir().unwrap();
        let zip_path = dir.path().join("TE00001.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+7530/001.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.start_file("TE00001/characters/U+4E42/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x")).unwrap();
            zw.start_file("TE00001/characters/U+5DE5/003.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("i_bar")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("corpus.epidx");
        let brep = build_epidx_index(&[zip_path], &idx_path, &BuildIndexConfig::default()).unwrap();
        assert_eq!(brep.format, "EPIDX003");
        assert_eq!(brep.valid_entries, 3);
        assert!(brep.index_bytes > 0);
        assert!(idx_path.exists());
        assert_eq!(EpidxIndex::fixed_bytes_per_entry(), 973);

        let q_path = dir.path().join("q_window4.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        let qcfg = QueryIndexConfig {
            top_k: 5,
            angles: vec![-8.0, 0.0, 8.0],
            ..Default::default()
        };
        let qrep = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg).unwrap();
        assert_eq!(qrep.indexed_entries, 3);
        assert!(qrep.multi_aspect);
        assert!(!qrep.no_hog245);
        assert!(!qrep.qe);
        assert!(!qrep.krec);
        assert_eq!(qrep.rerank_pool, 500);
        assert!((qrep.fgw_weight - 0.35).abs() < 1e-6);
        assert!((qrep.chamfer_weight - 0.25).abs() < 1e-6);
        assert!((qrep.consensus_weight - 0.02).abs() < 1e-6);
        assert!(!qrep.matches.is_empty());
        assert_eq!(qrep.matches[0].char, "田");
        assert_eq!(qrep.matches[0].codepoint, "U+7530");
        assert!(qrep.matches[0].hog245_score.unwrap() > 0.90);
        assert!(qrep.matches[0].fgw_score.unwrap() > 0.90);
        assert!(qrep.matches[0].chamfer_score.unwrap() > 0.90);
        assert!(qrep.matches[0].consensus_boost.is_some());
        assert!(qrep.matches[0].krec_score.is_none());
        assert_eq!(qrep.expected_rank.as_ref().unwrap().rank, 1);

        // Verify ablation switches cleanly zero out optional stages
        let qcfg_abl = QueryIndexConfig {
            top_k: 5,
            multi_aspect: false,
            no_hog245: true,
            no_topo: true,
            no_quad: true,
            no_fgw: true,
            no_chamfer: true,
            no_consensus: true,
            ..Default::default()
        };
        let qrep_abl = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_abl).unwrap();
        assert!(qrep_abl.no_hog245);
        assert_eq!(qrep_abl.matches[0].char, "田");
        assert!(qrep_abl.matches[0].hog245_score.is_none());
        assert!(qrep_abl.matches[0].fgw_score.is_none());
        assert!(qrep_abl.matches[0].chamfer_score.is_none());
        assert!(qrep_abl.matches[0].consensus_boost.is_none());
        assert!(qrep_abl.matches[0].krec_score.is_none());

        // Verify opt-in --qe and --krec still work for ablation comparisons
        let qcfg_opt = QueryIndexConfig {
            top_k: 5,
            qe: true,
            krec: true,
            ..Default::default()
        };
        let qrep_opt = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_opt).unwrap();
        assert_eq!(qrep_opt.matches[0].char, "田");
        assert!(qrep_opt.matches[0].krec_score.is_some());
    }
}
