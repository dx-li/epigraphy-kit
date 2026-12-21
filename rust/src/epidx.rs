//! Compressed edge-ready binary epigraphy index (`EPIDX004`), parallel `build-index`, and
//! multi-stage training-free `query-index` retrieval engine:
//! - **Stage 1 (Dual-Aspect Coarse):** Contiguous `4-bit` packed pure-skeleton `TopoSignature` scan
//!   (`552 B` coarse descriptors: 124 B `u4` 5-shift-tolerant tight-stretched `245-d` thinned-density
//!   + 4-orient HOG + 448-d letterbox 8-orientation pyramid + 72-d topological invariants + robust
//!   3-of-4 quadrant & 2-of-3 horizontal strip `5×3×3` tight-square sub-parts) across all requested
//!   rotation angles, multi-aspect (`letterbox` + `0.96× stretched`), & optional mirror orientation.
//! - **Stage 2 (Dual-Aspect Structural + Contour):** Zero-extra-byte dual-aspect (letterbox +
//!   tight-stretched) `24`-node `4-bit` Unbalanced Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`)
//!   + exact `32×32` 4-orientation bidirectional Chamfer & elastic `2×2` Quad Chamfer (unpacked from
//!   `128 B` `skel32_bits`, zero JPEG decoding) on Top-$M$.
//! - **Stage 3 (Cross-Edition Consensus):** Zero-drift Cross-Edition Multi-Book Consensus
//!   (default ON) with optional opt-in $\alpha$-QE and $k$-Reciprocal Jaccard for ablation.

use crate::codh::{
    extract_query_mask_from_path_with_preprocess, find_book_id, is_zero_usize, parse_codh_member,
    resolve_codh_book_label, ExpectedRankInfo, ParsedCodhMember,
};
use crate::epinet::{
    embed_query_masks, fuse_unaligned_neural_hits, indices_are_aligned, query_neural_aligned,
    query_neural_index, EpiNetIndex, EpiNetModel, NeuralHeadwordHit, NeuralQueryConfig,
    NeuralSearchContext, DEFAULT_NEURAL_CONSENSUS_WEIGHT, DEFAULT_NEURAL_WEIGHT, EPINET_EMBED_DIM,
};
use crate::features::{
    chamfer_similarity, elastic_quad_chamfer_similarity, format_angle_short, rotate_binary_mask,
    stretch_mask_32x32, tight_quad_chamfer_similarity_grids, ChamferGrid, TightQuadChamfer,
    CHAMFER_SIGMA,
};
use crate::fgw::{
    extract_stroke_graph_from_prepared, skel_mass_guard, usg_fgw_similarity, FgwConfig,
    StrokeGraph, STROKE_GRAPH_BYTES,
};
use crate::preprocess::{
    binarize_glyph, extract_min_rgb, load_image_bytes, load_image_path, tight_bbox,
    BinarizeConfig, BinaryMask, PreprocessConfig,
};
use crate::rerank::{
    alpha_qe_rerank, apply_multibook_consensus_fair, k_reciprocal_jaccard_scores,
    DEFAULT_CONSENSUS_K_REF, DEFAULT_KREC_K1, DEFAULT_KREC_K2, DEFAULT_KREC_TEMP, DEFAULT_QE_ALPHA,
    DEFAULT_QE_K,
};
use crate::sheet::{
    draw_ascii_text, fit_tail_label, paste_tile_card, render_dual_mask_skeleton_preview,
    render_mask_skeleton_preview, render_tri_mask_skeleton_preview, resolve_query_sheet_path,
    COLOR_BG, COLOR_MIRROR_BORDER, COLOR_ORIG_BORDER, COLOR_QUERY_ACCENT, COLOR_QUERY_BORDER,
    COLOR_TEXT,
};
use crate::topo::{
    aspect_compat, dequantize_i4_packed_into, dequantize_u4_packed_into, dot_i4_packed_f32,
    dot_u4_packed_f32, extract_hog245_shifts, extract_topo_signature_from_prepared,
    extract_topo_signature_from_prepared_with_stretched, l2_normalize_in_place,
    max_dot_u4_shifts_245, prepare_topo_canvas_and_skeleton,
    prepare_topo_canvas_and_skeleton_stretched, quantize_topo_signature_i4,
    robust_quad_score_i4_f32, robust_strip_score_i4_f32, unpack_skel32_bits,
    unpack_skel32_bits_into, QuantizedTopoSignatureI4, TopoSignature, HOG245_DIM, HOG245_U4_BYTES,
    PYRAMID_DIM, PYRAMID_I4_BYTES, QUAD_I4_BYTES, QUAD_PARTS, SKEL32_BYTES, SKEL32_SIZE,
    STRIP_I4_BYTES, STRIP_PARTS, TOPO_DIM, TOPO_I4_BYTES,
};
use crate::variants::{canonical_variant_codepoint, chars_equivalent};
use anyhow::{anyhow, Context, Result};
use clap::ValueEnum;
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

/// Binary file magic header for compressed edge-ready `.epidx` version 4.
pub const EPIDX_MAGIC: [u8; 8] = *b"EPIDX004";
const EPIDX_COMP_NONE: u8 = 0;
const EPIDX_COMP_DEFLATE: u8 = 1;
const EPIDX_DEFLATE_LEVEL: u32 = 3;

/// Default reranking pool size $M$ passed from Stage 1 to Stage 2 & Stage 3.
pub const DEFAULT_RERANK_POOL: usize = 500;
/// Default blend weight for Stage 2 `U-SG-FGW` structural similarity.
pub const DEFAULT_FGW_WEIGHT: f32 = 0.32;
/// Default blend weight for Stage 2 rigid 4-orientation bidirectional Chamfer similarity.
pub const DEFAULT_CHAMFER_WEIGHT: f32 = 0.20;
/// Default blend weight for Stage 2 elastic sliding `2×2` quadrant Chamfer similarity.
pub const DEFAULT_ELASTIC_QUAD_WEIGHT: f32 = 0.20;
/// Default weight for Stage 3 Cross-Edition Multi-Book Consensus boost.
pub const DEFAULT_CONSENSUS_WEIGHT: f32 = 0.02;
/// Default blend weight for opt-in `k-Reciprocal` Jaccard similarity (`--krec`).
pub const DEFAULT_KREC_WEIGHT: f32 = 0.20;

#[inline]
fn skel32_popcnt(bits: &[u8; SKEL32_BYTES]) -> u32 {
    bits.iter().map(|b| b.count_ones()).sum()
}

const MULTI_ASPECT_STRETCH_SCALE: f32 = 0.96;
const STAGE2_STRETCH_DISCOUNT: f32 = 0.97;
const COMBINED_MANIFOLD_DIM: usize = PYRAMID_DIM + TOPO_DIM;

thread_local! {
    static SCRATCH_CHAMFER: RefCell<(BinaryMask, BinaryMask, ChamferGrid, TightQuadChamfer)> = RefCell::new((
        BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE),
        BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE),
        ChamferGrid::new(),
        TightQuadChamfer::new(),
    ));
}

/// In-memory structure-of-arrays representation of a `.epidx` (`EPIDX004`) binary glyph index.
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
        // metadata (24 B) + 4-bit coarse descriptors (552 B: pyramid 224 + hog245 124 + topo 36 + quad 96 + strip 72)
        // + scales/masks (42 B) + 32x32 skeleton bitmap (128 B) + 24-node StrokeGraph (283 B) = 1029 B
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

        // Contiguous 4-bit packed descriptor arrays (552 B/entry)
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

    /// Save this index to a deflate-compressed `.epidx` (`EPIDX004`) binary file.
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

    /// Load a `.epidx` (`EPIDX004`) binary index from disk, transparently decompressing deflate payloads.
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
                "invalid .epidx header magic in {} (expected EPIDX004)",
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
        format: "EPIDX004".to_string(),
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

/// Indexed query strategy for `query-index` (`--mode <balanced|quad|strip|ensemble>`).
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexQueryMode {
    /// Full `EPIDX004` dual-aspect global + elastic part pipeline (default).
    #[default]
    Balanced,
    /// Sub-second indexed elastic drop-worst-1 `2×2` quadrant matcher.
    Quad,
    /// Sub-second indexed elastic drop-worst-1 horizontal 3-strip matcher.
    Strip,
    /// In-memory tri-view Reciprocal Rank Fusion (`balanced` + `quad` + `strip`).
    Ensemble,
}

impl IndexQueryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Quad => "quad",
            Self::Strip => "strip",
            Self::Ensemble => "ensemble",
        }
    }
}

/// Configuration and ablation controls for `query-index`.
#[derive(Clone, Debug)]
pub struct QueryIndexConfig {
    /// Indexed retrieval strategy (`balanced`, `quad`, `strip`, or `ensemble`).
    pub mode: IndexQueryMode,
    pub top_k: usize,
    pub max_per_char: usize,
    pub per_char: usize,
    pub min_book_freq: usize,
    /// Merge orthographic/Kangxi/traditional/simplified CJK variant groups into a single canonical
    /// headword for `--min-book-freq`, Stage 3 consensus, `--max-per-char`/`--per-char`, and
    /// `--mode ensemble` grouping while preserving exact source-book citations (default: `false`).
    pub merge_variants: bool,
    pub color_query: bool,
    pub mirror: bool,
    /// Evaluate both letterbox and aspect-stretched (`0.96×`) query variants (default: `true`).
    pub multi_aspect: bool,
    pub angles: Vec<f32>,
    pub dedup_identical: bool,
    pub zscore_books: bool,
    pub save_mask: Option<PathBuf>,
    /// Opt-in dual binarization: extract and union both standard `RAW` and `--dog` query variants.
    pub dual_binarize: bool,
    /// Opt-in tri-regime binarization: extract and union `RAW` + `DoG` + `SOFT` chromatic query variants.
    pub tri_binarize: bool,
    /// Ablation: disable 5-shift-tolerant `245-d` thinned-density + 4-orient HOG channel.
    pub no_hog245: bool,
    /// Ablation: disable 72-d topological invariants.
    pub no_topo: bool,
    /// Ablation: disable elastic quadrant & horizontal strip sub-parts.
    pub no_quad: bool,
    /// Ablation: disable Stage 1 dual-pool (`global ∪ part`) recall union.
    pub no_dual_pool: bool,
    /// Ablation: skip Stage 2 `U-SG-FGW` structural reranking.
    pub no_fgw: bool,
    /// Ablation: skip Stage 2 4-orientation bidirectional Chamfer reranking.
    pub no_chamfer: bool,
    /// Ablation: skip Stage 2 elastic sliding `2×2` quadrant Chamfer reranking.
    pub no_elastic_quad: bool,
    /// Ablation: disable skeleton-complexity (`popcnt`) hubness guard on `U-SG-FGW`.
    pub no_mass_guard: bool,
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
    /// Blending weight in `[0, 1]` for Stage 2 `U-SG-FGW` structural similarity (default: `0.32`).
    pub fgw_weight: f32,
    /// Blending weight in `[0, 1]` for Stage 2 rigid 4-orientation Chamfer similarity (default: `0.20`).
    pub chamfer_weight: f32,
    /// Blending weight in `[0, 1]` for Stage 2 elastic sliding `2×2` quadrant Chamfer similarity (default: `0.20`).
    pub elastic_quad_weight: f32,
    /// Weight in `[0, 1]` for Stage 3 Frequency-Fair Multi-Book Consensus boost (default: `0.02`).
    pub consensus_weight: f32,
    /// Empirical-Bayes reference book count `k_ref` for frequency-fair multi-book consensus (default: `8.0`).
    pub consensus_k_ref: f32,
    /// Blending weight in `[0, 1]` for opt-in `k-Reciprocal` Jaccard similarity (default: `0.20`).
    pub krec_weight: f32,
    /// Optional EpiNet `.safetensors` model path(s) for hybrid or pure-neural retrieval (1 pair = single model; 2 pairs = 2-model diversity ensemble).
    pub neural_models: Vec<PathBuf>,
    /// Optional `.epin` (`EPIN0001`) sidecar index path(s), paired 1:1 with `neural_models`.
    pub neural_indices: Vec<PathBuf>,
    /// Per-query z-score fusion weight in `[0.0, 1.0]` for EpiNet vs `EPIDX004` (default: `0.78`).
    pub neural_weight: f32,
    /// Skip `EPIDX004` Stage 1/2 completely and run pure neural search (~5 ms/query).
    pub neural_only: bool,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for QueryIndexConfig {
    fn default() -> Self {
        Self {
            mode: IndexQueryMode::Balanced,
            top_k: 50,
            max_per_char: 2,
            per_char: 0,
            min_book_freq: 0,
            merge_variants: false,
            color_query: false,
            mirror: false,
            multi_aspect: true,
            angles: vec![-8.0, 0.0, 8.0],
            dedup_identical: true,
            zscore_books: false,
            save_mask: None,
            dual_binarize: false,
            tri_binarize: false,
            no_hog245: false,
            no_topo: false,
            no_quad: false,
            no_dual_pool: false,
            no_fgw: false,
            no_chamfer: false,
            no_elastic_quad: false,
            no_mass_guard: false,
            no_consensus: false,
            qe: false,
            krec: false,
            partial_ot: false,
            rerank_pool: DEFAULT_RERANK_POOL,
            fgw_weight: DEFAULT_FGW_WEIGHT,
            chamfer_weight: DEFAULT_CHAMFER_WEIGHT,
            elastic_quad_weight: DEFAULT_ELASTIC_QUAD_WEIGHT,
            consensus_weight: DEFAULT_CONSENSUS_WEIGHT,
            consensus_k_ref: DEFAULT_CONSENSUS_K_REF,
            krec_weight: DEFAULT_KREC_WEIGHT,
            neural_models: Vec::new(),
            neural_indices: Vec::new(),
            neural_weight: DEFAULT_NEURAL_WEIGHT,
            neural_only: false,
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
        if !self.elastic_quad_weight.is_finite()
            || !(0.0..=1.0).contains(&self.elastic_quad_weight)
        {
            return Err(anyhow!(
                "--elastic-quad-weight must be finite and in [0.0, 1.0], got {}",
                self.elastic_quad_weight
            ));
        }
        if !self.consensus_weight.is_finite() || !(0.0..=1.0).contains(&self.consensus_weight) {
            return Err(anyhow!(
                "--consensus-weight must be finite and in [0.0, 1.0], got {}",
                self.consensus_weight
            ));
        }
        if !self.consensus_k_ref.is_finite() || self.consensus_k_ref <= 0.0 {
            return Err(anyhow!(
                "--consensus-k-ref must be finite and > 0.0, got {}",
                self.consensus_k_ref
            ));
        }
        if !self.krec_weight.is_finite() || !(0.0..=1.0).contains(&self.krec_weight) {
            return Err(anyhow!(
                "--krec-weight must be finite and in [0.0, 1.0], got {}",
                self.krec_weight
            ));
        }
        if self.neural_models.len() != self.neural_indices.len() {
            return Err(anyhow!(
                "--neural-model ({}) and --neural-index ({}) must be provided in 1:1 pairs",
                self.neural_models.len(),
                self.neural_indices.len()
            ));
        }
        if !self.neural_weight.is_finite() || !(0.0..=1.0).contains(&self.neural_weight) {
            return Err(anyhow!(
                "--neural-weight must be finite and in [0.0, 1.0], got {}",
                self.neural_weight
            ));
        }
        if self.neural_only && self.neural_models.is_empty() {
            return Err(anyhow!(
                "--neural-only requires at least one --neural-model and --neural-index pair"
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
    pub elastic_quad_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consensus_boost: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub krec_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neural_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binarize_mode: Option<String>,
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
    #[serde(default)]
    pub mode: IndexQueryMode,
    pub mirror: bool,
    pub multi_aspect: bool,
    pub dog: bool,
    pub dual_binarize: bool,
    #[serde(default)]
    pub soft_binarize: bool,
    #[serde(default)]
    pub tri_binarize: bool,
    #[serde(default)]
    pub close_radius: usize,
    pub drop_border_components: bool,
    pub angles: Vec<f32>,
    pub no_hog245: bool,
    pub no_topo: bool,
    pub no_quad: bool,
    pub no_dual_pool: bool,
    pub no_fgw: bool,
    pub no_chamfer: bool,
    pub no_elastic_quad: bool,
    pub no_mass_guard: bool,
    pub no_consensus: bool,
    pub qe: bool,
    pub krec: bool,
    pub partial_ot: bool,
    pub rerank_pool: usize,
    pub fgw_weight: f32,
    pub chamfer_weight: f32,
    pub elastic_quad_weight: f32,
    pub consensus_weight: f32,
    pub krec_weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neural_weight: Option<f32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub neural_only: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub neural_models: Vec<String>,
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
    pub merge_variants: bool,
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
    #[serde(default)]
    pub mode: IndexQueryMode,
    pub mirror: bool,
    pub multi_aspect: bool,
    pub dog: bool,
    pub dual_binarize: bool,
    #[serde(default)]
    pub soft_binarize: bool,
    #[serde(default)]
    pub tri_binarize: bool,
    #[serde(default)]
    pub close_radius: usize,
    pub drop_border_components: bool,
    pub angles: Vec<f32>,
    pub no_hog245: bool,
    pub no_topo: bool,
    pub no_quad: bool,
    pub no_dual_pool: bool,
    pub no_fgw: bool,
    pub no_chamfer: bool,
    pub no_elastic_quad: bool,
    pub no_mass_guard: bool,
    pub no_consensus: bool,
    pub qe: bool,
    pub krec: bool,
    pub partial_ot: bool,
    pub rerank_pool: usize,
    pub fgw_weight: f32,
    pub chamfer_weight: f32,
    pub elastic_quad_weight: f32,
    pub consensus_weight: f32,
    pub krec_weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neural_weight: Option<f32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub neural_only: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub neural_models: Vec<String>,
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
    pub merge_variants: bool,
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
    graph_stretched: StrokeGraph,
    chamfer: ChamferGrid,
    chamfer_stretched: ChamferGrid,
    tight_quad: TightQuadChamfer,
    skel32_mass: u32,
    binarize_mode: &'static str,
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
) -> (f32, f32) {
    let qv = &pv.sig;
    let c_asp = index.aspect(idx);
    let q_asp = qv.aspect.max(0.05);
    let a_compat = aspect_compat(q_asp, c_asp);

    let (w_hog245, s_hog245) = if no_hog245 {
        (0.0f32, 0.0f32)
    } else {
        let h_off = idx * HOG245_U4_BYTES;
        let cand_u4: &[u8; HOG245_U4_BYTES] = index.hog245_u4[h_off..h_off + HOG245_U4_BYTES]
            .try_into()
            .expect("hog245_u4 slice length matches HOG245_U4_BYTES");
        let s_raw = max_dot_u4_shifts_245(&pv.hog245_shifts, cand_u4, index.hog245_scale[idx]);
        let s = if s_raw > 0.0 { s_raw * a_compat } else { s_raw };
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
        (0.14f32, s)
    };

    let (w_quad, s_quad, w_strip, s_strip) = if no_quad {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    } else {
        let q_off = idx * QUAD_I4_BYTES;
        let sq_raw = robust_quad_score_i4_f32(
            &qv.quad,
            qv.quad_mask,
            &index.quad_q[q_off..q_off + QUAD_I4_BYTES],
            &index.quad_scales[idx],
            index.quad_mask[idx],
        );
        let sq = if sq_raw > 0.0 {
            sq_raw * a_compat
        } else {
            sq_raw
        };
        let st_off = idx * STRIP_I4_BYTES;
        let ss_raw = robust_strip_score_i4_f32(
            &qv.strip,
            qv.strip_mask,
            &index.strip_q[st_off..st_off + STRIP_I4_BYTES],
            &index.strip_scales[idx],
            index.strip_mask[idx],
        );
        let ss = if ss_raw > 0.0 {
            ss_raw * a_compat
        } else {
            ss_raw
        };
        (0.12f32, sq, 0.08f32, ss)
    };

    let w_pyr = 0.22f32;
    let w_sum = w_hog245 + w_pyr + w_topo + w_quad + w_strip;
    let raw = (w_hog245 * s_hog245
        + w_pyr * s_pyr
        + w_topo * s_topo
        + w_quad * s_quad
        + w_strip * s_strip)
        / w_sum;

    let asp_ratio = (q_asp / c_asp).max(c_asp / q_asp);
    let asp_pen = if asp_ratio > 2.05 {
        ((asp_ratio - 2.05) * 0.05).min(0.15)
    } else {
        0.0
    };

    let s = raw - asp_pen;
    let global_score = if s > 0.0 { s * pv.score_scale } else { s };

    // Pure elastic 3x3 density+orient tight-square part + topology recall score
    let part_score = if no_quad {
        0.0
    } else {
        let p_norm = if no_topo {
            (0.50 * s_quad + 0.30 * s_strip) / 0.80
        } else {
            0.50 * s_quad + 0.30 * s_strip + 0.20 * s_topo
        };
        if p_norm > 0.0 {
            p_norm * pv.score_scale
        } else {
            p_norm
        }
    };

    (global_score, part_score)
}

/// Empirical-Bayes shrinkage pseudo-count for per-book z-score calibration.
/// Small books (`n << 50`) smoothly shrink toward the global `(mean, var)` instead of
/// hitting a hard cutoff at `n = 30` with unstable estimates.
const BOOK_ZSCORE_SHRINK_PRIOR: f64 = 50.0;

/// Calibrate per-book score distributions via empirical-Bayes shrunk z-score, returning
/// `(calibrated_scores, z_scores)`.
fn zscore_by_book(
    active_indices: &[usize],
    raw_vals: &[f32],
    index: &EpidxIndex,
) -> (Vec<f32>, Vec<f32>) {
    let n_active = active_indices.len();
    let n_books = index.books.len();
    let mut b_cnt = vec![0usize; n_books];
    let mut b_sum = vec![0.0f64; n_books];
    let mut b_sq = vec![0.0f64; n_books];
    let mut g_sum = 0.0f64;
    let mut g_sq = 0.0f64;

    for (&eidx, &s) in active_indices.iter().zip(raw_vals.iter()) {
        let sf = s as f64;
        g_sum += sf;
        g_sq += sf * sf;
        let b = index.book_idx[eidx] as usize;
        b_cnt[b] += 1;
        b_sum[b] += sf;
        b_sq[b] += sf * sf;
    }
    let g_mean = g_sum / n_active.max(1) as f64;
    let g_var = ((g_sq / n_active.max(1) as f64) - g_mean * g_mean).max(0.0);
    let g_std = g_var.sqrt().max(1e-6);

    let mut b_params: Vec<(f64, f64)> = Vec::with_capacity(n_books);
    for b in 0..n_books {
        let cnt = b_cnt[b] as f64;
        if cnt > 0.0 {
            let b_mean = b_sum[b] / cnt;
            let b_var = ((b_sq[b] / cnt) - b_mean * b_mean).max(0.0);
            let w = cnt / (cnt + BOOK_ZSCORE_SHRINK_PRIOR);
            let shrunk_mean = w * b_mean + (1.0 - w) * g_mean;
            let shrunk_var = w * b_var + (1.0 - w) * g_var;
            let shrunk_std = shrunk_var.sqrt().max(1e-6);
            b_params.push((shrunk_mean, shrunk_std));
        } else {
            b_params.push((g_mean, g_std));
        }
    }

    let mut zs = Vec::with_capacity(n_active);
    let mut cals = Vec::with_capacity(n_active);
    for (&eidx, &s) in active_indices.iter().zip(raw_vals.iter()) {
        let (bm, bsd) = b_params[index.book_idx[eidx] as usize];
        let z = ((s as f64 - bm) / bsd) as f32;
        zs.push(z);
        cals.push((g_mean + z as f64 * g_std) as f32);
    }
    (cals, zs)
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

#[inline]
fn headword_group_cp(cp: u32, merge_variants: bool) -> u32 {
    if merge_variants {
        canonical_variant_codepoint(cp)
    } else {
        cp
    }
}

#[inline]
fn hit_group_key(hit: &IndexHit, merge_variants: bool) -> u32 {
    if let Some(ch) = hit.char.chars().next() {
        headword_group_cp(ch as u32, merge_variants)
    } else {
        u32::from_str_radix(hit.codepoint.trim_start_matches("U+"), 16)
            .map(|cp| headword_group_cp(cp, merge_variants))
            .unwrap_or(0)
    }
}

fn select_balanced_per_char_index_hits(
    hits: Vec<IndexHit>,
    per_char: usize,
    top_k: usize,
    merge_variants: bool,
) -> Vec<IndexHit> {
    if per_char == 0 || hits.is_empty() {
        return if top_k > 0 {
            hits.into_iter().take(top_k).collect()
        } else {
            hits
        };
    }

    let mut char_order: Vec<u32> = Vec::new();
    let mut groups: HashMap<u32, Vec<IndexHit>> = HashMap::new();
    for hit in hits {
        let key = hit_group_key(&hit, merge_variants);
        if let Some(bucket) = groups.get_mut(&key) {
            if bucket.len() < per_char {
                bucket.push(hit);
            }
        } else {
            char_order.push(key);
            let mut bucket = Vec::with_capacity(per_char);
            bucket.push(hit);
            groups.insert(key, bucket);
        }
    }

    let total_est = char_order.len().saturating_mul(per_char);
    let cap = if top_k > 0 { top_k.min(total_est) } else { total_est };
    let mut out = Vec::with_capacity(cap);
    for key in char_order {
        if let Some(bucket) = groups.remove(&key) {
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

struct SingleViewOutput {
    deduped_hits: Vec<IndexHit>,
    alias_char_lists: Vec<Vec<char>>,
    duplicates_collapsed: usize,
    expected_rank: Option<ExpectedRankInfo>,
}

const ENSEMBLE_VIEWS: [(IndexQueryMode, f32); 3] = [
    (IndexQueryMode::Balanced, 1.0),
    (IndexQueryMode::Quad, 0.85),
    (IndexQueryMode::Strip, 0.65),
];
const ENSEMBLE_RRF_K: f32 = 12.0;
const ENSEMBLE_VIEW_MIN_TOP: usize = 200;
const ENSEMBLE_STANDOUT_MAX_RANK: usize = 20;
const ENSEMBLE_STANDOUT_SCALE: f32 = 0.52;
const ENSEMBLE_STANDOUT_BLEND: f32 = 0.15;

/// Fuse normalized multi-view RRF score with a smooth top-K single-view standout floor so a
/// specialist hit ranked in Top-20 of one view (e.g., `quad` or `strip`) is not buried by generic
/// `#30–#50` 3-view noise, while unanimous `#1` hits still normalize cleanly to `1.00`.
#[inline]
fn compute_ensemble_fused_score(rrf_sum: f32, max_rrf: f32, best_rank: usize) -> f32 {
    if max_rrf <= 0.0 {
        return 0.0;
    }
    let rrf_norm = (rrf_sum / max_rrf).clamp(0.0, 1.0);
    let standout = if best_rank > 0 && best_rank <= ENSEMBLE_STANDOUT_MAX_RANK {
        ENSEMBLE_STANDOUT_SCALE * ((ENSEMBLE_RRF_K + 1.0) / (ENSEMBLE_RRF_K + best_rank as f32))
    } else {
        0.0
    };
    let max_fused = 1.0 + ENSEMBLE_STANDOUT_BLEND * ENSEMBLE_STANDOUT_SCALE;
    let fused = rrf_norm.max(standout) + ENSEMBLE_STANDOUT_BLEND * rrf_norm.min(standout);
    (fused / max_fused).clamp(0.0, 1.0)
}

fn select_final_index_hits(deduped_hits: Vec<IndexHit>, cfg: &QueryIndexConfig) -> Vec<IndexHit> {
    if cfg.per_char > 0 {
        select_balanced_per_char_index_hits(
            deduped_hits,
            cfg.per_char,
            cfg.top_k,
            cfg.merge_variants,
        )
    } else {
        let cap = if cfg.top_k > 0 {
            cfg.top_k.min(deduped_hits.len())
        } else {
            deduped_hits.len()
        };
        let mut out = Vec::with_capacity(cap);
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for hit in deduped_hits {
            if cfg.max_per_char > 0 {
                let key = hit_group_key(&hit, cfg.merge_variants);
                let cnt = counts.entry(key).or_insert(0);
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
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_single_view_pool(
    pq: &PreparedIndexQuery,
    index: &EpidxIndex,
    active_indices: &[usize],
    total_books_by_cp: &HashMap<u32, usize>,
    cfg: &QueryIndexConfig,
    view_mode: IndexQueryMode,
    min_pool_m: usize,
    parallel_inner: bool,
) -> SingleViewOutput {
    debug_assert_ne!(view_mode, IndexQueryMode::Ensemble);
    let n_active = active_indices.len();

    // Stage 1: Linear coarse scan across all active entries according to view_mode
    let score_one = |&entry_idx: &usize| -> (f32, u16, f32) {
        let mut best_g = f32::NEG_INFINITY;
        let mut best_v = 0u16;
        let mut best_p = f32::NEG_INFINITY;
        for (vi, pv) in pq.variants.iter().enumerate() {
            let (g, p) = match view_mode {
                IndexQueryMode::Balanced | IndexQueryMode::Ensemble => score_coarse_entry(
                    pv,
                    index,
                    entry_idx,
                    cfg.no_hog245,
                    cfg.no_topo,
                    cfg.no_quad,
                ),
                IndexQueryMode::Quad => {
                    let c_asp = index.aspect(entry_idx);
                    let q_asp = pv.sig.aspect.max(0.05);
                    let a_compat = aspect_compat(q_asp, c_asp);
                    let q_off = entry_idx * QUAD_I4_BYTES;
                    let sq_raw = robust_quad_score_i4_f32(
                        &pv.sig.quad,
                        pv.sig.quad_mask,
                        &index.quad_q[q_off..q_off + QUAD_I4_BYTES],
                        &index.quad_scales[entry_idx],
                        index.quad_mask[entry_idx],
                    );
                    let sq = if sq_raw > 0.0 {
                        sq_raw * a_compat * pv.score_scale
                    } else {
                        sq_raw
                    };
                    (sq, sq)
                }
                IndexQueryMode::Strip => {
                    let c_asp = index.aspect(entry_idx);
                    let q_asp = pv.sig.aspect.max(0.05);
                    let a_compat = aspect_compat(q_asp, c_asp);
                    let st_off = entry_idx * STRIP_I4_BYTES;
                    let ss_raw = robust_strip_score_i4_f32(
                        &pv.sig.strip,
                        pv.sig.strip_mask,
                        &index.strip_q[st_off..st_off + STRIP_I4_BYTES],
                        &index.strip_scales[entry_idx],
                        index.strip_mask[entry_idx],
                    );
                    let ss = if ss_raw > 0.0 {
                        ss_raw * a_compat * pv.score_scale
                    } else {
                        ss_raw
                    };
                    (ss, ss)
                }
            };
            if g > best_g {
                best_g = g;
                best_v = vi as u16;
            }
            if p > best_p {
                best_p = p;
            }
        }
        (best_g, best_v, best_p)
    };

    let raw_scores: Vec<(f32, u16, f32)> = if parallel_inner {
        active_indices.par_iter().map(score_one).collect()
    } else {
        active_indices.iter().map(score_one).collect()
    };

    // Optional per-book z-score calibration across all active entries
    let raw_global: Vec<f32> = raw_scores.iter().map(|&(g, _, _)| g).collect();
    let (cal_scores, z_scores): (Vec<f32>, Option<Vec<f32>>) = if cfg.zscore_books {
        let (cals, zs) = zscore_by_book(active_indices, &raw_global, index);
        (cals, Some(zs))
    } else {
        (raw_global, None)
    };

    // Dual-Pool Stage-1 Recall Union (Balanced mode only): Top-ceil(0.65*M) global UNION Top-ceil(0.45*M) part+topo
    let use_dual_pool = view_mode == IndexQueryMode::Balanced && !cfg.no_dual_pool && !cfg.no_quad;
    let pool_m = cfg.rerank_pool.max(min_pool_m).max(1).min(n_active);
    let mut order: Vec<usize> = if pool_m < n_active {
        if use_dual_pool {
            let raw_part: Vec<f32> = raw_scores.iter().map(|&(_, _, p)| p).collect();
            let cal_part: Vec<f32> = if cfg.zscore_books {
                zscore_by_book(active_indices, &raw_part, index).0
            } else {
                raw_part
            };
            let global_m = ((0.65f64 * pool_m as f64).ceil() as usize)
                .max(1)
                .min(n_active);
            let part_m = ((0.45f64 * pool_m as f64).ceil() as usize)
                .max(1)
                .min(n_active);

            let mut g_order: Vec<usize> = (0..n_active).collect();
            if global_m < n_active {
                g_order.select_nth_unstable_by(global_m, |&a, &b| {
                    cal_scores[b]
                        .total_cmp(&cal_scores[a])
                        .then_with(|| active_indices[a].cmp(&active_indices[b]))
                });
                g_order.truncate(global_m);
            }

            let mut p_order: Vec<usize> = (0..n_active).collect();
            if part_m < n_active {
                p_order.select_nth_unstable_by(part_m, |&a, &b| {
                    cal_part[b]
                        .total_cmp(&cal_part[a])
                        .then_with(|| active_indices[a].cmp(&active_indices[b]))
                });
                p_order.truncate(part_m);
            }

            let mut seen: HashSet<usize> = HashSet::with_capacity(global_m + part_m);
            let mut merged: Vec<usize> = Vec::with_capacity(global_m + part_m);
            for pos in g_order {
                if seen.insert(pos) {
                    merged.push(pos);
                }
            }
            for pos in p_order {
                if seen.insert(pos) {
                    merged.push(pos);
                }
            }
            merged
        } else {
            let mut ord: Vec<usize> = (0..n_active).collect();
            ord.select_nth_unstable_by(pool_m, |&a, &b| {
                cal_scores[b]
                    .total_cmp(&cal_scores[a])
                    .then_with(|| active_indices[a].cmp(&active_indices[b]))
            });
            ord.truncate(pool_m);
            ord
        }
    } else {
        (0..n_active).collect()
    };
    order.sort_by(|&a, &b| {
        cal_scores[b]
            .total_cmp(&cal_scores[a])
            .then_with(|| active_indices[a].cmp(&active_indices[b]))
    });

    // Stage 2: Mode-aware Structural (U-SG-FGW) + Contour (rigid + elastic/tight quad Chamfer)
    let is_part_mode = matches!(view_mode, IndexQueryMode::Quad | IndexQueryMode::Strip);
    let use_fgw = if is_part_mode {
        !cfg.no_fgw
    } else {
        !cfg.no_fgw && cfg.fgw_weight > 0.0
    };
    let use_chamfer = !is_part_mode && !cfg.no_chamfer && cfg.chamfer_weight > 0.0;
    let use_equad = if is_part_mode {
        !cfg.no_elastic_quad
    } else {
        !cfg.no_elastic_quad && cfg.elastic_quad_weight > 0.0
    };
    let apply_mass_guard = !cfg.no_mass_guard && !cfg.partial_ot;
    let fgw_cfg = if is_part_mode {
        FgwConfig {
            tau: 0.20,
            partial_query: cfg.partial_ot,
            ..Default::default()
        }
    } else {
        FgwConfig {
            partial_query: cfg.partial_ot,
            ..Default::default()
        }
    };
    let stage2_aux: Vec<(Option<f32>, Option<f32>, Option<f32>)> =
        if use_fgw || use_chamfer || use_equad {
            let compute_stage2 = |&pos: &usize| -> (Option<f32>, Option<f32>, Option<f32>) {
                let eidx = active_indices[pos];
                let vidx = raw_scores[pos].1 as usize;
                let pv = &pq.variants[vidx];
                let q_asp = pv.sig.aspect.max(0.05);
                let c_asp = index.aspect(eidx);
                let a_compat = aspect_compat(q_asp, c_asp);
                let stretch_scale = STAGE2_STRETCH_DISCOUNT * a_compat;
                let c_mass = if apply_mass_guard && (use_fgw || (!is_part_mode && use_equad)) {
                    skel32_popcnt(&index.skel32_bits[eidx])
                } else {
                    0
                };

                let (s_chamfer, s_equad, stretch_chm_better) = if use_chamfer || use_equad {
                    SCRATCH_CHAMFER.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let (
                            ref mut mask32_lb,
                            ref mut mask32_st,
                            ref mut grid,
                            ref mut tight_quad_buf,
                        ) = *guard;
                        unpack_skel32_bits_into(&index.skel32_bits[eidx], mask32_lb);
                        if is_part_mode {
                            stretch_mask_32x32(mask32_lb, mask32_st);
                            tight_quad_buf.build_from_stretched_mask(mask32_st);
                            let s_tq = tight_quad_chamfer_similarity_grids(
                                &pv.tight_quad,
                                tight_quad_buf,
                            );
                            (None, Some(s_tq), false)
                        } else {
                            grid.build_from_mask(mask32_lb);
                            let sc_lb = if use_chamfer {
                                chamfer_similarity(&pv.chamfer, grid, CHAMFER_SIGMA)
                            } else {
                                0.0
                            };
                            let se_lb = if use_equad {
                                elastic_quad_chamfer_similarity(&pv.chamfer, grid, CHAMFER_SIGMA)
                            } else {
                                0.0
                            };

                            stretch_mask_32x32(mask32_lb, mask32_st);
                            grid.build_from_mask(mask32_st);
                            let sc_st = if use_chamfer {
                                chamfer_similarity(&pv.chamfer_stretched, grid, CHAMFER_SIGMA)
                                    * stretch_scale
                            } else {
                                0.0
                            };
                            let se_st = if use_equad {
                                elastic_quad_chamfer_similarity(
                                    &pv.chamfer_stretched,
                                    grid,
                                    CHAMFER_SIGMA,
                                ) * stretch_scale
                            } else {
                                0.0
                            };

                            let sc = if use_chamfer {
                                Some(sc_lb.max(sc_st))
                            } else {
                                None
                            };
                            let se = if use_equad {
                                let se_slide = se_lb.max(se_st);
                                tight_quad_buf.build_from_stretched_mask(mask32_st);
                                let mut s_tq = tight_quad_chamfer_similarity_grids(
                                    &pv.tight_quad,
                                    tight_quad_buf,
                                ) * a_compat;
                                if apply_mass_guard {
                                    s_tq *= skel_mass_guard(pv.skel32_mass, c_mass);
                                }
                                Some(0.5 * se_slide + 0.5 * s_tq)
                            } else {
                                None
                            };
                            let better = (use_chamfer && sc_st > sc_lb)
                                || (!use_chamfer && use_equad && se_st > se_lb);
                            (sc, se, better)
                        }
                    })
                } else {
                    (None, None, false)
                };

                let s_fgw = if use_fgw {
                    let s_fgw_lb = usg_fgw_similarity(&pv.graph, &index.graphs[eidx], &fgw_cfg);
                    let log_asp_diff = (q_asp / c_asp).ln().abs();
                    let raw_fgw = if is_part_mode || log_asp_diff > 0.22 || stretch_chm_better {
                        let c_graph_st = index.graphs[eidx].tight_stretch();
                        let s_fgw_st = usg_fgw_similarity(&pv.graph_stretched, &c_graph_st, &fgw_cfg)
                            * stretch_scale;
                        s_fgw_lb.max(s_fgw_st)
                    } else {
                        s_fgw_lb
                    };
                    let guarded = if apply_mass_guard {
                        let mg = skel_mass_guard(pv.skel32_mass, c_mass);
                        raw_fgw * if is_part_mode { mg.sqrt() } else { mg }
                    } else {
                        raw_fgw
                    };
                    Some(guarded)
                } else {
                    None
                };

                (s_fgw, s_chamfer, s_equad)
            };
            if parallel_inner {
                order.par_iter().map(compute_stage2).collect()
            } else {
                order.iter().map(compute_stage2).collect()
            }
        } else {
            vec![(None, None, None); order.len()]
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

    // Fuse Stage 2 scores cleanly according to --mode:
    // - Balanced: w_c = (1 - w_fgw - w_chamfer - w_equad).max(0.15)
    // - Quad:     0.35 * s_quad_robust + 0.45 * s_tight_quad + 0.20 * s_fgw
    // - Strip:    0.40 * s_strip_robust + 0.35 * s_tight_quad + 0.25 * s_fgw
    let (w_c, w_fgw, w_chamfer, w_equad) = match view_mode {
        IndexQueryMode::Balanced | IndexQueryMode::Ensemble => {
            let wf = if use_fgw {
                cfg.fgw_weight.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let wc_ch = if use_chamfer {
                cfg.chamfer_weight.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let we = if use_equad {
                cfg.elastic_quad_weight.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let w_coarse = (1.0 - wf - wc_ch - we).max(0.15);
            (w_coarse, wf, wc_ch, we)
        }
        IndexQueryMode::Quad => (
            0.35f32,
            if use_fgw { 0.20f32 } else { 0.0 },
            0.0f32,
            if use_equad { 0.45f32 } else { 0.0 },
        ),
        IndexQueryMode::Strip => (
            0.40f32,
            if use_fgw { 0.25f32 } else { 0.0 },
            0.0f32,
            if use_equad { 0.35f32 } else { 0.0 },
        ),
    };
    let w_s2_total = w_c + w_fgw + w_chamfer + w_equad;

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
        let (fgw_s, cham_s, equad_s) = stage2_aux[i];
        let mut s_s2 = (w_c * base_coarse
            + w_fgw * fgw_s.unwrap_or(0.0)
            + w_chamfer * cham_s.unwrap_or(0.0)
            + w_equad * equad_s.unwrap_or(0.0))
            / w_s2_total;

        if let Some(ref ks) = krec_scores {
            let w_k = cfg.krec_weight.clamp(0.0, 1.0);
            s_s2 = (1.0 - w_k) * s_s2 + w_k * ks[i];
        }

        stage2_scores.push(s_s2);
        pool_cps.push(headword_group_cp(index.codepoint[eidx], cfg.merge_variants));
        pool_books.push(index.book_idx[eidx]);
    }

    // Stage 3: Frequency-Fair Empirical-Bayes Multi-Book Consensus (default ON, zero query drift)
    let use_consensus = !cfg.no_consensus && cfg.consensus_weight > 0.0;
    let (final_scores, consensus_boosts): (Vec<f32>, Option<Vec<f32>>) = if use_consensus {
        let (fs, bs) = apply_multibook_consensus_fair(
            &pool_cps,
            &pool_books,
            &stage2_scores,
            total_books_by_cp,
            cfg.consensus_weight,
            cfg.consensus_k_ref,
        );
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
            let s_raw = max_dot_u4_shifts_245(
                &pv.hog245_shifts,
                cand_u4,
                index.hog245_scale[eidx],
            );
            let a_compat = aspect_compat(pv.sig.aspect, index.aspect(eidx));
            Some(if s_raw > 0.0 { s_raw * a_compat } else { s_raw })
        };
        let (fgw_s, cham_s, equad_s) = stage2_aux[i];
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
            elastic_quad_score: equad_s.map(|v| (v * 10000.0).round() / 10000.0),
            consensus_boost: cons_b.map(|v| (v * 10000.0).round() / 10000.0),
            krec_score: krec_s.map(|v| (v * 10000.0).round() / 10000.0),
            neural_score: None,
            binarize_mode: Some(pv.binarize_mode.to_string()),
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
        let mut seen_distinct: HashSet<u32> = HashSet::new();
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
            seen_distinct.insert(hit_group_key(h, cfg.merge_variants));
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
                    ahead_chars.insert(headword_group_cp(index.codepoint[e2], cfg.merge_variants));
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

    SingleViewOutput {
        deduped_hits,
        alias_char_lists,
        duplicates_collapsed,
        expected_rank,
    }
}

fn execute_ensemble_query(
    pq: &PreparedIndexQuery,
    index: &EpidxIndex,
    active_indices: &[usize],
    total_books_by_cp: &HashMap<u32, usize>,
    cfg: &QueryIndexConfig,
    parallel_inner: bool,
) -> QueryIndexResult {
    struct EnsembleEntry {
        hit: IndexHit,
        alias_chars: Vec<char>,
        best_weighted_score: f32,
        entry_rrf: f32,
    }

    struct EnsembleHeadword {
        rrf_sum: f32,
        best_rank: usize,
        best_view_score: f32,
        entries: HashMap<(String, String), EnsembleEntry>,
    }

    let view_top = if cfg.top_k == 0 {
        ENSEMBLE_VIEW_MIN_TOP.max(cfg.rerank_pool)
    } else {
        ENSEMBLE_VIEW_MIN_TOP.max(cfg.top_k)
    };

    let mut view_outputs: Vec<(f32, SingleViewOutput)> = Vec::with_capacity(ENSEMBLE_VIEWS.len());
    for &(vmode, weight) in &ENSEMBLE_VIEWS {
        let out = execute_single_view_pool(
            pq,
            index,
            active_indices,
            total_books_by_cp,
            cfg,
            vmode,
            view_top,
            parallel_inner,
        );
        view_outputs.push((weight, out));
    }

    let balanced_collapsed = view_outputs
        .first()
        .map(|(_, o)| o.duplicates_collapsed)
        .unwrap_or(0);
    let balanced_fallback_expected = view_outputs
        .first()
        .and_then(|(_, o)| o.expected_rank.clone());

    let weight_sum: f32 = ENSEMBLE_VIEWS.iter().map(|&(_, w)| w).sum();
    let max_rrf = weight_sum / (ENSEMBLE_RRF_K + 1.0);

    let mut headwords: HashMap<u32, EnsembleHeadword> = HashMap::new();

    for (weight, vout) in view_outputs {
        let mut hw_rank_in_view: HashMap<u32, usize> = HashMap::new();
        for (hit_idx, (hit, achars)) in vout
            .deduped_hits
            .into_iter()
            .zip(vout.alias_char_lists.into_iter())
            .enumerate()
        {
            let hw_key = hit_group_key(&hit, cfg.merge_variants);
            let admitted = if hw_rank_in_view.contains_key(&hw_key) {
                true
            } else if hw_rank_in_view.len() < view_top {
                let rank_m = hw_rank_in_view.len() + 1;
                hw_rank_in_view.insert(hw_key, rank_m);
                let hw = headwords.entry(hw_key).or_insert_with(|| EnsembleHeadword {
                    rrf_sum: 0.0,
                    best_rank: usize::MAX,
                    best_view_score: f32::NEG_INFINITY,
                    entries: HashMap::new(),
                });
                hw.rrf_sum += weight / (ENSEMBLE_RRF_K + rank_m as f32);
                hw.best_rank = hw.best_rank.min(rank_m);
                true
            } else {
                false
            };

            if !admitted {
                continue;
            }

            let hw = headwords
                .get_mut(&hw_key)
                .expect("admitted headword key must exist in headwords map");
            let weighted_s = weight * hit.score;
            if weighted_s > hw.best_view_score {
                hw.best_view_score = weighted_s;
            }
            let entry_contrib = weight / (ENSEMBLE_RRF_K + (hit_idx + 1) as f32);
            let entry_key = (hit.book_id.clone(), hit.member.clone());

            match hw.entries.get_mut(&entry_key) {
                Some(existing) => {
                    existing.entry_rrf += entry_contrib;
                    let mut merged_aliases = existing.hit.aliases.clone();
                    for al in &hit.aliases {
                        if !merged_aliases.contains(al) {
                            merged_aliases.push(al.clone());
                        }
                    }
                    for ac in achars {
                        if !existing.alias_chars.contains(&ac) {
                            existing.alias_chars.push(ac);
                        }
                    }
                    if weighted_s > existing.best_weighted_score {
                        existing.best_weighted_score = weighted_s;
                        existing.hit = hit;
                    }
                    existing.hit.aliases = merged_aliases;
                }
                None => {
                    hw.entries.insert(
                        entry_key,
                        EnsembleEntry {
                            hit,
                            alias_chars: achars,
                            best_weighted_score: weighted_s,
                            entry_rrf: entry_contrib,
                        },
                    );
                }
            }
        }
    }

    let mut ranked_hws: Vec<(u32, f32, f32, Vec<EnsembleEntry>)> = headwords
        .into_iter()
        .map(|(hw_key, hw)| {
            let norm_score = compute_ensemble_fused_score(hw.rrf_sum, max_rrf, hw.best_rank);
            let mut entries: Vec<EnsembleEntry> = hw.entries.into_values().collect();
            entries.sort_by(|a, b| {
                b.entry_rrf
                    .total_cmp(&a.entry_rrf)
                    .then_with(|| b.best_weighted_score.total_cmp(&a.best_weighted_score))
                    .then_with(|| a.hit.book_id.cmp(&b.hit.book_id))
                    .then_with(|| a.hit.member.cmp(&b.hit.member))
            });
            (hw_key, norm_score, hw.best_view_score, entries)
        })
        .collect();

    ranked_hws.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut ensemble_hits: Vec<IndexHit> = Vec::new();
    let mut ensemble_alias_chars: Vec<Vec<char>> = Vec::new();
    for (_hw_key, norm_score, _best_vs, entries) in ranked_hws {
        let rounded_score = (norm_score * 10000.0).round() / 10000.0;
        for mut entry in entries {
            entry.hit.score = rounded_score;
            ensemble_hits.push(entry.hit);
            ensemble_alias_chars.push(entry.alias_chars);
        }
    }

    let expected_rank = pq.expected.and_then(|target| {
        let mut seen_distinct: HashSet<u32> = HashSet::new();
        for (idx, h) in ensemble_hits.iter().enumerate() {
            let primary_match = h
                .char
                .chars()
                .next()
                .map(|c| chars_equivalent(c, target))
                .unwrap_or(false);
            let alias_match = ensemble_alias_chars[idx]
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
            seen_distinct.insert(hit_group_key(h, cfg.merge_variants));
        }
        balanced_fallback_expected
    });

    let selected = select_final_index_hits(ensemble_hits, cfg);

    QueryIndexResult {
        query: pq.query_path.to_string_lossy().to_string(),
        query_name: pq.query_name.clone(),
        duplicates_collapsed: balanced_collapsed,
        expected_rank,
        matches: selected,
    }
}

fn execute_single_prepared_query(
    pq: &PreparedIndexQuery,
    index: &EpidxIndex,
    active_indices: &[usize],
    total_books_by_cp: &HashMap<u32, usize>,
    cfg: &QueryIndexConfig,
    parallel_inner: bool,
) -> QueryIndexResult {
    if active_indices.is_empty() || pq.variants.is_empty() {
        return QueryIndexResult {
            query: pq.query_path.to_string_lossy().to_string(),
            query_name: pq.query_name.clone(),
            duplicates_collapsed: 0,
            expected_rank: None,
            matches: Vec::new(),
        };
    }

    if cfg.mode == IndexQueryMode::Ensemble {
        return execute_ensemble_query(
            pq,
            index,
            active_indices,
            total_books_by_cp,
            cfg,
            parallel_inner,
        );
    }

    let view_out = execute_single_view_pool(
        pq,
        index,
        active_indices,
        total_books_by_cp,
        cfg,
        cfg.mode,
        cfg.top_k,
        parallel_inner,
    );
    let selected = select_final_index_hits(view_out.deduped_hits, cfg);

    QueryIndexResult {
        query: pq.query_path.to_string_lossy().to_string(),
        query_name: pq.query_name.clone(),
        duplicates_collapsed: view_out.duplicates_collapsed,
        expected_rank: view_out.expected_rank,
        matches: selected,
    }
}

/// Count the number of distinct books containing each headword across `active_indices` (`< 1 ms`).
pub(crate) fn compute_total_books_by_cp(
    index: &EpidxIndex,
    active_indices: &[usize],
    merge_variants: bool,
) -> HashMap<u32, usize> {
    let mut cp_books: HashMap<u32, Vec<u16>> = HashMap::new();
    for &eidx in active_indices {
        let cp = headword_group_cp(index.codepoint[eidx], merge_variants);
        let bid = index.book_idx[eidx];
        let entry = cp_books.entry(cp).or_default();
        if !entry.contains(&bid) {
            entry.push(bid);
        }
    }
    cp_books
        .into_iter()
        .map(|(cp, bids)| (cp, bids.len()))
        .collect()
}

/// Extract query binary mask(s) for a single image according to `cfg` (single-pass `raw`/`dog`/`soft`,
/// `--dual-binarize` `raw+dog`, or `--tri-binarize` `raw+dog+soft`).
pub(crate) fn extract_query_masks_for_index(
    qp: &Path,
    cfg: &QueryIndexConfig,
) -> Result<Vec<(BinaryMask, &'static str)>> {
    if cfg.tri_binarize {
        let raw_pp = PreprocessConfig {
            dog: false,
            soft_binarize: false,
            ..cfg.preprocess
        };
        let dog_pp = PreprocessConfig {
            dog: true,
            soft_binarize: false,
            ..cfg.preprocess
        };
        let soft_pp = PreprocessConfig {
            dog: false,
            soft_binarize: true,
            ..cfg.preprocess
        };
        let mut masks = Vec::with_capacity(3);
        let mut first_err: Option<anyhow::Error> = None;
        for (pp, label) in [(raw_pp, "raw"), (dog_pp, "dog"), (soft_pp, "soft")] {
            match extract_query_mask_from_path_with_preprocess(qp, cfg.color_query, &cfg.binarize, &pp) {
                Ok(m) => masks.push((m, label)),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if masks.is_empty() {
            return Err(first_err.unwrap_or_else(|| {
                anyhow!("all tri-binarize regimes failed on query: {}", qp.display())
            }));
        }
        Ok(masks)
    } else if cfg.dual_binarize {
        let raw_pp = PreprocessConfig {
            dog: false,
            soft_binarize: false,
            ..cfg.preprocess
        };
        let dog_pp = PreprocessConfig {
            dog: true,
            soft_binarize: false,
            ..cfg.preprocess
        };
        let raw_res = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &raw_pp,
        );
        let dog_res = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &dog_pp,
        );
        let mut masks = Vec::with_capacity(2);
        match (raw_res, dog_res) {
            (Ok(rm), Ok(dm)) => {
                masks.push((rm, "raw"));
                masks.push((dm, "dog"));
            }
            (Ok(rm), Err(_)) => {
                masks.push((rm, "raw"));
            }
            (Err(_), Ok(dm)) => {
                masks.push((dm, "dog"));
            }
            (Err(e), Err(_)) => return Err(e),
        }
        Ok(masks)
    } else {
        let query_mask = extract_query_mask_from_path_with_preprocess(
            qp,
            cfg.color_query,
            &cfg.binarize,
            &cfg.preprocess,
        )?;
        let mode_label = if cfg.preprocess.soft_binarize {
            "soft"
        } else if cfg.preprocess.dog {
            "dog"
        } else {
            "raw"
        };
        Ok(vec![(query_mask, mode_label)])
    }
}

/// Build all `PreparedQueryVariant` descriptors (masks x angles x optional mirror x optional multi-aspect).
fn prepare_query_variants_from_masks(
    query_masks: &[(BinaryMask, &'static str)],
    effective_angles: &[f32],
    cfg: &QueryIndexConfig,
) -> Vec<PreparedQueryVariant> {
    let aspect_mult = if cfg.multi_aspect { 2 } else { 1 };
    let mut variants: Vec<PreparedQueryVariant> = Vec::with_capacity(
        query_masks.len()
            * effective_angles.len()
            * if cfg.mirror { 2 } else { 1 }
            * aspect_mult,
    );
    let mirror_flags: &[bool] = if cfg.mirror { &[false, true] } else { &[false] };

    for (query_mask, binarize_mode) in query_masks {
        for &mirrored in mirror_flags {
            let base_mask = if mirrored {
                query_mask.flip_horizontal()
            } else {
                query_mask.clone()
            };
            for &angle in effective_angles {
                let rot_mask = if angle.abs() < 1e-4 {
                    base_mask.clone()
                } else {
                    rotate_binary_mask(&base_mask, angle)
                };
                let stretched_prep = prepare_topo_canvas_and_skeleton_stretched(&rot_mask);
                let hog245_shifts_st = if cfg.no_hog245 {
                    None
                } else {
                    stretched_prep
                        .as_ref()
                        .map(|(_, skel_s, _)| extract_hog245_shifts(skel_s))
                };
                if let Some((canvas, skel, aspect)) =
                    prepare_topo_canvas_and_skeleton(&rot_mask)
                {
                    let sig = extract_topo_signature_from_prepared_with_stretched(
                        &rot_mask,
                        &canvas,
                        &skel,
                        stretched_prep.as_ref().map(|(_, s, _)| s),
                        aspect,
                    );
                    let hog245_shifts = if cfg.no_hog245 {
                        [[0.0f32; HOG245_DIM]; 5]
                    } else if let Some(shifts) = hog245_shifts_st {
                        shifts
                    } else {
                        extract_hog245_shifts(&skel)
                    };
                    let graph = extract_stroke_graph_from_prepared(&canvas, &skel);
                    let graph_stretched = graph.tight_stretch();
                    let skel32_lb = unpack_skel32_bits(&sig.skel32_bits);
                    let chamfer = ChamferGrid::from_mask(&skel32_lb);
                    let mut skel32_st = BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE);
                    stretch_mask_32x32(&skel32_lb, &mut skel32_st);
                    let chamfer_stretched = ChamferGrid::from_mask(&skel32_st);
                    let tight_quad = TightQuadChamfer::from_stretched_mask(&skel32_st);
                    let skel32_mass = skel32_popcnt(&sig.skel32_bits);
                    variants.push(PreparedQueryVariant {
                        sig,
                        hog245_shifts,
                        graph,
                        graph_stretched,
                        chamfer,
                        chamfer_stretched,
                        tight_quad,
                        skel32_mass,
                        binarize_mode,
                        mirrored,
                        angle,
                        score_scale: 1.0,
                    });
                }
                if cfg.multi_aspect {
                    if let Some((canvas_s, skel_s, aspect_s)) = stretched_prep {
                        let sig = extract_topo_signature_from_prepared_with_stretched(
                            &rot_mask,
                            &canvas_s,
                            &skel_s,
                            Some(&skel_s),
                            aspect_s,
                        );
                        let hog245_shifts = if cfg.no_hog245 {
                            [[0.0f32; HOG245_DIM]; 5]
                        } else if let Some(shifts) = hog245_shifts_st {
                            shifts
                        } else {
                            extract_hog245_shifts(&skel_s)
                        };
                        let graph = extract_stroke_graph_from_prepared(&canvas_s, &skel_s);
                        let graph_stretched = graph.tight_stretch();
                        let skel32_s = unpack_skel32_bits(&sig.skel32_bits);
                        let chamfer = ChamferGrid::from_mask(&skel32_s);
                        let mut skel32_st = BinaryMask::zeros(SKEL32_SIZE, SKEL32_SIZE);
                        stretch_mask_32x32(&skel32_s, &mut skel32_st);
                        let chamfer_stretched = ChamferGrid::from_mask(&skel32_st);
                        let tight_quad = TightQuadChamfer::from_stretched_mask(&skel32_st);
                        let skel32_mass = skel32_popcnt(&sig.skel32_bits);
                        variants.push(PreparedQueryVariant {
                            sig,
                            hog245_shifts,
                            graph,
                            graph_stretched,
                            chamfer,
                            chamfer_stretched,
                            tight_quad,
                            skel32_mass,
                            binarize_mode,
                            mirrored,
                            angle,
                            score_scale: MULTI_ASPECT_STRETCH_SCALE,
                        });
                    }
                }
            }
        }
    }
    variants
}

/// Query an already-loaded `EpidxIndex` directly using pre-extracted binary mask(s).
#[allow(clippy::too_many_arguments)]
pub(crate) fn query_loaded_epidx_masks(
    index: &EpidxIndex,
    active_indices: &[usize],
    total_books_by_cp: &HashMap<u32, usize>,
    query_path: &Path,
    query_name: &str,
    query_masks: &[(BinaryMask, &'static str)],
    expected: Option<char>,
    cfg: &QueryIndexConfig,
) -> QueryIndexResult {
    let effective_angles: Vec<f32> = if cfg.angles.is_empty() {
        vec![0.0]
    } else {
        cfg.angles.clone()
    };
    let variants = prepare_query_variants_from_masks(query_masks, &effective_angles, cfg);
    let pq = PreparedIndexQuery {
        query_path: query_path.to_path_buf(),
        query_name: query_name.to_string(),
        expected,
        variants,
    };
    execute_single_prepared_query(&pq, index, active_indices, total_books_by_cp, cfg, true)
}

fn compute_expected_rank_from_hits(
    hits: &[IndexHit],
    expected: Option<char>,
    merge_variants: bool,
) -> Option<ExpectedRankInfo> {
    let target = expected?;
    let mut seen_distinct: HashSet<u32> = HashSet::new();
    for (idx, h) in hits.iter().enumerate() {
        let primary_match = h
            .char
            .chars()
            .next()
            .map(|c| chars_equivalent(c, target))
            .unwrap_or(false);
        if primary_match {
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
        seen_distinct.insert(hit_group_key(h, merge_variants));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_neural_ensemble_for_query(
    models: &[EpiNetModel],
    indices: &[EpiNetIndex],
    contexts: &[NeuralSearchContext<'_>],
    aligned: bool,
    query_masks: &[(BinaryMask, &'static str)],
    cfg: &QueryIndexConfig,
    top_k: usize,
    parallel_inner: bool,
) -> Vec<NeuralHeadwordHit> {
    let ncfg = NeuralQueryConfig {
        top_k,
        min_book_freq: cfg.min_book_freq,
        merge_variants: cfg.merge_variants,
        use_csls: true,
        use_consensus: !cfg.no_consensus,
        consensus_weight: if cfg.no_consensus {
            0.0
        } else {
            DEFAULT_NEURAL_CONSENSUS_WEIGHT
        },
        consensus_k_ref: cfg.consensus_k_ref,
    };

    let per_model_embs: Vec<Vec<([f32; EPINET_EMBED_DIM], bool)>> = models
        .iter()
        .map(|m| embed_query_masks(m, query_masks, cfg.mirror))
        .collect();

    if aligned {
        let idx_refs: Vec<&EpiNetIndex> = indices.iter().collect();
        let emb_refs: Vec<&[([f32; EPINET_EMBED_DIM], bool)]> =
            per_model_embs.iter().map(|v| v.as_slice()).collect();
        query_neural_aligned(&idx_refs, &contexts[0], &emb_refs, &ncfg, parallel_inner)
    } else {
        let per_model_hits: Vec<Vec<NeuralHeadwordHit>> = contexts
            .iter()
            .zip(per_model_embs.iter())
            .map(|(ctx, embs)| query_neural_index(ctx, embs, &ncfg))
            .collect();
        fuse_unaligned_neural_hits(&per_model_hits, top_k)
    }
}

/// O(1) exemplar lookup table built once per fusion call, replacing the O(N) linear scan
/// in `find_epidx_exemplar`. Preserves exact first-match priority: `(codepoint, book_id)` first,
/// falling back to the first exemplar with matching `codepoint`.
struct EpidxExemplarLookup<'a> {
    index: &'a EpidxIndex,
    book_id_to_idx: HashMap<&'a str, u16>,
    by_cp_book: HashMap<(u32, u16), usize>,
    by_cp: HashMap<u32, usize>,
}

impl<'a> EpidxExemplarLookup<'a> {
    fn build(index: &'a EpidxIndex) -> Self {
        let mut book_id_to_idx: HashMap<&'a str, u16> = HashMap::with_capacity(index.books.len());
        for (bi, (bid, _)) in index.books.iter().enumerate() {
            if let Ok(bi_u16) = u16::try_from(bi) {
                book_id_to_idx.entry(bid.as_str()).or_insert(bi_u16);
            }
        }
        let mut by_cp_book: HashMap<(u32, u16), usize> = HashMap::with_capacity(index.len() / 2 + 1);
        let mut by_cp: HashMap<u32, usize> = HashMap::with_capacity(index.len() / 8 + 1);
        for i in 0..index.len() {
            let cp = index.codepoint[i];
            let bidx = index.book_idx[i];
            by_cp_book.entry((cp, bidx)).or_insert(i);
            by_cp.entry(cp).or_insert(i);
        }
        Self {
            index,
            book_id_to_idx,
            by_cp_book,
            by_cp,
        }
    }

    fn get(&self, codepoint: u32, book_id: &str) -> Option<(String, String, f32)> {
        let eidx = self
            .book_id_to_idx
            .get(book_id)
            .and_then(|&bidx| self.by_cp_book.get(&(codepoint, bidx)).copied())
            .or_else(|| self.by_cp.get(&codepoint).copied())?;
        let zp = self.index.zips[self.index.zip_idx[eidx] as usize].clone();
        let mem = self.index.member_str(eidx).to_string();
        let asp = (self.index.aspect(eidx) * 1000.0).round() / 1000.0;
        Some((zp, mem, asp))
    }
}

fn neural_hit_to_index_hit(
    nh: &NeuralHeadwordHit,
    score_override: Option<f32>,
    exemplar_lookup: Option<&EpidxExemplarLookup<'_>>,
) -> IndexHit {
    let (zip_path, member, aspect) = exemplar_lookup
        .and_then(|lut| lut.get(nh.codepoint, &nh.book_id))
        .unwrap_or_else(|| (String::new(), String::new(), 1.0));
    let sc = score_override.unwrap_or(nh.score);
    IndexHit {
        char: nh.char.clone(),
        codepoint: format!("U+{:04X}", nh.codepoint),
        book_id: nh.book_id.clone(),
        book_name: nh.book_name.clone(),
        zip_path,
        member,
        score: (sc * 10000.0).round() / 10000.0,
        z_score: None,
        coarse_score: (nh.csls_score * 10000.0).round() / 10000.0,
        hog245_score: None,
        fgw_score: None,
        chamfer_score: None,
        elastic_quad_score: None,
        consensus_boost: (nh.consensus_boost > 0.0)
            .then_some((nh.consensus_boost * 10000.0).round() / 10000.0),
        krec_score: None,
        neural_score: Some((nh.score * 10000.0).round() / 10000.0),
        binarize_mode: None,
        aspect,
        mirrored: nh.mirrored,
        angle: 0.0,
        aliases: Vec::new(),
        mask_hash: 0,
    }
}

fn mean_std_floor(vals: &[f32]) -> (f32, f32, f32) {
    if vals.is_empty() {
        return (0.0, 1.0, -0.5);
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut min_v = f32::INFINITY;
    for &v in vals {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
        if v < min_v {
            min_v = v;
        }
    }
    let n = vals.len() as f64;
    let mu = (sum / n) as f32;
    let sd = ((sum_sq / n - (mu as f64) * (mu as f64)).max(0.0).sqrt() as f32).max(1e-6);
    let floor = min_v - 0.5 * sd;
    (mu, sd, floor)
}

/// Robust trimmed mean/std helper for hybrid fusion (trims `trim_frac` from each tail when
/// estimating location/scale so heavy rank 1–5 outliers do not distort per-query z-scores).
/// Keeps `floor = global_min - 0.5 * sd`. Falls back to `mean_std_floor` when `vals` is short.
#[allow(dead_code)]
fn trimmed_mean_std_floor(vals: &[f32], trim_frac: f32) -> (f32, f32, f32) {
    let n = vals.len();
    if n < 6 {
        return mean_std_floor(vals);
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_v = sorted[0];
    let trim = ((n as f32) * trim_frac.clamp(0.0, 0.25)).floor() as usize;
    if trim == 0 || n <= 2 * trim + 1 {
        return mean_std_floor(vals);
    }
    let core = &sorted[trim..n - trim];
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in core {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let m = core.len() as f64;
    let mu = (sum / m) as f32;
    let sd = ((sum_sq / m - (mu as f64) * (mu as f64)).max(0.0).sqrt() as f32).max(1e-6);
    let floor = min_v - 0.5 * sd;
    (mu, sd, floor)
}

fn fuse_epidx_and_neural(
    epidx_res: QueryIndexResult,
    neural_hits: Vec<NeuralHeadwordHit>,
    index: &EpidxIndex,
    expected: Option<char>,
    cfg: &QueryIndexConfig,
) -> QueryIndexResult {
    if neural_hits.is_empty() {
        return QueryIndexResult {
            matches: select_final_index_hits(epidx_res.matches, cfg),
            ..epidx_res
        };
    }

    // Group EPIDX hits by headword key, tracking best EPIDX score per headword
    let mut e_groups: HashMap<u32, (f32, Vec<IndexHit>)> = HashMap::new();
    for hit in epidx_res.matches {
        let key = hit_group_key(&hit, cfg.merge_variants);
        let entry = e_groups
            .entry(key)
            .or_insert_with(|| (hit.score, Vec::new()));
        if hit.score > entry.0 {
            entry.0 = hit.score;
        }
        entry.1.push(hit);
    }

    let mut n_map: HashMap<u32, NeuralHeadwordHit> = HashMap::with_capacity(neural_hits.len());
    for nh in neural_hits {
        n_map.insert(nh.group_cp, nh);
    }

    let e_vals: Vec<f32> = e_groups.values().map(|(s, _)| *s).collect();
    let n_vals: Vec<f32> = n_map.values().map(|h| h.score).collect();
    let (em, es, ef) = mean_std_floor(&e_vals);
    let (nm, ns, nf) = mean_std_floor(&n_vals);
    let w_n = cfg.neural_weight.clamp(0.0, 1.0);
    let w_e = 1.0 - w_n;

    let mut all_keys: HashSet<u32> = HashSet::with_capacity(e_groups.len() + n_map.len());
    all_keys.extend(e_groups.keys().copied());
    all_keys.extend(n_map.keys().copied());

    // Build O(1) exemplar lookup once per fusion call only if there is a neural-only hit.
    let has_neural_only = n_map.keys().any(|k| !e_groups.contains_key(k));
    let exemplar_lookup = has_neural_only.then(|| EpidxExemplarLookup::build(index));

    let mut fused_hits: Vec<IndexHit> = Vec::with_capacity(all_keys.len() * 2);
    for key in all_keys {
        let e_score_opt = e_groups.get(&key).map(|(s, _)| *s);
        let n_hit_opt = n_map.get(&key);
        let n_score_opt = n_hit_opt.map(|h| h.score);

        let zn = (n_score_opt.unwrap_or(nf) - nm) / ns;
        let ze = (e_score_opt.unwrap_or(ef) - em) / es;
        let fused_z = w_n * zn + w_e * ze;
        let rounded_z = (fused_z * 10000.0).round() / 10000.0;

        if let Some((_, hits)) = e_groups.remove(&key) {
            let n_rounded = n_score_opt.map(|v| (v * 10000.0).round() / 10000.0);
            for mut h in hits {
                h.score = rounded_z;
                h.neural_score = n_rounded;
                fused_hits.push(h);
            }
        } else if let Some(nh) = n_hit_opt {
            fused_hits.push(neural_hit_to_index_hit(
                nh,
                Some(fused_z),
                exemplar_lookup.as_ref(),
            ));
        }
    }

    fused_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| {
                b.neural_score
                    .unwrap_or(f32::NEG_INFINITY)
                    .total_cmp(&a.neural_score.unwrap_or(f32::NEG_INFINITY))
            })
            .then_with(|| b.coarse_score.total_cmp(&a.coarse_score))
            .then_with(|| a.book_id.cmp(&b.book_id))
            .then_with(|| a.member.cmp(&b.member))
    });

    // Do not fall back to the un-fused `epidx_res.expected_rank`; report only the rank in `fused_hits`.
    let expected_rank = compute_expected_rank_from_hits(&fused_hits, expected, cfg.merge_variants);
    let selected = select_final_index_hits(fused_hits, cfg);

    QueryIndexResult {
        query: epidx_res.query,
        query_name: epidx_res.query_name,
        duplicates_collapsed: epidx_res.duplicates_collapsed,
        expected_rank,
        matches: selected,
    }
}

/// Pure neural batch query over one or more `.epin` (`EPIN0001`) sidecar indices (skips `EPIDX004`
/// Stage 1/2 completely for ~5 ms/query neural retrieval).
pub fn query_neural_only_batch(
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
    if cfg.neural_models.is_empty() {
        return Err(anyhow!(
            "--neural-only requires at least one --neural-model and --neural-index pair"
        ));
    }

    let t_load = Instant::now();
    let mut models = Vec::with_capacity(cfg.neural_models.len());
    let mut indices = Vec::with_capacity(cfg.neural_indices.len());
    for (mp, ip) in cfg.neural_models.iter().zip(cfg.neural_indices.iter()) {
        models.push(EpiNetModel::load_from_path(mp)?);
        indices.push(EpiNetIndex::load_from_path(ip)?);
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_query = Instant::now();
    let idx_refs: Vec<&EpiNetIndex> = indices.iter().collect();
    let aligned = indices_are_aligned(&idx_refs);
    let contexts: Vec<NeuralSearchContext<'_>> = if aligned {
        vec![NeuralSearchContext::build(
            &indices[0],
            char_pool,
            cfg.min_book_freq,
            cfg.merge_variants,
        )]
    } else {
        indices
            .iter()
            .map(|idx| {
                NeuralSearchContext::build(idx, char_pool, cfg.min_book_freq, cfg.merge_variants)
            })
            .collect()
    };

    struct PreparedNeuralQuery {
        query_path: PathBuf,
        query_name: String,
        expected: Option<char>,
        masks: Vec<(BinaryMask, &'static str)>,
    }

    let mut prepared: Vec<PreparedNeuralQuery> = Vec::with_capacity(query_paths.len());
    for (q_idx, qp) in query_paths.iter().enumerate() {
        let masks = extract_query_masks_for_index(qp, cfg)?;
        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();
        prepared.push(PreparedNeuralQuery {
            query_path: qp.clone(),
            query_name: qname,
            expected: expected_chars.get(q_idx).copied().flatten(),
            masks,
        });
    }

    let search_top = if cfg.top_k == 0 {
        200
    } else {
        cfg.top_k.max(200)
    };
    let n_threads = rayon::current_num_threads().max(1);
    let eval_one = |p: &PreparedNeuralQuery, parallel_inner: bool| -> QueryIndexResult {
        let nhits = run_neural_ensemble_for_query(
            &models,
            &indices,
            &contexts,
            aligned,
            &p.masks,
            cfg,
            search_top,
            parallel_inner,
        );
        let all_hits: Vec<IndexHit> = nhits
            .iter()
            .map(|nh| neural_hit_to_index_hit(nh, None, None))
            .collect();
        let expected_rank = compute_expected_rank_from_hits(&all_hits, p.expected, cfg.merge_variants);
        let selected = if cfg.top_k > 0 && all_hits.len() > cfg.top_k {
            all_hits.into_iter().take(cfg.top_k).collect()
        } else {
            all_hits
        };
        QueryIndexResult {
            query: p.query_path.to_string_lossy().to_string(),
            query_name: p.query_name.clone(),
            duplicates_collapsed: 0,
            expected_rank,
            matches: selected,
        }
    };

    let results: Vec<QueryIndexResult> = if prepared.len() >= n_threads {
        prepared.par_iter().map(|p| eval_one(p, false)).collect()
    } else {
        prepared.iter().map(|p| eval_one(p, true)).collect()
    };

    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let neural_model_names: Vec<String> = models
        .iter()
        .map(|m| m.arch().as_str().to_string())
        .collect();

    Ok(IndexBatchQueryReport {
        engine: "rust".to_string(),
        index: cfg.neural_indices[0].to_string_lossy().to_string(),
        mode: cfg.mode,
        mirror: cfg.mirror,
        multi_aspect: false,
        dog: cfg.preprocess.dog,
        dual_binarize: cfg.dual_binarize,
        soft_binarize: cfg.preprocess.soft_binarize,
        tri_binarize: cfg.tri_binarize,
        close_radius: cfg.preprocess.close_radius,
        drop_border_components: cfg.preprocess.drop_border_components,
        angles: vec![0.0],
        no_hog245: true,
        no_topo: true,
        no_quad: true,
        no_dual_pool: true,
        no_fgw: true,
        no_chamfer: true,
        no_elastic_quad: true,
        no_mass_guard: true,
        no_consensus: cfg.no_consensus,
        qe: false,
        krec: false,
        partial_ot: false,
        rerank_pool: search_top,
        fgw_weight: 0.0,
        chamfer_weight: 0.0,
        elastic_quad_weight: 0.0,
        consensus_weight: if cfg.no_consensus {
            0.0
        } else {
            DEFAULT_NEURAL_CONSENSUS_WEIGHT
        },
        krec_weight: 0.0,
        neural_weight: Some(1.0),
        neural_only: true,
        neural_models: neural_model_names,
        dedup_identical: false,
        zscore_books: false,
        min_book_freq: if cfg.min_book_freq > 1 {
            cfg.min_book_freq
        } else {
            0
        },
        entries_before_freq_filter: 0,
        headwords_kept: 0,
        per_char: cfg.per_char,
        merge_variants: cfg.merge_variants,
        indexed_entries: indices[0].len(),
        active_entries: contexts[0].active_indices.len(),
        load_ms: (load_ms * 100.0).round() / 100.0,
        query_ms: (query_ms * 100.0).round() / 100.0,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
        results,
    })
}

/// Pure neural single-query helper over one or more `.epin` sidecar indices.
pub fn query_neural_only(
    query_path: &Path,
    char_pool: Option<&HashSet<char>>,
    expected_char: Option<char>,
    cfg: &QueryIndexConfig,
) -> Result<IndexQueryReport> {
    let mut batch = query_neural_only_batch(
        &[query_path.to_path_buf()],
        char_pool,
        &[expected_char],
        cfg,
    )?;
    let single = batch
        .results
        .pop()
        .ok_or_else(|| anyhow!("internal error: batch neural query returned empty results"))?;
    Ok(IndexQueryReport {
        engine: batch.engine,
        index: batch.index,
        query: single.query,
        mode: batch.mode,
        mirror: batch.mirror,
        multi_aspect: batch.multi_aspect,
        dog: batch.dog,
        dual_binarize: batch.dual_binarize,
        soft_binarize: batch.soft_binarize,
        tri_binarize: batch.tri_binarize,
        close_radius: batch.close_radius,
        drop_border_components: batch.drop_border_components,
        angles: batch.angles,
        no_hog245: batch.no_hog245,
        no_topo: batch.no_topo,
        no_quad: batch.no_quad,
        no_dual_pool: batch.no_dual_pool,
        no_fgw: batch.no_fgw,
        no_chamfer: batch.no_chamfer,
        no_elastic_quad: batch.no_elastic_quad,
        no_mass_guard: batch.no_mass_guard,
        no_consensus: batch.no_consensus,
        qe: batch.qe,
        krec: batch.krec,
        partial_ot: batch.partial_ot,
        rerank_pool: batch.rerank_pool,
        fgw_weight: batch.fgw_weight,
        chamfer_weight: batch.chamfer_weight,
        elastic_quad_weight: batch.elastic_quad_weight,
        consensus_weight: batch.consensus_weight,
        krec_weight: batch.krec_weight,
        neural_weight: batch.neural_weight,
        neural_only: batch.neural_only,
        neural_models: batch.neural_models,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        min_book_freq: batch.min_book_freq,
        entries_before_freq_filter: batch.entries_before_freq_filter,
        headwords_kept: batch.headwords_kept,
        per_char: batch.per_char,
        merge_variants: batch.merge_variants,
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

/// Query a `.epidx` binary index with one or more glyph images (optionally fused with EpiNet `.epin` sidecars).
pub fn query_epidx_index_batch(
    index_path: &Path,
    query_paths: &[PathBuf],
    char_pool: Option<&HashSet<char>>,
    expected_chars: &[Option<char>],
    cfg: &QueryIndexConfig,
) -> Result<IndexBatchQueryReport> {
    if cfg.neural_only {
        return query_neural_only_batch(query_paths, char_pool, expected_chars, cfg);
    }

    let t_total = Instant::now();
    cfg.validate()?;
    if query_paths.is_empty() {
        return Err(anyhow!("provide at least one --query glyph image"));
    }

    let use_neural = !cfg.neural_models.is_empty();
    let t_load = Instant::now();
    let index = EpidxIndex::load_from_path(index_path)?;
    let mut neural_models: Vec<EpiNetModel> = Vec::with_capacity(cfg.neural_models.len());
    let mut neural_indices: Vec<EpiNetIndex> = Vec::with_capacity(cfg.neural_indices.len());
    if use_neural {
        for (mp, ip) in cfg.neural_models.iter().zip(cfg.neural_indices.iter()) {
            neural_models.push(EpiNetModel::load_from_path(mp)?);
            neural_indices.push(EpiNetIndex::load_from_path(ip)?);
        }
    }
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
            let key = headword_group_cp(index.codepoint[i], cfg.merge_variants);
            cp_books.entry(key).or_default().insert(index.book_idx[i]);
        }
        let kept_cps: HashSet<u32> = cp_books
            .into_iter()
            .filter_map(|(cp, bset)| (bset.len() >= cfg.min_book_freq).then_some(cp))
            .collect();
        let hw_kept = kept_cps.len();
        let filtered: Vec<usize> = pre_indices
            .into_iter()
            .filter(|&i| kept_cps.contains(&headword_group_cp(index.codepoint[i], cfg.merge_variants)))
            .collect();
        (filtered, hw_kept)
    } else {
        (pre_indices, 0)
    };

    // Count distinct books per headword once over active_indices (< 1 ms) for frequency-fair consensus
    let total_books_by_cp = compute_total_books_by_cp(&index, &active_indices, cfg.merge_variants);

    // Optional neural search contexts
    let neural_idx_refs: Vec<&EpiNetIndex> = neural_indices.iter().collect();
    let neural_aligned = indices_are_aligned(&neural_idx_refs);
    let neural_contexts: Vec<NeuralSearchContext<'_>> = if use_neural {
        if neural_aligned {
            vec![NeuralSearchContext::build(
                &neural_indices[0],
                char_pool,
                cfg.min_book_freq,
                cfg.merge_variants,
            )]
        } else {
            neural_indices
                .iter()
                .map(|idx| {
                    NeuralSearchContext::build(idx, char_pool, cfg.min_book_freq, cfg.merge_variants)
                })
                .collect()
        }
    } else {
        Vec::new()
    };

    // Prepare all query variants (binarize modes x angles x optional mirror x optional multi-aspect)
    let total_queries = query_paths.len();
    let mut prepared_queries: Vec<PreparedIndexQuery> = Vec::with_capacity(total_queries);
    let mut prepared_masks: Vec<Vec<(BinaryMask, &'static str)>> =
        Vec::with_capacity(if use_neural { total_queries } else { 0 });
    for (q_idx, qp) in query_paths.iter().enumerate() {
        let query_masks = extract_query_masks_for_index(qp, cfg)?;

        let qname = qp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query")
            .to_string();

        if let Some(ref mask_base) = cfg.save_mask {
            let target = resolve_query_sheet_path(mask_base, &qname, total_queries);
            if cfg.tri_binarize {
                let raw_prep = query_masks
                    .iter()
                    .find(|(_, m)| *m == "raw")
                    .and_then(|(mask, _)| prepare_topo_canvas_and_skeleton(mask));
                let dog_prep = query_masks
                    .iter()
                    .find(|(_, m)| *m == "dog")
                    .and_then(|(mask, _)| prepare_topo_canvas_and_skeleton(mask));
                let soft_prep = query_masks
                    .iter()
                    .find(|(_, m)| *m == "soft")
                    .and_then(|(mask, _)| prepare_topo_canvas_and_skeleton(mask));
                if raw_prep.is_some() || dog_prep.is_some() || soft_prep.is_some() {
                    render_tri_mask_skeleton_preview(
                        &qname,
                        raw_prep.as_ref().map(|(c, s, _)| (c, s)),
                        dog_prep.as_ref().map(|(c, s, _)| (c, s)),
                        soft_prep.as_ref().map(|(c, s, _)| (c, s)),
                        &target,
                    )?;
                }
            } else if cfg.dual_binarize {
                let raw_prep = query_masks
                    .iter()
                    .find(|(_, m)| *m == "raw")
                    .and_then(|(mask, _)| prepare_topo_canvas_and_skeleton(mask));
                let dog_prep = query_masks
                    .iter()
                    .find(|(_, m)| *m == "dog")
                    .and_then(|(mask, _)| prepare_topo_canvas_and_skeleton(mask));
                if raw_prep.is_some() || dog_prep.is_some() {
                    render_dual_mask_skeleton_preview(
                        &qname,
                        raw_prep.as_ref().map(|(c, s, _)| (c, s)),
                        dog_prep.as_ref().map(|(c, s, _)| (c, s)),
                        &target,
                    )?;
                }
            } else if let Some((norm_canvas, skel, _)) =
                prepare_topo_canvas_and_skeleton(&query_masks[0].0)
            {
                render_mask_skeleton_preview(&qname, &norm_canvas, &skel, &target)?;
            }
        }

        let variants = prepare_query_variants_from_masks(&query_masks, &effective_angles, cfg);

        if variants.is_empty() {
            return Err(anyhow!(
                "query glyph has too few pixels to compute signature: {}",
                qp.display()
            ));
        }

        if use_neural {
            prepared_masks.push(query_masks);
        }
        prepared_queries.push(PreparedIndexQuery {
            query_path: qp.clone(),
            query_name: qname,
            expected: expected_chars.get(q_idx).copied().flatten(),
            variants,
        });
    }

    // When fusing with EpiNet, gather at least Top-200 distinct headwords from EPIDX004 before z-score fusion
    let epidx_cfg_for_exec: QueryIndexConfig = if use_neural {
        let mut c = cfg.clone();
        c.top_k = if cfg.top_k == 0 {
            0
        } else {
            cfg.top_k.max(200)
        };
        c
    } else {
        cfg.clone()
    };
    let neural_top = if cfg.top_k == 0 {
        200
    } else {
        cfg.top_k.max(200)
    };

    let run_one = |q_idx: usize, parallel_inner: bool| -> QueryIndexResult {
        let pq = &prepared_queries[q_idx];
        let epidx_res = execute_single_prepared_query(
            pq,
            &index,
            &active_indices,
            &total_books_by_cp,
            &epidx_cfg_for_exec,
            parallel_inner,
        );
        if !use_neural {
            return epidx_res;
        }
        let nhits = run_neural_ensemble_for_query(
            &neural_models,
            &neural_indices,
            &neural_contexts,
            neural_aligned,
            &prepared_masks[q_idx],
            cfg,
            neural_top,
            parallel_inner,
        );
        fuse_epidx_and_neural(epidx_res, nhits, &index, pq.expected, cfg)
    };

    // Saturate cores optimally: parallelize across queries when batch >= threads, else parallelize inside each query!
    let n_threads = rayon::current_num_threads().max(1);
    let results: Vec<QueryIndexResult> = if total_queries >= n_threads {
        (0..total_queries)
            .into_par_iter()
            .map(|i| run_one(i, false))
            .collect()
    } else {
        (0..total_queries).map(|i| run_one(i, true)).collect()
    };

    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let neural_model_names: Vec<String> = neural_models
        .iter()
        .map(|m| m.arch().as_str().to_string())
        .collect();

    Ok(IndexBatchQueryReport {
        engine: "rust".to_string(),
        index: index_path.to_string_lossy().to_string(),
        mode: cfg.mode,
        mirror: cfg.mirror,
        multi_aspect: cfg.multi_aspect,
        dog: cfg.preprocess.dog,
        dual_binarize: cfg.dual_binarize,
        soft_binarize: cfg.preprocess.soft_binarize,
        tri_binarize: cfg.tri_binarize,
        close_radius: cfg.preprocess.close_radius,
        drop_border_components: cfg.preprocess.drop_border_components,
        angles: effective_angles,
        no_hog245: cfg.no_hog245,
        no_topo: cfg.no_topo,
        no_quad: cfg.no_quad,
        no_dual_pool: cfg.no_dual_pool,
        no_fgw: cfg.no_fgw,
        no_chamfer: cfg.no_chamfer,
        no_elastic_quad: cfg.no_elastic_quad,
        no_mass_guard: cfg.no_mass_guard,
        no_consensus: cfg.no_consensus,
        qe: cfg.qe,
        krec: cfg.krec,
        partial_ot: cfg.partial_ot,
        rerank_pool: cfg.rerank_pool,
        fgw_weight: cfg.fgw_weight,
        chamfer_weight: cfg.chamfer_weight,
        elastic_quad_weight: cfg.elastic_quad_weight,
        consensus_weight: cfg.consensus_weight,
        krec_weight: cfg.krec_weight,
        neural_weight: use_neural.then_some(cfg.neural_weight),
        neural_only: false,
        neural_models: neural_model_names,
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
        merge_variants: cfg.merge_variants,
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
        mode: batch.mode,
        mirror: batch.mirror,
        multi_aspect: batch.multi_aspect,
        dog: batch.dog,
        dual_binarize: batch.dual_binarize,
        soft_binarize: batch.soft_binarize,
        tri_binarize: batch.tri_binarize,
        close_radius: batch.close_radius,
        drop_border_components: batch.drop_border_components,
        angles: batch.angles,
        no_hog245: batch.no_hog245,
        no_topo: batch.no_topo,
        no_quad: batch.no_quad,
        no_dual_pool: batch.no_dual_pool,
        no_fgw: batch.no_fgw,
        no_chamfer: batch.no_chamfer,
        no_elastic_quad: batch.no_elastic_quad,
        no_mass_guard: batch.no_mass_guard,
        no_consensus: batch.no_consensus,
        qe: batch.qe,
        krec: batch.krec,
        partial_ot: batch.partial_ot,
        rerank_pool: batch.rerank_pool,
        fgw_weight: batch.fgw_weight,
        chamfer_weight: batch.chamfer_weight,
        elastic_quad_weight: batch.elastic_quad_weight,
        consensus_weight: batch.consensus_weight,
        krec_weight: batch.krec_weight,
        neural_weight: batch.neural_weight,
        neural_only: batch.neural_only,
        neural_models: batch.neural_models,
        dedup_identical: batch.dedup_identical,
        zscore_books: batch.zscore_books,
        min_book_freq: batch.min_book_freq,
        entries_before_freq_filter: batch.entries_before_freq_filter,
        headwords_kept: batch.headwords_kept,
        per_char: batch.per_char,
        merge_variants: batch.merge_variants,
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

/// Format compact second-line provenance annotation for a `query-index` contact-sheet tile,
/// showing `[raw]`/`[dog]` when dual-binarize is active alongside the short `book_id`
/// (e.g., `[raw] TE00002` or `TE00002`).
pub(crate) fn format_index_tile_provenance(hit: &IndexHit, show_binarize: bool) -> String {
    if show_binarize {
        if let Some(bm) = hit.binarize_mode.as_deref() {
            let short_book = fit_tail_label(&hit.book_id, 14);
            return format!("[{bm}] {short_book}");
        }
    }
    fit_tail_label(&hit.book_id, 20)
}

/// Render a visual contact-sheet PNG directly in Rust for `query-index` matches.
pub fn render_index_contact_sheet(
    query_path: &Path,
    hits: &[IndexHit],
    out_path: &Path,
    cols: usize,
) -> Result<()> {
    let has_raw = hits.iter().any(|h| h.binarize_mode.as_deref() == Some("raw"));
    let has_dog = hits.iter().any(|h| h.binarize_mode.as_deref() == Some("dog"));
    let has_soft = hits.iter().any(|h| h.binarize_mode.as_deref() == Some("soft"));
    let multi_mode = (has_raw as u8 + has_dog as u8 + has_soft as u8) >= 2 || has_soft;
    render_index_contact_sheet_with_options(query_path, hits, out_path, cols, multi_mode)
}

/// Render a visual contact-sheet PNG directly in Rust for `query-index` matches, with explicit
/// provenance tags (`book_id`, plus `[raw]`/`[dog]`/`[soft]` when `show_binarize` is active).
pub fn render_index_contact_sheet_with_options(
    query_path: &Path,
    hits: &[IndexHit],
    out_path: &Path,
    cols: usize,
    show_binarize: bool,
) -> Result<()> {
    let cols = cols.max(2);
    let tile_w = 148u32;
    let tile_h = 180u32;
    let pad = 12u32;
    let header_h = 34u32;

    let total_tiles = 1 + hits.len();
    let rows = (total_tiles + cols - 1) / cols;
    let sheet_w = pad + (cols as u32) * (tile_w + pad);
    let sheet_h = header_h + pad + (rows as u32) * (tile_h + pad);

    let mut canvas = RgbImage::from_pixel(sheet_w, sheet_h, COLOR_BG);
    let any_mirrored = hits.iter().any(|h| h.mirrored);
    let any_soft = hits.iter().any(|h| h.binarize_mode.as_deref() == Some("soft"));
    let any_non_soft = hits
        .iter()
        .any(|h| matches!(h.binarize_mode.as_deref(), Some("raw") | Some("dog")));
    let bin_header_tag = if !show_binarize {
        ""
    } else if any_soft && any_non_soft {
        " [TRI RAW+DOG+SOFT]"
    } else if any_soft {
        " [SOFT]"
    } else {
        " [DUAL RAW+DOG]"
    };
    let mir_header_tag = if any_mirrored { " [B=ORIG R=MIR]" } else { "" };
    let header = if bin_header_tag.is_empty() && mir_header_tag.is_empty() {
        format!("EPIGRAPHY-RS EPIDX MATCH ({} HITS)", hits.len())
    } else {
        format!(
            "EPIGRAPHY-RS EPIDX ({} HITS){}{}",
            hits.len(),
            bin_header_tag,
            mir_header_tag
        )
    };
    draw_ascii_text(&mut canvas, pad, 10, &header, COLOR_TEXT, 2);

    let q_img = load_image_path(query_path)?;
    let q_stem = query_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("QUERY");
    paste_tile_card(
        &mut canvas,
        pad,
        header_h + pad,
        tile_w,
        tile_h,
        &q_img.to_rgb8(),
        "QUERY",
        Some(&fit_tail_label(q_stem, 20)),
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
        let prov = format_index_tile_provenance(hit, show_binarize);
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
            Some(&prov),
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
        render_index_contact_sheet_with_options(
            Path::new(&qr.query),
            slice,
            &target,
            cols,
            report.dual_binarize || report.tri_binarize || report.soft_binarize,
        )?;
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
        assert_eq!(brep.format, "EPIDX004");
        assert_eq!(brep.valid_entries, 3);
        assert!(brep.index_bytes > 0);
        assert!(idx_path.exists());
        assert_eq!(EpidxIndex::fixed_bytes_per_entry(), 1029);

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
        assert!((qrep.fgw_weight - 0.32).abs() < 1e-6);
        assert!((qrep.chamfer_weight - 0.20).abs() < 1e-6);
        assert!((qrep.elastic_quad_weight - 0.20).abs() < 1e-6);
        assert!((qrep.consensus_weight - 0.02).abs() < 1e-6);
        assert!(!qrep.dual_binarize);
        assert!(!qrep.no_dual_pool);
        assert!(!qrep.no_elastic_quad);
        assert!(!qrep.no_mass_guard);
        assert!(!qrep.matches.is_empty());
        assert_eq!(qrep.matches[0].char, "田");
        assert_eq!(qrep.matches[0].codepoint, "U+7530");
        assert!(qrep.matches[0].hog245_score.unwrap() > 0.90);
        assert!(qrep.matches[0].fgw_score.unwrap() > 0.90);
        assert!(qrep.matches[0].chamfer_score.unwrap() > 0.90);
        assert!(qrep.matches[0].elastic_quad_score.unwrap() > 0.90);
        assert_eq!(qrep.matches[0].binarize_mode.as_deref(), Some("raw"));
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
            no_dual_pool: true,
            no_fgw: true,
            no_chamfer: true,
            no_elastic_quad: true,
            no_mass_guard: true,
            no_consensus: true,
            ..Default::default()
        };
        let qrep_abl = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_abl).unwrap();
        assert!(qrep_abl.no_hog245);
        assert!(qrep_abl.no_dual_pool);
        assert!(qrep_abl.no_elastic_quad);
        assert!(qrep_abl.no_mass_guard);
        assert_eq!(qrep_abl.matches[0].char, "田");
        assert!(qrep_abl.matches[0].hog245_score.is_none());
        assert!(qrep_abl.matches[0].fgw_score.is_none());
        assert!(qrep_abl.matches[0].chamfer_score.is_none());
        assert!(qrep_abl.matches[0].elastic_quad_score.is_none());
        assert!(qrep_abl.matches[0].consensus_boost.is_none());
        assert!(qrep_abl.matches[0].krec_score.is_none());

        // Verify opt-in --dual-binarize, --qe and --krec work cleanly
        let qcfg_opt = QueryIndexConfig {
            top_k: 5,
            dual_binarize: true,
            qe: true,
            krec: true,
            ..Default::default()
        };
        let qrep_opt = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_opt).unwrap();
        assert!(qrep_opt.dual_binarize);
        assert_eq!(qrep_opt.matches[0].char, "田");
        assert!(matches!(
            qrep_opt.matches[0].binarize_mode.as_deref(),
            Some("raw") | Some("dog")
        ));
        assert!(qrep_opt.matches[0].krec_score.is_some());
    }

    #[test]
    fn test_epidx004_cross_aspect_narrow_woodblock_vs_square_query() {
        // Index a narrow ~0.45-aspect woodblock 田 alongside square cross_x and i_bar distractors,
        // then query with a square ~0.90-aspect 田 and verify Rank #1 with high dual-aspect Stage 1+2 scores.
        let make_narrow_window4 = || -> Vec<u8> {
            let mut img = RgbImage::from_pixel(64, 64, Rgb([245, 240, 232]));
            let ink = Rgb([20, 20, 20]);
            // Narrow 22x48 box (aspect ≈ 0.46) centered at x=21..43, y=8..56
            for y in 8..56 {
                for x in 21..24 {
                    img.put_pixel(x, y, ink);
                }
                for x in 40..43 {
                    img.put_pixel(x, y, ink);
                }
                for x in 30..33 {
                    img.put_pixel(x, y, ink);
                }
            }
            for x in 21..43 {
                for y in 8..11 {
                    img.put_pixel(x, y, ink);
                }
                for y in 30..33 {
                    img.put_pixel(x, y, ink);
                }
                for y in 53..56 {
                    img.put_pixel(x, y, ink);
                }
            }
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
                .unwrap();
            bytes
        };

        let dir = tempdir().unwrap();
        let zip_path = dir.path().join("TE00004.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00004/characters/U+7530/001.png", opts)
                .unwrap();
            zw.write_all(&make_narrow_window4()).unwrap();
            zw.start_file("TE00004/characters/U+4E42/002.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x")).unwrap();
            zw.start_file("TE00004/characters/U+5DE5/003.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("i_bar")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("narrow.epidx");
        build_epidx_index(&[zip_path], &idx_path, &BuildIndexConfig::default()).unwrap();

        let q_path = dir.path().join("q_square_window4.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        let qcfg = QueryIndexConfig {
            top_k: 3,
            angles: vec![0.0],
            multi_aspect: false, // Even single-pass dual-aspect Stage 1+2 must nail it!
            ..Default::default()
        };
        let qrep = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg).unwrap();
        assert_eq!(qrep.matches[0].char, "田");
        assert_eq!(qrep.expected_rank.as_ref().unwrap().rank, 1);
        assert!(
            qrep.matches[0].hog245_score.unwrap() > 0.80,
            "narrow woodblock vs square query hog245 must exceed 0.80, got {:?}",
            qrep.matches[0].hog245_score
        );
        assert!(
            qrep.matches[0].chamfer_score.unwrap() > 0.78,
            "dual-aspect Stage 2 chamfer must exceed 0.78, got {:?}",
            qrep.matches[0].chamfer_score
        );
        assert!(
            qrep.matches[0].elastic_quad_score.unwrap() > 0.78,
            "dual-aspect Stage 2 elastic quad chamfer must exceed 0.78, got {:?}",
            qrep.matches[0].elastic_quad_score
        );
        assert!(
            qrep.matches[0].fgw_score.unwrap() > 0.75,
            "dual-aspect Stage 2 U-SG-FGW must exceed 0.75, got {:?}",
            qrep.matches[0].fgw_score
        );

        // Verify --mode quad and --mode strip also rank 田 #1 with tight_quad Chamfer + FGW
        let qcfg_quad = QueryIndexConfig {
            mode: IndexQueryMode::Quad,
            top_k: 3,
            angles: vec![0.0],
            multi_aspect: false,
            ..Default::default()
        };
        let qrep_quad =
            query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_quad).unwrap();
        assert_eq!(qrep_quad.mode, IndexQueryMode::Quad);
        assert_eq!(qrep_quad.matches[0].char, "田");
        assert_eq!(qrep_quad.expected_rank.as_ref().unwrap().rank, 1);
        assert!(qrep_quad.matches[0].chamfer_score.is_none());
        assert!(
            qrep_quad.matches[0].elastic_quad_score.unwrap() > 0.78,
            "quad mode tight_quad_chamfer must exceed 0.78, got {:?}",
            qrep_quad.matches[0].elastic_quad_score
        );
        assert!(qrep_quad.matches[0].fgw_score.unwrap() > 0.70);

        let qcfg_strip = QueryIndexConfig {
            mode: IndexQueryMode::Strip,
            top_k: 3,
            angles: vec![0.0],
            multi_aspect: false,
            ..Default::default()
        };
        let qrep_strip =
            query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_strip).unwrap();
        assert_eq!(qrep_strip.mode, IndexQueryMode::Strip);
        assert_eq!(qrep_strip.matches[0].char, "田");
        assert_eq!(qrep_strip.expected_rank.as_ref().unwrap().rank, 1);
        assert!(qrep_strip.matches[0].chamfer_score.is_none());
        assert!(qrep_strip.matches[0].elastic_quad_score.unwrap() > 0.78);
        assert!(qrep_strip.matches[0].fgw_score.unwrap() > 0.70);

        // Verify --mode ensemble fuses balanced + quad + strip in-memory via normalized RRF in (0, 1]
        let qcfg_ens = QueryIndexConfig {
            mode: IndexQueryMode::Ensemble,
            top_k: 3,
            max_per_char: 2,
            angles: vec![0.0],
            multi_aspect: false,
            ..Default::default()
        };
        let qrep_ens =
            query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_ens).unwrap();
        assert_eq!(qrep_ens.mode, IndexQueryMode::Ensemble);
        assert_eq!(qrep_ens.matches.len(), 3);
        assert_eq!(qrep_ens.matches[0].char, "田");
        assert_eq!(qrep_ens.expected_rank.as_ref().unwrap().rank, 1);
        assert!(
            (qrep_ens.matches[0].score - 1.0).abs() < 1e-4,
            "rank-#1 across all 3 views must normalize to 1.0, got {}",
            qrep_ens.matches[0].score
        );
        for h in &qrep_ens.matches {
            assert!(h.score > 0.0 && h.score <= 1.0);
            assert!(h.binarize_mode.is_some());
        }
        assert!(qrep_ens.matches[0].coarse_score > 0.5);
        assert!(qrep_ens.matches[0].fgw_score.unwrap() > 0.75);
        assert!(qrep_ens.matches[0].chamfer_score.unwrap() > 0.78);
        assert!(qrep_ens.matches[0].elastic_quad_score.unwrap() > 0.78);
        assert!(qrep_ens.matches[0].consensus_boost.is_some());
    }

    #[test]
    fn test_epidx004_ensemble_rrf_multi_entry_and_max_per_char() {
        // Index two books with 2 distinct entries per headword and verify --mode ensemble
        // deduplicates entries across the 3 views, respects --max-per-char, and normalizes scores cleanly in (0, 1].
        let dir = tempdir().unwrap();
        let z1 = dir.path().join("TE00001.zip");
        let z2 = dir.path().join("TE00005.zip");
        for (zp, bid) in [(&z1, "TE00001"), (&z2, "TE00005")] {
            let f = File::create(zp).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file(format!("{bid}/characters/U+7530/001.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.start_file(format!("{bid}/characters/U+4E42/002.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x")).unwrap();
            zw.start_file(format!("{bid}/characters/U+5DE5/003.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("i_bar")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("multi_book.epidx");
        build_epidx_index(&[z1, z2], &idx_path, &BuildIndexConfig::default()).unwrap();

        let q_path = dir.path().join("q_window4.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        // With dedup_identical = false and max_per_char = 2, each headword can contribute 2 distinct (book_id, member) entries.
        let qcfg = QueryIndexConfig {
            mode: IndexQueryMode::Ensemble,
            top_k: 6,
            max_per_char: 2,
            dedup_identical: false,
            angles: vec![0.0],
            multi_aspect: false,
            ..Default::default()
        };
        let rep = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg).unwrap();
        assert_eq!(rep.mode, IndexQueryMode::Ensemble);
        assert_eq!(rep.matches.len(), 6);
        // Top 2 entries must be the two distinct book entries of 田, both carrying normalized RRF score 1.0
        assert_eq!(rep.matches[0].char, "田");
        assert_eq!(rep.matches[1].char, "田");
        assert_ne!(rep.matches[0].book_id, rep.matches[1].book_id);
        assert!((rep.matches[0].score - 1.0).abs() < 1e-4);
        assert!((rep.matches[1].score - 1.0).abs() < 1e-4);
        assert_eq!(rep.expected_rank.as_ref().unwrap().distinct_char_rank, 1);

        // With max_per_char = 1, only 1 entry per headword is returned (3 distinct headwords total)
        let qcfg_1 = QueryIndexConfig {
            max_per_char: 1,
            ..qcfg
        };
        let rep1 = query_epidx_index(&idx_path, &q_path, None, Some('田'), &qcfg_1).unwrap();
        assert_eq!(rep1.matches.len(), 3);
        let uniq_chars: HashSet<&str> = rep1.matches.iter().map(|m| m.char.as_str()).collect();
        assert_eq!(uniq_chars.len(), 3);
        assert_eq!(rep1.matches[0].char, "田");
        assert!(rep1.matches[0].score > rep1.matches[1].score);
    }

    #[test]
    fn test_ensemble_single_view_standout_beats_3view_distractor() {
        let weight_sum: f32 = ENSEMBLE_VIEWS.iter().map(|&(_, w)| w).sum();
        let max_rrf = weight_sum / (ENSEMBLE_RRF_K + 1.0);

        // Unanimous #1 across all 3 views still normalizes to exactly 1.0
        let unanimous_1 = compute_ensemble_fused_score(max_rrf, max_rrf, 1);
        assert!(
            (unanimous_1 - 1.0).abs() < 1e-5,
            "unanimous #1 must normalize to 1.0, got {unanimous_1}"
        );

        // #3 3-view consensus
        let consensus_3_rrf = weight_sum / (ENSEMBLE_RRF_K + 3.0);
        let consensus_3 = compute_ensemble_fused_score(consensus_3_rrf, max_rrf, 3);

        // #8 single-view standout in the lightest view (`strip`, weight 0.65) and absent from balanced & quad
        let strip_w = ENSEMBLE_VIEWS[2].1;
        let standout_8_rrf = strip_w / (ENSEMBLE_RRF_K + 8.0);
        let standout_8 = compute_ensemble_fused_score(standout_8_rrf, max_rrf, 8);

        // #12 single-view standout in `strip` (weight 0.65)
        let standout_12_rrf = strip_w / (ENSEMBLE_RRF_K + 12.0);
        let standout_12 = compute_ensemble_fused_score(standout_12_rrf, max_rrf, 12);

        // #45 generic distractor across all 3 views
        let distractor_45_rrf = weight_sum / (ENSEMBLE_RRF_K + 45.0);
        let distractor_45 = compute_ensemble_fused_score(distractor_45_rrf, max_rrf, 45);

        // #40 generic distractor across all 3 views
        let distractor_40_rrf = weight_sum / (ENSEMBLE_RRF_K + 40.0);
        let distractor_40 = compute_ensemble_fused_score(distractor_40_rrf, max_rrf, 40);

        assert!(
            consensus_3 > standout_8,
            "#3 3-view consensus ({consensus_3:.4}) must beat #8 single-view standout ({standout_8:.4})"
        );
        assert!(
            standout_8 > distractor_45,
            "#8 single-view standout ({standout_8:.4}) must beat #45 3-view distractor ({distractor_45:.4})"
        );
        assert!(
            standout_12 > distractor_40,
            "#12 single-view standout ({standout_12:.4}) must beat #40 3-view distractor ({distractor_40:.4})"
        );
        assert!(standout_8 > 0.0 && standout_8 <= 1.0);
        assert!(consensus_3 > 0.0 && consensus_3 <= 1.0);
    }

    #[test]
    fn test_merge_variants_consensus_freq_and_max_per_char() {
        // Book 1 encodes 寶 (U+5BF6), Book 2 encodes orthographic variant 寳 (U+5BF3) with a
        // slightly perturbed shape (distinct mask_hash) so dedup_identical doesn't collapse them.
        let make_perturbed_window4 = || -> Vec<u8> {
            let mut img = RgbImage::from_pixel(64, 64, Rgb([245, 240, 232]));
            let ink = Rgb([20, 20, 20]);
            for y in 9..55 {
                for x in 11..15 {
                    img.put_pixel(x, y, ink);
                }
                for x in 49..53 {
                    img.put_pixel(x, y, ink);
                }
                for x in 30..34 {
                    img.put_pixel(x, y, ink);
                }
            }
            for x in 11..53 {
                for y in 9..13 {
                    img.put_pixel(x, y, ink);
                }
                for y in 30..34 {
                    img.put_pixel(x, y, ink);
                }
                for y in 51..55 {
                    img.put_pixel(x, y, ink);
                }
            }
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
                .unwrap();
            bytes
        };

        let dir = tempdir().unwrap();
        let z1 = dir.path().join("TE00001.zip");
        let z2 = dir.path().join("TE00005.zip");
        {
            let f = File::create(&z1).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00001/characters/U+5BF6/001.png", opts) // 寶
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.start_file("TE00001/characters/U+4E42/002.png", opts) // 乂
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x")).unwrap();
            zw.start_file("TE00001/characters/U+5DE5/003.png", opts) // 工
                .unwrap();
            zw.write_all(&make_glyph_png("i_bar")).unwrap();
            zw.finish().unwrap();
        }
        {
            let f = File::create(&z2).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00005/characters/U+5BF3/001.png", opts) // 寳 (orthographic variant of 寶)
                .unwrap();
            zw.write_all(&make_perturbed_window4()).unwrap();
            zw.start_file("TE00005/characters/U+4E42/002.png", opts) // 乂
                .unwrap();
            zw.write_all(&make_glyph_png("cross_x")).unwrap();
            zw.start_file("TE00005/characters/U+5DE5/003.png", opts) // 工
                .unwrap();
            zw.write_all(&make_glyph_png("i_bar")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("variants.epidx");
        build_epidx_index(&[z1, z2], &idx_path, &BuildIndexConfig::default()).unwrap();

        let q_path = dir.path().join("q_window4.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        // 1. Without --merge-variants: 寶 and 寳 are treated as separate headwords ->
        //    no cross-book consensus between them, and max_per_char=1 emits BOTH 寶 and 寳.
        let cfg_off = QueryIndexConfig {
            top_k: 6,
            max_per_char: 1,
            merge_variants: false,
            dedup_identical: false,
            angles: vec![0.0],
            multi_aspect: false,
            ..Default::default()
        };
        let rep_off = query_epidx_index(&idx_path, &q_path, None, Some('寶'), &cfg_off).unwrap();
        assert!(!rep_off.merge_variants);
        assert_eq!(rep_off.matches[0].char, "寶");
        assert_eq!(rep_off.matches[1].char, "寳");
        assert!(
            rep_off.matches[0].consensus_boost.unwrap_or(0.0).abs() < 1e-6,
            "without --merge-variants, split 寶/寳 should not corroborate each other"
        );

        // 2. With --merge-variants: 寶 (Book 1) and 寳 (Book 2) corroborate each other in Stage 3
        //    consensus AND max_per_char=1 collapses them to 1 slot while preserving exact citation.
        let cfg_on = QueryIndexConfig {
            merge_variants: true,
            ..cfg_off.clone()
        };
        let rep_on = query_epidx_index(&idx_path, &q_path, None, Some('寶'), &cfg_on).unwrap();
        assert!(rep_on.merge_variants);
        assert_eq!(rep_on.matches[0].char, "寶");
        assert_eq!(rep_on.matches[0].codepoint, "U+5BF6");
        assert!(
            rep_on.matches[0].consensus_boost.unwrap_or(0.0) > 0.0,
            "with --merge-variants, 寶 and 寳 across distinct books must yield positive consensus boost"
        );
        // Second match must NOT be 寳 because max_per_char=1 groups 寶 and 寳 together!
        assert_ne!(rep_on.matches[1].char, "寳");

        // 3. With --merge-variants + max_per_char=2: both entries are returned with their exact
        //    original source-book char & codepoint citations preserved (寶 U+5BF6 & 寳 U+5BF3)!
        let cfg_on_2 = QueryIndexConfig {
            max_per_char: 2,
            ..cfg_on.clone()
        };
        let rep_on_2 = query_epidx_index(&idx_path, &q_path, None, Some('寶'), &cfg_on_2).unwrap();
        let top2_pairs: HashSet<(&str, &str)> = rep_on_2
            .matches
            .iter()
            .take(2)
            .map(|h| (h.char.as_str(), h.codepoint.as_str()))
            .collect();
        assert!(top2_pairs.contains(&("寶", "U+5BF6")));
        assert!(top2_pairs.contains(&("寳", "U+5BF3")));

        // 4. --min-book-freq 2: without --merge-variants, 寶/寳 are dropped (1 book each);
        //    with --merge-variants, their combined book count is 2 so both survive!
        let cfg_freq_off = QueryIndexConfig {
            min_book_freq: 2,
            merge_variants: false,
            ..cfg_off.clone()
        };
        let rep_freq_off =
            query_epidx_index(&idx_path, &q_path, None, None, &cfg_freq_off).unwrap();
        assert!(rep_freq_off
            .matches
            .iter()
            .all(|h| h.char != "寶" && h.char != "寳"));

        let cfg_freq_on = QueryIndexConfig {
            min_book_freq: 2,
            merge_variants: true,
            ..cfg_off.clone()
        };
        let rep_freq_on = query_epidx_index(&idx_path, &q_path, None, None, &cfg_freq_on).unwrap();
        assert_eq!(rep_freq_on.matches[0].char, "寶");
        assert_eq!(rep_freq_on.headwords_kept, 3);

        // 5. --mode ensemble + --merge-variants + max_per_char=1 groups 寶/寳 under one headword
        let cfg_ens = QueryIndexConfig {
            mode: IndexQueryMode::Ensemble,
            max_per_char: 1,
            merge_variants: true,
            ..cfg_off
        };
        let rep_ens = query_epidx_index(&idx_path, &q_path, None, Some('寶'), &cfg_ens).unwrap();
        assert_eq!(rep_ens.matches[0].char, "寶");
        assert!(rep_ens.matches.iter().all(|h| h.char != "寳"));
    }

    #[test]
    fn test_dual_binarize_save_mask_and_contact_sheet_provenance() {
        let dir = tempdir().unwrap();
        let zip_path = dir.path().join("TE00002.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file("TE00002/characters/U+4F5C/001.png", opts)
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("prov.epidx");
        build_epidx_index(&[zip_path], &idx_path, &BuildIndexConfig::default()).unwrap();

        let q_path = dir.path().join("q_zuo.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        let single_mask = dir.path().join("mask_single.png");
        let dual_mask = dir.path().join("mask_dual.png");
        let sheet_path = dir.path().join("sheet_dual.png");

        let cfg_single = QueryIndexConfig {
            angles: vec![0.0],
            multi_aspect: false,
            dual_binarize: false,
            save_mask: Some(single_mask.clone()),
            ..Default::default()
        };
        query_epidx_index(&idx_path, &q_path, None, None, &cfg_single).unwrap();

        let cfg_dual = QueryIndexConfig {
            angles: vec![0.0],
            multi_aspect: false,
            dual_binarize: true,
            save_mask: Some(dual_mask.clone()),
            ..Default::default()
        };
        let rep_dual = query_epidx_index(&idx_path, &q_path, None, None, &cfg_dual).unwrap();

        let im_single = image::open(&single_mask).unwrap().to_rgb8();
        let im_dual = image::open(&dual_mask).unwrap().to_rgb8();
        assert_eq!(im_dual.width(), im_single.width());
        assert!(
            im_dual.height() > im_single.height() + 240,
            "dual-binarize --save-mask must render a 2-row 4-panel preview ({} vs {})",
            im_dual.height(),
            im_single.height()
        );

        let hit = &rep_dual.matches[0];
        assert_eq!(format_index_tile_provenance(hit, false), "TE00002");
        let dual_tag = format_index_tile_provenance(hit, true);
        assert!(
            dual_tag == "[raw] TE00002" || dual_tag == "[dog] TE00002",
            "expected [raw]/[dog] TE00002 provenance tag, got {dual_tag}"
        );

        render_index_contact_sheet_with_options(
            &q_path,
            &rep_dual.matches,
            &sheet_path,
            4,
            rep_dual.dual_binarize,
        )
        .unwrap();
        assert!(sheet_path.exists());
    }

    #[test]
    fn test_soft_and_tri_binarize_close_radius_save_mask_and_fair_consensus() {
        let dir = tempdir().unwrap();
        let zip_a = dir.path().join("TE00001.zip");
        let zip_b = dir.path().join("TE00002.zip");
        for (zp, bid) in [(&zip_a, "TE00001"), (&zip_b, "TE00002")] {
            let f = File::create(zp).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file(format!("{bid}/characters/U+4F5C/001.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.start_file(format!("{bid}/characters/U+5341/001.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross")).unwrap();
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("tri.epidx");
        build_epidx_index(&[zip_a, zip_b], &idx_path, &BuildIndexConfig::default()).unwrap();

        let index = EpidxIndex::load_from_path(&idx_path).unwrap();
        let all_idx: Vec<usize> = (0..index.len()).collect();
        let totals = compute_total_books_by_cp(&index, &all_idx, false);
        assert_eq!(totals.get(&0x4F5C), Some(&2));
        assert_eq!(totals.get(&0x5341), Some(&2));

        let q_path = dir.path().join("q_window.png");
        std::fs::write(&q_path, make_glyph_png("window4")).unwrap();

        // 1. Single-pass --soft-binarize + --close-radius 1
        let cfg_soft = QueryIndexConfig {
            angles: vec![0.0],
            multi_aspect: false,
            preprocess: PreprocessConfig {
                soft_binarize: true,
                close_radius: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let rep_soft = query_epidx_index(&idx_path, &q_path, None, Some('作'), &cfg_soft).unwrap();
        assert!(rep_soft.soft_binarize);
        assert!(!rep_soft.tri_binarize);
        assert_eq!(rep_soft.close_radius, 1);
        assert_eq!(rep_soft.matches[0].char, "作");
        assert_eq!(rep_soft.matches[0].binarize_mode.as_deref(), Some("soft"));
        assert_eq!(
            format_index_tile_provenance(&rep_soft.matches[0], true),
            format!("[soft] {}", rep_soft.matches[0].book_id)
        );

        // 2. --tri-binarize renders a 3-row 6-panel --save-mask preview
        let dual_mask = dir.path().join("mask_dual.png");
        let tri_mask = dir.path().join("mask_tri.png");
        let tri_sheet = dir.path().join("sheet_tri.png");

        let cfg_dual = QueryIndexConfig {
            angles: vec![0.0],
            multi_aspect: false,
            dual_binarize: true,
            save_mask: Some(dual_mask.clone()),
            ..Default::default()
        };
        query_epidx_index(&idx_path, &q_path, None, None, &cfg_dual).unwrap();

        let cfg_tri = QueryIndexConfig {
            angles: vec![0.0],
            multi_aspect: false,
            tri_binarize: true,
            save_mask: Some(tri_mask.clone()),
            ..Default::default()
        };
        let rep_tri = query_epidx_index(&idx_path, &q_path, None, Some('作'), &cfg_tri).unwrap();
        assert!(rep_tri.tri_binarize);
        assert_eq!(rep_tri.matches[0].char, "作");
        assert!(matches!(
            rep_tri.matches[0].binarize_mode.as_deref(),
            Some("raw") | Some("dog") | Some("soft")
        ));

        let im_dual = image::open(&dual_mask).unwrap().to_rgb8();
        let im_tri = image::open(&tri_mask).unwrap().to_rgb8();
        assert_eq!(im_tri.width(), im_dual.width());
        assert!(
            im_tri.height() > im_dual.height() + 240,
            "tri-binarize --save-mask must render a 3-row 6-panel preview ({} vs {})",
            im_tri.height(),
            im_dual.height()
        );

        render_index_contact_sheet_with_options(
            &q_path,
            &rep_tri.matches,
            &tri_sheet,
            4,
            rep_tri.tri_binarize,
        )
        .unwrap();
        assert!(tri_sheet.exists());
    }

    #[test]
    fn test_epinet_build_neural_index_hybrid_and_neural_only() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repvgg_model = manifest_dir.join("../models/epinet_repvgg_tiny_int8.safetensors");
        let convnext_model = manifest_dir.join("../models/epinet_convnextv2_micro_int8.safetensors");
        if !repvgg_model.exists() || !convnext_model.exists() {
            return;
        }

        let dir = tempdir().unwrap();
        let zip_a = dir.path().join("TE00001.zip");
        let zip_b = dir.path().join("TE00002.zip");
        for (zp, bid) in [(&zip_a, "TE00001"), (&zip_b, "TE00002")] {
            let f = File::create(zp).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            zw.start_file(format!("{bid}/characters/U+4F5C/001.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("window4")).unwrap();
            zw.start_file(format!("{bid}/characters/U+5341/001.png"), opts)
                .unwrap();
            zw.write_all(&make_glyph_png("cross")).unwrap();
            zw.finish().unwrap();
        }

        let epidx_path = dir.path().join("test.epidx");
        let epin_rep = dir.path().join("test_rep.epin");
        let epin_cnx = dir.path().join("test_cnx.epin");
        let zips = vec![zip_a, zip_b];

        build_epidx_index(&zips, &epidx_path, &BuildIndexConfig::default()).unwrap();
        let rep_build = crate::epinet::build_neural_index(
            &repvgg_model,
            &zips,
            &epin_rep,
            &crate::epinet::BuildNeuralIndexConfig::default(),
        )
        .unwrap();
        assert_eq!(rep_build.format, "EPIN0001");
        assert_eq!(rep_build.arch, "repvgg_tiny");
        assert_eq!(rep_build.valid_entries, 4);

        let cnx_build = crate::epinet::build_neural_index(
            &convnext_model,
            &zips,
            &epin_cnx,
            &crate::epinet::BuildNeuralIndexConfig::default(),
        )
        .unwrap();
        assert_eq!(cnx_build.arch, "convnextv2_micro");
        assert_eq!(cnx_build.valid_entries, 4);

        let q_path = dir.path().join("q_cross.png");
        std::fs::write(&q_path, make_glyph_png("cross")).unwrap();

        // 1. Baseline EPIDX004 without neural flags preserves backwards-compatible JSON
        let base_rep = query_epidx_index(
            &epidx_path,
            &q_path,
            None,
            Some('十'),
            &QueryIndexConfig {
                angles: vec![0.0],
                multi_aspect: false,
                ..Default::default()
            },
        )
        .unwrap();
        let base_json = serde_json::to_string(&base_rep).unwrap();
        assert!(!base_json.contains("neural_score"));
        assert!(!base_json.contains("neural_weight"));
        assert!(!base_json.contains("neural_only"));

        // 2. Pure --neural-only 2-model diversity ensemble
        let neural_only_rep = query_neural_only(
            &q_path,
            None,
            Some('十'),
            &QueryIndexConfig {
                neural_models: vec![repvgg_model.clone(), convnext_model.clone()],
                neural_indices: vec![epin_rep.clone(), epin_cnx.clone()],
                neural_only: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(neural_only_rep.neural_only);
        assert_eq!(neural_only_rep.neural_models.len(), 2);
        assert_eq!(neural_only_rep.matches[0].char, "十");
        assert!(neural_only_rep.matches[0].neural_score.is_some());

        // 3. Hybrid EPIDX004 + 2-model EpiNet z-score fusion
        let hyb_rep = query_epidx_index(
            &epidx_path,
            &q_path,
            None,
            Some('十'),
            &QueryIndexConfig {
                angles: vec![0.0],
                multi_aspect: false,
                neural_models: vec![repvgg_model, convnext_model],
                neural_indices: vec![epin_rep, epin_cnx],
                neural_weight: 0.78,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!hyb_rep.neural_only);
        assert_eq!(hyb_rep.neural_weight, Some(0.78));
        assert_eq!(hyb_rep.matches[0].char, "十");
        assert!(hyb_rep.matches[0].neural_score.is_some());
    }

    fn make_synthetic_epidx_for_lookup(
        entries: &[(u32, u16, &str, f32)],
        books: &[(&str, &str)],
        zips: &[&str],
    ) -> EpidxIndex {
        let mut codepoint = Vec::with_capacity(entries.len());
        let mut book_idx = Vec::with_capacity(entries.len());
        let mut zip_idx = Vec::with_capacity(entries.len());
        let mut member_offset = Vec::with_capacity(entries.len());
        let mut member_len = Vec::with_capacity(entries.len());
        let mut member_pool = Vec::new();
        let mut aspect_q = Vec::with_capacity(entries.len());

        for &(cp, bi, mem, asp) in entries {
            codepoint.push(cp);
            book_idx.push(bi);
            zip_idx.push(0);
            member_offset.push(member_pool.len() as u32);
            member_len.push(mem.len() as u16);
            member_pool.extend_from_slice(mem.as_bytes());
            aspect_q.push((asp * 1000.0).round() as u16);
        }

        EpidxIndex {
            books: books
                .iter()
                .map(|&(id, name)| (id.to_string(), name.to_string()))
                .collect(),
            zips: zips.iter().map(|&z| z.to_string()).collect(),
            member_pool,
            book_idx,
            zip_idx,
            codepoint,
            member_offset,
            member_len,
            aspect_q,
            mask_hash: vec![0; entries.len()],
            pyramid_q: Vec::new(),
            pyramid_scale: Vec::new(),
            hog245_u4: Vec::new(),
            hog245_scale: Vec::new(),
            topo_q: Vec::new(),
            topo_scale: Vec::new(),
            quad_q: Vec::new(),
            quad_scales: Vec::new(),
            quad_mask: Vec::new(),
            strip_q: Vec::new(),
            strip_scales: Vec::new(),
            strip_mask: Vec::new(),
            skel32_bits: Vec::new(),
            graphs: Vec::new(),
        }
    }

    #[test]
    fn test_epidx_exemplar_lookup_matches_linear_scan() {
        let entries = vec![
            (0x4E00, 0, "b0_one_0.png", 1.0),
            (0x6539, 0, "b0_kai_0.png", 0.9),
            (0x6539, 1, "b1_kai_0.png", 0.8),
            (0x6539, 1, "b1_kai_1.png", 0.7), // duplicate (cp, book) -> must keep first
            (0x5341, 2, "b2_ten_0.png", 1.2),
        ];
        let books = [("B0", "Book 0"), ("B1", "Book 1"), ("B2", "Book 2")];
        let zips = ["sample.zip"];
        let idx = make_synthetic_epidx_for_lookup(&entries, &books, &zips);
        let lut = EpidxExemplarLookup::build(&idx);

        // Exact (cp, book_id) match returns the first entry for that pair
        assert_eq!(
            lut.get(0x6539, "B1"),
            Some(("sample.zip".to_string(), "b1_kai_0.png".to_string(), 0.8))
        );
        // Existing cp with absent book_id falls back to first exemplar of that cp
        assert_eq!(
            lut.get(0x6539, "B2"),
            Some(("sample.zip".to_string(), "b0_kai_0.png".to_string(), 0.9))
        );
        // Unknown book_id falls back to first exemplar of that cp
        assert_eq!(
            lut.get(0x5341, "UNKNOWN"),
            Some(("sample.zip".to_string(), "b2_ten_0.png".to_string(), 1.2))
        );
        // Absent codepoint returns None
        assert_eq!(lut.get(0x9999, "B0"), None);
    }

    #[test]
    fn test_zscore_by_book_shrinks_small_books_toward_global() {
        // Book 0 (large, 400 entries): mean=0.5, spread +-0.1
        // Book 1 (small, 5 entries): extreme shifted mean=0.9, tiny spread -> must shrink strongly toward global
        let mut entries = Vec::new();
        let mut raw_vals = Vec::new();
        for i in 0..400 {
            let v = if i % 2 == 0 { 0.4f32 } else { 0.6f32 };
            entries.push((0x4E00 + i as u32, 0u16, "m.png", 1.0f32));
            raw_vals.push(v);
        }
        for i in 0..5 {
            entries.push((0x5000 + i as u32, 1u16, "m.png", 1.0f32));
            raw_vals.push(0.90f32 + (i as f32) * 0.001);
        }
        let idx = make_synthetic_epidx_for_lookup(
            &entries,
            &[("B0", "Large"), ("B1", "Small")],
            &["z.zip"],
        );
        let active: Vec<usize> = (0..entries.len()).collect();
        let (_cals, zs) = zscore_by_book(&active, &raw_vals, &idx);

        // Without shrinkage, book 1's value 0.904 would get z ~ +1.4 on a tiny std=0.0014.
        // With shrinkage toward global (mean~0.505, std~0.11), 0.904 stays strongly positive
        // (and not flattened to 0 by book-only mean subtraction!).
        let small_last_z = zs[404];
        assert!(
            small_last_z > 2.5,
            "shrunk small-book high score should stay strongly positive vs global, got z={small_last_z}"
        );
        // Large book entries (0.4 and 0.6) should remain symmetric around ~0
        assert!(zs[0] < -0.7 && zs[1] > 0.7);
    }

    #[test]
    fn test_trimmed_mean_std_floor_resists_outliers() {
        let mut vals = vec![1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9];
        let (mu_clean, sd_clean, _) = mean_std_floor(&vals);
        // Inject an extreme rank-1 outlier
        vals.push(25.0);
        let (mu_raw, sd_raw, _) = mean_std_floor(&vals);
        let (mu_trim, sd_trim, floor_trim) = trimmed_mean_std_floor(&vals, 0.15);

        assert!(sd_raw > sd_clean * 15.0);
        assert!(
            (mu_trim - mu_clean).abs() < (mu_raw - mu_clean).abs() * 0.2,
            "trimmed mean {mu_trim} should be far closer to clean {mu_clean} than raw {mu_raw}"
        );
        assert!(
            sd_trim < sd_clean * 1.5,
            "trimmed std {sd_trim} should resist outlier (clean={sd_clean}, raw={sd_raw})"
        );
        assert!(floor_trim < 1.0);
    }

    #[test]
    fn test_fuse_epidx_and_neural_does_not_fallback_to_unfused_rank() {
        let idx = make_synthetic_epidx_for_lookup(
            &[(0x4E00, 0, "a.png", 1.0), (0x4E01, 0, "b.png", 1.0)],
            &[("B0", "Book 0")],
            &["z.zip"],
        );
        let epidx_res = QueryIndexResult {
            query: "q.png".to_string(),
            query_name: "q.png".to_string(),
            duplicates_collapsed: 0,
            // Pretend Stage-1/2 reported rank 12 for expected='十' even though it's absent from matches
            expected_rank: Some(crate::codh::ExpectedRankInfo {
                char: "十".to_string(),
                codepoint: "U+5341".to_string(),
                rank: 12,
                raw_rank: 12,
                distinct_char_rank: 12,
                score: 0.5,
                z_score: None,
                book_id: "B0".to_string(),
                book_name: "Book 0".to_string(),
                mirrored: false,
                angle: 0.0,
            }),
            matches: vec![IndexHit {
                char: "一".to_string(),
                codepoint: "U+4E00".to_string(),
                book_id: "B0".to_string(),
                book_name: "Book 0".to_string(),
                zip_path: "z.zip".to_string(),
                member: "a.png".to_string(),
                score: 0.8,
                z_score: None,
                coarse_score: 0.8,
                hog245_score: None,
                fgw_score: None,
                chamfer_score: None,
                elastic_quad_score: None,
                consensus_boost: None,
                krec_score: None,
                neural_score: None,
                binarize_mode: None,
                aspect: 1.0,
                mirrored: false,
                angle: 0.0,
                aliases: Vec::new(),
                mask_hash: 0,
            }],
        };
        let neural_hits = vec![NeuralHeadwordHit {
            group_cp: 0x4E01,
            codepoint: 0x4E01,
            char: "丁".to_string(),
            book_id: "B0".to_string(),
            book_name: "Book 0".to_string(),
            score: 0.9,
            csls_score: 0.9,
            cosine_score: 0.9,
            consensus_boost: 0.0,
            supporting_books: 1,
            mirrored: false,
        }];
        let fused = fuse_epidx_and_neural(
            epidx_res,
            neural_hits,
            &idx,
            Some('十'),
            &QueryIndexConfig::default(),
        );
        // Must NOT leak the un-fused expected_rank=Some(12)
        assert!(fused.expected_rank.is_none());
    }
}
