//! Pure-Rust EpiNet neural inference (`RepVGG-Tiny`, `ConvNeXtV2-Micro`, & `EpiFourierIDSLoop`),
//! zero-dependency Safetensors (`F32` / `F16` / per-channel `I8`) loader, compact `.epin`
//! (`EPIN0001`) binary embedding sidecar format, and CSLS + Fair Empirical-Bayes neural retrieval.

use crate::codh::{find_book_id, parse_codh_member, resolve_codh_book_label, ParsedCodhMember};
use crate::preprocess::{
    binarize_glyph, extract_min_rgb, load_image_bytes, mask_hash_fnv1a, tight_bbox, BinarizeConfig,
    BinaryMask,
};
use crate::rerank::{apply_multibook_consensus_fair, DEFAULT_CONSENSUS_K_REF};
use crate::topo::{prepare_topo_canvas_and_skeleton, TOPO_CANVAS_SIZE};
use crate::variants::canonical_variant_codepoint;
use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zip::ZipArchive;

/// Binary magic header for compact `.epin` neural embedding sidecar format version 1.
pub const EPIN_MAGIC: [u8; 8] = *b"EPIN0001";
/// Fixed output embedding dimensionality of EpiNet encoders.
pub const EPINET_EMBED_DIM: usize = 128;
/// Default per-query z-score fusion weight for EpiNet when combined with `EPIDX004`.
pub const DEFAULT_NEURAL_WEIGHT: f32 = 0.78;
/// Default consensus boost weight for neural CSLS Fair Empirical-Bayes multi-book consensus.
pub const DEFAULT_NEURAL_CONSENSUS_WEIGHT: f32 = 0.035;

const CSLS_ANCHOR_COUNT: usize = 4096;
const CSLS_TOP_K: usize = 10;
const CSLS_CANDIDATE_POOL: usize = 2000;
const NEURAL_RERANK_POOL: usize = 500;
const CSLS_ANCHOR_SEED: u64 = 42;

/// Supported EpiNet backbone architectures (auto-detected from safetensors keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum EpiNetArch {
    RepVggTiny = 1,
    ConvNeXtV2Micro = 2,
    FourierIdsLoop = 3,
}

impl EpiNetArch {
    #[inline]
    pub const fn arch_id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::RepVggTiny),
            2 => Some(Self::ConvNeXtV2Micro),
            3 => Some(Self::FourierIdsLoop),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RepVggTiny => "repvgg_tiny",
            Self::ConvNeXtV2Micro => "convnextv2_micro",
            Self::FourierIdsLoop => "fourier_ids_loop",
        }
    }
}

// ============================================================================
// 1. Zero-Dependency Safetensors Reader + IEEE-754 F16 Decoder
// ============================================================================

/// Convert an IEEE-754 binary16 (`f16`) bit pattern to `f32` in pure Rust.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e: i32 = -14;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// Decoded FP32 tensor loaded from a `.safetensors` file.
#[derive(Clone, Debug)]
pub struct Safetensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn decode_float_tensor(raw: &[u8], dtype: &str, expected_elems: usize, name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            if raw.len() != expected_elems * 4 {
                return Err(anyhow!(
                    "tensor '{name}' F32 byte length mismatch: got {}, expected {}",
                    raw.len(),
                    expected_elems * 4
                ));
            }
            let mut out = Vec::with_capacity(expected_elems);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        "F16" => {
            if raw.len() != expected_elems * 2 {
                return Err(anyhow!(
                    "tensor '{name}' F16 byte length mismatch: got {}, expected {}",
                    raw.len(),
                    expected_elems * 2
                ));
            }
            let mut out = Vec::with_capacity(expected_elems);
            for c in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        other => Err(anyhow!("unsupported float tensor dtype '{other}' for '{name}'")),
    }
}

/// Load a `.safetensors` file from raw bytes, transparently converting `F16` and symmetric
/// per-output-channel `I8` (+ `<key>.scale`) weights into FP32 tensors.
pub fn load_safetensors_bytes(bytes: &[u8]) -> Result<HashMap<String, Safetensor>> {
    if bytes.len() < 8 {
        return Err(anyhow!("truncated safetensors file (< 8 bytes)"));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("safetensors header length overflow"))?;
    if data_start > bytes.len() {
        return Err(anyhow!(
            "safetensors header length ({header_len}) exceeds file size ({})",
            bytes.len()
        ));
    }
    let header_str = std::str::from_utf8(&bytes[8..data_start])
        .context("safetensors header is not valid UTF-8")?;
    let raw_map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(header_str).context("invalid safetensors JSON header")?;

    let payload = &bytes[data_start..];
    let mut metas: HashMap<String, TensorMeta> = HashMap::with_capacity(raw_map.len());
    for (k, v) in raw_map {
        if k == "__metadata__" {
            continue;
        }
        let meta: TensorMeta = serde_json::from_value(v)
            .with_context(|| format!("invalid tensor metadata for '{k}'"))?;
        let [s, e] = meta.data_offsets;
        if s > e || e > payload.len() {
            return Err(anyhow!(
                "safetensors data_offsets [{s}, {e}] out of bounds for '{k}' (payload {} B)",
                payload.len()
            ));
        }
        metas.insert(k, meta);
    }

    // Decode companion `.scale` tensors first
    let mut scales: HashMap<String, Vec<f32>> = HashMap::new();
    for (k, meta) in &metas {
        if k.ends_with(".scale") {
            let elems: usize = meta.shape.iter().copied().product();
            let raw = &payload[meta.data_offsets[0]..meta.data_offsets[1]];
            let vals = decode_float_tensor(raw, &meta.dtype, elems, k)?;
            scales.insert(k.clone(), vals);
        }
    }

    let mut out: HashMap<String, Safetensor> = HashMap::with_capacity(metas.len());
    for (k, meta) in &metas {
        if k.ends_with(".scale") {
            continue;
        }
        let elems: usize = meta.shape.iter().copied().product();
        let raw = &payload[meta.data_offsets[0]..meta.data_offsets[1]];
        let data = match meta.dtype.as_str() {
            "F32" | "F16" => decode_float_tensor(raw, &meta.dtype, elems, k)?,
            "I8" => {
                if raw.len() != elems {
                    return Err(anyhow!(
                        "tensor '{k}' I8 byte length mismatch: got {}, expected {elems}",
                        raw.len()
                    ));
                }
                let scale_key = format!("{k}.scale");
                if let Some(sc) = scales.get(&scale_key) {
                    if sc.is_empty() || elems % sc.len() != 0 {
                        return Err(anyhow!(
                            "incompatible scale length {} for tensor '{k}' with {elems} elements",
                            sc.len()
                        ));
                    }
                    let stride = elems / sc.len();
                    let mut dec = Vec::with_capacity(elems);
                    for (i, &b) in raw.iter().enumerate() {
                        dec.push((b as i8 as f32) * sc[i / stride]);
                    }
                    dec
                } else {
                    raw.iter().map(|&b| b as i8 as f32).collect()
                }
            }
            other => {
                return Err(anyhow!(
                    "unsupported safetensors dtype '{other}' for tensor '{k}'"
                ));
            }
        };
        out.insert(
            k.clone(),
            Safetensor {
                shape: meta.shape.clone(),
                data,
            },
        );
    }

    Ok(out)
}

/// Load a `.safetensors` model file from disk into dequantized FP32 tensors.
pub fn load_safetensors(path: &Path) -> Result<HashMap<String, Safetensor>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read safetensors file: {}", path.display()))?;
    load_safetensors_bytes(&bytes)
        .with_context(|| format!("failed to parse safetensors file: {}", path.display()))
}

// ============================================================================
// 2. Bit-Exact 4-Channel Geometric Input (64x64 -> 4x64x64 CHW)
// ============================================================================

#[inline]
fn pool3x3_max_avg(src: &[f32], h: usize, w: usize, max_out: &mut [f32], avg_out: &mut [f32]) {
    let inv9 = 1.0f32 / 9.0f32;
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut mx = 0.0f32;
            let mut sum = 0.0f32;
            for ny in y0..=y1 {
                let nr = ny * w;
                for nx in x0..=x1 {
                    let v = src[nr + nx];
                    if v > mx {
                        mx = v;
                    }
                    sum += v;
                }
            }
            max_out[row_off + x] = mx;
            avg_out[row_off + x] = sum * inv9;
        }
    }
}

#[inline]
fn chamfer_min3x3_step(src: &[f32], dst: &mut [f32], h: usize, w: usize) {
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut mn = 1e6f32;
            for ny in y0..=y1 {
                let nr = ny * w;
                for nx in x0..=x1 {
                    let v = src[nr + nx];
                    if v < mn {
                        mn = v;
                    }
                }
            }
            let cur = src[row_off + x];
            dst[row_off + x] = cur.min(mn + 1.0);
        }
    }
}

fn fill_base_4ch_geometric(
    canvas: &BinaryMask,
    skel: &BinaryMask,
    bg_steps: usize,
    fg_steps: usize,
    out: &mut [f32],
) {
    let h = canvas.height;
    let w = canvas.width;
    let hw = h * w;
    debug_assert_eq!(out.len(), 4 * hw);
    if hw == 0 {
        return;
    }

    // Ch 0: mask m
    for (dst, &px) in out[..hw].iter_mut().zip(canvas.data.iter()) {
        *dst = if px != 0 { 1.0 } else { 0.0 };
    }

    // Ch 1: soft_skel
    let mut s = vec![0.0f32; hw];
    for (dst, &px) in s.iter_mut().zip(skel.data.iter()) {
        *dst = if px != 0 { 1.0 } else { 0.0 };
    }
    let mut s_max = vec![0.0f32; hw];
    let mut s_avg = vec![0.0f32; hw];
    pool3x3_max_avg(&s, h, w, &mut s_max, &mut s_avg);
    for i in 0..hw {
        out[hw + i] = (0.55 * s[i] + 0.30 * s_max[i] + 0.15 * s_avg[i]).clamp(0.0, 1.0);
    }

    // Ch 2 & 3: L_inf chamfer SDF + background distance decay
    let mut d_bg = vec![0.0f32; hw];
    let mut d_fg = vec![0.0f32; hw];
    let mut tmp = vec![0.0f32; hw];
    for i in 0..hw {
        let is_fg = out[i] > 0.35;
        d_bg[i] = if is_fg { 0.0 } else { 6.0 };
        d_fg[i] = if is_fg { 4.0 } else { 0.0 };
    }
    for _ in 0..bg_steps {
        chamfer_min3x3_step(&d_bg, &mut tmp, h, w);
        std::mem::swap(&mut d_bg, &mut tmp);
    }
    for _ in 0..fg_steps {
        chamfer_min3x3_step(&d_fg, &mut tmp, h, w);
        std::mem::swap(&mut d_fg, &mut tmp);
    }

    let ch2 = 2 * hw;
    let ch3 = 3 * hw;
    for i in 0..hw {
        out[ch2 + i] = ((d_fg[i] - d_bg[i]) / 2.5).tanh();
        out[ch3 + i] = (-d_bg[i] / 2.0).exp();
    }
}

/// Build the bit-exact 4-channel geometric tensor `(4, H, W)` in CHW layout from a normalized
/// `64×64` binary mask `canvas` and its 1-px skeleton `skel`:
/// - Ch 0: binary mask `m` (`0.0` or `1.0`)
/// - Ch 1: `soft_skel = clamp(0.55 * s + 0.30 * max3x3(s) + 0.15 * avg3x3(s), 0, 1)`
/// - Ch 2: `sdf = tanh((d_fg - d_bg) / 2.5)` (4-pass L_inf bg chamfer + 3-pass L_inf fg chamfer)
/// - Ch 3: `decay = exp(-d_bg / 2.0)`
pub fn build_4ch_geometric_input(canvas: &BinaryMask, skel: &BinaryMask) -> Vec<f32> {
    let h = canvas.height;
    let w = canvas.width;
    debug_assert_eq!(h, skel.height);
    debug_assert_eq!(w, skel.width);
    let mut out = vec![0.0f32; 4 * h * w];
    fill_base_4ch_geometric(canvas, skel, 4, 3, &mut out);
    out
}

/// Build the bit-exact 6-channel geometric tensor `(6, H, W)` in CHW layout for `EpiFourierIDSLoop`:
/// - Ch 0..3: `[mask, soft_skel, sdf, decay]` with `sdf_steps = (6, 4)`
/// - Ch 4: `sobel_orient_mag = ((gx^2 - gy^2) / (gx^2 + gy^2 + 1e-4)) * clamp(sqrt(denom) * 0.25, 0, 1)`
/// - Ch 5: `skel_topo`: `1.0` junction (`deg >= 3`), `0.5` endpoint (`deg == 1`), `0.25` isolated (`deg == 0`), `0.0` otherwise
pub fn build_6ch_geometric_input(canvas: &BinaryMask, skel: &BinaryMask) -> Vec<f32> {
    let h = canvas.height;
    let w = canvas.width;
    debug_assert_eq!(h, skel.height);
    debug_assert_eq!(w, skel.width);
    let hw = h * w;
    let mut out = vec![0.0f32; 6 * hw];
    if hw == 0 {
        return out;
    }

    fill_base_4ch_geometric(canvas, skel, 6, 4, &mut out[..4 * hw]);

    let (base4, tail) = out.split_at_mut(4 * hw);
    let m_ch = &base4[..hw];
    let (ch4_out, ch5_out) = tail.split_at_mut(hw);
    let at_m = |y: isize, x: isize| -> f32 {
        if y < 0 || y >= h as isize || x < 0 || x >= w as isize {
            0.0
        } else {
            m_ch[y as usize * w + x as usize]
        }
    };
    let at_s = |y: isize, x: isize| -> f32 {
        if y < 0 || y >= h as isize || x < 0 || x >= w as isize {
            0.0
        } else if skel.data[y as usize * w + x as usize] != 0 {
            1.0
        } else {
            0.0
        }
    };

    for y in 0..h {
        let yi = y as isize;
        let row = y * w;
        for x in 0..w {
            let xi = x as isize;
            // Ch 4: zero-padded 3x3 Sobel orientation-weighted magnitude
            let tl = at_m(yi - 1, xi - 1);
            let tc = at_m(yi - 1, xi);
            let tr = at_m(yi - 1, xi + 1);
            let ml = at_m(yi, xi - 1);
            let mr = at_m(yi, xi + 1);
            let bl = at_m(yi + 1, xi - 1);
            let bc = at_m(yi + 1, xi);
            let br = at_m(yi + 1, xi + 1);
            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            let gx2 = gx * gx;
            let gy2 = gy * gy;
            let denom = gx2 + gy2 + 1e-4f32;
            let g_mag = (denom.sqrt() * 0.25f32).clamp(0.0, 1.0);
            ch4_out[row + x] = ((gx2 - gy2) / denom) * g_mag;

            // Ch 5: zero-padded 8-neighbor skeleton topology map
            if skel.data[row + x] != 0 {
                let nbr_sum = at_s(yi - 1, xi - 1)
                    + at_s(yi - 1, xi)
                    + at_s(yi - 1, xi + 1)
                    + at_s(yi, xi - 1)
                    + at_s(yi, xi + 1)
                    + at_s(yi + 1, xi - 1)
                    + at_s(yi + 1, xi)
                    + at_s(yi + 1, xi + 1);
                ch5_out[row + x] = if nbr_sum >= 3.0 {
                    1.0
                } else if (nbr_sum - 1.0).abs() < 0.1 {
                    0.5
                } else if nbr_sum < 0.1 {
                    0.25
                } else {
                    0.0
                };
            }
        }
    }

    out
}

// ============================================================================
// 3. Fast Pure-Rust Tensor Kernels (Packed-B 4x16 SGEMM, Conv, Norms, Pool)
// ============================================================================

/// Compute `C[M, N] = A[M, K] @ B[K, N] + bias[M]` (row-major) using a cache-friendly
/// 4×16 register-blocked kernel with L1-packed `B` strips for near-peak NEON/AVX FMA throughput.
#[allow(clippy::too_many_arguments)]
fn sgemm_bias(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k_dim: usize,
    n: usize,
    b_pack: &mut Vec<f32>,
) {
    debug_assert_eq!(a.len(), m * k_dim);
    debug_assert_eq!(b.len(), k_dim * n);
    debug_assert_eq!(bias.len(), m);
    debug_assert_eq!(c.len(), m * n);

    const NR: usize = 16;
    b_pack.resize(k_dim * NR, 0.0);

    let mut n0 = 0usize;
    while n0 + NR <= n {
        // Pack K x 16 panel of B contiguously so inner FMA loop runs out of L1 cache
        for k in 0..k_dim {
            let src = &b[k * n + n0..k * n + n0 + NR];
            let dst = &mut b_pack[k * NR..(k + 1) * NR];
            dst.copy_from_slice(src);
        }

        let mut m0 = 0usize;
        while m0 + 4 <= m {
            let mut acc0 = [bias[m0]; NR];
            let mut acc1 = [bias[m0 + 1]; NR];
            let mut acc2 = [bias[m0 + 2]; NR];
            let mut acc3 = [bias[m0 + 3]; NR];

            let a0_row = &a[m0 * k_dim..(m0 + 1) * k_dim];
            let a1_row = &a[(m0 + 1) * k_dim..(m0 + 2) * k_dim];
            let a2_row = &a[(m0 + 2) * k_dim..(m0 + 3) * k_dim];
            let a3_row = &a[(m0 + 3) * k_dim..(m0 + 4) * k_dim];

            for k in 0..k_dim {
                let bp: &[f32; NR] = b_pack[k * NR..(k + 1) * NR].try_into().unwrap();
                let av0 = a0_row[k];
                let av1 = a1_row[k];
                let av2 = a2_row[k];
                let av3 = a3_row[k];
                for j in 0..NR {
                    let bv = bp[j];
                    acc0[j] += av0 * bv;
                    acc1[j] += av1 * bv;
                    acc2[j] += av2 * bv;
                    acc3[j] += av3 * bv;
                }
            }

            c[m0 * n + n0..m0 * n + n0 + NR].copy_from_slice(&acc0);
            c[(m0 + 1) * n + n0..(m0 + 1) * n + n0 + NR].copy_from_slice(&acc1);
            c[(m0 + 2) * n + n0..(m0 + 2) * n + n0 + NR].copy_from_slice(&acc2);
            c[(m0 + 3) * n + n0..(m0 + 3) * n + n0 + NR].copy_from_slice(&acc3);
            m0 += 4;
        }
        while m0 < m {
            let mut acc = [bias[m0]; NR];
            let a_row = &a[m0 * k_dim..(m0 + 1) * k_dim];
            for k in 0..k_dim {
                let bp: &[f32; NR] = b_pack[k * NR..(k + 1) * NR].try_into().unwrap();
                let av = a_row[k];
                for j in 0..NR {
                    acc[j] += av * bp[j];
                }
            }
            c[m0 * n + n0..m0 * n + n0 + NR].copy_from_slice(&acc);
            m0 += 1;
        }
        n0 += NR;
    }

    // Handle any tail columns (n % 16 != 0)
    if n0 < n {
        let rem = n - n0;
        for m0 in 0..m {
            let a_row = &a[m0 * k_dim..(m0 + 1) * k_dim];
            let c_row = &mut c[m0 * n + n0..m0 * n + n];
            c_row.fill(bias[m0]);
            for k in 0..k_dim {
                let av = a_row[k];
                let b_row = &b[k * n + n0..k * n + n];
                for j in 0..rem {
                    c_row[j] += av * b_row[j];
                }
            }
        }
    }
}

/// Fast CHW `im2col` for `3×3` convolution with `pad = 1` and `stride in {1, 2}`.
fn im2col_3x3_pad1(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    stride: usize,
    col: &mut Vec<f32>,
) -> (usize, usize) {
    let ho = (h + 2 - 3) / stride + 1;
    let wo = (w + 2 - 3) / stride + 1;
    let n = ho * wo;
    let k_dim = c_in * 9;
    col.clear();
    col.resize(k_dim * n, 0.0);

    if stride == 1 {
        for c in 0..c_in {
            let x_c = &x[c * h * w..(c + 1) * h * w];
            for ky in 0..3usize {
                let ky_i = ky as isize - 1;
                for kx in 0..3usize {
                    let kx_i = kx as isize - 1;
                    let col_row = &mut col[(c * 9 + ky * 3 + kx) * n..(c * 9 + ky * 3 + kx + 1) * n];
                    let oh_start = if ky_i < 0 { 1 } else { 0 };
                    let oh_end = if ky_i > 0 { h - 1 } else { h };
                    let ox_start = if kx_i < 0 { 1 } else { 0 };
                    let ox_end = if kx_i > 0 { w - 1 } else { w };
                    let copy_len = ox_end - ox_start;
                    let ix_start = (ox_start as isize + kx_i) as usize;
                    for oh in oh_start..oh_end {
                        let ih = (oh as isize + ky_i) as usize;
                        let src = &x_c[ih * w + ix_start..ih * w + ix_start + copy_len];
                        let dst = &mut col_row[oh * wo + ox_start..oh * wo + ox_start + copy_len];
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
    } else {
        for c in 0..c_in {
            let x_c = &x[c * h * w..(c + 1) * h * w];
            for ky in 0..3usize {
                let ky_i = ky as isize - 1;
                for kx in 0..3usize {
                    let kx_i = kx as isize - 1;
                    let col_row = &mut col[(c * 9 + ky * 3 + kx) * n..(c * 9 + ky * 3 + kx + 1) * n];
                    for oh in 0..ho {
                        let ih = (oh * stride) as isize + ky_i;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let src_row = &x_c[ih as usize * w..(ih as usize + 1) * w];
                        let dst_row = &mut col_row[oh * wo..(oh + 1) * wo];
                        for (ow, dst) in dst_row.iter_mut().enumerate() {
                            let iw = (ow * stride) as isize + kx_i;
                            if iw >= 0 && iw < w as isize {
                                *dst = src_row[iw as usize];
                            }
                        }
                    }
                }
            }
        }
    }
    (ho, wo)
}

/// Fast CHW `im2col` for `2×2` stride-2 non-overlapping downsample convolution (`pad = 0`).
fn im2col_2x2_stride2(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    col: &mut Vec<f32>,
) -> (usize, usize) {
    let ho = h / 2;
    let wo = w / 2;
    let n = ho * wo;
    let k_dim = c_in * 4;
    col.clear();
    col.resize(k_dim * n, 0.0);

    for c in 0..c_in {
        let x_c = &x[c * h * w..(c + 1) * h * w];
        for ky in 0..2usize {
            for kx in 0..2usize {
                let col_row = &mut col[(c * 4 + ky * 2 + kx) * n..(c * 4 + ky * 2 + kx + 1) * n];
                for oh in 0..ho {
                    let src_row = &x_c[(oh * 2 + ky) * w..(oh * 2 + ky + 1) * w];
                    let dst_row = &mut col_row[oh * wo..(oh + 1) * wo];
                    for ow in 0..wo {
                        dst_row[ow] = src_row[ow * 2 + kx];
                    }
                }
            }
        }
    }
    (ho, wo)
}

/// Depthwise `7×7` (`pad = 3`, `stride = 1`) convolution in CHW layout.
fn dwconv_7x7_pad3(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    c: usize,
    h: usize,
    w: usize,
) {
    let hw = h * w;
    for ch in 0..c {
        let x_c = &x[ch * hw..(ch + 1) * hw];
        let w_c = &weight[ch * 49..(ch + 1) * 49];
        let o_c = &mut out[ch * hw..(ch + 1) * hw];
        o_c.fill(bias[ch]);

        for ky in 0..7usize {
            let dy = ky as isize - 3;
            let oh_start = (-dy).max(0) as usize;
            let oh_end = (h as isize - dy).min(h as isize).max(0) as usize;
            for kx in 0..7usize {
                let dx = kx as isize - 3;
                let wv = w_c[ky * 7 + kx];
                let ow_start = (-dx).max(0) as usize;
                let ow_end = (w as isize - dx).min(w as isize).max(0) as usize;
                if ow_start >= ow_end {
                    continue;
                }
                let span = ow_end - ow_start;
                let iw_start = (ow_start as isize + dx) as usize;
                for oh in oh_start..oh_end {
                    let ih = (oh as isize + dy) as usize;
                    let src = &x_c[ih * w + iw_start..ih * w + iw_start + span];
                    let dst = &mut o_c[oh * w + ow_start..oh * w + ow_start + span];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += wv * s;
                    }
                }
            }
        }
    }
}

/// In-place GroupNorm + ReLU over CHW tensor `(C, H, W)`.
fn group_norm_relu_in_place(
    x: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    c: usize,
    hw: usize,
    groups: usize,
) {
    let mut g = groups.min(c).max(1);
    while c % g != 0 {
        g -= 1;
    }
    let cpg = c / g;
    let group_elems = (cpg * hw) as f32;
    let inv_n = 1.0 / group_elems;

    for gi in 0..g {
        let c_start = gi * cpg;
        let slice = &mut x[c_start * hw..(c_start + cpg) * hw];
        let mut sum = 0.0f32;
        for &v in slice.iter() {
            sum += v;
        }
        let mean = sum * inv_n;
        let mut var_sum = 0.0f32;
        for &v in slice.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_n + 1e-5f32).sqrt();
        for ci in 0..cpg {
            let ch = c_start + ci;
            let scale = inv_std * weight[ch];
            let shift = bias[ch] - mean * scale;
            let ch_slice = &mut slice[ci * hw..(ci + 1) * hw];
            for v in ch_slice.iter_mut() {
                let y = *v * scale + shift;
                *v = if y > 0.0 { y } else { 0.0 };
            }
        }
    }
}

/// Channel-wise LayerNorm2d (`eps = 1e-6`) in CHW layout `(C, HW)`.
fn layer_norm_2d_in_place(x: &mut [f32], weight: &[f32], bias: &[f32], c: usize, hw: usize) {
    let inv_c = 1.0 / c as f32;
    let mut mean = vec![0.0f32; hw];
    for ch in 0..c {
        let row = &x[ch * hw..(ch + 1) * hw];
        for (m, &v) in mean.iter_mut().zip(row.iter()) {
            *m += v;
        }
    }
    for m in &mut mean {
        *m *= inv_c;
    }

    let mut var = vec![0.0f32; hw];
    for ch in 0..c {
        let row = &x[ch * hw..(ch + 1) * hw];
        for ((va, &m), &v) in var.iter_mut().zip(mean.iter()).zip(row.iter()) {
            let d = v - m;
            *va += d * d;
        }
    }
    for va in &mut var {
        *va = 1.0 / (*va * inv_c + 1e-6f32).sqrt();
    }

    for ch in 0..c {
        let wv = weight[ch];
        let bv = bias[ch];
        let row = &mut x[ch * hw..(ch + 1) * hw];
        for ((v, &m), &inv_s) in row.iter_mut().zip(mean.iter()).zip(var.iter()) {
            *v = (*v - m) * inv_s * wv + bv;
        }
    }
}

#[inline]
fn fast_tanh(x: f32) -> f32 {
    // Auto-vectorizable Padé [7/6] rational approximation (max abs error < 1e-4 across R)
    let xc = x.clamp(-4.97, 4.97);
    let x2 = xc * xc;
    let num = xc * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    (num / den).clamp(-1.0, 1.0)
}

#[inline]
fn gelu_approx(x: f32) -> f32 {
    // Tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + fast_tanh(SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn safe_softplus(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

fn softmax_in_place(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in xs.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for v in xs.iter_mut() {
        let e = (*v - mx).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in xs.iter_mut() {
        *v *= inv;
    }
}

/// Feature-wise LayerNorm1d (`eps = 1e-6`) over a single row `(D,)`.
fn layer_norm_1d_row_in_place(row: &mut [f32], weight: &[f32], bias: &[f32]) {
    let inv_d = 1.0 / row.len() as f32;
    let mut mean = 0.0f32;
    for &v in row.iter() {
        mean += v;
    }
    mean *= inv_d;
    let mut var = 0.0f32;
    for &v in row.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_d + 1e-6f32).sqrt();
    for i in 0..row.len() {
        row[i] = (row[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

/// Linear projection `out[o] = sum_i w[o, i] * x[i] + bias[o]`.
fn linear_vec(w: &[f32], bias: Option<&[f32]>, x: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * in_dim);
    for (o, slot) in out.iter_mut().enumerate() {
        let mut acc = bias.map_or(0.0f32, |b| b[o]);
        let w_row = &w[o * in_dim..(o + 1) * in_dim];
        for (&wv, &xv) in w_row.iter().zip(x.iter()) {
            acc += wv * xv;
        }
        *slot = acc;
    }
}

/// Build orthonormal Type-II DCT basis `(C, C^T)` of size `(n, n)` in `f64`, cast to `f32`.
fn make_dct_matrix_pair(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut c = vec![0.0f32; n * n];
    let mut ct = vec![0.0f32; n * n];
    let nf = n as f64;
    let a0 = (1.0 / nf).sqrt();
    let ak = (2.0 / nf).sqrt();
    for k in 0..n {
        let alpha = if k == 0 { a0 } else { ak };
        let kf = k as f64;
        for i in 0..n {
            let val = (alpha * (std::f64::consts::PI * (2.0 * i as f64 + 1.0) * kf / (2.0 * nf)).cos()) as f32;
            c[k * n + i] = val;
            ct[i * n + k] = val;
        }
    }
    (c, ct)
}

/// Separable 2D orthogonal transform in-place over CHW `(channels, n, n)`:
/// forward DCT uses `(left=C, right=C^T)`; inverse DCT uses `(left=C^T, right=C)`.
fn transform_2d_in_place(
    x: &mut [f32],
    channels: usize,
    n: usize,
    left: &[f32],
    right: &[f32],
    tmp: &mut [f32],
) {
    let nn = n * n;
    debug_assert_eq!(x.len(), channels * nn);
    debug_assert!(tmp.len() >= nn);
    for ch in 0..channels {
        let plane = &mut x[ch * nn..(ch + 1) * nn];
        // tmp = left @ plane
        for r in 0..n {
            let l_row = &left[r * n..(r + 1) * n];
            let t_row = &mut tmp[r * n..(r + 1) * n];
            t_row.fill(0.0);
            for k in 0..n {
                let lv = l_row[k];
                let p_row = &plane[k * n..(k + 1) * n];
                for j in 0..n {
                    t_row[j] += lv * p_row[j];
                }
            }
        }
        // plane = tmp @ right
        for r in 0..n {
            let t_row = &tmp[r * n..(r + 1) * n];
            let p_row = &mut plane[r * n..(r + 1) * n];
            p_row.fill(0.0);
            for k in 0..n {
                let tv = t_row[k];
                let r_row = &right[k * n..(k + 1) * n];
                for j in 0..n {
                    p_row[j] += tv * r_row[j];
                }
            }
        }
    }
}

/// Signed odd-symmetric GeM(p=3.0) pooling over spatial region `[y0..y1, x0..x1]`.
fn signed_gem_pool2d_p3(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    out: &mut [f32],
) {
    let inv_area = 1.0 / ((y1 - y0) * (x1 - x0)).max(1) as f32;
    let hw = h * w;
    for ch in 0..c {
        let base = ch * hw;
        let mut sum3 = 0.0f32;
        for y in y0..y1 {
            let row = base + y * w;
            for xi in x0..x1 {
                let v = x[row + xi];
                sum3 += v * v * v;
            }
        }
        let m3 = sum3 * inv_area;
        let sign = if m3 >= 0.0 { 1.0f32 } else { -1.0f32 };
        out[ch] = sign * (m3.abs() + 1e-6f32).cbrt();
    }
}

/// Global Response Normalization (ConvNeXtV2 GRN) in-place over CHW `(C, HW)`.
fn grn_in_place(y: &mut [f32], gamma: &[f32], beta: &[f32], c: usize, hw: usize) {
    let mut gx = vec![0.0f32; c];
    let mut gx_sum = 0.0f32;
    for ch in 0..c {
        let row = &y[ch * hw..(ch + 1) * hw];
        let mut sq = 0.0f32;
        for &v in row {
            sq += v * v;
        }
        let g = (sq + 1e-6f32).sqrt();
        gx[ch] = g;
        gx_sum += g;
    }
    let denom = gx_sum / c as f32 + 1e-6f32;
    let inv_denom = 1.0 / denom;
    for ch in 0..c {
        let nx = gx[ch] * inv_denom;
        let scale = gamma[ch] * nx + 1.0;
        let shift = beta[ch];
        let row = &mut y[ch * hw..(ch + 1) * hw];
        for v in row.iter_mut() {
            *v = *v * scale + shift;
        }
    }
}

/// Quadrant (`1×1` + `2×2`) Avg+Max pooling -> `10 * C` vector, followed by `fc` + `BNNeck1d` + `L2Norm`.
fn quadrant_pool_and_neck(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    neck: &BnNeck,
) -> [f32; EPINET_EMBED_DIM] {
    let hm = h / 2;
    let wm = w / 2;
    let regions: [(usize, usize, usize, usize); 5] = [
        (0, h, 0, w),
        (0, hm, 0, wm),
        (0, hm, wm, w),
        (hm, h, 0, wm),
        (hm, h, wm, w),
    ];

    let mut cat = Vec::with_capacity(10 * c);
    for &(y0, y1, x0, x1) in &regions {
        let inv_area = 1.0 / ((y1 - y0) * (x1 - x0)).max(1) as f32;
        let mut means = Vec::with_capacity(c);
        let mut maxes = Vec::with_capacity(c);
        for ch in 0..c {
            let base = ch * h * w;
            let mut sum = 0.0f32;
            let mut mx = f32::NEG_INFINITY;
            for y in y0..y1 {
                let row = base + y * w;
                for x_idx in x0..x1 {
                    let v = x[row + x_idx];
                    sum += v;
                    if v > mx {
                        mx = v;
                    }
                }
            }
            means.push(sum * inv_area);
            maxes.push(mx);
        }
        cat.extend_from_slice(&means);
        cat.extend_from_slice(&maxes);
    }

    let in_dim = cat.len();
    debug_assert_eq!(in_dim, neck.in_dim);
    let mut emb = [0.0f32; EPINET_EMBED_DIM];
    let mut norm_sq = 0.0f32;
    for (o, slot) in emb.iter_mut().enumerate() {
        let w_row = &neck.fc_weight[o * in_dim..(o + 1) * in_dim];
        let mut dot = 0.0f32;
        for (&cv, &wv) in cat.iter().zip(w_row.iter()) {
            dot += cv * wv;
        }
        let bn = (dot - neck.bn_running_mean[o]) * neck.bn_inv_std_weight[o] + neck.bn_bias[o];
        *slot = bn;
        norm_sq += bn * bn;
    }
    let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-6f32);
    for v in &mut emb {
        *v *= inv_norm;
    }
    emb
}

// ============================================================================
// 4. EpiNet Model Structs & Forward Passes (RepVGG-Tiny + ConvNeXtV2-Micro)
// ============================================================================

#[derive(Clone, Debug)]
struct BnNeck {
    in_dim: usize,
    fc_weight: Vec<f32>,
    bn_running_mean: [f32; EPINET_EMBED_DIM],
    bn_inv_std_weight: [f32; EPINET_EMBED_DIM],
    bn_bias: [f32; EPINET_EMBED_DIM],
}

#[derive(Clone, Debug)]
struct RepVggLayer {
    c_in: usize,
    c_out: usize,
    stride: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
    gn_weight: Vec<f32>,
    gn_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
struct RepVggBackbone {
    stem: RepVggLayer,
    blocks: Vec<RepVggLayer>,
}

#[derive(Clone, Debug)]
struct ConvNeXtDownsample {
    c_in: usize,
    c_out: usize,
    ln_weight: Vec<f32>,
    ln_bias: Vec<f32>,
    conv_weight: Vec<f32>,
    conv_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
struct ConvNeXtBlock {
    c: usize,
    hidden: usize,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    ln_weight: Vec<f32>,
    ln_bias: Vec<f32>,
    pw1_weight: Vec<f32>,
    pw1_bias: Vec<f32>,
    grn_gamma: Vec<f32>,
    grn_beta: Vec<f32>,
    pw2_weight: Vec<f32>,
    pw2_bias: Vec<f32>,
}

#[derive(Clone, Debug)]
struct ConvNeXtV2Backbone {
    stem_c1_w: Vec<f32>,
    stem_c1_b: Vec<f32>,
    stem_n1_w: Vec<f32>,
    stem_n1_b: Vec<f32>,
    stem_c2_w: Vec<f32>,
    stem_c2_b: Vec<f32>,
    stem_n2_w: Vec<f32>,
    stem_n2_b: Vec<f32>,
    downsamples: Vec<ConvNeXtDownsample>, // for stages 1, 2, 3
    stages: Vec<Vec<ConvNeXtBlock>>,      // depths [2, 2, 4, 2]
    final_norm_w: Vec<f32>,
    final_norm_b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct SpectralDctBlock {
    c: usize,
    size: usize,
    ffn_hidden: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    gate_re: Vec<f32>,
    gate_im: Vec<f32>,
    spec_bias: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    ffn_pw1_w: Vec<f32>,
    ffn_pw1_b: Vec<f32>,
    ffn_pw2_w: Vec<f32>,
    ffn_pw2_b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct SpectralDownsample {
    c_in: usize,
    c_out: usize,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct ContinuousHopfield {
    n_mem: usize,
    n_heads: usize,
    d_h: usize,
    n_iters: usize,
    scale: f32,
    inv_scale: f32,
    /// Pre-normalized motif memory keys `[n_heads][n_mem * d_h]`.
    keys_h: Vec<Vec<f32>>,
    /// Precomputed `softplus(raw_beta) + 1e-3` per head.
    beta_h: Vec<f32>,
    /// Precomputed `tanh(gate)` per channel.
    gate_tanh: Vec<f32>,
    norm_in_w: Vec<f32>,
    norm_in_b: Vec<f32>,
    q_proj_w: Vec<f32>,
    v_proj_w: Vec<f32>,
    v_proj_b: Vec<f32>,
    norm_out_w: Vec<f32>,
    norm_out_b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct IdcRouter {
    c_in: usize,
    slot_dim: usize,
    num_idc: usize,
    num_slots: usize,
    op_fc1_w: Vec<f32>,
    op_fc1_b: Vec<f32>,
    op_norm_w: Vec<f32>,
    op_norm_b: Vec<f32>,
    op_fc2_w: Vec<f32>,
    op_fc2_b: Vec<f32>,
    gate_conv_w: Vec<f32>,
    gate_conv_b: Vec<f32>,
    rad_proj_w: Vec<f32>,
    rad_proj_b: Vec<f32>,
    rad_norm_w: Vec<f32>,
    rad_norm_b: Vec<f32>,
    mask_cache: Vec<f32>,
    slot_active_table: Vec<f32>,
}

#[derive(Clone, Debug)]
struct RadicalTreeMixer {
    slot_dim: usize,
    emb_dim: usize,
    hidden_dim: usize,
    op_table: Vec<f32>,
    op_gate_w: Vec<f32>,
    op_gate_b: Vec<f32>,
    bilin_proj_w: Vec<f32>,
    bilin_proj_b: Vec<f32>,
    mlp_fc1_w: Vec<f32>,
    mlp_fc1_b: Vec<f32>,
    mlp_norm_w: Vec<f32>,
    mlp_norm_b: Vec<f32>,
    mlp_fc2_w: Vec<f32>,
    mlp_fc2_b: Vec<f32>,
    shortcut_w: Vec<f32>,
    shortcut_b: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

#[derive(Clone, Debug)]
struct FourierIdsLoopModel {
    in_ch: usize,
    stem_dim: usize,
    h32: usize,
    h16: usize,
    h8: usize,
    n_loops: usize,
    d_t: usize,
    dct32: Vec<f32>,
    dct32_t: Vec<f32>,
    dct16: Vec<f32>,
    dct16_t: Vec<f32>,
    dct8: Vec<f32>,
    dct8_t: Vec<f32>,
    // Haar stem (unused proj_* / norm_{ll,lh,hl,hh} skipped)
    fg_fc1_w: Vec<f32>,
    fg_fc1_b: Vec<f32>,
    fg_fc2_w: Vec<f32>,
    fg_fc2_b: Vec<f32>,
    stem_conv1_w: Vec<f32>,
    stem_conv1_b: Vec<f32>,
    stem_norm1_w: Vec<f32>,
    stem_norm1_b: Vec<f32>,
    stem_conv2_w: Vec<f32>,
    stem_conv2_b: Vec<f32>,
    stem_norm2_w: Vec<f32>,
    stem_norm2_b: Vec<f32>,
    // Stages & downsamples
    stage1: Vec<SpectralDctBlock>,
    down1: SpectralDownsample,
    stage2: Vec<SpectralDctBlock>,
    down2: SpectralDownsample,
    // Weight-tied loop
    loop_dct: SpectralDctBlock,
    loop_hopfield: ContinuousHopfield,
    inj_proj_w: Vec<f32>,
    inj_proj_b: Vec<f32>,
    inj_gate_tanh: Vec<f32>,
    loop_step_emb: Vec<f32>,
    adaln_shift_w: Vec<f32>,
    adaln_shift_b: Vec<f32>,
    adaln_scale_w: Vec<f32>,
    adaln_scale_b: Vec<f32>,
    adaln_norm_w: Vec<f32>,
    adaln_norm_b: Vec<f32>,
    final_norm_w: Vec<f32>,
    final_norm_b: Vec<f32>,
    // Compositional head + pyramid residual + BNNeck1d
    router: IdcRouter,
    mixer: RadicalTreeMixer,
    pyr_fc_w: Vec<f32>,
    pyr_gate_tanh: f32,
    bn_running_mean: [f32; EPINET_EMBED_DIM],
    bn_inv_std_weight: [f32; EPINET_EMBED_DIM],
    bn_bias: [f32; EPINET_EMBED_DIM],
}

#[derive(Clone, Debug)]
enum EpiNetBackbone {
    RepVgg(RepVggBackbone),
    ConvNeXtV2(ConvNeXtV2Backbone),
    FourierIdsLoop(Box<FourierIdsLoopModel>),
}

/// Loaded EpiNet encoder ready for thread-safe lock-free CPU inference (`Send + Sync`).
#[derive(Clone, Debug)]
pub struct EpiNetModel {
    arch: EpiNetArch,
    backbone: EpiNetBackbone,
    neck: Option<BnNeck>,
}

fn take_tensor(map: &HashMap<String, Safetensor>, key: &str) -> Result<Safetensor> {
    map.get(key)
        .cloned()
        .ok_or_else(|| anyhow!("missing required tensor '{key}' in EpiNet safetensors"))
}

fn load_bn_stats(
    map: &HashMap<String, Safetensor>,
    pfx: &str,
) -> Result<([f32; EPINET_EMBED_DIM], [f32; EPINET_EMBED_DIM], [f32; EPINET_EMBED_DIM])> {
    let rm = take_tensor(map, &format!("{pfx}.running_mean"))?;
    let rv = take_tensor(map, &format!("{pfx}.running_var"))?;
    let bw = take_tensor(map, &format!("{pfx}.weight"))?;
    let bb = take_tensor(map, &format!("{pfx}.bias"))?;
    if rm.data.len() != EPINET_EMBED_DIM
        || rv.data.len() != EPINET_EMBED_DIM
        || bw.data.len() != EPINET_EMBED_DIM
        || bb.data.len() != EPINET_EMBED_DIM
    {
        return Err(anyhow!("unexpected {pfx} parameter length (expected {EPINET_EMBED_DIM})"));
    }
    let mut bn_running_mean = [0.0f32; EPINET_EMBED_DIM];
    let mut bn_inv_std_weight = [0.0f32; EPINET_EMBED_DIM];
    let mut bn_bias = [0.0f32; EPINET_EMBED_DIM];
    for i in 0..EPINET_EMBED_DIM {
        bn_running_mean[i] = rm.data[i];
        bn_inv_std_weight[i] = bw.data[i] / (rv.data[i] + 1e-5f32).sqrt();
        bn_bias[i] = bb.data[i];
    }
    Ok((bn_running_mean, bn_inv_std_weight, bn_bias))
}

fn build_bn_neck(map: &HashMap<String, Safetensor>) -> Result<BnNeck> {
    let fc = take_tensor(map, "neck.fc.weight")?;
    if fc.shape.len() != 2 || fc.shape[0] != EPINET_EMBED_DIM {
        return Err(anyhow!(
            "unexpected neck.fc.weight shape {:?} (expected [{EPINET_EMBED_DIM}, D])",
            fc.shape
        ));
    }
    let in_dim = fc.shape[1];
    let (bn_running_mean, bn_inv_std_weight, bn_bias) = load_bn_stats(map, "neck.bn")?;
    Ok(BnNeck {
        in_dim,
        fc_weight: fc.data,
        bn_running_mean,
        bn_inv_std_weight,
        bn_bias,
    })
}

fn load_spectral_dct_block(
    map: &HashMap<String, Safetensor>,
    pfx: &str,
) -> Result<SpectralDctBlock> {
    let gate_re = take_tensor(map, &format!("{pfx}.gate_re"))?;
    let gate_im = take_tensor(map, &format!("{pfx}.gate_im"))?;
    if gate_re.shape.len() != 4 || gate_re.shape[2] != gate_re.shape[3] {
        return Err(anyhow!(
            "unexpected {pfx}.gate_re shape {:?} (expected [1, C/2, S, S])",
            gate_re.shape
        ));
    }
    let c = gate_re.shape[1] * 2;
    let size = gate_re.shape[2];
    let ffn_pw1_w = take_tensor(map, &format!("{pfx}.ffn_pw1.weight"))?;
    let ffn_hidden = ffn_pw1_w.shape[0];
    Ok(SpectralDctBlock {
        c,
        size,
        ffn_hidden,
        norm1_w: take_tensor(map, &format!("{pfx}.norm1.weight"))?.data,
        norm1_b: take_tensor(map, &format!("{pfx}.norm1.bias"))?.data,
        gate_re: gate_re.data,
        gate_im: gate_im.data,
        spec_bias: take_tensor(map, &format!("{pfx}.spec_bias"))?.data,
        norm2_w: take_tensor(map, &format!("{pfx}.norm2.weight"))?.data,
        norm2_b: take_tensor(map, &format!("{pfx}.norm2.bias"))?.data,
        ffn_pw1_w: ffn_pw1_w.data,
        ffn_pw1_b: take_tensor(map, &format!("{pfx}.ffn_pw1.bias"))?.data,
        ffn_pw2_w: take_tensor(map, &format!("{pfx}.ffn_pw2.weight"))?.data,
        ffn_pw2_b: take_tensor(map, &format!("{pfx}.ffn_pw2.bias"))?.data,
    })
}

fn load_spectral_downsample(
    map: &HashMap<String, Safetensor>,
    pfx: &str,
) -> Result<SpectralDownsample> {
    let cw = take_tensor(map, &format!("{pfx}.conv.weight"))?;
    if cw.shape.len() != 4 || cw.shape[2] != 3 || cw.shape[3] != 3 {
        return Err(anyhow!(
            "unexpected {pfx}.conv.weight shape {:?} (expected 3x3)",
            cw.shape
        ));
    }
    Ok(SpectralDownsample {
        c_out: cw.shape[0],
        c_in: cw.shape[1],
        norm_w: take_tensor(map, &format!("{pfx}.norm.weight"))?.data,
        norm_b: take_tensor(map, &format!("{pfx}.norm.bias"))?.data,
        conv_w: cw.data,
        conv_b: take_tensor(map, &format!("{pfx}.conv.bias"))?.data,
    })
}

fn load_fourier_ids_loop(map: &HashMap<String, Safetensor>) -> Result<FourierIdsLoopModel> {
    let sc1_w = take_tensor(map, "haar_stem.stem_conv1.weight")?;
    if sc1_w.shape.len() != 4 || sc1_w.shape[2] != 3 || sc1_w.shape[3] != 3 {
        return Err(anyhow!(
            "unexpected haar_stem.stem_conv1.weight shape {:?}",
            sc1_w.shape
        ));
    }
    let stem_dim = sc1_w.shape[0];
    let in_ch = sc1_w.shape[1];

    let stage1 = vec![load_spectral_dct_block(map, "stage1.0")?];
    let down1 = load_spectral_downsample(map, "down1")?;
    let stage2 = vec![
        load_spectral_dct_block(map, "stage2.0")?,
        load_spectral_dct_block(map, "stage2.1")?,
    ];
    let down2 = load_spectral_downsample(map, "down2")?;
    let loop_dct = load_spectral_dct_block(map, "loop_dct")?;

    let h32 = stage1[0].size;
    let h16 = stage2[0].size;
    let h8 = loop_dct.size;
    let (dct32, dct32_t) = make_dct_matrix_pair(h32);
    let (dct16, dct16_t) = make_dct_matrix_pair(h16);
    let (dct8, dct8_t) = make_dct_matrix_pair(h8);

    // Hopfield associative motif completion (pre-normalize keys per head at load time)
    let xi = take_tensor(map, "loop_hopfield.xi")?;
    let raw_beta = take_tensor(map, "loop_hopfield.raw_beta")?;
    let gate = take_tensor(map, "loop_hopfield.gate")?;
    if xi.shape.len() != 2 || raw_beta.shape.is_empty() {
        return Err(anyhow!(
            "unexpected loop_hopfield shapes: xi={:?}, raw_beta={:?}",
            xi.shape,
            raw_beta.shape
        ));
    }
    let n_mem = xi.shape[0];
    let d = xi.shape[1];
    let n_heads = raw_beta.data.len();
    if d % n_heads != 0 {
        return Err(anyhow!(
            "loop_hopfield dim {d} not divisible by n_heads {n_heads}"
        ));
    }
    let d_h = d / n_heads;
    let mut keys_h = vec![vec![0.0f32; n_mem * d_h]; n_heads];
    for m in 0..n_mem {
        for h in 0..n_heads {
            let src = &xi.data[m * d + h * d_h..m * d + (h + 1) * d_h];
            let mut sq = 0.0f32;
            for &v in src {
                sq += v * v;
            }
            let inv_norm = 1.0 / (sq + 1e-6f32).sqrt();
            let dst = &mut keys_h[h][m * d_h..(m + 1) * d_h];
            for (dv, &sv) in dst.iter_mut().zip(src.iter()) {
                *dv = sv * inv_norm;
            }
        }
    }
    let beta_h: Vec<f32> = raw_beta.data.iter().map(|&b| safe_softplus(b) + 1e-3f32).collect();
    let gate_tanh: Vec<f32> = gate.data.iter().map(|&g| g.tanh()).collect();
    let loop_hopfield = ContinuousHopfield {
        n_mem,
        n_heads,
        d_h,
        n_iters: 2,
        scale: 1.0 / (d_h as f32).sqrt(),
        inv_scale: (d_h as f32).sqrt(),
        keys_h,
        beta_h,
        gate_tanh,
        norm_in_w: take_tensor(map, "loop_hopfield.norm_in.weight")?.data,
        norm_in_b: take_tensor(map, "loop_hopfield.norm_in.bias")?.data,
        q_proj_w: take_tensor(map, "loop_hopfield.q_proj.weight")?.data,
        v_proj_w: take_tensor(map, "loop_hopfield.v_proj.weight")?.data,
        v_proj_b: take_tensor(map, "loop_hopfield.v_proj.bias")?.data,
        norm_out_w: take_tensor(map, "loop_hopfield.norm_out.weight")?.data,
        norm_out_b: take_tensor(map, "loop_hopfield.norm_out.bias")?.data,
    };

    let inj_gate_tanh: Vec<f32> = take_tensor(map, "inj_gate")?
        .data
        .iter()
        .map(|&v| v.tanh())
        .collect();
    let loop_step_emb = take_tensor(map, "loop_step_emb")?;
    let d_t = loop_step_emb.shape.get(1).copied().unwrap_or(32);

    // IDC spatial router
    let mask_key = format!("router._mask_cache.({h8}, {h8})");
    let mask_cache = take_tensor(map, &mask_key)?;
    if mask_cache.shape.len() != 4 || mask_cache.shape[2] != h8 || mask_cache.shape[3] != h8 {
        return Err(anyhow!(
            "unexpected {mask_key} shape {:?}",
            mask_cache.shape
        ));
    }
    let num_idc = mask_cache.shape[0];
    let num_slots = mask_cache.shape[1];
    let rad_proj_w = take_tensor(map, "router.rad_proj.weight")?;
    let slot_dim = rad_proj_w.shape[0];
    let c_in = rad_proj_w.shape[1];
    let router = IdcRouter {
        c_in,
        slot_dim,
        num_idc,
        num_slots,
        op_fc1_w: take_tensor(map, "router.op_fc1.weight")?.data,
        op_fc1_b: take_tensor(map, "router.op_fc1.bias")?.data,
        op_norm_w: take_tensor(map, "router.op_norm.weight")?.data,
        op_norm_b: take_tensor(map, "router.op_norm.bias")?.data,
        op_fc2_w: take_tensor(map, "router.op_fc2.weight")?.data,
        op_fc2_b: take_tensor(map, "router.op_fc2.bias")?.data,
        gate_conv_w: take_tensor(map, "router.gate_conv.weight")?.data,
        gate_conv_b: take_tensor(map, "router.gate_conv.bias")?.data,
        rad_proj_w: rad_proj_w.data,
        rad_proj_b: take_tensor(map, "router.rad_proj.bias")?.data,
        rad_norm_w: take_tensor(map, "router.rad_norm.weight")?.data,
        rad_norm_b: take_tensor(map, "router.rad_norm.bias")?.data,
        mask_cache: mask_cache.data,
        slot_active_table: take_tensor(map, "router._slot_active_table")?.data,
    };

    // Radical tree mixer
    let mlp_fc1_w = take_tensor(map, "mixer.mlp_fc1.weight")?;
    let hidden_dim = mlp_fc1_w.shape[0];
    let mlp_fc2_w = take_tensor(map, "mixer.mlp_fc2.weight")?;
    let emb_dim = mlp_fc2_w.shape[0];
    if emb_dim != EPINET_EMBED_DIM {
        return Err(anyhow!(
            "unexpected EpiFourierIDSLoop emb_dim {emb_dim} (expected {EPINET_EMBED_DIM})"
        ));
    }
    let mixer = RadicalTreeMixer {
        slot_dim,
        emb_dim,
        hidden_dim,
        op_table: take_tensor(map, "mixer.op_table")?.data,
        op_gate_w: take_tensor(map, "mixer.op_gate.weight")?.data,
        op_gate_b: take_tensor(map, "mixer.op_gate.bias")?.data,
        bilin_proj_w: take_tensor(map, "mixer.bilin_proj.weight")?.data,
        bilin_proj_b: take_tensor(map, "mixer.bilin_proj.bias")?.data,
        mlp_fc1_w: mlp_fc1_w.data,
        mlp_fc1_b: take_tensor(map, "mixer.mlp_fc1.bias")?.data,
        mlp_norm_w: take_tensor(map, "mixer.mlp_norm.weight")?.data,
        mlp_norm_b: take_tensor(map, "mixer.mlp_norm.bias")?.data,
        mlp_fc2_w: mlp_fc2_w.data,
        mlp_fc2_b: take_tensor(map, "mixer.mlp_fc2.bias")?.data,
        shortcut_w: take_tensor(map, "mixer.shortcut.weight")?.data,
        shortcut_b: take_tensor(map, "mixer.shortcut.bias")?.data,
        out_norm_w: take_tensor(map, "mixer.out_norm.weight")?.data,
        out_norm_b: take_tensor(map, "mixer.out_norm.bias")?.data,
    };

    let pyr_fc_w = take_tensor(map, "pyr_fc.weight")?.data;
    let pyr_gate_tanh = take_tensor(map, "pyr_gate")?.data[0].tanh();
    let (bn_running_mean, bn_inv_std_weight, bn_bias) = load_bn_stats(map, "bn")?;

    Ok(FourierIdsLoopModel {
        in_ch,
        stem_dim,
        h32,
        h16,
        h8,
        n_loops: 3,
        d_t,
        dct32,
        dct32_t,
        dct16,
        dct16_t,
        dct8,
        dct8_t,
        fg_fc1_w: take_tensor(map, "haar_stem.freq_gate.fc1.weight")?.data,
        fg_fc1_b: take_tensor(map, "haar_stem.freq_gate.fc1.bias")?.data,
        fg_fc2_w: take_tensor(map, "haar_stem.freq_gate.fc2.weight")?.data,
        fg_fc2_b: take_tensor(map, "haar_stem.freq_gate.fc2.bias")?.data,
        stem_conv1_w: sc1_w.data,
        stem_conv1_b: take_tensor(map, "haar_stem.stem_conv1.bias")?.data,
        stem_norm1_w: take_tensor(map, "haar_stem.stem_norm1.weight")?.data,
        stem_norm1_b: take_tensor(map, "haar_stem.stem_norm1.bias")?.data,
        stem_conv2_w: take_tensor(map, "haar_stem.stem_conv2.weight")?.data,
        stem_conv2_b: take_tensor(map, "haar_stem.stem_conv2.bias")?.data,
        stem_norm2_w: take_tensor(map, "haar_stem.stem_norm2.weight")?.data,
        stem_norm2_b: take_tensor(map, "haar_stem.stem_norm2.bias")?.data,
        stage1,
        down1,
        stage2,
        down2,
        loop_dct,
        loop_hopfield,
        inj_proj_w: take_tensor(map, "inj_proj.weight")?.data,
        inj_proj_b: take_tensor(map, "inj_proj.bias")?.data,
        inj_gate_tanh,
        loop_step_emb: loop_step_emb.data,
        adaln_shift_w: take_tensor(map, "adaln_shift.weight")?.data,
        adaln_shift_b: take_tensor(map, "adaln_shift.bias")?.data,
        adaln_scale_w: take_tensor(map, "adaln_scale.weight")?.data,
        adaln_scale_b: take_tensor(map, "adaln_scale.bias")?.data,
        adaln_norm_w: take_tensor(map, "adaln_norm.weight")?.data,
        adaln_norm_b: take_tensor(map, "adaln_norm.bias")?.data,
        final_norm_w: take_tensor(map, "final_norm.weight")?.data,
        final_norm_b: take_tensor(map, "final_norm.bias")?.data,
        router,
        mixer,
        pyr_fc_w,
        pyr_gate_tanh,
        bn_running_mean,
        bn_inv_std_weight,
        bn_bias,
    })
}

impl EpiNetModel {
    /// Load an EpiNet model from a `.safetensors` file, auto-detecting `RepVGG-Tiny`,
    /// `ConvNeXtV2-Micro`, or `EpiFourierIDSLoop` from its tensor keys.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let map = load_safetensors(path)?;
        Self::from_tensors(&map)
    }

    /// Construct an `EpiNetModel` from an already-loaded safetensors tensor map.
    pub fn from_tensors(map: &HashMap<String, Safetensor>) -> Result<Self> {
        if map.contains_key("loop_hopfield.xi") {
            let model = load_fourier_ids_loop(map)?;
            return Ok(Self {
                arch: EpiNetArch::FourierIdsLoop,
                backbone: EpiNetBackbone::FourierIdsLoop(Box::new(model)),
                neck: None,
            });
        }

        let neck = build_bn_neck(map)?;

        if map.contains_key("backbone.stem.conv3x3.weight") {
            let load_repvgg_layer = |pfx: &str, stride: usize| -> Result<RepVggLayer> {
                let w = take_tensor(map, &format!("{pfx}.conv3x3.weight"))?;
                let b = take_tensor(map, &format!("{pfx}.conv3x3.bias"))?;
                let nw = take_tensor(map, &format!("{pfx}.norm.weight"))?;
                let nb = take_tensor(map, &format!("{pfx}.norm.bias"))?;
                if w.shape.len() != 4 || w.shape[2] != 3 || w.shape[3] != 3 {
                    return Err(anyhow!("unexpected Conv3x3 shape {:?} for '{pfx}'", w.shape));
                }
                Ok(RepVggLayer {
                    c_out: w.shape[0],
                    c_in: w.shape[1],
                    stride,
                    weight: w.data,
                    bias: b.data,
                    gn_weight: nw.data,
                    gn_bias: nb.data,
                })
            };

            let stem = load_repvgg_layer("backbone.stem", 1)?;
            let mut blocks = Vec::with_capacity(11);
            for i in 0..11usize {
                let st = if matches!(i, 0 | 2 | 5 | 9) { 2 } else { 1 };
                blocks.push(load_repvgg_layer(&format!("backbone.blocks.{i}"), st)?);
            }
            Ok(Self {
                arch: EpiNetArch::RepVggTiny,
                backbone: EpiNetBackbone::RepVgg(RepVggBackbone { stem, blocks }),
                neck: Some(neck),
            })
        } else if map.contains_key("backbone.stem_c1.weight") {
            let stem_c1_w = take_tensor(map, "backbone.stem_c1.weight")?.data;
            let stem_c1_b = take_tensor(map, "backbone.stem_c1.bias")?.data;
            let stem_n1_w = take_tensor(map, "backbone.stem_n1.weight")?.data;
            let stem_n1_b = take_tensor(map, "backbone.stem_n1.bias")?.data;
            let stem_c2_w = take_tensor(map, "backbone.stem_c2.weight")?.data;
            let stem_c2_b = take_tensor(map, "backbone.stem_c2.bias")?.data;
            let stem_n2_w = take_tensor(map, "backbone.stem_n2.weight")?.data;
            let stem_n2_b = take_tensor(map, "backbone.stem_n2.bias")?.data;

            let mut downsamples = Vec::with_capacity(3);
            for s_idx in 1..=3usize {
                let ln_w = take_tensor(map, &format!("backbone.downsamples.{s_idx}.0.weight"))?;
                let ln_b = take_tensor(map, &format!("backbone.downsamples.{s_idx}.0.bias"))?;
                let cw = take_tensor(map, &format!("backbone.downsamples.{s_idx}.1.weight"))?;
                let cb = take_tensor(map, &format!("backbone.downsamples.{s_idx}.1.bias"))?;
                if cw.shape.len() != 4 || cw.shape[2] != 2 || cw.shape[3] != 2 {
                    return Err(anyhow!(
                        "unexpected Conv2x2 downsample shape {:?} at stage {s_idx}",
                        cw.shape
                    ));
                }
                downsamples.push(ConvNeXtDownsample {
                    c_out: cw.shape[0],
                    c_in: cw.shape[1],
                    ln_weight: ln_w.data,
                    ln_bias: ln_b.data,
                    conv_weight: cw.data,
                    conv_bias: cb.data,
                });
            }

            let depths = [2usize, 2, 4, 2];
            let mut stages = Vec::with_capacity(4);
            for (s_idx, &depth) in depths.iter().enumerate() {
                let mut blocks = Vec::with_capacity(depth);
                for b_idx in 0..depth {
                    let p = format!("backbone.stages.{s_idx}.{b_idx}");
                    let dw_w = take_tensor(map, &format!("{p}.dwconv.weight"))?;
                    let dw_b = take_tensor(map, &format!("{p}.dwconv.bias"))?;
                    let ln_w = take_tensor(map, &format!("{p}.norm.weight"))?;
                    let ln_b = take_tensor(map, &format!("{p}.norm.bias"))?;
                    let pw1_w = take_tensor(map, &format!("{p}.pwconv1.weight"))?;
                    let pw1_b = take_tensor(map, &format!("{p}.pwconv1.bias"))?;
                    let grn_g = take_tensor(map, &format!("{p}.grn.gamma"))?;
                    let grn_b = take_tensor(map, &format!("{p}.grn.beta"))?;
                    let pw2_w = take_tensor(map, &format!("{p}.pwconv2.weight"))?;
                    let pw2_b = take_tensor(map, &format!("{p}.pwconv2.bias"))?;
                    let c = dw_w.shape[0];
                    let hidden = pw1_w.shape[0];
                    blocks.push(ConvNeXtBlock {
                        c,
                        hidden,
                        dw_weight: dw_w.data,
                        dw_bias: dw_b.data,
                        ln_weight: ln_w.data,
                        ln_bias: ln_b.data,
                        pw1_weight: pw1_w.data,
                        pw1_bias: pw1_b.data,
                        grn_gamma: grn_g.data,
                        grn_beta: grn_b.data,
                        pw2_weight: pw2_w.data,
                        pw2_bias: pw2_b.data,
                    });
                }
                stages.push(blocks);
            }

            let final_norm_w = take_tensor(map, "backbone.final_norm.weight")?.data;
            let final_norm_b = take_tensor(map, "backbone.final_norm.bias")?.data;

            Ok(Self {
                arch: EpiNetArch::ConvNeXtV2Micro,
                backbone: EpiNetBackbone::ConvNeXtV2(ConvNeXtV2Backbone {
                    stem_c1_w,
                    stem_c1_b,
                    stem_n1_w,
                    stem_n1_b,
                    stem_c2_w,
                    stem_c2_b,
                    stem_n2_w,
                    stem_n2_b,
                    downsamples,
                    stages,
                    final_norm_w,
                    final_norm_b,
                }),
                neck: Some(neck),
            })
        } else {
            Err(anyhow!(
                "unrecognized EpiNet architecture (expected 'loop_hopfield.xi', 'backbone.stem.conv3x3.weight', or 'backbone.stem_c1.weight')"
            ))
        }
    }

    #[inline]
    pub fn arch(&self) -> EpiNetArch {
        self.arch
    }

    /// Run pure-Rust forward inference from a normalized `64×64` canvas and 1-px skeleton.
    pub fn embed_canvas_and_skel(
        &self,
        canvas: &BinaryMask,
        skel: &BinaryMask,
    ) -> [f32; EPINET_EMBED_DIM] {
        match &self.backbone {
            EpiNetBackbone::FourierIdsLoop(m) => {
                let x6 = build_6ch_geometric_input(canvas, skel);
                Self::forward_fourier_ids_loop(m, &x6, m.n_loops)
            }
            _ => {
                let x4 = build_4ch_geometric_input(canvas, skel);
                self.embed_4ch(&x4)
            }
        }
    }

    /// Run pure-Rust forward inference on a prebuilt `(4, 64, 64)` CHW geometric tensor.
    pub fn embed_4ch(&self, x4: &[f32]) -> [f32; EPINET_EMBED_DIM] {
        debug_assert_eq!(x4.len(), 4 * TOPO_CANVAS_SIZE * TOPO_CANVAS_SIZE);
        match &self.backbone {
            EpiNetBackbone::RepVgg(bb) => self.forward_repvgg(bb, x4),
            EpiNetBackbone::ConvNeXtV2(bb) => self.forward_convnextv2(bb, x4),
            EpiNetBackbone::FourierIdsLoop(_) => {
                panic!("EpiFourierIDSLoop expects 6-channel geometric input; use embed_6ch or embed_canvas_and_skel")
            }
        }
    }

    /// Run pure-Rust forward inference on a prebuilt `(6, 64, 64)` CHW geometric tensor.
    pub fn embed_6ch(&self, x6: &[f32]) -> [f32; EPINET_EMBED_DIM] {
        debug_assert_eq!(x6.len(), 6 * TOPO_CANVAS_SIZE * TOPO_CANVAS_SIZE);
        match &self.backbone {
            EpiNetBackbone::FourierIdsLoop(m) => Self::forward_fourier_ids_loop(m, x6, m.n_loops),
            _ => panic!("embed_6ch is only supported for EpiFourierIDSLoop models"),
        }
    }

    /// Run pure-Rust `EpiFourierIDSLoop` forward pass with a custom loop count `n_loops`.
    pub fn embed_6ch_with_loops(&self, x6: &[f32], n_loops: usize) -> [f32; EPINET_EMBED_DIM] {
        debug_assert_eq!(x6.len(), 6 * TOPO_CANVAS_SIZE * TOPO_CANVAS_SIZE);
        match &self.backbone {
            EpiNetBackbone::FourierIdsLoop(m) => Self::forward_fourier_ids_loop(m, x6, n_loops),
            _ => panic!("embed_6ch_with_loops is only supported for EpiFourierIDSLoop models"),
        }
    }

    fn forward_repvgg(&self, bb: &RepVggBackbone, x4: &[f32]) -> [f32; EPINET_EMBED_DIM] {
        let mut h = TOPO_CANVAS_SIZE;
        let mut w = TOPO_CANVAS_SIZE;
        let mut col = Vec::with_capacity(32 * 9 * 1024);
        let mut b_pack = Vec::with_capacity(2048 * 16);
        let mut cur = Vec::with_capacity(32 * 64 * 64);
        let mut next = Vec::with_capacity(32 * 32 * 32);

        let run_layer = |layer: &RepVggLayer,
                         inp: &[f32],
                         out: &mut Vec<f32>,
                         h: usize,
                         w: usize,
                         col: &mut Vec<f32>,
                         b_pack: &mut Vec<f32>|
         -> (usize, usize) {
            let (ho, wo) = im2col_3x3_pad1(inp, layer.c_in, h, w, layer.stride, col);
            let n = ho * wo;
            out.resize(layer.c_out * n, 0.0);
            sgemm_bias(
                &layer.weight,
                col,
                &layer.bias,
                out,
                layer.c_out,
                layer.c_in * 9,
                n,
                b_pack,
            );
            group_norm_relu_in_place(out, &layer.gn_weight, &layer.gn_bias, layer.c_out, n, 8);
            (ho, wo)
        };

        let (nh, nw) = run_layer(&bb.stem, x4, &mut cur, h, w, &mut col, &mut b_pack);
        h = nh;
        w = nw;

        for blk in &bb.blocks {
            let (nh, nw) = run_layer(blk, &cur, &mut next, h, w, &mut col, &mut b_pack);
            std::mem::swap(&mut cur, &mut next);
            h = nh;
            w = nw;
        }

        let final_c = bb.blocks.last().map(|b| b.c_out).unwrap_or(bb.stem.c_out);
        quadrant_pool_and_neck(&cur, final_c, h, w, self.neck.as_ref().expect("neck"))
    }

    fn forward_convnextv2(&self, bb: &ConvNeXtV2Backbone, x4: &[f32]) -> [f32; EPINET_EMBED_DIM] {
        let mut h = TOPO_CANVAS_SIZE;
        let mut w = TOPO_CANVAS_SIZE;
        let mut col = Vec::with_capacity(32 * 9 * 1024);
        let mut b_pack = Vec::with_capacity(1024 * 16);

        // stem_c1: 4 -> 32, 3x3 s=1 p=1 + LN2d + GELU
        let (ho, wo) = im2col_3x3_pad1(x4, 4, h, w, 1, &mut col);
        let n1 = ho * wo;
        let mut x = vec![0.0f32; 32 * n1];
        sgemm_bias(&bb.stem_c1_w, &col, &bb.stem_c1_b, &mut x, 32, 36, n1, &mut b_pack);
        layer_norm_2d_in_place(&mut x, &bb.stem_n1_w, &bb.stem_n1_b, 32, n1);
        for v in &mut x {
            *v = gelu_approx(*v);
        }
        h = ho;
        w = wo;

        // stem_c2: 32 -> 32, 3x3 s=2 p=1 + LN2d + GELU
        let (ho, wo) = im2col_3x3_pad1(&x, 32, h, w, 2, &mut col);
        let n2 = ho * wo;
        let mut cur = vec![0.0f32; 32 * n2];
        sgemm_bias(&bb.stem_c2_w, &col, &bb.stem_c2_b, &mut cur, 32, 288, n2, &mut b_pack);
        layer_norm_2d_in_place(&mut cur, &bb.stem_n2_w, &bb.stem_n2_b, 32, n2);
        for v in &mut cur {
            *v = gelu_approx(*v);
        }
        h = ho;
        w = wo;

        let mut cur_c = 32usize;
        let mut y_dw = Vec::new();
        let mut y_pw1 = Vec::new();
        let mut y_pw2 = Vec::new();

        for (s_idx, stage) in bb.stages.iter().enumerate() {
            if s_idx > 0 {
                let ds = &bb.downsamples[s_idx - 1];
                layer_norm_2d_in_place(&mut cur, &ds.ln_weight, &ds.ln_bias, ds.c_in, h * w);
                let (nh, nw) = im2col_2x2_stride2(&cur, ds.c_in, h, w, &mut col);
                let nn = nh * nw;
                let mut next = vec![0.0f32; ds.c_out * nn];
                sgemm_bias(
                    &ds.conv_weight,
                    &col,
                    &ds.conv_bias,
                    &mut next,
                    ds.c_out,
                    ds.c_in * 4,
                    nn,
                    &mut b_pack,
                );
                cur = next;
                h = nh;
                w = nw;
                cur_c = ds.c_out;
            }

            let hw = h * w;
            for blk in stage {
                y_dw.resize(blk.c * hw, 0.0);
                dwconv_7x7_pad3(&cur, &blk.dw_weight, &blk.dw_bias, &mut y_dw, blk.c, h, w);
                layer_norm_2d_in_place(&mut y_dw, &blk.ln_weight, &blk.ln_bias, blk.c, hw);

                // pwconv1 (1x1): input y_dw [c, hw] IS already matrix B!
                y_pw1.resize(blk.hidden * hw, 0.0);
                sgemm_bias(
                    &blk.pw1_weight,
                    &y_dw,
                    &blk.pw1_bias,
                    &mut y_pw1,
                    blk.hidden,
                    blk.c,
                    hw,
                    &mut b_pack,
                );
                for v in &mut y_pw1 {
                    *v = gelu_approx(*v);
                }
                grn_in_place(&mut y_pw1, &blk.grn_gamma, &blk.grn_beta, blk.hidden, hw);

                // pwconv2 (1x1): input y_pw1 [hidden, hw] -> [c, hw]
                y_pw2.resize(blk.c * hw, 0.0);
                sgemm_bias(
                    &blk.pw2_weight,
                    &y_pw1,
                    &blk.pw2_bias,
                    &mut y_pw2,
                    blk.c,
                    blk.hidden,
                    hw,
                    &mut b_pack,
                );
                for (dst, &delta) in cur.iter_mut().zip(y_pw2.iter()) {
                    *dst += delta;
                }
            }
        }

        layer_norm_2d_in_place(&mut cur, &bb.final_norm_w, &bb.final_norm_b, cur_c, h * w);
        quadrant_pool_and_neck(&cur, cur_c, h, w, self.neck.as_ref().expect("neck"))
    }

    fn run_spectral_dct_block(
        blk: &SpectralDctBlock,
        x: &mut [f32],
        dct: &[f32],
        dct_t: &[f32],
        h_buf: &mut Vec<f32>,
        dct_tmp: &mut [f32],
        pw1_buf: &mut Vec<f32>,
        pw2_buf: &mut Vec<f32>,
        b_pack: &mut Vec<f32>,
    ) {
        let c = blk.c;
        let n = blk.size;
        let hw = n * n;
        let half_c = c / 2;

        // 1. Global 2D DCT complex-equivalent gating
        h_buf.clear();
        h_buf.extend_from_slice(x);
        layer_norm_2d_in_place(h_buf, &blk.norm1_w, &blk.norm1_b, c, hw);
        transform_2d_in_place(h_buf, c, n, dct, dct_t, dct_tmp);

        for ch in 0..half_c {
            let r_off = ch * hw;
            let i_off = (ch + half_c) * hw;
            let b_r = blk.spec_bias[ch];
            let b_i = blk.spec_bias[ch + half_c];
            for p in 0..hw {
                let r = h_buf[r_off + p];
                let im = h_buf[i_off + p];
                let gr = blk.gate_re[r_off + p];
                let gi = blk.gate_im[r_off + p];
                h_buf[r_off + p] = gr * r - gi * im + b_r;
                h_buf[i_off + p] = gi * r + gr * im + b_i;
            }
        }
        transform_2d_in_place(h_buf, c, n, dct_t, dct, dct_tmp);
        for (dst, &delta) in x.iter_mut().zip(h_buf.iter()) {
            *dst += delta;
        }

        // 2. Residual 1x1 channel FFN with GELU
        h_buf.clear();
        h_buf.extend_from_slice(x);
        layer_norm_2d_in_place(h_buf, &blk.norm2_w, &blk.norm2_b, c, hw);
        pw1_buf.resize(blk.ffn_hidden * hw, 0.0);
        sgemm_bias(
            &blk.ffn_pw1_w,
            h_buf,
            &blk.ffn_pw1_b,
            pw1_buf,
            blk.ffn_hidden,
            c,
            hw,
            b_pack,
        );
        for v in pw1_buf.iter_mut() {
            *v = gelu_approx(*v);
        }
        pw2_buf.resize(c * hw, 0.0);
        sgemm_bias(
            &blk.ffn_pw2_w,
            pw1_buf,
            &blk.ffn_pw2_b,
            pw2_buf,
            c,
            blk.ffn_hidden,
            hw,
            b_pack,
        );
        for (dst, &delta) in x.iter_mut().zip(pw2_buf.iter()) {
            *dst += delta;
        }
    }

    fn forward_fourier_ids_loop(
        m: &FourierIdsLoopModel,
        x6: &[f32],
        n_loops: usize,
    ) -> [f32; EPINET_EMBED_DIM] {
        let h_in_sz = TOPO_CANVAS_SIZE;
        let w_in_sz = TOPO_CANVAS_SIZE;
        let hw64 = h_in_sz * w_in_sz;
        let h_half = h_in_sz / 2;
        let w_half = w_in_sz / 2;
        let hw32 = h_half * w_half;

        // 1. Level-1 orthonormal 2D Haar DWT + FrequencyAdaptiveGate + exact IDWT
        let mut ll = vec![0.0f32; m.in_ch * hw32];
        let mut lh = vec![0.0f32; m.in_ch * hw32];
        let mut hl = vec![0.0f32; m.in_ch * hw32];
        let mut hh = vec![0.0f32; m.in_ch * hw32];

        let mut e_ll = 0.0f32;
        let mut e_lh = 0.0f32;
        let mut e_hl = 0.0f32;
        let mut e_hh = 0.0f32;
        for ch in 0..m.in_ch {
            let x_c = &x6[ch * hw64..(ch + 1) * hw64];
            let o_off = ch * hw32;
            for oy in 0..h_half {
                let r0 = (oy * 2) * w_in_sz;
                let r1 = r0 + w_in_sz;
                let orow = o_off + oy * w_half;
                for ox in 0..w_half {
                    let c0 = ox * 2;
                    let a = x_c[r0 + c0];
                    let b = x_c[r0 + c0 + 1];
                    let c = x_c[r1 + c0];
                    let d = x_c[r1 + c0 + 1];
                    let v_ll = 0.5 * (a + b + c + d);
                    let v_lh = 0.5 * (-a - b + c + d);
                    let v_hl = 0.5 * (-a + b - c + d);
                    let v_hh = 0.5 * (a - b - c + d);
                    ll[orow + ox] = v_ll;
                    lh[orow + ox] = v_lh;
                    hl[orow + ox] = v_hl;
                    hh[orow + ox] = v_hh;
                    e_ll += v_ll * v_ll;
                    e_lh += v_lh * v_lh;
                    e_hl += v_hl * v_hl;
                    e_hh += v_hh * v_hh;
                }
            }
        }
        let inv_band_n = 1.0 / (m.in_ch * hw32) as f32;
        e_ll *= inv_band_n;
        e_lh *= inv_band_n;
        e_hl *= inv_band_n;
        e_hh *= inv_band_n;
        let e_tot = e_ll + e_lh + e_hl + e_hh + 1e-6f32;

        let mut ink_sum = 0.0f32;
        for &v in &x6[..hw64] {
            ink_sum += v;
        }
        let ink_density = ink_sum / hw64 as f32;
        let mut ink_var = 0.0f32;
        for &v in &x6[..hw64] {
            let d = v - ink_density;
            ink_var += d * d;
        }
        let ink_std = (ink_var / hw64 as f32 + 1e-6f32).sqrt();
        let stats = [
            ink_density,
            ink_std,
            (e_lh + e_hl + e_hh) / e_tot,
            e_lh / e_tot,
            e_hl / e_tot,
            e_hh / e_tot,
        ];
        let mut fg_h = vec![0.0f32; m.fg_fc1_b.len()];
        linear_vec(&m.fg_fc1_w, Some(&m.fg_fc1_b), &stats, &mut fg_h);
        for v in &mut fg_h {
            *v = gelu_approx(*v);
        }
        let mut gates = [0.0f32; 4];
        linear_vec(&m.fg_fc2_w, Some(&m.fg_fc2_b), &fg_h, &mut gates);
        for g in &mut gates {
            *g = 2.0 * sigmoid(*g);
        }

        let mut x_recon = vec![0.0f32; m.in_ch * hw64];
        for ch in 0..m.in_ch {
            let o_off = ch * hw32;
            let dst_c = &mut x_recon[ch * hw64..(ch + 1) * hw64];
            for oy in 0..h_half {
                let r0 = (oy * 2) * w_in_sz;
                let r1 = r0 + w_in_sz;
                let orow = o_off + oy * w_half;
                for ox in 0..w_half {
                    let g0 = ll[orow + ox] * gates[0];
                    let g1 = lh[orow + ox] * gates[1];
                    let g2 = hl[orow + ox] * gates[2];
                    let g3 = hh[orow + ox] * gates[3];
                    let c0 = ox * 2;
                    dst_c[r0 + c0] = 0.5 * (g0 - g1 - g2 + g3);
                    dst_c[r0 + c0 + 1] = 0.5 * (g0 - g1 + g2 - g3);
                    dst_c[r1 + c0] = 0.5 * (g0 + g1 - g2 - g3);
                    dst_c[r1 + c0 + 1] = 0.5 * (g0 + g1 + g2 + g3);
                }
            }
        }

        // Spatial stem (64 -> 64 -> 32)
        let mut col = Vec::with_capacity(m.stem_dim * 9 * 1024);
        let mut b_pack = Vec::with_capacity(1024 * 16);
        let (ho, wo) = im2col_3x3_pad1(&x_recon, m.in_ch, h_in_sz, w_in_sz, 1, &mut col);
        let mut s1 = vec![0.0f32; m.stem_dim * ho * wo];
        sgemm_bias(
            &m.stem_conv1_w,
            &col,
            &m.stem_conv1_b,
            &mut s1,
            m.stem_dim,
            m.in_ch * 9,
            ho * wo,
            &mut b_pack,
        );
        layer_norm_2d_in_place(&mut s1, &m.stem_norm1_w, &m.stem_norm1_b, m.stem_dim, ho * wo);
        for v in &mut s1 {
            *v = gelu_approx(*v);
        }

        let (ho2, wo2) = im2col_3x3_pad1(&s1, m.stem_dim, ho, wo, 2, &mut col);
        let mut h = vec![0.0f32; m.stem_dim * ho2 * wo2];
        sgemm_bias(
            &m.stem_conv2_w,
            &col,
            &m.stem_conv2_b,
            &mut h,
            m.stem_dim,
            m.stem_dim * 9,
            ho2 * wo2,
            &mut b_pack,
        );
        layer_norm_2d_in_place(&mut h, &m.stem_norm2_w, &m.stem_norm2_b, m.stem_dim, ho2 * wo2);
        for v in &mut h {
            *v = gelu_approx(*v);
        }

        // Scratch buffers for DCT blocks
        let mut h_buf = Vec::new();
        let mut pw1_buf = Vec::new();
        let mut pw2_buf = Vec::new();
        let mut dct_tmp = vec![0.0f32; m.h32 * m.h32];

        // 2. Stage 1 (32x32) -> Down1 -> Stage 2 (16x16) -> Down2 (8x8)
        for blk in &m.stage1 {
            Self::run_spectral_dct_block(
                blk,
                &mut h,
                &m.dct32,
                &m.dct32_t,
                &mut h_buf,
                &mut dct_tmp,
                &mut pw1_buf,
                &mut pw2_buf,
                &mut b_pack,
            );
        }
        layer_norm_2d_in_place(&mut h, &m.down1.norm_w, &m.down1.norm_b, m.down1.c_in, m.h32 * m.h32);
        let (dh1, dw1) = im2col_3x3_pad1(&h, m.down1.c_in, m.h32, m.h32, 2, &mut col);
        let mut h16_buf = vec![0.0f32; m.down1.c_out * dh1 * dw1];
        sgemm_bias(
            &m.down1.conv_w,
            &col,
            &m.down1.conv_b,
            &mut h16_buf,
            m.down1.c_out,
            m.down1.c_in * 9,
            dh1 * dw1,
            &mut b_pack,
        );
        for blk in &m.stage2 {
            Self::run_spectral_dct_block(
                blk,
                &mut h16_buf,
                &m.dct16,
                &m.dct16_t,
                &mut h_buf,
                &mut dct_tmp,
                &mut pw1_buf,
                &mut pw2_buf,
                &mut b_pack,
            );
        }
        layer_norm_2d_in_place(
            &mut h16_buf,
            &m.down2.norm_w,
            &m.down2.norm_b,
            m.down2.c_in,
            m.h16 * m.h16,
        );
        let (dh2, dw2) = im2col_3x3_pad1(&h16_buf, m.down2.c_in, m.h16, m.h16, 2, &mut col);
        let c3 = m.down2.c_out;
        let hw8 = dh2 * dw2;
        let mut stage3_in = vec![0.0f32; c3 * hw8];
        sgemm_bias(
            &m.down2.conv_w,
            &col,
            &m.down2.conv_b,
            &mut stage3_in,
            c3,
            m.down2.c_in * 9,
            hw8,
            &mut b_pack,
        );

        // 3. Weight-tied looping 8x8 refiner (SpectralDCTBlock + ContinuousHopfieldLayer)
        let mut inj = vec![0.0f32; c3 * hw8];
        sgemm_bias(
            &m.inj_proj_w,
            &stage3_in,
            &m.inj_proj_b,
            &mut inj,
            c3,
            c3,
            hw8,
            &mut b_pack,
        );
        let mut state = stage3_in;
        let hop = &m.loop_hopfield;
        let mut shift = vec![0.0f32; c3];
        let mut scale = vec![0.0f32; c3];
        let mut h_in = vec![0.0f32; c3 * hw8];
        let mut tok = vec![0.0f32; hw8 * c3];
        let mut tok_norm = vec![0.0f32; hw8 * c3];
        let mut q0 = vec![0.0f32; hw8 * c3];
        let mut u_flat = vec![0.0f32; hw8 * c3];
        let mut u_head = vec![0.0f32; hw8 * hop.d_h];
        let mut u_next = vec![0.0f32; hw8 * hop.d_h];
        let mut logits = vec![0.0f32; hop.n_mem];
        let mut retrieved = vec![0.0f32; hw8 * c3];

        let max_steps = m.loop_step_emb.len() / m.d_t;
        let loops = n_loops.clamp(1, max_steps);
        for t in 0..loops {
            let s_t = &m.loop_step_emb[t * m.d_t..(t + 1) * m.d_t];
            linear_vec(&m.adaln_shift_w, Some(&m.adaln_shift_b), s_t, &mut shift);
            linear_vec(&m.adaln_scale_w, Some(&m.adaln_scale_b), s_t, &mut scale);
            for v in &mut scale {
                *v = v.tanh();
            }

            // state + inj_g * inj -> LayerNorm2d -> AdaLN-lite modulation
            for ch in 0..c3 {
                let off = ch * hw8;
                let ig = m.inj_gate_tanh[ch];
                for p in 0..hw8 {
                    h_in[off + p] = state[off + p] + ig * inj[off + p];
                }
            }
            layer_norm_2d_in_place(&mut h_in, &m.adaln_norm_w, &m.adaln_norm_b, c3, hw8);
            for ch in 0..c3 {
                let off = ch * hw8;
                let sc = 1.0 + scale[ch];
                let sh = shift[ch];
                for p in 0..hw8 {
                    h_in[off + p] = h_in[off + p] * sc + sh;
                }
            }

            // Global 8x8 2D DCT spectral mixing
            Self::run_spectral_dct_block(
                &m.loop_dct,
                &mut h_in,
                &m.dct8,
                &m.dct8_t,
                &mut h_buf,
                &mut dct_tmp,
                &mut pw1_buf,
                &mut pw2_buf,
                &mut b_pack,
            );

            // CHW (c3, 64) -> token-major (64, c3)
            for p in 0..hw8 {
                for ch in 0..c3 {
                    tok[p * c3 + ch] = h_in[ch * hw8 + p];
                }
            }

            // Continuous Hopfield associative motif completion (2 CCCP steps per head)
            tok_norm.copy_from_slice(&tok);
            for p in 0..hw8 {
                let row = &mut tok_norm[p * c3..(p + 1) * c3];
                layer_norm_1d_row_in_place(row, &hop.norm_in_w, &hop.norm_in_b);
                linear_vec(&hop.q_proj_w, None, row, &mut q0[p * c3..(p + 1) * c3]);
            }
            for v in &mut q0 {
                *v *= hop.scale;
            }

            for hd in 0..hop.n_heads {
                let keys = &hop.keys_h[hd];
                let beta = hop.beta_h[hd];
                let hd_off = hd * hop.d_h;
                for p in 0..hw8 {
                    u_head[p * hop.d_h..(p + 1) * hop.d_h]
                        .copy_from_slice(&q0[p * c3 + hd_off..p * c3 + hd_off + hop.d_h]);
                }
                for _iter in 0..hop.n_iters {
                    for p in 0..hw8 {
                        let u_row = &u_head[p * hop.d_h..(p + 1) * hop.d_h];
                        for (mi, lslot) in logits.iter_mut().enumerate() {
                            let k_row = &keys[mi * hop.d_h..(mi + 1) * hop.d_h];
                            let mut dot = 0.0f32;
                            for (&uv, &kv) in u_row.iter().zip(k_row.iter()) {
                                dot += uv * kv;
                            }
                            *lslot = dot * beta;
                        }
                        softmax_in_place(&mut logits);
                        let out_row = &mut u_next[p * hop.d_h..(p + 1) * hop.d_h];
                        out_row.fill(0.0);
                        for (mi, &aw) in logits.iter().enumerate() {
                            let k_row = &keys[mi * hop.d_h..(mi + 1) * hop.d_h];
                            for (ov, &kv) in out_row.iter_mut().zip(k_row.iter()) {
                                *ov += aw * kv;
                            }
                        }
                    }
                    std::mem::swap(&mut u_head, &mut u_next);
                }
                for p in 0..hw8 {
                    let src = &u_head[p * hop.d_h..(p + 1) * hop.d_h];
                    let dst = &mut u_flat[p * c3 + hd_off..p * c3 + hd_off + hop.d_h];
                    for (dv, &sv) in dst.iter_mut().zip(src.iter()) {
                        *dv = sv * hop.inv_scale;
                    }
                }
            }

            for p in 0..hw8 {
                let u_row = &u_flat[p * c3..(p + 1) * c3];
                let r_row = &mut retrieved[p * c3..(p + 1) * c3];
                linear_vec(&hop.v_proj_w, Some(&hop.v_proj_b), u_row, r_row);
                let t_row = &mut tok[p * c3..(p + 1) * c3];
                for ch in 0..c3 {
                    t_row[ch] += hop.gate_tanh[ch] * r_row[ch];
                }
                layer_norm_1d_row_in_place(t_row, &hop.norm_out_w, &hop.norm_out_b);
            }

            // token-major (64, c3) -> CHW (c3, 64)
            for p in 0..hw8 {
                for ch in 0..c3 {
                    state[ch * hw8 + p] = tok[p * c3 + ch];
                }
            }
        }

        layer_norm_2d_in_place(&mut state, &m.final_norm_w, &m.final_norm_b, c3, hw8);
        let feat8 = &state;

        // 4. IDC spatial router
        let rtr = &m.router;
        let mut g = vec![0.0f32; 2 * c3];
        let inv_hw8 = 1.0 / hw8 as f32;
        for ch in 0..c3 {
            let plane = &feat8[ch * hw8..(ch + 1) * hw8];
            let mut sum = 0.0f32;
            let mut mx = f32::NEG_INFINITY;
            for &v in plane {
                sum += v;
                if v > mx {
                    mx = v;
                }
            }
            g[ch] = sum * inv_hw8;
            g[c3 + ch] = mx;
        }
        let mut op_h = vec![0.0f32; c3];
        linear_vec(&rtr.op_fc1_w, Some(&rtr.op_fc1_b), &g, &mut op_h);
        layer_norm_1d_row_in_place(&mut op_h, &rtr.op_norm_w, &rtr.op_norm_b);
        for v in &mut op_h {
            *v = gelu_approx(*v);
        }
        let mut op_probs = vec![0.0f32; rtr.num_idc];
        linear_vec(&rtr.op_fc2_w, Some(&rtr.op_fc2_b), &op_h, &mut op_probs);
        softmax_in_place(&mut op_probs);

        let sm_hw = rtr.num_slots * hw8;
        let mut routed_masks = vec![0.0f32; sm_hw];
        let mut slot_active = vec![0.0f32; rtr.num_slots];
        for (k, &pk) in op_probs.iter().enumerate() {
            let m_slice = &rtr.mask_cache[k * sm_hw..(k + 1) * sm_hw];
            for (dst, &mv) in routed_masks.iter_mut().zip(m_slice.iter()) {
                *dst += pk * mv;
            }
            let sa_slice = &rtr.slot_active_table[k * rtr.num_slots..(k + 1) * rtr.num_slots];
            for (dst, &sv) in slot_active.iter_mut().zip(sa_slice.iter()) {
                *dst += pk * sv;
            }
        }

        // Content-aware spatial boundary gate preserving exact mask sum == slot_active
        let mut gate_out = vec![0.0f32; sm_hw];
        sgemm_bias(
            &rtr.gate_conv_w,
            feat8,
            &rtr.gate_conv_b,
            &mut gate_out,
            rtr.num_slots,
            rtr.c_in,
            hw8,
            &mut b_pack,
        );
        for s in 0..rtr.num_slots {
            let off = s * hw8;
            let mut sum = 0.0f32;
            for p in 0..hw8 {
                let cw = 0.5 + sigmoid(gate_out[off + p]);
                let rf = routed_masks[off + p] * cw;
                routed_masks[off + p] = rf;
                sum += rf;
            }
            let scale_s = slot_active[s] / sum.clamp(1e-6f32, 1e6f32);
            for p in 0..hw8 {
                routed_masks[off + p] *= scale_s;
            }
        }

        // Extract and project child-radical slot embeddings (3, slot_dim)
        let mut raw_slot = vec![0.0f32; rtr.c_in];
        let mut rad_slots = vec![0.0f32; rtr.num_slots * rtr.slot_dim];
        for s in 0..rtr.num_slots {
            let m_row = &routed_masks[s * hw8..(s + 1) * hw8];
            for ch in 0..rtr.c_in {
                let plane = &feat8[ch * hw8..(ch + 1) * hw8];
                let mut dot = 0.0f32;
                for (&mv, &fv) in m_row.iter().zip(plane.iter()) {
                    dot += mv * fv;
                }
                raw_slot[ch] = dot;
            }
            let dst = &mut rad_slots[s * rtr.slot_dim..(s + 1) * rtr.slot_dim];
            linear_vec(&rtr.rad_proj_w, Some(&rtr.rad_proj_b), &raw_slot, dst);
            layer_norm_1d_row_in_place(dst, &rtr.rad_norm_w, &rtr.rad_norm_b);
            let sa = slot_active[s];
            for v in dst.iter_mut() {
                *v = gelu_approx(*v) * sa;
            }
        }

        // 5. RadicalTreeMixer
        let mx = &m.mixer;
        let sd = mx.slot_dim;
        let mut op_emb = vec![0.0f32; sd];
        for (k, &pk) in op_probs.iter().enumerate() {
            let row = &mx.op_table[k * sd..(k + 1) * sd];
            for (dst, &ov) in op_emb.iter_mut().zip(row.iter()) {
                *dst += pk * ov;
            }
        }
        let r1 = &rad_slots[0..sd];
        let r2 = &rad_slots[sd..2 * sd];
        let r3 = &rad_slots[2 * sd..3 * sd];
        let s3_act = slot_active[2];

        let mut pair_inter = vec![0.0f32; sd];
        for i in 0..sd {
            pair_inter[i] = r1[i] * r2[i] + s3_act * (r2[i] * r3[i]);
        }
        let mut op_gate = vec![0.0f32; mx.emb_dim];
        linear_vec(&mx.op_gate_w, Some(&mx.op_gate_b), &op_emb, &mut op_gate);
        let mut bilin = vec![0.0f32; mx.emb_dim];
        linear_vec(&mx.bilin_proj_w, Some(&mx.bilin_proj_b), &pair_inter, &mut bilin);
        for i in 0..mx.emb_dim {
            bilin[i] *= sigmoid(op_gate[i]);
        }

        let mut cat_in = Vec::with_capacity(sd * 4);
        cat_in.extend_from_slice(&op_emb);
        cat_in.extend_from_slice(r1);
        cat_in.extend_from_slice(r2);
        cat_in.extend_from_slice(r3);
        let mut mlp_h = vec![0.0f32; mx.hidden_dim];
        linear_vec(&mx.mlp_fc1_w, Some(&mx.mlp_fc1_b), &cat_in, &mut mlp_h);
        layer_norm_1d_row_in_place(&mut mlp_h, &mx.mlp_norm_w, &mx.mlp_norm_b);
        for v in &mut mlp_h {
            *v = gelu_approx(*v);
        }
        let mut mlp = vec![0.0f32; mx.emb_dim];
        linear_vec(&mx.mlp_fc2_w, Some(&mx.mlp_fc2_b), &mlp_h, &mut mlp);

        let mut sum_in = vec![0.0f32; sd];
        for i in 0..sd {
            sum_in[i] = op_emb[i] + r1[i] + r2[i] + r3[i];
        }
        let mut comp_emb = vec![0.0f32; mx.emb_dim];
        linear_vec(&mx.shortcut_w, Some(&mx.shortcut_b), &sum_in, &mut comp_emb);
        for i in 0..mx.emb_dim {
            comp_emb[i] += mlp[i] + bilin[i];
        }
        layer_norm_1d_row_in_place(&mut comp_emb, &mx.out_norm_w, &mx.out_norm_b);

        // 6. Signed-GeM(p=3.0) pyramid residual + BNNeck1d + L2Norm (eps=1e-6)
        let hm = m.h8 / 2;
        let wm = m.h8 / 2;
        let regions: [(usize, usize, usize, usize); 5] = [
            (0, m.h8, 0, m.h8),
            (0, hm, 0, wm),
            (0, hm, wm, m.h8),
            (hm, m.h8, 0, wm),
            (hm, m.h8, wm, m.h8),
        ];
        let mut pyr_cat = vec![0.0f32; c3 * 5];
        for (ri, &(y0, y1, x0, x1)) in regions.iter().enumerate() {
            signed_gem_pool2d_p3(
                feat8,
                c3,
                m.h8,
                m.h8,
                y0,
                y1,
                x0,
                x1,
                &mut pyr_cat[ri * c3..(ri + 1) * c3],
            );
        }
        let mut pyr_emb = [0.0f32; EPINET_EMBED_DIM];
        linear_vec(&m.pyr_fc_w, None, &pyr_cat, &mut pyr_emb);

        let mut emb = [0.0f32; EPINET_EMBED_DIM];
        let mut norm_sq = 0.0f32;
        for i in 0..EPINET_EMBED_DIM {
            let fused = comp_emb[i] + m.pyr_gate_tanh * pyr_emb[i];
            let bn = (fused - m.bn_running_mean[i]) * m.bn_inv_std_weight[i] + m.bn_bias[i];
            emb[i] = bn;
            norm_sq += bn * bn;
        }
        let inv_norm = 1.0 / (norm_sq + 1e-6f32).sqrt();
        for v in &mut emb {
            *v *= inv_norm;
        }
        emb
    }
}

// ============================================================================
// 5. Compact `.epin` (`EPIN0001`) Neural Embedding Sidecar Format
// ============================================================================

/// Quantize a unit-L2 embedding into symmetric absmax `i8` (`[-127, 127]`) + `f32` scale.
#[inline]
pub fn quantize_embedding_i8(emb: &[f32; EPINET_EMBED_DIM]) -> (f32, [i8; EPINET_EMBED_DIM]) {
    let mut absmax = 0.0f32;
    for &v in emb {
        let a = v.abs();
        if a > absmax {
            absmax = a;
        }
    }
    let scale = if absmax > 1e-12 {
        absmax / 127.0
    } else {
        1.0 / 127.0
    };
    let inv_scale = 1.0 / scale;
    let mut q = [0i8; EPINET_EMBED_DIM];
    for (dst, &v) in q.iter_mut().zip(emb.iter()) {
        *dst = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    (scale, q)
}

/// Compute exact inverse L2 norm (`1 / ||q||_2`) for each quantized `i8` embedding row so
/// dot products have zero post-dequantization norm bias (since `scale` cancels out).
#[inline]
pub fn compute_i8_inv_norms(embs_q: &[i8], dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let n = embs_q.len() / dim;
    let mut inv_norms = Vec::with_capacity(n);
    for i in 0..n {
        let row = &embs_q[i * dim..(i + 1) * dim];
        let mut norm_sq = 0i32;
        for &v in row {
            let x = v as i32;
            norm_sq += x * x;
        }
        inv_norms.push(if norm_sq > 0 {
            1.0 / (norm_sq as f32).sqrt()
        } else {
            0.0
        });
    }
    inv_norms
}

/// Compact in-memory representation of a `.epin` (`EPIN0001`) neural embedding sidecar index.
#[derive(Clone, Debug)]
pub struct EpiNetIndex {
    pub dim: usize,
    pub arch: EpiNetArch,
    pub source_hash: u64,
    pub codepoint: Vec<u32>,
    pub book_idx: Vec<u16>,
    pub scales: Vec<f32>,
    /// Precomputed exact `1 / ||emb_q||_2` per entry (runtime-only, not stored in `EPIN0001`).
    pub inv_norms: Vec<f32>,
    /// Contiguous `N * dim` symmetric absmax `i8` embeddings (`128 B` per glyph when `dim = 128`).
    pub embs_q: Vec<i8>,
    /// `(book_id, book_name)` string table matching `.epidx`.
    pub books: Vec<(String, String)>,
}

impl EpiNetIndex {
    #[inline]
    pub fn len(&self) -> usize {
        self.codepoint.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codepoint.is_empty()
    }

    #[inline]
    pub fn char_at(&self, idx: usize) -> char {
        char::from_u32(self.codepoint[idx]).unwrap_or('\u{FFFD}')
    }

    #[inline]
    pub fn emb_slice(&self, idx: usize) -> &[i8] {
        let off = idx * self.dim;
        &self.embs_q[off..off + self.dim]
    }

    /// Return exact inverse L2 norm for quantized entry `idx` (zero-bias cosine multiplier).
    #[inline]
    pub fn inv_norm(&self, idx: usize) -> f32 {
        self.inv_norms
            .get(idx)
            .copied()
            .unwrap_or_else(|| self.scales[idx])
    }

    /// Fixed on-disk byte size per entry (`4 + 2 + 4 + dim` = 138 bytes when `dim = 128`).
    #[inline]
    pub fn bytes_per_entry(&self) -> usize {
        4 + 2 + 4 + self.dim
    }

    /// Save this neural sidecar index to disk in the compact `EPIN0001` binary format.
    pub fn save_to_path(&self, path: &Path) -> Result<u64> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let n = self.len();
        let n_u32 = u32::try_from(n).context(".epin entry count exceeds u32::MAX")?;
        let dim_u16 = u16::try_from(self.dim).context(".epin dim exceeds u16::MAX")?;

        let file = File::create(path)
            .with_context(|| format!("failed to create .epin file: {}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);

        // Header: magic(8) + count(4) + dim(2) + arch_id(1) + reserved(1) + source_hash(8) = 24 B
        w.write_all(&EPIN_MAGIC)?;
        w.write_all(&n_u32.to_le_bytes())?;
        w.write_all(&dim_u16.to_le_bytes())?;
        w.write_all(&[self.arch.arch_id(), 0u8])?;
        w.write_all(&self.source_hash.to_le_bytes())?;

        // Interleaved per-entry records (138 B/entry for dim=128)
        let mut rec = Vec::with_capacity(10 + self.dim);
        for i in 0..n {
            rec.clear();
            rec.extend_from_slice(&self.codepoint[i].to_le_bytes());
            rec.extend_from_slice(&self.book_idx[i].to_le_bytes());
            rec.extend_from_slice(&self.scales[i].to_le_bytes());
            let off = i * self.dim;
            for &q in &self.embs_q[off..off + self.dim] {
                rec.push(q as u8);
            }
            w.write_all(&rec)?;
        }

        // Book string table at end (matching .epidx)
        let book_count = u32::try_from(self.books.len()).context(".epin book count exceeds u32::MAX")?;
        w.write_all(&book_count.to_le_bytes())?;
        for (bid, bname) in &self.books {
            let b1 = bid.as_bytes();
            w.write_all(&(b1.len() as u32).to_le_bytes())?;
            w.write_all(b1)?;
            let b2 = bname.as_bytes();
            w.write_all(&(b2.len() as u32).to_le_bytes())?;
            w.write_all(b2)?;
        }

        w.flush()?;
        drop(w);
        Ok(std::fs::metadata(path)?.len())
    }

    /// Load a `.epin` (`EPIN0001`) binary neural sidecar index from disk.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open .epin index: {}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut hdr = [0u8; 24];
        r.read_exact(&mut hdr)
            .with_context(|| format!("truncated .epin header: {}", path.display()))?;
        if hdr[0..8] != EPIN_MAGIC {
            return Err(anyhow!(
                "invalid .epin magic in {} (expected EPIN0001)",
                path.display()
            ));
        }
        let n = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let dim = u16::from_le_bytes(hdr[12..14].try_into().unwrap()) as usize;
        let arch = EpiNetArch::from_id(hdr[14])
            .ok_or_else(|| anyhow!("unknown .epin arch_id {} in {}", hdr[14], path.display()))?;
        let source_hash = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if dim != EPINET_EMBED_DIM {
            return Err(anyhow!(
                "unsupported .epin embedding dim {dim} in {} (expected {EPINET_EMBED_DIM})",
                path.display()
            ));
        }

        let mut codepoint = Vec::with_capacity(n);
        let mut book_idx = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        let mut embs_q = Vec::with_capacity(n * dim);
        let mut rec = vec![0u8; 10 + dim];

        for _ in 0..n {
            r.read_exact(&mut rec)?;
            codepoint.push(u32::from_le_bytes(rec[0..4].try_into().unwrap()));
            book_idx.push(u16::from_le_bytes(rec[4..6].try_into().unwrap()));
            scales.push(f32::from_le_bytes(rec[6..10].try_into().unwrap()));
            for &b in &rec[10..10 + dim] {
                embs_q.push(b as i8);
            }
        }

        let mut bc_buf = [0u8; 4];
        r.read_exact(&mut bc_buf)?;
        let book_count = u32::from_le_bytes(bc_buf) as usize;
        let mut books = Vec::with_capacity(book_count);
        for _ in 0..book_count {
            let mut l1 = [0u8; 4];
            r.read_exact(&mut l1)?;
            let mut s1 = vec![0u8; u32::from_le_bytes(l1) as usize];
            r.read_exact(&mut s1)?;
            let bid = String::from_utf8(s1).context("invalid UTF-8 book_id in .epin")?;

            let mut l2 = [0u8; 4];
            r.read_exact(&mut l2)?;
            let mut s2 = vec![0u8; u32::from_le_bytes(l2) as usize];
            r.read_exact(&mut s2)?;
            let bname = String::from_utf8(s2).context("invalid UTF-8 book_name in .epin")?;
            books.push((bid, bname));
        }

        for (i, &bi) in book_idx.iter().enumerate() {
            if (bi as usize) >= books.len() {
                return Err(anyhow!(
                    "corrupt .epin: book_idx {bi} out of bounds ({} books) at entry {i}",
                    books.len()
                ));
            }
        }

        let inv_norms = compute_i8_inv_norms(&embs_q, dim);

        Ok(Self {
            dim,
            arch,
            source_hash,
            codepoint,
            book_idx,
            scales,
            inv_norms,
            embs_q,
            books,
        })
    }
}

// ============================================================================
// 6. Parallel `.epin` Builder (`build_neural_index`)
// ============================================================================

/// Configuration for `build-neural-index`.
#[derive(Clone, Debug)]
pub struct BuildNeuralIndexConfig {
    pub chunk_size: usize,
    pub min_fill_ratio: f32,
    pub max_fill_ratio: f32,
    pub min_aspect: f32,
    pub max_aspect: f32,
    pub min_bbox_dim: usize,
    /// Deduplicate identical normalized 64×64 masks (e.g. overlapping volume scans).
    pub dedup_identical: bool,
    pub binarize: BinarizeConfig,
}

impl Default for BuildNeuralIndexConfig {
    fn default() -> Self {
        Self {
            chunk_size: 128,
            min_fill_ratio: 0.015,
            max_fill_ratio: 0.68,
            min_aspect: 0.14,
            max_aspect: 7.0,
            min_bbox_dim: 8,
            dedup_identical: false,
            binarize: BinarizeConfig::default(),
        }
    }
}

/// Summary report emitted by `build_neural_index`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuildNeuralIndexReport {
    pub engine: String,
    pub format: String,
    pub arch: String,
    pub model_path: String,
    pub out_path: String,
    pub zip_count: usize,
    pub book_count: usize,
    pub scanned_entries: usize,
    pub valid_entries: usize,
    pub duplicates_skipped: usize,
    pub filtered_out: usize,
    pub elapsed_ms: f64,
    pub entries_per_sec: f64,
    pub index_bytes: u64,
    pub index_mb: f64,
}

fn passes_neural_quality_filter(mask: &BinaryMask, cfg: &BuildNeuralIndexConfig) -> bool {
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
    fill >= cfg.min_fill_ratio && fill <= cfg.max_fill_ratio
}

struct BuiltNeuralItem {
    book_id: String,
    codepoint: u32,
    member: String,
    mask_hash: u64,
    scale: f32,
    emb_q: [i8; EPINET_EMBED_DIM],
}

/// Build a compact `.epin` (`EPIN0001`) neural embedding sidecar index in parallel from CODH ZIPs.
pub fn build_neural_index(
    model_path: &Path,
    zip_paths: &[PathBuf],
    out_path: &Path,
    cfg: &BuildNeuralIndexConfig,
) -> Result<BuildNeuralIndexReport> {
    let t0 = Instant::now();
    if zip_paths.is_empty() {
        return Err(anyhow!("provide at least one --zips archive for build-neural-index"));
    }

    let model = EpiNetModel::load_from_path(model_path)?;
    let mut chunks: Vec<(PathBuf, Vec<ParsedCodhMember>)> = Vec::new();
    let mut total_scanned = 0usize;
    let csize = cfg.chunk_size.max(1);

    for zp in zip_paths {
        let file = File::open(zp)
            .with_context(|| format!("CODH ZIP archive not found: {}", zp.display()))?;
        let mut archive = ZipArchive::new(BufReader::new(file))
            .with_context(|| format!("invalid ZIP archive: {}", zp.display()))?;
        let fname = zp.file_name().and_then(|s| s.to_str()).unwrap_or_default();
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
            chunks.push((zp.clone(), slice.to_vec()));
        }
    }

    let filtered_counter = AtomicUsize::new(0);
    let chunk_items: Vec<Vec<BuiltNeuralItem>> = chunks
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
                if !passes_neural_quality_filter(&mask, cfg) {
                    filtered_counter.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let (canvas, skel, _aspect) = match prepare_topo_canvas_and_skeleton(&mask) {
                    Some(p) => p,
                    None => {
                        filtered_counter.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                let mhash = mask_hash_fnv1a(&canvas);
                let emb = model.embed_canvas_and_skel(&canvas, &skel);
                let (scale, emb_q) = quantize_embedding_i8(&emb);

                out.push(BuiltNeuralItem {
                    book_id: entry.book_id.clone(),
                    codepoint: entry.ch as u32,
                    member: entry.member.clone(),
                    mask_hash: mhash,
                    scale,
                    emb_q,
                });
            }
            out
        })
        .collect();

    let mut all_items: Vec<BuiltNeuralItem> = chunk_items.into_iter().flatten().collect();
    all_items.sort_by(|a, b| {
        a.book_id
            .cmp(&b.book_id)
            .then_with(|| a.codepoint.cmp(&b.codepoint))
            .then_with(|| a.member.cmp(&b.member))
    });

    let mut duplicates_skipped = 0usize;
    if cfg.dedup_identical {
        let mut seen_hashes: HashSet<(u32, u64)> = HashSet::with_capacity(all_items.len());
        let before = all_items.len();
        all_items.retain(|it| seen_hashes.insert((it.codepoint, it.mask_hash)));
        duplicates_skipped = before - all_items.len();
    }

    let n = all_items.len();
    let mut book_map: HashMap<String, u16> = HashMap::new();
    let mut books: Vec<(String, String)> = Vec::new();
    let mut codepoint = Vec::with_capacity(n);
    let mut book_idx = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    let mut embs_q = Vec::with_capacity(n * EPINET_EMBED_DIM);

    // Deterministic 64-bit FNV-1a source hash over (arch, book_id, codepoint)
    let mut source_hash: u64 = 0xcbf2_9ce4_8422_2325;
    source_hash ^= model.arch().arch_id() as u64;
    source_hash = source_hash.wrapping_mul(0x0000_0100_0000_01b3);

    for item in all_items {
        let bidx = if let Some(&existing) = book_map.get(&item.book_id) {
            existing
        } else {
            let new_id = u16::try_from(books.len()).context("distinct book count exceeds u16::MAX")?;
            let bname = resolve_codh_book_label(&item.book_id);
            books.push((item.book_id.clone(), bname));
            book_map.insert(item.book_id.clone(), new_id);
            new_id
        };
        for &b in item.book_id.as_bytes() {
            source_hash ^= b as u64;
            source_hash = source_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        source_hash ^= item.codepoint as u64;
        source_hash = source_hash.wrapping_mul(0x0000_0100_0000_01b3);

        codepoint.push(item.codepoint);
        book_idx.push(bidx);
        scales.push(item.scale);
        embs_q.extend_from_slice(&item.emb_q);
    }

    let inv_norms = compute_i8_inv_norms(&embs_q, EPINET_EMBED_DIM);

    let index = EpiNetIndex {
        dim: EPINET_EMBED_DIM,
        arch: model.arch(),
        source_hash,
        codepoint,
        book_idx,
        scales,
        inv_norms,
        embs_q,
        books,
    };

    let index_bytes = index.save_to_path(out_path)?;
    let elapsed_secs = t0.elapsed().as_secs_f64();
    let eps = if elapsed_secs > 1e-6 {
        n as f64 / elapsed_secs
    } else {
        0.0
    };

    Ok(BuildNeuralIndexReport {
        engine: "rust".to_string(),
        format: "EPIN0001".to_string(),
        arch: model.arch().as_str().to_string(),
        model_path: model_path.to_string_lossy().to_string(),
        out_path: out_path.to_string_lossy().to_string(),
        zip_count: zip_paths.len(),
        book_count: index.books.len(),
        scanned_entries: total_scanned,
        valid_entries: n,
        duplicates_skipped,
        filtered_out: filtered_counter.load(Ordering::Relaxed),
        elapsed_ms: (elapsed_secs * 1000.0 * 100.0).round() / 100.0,
        entries_per_sec: (eps * 10.0).round() / 10.0,
        index_bytes,
        index_mb: ((index_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
    })
}

// ============================================================================
// 7. Neural Querying (Cosine + CSLS Hubness + Fair Empirical-Bayes Consensus)
// ============================================================================

/// Options controlling `query_neural_index` and multi-model ensemble neural search.
#[derive(Clone, Debug)]
pub struct NeuralQueryConfig {
    pub top_k: usize,
    pub min_book_freq: usize,
    pub merge_variants: bool,
    pub use_csls: bool,
    pub use_consensus: bool,
    pub consensus_weight: f32,
    pub consensus_k_ref: f32,
}

impl Default for NeuralQueryConfig {
    fn default() -> Self {
        Self {
            top_k: 200,
            min_book_freq: 0,
            merge_variants: false,
            use_csls: true,
            use_consensus: true,
            consensus_weight: DEFAULT_NEURAL_CONSENSUS_WEIGHT,
            consensus_k_ref: DEFAULT_CONSENSUS_K_REF,
        }
    }
}

/// Ranked headword hit returned by `query_neural_index` / `query_neural_ensemble`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuralHeadwordHit {
    pub group_cp: u32,
    pub codepoint: u32,
    pub char: String,
    pub book_id: String,
    pub book_name: String,
    pub score: f32,
    pub csls_score: f32,
    pub cosine_score: f32,
    pub consensus_boost: f32,
    pub supporting_books: usize,
    pub mirrored: bool,
}

#[inline]
fn dot_f32_i8(q: &[f32; EPINET_EMBED_DIM], g: &[i8], scale: f32) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0usize;
    while i < EPINET_EMBED_DIM {
        acc0 += q[i] * (g[i] as f32);
        acc1 += q[i + 1] * (g[i + 1] as f32);
        acc2 += q[i + 2] * (g[i + 2] as f32);
        acc3 += q[i + 3] * (g[i + 3] as f32);
        i += 4;
    }
    (acc0 + acc1 + acc2 + acc3) * scale
}

#[inline]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;
    let mut i = 0usize;
    while i < EPINET_EMBED_DIM {
        acc0 += (a[i] as i32) * (b[i] as i32);
        acc1 += (a[i + 1] as i32) * (b[i + 1] as i32);
        acc2 += (a[i + 2] as i32) * (b[i + 2] as i32);
        acc3 += (a[i + 3] as i32) * (b[i + 3] as i32);
        i += 4;
    }
    acc0 + acc1 + acc2 + acc3
}

#[inline]
fn neural_group_cp(cp: u32, merge_variants: bool) -> u32 {
    if merge_variants {
        canonical_variant_codepoint(cp)
    } else {
        cp
    }
}

/// Deterministic SplitMix64 PRNG for reproducible random CSLS anchor sampling.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sample up to `k` distinct elements from `items` uniformly without replacement using a
/// deterministic seeded PRNG (Fisher-Yates partial shuffle).
fn sample_random_anchors(items: &[usize], k: usize, seed: u64) -> Vec<usize> {
    if items.len() <= k {
        return items.to_vec();
    }
    let mut pool = items.to_vec();
    let n = pool.len();
    let mut rng = seed;
    for i in 0..k {
        let j = i + (splitmix64_next(&mut rng) as usize % (n - i));
        pool.swap(i, j);
    }
    pool.truncate(k);
    pool
}

/// Precomputed active subset, deterministic random CSLS anchors, and cached per-entry hubness
/// (`g_hub`) for fast repeated neural queries without per-query O(pool * anchors * D) recomputation.
pub struct NeuralSearchContext<'a> {
    pub index: &'a EpiNetIndex,
    pub active_indices: Vec<usize>,
    pub anchors: Vec<usize>,
    /// Cached CSLS hubness `r_T(g)` aligned 1:1 with `active_indices`.
    pub g_hub: Vec<f32>,
    pub total_books_by_cp: HashMap<u32, usize>,
}

impl<'a> NeuralSearchContext<'a> {
    pub fn build(
        index: &'a EpiNetIndex,
        char_pool: Option<&HashSet<char>>,
        min_book_freq: usize,
        merge_variants: bool,
    ) -> Self {
        let mut pre: Vec<usize> = Vec::with_capacity(index.len());
        for i in 0..index.len() {
            if let Some(pool) = char_pool {
                if !pool.contains(&index.char_at(i)) {
                    continue;
                }
            }
            pre.push(i);
        }

        let active_indices = if min_book_freq > 1 {
            let mut cp_books: HashMap<u32, HashSet<u16>> = HashMap::new();
            for &i in &pre {
                let key = neural_group_cp(index.codepoint[i], merge_variants);
                cp_books.entry(key).or_default().insert(index.book_idx[i]);
            }
            let kept: HashSet<u32> = cp_books
                .into_iter()
                .filter_map(|(cp, bs)| (bs.len() >= min_book_freq).then_some(cp))
                .collect();
            pre.into_iter()
                .filter(|&i| kept.contains(&neural_group_cp(index.codepoint[i], merge_variants)))
                .collect()
        } else {
            pre
        };

        // Count distinct books per headword for Fair Empirical-Bayes consensus
        let mut cp_books: HashMap<u32, Vec<u16>> = HashMap::new();
        for &i in &active_indices {
            let key = neural_group_cp(index.codepoint[i], merge_variants);
            let b = index.book_idx[i];
            let list = cp_books.entry(key).or_default();
            if !list.contains(&b) {
                list.push(b);
            }
        }
        let total_books_by_cp: HashMap<u32, usize> =
            cp_books.into_iter().map(|(k, v)| (k, v.len())).collect();

        // Deterministic seeded random anchor subset (up to 4096, matching Python)
        // avoids correlation from striding over a (book_id, codepoint, member)-sorted gallery.
        let anchors = sample_random_anchors(&active_indices, CSLS_ANCHOR_COUNT, CSLS_ANCHOR_SEED);

        // Precompute & cache per-entry CSLS hubness once at build time.
        let g_hub: Vec<f32> = if anchors.len() >= 2 {
            let idx_slice = &[index];
            if active_indices.len() >= 1024 {
                active_indices
                    .par_iter()
                    .map(|&eidx| compute_csls_hubness_aligned(idx_slice, eidx, &anchors))
                    .collect()
            } else {
                active_indices
                    .iter()
                    .map(|&eidx| compute_csls_hubness_aligned(idx_slice, eidx, &anchors))
                    .collect()
            }
        } else {
            vec![0.0f32; active_indices.len()]
        };

        Self {
            index,
            active_indices,
            anchors,
            g_hub,
            total_books_by_cp,
        }
    }
}

/// Compute top-`K` mean cosine similarity of gallery entry `eidx` against `anchors` across
/// one or more aligned `EpiNetIndex` instances.
fn compute_csls_hubness_aligned(
    indices: &[&EpiNetIndex],
    eidx: usize,
    anchors: &[usize],
) -> f32 {
    if anchors.is_empty() {
        return 0.0;
    }
    let inv_m = 1.0 / indices.len() as f32;
    let mut top = [f32::NEG_INFINITY; CSLS_TOP_K];
    let mut count = 0usize;

    for &aidx in anchors {
        if aidx == eidx {
            continue;
        }
        let mut sim = 0.0f32;
        for idx in indices {
            let d = dot_i8_i8(idx.emb_slice(eidx), idx.emb_slice(aidx)) as f32;
            sim += d * idx.inv_norm(eidx) * idx.inv_norm(aidx);
        }
        sim *= inv_m;

        if count < CSLS_TOP_K {
            top[count] = sim;
            count += 1;
            if count == CSLS_TOP_K {
                top.sort_by(|a, b| a.total_cmp(b));
            }
        } else if sim > top[0] {
            top[0] = sim;
            // Bubble into sorted position (K = 10)
            let mut p = 0;
            while p + 1 < CSLS_TOP_K && top[p] > top[p + 1] {
                top.swap(p, p + 1);
                p += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        top[..count].iter().sum::<f32>() / count as f32
    }
}

/// Check if multiple `.epin` indices are entry-for-entry aligned (same `N`, `codepoint`, `book_idx`).
pub fn indices_are_aligned(indices: &[&EpiNetIndex]) -> bool {
    if indices.len() <= 1 {
        return true;
    }
    let first = indices[0];
    indices[1..].iter().all(|other| {
        other.len() == first.len()
            && other.codepoint == first.codepoint
            && other.book_idx == first.book_idx
    })
}

/// Query a single `.epin` index (given one or more query embeddings, e.g. orig + optional mirrored)
/// using cosine similarity + CSLS hubness + Fair Empirical-Bayes multi-book consensus.
pub fn query_neural_index(
    ctx: &NeuralSearchContext<'_>,
    query_embs: &[([f32; EPINET_EMBED_DIM], bool)],
    cfg: &NeuralQueryConfig,
) -> Vec<NeuralHeadwordHit> {
    query_neural_aligned(&[ctx.index], ctx, &[query_embs], cfg, true)
}

/// Query one or more entry-aligned `.epin` indices jointly (true concatenated multi-model
/// ensemble cosine + joint CSLS hubness + Fair Empirical-Bayes multi-book consensus).
pub fn query_neural_aligned(
    indices: &[&EpiNetIndex],
    ctx: &NeuralSearchContext<'_>,
    per_model_query_embs: &[&[([f32; EPINET_EMBED_DIM], bool)]],
    cfg: &NeuralQueryConfig,
    parallel_inner: bool,
) -> Vec<NeuralHeadwordHit> {
    if indices.is_empty()
        || ctx.active_indices.is_empty()
        || per_model_query_embs.len() != indices.len()
        || per_model_query_embs[0].is_empty()
    {
        return Vec::new();
    }

    let n_models = indices.len();
    let inv_m = 1.0 / n_models as f32;
    let n_views = per_model_query_embs[0].len();

    // Stage 1: Full gallery cosine scan (mean across aligned models, max across orig/mirror views)
    // Uses precomputed exact i8 inv_norm so quantized dot products have zero norm bias.
    let score_entry = |&eidx: &usize| -> (f32, bool) {
        let mut best_cos = f32::NEG_INFINITY;
        let mut best_mir = false;
        for v in 0..n_views {
            let mut sum = 0.0f32;
            for m in 0..n_models {
                let idx = indices[m];
                let q = &per_model_query_embs[m][v].0;
                sum += dot_f32_i8(q, idx.emb_slice(eidx), idx.inv_norm(eidx));
            }
            let c = sum * inv_m;
            if c > best_cos {
                best_cos = c;
                best_mir = per_model_query_embs[0][v].1;
            }
        }
        (best_cos, best_mir)
    };

    let raw_cos: Vec<(f32, bool)> = if parallel_inner {
        ctx.active_indices.par_iter().map(score_entry).collect()
    } else {
        ctx.active_indices.iter().map(score_entry).collect()
    };

    let n_active = ctx.active_indices.len();
    let use_cached_hub = cfg.use_csls
        && indices.len() == 1
        && ctx.anchors.len() >= 2
        && ctx.g_hub.len() == n_active;

    // Stage 2: CSLS hubness penalization.
    // Single-model path applies cached g_hub over the ENTIRE active gallery (O(1) per entry,
    // matching Python eval parity). Multi-model aligned path computes joint hubness on top-M pool.
    let mut scored_pool: Vec<(usize, f32, f32, bool)> = if use_cached_hub {
        let rerank_m = NEURAL_RERANK_POOL.max(cfg.top_k).min(n_active);
        let mut all_pos: Vec<usize> = (0..n_active).collect();
        let csls_score = |pos: usize| -> f32 { 2.0 * raw_cos[pos].0 - ctx.g_hub[pos] };
        if rerank_m < n_active {
            all_pos.select_nth_unstable_by(rerank_m, |&a, &b| {
                csls_score(b)
                    .total_cmp(&csls_score(a))
                    .then_with(|| ctx.active_indices[a].cmp(&ctx.active_indices[b]))
            });
            all_pos.truncate(rerank_m);
        }
        all_pos
            .into_iter()
            .map(|pos| {
                let eidx = ctx.active_indices[pos];
                let (cos_s, mir) = raw_cos[pos];
                (eidx, 2.0 * cos_s - ctx.g_hub[pos], cos_s, mir)
            })
            .collect()
    } else {
        let csls_m = CSLS_CANDIDATE_POOL.max(cfg.top_k * 2).min(n_active);
        let mut pool_pos: Vec<usize> = (0..n_active).collect();
        if csls_m < n_active {
            pool_pos.select_nth_unstable_by(csls_m, |&a, &b| {
                raw_cos[b]
                    .0
                    .total_cmp(&raw_cos[a].0)
                    .then_with(|| ctx.active_indices[a].cmp(&ctx.active_indices[b]))
            });
            pool_pos.truncate(csls_m);
        }

        if cfg.use_csls && ctx.anchors.len() >= 2 {
            let csls_one = |&pos: &usize| -> (usize, f32, f32, bool) {
                let eidx = ctx.active_indices[pos];
                let (cos_s, mir) = raw_cos[pos];
                let hub = compute_csls_hubness_aligned(indices, eidx, &ctx.anchors);
                (eidx, 2.0 * cos_s - hub, cos_s, mir)
            };
            if parallel_inner {
                pool_pos.par_iter().map(csls_one).collect()
            } else {
                pool_pos.iter().map(csls_one).collect()
            }
        } else {
            pool_pos
                .iter()
                .map(|&pos| {
                    let eidx = ctx.active_indices[pos];
                    let (cos_s, mir) = raw_cos[pos];
                    (eidx, cos_s, cos_s, mir)
                })
                .collect()
        }
    };

    scored_pool.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let rerank_m = NEURAL_RERANK_POOL.max(cfg.top_k).min(scored_pool.len());
    scored_pool.truncate(rerank_m);

    // Stage 3: Frequency-Fair Empirical-Bayes Multi-Book Consensus
    let primary = indices[0];
    let pool_cps: Vec<u32> = scored_pool
        .iter()
        .map(|&(eidx, _, _, _)| neural_group_cp(primary.codepoint[eidx], cfg.merge_variants))
        .collect();
    let pool_books: Vec<u16> = scored_pool
        .iter()
        .map(|&(eidx, _, _, _)| primary.book_idx[eidx])
        .collect();
    let pool_csls: Vec<f32> = scored_pool.iter().map(|&(_, s, _, _)| s).collect();

    let (final_scores, boosts) = if cfg.use_consensus && cfg.consensus_weight > 0.0 {
        apply_multibook_consensus_fair(
            &pool_cps,
            &pool_books,
            &pool_csls,
            &ctx.total_books_by_cp,
            cfg.consensus_weight,
            cfg.consensus_k_ref,
        )
    } else {
        (pool_csls.clone(), vec![0.0f32; scored_pool.len()])
    };

    // Aggregate per headword group (retaining best exemplar + supporting distinct book count)
    struct HwAgg {
        best_score: f32,
        best_csls: f32,
        best_cos: f32,
        best_boost: f32,
        best_eidx: usize,
        best_mir: bool,
        books: HashSet<u16>,
    }

    let mut by_hw: HashMap<u32, HwAgg> = HashMap::new();
    for (i, &(eidx, csls_s, cos_s, mir)) in scored_pool.iter().enumerate() {
        let gcp = pool_cps[i];
        let bidx = pool_books[i];
        let fs = final_scores[i];
        let bs = boosts[i];
        match by_hw.get_mut(&gcp) {
            Some(agg) => {
                agg.books.insert(bidx);
                if fs > agg.best_score {
                    agg.best_score = fs;
                    agg.best_csls = csls_s;
                    agg.best_cos = cos_s;
                    agg.best_boost = bs;
                    agg.best_eidx = eidx;
                    agg.best_mir = mir;
                }
            }
            None => {
                let mut books = HashSet::new();
                books.insert(bidx);
                by_hw.insert(
                    gcp,
                    HwAgg {
                        best_score: fs,
                        best_csls: csls_s,
                        best_cos: cos_s,
                        best_boost: bs,
                        best_eidx: eidx,
                        best_mir: mir,
                        books,
                    },
                );
            }
        }
    }

    let mut hits: Vec<NeuralHeadwordHit> = by_hw
        .into_iter()
        .map(|(gcp, agg)| {
            let cp = primary.codepoint[agg.best_eidx];
            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
            let (ref bid, ref bname) = primary.books[primary.book_idx[agg.best_eidx] as usize];
            NeuralHeadwordHit {
                group_cp: gcp,
                codepoint: cp,
                char: ch.to_string(),
                book_id: bid.clone(),
                book_name: bname.clone(),
                score: agg.best_score,
                csls_score: agg.best_csls,
                cosine_score: agg.best_cos,
                consensus_boost: agg.best_boost,
                supporting_books: agg.books.len(),
                mirrored: agg.best_mir,
            }
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.codepoint.cmp(&b.codepoint))
    });
    if cfg.top_k > 0 && hits.len() > cfg.top_k {
        hits.truncate(cfg.top_k);
    }
    hits
}

/// Fuse multiple independent per-model `NeuralHeadwordHit` lists via per-query z-score averaging
/// (used when multiple `.epin` indices are not entry-for-entry aligned).
pub fn fuse_unaligned_neural_hits(
    per_model_hits: &[Vec<NeuralHeadwordHit>],
    top_k: usize,
) -> Vec<NeuralHeadwordHit> {
    if per_model_hits.is_empty() {
        return Vec::new();
    }
    if per_model_hits.len() == 1 {
        let mut out = per_model_hits[0].clone();
        if top_k > 0 && out.len() > top_k {
            out.truncate(top_k);
        }
        return out;
    }

    let mut stats: Vec<(f32, f32, f32)> = Vec::with_capacity(per_model_hits.len());
    let mut maps: Vec<HashMap<u32, &NeuralHeadwordHit>> = Vec::with_capacity(per_model_hits.len());
    let mut all_keys: HashSet<u32> = HashSet::new();

    for hits in per_model_hits {
        let mut mp = HashMap::with_capacity(hits.len());
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut min_v = f32::INFINITY;
        for h in hits {
            mp.insert(h.group_cp, h);
            all_keys.insert(h.group_cp);
            let s = h.score as f64;
            sum += s;
            sum_sq += s * s;
            if h.score < min_v {
                min_v = h.score;
            }
        }
        let n = hits.len().max(1) as f64;
        let mu = (sum / n) as f32;
        let sd = ((sum_sq / n - (mu as f64) * (mu as f64)).max(0.0).sqrt() as f32).max(1e-6);
        let floor = if min_v.is_finite() {
            min_v - 0.5 * sd
        } else {
            mu - 2.0 * sd
        };
        stats.push((mu, sd, floor));
        maps.push(mp);
    }

    let inv_m = 1.0 / per_model_hits.len() as f32;
    let mut fused: Vec<NeuralHeadwordHit> = all_keys
        .into_iter()
        .filter_map(|gcp| {
            let mut z_sum = 0.0f32;
            let mut best_rep: Option<&NeuralHeadwordHit> = None;
            let mut best_z = f32::NEG_INFINITY;
            for (m, mp) in maps.iter().enumerate() {
                let (mu, sd, floor) = stats[m];
                let val = mp.get(&gcp).map(|h| h.score).unwrap_or(floor);
                let z = (val - mu) / sd;
                z_sum += z;
                if let Some(&h) = mp.get(&gcp) {
                    if z > best_z {
                        best_z = z;
                        best_rep = Some(h);
                    }
                }
            }
            best_rep.map(|rep| {
                let mut h = rep.clone();
                h.score = z_sum * inv_m;
                h
            })
        })
        .collect();

    fused.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.codepoint.cmp(&b.codepoint))
    });
    if top_k > 0 && fused.len() > top_k {
        fused.truncate(top_k);
    }
    fused
}

/// Embed one or more query masks (e.g. `raw`, `dog`, `soft`) with an `EpiNetModel`, averaging
/// normalized embeddings across binarization regimes and producing `{orig}` or `{orig, mirrored}`
/// query vectors.
pub fn embed_query_masks(
    model: &EpiNetModel,
    query_masks: &[(BinaryMask, &'static str)],
    mirror: bool,
) -> Vec<([f32; EPINET_EMBED_DIM], bool)> {
    let mirror_flags: &[bool] = if mirror { &[false, true] } else { &[false] };
    let mut out = Vec::with_capacity(mirror_flags.len());

    for &mirrored in mirror_flags {
        let mut acc = [0.0f32; EPINET_EMBED_DIM];
        let mut cnt = 0usize;
        for (mask, _) in query_masks {
            let m = if mirrored {
                mask.flip_horizontal()
            } else {
                mask.clone()
            };
            if let Some((canvas, skel, _)) = prepare_topo_canvas_and_skeleton(&m) {
                let emb = model.embed_canvas_and_skel(&canvas, &skel);
                for (d, &v) in acc.iter_mut().zip(emb.iter()) {
                    *d += v;
                }
                cnt += 1;
            }
        }
        if cnt > 0 {
            let mut norm_sq = 0.0f32;
            for v in &acc {
                norm_sq += v * v;
            }
            let inv = 1.0 / (norm_sq.sqrt() + 1e-8f32);
            for v in &mut acc {
                *v *= inv;
            }
            out.push((acc, mirrored));
        }
    }
    out
}

/// Apply a gentle centered rotation (`angle_deg`) and horizontal aspect scaling (`aspect_x`)
/// to a binary mask using bilinear interpolation (threshold `>= 0.5`).
fn transform_mask_gentle(mask: &BinaryMask, angle_deg: f32, aspect_x: f32) -> BinaryMask {
    if angle_deg.abs() < 1e-4 && (aspect_x - 1.0).abs() < 1e-4 {
        return mask.clone();
    }
    let w = mask.width;
    let h = mask.height;
    if w == 0 || h == 0 {
        return mask.clone();
    }
    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let inv_ax = 1.0 / aspect_x.max(0.25);
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;

    let mut out = BinaryMask::zeros(w, h);
    let sample = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            0.0
        } else {
            mask.data[y as usize * w + x as usize] as f32
        }
    };

    for y in 0..h {
        let dy = y as f32 - cy;
        for x in 0..w {
            let dx = (x as f32 - cx) * inv_ax;
            let sx = dx * cos_a + dy * sin_a + cx;
            let sy = -dx * sin_a + dy * cos_a + cy;
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let v00 = sample(x0, y0);
            let v10 = sample(x0 + 1, y0);
            let v01 = sample(x0, y0 + 1);
            let v11 = sample(x0 + 1, y0 + 1);
            let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                + (v01 * (1.0 - fx) + v11 * fx) * fy;
            if v >= 0.5 {
                out.data[y * w + x] = 1;
            }
        }
    }
    out
}

/// Opt-in gentle geometric test-time augmentation (TTA) embedding helper:
/// averages canonical (`2×`), small rotation (`±4°`), and mild aspect (`±6%`) views
/// across all provided binarization regimes without changing default `embed_query_masks` latency.
pub fn embed_query_masks_tta(
    model: &EpiNetModel,
    query_masks: &[(BinaryMask, &'static str)],
    mirror: bool,
) -> Vec<([f32; EPINET_EMBED_DIM], bool)> {
    // (angle_deg, aspect_x, weight) matching Python gentle TTA recipe
    const TTA_VIEWS: &[(f32, f32, f32)] = &[
        (0.0, 1.0, 2.0),
        (-4.0, 1.0, 1.0),
        (4.0, 1.0, 1.0),
        (0.0, 0.94, 1.0),
        (0.0, 1.06, 1.0),
    ];

    let mirror_flags: &[bool] = if mirror { &[false, true] } else { &[false] };
    let mut out = Vec::with_capacity(mirror_flags.len());

    for &mirrored in mirror_flags {
        let mut acc = [0.0f32; EPINET_EMBED_DIM];
        let mut w_sum = 0.0f32;
        for (mask, _) in query_masks {
            let base = if mirrored {
                mask.flip_horizontal()
            } else {
                mask.clone()
            };
            for &(angle_deg, aspect_x, weight) in TTA_VIEWS {
                let view = transform_mask_gentle(&base, angle_deg, aspect_x);
                if let Some((canvas, skel, _)) = prepare_topo_canvas_and_skeleton(&view) {
                    let emb = model.embed_canvas_and_skel(&canvas, &skel);
                    for (d, &v) in acc.iter_mut().zip(emb.iter()) {
                        *d += v * weight;
                    }
                    w_sum += weight;
                }
            }
        }
        if w_sum > 0.0 {
            let mut norm_sq = 0.0f32;
            for v in &acc {
                norm_sq += v * v;
            }
            let inv = 1.0 / (norm_sq.sqrt() + 1e-8f32);
            for v in &mut acc {
                *v *= inv;
            }
            out.push((acc, mirrored));
        }
    }
    out
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::load_image_path;
    use tempfile::tempdir;

    fn make_synthetic_cross_mask() -> (BinaryMask, BinaryMask) {
        let mut raw = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            for x in 28..36 {
                raw.data[y * 64 + x] = 1;
            }
        }
        for y in 26..34 {
            for x in 10..54 {
                raw.data[y * 64 + x] = 1;
            }
        }
        let (canvas, skel, _) =
            prepare_topo_canvas_and_skeleton(&raw).expect("synthetic cross should normalize");
        (canvas, skel)
    }

    #[test]
    fn test_f16_conversion_special_and_normal() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        // Subnormal smallest positive f16: 2^-24
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-10);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn test_safetensors_loader_f32_f16_i8_dequant() {
        // Build an in-memory safetensors blob with F32, F16, and I8 + F16 per-channel scale
        let mut payload = Vec::new();
        // t_f32: [2] = [1.5, -2.5] -> offsets [0, 8]
        payload.extend_from_slice(&1.5f32.to_le_bytes());
        payload.extend_from_slice(&(-2.5f32).to_le_bytes());
        // t_f16: [2] = [1.0 (0x3C00), -0.5 (0xB800)] -> offsets [8, 12]
        payload.extend_from_slice(&0x3C00u16.to_le_bytes());
        payload.extend_from_slice(&0xB800u16.to_le_bytes());
        // t_i8: [2, 2] = [[10, -20], [30, 40]] -> offsets [12, 16]
        payload.extend_from_slice(&[10u8, (-20i8) as u8, 30u8, 40u8]);
        // t_i8.scale: [2] F16 = [0.5 (0x3800), 2.0 (0x4000)] -> offsets [16, 20]
        payload.extend_from_slice(&0x3800u16.to_le_bytes());
        payload.extend_from_slice(&0x4000u16.to_le_bytes());

        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "t_f32": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "t_f16": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
            "t_i8": {"dtype": "I8", "shape": [2, 2], "data_offsets": [12, 16]},
            "t_i8.scale": {"dtype": "F16", "shape": [2], "data_offsets": [16, 20]}
        })
        .to_string();
        let hdr_bytes = header.as_bytes();
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr_bytes);
        blob.extend_from_slice(&payload);

        let loaded = load_safetensors_bytes(&blob).expect("safetensors bytes should parse");
        assert!(!loaded.contains_key("t_i8.scale"));
        assert_eq!(loaded["t_f32"].data, vec![1.5, -2.5]);
        assert!((loaded["t_f16"].data[0] - 1.0).abs() < 1e-6);
        assert!((loaded["t_f16"].data[1] + 0.5).abs() < 1e-6);
        // Channel 0 scaled by 0.5 -> [5.0, -10.0]; Channel 1 scaled by 2.0 -> [60.0, 80.0]
        assert_eq!(loaded["t_i8"].data, vec![5.0, -10.0, 60.0, 80.0]);
    }

    #[test]
    fn test_build_4ch_geometric_input_invariants() {
        let (canvas, skel) = make_synthetic_cross_mask();
        let x4 = build_4ch_geometric_input(&canvas, &skel);
        let hw = TOPO_CANVAS_SIZE * TOPO_CANVAS_SIZE;
        assert_eq!(x4.len(), 4 * hw);

        let ch0 = &x4[0..hw];
        let ch1 = &x4[hw..2 * hw];
        let ch2 = &x4[2 * hw..3 * hw];
        let ch3 = &x4[3 * hw..4 * hw];

        // Ch 0 is strictly binary {0.0, 1.0}
        assert!(ch0.iter().all(|&v| v == 0.0 || v == 1.0));
        // Ch 1 soft_skel in [0, 1] and >= 0.55 on skeleton pixels
        assert!(ch1.iter().all(|&v| (0.0..=1.0).contains(&v)));
        for (i, &sp) in skel.data.iter().enumerate() {
            if sp != 0 {
                assert!(ch1[i] >= 0.85, "skeleton pixel should have soft_skel >= 0.85");
            }
        }
        // Ch 2 SDF in (-1, 1); positive on deep interior fg, negative on far bg
        assert!(ch2.iter().all(|&v| v > -1.0 && v < 1.0));
        assert!(ch2[0] < -0.9, "corner background pixel should have negative SDF");
        assert!(ch2[30 * 64 + 32] > 0.3, "stroke center pixel should have positive SDF");
        // Ch 3 decay in (0, 1], exactly 1.0 on foreground pixels
        assert!(ch3.iter().all(|&v| v > 0.0 && v <= 1.0));
        for (i, &mp) in canvas.data.iter().enumerate() {
            if mp != 0 {
                assert!((ch3[i] - 1.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_epin_roundtrip_and_neural_query() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("test.epin");

        let mut e0 = [0.0f32; EPINET_EMBED_DIM];
        let mut e1 = [0.0f32; EPINET_EMBED_DIM];
        let mut e2 = [0.0f32; EPINET_EMBED_DIM];
        e0[0] = 0.8;
        e0[1] = 0.6;
        e1[0] = 0.78;
        e1[1] = 0.62578;
        e2[2] = 1.0;

        let (s0, q0) = quantize_embedding_i8(&e0);
        let (s1, q1) = quantize_embedding_i8(&e1);
        let (s2, q2) = quantize_embedding_i8(&e2);

        let mut embs_q = Vec::new();
        embs_q.extend_from_slice(&q0);
        embs_q.extend_from_slice(&q1);
        embs_q.extend_from_slice(&q2);

        let inv_norms = compute_i8_inv_norms(&embs_q, EPINET_EMBED_DIM);
        let idx = EpiNetIndex {
            dim: EPINET_EMBED_DIM,
            arch: EpiNetArch::RepVggTiny,
            source_hash: 0x1234_5678_9ABC_DEF0,
            codepoint: vec![0x6539, 0x6539, 0x4E00],
            book_idx: vec![0, 1, 0],
            scales: vec![s0, s1, s2],
            inv_norms,
            embs_q,
            books: vec![
                ("TE00001".to_string(), "金石韻府".to_string()),
                ("TE00002".to_string(), "摭古遺文".to_string()),
            ],
        };

        let bytes_written = idx.save_to_path(&path).expect("save .epin");
        assert!(bytes_written > 24 + 3 * 138);

        let loaded = EpiNetIndex::load_from_path(&path).expect("load .epin");
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded.arch, EpiNetArch::RepVggTiny);
        assert_eq!(loaded.source_hash, 0x1234_5678_9ABC_DEF0);
        assert_eq!(loaded.codepoint, idx.codepoint);
        assert_eq!(loaded.book_idx, idx.book_idx);
        assert_eq!(loaded.embs_q, idx.embs_q);
        assert_eq!(loaded.books, idx.books);

        let ctx = NeuralSearchContext::build(&loaded, None, 0, false);
        let hits = query_neural_index(&ctx, &[(e0, false)], &NeuralQueryConfig::default());
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].codepoint, 0x6539);
        assert_eq!(hits[0].supporting_books, 2);
        assert!(hits[0].score > hits[1].score);
    }

    fn cosine_128(a: &[f32; EPINET_EMBED_DIM], b: &[f32; EPINET_EMBED_DIM]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..EPINET_EMBED_DIM {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    // Reference FP32 embeddings from pure-NumPy forward passes on the deterministic 64x64 cross
    // (m[12..52, 28..36]=1, m[26..34, 10..54]=1; s[12..52, 32]=1, s[30, 10..54]=1)
    #[allow(clippy::excessive_precision)]
    const SYNTH_REP_REF: [f32; 128] = [
        -0.0386818, 0.0703750, -0.0719582, -0.0365125, -0.0170152, 0.0534317, 0.1504482, 0.0335103,
        0.1859939, -0.0220659, 0.0215815, -0.0409377, 0.0194937, -0.0802978, 0.0303178, 0.0416668,
        0.0056668, 0.1669990, 0.1792972, -0.0896025, -0.0127937, 0.0174421, 0.0011908, 0.1374311,
        0.2164319, 0.0353860, 0.1031902, -0.1278185, -0.0890147, 0.0174446, 0.0342090, -0.1134099,
        0.0653694, 0.1623865, 0.0371006, 0.1347003, 0.0716972, -0.0155829, -0.1386145, -0.1160286,
        -0.0583655, -0.1274801, -0.0526261, 0.0532954, 0.1014780, 0.0818095, 0.1214125, -0.0505575,
        0.0412134, 0.1016274, -0.1561520, 0.0500146, 0.0944874, -0.0866003, 0.0277212, 0.0474455,
        -0.1422576, -0.0359852, 0.0105528, 0.1760064, -0.1011572, 0.1562420, -0.0823829, 0.0658495,
        0.0470735, -0.0454248, 0.0008481, 0.0690617, -0.0282781, -0.0950755, 0.0991532, 0.1052148,
        -0.0246122, 0.0274850, -0.1728580, 0.0464522, -0.0925117, -0.1367812, 0.0334528, 0.0748440,
        -0.0153208, -0.0244284, 0.0856653, 0.0048464, -0.0124199, 0.0610124, 0.0789003, 0.1057457,
        -0.0843602, -0.0836631, -0.0786188, 0.0331515, -0.0765372, -0.0823072, 0.0135397, -0.0580666,
        0.0609801, -0.1007277, -0.0372515, -0.0064679, 0.0901920, 0.1837422, 0.0137636, 0.0069327,
        -0.0469268, -0.0578735, -0.1317631, 0.0017692, -0.0071860, -0.1489131, -0.1545078, -0.1023230,
        -0.0634774, -0.0760293, -0.0861713, -0.0435311, -0.0906571, -0.0599707, 0.1134443, -0.0873149,
        0.0830866, -0.1334592, -0.0870661, -0.1225423, -0.0714654, -0.0252572, -0.0126822, 0.0911241,
    ];
    #[allow(clippy::excessive_precision)]
    const SYNTH_CNX_REF: [f32; 128] = [
        -0.0470851, -0.0193823, 0.0813707, -0.1775939, 0.0286112, -0.0524243, -0.0445076, 0.1153543,
        0.0701797, -0.1319058, 0.0114457, -0.0456040, -0.0689083, -0.1538020, 0.0581539, -0.1410173,
        -0.0442294, 0.0158092, -0.0748867, 0.1180571, 0.0470869, 0.0898135, 0.1759418, 0.0105292,
        0.1009744, -0.1504304, -0.0093777, 0.0771777, -0.0563324, -0.0912656, 0.1649833, -0.0040028,
        -0.0401451, -0.0916927, 0.0964534, -0.0893749, -0.1465909, -0.1126084, 0.0035648, 0.1028421,
        0.0266561, -0.0434889, -0.0287394, 0.0844353, 0.0177060, 0.0992571, -0.0345120, -0.0322113,
        0.0467186, 0.1368055, -0.0375980, 0.0240751, -0.0287918, 0.0034326, -0.1753679, -0.2497903,
        -0.0809011, 0.0377559, 0.1793773, -0.0449964, -0.1757173, -0.2551474, -0.0773348, -0.0319537,
        -0.0170446, 0.0686708, -0.0816616, -0.0513617, -0.0185842, 0.0140262, -0.0684602, 0.2101303,
        -0.0368999, -0.0801122, 0.0695796, -0.1326847, 0.0894072, -0.0257092, -0.1092245, 0.0912225,
        -0.0580216, -0.1117997, 0.1045086, 0.0100139, 0.0099660, -0.0053433, -0.0437517, 0.0289552,
        0.0311247, 0.0319768, 0.0068972, -0.0400002, 0.0005920, -0.0006909, 0.0008127, -0.0827717,
        -0.0557064, 0.0040849, 0.1056722, 0.0043737, 0.0849948, 0.1418981, -0.0301889, 0.1287672,
        -0.1527991, 0.1994701, 0.0391803, 0.0543236, -0.1000770, 0.0099528, -0.0348031, 0.0231496,
        0.0197980, 0.0506440, -0.0039148, 0.0485019, 0.0287571, -0.1467812, 0.0898577, -0.0254474,
        0.0412650, 0.0098017, 0.0155275, 0.0239494, -0.0872184, 0.0818799, -0.0225476, 0.1041317,
    ];

    #[test]
    fn test_both_models_load_and_infer_parity() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repvgg_path = manifest_dir.join("../models/epinet_repvgg_tiny_int8.safetensors");
        let convnext_path = manifest_dir.join("../models/epinet_convnextv2_micro_int8.safetensors");
        if !repvgg_path.exists() || !convnext_path.exists() {
            return;
        }

        let repvgg = EpiNetModel::load_from_path(&repvgg_path).expect("load RepVGG-Tiny int8");
        assert_eq!(repvgg.arch(), EpiNetArch::RepVggTiny);
        let convnext =
            EpiNetModel::load_from_path(&convnext_path).expect("load ConvNeXtV2-Micro int8");
        assert_eq!(convnext.arch(), EpiNetArch::ConvNeXtV2Micro);

        // Deterministic synthetic 64x64 cross matching Python reference exactly (runs everywhere in CI!)
        let mut m = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            for x in 28..36 {
                m.data[y * 64 + x] = 1;
            }
        }
        for y in 26..34 {
            for x in 10..54 {
                m.data[y * 64 + x] = 1;
            }
        }
        let mut s = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            s.data[y * 64 + 32] = 1;
        }
        for x in 10..54 {
            s.data[30 * 64 + x] = 1;
        }

        let e_rep = repvgg.embed_canvas_and_skel(&m, &s);
        let e_cnx = convnext.embed_canvas_and_skel(&m, &s);
        let cos_rep = cosine_128(&e_rep, &SYNTH_REP_REF);
        let cos_cnx = cosine_128(&e_cnx, &SYNTH_CNX_REF);
        assert!(
            cos_rep > 0.9999,
            "RepVGG-Tiny numerical parity failed: cosine={cos_rep:.7}"
        );
        assert!(
            cos_cnx > 0.9999,
            "ConvNeXtV2-Micro numerical parity failed: cosine={cos_cnx:.7}"
        );
        eprintln!(
            "Exact Rust-vs-Python parity (deterministic cross): RepVGG cos={cos_rep:.7}, ConvNeXtV2 cos={cos_cnx:.7}"
        );

        // Public-domain CODH glyph latency + sanity check when present
        let codh_glyph =
            Path::new("/private/tmp/epibench_2026/queries_crossbook/TE00002_000_U+6539.png");
        if codh_glyph.exists() {
            let img = load_image_path(codh_glyph).expect("load CODH glyph");
            let lum = extract_min_rgb(&img);
            let mask = binarize_glyph(&lum, &BinarizeConfig::default()).expect("binarize CODH");
            let (c, sk, _) = prepare_topo_canvas_and_skeleton(&mask).expect("normalize CODH");
            // Warmup + 5 timed runs
            let _ = repvgg.embed_canvas_and_skel(&c, &sk);
            let _ = convnext.embed_canvas_and_skel(&c, &sk);
            let iters = 5usize;
            let t0 = Instant::now();
            let mut er = [0.0f32; EPINET_EMBED_DIM];
            for _ in 0..iters {
                er = repvgg.embed_canvas_and_skel(&c, &sk);
            }
            let dt_rep = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let t1 = Instant::now();
            let mut ec = [0.0f32; EPINET_EMBED_DIM];
            for _ in 0..iters {
                ec = convnext.embed_canvas_and_skel(&c, &sk);
            }
            let dt_cnx = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            assert!((er.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-4);
            assert!((ec.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-4);
            eprintln!("CODH U+6539 mean latency ({iters}x): RepVGG={dt_rep:.2} ms/glyph, ConvNeXtV2={dt_cnx:.2} ms/glyph");
        }
    }

    #[test]
    fn test_i8_inv_norm_compensates_quantization_norm_bias() {
        // Construct a unit vector with a large outlier dim so absmax i8 quantization
        // introduces a measurable L2 norm shrinkage before compensation.
        let mut raw = [0.0f32; EPINET_EMBED_DIM];
        raw[0] = 0.85;
        let tail_sq = 1.0 - raw[0] * raw[0];
        let tail_val = (tail_sq / (EPINET_EMBED_DIM - 1) as f32).sqrt();
        for v in raw.iter_mut().skip(1) {
            *v = tail_val;
        }
        let (scale, q) = quantize_embedding_i8(&raw);
        let inv_norms = compute_i8_inv_norms(&q, EPINET_EMBED_DIM);
        assert_eq!(inv_norms.len(), 1);

        // Exact self-cosine using inv_norm must equal 1.0 to FP32 precision
        let mut deq_norm_sq = 0.0f32;
        for &v in &q {
            let d = (v as f32) * scale;
            deq_norm_sq += d * d;
        }
        let compensated = dot_f32_i8(&raw, &q, inv_norms[0]);
        let raw_dot = dot_f32_i8(&raw, &q, scale);
        // True cosine between raw and dequantized vector q*scale
        let true_cos = raw_dot / deq_norm_sq.sqrt();
        assert!(
            (compensated - true_cos).abs() < 1e-5,
            "inv_norm dot {compensated} should match exact cosine {true_cos} (uncompensated={raw_dot})"
        );

        // Zero vector must produce inv_norm = 0.0 (no NaN/Inf)
        let zeros = [0i8; EPINET_EMBED_DIM];
        assert_eq!(compute_i8_inv_norms(&zeros, EPINET_EMBED_DIM), vec![0.0]);
    }

    #[test]
    fn test_cached_random_anchor_csls_hubness() {
        // Build a synthetic index with a clear hub vector clustered with many neighbors
        // and an isolated vector. Verify deterministic random anchors + cached g_hub match
        // direct compute_csls_hubness_aligned and penalize the hub more than the isolate.
        let n = 40usize;
        let mut codepoint = Vec::with_capacity(n);
        let mut book_idx = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        let mut embs_q = Vec::with_capacity(n * EPINET_EMBED_DIM);

        for i in 0..n {
            let mut v = [0.0f32; EPINET_EMBED_DIM];
            if i < 20 {
                // Tight cluster around dim 0 (high hubness)
                v[0] = 0.99;
                v[1 + (i % 10)] = 0.14;
            } else if i == 20 {
                // Isolated vector along dim 50 (low hubness)
                v[50] = 1.0;
            } else {
                // Orthogonal spread
                v[(i % 100) + 20] = 1.0;
            }
            let (s, q) = quantize_embedding_i8(&v);
            codepoint.push(0x4E00 + i as u32);
            book_idx.push((i % 3) as u16);
            scales.push(s);
            embs_q.extend_from_slice(&q);
        }
        let inv_norms = compute_i8_inv_norms(&embs_q, EPINET_EMBED_DIM);
        let idx = EpiNetIndex {
            dim: EPINET_EMBED_DIM,
            arch: EpiNetArch::RepVggTiny,
            source_hash: 0,
            codepoint,
            book_idx,
            scales,
            inv_norms,
            embs_q,
            books: vec![
                ("B0".to_string(), "Book 0".to_string()),
                ("B1".to_string(), "Book 1".to_string()),
                ("B2".to_string(), "Book 2".to_string()),
            ],
        };

        let ctx = NeuralSearchContext::build(&idx, None, 0, false);
        assert_eq!(ctx.g_hub.len(), ctx.active_indices.len());
        assert_eq!(ctx.anchors.len(), n);

        // Cached hubness must match direct computation exactly
        for (pos, &eidx) in ctx.active_indices.iter().enumerate() {
            let direct = compute_csls_hubness_aligned(&[&idx], eidx, &ctx.anchors);
            assert!(
                (ctx.g_hub[pos] - direct).abs() < 1e-6,
                "cached g_hub mismatch at pos={pos}: {} vs {direct}",
                ctx.g_hub[pos]
            );
        }
        // Hub entry (0) must have strictly higher hubness than isolated entry (20)
        assert!(ctx.g_hub[0] > ctx.g_hub[20] + 0.5);

        // Verify sample_random_anchors is deterministic and contains unique indices
        let full: Vec<usize> = (0..5000).collect();
        let a1 = sample_random_anchors(&full, CSLS_ANCHOR_COUNT, CSLS_ANCHOR_SEED);
        let a2 = sample_random_anchors(&full, CSLS_ANCHOR_COUNT, CSLS_ANCHOR_SEED);
        assert_eq!(a1.len(), CSLS_ANCHOR_COUNT);
        assert_eq!(a1, a2);
        let uniq: HashSet<usize> = a1.iter().copied().collect();
        assert_eq!(uniq.len(), CSLS_ANCHOR_COUNT);
    }

    #[test]
    fn test_embed_query_masks_tta_returns_unit_vectors() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repvgg_path = manifest_dir.join("../models/epinet_repvgg_tiny_int8.safetensors");
        if !repvgg_path.exists() {
            return;
        }
        let model = EpiNetModel::load_from_path(&repvgg_path).expect("load RepVGG-Tiny int8");
        let (canvas, _) = make_synthetic_cross_mask();
        let masks = vec![(canvas, "raw")];

        let base = embed_query_masks(&model, &masks, false);
        let tta = embed_query_masks_tta(&model, &masks, true);
        assert_eq!(base.len(), 1);
        assert_eq!(tta.len(), 2);
        assert!(!tta[0].1);
        assert!(tta[1].1);

        for (emb, _) in &tta {
            let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "TTA embedding norm={norm}");
        }
        let cos = cosine_128(&base[0].0, &tta[0].0);
        assert!(
            cos > 0.90,
            "gentle TTA embedding should stay closely aligned with canonical view: cos={cos}"
        );
    }

    // Reference FP32 embedding from tinygrad forward pass on the exact dequantized
    // `models/epinet_fourier_ids_loop_int8.safetensors` weights for the deterministic 64x64 cross
    // (m[12..52, 28..36]=1, m[26..34, 10..54]=1; s[12..52, 32]=1, s[30, 10..54]=1; n_loops=3).
    #[allow(clippy::excessive_precision)]
    const SYNTH_V6_REF: [f32; 128] = [
        -0.1724447, 0.0233374, 0.0197012, -0.0573070, -0.1964718, 0.0152992, 0.0529056, 0.0328213,
        -0.0164204, 0.0729676, -0.0779916, 0.1804594, 0.0418322, -0.0139867, -0.0639598, 0.0359806,
        -0.0400462, 0.0194579, -0.0611878, -0.1276007, 0.1421462, -0.0448912, 0.0700201, -0.0198907,
        0.0772350, 0.0600416, 0.0508059, -0.0671120, -0.1975016, 0.0129252, 0.0692085, -0.0653966,
        -0.0374774, -0.0805281, -0.0318216, -0.1858056, -0.0263769, 0.0545619, 0.1298155, -0.0600368,
        0.0954126, -0.1728097, 0.0324608, 0.1191710, 0.2179390, -0.0749281, 0.0037552, 0.0765214,
        -0.1136388, 0.0513759, 0.0579108, 0.0792375, 0.2249828, 0.1257928, -0.0280140, 0.0139374,
        -0.1091972, 0.2384732, 0.0577417, -0.0569753, 0.2496329, 0.1419145, 0.0556705, 0.1188538,
        0.0539675, -0.0705947, -0.0158253, -0.0121794, -0.0043511, 0.0176509, 0.0057869, 0.0485985,
        -0.0455464, -0.0346785, 0.0161487, 0.0836995, -0.0108671, -0.0937499, 0.0934304, 0.0126031,
        0.0665330, 0.0072428, 0.0658337, -0.0409129, -0.1484034, -0.0599343, -0.0336278, -0.1422712,
        0.0917861, 0.0145860, 0.0653750, -0.0989925, -0.0121403, -0.0682644, 0.0386304, 0.0331564,
        0.0338416, 0.1278215, -0.0415680, 0.0008775, -0.0695044, 0.1186228, 0.0385505, -0.0916097,
        0.0858140, 0.0123778, 0.0245873, -0.0207610, -0.0277297, -0.0713217, -0.1316128, -0.0552634,
        -0.0158407, -0.0794582, 0.0162726, 0.1234216, -0.0393435, 0.1588510, 0.0698382, -0.0829541,
        -0.0900869, -0.0328612, -0.1036110, 0.0785722, 0.0428304, 0.0769787, 0.0232472, 0.0647268,
    ];

    #[test]
    fn test_build_6ch_geometric_input_invariants() {
        let mut canvas = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            for x in 28..36 {
                canvas.data[y * 64 + x] = 1;
            }
        }
        for y in 26..34 {
            for x in 10..54 {
                canvas.data[y * 64 + x] = 1;
            }
        }
        let mut skel = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            skel.data[y * 64 + 32] = 1;
        }
        for x in 10..54 {
            skel.data[30 * 64 + x] = 1;
        }
        let x6 = build_6ch_geometric_input(&canvas, &skel);
        let hw = TOPO_CANVAS_SIZE * TOPO_CANVAS_SIZE;
        assert_eq!(x6.len(), 6 * hw);

        let ch4 = &x6[4 * hw..5 * hw];
        let ch5 = &x6[5 * hw..6 * hw];

        // Vertical edge at (y=20, x=28) -> positive Sobel orientation; horizontal edge at (y=26, x=15) -> negative
        assert!(ch4[20 * 64 + 28] > 0.5, "vertical edge Sobel orient={}", ch4[20 * 64 + 28]);
        assert!(ch4[26 * 64 + 15] < -0.5, "horizontal edge Sobel orient={}", ch4[26 * 64 + 15]);
        assert!(ch4.iter().all(|&v| (-1.0..=1.0).contains(&v)));

        // Cross center (30, 32) is a 4-way junction (1.0); top tip (12, 32) is an endpoint (0.5); interior (20, 32) is 0.0
        assert!((ch5[30 * 64 + 32] - 1.0).abs() < 1e-6);
        assert!((ch5[12 * 64 + 32] - 0.5).abs() < 1e-6);
        assert_eq!(ch5[20 * 64 + 32], 0.0);

        // Isolated pixel check -> 0.25
        let mut iso_s = BinaryMask::zeros(64, 64);
        iso_s.data[5 * 64 + 5] = 1;
        let x6_iso = build_6ch_geometric_input(&canvas, &iso_s);
        assert!((x6_iso[5 * hw + 5 * 64 + 5] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_fourier_ids_loop_loads_and_matches_python_parity() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let v6_path = manifest_dir.join("../models/epinet_fourier_ids_loop_int8.safetensors");
        if !v6_path.exists() {
            return;
        }
        let model =
            EpiNetModel::load_from_path(&v6_path).expect("load EpiFourierIDSLoop int8");
        assert_eq!(model.arch(), EpiNetArch::FourierIdsLoop);
        assert_eq!(EpiNetArch::from_id(3), Some(EpiNetArch::FourierIdsLoop));
        assert_eq!(model.arch().as_str(), "fourier_ids_loop");

        // Exact same deterministic 64x64 cross used to generate SYNTH_V6_REF in tinygrad
        let mut m = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            for x in 28..36 {
                m.data[y * 64 + x] = 1;
            }
        }
        for y in 26..34 {
            for x in 10..54 {
                m.data[y * 64 + x] = 1;
            }
        }
        let mut s = BinaryMask::zeros(64, 64);
        for y in 12..52 {
            s.data[y * 64 + 32] = 1;
        }
        for x in 10..54 {
            s.data[30 * 64 + x] = 1;
        }

        let emb = model.embed_canvas_and_skel(&m, &s);
        assert!(emb.iter().all(|v| v.is_finite()), "embedding contains NaN/Inf");
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "embedding norm={norm}");

        let cos = cosine_128(&emb, &SYNTH_V6_REF);
        let max_err = emb
            .iter()
            .zip(SYNTH_V6_REF.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 1e-3,
            "EpiFourierIDSLoop Rust-vs-Python parity failed: cos={cos:.7}, max_err={max_err:.7}"
        );

        // Verify test-time looping API accepts T=1 and produces a distinct finite unit vector
        let x6 = build_6ch_geometric_input(&m, &s);
        let emb_t1 = model.embed_6ch_with_loops(&x6, 1);
        let norm_t1 = emb_t1.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_t1 - 1.0).abs() < 1e-4);
        let cos_t1_t3 = cosine_128(&emb_t1, &emb);
        assert!(cos_t1_t3 < 0.9999, "T=1 and T=3 should differ (cos={cos_t1_t3})");

        // Warmup + timed latency readout (release builds give true edge ms/glyph)
        let _ = model.embed_canvas_and_skel(&m, &s);
        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(model.embed_canvas_and_skel(&m, &s));
        }
        let dt_t3 = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(model.embed_6ch_with_loops(&x6, 1));
        }
        let dt_t1 = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        eprintln!(
            "Exact Rust-vs-Python parity (EpiFourierIDSLoop T=3): cos={cos:.7}, max_err={max_err:.7}, T1-vs-T3 cos={cos_t1_t3:.5}, latency T3={dt_t3:.2} ms/glyph (T1={dt_t1:.2} ms/glyph)"
        );
    }
}
