//! Pure-Rust automatic compound radical decomposition (`Left | Right` and `Top / Bottom`)
//! and optional CJKVI Ideographic Description Sequence (IDS) structural intersection
//! (`epigraphy-rs decompose-query`).
//!
//! Workflow:
//! 1. Automatically bipartitions a binarized query glyph along its minimum ink-crossing valley
//!    in X (`x in [0.25W, 0.75W]`) and Y (`y in [0.25H, 0.75H]`) using 8-connected component
//!    clustering + smoothed ink projection valleys, preserving overhanging component strokes.
//! 2. Queries the loaded `EPIDX004` index in-memory on all four extracted sub-glyphs
//!    (`left`, `right`, `top`, `bottom`).
//! 3. When `--ids-file` (CJKVI `ids.txt`) is supplied, intersects Top-`K` `(Left, Right)`
//!    candidates against `⿰`/`⿲`/`⿺`/`⿸`/`⿹`/`⿵`/`⿶`/`⿴` IDS patterns and Top-`K`
//!    `(Top, Bottom)` candidates against `⿱`/`⿳` (plus vertical surrounds `⿵`/`⿶`/`⿴`),
//!    with built-in radical-variant equivalence (`氵↔水`, `亻↔人`, `忄↔心`, `扌↔手`, `衤↔衣`,
//!    `礻↔示`, `阝↔阜/邑`, `辶↔辵`, `艹↔艸`, `⺮↔竹`, `釒↔金`, `飠↔食`, `糹↔糸`, `犭↔犬`,
//!    `王↔玉`, etc.) and orthographic CJK variant expansion.
//! 4. Re-scores every IDS-shortlisted compound headword directly against the FULL query glyph
//!    in `EPIDX004` (with full Stage-2 `U-SG-FGW + Chamfer + ElasticQuad` structural reranking).

use crate::codh::ExpectedRankInfo;
use crate::epidx::{
    compute_total_books_by_cp, extract_query_masks_for_index, query_loaded_epidx_masks, EpidxIndex,
    IndexHit, IndexQueryMode, QueryIndexConfig, DEFAULT_CONSENSUS_WEIGHT, DEFAULT_RERANK_POOL,
};
use crate::preprocess::{
    remove_dust_specks, tight_bbox, BBox, BinarizeConfig, BinaryMask, PreprocessConfig,
};
use crate::variants::{canonical_variant_codepoint, chars_equivalent, variant_aliases};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

/// Standard Kangxi / CJKVI radical-form <-> standalone-character equivalence groups.
pub const RADICAL_VARIANT_GROUPS: &[&str] = &[
    "氵水氺⺡",
    "亻人𠆢⺅",
    "忄心⺗⺖",
    "扌手龵⺘",
    "衤衣⻂",
    "礻示⺭⺬",
    "阝阜邑⻖⻏⻕",
    "辶辵⻌⻍⻎",
    "艹艸⺾⺿⻀",
    "⺮竹",
    "釒金钅⻐",
    "飠食饣𩙿⻠⻝",
    "糹糸纟",
    "犭犬⺨",
    "王玉⺩",
    "灬火⺣",
    "月肉⺼⺝",
    "刂刀",
    "攵攴",
    "訁言讠",
    "貝贝",
    "門门",
    "馬马",
    "車车⻋",
    "魚鱼",
    "鳥鸟",
    "見见",
    "頁页",
    "風风",
    "韋韦",
    "⻊足",
    "⺳网罒⺲",
    "⺥爫爪",
    "⻁虎虍",
    "⻃西覀",
    "⻗雨",
    "⻤鬼",
    "⻪龜",
    "⺹老耂",
    "⺶⺷羊",
    "⺋卩",
    "⺽臼",
    "⺟母",
    "⺎兀尢",
    "⺍小",
    "⺫目",
    "⻒镸長",
    "⻘青",
];

fn radical_variant_lookup() -> &'static HashMap<char, Vec<char>> {
    static MAP: OnceLock<HashMap<char, Vec<char>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut adj: HashMap<char, HashSet<char>> = HashMap::new();
        for &group in RADICAL_VARIANT_GROUPS {
            let chars: Vec<char> = group.chars().collect();
            for &a in &chars {
                let entry = adj.entry(a).or_default();
                for &b in &chars {
                    entry.insert(b);
                }
            }
        }
        adj.into_iter()
            .map(|(k, v)| {
                let mut vec: Vec<char> = v.into_iter().collect();
                vec.sort_unstable();
                (k, vec)
            })
            .collect()
    })
}

/// Expand a character into itself plus all standard radical-form variants and paleographic/CJK
/// orthographic variants (e.g., `水 -> {水, 氵, 氺, ⺡}`, `阜 -> {阜, 阝, 邑, ...}`).
pub fn expand_radical_variants(ch: char) -> Vec<char> {
    let mut set: HashSet<char> = HashSet::new();
    set.insert(ch);

    let mut queue: VecDeque<char> = VecDeque::new();
    queue.push_back(ch);

    let rad_map = radical_variant_lookup();
    while let Some(cur) = queue.pop_front() {
        if let Some(group) = rad_map.get(&cur) {
            for &v in group {
                if set.insert(v) {
                    queue.push_back(v);
                }
            }
        }
        for v in variant_aliases(cur) {
            if set.insert(v) {
                queue.push_back(v);
            }
        }
    }

    let mut out: Vec<char> = set.into_iter().collect();
    out.sort_unstable();
    out
}

/// Result of automatic spatial bipartition of a binary glyph mask into Left/Right and Top/Bottom halves.
#[derive(Clone, Debug)]
pub struct GlyphHalves {
    pub tight_bbox: BBox,
    /// Optimal X split coordinate in tight-cropped `[0, cw)` coordinates.
    pub split_x: usize,
    /// Optimal Y split coordinate in tight-cropped `[0, ch)` coordinates.
    pub split_y: usize,
    /// Normalized split position `split_x / cw`.
    pub split_x_frac: f32,
    /// Normalized split position `split_y / ch`.
    pub split_y_frac: f32,
    /// Smoothed column ink crossing fraction at `split_x` (lower = cleaner vertical valley).
    pub x_valley_cost: f32,
    /// Smoothed row ink crossing fraction at `split_y` (lower = cleaner horizontal valley).
    pub y_valley_cost: f32,
    pub left: BinaryMask,
    pub right: BinaryMask,
    pub top: BinaryMask,
    pub bottom: BinaryMask,
}

#[derive(Clone, Debug)]
struct ConnectedComp {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    pixels: Vec<(usize, usize)>,
}

fn extract_8cc(mask: &BinaryMask) -> Vec<ConnectedComp> {
    let w = mask.width;
    let h = mask.height;
    let mut visited = vec![0u8; w * h];
    let mut queue = VecDeque::with_capacity(64);
    let mut comps = Vec::new();

    for sy in 0..h {
        let row_off = sy * w;
        for sx in 0..w {
            let sidx = row_off + sx;
            if mask.data[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            queue.push_back((sx, sy));
            let mut pixels = Vec::with_capacity(32);
            let mut x0 = sx;
            let mut x1 = sx + 1;
            let mut y0 = sy;
            let mut y1 = sy + 1;

            while let Some((x, y)) = queue.pop_front() {
                pixels.push((x, y));
                if x < x0 {
                    x0 = x;
                }
                if x + 1 > x1 {
                    x1 = x + 1;
                }
                if y < y0 {
                    y0 = y;
                }
                if y + 1 > y1 {
                    y1 = y + 1;
                }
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
            comps.push(ConnectedComp {
                x0,
                x1,
                y0,
                y1,
                pixels,
            });
        }
    }
    comps
}

fn pad_tight_submask(mask: &BinaryMask, pad: usize) -> BinaryMask {
    let Some(bb) = tight_bbox(mask) else {
        return mask.clone();
    };
    let cw = bb.width();
    let ch = bb.height();
    let nw = cw + 2 * pad;
    let nh = ch + 2 * pad;
    let mut out = BinaryMask::zeros(nw, nh);
    for y in 0..ch {
        let src = (bb.y0 + y) * mask.width + bb.x0;
        let dst = (pad + y) * nw + pad;
        out.data[dst..dst + cw].copy_from_slice(&mask.data[src..src + cw]);
    }
    out
}

/// Automatically bipartition a binary glyph mask into `(Left, Right)` and `(Top, Bottom)` halves
/// by finding the minimum ink-crossing valley split along X (`[0.25W, 0.75W]`) and Y
/// (`[0.25H, 0.75H]`) using connected-component clustering + smoothed ink projection valleys.
pub fn auto_split_glyph_halves(mask: &BinaryMask) -> Option<GlyphHalves> {
    let bb = tight_bbox(mask)?;
    let cw = bb.width();
    let ch = bb.height();
    if cw < 8 || ch < 8 {
        return None;
    }
    let cropped = mask.crop(bb);
    let total_ink = cropped.count_ones();
    if total_ink < 16 {
        return None;
    }

    let comps = extract_8cc(&cropped);

    // 1D ink projections
    let mut col_proj = vec![0usize; cw];
    let mut row_proj = vec![0usize; ch];
    for (y, row_cnt) in row_proj.iter_mut().enumerate().take(ch) {
        let row = &cropped.data[y * cw..(y + 1) * cw];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                col_proj[x] += 1;
                *row_cnt += 1;
            }
        }
    }

    let min_side_ink = ((total_ink as f32) * 0.08).round() as usize;
    let total_ink_f = total_ink as f32;

    // --- Optimal X split in [0.25W, 0.75W] ---
    let x_lo = ((0.25 * cw as f32).round() as usize).clamp(1, cw - 1);
    let x_hi = ((0.75 * cw as f32).round() as usize).clamp(x_lo, cw - 1);

    let mut col_prefix = vec![0usize; cw + 1];
    for x in 0..cw {
        col_prefix[x + 1] = col_prefix[x] + col_proj[x];
    }

    let mut best_x = (x_lo + x_hi) / 2;
    let mut best_x_cost = f32::INFINITY;
    let mut best_x_valley = 1.0f32;
    let mut found_balanced_x = false;

    for pass in 0..2 {
        for x in x_lo..=x_hi {
            let left_ink = col_prefix[x];
            let right_ink = total_ink.saturating_sub(left_ink);
            if pass == 0 && (left_ink < min_side_ink || right_ink < min_side_ink) {
                continue;
            }
            let c_mid = col_proj[x] as f32;
            let c_prev = col_proj[x.saturating_sub(1)] as f32;
            let c_next = col_proj[(x + 1).min(cw - 1)] as f32;
            let valley = (0.5 * c_mid + 0.25 * c_prev + 0.25 * c_next) / ch as f32;

            let mut comp_cross = 0.0f32;
            for c in &comps {
                if c.x0 < x && c.x1 > x {
                    let n_left = c.pixels.iter().filter(|&&(px, _)| px < x).count();
                    let n_right = c.pixels.len().saturating_sub(n_left);
                    comp_cross += n_left.min(n_right) as f32 / total_ink_f;
                }
            }

            let center_pen = 0.08 * ((x as f32 / cw as f32) - 0.5).abs();
            let cost = valley + 1.5 * comp_cross + center_pen;
            if cost < best_x_cost {
                best_x_cost = cost;
                best_x = x;
                best_x_valley = valley;
                if pass == 0 {
                    found_balanced_x = true;
                }
            }
        }
        if found_balanced_x {
            break;
        }
    }

    // Build Left & Right masks via component-aware assignment
    let mut left_raw = BinaryMask::zeros(cw, ch);
    let mut right_raw = BinaryMask::zeros(cw, ch);
    for c in &comps {
        if c.x1 <= best_x {
            for &(px, py) in &c.pixels {
                left_raw.set(px, py, true);
            }
        } else if c.x0 >= best_x {
            for &(px, py) in &c.pixels {
                right_raw.set(px, py, true);
            }
        } else {
            let n_left = c.pixels.iter().filter(|&&(px, _)| px < best_x).count();
            let n_right = c.pixels.len().saturating_sub(n_left);
            if n_left * 5 >= c.pixels.len() * 4 {
                for &(px, py) in &c.pixels {
                    left_raw.set(px, py, true);
                }
            } else if n_right * 5 >= c.pixels.len() * 4 {
                for &(px, py) in &c.pixels {
                    right_raw.set(px, py, true);
                }
            } else {
                for &(px, py) in &c.pixels {
                    if px < best_x {
                        left_raw.set(px, py, true);
                    } else {
                        right_raw.set(px, py, true);
                    }
                }
            }
        }
    }
    if left_raw.count_ones() < 6 || right_raw.count_ones() < 6 {
        left_raw = BinaryMask::zeros(cw, ch);
        right_raw = BinaryMask::zeros(cw, ch);
        for y in 0..ch {
            for x in 0..cw {
                if cropped.get(x, y) {
                    if x < best_x {
                        left_raw.set(x, y, true);
                    } else {
                        right_raw.set(x, y, true);
                    }
                }
            }
        }
    }

    // --- Optimal Y split in [0.25H, 0.75H] ---
    let y_lo = ((0.25 * ch as f32).round() as usize).clamp(1, ch - 1);
    let y_hi = ((0.75 * ch as f32).round() as usize).clamp(y_lo, ch - 1);

    let mut row_prefix = vec![0usize; ch + 1];
    for y in 0..ch {
        row_prefix[y + 1] = row_prefix[y] + row_proj[y];
    }

    let mut best_y = (y_lo + y_hi) / 2;
    let mut best_y_cost = f32::INFINITY;
    let mut best_y_valley = 1.0f32;
    let mut found_balanced_y = false;

    for pass in 0..2 {
        for y in y_lo..=y_hi {
            let top_ink = row_prefix[y];
            let bot_ink = total_ink.saturating_sub(top_ink);
            if pass == 0 && (top_ink < min_side_ink || bot_ink < min_side_ink) {
                continue;
            }
            let r_mid = row_proj[y] as f32;
            let r_prev = row_proj[y.saturating_sub(1)] as f32;
            let r_next = row_proj[(y + 1).min(ch - 1)] as f32;
            let valley = (0.5 * r_mid + 0.25 * r_prev + 0.25 * r_next) / cw as f32;

            let mut comp_cross = 0.0f32;
            for c in &comps {
                if c.y0 < y && c.y1 > y {
                    let n_top = c.pixels.iter().filter(|&&(_, py)| py < y).count();
                    let n_bot = c.pixels.len().saturating_sub(n_top);
                    comp_cross += n_top.min(n_bot) as f32 / total_ink_f;
                }
            }

            let center_pen = 0.08 * ((y as f32 / ch as f32) - 0.5).abs();
            let cost = valley + 1.5 * comp_cross + center_pen;
            if cost < best_y_cost {
                best_y_cost = cost;
                best_y = y;
                best_y_valley = valley;
                if pass == 0 {
                    found_balanced_y = true;
                }
            }
        }
        if found_balanced_y {
            break;
        }
    }

    // Build Top & Bottom masks via component-aware assignment
    let mut top_raw = BinaryMask::zeros(cw, ch);
    let mut bot_raw = BinaryMask::zeros(cw, ch);
    for c in &comps {
        if c.y1 <= best_y {
            for &(px, py) in &c.pixels {
                top_raw.set(px, py, true);
            }
        } else if c.y0 >= best_y {
            for &(px, py) in &c.pixels {
                bot_raw.set(px, py, true);
            }
        } else {
            let n_top = c.pixels.iter().filter(|&&(_, py)| py < best_y).count();
            let n_bot = c.pixels.len().saturating_sub(n_top);
            if n_top * 5 >= c.pixels.len() * 4 {
                for &(px, py) in &c.pixels {
                    top_raw.set(px, py, true);
                }
            } else if n_bot * 5 >= c.pixels.len() * 4 {
                for &(px, py) in &c.pixels {
                    bot_raw.set(px, py, true);
                }
            } else {
                for &(px, py) in &c.pixels {
                    if py < best_y {
                        top_raw.set(px, py, true);
                    } else {
                        bot_raw.set(px, py, true);
                    }
                }
            }
        }
    }
    if top_raw.count_ones() < 6 || bot_raw.count_ones() < 6 {
        top_raw = BinaryMask::zeros(cw, ch);
        bot_raw = BinaryMask::zeros(cw, ch);
        for y in 0..ch {
            for x in 0..cw {
                if cropped.get(x, y) {
                    if y < best_y {
                        top_raw.set(x, y, true);
                    } else {
                        bot_raw.set(x, y, true);
                    }
                }
            }
        }
    }

    let left = pad_tight_submask(&remove_dust_specks(&left_raw), 4);
    let right = pad_tight_submask(&remove_dust_specks(&right_raw), 4);
    let top = pad_tight_submask(&remove_dust_specks(&top_raw), 4);
    let bottom = pad_tight_submask(&remove_dust_specks(&bot_raw), 4);

    Some(GlyphHalves {
        tight_bbox: bb,
        split_x: best_x,
        split_y: best_y,
        split_x_frac: (best_x as f32 / cw as f32 * 1000.0).round() / 1000.0,
        split_y_frac: (best_y as f32 / ch as f32 * 1000.0).round() / 1000.0,
        x_valley_cost: (best_x_valley * 10000.0).round() / 10000.0,
        y_valley_cost: (best_y_valley * 10000.0).round() / 10000.0,
        left,
        right,
        top,
        bottom,
    })
}

/// Arity of Unicode Ideographic Description Characters (U+2FF0..=U+2FFF).
#[inline]
fn ids_operator_arity(ch: char) -> Option<usize> {
    match ch {
        '⿰' | '⿱' | '⿴' | '⿵' | '⿶' | '⿷' | '⿸' | '⿹' | '⿺' | '⿻' | '⿼' | '⿽' => Some(2),
        '⿲' | '⿳' => Some(3),
        '⿾' | '⿿' => Some(1),
        _ => None,
    }
}

/// AST node representing an IDS decomposition tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdsNode {
    Leaf(String),
    Op { op: char, children: Vec<IdsNode> },
}

impl IdsNode {
    pub fn to_ids_string(&self) -> String {
        match self {
            IdsNode::Leaf(s) => s.clone(),
            IdsNode::Op { op, children } => {
                let mut out = String::new();
                out.push(*op);
                for c in children {
                    out.push_str(&c.to_ids_string());
                }
                out
            }
        }
    }

    pub fn collect_single_char_leaves(&self, out: &mut Vec<char>) {
        match self {
            IdsNode::Leaf(s) => {
                let mut it = s.chars();
                if let (Some(c), None) = (it.next(), it.next()) {
                    out.push(c);
                }
            }
            IdsNode::Op { children, .. } => {
                for c in children {
                    c.collect_single_char_leaves(out);
                }
            }
        }
    }
}

fn strip_ids_regional_tags(raw: &str) -> &str {
    let mut s = raw.trim();
    loop {
        if let Some(rest) = s.strip_suffix(']') {
            if let Some(open) = rest.rfind('[') {
                s = rest[..open].trim();
                continue;
            }
        }
        return s;
    }
}

fn tokenize_ids_sequence(seq: &str) -> Vec<String> {
    let clean = strip_ids_regional_tags(seq);
    let mut tokens = Vec::new();
    let chars: Vec<char> = clean.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '&' {
            if let Some(end_rel) = chars[i..].iter().position(|&x| x == ';') {
                let tok: String = chars[i..=i + end_rel].iter().collect();
                tokens.push(tok);
                i += end_rel + 1;
                continue;
            }
        }
        if c == '{' {
            if let Some(end_rel) = chars[i..].iter().position(|&x| x == '}') {
                let tok: String = chars[i..=i + end_rel].iter().collect();
                tokens.push(tok);
                i += end_rel + 1;
                continue;
            }
        }
        tokens.push(c.to_string());
        i += 1;
    }
    tokens
}

/// Parse an IDS string (e.g. `⿰氵工` or `⿰方⿱𠂉矢[GT]`) into an [`IdsNode`] tree.
pub fn parse_ids_node(sequence: &str) -> Option<IdsNode> {
    let tokens = tokenize_ids_sequence(sequence);
    if tokens.is_empty() {
        return None;
    }
    fn parse_at(tokens: &[String], pos: &mut usize) -> Option<IdsNode> {
        if *pos >= tokens.len() {
            return None;
        }
        let tok = &tokens[*pos];
        *pos += 1;
        let mut it = tok.chars();
        if let (Some(c), None) = (it.next(), it.next()) {
            if let Some(arity) = ids_operator_arity(c) {
                let mut children = Vec::with_capacity(arity);
                for _ in 0..arity {
                    children.push(parse_at(tokens, pos)?);
                }
                return Some(IdsNode::Op { op: c, children });
            }
        }
        Some(IdsNode::Leaf(tok.clone()))
    }

    let mut pos = 0usize;
    let root = parse_at(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return None;
    }
    Some(root)
}

/// Parsed entry from a CJKVI `ids.txt` file.
#[derive(Clone, Debug)]
pub struct IdsEntry {
    pub ch: char,
    pub codepoint: u32,
    pub trees: Vec<IdsNode>,
    pub sequences: Vec<String>,
}

/// In-memory CJKVI IDS database for fast compound radical intersection.
#[derive(Clone, Debug, Default)]
pub struct IdsDatabase {
    pub entries: Vec<IdsEntry>,
    pub seq_to_chars: HashMap<String, Vec<char>>,
}

impl IdsDatabase {
    /// Parse standard CJKVI `ids.txt` text (`U+XXXX\tCHAR\tIDS1[\tIDS2...]`).
    pub fn from_text(text: &str) -> Self {
        let mut entries = Vec::new();
        let mut seq_to_chars: HashMap<String, Vec<char>> = HashMap::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(";;") {
                continue;
            }
            let mut cols = line.split('\t');
            let Some(_cp_str) = cols.next() else {
                continue;
            };
            let Some(char_col) = cols.next() else {
                continue;
            };
            let mut char_it = char_col.trim().chars();
            let (Some(ch), None) = (char_it.next(), char_it.next()) else {
                continue;
            };
            let mut trees = Vec::new();
            let mut sequences = Vec::new();
            for raw_seq in cols {
                let cleaned = strip_ids_regional_tags(raw_seq);
                if cleaned.is_empty() {
                    continue;
                }
                if let Some(tree) = parse_ids_node(cleaned) {
                    let norm_seq = tree.to_ids_string();
                    if matches!(tree, IdsNode::Op { .. }) {
                        seq_to_chars.entry(norm_seq.clone()).or_default().push(ch);
                    }
                    trees.push(tree);
                    sequences.push(norm_seq);
                }
            }
            if !trees.is_empty() {
                entries.push(IdsEntry {
                    ch,
                    codepoint: ch as u32,
                    trees,
                    sequences,
                });
            }
        }

        Self {
            entries,
            seq_to_chars,
        }
    }

    /// Load and parse a CJKVI `ids.txt` file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read IDS file: {}", path.display()))?;
        Ok(Self::from_text(&text))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Evidence explaining how an IDS compound candidate was shortlisted from half queries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdsMatchEvidence {
    pub axis: String,
    pub operator: String,
    pub ids_sequence: String,
    pub part_a: String,
    pub part_b: String,
    pub part_a_score: f32,
    pub part_b_score: f32,
    pub pair_score: f32,
}

fn is_tiny_primitive_stroke(c: char) -> bool {
    matches!(
        c,
        '一' | '丨' | '丶' | '丿' | '乙' | '亅' | '二' | '八' | '十' | '卜' | '又' | '口'
    )
}

fn build_expanded_radical_map(cands: &[(char, f32)]) -> HashMap<char, (f32, char)> {
    let mut map: HashMap<char, (f32, char)> = HashMap::with_capacity(cands.len() * 3);
    for &(orig, score) in cands {
        for v in expand_radical_variants(orig) {
            map.entry(v)
                .and_modify(|prev| {
                    if score > prev.0 {
                        *prev = (score, orig);
                    }
                })
                .or_insert((score, orig));
        }
    }
    map
}

fn match_ids_child(
    node: &IdsNode,
    rad_map: &HashMap<char, (f32, char)>,
    seq_to_chars: &HashMap<String, Vec<char>>,
) -> Option<(f32, char)> {
    match node {
        IdsNode::Leaf(s) => {
            let mut it = s.chars();
            let (Some(c), None) = (it.next(), it.next()) else {
                return None;
            };
            rad_map.get(&c).copied()
        }
        IdsNode::Op { .. } => {
            // 1. Exact composed-character match via reverse IDS lookup
            let seq = node.to_ids_string();
            let mut best: Option<(f32, char)> = None;
            if let Some(composed_chars) = seq_to_chars.get(&seq) {
                for &cc in composed_chars {
                    if let Some(&(sc, matched)) = rad_map.get(&cc) {
                        if best.map(|(bs, _)| sc > bs).unwrap_or(true) {
                            best = Some((sc, matched));
                        }
                    }
                }
            }
            if best.is_some() {
                return best;
            }
            // 2. Compact compound-half fallback (e.g. `⿱𠂉矢` inside `族 = ⿰方⿱𠂉矢`):
            // match non-trivial single-char leaves when the subtree has <= 3 leaves.
            let mut leaves = Vec::new();
            node.collect_single_char_leaves(&mut leaves);
            if leaves.len() <= 3 {
                for leaf in leaves {
                    if is_tiny_primitive_stroke(leaf) {
                        continue;
                    }
                    if let Some(&(sc, matched)) = rad_map.get(&leaf) {
                        let disc = sc * 0.96;
                        if best.map(|(bs, _)| disc > bs).unwrap_or(true) {
                            best = Some((disc, matched));
                        }
                    }
                }
            }
            best
        }
    }
}

/// Intersect Top-`K` `(Left, Right)` and `(Top, Bottom)` radical candidates against an [`IdsDatabase`].
///
/// - `(Left, Right)` candidates are matched against `⿰`, `⿲`, `⿺`, `⿸`, `⿹`, `⿵`, `⿶`, `⿴`.
/// - `(Top, Bottom)` candidates are matched against `⿱`, `⿳` (plus vertical surrounds `⿵`, `⿶`, `⿴`).
pub fn intersect_ids_candidates(
    db: &IdsDatabase,
    left_cands: &[(char, f32)],
    right_cands: &[(char, f32)],
    top_cands: &[(char, f32)],
    bottom_cands: &[(char, f32)],
) -> HashMap<char, IdsMatchEvidence> {
    let left_map = build_expanded_radical_map(left_cands);
    let right_map = build_expanded_radical_map(right_cands);
    let top_map = build_expanded_radical_map(top_cands);
    let bottom_map = build_expanded_radical_map(bottom_cands);

    let mut out: HashMap<char, IdsMatchEvidence> = HashMap::new();

    for entry in &db.entries {
        let mut best_ev: Option<IdsMatchEvidence> = None;

        for (tree, seq) in entry.trees.iter().zip(entry.sequences.iter()) {
            let IdsNode::Op { op, children } = tree else {
                continue;
            };

            let mut consider = |axis: &str, a_hit: Option<(f32, char)>, b_hit: Option<(f32, char)>| {
                if let (Some((sa, ca)), Some((sb, cb))) = (a_hit, b_hit) {
                    let pair = 0.5 * (sa + sb);
                    if best_ev.as_ref().map(|e| pair > e.pair_score).unwrap_or(true) {
                        best_ev = Some(IdsMatchEvidence {
                            axis: axis.to_string(),
                            operator: op.to_string(),
                            ids_sequence: seq.clone(),
                            part_a: ca.to_string(),
                            part_b: cb.to_string(),
                            part_a_score: (sa * 10000.0).round() / 10000.0,
                            part_b_score: (sb * 10000.0).round() / 10000.0,
                            pair_score: (pair * 10000.0).round() / 10000.0,
                        });
                    }
                }
            };

            match *op {
                '⿰' if children.len() == 2 => {
                    let a = match_ids_child(&children[0], &left_map, &db.seq_to_chars);
                    let b = match_ids_child(&children[1], &right_map, &db.seq_to_chars);
                    consider("LR", a, b);
                }
                '⿲' if children.len() == 3 => {
                    let a_l = match_ids_child(&children[0], &left_map, &db.seq_to_chars);
                    let b_l = match_ids_child(&children[1], &left_map, &db.seq_to_chars);
                    let b_r = match_ids_child(&children[1], &right_map, &db.seq_to_chars);
                    let c_r = match_ids_child(&children[2], &right_map, &db.seq_to_chars);
                    consider("LR", a_l, c_r);
                    consider("LR", a_l, b_r);
                    consider("LR", b_l, c_r);
                }
                '⿺' | '⿸' | '⿹' if children.len() == 2 => {
                    let a_l = match_ids_child(&children[0], &left_map, &db.seq_to_chars);
                    let b_r = match_ids_child(&children[1], &right_map, &db.seq_to_chars);
                    consider("LR", a_l, b_r);
                    let b_l = match_ids_child(&children[1], &left_map, &db.seq_to_chars);
                    let a_r = match_ids_child(&children[0], &right_map, &db.seq_to_chars);
                    consider("LR", b_l, a_r);
                }
                '⿵' | '⿶' | '⿴' if children.len() == 2 => {
                    let a_l = match_ids_child(&children[0], &left_map, &db.seq_to_chars);
                    let b_r = match_ids_child(&children[1], &right_map, &db.seq_to_chars);
                    consider("LR", a_l, b_r);
                    let b_l = match_ids_child(&children[1], &left_map, &db.seq_to_chars);
                    let a_r = match_ids_child(&children[0], &right_map, &db.seq_to_chars);
                    consider("LR", b_l, a_r);

                    let a_t = match_ids_child(&children[0], &top_map, &db.seq_to_chars);
                    let b_b = match_ids_child(&children[1], &bottom_map, &db.seq_to_chars);
                    consider("TB", a_t, b_b);
                    let b_t = match_ids_child(&children[1], &top_map, &db.seq_to_chars);
                    let a_b = match_ids_child(&children[0], &bottom_map, &db.seq_to_chars);
                    consider("TB", b_t, a_b);
                }
                '⿱' if children.len() == 2 => {
                    let a = match_ids_child(&children[0], &top_map, &db.seq_to_chars);
                    let b = match_ids_child(&children[1], &bottom_map, &db.seq_to_chars);
                    consider("TB", a, b);
                }
                '⿳' if children.len() == 3 => {
                    let a_t = match_ids_child(&children[0], &top_map, &db.seq_to_chars);
                    let b_t = match_ids_child(&children[1], &top_map, &db.seq_to_chars);
                    let b_b = match_ids_child(&children[1], &bottom_map, &db.seq_to_chars);
                    let c_b = match_ids_child(&children[2], &bottom_map, &db.seq_to_chars);
                    consider("TB", a_t, c_b);
                    consider("TB", a_t, b_b);
                    consider("TB", b_t, c_b);
                }
                _ => {}
            }
        }

        if let Some(ev) = best_ev {
            out.insert(entry.ch, ev);
        }
    }

    out
}

/// Configuration for `epigraphy-rs decompose-query`.
#[derive(Clone, Debug)]
pub struct DecomposeQueryConfig {
    pub top_k: usize,
    pub radical_top: usize,
    pub max_per_char: usize,
    pub color_query: bool,
    pub dual_binarize: bool,
    pub tri_binarize: bool,
    pub merge_variants: bool,
    pub mirror: bool,
    pub multi_aspect: bool,
    pub angles: Vec<f32>,
    pub zscore_books: bool,
    pub ids_file: Option<PathBuf>,
    pub expected: Option<char>,
    pub binarize: BinarizeConfig,
    pub preprocess: PreprocessConfig,
}

impl Default for DecomposeQueryConfig {
    fn default() -> Self {
        Self {
            top_k: 50,
            radical_top: 25,
            max_per_char: 2,
            color_query: false,
            dual_binarize: false,
            tri_binarize: false,
            merge_variants: false,
            mirror: false,
            multi_aspect: true,
            angles: vec![-8.0, 0.0, 8.0],
            zscore_books: false,
            ids_file: None,
            expected: None,
            binarize: BinarizeConfig::default(),
            preprocess: PreprocessConfig::default(),
        }
    }
}

/// Summary metadata of the automatic spatial bipartition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitSummary {
    pub bbox_x0: usize,
    pub bbox_y0: usize,
    pub bbox_w: usize,
    pub bbox_h: usize,
    pub split_x: usize,
    pub split_y: usize,
    pub split_x_frac: f32,
    pub split_y_frac: f32,
    pub x_valley_cost: f32,
    pub y_valley_cost: f32,
    pub left_ink: usize,
    pub right_ink: usize,
    pub top_ink: usize,
    pub bottom_ink: usize,
}

/// Ranked compound candidate returned by `decompose-query` with full-glyph `IndexHit` + IDS evidence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecomposeCompoundHit {
    #[serde(flatten)]
    pub hit: IndexHit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ids: Option<IdsMatchEvidence>,
}

/// Full JSON report returned by `epigraphy-rs decompose-query`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecomposeQueryReport {
    pub engine: String,
    pub index: String,
    pub query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ids_file: Option<String>,
    pub radical_top: usize,
    pub soft_binarize: bool,
    pub dual_binarize: bool,
    pub tri_binarize: bool,
    pub close_radius: usize,
    pub split: SplitSummary,
    pub left_matches: Vec<IndexHit>,
    pub right_matches: Vec<IndexHit>,
    pub top_matches: Vec<IndexHit>,
    pub bottom_matches: Vec<IndexHit>,
    pub ids_shortlist_chars: usize,
    pub ids_shortlist_entries: usize,
    pub expected_rank: Option<ExpectedRankInfo>,
    pub matches: Vec<DecomposeCompoundHit>,
    pub load_ms: f64,
    pub query_ms: f64,
    pub elapsed_ms: f64,
}

fn hits_to_char_scores(hits: &[IndexHit]) -> Vec<(char, f32)> {
    let mut best: HashMap<char, f32> = HashMap::new();
    for h in hits {
        if let Some(ch) = h.char.chars().next() {
            best.entry(ch)
                .and_modify(|s| {
                    if h.score > *s {
                        *s = h.score;
                    }
                })
                .or_insert(h.score);
        }
    }
    let mut out: Vec<(char, f32)> = best.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Run automatic compound radical decomposition + optional IDS intersection + full-glyph re-scoring.
pub fn run_decompose_query(
    index_path: &Path,
    query_path: &Path,
    cfg: &DecomposeQueryConfig,
) -> Result<DecomposeQueryReport> {
    let t_total = Instant::now();
    cfg.preprocess.validate()?;

    let t_load = Instant::now();
    let index = EpidxIndex::load_from_path(index_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_query = Instant::now();
    let qname = query_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("query")
        .to_string();

    let base_qcfg = QueryIndexConfig {
        mode: IndexQueryMode::Balanced,
        top_k: cfg.radical_top.max(1),
        max_per_char: 1,
        per_char: 0,
        min_book_freq: 0,
        merge_variants: cfg.merge_variants,
        color_query: cfg.color_query,
        mirror: cfg.mirror,
        multi_aspect: cfg.multi_aspect,
        angles: cfg.angles.clone(),
        dedup_identical: true,
        zscore_books: cfg.zscore_books,
        save_mask: None,
        dual_binarize: cfg.dual_binarize,
        tri_binarize: cfg.tri_binarize,
        consensus_weight: DEFAULT_CONSENSUS_WEIGHT,
        binarize: cfg.binarize.clone(),
        preprocess: cfg.preprocess,
        ..Default::default()
    };

    let full_masks = extract_query_masks_for_index(query_path, &base_qcfg)?;

    let mut left_masks: Vec<(BinaryMask, &'static str)> = Vec::with_capacity(full_masks.len());
    let mut right_masks: Vec<(BinaryMask, &'static str)> = Vec::with_capacity(full_masks.len());
    let mut top_masks: Vec<(BinaryMask, &'static str)> = Vec::with_capacity(full_masks.len());
    let mut bottom_masks: Vec<(BinaryMask, &'static str)> = Vec::with_capacity(full_masks.len());
    let mut primary_split: Option<SplitSummary> = None;

    for (mask, mode_label) in &full_masks {
        if let Some(halves) = auto_split_glyph_halves(mask) {
            if primary_split.is_none() {
                primary_split = Some(SplitSummary {
                    bbox_x0: halves.tight_bbox.x0,
                    bbox_y0: halves.tight_bbox.y0,
                    bbox_w: halves.tight_bbox.width(),
                    bbox_h: halves.tight_bbox.height(),
                    split_x: halves.split_x,
                    split_y: halves.split_y,
                    split_x_frac: halves.split_x_frac,
                    split_y_frac: halves.split_y_frac,
                    x_valley_cost: halves.x_valley_cost,
                    y_valley_cost: halves.y_valley_cost,
                    left_ink: halves.left.count_ones(),
                    right_ink: halves.right.count_ones(),
                    top_ink: halves.top.count_ones(),
                    bottom_ink: halves.bottom.count_ones(),
                });
            }
            left_masks.push((halves.left, *mode_label));
            right_masks.push((halves.right, *mode_label));
            top_masks.push((halves.top, *mode_label));
            bottom_masks.push((halves.bottom, *mode_label));
        }
    }

    let split = primary_split.ok_or_else(|| {
        anyhow!(
            "query glyph mask is too small to bipartition into halves: {}",
            query_path.display()
        )
    })?;

    let all_indices: Vec<usize> = (0..index.len()).collect();
    let total_books_by_cp = compute_total_books_by_cp(&index, &all_indices, cfg.merge_variants);

    // Query each of the four spatial halves in-memory against EPIDX004
    let left_res = query_loaded_epidx_masks(
        &index,
        &all_indices,
        &total_books_by_cp,
        query_path,
        &format!("{qname}_left"),
        &left_masks,
        None,
        &base_qcfg,
    );
    let right_res = query_loaded_epidx_masks(
        &index,
        &all_indices,
        &total_books_by_cp,
        query_path,
        &format!("{qname}_right"),
        &right_masks,
        None,
        &base_qcfg,
    );
    let top_res = query_loaded_epidx_masks(
        &index,
        &all_indices,
        &total_books_by_cp,
        query_path,
        &format!("{qname}_top"),
        &top_masks,
        None,
        &base_qcfg,
    );
    let bottom_res = query_loaded_epidx_masks(
        &index,
        &all_indices,
        &total_books_by_cp,
        query_path,
        &format!("{qname}_bottom"),
        &bottom_masks,
        None,
        &base_qcfg,
    );

    let (ids_shortlist_chars, ids_shortlist_entries, expected_rank, compound_matches) =
        if let Some(ref ids_path) = cfg.ids_file {
            let db = IdsDatabase::from_file(ids_path)?;
            let left_cs = hits_to_char_scores(&left_res.matches);
            let right_cs = hits_to_char_scores(&right_res.matches);
            let top_cs = hits_to_char_scores(&top_res.matches);
            let bottom_cs = hits_to_char_scores(&bottom_res.matches);

            let raw_evidence = intersect_ids_candidates(&db, &left_cs, &right_cs, &top_cs, &bottom_cs);

            // Expand matched IDS characters with orthographic variants so CODH orthodox/Kangxi
            // headwords are always included in the shortlist!
            let mut shortlist_evidence: HashMap<char, IdsMatchEvidence> =
                HashMap::with_capacity(raw_evidence.len() * 2);
            for (ch, ev) in raw_evidence {
                for v in variant_aliases(ch) {
                    shortlist_evidence
                        .entry(v)
                        .and_modify(|prev| {
                            if ev.pair_score > prev.pair_score {
                                *prev = ev.clone();
                            }
                        })
                        .or_insert_with(|| ev.clone());
                }
            }

            let mut shortlist_indices: Vec<usize> = Vec::new();
            let mut distinct_in_index: HashSet<u32> = HashSet::new();
            for i in 0..index.len() {
                let ch = index.char_at(i);
                if shortlist_evidence.contains_key(&ch) {
                    shortlist_indices.push(i);
                    let gkey = if cfg.merge_variants {
                        canonical_variant_codepoint(index.codepoint[i])
                    } else {
                        index.codepoint[i]
                    };
                    distinct_in_index.insert(gkey);
                }
            }

            let n_chars = distinct_in_index.len();
            let n_entries = shortlist_indices.len();

            if shortlist_indices.is_empty() {
                (0, 0, None, Vec::new())
            } else {
                // Re-score EVERY shortlisted entry directly against the FULL query glyph
                // with full Stage-2 U-SG-FGW + Chamfer + ElasticQuad structural reranking.
                let shortlist_total_books =
                    compute_total_books_by_cp(&index, &shortlist_indices, cfg.merge_variants);
                let full_cfg = QueryIndexConfig {
                    mode: IndexQueryMode::Balanced,
                    top_k: cfg.top_k,
                    max_per_char: cfg.max_per_char,
                    per_char: 0,
                    min_book_freq: 0,
                    merge_variants: cfg.merge_variants,
                    color_query: cfg.color_query,
                    mirror: cfg.mirror,
                    multi_aspect: cfg.multi_aspect,
                    angles: cfg.angles.clone(),
                    dedup_identical: true,
                    zscore_books: false,
                    save_mask: None,
                    dual_binarize: cfg.dual_binarize,
                    tri_binarize: cfg.tri_binarize,
                    no_consensus: n_entries < 30,
                    rerank_pool: n_entries.max(DEFAULT_RERANK_POOL),
                    consensus_weight: DEFAULT_CONSENSUS_WEIGHT,
                    binarize: cfg.binarize.clone(),
                    preprocess: cfg.preprocess,
                    ..Default::default()
                };

                let full_res = query_loaded_epidx_masks(
                    &index,
                    &shortlist_indices,
                    &shortlist_total_books,
                    query_path,
                    &qname,
                    &full_masks,
                    cfg.expected,
                    &full_cfg,
                );

                // Verify expected rank against the compound matches
                let exp_rank = full_res.expected_rank.or_else(|| {
                    cfg.expected.and_then(|target| {
                        let mut seen = HashSet::new();
                        for (idx, h) in full_res.matches.iter().enumerate() {
                            if let Some(c) = h.char.chars().next() {
                                if chars_equivalent(c, target) {
                                    return Some(ExpectedRankInfo {
                                        char: h.char.clone(),
                                        codepoint: h.codepoint.clone(),
                                        rank: seen.len() + 1,
                                        raw_rank: idx + 1,
                                        distinct_char_rank: seen.len() + 1,
                                        score: h.score,
                                        z_score: h.z_score,
                                        book_id: h.book_id.clone(),
                                        book_name: h.book_name.clone(),
                                        mirrored: h.mirrored,
                                        angle: h.angle,
                                    });
                                }
                                seen.insert(c);
                            }
                        }
                        None
                    })
                });

                let annotated: Vec<DecomposeCompoundHit> = full_res
                    .matches
                    .into_iter()
                    .map(|h| {
                        let ev = h
                            .char
                            .chars()
                            .next()
                            .and_then(|c| shortlist_evidence.get(&c).cloned());
                        DecomposeCompoundHit { hit: h, ids: ev }
                    })
                    .collect();

                (n_chars, n_entries, exp_rank, annotated)
            }
        } else {
            (0, 0, None, Vec::new())
        };

    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    Ok(DecomposeQueryReport {
        engine: "rust".to_string(),
        index: index_path.to_string_lossy().to_string(),
        query: query_path.to_string_lossy().to_string(),
        ids_file: cfg.ids_file.as_ref().map(|p| p.to_string_lossy().to_string()),
        radical_top: cfg.radical_top,
        soft_binarize: cfg.preprocess.soft_binarize,
        dual_binarize: cfg.dual_binarize,
        tri_binarize: cfg.tri_binarize,
        close_radius: cfg.preprocess.close_radius,
        split,
        left_matches: left_res.matches,
        right_matches: right_res.matches,
        top_matches: top_res.matches,
        bottom_matches: bottom_res.matches,
        ids_shortlist_chars,
        ids_shortlist_entries,
        expected_rank,
        matches: compound_matches,
        load_ms: (load_ms * 100.0).round() / 100.0,
        query_ms: (query_ms * 100.0).round() / 100.0,
        elapsed_ms: (elapsed_ms * 1000.0).round() / 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epidx::{build_epidx_index, BuildIndexConfig};
    use image::{ImageOutputFormat, Rgb, RgbImage};
    use std::fs::File;
    use std::io::{Cursor, Write};
    use tempfile::tempdir;
    use zip::write::FileOptions;
    use zip::ZipWriter;

    fn encode_rgb_png(img: &RgbImage) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img.clone())
            .write_to(&mut buf, ImageOutputFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn test_auto_split_glyph_halves_cleanly_separates_lr_and_tb() {
        // Synthetic Left-Right compound: narrow vertical bar on left (x in 12..24),
        // wide square box on right (x in 36..72), clean 12px white valley at x in 24..36!
        let mut mask = BinaryMask::zeros(84, 84);
        for y in 12..72 {
            for x in 12..24 {
                mask.set(x, y, true);
            }
        }
        for y in 12..72 {
            for x in 36..72 {
                if !(18..66).contains(&y) || !(42..66).contains(&x) {
                    mask.set(x, y, true);
                }
            }
        }

        let halves = auto_split_glyph_halves(&mask).unwrap();
        // Tight bbox has cw = 60 (x in 12..72), valley is at tight x in 12..24 (0.20..0.40W)
        assert!(
            (12..=24).contains(&halves.split_x),
            "expected split_x in valley [12, 24], got {}",
            halves.split_x
        );
        assert!(
            halves.x_valley_cost < 0.05,
            "expected near-zero vertical valley cost, got {}",
            halves.x_valley_cost
        );
        assert!(halves.left.count_ones() >= 400);
        assert!(halves.right.count_ones() >= 600);
        assert!(halves.top.count_ones() >= 100);
        assert!(halves.bottom.count_ones() >= 100);
    }

    #[test]
    fn test_ids_parse_and_radical_variant_intersection() {
        let sample_ids = "\
# CJKVI IDS sample
U+6C5F\t江\t⿰氵工
U+6E05\t清\t⿰氵青[GT]
U+9280\t銀\t⿰金艮
U+9955\t饕\t⿱號食
U+65CF\t族\t⿰方⿱𠂉矢
U+4F5C\t作\t⿰亻乍
";
        let db = IdsDatabase::from_text(sample_ids);
        assert_eq!(db.len(), 6);

        // Query returned standalone `水` on left and `工` on right -> MUST match `江` (`⿰氵工`)!
        // Also `人` on left and `乍` on right -> MUST match `作` (`⿰亻乍`)!
        // Also `飠` on bottom and `號` on top -> MUST match `饕` (`⿱號食`)!
        // Also `方` on left and `矢` on right -> MUST match `族` (`⿰方⿱𠂉矢`)!
        let hits = intersect_ids_candidates(
            &db,
            &[('水', 0.88), ('人', 0.80), ('方', 0.84)],
            &[('工', 0.85), ('乍', 0.82), ('矢', 0.78)],
            &[('號', 0.90)],
            &[('飠', 0.86)],
        );
        assert!(hits.contains_key(&'江'), "水+工 must match 江 via 氵↔水");
        assert!(hits.contains_key(&'作'), "人+乍 must match 作 via 亻↔人");
        assert!(hits.contains_key(&'饕'), "號+飠 must match 饕 via 食↔飠");
        assert!(hits.contains_key(&'族'), "方+矢 must match 族 via compound child fallback");
        assert!(!hits.contains_key(&'銀'), "unrelated 銀 must not match");
        assert_eq!(hits[&'江'].axis, "LR");
        assert_eq!(hits[&'饕'].axis, "TB");
    }

    #[test]
    fn test_run_decompose_query_end_to_end_with_ids_rescoring() {
        let dir = tempdir().unwrap();

        // Draw distinct synthetic shapes for left radical (`水`), right radical (`工`),
        // compound (`江` = left + right side-by-side), and distractor (`田`).
        let draw_left = || {
            let mut im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
            for y in 10..54 {
                for x in 26..38 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            for x in 14..50 {
                for y in 28..36 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            im
        };
        let draw_right = || {
            let mut im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
            for x in 12..52 {
                for y in 10..18 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
                for y in 46..54 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            for y in 10..54 {
                for x in 28..36 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            im
        };
        let draw_compound = || {
            let mut im = RgbImage::from_pixel(96, 64, Rgb([242, 238, 228]));
            // Left half: cross (x in 8..36)
            for y in 10..54 {
                for x in 18..26 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            for x in 8..36 {
                for y in 28..36 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            // Right half: 工 (x in 52..88)
            for x in 52..88 {
                for y in 10..18 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
                for y in 46..54 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            for y in 10..54 {
                for x in 66..74 {
                    im.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
            im
        };
        let draw_box = || {
            let mut im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
            for y in 10..54 {
                for x in 10..54 {
                    if !(16..48).contains(&y) || !(16..48).contains(&x) {
                        im.put_pixel(x, y, Rgb([20, 20, 20]));
                    }
                }
            }
            im
        };

        let zip_path = dir.path().join("TE00001.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = FileOptions::default();
            for (code, png) in [
                ("U+6C34", encode_rgb_png(&draw_left())),
                ("U+5DE5", encode_rgb_png(&draw_right())),
                ("U+6C5F", encode_rgb_png(&draw_compound())),
                ("U+56DE", encode_rgb_png(&draw_box())),
            ] {
                zw.start_file(format!("TE00001/characters/{code}/001.png"), opts)
                    .unwrap();
                zw.write_all(&png).unwrap();
            }
            zw.finish().unwrap();
        }

        let idx_path = dir.path().join("decomp.epidx");
        build_epidx_index(&[zip_path], &idx_path, &BuildIndexConfig::default()).unwrap();

        let ids_path = dir.path().join("ids.txt");
        std::fs::write(&ids_path, "U+6C5F\t江\t⿰氵工\nU+56DE\t回\t⿴口口\n").unwrap();

        let q_path = dir.path().join("q_compound.png");
        draw_compound().save(&q_path).unwrap();

        let cfg = DecomposeQueryConfig {
            angles: vec![0.0],
            multi_aspect: false,
            radical_top: 10,
            ids_file: Some(ids_path),
            expected: Some('江'),
            ..Default::default()
        };
        let rep = run_decompose_query(&idx_path, &q_path, &cfg).unwrap();
        assert!(rep.ids_shortlist_chars >= 1);
        assert!(!rep.matches.is_empty());
        assert_eq!(rep.matches[0].hit.char, "江");
        assert_eq!(rep.matches[0].ids.as_ref().unwrap().axis, "LR");
        assert_eq!(rep.expected_rank.as_ref().unwrap().distinct_char_rank, 1);
    }
}
