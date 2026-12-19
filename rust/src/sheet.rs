//! Dependency-free native Rust contact-sheet PNG renderer with crisp 5×7 ASCII bitmap text.
//!
//! Used by `match-codh`, `segment-scan`, and `window-scan` (`--sheet-out`).

use crate::features::format_angle_tag;
use crate::preprocess::{load_image_path, BinaryMask};
use anyhow::{Context, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const COLOR_BG: Rgb<u8> = Rgb([246, 246, 242]);
pub const COLOR_CARD_BG: Rgb<u8> = Rgb([255, 255, 255]);
pub const COLOR_TEXT: Rgb<u8> = Rgb([28, 28, 34]);
pub const COLOR_SUBTEXT: Rgb<u8> = Rgb([72, 74, 82]);
pub const COLOR_QUERY_BORDER: Rgb<u8> = Rgb([40, 42, 48]);
pub const COLOR_QUERY_ACCENT: Rgb<u8> = Rgb([195, 45, 40]);
pub const COLOR_ORIG_BORDER: Rgb<u8> = Rgb([45, 105, 185]);
pub const COLOR_MIRROR_BORDER: Rgb<u8> = Rgb([210, 45, 45]);

/// Lightweight borrowed descriptor of a woodblock hit crop to render onto a contact sheet.
#[derive(Clone, Copy, Debug)]
pub struct SheetHitItem<'a> {
    pub page: &'a str,
    pub page_path: &'a str,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub score: f32,
    pub mirrored: bool,
    pub angle: f32,
}

/// Sanitize a query stem for safe inclusion in multi-query contact sheet filenames.
fn sanitize_stem(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "query".to_string()
    } else {
        out
    }
}

/// Resolve the output contact-sheet path for query `query_name` among `total_queries`.
///
/// - When `total_queries <= 1`: writes the exact `base_out` path.
/// - When `total_queries > 1`: appends `_<query_name>` before the file extension
///   (defaulting to `.png` if `base_out` has no extension).
pub fn resolve_query_sheet_path(base_out: &Path, query_name: &str, total_queries: usize) -> PathBuf {
    if total_queries <= 1 {
        return base_out.to_path_buf();
    }
    let parent = base_out.parent().unwrap_or_else(|| Path::new(""));
    let stem = base_out
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("sheet");
    let ext = base_out
        .extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("png");
    let safe_q = sanitize_stem(query_name);
    parent.join(format!("{stem}_{safe_q}.{ext}"))
}

/// Truncate a page label so it fits within `max_chars` while keeping the trailing page number visible.
pub(crate) fn fit_tail_label(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    if max_chars <= 2 {
        return chars[chars.len() - max_chars..].iter().collect();
    }
    let tail: String = chars[chars.len() - (max_chars - 2)..].iter().collect();
    format!("..{tail}")
}

/// Crop `(x, y, w, h)` from `page` with proportional padding, safely clamped to image bounds.
fn crop_with_padding(page: &RgbImage, x: usize, y: usize, w: usize, h: usize) -> RgbImage {
    let (pw, ph) = page.dimensions();
    if pw == 0 || ph == 0 {
        return RgbImage::from_pixel(64, 64, Rgb([225, 225, 225]));
    }
    let pad = ((w.max(h) as f32) * 0.18).round() as usize;
    let pad = pad.clamp(4, 24);

    let x0 = x.saturating_sub(pad).min((pw - 1) as usize) as u32;
    let y0 = y.saturating_sub(pad).min((ph - 1) as usize) as u32;
    let x1 = x.saturating_add(w).saturating_add(pad).min(pw as usize) as u32;
    let y1 = y.saturating_add(h).saturating_add(pad).min(ph as usize) as u32;

    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1.saturating_sub(y0).max(1);
    let mut out = RgbImage::new(cw, ch);
    for dy in 0..ch {
        for dx in 0..cw {
            out.put_pixel(dx, dy, *page.get_pixel(x0 + dx, y0 + dy));
        }
    }
    out
}

/// Render a visual contact sheet for woodblock `segment-scan` or `window-scan` hits.
///
/// Cell 0 displays the query image; cells `1..=K` display padded crops from each hit's `page_path`
/// with a blue border for original-orientation matches and a red border + `[M]` badge for mirrored
/// (`反書`) matches.
pub fn render_woodblock_contact_sheet(
    title: &str,
    query_path: &Path,
    hits: &[SheetHitItem<'_>],
    out_path: &Path,
    cols: usize,
    limit: usize,
    mirror_enabled: bool,
) -> Result<()> {
    let cols = cols.max(2);
    let rendered_hits = if limit > 0 {
        &hits[..hits.len().min(limit)]
    } else {
        hits
    };

    let tile_w = 140u32;
    let tile_h = 178u32;
    let pad = 12u32;
    let header_h = 34u32;

    let total_tiles = 1 + rendered_hits.len();
    let rows = (total_tiles + cols - 1) / cols;
    let sheet_w = pad + (cols as u32) * (tile_w + pad);
    let sheet_h = header_h + pad + (rows as u32) * (tile_h + pad);

    let mut canvas = RgbImage::from_pixel(sheet_w, sheet_h, COLOR_BG);

    let header = if mirror_enabled {
        format!("{title} ({} HITS) [B=ORIG R=MIR]", rendered_hits.len())
    } else {
        format!("{title} ({} HITS)", rendered_hits.len())
    };
    draw_ascii_text(&mut canvas, pad, 10, &header, COLOR_TEXT, 2);

    // Cell 0: Query glyph
    let q_img = load_image_path(query_path)?.to_rgb8();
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
        &q_img,
        "QUERY",
        Some(&fit_tail_label(q_stem, 20)),
        1.0,
        COLOR_QUERY_BORDER,
        COLOR_QUERY_ACCENT,
    );

    // Cache loaded page images (bounded so memory stays modest on large sheets)
    let mut page_cache: HashMap<String, RgbImage> = HashMap::new();
    for (idx, hit) in rendered_hits.iter().enumerate() {
        let tile_idx = idx + 1;
        let r = (tile_idx / cols) as u32;
        let c = (tile_idx % cols) as u32;
        let tx = pad + c * (tile_w + pad);
        let ty = header_h + pad + r * (tile_h + pad);

        if !page_cache.contains_key(hit.page_path) {
            if page_cache.len() >= 48 {
                page_cache.clear();
            }
            if let Ok(im) = load_image_path(Path::new(hit.page_path)) {
                page_cache.insert(hit.page_path.to_string(), im.to_rgb8());
            }
        }

        let thumb = page_cache
            .get(hit.page_path)
            .map(|pg| crop_with_padding(pg, hit.x, hit.y, hit.w, hit.h))
            .unwrap_or_else(|| RgbImage::from_pixel(64, 64, Rgb([225, 225, 225])));

        let mir_tag = if hit.mirrored { " [M]" } else { "" };
        let ang_tag = format_angle_tag(hit.angle);
        let line1 = format!("#{:02} {:.3}{}{}", idx + 1, hit.score, mir_tag, ang_tag);
        let line2 = fit_tail_label(hit.page, 20);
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
            &line1,
            Some(&line2),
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

/// Draw a single contact-sheet card with a 2px colored border, aspect-preserving thumbnail,
/// score progress bar, and 1–2 lines of crisp 5×7 ASCII bitmap text.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paste_tile_card(
    canvas: &mut RgbImage,
    tx: u32,
    ty: u32,
    tw: u32,
    th: u32,
    thumb: &RgbImage,
    label_line1: &str,
    label_line2: Option<&str>,
    score: f32,
    border_color: Rgb<u8>,
    bar_accent: Rgb<u8>,
) {
    // White card background + crisp 2px border
    for y in ty..ty + th {
        for x in tx..tx + tw {
            let is_border =
                x < tx + 2 || x >= tx + tw - 2 || y < ty + 2 || y >= ty + th - 2;
            let color = if is_border {
                border_color
            } else {
                COLOR_CARD_BG
            };
            canvas.put_pixel(x, y, color);
        }
    }

    // Fit thumbnail aspect-preserving inside top square box
    let box_s = tw.saturating_sub(14).max(16);
    let (iw, ih) = thumb.dimensions();
    let scale = (box_s as f32 / iw.max(1) as f32).min(box_s as f32 / ih.max(1) as f32);
    let nw = ((iw as f32 * scale).round() as u32).clamp(1, box_s);
    let nh = ((ih as f32 * scale).round() as u32).clamp(1, box_s);
    let resized = image::imageops::resize(thumb, nw, nh, FilterType::Triangle);

    let ox = tx + 7 + (box_s - nw) / 2;
    let oy = ty + 7 + (box_s - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
        }
    }

    // Score bar
    let bar_x = tx + 7;
    let bar_y = ty + box_s + 12;
    let bar_w = tw.saturating_sub(14);
    let fill_w = ((bar_w as f32 * score.clamp(0.0, 1.0)).round() as u32).min(bar_w);
    for y in bar_y..bar_y + 5 {
        for x in 0..bar_w {
            let c = if x < fill_w {
                bar_accent
            } else {
                Rgb([232, 232, 228])
            };
            canvas.put_pixel(bar_x + x, y, c);
        }
    }

    // Line 1 & optional Line 2 text
    draw_ascii_text(canvas, tx + 7, bar_y + 9, label_line1, COLOR_TEXT, 1);
    if let Some(l2) = label_line2 {
        draw_ascii_text(canvas, tx + 7, bar_y + 20, l2, COLOR_SUBTEXT, 1);
    }
}

/// Complete 5×7 bitmap ASCII renderer for dependency-free contact-sheet labels.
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
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '°' => [0x06, 0x09, 0x09, 0x06, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_mask_skeleton_row(
    canvas: &mut RgbImage,
    left_x: u32,
    right_x: u32,
    sub_y: u32,
    img_y: u32,
    panel_w: u32,
    panel_h: u32,
    scale: u32,
    left_title: &str,
    right_title: &str,
    pair: Option<(&BinaryMask, &BinaryMask)>,
) {
    draw_ascii_text(canvas, left_x, sub_y, left_title, COLOR_SUBTEXT, 1);
    draw_ascii_text(canvas, right_x, sub_y, right_title, COLOR_SUBTEXT, 1);

    // Draw panel backgrounds + borders
    for &(px, border_col) in &[(left_x, COLOR_ORIG_BORDER), (right_x, COLOR_QUERY_ACCENT)] {
        for y in img_y..img_y + panel_h {
            for x in px..px + panel_w {
                let on_border = x == px
                    || x + 1 == px + panel_w
                    || y == img_y
                    || y + 1 == img_y + panel_h;
                canvas.put_pixel(x, y, if on_border { border_col } else { COLOR_CARD_BG });
            }
        }
    }

    let Some((norm_mask, skeleton)) = pair else {
        draw_ascii_text(canvas, left_x + 12, img_y + panel_h / 2, "(EMPTY)", COLOR_SUBTEXT, 1);
        draw_ascii_text(canvas, right_x + 12, img_y + panel_h / 2, "(EMPTY)", COLOR_SUBTEXT, 1);
        return;
    };

    let mw = (norm_mask.width as u32).max(1) * scale;
    let mh = (norm_mask.height as u32).max(1) * scale;
    let sw = (skeleton.width as u32).max(1) * scale;
    let sh = (skeleton.height as u32).max(1) * scale;

    // Blit normalized mask (black ink on white)
    let ox_m = left_x + (panel_w.saturating_sub(mw)) / 2;
    let oy_m = img_y + (panel_h.saturating_sub(mh)) / 2;
    for y in 0..norm_mask.height {
        for x in 0..norm_mask.width {
            if norm_mask.get(x, y) {
                let bx = ox_m + x as u32 * scale;
                let by = oy_m + y as u32 * scale;
                for dy in 0..scale {
                    for dx in 0..scale {
                        let tx = bx + dx;
                        let ty = by + dy;
                        if tx < left_x + panel_w && ty < img_y + panel_h {
                            canvas.put_pixel(tx, ty, Rgb([18, 20, 26]));
                        }
                    }
                }
            }
        }
    }

    // Blit 1px skeleton (crimson centerline over faint silhouette for easy visual audit)
    let ox_s = right_x + (panel_w.saturating_sub(sw)) / 2;
    let oy_s = img_y + (panel_h.saturating_sub(sh)) / 2;
    for y in 0..norm_mask.height.min(skeleton.height) {
        for x in 0..norm_mask.width.min(skeleton.width) {
            let is_skel = skeleton.get(x, y);
            let is_mask = norm_mask.get(x, y);
            if !is_skel && !is_mask {
                continue;
            }
            let col = if is_skel {
                Rgb([205, 32, 32])
            } else {
                Rgb([216, 224, 236])
            };
            let bx = ox_s + x as u32 * scale;
            let by = oy_s + y as u32 * scale;
            for dy in 0..scale {
                for dx in 0..scale {
                    let tx = bx + dx;
                    let ty = by + dy;
                    if tx < right_x + panel_w && ty < img_y + panel_h {
                        canvas.put_pixel(tx, ty, col);
                    }
                }
            }
        }
    }
}

/// Render a side-by-side diagnostic PNG of a preprocessed normalized binary mask and its 1px thinned skeleton.
///
/// Used by `--save-mask <PATH>` on `match-codh`, `query-index`, and `segment-scan` so counter collapse
/// or broken skeletons can never hide silently.
pub fn render_mask_skeleton_preview(
    label: &str,
    norm_mask: &BinaryMask,
    skeleton: &BinaryMask,
    out_path: &Path,
) -> Result<()> {
    let scale: u32 = 4;
    let mw = (norm_mask.width as u32).max(1) * scale;
    let mh = (norm_mask.height as u32).max(1) * scale;
    let sw = (skeleton.width as u32).max(1) * scale;
    let sh = (skeleton.height as u32).max(1) * scale;
    let panel_w = mw.max(sw).max(192);
    let panel_h = mh.max(sh).max(192);

    let pad = 16u32;
    let header_h = 34u32;
    let sub_h = 22u32;
    let total_w = pad * 3 + panel_w * 2;
    let total_h = header_h + sub_h + panel_h + pad * 2;

    let mut canvas = RgbImage::from_pixel(total_w, total_h, COLOR_BG);
    let header = format!(
        "MASK/SKEL: {} ({}x{} INK={} SKEL={})",
        label,
        norm_mask.width,
        norm_mask.height,
        norm_mask.count_ones(),
        skeleton.count_ones()
    );
    draw_ascii_text(&mut canvas, pad, 12, &header, COLOR_TEXT, 1);

    let left_x = pad;
    let right_x = pad * 2 + panel_w;
    let img_y = header_h + sub_h;

    draw_mask_skeleton_row(
        &mut canvas,
        left_x,
        right_x,
        header_h + 4,
        img_y,
        panel_w,
        panel_h,
        scale,
        "NORMALIZED MASK",
        "1PX SKELETON",
        Some((norm_mask, skeleton)),
    );

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to save mask preview: {}", out_path.display()))?;
    Ok(())
}

/// Render a 2-row (4-panel) side-by-side diagnostic PNG showing BOTH the `RAW` normalized mask +
/// 1px thinned skeleton (top row) and the `DoG` normalized mask + 1px thinned skeleton (bottom row).
///
/// Used when `--dual-binarize` and `--save-mask <PATH>` are both passed on `query-index`.
pub fn render_dual_mask_skeleton_preview(
    label: &str,
    raw_pair: Option<(&BinaryMask, &BinaryMask)>,
    dog_pair: Option<(&BinaryMask, &BinaryMask)>,
    out_path: &Path,
) -> Result<()> {
    let scale: u32 = 4;
    let mut max_w = 0u32;
    let mut max_h = 0u32;
    for (m, s) in [raw_pair, dog_pair].into_iter().flatten() {
        max_w = max_w.max((m.width as u32).max(s.width as u32) * scale);
        max_h = max_h.max((m.height as u32).max(s.height as u32) * scale);
    }
    let panel_w = max_w.max(192);
    let panel_h = max_h.max(192);

    let pad = 16u32;
    let header_h = 34u32;
    let sub_h = 22u32;
    let row_gap = 16u32;
    let total_w = pad * 3 + panel_w * 2;
    let total_h = header_h + (sub_h + panel_h) * 2 + row_gap + pad;

    let mut canvas = RgbImage::from_pixel(total_w, total_h, COLOR_BG);
    let short_label = fit_tail_label(label, 28);
    let header = format!("DUAL MASK/SKEL: {} (RAW + DOG)", short_label);
    draw_ascii_text(&mut canvas, pad, 12, &header, COLOR_TEXT, 1);

    let left_x = pad;
    let right_x = pad * 2 + panel_w;

    // Row 0: RAW MASK / 1PX SKEL
    let raw_left_title = match raw_pair {
        Some((m, _)) => format!("RAW MASK / 1PX SKEL (INK={})", m.count_ones()),
        None => "RAW MASK / 1PX SKEL (EMPTY)".to_string(),
    };
    let raw_right_title = match raw_pair {
        Some((_, s)) => format!("RAW 1PX SKEL (PX={})", s.count_ones()),
        None => "RAW 1PX SKEL (EMPTY)".to_string(),
    };
    let row0_sub_y = header_h + 4;
    let row0_img_y = header_h + sub_h;
    draw_mask_skeleton_row(
        &mut canvas,
        left_x,
        right_x,
        row0_sub_y,
        row0_img_y,
        panel_w,
        panel_h,
        scale,
        &raw_left_title,
        &raw_right_title,
        raw_pair,
    );

    // Row 1: DOG MASK / 1PX SKEL
    let dog_left_title = match dog_pair {
        Some((m, _)) => format!("DOG MASK / 1PX SKEL (INK={})", m.count_ones()),
        None => "DOG MASK / 1PX SKEL (EMPTY)".to_string(),
    };
    let dog_right_title = match dog_pair {
        Some((_, s)) => format!("DOG 1PX SKEL (PX={})", s.count_ones()),
        None => "DOG 1PX SKEL (EMPTY)".to_string(),
    };
    let row1_top = row0_img_y + panel_h + row_gap;
    let row1_sub_y = row1_top + 4;
    let row1_img_y = row1_top + sub_h;
    draw_mask_skeleton_row(
        &mut canvas,
        left_x,
        right_x,
        row1_sub_y,
        row1_img_y,
        panel_w,
        panel_h,
        scale,
        &dog_left_title,
        &dog_right_title,
        dog_pair,
    );

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to save dual mask preview: {}", out_path.display()))?;
    Ok(())
}

/// Render a 3-row (6-panel) side-by-side diagnostic PNG showing `RAW`, `DoG`, and `SOFT`
/// normalized masks + 1px thinned skeletons stacked vertically.
///
/// Used when `--tri-binarize` and `--save-mask <PATH>` are both passed on `query-index`.
pub fn render_tri_mask_skeleton_preview(
    label: &str,
    raw_pair: Option<(&BinaryMask, &BinaryMask)>,
    dog_pair: Option<(&BinaryMask, &BinaryMask)>,
    soft_pair: Option<(&BinaryMask, &BinaryMask)>,
    out_path: &Path,
) -> Result<()> {
    let scale: u32 = 4;
    let mut max_w = 0u32;
    let mut max_h = 0u32;
    for (m, s) in [raw_pair, dog_pair, soft_pair].into_iter().flatten() {
        max_w = max_w.max((m.width as u32).max(s.width as u32) * scale);
        max_h = max_h.max((m.height as u32).max(s.height as u32) * scale);
    }
    let panel_w = max_w.max(192);
    let panel_h = max_h.max(192);

    let pad = 16u32;
    let header_h = 34u32;
    let sub_h = 22u32;
    let row_gap = 16u32;
    let total_w = pad * 3 + panel_w * 2;
    let total_h = header_h + (sub_h + panel_h) * 3 + row_gap * 2 + pad;

    let mut canvas = RgbImage::from_pixel(total_w, total_h, COLOR_BG);
    let short_label = fit_tail_label(label, 24);
    let header = format!("TRI MASK/SKEL: {} (RAW + DOG + SOFT)", short_label);
    draw_ascii_text(&mut canvas, pad, 12, &header, COLOR_TEXT, 1);

    let left_x = pad;
    let right_x = pad * 2 + panel_w;
    let rows = [
        ("RAW", raw_pair),
        ("DOG", dog_pair),
        ("SOFT", soft_pair),
    ];

    for (idx, (tag, pair)) in rows.into_iter().enumerate() {
        let row_top = header_h + (idx as u32) * (sub_h + panel_h + row_gap);
        let sub_y = row_top + 4;
        let img_y = row_top + sub_h;
        let left_title = match pair {
            Some((m, _)) => format!("{tag} MASK / 1PX SKEL (INK={})", m.count_ones()),
            None => format!("{tag} MASK / 1PX SKEL (EMPTY)"),
        };
        let right_title = match pair {
            Some((_, s)) => format!("{tag} 1PX SKEL (PX={})", s.count_ones()),
            None => format!("{tag} 1PX SKEL (EMPTY)"),
        };
        draw_mask_skeleton_row(
            &mut canvas,
            left_x,
            right_x,
            sub_y,
            img_y,
            panel_w,
            panel_h,
            scale,
            &left_title,
            &right_title,
            pair,
        );
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save(out_path)
        .with_context(|| format!("failed to save tri mask preview: {}", out_path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_resolve_query_sheet_path_single_and_multi() {
        let base = Path::new("/tmp/out/hits.png");
        assert_eq!(resolve_query_sheet_path(base, "q1", 1), base);
        assert_eq!(
            resolve_query_sheet_path(base, "q1", 2),
            Path::new("/tmp/out/hits_q1.png")
        );
        assert_eq!(
            resolve_query_sheet_path(Path::new("sheet"), "glyph A", 3),
            Path::new("sheet_glyph_A.png")
        );
    }

    #[test]
    fn test_render_woodblock_contact_sheet_borders_and_clamping() {
        let dir = tempdir().unwrap();
        let page_path = dir.path().join("plate_0042.png");
        let query_path = dir.path().join("q_test.png");
        let sheet_path = dir.path().join("sheet.png");

        let mut page = RgbImage::from_pixel(200, 200, Rgb([235, 232, 224]));
        for y in 0..40 {
            for x in 0..40 {
                page.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        page.save(&page_path).unwrap();

        let query = RgbImage::from_pixel(48, 48, Rgb([240, 240, 240]));
        query.save(&query_path).unwrap();

        let pstr = page_path.to_string_lossy().to_string();
        let hits = vec![
            SheetHitItem {
                page: "plate_0042",
                page_path: &pstr,
                x: 2,
                y: 2,
                w: 36,
                h: 36,
                score: 0.91,
                mirrored: false,
                angle: 0.0,
            },
            SheetHitItem {
                page: "plate_0042",
                page_path: &pstr,
                x: 160,
                y: 160,
                w: 38,
                h: 38,
                score: 0.84,
                mirrored: true,
                angle: -8.0,
            },
        ];

        render_woodblock_contact_sheet(
            "WINDOW-SCAN: Q_TEST",
            &query_path,
            &hits,
            &sheet_path,
            4,
            48,
            true,
        )
        .unwrap();

        assert!(sheet_path.exists());
        let rendered = image::open(&sheet_path).unwrap().to_rgb8();
        assert!(rendered.width() > 400 && rendered.height() > 180);

        // Tile 1 (index 1, normal) top-left border pixel should be blue; Tile 2 (index 2, mirrored) red
        let pad = 12u32;
        let tile_w = 140u32;
        let header_h = 34u32;
        let t1_x = pad + (tile_w + pad);
        let t2_x = pad + 2 * (tile_w + pad);
        let ty = header_h + pad;
        assert_eq!(*rendered.get_pixel(t1_x, ty), COLOR_ORIG_BORDER);
        assert_eq!(*rendered.get_pixel(t2_x, ty), COLOR_MIRROR_BORDER);
    }

    #[test]
    fn test_render_dual_mask_skeleton_preview_4panel_layout() {
        let dir = tempdir().unwrap();
        let single_path = dir.path().join("single_mask.png");
        let dual_path = dir.path().join("dual_mask.png");

        let mut raw_m = BinaryMask::zeros(64, 64);
        let mut raw_s = BinaryMask::zeros(64, 64);
        let mut dog_m = BinaryMask::zeros(64, 64);
        let mut dog_s = BinaryMask::zeros(64, 64);
        for y in 16..48 {
            raw_m.set(30, y, true);
            raw_m.set(31, y, true);
            raw_s.set(31, y, true);
            dog_m.set(20, y, true);
            dog_m.set(44, y, true);
            dog_s.set(20, y, true);
            dog_s.set(44, y, true);
        }

        render_mask_skeleton_preview("q_test", &raw_m, &raw_s, &single_path).unwrap();
        render_dual_mask_skeleton_preview(
            "q_test",
            Some((&raw_m, &raw_s)),
            Some((&dog_m, &dog_s)),
            &dual_path,
        )
        .unwrap();

        let single_im = image::open(&single_path).unwrap().to_rgb8();
        let dual_im = image::open(&dual_path).unwrap().to_rgb8();
        assert_eq!(dual_im.width(), single_im.width());
        assert!(
            dual_im.height() > single_im.height() + 240,
            "dual 2-row 4-panel preview must be ~2x taller than single-row preview ({} vs {})",
            dual_im.height(),
            single_im.height()
        );

        let tri_path = dir.path().join("tri_mask.png");
        render_tri_mask_skeleton_preview(
            "q_test",
            Some((&raw_m, &raw_s)),
            Some((&dog_m, &dog_s)),
            Some((&raw_m, &raw_s)),
            &tri_path,
        )
        .unwrap();
        let tri_im = image::open(&tri_path).unwrap().to_rgb8();
        assert_eq!(tri_im.width(), dual_im.width());
        assert!(
            tri_im.height() > dual_im.height() + 240,
            "tri 3-row 6-panel preview must be ~1 row taller than dual preview ({} vs {})",
            tri_im.height(),
            dual_im.height()
        );
    }
}
