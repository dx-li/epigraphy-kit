//! End-to-end integration tests for the compiled `epigraphy-rs` CLI binary.

use image::{GrayImage, ImageOutputFormat, Luma, Rgb, RgbImage};
use serde_json::Value;
use std::fs::File;
use std::io::{Cursor, Write};
use std::process::Command;
use tempfile::tempdir;
use zip::write::FileOptions;
use zip::ZipWriter;

fn epigraphy_bin() -> &'static str {
    env!("CARGO_BIN_EXE_epigraphy-rs")
}

fn make_glyph_png(arch: bool, red: bool) -> Vec<u8> {
    let mut img = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
    let ink = if red {
        Rgb([212, 24, 20])
    } else {
        Rgb([20, 20, 20])
    };
    if arch {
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
    } else {
        for i in 10..54 {
            for d in 0..5 {
                img.put_pixel(i + d, i, ink);
                img.put_pixel(63 - i - d, i, ink);
            }
        }
    }
    let mut buf = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
        .unwrap();
    buf
}

#[test]
fn test_cli_match_codh_end_to_end() {
    let dir = tempdir().unwrap();
    let qpath = dir.path().join("query.png");
    std::fs::write(&qpath, make_glyph_png(true, false)).unwrap();

    let zpath = dir.path().join("TE00001.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, true)).unwrap();
        zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        zw.finish().unwrap();
    }

    let json_out = dir.path().join("codh.json");
    let sheet_out = dir.path().join("codh_sheet.png");

    let out = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            qpath.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--mode",
            "balanced",
            "--top",
            "10",
            "--expected",
            "富",
            "--json-out",
            json_out.to_str().unwrap(),
            "--sheet-out",
            sheet_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(json_out.exists());
    assert!(sheet_out.exists());

    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["engine"], "rust");
    assert_eq!(data["matches"][0]["char"], "富");
    assert_eq!(data["expected_rank"]["rank"], 1);
}

#[test]
fn test_cli_trace_ink_end_to_end() {
    let dir = tempdir().unwrap();
    let mut stem = GrayImage::from_pixel(80, 80, Luma([235]));
    for y in 8..72 {
        for x in 38..42 {
            stem.put_pixel(x, y, Luma([25]));
        }
    }
    for y in 24..28 {
        for x in 24..56 {
            stem.put_pixel(x, y, Luma([25]));
        }
    }
    for y in 46..50 {
        for x in 20..60 {
            stem.put_pixel(x, y, Luma([25]));
        }
    }
    let img_path = dir.path().join("stem.png");
    stem.save(&img_path).unwrap();

    let json_out = dir.path().join("trace.json");
    let contour_out = dir.path().join("contours.png");

    let out = Command::new(epigraphy_bin())
        .args([
            "trace-ink",
            "--image",
            img_path.to_str().unwrap(),
            "--loop-roi",
            "10,10,20,20",
            "--ref-roi",
            "60,60,70,70",
            "--continuity",
            "40,12,40,65",
            "--stem-roi",
            "15,4,65,76",
            "--scale",
            "2",
            "--json-out",
            json_out.to_str().unwrap(),
            "--contour-out",
            contour_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(json_out.exists());
    assert!(contour_out.exists());

    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["loops"][0]["is_open"], true);
    assert_eq!(data["continuities"][0]["is_continuous"], true);
    assert_eq!(data["stem_bars"]["bar_count"], 2);
    assert_eq!(data["stem_bars"]["stem_protrudes_above_bar1"], true);
}

#[test]
fn test_cli_segment_scan_end_to_end() {
    let dir = tempdir().unwrap();
    let pages_dir = dir.path().join("pages");
    std::fs::create_dir_all(&pages_dir).unwrap();

    let mut page = GrayImage::from_pixel(240, 240, Luma([236]));
    for x in 18..222 {
        page.put_pixel(x, 18, Luma([25]));
        page.put_pixel(x, 222, Luma([25]));
    }
    for y in 18..222 {
        page.put_pixel(18, y, Luma([25]));
        page.put_pixel(120, y, Luma([25]));
        page.put_pixel(222, y, Luma([25]));
    }
    // Arch glyph at (50, 80)
    for y in 80..84 {
        for x in 50..82 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    for y in 84..116 {
        for x in 50..54 {
            page.put_pixel(x, y, Luma([20]));
        }
        for x in 78..82 {
            page.put_pixel(x, y, Luma([20]));
        }
        for x in 64..68 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    for y in 98..102 {
        for x in 54..78 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    page.save(pages_dir.join("p-001.png")).unwrap();

    let qpath = dir.path().join("q_arch.png");
    std::fs::write(&qpath, make_glyph_png(true, false)).unwrap();

    let json_out = dir.path().join("seg.json");
    let out = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            qpath.to_str().unwrap(),
            "--top",
            "10",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["pages_scanned"], 1);
    let top_hit = &data["results"][0]["hits"][0];
    assert_eq!(top_hit["page"], "p-001");
    assert!(top_hit["score"].as_f64().unwrap() > 0.7);
}

#[test]
fn test_cli_segment_scan_v041_filters_and_light_polarity() {
    let dir = tempdir().unwrap();
    let pages_dir = dir.path().join("pages");
    std::fs::create_dir_all(&pages_dir).unwrap();

    // Helper to stamp a 32x36 arch glyph
    let stamp_arch = |img: &mut GrayImage, ox: u32, oy: u32, fg: u8| {
        for y in 0..4 {
            for x in 0..32 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 4..36 {
            for x in 0..4 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
                img.put_pixel(ox + 28 + x, oy + y, Luma([fg]));
            }
            for x in 14..18 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 18..22 {
            for x in 4..28 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
    };

    // Page 1: upper arch + solid circle headword + lower arch (excluded by --crop-box)
    let mut p1 = GrayImage::from_pixel(240, 260, Luma([236]));
    stamp_arch(&mut p1, 40, 35, 20);
    for dy in -16i32..=16 {
        for dx in -16i32..=16 {
            if dx * dx + dy * dy <= 16 * 16 {
                p1.put_pixel((165 + dx) as u32, (52 + dy) as u32, Luma([15]));
            }
        }
    }
    stamp_arch(&mut p1, 140, 195, 20);
    p1.save(pages_dir.join("p-001.png")).unwrap();

    // Page 2: two arches (capped to 1 by --max-per-page 1)
    let mut p2 = GrayImage::from_pixel(240, 260, Luma([236]));
    stamp_arch(&mut p2, 40, 35, 20);
    stamp_arch(&mut p2, 150, 35, 20);
    p2.save(pages_dir.join("p-002.png")).unwrap();

    // Page 3: excluded by --page-to 2
    let mut p3 = GrayImage::from_pixel(240, 260, Luma([236]));
    stamp_arch(&mut p3, 80, 40, 20);
    p3.save(pages_dir.join("p-003.png")).unwrap();

    let qpath = dir.path().join("q_arch.png");
    std::fs::write(&qpath, make_glyph_png(true, false)).unwrap();

    let json_out = dir.path().join("seg_filtered.json");
    let out = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            qpath.to_str().unwrap(),
            "--min-width",
            "24",
            "--max-width",
            "80",
            "--min-height",
            "24",
            "--max-height",
            "80",
            "--min-fill",
            "0.10",
            "--max-fill",
            "0.48",
            "--min-aspect",
            "0.4",
            "--max-aspect",
            "2.0",
            "--crop-box",
            "0.0,0.0,1.0,0.55",
            "--page-from",
            "1",
            "--page-to",
            "2",
            "--max-per-page",
            "1",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["pages_total_found"], 3);
    assert_eq!(data["pages_scanned"], 2);
    let hits = data["results"][0]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    for h in hits {
        assert!(h["y"].as_u64().unwrap() < 145);
        assert!(h["fill_ratio"].as_f64().unwrap() <= 0.48);
        assert_ne!(h["page"], "p-003");
    }

    // Light-on-dark bronze rubbing test (`--polarity light`)
    let rub_dir = dir.path().join("rubbings");
    std::fs::create_dir_all(&rub_dir).unwrap();
    let mut rub = GrayImage::from_pixel(220, 220, Luma([22]));
    stamp_arch(&mut rub, 90, 80, 236);
    rub.save(rub_dir.join("rub-001.png")).unwrap();

    let rub_json = dir.path().join("rub.json");
    let out_rub = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            rub_dir.to_str().unwrap(),
            "--query",
            qpath.to_str().unwrap(),
            "--polarity",
            "light",
            "--json-out",
            rub_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_rub.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_rub.stderr)
    );
    let rdata: Value = serde_json::from_str(&std::fs::read_to_string(&rub_json).unwrap()).unwrap();
    assert_eq!(rdata["polarity"], "light");
    assert!(rdata["results"][0]["hits"][0]["score"].as_f64().unwrap() > 0.75);
}

#[test]
fn test_cli_window_scan_end_to_end() {
    let dir = tempdir().unwrap();
    let pages_dir = dir.path().join("pages");
    std::fs::create_dir_all(&pages_dir).unwrap();

    // Draw a 3-part detached archaic glyph (44x56 with 8px vertical gaps)
    let stamp_detached = |img: &mut GrayImage, ox: u32, oy: u32, fg: u8| {
        for y in 0..5 {
            for x in 4..40 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 0..9 {
            for x in 20..24 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 17..21 {
            for x in 6..38 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 21..35 {
            for x in 6..10 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
            for x in 34..38 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 43..47 {
            for x in 10..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 52..56 {
            for x in 10..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
        for y in 47..52 {
            for x in 10..14 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
            for x in 30..34 {
                img.put_pixel(ox + x, oy + y, Luma([fg]));
            }
        }
    };

    let mut p1 = GrayImage::from_pixel(280, 280, Luma([236]));
    stamp_detached(&mut p1, 60, 48, 20);
    p1.save(pages_dir.join("p-001.png")).unwrap();

    let mut p2 = GrayImage::from_pixel(280, 280, Luma([236]));
    stamp_detached(&mut p2, 100, 70, 20);
    p2.save(pages_dir.join("p-002.png")).unwrap();

    let mut q1 = GrayImage::from_pixel(80, 80, Luma([240]));
    stamp_detached(&mut q1, 18, 12, 20);
    let q1_path = dir.path().join("detached_q.png");
    q1.save(&q1_path).unwrap();

    let q2_path = dir.path().join("arch_q.png");
    std::fs::write(&q2_path, make_glyph_png(true, false)).unwrap();

    let json_out = dir.path().join("win.json");
    let out = Command::new(epigraphy_bin())
        .args([
            "window-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            q1_path.to_str().unwrap(),
            q2_path.to_str().unwrap(),
            "--scales",
            "56x68,68x80",
            "--stride",
            "8",
            "--min-fill",
            "0.08",
            "--max-fill",
            "0.45",
            "--max-border-ink",
            "0.35",
            "--nms-iou",
            "0.35",
            "--max-per-page",
            "2",
            "--crop-box",
            "0.0,0.0,1.0,0.75",
            "--page-from",
            "1",
            "--page-to",
            "1",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["engine"], "rust");
    assert_eq!(data["pages_total_found"], 2);
    assert_eq!(data["pages_scanned"], 1);
    assert_eq!(data["results"].as_array().unwrap().len(), 2);
    let top_hit = &data["results"][0]["hits"][0];
    assert_eq!(top_hit["page"], "p-001");
    assert!(top_hit["h"].as_u64().unwrap() >= 48);
    assert!(top_hit["score"].as_f64().unwrap() > 0.78);
}

#[test]
fn test_cli_bench_end_to_end() {
    let dir = tempdir().unwrap();
    let json_out = dir.path().join("bench.json");
    let out = Command::new(epigraphy_bin())
        .args([
            "bench",
            "--n",
            "200",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(data["engine"], "rust");
    assert_eq!(data["n_glyphs"], 200);
    assert!(data["parallel_glyphs_per_sec"].as_f64().unwrap() > 100.0);
}
