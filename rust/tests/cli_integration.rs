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

#[test]
fn test_cli_v060_mirror_weights_and_contact_sheets() {
    let dir = tempdir().unwrap();

    // Helper: draw asymmetric P-like glyph (32x36) optionally horizontally mirrored
    let stamp_asym = |img: &mut GrayImage, ox: u32, oy: u32, fg: u8, flipped: bool| {
        let w = 32u32;
        let put = |im: &mut GrayImage, lx: u32, ly: u32| {
            let x = if flipped { w - 1 - lx } else { lx };
            im.put_pixel(ox + x, oy + ly, Luma([fg]));
        };
        for y in 0..36 {
            for x in 0..5 {
                put(img, x, y);
            }
        }
        for y in 0..5 {
            for x in 0..32 {
                put(img, x, y);
            }
        }
        for y in 4..20 {
            for x in 27..32 {
                put(img, x, y);
            }
        }
        for y in 16..20 {
            for x in 0..30 {
                put(img, x, y);
            }
        }
    };

    // Helper: draw compound glyph (36x52): upper roof OR upper X, lower box OR lower V
    let stamp_compound =
        |img: &mut GrayImage, ox: u32, oy: u32, fg: u8, upper_roof: bool, lower_box: bool| {
            if upper_roof {
                for y in 0..4 {
                    for x in 0..36 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                    }
                }
                for y in 4..20 {
                    for x in 0..4 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                        img.put_pixel(ox + 32 + x, oy + y, Luma([fg]));
                    }
                    for x in 16..20 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                    }
                }
            } else {
                for i in 0..18u32 {
                    for d in 0..4u32 {
                        img.put_pixel(ox + 6 + (i + d).min(21), oy + i, Luma([fg]));
                        img.put_pixel(ox + 28 - (i + d).min(21), oy + i, Luma([fg]));
                    }
                }
            }
            if lower_box {
                for y in 30..34 {
                    for x in 4..32 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                    }
                }
                for y in 48..52 {
                    for x in 4..32 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                    }
                }
                for y in 30..52 {
                    for x in 4..8 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                        img.put_pixel(ox + 24 + x, oy + y, Luma([fg]));
                    }
                }
                for y in 39..43 {
                    for x in 8..28 {
                        img.put_pixel(ox + x, oy + y, Luma([fg]));
                    }
                }
            } else {
                for i in 0..18u32 {
                    for d in 0..4u32 {
                        img.put_pixel(ox + 6 + (i + d).min(21), oy + 30 + i, Luma([fg]));
                        img.put_pixel(ox + 28 - (i + d).min(21), oy + 30 + i, Luma([fg]));
                    }
                }
            }
        };

    // 1. CODH match-codh with --mirror and --top-weight / --bot-weight
    let q_asym_path = dir.path().join("q_asym.png");
    let mut q_asym = GrayImage::from_pixel(64, 64, Luma([240]));
    stamp_asym(&mut q_asym, 16, 14, 20, false);
    q_asym.save(&q_asym_path).unwrap();

    let mut mir_img = GrayImage::from_pixel(64, 64, Luma([240]));
    stamp_asym(&mut mir_img, 16, 14, 20, true);
    let mut mir_png = Vec::new();
    image::DynamicImage::ImageLuma8(mir_img)
        .write_to(&mut Cursor::new(&mut mir_png), ImageOutputFormat::Png)
        .unwrap();

    let zpath = dir.path().join("TE00001.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00001/characters/U+53CD/001.png", opts)
            .unwrap();
        zw.write_all(&mir_png).unwrap();
        zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        zw.finish().unwrap();
    }

    let codh_json = dir.path().join("codh_mir.json");
    let codh_sheet = dir.path().join("codh_mir.png");
    let out_codh = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_asym_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--mirror",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.7",
            "--json-out",
            codh_json.to_str().unwrap(),
            "--sheet-out",
            codh_sheet.to_str().unwrap(),
            "--sheet-cols",
            "4",
            "--sheet-limit",
            "12",
        ])
        .output()
        .unwrap();
    assert!(
        out_codh.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_codh.stderr)
    );
    let cdata: Value = serde_json::from_str(&std::fs::read_to_string(&codh_json).unwrap()).unwrap();
    assert_eq!(cdata["mirror"], true);
    assert_eq!(cdata["matches"][0]["char"], "反");
    assert_eq!(cdata["matches"][0]["mirrored"], true);
    assert!(codh_sheet.exists());

    // 2. segment-scan with --mirror and --sheet-out (1 query -> exact path)
    let pages_dir = dir.path().join("pages");
    std::fs::create_dir_all(&pages_dir).unwrap();
    let mut p1 = GrayImage::from_pixel(260, 220, Luma([236]));
    stamp_asym(&mut p1, 45, 70, 20, true);
    // distractor X on right
    for i in 0..32u32 {
        for d in 0..4u32 {
            p1.put_pixel(170 + (i + d).min(34), 70 + i, Luma([20]));
            p1.put_pixel(204 - (i + d).min(34), 70 + i, Luma([20]));
        }
    }
    p1.save(pages_dir.join("p-001.png")).unwrap();

    let seg_json = dir.path().join("seg_mir.json");
    let seg_sheet = dir.path().join("seg_sheet.png");
    let out_seg = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            q_asym_path.to_str().unwrap(),
            "--mirror",
            "--json-out",
            seg_json.to_str().unwrap(),
            "--sheet-out",
            seg_sheet.to_str().unwrap(),
            "--sheet-cols",
            "6",
            "--sheet-limit",
            "24",
        ])
        .output()
        .unwrap();
    assert!(
        out_seg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_seg.stderr)
    );
    let sdata: Value = serde_json::from_str(&std::fs::read_to_string(&seg_json).unwrap()).unwrap();
    assert_eq!(sdata["mirror"], true);
    assert_eq!(sdata["results"][0]["hits"][0]["mirrored"], true);
    assert!(sdata["results"][0]["hits"][0]["score"].as_f64().unwrap() > 0.78);
    assert!(seg_sheet.exists());

    // 3. window-scan with decoupled --top-weight / --bot-weight and multi-query --sheet-out
    let wpages_dir = dir.path().join("wpages");
    std::fs::create_dir_all(&wpages_dir).unwrap();
    let mut wp = GrayImage::from_pixel(280, 220, Luma([236]));
    // Left glyph: same upper roof, DIFFERENT lower V
    stamp_compound(&mut wp, 40, 60, 20, true, false);
    // Right glyph: DIFFERENT upper X, same lower box
    stamp_compound(&mut wp, 175, 60, 20, false, true);
    wp.save(wpages_dir.join("plate-01.png")).unwrap();

    let mut q_comp = GrayImage::from_pixel(80, 80, Luma([240]));
    stamp_compound(&mut q_comp, 22, 14, 20, true, true);
    let q_comp_path = dir.path().join("q_comp.png");
    q_comp.save(&q_comp_path).unwrap();

    // Top-only weights (1.0 / 0.0) -> left glyph (x~40) must beat right glyph (x~175)
    let win_top_json = dir.path().join("win_top.json");
    let win_sheet_base = dir.path().join("win_multi.png");
    let out_wtop = Command::new(epigraphy_bin())
        .args([
            "window-scan",
            "--pages-dir",
            wpages_dir.to_str().unwrap(),
            "--query",
            q_comp_path.to_str().unwrap(),
            q_asym_path.to_str().unwrap(),
            "--scales",
            "52x66",
            "--stride",
            "8",
            "--top-weight",
            "1.0",
            "--bot-weight",
            "0.0",
            "--mirror",
            "--json-out",
            win_top_json.to_str().unwrap(),
            "--sheet-out",
            win_sheet_base.to_str().unwrap(),
            "--sheet-cols",
            "8",
            "--sheet-limit",
            "16",
        ])
        .output()
        .unwrap();
    assert!(
        out_wtop.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_wtop.stderr)
    );
    let wtop_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&win_top_json).unwrap()).unwrap();
    let top_x = wtop_data["results"][0]["hits"][0]["x"].as_u64().unwrap();
    assert!(
        top_x < 100,
        "top-weighted window-scan should pick left glyph (x~40), got x={top_x}"
    );
    // Multi-query contact sheets should append _<query_name>
    assert!(dir.path().join("win_multi_q_comp.png").exists());
    assert!(dir.path().join("win_multi_q_asym.png").exists());

    // Bottom-only weights (0.0 / 1.0) -> right glyph (x~175) must beat left glyph (x~40)
    let win_bot_json = dir.path().join("win_bot.json");
    let out_wbot = Command::new(epigraphy_bin())
        .args([
            "window-scan",
            "--pages-dir",
            wpages_dir.to_str().unwrap(),
            "--query",
            q_comp_path.to_str().unwrap(),
            "--scales",
            "52x66",
            "--stride",
            "8",
            "--top-weight",
            "0.0",
            "--bot-weight",
            "1.0",
            "--json-out",
            win_bot_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_wbot.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_wbot.stderr)
    );
    let wbot_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&win_bot_json).unwrap()).unwrap();
    let bot_x = wbot_data["results"][0]["hits"][0]["x"].as_u64().unwrap();
    assert!(
        bot_x > 130,
        "bot-weighted window-scan should pick right glyph (x~175), got x={bot_x}"
    );
}

#[test]
fn test_cli_v070_preserve_aspect_angles_and_chamfer() {
    use epigraphy_core::features::rotate_binary_mask;
    use epigraphy_core::preprocess::BinaryMask;

    let dir = tempdir().unwrap();

    // Helper: render a BinaryMask into a clean PNG (dark ink on light paper)
    let mask_to_png = |m: &BinaryMask, pad: u32| -> Vec<u8> {
        let w = m.width as u32 + 2 * pad;
        let h = m.height as u32 + 2 * pad;
        let mut img = GrayImage::from_pixel(w, h, Luma([240]));
        for y in 0..m.height {
            for x in 0..m.width {
                if m.get(x, y) {
                    img.put_pixel(x as u32 + pad, y as u32 + pad, Luma([20]));
                }
            }
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageLuma8(img)
            .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
            .unwrap();
        buf
    };

    // 1. match-codh --preserve-aspect: tall narrow frame vs wide square frame
    let mut narrow = BinaryMask::zeros(14, 52);
    for y in 0..52 {
        for x in 0..14 {
            if !(4..48).contains(&y) || !(3..11).contains(&x) {
                narrow.set(x, y, true);
            }
        }
    }
    let mut wide = BinaryMask::zeros(48, 48);
    for y in 0..48 {
        for x in 0..48 {
            if !(4..44).contains(&y) || !(4..44).contains(&x) {
                wide.set(x, y, true);
            }
        }
    }

    let q_narrow_path = dir.path().join("q_narrow.png");
    std::fs::write(&q_narrow_path, mask_to_png(&narrow, 8)).unwrap();

    let zpath = dir.path().join("TE00001_aspect.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00001/characters/U+7ACB/001.png", opts)
            .unwrap();
        zw.write_all(&mask_to_png(&narrow, 8)).unwrap();
        zw.start_file("TE00001/characters/U+56DE/002.png", opts)
            .unwrap();
        zw.write_all(&mask_to_png(&wide, 8)).unwrap();
        zw.finish().unwrap();
    }

    let codh_stretch_json = dir.path().join("codh_stretch.json");
    let out_stretch = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_narrow_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--mode",
            "full",
            "--stretch",
            "--json-out",
            codh_stretch_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_stretch.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_stretch.stderr)
    );

    let codh_aspect_json = dir.path().join("codh_aspect.json");
    let out_aspect = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_narrow_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--mode",
            "full",
            "--preserve-aspect",
            "--chamfer-weight",
            "0.35",
            "--json-out",
            codh_aspect_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_aspect.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_aspect.stderr)
    );

    let d_stretch: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_stretch_json).unwrap()).unwrap();
    let d_aspect: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_aspect_json).unwrap()).unwrap();
    assert_eq!(d_aspect["preserve_aspect"], true);
    assert!((d_aspect["chamfer_weight"].as_f64().unwrap() - 0.35).abs() < 1e-4);
    let wide_stretch = d_stretch["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["char"] == "回")
        .unwrap()["score"]
        .as_f64()
        .unwrap();
    let wide_aspect = d_aspect["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["char"] == "回")
        .unwrap()["score"]
        .as_f64()
        .unwrap();
    assert_eq!(d_aspect["matches"][0]["char"], "立");
    assert!(
        wide_aspect < wide_stretch - 0.25,
        "preserve-aspect should separate narrow vs wide frame: stretch={wide_stretch:.4}, aspect={wide_aspect:.4}"
    );
    let cscore = d_aspect["matches"][0]["chamfer_score"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&cscore) && cscore > 0.85);

    // 2. segment-scan with --angles -10,0,10 (space-separated leading hyphen!)
    let mut arch = BinaryMask::zeros(40, 44);
    for y in 0..4 {
        for x in 0..40 {
            arch.set(x, y, true);
        }
    }
    for y in 4..44 {
        for x in 0..4 {
            arch.set(x, y, true);
            arch.set(36 + x, y, true);
        }
        for x in 18..22 {
            arch.set(x, y, true);
        }
    }
    for y in 20..24 {
        for x in 4..36 {
            arch.set(x, y, true);
        }
    }
    let tilted_arch = rotate_binary_mask(&arch, 10.0);

    let q_arch_path = dir.path().join("q_arch_upright.png");
    std::fs::write(&q_arch_path, mask_to_png(&arch, 10)).unwrap();

    let seg_pages = dir.path().join("rot_pages");
    std::fs::create_dir_all(&seg_pages).unwrap();
    let mut page = GrayImage::from_pixel(260, 220, Luma([236]));
    for y in 0..tilted_arch.height {
        for x in 0..tilted_arch.width {
            if tilted_arch.get(x, y) {
                page.put_pixel(45 + x as u32, 65 + y as u32, Luma([20]));
            }
        }
    }
    // Distractor X on right
    for i in 0..36u32 {
        for d in 0..4u32 {
            page.put_pixel(175 + (i + d).min(38), 70 + i, Luma([20]));
            page.put_pixel(213 - (i + d).min(38), 70 + i, Luma([20]));
        }
    }
    page.save(seg_pages.join("p-rot.png")).unwrap();

    let seg0_json = dir.path().join("seg_ang0.json");
    let out_seg0 = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            seg_pages.to_str().unwrap(),
            "--query",
            q_arch_path.to_str().unwrap(),
            "--angles",
            "0",
            "--json-out",
            seg0_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_seg0.status.success());

    let seg_rot_json = dir.path().join("seg_rot.json");
    let seg_rot_sheet = dir.path().join("seg_rot_sheet.png");
    let out_seg_rot = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            seg_pages.to_str().unwrap(),
            "--query",
            q_arch_path.to_str().unwrap(),
            "--angles",
            "-10,0,10",
            "--chamfer-weight",
            "0.35",
            "--json-out",
            seg_rot_json.to_str().unwrap(),
            "--sheet-out",
            seg_rot_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_seg_rot.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_seg_rot.stderr)
    );
    let stdout_seg = String::from_utf8_lossy(&out_seg_rot.stdout);
    assert!(
        stdout_seg.contains("[+10°]"),
        "expected [+10°] tag in stdout, got:\n{stdout_seg}"
    );
    assert!(seg_rot_sheet.exists());

    let s0: Value = serde_json::from_str(&std::fs::read_to_string(&seg0_json).unwrap()).unwrap();
    let srot: Value =
        serde_json::from_str(&std::fs::read_to_string(&seg_rot_json).unwrap()).unwrap();
    let hit_rot = &srot["results"][0]["hits"][0];
    let hit_0 = &s0["results"][0]["hits"][0];
    assert!(
        (hit_rot["angle"].as_f64().unwrap() - 10.0).abs() < 1e-3,
        "expected matched angle +10.0, got {:?}",
        hit_rot
    );
    assert!(
        hit_rot["score"].as_f64().unwrap() > hit_0["score"].as_f64().unwrap() + 0.04,
        "multi-angle ({}) should beat 0-only ({})",
        hit_rot["score"],
        hit_0["score"]
    );
    assert!(hit_rot["chamfer_score"].as_f64().unwrap() > 0.75);

    // 3. window-scan with --preserve-aspect --angles -10,0,10 --chamfer-weight 0.35
    let win_rot_json = dir.path().join("win_rot.json");
    let out_win_rot = Command::new(epigraphy_bin())
        .args([
            "window-scan",
            "--pages-dir",
            seg_pages.to_str().unwrap(),
            "--query",
            q_arch_path.to_str().unwrap(),
            "--scales",
            "56x60",
            "--stride",
            "8",
            "--preserve-aspect",
            "--angles",
            "-10,0,10",
            "--chamfer-weight",
            "0.35",
            "--json-out",
            win_rot_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_win_rot.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_win_rot.stderr)
    );
    let wrot: Value =
        serde_json::from_str(&std::fs::read_to_string(&win_rot_json).unwrap()).unwrap();
    assert_eq!(wrot["preserve_aspect"], true);
    assert!((wrot["chamfer_weight"].as_f64().unwrap() - 0.35).abs() < 1e-4);
    let whit = &wrot["results"][0]["hits"][0];
    assert!(whit["x"].as_u64().unwrap() < 100);
    assert!((whit["angle"].as_f64().unwrap() - 10.0).abs() < 1e-3);
    let wcs = whit["chamfer_score"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&wcs) && wcs > 0.70);
}

#[test]
fn test_cli_v080_dedup_zscore_variants_manifest_and_save_mask() {
    let dir = tempdir().unwrap();

    // 1. CODH match-codh: default letterbox, --dedup-identical, --zscore-books,
    //    --expected 為 -> 爲 (U+7232) with distinct_char_rank & raw_rank, and --save-mask
    let q_path = dir.path().join("q_arch.png");
    std::fs::write(&q_path, make_glyph_png(true, false)).unwrap();

    let zpath = dir.path().join("TE00008_v080.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        // Exact duplicate across TE00008 & TE00015 + multi-codepoint alias
        zw.start_file("TE00008/characters/U+5217/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        zw.start_file("TE00015/characters/U+5217/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        zw.start_file("TE00008/characters/U+8FE3/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        // Orthodox variant 爲 (U+7232) queried via --expected 為
        zw.start_file("TE00032/characters/U+7232/003.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        zw.finish().unwrap();
    }

    let codh_json = dir.path().join("v080_codh.json");
    let codh_mask = dir.path().join("v080_codh_mask.png");
    let out_codh = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--expected",
            "為",
            "--zscore-books",
            "--chamfer-weight",
            "0.45",
            "--max-per-char",
            "1",
            "--save-mask",
            codh_mask.to_str().unwrap(),
            "--json-out",
            codh_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_codh.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_codh.stderr)
    );
    assert!(codh_mask.exists());
    let cdata: Value = serde_json::from_str(&std::fs::read_to_string(&codh_json).unwrap()).unwrap();
    assert_eq!(cdata["preserve_aspect"], true);
    assert_eq!(cdata["dedup_identical"], true);
    assert_eq!(cdata["zscore_books"], true);
    assert_eq!(cdata["duplicates_collapsed"], 2);
    assert_eq!(cdata["expected_rank"]["char"], "爲");
    assert_eq!(cdata["expected_rank"]["codepoint"], "U+7232");
    assert_eq!(cdata["expected_rank"]["distinct_char_rank"], 2);
    assert_eq!(cdata["expected_rank"]["raw_rank"], 2);
    assert!(cdata["matches"][0]["z_score"].is_number());
    assert_eq!(cdata["matches"][0]["aliases"].as_array().unwrap().len(), 2);

    // 2. segment-scan with --manifest <TSV> and --save-mask <PATH>
    let pages_dir = dir.path().join("pages");
    std::fs::create_dir_all(&pages_dir).unwrap();
    let mut page = GrayImage::from_pixel(220, 220, Luma([236]));
    for y in 70..74 {
        for x in 60..92 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    for y in 74..106 {
        for x in 60..64 {
            page.put_pixel(x, y, Luma([20]));
        }
        for x in 88..92 {
            page.put_pixel(x, y, Luma([20]));
        }
        for x in 74..78 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    for y in 88..92 {
        for x in 64..88 {
            page.put_pixel(x, y, Luma([20]));
        }
    }
    page.save(pages_dir.join("plate001.png")).unwrap();

    let manifest_path = dir.path().join("manifest.tsv");
    std::fs::write(&manifest_path, "plate001.jpg\tplate001\t為\t/entry/plate001.htm\n").unwrap();

    let seg_json = dir.path().join("v080_seg.json");
    let seg_mask = dir.path().join("v080_seg_mask.png");
    let out_seg = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            q_path.to_str().unwrap(),
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--save-mask",
            seg_mask.to_str().unwrap(),
            "--json-out",
            seg_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_seg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_seg.stderr)
    );
    let stdout_seg = String::from_utf8_lossy(&out_seg.stdout);
    assert!(
        stdout_seg.contains("plate001 [為]"),
        "expected `plate001 [為]` in stdout, got:\n{stdout_seg}"
    );
    assert!(seg_mask.exists());
    let sdata: Value = serde_json::from_str(&std::fs::read_to_string(&seg_json).unwrap()).unwrap();
    assert_eq!(sdata["preserve_aspect"], true);
    assert_eq!(sdata["results"][0]["hits"][0]["page"], "plate001");
    assert_eq!(sdata["results"][0]["hits"][0]["headword"], "為");
}

#[test]
fn test_cli_v090_match_parts_robust_min_and_sheet() {
    let dir = tempdir().unwrap();

    // Helper: draw 3-register synthetic compound glyph PNG (top, mid, bot motifs)
    let make_3reg_png = |top: &str, mid: &str, bot: &str| -> Vec<u8> {
        let mut img = GrayImage::from_pixel(80, 112, Luma([242]));
        let draw_band = |img: &mut GrayImage, kind: &str, y0: u32, y1: u32| {
            let bh = y1.saturating_sub(y0).max(8);
            match kind {
                "crown" => {
                    for y in y0..y0 + 4 {
                        for x in 14..66 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                    for y in y0 + 4..y1 {
                        for x in 14..18 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                        for x in 62..66 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                }
                "cross" => {
                    let ym = y0 + bh / 2;
                    for y in ym.saturating_sub(2)..(ym + 2).min(y1) {
                        for x in 18..62 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                    for y in y0..y1 {
                        for x in 38..42 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                }
                "x" => {
                    for i in 0..bh {
                        let y = y0 + i;
                        let fx = 18 + (i * 40) / bh.max(1);
                        let bx = 58u32.saturating_sub((i * 40) / bh.max(1));
                        for d in 0..4 {
                            img.put_pixel((fx + d).min(79), y, Luma([20]));
                            img.put_pixel((bx + d).min(79), y, Luma([20]));
                        }
                    }
                }
                "trident" => {
                    for y in y0..y1.saturating_sub(4) {
                        for x in 18..22 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                        for x in 38..42 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                        for x in 58..62 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                    for y in y1.saturating_sub(4)..y1 {
                        for x in 18..62 {
                            img.put_pixel(x, y, Luma([20]));
                        }
                    }
                }
                _ => {
                    // 3 horizontal bars distractor
                    for k in 0..3 {
                        let by = y0 + (k * (bh.saturating_sub(4))) / 2;
                        for y in by..(by + 4).min(y1) {
                            for x in 16..64 {
                                img.put_pixel(x, y, Luma([20]));
                            }
                        }
                    }
                }
            }
        };
        draw_band(&mut img, top, 12, 36);
        draw_band(&mut img, mid, 44, 68);
        draw_band(&mut img, bot, 76, 100);

        let mut bytes = Vec::new();
        image::DynamicImage::ImageLuma8(img)
            .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
            .unwrap();
        bytes
    };

    let q_path = dir.path().join("q_parts.png");
    std::fs::write(&q_path, make_3reg_png("crown", "cross", "trident")).unwrap();

    let zpath = dir.path().join("TE00001_parts.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        // Orthodox variant 爲 (U+7232): 2-of-3 match (corrupted middle part!)
        zw.start_file("TE00001/characters/U+7232/001.png", opts)
            .unwrap();
        zw.write_all(&make_3reg_png("crown", "x", "trident"))
            .unwrap();
        // Exact duplicate of 爲 under another book to verify --dedup-identical
        zw.start_file("TE00015/characters/U+7232/001.png", opts)
            .unwrap();
        zw.write_all(&make_3reg_png("crown", "x", "trident"))
            .unwrap();
        // Distractor 德 (U+5FB7)
        zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_3reg_png("bars", "bars", "bars"))
            .unwrap();
        // Middle-part donor 田 (U+7530)
        zw.start_file("TE00001/characters/U+7530/003.png", opts)
            .unwrap();
        zw.write_all(&make_3reg_png("x", "cross", "x")).unwrap();
        zw.finish().unwrap();
    }

    let json_path = dir.path().join("parts_robust.json");
    let sheet_path = dir.path().join("parts_robust.png");
    let out = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            q_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--parts",
            "0.0:0.38,0.26:0.64,0.54:1.0",
            "--part-weights",
            "1.0,1.0,1.0",
            "--agg",
            "robust",
            "--drop-worst",
            "1",
            "--slide-tol",
            "0.08",
            "--chamfer-weight",
            "0.45",
            "--angles",
            "-8,0,8",
            "--zscore-books",
            "--expected",
            "為",
            "--json-out",
            json_path.to_str().unwrap(),
            "--sheet-out",
            sheet_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(sheet_path.exists());

    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(data["engine"], "rust");
    assert_eq!(data["agg"], "robust");
    assert_eq!(data["drop_worst"], 1);
    assert_eq!(data["dedup_identical"], true);
    assert_eq!(data["duplicates_collapsed"], 1);
    assert_eq!(data["matches"][0]["char"], "爲");
    assert_eq!(data["matches"][0]["part_scores"].as_array().unwrap().len(), 3);
    assert_eq!(data["matches"][0]["part_shifts"].as_array().unwrap().len(), 3);
    assert_eq!(data["expected_rank"]["char"], "爲");
    assert_eq!(data["expected_rank"]["codepoint"], "U+7232");
    assert_eq!(data["expected_rank"]["distinct_char_rank"], 1);
    assert_eq!(data["per_part_top"].as_array().unwrap().len(), 3);
    assert_eq!(data["per_part_top"][1]["hits"][0]["char"], "田");

    // Verify `top-k` alias for `--agg` is also accepted cleanly
    let json_topk = dir.path().join("parts_topk.json");
    let out_topk = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            q_path.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--agg",
            "top-k",
            "--angles",
            "0",
            "--json-out",
            json_topk.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_topk.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_topk.stderr)
    );
    let d_topk: Value =
        serde_json::from_str(&std::fs::read_to_string(&json_topk).unwrap()).unwrap();
    assert_eq!(d_topk["agg"], "robust");
    assert_eq!(d_topk["matches"][0]["char"], "爲");
}

#[test]
fn test_cli_v010_components_inspect_cut_and_voronoi_isolate() {
    let dir = tempdir().unwrap();

    // Create a synthetic nested/interlocking RGB glyph:
    // - Outer U-arch enclosing an inner cross radical + 2 horizontal top bars
    // - Accidental vertical bridge connecting the arch top to the inner radical
    // - Soft gray anti-aliased halos around both the arch and the inner radical
    let bg = Rgb([240, 234, 224]);
    let ink = Rgb([24, 22, 20]);
    let halo = Rgb([160, 155, 148]);
    let mut img = RgbImage::from_pixel(180, 200, bg);
    let draw_rect = |im: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, col: Rgb<u8>| {
        for y in y0..y1 {
            for x in x0..x1 {
                im.put_pixel(x, y, col);
            }
        }
    };
    // Halos
    draw_rect(&mut img, 27, 62, 153, 81, halo);
    draw_rect(&mut img, 27, 62, 46, 178, halo);
    draw_rect(&mut img, 134, 62, 153, 178, halo);
    draw_rect(&mut img, 83, 92, 97, 158, halo);
    draw_rect(&mut img, 69, 117, 111, 133, halo);
    // Top bars
    draw_rect(&mut img, 45, 22, 135, 32, ink);
    draw_rect(&mut img, 55, 42, 125, 50, ink);
    // Outer arch
    draw_rect(&mut img, 30, 65, 150, 78, ink);
    draw_rect(&mut img, 30, 78, 43, 175, ink);
    draw_rect(&mut img, 137, 78, 150, 175, ink);
    // Inner cross
    draw_rect(&mut img, 86, 95, 94, 155, ink);
    draw_rect(&mut img, 72, 120, 108, 130, ink);
    // Accidental ink bridge between arch and inner cross
    draw_rect(&mut img, 88, 78, 92, 95, ink);

    let img_path = dir.path().join("nested_bridged.png");
    img.save(&img_path).unwrap();

    // 1. Inspect with bridge cut + map PNG + JSON
    let map_path = dir.path().join("comp_map.png");
    let json_path = dir.path().join("comp_inspect.json");
    let out_inspect = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            img_path.to_str().unwrap(),
            "--min-area",
            "20",
            "--cut-line",
            "h:86:60:120",
            "--map-out",
            map_path.to_str().unwrap(),
            "--json-out",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_inspect.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_inspect.stderr)
    );
    assert!(map_path.exists());
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(data["engine"], "rust");
    assert_eq!(data["width"], 180);
    assert_eq!(data["height"], 200);
    assert_eq!(data["background_rgb"], serde_json::json!([240, 234, 224]));
    assert_eq!(data["component_count"], 4);
    assert_eq!(data["cut_lines"], serde_json::json!(["h:86:60:120"]));

    // Find the inner cross component ID (centroid near x=90, y=125)
    let comps = data["components"].as_array().unwrap();
    let inner_id = comps
        .iter()
        .find(|c| {
            let cy = c["centroid"][1].as_f64().unwrap();
            let bb = c["bbox"].as_array().unwrap();
            cy > 110.0 && bb[0].as_u64().unwrap() >= 65 && bb[2].as_u64().unwrap() <= 115
        })
        .expect("inner component not found")["id"]
        .as_u64()
        .unwrap();

    // 2. Surgical Voronoi isolation: keep only the inner cross
    let iso_path = dir.path().join("inner_iso.png");
    let iso_json = dir.path().join("inner_iso.json");
    let out_iso = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            img_path.to_str().unwrap(),
            "--cut-line",
            "h:86:60:120",
            "--keep",
            &inner_id.to_string(),
            "--halo-radius",
            "45",
            "--pad",
            "25",
            "--iso-out",
            iso_path.to_str().unwrap(),
            "--json-out",
            iso_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_iso.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_iso.stderr)
    );
    assert!(iso_path.exists());
    let iso_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&iso_json).unwrap()).unwrap();
    assert_eq!(iso_data["isolation"]["kept_ids"], serde_json::json!([inner_id]));
    assert!(iso_data["isolation"]["pixels_erased"].as_u64().unwrap() > 0);
    let iso_loaded = image::open(&iso_path).unwrap().to_rgb8();
    assert_eq!(
        iso_loaded.dimensions(),
        (
            iso_data["isolation"]["out_width"].as_u64().unwrap() as u32,
            iso_data["isolation"]["out_height"].as_u64().unwrap() as u32,
        )
    );
}

#[test]
fn test_cli_v011_multi_aspect_part_aspect_and_merge_vgap() {
    let dir = tempdir().unwrap();

    // Helper: draw 3-register glyph with independent top/mid/bot widths
    let make_warped_png = |top: &str, top_w: u32, mid: &str, mid_w: u32, bot: &str, bot_w: u32| -> Vec<u8> {
        let w = 88u32;
        let h = 112u32;
        let mut img = RgbImage::from_pixel(w, h, Rgb([242, 238, 228]));
        let ink = Rgb([20, 20, 20]);
        let draw_m = |im: &mut RgbImage, kind: &str, y0: u32, y1: u32, bw: u32| {
            let bh = (y1 - y0).max(8);
            let x0 = (w - bw) / 2;
            let x1 = x0 + bw;
            let st = 3u32;
            match kind {
                "crown" => {
                    for y in y0..y0 + st {
                        for x in x0..x1 {
                            im.put_pixel(x, y, ink);
                        }
                    }
                    for y in y0 + st..y1 {
                        for dx in 0..st {
                            im.put_pixel(x0 + dx, y, ink);
                            im.put_pixel(x1 - st + dx, y, ink);
                        }
                    }
                    let cx = (x0 + x1) / 2;
                    for y in y0..y0 + bh / 2 {
                        for dx in 0..st {
                            im.put_pixel(cx - 1 + dx, y, ink);
                        }
                    }
                }
                "cross" => {
                    let ym = y0 + bh / 2;
                    let cx = (x0 + x1) / 2;
                    for y in ym - 1..ym + 2 {
                        for x in x0..x1 {
                            im.put_pixel(x, y, ink);
                        }
                    }
                    for y in y0..y1 {
                        for dx in 0..st {
                            im.put_pixel(cx - 1 + dx, y, ink);
                        }
                    }
                }
                "trident" => {
                    let cx = (x0 + x1) / 2;
                    for y in y0..y1 - st {
                        for dx in 0..st {
                            im.put_pixel(x0 + dx, y, ink);
                            im.put_pixel(cx - 1 + dx, y, ink);
                            im.put_pixel(x1 - st + dx, y, ink);
                        }
                    }
                    for y in y1 - st..y1 {
                        for x in x0..x1 {
                            im.put_pixel(x, y, ink);
                        }
                    }
                }
                _ => {
                    for i in 0..bh {
                        let span = bw.saturating_sub(st);
                        let fx = x0 + (i * span) / bh.max(1);
                        let bx = x0 + span.saturating_sub((i * span) / bh.max(1));
                        for d in 0..st {
                            if fx + d < x1 {
                                im.put_pixel(fx + d, y0 + i, ink);
                            }
                            if bx + d < x1 {
                                im.put_pixel(bx + d, y0 + i, ink);
                            }
                        }
                    }
                }
            }
        };
        draw_m(&mut img, top, 12, 36, top_w);
        draw_m(&mut img, mid, 44, 68, mid_w);
        draw_m(&mut img, bot, 76, 100, bot_w);
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
            .unwrap();
        buf
    };

    // 1. match-parts --part-aspect multi vs letterbox on top/bottom warped counterpart
    let q_warp = dir.path().join("q_warp.png");
    std::fs::write(&q_warp, make_warped_png("crown", 20, "cross", 34, "trident", 62)).unwrap();

    let z_warp = dir.path().join("TE00001_warp.zip");
    {
        let f = File::create(&z_warp).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00001/characters/U+5BCC/001.png", opts)
            .unwrap();
        zw.write_all(&make_warped_png("crown", 58, "cross", 34, "trident", 22))
            .unwrap();
        zw.start_file("TE00001/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_warped_png("x", 20, "x", 34, "x", 62))
            .unwrap();
        zw.finish().unwrap();
    }

    let p_multi_json = dir.path().join("parts_multi.json");
    let p_lt_json = dir.path().join("parts_lt.json");
    let out_pm = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            q_warp.to_str().unwrap(),
            "--zips",
            z_warp.to_str().unwrap(),
            "--part-aspect",
            "multi",
            "--angles",
            "0",
            "--slide-tol",
            "0.0",
            "--zscore-books",
            "--expected",
            "富",
            "--json-out",
            p_multi_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_pm.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_pm.stderr)
    );
    let out_pl = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            q_warp.to_str().unwrap(),
            "--zips",
            z_warp.to_str().unwrap(),
            "--part-aspect",
            "letterbox",
            "--angles",
            "0",
            "--slide-tol",
            "0.0",
            "--expected",
            "富",
            "--json-out",
            p_lt_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_pl.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_pl.stderr)
    );

    let pm_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&p_multi_json).unwrap()).unwrap();
    let pl_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&p_lt_json).unwrap()).unwrap();
    assert_eq!(pm_data["part_aspect"], "multi");
    assert_eq!(pl_data["part_aspect"], "letterbox");
    assert_eq!(pm_data["zscore_books"], true);
    assert_eq!(pm_data["matches"][0]["char"], "富");
    assert_eq!(pm_data["expected_rank"]["rank"], 1);
    let pm_score = pm_data["matches"][0]["score"].as_f64().unwrap();
    let pl_score = pl_data["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["char"] == "富")
        .unwrap()["score"]
        .as_f64()
        .unwrap();
    assert!(
        pm_score > pl_score + 0.12,
        "CLI match-parts --part-aspect multi ({pm_score:.4}) should strongly beat letterbox ({pl_score:.4})"
    );

    // 2. match-codh --multi-aspect on narrow woodblock vs wide query
    let make_sized_arch = |gw: u32, gh: u32| -> Vec<u8> {
        let pad = 10u32;
        let mut img = RgbImage::from_pixel(gw + 2 * pad, gh + 2 * pad, Rgb([242, 238, 228]));
        let ink = Rgb([20, 20, 20]);
        let st = (gw / 10).clamp(3, 5);
        for y in 0..st {
            for x in 0..gw {
                img.put_pixel(pad + x, pad + y, ink);
            }
        }
        let mx = gw / 2 - st / 2;
        for y in st..gh {
            for dx in 0..st {
                img.put_pixel(pad + dx, pad + y, ink);
                img.put_pixel(pad + gw - st + dx, pad + y, ink);
                img.put_pixel(pad + mx + dx, pad + y, ink);
            }
        }
        let my = gh / 2 - st / 2;
        for y in my..my + st {
            for x in 0..gw {
                img.put_pixel(pad + x, pad + y, ink);
            }
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
            .unwrap();
        buf
    };
    let q_wide = dir.path().join("q_wide.png");
    std::fs::write(&q_wide, make_sized_arch(54, 60)).unwrap();
    let z_codh = dir.path().join("TE00002_ma.zip");
    {
        let f = File::create(&z_codh).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00002/characters/U+5BCC/001.png", opts)
            .unwrap();
        zw.write_all(&make_sized_arch(28, 60)).unwrap();
        zw.start_file("TE00002/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        zw.finish().unwrap();
    }
    let codh_ma_json = dir.path().join("codh_ma.json");
    let out_cm = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_wide.to_str().unwrap(),
            "--zips",
            z_codh.to_str().unwrap(),
            "--mode",
            "full",
            "--multi-aspect",
            "--expected",
            "富",
            "--json-out",
            codh_ma_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_cm.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_cm.stderr)
    );
    let cm_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_ma_json).unwrap()).unwrap();
    assert_eq!(cm_data["multi_aspect"], true);
    assert_eq!(cm_data["matches"][0]["char"], "富");
    assert_eq!(cm_data["expected_rank"]["rank"], 1);
    assert!(cm_data["matches"][0]["score"].as_f64().unwrap() > 0.78);

    // 3. segment-scan --merge-vgap 10 --multi-aspect on synthetic multi-column page
    let pages_dir = dir.path().join("vgap_pages");
    std::fs::create_dir_all(&pages_dir).unwrap();
    let mut page = GrayImage::from_pixel(280, 240, Luma([236]));
    // Column borders & divider at x=140
    for y in 16..224 {
        for t in 0..2 {
            page.put_pixel(16 + t, y, Luma([20]));
            page.put_pixel(140 + t, y, Luma([20]));
            page.put_pixel(262 + t, y, Luma([20]));
        }
    }
    for x in 16..264 {
        for t in 0..2 {
            page.put_pixel(x, 16 + t, Luma([20]));
            page.put_pixel(x, 222 + t, Luma([20]));
        }
    }
    // Stacked narrow glyph in Column 1 with an 8px horizontal white gap (24x48 total)
    let stamp_stacked = |im: &mut GrayImage, ox: u32, oy: u32, gw: u32, gap: u32| {
        for y in 0..4 {
            for x in 0..gw {
                im.put_pixel(ox + x, oy + y, Luma([20]));
            }
        }
        for y in 4..18 {
            for x in 0..3 {
                im.put_pixel(ox + x, oy + y, Luma([20]));
                im.put_pixel(ox + gw - 3 + x, oy + y, Luma([20]));
            }
            for x in gw / 2 - 1..gw / 2 + 2 {
                im.put_pixel(ox + x, oy + y, Luma([20]));
            }
        }
        let by = oy + 18 + gap;
        for y in 0..4 {
            for x in 0..gw {
                im.put_pixel(ox + x, by + y, Luma([20]));
                im.put_pixel(ox + x, by + 18 + y, Luma([20]));
            }
        }
        for y in 4..18 {
            for x in 0..3 {
                im.put_pixel(ox + x, by + y, Luma([20]));
                im.put_pixel(ox + gw - 3 + x, by + y, Luma([20]));
            }
        }
    };
    stamp_stacked(&mut page, 62, 70, 24, 8);
    // Distractor X in Column 2
    for i in 0..34u32 {
        for d in 0..4u32 {
            page.put_pixel(185 + (i + d).min(36), 80 + i, Luma([20]));
            page.put_pixel(221 - (i + d).min(36), 80 + i, Luma([20]));
        }
    }
    page.save(pages_dir.join("p-001.png")).unwrap();

    // Wider stacked query (42x48)
    let mut q_stk = GrayImage::from_pixel(64, 72, Luma([240]));
    stamp_stacked(&mut q_stk, 11, 12, 42, 8);
    let q_stk_path = dir.path().join("q_stacked.png");
    q_stk.save(&q_stk_path).unwrap();

    let seg_json = dir.path().join("seg_v011.json");
    let out_seg = Command::new(epigraphy_bin())
        .args([
            "segment-scan",
            "--pages-dir",
            pages_dir.to_str().unwrap(),
            "--query",
            q_stk_path.to_str().unwrap(),
            "--mode",
            "full",
            "--dilate-radius",
            "2",
            "--merge-vgap",
            "10",
            "--multi-aspect",
            "--json-out",
            seg_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_seg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_seg.stderr)
    );
    let sdata: Value = serde_json::from_str(&std::fs::read_to_string(&seg_json).unwrap()).unwrap();
    assert_eq!(sdata["merge_vgap"], 10);
    assert_eq!(sdata["multi_aspect"], true);
    let top_hit = &sdata["results"][0]["hits"][0];
    assert!(top_hit["x"].as_u64().unwrap() < 120);
    assert!(top_hit["h"].as_u64().unwrap() >= 46);
    assert!(top_hit["score"].as_f64().unwrap() > 0.78);
}

#[test]
fn test_cli_v012_multi_query_codh_parts_local_bg_and_per_part_score() {
    let dir = tempdir().unwrap();

    // 1. Multi-query match-codh (repeatable --query) + backward-compatible single-query check
    let q_arch = dir.path().join("q_arch.png");
    let q_cross = dir.path().join("q_cross.png");
    std::fs::write(&q_arch, make_glyph_png(true, false)).unwrap();
    std::fs::write(&q_cross, make_glyph_png(false, false)).unwrap();

    let zpath = dir.path().join("TE00001_v012.zip");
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

    let codh_batch_json = dir.path().join("codh_batch.json");
    let codh_batch_sheet = dir.path().join("codh_batch.png");
    let out_codh = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_arch.to_str().unwrap(),
            "--query",
            q_cross.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--multi-aspect",
            "--expected",
            "富德",
            "--top",
            "10",
            "--json-out",
            codh_batch_json.to_str().unwrap(),
            "--sheet-out",
            codh_batch_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_codh.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_codh.stderr)
    );
    let cdata: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_batch_json).unwrap()).unwrap();
    assert_eq!(cdata["engine"], "rust");
    assert_eq!(cdata["multi_aspect"], true);
    let cresults = cdata["results"].as_array().unwrap();
    assert_eq!(cresults.len(), 2);
    assert_eq!(cresults[0]["query_name"], "q_arch");
    assert_eq!(cresults[1]["query_name"], "q_cross");
    assert_eq!(cresults[0]["matches"][0]["char"], "富");
    assert_eq!(cresults[1]["matches"][0]["char"], "德");
    assert_eq!(cresults[0]["expected_rank"]["rank"], 1);
    assert_eq!(cresults[1]["expected_rank"]["rank"], 1);
    assert!(dir.path().join("codh_batch_q_arch.png").exists());
    assert!(dir.path().join("codh_batch_q_cross.png").exists());

    // 2. Multi-query match-parts + per_part_top[*].hits[*]["score"] consistency
    let parts_batch_json = dir.path().join("parts_batch.json");
    let parts_batch_sheet = dir.path().join("parts_batch.png");
    let out_parts = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            q_arch.to_str().unwrap(),
            "--query",
            q_cross.to_str().unwrap(),
            "--zips",
            zpath.to_str().unwrap(),
            "--angles",
            "0",
            "--agg",
            "robust",
            "--drop-worst",
            "1",
            "--top",
            "10",
            "--json-out",
            parts_batch_json.to_str().unwrap(),
            "--sheet-out",
            parts_batch_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_parts.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_parts.stderr)
    );
    let pdata: Value =
        serde_json::from_str(&std::fs::read_to_string(&parts_batch_json).unwrap()).unwrap();
    let presults = pdata["results"].as_array().unwrap();
    assert_eq!(presults.len(), 2);
    assert_eq!(presults[0]["matches"][0]["char"], "富");
    assert_eq!(presults[1]["matches"][0]["char"], "德");
    for qr in presults {
        for grp in qr["per_part_top"].as_array().unwrap() {
            for hit in grp["hits"].as_array().unwrap() {
                assert_eq!(hit["score"], hit["part_score"]);
            }
        }
    }
    assert!(dir.path().join("parts_batch_q_arch.png").exists());
    assert!(dir.path().join("parts_batch_q_cross.png").exists());

    // 3. components --local-bg (default) vs --global-threshold on shadowed curved-vessel gradient
    let w = 220u32;
    let h = 180u32;
    let mut curved = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let t = (x as f32) / ((w - 1) as f32);
            let r = (236.0 * (1.0 - t) + 88.0 * t).round() as u8;
            let g = (232.0 * (1.0 - t) + 86.0 * t).round() as u8;
            let b = (224.0 * (1.0 - t) + 82.0 * t).round() as u8;
            curved.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    for y in 40..135 {
        for x in 42..62 {
            curved.put_pixel(x, y, Rgb([28, 26, 24]));
        }
    }
    for y in 48..132 {
        for x in 152..168 {
            curved.put_pixel(x, y, Rgb([14, 14, 14]));
        }
    }
    let curved_path = dir.path().join("curved_vessel.png");
    curved.save(&curved_path).unwrap();

    let comp_local_json = dir.path().join("comp_local.json");
    let comp_iso_png = dir.path().join("comp_local_iso.png");
    let out_local = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            curved_path.to_str().unwrap(),
            "--keep",
            "2",
            "--pad",
            "20",
            "--iso-out",
            comp_iso_png.to_str().unwrap(),
            "--json-out",
            comp_local_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_local.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_local.stderr)
    );
    let clocal: Value =
        serde_json::from_str(&std::fs::read_to_string(&comp_local_json).unwrap()).unwrap();
    assert_eq!(clocal["local_bg"], true);
    assert_eq!(clocal["component_count"], 2);
    assert!(comp_iso_png.exists());

    let comp_global_json = dir.path().join("comp_global.json");
    let out_global = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            curved_path.to_str().unwrap(),
            "--global-threshold",
            "--json-out",
            comp_global_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_global.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_global.stderr)
    );
    let cglobal: Value =
        serde_json::from_str(&std::fs::read_to_string(&comp_global_json).unwrap()).unwrap();
    assert_eq!(cglobal["local_bg"], false);
    assert!(cglobal["components"][0]["area"].as_u64().unwrap() > 5000);
}

#[test]
fn test_cli_v0130_dog_book_freq_per_char_and_expand_variants() {
    let dir = tempdir().unwrap();

    // 1. Pooled-ink 4-bar synthetic image for --dog / --ridge testing
    let mut pooled = RgbImage::from_pixel(128, 128, Rgb([230, 228, 222]));
    for y in 0..128u32 {
        for x in 0..128u32 {
            let dx = (x as f32 - 64.0) / 30.0;
            let dy = (y as f32 - 60.0) / 18.0;
            let wash = (-0.5 * (dx * dx + dy * dy)).exp();
            let v = (230.0 - 165.0 * wash).round().clamp(0.0, 255.0) as u8;
            pooled.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    for &by in &[48u32, 55, 62, 69] {
        for y in by..(by + 3) {
            for x in 40..88 {
                pooled.put_pixel(x, y, Rgb([18, 18, 18]));
            }
        }
    }
    let pooled_path = dir.path().join("pooled_bars.png");
    pooled.save(&pooled_path).unwrap();

    // components --ridge (alias of --dog) cleanly separates all 4 pooled bars into 4 components
    let comp_dog_json = dir.path().join("comp_dog.json");
    let out_comp = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            pooled_path.to_str().unwrap(),
            "--ridge",
            "--dog-sigma-small",
            "1.2",
            "--dog-sigma-large",
            "12.0",
            "--json-out",
            comp_dog_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_comp.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_comp.stderr)
    );
    let comp_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&comp_dog_json).unwrap()).unwrap();
    assert_eq!(comp_data["dog"], true);
    assert_eq!(comp_data["component_count"], 4);

    // 2. Build 2 synthetic CODH ZIP archives testing:
    //    - --min-book-freq 2: drops rare char 德 (only in TE00001), keeps 爲 & 寶 (in TE00001 + TE00002)
    //    - --expand-variants: passing --chars "為宝" expands to include 爲 (U+7232) and 寶 (U+5BF6)
    //    - --per-char 2: balanced gallery gives 2 slots to 爲 and 2 slots to 寶 (grouped by char)
    //    - --dog: query preprocessed via DoG de-pooling
    let qpath = dir.path().join("query_arch.png");
    std::fs::write(&qpath, make_glyph_png(true, false)).unwrap();

    let z1 = dir.path().join("TE00001.zip");
    {
        let f = File::create(&z1).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        // 爲 (U+7232, variant of 為): 3 entries in TE00001
        zw.start_file("TE00001/characters/U+7232/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        zw.start_file("TE00001/characters/U+7232/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, true)).unwrap();
        zw.start_file("TE00001/characters/U+7232/003.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        // 寶 (U+5BF6, variant of 宝): 1 entry in TE00001
        zw.start_file("TE00001/characters/U+5BF6/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, true)).unwrap();
        // 德 (U+5FB7): only in TE00001 -> must be filtered out by --min-book-freq 2
        zw.start_file("TE00001/characters/U+5FB7/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        zw.finish().unwrap();
    }

    let z2 = dir.path().join("TE00002.zip");
    {
        let f = File::create(&z2).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00002/characters/U+7232/004.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(true, false)).unwrap();
        zw.start_file("TE00002/characters/U+5BF6/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph_png(false, false)).unwrap();
        zw.finish().unwrap();
    }

    let codh_json = dir.path().join("codh_v013.json");
    let codh_sheet = dir.path().join("codh_v013_sheet.png");
    let out_codh = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            qpath.to_str().unwrap(),
            "--zips",
            z1.to_str().unwrap(),
            z2.to_str().unwrap(),
            "--dog",
            "--min-book-freq",
            "2",
            "--chars",
            "為宝德",
            "--expand-variants",
            "--per-char",
            "2",
            "--no-dedup",
            "--json-out",
            codh_json.to_str().unwrap(),
            "--sheet-out",
            codh_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_codh.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_codh.stderr)
    );
    let stdout_codh = String::from_utf8_lossy(&out_codh.stdout);
    assert!(
        stdout_codh.contains("expand_variants:"),
        "expected expand_variants log in stdout:\n{stdout_codh}"
    );
    assert!(
        stdout_codh.contains("min_book_freq=2 -> kept 6/7 entries across 2 headwords"),
        "expected min_book_freq log in stdout:\n{stdout_codh}"
    );
    assert!(codh_sheet.exists());

    let cdata: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_json).unwrap()).unwrap();
    assert_eq!(cdata["dog"], true);
    assert_eq!(cdata["min_book_freq"], 2);
    assert_eq!(cdata["per_char"], 2);
    assert_eq!(cdata["headwords_kept"], 2);
    assert_eq!(cdata["scanned_entries"], 6);
    let matches = cdata["matches"].as_array().unwrap();
    assert_eq!(matches.len(), 4);
    let chars: Vec<&str> = matches
        .iter()
        .map(|m| m["char"].as_str().unwrap())
        .collect();
    // Character-grouped balanced slots: 2x 爲 then 2x 寶 (德 filtered out by min_book_freq=2!)
    assert_eq!(chars, vec!["爲", "爲", "寶", "寶"]);

    // 3. match-parts with --dog --min-book-freq 2 --expand-variants
    let parts_json = dir.path().join("parts_v013.json");
    let out_parts = Command::new(epigraphy_bin())
        .args([
            "match-parts",
            "--query",
            qpath.to_str().unwrap(),
            "--zips",
            z1.to_str().unwrap(),
            z2.to_str().unwrap(),
            "--dog",
            "--min-book-freq",
            "2",
            "--chars",
            "為宝德",
            "--expand-variants",
            "--angles",
            "0",
            "--json-out",
            parts_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_parts.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_parts.stderr)
    );
    let pdata: Value =
        serde_json::from_str(&std::fs::read_to_string(&parts_json).unwrap()).unwrap();
    assert_eq!(pdata["dog"], true);
    assert_eq!(pdata["min_book_freq"], 2);
    assert_eq!(pdata["headwords_kept"], 2);
    assert_eq!(pdata["scanned_entries"], 6);
    let pchars: Vec<&str> = pdata["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["char"].as_str().unwrap())
        .collect();
    assert!(!pchars.contains(&"德"));
    assert!(pchars.contains(&"爲"));
}

#[test]
fn test_cli_v014_border_drop_close_keep_box_parts_preset_and_help_schema() {
    let dir = tempdir().unwrap();

    // 1. Verify --help JSON schema notes across key subcommands
    for &(subcmd, needle) in &[
        ("match-codh", "results: [{ query, query_name, matches:"),
        ("match-parts", "per_part_top:"),
        ("segment-scan", "hits: [{ page,"),
        ("window-scan", "scale_w, scale_h"),
        ("components", "components: [{ id, area, bbox:"),
    ] {
        let out = Command::new(epigraphy_bin())
            .args([subcmd, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let txt = String::from_utf8_lossy(&out.stdout);
        assert!(
            txt.contains(needle),
            "{subcmd} --help missing JSON schema note `{needle}`:\n{txt}"
        );
    }

    // 2. components --drop-border-components --close-radius 1 --keep-box (normalized) --drop
    let comp_img_path = dir.path().join("gapped_border.png");
    let mut img = RgbImage::from_pixel(120, 120, Rgb([238, 236, 230]));
    // Dark border shadow along top edge (y in 0..8, x in 10..110)
    for y in 0..8 {
        for x in 10..110 {
            img.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    // Upper interior bar (y in 26..38, x in 30..90)
    for y in 26..38 {
        for x in 30..90 {
            img.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    // Lower interior glyph split by a 2px grain gap (y in 66..80 and 82..96, x in 36..84)
    for y in 66..80 {
        for x in 36..84 {
            img.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for y in 82..96 {
        for x in 36..84 {
            img.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    img.save(&comp_img_path).unwrap();

    let comp_json = dir.path().join("comp_v014.json");
    let iso_out = dir.path().join("iso_v014.png");
    let out_comp = Command::new(epigraphy_bin())
        .args([
            "components",
            "--image",
            comp_img_path.to_str().unwrap(),
            "--drop-border-components",
            "--close-radius",
            "1",
            "--keep-box",
            "0.20,0.50,0.80,0.95",
            "--pad",
            "8",
            "--iso-out",
            iso_out.to_str().unwrap(),
            "--json-out",
            comp_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_comp.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_comp.stderr)
    );
    let comp_stdout = String::from_utf8_lossy(&out_comp.stdout);
    assert!(
        comp_stdout.contains("keep-box selected IDs:"),
        "expected keep-box log in stdout:\n{comp_stdout}"
    );
    assert!(iso_out.exists());

    let comp_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&comp_json).unwrap()).unwrap();
    assert_eq!(comp_data["drop_border_components"], true);
    assert_eq!(comp_data["close_radius"], 1);
    // Border shadow dropped + lower 2px gap healed -> exactly 2 components (lower=C1, upper=C2)
    assert_eq!(comp_data["component_count"], 2);
    assert_eq!(
        comp_data["isolation"]["keep_box_selected_ids"],
        serde_json::json!([1])
    );
    assert_eq!(comp_data["isolation"]["kept_ids"], serde_json::json!([1]));

    // 3. match-codh --drop-border-components & match-parts --parts-preset quad/cols2/rows2
    //    with TE00008 and TE00039 ZIPs verifying resolved CJK book titles!
    let make_quad_png = |flip_bl: bool| -> Vec<u8> {
        let mut im = RgbImage::from_pixel(96, 96, Rgb([242, 238, 228]));
        let ink = Rgb([20, 20, 20]);
        // TL box
        for y in 12..40 {
            for x in 12..40 {
                if !(16..36).contains(&y) || !(16..36).contains(&x) {
                    im.put_pixel(x, y, ink);
                }
            }
        }
        // TR cross
        for y in 12..40 {
            for x in 68..72 {
                im.put_pixel(x, y, ink);
            }
        }
        for y in 24..28 {
            for x in 56..84 {
                im.put_pixel(x, y, ink);
            }
        }
        // BL bars (or hollow box if flip_bl)
        if flip_bl {
            for y in 56..84 {
                for x in 12..40 {
                    if !(60..80).contains(&y) || !(16..36).contains(&x) {
                        im.put_pixel(x, y, ink);
                    }
                }
            }
        } else {
            for &by in &[58u32, 68, 78] {
                for y in by..by + 4 {
                    for x in 12..40 {
                        im.put_pixel(x, y, ink);
                    }
                }
            }
        }
        // BR vertical bars
        for &bx in &[58u32, 68, 78] {
            for y in 56..84 {
                for x in bx..bx + 4 {
                    im.put_pixel(x, y, ink);
                }
            }
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgb8(im)
            .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
            .unwrap();
        buf
    };

    let q_quad = dir.path().join("q_v014_quad.png");
    std::fs::write(&q_quad, make_quad_png(false)).unwrap();

    let z_codh = dir.path().join("TE00008_v014.zip");
    {
        let f = File::create(&z_codh).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00008/characters/U+5BCC/001.png", opts)
            .unwrap();
        zw.write_all(&make_quad_png(true)).unwrap();
        zw.start_file("TE00039/characters/U+5FB7/002.png", opts)
            .unwrap();
        zw.write_all(&make_quad_png(false)).unwrap();
        zw.finish().unwrap();
    }

    let codh_json = dir.path().join("codh_v014.json");
    let out_codh = Command::new(epigraphy_bin())
        .args([
            "match-codh",
            "--query",
            q_quad.to_str().unwrap(),
            "--zips",
            z_codh.to_str().unwrap(),
            "--drop-border-components",
            "--json-out",
            codh_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_codh.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_codh.stderr)
    );
    let codh_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&codh_json).unwrap()).unwrap();
    assert_eq!(codh_data["drop_border_components"], true);
    let books: Vec<&str> = codh_data["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["book_name"].as_str().unwrap())
        .collect();
    assert!(books.contains(&"説文解字"));
    assert!(books.contains(&"偏類六書通1"));

    for &(preset, expected_len) in &[("quad", 4usize), ("cols2", 2usize), ("rows2", 2usize)] {
        let pjson = dir.path().join(format!("parts_{preset}.json"));
        let out_p = Command::new(epigraphy_bin())
            .args([
                "match-parts",
                "--query",
                q_quad.to_str().unwrap(),
                "--zips",
                z_codh.to_str().unwrap(),
                "--parts-preset",
                preset,
                "--agg",
                "robust",
                "--drop-worst",
                "3",
                "--drop-border-components",
                "--angles",
                "0",
                "--json-out",
                pjson.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out_p.status.success(),
            "preset {preset} stderr: {}",
            String::from_utf8_lossy(&out_p.stderr)
        );
        let pdata: Value =
            serde_json::from_str(&std::fs::read_to_string(&pjson).unwrap()).unwrap();
        assert_eq!(pdata["parts_preset"], preset);
        assert_eq!(pdata["drop_border_components"], true);
        assert_eq!(pdata["parts"].as_array().unwrap().len(), expected_len);
        assert!(
            pdata["drop_worst"].as_u64().unwrap() < expected_len as u64,
            "drop_worst must be clamped < num_parts"
        );
        assert_eq!(pdata["matches"][0]["char"], "德");
    }
}

#[test]
fn test_cli_v015_build_index_and_query_index_end_to_end() {
    let dir = tempdir().unwrap();

    // Verify --help for build-index and query-index
    for &(subcmd, needle) in &[
        ("build-index", "entries_per_sec"),
        (
            "query-index",
            "coarse_score, fgw_score, chamfer_score, elastic_quad_score, consensus_boost",
        ),
    ] {
        let out = Command::new(epigraphy_bin())
            .args([subcmd, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let txt = String::from_utf8_lossy(&out.stdout);
        assert!(
            txt.contains(needle),
            "{subcmd} --help missing expected text `{needle}`:\n{txt}"
        );
    }

    let make_glyph = |kind: &str| -> Vec<u8> {
        let mut im = RgbImage::from_pixel(64, 64, Rgb([244, 240, 232]));
        let ink = Rgb([20, 20, 20]);
        match kind {
            "grid4" => {
                for y in 8..56 {
                    for x in 10..14 {
                        im.put_pixel(x, y, ink);
                    }
                    for x in 50..54 {
                        im.put_pixel(x, y, ink);
                    }
                    for x in 30..34 {
                        im.put_pixel(x, y, ink);
                    }
                }
                for x in 10..54 {
                    for y in 8..12 {
                        im.put_pixel(x, y, ink);
                    }
                    for y in 30..34 {
                        im.put_pixel(x, y, ink);
                    }
                    for y in 52..56 {
                        im.put_pixel(x, y, ink);
                    }
                }
            }
            "cross_x" => {
                for i in 10..54 {
                    for d in 0..4 {
                        im.put_pixel(i + d, i, ink);
                        im.put_pixel(63 - i - d, i, ink);
                    }
                }
            }
            _ => {
                for y in 10..14 {
                    for x in 12..52 {
                        im.put_pixel(x, y, ink);
                    }
                }
                for y in 10..54 {
                    for x in 30..34 {
                        im.put_pixel(x, y, ink);
                    }
                }
                for y in 50..54 {
                    for x in 12..52 {
                        im.put_pixel(x, y, ink);
                    }
                }
            }
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgb8(im)
            .write_to(&mut Cursor::new(&mut buf), ImageOutputFormat::Png)
            .unwrap();
        buf
    };

    let zip_path = dir.path().join("TE00039.zip");
    {
        let f = File::create(&zip_path).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        zw.start_file("TE00039/characters/U+7530/001.png", opts)
            .unwrap();
        zw.write_all(&make_glyph("grid4")).unwrap();
        zw.start_file("TE00039/characters/U+4E42/002.png", opts)
            .unwrap();
        zw.write_all(&make_glyph("cross_x")).unwrap();
        zw.start_file("TE00039/characters/U+5DE5/003.png", opts)
            .unwrap();
        zw.write_all(&make_glyph("i_bar")).unwrap();
        zw.finish().unwrap();
    }

    // 1. Build .epidx index
    let idx_path = dir.path().join("synth.epidx");
    let build_json = dir.path().join("build.json");
    let out_b = Command::new(epigraphy_bin())
        .args([
            "build-index",
            "--zips",
            zip_path.to_str().unwrap(),
            "--out",
            idx_path.to_str().unwrap(),
            "--json-out",
            build_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_b.status.success(),
        "build-index failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert!(idx_path.exists());
    let bdata: Value = serde_json::from_str(&std::fs::read_to_string(&build_json).unwrap()).unwrap();
    assert_eq!(bdata["format"], "EPIDX004");
    assert_eq!(bdata["valid_entries"], 3);

    // 2. Single-query query-index with contact sheet + expected rank
    let q1 = dir.path().join("q_grid4.png");
    let q2 = dir.path().join("q_cross.png");
    std::fs::write(&q1, make_glyph("grid4")).unwrap();
    std::fs::write(&q2, make_glyph("cross_x")).unwrap();

    let q_json = dir.path().join("query_single.json");
    let q_sheet = dir.path().join("query_sheet.png");
    let out_q = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q1.to_str().unwrap(),
            "--expected",
            "田",
            "--angles",
            "-8,0,8",
            "--top",
            "5",
            "--json-out",
            q_json.to_str().unwrap(),
            "--sheet-out",
            q_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_q.status.success(),
        "query-index single failed: {}",
        String::from_utf8_lossy(&out_q.stderr)
    );
    assert!(q_sheet.exists());
    let qdata: Value = serde_json::from_str(&std::fs::read_to_string(&q_json).unwrap()).unwrap();
    assert_eq!(qdata["multi_aspect"], true);
    assert_eq!(qdata["no_hog245"], false);
    assert_eq!(qdata["dual_binarize"], false);
    assert_eq!(qdata["no_dual_pool"], false);
    assert_eq!(qdata["no_elastic_quad"], false);
    assert_eq!(qdata["no_mass_guard"], false);
    assert_eq!(qdata["rerank_pool"], 500);
    assert!((qdata["fgw_weight"].as_f64().unwrap() - 0.32).abs() < 1e-4);
    assert!((qdata["chamfer_weight"].as_f64().unwrap() - 0.20).abs() < 1e-4);
    assert!((qdata["elastic_quad_weight"].as_f64().unwrap() - 0.20).abs() < 1e-4);
    assert!((qdata["consensus_weight"].as_f64().unwrap() - 0.02).abs() < 1e-4);
    assert_eq!(qdata["qe"], false);
    assert_eq!(qdata["krec"], false);
    assert_eq!(qdata["matches"][0]["char"], "田");
    assert_eq!(qdata["matches"][0]["codepoint"], "U+7530");
    assert_eq!(qdata["matches"][0]["book_name"], "説文解字");
    assert!(qdata["matches"][0]["hog245_score"].as_f64().unwrap() > 0.90);
    assert!(qdata["matches"][0]["fgw_score"].as_f64().unwrap() > 0.90);
    assert!(qdata["matches"][0]["chamfer_score"].as_f64().unwrap() > 0.90);
    assert!(qdata["matches"][0]["elastic_quad_score"].as_f64().unwrap() > 0.90);
    assert_eq!(qdata["matches"][0]["binarize_mode"], "raw");
    assert!(qdata["matches"][0]["consensus_boost"].is_number());
    assert!(qdata["matches"][0].get("krec_score").is_none());
    assert_eq!(qdata["expected_rank"]["rank"], 1);

    // 3. Multi-query batch query-index + ablation flags
    let bq_json = dir.path().join("query_batch.json");
    let out_bq = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q1.to_str().unwrap(),
            q2.to_str().unwrap(),
            "--no-multi-aspect",
            "--no-hog245",
            "--no-dual-pool",
            "--no-fgw",
            "--no-chamfer",
            "--no-elastic-quad",
            "--no-mass-guard",
            "--no-consensus",
            "--top",
            "3",
            "--json-out",
            bq_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_bq.status.success(),
        "query-index batch failed: {}",
        String::from_utf8_lossy(&out_bq.stderr)
    );
    let bqdata: Value = serde_json::from_str(&std::fs::read_to_string(&bq_json).unwrap()).unwrap();
    assert_eq!(bqdata["multi_aspect"], false);
    assert_eq!(bqdata["no_hog245"], true);
    assert_eq!(bqdata["no_dual_pool"], true);
    assert_eq!(bqdata["no_elastic_quad"], true);
    assert_eq!(bqdata["no_mass_guard"], true);
    let results = bqdata["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["matches"][0]["char"], "田");
    assert_eq!(results[1]["matches"][0]["char"], "乂");
    assert!(results[0]["matches"][0].get("hog245_score").is_none());
    assert!(results[0]["matches"][0].get("fgw_score").is_none());
    assert!(results[0]["matches"][0].get("chamfer_score").is_none());
    assert!(results[0]["matches"][0].get("elastic_quad_score").is_none());
    assert!(results[0]["matches"][0].get("consensus_boost").is_none());
    assert!(results[0]["matches"][0].get("krec_score").is_none());

    // 4. Opt-in --dual-binarize, --qe, and --krec ablation flags
    let opt_json = dir.path().join("query_opt.json");
    let out_opt = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q1.to_str().unwrap(),
            "--dual-binarize",
            "--qe",
            "--krec",
            "--chamfer-weight",
            "0.20",
            "--elastic-quad-weight",
            "0.20",
            "--fgw-weight",
            "0.35",
            "--consensus-weight",
            "0.055",
            "--top",
            "3",
            "--json-out",
            opt_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_opt.status.success(),
        "query-index opt-in dual-binarize/qe/krec failed: {}",
        String::from_utf8_lossy(&out_opt.stderr)
    );
    let optdata: Value = serde_json::from_str(&std::fs::read_to_string(&opt_json).unwrap()).unwrap();
    assert_eq!(optdata["dual_binarize"], true);
    assert_eq!(optdata["qe"], true);
    assert_eq!(optdata["krec"], true);
    assert_eq!(optdata["matches"][0]["char"], "田");
    assert!(matches!(
        optdata["matches"][0]["binarize_mode"].as_str(),
        Some("raw") | Some("dog")
    ));
    assert!(optdata["matches"][0]["krec_score"].is_number());

    // 5. Indexed elastic part modes: --mode quad and --mode strip
    for mode_name in ["quad", "strip"] {
        let mode_json = dir.path().join(format!("query_mode_{mode_name}.json"));
        let out_mode = Command::new(epigraphy_bin())
            .args([
                "query-index",
                "--index",
                idx_path.to_str().unwrap(),
                "--query",
                q1.to_str().unwrap(),
                "--mode",
                mode_name,
                "--angles",
                "0",
                "--top",
                "3",
                "--json-out",
                mode_json.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out_mode.status.success(),
            "query-index --mode {mode_name} failed: {}",
            String::from_utf8_lossy(&out_mode.stderr)
        );
        let mdata: Value =
            serde_json::from_str(&std::fs::read_to_string(&mode_json).unwrap()).unwrap();
        assert_eq!(mdata["mode"], mode_name);
        assert_eq!(mdata["matches"][0]["char"], "田");
        assert!(mdata["matches"][0].get("chamfer_score").is_none());
        assert!(mdata["matches"][0]["elastic_quad_score"].is_number());
        assert!(mdata["matches"][0]["fgw_score"].is_number());
    }

    // 6. Native in-memory tri-view RRF mode: --mode ensemble
    let ens_json = dir.path().join("query_mode_ensemble.json");
    let out_ens = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q1.to_str().unwrap(),
            "--mode",
            "ensemble",
            "--expected",
            "田",
            "--angles",
            "0",
            "--top",
            "3",
            "--json-out",
            ens_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_ens.status.success(),
        "query-index --mode ensemble failed: {}",
        String::from_utf8_lossy(&out_ens.stderr)
    );
    let edata: Value = serde_json::from_str(&std::fs::read_to_string(&ens_json).unwrap()).unwrap();
    assert_eq!(edata["mode"], "ensemble");
    assert_eq!(edata["matches"][0]["char"], "田");
    assert_eq!(edata["expected_rank"]["rank"], 1);
    let ens_score = edata["matches"][0]["score"].as_f64().unwrap();
    assert!(
        (ens_score - 1.0).abs() < 1e-4,
        "expected normalized RRF score 1.0 for unanimous #1, got {ens_score}"
    );
    assert!(edata["matches"][0]["fgw_score"].is_number());
    assert!(edata["matches"][0]["chamfer_score"].is_number());
    assert!(edata["matches"][0]["elastic_quad_score"].is_number());
    assert!(edata["matches"][0]["consensus_boost"].is_number());
    assert_eq!(edata["matches"][0]["binarize_mode"], "raw");
    assert_eq!(edata["merge_variants"], false);

    // 7. --merge-variants + --dual-binarize --save-mask + --sheet-out CLI smoke check
    let mv_json = dir.path().join("query_merge_variants.json");
    let mv_mask = dir.path().join("query_dual_mask.png");
    let mv_sheet = dir.path().join("query_dual_sheet.png");
    let out_mv = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q1.to_str().unwrap(),
            "--mode",
            "ensemble",
            "--dual-binarize",
            "--merge-variants",
            "--angles",
            "0",
            "--top",
            "3",
            "--save-mask",
            mv_mask.to_str().unwrap(),
            "--sheet-out",
            mv_sheet.to_str().unwrap(),
            "--json-out",
            mv_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_mv.status.success(),
        "query-index --merge-variants --dual-binarize failed: {}",
        String::from_utf8_lossy(&out_mv.stderr)
    );
    let mvdata: Value = serde_json::from_str(&std::fs::read_to_string(&mv_json).unwrap()).unwrap();
    assert_eq!(mvdata["merge_variants"], true);
    assert_eq!(mvdata["dual_binarize"], true);
    assert_eq!(mvdata["matches"][0]["char"], "田");
    assert!(mv_mask.exists());
    assert!(mv_sheet.exists());
}

#[test]
fn test_cli_v017_tri_binarize_close_radius_and_decompose_query() {
    let dir = tempdir().unwrap();

    let encode_rgb = |im: &RgbImage| -> Vec<u8> {
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(im.clone())
            .write_to(&mut Cursor::new(&mut bytes), ImageOutputFormat::Png)
            .unwrap();
        bytes
    };

    // Draw distinct left radical (水), right radical (工), compound (江 = left + right), distractor (回)
    let mut left_im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
    for y in 10..54 {
        for x in 26..38 {
            left_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for x in 14..50 {
        for y in 28..36 {
            left_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }

    let mut right_im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
    for x in 12..52 {
        for y in 10..18 {
            right_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
        for y in 46..54 {
            right_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for y in 10..54 {
        for x in 28..36 {
            right_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }

    let mut comp_im = RgbImage::from_pixel(96, 64, Rgb([242, 238, 228]));
    for y in 10..54 {
        for x in 18..26 {
            comp_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for x in 8..36 {
        for y in 28..36 {
            comp_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for x in 52..88 {
        for y in 10..18 {
            comp_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
        for y in 46..54 {
            comp_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }
    for y in 10..54 {
        for x in 66..74 {
            comp_im.put_pixel(x, y, Rgb([20, 20, 20]));
        }
    }

    let mut box_im = RgbImage::from_pixel(64, 64, Rgb([242, 238, 228]));
    for y in 10..54 {
        for x in 10..54 {
            if !(16..48).contains(&y) || !(16..48).contains(&x) {
                box_im.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
    }

    let zpath = dir.path().join("TE00001_v017.zip");
    {
        let f = File::create(&zpath).unwrap();
        let mut zw = ZipWriter::new(f);
        let opts = FileOptions::default();
        for (code, im) in [
            ("U+6C34", &left_im),
            ("U+5DE5", &right_im),
            ("U+6C5F", &comp_im),
            ("U+56DE", &box_im),
        ] {
            zw.start_file(format!("TE00001/characters/{code}/001.png"), opts)
                .unwrap();
            zw.write_all(&encode_rgb(im)).unwrap();
        }
        zw.finish().unwrap();
    }

    let idx_path = dir.path().join("v017.epidx");
    let out_b = Command::new(epigraphy_bin())
        .args([
            "build-index",
            "--zips",
            zpath.to_str().unwrap(),
            "--out",
            idx_path.to_str().unwrap(),
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out_b.status.success(),
        "build-index failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );

    let q_path = dir.path().join("q_jiang.png");
    comp_im.save(&q_path).unwrap();

    let ids_path = dir.path().join("ids_v017.txt");
    std::fs::write(&ids_path, "U+6C5F\t江\t⿰氵工\nU+56DE\t回\t⿴口口\n").unwrap();

    // 1. query-index with --tri-binarize --close-radius 1 --save-mask (6-panel)
    let tri_json = dir.path().join("tri.json");
    let tri_mask = dir.path().join("tri_mask.png");
    let tri_sheet = dir.path().join("tri_sheet.png");
    let out_tri = Command::new(epigraphy_bin())
        .args([
            "query-index",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q_path.to_str().unwrap(),
            "--tri-binarize",
            "--close-radius",
            "1",
            "--angles",
            "0",
            "--threads",
            "2",
            "--save-mask",
            tri_mask.to_str().unwrap(),
            "--sheet-out",
            tri_sheet.to_str().unwrap(),
            "--json-out",
            tri_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_tri.status.success(),
        "query-index --tri-binarize failed: {}",
        String::from_utf8_lossy(&out_tri.stderr)
    );
    let tdata: Value = serde_json::from_str(&std::fs::read_to_string(&tri_json).unwrap()).unwrap();
    assert_eq!(tdata["tri_binarize"], true);
    assert_eq!(tdata["close_radius"], 1);
    assert_eq!(tdata["matches"][0]["char"], "江");
    assert!(tri_mask.exists());
    assert!(tri_sheet.exists());

    // 2. decompose-query with --ids-file + --tri-binarize + --sheet-out
    let dec_json = dir.path().join("dec.json");
    let dec_sheet = dir.path().join("dec_sheet.png");
    let out_dec = Command::new(epigraphy_bin())
        .args([
            "decompose-query",
            "--index",
            idx_path.to_str().unwrap(),
            "--query",
            q_path.to_str().unwrap(),
            "--ids-file",
            ids_path.to_str().unwrap(),
            "--tri-binarize",
            "--radical-top",
            "10",
            "--expected",
            "江",
            "--angles",
            "0",
            "--threads",
            "2",
            "--json-out",
            dec_json.to_str().unwrap(),
            "--sheet-out",
            dec_sheet.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_dec.status.success(),
        "decompose-query failed: {}",
        String::from_utf8_lossy(&out_dec.stderr)
    );
    let ddata: Value = serde_json::from_str(&std::fs::read_to_string(&dec_json).unwrap()).unwrap();
    assert_eq!(ddata["tri_binarize"], true);
    assert_eq!(ddata["matches"][0]["char"], "江");
    assert_eq!(ddata["matches"][0]["ids"]["axis"], "LR");
    assert_eq!(ddata["expected_rank"]["distinct_char_rank"], 1);
    assert!(dec_sheet.exists());
}
