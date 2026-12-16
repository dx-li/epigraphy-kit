# Changelog

All notable changes to `epigraphy-kit` are documented in this file.

## [0.4.1] - 2026-12-16

### Added
- **Woodblock & rubbing filtering flags for `segment-scan`** (in both `epigraphy-rs` and Python `epigraphy-kit` / `rust_bridge.py` + pure-Python fallback):
  - `--min-width <u32>` / `--max-width <u32>` and `--min-height <u32>` / `--max-height <u32>` to filter out small regular-script (*kaishu*) commentary and oversized frame noise.
  - `--min-fill <f32>` / `--max-fill <f32>` foreground ink fill-ratio bounds inside component bounding boxes (e.g., `--max-fill 0.48` cleanly rejects inverted solid-black circle headwords), plus `fill_ratio` in JSON hit outputs.
  - `--min-aspect <f32>` / `--max-aspect <f32>` component width/height ratio bounds.
  - `--crop-box <x0,y0,x1,y1>` normalized `0.0..=1.0` page region filter (preserving original full-page pixel coordinates on all returned hit bounding boxes).
  - `--page-from <usize>` / `--page-to <usize>` 1-based inclusive sorted page index slice (plus `pages_total_found` in JSON reports).
  - `--max-per-page <usize>` optional cap on hits per page in top-K results so a single noisy page cannot flood contact sheets.
  - `--polarity dark|light` (default `dark`) to support white-on-black bronze/stone rubbings (`拓片`) natively without external pre-inversion.

### Fixed
- Fixed `segment.rs` run-length grid-line thresholds (`min_hline`/`min_vline`) to use `.max(...)` instead of `.min(...)`, preventing tall vertical or wide horizontal strokes of archaic glyphs from being erased when scanning cropped or high-resolution woodblock pages.

## [0.4.0] - 2026-12-16

### Added
- High-performance pure-Rust compute engine (`rust/`, crate `epigraphy-rs`, library `epigraphy_core`, compatible with `rustc 1.78+`):
  - `preprocess.rs`: vermilion-aware `min(R,G,B)` ink extraction, O(1) 3-pass box-Gaussian background subtraction, tight-bbox square resize, and pure-Rust Zhang-Suen & Guo-Hall skeletonization.
  - `descriptor.rs`: 4-orientation Sobel HOG + thinned density spatial grid (`5×7×7 = 245-d`) with top/bottom and 3-band register sub-vectors and auto-vectorized dot-product scoring.
  - `codh.rs`: parallel `rayon` CODH *Tensho* ZIP archive scanner with blob/sliver quality filtering and native Rust contact-sheet PNG renderer.
  - `ink_trace.rs`: native-pixel ink-darkness maps, 5-band false-color contour PNG rendering, Dijkstra maximin continuity, loop openness, and stem crossbar detection.
  - `segment.rs`: connected-component woodblock page segmenter and parallel batch matcher.
  - `main.rs`: `clap` CLI (`match-codh`, `trace-ink`, `segment-scan`, `bench`).
- Python bridge (`src/epigraphy_kit/rust_bridge.py`) with automatic binary discovery, `--engine auto|rust|python` dispatch, and `epigraphy-kit rust-bench`.

## [0.3.0] - 2026-12-16

### Added
- Native-pixel ink-density forensics (`ink_trace.py`), red-on-cyan stroke overlay comparison (`overlay_compare.py`), and Wikimedia Commons single-page HD plate fetcher (`wikimedia_pdf.py`).

## [0.2.0] - 2026-12-16

### Added
- Skeleton-normalized 8-orientation seal matcher & split-register part matcher (`skeleton_match.py`), ROIS-DS CODH *Tensho* ZIP streamer (`codh_match.py`), CJK IDS structural searcher (`ids_search.py`), and multi-glyph page co-occurrence ranking.

## [0.1.0] - 2026-12-16

### Added
- Initial release: illumination-compensated ink extraction (`preprocess.py`), 5-channel FFT ZNCC woodblock scanning (`features.py`, `woodblock_scan.py`), font matching (`font_match.py`), cached archaic corpus client (`corpus_fetch.py`), and visual contact sheets (`sheets.py`).
