# epigraphy-kit

**English** | [简体中文](README.zh-CN.md)

**Segmentation-free FFT ZNCC woodblock page scanning, illumination-compensated artifact ink extraction, and archaic script glyph matching for historical Chinese epigraphy.**

[![CI](https://github.com/your-org/epigraphy-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/epigraphy-kit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Motivation

Deciphering stylized archaic inscriptions—hand-painted seal script on curved porcelain, cast bronze graphs, carved stone rubbings, or decorative woodblock variants—against historical paleographic compendia (*Liushu Tong* 六書通, *Guwen Si Sheng Yun* 古文四聲韻, *Jinshi Dazidian*, etc.) breaks standard OCR pipelines:

- **Curved & unevenly lit artifacts** defeat global thresholding because specular highlights and shadow gradients span a wider brightness range than the ink strokes themselves.
- **Historical woodblock dictionary scans** mix tiny double-column regular-script commentary (*kaishu* glosses) with larger seal/archaic headforms, faded ruling lines, foxing, and split radicals—causing bounding-box segmenters to miss or shatter target glyphs.
- **Hand-painted calligraphic variance** shifts stroke thickness and aspect ratio relative to carved woodblock blocks or digital fonts.

`epigraphy-kit` solves these problems with fast, zero-training, classical computer vision primitives built purely on `numpy`, `scipy`, `Pillow`, and `fontTools`:

1. **Illumination-compensated ink extraction (`preprocess.py`)** — Local Gaussian background subtraction + percentile adaptive thresholding + connected-component border filtering for curved artifacts, plus aged-paper background removal for woodblock scans and framed-column glyph segmentation.
2. **5-Channel Sliding-Window FFT ZNCC (`features.py`, `woodblock_scan.py`)** — Combines smoothed ink intensity with 4 undirected Sobel stroke-orientation channels (`0°`, `45°`, `90°`, `135°`), stabilized local-variance normalization, and ink-mass gating to scan hundreds of unsegmented woodblock pages in seconds across multiple CPU cores—without brittle OCR or box segmentation.
3. **Ground-Truth Calibration (`calibrate`)** — Measure rank and IoU of known inscription characters on known dictionary pages before scanning an entire volume.
4. **TrueType/OpenType Seal Font Indexer (`font_match.py`)** — Indexes any CJK `.ttf`/`.otf` seal or archaic script font into compact vectorized multi-scale blurred NCC + orientation descriptors for millisecond shift-tolerant matching.
5. **Polite Cached Archaic Corpus Client (`corpus_fetch.py`)** — Queries public paleographic endpoints (e.g. `zi.tools` *chuanchao*, *jinwen*, *chujian*, *jiaguwen* forms) with local JSON disk caching, rate limiting, and script filtering.
6. **Visual Contact Sheets (`sheets.py`)** — Automatically renders inspection grids pairing each candidate match with its surrounding vertical woodblock column context (critical for reading headword glosses!) and cross-platform CJK labels.

---

## Installation

### With `uv` (recommended)

```bash
uv pip install -e .
# Or run directly without installing globally:
uv run epigraphy-kit --help
```

### With `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

> **Optional dependency for direct PDF scanning:** `scan-woodblock --pdf` uses `pdftoppm` from Poppler (`brew install poppler` on macOS, `apt install poppler-utils` on Ubuntu/Debian). Scanning pre-rendered PNG/TIFF/JPEG page directories requires no external binaries.

---

## Quick-Start CLI

`epigraphy-kit` exposes five subcommands:

### 1. Extract ink from a curved artifact or aged woodblock page (`extract`)

```bash
# Extract normalized soft ink from a curved porcelain/stone macro photo
epigraphy-kit extract glyph_photo.jpg \
  -o extracted_glyph.png \
  --mode artifact \
  --square-size 64 \
  --comparison-sheet extract_preview.png

# Extract aged-paper-compensated ink from a scanned woodblock page
epigraphy-kit extract page_042.png -o page_042_ink.png --mode page
```

### 2. Calibrate on a known character & woodblock page (`calibrate`)

Verify your template heights, aspect tolerances, and ink-mass gate on a known ground-truth glyph before running a full multi-hundred-page scan:

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --expected-box 210 145 28 30 \
  --sheet calibration_preview.png
```

### 3. Scan an entire woodblock volume (`scan-woodblock`)

```bash
# Scan a directory of page images across 4 worker processes
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --pages-dir ./woodblock_pages \
  --out-dir ./scan_results \
  --heights 24 29 \
  --aspect-factors 0.88 1.04 \
  --min-score 0.35 \
  --ink-mass-ratio 0.35 \
  --workers 4

# Or render directly from a historical PDF archive via pdftoppm
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png \
  --pdf ./liushu_tong.pdf --dpi 85 --first-page 4 --last-page 391 \
  --out-dir ./scan_results
```

Outputs `scan_summary.json` plus a high-resolution visual contact sheet (`sheet_<query>.png`) showing each top detection's zoomed glyph crop alongside its surrounding vertical woodblock column context with a red bounding box.

### 4. Match against a TrueType/OpenType seal or archaic font (`match-font`)

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --out-dir ./font_results \
  --top-k 24
```

### 5. Fetch & match cached archaic glyph forms (`fetch-corpus`)

```bash
epigraphy-kit fetch-corpus \
  --chars "虎盧虛虞處虔獻" \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian \
  --queries crops/glyph_1.png \
  --out-dir ./corpus_results \
  --delay 0.25 \
  --workers 2
```

---

## Python API Example

```python
from epigraphy_kit import (
    ScanConfig,
    build_woodblock_sheet,
    calibrate_page,
    extract_artifact_ink,
    scan_woodblock_pages,
)

# 1. Single-page calibration
cal = calibrate_page("crops/query.png", "pages/p-120.png", expected_box=(210, 145, 28, 30))
print(f"Matched rank: {cal.matched_rank}, best IoU: {cal.best_iou:.3f}")

# 2. Full volume scan
cfg = ScanConfig(heights=(24, 29), aspect_factors=(0.88, 1.04), workers=4)
hits = scan_woodblock_pages(
    query_paths={"glyph_1": "crops/query.png"},
    page_paths=["pages/p-004.png", "pages/p-005.png"],
    config=cfg,
)

# 3. Render visual contact sheet with column context
ink = extract_artifact_ink("crops/query.png")
build_woodblock_sheet("glyph_1", "crops/query.png", hits["glyph_1"], "out/sheet_glyph_1.png", query_ink=ink)
```

---

## Architecture

```text
src/epigraphy_kit/
├── preprocess.py     # Illumination-compensated artifact & page ink extraction, square normalization, framed woodblock segmentation
├── features.py       # 5-channel ink + Sobel gradient maps, ZNCC template builder, multi-scale glyph descriptors
├── woodblock_scan.py # Multiprocessing FFT ZNCC scanner, local variance & ink-mass gating, NMS, calibration, pdftoppm helper
├── font_match.py     # TrueType/OpenType (.ttf/.otf) CJK font indexer & vectorized shift-tolerant matcher
├── corpus_fetch.py   # Polite, disk-cached archaic corpus client (zi.tools) & glyph matcher
├── sheets.py         # Visual contact sheets (woodblock column context, calibration, font, corpus, side-by-side comparison)
└── cli.py            # `epigraphy-kit` command-line interface
```

### How the 5-Channel FFT ZNCC Scanner Works

For each scanned page, `woodblock_scan.py` computes 5 continuous spatial maps (`[smoothed_ink, grad_0°, grad_45°, grad_90°, grad_135°]`) and precomputes local window sums and stabilized local standard deviations ($\sqrt{\text{Var}} + \epsilon$) via `scipy.signal.fftconvolve` **once per template size**, sharing them across all query glyphs. Each template channel is zero-mean and L2-normalized, so the weighted sum of FFT cross-correlations yields a true multi-channel Zero-Mean Normalized Cross-Correlation (ZNCC) map across every pixel on the page. An ink-mass gate rejects sparse dust specks and tiny regular-script gloss characters before spatial Non-Maximum Suppression (NMS) extracts the top peaks.

---

## Documentation

- **Practical Workflow & Tuning Guide:** [docs/guide.md](docs/guide.md) | [中文指南 (docs/guide.zh-CN.md)](docs/guide.zh-CN.md)
- **Algorithms & Architecture:** [docs/architecture.md](docs/architecture.md) | [算法与架构说明 (docs/architecture.zh-CN.md)](docs/architecture.zh-CN.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) | [贡献指南 (CONTRIBUTING.zh-CN.md)](CONTRIBUTING.zh-CN.md)

---

## Development & Testing

All tests run 100% offline using purely synthetic generated artifact images, synthetic aged woodblock pages with planted glyphs, mock HTTP openers, and a dynamically constructed minimal TrueType font via `fontTools`:

```bash
uv run --with pytest pytest -v
```

---

## Ethical Use & Citations for Historical Archives

- **Respect public digitization projects and APIs:** When querying public paleographic resources such as [zi.tools](https://zi.tools), keep `--workers` modest (default `4` or lower), maintain a polite `--delay`, and preserve your local `--cache-dir` across runs so characters are fetched at most once.
- **Cite your primary sources:** When publishing epigraphic identifications aided by `epigraphy-kit`, cite the underlying woodblock edition, museum/archive scan (e.g., Harvard-Yenching Library, National Library of China, Internet Archive, CTEXT), font author, or paleographic database—and always verify algorithmic top-K candidates visually against the original column glosses and philological scholarship.

## License

MIT — see [LICENSE](LICENSE).
