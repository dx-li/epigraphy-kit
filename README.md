# epigraphy-kit

**English** | [简体中文](README.zh-CN.md)

**Edge-first Rust + Python toolkit for historical Chinese epigraphy (古文字 / 金文 / 篆書): training-free `EPIDX004` dual-aspect geometric retrieval, `< 1.9 MB int8` pure-Rust `EpiNet` neural & hybrid retrieval (trained in `tinygrad 0.14+`), automatic radical decomposition + CJKVI IDS search, FFT ZNCC woodblock & rubbing scanning with multi-glyph co-occurrence, native-pixel ink forensics, red-on-cyan stroke overlays, Wikimedia Commons HD plate fetching, and historical seal-script dictionary ZIP streaming.**

[![CI](https://github.com/dx-li/epigraphy-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/dx-li/epigraphy-kit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Rust 1.78+](https://img.shields.io/badge/rust-1.78+-orange.svg)](https://www.rust-lang.org/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models%20%26%20Indexes-dxl01%2Fepinet-yellow.svg)](https://huggingface.co/dxl01/epinet)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-dxl01%2Fepigraphy--kit-emerald.svg)](https://huggingface.co/spaces/dxl01/epigraphy-kit)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

## Showcase (`v0.20.0`)

<p align="center">
  <img src="docs/assets/epinet_v020_architecture.gif" alt="EpiFourierIDSLoop (1.41 MB int8) architecture walkthrough" width="880" />
</p>
<p align="center">
  <em><b>Inside <code>EpiFourierIDSLoop</code> (<code>1.41 MB int8</code>, <code>1.37M</code> params, pure Rust):</b> step-by-step walkthrough on a held-out CODH <i>Tensho</i> glyph (<code>TE00004</code>, <b>龍</b> <code>U+9F8D</code>) — 6-channel geometric input &rarr; orthonormal 2D Haar wavelets &amp; noise-adaptive gate &rarr; weight-tied <b><code>T=3</code></b> looping <code>SpectralDCTBlock</code> + 128-motif <code>ContinuousHopfieldLayer</code> (<b><code>+3.00 pp</code> PD300 / <code>+0.0240</code> CB600 MRR</b> from looping alone) &rarr; 12-class CJKVI IDC radical router &amp; <code>RadicalTreeMixer</code> &rarr; <code>BNNeck1d</code> &rarr; 128-d embedding. Runs 100% offline in pure Rust (zero Python, zero FFT libs, <code>~25.4 ms/glyph</code> single-thread CPU, <code>cos = 0.9999959</code> parity).</em>
</p>

<p align="center">
  <img src="docs/assets/epinet_v020_benchmark.gif" alt="epigraphy-kit v0.17 to v0.20 benchmark progression and 5-epoch tournament" width="880" />
</p>
<p align="center">
  <em><b><code>v0.17 &rarr; v0.20.0</code> Zero-Leakage Progression &amp; Controlled 5-Epoch Tournament:</b> adding <code>EpiFourierIDSLoop</code> (<code>1.41 MB int8</code>, pure Rust) to the pure-Rust <code>EpiNet v2</code> pair (<code>RepVGG-Tiny</code> <code>1.50 MB</code> + <code>ConvNeXtV2-Micro</code> <code>1.87 MB</code>) lifts <code>EpiBench-CrossBook-600</code> (<code>geo_tta</code>, unanimous LOBO CV <code>w6=0.35</code>) from <b>62.50% &rarr; 65.00% R@1</b> (<b>+2.50 pp</b>, <code>0.7369 MRR</code>, <b><code>p = 0.0048</code></b>). All three shipped models (<code>4.78 MB</code> total <code>int8</code>) run 100% offline in pure Rust with zero Python. Zero-retraining retrieval upgrades (<code>CSLS(4096) + FairEB + PPR</code>) reach <b>63.83% R@1 / 0.7334 MRR</b> (<code>CB600</code>) and <b>39.33% R@1 / 0.4645 MRR</b> (<code>PD300</code> with <code>dilate1</code>; recommended until <code>v6</code> multi-era fine-tuning lands). See <a href="docs/BENCHMARKS.md">docs/BENCHMARKS.md</a> for full CIs and caveats.</em>
</p>

<p align="center">
  <img src="docs/assets/epinet_crossbook_demo.gif" alt="EpiNet pure-Rust neural and hybrid cross-book retrieval demo" width="880" />
</p>
<p align="center">
  <em><b>Pure-Rust <code>EpiNet v2</code> Neural &amp; Hybrid Cross-Book Retrieval Demo (<code>v0.18–v0.19</code>):</b> model-free <code>EPIDX004</code> vs. pure-Rust <code>RepVGG-Tiny</code> (<code>1.50 MB</code>) &amp; <code>ConvNeXtV2-Micro</code> (<code>1.87 MB</code>) side by side on held-out CODH <i>Tensho</i> queries.</em>
</p>

<p align="center">
  <img src="docs/assets/epinet_physdeg_pipeline.gif" alt="EpiNet 4-channel geometric input and 3-tier physical degradation pipeline demo" width="880" />
</p>
<p align="center">
  <em><b>4-Channel Geometric Input &amp; Multi-Era Physical Degradation Pipeline:</b> GPU/Rust-identical <code>[Mask, SoftSkel, L&infin;-SDF, BoundaryDecay]</code> + curved-vessel barrel warp, glaze skip-band, dry-stamp dropout, and ink-bleed training lifts held-out <code>EpiBench-PhysDeg-300</code> by <b>3.47&times;</b> (<b>11.3% &rarr; 39.3% R@1</b>, <b>65.7% R@20</b>, <code>0.4723 MRR</code>, <code>p = 0.0001</code>).</em>
</p>

<p align="center">
  <img src="docs/assets/decompose_query_demo.gif" alt="Pure-Rust decompose-query radical bipartition and CJKVI IDS intersection demo" width="880" />
</p>
<p align="center">
  <em><b>Pure-Rust Compound Radical Decomposition (<code>decompose-query</code>):</b> component-aware Left|Right &amp; Top/Bottom valley bipartition + CJKVI IDS structural intersection with radical-variant expansion and full-glyph <code>EPIDX004</code> re-scoring.</em>
</p>

<p align="center">
  <img src="docs/assets/demo_epidx004.gif" alt="EPIDX004 training-free cross-book retrieval demo" width="880" />
</p>
<p align="center">
  <em><b>Training-Free <code>EPIDX004</code> Cross-Book Match (Zero Neural Weights):</b> held-out Edo woodblock <b>龍</b> (<code>U+9F8D</code>, aspect 1.17) matched in <b>141 ms</b> on 4 CPU threads against 148,842 disjoint glyphs (94.4 MiB offline index, zero GPU / zero weights) &rarr; Rank #1 Ming woodblock (aspect 0.65). Sample glyphs: ROIS-DS CODH Tensho Dataset (CC BY-SA 4.0).</em>
</p>

---

## Motivation

Deciphering stylized archaic inscriptions—hand-painted seal script on curved porcelain, cast bronze graphs, carved stone rubbings, vermilion red seal impressions, or decorative woodblock variants—against historical paleographic compendia (*Liushu Tong* 六書通, *Guwen Si Sheng Yun* 古文四聲韻, *Jiguzhai Zhongding Yiqi Kuanshi* 積古齋鐘鼎彝器款識, ROIS-DS CODH *Tensho* archives, etc.) breaks standard OCR pipelines:

- **Curved & unevenly lit artifacts** defeat global thresholding because specular highlights and shadow gradients span a wider brightness range than the ink strokes themselves.
- **Vermilion red seal ink & varying brush weights** cause standard grayscale matchers to lose contrast on red impressions and confuse thick bronze/seal strokes with fine woodblock cuts.
- **Historical woodblock dictionary scans** mix tiny double-column regular-script commentary (*kaishu* glosses) with larger seal/archaic headforms, faded ruling lines, foxing, and split radicals—causing bounding-box segmenters to miss or shatter target glyphs.
- **Vertical compression & hybrid studio adaptations** deform upper/lower compound proportions relative to orthodox dictionary prototypes.

`epigraphy-kit` solves these problems with fast, zero-training, classical computer vision & structural search primitives built on `numpy`, `scipy`, `Pillow`, `fontTools`, and optional `scikit-image`:

1. **Illumination-compensated ink extraction (`preprocess.py`)** — Local Gaussian background subtraction + percentile adaptive thresholding + connected-component border filtering for curved artifacts, plus aged-paper background removal for woodblock scans and framed-column glyph segmentation.
2. **5-Channel Sliding-Window FFT ZNCC + Multi-Glyph Co-Occurrence (`features.py`, `woodblock_scan.py`)** — Combines smoothed ink intensity with 4 undirected Sobel stroke-orientation channels (`0°`, `45°`, `90°`, `135°`), stabilized local-variance normalization, lower/upper ink-mass gating, and multi-glyph page co-occurrence ranking to pinpoint single vessels/plates containing multiple query glyphs across hundreds of unsegmented pages.
3. **Skeleton-Normalized 8-Orientation Gradient & Split-Register Part Matcher (`skeleton_match.py`)** — Uses `min(R, G, B)` channel extraction (making vermilion red seal ink match black ink), tight aspect-stretched skeletonization + uniform dilation, Euclidean distance-field soft overlap, and 8-orientation Sobel HOG (`1344-d`) with shift-tolerant scoring and aspect-ratio gating. Includes an overlapping **upper/lower split-register matcher** (`match_split_register`) that scores top and bottom radicals independently to survive vertical stretching and hybrid variants.
4. **ROIS-DS CODH *Tensho* ZIP Archive Streamer (`codh_match.py`)** — Streams directly from CODH *Tensho* `TE*.zip` archives via `zipfile` (never unpacking tens of thousands of tiny JPEGs), parses `U+XXXX` codepoints and book titles (*Jinshi Yunfu*, *Han Jian*, *Han Yin Fen Yun*, *Xinzuan Zhuanshu Zidian*, *Chaoyangge*, etc.), and supports both full-archive multiprocessing search and instant targeted character-pool ranking.
5. **CJK IDS Structural Decomposition Searcher (`ids_search.py`)** — Parses `cjkvi-ids` `ids.txt` (local file or auto-downloaded cache) into structural ASTs to filter Unicode characters by layout operators (`⿱`, `⿳`, `⿸`, `⿲`, etc.), positional component slots (top/bottom/left/right/enclosing/enclosed), recursive component expansion, and Unicode CJK blocks (`BMP`, `ExtA`–`ExtI`).
6. **Native-Pixel Ink-Density & Stroke-Continuity Forensics (`ink_trace.py`)** — Computes two-pass background-normalized ink darkness maps (`0 = bare substrate`, `1 = stroke core`), 5-band false-color contour visualizations (`white <15%`, `cream 15-35%`, `orange 35-50%`, `red 50-65%`, `black >65%`), enclosed-counter loop openness checks (distinguishing open loops from pooled ink blobs), maximin Dijkstra stroke-continuity path tracing, and vertical-stem horizontal crossbar/protrusion detection.
7. **Shoulder-Split Red-on-Cyan Stroke Overlays & 3-Band Cosine Comparator (`overlay_compare.py`)** — Renders side-by-side and superimposed red-on-cyan thinned-stroke overlays between a query glyph and candidate woodblock/seal plates with optional horizontal register splitting (`split_ratio` reporting Full, Above-Split, and Below-Split cosines), rectangular component-ablation masking (`mask_box`), and 3-band (`Top / Mid / Bot`) soft-blurred skeleton cosine ranking over image folders or CODH ZIP subsets.
8. **Single-Page HD Wikimedia Commons Woodblock Plate Fetcher (`wikimedia_pdf.py`)** — Uses the official Wikimedia Commons MediaWiki API (`action=query`, `prop=imageinfo`, `iiurlparam=pageN-Wpx`) with a policy-compliant `User-Agent` to list category PDF volumes, inspect page counts/dimensions, and download crisp individual HD woodblock pages (e.g., 2400 px) without downloading 50–500 MB archival PDFs.
9. **Ground-Truth Calibration (`calibrate`)**, **TTF/OTF Seal Font Indexer (`font_match.py`)**, **Polite Cached Archaic Corpus Client (`corpus_fetch.py`)**, and **Visual Contact Sheets (`sheets.py`)** with vertical column context, skeleton overlays, and cross-platform CJK labels.

---

## Installation

### With `uv` (recommended)

```bash
# Install with scikit-image for fast Cython morphological skeletonization (recommended)
uv pip install -e ".[skeleton]"

# Or minimal core install (uses built-in pure-NumPy Zhang-Suen thinning fallback)
uv pip install -e .

# Or run directly without installing globally:
uv run epigraphy-kit --help
```

### With `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[skeleton]"
```

> **Optional dependency for direct PDF scanning:** `scan-woodblock --pdf` uses `pdftoppm` from Poppler (`brew install poppler` on macOS, `apt install poppler-utils` on Ubuntu/Debian). Scanning pre-rendered PNG/TIFF/JPEG page directories requires no external binaries.

### High-Performance Rust Engine (`epigraphy-rs`, v0.4.0+)

For full-corpus scanning (e.g., 123k+ CODH *Tensho* glyphs, multi-hundred-page woodblock books, and native-pixel ink forensics), `epigraphy-kit` ships a zero-bloat Rust compute engine (`rust/`, crate `epigraphy-rs`, library `epigraphy_core`). Once compiled, `epigraphy-kit` **auto-detects** the binary (`rust/target/release/epigraphy-rs`, `EPIGRAPHY_RS_BIN`, or `PATH`) and dispatches automatically—with seamless pure-Python fallback (`--engine python`) whenever Rust is absent.

```bash
# Build the release Rust binary (compatible with rustc 1.78+)
cd rust && cargo build --release && cd ..

# Run the built-in offline benchmark comparing Rust vs Python
epigraphy-kit rust-bench --n 5000 --compare-python

# Or invoke the standalone ~2.1 MB Rust CLI directly:
./rust/target/release/epigraphy-rs --help
```

#### Measured Benchmark (Apple Silicon, 10 Threads, 64×64 Multi-Stroke Glyphs)

Full end-to-end per-glyph pipeline: local illumination background subtraction + adaptive binarization + tight-crop resize + Zhang-Suen skeletonization + full + top/bottom register descriptors + shifted cosine scoring (`epigraphy-kit rust-bench --n 5000 --compare-python`):

| Engine | Configuration | Throughput | Speedup vs Pure-NumPy | Speedup vs `skimage` |
| --- | --- | ---: | ---: | ---: |
| Python (minimal) | Pure-NumPy Zhang-Suen, 1 thread | 478.6 glyphs/s | 1.0× | 0.8× |
| Python (`[skeleton]`) | Cython `scikit-image`, 1 thread | 574.0 glyphs/s | 1.2× | 1.0× |
| **Rust (`epigraphy-rs`)** | Pure Rust, 1 thread | **3,196.6 glyphs/s** | **6.7×** | **5.6×** |
| **Rust (`epigraphy-rs`)** | Pure Rust + `rayon` (10 threads) | **20,461.1 glyphs/s** | **42.8×** | **35.7×** |

> At ~20,461 glyphs/sec, scoring all **123,000 CODH *Tensho* glyphs** requires ~6 seconds of compute time (vs. several minutes in Python).

#### `EPIDX004` Model-Free Index + `v0.19.0` Multi-Era Pure-Rust `EpiNet v2` & Hybrid Retrieval (`build-index` / `build-neural-index` / `query-index` / `decompose-query`)

`epigraphy-rs` offers **both** a 100% zero-weight geometric/topological index (**`EPIDX004`**) and an optional **`< 1.9 MB int8` pure-Rust multi-era neural & hybrid tier (`EpiNet v2`, `v0.19.0`)** trained in `tinygrad 0.14+` ([`training/README.md`](training/README.md)) on **257,967 permissive ancient Chinese glyphs** (Oracle Bone 甲骨文, Bronze 金文, Warring States Chu Bamboo 楚簡, Archaic Guwen 古文, Qin Slips 秦簡, Small Seal 小篆, Clerical 隸書, and 49 historical seal-script compendia) with zero Python, zero ONNX, and zero GPU required at inference:

- **Model-Free `EPIDX004` (`0 MB` weights, `94.44 MiB` offline index for `148,842` glyphs):** Combines sublinear scale-adaptive `--dog`, chromatic-distance $\sqrt{d}$ `--soft-binarize` & 3-regime `--tri-binarize` (`raw + dog + soft`), Dual-Aspect Stage 1 (`5-shift HOG245` + `TopoPyramid` + `TopoInvariants` + `5×3×3 Quad/Strip`), Dual-Pool Stage-1 Union, zero-extra-byte Stage 2 (`Oriented Chamfer` + `TightQuadChamfer` + `popcnt`-guarded dual-aspect **`U-SG-FGW`** optimal transport), Frequency-Fair Empirical-Bayes Multi-Book Consensus (`--consensus-k-ref 8.0`), tri-view `--mode ensemble`, and pure-Rust `decompose-query` radical bipartition + CJKVI IDS intersection.
- **Tiny Pure-Rust `EpiNet v2` (`1.50 MB` folded `RepVGG-Tiny` / `1.87 MB` `ConvNeXtV2-Micro` `int8`, `18.5 MB` 46-book / `35.6 MB` 258k multi-era `EPIN0001` gallery):** Consumes the exact 4-channel `64×64` geometric tensor (`[Mask, SoftSkel, L_inf-SDF, BoundaryDecay]`) and runs natively inside `epigraphy-rs` (or directly in your browser on our [Live Hugging Face Space](https://huggingface.co/spaces/dxl01/epigraphy-kit)), standalone or fused with `EPIDX004` (**Hybrid `EPIDX004 + EpiNet`**). Prebuilt `134k` and `258k` multi-era `.epin` indexes are published on **[`dxl01/epinet`](https://huggingface.co/dxl01/epinet)**.

##### Headline `v0.19.0` (`EpiNet v2`) `EpiBench` Summary (Strictly Held-Out Books `TE00002`, `TE00004`, `TE00005` × `133,879` Disjoint Base Gallery)

| Mode | Weights / Gallery (`int8`) | `CrossBook-600` R@1 / R@5 / R@20 / MRR | `PhysDeg-300` R@1 / R@5 / R@20 / MRR | Significance vs. `EPIDX004` |
| --- | --- | ---: | ---: | --- |
| `EPIDX004 v0.17.1` (model-free) | `0 MB` / `94.4 MiB` | `40.00% / 60.67% / 71.67% / 0.4930` | `11.33% / 24.33% / 34.67% / 0.1761` | Baseline (zero-weight; `18.3%` PD300 w/ `--tri-binarize`) |
| `EpiNet v1` 2-Model Clean (`v0.18.0`) | `3.37 MB` / `34.3 MB` | `61.83% / 82.17% / 89.33% / 0.7083` | `33.33% / 52.00% / 64.33% / 0.4167` | Prior seal-only release ($p = 0.0001$) |
| **`RepVGG-Tiny v2` (`int8`, Multi-Era)** | **`1.50 MB` / `18.5 MB`** | **`59.17% / 80.83% / 88.83% / 0.6920`** (`61.8%` TTA) | **`36.00% / 51.00% / 62.00% / 0.4332`** (`38.3%` TTA) | **`+19.2–21.8 pp` CB600 / `+24.7–27.0 pp` PD300** ($p = 0.0001$) |
| **`ConvNeXtV2-Micro v2` (`int8`, Multi-Era)** | **`1.87 MB` / `18.5 MB`** | **`59.83% / 82.83% / 89.67% / 0.7063`** (`61.0%` TTA) | **`34.00% / 52.00% / 62.33% / 0.4233`** (`36.7%` TTA) | **`+19.8–21.0 pp` CB600 / `+22.7–25.3 pp` PD300** ($p = 0.0001$) |
| `2-Model MRL v2` (`64+64=128d`) | `3.37 MB` / `18.5 MB` | `61.67% / 83.83% / 90.83% / 0.7195` | `37.67% / 55.33% / 65.00% / 0.4572` | Single-model gallery cost ($p = 0.0001$) |
| **`Full 2-Model Ens v2` (`TTA+CSLS+EB`)** | `3.37 MB` / `37.0 MB` | **`62.67% / 85.00% / 91.50% / 0.7257`** | **`39.33% / 55.00% / 64.33% / 0.4658`** (`0.4723` Clean) | **`+22.7 pp` CB600 / `+28.0 pp` PD300** ($p = 0.0001$) |
| **`Ultimate Hybrid v2 + EPIDX004`** | `3.37 MB` + `EPIDX` | **`63.33% / 83.83% / 91.00% / 0.7254`** | **`39.33% / 56.33% / 65.67% / 0.4705`** | **`+23.3 pp` CB600 / `3.47×` PD300 R@1** ($p = 0.0001$) |

> See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full `v1 → v2` comparisons, per-book breakdowns (`TE00002`, `TE00004`, `TE00005` Song *Hanjian*), 95% paired bootstrap CIs, `DINOv2-S/14` comparisons, and engineering trade-off guidance, and **[training/README.md](training/README.md)** to reproduce the 258k multi-era corpus and `tinygrad 0.14+` training.

```bash
# 1. Build the compact offline EPIDX004 index once (~94.4 MiB for 148k CODH glyphs)
epigraphy-rs build-index --zips ./codh/TE*.zip --out ./codh_full.epidx

# 2. (Optional, v0.18.0+) Build compact ~17 MB int8 EpiNet neural sidecar index (`EPIN0001`) in pure Rust
epigraphy-rs build-neural-index \
  --model ./models/epinet_repvgg_tiny_int8.safetensors \
  --zips ./codh/TE*.zip \
  --out ./codh_repvgg.epin --dedup-identical

# 3. Query in Hybrid EPIDX004 + EpiNet mode (pure Rust, CPU-only, sub-second)
#    Pass multiple --neural-model / --neural-index pairs for 2-model ensemble fusion,
#    add --neural-only for pure ~5 ms neural search, or omit them for 100% model-free EPIDX004!
epigraphy-rs query-index \
  --index ./codh_full.epidx \
  --neural-model ./models/epinet_repvgg_tiny_int8.safetensors \
  --neural-index ./codh_repvgg.epin \
  --neural-weight 0.78 \
  --query crops/glyph_1.png --query crops/glyph_2.png \
  --mode balanced --tri-binarize --drop-border-components \
  --angles -8,0,8 --zscore-books --merge-variants \
  --top 50 --save-mask epidx_mask.png \
  --json-out epidx_results.json --sheet-out epidx_sheet.png

# 4. Automatic compound radical decomposition (Left|Right + Top/Bottom valley split)
#    + CJKVI IDS structural intersection & full-glyph EPIDX004 re-scoring (v0.17.0+)
epigraphy-rs decompose-query \
  --index ./codh_full.epidx \
  --query crops/compound_glyph.png \
  --ids-file ./cjkvi_ids.txt \
  --tri-binarize --radical-top 25 --top 50 \
  --json-out decompose_results.json --sheet-out decompose_sheet.png

# 5. Single-command in-memory tri-view RRF ensemble (fuses balanced + quad + strip with
#    top-20 single-view standout preservation!)
epigraphy-rs query-index \
  --index ./codh_full.epidx \
  --query crops/glyph_1.png \
  --mode ensemble --tri-binarize --drop-border-components \
  --angles -8,0,8 --zscore-books --merge-variants --top 50 \
  --json-out epidx_ensemble.json --sheet-out epidx_ensemble.png
```

---

## Quick-Start CLI

`epigraphy-kit` exposes fourteen subcommands (with `--engine auto|rust|python` acceleration on `match-codh`, `trace-ink`, `segment-scan`, and `window-scan`):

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

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --expected-box 210 145 28 30 \
  --sheet calibration_preview.png
```

### 3. Scan woodblock / rubbing books & rank multi-glyph page co-occurrence (`scan-woodblock`)

```bash
# Multi-query scan across a rubbing or woodblock book (automatically ranks multi-glyph co-occurrence pages!)
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png crops/glyph_2.png crops/glyph_3.png \
  --pages-dir ./rubbing_pages \
  --out-dir ./scan_results \
  --heights 30 42 54 \
  --aspect-factors 0.88 1.04 \
  --min-score 0.35 \
  --ink-mass-ratio 0.35 \
  --max-ink-mass-ratio 2.2 \
  --cooccurrence-top-k 20 \
  --workers 4

# Or render directly from a historical PDF archive via pdftoppm
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png \
  --pdf ./liushu_tong.pdf --dpi 85 --first-page 4 --last-page 391 \
  --out-dir ./scan_results
```

Outputs `scan_summary.json` (including `top_cooccurrence_pages` when scanning 2+ queries or passing `--cooccurrence`) plus visual contact sheets (`sheet_<query>.png`) showing each top detection's zoomed glyph alongside its vertical column context.

### 4. Search CJK characters by IDS structural decomposition (`ids-search`)

```bash
# Find BMP/ExtA characters with ⿸ (upper-left surround) and 虍 enclosing radical, saving a pool file
epigraphy-kit ids-search \
  --ids-file ./ids.txt \
  --operators "⿸" \
  --enclosing "虍" \
  --blocks BMP ExtA \
  -o tiger_candidates.txt

# Recursive decomposition search (e.g. top 宀 + bottom containing 田 anywhere inside its sub-components)
epigraphy-kit ids-search \
  --cache-path ~/.cache/epigraphy-kit/ids.txt \
  --operators "⿱" \
  --top "宀" \
  --bottom "田" \
  --recursive \
  --blocks BMP \
  -o roof_field.json
```

### 5. Stream & match ROIS-DS CODH *Tensho* ZIP archives (`match-codh`)

```bash
# Full-archive skeleton-normalized 8-orientation HOG search across multiple CODH TE*.zip archives
epigraphy-kit match-codh \
  --zips ./codh/TE00001.zip ./codh/TE00002.zip ./codh/TE00005.zip \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --expected 富 虎 \
  --out-dir ./codh_results \
  --workers 4

# Targeted character-pool ranking (pipe directly from ids-search!)
epigraphy-kit match-codh \
  --zips ./codh/TE00001.zip ./codh/TE00024.zip \
  --chars-file tiger_candidates.txt \
  --queries crops/glyph_1.png \
  --mirror \
  --top-weight 1.0 --bot-weight 0.3 \
  --out-dir ./codh_pool_results
```

### 6. Split-register (upper/lower) part-based skeleton matching (`match-parts`)

```bash
# Independently score upper 55%, lower 55%, and joint combined registers against CODH ZIPs or an image dir
epigraphy-kit match-parts \
  --zips ./codh/TE00001.zip ./codh/TE00005.zip \
  --queries crops/glyph_1.png \
  --upper-frac 0.55 --lower-frac 0.55 \
  --out-dir ./parts_results
```

### 7. Match against a TrueType/OpenType seal or archaic font (`match-font`)

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --out-dir ./font_results \
  --top-k 24
```

### 8. Fetch & match cached archaic glyph forms (`fetch-corpus`)

```bash
epigraphy-kit fetch-corpus \
  --chars-file tiger_candidates.txt \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian \
  --queries crops/glyph_1.png \
  --out-dir ./corpus_results \
  --delay 0.25 \
  --workers 2
```

### 9. Native-pixel ink-density, loop-openness, continuity & stem-bar forensics (`trace-ink`)

```bash
# Compute background-normalized ink darkness contours, verify loop openness vs. reference counter,
# trace maximin Dijkstra stroke continuity, and measure horizontal crossbars & stem protrusion
epigraphy-kit trace-ink crops/glyph_1.png \
  -o ./forensic_trace \
  --scale 4 \
  --loop-roi 24 18 36 30 \
  --ref-roi 52 54 64 66 \
  --continuity 20 22 48 22 \
  --stem-roi 16 8 64 76
```

### 10. Shoulder-split red-on-cyan stroke overlay & 3-band cosine comparator (`overlay-compare`)

```bash
# Compare a query against candidate woodblock plates or a CODH subset with a horizontal register split
# and optional component-ablation mask box (normalized x0 y0 x1 y1)
epigraphy-kit overlay-compare \
  --query crops/glyph_1.png \
  --candidates-dir ./woodblock_plates \
  --split-ratio 0.45 \
  --rank-by band_mean \
  --save-individual \
  --out-dir ./overlay_results

# Component-ablation control masking out the upper 40% radical against a CODH ZIP subset
epigraphy-kit overlay-compare \
  --query crops/glyph_1.png \
  --zips ./codh/TE00001.zip \
  --chars-file candidates.txt \
  --mask-box 0.0 0.0 1.0 0.40 \
  --out-dir ./ablation_results
```

### 11. Fetch single HD woodblock pages from Wikimedia Commons PDFs (`fetch-wiki-page`)

```bash
# Inspect PDF volumes and page counts in a Wikimedia Commons category
epigraphy-kit fetch-wiki-page \
  --category "Zhuanshu_dictionaries" \
  --include-metadata \
  --json-out ./wiki_volumes.json

# Download individual 2400px woodblock pages without downloading the full multi-hundred-MB PDF
epigraphy-kit fetch-wiki-page \
  --file "File:NLC416-12jh007124-40905 篆字彙.pdf" \
  --pages 12,15-17 \
  --width 2400 \
  --out-dir ./hd_plates
```

### 12. Fast connected-component woodblock segmentation & batch matching (`segment-scan`)

On real historical woodblock dictionaries (*Liushu Tong*, *Jinwen Bian*, *Guang Jinshi Yunfu*, *Zhongding Ziyuan*, *Han Jian*) and bronze rubbings, pages mix large archaic headforms with smaller regular-script (*kaishu*) commentary and solid inverted-circle headwords. As of **v0.4.1**, `segment-scan` supports bounding-box size, ink-fill, aspect-ratio, normalized page-region (`--crop-box`), 1-based page-slice (`--page-from`/`--page-to`), per-page hit cap (`--max-per-page`), and `--polarity dark|light` filters (both in `epigraphy-rs` and `epigraphy-kit`):

```bash
# Scan upper archaic-glyph register only, rejecting small kaishu commentary & solid black headword circles
# (v0.6.0+: supports --mirror for reversed 反書 graphs, --top-weight/--bot-weight, and built-in --sheet-out)
epigraphy-kit segment-scan \
  --pages-dir ./woodblock_pages \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --mode balanced \
  --mirror \
  --top-weight 1.0 --bot-weight 0.5 \
  --min-width 36 --max-width 180 \
  --min-height 36 --max-height 180 \
  --min-fill 0.08 --max-fill 0.60 \
  --min-aspect 0.4 --max-aspect 2.2 \
  --crop-box 0.05,0.08,0.95,0.65 \
  --page-from 1 --page-to 165 \
  --max-per-page 3 \
  --top-k 50 \
  --sheet-out ./segment_results/contact_sheet.png \
  --sheet-cols 8 --sheet-limit 48 \
  --engine auto \
  --out-dir ./segment_results

# Scan white-on-black bronze/stone rubbings (`--polarity light`) with mirror matching & contact sheet
epigraphy-rs segment-scan \
  --pages-dir ./bronze_rubbings \
  --query crops/glyph_1.png \
  --polarity light \
  --mirror \
  --max-fill 0.60 \
  --max-per-page 3 \
  --top 50 \
  --json-out rubbings.json \
  --sheet-out rubbings_sheet.png

# v0.11.0+: Multi-column woodblock dictionary scan with column-safe vertical radical merging
# (--merge-vgap 10 bridges 5-10px white gaps between stacked radicals without crossing ruling lines)
# and --multi-aspect scoring (`max(letterbox, 0.96 * stretch)`)
epigraphy-rs segment-scan \
  --pages-dir ./woodblock_pages \
  --query crops/glyph_1.png \
  --dilate-radius 2 \
  --merge-vgap 10 \
  --multi-aspect \
  --angles -8,0,8 \
  --chamfer-weight 0.35 \
  --top 50 \
  --json-out segment_vgap.json \
  --sheet-out segment_vgap.png

# Standalone Rust binary examples for CODH (v0.12.0+: repeatable --query decodes each ZIP entry once
# for 6x-12x batch speedup; --multi-aspect rescues narrow woodblock cuts), ink tracing, and benchmark:
epigraphy-rs match-codh --query crops/glyph_1.png --query crops/glyph_2.png --zips ./codh/TE*.zip --mode balanced --multi-aspect --zscore-books --angles -8,0,8 --chamfer-weight 0.35 --top 50 --json-out codh_batch.json --sheet-out codh_batch.png
epigraphy-rs trace-ink --image crops/glyph_1.png --loop-roi 24,18,36,30 --continuity 20,22,48,22 --stem-roi 16,8,64,76 --json-out trace.json --contour-out contours.png
epigraphy-rs bench --n 5000
```

### 13. Connectedness-independent multi-scale sliding-window woodblock matcher (`window-scan`, v0.5.0+; mirror, register weights & sheets in v0.6.0+)

Multi-part archaic Chinese glyphs often have detached radicals (e.g., upper roof + middle arch + lower base) that connected-component labeling splits unless dilated—yet aggressive dilation merges glyphs into adjacent two-line *kaishu* glosses. `window-scan` bypasses connected-component fragility completely using a **2D integral image (summed-area table)** for O(1) ink-fill & outer-border rejection, multi-scale sliding windows scored against all queries in a single pass via 245-d Sobel HOG + thinned density, and per-page IoU NMS (~24–60 pages/sec on Apple Silicon).

In **v0.6.0–v0.14.0**, `match-codh`, `match-parts`, `segment-scan`, `window-scan`, and `components` support:
- **Opt-in border-touching shadow rejection (`--drop-border-components`)** *(v0.14.0+ on `match-codh`, `match-parts`, `segment-scan`, `window-scan`, and `components`)*: after binarization (raw or `--dog`), discards 8-connected components touching the image boundary (`x == 0 || y == 0 || x == w-1 || y == h-1`) whenever surviving interior ink remains `>= 15%` of pre-drop total ink—removing dark rim/frame shadows without ever wiping out a full-bleed glyph.
- **Multi-layout part presets (`--parts-preset <strips3|quad|cols2|rows2>`)** *(v0.14.0+ on `match-parts`)*: switches cleanly between 3 horizontal bands (`strips3`, default), 2×2 quadrants (`quad`, ideal for complex multi-column / 2-tier archaic characters), 2 vertical halves (`cols2`, ideal for left-right semantic-phonetic compounds with horizontal sliding alignment), and 2 horizontal halves (`rows2`), with `--drop-worst` safely clamped to `< num_parts`.
- **Ergonomic Stage 3B sub-glyph selection (`--close-radius <R>`, `--keep-box x0,y0,x1,y1`, `--drop`)** *(v0.14.0+ on `components`)*: `--close-radius <R>` heals tiny 1–2px brushstroke grain gaps caused by `--dog` on textured porcelain/stone rubbings before labeling; `--keep-box` (normalized `[0..1]` or pixel coordinates, repeatable) automatically selects all components whose centroid lies inside the box or whose bbox overlaps by `>= 50%`, and can be combined with `--keep` (union) and `--erase`/`--drop` (subtract).
- **Difference-of-Gaussians (DoG) stroke ridge de-pooling (`--dog` / `--ridge`, `--dog-sigma-small 1.2`, `--dog-sigma-large 12.0`)** *(v0.13.0+ on `match-codh`, `match-parts`, `segment-scan`, `window-scan`, and `components`)*: inverts grayscale luminance, computes fast separable Gaussian blurs at `sigma_small` and `sigma_large`, takes the positive ridge response `(blur_small - blur_large).max(0.0)`, and normalizes back to dark-ink-on-white grayscale before thresholding—cleanly separating closely spaced parallel strokes that otherwise fuse into blobs in underglaze porcelain, wet brush, or heavy stone rubbings.
- **Corpus book-frequency filter (`--min-book-freq <N>`)** *(v0.13.0+ on `match-codh` & `match-parts`)*: counts distinct source books/ZIPs per Unicode headword before scoring and drops obscure single-book outliers appearing in fewer than `N` books (e.g., `--min-book-freq 6`).
- **Balanced per-character galleries (`--per-char <K>`) & CJK variant expansion (`--expand-variants`)** *(v0.13.0+ on `match-codh`; `--expand-variants` also on `match-parts`)*: `--per-char <K>` collects up to `K` top-scoring entries per distinct headword ordered by each character's best hit so noisy characters with many variants never monopolize contact-sheet slots; `--expand-variants` expands `--chars` / `--chars-file` across standard orthographic/Kangxi/traditional/simplified Unicode variant groups (`為↔爲↔为`, `雞↔鷄↔鶏↔鸡`, `寶↔寳↔宝`, `德↔悳↔惪`, `鼎↔鼑`, `彝↔彞↔彜`, `作↔乍`, `冉↔冄`, etc.).
- **Single-pass multi-query batching (`--query Q1 --query Q2 ...`)** *(v0.12.0+ on `match-codh` & `match-parts`, matching `segment-scan` & `window-scan`)*: decodes and describes every CODH ZIP entry **once** and scores all queries simultaneously in parallel (delivering 6×–12× wall-time speedup on multi-character inscriptions). Passing a single `--query` preserves the exact single-query JSON schema and `--sheet-out` path; passing 2+ `--query` flags emits a batch JSON report (`results: [{query, query_name, matches, ...}, ...]`) and per-query contact sheets (`<stem>_<query_stem>.png`).
- **Aspect-preserving letterbox normalization (default since v0.8.0; `--preserve-aspect` / `--stretch`) & `--multi-aspect` *(v0.11.0+, `match-codh` & `segment-scan`)***: uniform letterbox normalization on a `64×64` canvas (`pad = 4`, `resize_threshold = 135/255`) with dust-speck connected-component filtering (`remove_dust_specks`) so thick strokes do not collapse narrow counters prior to skeletonization. Pass `--multi-aspect` to evaluate **both** letterbox and stretched normalization per candidate via `max(letterbox, 0.96 * stretch)`—slightly preferring natural aspect ratios while rescuing tall-narrow woodblock entries matched against wider hand-painted queries. Pass `--stretch` for legacy square stretching.
- **Column-safe vertical radical merging (`--merge-vgap <PX>`, default `0`)** *(v0.11.0+, `segment-scan`)*: keeps all original tight connected components at `--dilate-radius 2` while also emitting deduplicated 2-stack (`A + B`) and transitive 3-stack (`A + B + C`) union boxes whenever vertically aligned radicals are separated by a `0..merge_vgap` white gap (e.g. `--merge-vgap 10`) without crossing any horizontal or vertical column divider line.
- **`--angles <LIST>`** *(v0.7.0+, default `"0"`, e.g. `--angles -8,0,8`)*: multi-angle rotation invariance precomputing rotated (and mirrored when combined with `--mirror`) query variants once before scanning, reporting `"angle": <f32>` in JSON and `[+8°]`/`[-8°]` tags in stdout and contact sheets.
- **`--chamfer-weight <f32>`** *(v0.7.0+, upgraded to 4-orientation in v0.8.0; default `0.0`, range `0.0..=1.0`, e.g. `0.45`)*: zero-allocation 4-orientation (`0°, 45°, 90°, 135°`) 2-pass Chamfer (3-4) bidirectional skeleton distance-transform similarity with a symmetric foreground-density-ratio guard (prevents dense blobs from cheating sparse queries) blended as `(1 - w) * hog_density + w * chamfer_sim` (applied strictly in Stage B of `window-scan`).
- **`--dedup-identical` / `--no-dedup` & `--zscore-books`** *(v0.8.0+, `match-codh`)*: automatically deduplicates identical normalized masks (64-bit FNV-1a hash) and identical quantized score tuples across mirror archives and multi-codepoint aliases (recording collapsed entries in `aliases`), and optionally normalizes scores per book via z-score (`--zscore-books`) to neutralize edition/ink-weight score inflation. `--expected` uses a built-in CJK paleographic variant-alias table (`為↔爲`, `舉↔擧`, `寶↔寳↔宝`, `德↔悳`, etc.) and reports both `distinct_char_rank` and `raw_rank`.
- **`--manifest <TSV>`** *(v0.8.0+, `segment-scan`)*: attaches CJK headword labels from a tab-separated manifest (`stem\theadword` or `file\tstem\theadword`) to stdout hits (`page [headword]`) and JSON `SegmentHit.headword`.
- **`--save-mask <PATH>`** *(v0.8.0+, `match-codh` & `segment-scan`)*: saves a side-by-side diagnostic PNG of the preprocessed normalized binary mask and its 1px thinned skeleton.
- **`--mirror`**: dual-orientation scanning against both the original query and its horizontally mirrored (`反書`) variant (precomputed once per query; reports `"mirrored": true/false` on every hit).
- **`--top-weight <f32>` / `--bot-weight <f32>`** (default `1.0` / `1.0`): decoupled upper/lower register spatial weighting on the `7×7` HOG + density grids and balanced register blend for compound glyphs with one modified register.
- **`--sheet-out <PATH>`** (`--sheet-cols` default `8`, `--sheet-limit` default `48`): native zero-dependency contact-sheet PNG output with query in cell 0, padded page crops, blue borders for original matches and red borders + `[M]` tags for mirrored matches (exact `--sheet-out` path for 1 query; `<stem>_<query_name>.<ext>` per query when multiple queries are given).

```bash
# Scan woodblock dictionary pages across multiple window scales with O(1) fill/border gating,
# letterbox aspect preservation, multi-angle rotation, Stage-B Chamfer contour blending,
# dual-orientation mirror scanning, custom register weights, IoU NMS, and native contact sheets
epigraphy-kit window-scan \
  --pages-dir ./woodblock_pages \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --scales 48x56,64x76,84x100 \
  --stride 12 \
  --min-fill 0.08 --max-fill 0.45 \
  --max-border-ink 0.35 \
  --nms-iou 0.35 \
  --max-per-page 3 \
  --crop-box 0.05,0.08,0.95,0.75 \
  --page-from 1 --page-to 200 \
  --mode balanced \
  --preserve-aspect \
  --angles -8,0,8 \
  --chamfer-weight 0.35 \
  --mirror \
  --top-weight 1.0 --bot-weight 0.3 \
  --sheet-out ./window_results/hits.png \
  --sheet-cols 8 --sheet-limit 48 \
  --engine auto \
  --out-dir ./window_results

# Or call the standalone Rust binary directly:
epigraphy-rs window-scan \
  --pages-dir ./woodblock_pages \
  --query crops/glyph_1.png crops/glyph_2.png \
  --scales 48x56,64x76,84x100 \
  --stride 12 \
  --min-fill 0.08 --max-fill 0.45 \
  --max-border-ink 0.35 \
  --nms-iou 0.35 \
  --max-per-page 3 \
  --preserve-aspect \
  --angles -8,0,8 \
  --chamfer-weight 0.35 \
  --mirror \
  --top-weight 1.0 --bot-weight 0.3 \
  --top 50 \
  --json-out window_results.json \
  --sheet-out window_hits.png
```

### 14. Multi-part / sub-component CODH segment matching (`match-parts`, v0.9.0+; `--part-aspect multi` in v0.11.0+; multi-query batching in v0.12.0+; `--parts-preset` in v0.14.0+)

Whole-glyph similarity drops sharply when a scribe or painter heavily stylizes **one** register of a compound archaic character (e.g., simplifying a top crown or altering a middle radical) OR warps top-vs-bottom widths non-uniformly (e.g., a narrower top crown and wider flared base than a woodblock dictionary cut). `epigraphy-rs match-parts` (and Python `epigraphy_kit.match_parts_codh`) decomposes one or more query glyphs (`--query Q1 --query Q2 ...`) via **`--parts-preset <strips3|quad|cols2|rows2>`** (default `strips3` = 3 horizontal bands `"0.0:0.38,0.26:0.64,0.54:1.0"`; `quad` = 2×2 quadrants; `cols2` = left/right halves; `rows2` = top/bottom halves) or custom 2–6 fractional sub-parts (`--parts "y0:y1,..."` or `"x0:y0:x1:y1,..."`), independently tight-crops each part's ink to its own bounding box, normalizes per-part aspect via **`--part-aspect multi`** *(default since v0.11.0: `max(letterbox, 0.97 * stretch)` per part; also supports `letterbox` and `stretch`)*, evaluates sliding alignment offsets (`--slide-tol 0.08`) per part using blended `245-d` Sobel HOG + 4-orientation Chamfer (`--chamfer-weight 0.45`, `--angles -8,0,8`), and aggregates scores via:

- **`--agg mean`** (default): weighted arithmetic mean across all parts (optionally blended with whole-glyph score via `--whole-weight`).
- **`--agg robust`** *(alias `top-k`, `--drop-worst 1`)*: drops the lowest-scoring part(s) and ranks by the best `N - 1` parts—recovering compound characters with one stylized or damaged register.
- **`--agg min`**: strict bottleneck score (`min_p part_score[p]`) requiring every sub-component to match simultaneously.

JSON output includes both overall `matches` (with `part_scores`, `part_shifts`, `mean_score`, `robust_score`, `min_score`, `whole_score`, `z_score`, `aliases`) and independent **`per_part_top`** top-15 donor lists per part (emitting both `"score"` and `"part_score"` uniformly across subcommands) for compositional/hybrid component discovery, plus `--dedup-identical` (default `true`; `--no-dedup` to disable), `--zscore-books`, variant-alias-aware `--expected` rank reporting, and native contact sheets (`--sheet-out`) showing colored part dividers on the query and compact `P1:.72 P2:.65 P3:.78` per-part readouts on every card:

```bash
# Robust (best 3-of-4 quadrants or 2-of-3 strips) multi-part CODH scan handling proportion warp
# with per-part multi-aspect normalization, per-book z-scores, and visual contact sheet
# (pass repeatable --query flags to batch multiple glyphs in a single ZIP pass!)
epigraphy-rs match-parts \
  --query crops/glyph_1.png \
  --query crops/glyph_2.png \
  --zips ./codh/TE*.zip \
  --parts-preset quad \
  --part-aspect multi \
  --agg robust \
  --drop-worst 1 \
  --slide-tol 0.08 \
  --chamfer-weight 0.45 \
  --angles -8,0,8 \
  --zscore-books \
  --top 48 \
  --json-out parts_robust.json \
  --sheet-out parts_robust.png
```

#### Quick CLI JSON Output Schema Reference (`--json-out`)

| Subcommand | Top-Level Hit / Entry Path | Key Fields |
| --- | --- | --- |
| `build-index` | Top-level build summary | `format` (`EPIDX004`), `book_count`, `valid_entries`, `index_bytes`, `index_mb`, `entries_per_sec` |
| `query-index` | Single `--query`: `matches[]`<br>Multi `--query`: `results[i].matches[]` | `mode` (`balanced\|quad\|strip\|ensemble`), `merge_variants`, `char`, `codepoint`, `book_id`, `book_name`, `score`, `coarse_score`, `fgw_score`, `chamfer_score`, `elastic_quad_score`, `consensus_boost`, `hog245_score`, `binarize_mode`, `angle`, `mirrored` |
| `match-codh` | Single `--query`: `matches[]`<br>Multi `--query`: `results[i].matches[]` | `char`, `codepoint`, `book_id`, `book_name`, `score`, `z_score?`, `mirrored`, `angle` |
| `match-parts` | Single `--query`: `matches[]`, `per_part_top[]`<br>Multi `--query`: `results[i].matches[]`, `results[i].per_part_top[]` | `parts_preset`, `parts`, `score`, `part_scores[]`, `mean_score`, `robust_score`, `min_score` |
| `segment-scan` | `results[i].hits[]` | `page`, `headword?`, `x`, `y`, `w`, `h`, `score`, `fill_ratio`, `mirrored`, `angle` |
| `window-scan` | `results[i].hits[]` | `page`, `x`, `y`, `w`, `h`, `scale_w`, `scale_h`, `score`, `fill_ratio`, `border_ink` |
| `components` | `components[]` (+ optional `isolation`) | `components[].bbox` (`[x0,y0,x1,y1]`), `area`, `centroid`, `isolation.kept_ids`, `isolation.keep_box_selected_ids?` |

### Recommended Epigraphic Identification Workflow

When deciphering multi-character archaic inscriptions on ceramic, bronze, stone, woodblock, or seal artifacts against historical paleographic corpora, follow this battle-tested 5-stage workflow:

1. **Stage 1 — Fast Indexed Global Sweep (`build-index` + `query-index` / `segment-scan`):**
   - **Recommended for CODH *Tensho* corpora (v0.16.0+):** Whenever a `.epidx` index is available (or built once via `epigraphy-rs build-index --zips ./codh/TE*.zip --out codh.epidx`), use **`query-index`** as your primary ultra-fast Stage 1 engine (`~148–265 ms/query`, `EPIDX004` dual-aspect Stage 1 + dual-pool union + `TightQuadChamfer` + `U-SG-FGW` + Multi-Book Consensus):
     ```bash
     epigraphy-rs query-index --index codh.epidx \
       --query g1.png --query g2.png \
       --mode balanced --dual-binarize --drop-border-components \
       --min-book-freq 6 --merge-variants \
       --angles -8,0,8 --zscore-books --save-mask mask.png \
       --json-out stage1.json --sheet-out stage1.png
     ```
     (Python equivalent: `build_rust_index` / `query_rust_index(..., mode="balanced", dual_binarize=True, drop_border_components=True, min_book_freq=6, merge_variants=True)`.) `--dual-binarize` scores both standard `RAW` and scale-adaptive `DoG` in a single pass so pooled-ink and clean-ink queries are both handled automatically without stroke hollowing on high-res photos, writes a 2-row 4-panel `RAW` + `DoG` diagnostic mask/skeleton preview when `--save-mask` is passed, and annotates each `--sheet-out` tile with its `[raw]`/`[dog]` mode and short `book_id`. Pass **`--merge-variants`** to unify split orthographic variants (`寶`/`寳`/`宝`, `為`/`爲`/`为`, `作`/`乍`, `舉`/`擧`/`举`, `雞`/`鷄`/`鶏`/`鸡`, `德`/`悳`/`惪`, etc.) across `--min-book-freq`, Multi-Book Consensus, `--max-per-char`/`--per-char`, and `--mode ensemble` grouping while keeping each source book's exact `char`/`codepoint` citation intact. For ad-hoc unindexed ZIP scans without a `.epidx` file, `match-codh --query g1.png ... --multi-aspect --zscore-books` remains available. **Avoid `--mirror` on the first pass** unless mirror-reversal (`反書`) is suspected, as enabling `--mirror` doubles the number of false-positive slots.
   - On unsegmented woodblock dictionary corpora, run a single-pass multi-query `segment-scan --merge-vgap 10 --multi-aspect` with size and fill filters (`--min-width 24 --min-height 28 --max-fill 0.60`) so thick-cut woodblock entries are never accidentally dropped while small printed *kaishu* commentary and solid headword circles are rejected and vertically stacked radicals merge cleanly within columns. **Use `segment-scan` for full-book sweeps**, and reserve `window-scan` for targeted single-page verification or broken-component fallback.
   - **Stage 1B — Mask Inspection & Border-Shadow Cleanup:** Always inspect `--save-mask`. If you ran single-mode `RAW` and closely spaced parallel strokes fused into solid blobs, switch to `--dual-binarize` or `--dog` (scale-adaptive since v0.16.0; tune `--dog-sigma-small` / `--dog-sigma-large` if needed). Keep `--drop-border-components` enabled whenever dark frame/rim shadows touch the crop edge, and `--min-book-freq 6` to suppress obscure single-book outliers.
2. **Stage 2 — Sub-Second Indexed Elastic Part & Ensemble Rescue (`query-index --mode quad|strip|ensemble`, v0.16.0+):**
   - For truncated, chipped, proportion-warped, or complex multi-tier *guwen* characters where one quadrant or horizontal register is damaged or stylized, run sub-second indexed elastic part modes directly on `.epidx`—replacing slow raw-ZIP `match-parts` sweeps:
     ```bash
     # Option A: Dedicated drop-worst-1 elastic quadrant & 3-strip views (~140 ms/query each)
     epigraphy-rs query-index --index codh.epidx --query glyph.png \
       --mode quad --dual-binarize --drop-border-components --min-book-freq 6 \
       --angles -8,0,8 --zscore-books --json-out stage2_quad.json --sheet-out stage2_quad.png
     epigraphy-rs query-index --index codh.epidx --query glyph.png \
       --mode strip --dual-binarize --drop-border-components --min-book-freq 6 \
       --angles -8,0,8 --zscore-books --json-out stage2_strip.json --sheet-out stage2_strip.png

     # Option B: Single-command in-memory tri-view RRF ensemble (fuses balanced + quad + strip!)
     epigraphy-rs query-index --index codh.epidx --query glyph.png \
       --mode ensemble --dual-binarize --drop-border-components --min-book-freq 6 \
       --angles -8,0,8 --zscore-books --json-out stage2_ens.json --sheet-out stage2_ens.png
     ```
   - Reserve raw-ZIP `match-parts` (`--parts-preset cols2|rows2|quad|strips3`, custom `--parts`, and independent `per_part_top` donor tables) for unindexed ZIP scans or when you specifically need per-part donor lists (`per_part_top`) or custom bounding boxes.
3. **Stage 3 — Topological Radical Isolation & Sub-Glyph Matching (`components`):**
   - **Stage 3A — Component Mapping:** For nested, interlocking, or pooled-ink glyphs where horizontal Y-band slicing cuts strokes in half, run `epigraphy-rs components` (`--local-bg` is enabled by default so curved-vessel shadow gradients never merge into foreground ink; add `--dog` when ink pools between tight parallel strokes, `--drop-border-components` to remove dark rim shadows, and `--close-radius 1` or `2` to heal tiny 1–2px brushstroke grain gaps) to map connected components (`--map-out`). Sever accidental brush bridges with `--cut-line` and isolate each radical cleanly with `--keep` / `--keep-box` / `--erase` (`--drop`)—preserving original grayscale/RGB ink pixels while filling erased regions with the smooth local background.
   - **Stage 3B — Topological Sub-Glyph Matching:** For complex multi-tier archaic forms (*guwen* 古文 / *qizi* 奇字) that still resist full-glyph matching after `--dog`, isolate a distinctive **interior or lower sub-glyph** in one command using `--keep-box` (normalized `0..1` or pixel coordinates, optionally combined with `--keep` / `--drop`), e.g.:
     ```bash
     epigraphy-rs components --image glyph.png --dog --drop-border-components \
       --close-radius 1 --keep-box 0.15,0.50,0.85,1.00 --iso-out sub.png
     ```
     and query that isolated sub-glyph alone against CODH (`match-codh --query sub.png --min-book-freq 5`) to uncover its phonetic or radical family, then inspect full characters belonging to that family.

   #### Quick Paleographic Radical Confusion Guide (Archaic & Seal Scripts)

   | Visual Motif in Archaic / Seal Script | Commonly Confused Standard Radicals / Characters |
   | --- | --- |
   | 3–4 horizontal bars across a vertical spine | `隹` (short-tailed bird), `王`, `玉`, `主`, `生`, `羊`, `牛`, `丰` |
   | Stacked double-oval / figure-`8` coil | `幺`, `糸`, `系`, `玄` as well as `呂`, `官` |
   | Curved upper crest / hand + 4 lower legs | `為` / `爲` (hand leading elephant), `馬`, `鳥`, `魚`, `鹿`, `虎` |
   | Angular stepped hook / single-radical bronze form | Bronze `乍` vs. later `作` |
   | Roof enclosing jade + jar + cowrie (`宀 + 玉 + 缶 + 貝`) | `寶` (`寳` / `宝`) |
   | Open dish / flowing strokes vs. pendent frame | `皿` / `水` vs. `冄` / `冉` |

4. **Stage 4 — Balanced Multi-Variant Candidate Verification (DO NOT SKIP!):**
   - **Never accept or reject a candidate character from a single `--max-per-char 1` thumbnail**, and do not let one noisy candidate with dozens of variants crowd out the rest of your shortlist.
   - Always generate a **balanced character-grouped multi-variant gallery** with **`--per-char <K> --expand-variants --no-dedup`** (or keep `--chars` to 1–4 characters per call) so every shortlisted character gets equal slots and Unicode traditional/variant splits (`為` vs. `爲`, `寶` vs. `宝`, `雞` vs. `鷄`/`鶏`, etc.) are never missed. When an `.epidx` index exists, run sub-second `query-index` directly (add `--merge-variants` to group orthographic variants together under one slot quota while keeping exact source-book citations):
     ```bash
     # Recommended (sub-second when corpus.epidx exists):
     epigraphy-rs query-index --index corpus.epidx --query glyph.png \
       --chars "<SHORTLIST>" --expand-variants --per-char 6 --no-dedup \
       --dual-binarize --sheet-out verify_variants.png

     # Index-free raw-ZIP fallback:
     epigraphy-rs match-codh --zips ./codh/TE*.zip --query glyph.png \
       --chars "<SHORTLIST>" --expand-variants --per-char 6 --no-dedup \
       --multi-aspect --sheet-out verify_variants.png
     ```
     so **all** historical forms (`古文`, `古老子`, `金文`, `籀文`, `小篆`) are inspected visually side-by-side against the query glyph.
5. **Stage 5 — Phrase, Catalogue & Companion-Variant Cross-Check:**
   - For formulaic multi-character bronze or classical inscriptions (e.g., `[X]作寶鼎`, `[X]作寶彝`, `[X]作尊簋`, `[X]作旅簠`), **never** lock an ambiguous personal or clan name solely on isolated single-glyph similarity. Always verify:
     - **(a) Complete phrase attestation** in standard bronze catalogues (*Yin Zhou Jinwen Jicheng* 殷周金文集成, *Xuanhe Bogu Tu* 宣和博古圖, *Lidai Zhongding Yiqi Kuanshi Fatie* 歷代鐘鼎彝器款識法帖, *Jiguzhai* 積古齋); and
     - **(b) Companion-glyph variant agreement**: check that distinctive graphic variants on accompanying characters (such as unusual ear, lid, finial, or top-stroke forms on `鼎`, `彝`, `簋`, or `寶`) agree stroke-for-stroke with the catalogued rubbing or woodblock of that exact vessel.
   - **Zero-Hit Red Flag & Wildcard Catalogue Enumeration:** When a visually matched reading of a short formulaic bronze inscription (`[X]作寶鼎`, `[X]作寶彝`, `[X]作尊簋`, `[X]作旅簠`, etc.) returns **zero** attested vessels in standard bronze catalogues (*Xuanhe Bogu Tu*, *Lidai Zhongding Yiqi Kuanshi Fatie*, *Jiguzhai*, *Yin Zhou Jinwen Jicheng*), **treat zero hits as a red flag against locking `X`—do NOT assume the inscription was invented by a later copyist.** Archaic bronze clan and personal names frequently resemble unrelated standard seal headwords in isolation (a classic paleographic trap in Song–Qing woodblock catalogues). Instead:
     1. Run a **wildcard phrase enumeration** on the attested formula tail (e.g., querying `"作寶鼎"` alongside `"宣和博古圖"`, `"歷代鐘鼎彝器款識"`, `"薛尚功"`, or `"殷周金文集成"`) to enumerate **all** catalogued 3–5 character `[?]作寶鼎` vessels;
     2. Prioritize catalogued vessels whose **distinctive companion-glyph variants** (e.g., atypical finials, ear shapes, or stroke forms on accompanying characters like `鼎`, `寶`, or `彝`) match your query; and
     3. Visually verify the catalogued woodblock or rubbing of the candidate vessel against **all** characters of your inscription before locking `[X]`.
   - When multiple characters in an inscription lock to the **same primary dictionary or rhyme section** (e.g., *Liushu Tong* 六書通 level-tone vs. oblique-tone volumes, or *Zhuanzihui* 篆字彙), run a targeted `segment-scan --dog --merge-vgap 10 --max-fill 0.60` sweep over that specific dictionary's relevant pages.
   - For paired vertical columns or poetic/couplet inscriptions, cross-check tonal polarity (`平`/`仄`), shared radical or semantic themes across positions, and recurring source dictionary editions.

### 15. Topological ink-component inspection & Voronoi isolation (`components`, v0.10.0+; `--local-bg` default in v0.12.0+)

When archaic seal or bronze characters contain **nested or interlocking radicals** (e.g., an inner radical tucked inside an outer arch or surround), simple horizontal Y-band slicing chops connected strokes in half. `epigraphy-rs components` (and Python `epigraphy_kit.extract_components` / `epigraphy_kit.isolate_components`) uses **two-pass local Gaussian/box background subtraction (`--local-bg`, enabled by default since v0.12.0)** so illumination and shadow gradients on curved ceramic or metal vessels never merge into foreground ink components (pass `--global-threshold` for legacy global auto-Otsu or `--threshold <0-255>` for a manual cutoff). It supports optional vermilion `--color-ink`, repeatable `--cut-line` bridge cuts (`h:475:0:760` or `v:600:0:400`), color-coded component maps with `C1`, `C2`, ... badges (`--map-out`), and **Voronoi halo-preserving surgical isolation** (`--keep` or `--erase`) using exact linear-time 2D Euclidean distance transforms—replacing only pixels closer to erased components within `--halo-radius` with the smooth local RGB background surface (or border-median RGB in global mode) while leaving 100% of the kept component's natural grayscale/color ink and soft stroke edges untouched:

```bash
# 1. Inspect connected components, render C1/C2/... color map + JSON metadata
epigraphy-rs components \
  --image crops/compound_glyph.png \
  --min-area 20 \
  --cut-line h:475:0:760 \
  --map-out comp_map.png \
  --json-out comp_info.json

# 2. Surgically isolate component(s) C2 and C5 with Voronoi halo preservation
epigraphy-rs components \
  --image crops/compound_glyph.png \
  --cut-line h:475:0:760 \
  --keep 2,5 \
  --halo-radius 45 \
  --pad 40 \
  --iso-out isolated_radical.png \
  --json-out isolated_radical.json

# Or erase a single interfering component (e.g. C3) while keeping everything else
epigraphy-rs components \
  --image crops/compound_glyph.png \
  --erase 3 \
  --iso-out without_c3.png

# 3. Ergonomic Stage 3B isolation: drop border shadows, heal 1–2px grain gaps, and select by box
epigraphy-rs components \
  --image crops/compound_glyph.png \
  --dog \
  --drop-border-components \
  --close-radius 1 \
  --keep-box 0.15,0.50,0.85,1.00 \
  --drop 4 \
  --iso-out lower_subglyph.png
```

### 16. Offline Rust vs. Python synthetic benchmark (`rust-bench`)

```bash
epigraphy-kit rust-bench --n 5000 --compare-python --json-out bench.json
```

---

## Python API Example

```python
from epigraphy_kit import (
    CodhIndex,
    IdsIndex,
    OverlayConfig,
    ScanConfig,
    WikimediaCommonsClient,
    build_codh_sheet,
    compute_ink_darkness_map,
    detect_horizontal_bars,
    measure_loop_openness,
    rank_overlay_folder,
    scan_woodblock_cooccurrence,
    score_stroke_continuity,
)

# 1. Build a structurally constrained candidate pool from cjkvi-ids
ids = IdsIndex.load_or_download("~/.cache/epigraphy-kit/ids.txt")
pool = ids.search_chars(operators="⿱", top="宀", bottom="田", recursive=True, blocks=["BMP"])

# 2. Stream CODH Tensho ZIP archives directly & run skeleton-normalized 8-orientation matching
codh = CodhIndex.from_zips(["codh/TE00001.zip", "codh/TE00005.zip"], char_pool=pool, workers=4)
matches, exp_rank, qskel = codh.match_with_calibration("crops/query.png", top_k=24)
build_codh_sheet("query", "crops/query.png", matches, "out/codh_query.png", query_skeleton=qskel)

# 3. Native-pixel ink forensics: loop openness, maximin continuity, and stem crossbars
darkness = compute_ink_darkness_map("crops/query.png")
loop_check = measure_loop_openness(darkness, (24, 18, 36, 30), reference_rois=[(52, 54, 64, 66)])
continuity = score_stroke_continuity(darkness, (20, 22), (48, 22))
stem_bars = detect_horizontal_bars(darkness, stem_roi=(16, 8, 64, 76))

# 4. Shoulder-split red-on-cyan stroke overlay & 3-band cosine ranking
ov_hits = rank_overlay_folder(
    "crops/query.png",
    "woodblock_plates/",
    config=OverlayConfig(split_ratio=0.45, rank_by="band_mean"),
)

# 5. Inspect Wikimedia Commons categories/volumes & fetch a single 2400px HD woodblock page
#    Methods: list_category_volumes(category, pdf_only=True, limit=50, include_metadata=False),
#             get_volume_info(file_title) -> WikimediaVolume(title, page_count, width, height, ...),
#             fetch_page(file_title, page, output_path, width=2400, overwrite=False)
wiki = WikimediaCommonsClient()
vols = wiki.list_category_volumes("Zhuanshu_dictionaries", pdf_only=True, limit=20)
info = wiki.get_volume_info("File:NLC416-12jh007124-40905 篆字彙.pdf")
plate = wiki.fetch_page(info.title, page=12, output_path="plates/p12.jpg", width=2400)

# 6. Multi-glyph page co-occurrence scan across a woodblock rubbing compendium
cfg = ScanConfig(heights=(30, 42, 54), max_ink_mass_ratio=2.2, workers=4)
hits, cooc_pages = scan_woodblock_cooccurrence(
    query_paths={"g1": "crops/g1.png", "g2": "crops/g2.png"},
    page_paths=["pages/p-025.png", "pages/p-026.png"],
    config=cfg,
)
print(cooc_pages[0].page, cooc_pages[0].total_score)
```

---

## Architecture

```text
rust/                                   # High-performance Rust compute engine (`epigraphy-rs` / `epigraphy_core`)
├── Cargo.toml                          # Zero-bloat Rust 1.78+ manifest (rayon, flate2, image, zip, clap, serde)
├── src/
│   ├── epidx.rs                        # `EPIDX004` dual-aspect deflate-compressed edge index (`build-index` & `query-index --mode balanced|quad|strip|ensemble`)
│   ├── topo.rs                         # 4-bit quantized tight-stretched 5-shift HOG245, letterbox TopoPyramid, 72-d TopoInvariants & 5×3×3 Quad/Strip
│   ├── fgw.rs                          # 24-node 4-bit StrokeGraph & complexity-guarded dual-aspect Unbalanced FGW (`U-SG-FGW`) OT solver
│   ├── rerank.rs                       # Cross-Edition Multi-Book Consensus + opt-in alpha-QE & k-Reciprocal Jaccard
│   ├── preprocess.rs                   # min(R,G,B) vermilion ink, scale-adaptive DoG de-pooling, border-drop, Zhang-Suen & Guo-Hall thinning
│   ├── descriptor.rs                   # 4-orientation Sobel HOG + thinned density 5×7×7 (245-d) + mirror + row-weighted scoring
│   ├── codh.rs                         # Parallel rayon CODH Tensho ZIP scanner, blob/sliver filter, mirror/weights & contact sheets
│   ├── components.rs                   # Topological 8-connected ink-component inspection, bridge cuts, exact 2D EDT & Voronoi isolation
│   ├── ink_trace.rs                    # Native-pixel ink darkness, 5-band contour PNG, Dijkstra maximin continuity, loop & crossbar forensics
│   ├── parts.rs                        # Multi-part / sub-component CODH segment matching with sliding alignment & robust aggregation
│   ├── segment.rs                      # Run-length grid-line removal, dilation, 8-connected components & batch 4-orient matching
│   ├── sheet.rs                        # Dependency-free 5×7 ASCII bitmap contact-sheet PNG renderer (CODH, segment-scan, window-scan)
│   ├── window_scan.rs                  # 2D integral-image multi-scale sliding-window matcher, O(1) fill/border gating & IoU NMS
│   └── main.rs                         # `epigraphy-rs` CLI (build-index, query-index, match-codh, match-parts, components, trace-ink, segment-scan, window-scan, bench)
└── tests/cli_integration.rs            # End-to-end offline Rust CLI integration tests

src/epigraphy_kit/
├── rust_bridge.py    # Auto-discovers `epigraphy-rs` (PATH / EPIGRAPHY_RS_BIN / rust/target/release) with pure-Python fallback
├── preprocess.py     # Illumination-compensated artifact & page ink extraction, square normalization, framed woodblock segmentation
├── features.py       # 5-channel ink + Sobel gradient maps, ZNCC template builder, multi-scale glyph descriptors
├── woodblock_scan.py # Multiprocessing FFT ZNCC scanner, lower/upper ink-mass gating, multi-glyph page co-occurrence, NMS, calibration
├── skeleton_match.py # min(R,G,B) red-seal binarizer, aspect-stretched skeletonization, distance-field + 8-orient HOG, split-register part matcher
├── codh_match.py     # ROIS-DS CODH Tensho TE*.zip streaming indexer, U+XXXX parser, full & pool-filtered matching
├── ids_search.py     # cjkvi-ids ids.txt AST parser & structural decomposition searcher (operators, slots, recursion, Unicode blocks)
├── ink_trace.py      # Native-pixel ink darkness maps, 5-band false-color contours, loop openness, maximin continuity, stem-bar detector
├── overlay_compare.py # Shoulder-split red-on-cyan thinned-stroke overlays, mask-box component ablation, 3-band cosine ranker
├── wikimedia_pdf.py  # Wikimedia Commons MediaWiki API single-page HD woodblock plate fetcher (iiurlparam=pageN-Wpx)
├── font_match.py     # TrueType/OpenType (.ttf/.otf) CJK font indexer & vectorized shift-tolerant matcher
├── corpus_fetch.py   # Polite, disk-cached archaic corpus client (zi.tools) & glyph matcher
├── sheets.py         # Visual contact sheets (woodblock column context, CODH skeleton, 3-band split-register, calibration, font, corpus)
└── cli.py            # `epigraphy-kit` command-line interface (with `--engine auto|rust|python`)

training/                               # Open-source `tinygrad 0.14+` EpiNet training, export & hybrid evaluation pipeline
├── README.md                           # End-to-end Colab GPU training, int8 export, and pure-Rust deployment guide
├── pack_codh_dataset.py                # Zero-leakage CODH Tensho + CJKVI IDS bit-packed dataset builder
├── epinet_models.py                    # RepVGG-Tiny, ConvNeXtV2-Micro, ResNet-Tiny+CoordAtt, StarNet-S050, BNNeck & losses
├── epinet_data.py                      # Pure-NumPy Cross-Book PK sampler & 3-tier PhysDeg augmentation pipeline
├── train_epinet.py                     # @TinyJit CUDA training + Polyak EMA + held-out EpiBench evaluation driver
├── export_epinet.py                    # Pure-NumPy RepVGG branch folding & per-channel int8 safetensors exporter
├── epinet_eval.py                      # Headword-deduplicated retrieval metrics, int8 gallery quant, CSLS, TTA & alpha-QE
└── eval_hybrid_fusion.py               # Standalone, MRL 64+64 ensemble, Gallery DBA & Hybrid EPIDX004+EpiNet evaluator
```

---

## Documentation

- **`v0.18.0` Model-Free vs. Tiny Neural vs. Hybrid Benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **`EpiNet` (`tinygrad`) Training & `int8` Export Guide:** [training/README.md](training/README.md)
- **Practical Workflow & Tuning Guide:** [docs/guide.md](docs/guide.md) | [中文指南 (docs/guide.zh-CN.md)](docs/guide.zh-CN.md)
- **Algorithms & Architecture:** [docs/architecture.md](docs/architecture.md) | [算法与架构说明 (docs/architecture.zh-CN.md)](docs/architecture.zh-CN.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) | [贡献指南 (CONTRIBUTING.zh-CN.md)](CONTRIBUTING.zh-CN.md)

---

## Development & Testing

All tests run 100% offline using purely synthetic generated artifact images, synthetic vermilion red & black seal glyphs inside in-memory ZIP archives, synthetic multi-glyph woodblock pages, synthetic `ids.txt` decompositions, mock HTTP openers, and a dynamically constructed minimal TrueType font via `fontTools`:

```bash
# Python test suite (66 tests, 100% offline)
uv run --extra dev pytest -v

# Rust unit & CLI integration test suite (104 tests, 100% offline)
cd rust && cargo test --release
```

---

## Ethical Use & Citations for Historical Archives

- **Respect public digitization projects and APIs:** When querying public paleographic resources such as [Wikimedia Commons](https://commons.wikimedia.org/), [zi.tools](https://zi.tools), [ROIS-DS CODH](https://codh.rois.ac.jp/), or [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids), keep `--workers` modest (default `4` or lower), maintain a polite `--delay`, send a descriptive `--user-agent`, and preserve your local cache files across runs.
- **Cite your primary sources:** When publishing epigraphic identifications aided by `epigraphy-kit`, cite the underlying woodblock edition, museum/archive scan (e.g., ROIS-DS CODH *Tensho* Dataset, Harvard-Yenching Library, National Library of China, Internet Archive, CTEXT), font author, or paleographic database—and always verify algorithmic top-K candidates visually against the original column glosses and philological scholarship.

## License

[`MITNC-1.0`](LICENSE) (`LicenseRef-MITNC-1.0` — MIT + NO CLAUDE source-available license; see [LICENSE](LICENSE)).

> **Third-party dataset & data notices:** Public-domain/open upstream datasets referenced or used in benchmarks and training retain their original licenses and attributions, including the ROIS-DS Center for Open Data in the Humanities (CODH) *Tensho* Dataset (`CC BY-SA 4.0`) and CJKVI IDS data.
