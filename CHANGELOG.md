# Changelog

All notable changes to `epigraphy-kit` are documented in this file.

## [0.20.1] - 2026-12-21

### Added & Improved
- **Pure-Rust `EpiFourierIDSLoop` (`1.41 MB int8`, `n_loops=3`, zero Python / zero ONNX / zero FFT libs):**
  - Ported `EpiFourierIDSLoop` directly into `rust/src/epinet.rs` (`EpiNetArch::FourierIdsLoop = 3`, auto-detected in `EpiNetModel::from_tensors`, plus `build_6ch_geometric_input`, `embed_6ch`, and `embed_6ch_with_loops`).
  - All 3 shipped models (`RepVGG-Tiny` `1.50 MB` + `ConvNeXtV2-Micro` `1.87 MB` + `EpiFourierIDSLoop` `1.41 MB` = **`4.78 MB` total `int8`**) now run 100% offline in pure Rust with zero new Cargo dependencies.
  - **Parity & Latency:** `cos = 0.9999959` (`max_err = 0.0007174`) vs. `tinygrad` on dequantized `models/epinet_fourier_ids_loop_int8.safetensors`; single-thread `--release` CPU latency **`25.39 ms/glyph`** (`T=3`) / **`15.26 ms/glyph`** (`T=1`).
  - **Prebuilt 50-Book `EPIN0001` Sidecar (`dxl01/epinet`):** Added `indexes/gallery_50books_fourier_ids_loop.epin` (`133,879` deduplicated glyphs, `18.48 MB`, `arch_id=3`, `source_hash=0x58b1ddc161008dde`), entry-for-entry aligned with the existing `v2` sidecars (`indices_are_aligned == true`, real-glyph Colab-CUDA vs. pure-Rust `min_cos = 0.999958`).
  - Updated `README.md`, `README.zh-CN.md`, and `docs/assets/epinet_v020_architecture.gif` to reflect full pure-Rust support.

## [0.20.0] - 2026-12-21

### Added & Improved
- **`EpiFourierIDSLoop` (`1.37M` params, `n_loops=3`, `int8` ~`1.4 MB`) & Diverse 3-Model Ensemble (`CB600 geo_tta: 65.00% R@1 / 0.7369 MRR`, `+2.50 pp`, `p = 0.0048`):**
  - Exported the new non-CNN architectural family **`EpiFourierIDSLoop`** (`models/epinet_fourier_ids_loop_int8.safetensors`, trained on CODH-only `132K` with `in_ch=6` and `n_loops=3` test-time looping) alongside `RepVGG-Tiny` and `ConvNeXtV2-Micro`.
  - **Controlled 5-epoch tournament (`in_ch=6`, `Val-A` held out):** **`EpiFourierIDS` (`1.38M`)** jumped ~3× over its parents (`Val-A R@1 = 21.90% / MRR = 0.3047`, `CB600 CSLS+EB = 22.67%` vs. `8.50%` `fourier` and `7.17%` `ids_comp`).
  - **Test-time looping gain (`EpiFourierIDSLoop`):** `T=1 → T=3` lifts `PD300` by **`+3.00 pp R@1` (`18.33% → 21.33%`, `+0.0357 MRR`)** and `CB600` by **`+0.66 pp R@1` (`51.67% → 52.33%`, `+0.0240 MRR`)**.
  - **Strictly zero-leakage 3-model ensemble (`12,895` common headwords, `LOBO CV` across `TE00002/04/05`, `10,000`-resample bootstrap CI & permutation `p`-value):**
    - **`CB600 geo_tta` (`v6_ep25_T3`, `w6=0.35` unanimous on all 3 LOBO folds):** **`65.00% R@1`** (`+2.50 pp` vs. `v2` 2-model `62.50%`, 95% CI `[+1.00, +4.17]`, **`p = 0.0048`**) | **`0.7369 MRR`** (`+0.0128`, 95% CI `[+0.0038, +0.0220]`, **`p = 0.0053`**).
    - **`CB600 raw` (no TTA):** **`63.50% R@1 / 0.7296 MRR`** (`+1.00 pp` vs. `v2` 2-model `62.50% / 0.7246`).
    - **`PD300` (honest caveat):** `v6_ep25_T3` was trained on CODH-only `132K` (not yet multi-era), so `PD300` stays flat/slightly below `v2` 2-model (`36.67%` vs `38.00%` raw, `p = 0.2142` n.s.; `37.33%` vs `37.33%` `geo_tta` with `v6_ep10_T4`, `p = 0.8857`).
- **Retrieval, Reranking, Quantization & Pure-Rust `v3` Upgrades (`training/epinet_eval.py`, `eval_hybrid_fusion.py`, `rerank_pairwise.py`, `rust/src/epinet.rs`, `rust/src/epidx.rs`):**
  - Unified Python Empirical-Bayes multi-book consensus (`apply_multibook_consensus_fair`) with Rust `rust/src/rerank.rs`, added `max` / `logsumexp` / `prototype_blend` pooling, similarity-ratio gated α-QE, mutual-kNN PPR diffusion, robust/trimmed z-score & margin-gated hybrid fusion with LOBO CV, and Hadamard int8 / affine uint8 quantization.
  - Upgraded pure-Rust `NeuralSearchContext` with cached `4096`-anchor random CSLS hubness, zero-bias `i8` norm compensation, opt-in geometric TTA, `O(1)` exemplar lookup, and small-book shrinkage in `zscore_by_book`.
  - **Zero-retraining `v2` retrieval ablations (`133,879` glyphs / 50 books):** `CB600` weighted ensemble LOBO (`w_cnx=0.60`, CSLS+FairEB) reached **`63.83% R@1 / 0.7334 MRR`**; `PD300` `Ens_dilate1 + CSLS(4096) + FairEB + PPR` reached **`39.33% R@1 / 0.4645 MRR`** (with failure-mode breakdown identifying the thin/low-ink stroke cliff: `+17.1 pp` CB600 / `+36.6 pp` PD300).

## [0.19.0] - 2026-12-20

### Added & Improved
- **`EpiNet v2` Multi-Era Ancient Chinese Epigraphy Encoders (`1.50 MB` `RepVGG-Tiny` & `1.87 MB` `ConvNeXtV2-Micro`, `tinygrad 0.14+`):**
  - Expanded training from seal-only woodblocks to a **100% permissive 257,967-glyph Multi-Era Ancient Chinese Corpus** (`training/build_multiera_corpus.py`, zero leakage against held-out test books `TE00002`/`TE00004`/`TE00005`):
    - `133,879` deduplicated base woodblock seal glyphs (46 books) + `13,390` additional CODH volumes (`TE00015`/`16`/`18`)
    - `80,085` CC0/CC-BY ancient Chinese script SVGs from `zhouyongh/hanzi-glyphs` spanning **Oracle Bone (甲骨文, `12,384`)**, **Bronze Script (金文, `10,660`)**, **Archaic Guwen (古文, `19,365`)**, **Warring States Chu Script (楚簡, `11,187`)**, **Clerical (隸書, `12,339`)**, **Small Seal (小篆, `10,610`)**, and **Qin Slips (秦簡, `3,540`)**
    - `30,613` Apache-2.0 excavated **Warring States Chu Bamboo & Silk Slip (`CHUBS`)** crops
  - Added **Unicode `Unihan_Variants` + curated paleographic variant canonicalization** (`6,822` variant clusters, `16,903` canonical classes, `1,018` CJKVI IDS components) so cross-era orthographic variants (e.g., `舉/擧/㦛`, `寶/寳/宝`, `為/爲/为`) share unified class prototypes during metric learning.
  - Upgraded `training/epinet_data.py` with **curved-vessel barrel/perspective warps** and **horizontal glaze/ink skip-band dropout**, simulating painted porcelain and cast bronze vessel surfaces.
  - Replaced shipped `models/epinet_repvgg_tiny_int8.safetensors` (`1.50 MB`, exact `1.000000` FP32 fold / `0.99974` int8 cosine parity) and `models/epinet_convnextv2_micro_int8.safetensors` (`1.87 MB`) with `v2` weights — **zero model size or latency increase**!
- **Verified `v0.19.0` (`EpiNet v2`) Gains on Strictly Held-Out `EpiBench` (Exact Same `133,879` Disjoint Base Gallery, $p = 0.0001$):**
  - **`EpiBench-CrossBook-600` (`n=600`):**
    - `RepVGG-Tiny v2` (`1.50 MB int8`): `56.83% → 59.17% R@1` raw (`+2.34 pp`), **`61.83% R@1 / 0.7081 MRR`** with TTA+CSLS+EB (`+3.66 pp` over v1!).
    - `ConvNeXtV2-Micro v2` (`1.87 MB int8`): `58.17% → 59.83% R@1` raw (`0.7063 MRR`), **`61.00% R@1 / 90.17% R@20 / 0.7145 MRR`** with TTA+CSLS+EB (beating v1's entire 2-model ensemble solo!).
    - **`Full 2-Model Ensemble v2 (TTA+CSLS+EB)`:** **`62.67% R@1 / 85.00% R@5 / 91.50% R@20 / 0.7257 MRR`** (`+22.67 pp` over `EPIDX004`, `+2.83 pp` R@5 & `+2.17 pp` R@20 over v1!).
    - **`Ultimate Hybrid v2 + EPIDX004 (z=0.80)`:** **`63.33% R@1 / 83.83% R@5 / 91.00% R@20 / 0.7254 MRR`** (`+23.33 pp` over `EPIDX004`, $p = 0.0001$).
  - **`EpiBench-PhysDeg-300` (`n=300`):**
    - `RepVGG-Tiny v2` (`1.50 MB int8`): `30.67% → 36.00% R@1` raw (`+5.33 pp`), **`38.33% R@1 / 0.4528 MRR`** with TTA+CSLS+EB (**`+7.66 pp`** over v1!).
    - `ConvNeXtV2-Micro v2` (`1.87 MB int8`): `31.00% → 34.00% R@1` raw, **`36.67% R@1 / 0.4432 MRR`** with TTA+CSLS+EB (`+5.67 pp` over v1!).
    - **`Full 2-Model Ensemble v2` & `Hybrid v2 + EPIDX004`:** **`39.33% R@1 / 56.33% R@5 / 65.67% R@20 / 0.4723 MRR`** (**`+6.00 pp R@1` & `+0.0556 MRR` over v1**, **`3.47×` `EPIDX004`**, $p = 0.0001$).
- **Hugging Face Prebuilt Multi-Era Indexes & Live In-Browser Space:**
  - Published `v2` weights + prebuilt `134k` woodblock and **`258k` Multi-Era (Oracle Bone + Bronze + Chu Bamboo + Guwen + Qin + Seal + Clerical)** `EPIN0001` indexes on [`dxl01/epinet`](https://huggingface.co/dxl01/epinet) and updated the zero-backend pure-browser Space [`dxl01/epigraphy-kit`](https://huggingface.co/spaces/dxl01/epigraphy-kit) with a live gallery switcher.

## [0.18.0] - 2026-12-20

### Added & Improved
- **Open-Source `EpiNet` Tiny Neural Training, Export & Hybrid Evaluation Pipeline (`training/`, `tinygrad 0.14+`):**
  - Added reproducible, zero-PyTorch / zero-ONNX training code under [`training/`](training/README.md):
    - `training/epinet_models.py`: `< 1.9M`-parameter stride-1 glyph encoders (**`RepVGG-Tiny`**, **`ConvNeXtV2-Micro (GRN)`**, **`ResNet-Tiny + CoordAtt`**, **`StarNet-S050`**), GPU-native 4-channel geometric input (`[Mask, SoftSkel, L_inf-SDF, BoundaryDecay]`), Quadrant `Avg+Max` `BNNeck1d` (`128-d` Matryoshka `64/128-d`), Sub-Center CosFace (`K=2`) with dynamic long-tail margins, Cross-Book PK SupCon with `image_group_id` alias masking, and CJKVI IDS multi-label ASL + 12-class IDC layout auxiliary heads.
    - `training/epinet_data.py`: Pure-NumPy multi-threaded Cross-Book PK sampler + 3-tier physical degradation pipeline (25% mild / 45% medium / 30% heavy: mask-only anisotropic ink bleed/erosion, multi-octave dry-stamp dropout, seal-frame border bleed, CutOut chips, and dust speckles).
    - `training/pack_codh_dataset.py`: Parameterized zero-leakage CODH *Tensho* packer (`--manifest`, `--cjkvi-ids`, `--out-dir`, `--workers`) with deduplicated `133,845`-glyph training/gallery corpus, whole-family `Val-A` split, and CJKVI IDS bit matrices.
    - `training/train_epinet.py`: End-to-end `@TinyJit` CUDA training + Polyak EMA + held-out `EpiBench` evaluation driver.
    - `training/export_epinet.py`: Pure-NumPy edge exporter supporting both **exact RepVGG branch folding** (`3×3 + 1×1 + Identity → Conv3x3`, `1.50 MB int8`) and **generic per-output-channel `int8` quantization** (`ConvNeXtV2-Micro`, `1.87 MB int8`).
    - `training/eval_hybrid_fusion.py` & `training/epinet_eval.py`: Apples-to-apples EpiBench evaluator with `int8` gallery quantization (`~17.1 MB`), CSLS hubness removal, Empirical-Bayes multi-book consensus, MRL `64+64=128d` diversity ensembling, z-score / RRF hybrid fusion with `EPIDX004`, and paired bootstrap 95% CIs + sign-flip permutation tests.
  - Added fast offline unit test suite [`tests/test_epinet_training.py`](tests/test_epinet_training.py) verifying `safetensors` I/O, exact RepVGG folding (`max_abs_diff < 1e-5`), per-channel `int8` roundtrip for both RepVGG and ConvNeXtV2, retrieval/fusion metrics, and 3-tier PhysDeg augmentation without requiring `tinygrad` or GPUs.
- **Verified `v0.18.0` Model-Free vs. Tiny Neural vs. Hybrid `EpiBench` Results (`docs/BENCHMARKS.md`):**
  - Strictly held-out **`EpiBench-CrossBook-600`** (`600` unseen queries across `TE00002`/`TE00004`/`TE00005` × `133,845` deduplicated gallery, paired against `EPIDX004 v0.17.1` `40.00% R@1 / 0.4930 MRR`):
    - **`RepVGG-Tiny` (`1.50 MB int8`, All-9):** `56.83% R@1 / 0.6722 MRR` raw `int8` (`+16.83 pp R@1`, $p = 0.0001$), `58.17% R@1 / 0.6800 MRR` with TTA+CSLS+EB, and **`58.33% R@1 / 0.6826 MRR`** fused with `EPIDX004` (`z=0.72`).
    - **`ConvNeXtV2-Micro` (`1.87 MB int8`, All-9):** `58.17% R@1 / 0.6831 MRR` raw `int8` (`+18.17 pp R@1`, $p = 0.0001$), `59.00% R@1 / 0.6881 MRR` with TTA+CSLS+EB, and **`60.00% R@1 / 0.6983 MRR`** fused with `EPIDX004` (`z=0.72`).
    - **2-Model `MRL 64+64=128d` Ensemble (`17.1 MB` gallery):** **`60.67% R@1 / 82.17% R@5 / 89.00% R@20 / 0.7044 MRR`** (`+20.67 pp R@1`, $p = 0.0001$).
    - **Full 2-Model Ensemble (`Clean` + `CSLS+EB`) & Ultimate Hybrid (`+ EPIDX004`, `z=0.80`):** **`61.83% R@1 / 82.17% R@5 / 89.33% R@20 / 0.7083 MRR`** (`+21.83 pp R@1`, 95% CI `[+17.83, +26.00]`, $p = 0.0001$) and **`61.50% R@1 / 86.17% R@10 / 89.17% R@20 / 0.7090 MRR`** (`+0.2160 MRR`, `285W/34L`, $p = 0.0001$).
  - Strictly held-out **`EpiBench-PhysDeg-300`** (`300` degraded queries × `133,845` gallery, paired against `EPIDX004 v0.17.1` `11.33% R@1 / 0.1761 MRR`):
    - **`RepVGG-Tiny` (`1.50 MB int8`, All-9):** **`30.67% R@1 / 0.3784 MRR`** (`int8`, `2.7×` baseline R@1, $p = 0.0001$).
    - **`ConvNeXtV2-Micro` (`1.87 MB int8`, All-9):** **`31.00% R@1 / 0.3845 MRR`** (`int8`), rising to **`32.00% R@1 / 0.3958 MRR`** fused with `EPIDX004`.
    - **Full 2-Model Ensemble (`Clean`) & Ultimate Hybrid (`+ EPIDX004`, `z=0.80`):** **`33.33% R@1 / 52.00% R@5 / 64.33% R@20 / 0.4167 MRR`** (`2.9×` baseline R@1) and **`33.00% R@1 / 58.00% R@10 / 63.33% R@20 / 0.4196 MRR`** (`+0.2435 MRR`, 95% CI `[+0.1976, +0.2894]`, `184W/25L`, $p = 0.0001$).
- **Interactive Showcase GIFs & Documentation Refresh (`README.md`, `docs/BENCHMARKS.md`):**
  - Embedded 3 new animated showcase demos (`epinet_crossbook_demo.gif`, `epinet_physdeg_pipeline.gif`, `decompose_query_demo.gif`) alongside `demo_epidx004.gif` and documented pure-Rust `epigraphy-rs build-neural-index` / `query-index --neural-model ... --neural-index ...` usage.

## [0.17.1] - 2026-12-19

### Fixed
- **Prevented False Polarity Inversion on Tight Crops & Dim/Cool Ceramic Glazes (`rust/src/preprocess.rs`):**
  - `binarize_glyph` previously triggered white-on-black stone-rubbing inversion whenever the 1-px outer border median fell below `inverted_bg_threshold` (`95.0`). On tightly cropped colored or dark ink marks (where strokes touch the 1-px border) or dimly lit cool-toned glazes, this inverted the background to foreground in `RAW` mode.
  - Added a 3-clause polarity invariant requiring **both** the border median and global image median to be dark (`< inverted_bg_threshold`) **and** the intensity distribution to be right-skewed (`p95 - global_med > global_med - p05`, bright minority strokes on a dark majority ground). Genuine white-on-black stone rubbings remain bit-exact, while tight dark-on-dim-substrate crops no longer invert.

## [0.17.0] - 2026-12-19

### Added & Improved
- **Chromatic-Distance + Dynamic-Range-Compressed Soft Ink Binarization (`--soft-binarize`, `--tri-binarize`, `--close-radius`)** (`rust/src/preprocess.rs`, `codh.rs`, `epidx.rs`, `sheet.rs`, `main.rs`, `rust_bridge.py`):
  - Added `extract_chroma_drop_rgb(img, sigma_frac)` computing full 3-channel positive Euclidean color drop $d(x,y) = \sqrt{\sum_{c \in \{R,G,B\}} \max(0, \mathrm{bg}_c(x,y) - I_c(x,y))^2}$ against a local Gaussian-blurred RGB background (capturing vermilion, cobalt, sepia, and black inks at full 3-channel SNR).
  - Added `binarize_soft_chroma(img, cfg)` applying square-root dynamic-range compression $s = \sqrt{d}$ (preventing heavy pooled ink blotches from pushing thresholds above faint dry-stamped strokes) with a MAD-floored adaptive threshold $\max(\mathrm{med}(s) + 3.5\max(\mathrm{MAD}(s), 0.4),\, p_{99}(s)\cdot 0.36,\, \sqrt{18})$, honoring `--drop-border-components`, `border_trim`, and dust-speck removal.
  - Wired `--soft-binarize` (single-pass soft chromatic mask), `--tri-binarize` (`raw` + `dog` + `soft` 3-regime query bank with **zero index format or size change**), and `--close-radius <R>` (optional square morphological closing healing `1..2R` px dry-stamp grain gaps) into `query-index` and `rust_bridge.query_rust_index(...)`.
  - Upgraded `--save-mask` to render a **6-panel (`RAW + DoG + SOFT`)** 3-row diagnostic preview when `--tri-binarize` is enabled, and updated contact-sheet provenance badges to display `[raw]`, `[dog]`, and `[soft]`.
- **Frequency-Fair Empirical-Bayes Multi-Book Consensus (`apply_multibook_consensus_fair`, `--consensus-k-ref`)** (`rust/src/rerank.rs`, `epidx.rs`, `main.rs`, `rust_bridge.py`):
  - Replaced unnormalized multi-book consensus sums with an Empirical-Bayes frequency-normalized estimator scaling corroborating excess by $\sqrt{k_{\text{ref}} / (k_{\text{ref}} + n_{\text{other\_total}})}$ (`k_ref = 8.0` default, computed in `< 1 ms` from `active_indices`) plus a calibrated support-rate bonus for rare headwords achieving high corroboration across their attested editions, while strictly preserving zero boost for 1-book distractors and same-book duplicates.
- **Pure-Rust Automatic Compound Radical Decomposition & Optional CJKVI IDS Intersection (`epigraphy-rs decompose-query`)** (`rust/src/decompose.rs`, `lib.rs`, `main.rs`, `rust_bridge.py`, `__init__.py`):
  - Added `auto_split_glyph_halves(mask)` performing component-aware minimum ink-crossing valley bipartition along X (`[0.25W, 0.75W]`) and Y (`[0.25H, 0.75H]`) without amputating overhanging stroke tips.
  - Added the `decompose-query` CLI subcommand and Python `decompose_rust_query(...)` wrapper: queries `EPIDX004` in-memory on `Left`, `Right`, `Top`, and `Bottom` sub-glyphs, optionally intersects Top-`K` radical candidates against standard CJKVI `ids.txt` (`⿰`/`⿲`/`⿺`/`⿸`/`⿹`/`⿵`/`⿶`/`⿴` for LR; `⿱`/`⿳` + vertical surrounds for TB) with built-in radical-variant (`氵↔水`, `亻↔人`, `忄↔心`, `扌↔手`, `衤↔衣`, `礻↔示`, `阝↔阜/邑`, `辶↔辵`, `艹↔艸`, `⺮↔竹`, `釒↔金`, `飠↔食`, `糹↔糸`, `犭↔犬`, `王↔玉`, etc.) and orthographic CJK variant expansion, and re-scores every IDS-shortlisted compound headword directly against the full query glyph in `EPIDX004`.
- **Verified `v0.17.0` Public `EpiBench` Results (`docs/BENCHMARKS.md`):**
  - **`EpiBench-CrossBook-600` (`148,842` disjoint gallery, `--threads 4`):** Frequency-fair Empirical-Bayes consensus (`k_ref=8.0`) improves overall retrieval from `39.83% → 41.00% R@1` (`+1.17 pp`), `57.00% → 57.33% R@5`, and `0.4797 → 0.4858 MRR` (`+0.0061`, `70W/43L/487T`) at identical latency (`148.8 ms/q`), while boosting **rare headwords (`total_books <= 3`, $n = 76$)** from **`11.84% → 15.79% R@1`** (`+3.95 pp`, `+33%` relative) and **`0.1987 → 0.2241 MRR`** (`+0.0254`, `16W/3L/57T`, **$p = 0.0298$**).
  - **`EpiBench-PhysDeg-300` (`148,842` disjoint gallery, `--threads 4`):** `--tri-binarize` leaps from `16.00% → 18.00% R@1` (`+2.00 pp`), `27.67% → 30.33% R@5`, `34.00% → 35.67% R@10`, `49.33% → 50.33% R@50`, and **`0.2179 → 0.2355 MRR`** (**`+0.0176 MRR`**, 95% CI `[+0.0018, +0.0346]`, **$p = 0.0366$** vs. `v0.16.1 dual`), while `--tri-binarize --close-radius 1` reaches **`18.33% R@1` / `36.33% R@10` / `0.2399 MRR`** (`+0.0221 MRR`), and single-pass `--soft-binarize` matches/exceeds `v0.16.1 dual` on `R@5` (`29.33%`) and `R@20` (`42.00%`) at **`152.2 ms/q`** (`43%` faster).

## [0.16.1] - 2026-12-18

### Added & Improved
- **Interactive README Hero Demo GIF (`docs/assets/demo_epidx004.gif`):** Real end-to-end `EPIDX004` cross-book retrieval walkthrough using 100% public-domain / CC BY-SA 4.0 ROIS-DS CODH *Tensho* glyphs (held-out `龍` `U+9F8D` matched across 148,842 disjoint historical glyphs in `141 ms` on 4 edge CPU threads).
- **Single-View Standout Preservation in `--mode ensemble` (`rust/src/epidx.rs`):** Preserves strong specialist single-view hits (`rank <= 20` in `quad` or `strip`) against generic multi-view distractors while keeping unanimous multi-view consensus on top.
- **Global `--merge-variants` Flag on `query-index` (`rust/src/variants.rs`, `epidx.rs`, `main.rs`, `rust_bridge.py`):** Opt-in canonical CJK orthographic variant merging across `--min-book-freq`, Stage-3 Cross-Edition Multi-Book Consensus, `--max-per-char`/`--per-char`, and `--mode ensemble` RRF while preserving exact source-book codepoints in JSON citations.
- **4-Panel Dual-Binarize `--save-mask` & Contact-Sheet Tile Provenance (`rust/src/sheet.rs`, `epidx.rs`):** `--dual-binarize --save-mask` now renders both `RAW` and `DoG` masks + 1-px skeletons side by side, and `query-index --sheet-out` stamps short `book_id` (and `[raw]`/`[dog]` tags in dual-binarize mode) directly on every tile.
- **Documentation Polish (`README.md`):** Updated Stage 4 verification examples to use sub-second `query-index` when a `.epidx` index is available and documented `WikimediaCommonsClient` methods (`list_category_volumes()`, `get_volume_info()`, `fetch_page()`).

## [0.16.0] - 2026-12-18

### Added
- **`EPIDX004` Dual-Aspect Edge Index, TightQuad Elastic Chamfer, Dual-Binarize & Sub-Second Indexed Part/Ensemble Modes** (`rust/src/epidx.rs`, `topo.rs`, `features.rs`, `fgw.rs`, `preprocess.rs`, `main.rs`, `rust_bridge.py`):
  - **Sublinear Square-Root Scale-Adaptive `--dog`:** Scales DoG sigmas by $\text{res\_scale} = \sqrt{\max(1, L / 220)}$ ($L = \max(W, H)$) so high-resolution macro photographs never suffer interior stroke hollowing while preserving sharp separation of closely spaced parallel strokes.
  - **Dual-Aspect Stage 1 (`552 B` packed coarse descriptors, `1,029 B/entry` fixed RAM, `94.44 MiB` compressed for `148,842` glyphs):** Combines `124 B` tight-stretched 5-shift affine `u4` `HOG245`, `224 B` letterbox 8-orientation `TopoPyramid`, `36 B` `72-d` `TopoInvariants`, and upgraded `5×3×3` density + 4-orientation tight-square `Quad` (`96 B`) & `Strip` (`72 B`) sub-descriptors guarded by smooth `aspect_compat`.
  - **Dual-Pool Stage-1 Union + Zero-Extra-Byte Dual-Aspect Stage 2:** Unions `Top-65% Global` $\cup$ `Top-45% Elastic Part+Topo` into Stage 2, and reuses the existing `128 B` `skel32_bits` + `283 B` `StrokeGraph` (zero extra bytes) for dual-aspect `Oriented Chamfer`, sliding `Elastic 2×2 Quad Chamfer` + independent tight-cropped `16×16` drop-worst-1 `TightQuadChamfer`, and `popcnt` complexity-guarded dual-aspect `U-SG-FGW` optimal transport.
  - **Opt-In `--dual-binarize`:** Extracts and scores both standard `RAW` (local-bg/Otsu) and scale-adaptive `DoG` query variants in a single index pass, recording the winning `binarize_mode` (`"raw"` or `"dog"`) on every `IndexHit`.
  - **Sub-Second Indexed Part & Native Tri-View RRF Modes (`--mode balanced|quad|strip|ensemble`):**
    - `--mode quad` and `--mode strip` deliver sub-second indexed drop-worst-1 elastic part retrieval backed by Stage-2 `TightQuadChamfer` + `U-SG-FGW`, replacing slow raw-ZIP `match-parts` sweeps when a `.epidx` index is available.
    - `--mode ensemble` performs in-memory tri-view Reciprocal Rank Fusion over the already-loaded `.epidx` index and extracted query variants (`balanced` $w=1.0$, `quad` $w=0.85$, `strip` $w=0.65$; character-level $\sum_m w_m / (12 + \text{rank}_m)$ normalized to $(0, 1]$), respecting `--max-per-char` / `--per-char` and carrying rich `IndexHit` scores from each winning entry.
  - **Python Bridge Parity (`rust_bridge.py`):** Extended `query_rust_index(...)` with `mode="balanced"|"quad"|"strip"|"ensemble"`, `dual_binarize`, `no_dual_pool`, `no_elastic_quad`, `no_mass_guard`, and `elastic_quad_weight`.
- **Verified `v0.16.0` Public `EpiBench` Results (`docs/BENCHMARKS.md`):**
  - **`EpiBench-CrossBook-600` (`148,842` disjoint CODH gallery):** `EPIDX004 balanced` reaches **`40.5% R@1` / `57.7% R@5` / `64.2% R@10` / `69.7% R@20` / `0.4807 MRR`** (`141.9 ms`, `+0.0330 MRR`, 95% CI `[+0.0123, +0.0550]`, $p = 0.0022$ vs. `v0.15.0`; Song *Hanjian* `TE00005` jumped `27.0% → 33.0% R@1`, `0.3468 → 0.4051 MRR`); `EPIDX004 + TightQuad balanced` reaches **`39.8% R@1` / `57.0% R@5` / `65.0% R@10` / `70.2% R@20` / `0.4797 MRR`** (`148.6 ms`, `+0.0319 MRR`, $p = 0.0046$ vs. `v0.15.0`).
  - **`EpiBench-PhysDeg-300` (`148,842` disjoint gallery):** `EPIDX004 + TightQuad` reaches **`16.0% R@1` / `26.7% R@5` / `32.0% R@10` / `40.3% R@20` / `0.2107 MRR`** with `--dog` (`150.2 ms`, `+0.0346 MRR`, $p = 0.0117$) and **`16.0% R@1` / `27.7% R@5` / `34.0% R@10` / `41.7% R@20` / `0.2179 MRR`** with `--dual-binarize` (`265.6 ms`, **`+23.7%` relative MRR**, **`+9.0% R@20`**, $p = 0.0061$ vs. `v0.15.0`).
  - **`EpiBench-Sub120`:** `EPIDX004` achieves **`33.3% R@1` / `64.2% R@20` / `0.4168 MRR`** (`balanced`) and **`65.8% R@20`** (`ensemble`) on `CrossBook-120`, and **`15.0% R@1` / `41.7% R@20` / `0.2034 MRR`** (`balanced`) and **`44.2% R@20` / `0.2188 MRR`** (`ensemble` — `2.0×` higher `R@1` and `+61%` higher `MRR` than `v0.14.0`) on `PhysDeg-120`.

## [0.15.0] - 2026-12-18

### Added
- **`EPIDX003` Deflate-Compressed Training-Free Edge-Compute Index & 3-Stage Retrieval Engine (`build-index` / `query-index`)** (`rust/src/epidx.rs`, `topo.rs`, `fgw.rs`, `rerank.rs`, `main.rs`, `Cargo.toml`):
  - **Compact Offline Edge Footprint (`flate2` deflate):** Packs `148,842` disjoint ROIS-DS CODH glyphs into **`86.52 MiB`** on disk (**`610 bytes/glyph`** compressed; **`973 B/entry`** fixed Structure-of-Arrays RAM = ~138 MiB live)—smaller than `DINOv2-Small`'s weights alone (`88.2 MB`) with zero GPU and zero neural weights.
  - **Stage 1 (`496 B` 4-bit packed coarse scan):** Combines 5-shift affine `u4` `HOG245` (`124 B`, exploiting the zero-mean dot identity so quantization bias vanishes without extra storage), pure-skeleton 8-orientation soft bilinear `2×2+4×4+6×6` `TopoPyramid` (`224 B`), `72-d` `TopoInvariants` ($\beta_0/\beta_1$ Betti holes, Rutovitz `CN` junctions/endpoints, log-polar shape context, `36 B`), and overlapping `Quad` & `Strip` robust sub-descriptors (`112 B`), evaluated with dual-aspect (`--multi-aspect`) and multi-angle (`--angles -8,0,8`) scoring.
  - **Stage 2 (Top-500 Hybrid Structural + Contour Reranking, Zero JPEG Decoding):** Unpacks `128 B` `32×32` skeleton bitmaps directly into zero-allocation 4-orientation bidirectional Chamfer and pairs them with a pure-Rust **`283 B` `24`-node `4-bit` Unbalanced Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`)** elastic optimal transport solver (Hybrid Geodesic–Euclidean structural metric + Chizat Unbalanced Sinkhorn scaling, `19.8 ms` for 300 pairs single-threaded, plus asymmetric `--partial-ot` mode for sub-glyph queries).
  - **Stage 3 (Zero-Drift Cross-Edition Multi-Book Consensus):** Applies log-diminishing corroborating z-excess strictly across distinct historical editions (`book_id`) with duplicate-in-same-book invariance, replacing blind raw-coarse $\alpha$-QE / $k$-Reciprocal reranking (which caused `-9.2% R@1` query drift; retained as opt-in `--qe` / `--krec` ablation flags).
  - **Full CLI Parity:** Supports repeatable `--query` batching, `--dog`, `--drop-border-components`, `--mirror`, `--multi-aspect`/`--no-multi-aspect`, `--zscore-books`, `--min-book-freq`, `--chars`/`--chars-file`, `--expand-variants`, `--per-char`, `--max-per-char`, `--expected`, `--save-mask`, `--sheet-out`, and per-component ablation flags (`--no-hog245`, `--no-topo`, `--no-quad`, `--no-fgw`, `--no-chamfer`, `--no-consensus`).
- **Python Bridge Bindings & End-to-End Tests (`src/epigraphy_kit/rust_bridge.py`, `__init__.py`, `tests/test_rust_bridge.py`):**
  - Added and re-exported `build_rust_index(...)` and `query_rust_index(...)` with full parameter parity across `build-index` and `query-index`, plus end-to-end tests covering synthetic multi-book indexing, single/batch querying, ablation flags, variant expansion, and `--drop-border-components` peripheral rim-shadow rejection.
- **Reproducible `EpiBench` Suite & Publication-Grade Benchmark Report (`benchmarks/*.py`, `docs/BENCHMARKS.md`):**
  - Added deterministic zero-leakage benchmark generator (`benchmarks/build_epibench.py`), paired bootstrap & permutation significance metrics (`benchmarks/eval_metrics.py`), `EPIDX003` ablation runner (`benchmarks/run_epibench_ablation.py`), legacy ZIP-streaming runner (`benchmarks/run_epigraphy_rs_baseline.py`), and JAX/Flax NNX `DINOv2-S/14` zero-shot baseline (`benchmarks/run_dinov2_nnx_baseline.py`).
  - Documented verified results in `docs/BENCHMARKS.md`: `35.8% R@1` / `0.4118 MRR` on `EpiBench-Sub120` (`+20.0% R@1`, $p = 0.0005$ vs. `DINOv2-S/14` on a `17.2×` larger gallery; `11.5×` faster & `+4.2% R@1` vs. `v0.14.0`), `37.8% R@1` / `0.4477 MRR` (`122.2 ms/query`) on `EpiBench-CrossBook-600`, and `13.3% R@1` / `0.1761 MRR` (`123.1 ms/query`) on `EpiBench-PhysDeg-300`.

## [0.14.0] - 2026-12-18

### Added
- **Opt-In Border-Touching Shadow Rejection (`--drop-border-components`)** (`rust/src/preprocess.rs`, `codh.rs`, `parts.rs`, `segment.rs`, `window_scan.rs`, `components.rs`, `main.rs`, `rust_bridge.py`):
  - Added `drop_border_components: bool` (default `false`) to `PreprocessConfig`, `BinarizeConfig`, `ArtifactExtractConfig`, and `ComponentConfig`, backed by `drop_border_touching_components` (8-connected component labeling discarding any component touching the image boundary `x == 0 || y == 0 || x == w-1 || y == h-1` only when surviving interior ink remains `>= 15%` of pre-drop total ink so full-bleed glyphs are never wiped out).
  - Wired `--drop-border-components` across `match-codh`, `match-parts`, `segment-scan`, `window-scan`, and `components`, plus `drop_border_components: bool = False` in `rust_bridge.py`.
- **Ergonomic Stage 3B Sub-Glyph Selection (`--close-radius`, `--keep-box`, `--drop`) in `components`** (`rust/src/preprocess.rs`, `components.rs`, `main.rs`, `rust_bridge.py`):
  - Added fast separable `erode_binary_box` / `close_binary_box` morphological closing and `--close-radius <R>` (`u32`, default `0`) to heal tiny 1–2px brushstroke grain gaps before connected-component labeling.
  - Added repeatable `--keep-box <x0,y0,x1,y1>` with smart normalized (`[0..1]`) vs. pixel coordinate parsing, automatically selecting components whose centroid lies inside the box or whose bbox overlaps by `>= 50%`, composable with `--keep` (union) and `--erase`/`--drop` (subtract), logging selected IDs to stdout and JSON (`isolation.keep_box_selected_ids`).
  - Wired `close_radius`, `drop_border_components`, and `keep_box` into `rust_bridge.extract_components` and `isolate_components`.
- **Multi-Layout Part Presets (`--parts-preset <strips3|quad|cols2|rows2>`) in `match-parts`** (`rust/src/parts.rs`, `main.rs`, `rust_bridge.py`):
  - Added `PartPreset` (`strips3`, `quad`, `cols2`, `rows2`) with horizontal sliding alignment for `cols2`, safe clamping of `--drop-worst` to `< num_parts`, `parts_preset` reporting in JSON, and `parts_preset: str = "strips3"` in `rust_bridge.match_parts_codh`.
- **Complete ROIS-DS CODH `TE*` Book Title Table** (`rust/src/codh.rs`, `src/epigraphy_kit/codh_match.py`):
  - Expanded `resolve_codh_book_label` (and alias `codh_book_title`) across `TE00001`–`TE00058` from official ROIS-DS CODH Tensho metadata, adding `TE00008`–`TE00014` (`偏類六書通1`–`7`), `TE00015`–`TE00021` (`偏類六書通(二)1`–`7`), `TE00027`–`TE00038` (`印篆貫珠1`–`12`), `TE00039` (`説文解字`), and `TE00044`–`TE00058` (`朝陽閣字鑑(44)`–`(58)`).
- **CLI `--help` JSON Schema Notes & Stage 5 Wildcard Catalogue Enumeration Rule** (`rust/src/main.rs`, `README.md`):
  - Added concise `--json-out` schema notes to `--help` for `match-codh`, `match-parts`, `segment-scan`, `window-scan`, and `components`, plus a quick schema summary table and the generic bronze-epigraphy Zero-Hit Red Flag & Wildcard Catalogue Enumeration verification rule in `README.md`.

## [0.13.0] - 2026-12-18

### Added
- **Difference-of-Gaussians (DoG) Stroke De-Pooling (`--dog` / `--ridge`)** (`rust/src/preprocess.rs`, `codh.rs`, `parts.rs`, `segment.rs`, `window_scan.rs`, `components.rs`, `main.rs`, `rust_bridge.py`):
  - Added `PreprocessConfig` (`dog`, `dog_sigma_small = 1.2`, `dog_sigma_large = 12.0`) and `apply_dog_depool` in `preprocess.rs`: inverts grayscale luminance (`255 - gray`), computes fast separable Gaussian blurs at `sigma_small` and `sigma_large`, takes positive ridge response `(blur_small - blur_large).max(0.0)`, normalizes `[0, max]` to `[0, 255]`, and inverts back to standard dark-ink-on-white grayscale so existing Otsu/adaptive thresholding, skeletonization, `--save-mask`, and Voronoi isolation work seamlessly while separating closely spaced parallel strokes inside pooled ink blobs.
  - Exposed `--dog` (alias `--ridge`), `--dog-sigma-small`, and `--dog-sigma-large` across **`match-codh`**, **`match-parts`**, **`segment-scan`**, **`window-scan`**, and **`components`**, plus `dog: bool = False` in the Python bridge wrappers (`rust_bridge.py`).
- **Corpus Book-Frequency Filter (`--min-book-freq <N>`)** (`rust/src/codh.rs`, `parts.rs`, `main.rs`, `rust_bridge.py`):
  - Counts distinct source books/ZIPs per Unicode headword before scoring and filters out entries appearing in fewer than `N` distinct books (`N > 1`), logging `min_book_freq=N -> kept X/Y entries across Z headwords` and emitting `min_book_freq`, `entries_before_freq_filter`, and `headwords_kept` in JSON reports.
  - Exposed `min_book_freq: int = 0` in Python `run_rust_match_codh` (`match_codh`) and `match_parts_codh`.
- **Balanced Per-Character Galleries (`--per-char <K>`) & Standard CJK Variant Expansion (`--expand-variants`)** (`rust/src/codh.rs`, `variants.rs`, `main.rs`, `rust_bridge.py`):
  - Added `--per-char <K>` on `match-codh`: collects up to `K` top-scoring entries per distinct headword, orders headwords by their best hit's score, and emits a contiguous character-grouped result list & contact sheet (defaulting effective `--top` and `--sheet-limit` to fit all `matched_chars * K` slots when used with `--chars` unless explicitly capped) so noisy candidates never monopolize contact-sheet slots.
  - Added `--expand-variants` on `match-codh` and `match-parts` (and `expand_variants: bool = False` in `rust_bridge.py`) backed by an enriched standard CJK orthographic/Kangxi/traditional/simplified variant table (`為↔爲↔为`, `雞↔鷄↔鶏↔鸡`, `寶↔寳↔宝`, `德↔悳↔惪`, `鼎↔鼑`, `彝↔彞↔彜`, `尊↔罇`, `作↔乍`, `冉↔冄`, `眾↔衆↔众`, `群↔羣`, `峰↔峯`, `裡↔裏`, `高↔髙`, `關↔関↔关`, `龜↔亀↔龟`, `齊↔斉↔齐`, etc.), cleanly logging the expanded character set.
- **Upgraded 5-Stage Epigraphic Identification Workflow & Paleographic Radical Confusion Guide** (`README.md`):
  - Documented Stage 1B/2B pooled-ink DoG de-pooling & `--min-book-freq`, Stage 3B topological sub-glyph matching (`components --dog --keep`), a compact generic archaic-script radical confusion table, Stage 4 balanced multi-variant verification (`--per-char --expand-variants`), and Stage 5 phrase, bronze-catalogue, companion-variant, and same-dictionary targeted scanning guidance.

### Changed
- **Woodblock `--max-fill` Documentation Defaults (`README.md`):** Updated `segment-scan` workflow examples from `--max-fill 0.35`/`0.48`/`0.50` to `--max-fill 0.60` (matching the `0.65` Rust default) so thick-cut woodblock entries are never accidentally dropped.

## [0.12.0] - 2026-12-18

### Added
- **Single-Pass Multi-Query Batching in `match-codh` & `match-parts`** (`rust/src/codh.rs`, `rust/src/parts.rs`, `rust/src/main.rs`, `rust_bridge.py`):
  - Upgraded `epigraphy-rs match-codh` and `epigraphy-rs match-parts` to accept repeatable `--query <PATH>` flags (matching `segment-scan` and `window-scan`).
  - **100% backward-compatible single-query mode:** Passing a single `--query` preserves the exact v0.11.0 JSON schema (`CodhScanReport` / `PartsScanReport`), stdout format, and `--sheet-out` / `--json-out` paths.
  - **Multi-query batch mode (2+ `--query` flags):** Decodes, binarizes, and extracts candidate descriptors (and per-part sliding-alignment descriptors + 4-orientation Chamfer grids in `match-parts`) **once** per CODH ZIP entry and scores all queries simultaneously in parallel—eliminating redundant ZIP I/O and preprocessing for 6×–12× wall-time speedups on multi-character inscriptions.
  - Writes per-query contact sheets (`<stem>_<query_stem>.png`, matching `segment-scan`'s convention) and structured batch JSON reports (`CodhBatchScanReport` / `PartsBatchScanReport` with `results: [{query, query_name, matches, ...}, ...]`).
  - Updated Python bridge `rust_bridge.run_rust_match_codh` (`match_codh`) and `rust_bridge.match_parts_codh` to accept either a single path or a sequence of query paths (`str | PathLike | Sequence[...]`).
- **Local Background Subtraction (`--local-bg`, enabled by default) in `components`** (`rust/src/components.rs`, `rust/src/main.rs`, `rust_bridge.py`):
  - Added two-pass substrate-masked local Gaussian/box background subtraction (`background - gray`) with illumination-balanced auto-Otsu thresholding so curved ceramic/metal vessel shadow gradients never merge into foreground ink components.
  - Added `--global-threshold` (or explicit `--threshold <0-255>`) to opt back into legacy global thresholding; emits `"local_bg": true/false` in `ComponentsReport` JSON and exposes `local_bg: bool = True` in `extract_components` / `isolate_components`.
  - Upgraded Voronoi halo-preserving isolation (`--keep` / `--erase`) to fill erased strokes and their halos with a smooth substrate-masked local RGB background surface when `--local-bg` is active while leaving 100% of kept components' original grayscale/RGB ink pixels and soft stroke edges untouched.
- **Uniform `"score"` Field in `match-parts` `per_part_top`** (`rust/src/parts.rs`):
  - Emits `"score"` alongside `"part_score"` (identical value) on every entry in `per_part_top[*].hits[*]` so downstream scripts inspecting `hits[*]["score"]` work uniformly across all subcommands.
- **Recommended 5-Stage Epigraphic Identification Workflow in `README.md`**:
  - Documented the end-to-end 5-stage paleographic workflow covering batch global sweep, proportion-warp rescue, topological radical isolation, mandatory deep multi-variant gallery verification (`--chars "<SHORTLIST>" --max-per-char 24 --no-dedup --multi-aspect`), and bronze-catalogue / cross-column contextual cross-checking.

## [0.11.0] - 2026-12-18

### Added
- **Multi-Aspect Scoring (`--multi-aspect`) in `match-codh` & `segment-scan`** (`rust/src/descriptor.rs`, `rust/src/codh.rs`, `rust/src/segment.rs`, `rust/src/main.rs`, `rust_bridge.py`):
  - Evaluates BOTH aspect-preserving letterbox normalization and aspect-stretched (`stretch`) normalization per candidate, taking `max(letterbox_score, 0.96 * stretch_score)`.
  - Slightly prefers natural aspect ratios when scores tie while preventing narrow woodblock seal cuts (e.g. `0.50` aspect) from being crushed by letterboxing when matched against wider hand-painted or brush-copied queries (e.g. `0.90` aspect).
  - Emits `"multi_aspect": true/false` in `CodhScanReport` and `SegmentScanReport` JSON outputs and exposes `multi_aspect=True` in `rust_bridge.run_rust_match_codh` (`match_codh`) and `rust_bridge.run_rust_segment_scan` (`segment_scan`).
- **Per-Part Independent Tight-Crop & Aspect Normalization (`--part-aspect <letterbox|stretch|multi>`, default `multi`) in `match-parts`** (`rust/src/parts.rs`, `rust/src/main.rs`, `rust_bridge.match_parts_codh`):
  - Independently tight-crops each fractional sub-part band (`0.0:0.38`, `0.26:0.64`, `0.54:1.0`, etc.) to its own foreground ink bounding box before normalization.
  - Defaults to `--part-aspect multi` (`max(letterbox, 0.97 * stretch)` per part), directly resolving **non-uniform top-vs-bottom proportion warp** where a handwritten glyph has a narrower top crown and wider flared base than its woodblock counterpart (or vice versa), while remaining backward-compatible with `--preserve-aspect` (`letterbox`) and `--stretch` (`stretch`).
  - Works seamlessly alongside `--dedup-identical` / `--no-dedup`, `--zscore-books`, and variant-alias-aware `--expected` calibration rank reporting; emits `"part_aspect"` in `PartsScanReport` JSON and exposes `part_aspect="multi"|"letterbox"|"stretch"` in `rust_bridge.match_parts_codh`.
- **Column-Safe Vertical Radical Merging (`--merge-vgap <PX>`, default `0`) in `segment-scan`** (`rust/src/segment.rs`, `rust/src/main.rs`, `rust_bridge.py`):
  - Bridges 5–10 px horizontal white gaps between detached stacked upper/lower radicals on multi-column woodblock dictionary pages without increasing isotropic `--dilate-radius` (which can bleed into vertical column ruling lines).
  - Keeps all original tight connected-component bounding boxes intact while emitting deduplicated 2-stack (`A + B`) and transitive 3-stack (`A + B + C`) union boxes as additional candidates whenever `0 <= B.y - (A.y + A.h) <= merge_vgap`, horizontal X-overlap `>= 0.45 * min(A.w, B.w)`, the merged box passes all width/height/aspect/fill filters, and the vertical strip between `A` and `B` does not cross a horizontal or vertical divider line.
  - Emits `"merge_vgap"` in `SegmentScanReport` JSON and exposes `merge_vgap=<int>` in `rust_bridge.run_rust_segment_scan` (`segment_scan`).

## [0.10.0] - 2026-12-18

### Added
- **Topological Ink-Component Inspection & Voronoi Halo-Preserving Isolation (`components`, `rust/src/components.rs`, `rust_bridge.extract_components` / `isolate_components`)**:
  - Added `epigraphy-rs components` for nested or interlocking archaic characters where horizontal Y-band slicing chops connected strokes in half.
  - **Inspect mode (default):** extracts dark ink via plateau-midpoint auto-Otsu thresholding (or explicit `--threshold <0-255>`, plus optional vermilion `--color-ink` via `min(R,G,B)`), applies repeatable horizontal/vertical pre-labeling bridge cuts (`--cut-line h:y:x0:x1`, `v:x:y0:y1`, or shorthand `y:x0:x1`), labels 8-connected components (`>= --min-area`, default `20`, sorted by area descending), estimates border-median background RGB, renders a color-coded component map PNG with crisp `C1`, `C2`, ... badges (`--map-out`), and writes structured component metadata JSON (`--json-out`).
  - **Surgical isolation mode (`--keep <IDS>` or `--erase <IDS>`):** computes exact linear-time `O(W * H)` 2D squared Euclidean distance transforms (Meijster et al., 2000) to the kept and erased component sets and fills only pixels strictly closer to erased components within `--halo-radius` (default `45`) with the border-median background RGB—cleanly wiping unwanted strokes and their anti-aliased halos while preserving 100% of the kept component's original grayscale/color ink and natural stroke edges, then writes a tightly padded crop (`--pad`, default `40`) to `--iso-out`.
  - Exposed Python wrappers `extract_components(...)` and `isolate_components(...)` in `src/epigraphy_kit/rust_bridge.py` and re-exported both from `epigraphy_kit`.

## [0.9.0] - 2026-12-18

### Added
- **Multi-Part / Sub-Component Segment Matching (`match-parts`, `rust/src/parts.rs`, `rust_bridge.match_parts_codh`)**:
  - Decomposes a dust-cleaned tight query glyph into 2–6 configurable fractional sub-part boxes via `--parts` (`y0:y1` or `x0:y0:x1:y1`, defaulting to `"0.0:0.38,0.26:0.64,0.54:1.0"` — 3 overlapping vertical registers: Top Crown, Middle Waist, Lower Base), normalized via letterbox (`48×48`, `resize_threshold = 135/255`) and precomputed across `--angles` (default `-8,0,8`) with both `245-d` Sobel HOG + thinned density descriptors and zero-allocation 4-orientation `ChamferGrid`s.
  - Evaluates sliding vertical alignment offsets (`dy in {-tol, 0.0, +tol}` clamped to `[0.0, 1.0]`, configurable via `--slide-tol`, default `0.08`) inside each candidate glyph's tight bounding box across all CPU cores via `rayon`, blending `(1 - chamfer_weight) * hog_cosine + chamfer_weight * oriented_chamfer` (`--chamfer-weight`, default `0.45`).
  - Supports three aggregation modes via `--agg`:
    - `mean` (default): weighted arithmetic mean across all `N` parts (optionally blended with whole-glyph similarity via `--whole-weight`).
    - `robust` (alias `top-k`, configurable `--drop-worst`, default `1`): drops the lowest-scoring part(s) and averages the best `N - drop_worst` parts, recovering compound characters even when one register is heavily stylized or altered.
    - `min`: strict bottleneck score (`min_p part_score[p]`) requiring every sub-component to match simultaneously.
  - Supports `--part-weights`, `--chars`, `--chars-file`, `--dedup-identical` / `--no-dedup`, `--zscore-books` (normalizing both overall and per-part score channels per book), `--max-per-char`, `--mirror`, `--save-mask`, and variant-alias-aware `--expected`.
  - Emits `PartsScanReport` JSON containing ranked `matches` (with `part_scores`, `part_shifts`, `mean_score`, `robust_score`, `min_score`, `whole_score`, `z_score`, `aliases`) and independent `per_part_top` donor lists (default top-15 distinct characters per part) for compositional/hybrid component discovery.
  - Native Rust contact-sheet renderer (`--sheet-out`) overlaying colored part box dividers onto the query tile and printing compact per-part score readouts (`P1:.72 P2:.65 P3:.78`) on every hit card.
  - Added Python bridge wrapper `epigraphy_kit.match_parts_codh` (also exported as `run_rust_match_parts`) in `src/epigraphy_kit/rust_bridge.py`.

## [0.8.0] - 2026-12-17

### Added
- **4-Orientation Chamfer Distance Transform with Density-Ratio Guard (`rust/src/features.rs`)**:
  - Upgraded `ChamferGrid` (zero heap allocation per worker thread) from unoriented to **4-orientation (`0°, 45°, 90°, 135°`)** tangent-binned 2-pass Chamfer (3-4) distance transforms (`4 × 32 × 32 × u16 = 8 KB`) with circular `±45°` angular transition tolerance and full orthogonal `90°` separation.
  - Added a symmetric foreground-density-ratio hubness guard and solid-interior rejection so dense blotches or tiny high-fill noise specks cannot cheat sparse glyph queries even at `--chamfer-weight 1.0`.
- **Duplicate-Glyph Deduplication (`--dedup-identical`, default `true`; `--no-dedup` opt-out) & Per-Book Z-Score Normalization (`--zscore-books`)** in `match-codh` (`rust/src/codh.rs`):
  - Deduplicates identical normalized `64×64` binary masks (64-bit FNV-1a `mask_hash_fnv1a`) and identical quantized `(full_score, top_score, bot_score, chamfer_score)` tuples across mirror archives and multi-codepoint aliases, recording collapsed duplicates in `CodhHit.aliases`.
  - `--zscore-books` computes per-book `(mean, std)` across all valid glyphs in each `book_id` (`>= 30` valid glyphs, global fallback for smaller books), preserves raw `score`, emits `z_score`, and ranks by z-score so thin red-ink editions cannot drown out black woodblock compendia.
- **Built-in CJK Paleographic Variant-Alias Equivalence & Distinct-Character Expected Rank (`rust/src/variants.rs`, `rust/src/codh.rs`)**:
  - Resolves common traditional/orthodox/paleographic/simplified variant pairs (e.g., `為↔爲↔为`, `舉↔擧↔举`, `寶↔寳↔宝`, `德↔悳`, `眞↔真`, and 200+ additional variant groups) during `--expected` calibration rank checks.
  - Reports both `raw_rank` (1-based post-dedup rank before `--max-per-char`) and `distinct_char_rank` (number of distinct characters ranked ahead + 1) in `ExpectedRankInfo`.
- **Headword Manifest Labeling (`--manifest <TSV>`) in `segment-scan`** (`rust/src/segment.rs`):
  - Loads 2-column (`stem\theadword`) or 3+-column (`filename\tstem\theadword`) tab-separated manifests, annotating stdout hits with `[headword]` and emitting `"headword"` in JSON `SegmentHit` records.
- **Diagnostic Mask & Skeleton Preview (`--save-mask <PATH>`)** on `match-codh` and `segment-scan` (`rust/src/sheet.rs`):
  - Renders a side-by-side PNG of the preprocessed normalized binary mask and its 1px thinned skeleton so counter collapse or broken thinning can be inspected visually.

### Fixed
- **Preprocessing Counter Collapse & Dust-Speck BBox Distortion (`rust/src/preprocess.rs`, `rust/src/descriptor.rs`)**:
  - Added 4-connected `remove_dust_specks` filtering (`< max(6, 0.5% of total ink)`, with fallback guard if all components are small) before `tight_bbox` so stray 1–5px specks cannot shift bounding boxes while preserving real diacritics/dots.
  - Upgraded `DescriptorConfig::default()` from `48×48` / `resize_threshold = 90/255` (`0.35`) to **`64×64`, `pad = 4`, `resize_threshold = 135/255` (`0.53`)** so thick brush strokes no longer dilate across narrow counters before skeletonization.
  - Made **aspect-preserving letterboxing (`preserve_aspect: true`) the default** in `epigraphy-rs` (`match-codh`, `segment-scan`, `window-scan`) and `rust_bridge.py` (keeping `--preserve-aspect` accepted for compatibility and adding `--stretch` to opt into legacy square stretching).

## [0.7.0] - 2026-12-17

### Added
- **Aspect-Ratio-Preserving Letterbox Normalization (`--preserve-aspect`)** across `match-codh`, `segment-scan`, and `window-scan` (in `epigraphy-rs`, `rust_bridge.py`, and `epigraphy-kit` CLI + Python fallback):
  - Defaults to `false` (100% backward-compatible with v0.6.0 square-stretched scores and tests).
  - When enabled, scales binary glyph masks uniformly to fit inside the normalized square canvas centered with clean padding (`normalize_square_letterbox`) instead of horizontally stretching narrow vertical seals into squares.
- **Multi-Angle Rotation Invariance (`--angles <LIST>`, e.g. `--angles -8,0,8`)** across `match-codh`, `segment-scan`, and `window-scan`:
  - Defaults to `"0"` (single angle, zero overhead).
  - Pure-Rust bilinear binary-mask rotation (`rust/src/features.rs::rotate_binary_mask`) with automatic canvas expansion and tight re-cropping so rotated strokes never clip at borders.
  - Precomputes rotated (and optionally mirrored when combined with `--mirror`) query descriptors once before scanning, keeps the highest-scoring variant per candidate, emits `"angle": <f32>` in JSON hit outputs, and annotates non-zero angles as `[+8°]` / `[-8°]` in stdout and contact sheets.
- **Fast Bidirectional Chamfer (3-4) Distance-Transform Contour Similarity (`--chamfer-weight <f32>`, default `0.0`)** across `match-codh`, `segment-scan`, and `window-scan`:
  - Disabled by default (`0.0`) for zero overhead and full backward compatibility.
  - Computes an ultra-fast 2-pass Chamfer (3-4) 2D distance transform (`rust/src/features.rs::ChamferGrid`) on a `32×32` normalized skeleton grid using reusable stack/worker scratch buffers with **zero heap allocation** in candidate hot loops, returning a symmetric bounded `[0.0, 1.0]` similarity `exp(-mean_bidir_dist / 3.5)` blended as `(1.0 - w) * hog_density_score + w * chamfer_sim` (with `"chamfer_score"` emitted in JSON hits when enabled).
  - In `window-scan`, Chamfer distance is evaluated strictly in **Stage B** (after Stage A fast HOG/density filtering) so sliding-window scanning stays fast while smoothly rewarding curved or shifted brush strokes.

## [0.6.0] - 2026-12-16

### Added
- **Dual-Orientation Mirror Scanning (`--mirror`)** across `match-codh`, `segment-scan`, and `window-scan` (in `epigraphy-rs`, `rust_bridge.py`, and `epigraphy-kit` CLI + Python fallback):
  - Precomputes horizontally mirrored (`反書`) query descriptors once per query (zero redundant flipping inside candidate hot loops), scores each candidate against both original and mirrored orientations, keeps the higher score, and emits `"mirrored": true/false` on every hit in JSON reports.
- **Decoupled Upper/Lower Register Weighting (`--top-weight <f32>`, `--bot-weight <f32>`)** across `match-codh`, `segment-scan`, and `window-scan`:
  - Defaults to `1.0` / `1.0` (100% backward-compatible with uniform full-glyph scoring).
  - Applies weighted mean-centering and spatial row weighting `[tw, tw, tw, 0.5*(tw+bw), bw, bw, bw]` to the `7×7` thinned-density and 4-orientation Sobel HOG grids (preserving unit-L2 dot-product speed) and proportionally reweights upper/lower register blending in `balanced` mode so compound or stylized characters with one modified register can be retrieved directly from the CLI (e.g. `--top-weight 1.0 --bot-weight 0.3` or `--top-weight 0.0 --bot-weight 1.0`).
- **Built-in Native Contact Sheet Output (`--sheet-out <PATH>`, `--sheet-cols <usize>`, `--sheet-limit <usize>`)** for `segment-scan` and `window-scan` (plus `--sheet-cols`/`--sheet-limit` parity on `match-codh`):
  - Zero external font dependencies via a complete crisp 5×7 ASCII bitmap renderer (`rust/src/sheet.rs`).
  - Writes the exact `--sheet-out` path when scanning 1 query, or `<stem>_<query_name>.<ext>` per query when scanning multiple queries.
  - Displays the query glyph in cell 0 and padded page crops of top hits with blue borders for original-orientation matches and red borders + `[M]` badges for mirrored (`反書`) matches.

## [0.5.0] - 2026-12-16

### Added
- **Connectedness-independent multi-scale sliding-window woodblock matcher (`window-scan`)** in Rust (`rust/src/window_scan.rs`, `epigraphy-rs window-scan`) and Python (`epigraphy-kit window-scan`, `rust_bridge.run_rust_window_scan`, plus pure-Python fallback):
  - Solves the woodblock segmentation dilemma where detached multi-part archaic glyphs get split by connected-component labeling while aggressive dilation merges them into adjacent regular-script (*kaishu*) commentary.
  - Builds a **2D integral image (summed-area table)** per page for O(1) window ink-fill rejection (`--min-fill` / `--max-fill`) and optional O(1) outer 2-pixel border ink gating (`--max-border-ink`).
  - Scans multiple configurable window scales (`--scales 56x64,76x88`) at configurable stride (`--stride`, defaulting to adaptive `min_dim / 4`), with optional run-length ruling-line removal (`--strip-lines`), normalized `--crop-box`, 1-based `--page-from`/`--page-to`, and `--polarity dark|light`.
  - Extracts each surviving window's 245-d Sobel HOG + thinned-density descriptor once and scores all `--query` glyphs simultaneously in a single Rayon-parallel pass, followed by per-page IoU Non-Maximum Suppression (`--nms-iou`, `--max-per-page`).
  - Measured speed on Apple Silicon: 100 synthetic 700×1000 pages (611,900 windows evaluated, 114,000 scored) in 4.16 s (24.0 pages/sec; ~40–60 pages/sec on typical sparse dictionary pages).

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
