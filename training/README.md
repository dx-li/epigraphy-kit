# EpiNet Tiny Neural Encoder Training Pipeline (`tinygrad 0.14+`)

This directory contains the complete, reproducible, zero-PyTorch / zero-ONNX training, export, and evaluation pipeline for **EpiNet v2 (`v0.19.0`) & `EpiFourierIDSLoop` (`v0.20.0`)** — ultra-compact (`< 1.9 MB int8`) ancient Chinese epigraphy encoders deployed inside pure-Rust `epigraphy-rs` and browser JS (`dxl01/epigraphy-kit`).

In **`v0.20.0`**, adding the non-CNN looped spectral/IDS encoder **`EpiFourierIDSLoop`** (`1.37M` params, `n_loops=3`, `in_ch=6`) to `RepVGG-Tiny` + `ConvNeXtV2-Micro` raises strictly zero-leakage **`EpiBench-CrossBook-600`** (`geo_tta`, unanimous LOBO CV `w6=0.35`) from **`62.50% → 65.00% R@1`** (**`+2.50 pp`**, **`0.7369 MRR`**, **`p = 0.0048`**). See [`docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) for the full 3-model ablation, controlled 5-epoch tournament, and unified retrieval upgrades (`training/epinet_eval.py`, `training/eval_hybrid_fusion.py`, `training/rerank_pairwise.py`).

Use `training/pack_codh_dataset.py` to build the `133,879`-glyph seal-script base corpus, and `training/build_multiera_corpus.py` to assemble the full `257,967`-glyph multi-era corpus (`zhouyongh/hanzi-glyphs` CC0/CC-BY + `chen-yingfa/CHUBS` Apache-2.0 + extra CODH volumes + `Unihan_Variants` canonicalization, verified 0 mask-hash leakage against held-out `TE00002`/`TE00004`/`TE00005`).

## Architecture Overview

Every EpiNet encoder ingests a **4-channel `64×64` geometric tensor** computed with bit-exact parity between GPU (`tinygrad`) and CPU (`epigraphy-rs`):

1. `mask` — binary/soft glyph silhouette in `[0, 1]`
2. `soft_skel` — 3×3 smoothed 1-px medial axis (`0.55·s + 0.30·max + 0.15·avg`)
3. `sdf` — bounded signed chamfer distance `tanh((d_fg - d_bg) / 2.5)` via iterative 3×3 $L_\infty$ min-pooling
4. `decay` — boundary halo `exp(-d_bg / 2.0)` for 1–3 px shift tolerance

| Model | Params (Train → Edge) | Exported `int8` Size | Edge Inference Structure |
| --- | ---: | ---: | --- |
| **`RepVGG-Tiny` (GN-folded)** | `1.62M` → `1.46M` | **`1.50 MB`** | 12 branchless `Conv3x3 + GroupNorm + ReLU` + Quadrant `Avg+Max` BNNeck (`128-d` MRL) |
| **`ConvNeXtV2-Micro` (GRN)** | `1.83M` → `1.83M` | **`1.87 MB`** | Stride-1 `3×3` glyph stem + `7×7` depthwise `ConvNeXtV2` (GRN) + Quadrant `Avg+Max` BNNeck (`128-d` MRL) |

Training-only heads (discarded at export, **zero inference cost**):
- **Sub-Center CosFace (`K=2`, `s=28`)** with dynamic long-tail margins ($m_c \propto n_c^{-0.25}$) and Matryoshka (`64-d` + `128-d`) supervision
- **Cross-Book PK SupCon** (`2.0×` weight on cross-edition positive pairs + `image_group_id` masking so identical multi-codepoint aliases are never treated as false hard negatives)
- **CJKVI IDS Multi-Label Radical Head** (Asymmetric Loss, $\gamma_- = 4$) + **12-Class IDC Layout Head**
- **3-Tier Physical Degradation (`epinet_data.py`)** (25% mild / 45% medium / 30% heavy: anisotropic ink bleed/erosion on mask-only, multi-octave dry-stamp dropout, seal-frame border bleed, CutOut chips, and background dust)

---

## Step 1 — Pack Leak-Free CODH *Tensho* Dataset

First build the deterministic zero-leakage EpiBench manifest (strictly holding out `TE00002`, `TE00004`, and `TE00005` as unseen test books), then pack the `64×64` bit-packed masks, skeletons, and CJKVI IDS targets:

```bash
# 1. Build deterministic zero-leakage EpiBench manifest from public CODH ZIPs
python3 benchmarks/build_epibench.py \
  --zips-dir ./codh_zips \
  --out-dir ./epibench_data \
  --per-book 200 \
  --physdeg-per-book 100 \
  --seed 42

# 2. Pack 133,845 deduplicated gallery/train glyphs (~43 MB .npz) + eval queries (<2 MB .npz)
python3 training/pack_codh_dataset.py \
  --manifest ./epibench_data/epibench_manifest.json \
  --cjkvi-ids ./cjkvi_ids.txt \
  --out-dir ./training_data \
  --workers 4
```

This creates:
- `./training_data/epibench_train64_clean.npz` (`133,845` deduplicated glyphs across 9 compendium families, 46 books, `12,895` headwords, with whole-family `Val-A` = `TE00003 + TE00006 + TE00007` pre-marked)
- `./training_data/epibench_eval64.npz` (`600` CrossBook + `300` PhysDeg raw & chromatic-close queries)

---

## Step 2 — Train on Google Colab GPU (`tinygrad 0.14+`)

Install `tinygrad` (no PyTorch, CUDA toolkit headers, or ONNX required on Colab GPU runtimes):

```bash
pip install "tinygrad>=0.14.0" numpy
```

### A. 7-Family Leak-Free Validation Run (Selects Best Checkpoint on Held-Out `Val-A`)

```bash
# RepVGG-Tiny (~57 min on T4 / ~12 min on L4/A100)
DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch repvgg_tiny \
  --epochs 25 --steps-per-epoch 750 --P 32 --K 4 \
  --out-dir ./runs/repvgg_7f

# ConvNeXtV2-Micro (~70 min on T4 / ~16 min on L4/A100)
DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch convnextv2_micro \
  --epochs 25 --steps-per-epoch 750 --P 32 --K 4 \
  --out-dir ./runs/convnextv2_7f
```

### B. Full 9-Family Release Training (`--use-all-train`, Still Strictly Zero-Leakage Against `TE00002`/`TE00004`/`TE00005`)

```bash
# RepVGG-Tiny (All-9 families)
DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch repvgg_tiny \
  --use-all-train \
  --epochs 25 --steps-per-epoch 750 --P 32 --K 4 \
  --out-dir ./runs/repvgg_all9

# ConvNeXtV2-Micro (All-9 families)
DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch convnextv2_micro \
  --use-all-train \
  --epochs 25 --steps-per-epoch 750 --P 32 --K 4 \
  --out-dir ./runs/convnextv2_all9
```

---

## Step 3 — Fold & Export Compact `int8` Edge Models (Pure NumPy, CPU)

`training/export_epinet.py` runs with **only `numpy`** (no `tinygrad` or GPU needed):
- For **`RepVGG-Tiny`**, it algebraically folds `rbr_3x3 + pad(rbr_1x1) + identity` into 12 exact branchless `conv3x3` layers and applies per-output-channel symmetric `int8` quantization (`1.50 MB`).
- For **`ConvNeXtV2-Micro`** (and other non-RepVGG architectures), it auto-detects the generic structure and applies per-output-channel symmetric `int8` quantization (`1.87 MB`).

```bash
# Fold + quantize RepVGG-Tiny -> ./models/repvgg_tiny_all9_folded_int8.safetensors (1.50 MB)
python3 training/export_epinet.py \
  ./runs/repvgg_all9/best_encoder.safetensors \
  ./models/repvgg_tiny_all9 \
  --formats int8

# Quantize ConvNeXtV2-Micro -> ./models/convnextv2_micro_all9_int8.safetensors (1.87 MB)
python3 training/export_epinet.py \
  ./runs/convnextv2_all9/best_encoder.safetensors \
  ./models/convnextv2_micro_all9 \
  --formats int8
```

---

## Step 4 — Evaluate Standalone, MRL Ensemble & Hybrid Fusion on EpiBench

```bash
python3 training/eval_hybrid_fusion.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --epidx-cb ./epibench_results/epidx004_cb600_top200.json \
  --epidx-pd ./epibench_results/epidx004_pd300_top200.json \
  --emb RepVGG_All9=./runs/repvgg_all9/embeddings_fp16.npz \
        ConvNeXtV2_All9=./runs/convnextv2_all9/embeddings_fp16.npz \
  --out-json ./epibench_results/final_all9_report.json
```

---

## Step 5 — Deploy in Pure-Rust `epigraphy-rs` (Zero Python / Zero ONNX / Zero GPU)

Pre-exported `v0.18.0` checkpoints ship directly in `models/` (`models/epinet_repvgg_tiny_int8.safetensors` at `1.50 MB` and `models/epinet_convnextv2_micro_int8.safetensors` at `1.87 MB`). Build the compact `EPIN0001` `int8` neural sidecar index (`~17 MB` for `133,845` glyphs) and query either in **Hybrid `EPIDX004 + EpiNet`** mode or `--neural-only` (~5 ms pure neural search) directly inside `epigraphy-rs`:

```bash
# 1. Build compact EPIN0001 int8 neural sidecar index once from CODH ZIPs
epigraphy-rs build-neural-index \
  --model ./models/epinet_repvgg_tiny_int8.safetensors \
  --zips ./codh_zips/TE*.zip \
  --out ./codh_repvgg.epin --dedup-identical

# 2. Query in Hybrid EPIDX004 + EpiNet mode (pure Rust, CPU-only, sub-second)
#    Add --neural-only for pure ~5 ms neural search, or pass both models for 2-model ensemble!
epigraphy-rs query-index \
  --index ./codh_full.epidx \
  --neural-model ./models/epinet_repvgg_tiny_int8.safetensors \
  --neural-index ./codh_repvgg.epin \
  --neural-weight 0.78 \
  --query crops/glyph_1.png \
  --tri-binarize --drop-border-components \
  --angles -8,0,8 --zscore-books --merge-variants \
  --top 50 --json-out hybrid_results.json --sheet-out hybrid_sheet.png
```

See [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) for the full `v0.18.0` benchmark tables comparing Model-Free `EPIDX004`, Tiny Neural `EpiNet`, and Hybrid `EPIDX004 + EpiNet` on `EpiBench-CrossBook-600` and `EpiBench-PhysDeg-300`.
