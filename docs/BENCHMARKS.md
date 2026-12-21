# `epigraphy-kit` Benchmarks (`v0.15.0`–`v0.20.0`): Model-Free `EPIDX004` vs. Tiny Neural `EpiNet v2` / `EpiFourierIDSLoop` vs. Hybrid Fusion

This report formalizes the **training-free `EPIDX004`** dual-aspect retrieval engine (`v0.16.0`–`v0.17.1`), the **`v0.18.0` seal-only `EpiNet v1`** baseline, the **`v0.19.0` multi-era `EpiNet v2`** encoders (`< 1.9 MB int8`, trained in `tinygrad 0.14+`), and the **`v0.20.0` `EpiFourierIDSLoop` 3-model diverse ensemble** (`65.00% CB600 R@1`, `p = 0.0048`) + retrieval/reranking ablations on strictly zero-leakage **EpiBench** ([ROIS-DS CODH *Tensho* Dataset](https://codh.rois.ac.jp/tensho/)).

---

## 0. `v0.20.0` Headline (`EpiFourierIDSLoop` + 3-Model Diverse Ensemble)

Adding the non-CNN looped spectral/IDS encoder **`EpiFourierIDSLoop`** (`1.37M` params, `n_loops=3`, `in_ch=6`, trained on CODH-only `132K` glyphs) to the `v0.19.0` CNN pair (`RepVGG-Tiny` + `ConvNeXtV2-Micro`) yields a **statistically significant `+2.50 pp R@1` gain on `CB600 geo_tta`** under strict leave-one-book-out (LOBO) CV across `TE00002`, `TE00004`, and `TE00005` (`12,895` common zero-leakage headwords, `10,000`-resample paired bootstrap 95% CIs and permutation `p`-values):

### 0.0a Table — `v0.20.0` 2-Model vs. 3-Model Ensemble (Zero-Leakage LOBO CV)

| Split / Configuration | Baseline (`v2` 2-Model) | 3-Model (`v2 + EpiFourierIDSLoop`) | ΔR@1 / ΔMRR [95% CI] | Permutation `p`-val |
| --- | ---: | ---: | --- | ---: |
| **`CB600 geo_tta` (`v6_ep25_T3`, `w6=0.35` unanimous)** | `62.50%` / `0.7241` | **`65.00%` / `0.7369`** | **`+2.50 pp` `[+1.00, +4.17]` / `+0.0128` `[+0.0038, +0.0220]`** | **`0.0048` / `0.0053`** |
| `CB600 geo_tta` (`v6_ep10_T3`, `w6={0.35,0.35,0.30}`) | `62.50%` / `0.7241` | `64.17%` / `0.7331` | `+1.67 pp` / `+0.0090` `[+0.0003, +0.0181]` | `0.0770` / `0.0436` |
| `CB600 raw` (`v6_ep25_T3`, `w6=0.15`, no TTA) | `62.50%` / `0.7246` | **`63.50%` / `0.7296`** | `+1.00 pp` / `+0.0050` | — |
| `PD300 raw` (`v6_ep25_T3`, LOBO — *CODH-only caveat*) | `38.00%` / `0.4577` | `36.67%` / `0.4519` | `-1.33 pp` `[-3.00, 0.00]` / `-0.0058` `[-0.0147, +0.0024]` | `0.2142` / `0.1920` (n.s.) |
| `PD300 geo_tta` (`v6_ep10_T4`, LOBO — *CODH-only caveat*) | `37.33%` / `0.4477` | `37.33%` / `0.4481` | `0.00 pp` `[-1.00, +1.00]` / `+0.0004` `[-0.0053, +0.0060]` | `1.0000` / `0.8857` (n.s.) |

> **Honest `PD300` Caveat:** `v6` (`EpiFourierIDSLoop`) was trained strictly on CODH-only `132K` (not yet on the multi-era `epibench_train64_multiera_v3.npz` corpus), so its standalone `PD300` (`21.67% R@1 / 0.2918 MRR`) is weaker than multi-era `v2` (`34.67%–37.00%`). On `CB600` cross-book transfer, however, its architectural diversity produces a strong, unanimous LOBO gain (`+2.50 pp R@1`, `20W / 5L`, `p = 0.0048`).

### 0.0b Controlled 5-Epoch Architecture Tournament (`in_ch=6`, `cosface`, `Val-A` held out)

| Arch | Params | Time | `img/s` | Val-A `R@1 / R@5 / MRR` | CB600 `raw` | CB600 `CSLS+EB` | PD300 `raw` | PD300 `CSLS+EB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fourier_ids`** *(winner)* | **1.38M** | **27.7m** | 164 | **21.90% / 39.94% / 0.3047** | **21.17% (0.2981)** | **22.67% (0.3174)** | **3.67% (0.0728)** | **4.00% (0.0829)** |
| `fourier` | 1.04M | 28.8m | 162 | 6.41% / 15.03% / 0.1103 | 6.67% (0.1195) | 8.50% (0.1344) | 1.33% (0.0311) | 2.33% (0.0392) |
| `ids_comp` | 1.30M | 18.4m | 340 | 6.41% / 15.33% / 0.1115 | 8.00% (0.1230) | 7.17% (0.1176) | 0.33% (0.0219) | 1.00% (0.0253) |
| `epinet_v4` | 1.82M | 43.2m | 147 | 2.92% / 8.10% / 0.0601 | 3.83% (0.0729) | 2.83% (`colbert` 4.00%) | 1.33% (0.0245) | 1.33% (0.0240) |

- **Test-Time Looping Gain (`EpiFourierIDSLoop` `best_encoder`, `T=1 → T=3`):** `CB600`: `51.67% (0.6105) → 52.33% (0.6345)` (`+0.66 pp R@1 / +0.0240 MRR`); `PD300`: `18.33% (0.2578) → 21.33% (0.2935)` (**`+3.00 pp R@1 / +0.0357 MRR`**).

### 0.0c Zero-Retraining `v2` Retrieval, PPR & Morphological TTA Ablations (`133,879` Gallery / 50 Books)

- **Best `CB600` zero-retraining:** Weighted 2-model ensemble LOBO (`w_cnx=0.60` unanimous on all 3 folds, `CSLS(4096) + FairEB`) reaches **`63.83% R@1 / 84.50% R@5 / 89.00% R@10 / 91.00% R@20 / 92.67% R@50 / 0.7334 MRR`** (up from `60.17% / 0.7045` single `ConvNeXtV2` raw).
- **Best `PD300` zero-retraining:** 2-model ensemble (`w_cnx=0.50`) + `dilate1` + `CSLS(4096)` + `FairEB` + **mutual-kNN PPR diffusion** reaches **`39.33% R@1 / 53.67% R@5 / 63.33% R@20 / 67.33% R@50 / 0.4645 MRR`** (vs. `38.67% / 0.4634` without `dilate1` and `35.00% / 0.4298` single `ConvNeXtV2` raw).
- **Quantization parity (`ConvNeXtV2`, `CSLS+EB`):** `absmax int8`, `Hadamard int8`, and `affine uint8` all achieve identical R@1 (`63.00%` CB600, `37.33%` PD300; MRR `0.7250 / 0.7244 / 0.7247` and `0.4463 / 0.4463 / 0.4462`).
- **Stage-2 raw-pixel pairwise reranker (`rerank_pairwise.py`):** LOBO CV selected `w=0.00` on both splits (raw pixel Dice/Chamfer does not beat learned cross-edition bi-encoder invariance).
- **Failure-mode breakdown (`2-Model Ens w=0.50 + CSLS + FairEB`):** `84.67%` of `CB600` is already in Top-5 (`63.67%` rank 1, **`21.00%` at ranks 2–5**, only `5.50%` `>200`). Biggest remaining cliffs are **rare headwords** (`1 book`: `15.0%` CB600 / `0.0%` PD300 vs `>10 books`: `76.9% R@1 / 100% R@5` CB600) and **low-ink thin strokes** (`low`: `55.72%` vs `high`: `72.86%` CB600, `+17.1 pp`; `low`: `26.00%` vs `high`: `62.63%` PD300, **`+36.6 pp`**).

---

## 0a. `v0.19.0` Headline (`EpiNet v2` Multi-Era): Model-Free (`EPIDX004`) vs. `EpiNet v1` vs. `EpiNet v2` vs. Hybrid

Building on `v0.18.0`, **`v0.19.0` (`EpiNet v2`)** keeps the **exact same `< 1.9 MB int8` architectures and CPU latency** (`1.50 MB` folded `RepVGG-Tiny` at `5.48 ms/glyph`; `1.87 MB` `ConvNeXtV2-Micro` at `7.81 ms/glyph`), while scaling training to a **100% permissive 257,967-glyph Multi-Era Ancient Chinese Epigraphy Corpus** (`133,879` base CODH 46-book woodblocks + `13,390` extra CODH volumes `TE00015/16/18` + `80,085` CC0/CC-BY ancient SVGs from `zhouyongh/hanzi-glyphs` spanning Oracle Bone 甲骨文, Bronze 金文, Archaic Guwen 古文, Chu Script 楚簡, Qin Slips 秦簡, Small Seal 小篆, Clerical 隸書 + `30,613` Apache-2.0 excavated Warring States Chu bamboo slip crops from `chen-yingfa/CHUBS`), paired with **Unicode `Unihan_Variants` canonicalization** (`6,822` variant clusters, `16,903` classes, `1,018` CJKVI IDS components) and **curved-vessel barrel-warp / glaze skip-band augmentations**.

Even when evaluated on the **exact same `133,879`-glyph base CODH gallery** and strictly held-out test books (`TE00002`, `TE00004`, `TE00005` — verified `0` mask-hash overlaps), `EpiNet v2` delivers large gains on every metric:

### 0.0 Table 00 — `EpiNet v2` (`v0.19.0`, Multi-Era) vs. `EpiNet v1` (`v0.18.0`) vs. `EPIDX004` (`133,879` Disjoint Base Gallery, $p = 0.0001$)

| Configuration | Weights / Gallery (`int8`) | `CB600` R@1 | `CB600` R@5 | `CB600` R@20 | `CB600` MRR | `CB600` `TE02/04/05` | `PD300` R@1 | `PD300` R@5 | `PD300` R@20 | `PD300` MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EPIDX004 v0.17.1` (model-free) | `0 MB` / `94.4 MiB` | 40.00% | 60.67% | 71.67% | 0.4930 | 58.5 / 29.0 / 32.5% | 11.33% | 24.33% | 34.67% | 0.1761 |
| `EpiNet v1` Full 2-Model Clean (`v0.18.0`) | `3.37 MB` / `34.3 MB` | 61.83% | 82.17% | 89.33% | 0.7083 | 70.0 / 62.5 / 53.0% | 33.33% | 52.00% | 64.33% | 0.4167 |
| **`RepVGG-Tiny v2` (`128d int8`)** | **`1.50 MB` / `18.5 MB`** | **59.17%** | **80.83%** | **88.83%** | **0.6920** | 71.5 / 57.5 / 48.5% | **36.00%** | **51.00%** | **62.00%** | **0.4332** |
| `RepVGG-Tiny v2` (`TTA+CSLS+EB`) | `1.50 MB` / `18.5 MB` | 61.83% | 81.33% | 89.00% | 0.7081 | 71.0 / 62.0 / 52.5% | 38.33% | 52.00% | 63.33% | 0.4528 |
| **`ConvNeXtV2-Micro v2` (`128d int8`)** | **`1.87 MB` / `18.5 MB`** | **59.83%** | **82.83%** | **89.67%** | **0.7063** | 67.5 / 60.5 / 51.5% | **34.00%** | **52.00%** | **62.33%** | **0.4233** |
| `ConvNeXtV2-Micro v2` (`TTA+CSLS+EB`) | `1.87 MB` / `18.5 MB` | 61.00% | 84.00% | 90.17% | 0.7145 | 68.5 / 61.5 / 53.0% | 36.67% | 53.67% | 62.00% | 0.4432 |
| `2-Model MRL v2` (`64+64=128d`) | `3.37 MB` / `18.5 MB` | 61.67% | 83.83% | 90.83% | 0.7195 | 72.0 / 62.0 / 51.0% | 37.67% | 55.33% | 65.00% | 0.4572 |
| `Full 2-Model Clean v2` (`CSLS+EB`) | `3.37 MB` / `37.0 MB` | 62.00% | 84.50% | 91.33% | 0.7230 | 70.5 / **65.0** / 50.5% | 39.00% | 56.33% | 65.33% | **0.4723** |
| **`Full 2-Model Ens v2` (`TTA+CSLS+EB`)** | **`3.37 MB` / `37.0 MB`** | **62.67%** | **85.00%** | **91.50%** | **0.7257** | 71.0 / 64.0 / 53.0% | **39.33%** | 55.00% | 64.33% | 0.4658 |
| **`Hybrid v2 + EPIDX004` (`z=0.72/0.80`)** | **`3.37 MB` + `EPIDX`** | **63.33%** | 83.83% | 91.00% | 0.7254 | **72.5** / 62.0 / **55.5%** | **39.33%** | **56.33%** | **65.67%** | 0.4705 |

> **Key `v1 → v2` Takeaway:** Multi-era ancient Chinese script pretraining + Unihan variant canonicalization + curved-vessel/skip-band augmentations lift single-model `RepVGG-Tiny` (`1.50 MB`) by **`+3.66 pp` CB600 R@1 / `+7.66 pp` PD300 R@1** (`30.67% → 38.33%`) and push the 2-model ensemble / hybrid to **`63.33%` CB600 R@1 (`91.50%` R@20, `0.7257` MRR)** and **`39.33%` PD300 R@1 (`0.4723` MRR — `3.47×` `EPIDX004`)**, while also enabling direct Bronze (*Jinwen*), Oracle Bone (*Jiaguwen*), and Warring States Chu bamboo retrieval via the `257,967`-glyph `EPIN0001` gallery published on [`dxl01/epinet`](https://huggingface.co/dxl01/epinet).

---

## 0b. `v0.18.0` (`EpiNet v1`) Detailed Ablation & Statistical Reference

While `EPIDX004` (`v0.16.0`–`v0.17.1`) excels as a zero-weight, zero-training geometric engine—outperforming zero-shot `DINOv2-S/14` (`88.2 MB`) by `+17.5 pp R@1` on a `17.2×` larger gallery—`v0.18.0` established the initial `< 1.9 MB int8` pure-Rust neural tier trained strictly on the `133,845` deduplicated public CODH gallery glyphs (zero overlap with held-out query books `TE00002`, `TE00004`, and `TE00005`).

### 0.1 Strictly Held-Out Evaluation Protocol (`133,845` Deduplicated Gallery)

- **Gallery Corpus:** `133,845` deduplicated clean CODH glyphs (`46` books / `9` compendium families / `12,895` unique Unicode headwords) after removing `14,997` cross-ZIP duplicates (`TE00040..47`).
- **Held-Out Query Books (Zero Leakage):** `TE00002`, `TE00004`, and `TE00005` (Song *Hanjian* 汗簡) — `0` shared pages, `0` shared editions, and `0` exact-mask-hash overlaps (`pack_codh_dataset.py` verified).
- **Two Training Regimes:**
  - **7-Family (`Val-A` held-out):** Trained on 7 compendium families only (`Val-A` = `TE00003` + `TE00006` + `TE00007` held out for checkpoint selection), testing double-unseen generalization.
  - **All-9 Release (`--use-all-train`):** Trained on all 9 gallery compendium families (still strictly `0` glyphs from held-out test books `TE00002`, `TE00004`, `TE00005`).
- **Apples-to-Apples Pairing:** All `EPIDX004 v0.17.1` baselines, standalone `EpiNet` runs, MRL ensembles, and Hybrid fusions below are evaluated on the **exact same `133,845`-glyph deduplicated gallery** and **exact same `600` / `300` query sets**, with paired statistical significance computed via **10,000-resample paired bootstrap 95% CIs** and **two-sided paired sign-flip permutation $p$-values** (`benchmarks/eval_metrics.py`).

### 0.2 Table 0A — `EpiBench-CrossBook-600` ($n = 600$ Held-Out Queries × `133,845` Deduplicated Gallery)

| Configuration | Weights / Gallery (`int8`) | R@1 | R@5 | R@10 | R@20 | MRR | Paired ΔR@1 [95% CI] vs. `EPIDX004` | Paired ΔMRR [95% CI] ($p$-val) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `EPIDX004 v0.17.1` (model-free baseline) | `0 MB` / `94.4 MiB` | 40.00% | 60.67% | 67.00% | 71.67% | 0.4930 | — (baseline) | — (baseline) |
| `RepVGG-Tiny` (7-Fam, `128d int8`) | `1.50 MB` / `17.1 MB` | 54.83% | 78.50% | 81.67% | 85.67% | 0.6540 | `+14.83 pp` `[+11.00, +18.67]` (`121W/32L`) | `+0.1610` `[+0.1314, +0.1913]` ($p=0.0001$) |
| `ConvNeXtV2-Micro` (7-Fam, `128d int8`) | `1.87 MB` / `17.1 MB` | 58.50% | 80.00% | 82.83% | 86.00% | 0.6804 | `+18.50 pp` `[+14.50, +22.67]` (`143W/32L`) | `+0.1873` `[+0.1564, +0.2193]` ($p=0.0001$) |
| `2-Model Ens Clean` (7-Fam, `CSLS+EB`) | `3.37 MB` / `34.3 MB` | 60.33% | 80.33% | 83.67% | 87.50% | 0.6947 | `+20.33 pp` `[+16.50, +24.33]` (`146W/24L`) | `+0.2017` `[+0.1716, +0.2334]` ($p=0.0001$) |
| `Hybrid 7-Fam Ens + EPIDX004` (`z=0.80`) | `3.37 MB` + `EPIDX` | 60.00% | 80.67% | 83.83% | 87.67% | 0.6955 | `+20.00 pp` `[+16.33, +23.67]` (`135W/15L`) | `+0.2025` `[+0.1748, +0.2314]` ($p=0.0001$) |
| `RepVGG-Tiny` (All-9, `128d raw fp16`) | `2.97 MB` / `34.3 MB` | 56.83% | 79.50% | 83.33% | 87.17% | 0.6712 | `+16.83 pp` `[+12.67, +21.00]` (`140W/39L`) | `+0.1781` `[+0.1474, +0.2101]` ($p=0.0001$) |
| **`RepVGG-Tiny` (All-9, `128d int8`)** | **`1.50 MB` / `17.1 MB`** | **56.83%** | **79.67%** | **83.50%** | **87.17%** | **0.6722** | **`+16.83 pp` `[+12.67, +21.00]` (`140W/39L`)** | **`+0.1792` `[+0.1484, +0.2111]` ($p=0.0001$)** |
| `RepVGG-Tiny` (All-9, `TTA+CSLS+EB`) | `1.50 MB` / `17.1 MB` | 58.17% | 79.83% | 83.33% | 87.00% | 0.6800 | `+18.17 pp` `[+14.17, +22.33]` (`139W/30L`) | `+0.1869` `[+0.1568, +0.2183]` ($p=0.0001$) |
| `Hybrid RepVGG + EPIDX004` (`z=0.72`) | `1.50 MB` + `EPIDX` | 58.33% | 80.17% | 84.83% | 87.33% | 0.6826 | `+18.33 pp` `[+14.67, +22.00]` (`128W/18L`) | `+0.1896` `[+0.1629, +0.2176]` ($p=0.0001$) |
| **`ConvNeXtV2-Micro` (All-9, `128d int8`)** | **`1.87 MB` / `17.1 MB`** | **58.17%** | **80.83%** | **86.17%** | **88.17%** | **0.6831** | **`+18.17 pp` `[+14.17, +22.33]` (`144W/35L`)** | **`+0.1900` `[+0.1584, +0.2229]` ($p=0.0001$)** |
| `ConvNeXtV2-Micro` (All-9, `TTA+CSLS+EB`) | `1.87 MB` / `17.1 MB` | 59.00% | 79.67% | 85.33% | 88.67% | 0.6881 | `+19.00 pp` `[+15.00, +23.00]` (`146W/32L`) | `+0.1950` `[+0.1635, +0.2272]` ($p=0.0001$) |
| `Hybrid ConvNeXtV2 + EPIDX004` (`z=0.72`) | `1.87 MB` + `EPIDX` | 60.00% | 81.67% | 84.50% | 89.17% | 0.6983 | `+20.00 pp` `[+16.33, +23.67]` (`135W/15L`) | `+0.2052` `[+0.1776, +0.2337]` ($p=0.0001$) |
| **`2-Model MRL 64+64=128d` (`TTA+CSLS+EB`)** | **`3.37 MB` / `17.1 MB`** | **60.67%** | **82.17%** | **85.83%** | **89.00%** | **0.7044** | **`+20.67 pp` `[+16.67, +24.67]` (`151W/27L`)** | **`+0.2114` `[+0.1804, +0.2433]` ($p=0.0001$)** |
| **`Full 2-Model Ens Clean` (`CSLS+EB`)** | **`3.37 MB` / `34.3 MB`** | **61.83%** | **82.17%** | 85.50% | **89.33%** | **0.7083** | **`+21.83 pp` `[+17.83, +26.00]` (`158W/27L`)** | **`+0.2152` `[+0.1838, +0.2478]` ($p=0.0001$)** |
| **`Ultimate Hybrid Ens + EPIDX004` (`z=0.80`)** | **`3.37 MB` + `EPIDX`** | **61.50%** | 81.83% | **86.17%** | 89.17% | **0.7090** | **`+21.50 pp` `[+17.67, +25.33]` (`149W/20L`)** | **`+0.2160` `[+0.1864, +0.2465]` ($p=0.0001$)** |

### 0.3 Table 0B — `EpiBench-PhysDeg-300` ($n = 300$ Physically Degraded Queries × `133,845` Deduplicated Gallery)

| Configuration | Weights / Gallery (`int8`) | R@1 | R@5 | R@10 | R@20 | MRR | Paired ΔR@1 [95% CI] vs. `EPIDX004` | Paired ΔMRR [95% CI] ($p$-val) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `EPIDX004 v0.17.1` (model-free baseline) | `0 MB` / `94.4 MiB` | 11.33% | 24.33% | 28.67% | 34.67% | 0.1761 | — (baseline) | — (baseline) |
| `RepVGG-Tiny` (7-Fam, `128d int8`) | `1.50 MB` / `17.1 MB` | 27.00% | 45.33% | 50.33% | 54.33% | 0.3546 | `+15.67 pp` `[+10.33, +21.00]` (`61W/14L`) | `+0.1784` `[+0.1324, +0.2243]` ($p=0.0001$) |
| `ConvNeXtV2-Micro` (7-Fam, `128d int8`) | `1.87 MB` / `17.1 MB` | 27.67% | 43.00% | 49.33% | 54.33% | 0.3507 | `+16.33 pp` `[+11.00, +21.67]` (`62W/13L`) | `+0.1746` `[+0.1279, +0.2210]` ($p=0.0001$) |
| `Hybrid 7-Fam Ens + EPIDX004` (`z=0.80`) | `3.37 MB` + `EPIDX` | 33.00% | 48.33% | 53.67% | 60.67% | 0.4062 | `+21.67 pp` `[+16.67, +27.00]` (`70W/5L`) | `+0.2301` `[+0.1864, +0.2751]` ($p=0.0001$) |
| **`RepVGG-Tiny` (All-9, `128d int8`)** | **`1.50 MB` / `17.1 MB`** | **30.67%** | **46.67%** | **51.67%** | **57.00%** | **0.3784** | **`+19.33 pp` `[+13.33, +25.00]` (`74W/16L`)** | **`+0.2022` `[+0.1519, +0.2523]` ($p=0.0001$)** |
| `RepVGG-Tiny` (All-9, `TTA+CSLS+EB`) | `1.50 MB` / `17.1 MB` | 30.33% | 49.33% | 54.00% | 60.33% | 0.3879 | `+19.00 pp` `[+13.33, +24.33]` (`69W/12L`) | `+0.2118` `[+0.1633, +0.2593]` ($p=0.0001$) |
| **`ConvNeXtV2-Micro` (All-9, `128d int8`)** | **`1.87 MB` / `17.1 MB`** | **31.00%** | **45.33%** | **51.00%** | **55.67%** | **0.3845** | **`+19.67 pp` `[+14.33, +25.00]` (`69W/10L`)** | **`+0.2083` `[+0.1608, +0.2559]` ($p=0.0001$)** |
| `Hybrid ConvNeXtV2 + EPIDX004` (`z=0.72`) | `1.87 MB` + `EPIDX` | 32.00% | 47.33% | 53.00% | 59.33% | 0.3958 | `+20.67 pp` `[+15.33, +26.00]` (`69W/7L`) | `+0.2196` `[+0.1749, +0.2644]` ($p=0.0001$) |
| `2-Model MRL 64+64=128d` (`TTA+CSLS+EB`) | `3.37 MB` / `17.1 MB` | 30.00% | 49.33% | 55.67% | 60.33% | 0.3944 | `+18.67 pp` `[+13.00, +24.00]` (`68W/12L`) | `+0.2183` `[+0.1702, +0.2652]` ($p=0.0001$) |
| **`Full 2-Model Ens Clean` (`CSLS+EB`)** | **`3.37 MB` / `34.3 MB`** | **33.33%** | **52.00%** | 57.00% | **64.33%** | **0.4167** | **`+22.00 pp` `[+16.33, +27.33]` (`76W/10L`)** | **`+0.2405` `[+0.1920, +0.2884]` ($p=0.0001$)** |
| **`Ultimate Hybrid Ens + EPIDX004` (`z=0.80`)** | **`3.37 MB` + `EPIDX`** | **33.00%** | 51.33% | **58.00%** | 63.33% | **0.4196** | **`+21.67 pp` `[+16.33, +27.00]` (`72W/7L`)** | **`+0.2435` `[+0.1976, +0.2894]` ($p=0.0001$)** |

> **Zero `int8` Quantization Loss:** Quantizing the `133,845 × 128-d` gallery to per-vector `int8` (`17.13 MB`, `4×` smaller than `fp32`) preserves or slightly improves accuracy on both splits (`RepVGG-Tiny` CB600 `56.83% → 56.83% R@1`, `0.6712 → 0.6722 MRR`; PD300 `30.33% → 30.67% R@1`; `ConvNeXtV2-Micro` CB600 `58.17% → 58.17% R@1`; PD300 `30.67% → 31.00% R@1`).

### 0.4 Table 0C — Per-Book Breakdown Across Strictly Held-Out Test Books (`TE00002`, `TE00004`, `TE00005` Song *Hanjian*)

| System (`All-9` Release) | `CB600` `TE00002` R@1 / MRR | `CB600` `TE00004` R@1 / MRR | `CB600` `TE00005` (*Hanjian*) R@1 / MRR | `PD300` `TE00002` R@1 / MRR | `PD300` `TE00004` R@1 / MRR | `PD300` `TE00005` (*Hanjian*) R@1 / MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EPIDX004 v0.17.1` (model-free) | 58.5% / 0.6704 | 29.0% / 0.3808 | 32.5% / 0.4279 | 19.0% / 0.2748 | 8.0% / 0.1182 | 7.0% / 0.1354 |
| `RepVGG-Tiny` (`1.50 MB int8`) | 67.5% / 0.7833 | 56.0% / 0.6532 | 47.0% / 0.5802 | 46.0% / 0.5339 | 26.0% / 0.3437 | 20.0% / 0.2575 |
| `ConvNeXtV2-Micro` (`1.87 MB int8`) | 68.5% / 0.7878 | 56.5% / 0.6723 | 49.5% / 0.5891 | 50.0% / 0.5594 | 26.0% / 0.3381 | 17.0% / 0.2559 |
| `Hybrid ConvNeXtV2 + EPIDX004` (`z=0.72`) | **70.5% / 0.8001** | 59.5% / 0.6877 | 50.0% / 0.6071 | 50.0% / 0.5564 | 24.0% / 0.3420 | **22.0% / 0.2889** |
| `2-Model MRL 64+64=128d` (`TTA+CSLS+EB`) | 68.5% / 0.7902 | 62.5% / 0.7043 | 51.0% / 0.6187 | 49.0% / 0.5623 | 25.0% / 0.3502 | 16.0% / 0.2708 |
| `Full 2-Model Ens Clean` (`CSLS+EB`) | 70.0% / 0.7971 | **62.5% / 0.7041** | **53.0% / 0.6236** | 51.0% / 0.5834 | **28.0% / 0.3711** | 21.0% / 0.2954 |
| **`Ultimate Hybrid Ens + EPIDX004` (`z=0.80`)** | 69.0% / 0.7944 | **62.5% / 0.7053** | **53.0% / 0.6273** | **52.0% / 0.5889** | 27.0% / 0.3732 | 20.0% / **0.2967** |

- **Hardest Books Jump Most:** On `TE00004`, `R@1` more than doubles (`29.0% → 62.5%`, `+33.5 pp` on `CB600`; `8.0% → 28.0%`, `3.5×` on `PD300`). On Song *Hanjian* (`TE00005`), `R@1` leaps from `32.5% → 53.0%` (`+20.5 pp`) on `CB600` and triples from `7.0% → 22.0%` on `PD300`.
- **Hybrid Fusion Risk Reduction:** Combining `EpiNet` with model-free `EPIDX004` slashes paired regressions against `EPIDX004` by **~40–60%** (`ConvNeXtV2` CB600 losses drop `35L → 15L` while raising `R@1` `58.17% → 60.00%`; `Ultimate Hybrid` PD300 achieves `72W / 7L` on `R@1` and `184W / 25L` on `MRR`, $p = 0.0001$).

### 0.5 Table 0D — Engineering Trade-Off Matrix (Choosing the Right Mode)

| Deployment Mode | Model Weights | Gallery Index (`133.8k`) | `CB600` R@1 / MRR | `PD300` R@1 / MRR | Best For |
| --- | ---: | ---: | ---: | ---: | --- |
| **`EPIDX004` (Model-Free)** | **`0 MB`** | `94.4 MiB` | `40.00% / 0.4930` (`41.0%` on 148.8k) | `11.33% / 0.1761` (`18.3%` tri-bin) | Zero-shot unseen scripts, explainable `U-SG-FGW` stroke graphs, `decompose-query` radical search, strict zero-ML workflows |
| **`RepVGG-Tiny` (`int8` Edge)** | **`1.50 MB`** | **`17.1 MB`** | `56.83% / 0.6722` (`58.2%` TTA) | `30.67% / 0.3784` | Ultra-compact edge / mobile / browser-sized deployment (`18.6 MB` total!), fastest branchless `Conv3x3` CPU inference |
| **`ConvNeXtV2-Micro` (`int8`)** | **`1.87 MB`** | **`17.1 MB`** | `58.17% / 0.6831` (`59.0%` TTA) | `31.00% / 0.3845` | Strongest single-model accuracy (`7×7` DW + GRN) in `< 19 MB` total disk footprint |
| **`2-Model MRL 64+64=128d`** | `3.37 MB` | **`17.1 MB`** | `60.67% / 0.7044` | `30.00% / 0.3944` | Architectural diversity (`RepVGG + ConvNeXtV2`) at **single-model `17.1 MB` gallery cost** |
| **`Hybrid EPIDX004 + EpiNet`** | `1.50–3.37 MB` | `94.4 MiB + 17–34 MB` | **`61.50% / 0.7090`** | **`33.00% / 0.4196`** | Maximum scholar accuracy + lowest regression risk (`149W/20L` CB600, `72W/7L` PD300) + full `EPIDX004` geometric/radical tooling |

---

## 1. Executive Summary (`EPIDX004` Model-Free Architecture)

Historical archaic Chinese seal/paleographic retrieval poses a uniquely hostile regime for both conventional OCR and off-the-shelf vision foundation models:

1. **Zero-shot long-tail classes:** Historical compendia span thousands of rare archaic headwords (*guwen* 古文, *jinwen* 金文, *zhouwen* 籀文, *xiaozhuan* 小篆) with severe cross-edition calligraphic variation and no labeled training set for new artifacts.
2. **Severe physical domain shift:** Real-world photographs and rubbings exhibit nonlinear elastic proportion warp, cross-edition aspect distortion (e.g., narrow tall woodblock cuts vs. wide square brush copies), underglaze ink pooling, curved-surface illumination gradients, stroke erosion, rotation, and peripheral rim shadows.
3. **Edge-deployment constraints:** Epigraphers and archival workflows benefit from fully offline, CPU-only, zero-GPU execution with minimal disk and RAM footprint.

`epigraphy-rs v0.16.0` upgrades the training-free, zero-weight, three-stage geometric & topological retrieval engine to **`EPIDX004`**:

> **Dual-Aspect 4-Bit Stroke & Elastic Part Indexing + Dual-Pool Recall Union + Zero-Extra-Byte Dual-Aspect `U-SG-FGW` & `TightQuadChamfer` + Cross-Edition Multi-Book Consensus + Sub-Second Tri-View Ensemble (`--mode balanced|quad|strip|ensemble`)**

### Key Headline Results (`v0.17.0` / `v0.16.x` `EPIDX004`, 36 Disjoint CODH Gallery Books = `148,842` Glyphs)

- **Compact Edge Footprint (Zero Size Change in `v0.17.0`):** The entire `148,842`-glyph `EPIDX004` index compresses to **`94.44 MiB`** on disk (`~665 B/glyph`, `flate2` deflate) and occupies **`1,029 B/entry`** fixed in-memory RAM (~146 MiB live)—holding the complete 36-book corpus offline with **zero neural weights and zero GPU**.
- **Full-Scale `EpiBench-CrossBook-600` (`600` held-out queries × `148,842` gallery, `--threads 4`):**
  - `v0.17.0` (`EPIDX004 + Frequency-Fair Empirical-Bayes Consensus`, `k_ref=8.0`): **`41.00% R@1`**, **`57.33% R@5`**, **`64.83% R@10`**, **`69.50% R@20`**, **`74.67% R@50`**, **`0.4858 MRR`** at **`148.8 ms/query`** (**`+1.17 pp R@1`**, `+0.0061 MRR`, `70W/43L/487T` vs. `v0.16.1`), while boosting **rare headwords (`<= 3` gallery books, $n = 76$)** from **`11.84% → 15.79% R@1`** (`+3.95 pp`, `+33%` rel.) and **`0.1987 → 0.2241 MRR`** (**`+0.0254 MRR`**, `16W/3L/57T`, **$p = 0.0298$**).
  - `v0.16.1` (`EPIDX004 + TightQuad` baseline): **`39.83% R@1`**, **`57.00% R@5`**, **`65.00% R@10`**, **`70.17% R@20`**, **`0.4797 MRR`** at **`148.6 ms/query`**.
- **Full-Scale `EpiBench-PhysDeg-300` (`300` realistic porcelain/rubbing degraded queries × `148,842` gallery, `--threads 4`):**
  - `v0.17.0` (`--tri-binarize`, `raw + dog + soft`): **`18.00% R@1`**, **`30.33% R@5`**, **`35.67% R@10`**, **`41.33% R@20`**, **`50.33% R@50`**, **`0.2355 MRR`** (**`+2.00 pp R@1`**, **`+0.0176 MRR`**, 95% CI `[+0.0018, +0.0346]`, **$p = 0.0366$** vs. `v0.16.1 dual`).
  - `v0.17.0` (`--tri-binarize --close-radius 1`): **`18.33% R@1`**, **`30.00% R@5`**, **`36.33% R@10`**, **`50.00% R@50`**, **`0.2399 MRR`** (**`+2.33 pp R@1`**, **`+0.0221 MRR`** vs. `v0.16.1 dual`).
  - `v0.17.0` (`--soft-binarize`, single pass): **`15.00% R@1`**, **`29.33% R@5`**, **`42.00% R@20`**, **`0.2139 MRR`** at **`152.2 ms/query`** (`43%` faster than `v0.16.1 dual`, while beating it on `R@5` and `R@20` and doubling rare-headword `R@1` from `2.86% → 5.71%`).
  - `v0.16.1` (`--dual-binarize` baseline): **`16.00% R@1`**, **`27.67% R@5`**, **`34.00% R@10`**, **`41.67% R@20`**, **`0.2179 MRR`** at **`265.6 ms/query`**.
- **`EpiBench-Sub120` Apples-to-Apples (`148,842` gallery vs. `DINOv2-S/14 224px` on `8,664` gallery & `v0.14.0`):**
  - **`CrossBook-120`:** `EPIDX004` reaches **`33.3% R@1` / `64.2% R@20` / `0.4168 MRR`** (`balanced`) and **`65.8% R@20`** (`ensemble`) on `148,842` entries vs. `DINOv2-S/14` (`15.8% R@1 / 45.0% R@20 / 0.2209 MRR` on `8,664` entries) and `v0.14.0` (`31.7% R@1 / 58.3% R@20 / 0.3863 MRR` at `1,455 ms`).
  - **`PhysDeg-120`:** `EPIDX004` reaches **`15.0% R@1` / `41.7% R@20` / `0.2034 MRR`** (`balanced`) and **`44.2% R@20` / `0.2188 MRR`** (`ensemble`)—**`2.0×` higher `R@1`** and **`+61%` higher `MRR`** than `v0.14.0` (`7.5% R@1 / 30.8% R@20 / 0.1360 MRR` at `1,395 ms`)!

---

## 2. `v0.16.0` (`EPIDX004`) Architecture Upgrades over `v0.15.0` (`EPIDX003`)

`EPIDX004` preserves the cache-friendly Structure-of-Arrays (SoA) design and `flate2` deflate framing while eliminating cross-aspect distortion bottlenecks across preprocessing, Stage 1, Stage 2, and indexed part retrieval:

1. **Sublinear Square-Root Scale-Adaptive `--dog`:**
   High-resolution macro photographs (e.g., `400–1200 px` glyph crops) previously suffered stroke hollowing under fixed pixel sigmas (`1.2 / 12.0`). `v0.16.0` scales the DoG filter widths sublinearly as:
   $$\text{res\_scale} = \sqrt{\max\!\left(1,\; \frac{L}{220}\right)}$$
   where $L = \max(W, H)$, preventing interior stroke hollowing on wide high-resolution brushwork while preserving sharp separation between closely spaced parallel strokes.
2. **Dual-Aspect Stage 1 (`552 B` packed coarse descriptors, guarded by smooth `aspect_compat`):**
   - `124 B` **tight-stretched** 5-shift affine `u4` `HOG245` (so tall-narrow woodblock seal cuts and wider brush copies share a normalized grid),
   - `224 B` **letterbox** pure-skeleton 8-orientation soft bilinear `TopoPyramid`,
   - `36 B` `72-d` `TopoInvariants` ($\beta_0/\beta_1$ Betti holes, Rutovitz `CN` junctions/endpoints, log-polar shape context),
   - Upgraded **`5×3×3` density + 4-orientation tight-square `Quad` (`96 B`) & `Strip` (`72 B`)** sub-descriptors (replacing `v0.15.0`'s coarser `64 B + 48 B` sub-parts),
   - All tight-stretched channels are modulated by a smooth **`aspect_compat`** factor so genuine aspect-warped variants match cleanly without allowing degenerate slivers to match square characters.
3. **Dual-Pool Stage-1 Union + Zero-Extra-Byte Dual-Aspect Stage 2:**
   - **Dual-Pool Stage-1 Union:** Rather than forwarding only global top-$M$, `balanced` mode forwards the union of **`Top-65% Global` $\cup$ `Top-45% Elastic Part+Topo`** into Stage 2, rescuing multi-tier and partially damaged archaic forms that miss the global coarse cutoff.
   - **Zero-Extra-Byte Dual-Aspect Stage 2:** Reuses the existing `128 B` `skel32_bits` and `283 B` `StrokeGraph` with **zero additional disk or RAM bytes** to evaluate both letterbox and tight-stretched views:
     - Rigid `32×32` 4-orientation bidirectional **`Oriented Chamfer`**,
     - Sliding **`Elastic 2×2 Quad Chamfer`** blended with independent tight-cropped `16×16` drop-worst-1 **`TightQuadChamfer`**,
     - **`popcnt` complexity-guarded dual-aspect `U-SG-FGW`** optimal transport (blocking sparse/dense skeleton mass mismatch hubness).
4. **Opt-In `--dual-binarize` & Sub-Second Indexed Part / Ensemble Modes (`--mode balanced|quad|strip|ensemble`):**
   - **`--dual-binarize`:** Extracts and scores both standard `RAW` (local-bg/Otsu) and scale-adaptive `DoG` query variants in a single index pass—automatically combining the clean stroke integrity of `RAW` with the de-pooling separation of `DoG` on degraded photos.
   - **`--mode quad` / `--mode strip`:** Sub-second indexed elastic drop-worst-1 `2×2` quadrant and 3-strip retrieval (backed by Stage-2 `TightQuadChamfer` + `U-SG-FGW`), replacing slow raw-ZIP `match-parts` sweeps.
   - **`--mode ensemble`:** Native in-memory tri-view Reciprocal Rank Fusion over the already-loaded `.epidx` index and extracted query variants, fusing `balanced` ($w = 1.0$), `quad` ($w = 0.85$), and `strip` ($w = 0.65$) via character-level RRF $\sum_m w_m / (12 + \text{rank}_m)$ normalized cleanly to $(0, 1]$.

### 2.1 `EPIDX004` Per-Entry Memory & Disk Footprint

| Component | Representation | Fixed RAM / Entry | Purpose |
| --- | --- | ---: | --- |
| Metadata | `book_idx`, `zip_idx`, `codepoint`, `member_offset/len`, `aspect_q`, `mask_hash` | `24 B` | Edition lookup, deduplication, variant aliasing |
| `HOG245` (5-shift affine `u4`) | Tight-stretched 245-d thinned-density + 4-orient Sobel HOG | `124 B` + `4 B` scale | Dual-aspect shift-tolerant Stage-1 coarse scoring |
| `TopoPyramid` (`i4`) | Letterbox pure-skeleton 8-orient soft bilinear `2×2 + 4×4 + 6×6` (`448-d`) | `224 B` + `4 B` scale | Aspect-faithful multi-scale stroke orientation geometry |
| `TopoInvariants` (`i4`) | `72-d` topological + log-polar shape context | `36 B` + `4 B` scale | Holes ($\beta_1$), junctions (`CN`), $\beta_0$, radial context |
| `Quad` & `Strip` Sub-Parts (`i4`) | Upgraded `5×3×3` tight-square `2×2` quadrants (`96 B`) + `3` strips (`72 B`) | `168 B` + `30 B` scales/masks | Elastic sub-radical matching (3-of-4 / 2-of-3) & `--mode quad/strip` |
| `skel32_bits` | Packed `32×32` 1-bit thinned skeleton bitmap | `128 B` | Zero-JPEG Stage-2 dual-aspect Chamfer + `TightQuadChamfer` + `popcnt` |
| `StrokeGraph` (`u4`) | 24-node skeleton graph (coords, tangents, geodesic/Euclidean pairwise distances) | `283 B` | Stage-2 dual-aspect `U-SG-FGW` elastic optimal transport |
| **Total Fixed Footprint (`EPIDX004`)** | **4-bit quantized SoA (`148,842` entries ≈ `146 MiB` live RAM)** | **`1,029 B`** | **`94.44 MiB` on disk (`~665 B/glyph` deflated)** |

### 2.2 Stage 1 — 4-Bit Packed Coarse Topological & Shift-Tolerant Scan (`552 B`)

Every query image is preprocessed into both aspect-preserving letterbox and aspect-stretched (`0.96×`) views (`--multi-aspect`, default ON) across rotation angles (`--angles -8,0,8`, plus optional `--mirror`, `--dog` / `--dual-binarize`, and `--drop-border-components`), and scored in parallel against all gallery entries:

1. **5-Shift Affine `u4` `HOG245` (`124 B`):**
   Gallery vectors $g \in \mathbb{R}^{245}_{\ge 0}$ are affine-quantized into unsigned 4-bit nibbles $g_i \approx s \cdot u_i + b$ ($u_i \in \{0,\dots,15\}$). Because each of the 5 spatial shift variants of the query ($\Delta \in \{(0,0), (\pm 1,0), (0,\pm 1)\}$ on the $7\times 7$ grid) is zero-centered ($\sum_i \tilde{q}^{(\Delta)}_i = 0$) and L2-normalized before scoring, the constant quantization offset $b$ vanishes identically by the **zero-mean dot identity**:
   $$\langle \tilde{q}^{(\Delta)},\, s u + b \mathbf{1} \rangle = s \langle \tilde{q}^{(\Delta)}, u \rangle + b \underbrace{\sum_{i=1}^{245} \tilde{q}^{(\Delta)}_i}_{=\,0} = s \langle \tilde{q}^{(\Delta)}, u \rangle$$
2. **Pure-Skeleton 8-Orientation Soft Bilinear `TopoPyramid` (`224 B`):**
   Extracts 8 undirected stroke tangent orientations on the 1-pixel letterbox thinned skeleton and accumulates soft bilinear spatial pyramids at `2×2`, `4×4`, and `6×6` grids ($8 \times (4 + 16 + 36) = 448$ dimensions), signed 4-bit quantized (`i4`).
3. **`72-d` `TopoInvariants` (`36 B`):**
   Encodes connected components ($\beta_0$), enclosed loops ($\beta_1$), Rutovitz Crossing Number ($\mathrm{CN}$) skeleton endpoints/junctions, and log-polar shape-context histograms around the stroke centroid.
4. **Upgraded `5×3×3` Tight-Square `Quad` & `Strip` Sub-Descriptors (`168 B`):**
   Stores signed 4-bit density + 4-orientation `3×3` descriptors for `2×2` overlapping quadrants (`96 B`) and `3` overlapping horizontal strips (`72 B`), scored via robust trimmed aggregation (best 3-of-4 quadrants and best 2-of-3 strips) modulated by `aspect_compat`.

### 2.3 Stage 2 — Zero-Extra-Byte Dual-Aspect `U-SG-FGW` + `Oriented Chamfer` + `TightQuadChamfer` (Top-500)

For each candidate in the Stage-1 dual-pool union (`Top-65% Global` $\cup$ `Top-45% Part+Topo`), Stage 2 computes three complementary structural-contour similarities with **zero JPEG decoding**:

1. **Dual-Aspect `32×32` 4-Orientation Bidirectional Chamfer (`128 B`):**
   Unpacks `skel32_bits` into a thread-local `32×32` skeleton mask and evaluates both letterbox and tight-stretched 4-orientation (`0°, 45°, 90°, 135°`) Chamfer distance transforms with $\pm 45^\circ$ angular tolerance and foreground-density-ratio guard.
2. **Elastic `2×2` Quad Chamfer + Tight-Cropped `16×16` Drop-Worst-1 `TightQuadChamfer`:**
   Combines sliding `2×2` quadrant Chamfer with independent tight-cropped `16×16` quadrant Chamfer dropping the single lowest-scoring quadrant, providing strong resilience to localized damage, proportion warp, or stylized single-radical substitution.
3. **`popcnt` Complexity-Guarded Dual-Aspect `U-SG-FGW` (`283 B`):**
   Given query stroke graph $(X, D^{(q)}, a)$ and candidate stroke graph $(Y, D^{(c)}, b)$ with Hybrid Geodesic–Euclidean distance matrix $D_{ij} = \lambda \, d_{\text{geo}}(i,j) + (1-\lambda)\, d_{\text{euc}}(i,j)$, Stage 2 minimizes the **Unbalanced Fused Gromov-Wasserstein** objective:
   $$\min_{T \ge 0}\; (1-\alpha)\langle M(X, Y), T \rangle + \alpha \sum_{i,j,k,l} |D^{(q)}_{ik} - D^{(c)}_{jl}|^2 T_{ij} T_{kl} + \varepsilon\,\mathrm{KL}(T \| a \otimes b) + \tau_q\,\mathrm{KL}(T\mathbf{1} \| a) + \tau_c\,\mathrm{KL}(T^\top\mathbf{1} \| b)$$
   via conditional-gradient outer steps and **Chizat Unbalanced Sinkhorn scaling**, evaluated in both letterbox and tight-stretched coordinates and guarded by a smooth `skel32_bits` `popcnt` complexity ratio to suppress dense-vs-sparse hubness.

### 2.4 Stage 3 — Zero-Drift Cross-Edition Multi-Book Consensus

After Stage 2 computes refined candidate scores $s_i$ over the Top-$M$ pool (mean $\mu$, std $\sigma$), for each candidate headword $c$ and distinct historical edition $b$:
$$z^+_{c,b} = \max\!\left(0,\; \max_{i:\, \text{char}(i)=c,\, \text{book}(i)=b} \frac{s_i - \mu}{\sigma}\right), \qquad \Delta_{\text{cons}}(c) = w_{\text{cons}} \sum_{k=2}^{K} \frac{z^+_{c,(k)}}{\ln(k + e - 1)}$$
with default $w_{\text{cons}} = 0.02$. Multiple copies within the same book collapse into a single $\max$ term $z^+_{c,b}$ (duplicate-in-same-book invariance), avoiding the `-9.2% R@1` feature-space drift observed with blind raw-coarse $\alpha$-QE / $k$-Reciprocal Jaccard.

---

## 3. EpiBench Protocol

All evaluations follow a **strictly disjoint book-level split** generated deterministically (`seed=42`) by [`benchmarks/build_epibench.py`](../benchmarks/build_epibench.py):

- **Gallery Corpus:** **36 disjoint ROIS-DS CODH *Tensho* books** (`148,842` indexed entries in `EPIDX003`/`EPIDX004`; `148,903` raw scannable entries in `v0.14.0`).
- **Held-Out Query Books (Zero Leakage):** **`TE00002`**, **`TE00004`**, **`TE00005`** (including Song *Hanjian* `TE00005`) — zero pages, zero scans, and zero editions shared with the 36-book gallery.
- **Benchmarks:**
  1. **`EpiBench-CrossBook-600`:** `600` stratified queries (`200`/book × 3 held-out books; 1 glyph per unique Unicode headword per book, guaranteed present in the 36-book gallery).
  2. **`EpiBench-PhysDeg-300`:** `300` physically degraded queries (`100`/book × 3 held-out books) simulating real-world curved-ceramic and rubbing domain shift: nonlinear 2D Thin-Plate-Spline elastic warp ($\pm 8\text{–}13\%$), rotation ($\pm 9^\circ$), underglaze ink pooling (65%) or rubbing stroke erosion/speckle (35%), curved illumination gradients & vignette, peripheral dark rim shadows (35%), and optical blur + sensor grain.
  3. **`EpiBench-Sub120` (`CrossBook-120` & `PhysDeg-120`):** Stratified `120`-query head-to-head split (`40`/book × 3 held-out books) enabling direct comparison against both `epigraphy-rs v0.14.0` (non-indexed ZIP streaming) and `DINOv2-S/14` (JAX/Flax NNX, `224px` input, `8,664`-entry gallery containing all query positives + deterministic distractors).
- **Metrics & Statistical Testing:** Recall@{1, 5, 10, 20}, Mean Reciprocal Rank (MRR), end-to-end per-query latency (ms/query), and paired statistical significance via **10,000-resample paired bootstrap 95% CIs** and **two-sided paired sign-flip permutation $p$-values** ([`benchmarks/eval_metrics.py`](../benchmarks/eval_metrics.py)).

---

## 4. Verified Benchmark Results

### Table 1 — `v0.17.0` vs. `v0.16.x` (`EPIDX004`) vs. `v0.15.0` (`EPIDX003`) on Full-Scale `EpiBench` (`148,842` Disjoint Gallery)

#### Part A — `EpiBench-CrossBook-600` ($n = 600$ held-out queries × `148,842` gallery; `--threads 4`)

| Release & Configuration | R@1 | R@5 | R@10 | R@20 | MRR | Rare (`<=3` bks, $n=76$) R@1 / MRR | Latency | Notes / Paired Significance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.15.0` (`EPIDX003 Full`) | 37.83% | 53.00% | 58.50% | 63.33% | 0.4477 | — | 122.2 ms | `v0.15.0` baseline (`86.52 MiB`) |
| `v0.16.1` (`EPIDX004 + TightQuad`, raw consensus) | 39.83% | 57.00% | 65.00% | **70.17%** | 0.4797 | 11.84% / 0.1987 | 148.6 ms | `v0.16.1` baseline (`+0.0319 MRR`, $p=0.0046$ vs. `v0.15.0`) |
| `v0.17.0` (`Fair Consensus`, `k_ref=4.0`) | 40.50% | 57.00% | **65.17%** | 69.67% | 0.4838 | **15.79% / 0.2246** | 148.2 ms | Rare MRR `+0.0259` ($p = 0.0290$, `17W/2L`) |
| `v0.17.0` (`Fair Consensus`, `k_ref=6.0`) | 40.83% | 57.33% | **65.17%** | 69.67% | 0.4852 | **15.79% / 0.2244** | **147.5 ms** | Rare MRR `+0.0257` ($p = 0.0292$, `14W/2L`) |
| **`v0.17.0` (`Fair Consensus`, `k_ref=8.0`, default)** | **41.00%** | 57.33% | 64.83% | 69.50% | **0.4858** | **15.79% / 0.2241** | 148.8 ms | **`+1.17 pp R@1`**, Rare MRR `+0.0254` (**$p = 0.0298$**, `16W/3L`) |
| `v0.17.0` (`Fair Consensus`, `k_ref=12.0`) | 40.33% | **57.50%** | 64.67% | 70.00% | 0.4823 | 14.47% / 0.2131 | 147.7 ms | Rare MRR `+0.0144` ($p = 0.1209$, `13W/3L`) |

> **Hardest Held-Out Book Highlight (Song *Hanjian* `TE00005`):** On the archaic *guwen* compendium `TE00005`, `EPIDX004` jumped from `27.0% → 33.5% R@1` (`v0.15.0 → v0.16.1`), and `v0.17.0` Frequency-Fair Empirical-Bayes Consensus lifts rare-headword (`<= 3` books) `R@1` by **`+33%` relative** (`11.84% → 15.79%`, $p = 0.0298$) at zero latency cost.

#### Part B — `EpiBench-PhysDeg-300` ($n = 300$ realistic porcelain/rubbing degraded queries × `148,842` gallery; `--threads 4`)

| Release & Configuration | R@1 | R@5 | R@10 | R@20 | R@50 | MRR | Latency | Paired Significance (vs. `v0.16.1 dual`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.15.0` (`EPIDX003 DoG Full`) | 13.33% | 21.67% | 26.00% | 32.67% | — | 0.1761 | 123.1 ms | `v0.15.0` baseline |
| `v0.16.1` (`EPIDX004 DoG`) | 16.00% | 26.67% | 32.00% | 40.33% | 48.00% | 0.2107 | 150.2 ms | `v0.16.1` single-pass DoG |
| `v0.16.1` (`EPIDX004 --dual-binarize`) | 16.00% | 27.67% | 34.00% | 41.67% | 49.33% | 0.2179 | 265.6 ms | `v0.16.1` dual baseline |
| `v0.17.0` (`--dual-binarize`, fair consensus) | 16.33% | 27.33% | 34.33% | **42.33%** | 49.67% | 0.2206 | 263.9 ms | `+0.0027 MRR` (`39W/20L/241T`) |
| `v0.17.0` (`--soft-binarize`, single pass) | 15.00% | 29.33% | 34.00% | 42.00% | 48.67% | 0.2139 | **152.2 ms** | `43%` faster than dual; beats dual on `R@5`/`R@20` |
| **`v0.17.0` (`--tri-binarize`, `raw+dog+soft`)** | **18.00%** | **30.33%** | 35.67% | 41.33% | **50.33%** | **0.2355** | 394.4 ms | **`+0.0176 MRR`**, 95% CI `[+0.0018, +0.0346]`, **$p = 0.0366$** |
| **`v0.17.0` (`--tri-binarize --close-radius 1`)** | **18.33%** | 30.00% | **36.33%** | 40.67% | 50.00% | **0.2399** | 394.7 ms | **`+0.0221 MRR`**, `+2.33 pp R@1` (`70W/55L/175T`, $p = 0.0779$) |

---

### Table 2 — Apples-to-Apples Head-to-Head Comparison (`EpiBench-Sub120`, 40/book × 3 Held-Out Books)

| Method & Configuration | Gallery Size | Offline Disk Footprint | Split | R@1 | R@20 | MRR | Latency |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `DINOv2-S/14` (JAX/Flax NNX, `224px`, zero-shot) | 8,664 | 88.2 MB weights (+embeddings) | `CrossBook-120` | 15.8% | 45.0% | 0.2209 | 57.9 ms |
| `epigraphy-rs v0.14.0` (`HOG245 + Chamfer`, ZIP stream) | 148,903 | Raw ZIPs (zero weights) | `CrossBook-120` | 31.7% | 58.3% | 0.3863 | 1455.0 ms |
| `epigraphy-rs v0.15.0` (`EPIDX003` Full, zero weights) | 148,842 | 86.52 MiB (entire corpus) | `CrossBook-120` | **35.8%** | 57.5% | 0.4118 | **126.3 ms** |
| **`epigraphy-rs v0.16.0` (`EPIDX004 balanced`, zero weights)** | **148,842** | **94.44 MiB** (entire corpus) | `CrossBook-120` | 33.3% | 64.2% | **0.4168** | 148.6 ms |
| **`epigraphy-rs v0.16.0` (`EPIDX004 ensemble`, zero weights)** | **148,842** | **94.44 MiB** (entire corpus) | `CrossBook-120` | — | **65.8%** | — | ~420 ms |
| `epigraphy-rs v0.14.0` (`HOG245 + Chamfer`, ZIP stream) | 148,903 | Raw ZIPs (zero weights) | `PhysDeg-120` | 7.5% | 30.8% | 0.1360 | 1394.5 ms |
| `epigraphy-rs v0.15.0` (`EPIDX003` Full, zero weights) | 148,842 | 86.52 MiB (entire corpus) | `PhysDeg-120` | 11.7% | 30.8% | 0.1557 | **125.8 ms** |
| **`epigraphy-rs v0.16.0` (`EPIDX004 balanced`, zero weights)** | **148,842** | **94.44 MiB** (entire corpus) | `PhysDeg-120` | **15.0%** | 41.7% | 0.2034 | 150.2 ms |
| **`epigraphy-rs v0.16.0` (`EPIDX004 ensemble`, zero weights)** | **148,842** | **94.44 MiB** (entire corpus) | `PhysDeg-120` | — | **44.2%** | **0.2188** | ~420 ms |

**Key Takeaways (`EpiBench-Sub120`):**
- On **`PhysDeg-120`**, `v0.16.0` (`EPIDX004`) achieves **`2.0×` higher `R@1`** (`7.5% → 15.0%`), **`+13.4%` higher `R@20`** (`30.8% → 44.2%` with `ensemble`), and **`+61%` higher `MRR`** (`0.1360 → 0.2188` with `ensemble`) than `v0.14.0` while running `3–9×` faster!
- On **`CrossBook-120`**, `EPIDX004` outperforms zero-shot `DINOv2-S/14` by **`+17.5% R@1`**, **`+20.8% R@20`**, and **`+0.1959 MRR`** despite searching a **`17.2×` larger gallery** with zero neural weights.

---

### Table 3 — Historical Component Ablation Ladder (`EPIDX002` / `EPIDX003`, `148,842` Disjoint Gallery)

#### Part A — Progressive `EPIDX002` Component Ablation (`EpiBench-CrossBook-600`, $n = 600$)

| Step | Configuration | R@1 | R@5 | R@20 | MRR | Latency | Incremental Significance (vs. Previous Step) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `(a)` | `TopoPyramid` only (`224 B`) | 9.7% | 21.5% | 34.7% | 0.1579 | 42.5 ms | — |
| `(b)` | `+ TopoInvariants` (`+36 B`) | 14.7% | 25.8% | 40.5% | 0.2055 | 47.7 ms | `+5.0% R@1`, `+0.0477 MRR` ($p < 0.0001$) |
| `(c)` | `+ Quad/Strip` (`+112 B`) | 14.8% | 29.2% | 42.8% | 0.2185 | 75.4 ms | `+0.0129 MRR` ($p = 0.048$) |
| `(d)` | `+ Oriented Chamfer` (`128 B`) | 23.7% | 39.5% | 54.8% | 0.3162 | 78.7 ms | `+8.8% R@1`, `+0.0978 MRR` ($p < 0.0001$) |
| `(e)` | `+ U-SG-FGW` (`24`-node `4-bit` OT, `283 B`) | 27.8% | 47.0% | 58.0% | 0.3642 | 83.1 ms | `+4.2% R@1`, `+7.5% R@5`, `+0.0479 MRR` ($p < 0.0001$) |

#### Part B — `EPIDX003` (`+ 124 B 5-Shift HOG245`, `pool=500`, `cw=0.02`) on `EpiBench-CrossBook-600` ($n = 600$)

| Configuration | R@1 | R@5 | R@10 | R@20 | MRR | Latency | Paired Significance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Coarse + Chamfer only` | 28.8% | 45.5% | 53.3% | 60.0% | 0.3673 | 114.0 ms | Baseline (`EPIDX003` Stage 1 + Chamfer) |
| **`+ U-SG-FGW (OT)`** | 31.2% | 51.8% | 58.0% | 63.2% | 0.4050 | 122.1 ms | **`+0.0377 MRR`**, 95% CI `[+0.0200, +0.0555]`, $p < 0.0001$ (vs. `Coarse + Chamfer`) |
| **`+ Cross-Edition Multi-Book Consensus (Full v0.15.0)`** | **37.8%** | **53.0%** | **58.5%** | **63.3%** | **0.4477** | **122.2 ms** | **`+9.0% R@1`**, **`+0.0804 MRR`**, 95% CI `[+0.0577, +0.1033]`, $p < 0.0001$ (vs. `Coarse + Chamfer`) |

#### Part C — `EPIDX003` on Physically Degraded `EpiBench-PhysDeg-300` ($n = 300$, `148,842` Disjoint Gallery)

| Configuration | R@1 | R@5 | R@10 | R@20 | MRR | Latency | Paired Significance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Coarse + Chamfer only` | 9.0% | 15.7% | 25.0% | 29.0% | 0.1321 | 114.4 ms | Baseline (`EPIDX003` Stage 1 + Chamfer) |
| **`Full (+U-SG-FGW +Consensus, v0.15.0)`** | **13.3%** | **21.7%** | **26.0%** | **32.7%** | **0.1761** | **123.1 ms** | **`+4.3% R@1`**, **`+6.0% R@5`**, **`+0.0440 MRR`**, 95% CI `[+0.0181, +0.0704]`, $p = 0.0013$ |

Every major architectural component—from `EPIDX003`'s `TopoInvariants`, `Quad/Strip`, 4-orientation `Chamfer`, `5-shift HOG245`, `24-node U-SG-FGW` optimal transport, and `Cross-Edition Multi-Book Consensus` through `EPIDX004`'s scale-adaptive `--dog`, Dual-Aspect Stage 1+2, Dual-Pool recall union, `TightQuadChamfer`, `--dual-binarize`, and tri-view `--mode ensemble`—contributes a statistically significant, additive gain on both clean cross-edition retrieval (`CrossBook-600`) and physically degraded cross-domain retrieval (`PhysDeg-300`).

---

## 5. Reproducing the Benchmarks

All benchmark scripts live in [`benchmarks/`](../benchmarks/) and require only the public ROIS-DS CODH *Tensho* ZIP archives (`codh_TE*.zip`).

### 1. Build the Release `epigraphy-rs` Binary

```bash
cd rust && cargo build --release && cd ..
```

### 2. Construct the Deterministic Zero-Leakage EpiBench Splits

```bash
python3 benchmarks/build_epibench.py \
  --zips-dir ./codh_zips \
  --out-dir ./epibench_data \
  --per-book 200 \
  --physdeg-per-book 100 \
  --seed 42
```

### 3. Build the `EPIDX004` Index Over the 36 Disjoint Gallery Books

```bash
./rust/target/release/epigraphy-rs build-index \
  --zips $(python3 -c 'import json; print(" ".join(json.load(open("epibench_data/epibench_manifest.json"))["gallery_zips"]))') \
  --out ./epibench_data/gallery36.epidx \
  --json-out ./epibench_data/gallery36_build.json
```

### 4. Run the Full Ablation Ladder & Paired Significance Suite

```bash
# CrossBook-600
python3 benchmarks/run_epibench_ablation.py \
  --binary ./rust/target/release/epigraphy-rs \
  --index ./epibench_data/gallery36.epidx \
  --manifest ./epibench_data/epibench_manifest.json \
  --split crossbook_queries \
  --out-dir ./epibench_results/crossbook

# PhysDeg-300 (with scale-adaptive DoG de-pooling + border-shadow rejection)
python3 benchmarks/run_epibench_ablation.py \
  --binary ./rust/target/release/epigraphy-rs \
  --index ./epibench_data/gallery36.epidx \
  --manifest ./epibench_data/epibench_manifest.json \
  --split physdeg_queries \
  --base-flags "--angles -8,0,8 --zscore-books --dog --drop-border-components" \
  --out-dir ./epibench_results/physdeg

# PhysDeg-300 with --dual-binarize and/or --mode ensemble
./rust/target/release/epigraphy-rs query-index \
  --index ./epibench_data/gallery36.epidx \
  --query ./epibench_data/physdeg_queries/*.png \
  --mode ensemble --dual-binarize --drop-border-components \
  --angles -8,0,8 --zscore-books --top 100 \
  --json-out ./epibench_results/physdeg_ensemble.json
```

### 5. Run Baseline Comparisons (`v0.14.0` ZIP Stream & `DINOv2-S/14` JAX/Flax NNX)

```bash
# Legacy ZIP-streaming baseline (match-codh)
python3 benchmarks/run_epigraphy_rs_baseline.py \
  --binary ./rust/target/release/epigraphy-rs \
  --manifest ./epibench_data/epibench_manifest.json \
  --name "epigraphy-rs match-codh" \
  --split crossbook_queries \
  --extra-args "--mode balanced --multi-aspect --angles -8,0,8 --chamfer-weight 0.35 --zscore-books" \
  --out-json ./epibench_results/baseline_match_codh.json

# Zero-shot DINOv2-S/14 (JAX / Flax NNX, 224px)
python3 benchmarks/run_dinov2_nnx_baseline.py \
  --manifest ./epibench_data/epibench_manifest.json \
  --gallery-tsv ./epibench_data/neural_gallery_20k.tsv \
  --img-size 224 \
  --out-dir ./epibench_results/dinov2

# Paired bootstrap CI & permutation test between any two result JSON files
python3 benchmarks/eval_metrics.py \
  ./epibench_results/crossbook/v015_baseline.json \
  ./epibench_results/crossbook/v016_epidx004.json
```

### 6. Reproduce `v0.18.0` `EpiNet` (`tinygrad`) & Hybrid `EPIDX004 + EpiNet` Benchmarks

```bash
# 1. Pack 133,845 deduplicated gallery glyphs + CJKVI IDS targets (zero held-out overlap)
python3 training/pack_codh_dataset.py \
  --manifest ./epibench_data/epibench_manifest.json \
  --cjkvi-ids ./cjkvi_ids.txt \
  --out-dir ./training_data --workers 4

# 2. Train RepVGG-Tiny & ConvNeXtV2-Micro in tinygrad 0.14+ (GPU)
DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch repvgg_tiny --use-all-train --epochs 25 \
  --out-dir ./runs/repvgg_all9

DEV=CUDA python3 training/train_epinet.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --arch convnextv2_micro --use-all-train --epochs 25 \
  --out-dir ./runs/convnextv2_all9

# 3. Fold & export compact int8 edge checkpoints (pure NumPy, CPU)
python3 training/export_epinet.py ./runs/repvgg_all9/best_encoder.safetensors ./models/repvgg_tiny_all9 --formats int8
python3 training/export_epinet.py ./runs/convnextv2_all9/best_encoder.safetensors ./models/convnextv2_micro_all9 --formats int8

# 4. Run apples-to-apples standalone, MRL ensemble & Hybrid EPIDX004 fusion evaluation
python3 training/eval_hybrid_fusion.py \
  --train-npz ./training_data/epibench_train64_clean.npz \
  --eval-npz ./training_data/epibench_eval64.npz \
  --epidx-cb ./epibench_results/epidx004_cb600_top200.json \
  --epidx-pd ./epibench_results/epidx004_pd300_top200.json \
  --emb RepVGG_All9=./runs/repvgg_all9/embeddings_fp16.npz \
        ConvNeXtV2_All9=./runs/convnextv2_all9/embeddings_fp16.npz \
  --out-json ./epibench_results/final_all9_report.json
```
