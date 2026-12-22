# epigraphy-kit

[English](README.md) | **简体中文**

**面向中国古文字（甲骨文 / 金文 / 楚简 / 古文 / 小篆 / 隶书）金石铭文、陶瓷题铭与古籍刻本字形检索的边缘优先 Rust + Python 工具包：内置零权重 `EPIDX004` 双纵横比几何检索、`v0.19.0` `< 1.9 MB int8` 纯 Rust 多时代 `EpiNet v2` 神经与混合检索（基于 `tinygrad 0.14+` 训练，覆盖 25.8 万多时代古文字形）、自动偏旁拆字 + CJKVI IDS 交集检索、免切分 FFT 多通道 ZNCC 整页扫描、原生像素墨色取证、红青叠图与 Wikimedia Commons 单页高清刻本拉取。**

[![CI](https://github.com/dx-li/epigraphy-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/dx-li/epigraphy-kit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Rust 1.78+](https://img.shields.io/badge/rust-1.78+-orange.svg)](https://www.rust-lang.org/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20%E6%A8%A1%E5%9E%8B%E4%B8%8E%E7%B4%A2%E5%BC%95-dxl01%2Fepinet-yellow.svg)](https://huggingface.co/dxl01/epinet)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20%E5%9C%A8%E7%BA%BF%E6%BC%94%E7%A4%BA-dxl01%2Fepigraphy--kit-emerald.svg)](https://huggingface.co/spaces/dxl01/epigraphy-kit)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

> **`v0.20.0` (`EpiFourierIDSLoop` + 三模型异构集成) 亮点：** 在 `v0.19.0` 纯 Rust 双 CNN（`1.50 MB` `RepVGG-Tiny` + `1.87 MB` `ConvNeXtV2-Micro`）基础上加入非卷积循环频谱/IDS 编码器 **`EpiFourierIDSLoop`**（`1.37M` 参数，`1.41 MB int8`，`n_loops=3`，**现已原生移植至纯 Rust**，零 Python / 零 FFT 库，单线程 `~25.4 ms/glyph`，`cos = 0.9999959` 数值对齐；三模型总计 `4.78 MB int8` 全部可离线纯 Rust 运行），在严格零泄漏 `EpiBench-CrossBook-600`（`geo_tta`，三折 LOBO CV 一致选择 `w6=0.35`）上将 Top-1 准确率由 **`62.50%` 提升至 `65.00%`（`+2.50 pp`，MRR `0.7369`，`p = 0.0048`）**；免重训检索增强（`CSLS(4096) + FairEB + PPR`）在 `PD300` 上达到 **`39.33% R@1 / 0.4645 MRR`**（`dilate1`）。完整置信区间及 `v6`（CODH-only `132K`）`PD300` 说明见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。预构建多时代 `EPIN0001` 索引已发布至 [Hugging Face `dxl01/epinet`](https://huggingface.co/dxl01/epinet)，并可在浏览器端免后端体验：[在线演示 Space](https://huggingface.co/spaces/dxl01/epigraphy-kit)。

<p align="center">
  <img src="docs/assets/epinet_v020_architecture.gif" alt="EpiFourierIDSLoop (1.41 MB int8) 架构演示" width="880" />
</p>
<p align="center">
  <img src="docs/assets/epinet_v020_benchmark.gif" alt="v0.17 到 v0.20.0 零泄漏基准进化与 5 轮受控锦标赛" width="880" />
</p>

---

## 项目动机

在古文字释读与器物鉴考中，将器物上风格化的古体题铭（如曲面瓷器彩绘篆书、青铜器铭文、碑刻拓片、朱文印蜕或装饰性变体篆隶）与历史古文字字典刻本（《六书通》《古文四声韵》《积古斋钟鼎彝器款识》、ROIS-DS CODH 篆书数据集等）进行比对时，常规 OCR 与字框切分方案往往会失效：

- **曲面与不均匀光照**：瓷瓶反光、器身曲率与局部阴影造成的亮度梯度往往远超墨迹本身，全局二值化极易丢笔或产生大片黑块。
- **朱砂红印与笔划粗细悬殊**：传统灰度转换会让朱红印蜕在泛黄纸面上对比度骤降；同时，粗重汉印、手绘彩瓷与细刻木版之间的笔宽差异会干扰直接像素相关。
- **古籍刻本版面复杂**：传统篆韵字典常将细密双行小楷释文与较大的篆文、古文字头混排，且伴有界栏残缺、纸张发黄霉斑、墨拓黑块与上下结构离析，基于连通域的切字算法容易漏字或切碎单字。
- **纵横拉伸与工坊嫁接变体**：民窑或装饰篆书常对合体字的上部或下部单独压缩、拉长或换用偏旁，导致整字模板难以直接命中。

`epigraphy-kit` 基于轻量级经典计算机视觉与结构检索原语（`numpy`、`scipy`、`Pillow`、`fontTools` 及可选 `scikit-image`），无需训练深度学习模型即可高效运行：

1. **光照补偿提墨（`preprocess.py`）**：针对曲面器物照片采用局部高斯背景估计 + 百分位自适应阈值 + 连通域边缘滤波，同时支持泛黄古籍刻本去底与界栏分栏切字。
2. **免切分 5 通道 FFT ZNCC 整页扫描与多字共现检测（`features.py`、`woodblock_scan.py`）**：融合平滑墨迹通道与 4 方向无向 Sobel 梯度通道（`0°`、`45°`、`90°`、`135°`），结合局部方差稳定归一化、墨量上下限门控及**整页多字共现聚合排序**，在数百页未经切分的金石拓本或刻本中快速定位同时包含多个待查字的同一件器物或版页。
3. **骨架归一化 8 方向梯度匹配与上下分区部件匹配（`skeleton_match.py`）**：采用 `min(R, G, B)` 最小通道二值化（使朱砂红印与黑墨具备同等暗度）、紧致拉伸方框归一化、形态学骨架提取与统一膨胀、欧氏距离场软重叠及 8 方向 Sobel HOG（`1344` 维），搭配平移容差点积与高宽比温和惩罚；内置**上下重叠分区匹配器（`match_split_register`）**，分别独立打分上部 55% 与下部 55% 骨架，同时返回上部命中、下部命中与联合命中，从容应对纵向压缩与偏旁嫁接变体。
4. **ROIS-DS CODH 篆书 ZIP 流式索引器（`codh_match.py`）**：通过 `zipfile` 直接从 CODH 篆书 `TE*.zip` 压缩包流式读取（无需解压数万张小图），自动解析 `U+XXXX` Unicode 码位与古籍书名（《金石韵府》《汗简》《汉印分韵》《新撰篆书字典》《朝阳阁字鉴》等），同时支持全库多进程检索与指定候选字池的毫秒级精排。
5. **CJK IDS 结构分解检索器（`ids_search.py`）**：将 `cjkvi-ids` 的 `ids.txt`（支持本地文件或自动下载缓存）解析为结构语法树（AST），支持按结构运算符（`⿱`、`⿳`、`⿸`、`⿲` 等）、上/下/左/右/外框/内嵌部件槽位、递归部件展开及 Unicode 区块（`BMP`、`ExtA`–`ExtI`）精准筛选候选汉字，可直接生成 `--chars-file` 喂给 `match-codh` 或 `fetch-corpus`。
6. **原生像素墨色密度与笔划连通取证（`ink_trace.py`）**：计算两阶段背景归一化墨色暗度图（`0 = 裸底胎`，`1 = 笔划中心`）及五段伪彩色等高线图（`白 <15%`、`米白 15-35%`、`橙 35-50%`、`红 50-65%`、`黑 >65%`）；支持闭环留白度检测（对比参照留白区，区分真实留白环与聚墨团块）、最大最小瓶颈（Maximin Dijkstra）笔划连续性路径追踪，以及竖画主干上的横画数量、宽度、间距与「竖画是否出头高于第一横」判定。
7. **肩部分界红青叠图与三带余弦比对器（`overlay_compare.py`）**：在细化骨架上生成并排及红（查询字）叠青（候选版图）的重合诊断图，支持水平分界（`split_ratio` 分别报告整字、分界上方、分界下方余弦相似度）、矩形遮罩消融对照（`mask_box` 量化单个偏旁贡献度），以及面向图像目录或 CODH ZIP 子集的上/中/下三带（`Top / Mid / Bot`）软模糊骨架余弦精排。
8. **Wikimedia Commons 单页高清刻本拉取器（`wikimedia_pdf.py`）**：通过官方 Wikimedia Commons MediaWiki API（`action=query`、`prop=imageinfo`、`iiurlparam=pageN-Wpx`）与合规 `User-Agent`，检索分类卷册、查询页数与尺寸，并按需下载单页高清刻本图版（如 2400 px），无需整本下载 50–500 MB 古籍 PDF。
9. **单页真值校准（`calibrate`）**、**TTF/OTF 篆书字库索引器（`font_match.py`）**、**礼貌缓存古文字库客户端（`corpus_fetch.py`）**及**可视化对照联系表（`sheets.py`）**（支持刻本竖排上下文、CODH 骨架对照、上/下/联合三带分区联系表与跨平台中文字体回退）。

---

## 安装

### 使用 `uv`（推荐）

```bash
# 安装并包含 scikit-image（推荐，启用高速 Cython 形态学骨架提取）
uv pip install -e ".[skeleton]"

# 或仅安装最小核心依赖（内置纯 NumPy Zhang-Suen 细化回退）
uv pip install -e .

# 或直接运行而无需全局安装：
uv run epigraphy-kit --help
```

### 使用 `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[skeleton]"
```

> **直接扫描 PDF 的可选依赖**：`scan-woodblock --pdf` 会调用 Poppler 的 `pdftoppm` 工具（macOS：`brew install poppler`；Ubuntu/Debian：`apt install poppler-utils`）。若直接扫描已导出的 PNG/TIFF/JPEG 页面目录，则无需任何外部二进制依赖。

### 高性能 Rust 计算引擎（`epigraphy-rs`，v0.4.0+）

针对全库级检索（如 12.3 万字 ROIS-DS CODH 篆书全库扫描、数百页古籍刻本切字匹配、原生像素墨色取证），`epigraphy-kit` 现内置零冗余的纯 Rust 高性能计算引擎（`rust/` 目录，可执行文件 `epigraphy-rs` / 核心库 `epigraphy_core`）。编译完成后，`epigraphy-kit` 会**自动探测**（按 `EPIGRAPHY_RS_BIN`、`rust/target/release/epigraphy-rs`、`PATH` 顺序）并无缝调度至 Rust 引擎；未编译 Rust 时则自动回退到纯 Python 实现（亦可通过 `--engine python` 手动指定）。

```bash
# 编译 Rust Release 二进制文件（兼容 rustc 1.78+）
cd rust && cargo build --release && cd ..

# 运行内置离线基准测试，实测 Rust 与 Python 速度对比
epigraphy-kit rust-bench --n 5000 --compare-python

# 或直接调用独立的 ~2.1 MB Rust 命令行工具：
./rust/target/release/epigraphy-rs --help
```

#### 实测性能基准（Apple Silicon，10 线程，64×64 多笔划合成字形）

完整单字流水线实测：局部光照去底 + 自适应二值化 + 紧致裁剪缩放 + Zhang-Suen 形态学骨架细化 + 整字及上下分区描述子提取 + 平移容差余弦打分（`epigraphy-kit rust-bench --n 5000 --compare-python`）：

| 引擎 | 运行配置 | 吞吐量 | 相对纯 NumPy 加速 | 相对 `skimage` 加速 |
| --- | --- | ---: | ---: | ---: |
| Python（最小安装） | 纯 NumPy Zhang-Suen，单线程 | 478.6 字/秒 | 1.0× | 0.8× |
| Python（`[skeleton]`） | Cython `scikit-image`，单线程 | 574.0 字/秒 | 1.2× | 1.0× |
| **Rust（`epigraphy-rs`）** | 纯 Rust，单线程 | **3,196.6 字/秒** | **6.7×** | **5.6×** |
| **Rust（`epigraphy-rs`）** | 纯 Rust + `rayon` 10 线程并行 | **20,461.1 字/秒** | **42.8×** | **35.7×** |

> 按约 20,461 字/秒计算，完成整个 **12.3 万字 CODH 篆书全库** 的骨架与特征计算仅需约 **6 秒**（原 Python 管线需数分钟）。

---

## 命令行快速上手

`epigraphy-kit` 提供十四个子命令（`match-codh`、`trace-ink`、`segment-scan` 与 `window-scan` 均支持 `--engine auto|rust|python`）：

### 1. 曲面器物或古籍刻本提墨（`extract`）

```bash
# 从曲面瓷器/石刻微距照片中提取光照补偿后的归一化墨迹
epigraphy-kit extract glyph_photo.jpg \
  -o extracted_glyph.png \
  --mode artifact \
  --square-size 64 \
  --comparison-sheet extract_preview.png

# 从泛黄古籍扫描页中提取去背景后的连续墨迹图
epigraphy-kit extract page_042.png -o page_042_ink.png --mode page
```

### 2. 单页真值校准（`calibrate`）

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --expected-box 210 145 28 30 \
  --sheet calibration_preview.png
```

### 3. 整部刻本/拓本扫描与多字共现定位（`scan-woodblock`）

```bash
# 批量扫描多个待查字并自动按页聚合多字共现总分（快速定位同器多字铭文页）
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

# 或直接从古籍 PDF 通过 pdftoppm 渲染并扫描指定页码范围
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png \
  --pdf ./liushu_tong.pdf --dpi 85 --first-page 4 --last-page 391 \
  --out-dir ./scan_results
```

输出 `scan_summary.json`（传入 2 个及以上待查字或 `--cooccurrence` 时自动包含 `top_cooccurrence_pages`）及带竖排上下文红框标注的联系表（`sheet_<query>.png`）。

### 4. 按 CJK IDS 结构分解筛选候选字（`ids-search`）

```bash
# 检索 BMP 与 ExtA 中以「虍」为左上包围（⿸）的全部汉字，导出候选字池
epigraphy-kit ids-search \
  --ids-file ./ids.txt \
  --operators "⿸" \
  --enclosing "虍" \
  --blocks BMP ExtA \
  -o tiger_candidates.txt

# 递归部件检索（例如：上下结构 ⿱、上部为「宀」、下部递归包含「田」，如「富」→「畐」→「田」）
epigraphy-kit ids-search \
  --cache-path ~/.cache/epigraphy-kit/ids.txt \
  --operators "⿱" \
  --top "宀" \
  --bottom "田" \
  --recursive \
  --blocks BMP \
  -o roof_field.json
```

### 5. ROIS-DS CODH 篆书 ZIP 流式骨架检索（`match-codh`）

```bash
# 直接流式扫描多个 CODH TE*.zip 压缩包并输出带骨架图与书名标注的 Top-30 联系表
epigraphy-kit match-codh \
  --zips ./codh/TE00001.zip ./codh/TE00002.zip ./codh/TE00005.zip \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --expected 富 虎 \
  --out-dir ./codh_results \
  --workers 4

# 结合 ids-search 输出的候选字池进行定向精排
epigraphy-kit match-codh \
  --zips ./codh/TE00001.zip ./codh/TE00024.zip \
  --chars-file tiger_candidates.txt \
  --queries crops/glyph_1.png \
  --out-dir ./codh_pool_results
```

### 6. 上下分区部件骨架匹配（`match-parts`）

```bash
# 分别独立匹配上部 55%、下部 55% 与联合双区骨架，输出上/下/联合三带联系表
epigraphy-kit match-parts \
  --zips ./codh/TE00001.zip ./codh/TE00005.zip \
  --queries crops/glyph_1.png \
  --upper-frac 0.55 --lower-frac 0.55 \
  --out-dir ./parts_results
```

### 7. TrueType/OpenType 篆书字库比对（`match-font`）

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --out-dir ./font_results \
  --top-k 24
```

### 8. 拉取并比对公开古文字库（`fetch-corpus`）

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

### 9. 原生像素墨色等高线、留白环、连通路径与主干横画取证（`trace-ink`）

```bash
# 生成五段墨色伪彩等高线图，检测候选环是否真实留白、追踪两点间最大瓶颈墨迹路径，并统计主干横画与出头高度
epigraphy-kit trace-ink crops/glyph_1.png \
  -o ./forensic_trace \
  --scale 4 \
  --loop-roi 24 18 36 30 \
  --ref-roi 52 54 64 66 \
  --continuity 20 22 48 22 \
  --stem-roi 16 8 64 76
```

### 10. 肩部分界红青叠图、偏旁消融与三带余弦精排（`overlay-compare`）

```bash
# 对候选刻本图版目录执行细化红青叠图与上/中/下三带及肩部分界余弦打分
epigraphy-kit overlay-compare \
  --query crops/glyph_1.png \
  --candidates-dir ./woodblock_plates \
  --split-ratio 0.45 \
  --rank-by band_mean \
  --save-individual \
  --out-dir ./overlay_results

# 使用归一化遮罩框（x0 y0 x1 y1）消融上部 40% 偏旁，对比 CODH ZIP 子集进行对照实验
epigraphy-kit overlay-compare \
  --query crops/glyph_1.png \
  --zips ./codh/TE00001.zip \
  --chars-file candidates.txt \
  --mask-box 0.0 0.0 1.0 0.40 \
  --out-dir ./ablation_results
```

### 11. Wikimedia Commons 单页高清古籍刻本图版拉取（`fetch-wiki-page`）

```bash
# 查询 Wikimedia Commons 分类下的古籍 PDF 卷册与页数元数据
epigraphy-kit fetch-wiki-page \
  --category "Zhuanshu_dictionaries" \
  --include-metadata \
  --json-out ./wiki_volumes.json

# 通过官方 MediaWiki API 按页下载 2400px 高清刻本图版（无需整本下载数百 MB PDF）
epigraphy-kit fetch-wiki-page \
  --file "File:NLC416-12jh007124-40905 篆字彙.pdf" \
  --pages 12,15-17 \
  --width 2400 \
  --out-dir ./hd_plates
```

### 12. 古籍刻本连通域切字与批量四方向匹配（`segment-scan`）

真实古籍篆韵字典（《订正六书通》《金文编》《广金石韵府》《钟鼎字源》《汗简》《历代钟鼎彝器款识》等）页面常混排大号古文字头、小号楷书释文与黑底白字圆圈字头。自 **v0.4.1** 起，`segment-scan`（Rust 与 Python 双引擎）新增尺寸上下限、墨迹填充率过滤（如 `--max-fill 0.48` 剔除实心黑圆字头）、宽高比门控、归一化裁切区域（`--crop-box` 仅扫上部篆文/金文区）、按排序页码切片（`--page-from`/`--page-to`）、单页命中上限（`--max-per-page`）及黑底白字拓片极性（`--polarity light`）：

```bash
# 仅扫描页面上部古文字区，剔除小号楷书释文与实心黑圆字头
epigraphy-kit segment-scan \
  --pages-dir ./woodblock_pages \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --mode balanced \
  --min-width 36 --max-width 180 \
  --min-height 36 --max-height 180 \
  --min-fill 0.08 --max-fill 0.48 \
  --min-aspect 0.4 --max-aspect 2.2 \
  --crop-box 0.05,0.08,0.95,0.65 \
  --page-from 1 --page-to 165 \
  --max-per-page 3 \
  --top-k 50 \
  --engine auto \
  --out-dir ./segment_results

# 扫描黑底白字青铜器/碑刻拓片（`--polarity light`）
epigraphy-rs segment-scan \
  --pages-dir ./bronze_rubbings \
  --query crops/glyph_1.png \
  --polarity light \
  --max-fill 0.50 \
  --max-per-page 3 \
  --top 50 \
  --json-out rubbings.json

# 独立 Rust 命令行执行 CODH 扫描、墨色取证与离线基准：
epigraphy-rs match-codh --query crops/glyph_1.png --zips ./codh/TE*.zip --mode balanced --top 50 --json-out codh.json --sheet-out codh.png
epigraphy-rs trace-ink --image crops/glyph_1.png --loop-roi 24,18,36,30 --continuity 20,22,48,22 --stem-roi 16,8,64,76 --json-out trace.json --contour-out contours.png
epigraphy-rs bench --n 5000
```

### 13. 免连通域多尺度滑窗古籍匹配器（`window-scan`，v0.5.0+）

古文字合体字常包含彼此断开的偏旁部件（如上部冠盖、中部拱框与下部底座），连通域切字（`segment-scan`）在不膨胀时会将其切碎，而过度膨胀又会与邻近双行小楷释文粘连。`window-scan` 基于 **二维积分图（Summed-Area Table）** 在 O(1) 时间内过滤窗口墨迹填充率与四边压线率，多尺度滑窗单趟同时对多个查询字计算 245 维四方向 Sobel HOG + 细化密度并执行单页 IoU NMS 去重（Apple Silicon 实测 24–60 页/秒）：

```bash
# 多尺度滑窗扫描古籍页面（O(1) 积分图去空白/黑圆 + 边界压线门控 + IoU NMS）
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
  --engine auto \
  --out-dir ./window_results

# 或直接调用独立 Rust 命令行：
epigraphy-rs window-scan \
  --pages-dir ./woodblock_pages \
  --query crops/glyph_1.png crops/glyph_2.png \
  --scales 48x56,64x76,84x100 \
  --stride 12 \
  --min-fill 0.08 --max-fill 0.45 \
  --max-border-ink 0.35 \
  --nms-iou 0.35 \
  --max-per-page 3 \
  --top 50 \
  --json-out window_results.json
```

### 14. 离线 Rust 与 Python 性能基准对比（`rust-bench`）

```bash
epigraphy-kit rust-bench --n 5000 --compare-python --json-out bench.json
```

---

## Python API 示例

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

# 1. 利用 cjkvi-ids 构造受结构约束的候选字池
ids = IdsIndex.load_or_download("~/.cache/epigraphy-kit/ids.txt")
pool = ids.search_chars(operators="⿱", top="宀", bottom="田", recursive=True, blocks=["BMP"])

# 2. 流式读取 CODH 篆书 ZIP 压缩包并执行骨架归一化 8 方向匹配
codh = CodhIndex.from_zips(["codh/TE00001.zip", "codh/TE00005.zip"], char_pool=pool, workers=4)
matches, exp_rank, qskel = codh.match_with_calibration("crops/query.png", top_k=24)
build_codh_sheet("query", "crops/query.png", matches, "out/codh_query.png", query_skeleton=qskel)

# 3. 原生像素墨色取证：闭环留白度、最大瓶颈笔划连通路径与竖干横画检测
darkness = compute_ink_darkness_map("crops/query.png")
loop_check = measure_loop_openness(darkness, (24, 18, 36, 30), reference_rois=[(52, 54, 64, 66)])
continuity = score_stroke_continuity(darkness, (20, 22), (48, 22))
stem_bars = detect_horizontal_bars(darkness, stem_roi=(16, 8, 64, 76))

# 4. 肩部分界红青叠图与上/中/下三带软模糊骨架余弦精排
ov_hits = rank_overlay_folder(
    "crops/query.png",
    "woodblock_plates/",
    config=OverlayConfig(split_ratio=0.45, rank_by="band_mean"),
)

# 5. 从 Wikimedia Commons 按页下载 2400px 高清刻本图版（无需整本下载 PDF）
wiki = WikimediaCommonsClient()
plate = wiki.fetch_page("File:NLC416-12jh007124-40905 篆字彙.pdf", page=12, output_path="plates/p12.jpg", width=2400)

# 6. 整部金石拓本多字共现扫描
cfg = ScanConfig(heights=(30, 42, 54), max_ink_mass_ratio=2.2, workers=4)
hits, cooc_pages = scan_woodblock_cooccurrence(
    query_paths={"g1": "crops/g1.png", "g2": "crops/g2.png"},
    page_paths=["pages/p-025.png", "pages/p-026.png"],
    config=cfg,
)
print(cooc_pages[0].page, cooc_pages[0].total_score)
```

---

## 代码架构

```text
rust/                                   # 高性能 Rust 计算引擎（`epigraphy-rs` / `epigraphy_core`）
├── Cargo.toml                          # 零冗余 Rust 1.78+ 清单（rayon、image、zip、clap、serde）
├── src/
│   ├── preprocess.rs                   # min(R,G,B) 朱红提墨、O(1) 三遍盒式高斯去底、纯 Rust Zhang-Suen 与 Guo-Hall 骨架细化
│   ├── descriptor.rs                   # 四方向 Sobel HOG + 细化密度 5×7×7（245 维）+ 上下/三带分区 + SIMD 友好点积打分
│   ├── codh.rs                         # rayon 多核并行 CODH 篆书 ZIP 扫描器、墨团/细条过滤、纯 Rust 联系表 PNG 渲染
│   ├── ink_trace.rs                    # 原生像素墨色暗度图、五段伪彩等高线 PNG、Dijkstra 最大瓶颈路径、闭环与横画检测
│   ├── segment.rs                      # 游程去界栏线、形态学膨胀、8 连通域提取与批量四方向并行匹配
│   ├── window_scan.rs                  # 二维积分图多尺度滑窗匹配器、O(1) 填充率与四边压线过滤及 IoU NMS
│   └── main.rs                         # `epigraphy-rs` 命令行入口（match-codh、trace-ink、segment-scan、window-scan、bench）
└── tests/cli_integration.rs            # 100% 离线 Rust 命令行端到端集成测试

src/epigraphy_kit/
├── rust_bridge.py    # 自动探测 `epigraphy-rs`（EPIGRAPHY_RS_BIN / rust/target/release / PATH）并支持纯 Python 回退
├── preprocess.py     # 曲面器物与古籍刻本光照补偿提墨、等比方框归一化、界栏刻本切字
├── features.py       # 5 通道墨迹+方向梯度图、ZNCC 模板构造、多尺度单字描述子
├── woodblock_scan.py # 多进程 FFT ZNCC 整页扫描、墨量上下限门控、多字共现检测、NMS、单页校准
├── skeleton_match.py # min(R,G,B) 朱红印蜕提墨、拉伸骨架归一化、距离场+8方向HOG、上下分区部件匹配
├── codh_match.py     # ROIS-DS CODH 篆书 TE*.zip 流式索引器、U+XXXX 解析、全库与定向字池匹配
├── ids_search.py     # cjkvi-ids ids.txt 语法树解析与结构分解检索（运算符、部件槽位、递归、Unicode区块）
├── ink_trace.py      # 原生像素墨色暗度图、五段伪彩等高线、闭环留白度、最大瓶颈连通追踪、主干横画与出头检测
├── overlay_compare.py # 肩部分界红青细化叠图、矩形遮罩偏旁消融、上/中/下三带软模糊骨架余弦精排
├── wikimedia_pdf.py  # Wikimedia Commons MediaWiki API 单页高清古籍刻本拉取器（iiurlparam=pageN-Wpx）
├── font_match.py     # TrueType/OpenType (.ttf/.otf) CJK 字库索引与平移容差向量化匹配
├── corpus_fetch.py   # 礼貌限速、本地缓存的古文字库客户端（zi.tools）与字形比对
├── sheets.py         # 可视化联系表生成（刻本竖排上下文、CODH骨架、上/下/联合三带分区、校准页、字库、古文字库）
└── cli.py            # `epigraphy-kit` 命令行入口（支持 `--engine auto|rust|python`）
```

---

## 详细文档

- **实战工作流与调参指南**：[docs/guide.zh-CN.md](docs/guide.zh-CN.md) | [English (docs/guide.md)](docs/guide.md)
- **算法与架构说明**：[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md) | [English (docs/architecture.md)](docs/architecture.md)
- **贡献指南**：[CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md) | [English (CONTRIBUTING.md)](CONTRIBUTING.md)

---

## 开发与测试

全部单元测试均使用代码动态合成的曲面光照样本、内存 ZIP 封装的朱红/黑墨篆书样本、模拟多字共现古籍页、合成 `ids.txt` 结构表、离线 HTTP 桩函数及内存合成的最小 TrueType 字体，**100% 离线运行，不依赖任何私有图像或外部网络**：

```bash
# Python 单元测试（49 项测试，100% 离线）
uv run --extra dev pytest -v

# Rust 单元测试与命令行集成测试（18 项测试，100% 离线）
cd rust && cargo test --release
```

---

## 学术规范与古籍档案使用伦理

- **尊重公开古籍与文字库服务器**：使用 [Wikimedia Commons](https://commons.wikimedia.org/)、[zi.tools](https://zi.tools)、[ROIS-DS CODH](https://codh.rois.ac.jp/) 或 [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids) 等公益古文字资源时，请保持较低并发（默认 `--workers 4` 或更低）、礼貌请求间隔（`--delay`）和规范的 `--user-agent`，并保留本地缓存文件避免重复拉取。
- **规范引用原始文献与数字化来源**：在论文、鉴考报告或公开文章中使用本工具辅助释读时，请注明底层古籍版本、馆藏数字化出处（如 ROIS-DS CODH 篆书数据集、哈佛燕京图书馆、国家图书馆、Internet Archive、中国哲学书电子化计划等）、字体作者或古文字数据库；算法输出的 Top-K 候选务必结合原书竖排小楷释文与古文字学考证进行人工核验。

## 开源协议

[`MITNC-1.0`](LICENSE)（`LicenseRef-MITNC-1.0` — MIT + NO CLAUDE 源码可用许可协议，详见 [LICENSE](LICENSE)）。上游公开数据集（如 ROIS-DS CODH 篆书数据集 `CC BY-SA 4.0` 与 CJKVI IDS）仍遵循其原始许可与署名要求。
