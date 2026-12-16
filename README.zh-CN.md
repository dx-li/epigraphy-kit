# epigraphy-kit

[English](README.md) | **简体中文**

**面向中国古代金石铭文、陶瓷题铭与古籍刻本字形检索的开源工具包：免切分 FFT 多通道 ZNCC 整页扫描、曲面光照补偿提墨与古文字形匹配。**

[![CI](https://github.com/your-org/epigraphy-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/epigraphy-kit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 项目动机

在古文字释读与器物鉴考中，将器物上风格化的古体题铭（例如曲面瓷器彩绘篆书、青铜器铭文、碑刻拓片或装饰性变体篆隶）与历史古文字字典刻本（《六书通》《古文四声韵》《金石大字典》等）进行比对时，常规 OCR 与字框切分方案往往会失效：

- **曲面与不均匀光照**：瓷瓶反光、器身曲率与局部阴影造成的亮度梯度往往远超墨迹本身，全局二值化（如 Otsu）极易丢笔或产生大片黑块。
- **古籍刻本版面复杂**：传统篆韵字典常将细密的双行小楷释文与较大的篆文、古文字头混排，且伴有界栏残缺、纸张发黄霉斑、上下结构离析等问题，基于连通域的切字算法容易漏字或把单字切碎。
- **手绘/手刻形变**：工匠手绘与木版雕印之间普遍存在笔画粗细、高宽比与局部比例差异。

`epigraphy-kit` 完全基于轻量级经典计算机视觉与数值库（`numpy`、`scipy`、`Pillow`、`fontTools`），无需训练深度学习模型即可高效运行：

1. **光照补偿提墨（`preprocess.py`）**：针对曲面器物照片采用局部高斯背景估计 + 百分位自适应阈值 + 连通域边缘滤波，同时支持泛黄古籍刻本去底与界栏分栏切字。
2. **免切分 5 通道滑动窗口 FFT ZNCC 扫描（`features.py`、`woodblock_scan.py`）**：融合平滑墨迹通道与 4 方向无向 Sobel 梯度通道（`0°`、`45°`、`90°`、`135°`），结合局部方差稳定归一化与墨量门控（ink-mass gating），多进程在数秒内扫遍数百页未经切分的古籍原页。
3. **单页真值校准（`calibrate`）**：在扫描整部字典前，先用已知释读的铭文字头与已知页码验证模板高度、高宽比容差、排名与 IoU。
4. **TrueType/OpenType 篆书/古文字库索引器（`font_match.py`）**：直接读取任意 CJK `.ttf`/`.otf` 小篆或古文字体，生成紧凑的多尺度零均值归一化互相关 + 方向梯度向量矩阵，支持平移容差的毫秒级检索。
5. **礼貌缓存的古文字库客户端（`corpus_fetch.py`）**：支持从公开古文字数据库（如 `zi.tools` 传抄古文、金文、楚简、秦简、汉简、甲骨文等）拉取字形，自动落盘 JSON 缓存并控制请求频率。
6. **可视化对照联系表（`sheets.py`）**：自动生成带**原页竖排上下文与红框标注**的检索联系表，方便研究者直接对照刻本中的双行小楷释文与出处进行人工复核，内置跨平台中文字体回退。

---

## 安装

### 使用 `uv`（推荐）

```bash
uv pip install -e .
# 或直接运行而无需全局安装：
uv run epigraphy-kit --help
```

### 使用 `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

> **直接扫描 PDF 的可选依赖**：`scan-woodblock --pdf` 会调用 Poppler 的 `pdftoppm` 工具（macOS 可执行 `brew install poppler`，Ubuntu/Debian 可执行 `apt install poppler-utils`）。如果直接扫描已导出的 PNG/TIFF/JPEG 图像目录，则无需任何外部二进制依赖。

---

## 命令行快速上手

`epigraphy-kit` 提供五个子命令：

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

在大规模整书扫描前，建议先在已知单页上验证参数是否将已知目标字稳定排在 `#1`：

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --expected-box 210 145 28 30 \
  --sheet calibration_preview.png
```

### 3. 整部古籍刻本多进程扫描（`scan-woodblock`）

```bash
# 使用 4 个工作进程扫描整个页面目录
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --pages-dir ./woodblock_pages \
  --out-dir ./scan_results \
  --heights 24 29 \
  --aspect-factors 0.88 1.04 \
  --min-score 0.35 \
  --ink-mass-ratio 0.35 \
  --workers 4

# 或直接从古籍 PDF 通过 pdftoppm 渲染并扫描指定页码范围
epigraphy-kit scan-woodblock \
  --queries crops/glyph_1.png \
  --pdf ./liushu_tong.pdf --dpi 85 --first-page 4 --last-page 391 \
  --out-dir ./scan_results
```

命令将输出 `scan_summary.json` 以及每个待查字的可视化联系表（`sheet_<query>.png`），每个候选格同时展示局部放大字形与带红框的竖排原页上下文。

### 4. TrueType/OpenType 篆书字库比对（`match-font`）

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/glyph_1.png crops/glyph_2.png \
  --out-dir ./font_results \
  --top-k 24
```

### 5. 拉取并比对公开古文字库（`fetch-corpus`）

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

## Python API 示例

```python
from epigraphy_kit import (
    ScanConfig,
    build_woodblock_sheet,
    calibrate_page,
    extract_artifact_ink,
    scan_woodblock_pages,
)

# 1. 单页校准
cal = calibrate_page("crops/query.png", "pages/p-120.png", expected_box=(210, 145, 28, 30))
print(f"命中排名: {cal.matched_rank}, 最高 IoU: {cal.best_iou:.3f}")

# 2. 整书多进程扫描
cfg = ScanConfig(heights=(24, 29), aspect_factors=(0.88, 1.04), workers=4)
hits = scan_woodblock_pages(
    query_paths={"glyph_1": "crops/query.png"},
    page_paths=["pages/p-004.png", "pages/p-005.png"],
    config=cfg,
)

# 3. 生成带竖排上下文的联系表
ink = extract_artifact_ink("crops/query.png")
build_woodblock_sheet("glyph_1", "crops/query.png", hits["glyph_1"], "out/sheet_glyph_1.png", query_ink=ink)
```

---

## 代码架构

```text
src/epigraphy_kit/
├── preprocess.py     # 曲面器物与古籍刻本光照补偿提墨、等比方框归一化、界栏刻本切字
├── features.py       # 5 通道墨迹+方向梯度图、ZNCC 模板构造、多尺度单字描述子
├── woodblock_scan.py # 多进程 FFT ZNCC 整页扫描、局部方差与墨量门控、NMS、单页校准、pdftoppm 封装
├── font_match.py     # TrueType/OpenType (.ttf/.otf) CJK 字库索引与平移容差向量化匹配
├── corpus_fetch.py   # 礼貌限速、本地缓存的古文字库客户端（zi.tools）与字形比对
├── sheets.py         # 可视化联系表生成（刻本竖排上下文、校准页、字库、古文字库、并排对比）
└── cli.py            # `epigraphy-kit` 命令行入口
```

### 5 通道 FFT ZNCC 扫描原理简介

针对每一页古籍扫描图，`woodblock_scan.py` 会构造 5 张连续空间特征图（`[平滑墨迹, 0°梯度, 45°梯度, 90°梯度, 135°梯度]`），并对每种模板尺寸**仅计算一次**基于 `scipy.signal.fftconvolve` 的局部墨量总和与稳定局部标准差（$\sqrt{\text{Var}} + \epsilon$），从而让同一页上的多个待查字共享 FFT 统计量。每个模板通道均已做零均值与 L2 归一化，因此加权 FFT 互相关之和即为全页像素级的多通道零均值归一化互相关（ZNCC）得分图；随后经由墨量门控剔除灰尘噪点与细小楷书释文，再通过空间非极大值抑制（NMS）输出最佳候选。

---

## 详细文档

- **实战工作流与调参指南**：[docs/guide.zh-CN.md](docs/guide.zh-CN.md) | [English (docs/guide.md)](docs/guide.md)
- **算法与架构说明**：[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md) | [English (docs/architecture.md)](docs/architecture.md)
- **贡献指南**：[CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md) | [English (CONTRIBUTING.md)](CONTRIBUTING.md)

---

## 开发与测试

全部单元测试均使用代码动态合成的曲面光照样本、预埋目标字的模拟古籍刻本页、内存合成的最小 TrueType 字体及离线 HTTP 桩函数，**100% 离线运行，不依赖任何私有图像或外部网络**：

```bash
uv run --with pytest pytest -v
```

---

## 学术规范与古籍档案使用伦理

- **尊重公开古籍与文字库服务器**：使用 [zi.tools](https://zi.tools) 等公益古文字检索服务时，请保持较低并发（默认 `--workers 4` 或更低）和礼貌请求间隔（`--delay`），并保留本地 `--cache-dir` 以避免重复抓取同一字头。
- **规范引用原始文献与数字化来源**：在论文、鉴考报告或公开文章中使用本工具辅助释读时，请注明底层古籍版本、馆藏数字化出处（如哈佛燕京图书馆、国家图书馆、Internet Archive、中国哲学书电子化计划等）、字体作者或古文字数据库；算法输出的 Top-K 候选务必结合原书竖排小楷释文与古文字学考证进行人工核验。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
