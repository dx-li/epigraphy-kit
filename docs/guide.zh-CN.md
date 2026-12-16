# 实战工作流与调参指南

[English](guide.md) | **简体中文**

本指南介绍如何端到端地将曲面器物或风化拓片上的古体铭文，与历史古籍刻本字典、金石拓本、ROIS-DS CODH 篆书数据集、小篆字库及公开古文字数据库进行结构化筛选、比对与人工考证。

---

## 1. 拍摄与裁切单字

- **尽量逐字正拍**：对于瓷瓶、竹木简、青铜圆器等曲面器物，逐字正对镜头拍摄可显著降低透视畸变。
- **保留 10%–15% 留白边距**：`extract_artifact_ink` 默认会屏蔽极边缘 4% 区域（`border_frac=0.04`）并剔除贴边阴影连通域，切勿把裁切框紧贴外侧笔画。
- **先目检提墨效果再扫整书**：

```bash
epigraphy-kit extract raw_glyph.jpg \
  -o clean_glyph.png \
  --mode artifact \
  --comparison-sheet preview_extract.png
```

如果细笔画断裂或釉面反光残留，可在 Python API 中微调 `ArtifactExtractConfig`：
- 墨色偏淡时适当降低 `threshold_frac`（如 `0.22`）；瓷釉反光强或底纹杂乱时适当调高（如 `0.34`）。
- 笔画特别粗重时调大 `bg_sigma_frac`（如 `0.24`），防止局部背景估计把粗笔画内部掏空。

---

## 2. 选择 PDF 渲染分辨率并先做单页校准

切忌不经校准直接盲扫数百页！务必先选 1–2 个已知释读的铭文字头与已知页码进行校准：

1. **选择紧凑 DPI**：针对《六书通》《古文四声韵》等高密度古籍刻本，**80–100 DPI** 下篆文/古文字头通常为 **22–36 像素高**；针对《积古斋钟鼎彝器款识》等金石拓本，字头通常为 **30–54 像素高**。
2. **量取原页字高**：打开任意一页渲染后的 PNG，量出目标篆文字头的大致像素高度。
3. **运行单页真值校准**：

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --aspect-factors 0.90 1.05 \
  --sheet calib_check.png
```

查看 `calib_check.png`，确认已知真值字稳定排在 **Rank #1**（若同页收录多个近形异体，则应位于前 3）。

---

## 3. 扫描刻本与金石拓本（自动多字共现排序）

校准通过后，扫描正文页。在一条命令中传入**多个待查字**时，`scan-woodblock` 会自动聚合每页的多字最佳得分并输出 `top_cooccurrence_pages`，非常适合在金石拓本中定位同时收录多个待查字的同一件青铜器或碑刻：

```bash
epigraphy-kit scan-woodblock \
  --queries crops/char_1.png crops/char_2.png crops/char_3.png \
  --pages-dir ./rubbing_pages \
  --out-dir ./results \
  --heights 30 42 54 \
  --aspect-factors 0.88 1.04 \
  --min-score 0.35 \
  --ink-mass-ratio 0.35 \
  --max-ink-mass-ratio 2.2 \
  --cooccurrence-top-k 20 \
  --workers 4
```

### 常用参数速查表

| 参数 | 默认值 | 含义与调优建议 |
| :--- | :--- | :--- |
| `--heights` | `24 29` | 渲染页上目标字头的高度（像素）。锁定篆文字头尺寸可过滤更小的楷书释文；拓本可设为 `30 42 54`。 |
| `--aspect-factors` | `0.88 1.04` | 相对于待查字自然高宽比的宽度缩放系数。手绘题铭比例漂移大时可扩展为 `0.80 1.00 1.20`。 |
| `--ink-mass-ratio` | `0.35` | 窗口墨量相对模板墨量的最小比值。若灰尘或稀疏标点混入前排，可提高至 `0.40–0.45`；极细刻线可降至 `0.25`。 |
| `--max-ink-mass-ratio` | `None` | 可选的窗口墨量上限倍数（如 `2.2`）。扫描含大块浓墨拓底或粗黑边框的金石拓本时强烈建议开启。 |
| `--min-score` | `0.35` | 5 通道 ZNCC 最低分数阈值。字形高度变体或残损时可降至 `0.25`。 |
| `--nms-radius` | `18` | 同页去重半径（像素），通常设为字高的约 `0.6` 倍。 |
| `--cooccurrence-top-k` | `20` | 多字扫描时输出的多字共现前 K 页数量（设为 `0` 关闭）。 |

> **提速技巧**：尽量将所有待查字放在同一条 `--queries` 命令中批量扫描！每页每个 `(height, width)` 尺度的 FFT 局部方差只需计算一次并在所有待查字间共享，同时查 4–8 个字的耗时几乎与单字相当，且能自动得到全书逐页精确的多字共现总分。

---

## 4. 利用 CJK IDS 结构分解收缩候选范围（`ids-search`）

当待查字的构形结构或某个偏旁可辨识时（例如左上包围 `⿸` 的「虍」字头，或上下结构 `⿱` 上「宀」下含「田」），可用 `ids-search` 在 `cjkvi-ids` `ids.txt` 中快速构造高纯度候选字池：

```bash
# 自动下载并缓存 cjkvi-ids ids.txt（也可通过 --ids-file 指定本地路径）
epigraphy-kit ids-search \
  --cache-path ~/.cache/epigraphy-kit/ids.txt \
  --operators "⿱" \
  --top "宀" \
  --bottom "田" \
  --recursive \
  --blocks BMP ExtA \
  -o candidates.txt
```

导出的纯文本 `candidates.txt` 可直接作为 `--chars-file` 传入 `match-codh` 或 `fetch-corpus`。

---

## 5. ROIS-DS CODH 篆书 ZIP 流式骨架匹配（`match-codh`）

[ROIS-DS CODH 篆书数据集](https://codh.rois.ac.jp/)以 `TE*.zip` 压缩包形式收录数万枚带 Unicode 标注的历代篆书字例（《金石韵府》《汗简》《联珠篆文》《新撰篆书字典》《汉印分韵》《朝阳阁字鉴》等），其中混杂大量**朱砂红印**与黑墨木刻。

`match-codh` 无需解压即可直接流式读取 ZIP，通过 `min(R, G, B)` 最小通道将朱红印蜕拉平至与黑墨同级，再经拉伸骨架归一化 + 8 方向梯度 + 距离场软重叠完成跨媒介精准匹配：

```bash
# 全库检索（可附带 --expected 核验已知真值字排名）
epigraphy-kit match-codh \
  --zips codh/TE00001.zip codh/TE00002.zip codh/TE00005.zip \
  --queries crops/known_fu.png crops/unknown_1.png \
  --expected 富 \
  --out-dir ./codh_results \
  --workers 4

# 结合 ids-search 生成的 candidates.txt 做定向精排（仅解码目标 U+XXXX 条目，速度极快）
epigraphy-kit match-codh \
  --zips codh/TE00001.zip codh/TE00024.zip codh/TE00025.zip \
  --chars-file candidates.txt \
  --queries crops/unknown_1.png \
  --out-dir ./codh_targeted
```

若待查图本身为朱红印蜕，请加上 `--color-query` 以启用 `min(R, G, B)` 彩色提墨。

---

## 6. 应对纵向拉伸与嫁接变体：上下分区部件匹配（`match-parts`）

工艺装饰篆书常将合体字上部压扁、下部拉长，或把古体上偏旁嫁接到简化下偏旁上。`match-parts` 会将待查字与候选字同时切分为相互重叠的**上部 55%**与**下部 55%**骨架，分别独立打分并输出上部命中、下部命中与联合命中三带对照表：

```bash
epigraphy-kit match-parts \
  --zips codh/TE00001.zip codh/TE00005.zip \
  --queries crops/hybrid_glyph.png \
  --upper-frac 0.55 \
  --lower-frac 0.55 \
  --out-dir ./parts_results
```

也可通过 `--candidates-dir ./my_glyph_crops` 直接在本地单字图片目录上执行上下分区匹配。

---

## 7. 联合小篆字库与 `zi.tools` 古文字库交叉印证

1. **全量小篆 TTF/OTF 字库快速初筛**：

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/char_1.png \
  --out-dir ./font_results
```

2. **使用 `candidates.txt` 拉取 `zi.tools` 传抄与出土字形精查**：

```bash
epigraphy-kit fetch-corpus \
  --chars-file candidates.txt \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian hanjian \
  --queries crops/char_1.png \
  --out-dir ./corpus_results
```

---

## 8. 结合刻本上下文完成人工考证

切勿仅凭数值排名下结论，务必打开生成的联系表（`sheet_<query>.png`、`codh_<query>.png`、`parts_<query>.png`）：
- 仔细核对刻本红框右侧展示的**竖排原页上下文**，确认字头、韵部及双行小楷引证（如《说文》、钟鼎款识、印篆出处等）。
- 结合铭文上下文文意、吉祥语/诗文格律及时代器型特征完成最终定论。
