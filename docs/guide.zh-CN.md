# 实战工作流与调参指南

[English](guide.md) | **简体中文**

本指南介绍如何端到端地将曲面器物或风化拓片上的古体铭文，与历史古籍刻本字典、小篆字库及公开古文字数据库进行比对与核验。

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

1. **选择紧凑 DPI**：针对《六书通》《古文四声韵》等高密度古籍刻本，**80–100 DPI** 下篆文/古文字头通常为 **22–36 像素高**，能在 FFT ZNCC 的计算速度与笔画细节间取得最佳平衡。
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

## 3. 执行整部古籍刻本扫描

校准通过后，扫描字典正文页（跳过封面、序跋与正文外杂页，可大幅减少误报）：

```bash
epigraphy-kit scan-woodblock \
  --queries crops/char_1.png crops/char_2.png crops/char_3.png \
  --pages-dir ./pages \
  --out-dir ./results \
  --heights 24 29 \
  --aspect-factors 0.88 1.04 \
  --min-score 0.35 \
  --ink-mass-ratio 0.35 \
  --workers 4
```

### 常用参数速查表

| 参数 | 默认值 | 含义与调优建议 |
| :--- | :--- | :--- |
| `--heights` | `24 29` | 渲染页上目标字头的高度（像素）。锁定篆文字头尺寸可有效过滤更小的楷书释文。 |
| `--aspect-factors` | `0.88 1.04` | 相对于待查字自然高宽比的宽度缩放系数。手绘题铭比例漂移大时可扩展为 `0.80 1.00 1.20`。 |
| `--ink-mass-ratio` | `0.35` | 窗口墨量相对模板墨量的最小比值。若灰尘斑点或稀疏标点混入前排，可提高至 `0.40–0.45`；极细刻线可降至 `0.25`。 |
| `--min-score` | `0.35` | 5 通道 ZNCC 最低分数阈值。字形高度变体或残损时可降至 `0.25`。 |
| `--nms-radius` | `18` | 同页去重半径（像素），通常设为字高的约 `0.6` 倍。 |

> **提速技巧**：尽量将所有待查字放在同一条 `--queries` 命令中批量扫描！每页每个 `(height, width)` 尺度的 FFT 局部方差只需计算一次并在所有待查字间共享，同时查 4–8 个字的耗时几乎与单字相当。

---

## 4. 联合小篆字库与古文字库交叉印证

古籍刻本擅长收录明清装饰变体与传抄古文，而数字小篆字体与公开古文字数据库（`zi.tools`）则覆盖大量出土金文、楚简、秦简、汉简与甲骨文字形：

1. **全量小篆 TTF/OTF 字库快速初筛**（数千字仅需数秒）：

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/char_1.png \
  --out-dir ./font_results
```

2. **基于部首/声符假设构造候选池，拉取 `zi.tools` 传抄与出土字形精查**：

```bash
epigraphy-kit fetch-corpus \
  --chars "虎盧虛虞處虔獻戲" \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian hanjian \
  --queries crops/char_1.png \
  --out-dir ./corpus_results
```

---

## 5. 结合刻本上下文完成人工考证

切勿仅凭数值排名下结论，务必打开生成的联系表（`sheet_<query>.png`）：
- 仔细核对红框右侧展示的**竖排原页上下文**，确认该变体所属字头、韵部及双行小楷引证（如《说文》、钟鼎款识、印篆出处等）。
- 结合铭文上下文文意、吉祥语/诗文格律及时代器型特征完成最终定论。
