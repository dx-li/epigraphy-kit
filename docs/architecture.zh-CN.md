# 算法与架构说明

[English](architecture.md) | **简体中文**

`epigraphy-kit` 刻意不依赖神经网络权重与标注训练集：每个环节都具备清晰的数学定义、完全确定的 CPU 性能，并可通过单页真值校准或已知校准字直接检验效果。

---

## 1. 光照补偿提墨（`preprocess.py`）

### 曲面与不均匀光照器物（`extract_artifact_mask`、`extract_artifact_ink`）
给定尺寸为 $H \times W$ 的灰度图 $I(y, x)$：
1. 使用大尺度高斯低通滤波估计缓慢变化的光照背景面：
   $$B = G_{\sigma}(I), \qquad \sigma = \text{bg\_sigma\_frac} \cdot \max(H, W)$$
2. 计算局部相对墨暗度 $D = B - I$。由于曲面反光与阴影的空域变化远慢于笔画宽度，局部作差可干净地消除亮度梯度。
3. 在扣除极外缘后的有效区域内计算百分位自适应阈值：
   $$\tau = \max\bigl(\tau_{\min},\; \text{threshold\_frac} \cdot P_{99.2}(D_{\text{valid}})\bigr)$$
4. 通过连通域标记（`scipy.ndimage.label`）剔除微小噪点（`min_area`）及贴近器物边缘的阴影连通块。
5. 生成连续软墨图（`extract_artifact_ink`）时，将清洗后的掩膜膨胀 2 像素并在其内按 $D / P_{99.2}$ 归一化，再紧致裁切至前景外接框。

### 泛黄古籍刻本页面（`extract_woodblock_page_ink`）
采用页级高斯去底（$\sigma = 16$ 像素），扣除纸纹底噪后线性拉伸至 $[0, 1]$，并将最外圈页边阴影与书眉页码区域置零。

### 界栏刻本分栏与切字（`segment_woodblock_page`）
面向版框规整的字典（如《古文四声韵》）：先通过水平投影定位上下栏框，再由垂直投影提取竖界栏；遇到断墨或淡化的界栏线时，在过宽栏目的墨量局部极小值处自动劈分；栏内采用递归波谷分割处理粘连纵列，并对间距较小的相邻片段做两两合并，以完整保留上下离析结构。

---

## 2. 5 通道滑动窗口 FFT ZNCC 与多字共现检测（`features.py`、`woodblock_scan.py`）

单通道灰度模板匹配容易混淆墨量密度接近但笔向迥异的字形。`epigraphy-kit` 将每页刻本与待查模板同时提升为 **5 个连续空间特征通道**：
- 第 0 通道（权重 `0.55`）：高斯平滑墨迹图 $C_0 = G_{\sigma_0}(\text{ink})$。
- 第 1–4 通道（权重各 `0.1125`）：将无向 Sobel 梯度幅值按 $\theta_k \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$（$\bmod\,180^\circ$）进行线性软插值分箱并轻度平滑：
  $$C_{k+1} = G_{\sigma_g}\!\left(\max\!\left(0,\, 1 - \frac{d(\theta, \theta_k)}{\pi/4}\right) \cdot \|\nabla C_0\|\right)$$

对尺寸为 $(h_t, w_t)$ 的模板，每个通道 $T_c$ 均先做零均值与单位 L2 归一化（$\sum T_c = 0$，$\|T_c\|_2 = 1$）。随后利用 `scipy.signal.fftconvolve` 以 $O(HW \log(HW))$ 复杂度一次求得全页精确零均值互相关与局部窗口方差：

$$S(y, x) = \sum_{c=0}^{4} w_c \cdot \frac{(P_c \star T_c)(y, x)}{\sqrt{\max\bigl(\text{Var}_{h_t \times w_t}(P_c)(y, x),\; 10^{-4}\bigr)} + \epsilon}$$

针对刻本与金石拓本的三项关键防误报机制：
1. **局部方差底噪项（$\epsilon = 0.50$）**：抑制近乎空白纸面因微小纸纹噪声导致的归一化得分虚高。
2. **墨量下限与可选上限门控（`ink_mass_ratio = 0.35`、`max_ink_mass_ratio`）**：窗口总墨量 $(P_{\text{ink}} * \mathbf{1}_{h_t \times w_t})(y, x)$ 低于模板墨量 `35%` 时抑制灰尘与小楷释文；高于 `max_ink_mass_ratio` 时抑制金石拓本中的实心黑块与粗边框。
3. **跨查询共享页级统计量**：`compute_page_stats` 对每页每个唯一模板尺寸 `(th, tw)` 仅做一次 FFT 局部墨量与 5 通道方差计算，并复用于同批次所有待查字。

### 整页多字共现排序（`rank_page_cooccurrence`、`scan_woodblock_cooccurrence`）
在扫描《积古斋钟鼎彝器款识》等金石拓本时，`scan_woodblock_cooccurrence` 会在全局 Top-$K$ 截断**之前**保留每一页上各待查字的最佳 NMS 命中分 $s_{p, q}$，并按整页聚合共现总分排序：
$$C(p) = \sum_{q=1}^{Q} \mathbb{I}(s_{p, q} \ge \tau_{\text{cooc}}) \cdot s_{p, q}$$
从而即使单字得分中等，也能迅速将同时出现多个待查字的同一件器物或同一拓页排至最前。

---

## 3. 骨架归一化 8 方向梯度匹配器（`skeleton_match.py`、`codh_match.py`）

跨媒介比对（如瓷器手绘、朱砂红印、汉印粗篆与细刻木版）时，直接灰度相关会受墨色与笔宽差异严重干扰。`skeleton_match.py` 在提取特征前先统一色彩、高宽比与笔画粗细：

1. **朱砂红印友好的 `min(R, G, B)` 提墨（`binarize_color_glyph`）**：
   取三通道逐像素最小值 $L_{\min}(y, x) = \min(R, G, B)$ 替代传统 Rec. 601 灰度。朱砂红印（高 $R$、低 $G, B$）因此与纯黑墨迹具有同等的低亮度对比；同时根据四边中位亮度自动识别黑底白字拓片与白底黑/红字印蜕。
2. **紧致拉伸骨架归一化（`normalize_stretch_skeleton`）**：
   先紧致裁切前景并记录原始高宽比 $a = w / h$，再直接拉伸填充至带 4 像素留白的 `48 × 48` 方框（消除细长篆书两侧的空白竖条伪影），随后提取 1 像素拓扑中轴骨架（安装 `scikit-image` 时调用 `skimage.morphology.skeletonize`，未安装时自动回退至纯 NumPy Zhang-Suen 细化），并统一做 1 次二值膨胀恢复约 3 像素均等线宽。
3. **1344 维多通道骨架描述子（`compute_skeleton_descriptor`）**：
   - **细尺度平滑骨架**（`24 × 24 = 576` 维，$\sigma = 1.6$，权重 `0.40`）：零均值 L2 归一化中轴拓扑。
   - **欧氏距离场软重叠**（`16 × 16 = 256` 维，权重 `0.25`）：$\exp(-d^2 / (2 \sigma_d^2))$（$\sigma_d = 2.6$），对微小笔势偏移提供平滑重叠奖励。
   - **8 方向无向 Sobel HOG**（`8 × 8 × 8 = 512` 维，权重 `0.35`）：在 $\theta_k = k\pi/8$（$\bmod\,\pi$）8 个方向上做线性软插值梯度池化，精细刻画篆书圆转弧度。
4. **平移容差点积 + 高宽比温和门控（`score_skeleton_matrix`）**：
   对查询骨架施加 5 组零填充小幅平移 `{(0,0), (±2,0), (0,±2)}`，通过单次 BLAS 矩阵向量乘（`M @ q`）取最大值，并对超出 `1.8×` 容差的高宽比差异扣除 $\max(0, \max(a_c / a_q, a_q / a_c) - 1.8) \times 0.06$。
5. **CODH 篆书 ZIP 流式索引器（`codh_match.py`）**：
   基于 `zipfile.ZipFile` 直接流式读取 ROIS-DS CODH `TE*.zip` 字节流，自动解析 `U+XXXX` 码位与 `TE\d{5}` 典籍编号；支持多进程全库索引，也支持在解码图像前按 `char_pool` 预过滤 ZIP 成员以实现毫秒级定向字池精排。

---

## 4. 上下分区部件骨架匹配器（`skeleton_match.py`）

针对纵向压扁/拉伸或偏旁嫁接的合体异体字，`match_split_register` 按以下流程运行：
1. 调用 `split_register_masks` 对前景外接框做重叠上下切分：
   - **上部区**：前景高度的上 `55%`（`crop[:ceil(0.55 H), :]`）。
   - **下部区**：前景高度的下 `55%`（`crop[floor(0.45 H):, :]`）。
2. 将上部区与下部区各自独立做拉伸骨架归一化并编码为 1344 维骨架描述子。
3. 独立计算上部得分（`upper_score`）与下部得分（`lower_score`），并按权重合成联合得分（`joint_score = 0.5 * upper_score + 0.5 * lower_score`），同时返回三组独立排序（`upper_hits`、`lower_hits`、`joint_hits`）。

---

## 5. CJK IDS 结构分解检索器（`ids_search.py`）

`ids_search.py` 将 `cjkvi-ids` 的 `ids.txt`（`U+XXXX\t<char>\t<IDS1>[tags]...`）解析为显式前缀语法树（`IdsNode`），完整支持全部 16 个 Unicode 表意文字描述符（二元 `⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽`、三元 `⿲⿳`、一元 `⿾⿿`）、地区标签剥离（`[GHTJK]`）与未编码部件占位符（`&CDP-...;`）。部件位置检索（`top`、`bottom`、`left`、`right`、`middle`、`enclosing`、`enclosed`）直接作用于对应运算符的子树，并支持带环路保护的递归部件展开（`recursive=True`）及 Unicode 区块过滤（`BMP`、`ExtA`–`ExtI`）。

---

## 6. 单字多尺度描述子（`font_match.py`、`corpus_fetch.py`）

面向已分离的 `.ttf`/`.otf` 小篆字库索引（`font_match.py`）与 `zi.tools` 缓存古文字库匹配（`corpus_fetch.py`），每个字形均保持原始高宽比居中归一化到带留白的 `48 × 48` 方框，并提取三组零均值单位向量（`blur_fine`、`blur_coarse` 与 4 方向 `grad_orient`），由 `score_descriptor_batch` 执行平移容差 BLAS 向量匹配。
