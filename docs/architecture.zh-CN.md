# 算法与架构说明

[English](architecture.md) | **简体中文**

`epigraphy-kit` 刻意不依赖神经网络权重与标注训练集：每个环节都具备清晰的数学定义、完全确定的 CPU 性能，并可通过单页真值校准直接检验效果。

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

## 2. 5 通道滑动窗口 FFT ZNCC（`features.py`、`woodblock_scan.py`）

单通道灰度模板匹配容易混淆墨量密度接近但笔向迥异的字形。`epigraphy-kit` 将每页刻本与待查模板同时提升为 **5 个连续空间特征通道**：
- 第 0 通道（权重 `0.55`）：高斯平滑墨迹图 $C_0 = G_{\sigma_0}(\text{ink})$。
- 第 1–4 通道（权重各 `0.1125`）：将无向 Sobel 梯度幅值按 $\theta_k \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$（$\bmod\,180^\circ$）进行线性软插值分箱并轻度平滑：
  $$C_{k+1} = G_{\sigma_g}\!\left(\max\!\left(0,\, 1 - \frac{d(\theta, \theta_k)}{\pi/4}\right) \cdot \|\nabla C_0\|\right)$$

对尺寸为 $(h_t, w_t)$ 的模板，每个通道 $T_c$ 均先做零均值与单位 L2 归一化（$\sum T_c = 0$，$\|T_c\|_2 = 1$）。随后利用 `scipy.signal.fftconvolve` 以 $O(HW \log(HW))$ 复杂度一次求得全页精确零均值互相关与局部窗口方差：

$$S(y, x) = \sum_{c=0}^{4} w_c \cdot \frac{(P_c \star T_c)(y, x)}{\sqrt{\max\bigl(\text{Var}_{h_t \times w_t}(P_c)(y, x),\; 10^{-4}\bigr)} + \epsilon}$$

针对古籍刻本页面的两项关键防误报机制：
1. **局部方差底噪项（$\epsilon = 0.50$）**：抑制近乎空白纸面因微小纸纹噪声导致的归一化得分虚高。
2. **墨量门控（`ink_mass_ratio = 0.35`）**：若窗口总墨量 $(P_{\text{ink}} * \mathbf{1}_{h_t \times w_t})(y, x)$ 低于模板墨量的 `35%`，直接置为 `-1.0`，精准过滤灰尘斑点与细小稀疏的双行楷书释文。
3. **跨查询共享页级统计量**：`compute_page_stats` 对每页每个唯一模板尺寸 `(th, tw)` 仅做一次 FFT 局部墨量与 5 通道方差计算，并复用于同批次所有待查字。

---

## 3. 单字多尺度描述子（`font_match.py`、`corpus_fetch.py`）

针对已分离的单字检索（如全量 `.ttf`/`.otf` 小篆字体或 `zi.tools` 缓存古文字形），每个字形均保持原始高宽比居中归一化到带留白的 `48 × 48` 方框，并提取三组零均值单位向量：
- `blur_fine`（$\sigma = 1.8$，权重 `0.45`）：局部笔画拓扑与留白分布。
- `blur_coarse`（$\sigma = 3.2$，权重 `0.25`）：整体字形重心与结构块面。
- `grad_orient`（`12 × 12 × 4` 池化，权重 `0.30`）：空间方向笔势布局。

匹配阶段由 `score_descriptor_batch` 对查询字施加 5 组小幅零填充平移 `{(0,0), (±2,0), (0,±2)}`，通过 BLAS 矩阵向量乘（`M @ q`）并行计算全库相似度并取平移最大值，最后对超出容差阈值 `aspect_tolerance` 的高宽比差异施加温和惩罚。
