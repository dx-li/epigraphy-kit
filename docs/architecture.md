# Algorithms & Architecture

**English** | [简体中文](architecture.zh-CN.md)

`epigraphy-kit` is intentionally built without neural weights or training data: every stage is transparent, deterministic, fast on CPU, and easy to calibrate on a single ground-truth page.

---

## 1. Illumination-Compensated Ink Extraction (`preprocess.py`)

### Curved & Unevenly Lit Artifacts (`extract_artifact_mask`, `extract_artifact_ink`)
Given a grayscale image $I(y, x)$ of size $H \times W$:
1. Estimate the slowly varying illumination surface using a wide Gaussian low-pass filter:
   $$B = G_{\sigma}(I), \qquad \sigma = \text{bg\_sigma\_frac} \cdot \max(H, W)$$
2. Compute local ink darkness $D = B - I$. Because curved shadows and specular highlights vary slowly compared to stroke width, $D$ cancels the background gradient cleanly.
3. Compute an adaptive threshold from the interior valid region (excluding outer margins):
   $$\tau = \max\bigl(\tau_{\min},\; \text{threshold\_frac} \cdot P_{99.2}(D_{\text{valid}})\bigr)$$
4. Run connected-component labeling (`scipy.ndimage.label`) to remove tiny dust specks (`min_area`) and edge-hugging rim shadows.
5. For continuous soft ink (`extract_artifact_ink`), dilate the cleaned mask by 2 px and normalize $D / P_{99.2}$ inside the soft mask, then tightly crop to the foreground bounding box.

### Aged Woodblock Pages (`extract_woodblock_page_ink`)
Uses a page-scale Gaussian background ($\sigma = 16$ px), subtracts a paper-grain noise floor, linearly rescales contrast to $[0, 1]$, and zeroes outer margins where scanner binding shadows and running folio headers reside.

### Framed Woodblock Column Segmentation (`segment_woodblock_page`)
For regularly ruled compendia (e.g. *Guwen Si Sheng Yun*), detects horizontal panel frames, locates vertical ruling lines via vertical projection, splits overly wide columns (faded ruling lines) at local ink minima, recursively splits tall vertical runs at projection valleys, and generates pairwise merges across small vertical gaps to preserve split top-bottom radicals.

---

## 2. 5-Channel Sliding-Window FFT ZNCC (`features.py`, `woodblock_scan.py`)

Standard single-channel template matching confuses glyphs that share bulk ink density (e.g. dense squares vs. dense cross-hatches). `epigraphy-kit` lifts every page and template into **5 continuous spatial channels**:
- Channel 0 (weight `0.55`): Gaussian-smoothed ink map $C_0 = G_{\sigma_0}(\text{ink})$.
- Channels 1–4 (weight `0.1125` each): Softly binned undirected Sobel gradient magnitudes at orientations $\theta_k \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ ($\bmod\,180^\circ$) with linear angular interpolation:
  $$C_{k+1} = G_{\sigma_g}\!\left(\max\!\left(0,\, 1 - \frac{d(\theta, \theta_k)}{\pi/4}\right) \cdot \|\nabla C_0\|\right)$$

For a template of size $(h_t, w_t)$, each template channel $T_c$ is zero-mean and unit L2-norm ($\sum T_c = 0$, $\|T_c\|_2 = 1$). Across a full page channel $P_c$, the exact zero-mean cross-correlation and local window variance are computed in $O(HW \log(HW))$ time via `scipy.signal.fftconvolve`:

$$S(y, x) = \sum_{c=0}^{4} w_c \cdot \frac{(P_c \star T_c)(y, x)}{\sqrt{\max\bigl(\text{Var}_{h_t \times w_t}(P_c)(y, x),\; 10^{-4}\bigr)} + \epsilon}$$

Two critical stabilizers prevent false positives on woodblock dictionary pages:
1. **Variance floor ($\epsilon = 0.50$):** Prevents near-blank paper regions with tiny noise variance from blowing up the normalized correlation.
2. **Ink-mass gating (`ink_mass_ratio = 0.35`):** Windows whose total ink mass $(P_{\text{ink}} * \mathbf{1}_{h_t \times w_t})(y, x)$ falls below `0.35` of the template's ink mass are suppressed (`-1.0`), eliminating dust specks and sparse tiny *kaishu* commentary characters.
3. **Shared page statistics:** `compute_page_stats` computes `ink_sum` and the 5 variance denominators once per unique `(th, tw)` template size and reuses them across all queries in a batch.

---

## 3. Segmented Glyph Descriptors (`font_match.py`, `corpus_fetch.py`)

When matching isolated glyphs (against thousands of TTF/OTF seal glyphs or cached `zi.tools` records), each glyph is aspect-preservingly centered onto a padded square (`48 × 48`) and encoded into three unit-norm zero-mean vectors:
- `blur_fine` ($\sigma = 1.8$, weight `0.45`): local stroke topology + whitespace structure.
- `blur_coarse` ($\sigma = 3.2$, weight `0.25`): macro mass distribution.
- `grad_orient` (`12 × 12 × 4`, weight `0.30`): spatially pooled directional stroke layout.

At query time, `score_descriptor_batch` evaluates 5 small zero-padded shifts `{(0,0), (±2,0), (0,±2)}` via fast BLAS matrix-vector products (`M @ q`), takes the per-candidate maximum, and applies a gentle aspect-ratio divergence penalty beyond `aspect_tolerance`.
