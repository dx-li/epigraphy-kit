# Algorithms & Architecture

**English** | [简体中文](architecture.zh-CN.md)

`epigraphy-kit` is intentionally built without neural weights or training data: every stage is transparent, deterministic, fast on CPU, and easy to calibrate on a single ground-truth page or calibration character.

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

## 2. 5-Channel Sliding-Window FFT ZNCC & Page Co-Occurrence (`features.py`, `woodblock_scan.py`)

Standard single-channel template matching confuses glyphs that share bulk ink density (e.g. dense squares vs. dense cross-hatches). `epigraphy-kit` lifts every page and template into **5 continuous spatial channels**:
- Channel 0 (weight `0.55`): Gaussian-smoothed ink map $C_0 = G_{\sigma_0}(\text{ink})$.
- Channels 1–4 (weight `0.1125` each): Softly binned undirected Sobel gradient magnitudes at orientations $\theta_k \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ ($\bmod\,180^\circ$) with linear angular interpolation:
  $$C_{k+1} = G_{\sigma_g}\!\left(\max\!\left(0,\, 1 - \frac{d(\theta, \theta_k)}{\pi/4}\right) \cdot \|\nabla C_0\|\right)$$

For a template of size $(h_t, w_t)$, each template channel $T_c$ is zero-mean and unit L2-norm ($\sum T_c = 0$, $\|T_c\|_2 = 1$). Across a full page channel $P_c$, the exact zero-mean cross-correlation and local window variance are computed in $O(HW \log(HW))$ time via `scipy.signal.fftconvolve`:

$$S(y, x) = \sum_{c=0}^{4} w_c \cdot \frac{(P_c \star T_c)(y, x)}{\sqrt{\max\bigl(\text{Var}_{h_t \times w_t}(P_c)(y, x),\; 10^{-4}\bigr)} + \epsilon}$$

Three stabilizers prevent false positives on woodblock and rubbing pages:
1. **Variance floor ($\epsilon = 0.50$):** Prevents near-blank paper regions with tiny noise variance from inflating normalized correlation.
2. **Lower & optional upper ink-mass gating (`ink_mass_ratio = 0.35`, `max_ink_mass_ratio`):** Suppresses windows whose total ink mass $(P_{\text{ink}} * \mathbf{1}_{h_t \times w_t})(y, x)$ falls below `0.35` of the template's ink mass (dust specks, tiny *kaishu* glosses) or exceeds `max_ink_mass_ratio` (solid black ink blocks in stone/bronze rubbings).
3. **Shared page statistics:** `compute_page_stats` computes `ink_sum` and the 5 variance denominators once per unique `(th, tw)` template size and reuses them across all queries in a batch.

### Multi-Glyph Page Co-Occurrence (`rank_page_cooccurrence`, `scan_woodblock_cooccurrence`)
When scanning rubbing compendia (*Jiguzhai*, *Sandai Jijin Wencun*, etc.) with a set of $Q$ query glyphs from one inscription, `scan_woodblock_cooccurrence` retains each page's highest-scoring NMS detection $s_{p, q}$ for every query $q$ **prior** to global top-$K$ truncation, then ranks pages by aggregate co-occurrence score:
$$C(p) = \sum_{q=1}^{Q} \mathbb{I}(s_{p, q} \ge \tau_{\text{cooc}}) \cdot s_{p, q}$$
surfacing single plates/vessels containing multiple matching characters even when individual glyph scores are moderate.

---

## 3. Skeleton-Normalized 8-Orientation Gradient Matcher (`skeleton_match.py`, `codh_match.py`)

Direct ink-intensity descriptors degrade across heterogeneous historical media—vermilion red seal impressions (*zhuwen*), thick cast Han seals, thin woodblock cuts, and hand-painted porcelain. `skeleton_match.py` normalizes color, aspect, and stroke thickness before feature extraction:

1. **Vermilion-Aware `min(R, G, B)` Binarization (`binarize_color_glyph`):**
   Takes $L_{\min}(y, x) = \min(R, G, B)$ rather than standard Rec. 601 grayscale. Vermilion seal ink (high $R$, low $G, B$) collapses to dark values identical to black carbon ink. Border median polarity detection automatically handles both dark-on-light paper and white-on-black negative rubbings.
2. **Tight Aspect-Stretched Skeletonization (`normalize_stretch_skeleton`):**
   Crops tightly to foreground bounds (recording natural aspect ratio $a = w/h$), stretches directly into a padded $48 \times 48$ square (`40 × 40` active interior, eliminating empty vertical side-bar artifacts on tall narrow seals), thins to 1-pixel topological centerlines (`skimage.morphology.skeletonize` with a pure-NumPy Zhang-Suen thinning fallback), and applies 1 iteration of binary dilation to standardize stroke width to ~3 px across all media.
3. **1344-D Multi-Channel Skeleton Descriptor (`compute_skeleton_descriptor`):**
   - **Fine blurred skeleton** (`24 × 24 = 576-d`, $\sigma = 1.6$, weight `0.40`): zero-mean L2-normalized centerline geometry.
   - **Euclidean distance-field soft overlap** (`16 × 16 = 256-d`, weight `0.25`): $\exp(-d^2 / (2 \sigma_d^2))$ with $\sigma_d = 2.6$, smoothly rewarding near-aligned strokes even under local calligraphic jitter.
   - **8-Orientation undirected Sobel HOG** (`8 × 8 × 8 = 512-d`, weight `0.35`): soft-interpolated gradient magnitudes across 8 orientations $\theta_k = k \pi / 8$ ($\bmod\,\pi$), capturing fine curved seal-script bends.
4. **Shift-Tolerant Dot Product + Mild Aspect Gating (`score_skeleton_matrix`):**
   Evaluates 5 zero-padded query shifts `{(0,0), (±2,0), (0,±2)}` via single BLAS matrix-vector products (`M @ q`), takes the per-candidate maximum, and subtracts $\max(0, \max(a_c / a_q, a_q / a_c) - 1.8) \times 0.06$ to reject extreme aspect mismatches.
5. **CODH *Tensho* ZIP Streamer (`codh_match.py`):**
   Streams member bytes directly from ROIS-DS CODH `TE*.zip` archives via `zipfile.ZipFile`, parses `U+XXXX` codepoints and `TE\d{5}` book IDs, supports multiprocessing full-archive indexing, and pre-filters member lists by `char_pool` before decoding any images for instant targeted ranking.

---

## 4. Split-Register / Part-Based Skeleton Matcher (`skeleton_match.py`)

Compound characters often suffer disproportionate vertical compression/stretching or hybrid radical substitution (e.g., an archaic top component paired with a simplified bottom component). `match_split_register`:
1. Tightly crops each glyph and slices overlapping vertical registers via `split_register_masks`:
   - **Upper register:** top `55%` of foreground height (`crop[:ceil(0.55 H), :]`).
   - **Lower register:** bottom `55%` of foreground height (`crop[floor(0.45 H):, :]`).
2. Independently skeletonizes and encodes each register into its own 1344-d descriptor (`normalize_stretch_skeleton` + `compute_skeleton_descriptor`).
3. Scores upper registers (`upper_score`) and lower registers (`lower_score`) independently with shift tolerance, computes the weighted combination (`joint_score = 0.5 * upper_score + 0.5 * lower_score`), and returns all three rankings (`upper_hits`, `lower_hits`, `joint_hits`).

---

## 5. CJK IDS Structural Decomposition Searcher (`ids_search.py`)

`ids_search.py` parses `cjkvi-ids` `ids.txt` records (`U+XXXX\t<char>\t<IDS1>[tags]...`) into explicit prefix-notation Abstract Syntax Trees (`IdsNode`), handling all 16 Unicode Ideographic Description Characters (binary `⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽`, ternary `⿲⿳`, unary `⿾⿿`), regional tag stripping (`[GHTJK]`), and unencoded entity placeholders (`&CDP-...;`). Positional slot queries (`top`, `bottom`, `left`, `right`, `middle`, `enclosing`, `enclosed`) inspect the exact child subtree for each operator, with optional cycle-guarded recursive component expansion (`recursive=True`) and Unicode block filtering (`BMP`, `ExtA`–`ExtI`).

---

## 6. Segmented Glyph Descriptors (`font_match.py`, `corpus_fetch.py`)

For isolated TTF/OTF seal font indexing (`font_match.py`) and cached `zi.tools` corpus matching (`corpus_fetch.py`), each glyph is aspect-preservingly centered onto a padded `48 × 48` square and encoded into three zero-mean unit-norm vectors (`blur_fine`, `blur_coarse`, and 4-orientation `grad_orient`), scored via shift-tolerant BLAS matvecs (`score_descriptor_batch`).
