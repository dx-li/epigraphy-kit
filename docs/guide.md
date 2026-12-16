# Practical Workflow & Tuning Guide

**English** | [简体中文](guide.zh-CN.md)

This guide walks through an end-to-end decipherment workflow for matching stylized inscriptions on curved or weathered artifacts against historical woodblock dictionaries, bronze/stone rubbing compendia, ROIS-DS CODH *Tensho* archives, seal fonts, and public paleographic corpora.

---

## 1. Photograph & Crop Individual Glyphs

- **Shoot straight-on per glyph** on curved surfaces (porcelain, bamboo, cylindrical bronzes) to minimize perspective foreshortening.
- **Leave a 10–15% margin** around each glyph when cropping. `extract_artifact_ink` excludes a small outer border (`border_frac=0.04`) and filters edge-hugging shadow components, so overly tight crops can accidentally trim outer strokes.
- **Inspect extraction quality first** before running a full scan:

```bash
epigraphy-kit extract raw_glyph.jpg \
  -o clean_glyph.png \
  --mode artifact \
  --comparison-sheet preview_extract.png
```

If thin strokes are missing or glaze reflections leak into the mask, tune `ArtifactExtractConfig` via the Python API:
- Lower `threshold_frac` (e.g. `0.22`) for faint faded ink; raise it (e.g. `0.34`) for glossy porcelain with heavy texture.
- Increase `bg_sigma_frac` (e.g. `0.24`) for very thick brush strokes so the local background doesn't hollow out stroke interiors.

---

## 2. Choose PDF Rendering DPI & Calibrate First

Never scan 500 pages blind! Always render a few known pages (or test with a known inscription character) and run `calibrate` first:

1. **Pick a compact DPI**: For dense woodblock dictionaries (*Liushu Tong* 六書通, *Guwen Si Sheng Yun* 古文四聲韻), **80–100 DPI** usually puts seal/archaic headforms around **22–36 px tall**, while larger bronze rubbing compendia (*Jiguzhai* 積古齋鐘鼎彝器款識) put inscription glyphs around **30–54 px tall**.
2. **Measure the typical glyph height** (in pixels) on one rendered page image.
3. **Run single-page calibration**:

```bash
epigraphy-kit calibrate \
  --query crops/known_char.png \
  --page pages/p-120.png \
  --heights 22 28 34 \
  --aspect-factors 0.90 1.05 \
  --sheet calib_check.png
```

Inspect `calib_check.png` and verify the true glyph lands at **Rank #1** (or top 3 if the page contains multiple near-identical variants of the same character).

---

## 3. Scan Woodblock & Rubbing Volumes (with Multi-Glyph Co-Occurrence)

Once calibrated, scan the dictionary or rubbing compendium body pages. Passing **multiple query glyphs** in one command automatically ranks pages by **aggregate multi-glyph co-occurrence** (`top_cooccurrence_pages` in `scan_summary.json`), which is ideal for locating a single bronze vessel or stele inscription containing several of your target characters:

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

### Parameter Tuning Cheat Sheet

| Parameter | Default | What it controls & when to adjust |
| :--- | :--- | :--- |
| `--heights` | `24 29` | Target glyph heights (px) on the rendered page. Narrow to exact seal-glyph size to reject smaller *kaishu* glosses, or widen (e.g. `30 42 54`) for bronze rubbings. |
| `--aspect-factors` | `0.88 1.04` | Width multipliers applied to the query's natural aspect ratio. Widen (e.g. `0.80 1.00 1.20`) for hand-painted inscriptions with strong proportion drift. |
| `--ink-mass-ratio` | `0.35` | Minimum page-window ink mass relative to the template. Increase to `0.40–0.45` to reject dust specks or sparse punctuation; lower to `0.25` for very thin carved strokes. |
| `--max-ink-mass-ratio` | `None` | Optional upper cap (e.g. `2.2`) on page-window ink mass. Strongly recommended for rubbing books containing solid black ink blocks or wide decorative borders. |
| `--min-score` | `0.35` | Minimum 5-channel ZNCC score. Lower to `0.25` when searching highly stylized or damaged glyphs. |
| `--nms-radius` | `18` | Pixel radius for deduplicating overlapping detections on the same page. Scale roughly to `0.6 × glyph_height`. |
| `--cooccurrence-top-k` | `20` | Number of top multi-glyph co-occurrence pages to report when scanning 2+ queries (set `0` to disable). |

> **Tip:** Batch all your unknown glyphs in a single `--queries` invocation! Per-page FFT variance statistics are precomputed once per `(height, width)` and shared across every query, making 4–8 queries nearly as fast as 1—and enabling exact multi-glyph co-occurrence scoring across every page.

---

## 4. Narrow Candidates with CJK IDS Structural Search (`ids-search`)

When a glyph's structural layout or one of its radicals is legible (e.g., an upper-left `⿸` enclosure with `虍`, or a top-bottom `⿱` compound with `宀` above and `田` nested inside the lower component), use `ids-search` over `cjkvi-ids` `ids.txt` to generate a clean, philologically grounded candidate pool:

```bash
# Auto-download & cache cjkvi-ids ids.txt (or pass --ids-file /path/to/ids.txt)
epigraphy-kit ids-search \
  --cache-path ~/.cache/epigraphy-kit/ids.txt \
  --operators "⿱" \
  --top "宀" \
  --bottom "田" \
  --recursive \
  --blocks BMP ExtA \
  -o candidates.txt
```

The plain-text `candidates.txt` output plugs straight into `match-codh --chars-file` and `fetch-corpus --chars-file`.

---

## 5. Skeleton-Normalized Matching on ROIS-DS CODH *Tensho* ZIPs (`match-codh`)

The [ROIS-DS CODH *Tensho* Dataset](https://codh.rois.ac.jp/) distributes tens of thousands of labeled historical seal-script forms (*Jinshi Yunfu*, *Han Jian*, *Lianzhu Zhuanwen*, *Xinzuan Zhuanshu Zidian*, *Han Yin Fen Yun*, *Chaoyangge*, etc.) as `TE*.zip` archives containing mixed black woodblock prints and **vermilion red seal impressions**.

`match-codh` streams directly from those ZIP archives without extracting them, converts RGB glyphs via `min(R, G, B)` (treating red seal ink identically to black ink), normalizes stroke width via morphological skeletonization + uniform dilation, and ranks candidates with an 8-orientation gradient + distance-field descriptor:

```bash
# Full-archive search with optional calibration checks (--expected)
epigraphy-kit match-codh \
  --zips codh/TE00001.zip codh/TE00002.zip codh/TE00005.zip \
  --queries crops/known_fu.png crops/unknown_1.png \
  --expected 富 \
  --out-dir ./codh_results \
  --workers 4

# Targeted pool ranking using candidates.txt from ids-search (decodes only matching U+XXXX entries!)
epigraphy-kit match-codh \
  --zips codh/TE00001.zip codh/TE00024.zip codh/TE00025.zip \
  --chars-file candidates.txt \
  --queries crops/unknown_1.png \
  --out-dir ./codh_targeted
```

Pass `--color-query` if your query image itself is a red vermilion seal impression rather than a dark-ink artifact crop.

---

## 6. Split-Register Part Matching for Hybrid or Stretched Forms (`match-parts`)

Decorative workshop inscriptions often compress the top radical, stretch the bottom radical, or graft an archaic upper radical onto a simplified lower component. Whole-glyph matching can drop such forms down the ranking, whereas `match-parts` splits every glyph into overlapping **upper (top 55%)** and **lower (bottom 55%)** skeletons and outputs three independent rankings (`upper_hits`, `lower_hits`, `joint_hits`) plus a 3-band visual contact sheet:

```bash
epigraphy-kit match-parts \
  --zips codh/TE00001.zip codh/TE00005.zip \
  --queries crops/hybrid_glyph.png \
  --upper-frac 0.55 \
  --lower-frac 0.55 \
  --out-dir ./parts_results
```

You can also run `match-parts --candidates-dir ./my_glyph_crops` against any local folder of glyph images.

---

## 7. Cross-Check with Seal Fonts & `zi.tools` Archaic Corpora

1. **Broad scan against a full small-seal TTF/OTF font** (thousands of characters in seconds):

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/char_1.png \
  --out-dir ./font_results
```

2. **Targeted verification against `zi.tools`** (*chuanchao*, *jinwen*, *chujian*, *qinjian*, *hanjian*, *jiaguwen*):

```bash
epigraphy-kit fetch-corpus \
  --chars-file candidates.txt \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian hanjian \
  --queries crops/char_1.png \
  --out-dir ./corpus_results
```

---

## 8. Human Verification via Column Context

Always inspect the generated contact sheets (`sheet_<query>.png`, `codh_<query>.png`, `parts_<query>.png`) rather than trusting raw numeric scores alone:
- Read the **surrounding vertical column context** on woodblock sheets to confirm the headword gloss (e.g., *Shuo Wen*, bronze vessel citation, or rhyme group).
- Check whether the matched glyph aligns semantically, paleographically, and phonologically with the surrounding inscription phrase or poetic meter.
