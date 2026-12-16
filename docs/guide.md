# Practical Workflow & Tuning Guide

**English** | [简体中文](guide.zh-CN.md)

This guide walks through an end-to-end decipherment workflow for matching stylized inscriptions on curved or weathered artifacts against historical woodblock dictionaries, seal fonts, and public paleographic corpora.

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

1. **Pick a compact DPI**: For dense woodblock dictionaries (*Liushu Tong* 六書通, *Guwen Si Sheng Yun* 古文四聲韻), **80–100 DPI** usually puts seal/archaic headforms around **22–36 px tall**, giving an ideal speed-vs-detail balance for FFT ZNCC.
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

## 3. Run the Full Woodblock Volume Scan

Once calibrated, scan the dictionary body pages (skipping covers, prefaces, and essay postfaces to reduce false positives):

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

### Parameter Tuning Cheat Sheet

| Parameter | Default | What it controls & when to adjust |
| :--- | :--- | :--- |
| `--heights` | `24 29` | Target glyph heights (px) on the rendered page. Narrow to exact seal-glyph size to reject smaller *kaishu* glosses. |
| `--aspect-factors` | `0.88 1.04` | Width multipliers applied to the query's natural aspect ratio. Widen (e.g. `0.80 1.00 1.20`) for hand-painted inscriptions with strong proportion drift. |
| `--ink-mass-ratio` | `0.35` | Minimum page-window ink mass relative to the template. Increase to `0.40–0.45` if dust specks or sparse punctuation sneak into results; lower to `0.25` for very thin carved strokes. |
| `--min-score` | `0.35` | Minimum 5-channel ZNCC score. Lower to `0.25` when searching highly stylized or damaged glyphs. |
| `--nms-radius` | `18` | Pixel radius for deduplicating overlapping detections on the same page. Scale roughly to `0.6 × glyph_height`. |

> **Tip:** Batch all your unknown glyphs in a single `--queries` invocation! Per-page FFT variance statistics are precomputed once per `(height, width)` and shared across every query, making 4–8 queries nearly as fast as 1.

---

## 4. Cross-Check with Seal Fonts & Archaic Corpora

Woodblock dictionaries often capture regional or late-imperial decorative variants (*chuanchao guwen* 傳抄古文), while digital small-seal fonts (*xiaozhuan* 小篆) and paleographic databases (`zi.tools`) cover excavated bronze (*jinwen* 金文), bamboo slip (*chujian* 楚簡), and oracle bone (*jiaguwen* 甲骨文) graphs.

1. **Broad scan against a full small-seal TTF/OTF font** (thousands of characters in seconds):

```bash
epigraphy-kit match-font \
  --font ./fonts/xiaozhuan.ttf \
  --queries crops/char_1.png \
  --out-dir ./font_results
```

2. **Targeted structural pool verification against `zi.tools`** (great for testing candidate readings sharing a radical or phonetic component):

```bash
epigraphy-kit fetch-corpus \
  --chars "虎盧虛虞處虔獻戲" \
  --cache-dir ./zitools_cache \
  --scripts chuanchao jinwen chujian qinjian hanjian \
  --queries crops/char_1.png \
  --out-dir ./corpus_results
```

---

## 5. Human Verification via Column Context

Always inspect the generated contact sheets (`sheet_<query>.png`) rather than trusting raw numeric scores alone:
- Read the **surrounding vertical column context** to confirm the headword gloss (e.g., *Shuo Wen*, bronze vessel citation, or rhyme group).
- Check whether the matched glyph aligns semantically and phonologically with the surrounding inscription phrase or poetic meter.
