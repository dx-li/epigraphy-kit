"""Native-pixel ink-density, loop-openness, maximin stroke-continuity, and stem-bar forensics."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from epigraphy_kit.preprocess import ImageInput, load_grayscale
from epigraphy_kit.sheets import load_label_font
from epigraphy_kit.skeleton_match import ColorImageInput, load_min_rgb_channel

# (upper_bound_exclusive, band_name, RGB)
DEFAULT_CONTOUR_BANDS: tuple[tuple[float, str, tuple[int, int, int]], ...] = (
    (0.15, "white (<15%)", (255, 255, 255)),
    (0.35, "cream (15-35%)", (255, 240, 195)),
    (0.50, "orange (35-50%)", (245, 155, 45)),
    (0.65, "red (50-65%)", (215, 45, 40)),
    (1.01, "black (>65%)", (15, 15, 15)),
)


@dataclass(frozen=True)
class InkMapConfig:
    """Configuration for native-pixel background-normalized ink darkness mapping."""

    bg_sigma: float | None = None
    bg_sigma_frac: float = 0.18
    substrate_mask_frac: float = 0.25
    core_percentile: float = 99.5
    min_contrast: float = 8.0
    color_mode: bool = False


@dataclass(frozen=True)
class LoopOpennessResult:
    """Enclosed-counter / loop openness metrics comparing a candidate loop ROI to substrate."""

    roi: tuple[int, int, int, int]
    min_darkness: float
    min_xy: tuple[int, int]
    p10_darkness: float
    mean_darkness: float
    max_darkness: float
    is_open: bool
    classification: str
    label: str = ""
    ref_min_darkness: float | None = None
    contrast_delta: float | None = None
    openness_ratio: float | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "label": self.label,
            "roi": list(self.roi),
            "min_darkness": round(float(self.min_darkness), 4),
            "min_xy": list(self.min_xy),
            "p10_darkness": round(float(self.p10_darkness), 4),
            "mean_darkness": round(float(self.mean_darkness), 4),
            "max_darkness": round(float(self.max_darkness), 4),
            "is_open": bool(self.is_open),
            "classification": self.classification,
        }
        if self.ref_min_darkness is not None:
            out["ref_min_darkness"] = round(float(self.ref_min_darkness), 4)
        if self.contrast_delta is not None:
            out["contrast_delta"] = round(float(self.contrast_delta), 4)
        if self.openness_ratio is not None:
            out["openness_ratio"] = round(float(self.openness_ratio), 4)
        return out


@dataclass(frozen=True)
class StrokeContinuityResult:
    """Maximin (max-bottleneck) Dijkstra path continuity result between two native pixels."""

    start: tuple[int, int]
    end: tuple[int, int]
    bottleneck_darkness: float
    bottleneck_xy: tuple[int, int]
    mean_path_darkness: float
    path_length: int
    is_continuous: bool
    path: list[tuple[int, int]] = field(default_factory=list)
    label: str = ""

    def to_dict(self, *, include_path: bool = False) -> dict[str, object]:
        out: dict[str, object] = {
            "label": self.label,
            "start": list(self.start),
            "end": list(self.end),
            "bottleneck_darkness": round(float(self.bottleneck_darkness), 4),
            "bottleneck_xy": list(self.bottleneck_xy),
            "mean_path_darkness": round(float(self.mean_path_darkness), 4),
            "path_length": int(self.path_length),
            "is_continuous": bool(self.is_continuous),
        }
        if include_path:
            out["path"] = [list(pt) for pt in self.path]
        return out


@dataclass(frozen=True)
class HorizontalBar:
    """A single horizontal crossbar detected along a vertical stem."""

    index: int
    y_center: float
    y_top: int
    y_bottom: int
    thickness: int
    x_left: int
    x_right: int
    width: int
    left_wing: int
    right_wing: int
    mean_darkness: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": int(self.index),
            "y_center": round(float(self.y_center), 2),
            "y_top": int(self.y_top),
            "y_bottom": int(self.y_bottom),
            "thickness": int(self.thickness),
            "x_left": int(self.x_left),
            "x_right": int(self.x_right),
            "width": int(self.width),
            "left_wing": int(self.left_wing),
            "right_wing": int(self.right_wing),
            "mean_darkness": round(float(self.mean_darkness), 4),
        }


@dataclass(frozen=True)
class StemBarProfile:
    """Horizontal crossbar layout and stem-protrusion analysis along a vertical stem ROI."""

    stem_roi: tuple[int, int, int, int]
    stem_x: int
    baseline_stem_width: float
    bars: list[HorizontalBar]
    pitches: list[float]
    mean_pitch: float | None
    protrusion_above_bar1_px: int
    stem_protrudes_above_bar1: bool
    protrusion_below_last_bar_px: int
    stem_protrudes_below_last_bar: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "stem_roi": list(self.stem_roi),
            "stem_x": int(self.stem_x),
            "baseline_stem_width": round(float(self.baseline_stem_width), 2),
            "bar_count": len(self.bars),
            "bars": [b.to_dict() for b in self.bars],
            "pitches": [round(float(p), 2) for p in self.pitches],
            "mean_pitch": round(float(self.mean_pitch), 2) if self.mean_pitch is not None else None,
            "protrusion_above_bar1_px": int(self.protrusion_above_bar1_px),
            "stem_protrudes_above_bar1": bool(self.stem_protrudes_above_bar1),
            "protrusion_below_last_bar_px": int(self.protrusion_below_last_bar_px),
            "stem_protrudes_below_last_bar": bool(self.stem_protrudes_below_last_bar),
        }


def _clamp_roi(
    roi: tuple[int, int, int, int],
    height: int,
    width: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(v) for v in roi)
    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))
    return x0, y0, x1, y1


def compute_ink_darkness_map(
    image: ColorImageInput,
    config: InkMapConfig | None = None,
) -> np.ndarray:
    """Compute a native-pixel background-normalized ink darkness map in ``[0, 1]``.

    ``0.0`` corresponds to bare local substrate (compensating for curved illumination
    gradients and aged-paper yellowing) and ``1.0`` corresponds to stroke core ink.
    A two-pass masked Gaussian background estimator prevents thick ink strokes from
    depressing the local substrate reference.
    """
    cfg = config or InkMapConfig()
    lum = load_min_rgb_channel(image) if cfg.color_mode else load_grayscale(image)
    h, w = lum.shape
    if h == 0 or w == 0:
        raise ValueError("Input image is empty.")

    sigma = (
        float(cfg.bg_sigma)
        if cfg.bg_sigma is not None
        else max(3.0, max(h, w) * float(cfg.bg_sigma_frac))
    )

    bg0 = ndimage.gaussian_filter(lum, sigma=sigma)
    diff0 = bg0 - lum
    p99 = float(np.percentile(diff0, 99.0))

    if p99 > 4.0:
        bg_mask = (diff0 < p99 * cfg.substrate_mask_frac).astype(np.float32)
        if float(bg_mask.mean()) > 0.15:
            num = ndimage.gaussian_filter(lum * bg_mask, sigma=sigma)
            den = ndimage.gaussian_filter(bg_mask, sigma=sigma) + 1e-6
            bg = num / den
        else:
            bg = bg0
            bg_mask = np.ones_like(lum, dtype=np.float32)
    else:
        bg = bg0
        bg_mask = np.ones_like(lum, dtype=np.float32)

    raw_diff = bg - lum
    substrate_vals = raw_diff[bg_mask > 0.5]
    floor = float(np.median(substrate_vals)) if substrate_vals.size > 0 else 0.0
    diff = np.maximum(0.0, raw_diff - floor)

    core = float(np.percentile(diff, cfg.core_percentile))
    if core < cfg.min_contrast:
        return np.zeros((h, w), dtype=np.float32)

    return np.clip(diff / core, 0.0, 1.0).astype(np.float32)


def render_ink_contours(
    darkness: np.ndarray,
    *,
    bands: Sequence[tuple[float, str, tuple[int, int, int]]] = DEFAULT_CONTOUR_BANDS,
    scale: int = 1,
    overlay_paths: Sequence[Sequence[tuple[int, int]]] | None = None,
    overlay_rois: Sequence[tuple[int, int, int, int]] | None = None,
    overlay_bars: Sequence[HorizontalBar] | None = None,
    grid_step: int | None = None,
    output_path: PathLike[str] | str | None = None,
) -> Image.Image:
    """Render a false-color contour map of normalized ink darkness at native or zoomed pixels.

    Default bands:
      - ``white``: ``< 15%`` (bare substrate / true open counter)
      - ``cream``: ``15% - 35%`` (faint halo / wash)
      - ``orange``: ``35% - 50%`` (weak stroke bridge / pooled wash)
      - ``red``: ``50% - 65%`` (medium stroke body)
      - ``black``: ``> 65%`` (stroke core)
    """
    arr = np.asarray(darkness, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D darkness map, got shape {arr.shape}")
    h, w = arr.shape
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)

    sorted_bands = sorted(bands, key=lambda b: float(b[0]))
    lower = -1e9
    for upper, _, color in sorted_bands:
        mask = (arr >= lower) & (arr < upper)
        rgb[mask] = color
        lower = float(upper)
    if sorted_bands:
        rgb[arr >= lower] = sorted_bands[-1][2]

    im = Image.fromarray(rgb, mode="RGB")
    sc = max(1, int(scale))
    if sc > 1:
        im = im.resize((w * sc, h * sc), Image.Resampling.NEAREST)

    if grid_step is not None and grid_step > 0 and sc >= 2:
        dr = ImageDraw.Draw(im)
        for gx in range(0, w, grid_step):
            dr.line([(gx * sc, 0), (gx * sc, h * sc - 1)], fill=(210, 220, 235), width=1)
        for gy in range(0, h, grid_step):
            dr.line([(0, gy * sc), (w * sc - 1, gy * sc)], fill=(210, 220, 235), width=1)

    if overlay_rois or overlay_paths or overlay_bars:
        dr = ImageDraw.Draw(im)
        if overlay_rois:
            for x0, y0, x1, y1 in overlay_rois:
                dr.rectangle(
                    [x0 * sc, y0 * sc, max(x0 * sc, x1 * sc - 1), max(y0 * sc, y1 * sc - 1)],
                    outline=(0, 150, 70),
                    width=max(1, sc // 2),
                )
        if overlay_bars:
            for bar in overlay_bars:
                yc = int(round((bar.y_center + 0.5) * sc))
                dr.line(
                    [(bar.x_left * sc, yc), (bar.x_right * sc, yc)],
                    fill=(0, 120, 220),
                    width=max(1, sc // 2),
                )
        if overlay_paths:
            for path in overlay_paths:
                if len(path) >= 2:
                    pts = [(int((x + 0.5) * sc), int((y + 0.5) * sc)) for x, y in path]
                    dr.line(pts, fill=(0, 210, 235), width=max(1, sc // 2))
                    for ex, ey in (pts[0], pts[-1]):
                        r = max(2, sc // 2 + 1)
                        dr.ellipse([ex - r, ey - r, ex + r, ey + r], fill=(30, 80, 240))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out)
    return im


def measure_loop_openness(
    darkness: np.ndarray,
    loop_roi: tuple[int, int, int, int],
    *,
    reference_rois: Sequence[tuple[int, int, int, int]] | None = None,
    open_threshold: float = 0.20,
    pooled_threshold: float = 0.35,
    label: str = "",
) -> LoopOpennessResult:
    """Measure enclosed-counter openness inside a candidate loop ROI.

    Distinguishes true open loops (whose interior drops to bare substrate, e.g. ``< 0.20``)
    from pooled ink blobs (whose interior retains high residual ink density, e.g. ``> 0.35``),
    optionally calibrating against known open-counter reference ROIs on the same glyph.
    """
    arr = np.asarray(darkness, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D darkness map, got shape {arr.shape}")
    h, w = arr.shape
    x0, y0, x1, y1 = _clamp_roi(loop_roi, h, w)
    patch = arr[y0:y1, x0:x1]

    flat_idx = int(np.argmin(patch))
    ly, lx = divmod(flat_idx, patch.shape[1])
    min_val = float(patch[ly, lx])
    p10_val = float(np.percentile(patch, 10.0))
    mean_val = float(patch.mean())
    max_val = float(patch.max())

    ref_min: float | None = None
    contrast_delta: float | None = None
    openness_ratio: float | None = None
    if reference_rois:
        ref_mins: list[float] = []
        for rroi in reference_rois:
            rx0, ry0, rx1, ry1 = _clamp_roi(rroi, h, w)
            ref_mins.append(float(arr[ry0:ry1, rx0:rx1].min()))
        if ref_mins:
            ref_min = float(np.median(ref_mins))
            contrast_delta = min_val - ref_min
            openness_ratio = (1.0 - min_val) / max(1e-6, 1.0 - ref_min)

    if min_val <= open_threshold:
        classification = "open_counter"
        is_open = True
    elif min_val <= pooled_threshold:
        classification = "semi_open"
        is_open = False
    else:
        classification = "pooled_ink"
        is_open = False

    return LoopOpennessResult(
        roi=(x0, y0, x1, y1),
        min_darkness=min_val,
        min_xy=(x0 + lx, y0 + ly),
        p10_darkness=p10_val,
        mean_darkness=mean_val,
        max_darkness=max_val,
        is_open=is_open,
        classification=classification,
        label=label,
        ref_min_darkness=ref_min,
        contrast_delta=contrast_delta,
        openness_ratio=openness_ratio,
    )


def score_stroke_continuity(
    darkness: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    connectivity: int = 8,
    continuous_threshold: float = 0.35,
    roi: tuple[int, int, int, int] | None = None,
    label: str = "",
) -> StrokeContinuityResult:
    """Compute the maximin (max-bottleneck) ink path between two ``(x, y)`` coordinates.

    Uses a widest-path Dijkstra search over the normalized darkness grid to find the path
    maximizing its minimum darkness pixel. High bottleneck values indicate continuous ink
    connection between strokes; low bottleneck values prove separation by bare substrate.
    """
    arr = np.asarray(darkness, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D darkness map, got shape {arr.shape}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    h, w = arr.shape
    sx, sy = int(start[0]), int(start[1])
    ex, ey = int(end[0]), int(end[1])
    if not (0 <= sx < w and 0 <= sy < h):
        raise ValueError(f"start {start} out of bounds for image shape {(h, w)}")
    if not (0 <= ex < w and 0 <= ey < h):
        raise ValueError(f"end {end} out of bounds for image shape {(h, w)}")

    if roi is not None:
        rx0, ry0, rx1, ry1 = _clamp_roi(roi, h, w)
        if not (rx0 <= sx < rx1 and ry0 <= sy < ry1 and rx0 <= ex < rx1 and ry0 <= ey < ry1):
            raise ValueError("start and end must lie inside the specified roi.")
    else:
        rx0, ry0, rx1, ry1 = 0, 0, w, h

    if (sx, sy) == (ex, ey):
        val = float(arr[sy, sx])
        return StrokeContinuityResult(
            start=(sx, sy),
            end=(ex, ey),
            bottleneck_darkness=val,
            bottleneck_xy=(sx, sy),
            mean_path_darkness=val,
            path_length=1,
            is_continuous=val >= continuous_threshold,
            path=[(sx, sy)],
            label=label,
        )

    sub_h = ry1 - ry0
    sub_w = rx1 - rx0
    lsx, lsy = sx - rx0, sy - ry0
    lex, ley = ex - rx0, ey - ry0

    best_bn = np.full((sub_h, sub_w), -1.0, dtype=np.float32)
    best_steps = np.full((sub_h, sub_w), 10**9, dtype=np.int32)
    parent = np.full((sub_h, sub_w), -1, dtype=np.int32)

    start_val = float(arr[sy, sx])
    best_bn[lsy, lsx] = start_val
    best_steps[lsy, lsx] = 0

    if connectivity == 8:
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    else:
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))

    heap: list[tuple[float, int, int, int]] = [(-start_val, 0, lsy, lsx)]
    while heap:
        neg_bn, steps, y, x = heapq.heappop(heap)
        bn = -neg_bn
        if bn < float(best_bn[y, x]) - 1e-7:
            continue
        if abs(bn - float(best_bn[y, x])) <= 1e-7 and steps > int(best_steps[y, x]):
            continue
        if y == ley and x == lex:
            break

        curr_idx = y * sub_w + x
        next_steps = steps + 1
        for dy, dx in neighbors:
            ny = y + dy
            nx = x + dx
            if 0 <= ny < sub_h and 0 <= nx < sub_w:
                cand_bn = min(bn, float(arr[ry0 + ny, rx0 + nx]))
                prev_bn = float(best_bn[ny, nx])
                if cand_bn > prev_bn + 1e-7 or (
                    abs(cand_bn - prev_bn) <= 1e-7 and next_steps < int(best_steps[ny, nx])
                ):
                    best_bn[ny, nx] = cand_bn
                    best_steps[ny, nx] = next_steps
                    parent[ny, nx] = curr_idx
                    heapq.heappush(heap, (-cand_bn, next_steps, ny, nx))

    path_rev: list[tuple[int, int]] = []
    cy, cx = ley, lex
    while True:
        path_rev.append((rx0 + cx, ry0 + cy))
        if cy == lsy and cx == lsx:
            break
        p_idx = int(parent[cy, cx])
        if p_idx < 0:
            break
        cy, cx = divmod(p_idx, sub_w)
    path = list(reversed(path_rev))

    vals = [float(arr[py, px]) for px, py in path]
    min_pos = int(np.argmin(vals))
    bottleneck = float(vals[min_pos])
    bottleneck_xy = path[min_pos]
    mean_dark = float(np.mean(vals))

    return StrokeContinuityResult(
        start=(sx, sy),
        end=(ex, ey),
        bottleneck_darkness=bottleneck,
        bottleneck_xy=bottleneck_xy,
        mean_path_darkness=mean_dark,
        path_length=len(path),
        is_continuous=bottleneck >= continuous_threshold,
        path=path,
        label=label,
    )


def detect_horizontal_bars(
    darkness: np.ndarray,
    stem_roi: tuple[int, int, int, int] | None = None,
    *,
    darkness_threshold: float = 0.35,
    min_bar_width_ratio: float = 1.6,
    min_bar_width_px: int = 5,
    min_bar_height_px: int = 1,
    merge_gap_px: int = 1,
    min_protrusion_px: int = 2,
) -> StemBarProfile:
    """Detect horizontal crossbars along a vertical stem ROI and check stem protrusion.

    Measures each crossbar's vertical center, thickness, total width, left/right wing spans,
    inter-bar vertical pitch, and whether the vertical stem protrudes above Bar 1 (or below
    the final bar)—key forensic criteria for distinguishing archaic seal variants.
    """
    arr = np.asarray(darkness, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D darkness map, got shape {arr.shape}")
    h, w = arr.shape
    roi = _clamp_roi(stem_roi, h, w) if stem_roi is not None else (0, 0, w, h)
    x0, y0, x1, y1 = roi

    patch = arr[y0:y1, x0:x1]
    ink_mask = arr >= darkness_threshold

    # Identify dominant vertical stem column within stem_roi
    col_scores = (patch >= darkness_threshold).mean(axis=0) * 0.6 + patch.mean(axis=0) * 0.4
    stem_x = x0 + int(np.argmax(col_scores))

    # Measure contiguous horizontal ink run intersecting the stem column on each row
    row_runs: list[tuple[int, int, int, float] | None] = []
    stem_present = np.zeros(y1 - y0, dtype=bool)
    search_rad = 1

    for idx, y in enumerate(range(y0, y1)):
        # Locate ink seed near stem_x on this row
        seed_x: int | None = None
        if ink_mask[y, stem_x]:
            seed_x = stem_x
        else:
            for d in range(1, search_rad + 1):
                if stem_x - d >= x0 and ink_mask[y, stem_x - d]:
                    seed_x = stem_x - d
                    break
                if stem_x + d < x1 and ink_mask[y, stem_x + d]:
                    seed_x = stem_x + d
                    break
        if seed_x is None:
            row_runs.append(None)
            continue

        stem_present[idx] = True
        lx = seed_x
        while lx > x0 and ink_mask[y, lx - 1]:
            lx -= 1
        rx = seed_x + 1
        while rx < x1 and ink_mask[y, rx]:
            rx += 1
        run_w = rx - lx
        mean_d = float(arr[y, lx:rx].mean())
        row_runs.append((lx, rx, run_w, mean_d))

    present_widths = [r[2] for r in row_runs if r is not None]
    if not present_widths:
        return StemBarProfile(
            stem_roi=roi,
            stem_x=stem_x,
            baseline_stem_width=0.0,
            bars=[],
            pitches=[],
            mean_pitch=None,
            protrusion_above_bar1_px=0,
            stem_protrudes_above_bar1=False,
            protrusion_below_last_bar_px=0,
            stem_protrudes_below_last_bar=False,
        )

    baseline_stem_width = max(1.0, float(np.percentile(present_widths, 25.0)))
    width_thresh = max(float(min_bar_width_px), baseline_stem_width * float(min_bar_width_ratio))

    bar_row_flags = np.array(
        [r is not None and r[2] >= width_thresh for r in row_runs],
        dtype=bool,
    )

    # Bridge tiny vertical 1px gaps within a single thick bar
    if merge_gap_px > 0 and bar_row_flags.size > 2:
        filled = bar_row_flags.copy()
        true_idx = np.where(bar_row_flags)[0]
        for i in range(len(true_idx) - 1):
            gap = int(true_idx[i + 1] - true_idx[i] - 1)
            if 0 < gap <= merge_gap_px:
                filled[true_idx[i] + 1 : true_idx[i + 1]] = True
        bar_row_flags = filled

    bars: list[HorizontalBar] = []
    i = 0
    n_rows = len(row_runs)
    while i < n_rows:
        if not bar_row_flags[i]:
            i += 1
            continue
        j = i
        while j < n_rows and bar_row_flags[j]:
            j += 1
        thickness = j - i
        if thickness >= min_bar_height_px:
            valid_slice = [row_runs[k] for k in range(i, j) if row_runs[k] is not None]
            if valid_slice:
                xl = min(r[0] for r in valid_slice)
                xr = max(r[1] for r in valid_slice)
                mean_d = float(np.mean([r[3] for r in valid_slice]))
                y_top = y0 + i
                y_bot = y0 + j
                y_center = (y_top + y_bot - 1) / 2.0
                bars.append(
                    HorizontalBar(
                        index=len(bars) + 1,
                        y_center=y_center,
                        y_top=y_top,
                        y_bottom=y_bot,
                        thickness=thickness,
                        x_left=xl,
                        x_right=xr,
                        width=xr - xl,
                        left_wing=max(0, stem_x - xl),
                        right_wing=max(0, xr - 1 - stem_x),
                        mean_darkness=mean_d,
                    )
                )
        i = j

    pitches = [bars[k + 1].y_center - bars[k].y_center for k in range(len(bars) - 1)]
    mean_pitch = float(np.mean(pitches)) if pitches else None

    protrusion_above = 0
    protrusion_below = 0
    if bars:
        first_idx = bars[0].y_top - y0
        k = first_idx - 1
        while k >= 0 and stem_present[k]:
            protrusion_above += 1
            k -= 1

        last_end_idx = bars[-1].y_bottom - y0
        k = last_end_idx
        while k < n_rows and stem_present[k]:
            protrusion_below += 1
            k += 1

    return StemBarProfile(
        stem_roi=roi,
        stem_x=stem_x,
        baseline_stem_width=baseline_stem_width,
        bars=bars,
        pitches=pitches,
        mean_pitch=mean_pitch,
        protrusion_above_bar1_px=protrusion_above,
        stem_protrudes_above_bar1=protrusion_above >= min_protrusion_px,
        protrusion_below_last_bar_px=protrusion_below,
        stem_protrudes_below_last_bar=protrusion_below >= min_protrusion_px,
    )


def build_ink_trace_sheet(
    source_image: ImageInput,
    darkness: np.ndarray,
    output_path: PathLike[str] | str,
    *,
    title: str | None = None,
    loops: Sequence[LoopOpennessResult] | None = None,
    continuities: Sequence[StrokeContinuityResult] | None = None,
    bar_profile: StemBarProfile | None = None,
    scale: int = 4,
) -> Path:
    """Build a forensic side-by-side sheet: native source | false-color ink contours + metrics."""
    if isinstance(source_image, (str, PathLike)):
        with Image.open(Path(source_image)) as im_raw:
            src_rgb = im_raw.convert("RGB")
    elif isinstance(source_image, Image.Image):
        src_rgb = source_image.convert("RGB")
    else:
        arr = np.asarray(source_image)
        if arr.ndim == 2:
            src_rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
        else:
            src_rgb = Image.fromarray(np.clip(arr[..., :3], 0, 255).astype(np.uint8), mode="RGB")

    h, w = darkness.shape
    sc = max(1, int(scale))
    panel_w, panel_h = w * sc, h * sc
    src_zoom = src_rgb.resize((panel_w, panel_h), Image.Resampling.NEAREST)

    rois = [lp.roi for lp in loops] if loops else []
    if bar_profile is not None:
        rois.append(bar_profile.stem_roi)
    paths = [c.path for c in continuities if c.path] if continuities else []
    bars = bar_profile.bars if bar_profile is not None else []

    contour_im = render_ink_contours(
        darkness,
        scale=sc,
        overlay_paths=paths or None,
        overlay_rois=rois or None,
        overlay_bars=bars or None,
    )

    lines: list[str] = [
        "Bands: white <15% | cream 15-35% | orange 35-50% | red 50-65% | black >65%"
    ]
    if loops:
        for lp in loops:
            ref_txt = f", delta={lp.contrast_delta:+.3f}" if lp.contrast_delta is not None else ""
            lbl = lp.label or f"roi{lp.roi}"
            lines.append(
                f"Loop [{lbl}]: min={lp.min_darkness:.3f} p10={lp.p10_darkness:.3f} "
                f"({lp.classification}{ref_txt})"
            )
    if continuities:
        for ct in continuities:
            lbl = ct.label or f"{ct.start}->{ct.end}"
            lines.append(
                f"Continuity [{lbl}]: bottleneck={ct.bottleneck_darkness:.3f} "
                f"mean={ct.mean_path_darkness:.3f} len={ct.path_length} "
                f"({'CONTINUOUS' if ct.is_continuous else 'BROKEN'})"
            )
    if bar_profile is not None:
        pitch_txt = f"{bar_profile.mean_pitch:.1f}px" if bar_profile.mean_pitch is not None else "n/a"
        lines.append(
            f"Stem x={bar_profile.stem_x} (w={bar_profile.baseline_stem_width:.1f}px): "
            f"{len(bar_profile.bars)} bars, mean_pitch={pitch_txt}, "
            f"protrudes_above_bar1={bar_profile.stem_protrudes_above_bar1} "
            f"({bar_profile.protrusion_above_bar1_px}px)"
        )

    pad = 16
    header_h = 34
    footer_h = 18 + len(lines) * 18
    sheet_w = max(560, panel_w * 2 + pad * 3)
    sheet_h = header_h + panel_h + footer_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (248, 248, 246))
    dr = ImageDraw.Draw(sheet)
    font = load_label_font(13, prefer_cjk=True)

    dr.text((pad, 9), title or "Native-Pixel Ink Darkness & Forensic Trace", fill=(20, 20, 20), font=font)
    sheet.paste(src_zoom, (pad, header_h))
    sheet.paste(contour_im, (pad * 2 + panel_w, header_h))

    y_text = header_h + panel_h + 10
    for line in lines:
        dr.text((pad, y_text), line, fill=(35, 35, 35), font=font)
        y_text += 18

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
