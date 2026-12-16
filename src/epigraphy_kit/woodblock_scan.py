"""Segmentation-free multiprocessing FFT multi-channel ZNCC woodblock page scanner."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from os import PathLike
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy import signal

from epigraphy_kit.features import (
    DEFAULT_CHANNEL_WEIGHTS,
    TemplateSpec,
    build_multiscale_templates,
    make_multichannel_maps,
)
from epigraphy_kit.preprocess import (
    ArtifactExtractConfig,
    PageExtractConfig,
    extract_artifact_ink,
    extract_woodblock_page_ink,
)


@dataclass(frozen=True)
class ScanHit:
    """A single candidate glyph detection on a woodblock page."""

    score: float
    page: str
    page_path: str
    x: int
    y: int
    w: int
    h: int

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(float(self.score), 4),
            "page": self.page,
            "page_path": self.page_path,
            "x": int(self.x),
            "y": int(self.y),
            "w": int(self.w),
            "h": int(self.h),
        }


@dataclass(frozen=True)
class ScanConfig:
    """Configuration for sliding-window FFT ZNCC woodblock page scanning."""

    heights: tuple[int, ...] = (24, 29)
    aspect_factors: tuple[float, ...] = (0.88, 1.04)
    min_width: int = 14
    max_width: int = 44
    template_pad: int = 2
    channel_weights: tuple[float, ...] = DEFAULT_CHANNEL_WEIGHTS
    min_score: float = 0.35
    ink_mass_ratio: float = 0.35
    max_ink_mass_ratio: float | None = None
    variance_floor: float = 0.50
    nms_radius: int = 18
    max_hits_per_page: int = 4
    top_k_per_scale: int = 24
    top_k_global: int = 30
    workers: int = 4
    page_config: PageExtractConfig = field(default_factory=PageExtractConfig)
    artifact_config: ArtifactExtractConfig = field(default_factory=ArtifactExtractConfig)


@dataclass(frozen=True)
class PageCooccurrence:
    """Aggregate multi-glyph co-occurrence ranking entry for a single scanned page."""

    page: str
    page_path: str
    total_score: float
    matched_queries: int
    query_scores: dict[str, float]
    query_hits: dict[str, ScanHit]

    def to_dict(self) -> dict[str, object]:
        return {
            "page": self.page,
            "page_path": self.page_path,
            "total_score": round(float(self.total_score), 4),
            "matched_queries": int(self.matched_queries),
            "query_scores": {k: round(float(v), 4) for k, v in self.query_scores.items()},
            "query_hits": {k: hit.to_dict() for k, hit in self.query_hits.items()},
        }


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of single-page ground-truth calibration."""

    query_name: str
    page_path: str
    hits: list[ScanHit]
    elapsed_seconds: float
    matched_rank: int | None = None
    best_iou: float | None = None


def render_pdf_pages(
    pdf_path: PathLike[str] | str,
    output_dir: PathLike[str] | str,
    dpi: int = 85,
    first_page: int | None = None,
    last_page: int | None = None,
    prefix: str = "p",
) -> list[Path]:
    """Render pages of a PDF archive to PNG files using ``pdftoppm`` (Poppler)."""
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        raise RuntimeError(
            "pdftoppm is not installed or not on PATH. "
            "Install Poppler (e.g. `brew install poppler` or `apt install poppler-utils`) "
            "to render PDF pages directly."
        )
    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [pdftoppm, "-png", "-r", str(dpi)]
    if first_page is not None:
        cmd.extend(["-f", str(first_page)])
    if last_page is not None:
        cmd.extend(["-l", str(last_page)])
    cmd.extend([str(pdf), str(out_dir / prefix)])

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return sorted(out_dir.glob(f"{prefix}-*.png"))


def box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two ``(x, y, w, h)`` bounding boxes."""
    ax0, ay0, aw, ah = box_a
    bx0, by0, bw, bh = box_b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


def non_max_suppression(
    hits: Sequence[ScanHit],
    radius: int = 18,
    max_hits: int | None = None,
) -> list[ScanHit]:
    """Deduplicate spatially overlapping detections on the same page by highest score."""
    ordered = sorted(hits, key=lambda h: h.score, reverse=True)
    kept: list[ScanHit] = []
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            if (
                candidate.page == existing.page
                and abs(candidate.x - existing.x) < radius
                and abs(candidate.y - existing.y) < radius
            ):
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(candidate)
        if max_hits is not None and len(kept) >= max_hits:
            break
    return kept


def compute_page_stats(
    page_ink: np.ndarray,
    page_chans: Sequence[np.ndarray],
    sizes: Iterable[tuple[int, int]],
    variance_floor: float = 0.50,
) -> dict[tuple[int, int], tuple[np.ndarray, list[np.ndarray]]]:
    """Precompute local ink mass and per-channel variance denominators for each template size."""
    h, w = page_ink.shape
    stats: dict[tuple[int, int], tuple[np.ndarray, list[np.ndarray]]] = {}
    for th, tw in set(sizes):
        if th > h or tw > w:
            continue
        ones = np.ones((th, tw), dtype=np.float32)
        area = float(th * tw)
        ink_sum = signal.fftconvolve(page_ink, ones, mode="valid").astype(np.float32)
        denoms: list[np.ndarray] = []
        for ch in page_chans:
            s1 = signal.fftconvolve(ch, ones, mode="valid")
            s2 = signal.fftconvolve(ch * ch, ones, mode="valid")
            var = np.maximum(s2 - (s1 * s1) / area, 1e-4)
            denoms.append((np.sqrt(var) + variance_floor).astype(np.float32))
        stats[(th, tw)] = (ink_sum, denoms)
    return stats


def score_template_on_page(
    page_chans: Sequence[np.ndarray],
    template: TemplateSpec,
    ink_sum: np.ndarray,
    denoms: Sequence[np.ndarray],
    ink_mass_ratio: float = 0.35,
    max_ink_mass_ratio: float | None = None,
) -> np.ndarray:
    """Evaluate a 5-channel ZNCC score map for one template across a page via FFT."""
    h, w = page_chans[0].shape
    smap = np.zeros((h - template.height + 1, w - template.width + 1), dtype=np.float32)
    for ch, tch, wt, den in zip(page_chans, template.channels, template.weights, denoms):
        num = signal.fftconvolve(ch, tch[::-1, ::-1], mode="valid")
        smap += wt * (num / den)
    if ink_mass_ratio > 0.0:
        smap[ink_sum < template.ink_mass * ink_mass_ratio] = -1.0
    if max_ink_mass_ratio is not None and max_ink_mass_ratio > 0.0:
        smap[ink_sum > template.ink_mass * max_ink_mass_ratio] = -1.0
    return smap


def scan_single_page(
    page_path: PathLike[str] | str,
    query_templates: Mapping[str, Sequence[TemplateSpec]],
    config: ScanConfig | None = None,
) -> dict[str, list[ScanHit]]:
    """Scan a single woodblock page against one or more precomputed query template sets."""
    cfg = config or ScanConfig()
    path = Path(page_path)
    page_id = path.stem

    page_ink = extract_woodblock_page_ink(path, cfg.page_config)
    page_chans = make_multichannel_maps(page_ink)
    all_sizes = {
        (t.height, t.width)
        for templates in query_templates.values()
        for t in templates
    }
    stats = compute_page_stats(
        page_ink, page_chans, all_sizes, variance_floor=cfg.variance_floor
    )

    results: dict[str, list[ScanHit]] = {}
    for qname, templates in query_templates.items():
        hits: list[ScanHit] = []
        for tmpl in templates:
            size_key = (tmpl.height, tmpl.width)
            if size_key not in stats:
                continue
            ink_sum, denoms = stats[size_key]
            smap = score_template_on_page(
                page_chans,
                tmpl,
                ink_sum,
                denoms,
                ink_mass_ratio=cfg.ink_mass_ratio,
                max_ink_mass_ratio=cfg.max_ink_mass_ratio,
            )
            if smap.size == 0:
                continue
            flat = smap.ravel()
            k = min(cfg.top_k_per_scale, flat.size)
            top_idx = np.argpartition(-flat, k - 1)[:k]
            top_idx = top_idx[np.argsort(-flat[top_idx])]
            smap_w = smap.shape[1]
            for fi in top_idx:
                sc = float(flat[fi])
                if sc < cfg.min_score:
                    break
                y, x = divmod(int(fi), smap_w)
                hits.append(
                    ScanHit(
                        score=sc,
                        page=page_id,
                        page_path=str(path),
                        x=x,
                        y=y,
                        w=tmpl.width,
                        h=tmpl.height,
                    )
                )
        results[qname] = non_max_suppression(
            hits, radius=cfg.nms_radius, max_hits=cfg.max_hits_per_page
        )
    return results


# Worker state for multiprocessing.Pool
_WORKER_TEMPLATES: dict[str, list[TemplateSpec]] | None = None
_WORKER_CONFIG: ScanConfig | None = None


def _init_worker(templates: dict[str, list[TemplateSpec]], config: ScanConfig) -> None:
    global _WORKER_TEMPLATES, _WORKER_CONFIG
    _WORKER_TEMPLATES = templates
    _WORKER_CONFIG = config


def _worker_scan(page_path: str) -> dict[str, list[ScanHit]]:
    assert _WORKER_TEMPLATES is not None and _WORKER_CONFIG is not None
    return scan_single_page(page_path, _WORKER_TEMPLATES, _WORKER_CONFIG)


def prepare_query_templates(
    query_paths: Mapping[str, PathLike[str] | str],
    config: ScanConfig | None = None,
) -> tuple[dict[str, list[TemplateSpec]], dict[str, np.ndarray]]:
    """Extract artifact ink and build multi-scale ZNCC templates for all queries."""
    cfg = config or ScanConfig()
    templates: dict[str, list[TemplateSpec]] = {}
    crops: dict[str, np.ndarray] = {}
    for name, qpath in query_paths.items():
        crop = extract_artifact_ink(qpath, cfg.artifact_config)
        crops[name] = crop
        templates[name] = build_multiscale_templates(
            crop,
            heights=cfg.heights,
            aspect_factors=cfg.aspect_factors,
            min_width=cfg.min_width,
            max_width=cfg.max_width,
            pad=cfg.template_pad,
            weights=cfg.channel_weights,
        )
    return templates, crops


def rank_page_cooccurrence(
    hits_by_query: Mapping[str, Sequence[ScanHit]],
    *,
    min_query_score: float = 0.0,
    top_k: int = 20,
) -> list[PageCooccurrence]:
    """Rank pages by aggregate multi-glyph co-occurrence score across all queries.

    For each page, takes the highest-scoring detection of each query glyph (if its
    score is at least ``min_query_score``) and sums them to surface single vessels,
    stelae, or woodblock plates that contain multiple query characters together.
    """
    query_names = list(hits_by_query.keys())
    page_best: dict[str, dict[str, ScanHit]] = {}
    page_paths: dict[str, str] = {}

    for qname, hits in hits_by_query.items():
        for hit in hits:
            if hit.score < min_query_score:
                continue
            page_paths[hit.page] = hit.page_path
            qmap = page_best.setdefault(hit.page, {})
            prev = qmap.get(qname)
            if prev is None or hit.score > prev.score:
                qmap[qname] = hit

    ranked: list[PageCooccurrence] = []
    for page, qmap in page_best.items():
        q_scores = {q: (float(qmap[q].score) if q in qmap else 0.0) for q in query_names}
        total = float(sum(q_scores.values()))
        matched = sum(1 for q in query_names if q in qmap)
        ranked.append(
            PageCooccurrence(
                page=page,
                page_path=page_paths[page],
                total_score=total,
                matched_queries=matched,
                query_scores=q_scores,
                query_hits=dict(qmap),
            )
        )

    ranked.sort(key=lambda item: (-item.total_score, -item.matched_queries, item.page))
    return ranked[:top_k]


def scan_woodblock_cooccurrence(
    query_paths: Mapping[str, PathLike[str] | str],
    page_paths: Sequence[PathLike[str] | str],
    config: ScanConfig | None = None,
    *,
    top_k_pages: int = 20,
    min_query_score: float = 0.0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, list[ScanHit]], list[PageCooccurrence]]:
    """Scan pages for multiple query glyphs and rank pages by multi-glyph co-occurrence.

    Unlike calling ``rank_page_cooccurrence`` on globally truncated ``scan_woodblock_pages``
    output, this preserves every page's per-query best hit before truncating per-query
    lists to ``config.top_k_global``.
    """
    cfg = config or ScanConfig()
    pages = [str(Path(p)) for p in page_paths]
    query_templates, _ = prepare_query_templates(query_paths, cfg)
    all_hits: dict[str, list[ScanHit]] = {q: [] for q in query_paths}
    per_page_hits: dict[str, list[ScanHit]] = {q: [] for q in query_paths}

    if not pages:
        return all_hits, []

    total = len(pages)
    if cfg.workers <= 1 or total == 1:
        for idx, p in enumerate(pages, 1):
            res = scan_single_page(p, query_templates, cfg)
            for q in query_paths:
                all_hits[q].extend(res[q])
                if res[q]:
                    per_page_hits[q].append(res[q][0])
            if progress_callback is not None:
                progress_callback(idx, total)
    else:
        n_workers = min(cfg.workers, total)
        chunksize = max(1, min(8, total // (n_workers * 2) or 1))
        with Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(query_templates, cfg),
        ) as pool:
            for idx, res in enumerate(
                pool.imap_unordered(_worker_scan, pages, chunksize=chunksize), 1
            ):
                for q in query_paths:
                    all_hits[q].extend(res[q])
                    if res[q]:
                        per_page_hits[q].append(res[q][0])
                if progress_callback is not None:
                    progress_callback(idx, total)

    for q in query_paths:
        all_hits[q].sort(key=lambda h: h.score, reverse=True)
        all_hits[q] = all_hits[q][: cfg.top_k_global]

    cooccurrence = rank_page_cooccurrence(
        per_page_hits,
        min_query_score=min_query_score,
        top_k=top_k_pages,
    )
    return all_hits, cooccurrence


def scan_woodblock_pages(
    query_paths: Mapping[str, PathLike[str] | str],
    page_paths: Sequence[PathLike[str] | str],
    config: ScanConfig | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, list[ScanHit]]:
    """Scan a collection of woodblock page images for one or more query glyphs.

    Uses a worker process pool when ``config.workers > 1`` and multiple pages are
    provided, sharing per-page FFT variance statistics across all queries.
    """
    hits, _ = scan_woodblock_cooccurrence(
        query_paths=query_paths,
        page_paths=page_paths,
        config=config,
        top_k_pages=0,
        progress_callback=progress_callback,
    )
    return hits


def calibrate_page(
    query_path: PathLike[str] | str,
    page_path: PathLike[str] | str,
    config: ScanConfig | None = None,
    expected_box: tuple[int, int, int, int] | None = None,
    iou_threshold: float = 0.25,
    top_k: int = 10,
) -> CalibrationResult:
    """Run single-page ground-truth calibration for one query glyph on a known page."""
    t0 = time.perf_counter()
    base_cfg = config or ScanConfig()
    calib_cfg = ScanConfig(
        heights=base_cfg.heights,
        aspect_factors=base_cfg.aspect_factors,
        min_width=base_cfg.min_width,
        max_width=base_cfg.max_width,
        template_pad=base_cfg.template_pad,
        channel_weights=base_cfg.channel_weights,
        min_score=-1.0,
        ink_mass_ratio=base_cfg.ink_mass_ratio,
        max_ink_mass_ratio=base_cfg.max_ink_mass_ratio,
        variance_floor=base_cfg.variance_floor,
        nms_radius=base_cfg.nms_radius,
        max_hits_per_page=top_k,
        top_k_per_scale=max(base_cfg.top_k_per_scale, top_k * 4),
        top_k_global=top_k,
        workers=1,
        page_config=base_cfg.page_config,
        artifact_config=base_cfg.artifact_config,
    )
    qpath = Path(query_path)
    qname = qpath.stem
    query_templates, _ = prepare_query_templates({qname: qpath}, calib_cfg)
    hits = scan_single_page(page_path, query_templates, calib_cfg)[qname]

    matched_rank: int | None = None
    best_iou: float | None = None
    if expected_box is not None:
        ious = [box_iou((h.x, h.y, h.w, h.h), expected_box) for h in hits]
        best_iou = max(ious) if ious else 0.0
        for rank, iou in enumerate(ious, 1):
            if iou >= iou_threshold:
                matched_rank = rank
                break

    elapsed = time.perf_counter() - t0
    return CalibrationResult(
        query_name=qname,
        page_path=str(Path(page_path)),
        hits=hits,
        elapsed_seconds=elapsed,
        matched_rank=matched_rank,
        best_iou=best_iou,
    )


def export_hits_json(
    results: Mapping[str, Sequence[ScanHit]],
    output_path: PathLike[str] | str,
    cooccurrence_pages: Sequence[PageCooccurrence] | None = None,
) -> Path:
    """Serialize scan hits (and optional page co-occurrence rankings) to a JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {}
    if cooccurrence_pages is not None:
        payload["top_cooccurrence_pages"] = [item.to_dict() for item in cooccurrence_pages]
    for name, hits in results.items():
        payload[name] = [hit.to_dict() for hit in hits]
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
