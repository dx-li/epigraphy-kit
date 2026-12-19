"""Python bridge for discovering and dispatching compute-heavy tasks to the compiled `epigraphy-rs` Rust binary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from os import PathLike
from pathlib import Path
from typing import Any, Sequence

ENV_RUST_BIN = "EPIGRAPHY_RS_BIN"


def _candidate_repo_binaries() -> list[Path]:
    """Return candidate repo-relative paths for compiled `epigraphy-rs` binaries."""
    pkg_dir = Path(__file__).resolve().parent
    exe_name = "epigraphy-rs.exe" if os.name == "nt" else "epigraphy-rs"
    candidates: list[Path] = []
    # Editable checkout layout: <repo>/src/epigraphy_kit/rust_bridge.py -> <repo>/rust/target/...
    for parent in (pkg_dir.parent.parent, Path.cwd()):
        candidates.append(parent / "rust" / "target" / "release" / exe_name)
        candidates.append(parent / "rust" / "target" / "debug" / exe_name)
    return candidates


def find_rust_binary(explicit_path: PathLike[str] | str | None = None) -> Path | None:
    """Locate a compiled `epigraphy-rs` executable.

    Search order:
      1. ``explicit_path`` argument (if provided)
      2. ``EPIGRAPHY_RS_BIN`` environment variable
      3. Repo-relative ``rust/target/release/epigraphy-rs`` (then ``debug``)
      4. ``epigraphy-rs`` on system ``PATH``
    """
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() and os.access(p, os.X_OK) else None

    env_val = os.environ.get(ENV_RUST_BIN)
    if env_val:
        p = Path(env_val)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    for cand in _candidate_repo_binaries():
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    which = shutil.which("epigraphy-rs")
    if which:
        return Path(which)
    return None


def has_rust_engine(explicit_path: PathLike[str] | str | None = None) -> bool:
    """Return True if a runnable `epigraphy-rs` binary is available."""
    return find_rust_binary(explicit_path) is not None


def _require_rust_binary(explicit_path: PathLike[str] | str | None = None) -> Path:
    bin_path = find_rust_binary(explicit_path)
    if bin_path is None:
        raise FileNotFoundError(
            "Compiled `epigraphy-rs` binary not found. Build it with "
            "`cd rust && cargo build --release` or set EPIGRAPHY_RS_BIN, "
            "or pass `--engine python` to use the pure-Python engine."
        )
    return bin_path


def _run_rust_cli(
    bin_path: Path,
    args: Sequence[str],
    *,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"epigraphy-rs exited with code {proc.returncode}: {err_msg}"
        )
    return proc


def _format_angles_spec(angles: str | Sequence[float] | None) -> str:
    if angles is None:
        return "0"
    if isinstance(angles, str):
        s = angles.strip()
        return s if s else "0"
    vals = [f"{float(a):g}" for a in angles]
    return ",".join(vals) if vals else "0"


def _normalize_query_paths(
    query_path: PathLike[str] | str | Sequence[PathLike[str] | str],
) -> list[str]:
    if isinstance(query_path, (str, PathLike)):
        return [str(query_path)]
    queries = [str(q) for q in query_path]
    if not queries:
        raise ValueError("query_path must contain at least one image path")
    return queries


def _format_expected_spec(expected: str | Sequence[str] | None) -> str | None:
    if expected is None:
        return None
    if isinstance(expected, str):
        return expected if expected else None
    joined = "".join(str(c) for c in expected if c)
    return joined if joined else None


def run_rust_match_codh(
    query_path: PathLike[str] | str | Sequence[PathLike[str] | str],
    zip_paths: Sequence[PathLike[str] | str],
    *,
    mode: str = "balanced",
    top_k: int | None = None,
    max_per_char: int = 2,
    per_char: int = 0,
    min_book_freq: int = 0,
    chars: str | None = None,
    chars_file: PathLike[str] | str | None = None,
    expand_variants: bool = False,
    expected: str | Sequence[str] | None = None,
    color_query: bool = False,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    mirror: bool = False,
    preserve_aspect: bool = True,
    multi_aspect: bool = False,
    dedup_identical: bool = True,
    zscore_books: bool = False,
    save_mask: PathLike[str] | str | None = None,
    angles: str | Sequence[float] = "0",
    chamfer_weight: float = 0.0,
    top_weight: float = 1.0,
    bot_weight: float = 1.0,
    thinning: str = "zhang-suen",
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 6,
    sheet_limit: int | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run parallel Rust CODH Tensho ZIP matching via `epigraphy-rs match-codh`.

    Accepts either a single query path (returning the single-query JSON report with ``matches``)
    or a sequence of 2+ query paths (decoding each ZIP entry once in a single parallel pass and
    returning a batch JSON report with ``results: [{query, query_name, matches, ...}, ...]``).
    """
    bin_path = _require_rust_binary(rust_bin)
    queries = _normalize_query_paths(query_path)
    expected_spec = _format_expected_spec(expected)
    angles_spec = _format_angles_spec(angles)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_codh_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "codh.json")
        cmd: list[str] = ["match-codh"]
        for q in queries:
            cmd.extend(["--query", q])
        cmd.extend(
            [
                "--zips",
                *[str(z) for z in zip_paths],
                "--mode",
                mode,
                "--max-per-char",
                str(int(max_per_char)),
                f"--angles={angles_spec}",
                "--chamfer-weight",
                str(float(chamfer_weight)),
                "--top-weight",
                str(float(top_weight)),
                "--bot-weight",
                str(float(bot_weight)),
                "--thinning",
                thinning,
                "--threads",
                str(int(threads)),
                "--json-out",
                str(out_json),
            ]
        )
        if top_k is not None:
            cmd.extend(["--top", str(int(top_k))])
        elif not (per_char > 0 and (chars or chars_file)):
            cmd.extend(["--top", "50"])
        if per_char and int(per_char) > 0:
            cmd.extend(["--per-char", str(int(per_char))])
        if min_book_freq and int(min_book_freq) > 1:
            cmd.extend(["--min-book-freq", str(int(min_book_freq))])
        if chars:
            cmd.extend(["--chars", chars])
        if chars_file:
            cmd.extend(["--chars-file", str(chars_file)])
        if expand_variants:
            cmd.append("--expand-variants")
        if expected_spec:
            cmd.extend(["--expected", expected_spec])
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if mirror:
            cmd.append("--mirror")
        if multi_aspect:
            cmd.append("--multi-aspect")
        elif preserve_aspect:
            cmd.append("--preserve-aspect")
        else:
            cmd.append("--stretch")
        if not dedup_identical:
            cmd.append("--no-dedup")
        if zscore_books:
            cmd.append("--zscore-books")
        if save_mask is not None:
            cmd.extend(["--save-mask", str(save_mask)])
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                ]
            )
            if sheet_limit is not None:
                cmd.extend(["--sheet-limit", str(int(sheet_limit))])
            elif not (per_char and int(per_char) > 0):
                cmd.extend(["--sheet-limit", "48"])

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


match_codh = run_rust_match_codh


def match_parts_codh(
    query_path: PathLike[str] | str | Sequence[PathLike[str] | str],
    zip_paths: Sequence[PathLike[str] | str],
    *,
    parts_preset: str = "strips3",
    parts: str | None = None,
    part_weights: str | Sequence[float] | None = None,
    agg: str = "mean",
    drop_worst: int = 1,
    slide_tol: float = 0.08,
    whole_weight: float = 0.0,
    chamfer_weight: float = 0.45,
    angles: str | Sequence[float] = "-8,0,8",
    top_k: int = 50,
    max_per_char: int = 2,
    per_part_top: int = 15,
    min_book_freq: int = 0,
    chars: str | None = None,
    chars_file: PathLike[str] | str | None = None,
    expand_variants: bool = False,
    expected: str | Sequence[str] | None = None,
    color_query: bool = False,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    mirror: bool = False,
    part_aspect: str | None = None,
    preserve_aspect: bool | None = None,
    dedup_identical: bool = True,
    zscore_books: bool = False,
    save_mask: PathLike[str] | str | None = None,
    thinning: str = "zhang-suen",
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 6,
    sheet_limit: int = 48,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run multi-part / sub-component CODH matching via `epigraphy-rs match-parts`.

    Accepts either a single query path (returning the single-query JSON report with ``matches``
    and ``per_part_top``) or a sequence of 2+ query paths (decoding and describing each candidate
    glyph and its sub-parts once and returning a batch JSON report with ``results``).
    """
    bin_path = _require_rust_binary(rust_bin)
    queries = _normalize_query_paths(query_path)
    expected_spec = _format_expected_spec(expected)
    angles_spec = _format_angles_spec(angles)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_parts_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "parts.json")
        cmd: list[str] = ["match-parts"]
        for q in queries:
            cmd.extend(["--query", q])
        cmd.extend(
            [
                "--zips",
                *[str(z) for z in zip_paths],
                "--agg",
                agg,
                "--drop-worst",
                str(int(drop_worst)),
                "--slide-tol",
                str(float(slide_tol)),
                "--whole-weight",
                str(float(whole_weight)),
                "--chamfer-weight",
                str(float(chamfer_weight)),
                f"--angles={angles_spec}",
                "--top",
                str(int(top_k)),
                "--max-per-char",
                str(int(max_per_char)),
                "--per-part-top",
                str(int(per_part_top)),
                "--thinning",
                thinning,
                "--threads",
                str(int(threads)),
                "--json-out",
                str(out_json),
            ]
        )
        if parts is not None:
            cmd.extend(["--parts", parts])
        else:
            if parts_preset not in ("strips3", "quad", "cols2", "rows2"):
                raise ValueError(
                    f"parts_preset must be 'strips3', 'quad', 'cols2', or 'rows2', got {parts_preset!r}"
                )
            cmd.extend(["--parts-preset", parts_preset])
        if part_weights is not None:
            w_spec = (
                part_weights
                if isinstance(part_weights, str)
                else ",".join(f"{float(w):g}" for w in part_weights)
            )
            cmd.extend(["--part-weights", w_spec])
        if min_book_freq and int(min_book_freq) > 1:
            cmd.extend(["--min-book-freq", str(int(min_book_freq))])
        if chars:
            cmd.extend(["--chars", chars])
        if chars_file:
            cmd.extend(["--chars-file", str(chars_file)])
        if expand_variants:
            cmd.append("--expand-variants")
        if expected_spec:
            cmd.extend(["--expected", expected_spec])
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if mirror:
            cmd.append("--mirror")
        if part_aspect is not None:
            if part_aspect not in ("multi", "letterbox", "stretch"):
                raise ValueError(
                    f"part_aspect must be 'multi', 'letterbox', or 'stretch', got {part_aspect!r}"
                )
            cmd.extend(["--part-aspect", part_aspect])
        elif preserve_aspect is not None:
            cmd.append("--preserve-aspect" if preserve_aspect else "--stretch")
        else:
            cmd.extend(["--part-aspect", "multi"])
        if not dedup_identical:
            cmd.append("--no-dedup")
        if zscore_books:
            cmd.append("--zscore-books")
        if save_mask is not None:
            cmd.extend(["--save-mask", str(save_mask)])
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                    "--sheet-limit",
                    str(int(sheet_limit)),
                ]
            )

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


run_rust_match_parts = match_parts_codh


def run_rust_trace_ink(
    image_path: PathLike[str] | str,
    *,
    color: bool = False,
    bg_sigma: float | None = None,
    scale: int = 4,
    loop_rois: Sequence[Sequence[int]] | None = None,
    ref_rois: Sequence[Sequence[int]] | None = None,
    continuities: Sequence[Sequence[int]] | None = None,
    connectivity: int = 8,
    stem_roi: Sequence[int] | None = None,
    detect_bars: bool = False,
    bar_threshold: float = 0.35,
    json_out: PathLike[str] | str | None = None,
    contour_out: PathLike[str] | str | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run native-pixel ink forensics via `epigraphy-rs trace-ink`."""
    bin_path = _require_rust_binary(rust_bin)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_trace_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "trace.json")
        cmd: list[str] = [
            "trace-ink",
            "--image",
            str(image_path),
            "--scale",
            str(int(scale)),
            "--connectivity",
            str(int(connectivity)),
            "--bar-threshold",
            str(float(bar_threshold)),
            "--json-out",
            str(out_json),
        ]
        if color:
            cmd.append("--color")
        if bg_sigma is not None:
            cmd.extend(["--bg-sigma", str(float(bg_sigma))])
        for roi in loop_rois or []:
            cmd.extend(["--loop-roi", ",".join(str(int(v)) for v in roi)])
        for roi in ref_rois or []:
            cmd.extend(["--ref-roi", ",".join(str(int(v)) for v in roi)])
        for pair in continuities or []:
            cmd.extend(["--continuity", ",".join(str(int(v)) for v in pair)])
        if stem_roi is not None:
            cmd.extend(["--stem-roi", ",".join(str(int(v)) for v in stem_roi)])
        if detect_bars:
            cmd.append("--detect-bars")
        if contour_out is not None:
            cmd.extend(["--contour-out", str(contour_out)])

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def run_rust_segment_scan(
    pages_dir: PathLike[str] | str,
    query_paths: Sequence[PathLike[str] | str],
    *,
    mode: str = "balanced",
    top_k: int = 50,
    color_query: bool = False,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    mirror: bool = False,
    preserve_aspect: bool = True,
    multi_aspect: bool = False,
    manifest: PathLike[str] | str | None = None,
    save_mask: PathLike[str] | str | None = None,
    angles: str | Sequence[float] = "0",
    chamfer_weight: float = 0.0,
    top_weight: float = 1.0,
    bot_weight: float = 1.0,
    dilate_radius: int = 2,
    merge_vgap: int = 0,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    min_fill: float | None = None,
    max_fill: float | None = None,
    min_aspect: float | None = None,
    max_aspect: float | None = None,
    crop_box: Sequence[float] | str | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
    max_per_page: int = 0,
    polarity: str = "dark",
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 8,
    sheet_limit: int = 48,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run connected-component woodblock page segmentation & matching via `epigraphy-rs segment-scan`."""
    bin_path = _require_rust_binary(rust_bin)
    angles_spec = _format_angles_spec(angles)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_seg_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "segment.json")
        cmd: list[str] = [
            "segment-scan",
            "--pages-dir",
            str(pages_dir),
            "--query",
            *[str(q) for q in query_paths],
            "--mode",
            mode,
            "--top",
            str(int(top_k)),
            f"--angles={angles_spec}",
            "--chamfer-weight",
            str(float(chamfer_weight)),
            "--top-weight",
            str(float(top_weight)),
            "--bot-weight",
            str(float(bot_weight)),
            "--dilate-radius",
            str(int(dilate_radius)),
            "--polarity",
            polarity,
            "--threads",
            str(int(threads)),
            "--json-out",
            str(out_json),
        ]
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if mirror:
            cmd.append("--mirror")
        if multi_aspect:
            cmd.append("--multi-aspect")
        elif preserve_aspect:
            cmd.append("--preserve-aspect")
        else:
            cmd.append("--stretch")
        if merge_vgap and int(merge_vgap) > 0:
            cmd.extend(["--merge-vgap", str(int(merge_vgap))])
        if manifest is not None:
            cmd.extend(["--manifest", str(manifest)])
        if save_mask is not None:
            cmd.extend(["--save-mask", str(save_mask)])
        if min_width is not None:
            cmd.extend(["--min-width", str(int(min_width))])
        if max_width is not None:
            cmd.extend(["--max-width", str(int(max_width))])
        if min_height is not None:
            cmd.extend(["--min-height", str(int(min_height))])
        if max_height is not None:
            cmd.extend(["--max-height", str(int(max_height))])
        if min_fill is not None:
            cmd.extend(["--min-fill", str(float(min_fill))])
        if max_fill is not None:
            cmd.extend(["--max-fill", str(float(max_fill))])
        if min_aspect is not None:
            cmd.extend(["--min-aspect", str(float(min_aspect))])
        if max_aspect is not None:
            cmd.extend(["--max-aspect", str(float(max_aspect))])
        if crop_box is not None:
            if isinstance(crop_box, str):
                crop_spec = crop_box
            else:
                crop_spec = ",".join(str(float(v)) for v in crop_box)
            cmd.extend(["--crop-box", crop_spec])
        if page_from is not None:
            cmd.extend(["--page-from", str(int(page_from))])
        if page_to is not None:
            cmd.extend(["--page-to", str(int(page_to))])
        if max_per_page and int(max_per_page) > 0:
            cmd.extend(["--max-per-page", str(int(max_per_page))])
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                    "--sheet-limit",
                    str(int(sheet_limit)),
                ]
            )

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


segment_scan = run_rust_segment_scan


def run_rust_window_scan(
    pages_dir: PathLike[str] | str,
    query_paths: Sequence[PathLike[str] | str],
    *,
    scales: str | Sequence[tuple[int, int]] = "56x64,76x88",
    stride: int | None = None,
    min_fill: float = 0.08,
    max_fill: float = 0.45,
    max_border_ink: float = 1.0,
    strip_lines: bool = True,
    nms_iou: float = 0.35,
    max_per_page: int = 3,
    crop_box: Sequence[float] | str | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
    polarity: str = "dark",
    mode: str = "balanced",
    color_query: bool = False,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    mirror: bool = False,
    preserve_aspect: bool = True,
    angles: str | Sequence[float] = "0",
    chamfer_weight: float = 0.0,
    top_weight: float = 1.0,
    bot_weight: float = 1.0,
    top_k: int = 50,
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 8,
    sheet_limit: int = 48,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run connectedness-independent multi-scale sliding-window scan via `epigraphy-rs window-scan`."""
    bin_path = _require_rust_binary(rust_bin)
    if isinstance(scales, str):
        scales_spec = scales
    else:
        scales_spec = ",".join(f"{int(w)}x{int(h)}" for w, h in scales)
    angles_spec = _format_angles_spec(angles)

    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_win_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "window.json")
        cmd: list[str] = [
            "window-scan",
            "--pages-dir",
            str(pages_dir),
            "--query",
            *[str(q) for q in query_paths],
            "--scales",
            scales_spec,
            "--min-fill",
            str(float(min_fill)),
            "--max-fill",
            str(float(max_fill)),
            "--max-border-ink",
            str(float(max_border_ink)),
            "--strip-lines",
            "true" if strip_lines else "false",
            "--nms-iou",
            str(float(nms_iou)),
            "--max-per-page",
            str(int(max_per_page)),
            "--polarity",
            polarity,
            "--mode",
            mode,
            f"--angles={angles_spec}",
            "--chamfer-weight",
            str(float(chamfer_weight)),
            "--top-weight",
            str(float(top_weight)),
            "--bot-weight",
            str(float(bot_weight)),
            "--top",
            str(int(top_k)),
            "--threads",
            str(int(threads)),
            "--json-out",
            str(out_json),
        ]
        if stride is not None:
            cmd.extend(["--stride", str(int(stride))])
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if mirror:
            cmd.append("--mirror")
        if preserve_aspect:
            cmd.append("--preserve-aspect")
        else:
            cmd.append("--stretch")
        if crop_box is not None:
            crop_spec = (
                crop_box
                if isinstance(crop_box, str)
                else ",".join(str(float(v)) for v in crop_box)
            )
            cmd.extend(["--crop-box", crop_spec])
        if page_from is not None:
            cmd.extend(["--page-from", str(int(page_from))])
        if page_to is not None:
            cmd.extend(["--page-to", str(int(page_to))])
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                    "--sheet-limit",
                    str(int(sheet_limit)),
                ]
            )

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def _format_id_list(ids: Sequence[int] | str) -> str:
    if isinstance(ids, str):
        s = ids.strip()
        if not s:
            raise ValueError("component IDs must be non-empty")
        return s
    vals = [str(int(i)) for i in ids]
    if not vals:
        raise ValueError("component IDs must be non-empty")
    return ",".join(vals)


def _format_keep_boxes(
    keep_box: str | Sequence[float] | Sequence[str] | None,
) -> list[str]:
    if keep_box is None:
        return []
    if isinstance(keep_box, str):
        s = keep_box.strip()
        return [s] if s else []
    items = list(keep_box)
    if not items:
        return []
    if all(isinstance(v, (int, float)) for v in items):
        return [",".join(f"{float(v):g}" for v in items)]
    return [str(v).strip() for v in items if str(v).strip()]


def extract_components(
    image_path: PathLike[str] | str,
    *,
    threshold: int | None = None,
    local_bg: bool = True,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    close_radius: int = 0,
    color_ink: bool = False,
    min_area: int = 20,
    cut_lines: Sequence[str] | None = None,
    map_out: PathLike[str] | str | None = None,
    json_out: PathLike[str] | str | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Inspect 8-connected ink components via `epigraphy-rs components`.

    Uses local Gaussian/box background subtraction by default (``local_bg=True``) so curved-vessel
    shadow gradients never merge into foreground ink components. Pass ``local_bg=False`` for legacy
    global auto-Otsu or an explicit ``threshold`` (0–255) to override.

    Returns the parsed JSON report containing image dimensions, threshold, ``local_bg``, border-median
    ``background_rgb``, and the area-sorted list of components (``{id, area, bbox, centroid}``).
    """
    bin_path = _require_rust_binary(rust_bin)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_comp_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "components.json")
        cmd: list[str] = [
            "components",
            "--image",
            str(image_path),
            "--min-area",
            str(int(min_area)),
            "--json-out",
            str(out_json),
        ]
        if threshold is not None:
            cmd.extend(["--threshold", str(int(threshold))])
        elif not local_bg:
            cmd.append("--global-threshold")
        else:
            cmd.append("--local-bg")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if close_radius and int(close_radius) > 0:
            cmd.extend(["--close-radius", str(int(close_radius))])
        if color_ink:
            cmd.append("--color-ink")
        if cut_lines:
            for spec in cut_lines:
                cmd.extend(["--cut-line", str(spec)])
        if map_out is not None:
            cmd.extend(["--map-out", str(map_out)])

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def isolate_components(
    image_path: PathLike[str] | str,
    iso_out: PathLike[str] | str,
    *,
    keep: Sequence[int] | str | None = None,
    keep_box: str | Sequence[float] | Sequence[str] | None = None,
    erase: Sequence[int] | str | None = None,
    threshold: int | None = None,
    local_bg: bool = True,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    close_radius: int = 0,
    color_ink: bool = False,
    min_area: int = 20,
    cut_lines: Sequence[str] | None = None,
    halo_radius: float = 45.0,
    pad: int = 40,
    map_out: PathLike[str] | str | None = None,
    json_out: PathLike[str] | str | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Surgically isolate or erase ink components with Voronoi halo-preserving background fill.

    Specify ``keep`` (1-based IDs), ``keep_box`` (normalized ``0..1`` or pixel ``x0,y0,x1,y1`` box
    or list of boxes), and/or ``erase`` (1-based IDs to drop). Without ``keep_box``, ``keep`` and
    ``erase`` are mutually exclusive; with ``keep_box``, ``keep`` is unioned and ``erase`` is
    subtracted. Writes the tightly padded isolated PNG to ``iso_out`` and returns the JSON report
    including the ``isolation`` summary block.
    """
    keep_boxes = _format_keep_boxes(keep_box)
    if not keep_boxes and (keep is None) == (erase is None):
        raise ValueError("specify `keep_box` or exactly one of `keep` / `erase`")

    bin_path = _require_rust_binary(rust_bin)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_iso_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "components_iso.json")
        cmd: list[str] = [
            "components",
            "--image",
            str(image_path),
            "--min-area",
            str(int(min_area)),
            "--halo-radius",
            str(float(halo_radius)),
            "--pad",
            str(int(pad)),
            "--iso-out",
            str(iso_out),
            "--json-out",
            str(out_json),
        ]
        if keep is not None:
            cmd.extend(["--keep", _format_id_list(keep)])
        for kb in keep_boxes:
            cmd.extend(["--keep-box", kb])
        if erase is not None:
            cmd.extend(["--erase", _format_id_list(erase)])
        if threshold is not None:
            cmd.extend(["--threshold", str(int(threshold))])
        elif not local_bg:
            cmd.append("--global-threshold")
        else:
            cmd.append("--local-bg")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if close_radius and int(close_radius) > 0:
            cmd.extend(["--close-radius", str(int(close_radius))])
        if color_ink:
            cmd.append("--color-ink")
        if cut_lines:
            for spec in cut_lines:
                cmd.extend(["--cut-line", str(spec)])
        if map_out is not None:
            cmd.extend(["--map-out", str(map_out)])

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def build_rust_index(
    zip_paths: Sequence[PathLike[str] | str],
    out_path: PathLike[str] | str,
    *,
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Build a deflate-compressed `.epidx` (`EPIDX004`) edge index via `epigraphy-rs build-index`.

    Encodes every valid CODH Tensho ZIP glyph in parallel into compact 4-bit quantized
    dual-aspect stroke descriptors (`552 B` Stage-1 coarse signature: tight-stretched `hog245`
    + letterbox `pyramid` + `topo` + `5x3x3` tight-square `quad`/`strip`), a `128 B` `32x32`
    skeleton bitmap for exact dual-aspect 4-orientation Chamfer, and a `283 B` 24-node stroke
    graph for dual-aspect Unbalanced Stroke-Graph Fused Gromov-Wasserstein (`U-SG-FGW`) optimal
    transport.
    """
    zips = [str(z) for z in zip_paths]
    if not zips:
        raise ValueError("zip_paths must contain at least one CODH ZIP archive")
    bin_path = _require_rust_binary(rust_bin)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_build_idx_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "build_index.json")
        cmd: list[str] = [
            "build-index",
            "--zips",
            *zips,
            "--out",
            str(out_path),
            "--threads",
            str(int(threads)),
            "--json-out",
            str(out_json),
        ]
        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def query_rust_index(
    index_path: PathLike[str] | str,
    query_path: PathLike[str] | str | Sequence[PathLike[str] | str],
    *,
    mode: str = "balanced",
    top: int | None = None,
    top_k: int | None = None,
    max_per_char: int = 2,
    per_char: int = 0,
    min_book_freq: int = 0,
    chars: str | None = None,
    chars_file: PathLike[str] | str | None = None,
    expand_variants: bool = False,
    merge_variants: bool = False,
    expected: str | Sequence[str] | None = None,
    color_query: bool = False,
    dog: bool = False,
    dual_binarize: bool = False,
    soft_binarize: bool = False,
    tri_binarize: bool = False,
    close_radius: int = 0,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    mirror: bool = False,
    multi_aspect: bool = True,
    angles: str | Sequence[float] = "-8,0,8",
    dedup_identical: bool = True,
    zscore_books: bool = False,
    save_mask: PathLike[str] | str | None = None,
    no_hog245: bool = False,
    no_topo: bool = False,
    no_quad: bool = False,
    no_dual_pool: bool = False,
    no_fgw: bool = False,
    no_chamfer: bool = False,
    no_elastic_quad: bool = False,
    no_mass_guard: bool = False,
    no_consensus: bool = False,
    qe: bool = False,
    krec: bool = False,
    partial_ot: bool = False,
    rerank_pool: int = 500,
    fgw_weight: float = 0.32,
    chamfer_weight: float = 0.20,
    elastic_quad_weight: float = 0.20,
    consensus_weight: float = 0.02,
    consensus_k_ref: float = 8.0,
    krec_weight: float = 0.20,
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 6,
    sheet_limit: int | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Query a prebuilt `.epidx` (`EPIDX004`) binary index via `epigraphy-rs query-index`.

    Accepts either a single query image path (returning the single-query JSON report with
    ``matches``) or a sequence of 2+ query paths (loading the index once and scoring all
    queries in parallel, returning a batch JSON report with ``results``).
    """
    bin_path = _require_rust_binary(rust_bin)
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("balanced", "quad", "strip", "ensemble"):
        raise ValueError(
            f"mode must be one of 'balanced', 'quad', 'strip', or 'ensemble', got {mode!r}"
        )
    queries = _normalize_query_paths(query_path)
    expected_spec = _format_expected_spec(expected)
    angles_spec = _format_angles_spec(angles)
    effective_top = top if top is not None else top_k

    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_query_idx_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "query_index.json")
        cmd: list[str] = [
            "query-index",
            "--index",
            str(index_path),
            "--mode",
            mode_norm,
        ]
        for q in queries:
            cmd.extend(["--query", q])
        cmd.extend(
            [
                "--max-per-char",
                str(int(max_per_char)),
                f"--angles={angles_spec}",
                "--rerank-pool",
                str(int(rerank_pool)),
                "--fgw-weight",
                str(float(fgw_weight)),
                "--chamfer-weight",
                str(float(chamfer_weight)),
                "--elastic-quad-weight",
                str(float(elastic_quad_weight)),
                "--consensus-weight",
                str(float(consensus_weight)),
                "--consensus-k-ref",
                str(float(consensus_k_ref)),
                "--krec-weight",
                str(float(krec_weight)),
                "--threads",
                str(int(threads)),
                "--json-out",
                str(out_json),
            ]
        )
        if effective_top is not None:
            cmd.extend(["--top", str(int(effective_top))])
        elif not (per_char and int(per_char) > 0 and (chars or chars_file)):
            cmd.extend(["--top", "50"])
        if per_char and int(per_char) > 0:
            cmd.extend(["--per-char", str(int(per_char))])
        if min_book_freq and int(min_book_freq) > 1:
            cmd.extend(["--min-book-freq", str(int(min_book_freq))])
        if chars:
            cmd.extend(["--chars", chars])
        if chars_file:
            cmd.extend(["--chars-file", str(chars_file)])
        if expand_variants:
            cmd.append("--expand-variants")
        if merge_variants:
            cmd.append("--merge-variants")
        if expected_spec:
            cmd.extend(["--expected", expected_spec])
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if dual_binarize:
            cmd.append("--dual-binarize")
            if not dog:
                cmd.extend(
                    [
                        "--dog-sigma-small",
                        str(float(dog_sigma_small)),
                        "--dog-sigma-large",
                        str(float(dog_sigma_large)),
                    ]
                )
        if soft_binarize:
            cmd.append("--soft-binarize")
        if tri_binarize:
            cmd.append("--tri-binarize")
            if not dog and not dual_binarize:
                cmd.extend(
                    [
                        "--dog-sigma-small",
                        str(float(dog_sigma_small)),
                        "--dog-sigma-large",
                        str(float(dog_sigma_large)),
                    ]
                )
        if close_radius and int(close_radius) > 0:
            cmd.extend(["--close-radius", str(int(close_radius))])
        if drop_border_components:
            cmd.append("--drop-border-components")
        if mirror:
            cmd.append("--mirror")
        if multi_aspect:
            cmd.append("--multi-aspect")
        else:
            cmd.append("--no-multi-aspect")
        if not dedup_identical:
            cmd.append("--no-dedup")
        if zscore_books:
            cmd.append("--zscore-books")
        if save_mask is not None:
            cmd.extend(["--save-mask", str(save_mask)])
        if no_hog245:
            cmd.append("--no-hog245")
        if no_topo:
            cmd.append("--no-topo")
        if no_quad:
            cmd.append("--no-quad")
        if no_dual_pool:
            cmd.append("--no-dual-pool")
        if no_fgw:
            cmd.append("--no-fgw")
        if no_chamfer:
            cmd.append("--no-chamfer")
        if no_elastic_quad:
            cmd.append("--no-elastic-quad")
        if no_mass_guard:
            cmd.append("--no-mass-guard")
        if no_consensus:
            cmd.append("--no-consensus")
        if qe:
            cmd.append("--qe")
        if krec:
            cmd.append("--krec")
        if partial_ot:
            cmd.append("--partial-ot")
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                ]
            )
            if sheet_limit is not None:
                cmd.extend(["--sheet-limit", str(int(sheet_limit))])
            elif not (per_char and int(per_char) > 0):
                cmd.extend(["--sheet-limit", "48"])

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def decompose_rust_query(
    index_path: PathLike[str] | str,
    query_path: PathLike[str] | str,
    *,
    ids_file: PathLike[str] | str | None = None,
    top: int = 50,
    radical_top: int = 25,
    max_per_char: int = 2,
    expected: str | None = None,
    color_query: bool = False,
    dog: bool = False,
    dog_sigma_small: float = 1.2,
    dog_sigma_large: float = 12.0,
    drop_border_components: bool = False,
    soft_binarize: bool = False,
    dual_binarize: bool = False,
    tri_binarize: bool = False,
    close_radius: int = 0,
    merge_variants: bool = False,
    mirror: bool = False,
    angles: str | Sequence[float] = "-8,0,8",
    zscore_books: bool = False,
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    sheet_out: PathLike[str] | str | None = None,
    sheet_cols: int = 6,
    sheet_limit: int = 48,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run automatic compound radical decomposition + optional CJKVI IDS intersection via
    ``epigraphy-rs decompose-query``.
    """
    bin_path = _require_rust_binary(rust_bin)
    angles_spec = _format_angles_spec(angles)

    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_decompose_") as tmpdir:
        out_json = (
            Path(json_out) if json_out is not None else (Path(tmpdir) / "decompose_query.json")
        )
        cmd: list[str] = [
            "decompose-query",
            "--index",
            str(index_path),
            "--query",
            str(query_path),
            "--top",
            str(int(top)),
            "--radical-top",
            str(int(radical_top)),
            "--max-per-char",
            str(int(max_per_char)),
            f"--angles={angles_spec}",
            "--threads",
            str(int(threads)),
            "--json-out",
            str(out_json),
        ]
        if ids_file is not None:
            cmd.extend(["--ids-file", str(ids_file)])
        if expected:
            cmd.extend(["--expected", str(expected)])
        if color_query:
            cmd.append("--color-query")
        if dog:
            cmd.extend(
                [
                    "--dog",
                    "--dog-sigma-small",
                    str(float(dog_sigma_small)),
                    "--dog-sigma-large",
                    str(float(dog_sigma_large)),
                ]
            )
        if drop_border_components:
            cmd.append("--drop-border-components")
        if soft_binarize:
            cmd.append("--soft-binarize")
        if dual_binarize:
            cmd.append("--dual-binarize")
        if tri_binarize:
            cmd.append("--tri-binarize")
        if close_radius and int(close_radius) > 0:
            cmd.extend(["--close-radius", str(int(close_radius))])
        if merge_variants:
            cmd.append("--merge-variants")
        if mirror:
            cmd.append("--mirror")
        if zscore_books:
            cmd.append("--zscore-books")
        if sheet_out is not None:
            cmd.extend(
                [
                    "--sheet-out",
                    str(sheet_out),
                    "--sheet-cols",
                    str(int(sheet_cols)),
                    "--sheet-limit",
                    str(int(sheet_limit)),
                ]
            )

        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))


def run_rust_bench(
    n: int = 5000,
    *,
    threads: int = 0,
    json_out: PathLike[str] | str | None = None,
    rust_bin: PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Run the built-in synthetic benchmark via `epigraphy-rs bench`."""
    bin_path = _require_rust_binary(rust_bin)
    with tempfile.TemporaryDirectory(prefix="epigraphy_rs_bench_") as tmpdir:
        out_json = Path(json_out) if json_out is not None else (Path(tmpdir) / "bench.json")
        cmd: list[str] = [
            "bench",
            "--n",
            str(int(n)),
            "--threads",
            str(int(threads)),
            "--json-out",
            str(out_json),
        ]
        _run_rust_cli(bin_path, cmd)
        return json.loads(out_json.read_text(encoding="utf-8"))
