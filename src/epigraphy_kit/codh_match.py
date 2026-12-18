"""ROIS-DS CODH Tensho ZIP archive streamer and skeleton-normalized glyph matcher."""

from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass
from multiprocessing import Pool
from os import PathLike
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Sequence

import numpy as np
from PIL import Image

from epigraphy_kit.preprocess import ArtifactExtractConfig
from epigraphy_kit.skeleton_match import (
    ColorImageInput,
    PartCandidate,
    SkeletonConfig,
    SplitRegisterResult,
    _extract_query_mask,
    binarize_color_glyph,
    compute_skeleton_descriptor,
    match_split_register,
    normalize_stretch_skeleton,
    score_skeleton_matrix,
)

CODH_IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
_UNICODE_RE = re.compile(r"U\+([0-9A-Fa-f]{4,6})")
_BOOK_ID_RE = re.compile(r"(TE\d{5})")

CODH_BOOK_NAMES: dict[str, str] = {
    "TE00001": "金石韻府",
    "TE00002": "摭古遺文",
    "TE00003": "聯珠篆文",
    "TE00004": "万象千字文",
    "TE00005": "汗簡",
    "TE00006": "韻府古篆彙選1",
    "TE00007": "韻府古篆彙選2",
    "TE00008": "偏類六書通1",
    "TE00009": "偏類六書通2",
    "TE00010": "偏類六書通3",
    "TE00011": "偏類六書通4",
    "TE00012": "偏類六書通5",
    "TE00013": "偏類六書通6",
    "TE00014": "偏類六書通7",
    "TE00015": "偏類六書通(二)1",
    "TE00016": "偏類六書通(二)2",
    "TE00017": "偏類六書通(二)3",
    "TE00018": "偏類六書通(二)4",
    "TE00019": "偏類六書通(二)5",
    "TE00020": "偏類六書通(二)6",
    "TE00021": "偏類六書通(二)7",
    "TE00024": "新撰篆書字典上",
    "TE00025": "新撰篆書字典中",
    "TE00026": "新撰篆書字典下",
    "TE00027": "印篆貫珠1",
    "TE00028": "印篆貫珠2",
    "TE00029": "印篆貫珠3",
    "TE00030": "印篆貫珠4",
    "TE00031": "印篆貫珠5",
    "TE00032": "印篆貫珠6",
    "TE00033": "印篆貫珠7",
    "TE00034": "印篆貫珠8",
    "TE00035": "印篆貫珠9",
    "TE00036": "印篆貫珠10",
    "TE00037": "印篆貫珠11",
    "TE00038": "印篆貫珠12",
    "TE00039": "説文解字",
    "TE00040": "漢印分韻1",
    "TE00041": "漢印分韻2",
    "TE00042": "漢印分韻3",
    "TE00043": "漢印分韻4",
}


def resolve_codh_book_label(book_id: str) -> str:
    """Resolve a ROIS-DS CODH Tensho dataset identifier (e.g. ``TE00001``–``TE00058``) to a readable title."""
    if book_id in CODH_BOOK_NAMES:
        return CODH_BOOK_NAMES[book_id]
    if book_id.startswith("TE") and len(book_id) == 7 and book_id[2:].isdigit():
        num = int(book_id[2:])
        if 44 <= num <= 58:
            return f"朝陽閣字鑑({num:02d})"
    return book_id


def parse_codh_member(
    member: str,
    fallback_book_id: str | None = None,
) -> tuple[str, str, str] | None:
    """Extract ``(char, codepoint, book_id)`` from a CODH ZIP archive member path.

    Returns ``None`` if the member is not an image or does not carry a valid ``U+XXXX`` codepoint.
    """
    if member.endswith("/") or "__MACOSX" in member:
        return None
    base = os.path.basename(member)
    if not base or base.startswith("."):
        return None
    if not base.lower().endswith(CODH_IMAGE_SUFFIXES):
        return None

    um = _UNICODE_RE.search(base) or _UNICODE_RE.search(member)
    if not um:
        return None
    hex_str = um.group(1).upper()
    try:
        cp = int(hex_str, 16)
        ch = chr(cp)
    except (ValueError, OverflowError):
        return None

    tm = _BOOK_ID_RE.search(member)
    if tm:
        book_id = tm.group(1)
    elif fallback_book_id:
        book_id = fallback_book_id
    else:
        book_id = "UNKNOWN"
    return ch, f"U+{cp:04X}", book_id


@dataclass(frozen=True)
class CodhEntry:
    """Metadata for a single glyph stored inside a CODH Tensho ZIP archive."""

    zip_path: str
    member: str
    char: str
    codepoint: str
    book_id: str
    book_name: str
    aspect: float


@dataclass(frozen=True)
class CodhMatch:
    """A ranked candidate glyph matched against one or more CODH Tensho ZIP archives."""

    char: str
    codepoint: str
    book_id: str
    book_name: str
    zip_path: str
    member: str
    score: float
    aspect: float
    image: Image.Image | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "char": self.char,
            "codepoint": self.codepoint,
            "book_id": self.book_id,
            "book_name": self.book_name,
            "zip_path": self.zip_path,
            "member": self.member,
            "score": round(float(self.score), 4),
            "aspect": round(float(self.aspect), 3),
        }


def _index_zip_chunk(
    args: tuple[str, list[tuple[str, str, str, str]], SkeletonConfig],
) -> tuple[np.ndarray, list[CodhEntry]]:
    zpath, parsed_members, cfg = args
    vecs: list[np.ndarray] = []
    entries: list[CodhEntry] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for member, ch, codepoint, book_id in parsed_members:
            try:
                raw = zf.read(member)
                mask = binarize_color_glyph(raw)
                if mask is None:
                    continue
                thick, asp = normalize_stretch_skeleton(mask, cfg)
                if thick is None:
                    continue
                desc = compute_skeleton_descriptor(thick, cfg)
                vecs.append(desc.to_weighted_vector(cfg.weights))
                entries.append(
                    CodhEntry(
                        zip_path=zpath,
                        member=member,
                        char=ch,
                        codepoint=codepoint,
                        book_id=book_id,
                        book_name=resolve_codh_book_label(book_id),
                        aspect=round(float(asp), 3),
                    )
                )
            except Exception:
                continue
    if not vecs:
        return np.empty((0, cfg.vector_dim), dtype=np.float32), []
    return np.vstack(vecs).astype(np.float32), entries


def _list_parsed_members(
    zf: zipfile.ZipFile,
    *,
    fallback_book_id: str | None = None,
    char_pool_set: set[str] | None = None,
    require_characters_dir: bool = False,
) -> list[tuple[str, str, str, str]]:
    parsed: list[tuple[str, str, str, str]] = []
    for member in zf.namelist():
        if require_characters_dir and "/characters/" not in member and not member.startswith("characters/"):
            continue
        info = parse_codh_member(member, fallback_book_id=fallback_book_id)
        if info is None:
            continue
        ch, codepoint, book_id = info
        if char_pool_set is not None and ch not in char_pool_set:
            continue
        parsed.append((member, ch, codepoint, book_id))
    return parsed


class CodhIndex:
    """In-memory skeleton-descriptor index streamed directly from CODH Tensho ZIP archives."""

    def __init__(
        self,
        entries: list[CodhEntry],
        matrix: np.ndarray,
        aspects: np.ndarray,
        config: SkeletonConfig | None = None,
        *,
        memory_streams: dict[str, bytes] | None = None,
    ) -> None:
        self.entries = entries
        self.matrix = matrix
        self.aspects = aspects
        self.config = config or SkeletonConfig()
        self._memory_streams: dict[str, bytes] = dict(memory_streams or {})

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def from_zips(
        cls,
        zip_paths: Sequence[PathLike[str] | str] | PathLike[str] | str,
        *,
        char_pool: Iterable[str] | None = None,
        config: SkeletonConfig | None = None,
        workers: int = 4,
        chunk_size: int = 1200,
        require_characters_dir: bool = False,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> CodhIndex:
        """Stream and index glyph skeletons directly from one or more CODH ``TE*.zip`` archives.

        Args:
            zip_paths: One or more paths to CODH Tensho ZIP archives.
            char_pool: Optional collection/string of target CJK characters. When provided,
                only matching ``U+XXXX`` entries are decoded, enabling instant targeted ranking.
            config: Optional ``SkeletonConfig`` controlling normalization and 8-orientation HOG.
            workers: Number of multiprocessing worker processes (``1`` disables pooling).
            chunk_size: Number of archive members per worker task.
            require_characters_dir: If ``True``, restrict to members under ``characters/``.
            progress_callback: Optional callback ``(chunks_done, total_chunks, indexed_count)``.
        """
        cfg = config or SkeletonConfig()
        if isinstance(zip_paths, (str, PathLike)):
            paths = [Path(zip_paths)]
        else:
            paths = [Path(p) for p in zip_paths]

        char_pool_set: set[str] | None = None
        if char_pool is not None:
            char_pool_set = {c for c in char_pool if c and not c.isspace()}

        tasks: list[tuple[str, list[tuple[str, str, str, str]], SkeletonConfig]] = []
        for zp in paths:
            if not zp.exists():
                raise FileNotFoundError(f"CODH ZIP archive not found: {zp}")
            fname_match = _BOOK_ID_RE.search(zp.name)
            fallback_book = fname_match.group(1) if fname_match else None
            with zipfile.ZipFile(zp, "r") as zf:
                parsed = _list_parsed_members(
                    zf,
                    fallback_book_id=fallback_book,
                    char_pool_set=char_pool_set,
                    require_characters_dir=require_characters_dir,
                )
            for i in range(0, len(parsed), max(1, chunk_size)):
                tasks.append((str(zp), parsed[i : i + max(1, chunk_size)], cfg))

        all_vecs: list[np.ndarray] = []
        all_entries: list[CodhEntry] = []
        total_tasks = len(tasks)

        if total_tasks == 0:
            return cls(
                entries=[],
                matrix=np.empty((0, cfg.vector_dim), dtype=np.float32),
                aspects=np.empty(0, dtype=np.float32),
                config=cfg,
            )

        if workers <= 1 or total_tasks == 1:
            for idx, task in enumerate(tasks, 1):
                v, ent = _index_zip_chunk(task)
                if ent:
                    all_vecs.append(v)
                    all_entries.extend(ent)
                if progress_callback is not None:
                    progress_callback(idx, total_tasks, len(all_entries))
        else:
            n_workers = min(workers, total_tasks)
            with Pool(processes=n_workers) as pool:
                for idx, (v, ent) in enumerate(pool.imap_unordered(_index_zip_chunk, tasks), 1):
                    if ent:
                        all_vecs.append(v)
                        all_entries.extend(ent)
                    if progress_callback is not None:
                        progress_callback(idx, total_tasks, len(all_entries))

        if all_vecs:
            mat = np.vstack(all_vecs).astype(np.float32)
            asps = np.asarray([e.aspect for e in all_entries], dtype=np.float32)
        else:
            mat = np.empty((0, cfg.vector_dim), dtype=np.float32)
            asps = np.empty(0, dtype=np.float32)

        return cls(entries=all_entries, matrix=mat, aspects=asps, config=cfg)

    @classmethod
    def from_zip_bytes(
        cls,
        zip_bytes: bytes | BinaryIO,
        *,
        source_name: str = "<memory>.zip",
        char_pool: Iterable[str] | None = None,
        config: SkeletonConfig | None = None,
        require_characters_dir: bool = False,
    ) -> CodhIndex:
        """Build a ``CodhIndex`` directly from an in-memory ZIP byte buffer or binary stream."""
        cfg = config or SkeletonConfig()
        raw_bytes = zip_bytes if isinstance(zip_bytes, (bytes, bytearray)) else zip_bytes.read()
        raw_bytes = bytes(raw_bytes)
        char_pool_set = {c for c in char_pool if c and not c.isspace()} if char_pool is not None else None
        fname_match = _BOOK_ID_RE.search(source_name)
        fallback_book = fname_match.group(1) if fname_match else None

        vecs: list[np.ndarray] = []
        entries: list[CodhEntry] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            parsed = _list_parsed_members(
                zf,
                fallback_book_id=fallback_book,
                char_pool_set=char_pool_set,
                require_characters_dir=require_characters_dir,
            )
            for member, ch, codepoint, book_id in parsed:
                try:
                    mask = binarize_color_glyph(zf.read(member))
                    if mask is None:
                        continue
                    thick, asp = normalize_stretch_skeleton(mask, cfg)
                    if thick is None:
                        continue
                    desc = compute_skeleton_descriptor(thick, cfg)
                    vecs.append(desc.to_weighted_vector(cfg.weights))
                    entries.append(
                        CodhEntry(
                            zip_path=source_name,
                            member=member,
                            char=ch,
                            codepoint=codepoint,
                            book_id=book_id,
                            book_name=resolve_codh_book_label(book_id),
                            aspect=round(float(asp), 3),
                        )
                    )
                except Exception:
                    continue

        if vecs:
            mat = np.vstack(vecs).astype(np.float32)
            asps = np.asarray([e.aspect for e in entries], dtype=np.float32)
        else:
            mat = np.empty((0, cfg.vector_dim), dtype=np.float32)
            asps = np.empty(0, dtype=np.float32)

        return cls(
            entries=entries,
            matrix=mat,
            aspects=asps,
            config=cfg,
            memory_streams={source_name: raw_bytes},
        )

    def _open_zip(self, zip_path: str) -> zipfile.ZipFile:
        if zip_path in self._memory_streams:
            return zipfile.ZipFile(io.BytesIO(self._memory_streams[zip_path]), "r")
        return zipfile.ZipFile(zip_path, "r")

    def read_entry_bytes(self, entry: CodhEntry) -> bytes:
        """Read raw image bytes for an indexed entry from its ZIP archive."""
        with self._open_zip(entry.zip_path) as zf:
            return zf.read(entry.member)

    def read_entry_image(self, entry: CodhEntry) -> Image.Image:
        """Load an indexed entry's RGB PIL Image directly from its ZIP archive."""
        raw = self.read_entry_bytes(entry)
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    def match_with_calibration(
        self,
        query_image: ColorImageInput,
        *,
        top_k: int = 30,
        max_per_char: int = 2,
        char_pool: Iterable[str] | None = None,
        expected_char: str | None = None,
        pre_extracted_mask: bool = False,
        color_mode: bool = False,
        artifact_config: ArtifactExtractConfig | None = None,
        load_images: bool = True,
    ) -> tuple[list[CodhMatch], dict[str, object] | None, np.ndarray]:
        """Match a query glyph against the CODH index and optionally report calibration rank.

        Returns:
            Tuple ``(matches, expected_rank_info, query_thick_skeleton)``.
        """
        qmask = _extract_query_mask(
            query_image,
            pre_extracted_mask=pre_extracted_mask,
            color_mode=color_mode,
            artifact_config=artifact_config,
        )
        qthick, qasp = normalize_stretch_skeleton(qmask, self.config)
        if qthick is None:
            raise ValueError("Query glyph contains too few foreground pixels to skeletonize.")

        if len(self) == 0:
            return [], None, qthick

        if char_pool is not None:
            pool_set = {c for c in char_pool if c and not c.isspace()}
            subset_idx = np.asarray(
                [i for i, e in enumerate(self.entries) if e.char in pool_set],
                dtype=np.int64,
            )
            if subset_idx.size == 0:
                return [], None, qthick
            mat = self.matrix[subset_idx]
            asps = self.aspects[subset_idx]
            entries = [self.entries[int(i)] for i in subset_idx]
        else:
            mat = self.matrix
            asps = self.aspects
            entries = self.entries

        scores = score_skeleton_matrix(mat, asps, qthick, qasp, self.config)
        order = np.argsort(-scores)

        exp_info: dict[str, object] | None = None
        if expected_char:
            target = expected_char[0]
            for rank, idx in enumerate(order, 1):
                entry = entries[int(idx)]
                if entry.char == target:
                    exp_info = {
                        "char": entry.char,
                        "codepoint": entry.codepoint,
                        "rank": rank,
                        "score": round(float(scores[int(idx)]), 4),
                        "book_id": entry.book_id,
                        "book_name": entry.book_name,
                    }
                    break

        selected: list[tuple[float, CodhEntry]] = []
        per_char_count: dict[str, int] = {}
        for idx in order:
            entry = entries[int(idx)]
            if max_per_char > 0 and per_char_count.get(entry.char, 0) >= max_per_char:
                continue
            per_char_count[entry.char] = per_char_count.get(entry.char, 0) + 1
            selected.append((float(scores[int(idx)]), entry))
            if len(selected) >= top_k:
                break

        zf_cache: dict[str, zipfile.ZipFile] = {}
        matches: list[CodhMatch] = []
        try:
            for sc, entry in selected:
                pil_im: Image.Image | None = None
                if load_images:
                    if entry.zip_path not in zf_cache:
                        zf_cache[entry.zip_path] = self._open_zip(entry.zip_path)
                    with Image.open(io.BytesIO(zf_cache[entry.zip_path].read(entry.member))) as im:
                        pil_im = im.convert("RGB")
                matches.append(
                    CodhMatch(
                        char=entry.char,
                        codepoint=entry.codepoint,
                        book_id=entry.book_id,
                        book_name=entry.book_name,
                        zip_path=entry.zip_path,
                        member=entry.member,
                        score=sc,
                        aspect=entry.aspect,
                        image=pil_im,
                    )
                )
        finally:
            for zf in zf_cache.values():
                zf.close()

        return matches, exp_info, qthick

    def match(
        self,
        query_image: ColorImageInput,
        *,
        top_k: int = 30,
        max_per_char: int = 2,
        char_pool: Iterable[str] | None = None,
        pre_extracted_mask: bool = False,
        color_mode: bool = False,
        artifact_config: ArtifactExtractConfig | None = None,
        load_images: bool = True,
    ) -> list[CodhMatch]:
        """Match a query glyph image against indexed CODH Tensho archive entries."""
        matches, _, _ = self.match_with_calibration(
            query_image,
            top_k=top_k,
            max_per_char=max_per_char,
            char_pool=char_pool,
            pre_extracted_mask=pre_extracted_mask,
            color_mode=color_mode,
            artifact_config=artifact_config,
            load_images=load_images,
        )
        return matches

    def match_split_register(
        self,
        query_image: ColorImageInput,
        *,
        upper_frac: float = 0.55,
        lower_frac: float = 0.55,
        upper_weight: float = 0.50,
        lower_weight: float = 0.50,
        top_k: int = 20,
        max_per_char: int = 2,
        char_pool: Iterable[str] | None = None,
        pre_extracted_mask: bool = False,
        color_mode: bool = False,
        artifact_config: ArtifactExtractConfig | None = None,
    ) -> SplitRegisterResult:
        """Run split-register (upper/lower overlapping) skeleton matching over indexed CODH entries."""
        pool_set = (
            {c for c in char_pool if c and not c.isspace()} if char_pool is not None else None
        )
        entries = (
            [e for e in self.entries if e.char in pool_set]
            if pool_set is not None
            else self.entries
        )
        if not entries:
            return SplitRegisterResult(upper_hits=[], lower_hits=[], joint_hits=[])

        candidates: list[PartCandidate] = []
        zf_cache: dict[str, zipfile.ZipFile] = {}
        try:
            for e in entries:
                if e.zip_path not in zf_cache:
                    zf_cache[e.zip_path] = self._open_zip(e.zip_path)
                mask = binarize_color_glyph(zf_cache[e.zip_path].read(e.member))
                if mask is None:
                    continue
                candidates.append(
                    PartCandidate(
                        label=f"{e.char}:{e.book_id}:{os.path.basename(e.member)}",
                        mask=mask,
                        char=e.char,
                        source=e.book_name,
                        metadata={
                            "book_id": e.book_id,
                            "zip_path": e.zip_path,
                            "member": e.member,
                        },
                    )
                )
        finally:
            for zf in zf_cache.values():
                zf.close()

        return match_split_register(
            query_image,
            candidates,
            upper_frac=upper_frac,
            lower_frac=lower_frac,
            upper_weight=upper_weight,
            lower_weight=lower_weight,
            top_k=top_k,
            max_per_char=max_per_char,
            pre_extracted_mask=pre_extracted_mask,
            color_mode=color_mode,
            artifact_config=artifact_config,
            config=self.config,
        )
