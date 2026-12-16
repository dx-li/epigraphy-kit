"""Polite, disk-cached client and matcher for public archaic glyph databases (zi.tools)."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from epigraphy_kit.features import (
    DEFAULT_SHIFT_OFFSETS,
    compute_glyph_descriptor,
    score_descriptor_batch,
)
from epigraphy_kit.preprocess import (
    ArtifactExtractConfig,
    ImageInput,
    extract_artifact_mask,
    normalize_square,
)

DEFAULT_SCRIPTS: tuple[str, ...] = (
    "chuanchao",
    "jinwen",
    "chujian",
    "qinjian",
    "hanjian",
    "jiaguwen",
    "xipingshijing2",
)


@dataclass(frozen=True)
class CorpusEntry:
    """A single archaic glyph record harvested from a public paleographic database."""

    char: str
    script: str
    glyph_id: str
    image_b64: str
    extra: tuple[Any, ...] = ()

    def to_cache_record(self) -> list[Any]:
        col2 = self.extra[0] if len(self.extra) > 0 else ""
        col3 = self.extra[1] if len(self.extra) > 1 else ""
        return [self.script, self.glyph_id, col2, col3, self.image_b64]

    @classmethod
    def from_cache_record(cls, char: str, item: Sequence[Any]) -> CorpusEntry | None:
        if len(item) < 5 or not isinstance(item[4], str) or not item[4]:
            return None
        return cls(
            char=char,
            script=str(item[0]),
            glyph_id=str(item[1]),
            image_b64=item[4],
            extra=(item[2], item[3]),
        )


@dataclass(frozen=True)
class CorpusMatch:
    """A ranked candidate glyph matched against a fetched archaic corpus."""

    char: str
    script: str
    glyph_id: str
    score: float
    aspect: float
    image: Image.Image

    def to_dict(self) -> dict[str, object]:
        return {
            "char": self.char,
            "codepoint": f"U+{ord(self.char):04X}",
            "script": self.script,
            "glyph_id": self.glyph_id,
            "score": round(float(self.score), 4),
            "aspect": round(float(self.aspect), 4),
        }


def decode_glyph_b64(b64_str: str) -> tuple[np.ndarray | None, Image.Image | None]:
    """Decode a base64-encoded glyph image into a boolean foreground mask and grayscale PIL image."""
    try:
        raw = base64.b64decode(b64_str)
        with Image.open(io.BytesIO(raw)) as im_raw:
            if im_raw.mode in ("RGBA", "LA") or (
                im_raw.mode == "P" and "transparency" in im_raw.info
            ):
                rgba = im_raw.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba).convert("L")
            else:
                im = im_raw.convert("L")
        arr = np.asarray(im, dtype=np.uint8)
        # Auto-detect inverted (white-on-black rubbing) vs standard dark-on-light glyph
        mask = (arr > 135) if float(arr.mean()) < 120.0 else (arr < 150)
        return mask, im
    except Exception:
        return None, None


class ZiToolsClient:
    """Polite, locally cached HTTP client for ``zi.tools`` archaic/chuanchao glyph records."""

    def __init__(
        self,
        cache_dir: PathLike[str] | str,
        scripts: Sequence[str] = DEFAULT_SCRIPTS,
        base_url: str = "https://zi.tools/api/zi/",
        timeout: float = 10.0,
        rate_limit_delay: float = 0.15,
        user_agent: str = "epigraphy-kit/0.2 (research client)",
        opener: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.scripts = tuple(scripts)
        self.script_set = set(self.scripts)
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = float(timeout)
        self.rate_limit_delay = float(rate_limit_delay)
        self.user_agent = user_agent
        self._opener = opener
        self._rate_lock = threading.Lock()
        self._last_request_ts = 0.0

    def cache_path(self, char: str) -> Path:
        return self.cache_dir / f"{ord(char):04x}.json"

    def _polite_get(self, url: str) -> bytes:
        with self._rate_lock:
            now = time.monotonic()
            wait = self.rate_limit_delay - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()

        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        if self._opener is not None:
            return self._opener(req, self.timeout)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def fetch_char(self, char: str, force_refresh: bool = False) -> list[CorpusEntry]:
        """Fetch archaic glyph forms for a single character, reading from disk cache when present."""
        if not char:
            return []
        ch = char[0]
        cpath = self.cache_path(ch)

        if not force_refresh and cpath.exists():
            try:
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                return self._parse_records(ch, cached)
            except (json.JSONDecodeError, OSError):
                pass

        url = self.base_url + urllib.parse.quote(ch)
        try:
            raw = self._polite_get(url)
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return []

        tubrief = data.get("yi", {}).get("tubrief", [])
        if not isinstance(tubrief, list):
            tubrief = []

        filtered_raw = [
            item
            for item in tubrief
            if isinstance(item, list)
            and len(item) >= 5
            and (not self.script_set or str(item[0]) in self.script_set)
        ]

        tmp_path = cpath.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(filtered_raw, ensure_ascii=False), encoding="utf-8"
        )
        tmp_path.replace(cpath)
        return self._parse_records(ch, filtered_raw)

    def _parse_records(self, char: str, records: Sequence[Any]) -> list[CorpusEntry]:
        entries: list[CorpusEntry] = []
        for item in records:
            if not isinstance(item, Sequence):
                continue
            entry = CorpusEntry.from_cache_record(char, item)
            if entry is None:
                continue
            if self.script_set and entry.script not in self.script_set:
                continue
            entries.append(entry)
        return entries

    def fetch_pool(
        self,
        chars: Iterable[str],
        max_workers: int = 4,
        force_refresh: bool = False,
    ) -> dict[str, list[CorpusEntry]]:
        """Fetch archaic glyphs for a unique pool of characters using a polite thread pool."""
        unique_chars = list(dict.fromkeys(c for c in chars if c and not c.isspace()))
        results: dict[str, list[CorpusEntry]] = {}
        if not unique_chars:
            return results

        if max_workers <= 1 or len(unique_chars) == 1:
            for ch in unique_chars:
                results[ch] = self.fetch_char(ch, force_refresh=force_refresh)
            return results

        with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_chars))) as ex:
            futures = {
                ch: ex.submit(self.fetch_char, ch, force_refresh)
                for ch in unique_chars
            }
            for ch, fut in futures.items():
                results[ch] = fut.result()
        return results


def match_corpus_entries(
    query_image: ImageInput,
    entries_by_char: Mapping[str, Sequence[CorpusEntry]],
    top_k: int = 24,
    max_per_char: int = 3,
    pre_extracted_mask: bool = False,
    artifact_config: ArtifactExtractConfig | None = None,
    norm_size: int = 48,
    shift_offsets: Sequence[tuple[int, int]] = DEFAULT_SHIFT_OFFSETS,
    aspect_tolerance: float = 1.55,
    aspect_penalty: float = 0.08,
) -> list[CorpusMatch]:
    """Match a query glyph image against decoded historical corpus entries."""
    if pre_extracted_mask:
        qmask = np.asarray(query_image)
    else:
        qmask = extract_artifact_mask(query_image, artifact_config)

    qnorm, qasp = normalize_square(qmask, size=norm_size)
    if qnorm is None:
        raise ValueError("Query glyph contains too few foreground pixels to match.")

    decoded: list[tuple[CorpusEntry, Image.Image, float]] = []
    f1_list: list[np.ndarray] = []
    f2_list: list[np.ndarray] = []
    fg_list: list[np.ndarray] = []
    asp_list: list[float] = []

    for entries in entries_by_char.values():
        for entry in entries:
            mask, pil_im = decode_glyph_b64(entry.image_b64)
            if mask is None or pil_im is None:
                continue
            norm_arr, aspect = normalize_square(mask, size=norm_size)
            if norm_arr is None:
                continue
            desc = compute_glyph_descriptor(norm_arr, pool_blur=None, pool_grad=12)
            decoded.append((entry, pil_im, aspect))
            f1_list.append(desc.blur_fine)
            f2_list.append(desc.blur_coarse)
            fg_list.append(desc.grad_orient)
            asp_list.append(aspect)

    if not decoded:
        return []

    scores = score_descriptor_batch(
        np.vstack(f1_list).astype(np.float32),
        np.vstack(f2_list).astype(np.float32),
        np.vstack(fg_list).astype(np.float32),
        np.asarray(asp_list, dtype=np.float32),
        qnorm,
        qasp,
        shift_offsets=shift_offsets,
        aspect_tolerance=aspect_tolerance,
        aspect_penalty=aspect_penalty,
        pool_blur=None,
        pool_grad=12,
    )

    order = np.argsort(-scores)
    matches: list[CorpusMatch] = []
    per_char_count: dict[str, int] = {}
    for idx in order:
        entry, pil_im, aspect = decoded[int(idx)]
        if max_per_char > 0 and per_char_count.get(entry.char, 0) >= max_per_char:
            continue
        per_char_count[entry.char] = per_char_count.get(entry.char, 0) + 1
        matches.append(
            CorpusMatch(
                char=entry.char,
                script=entry.script,
                glyph_id=entry.glyph_id,
                score=float(scores[int(idx)]),
                aspect=aspect,
                image=pil_im,
            )
        )
        if len(matches) >= top_k:
            break
    return matches
