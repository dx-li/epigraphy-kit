"""Single-page HD Wikimedia Commons PDF/woodblock plate fetcher via the official MediaWiki API."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
DEFAULT_WIKIMEDIA_USER_AGENT = (
    "epigraphy-kit/0.3.0 (https://github.com/dx-li/epigraphy-kit; historical epigraphy research)"
)

HttpOpener = Callable[[urllib.request.Request, float], bytes]


@dataclass(frozen=True)
class WikimediaVolume:
    """Metadata for a historical woodblock/archival PDF or file hosted on Wikimedia Commons."""

    title: str
    pageid: int = 0
    page_count: int | None = None
    size_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    mime: str = ""
    url: str = ""
    description_url: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "pageid": int(self.pageid),
            "page_count": int(self.page_count) if self.page_count is not None else None,
            "size_bytes": int(self.size_bytes) if self.size_bytes is not None else None,
            "width": int(self.width) if self.width is not None else None,
            "height": int(self.height) if self.height is not None else None,
            "mime": self.mime,
            "url": self.url,
            "description_url": self.description_url,
        }


@dataclass(frozen=True)
class WikimediaPageRender:
    """Metadata and local output path for a single rendered HD page of a Wikimedia Commons PDF."""

    title: str
    page: int
    requested_width: int
    thumb_url: str
    thumb_width: int
    thumb_height: int
    page_count: int | None = None
    output_path: Path | None = None
    from_cache: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "page": int(self.page),
            "requested_width": int(self.requested_width),
            "thumb_url": self.thumb_url,
            "thumb_width": int(self.thumb_width),
            "thumb_height": int(self.thumb_height),
            "page_count": int(self.page_count) if self.page_count is not None else None,
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "from_cache": bool(self.from_cache),
        }


def normalize_file_title(title: str) -> str:
    """Normalize a Wikimedia Commons file name so it carries the ``File:`` namespace prefix."""
    cleaned = title.strip().replace("_", " ")
    if not cleaned:
        raise ValueError("Wikimedia Commons file title cannot be empty.")
    if cleaned.lower().startswith("file:"):
        return "File:" + cleaned[5:].lstrip()
    return "File:" + cleaned


def normalize_category_title(category: str) -> str:
    """Normalize a Wikimedia Commons category name so it carries the ``Category:`` prefix."""
    cleaned = category.strip().replace("_", " ")
    if not cleaned:
        raise ValueError("Wikimedia Commons category name cannot be empty.")
    if cleaned.lower().startswith("category:"):
        return "Category:" + cleaned[9:].lstrip()
    return "Category:" + cleaned


def parse_page_spec(spec: str) -> list[int]:
    """Parse a comma/range page specification like ``'12,15-18'`` into unique sorted 1-based pages."""
    pages: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            start = int(pieces[0].strip())
            end = int(pieces[1].strip())
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range {token!r} in page spec {spec!r}.")
            for p in range(start, end + 1):
                if p not in seen:
                    seen.add(p)
                    pages.append(p)
        else:
            p = int(token)
            if p < 1:
                raise ValueError(f"Page numbers must be >= 1, got {p}.")
            if p not in seen:
                seen.add(p)
                pages.append(p)
    if not pages:
        raise ValueError(f"No valid page numbers found in {spec!r}.")
    return pages


def _safe_filename_stem(title: str) -> str:
    base = normalize_file_title(title)[5:]
    stem = Path(base).stem
    safe = re.sub(r"[^\w\-.]+", "_", stem).strip("_")
    return safe or "wikimedia_volume"


def _infer_thumb_suffix(thumb_url: str) -> str:
    path = urllib.parse.urlparse(thumb_url).path.lower()
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"):
        if path.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".jpg"


def _default_http_open(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return bytes(resp.read())


class WikimediaCommonsClient:
    """Polite MediaWiki API client for inspecting and fetching single HD pages from Commons PDFs.

    Uses ``action=query&prop=imageinfo&iiurlparam=pageN-Wpx`` so researchers can inspect
    category volumes, check page counts/dimensions, and download crisp single woodblock
    plates (e.g., 2400px wide) without downloading entire 50–500 MB archival PDFs.
    """

    def __init__(
        self,
        *,
        api_url: str = COMMONS_API_URL,
        user_agent: str = DEFAULT_WIKIMEDIA_USER_AGENT,
        timeout: float = 30.0,
        rate_limit_delay: float = 0.25,
        opener: HttpOpener | None = None,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("A descriptive User-Agent is required by Wikimedia Commons API policy.")
        self.api_url = api_url
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self.rate_limit_delay = max(0.0, float(rate_limit_delay))
        self._opener: HttpOpener = opener or _default_http_open
        self._lock = threading.Lock()
        self._last_request_ts = 0.0

    def _http_get(self, url: str) -> bytes:
        with self._lock:
            now = time.monotonic()
            wait = self.rate_limit_delay - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json, image/*;q=0.9, */*;q=0.8",
            },
        )
        return self._opener(req, self.timeout)

    def _query_api(self, params: dict[str, Any]) -> dict[str, Any]:
        full_params = {"action": "query", "format": "json", "formatversion": "2"}
        full_params.update(params)
        qs = urllib.parse.urlencode(full_params)
        raw = self._http_get(f"{self.api_url}?{qs}")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Unexpected non-object JSON response from MediaWiki API.")
        if "error" in payload:
            err = payload["error"]
            code = err.get("code", "unknown") if isinstance(err, dict) else "unknown"
            info = err.get("info", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Wikimedia API error ({code}): {info}")
        return payload

    def _extract_pages(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        query = payload.get("query")
        if not isinstance(query, dict):
            return []
        pages = query.get("pages")
        if isinstance(pages, list):
            return [p for p in pages if isinstance(p, dict)]
        if isinstance(pages, dict):
            return [p for p in pages.values() if isinstance(p, dict)]
        return []

    def list_category_volumes(
        self,
        category: str,
        *,
        pdf_only: bool = True,
        limit: int = 50,
        include_metadata: bool = False,
    ) -> list[WikimediaVolume]:
        """List PDF/file volumes inside a Wikimedia Commons category (supports pagination)."""
        cmtitle = normalize_category_title(category)
        volumes: list[WikimediaVolume] = []
        cmcontinue: str | None = None

        while len(volumes) < limit:
            batch_limit = min(500, max(1, limit - len(volumes)))
            params: dict[str, Any] = {
                "list": "categorymembers",
                "cmtitle": cmtitle,
                "cmtype": "file",
                "cmlimit": str(batch_limit),
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue

            payload = self._query_api(params)
            members = payload.get("query", {}).get("categorymembers", [])
            for item in members:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title", ""))
                if not title:
                    continue
                if pdf_only and not title.lower().endswith(".pdf"):
                    continue
                volumes.append(
                    WikimediaVolume(
                        title=title,
                        pageid=int(item.get("pageid", 0)),
                    )
                )
                if len(volumes) >= limit:
                    break

            cont = payload.get("continue")
            if isinstance(cont, dict) and cont.get("cmcontinue") and len(volumes) < limit:
                cmcontinue = str(cont["cmcontinue"])
            else:
                break

        if include_metadata and volumes:
            return self.get_volumes_info([v.title for v in volumes])
        return volumes

    def get_volumes_info(self, file_titles: Sequence[str]) -> list[WikimediaVolume]:
        """Query page count, dimensions, byte size, and URLs for a batch of Commons files."""
        normalized = [normalize_file_title(t) for t in file_titles]
        info_by_title: dict[str, WikimediaVolume] = {}

        for start in range(0, len(normalized), 50):
            batch = normalized[start : start + 50]
            payload = self._query_api(
                {
                    "titles": "|".join(batch),
                    "prop": "imageinfo",
                    "iiprop": "size|url|mime",
                }
            )
            for page_obj in self._extract_pages(payload):
                if page_obj.get("missing"):
                    continue
                title = str(page_obj.get("title", ""))
                iilist = page_obj.get("imageinfo") or []
                ii = iilist[0] if iilist and isinstance(iilist[0], dict) else {}
                vol = WikimediaVolume(
                    title=title,
                    pageid=int(page_obj.get("pageid", 0)),
                    page_count=int(ii["pagecount"]) if ii.get("pagecount") is not None else None,
                    size_bytes=int(ii["size"]) if ii.get("size") is not None else None,
                    width=int(ii["width"]) if ii.get("width") is not None else None,
                    height=int(ii["height"]) if ii.get("height") is not None else None,
                    mime=str(ii.get("mime", "")),
                    url=str(ii.get("url", "")),
                    description_url=str(ii.get("descriptionurl", "")),
                )
                info_by_title[title] = vol

        return [info_by_title[t] for t in normalized if t in info_by_title]

    def get_volume_info(self, file_title: str) -> WikimediaVolume:
        """Query page count, dimensions, and size for a single Wikimedia Commons PDF/file."""
        norm = normalize_file_title(file_title)
        vols = self.get_volumes_info([norm])
        if not vols:
            raise FileNotFoundError(f"Wikimedia Commons file not found: {norm}")
        return vols[0]

    def get_page_render_info(
        self,
        file_title: str,
        page: int,
        *,
        width: int = 2400,
    ) -> WikimediaPageRender:
        """Resolve the server-rendered HD thumbnail URL for a single page of a Commons PDF.

        Issues ``action=query&prop=imageinfo&iiprop=url|size&iiurlwidth=W&iiurlparam=pageN-Wpx``.
        """
        if page < 1:
            raise ValueError(f"page must be >= 1, got {page}")
        if width < 64:
            raise ValueError(f"width must be >= 64, got {width}")

        norm = normalize_file_title(file_title)
        payload = self._query_api(
            {
                "titles": norm,
                "prop": "imageinfo",
                "iiprop": "url|size",
                "iiurlwidth": str(int(width)),
                "iiurlparam": f"page{int(page)}-{int(width)}px",
            }
        )
        pages = self._extract_pages(payload)
        if not pages or pages[0].get("missing"):
            raise FileNotFoundError(f"Wikimedia Commons file not found: {norm}")

        page_obj = pages[0]
        iilist = page_obj.get("imageinfo") or []
        if not iilist or not isinstance(iilist[0], dict):
            raise ValueError(f"No imageinfo returned for {norm}.")
        ii = iilist[0]

        page_count = int(ii["pagecount"]) if ii.get("pagecount") is not None else None
        if page_count is not None and page > page_count:
            raise ValueError(
                f"Requested page {page} exceeds PDF page count ({page_count}) for {norm}."
            )

        thumb_url = str(ii.get("thumburl") or "")
        if not thumb_url:
            raise ValueError(
                f"MediaWiki API did not return a rendered thumburl for {norm} page {page}."
            )

        return WikimediaPageRender(
            title=str(page_obj.get("title", norm)),
            page=int(page),
            requested_width=int(width),
            thumb_url=thumb_url,
            thumb_width=int(ii.get("thumbwidth") or width),
            thumb_height=int(ii.get("thumbheight") or 0),
            page_count=page_count,
        )

    def fetch_page(
        self,
        file_title: str,
        page: int,
        output_path: PathLike[str] | str,
        *,
        width: int = 2400,
        overwrite: bool = False,
    ) -> WikimediaPageRender:
        """Download a single HD rendered woodblock page from a Wikimedia Commons PDF.

        Skips network requests and returns ``from_cache=True`` if ``output_path`` already
        exists and ``overwrite=False``.
        """
        norm = normalize_file_title(file_title)
        out = Path(output_path)
        if out.exists() and not overwrite:
            tw, th = 0, 0
            try:
                with Image.open(out) as im:
                    tw, th = im.size
            except Exception:
                pass
            return WikimediaPageRender(
                title=norm,
                page=int(page),
                requested_width=int(width),
                thumb_url="",
                thumb_width=tw,
                thumb_height=th,
                page_count=None,
                output_path=out,
                from_cache=True,
            )

        info = self.get_page_render_info(norm, page=page, width=width)
        raw_img = self._http_get(info.thumb_url)
        if not raw_img:
            raise RuntimeError(f"Empty image response downloaded from {info.thumb_url}")

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(raw_img)
        tmp.replace(out)

        return WikimediaPageRender(
            title=info.title,
            page=info.page,
            requested_width=info.requested_width,
            thumb_url=info.thumb_url,
            thumb_width=info.thumb_width,
            thumb_height=info.thumb_height,
            page_count=info.page_count,
            output_path=out,
            from_cache=False,
        )

    def fetch_pages(
        self,
        file_title: str,
        pages: Sequence[int],
        output_dir: PathLike[str] | str,
        *,
        width: int = 2400,
        overwrite: bool = False,
        prefix: str | None = None,
    ) -> list[WikimediaPageRender]:
        """Sequentially fetch multiple individual HD pages from a Commons PDF into ``output_dir``."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = prefix or _safe_filename_stem(file_title)
        results: list[WikimediaPageRender] = []

        for p in pages:
            # Check for cached jpg/png first if not overwriting
            cached_hit: Path | None = None
            if not overwrite:
                for ext in (".jpg", ".png", ".webp"):
                    cand = out_dir / f"{stem}_p{int(p):04d}_w{int(width)}{ext}"
                    if cand.exists():
                        cached_hit = cand
                        break
            if cached_hit is not None:
                results.append(
                    self.fetch_page(file_title, int(p), cached_hit, width=width, overwrite=False)
                )
                continue

            info = self.get_page_render_info(file_title, page=int(p), width=width)
            ext = _infer_thumb_suffix(info.thumb_url)
            out_path = out_dir / f"{stem}_p{int(p):04d}_w{int(width)}{ext}"
            raw_img = self._http_get(info.thumb_url)
            if not raw_img:
                raise RuntimeError(f"Empty image response downloaded from {info.thumb_url}")
            tmp = out_path.with_suffix(out_path.suffix + ".part")
            tmp.write_bytes(raw_img)
            tmp.replace(out_path)
            results.append(
                WikimediaPageRender(
                    title=info.title,
                    page=info.page,
                    requested_width=info.requested_width,
                    thumb_url=info.thumb_url,
                    thumb_width=info.thumb_width,
                    thumb_height=info.thumb_height,
                    page_count=info.page_count,
                    output_path=out_path,
                    from_cache=False,
                )
            )
        return results
