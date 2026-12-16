"""100% offline unit tests for the Wikimedia Commons HD woodblock plate fetcher."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from epigraphy_kit.wikimedia_pdf import (
    DEFAULT_WIKIMEDIA_USER_AGENT,
    WikimediaCommonsClient,
    normalize_category_title,
    normalize_file_title,
    parse_page_spec,
)


def _make_fake_jpeg_bytes(width: int = 120, height: int = 160) -> bytes:
    im = Image.new("RGB", (width, height), (238, 232, 215))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_normalize_titles_and_parse_page_spec() -> None:
    assert normalize_file_title("Example_Book.pdf") == "File:Example Book.pdf"
    assert normalize_file_title("file: Example_Book.pdf") == "File:Example Book.pdf"
    assert normalize_category_title("Seal_script_books") == "Category:Seal script books"
    assert normalize_category_title("Category:Seal_script_books") == "Category:Seal script books"

    assert parse_page_spec("12") == [12]
    assert parse_page_spec("5, 8-10, 8, 15") == [5, 8, 9, 10, 15]

    with pytest.raises(ValueError):
        parse_page_spec("0")
    with pytest.raises(ValueError):
        parse_page_spec("10-5")


def test_list_category_volumes_pagination_filtering_and_metadata() -> None:
    requests_seen: list[tuple[str, str]] = []

    def mock_opener(req: urllib.request.Request, timeout: float) -> bytes:
        ua = req.get_header("User-agent") or ""
        requests_seen.append((req.full_url, ua))
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)

        if qs.get("list") == ["categorymembers"]:
            if "cmcontinue" not in qs:
                return json.dumps(
                    {
                        "continue": {"cmcontinue": "page2token"},
                        "query": {
                            "categorymembers": [
                                {"pageid": 101, "title": "File:SealDict Vol1.pdf"},
                                {"pageid": 102, "title": "File:CoverPhoto.jpg"},
                            ]
                        },
                    }
                ).encode("utf-8")
            return json.dumps(
                {
                    "query": {
                        "categorymembers": [
                            {"pageid": 103, "title": "File:SealDict Vol2.pdf"},
                        ]
                    }
                }
            ).encode("utf-8")

        if qs.get("prop") == ["imageinfo"]:
            return json.dumps(
                {
                    "query": {
                        "pages": [
                            {
                                "pageid": 101,
                                "title": "File:SealDict Vol1.pdf",
                                "imageinfo": [
                                    {
                                        "pagecount": 142,
                                        "size": 84_000_000,
                                        "width": 1650,
                                        "height": 2400,
                                        "mime": "application/pdf",
                                        "url": "https://upload.wikimedia.org/vol1.pdf",
                                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:SealDict_Vol1.pdf",
                                    }
                                ],
                            },
                            {
                                "pageid": 103,
                                "title": "File:SealDict Vol2.pdf",
                                "imageinfo": [
                                    {
                                        "pagecount": 188,
                                        "size": 96_000_000,
                                        "width": 1650,
                                        "height": 2400,
                                        "mime": "application/pdf",
                                        "url": "https://upload.wikimedia.org/vol2.pdf",
                                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:SealDict_Vol2.pdf",
                                    }
                                ],
                            },
                        ]
                    }
                }
            ).encode("utf-8")
        raise AssertionError(f"Unexpected request URL: {req.full_url}")

    client = WikimediaCommonsClient(rate_limit_delay=0.0, opener=mock_opener)
    vols = client.list_category_volumes(
        "Historical_Seal_Dictionaries",
        pdf_only=True,
        include_metadata=True,
    )

    assert [v.title for v in vols] == ["File:SealDict Vol1.pdf", "File:SealDict Vol2.pdf"]
    assert vols[0].page_count == 142
    assert vols[1].page_count == 188
    assert vols[0].size_bytes == 84_000_000
    assert len(requests_seen) == 3  # 2 category pages + 1 batched imageinfo query
    assert all(ua == DEFAULT_WIKIMEDIA_USER_AGENT for _, ua in requests_seen)


def test_fetch_page_iiurlparam_caching_and_bounds_check(tmp_path: Path) -> None:
    fake_jpg = _make_fake_jpeg_bytes(240, 320)
    calls: list[str] = []

    def mock_opener(req: urllib.request.Request, timeout: float) -> bytes:
        assert "epigraphy-kit" in (req.get_header("User-agent") or "")
        calls.append(req.full_url)
        if "api.php" in req.full_url:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
            assert qs["action"] == ["query"]
            assert qs["prop"] == ["imageinfo"]
            iiurlparam = qs["iiurlparam"][0]
            assert iiurlparam.startswith("page") and iiurlparam.endswith("px")
            return json.dumps(
                {
                    "query": {
                        "pages": [
                            {
                                "pageid": 555,
                                "title": "File:Zhuanzihui Vol1.pdf",
                                "imageinfo": [
                                    {
                                        "pagecount": 120,
                                        "thumburl": f"https://upload.wikimedia.org/thumb/{iiurlparam}-Zhuanzihui_Vol1.pdf.jpg",
                                        "thumbwidth": 2400,
                                        "thumbheight": 3200,
                                    }
                                ],
                            }
                        ]
                    }
                }
            ).encode("utf-8")
        return fake_jpg

    client = WikimediaCommonsClient(rate_limit_delay=0.0, opener=mock_opener)

    # 1. Fetch single HD page
    out_img = tmp_path / "plate_p12.jpg"
    res = client.fetch_page("Zhuanzihui_Vol1.pdf", page=12, output_path=out_img, width=2400)
    assert res.from_cache is False
    assert res.page == 12
    assert res.page_count == 120
    assert res.thumb_width == 2400
    assert "page12-2400px" in res.thumb_url
    assert out_img.exists()
    assert len(calls) == 2  # 1 API query + 1 thumb image download
    with Image.open(out_img) as im:
        assert im.size == (240, 320)

    # 2. Second fetch hits local cache with ZERO additional HTTP calls
    cached = client.fetch_page("Zhuanzihui_Vol1.pdf", page=12, output_path=out_img, width=2400)
    assert cached.from_cache is True
    assert cached.thumb_width == 240
    assert len(calls) == 2

    # 3. Multi-page batch fetch
    batch = client.fetch_pages("Zhuanzihui_Vol1.pdf", [15, 16], tmp_path / "batch", width=1800)
    assert len(batch) == 2
    assert all(r.output_path is not None and r.output_path.exists() for r in batch)
    assert "page15-1800px" in batch[0].thumb_url
    assert "page16-1800px" in batch[1].thumb_url

    # 4. Page out of range raises ValueError
    with pytest.raises(ValueError, match="exceeds PDF page count"):
        client.get_page_render_info("Zhuanzihui_Vol1.pdf", page=500, width=2400)


def test_missing_file_and_api_error_handling() -> None:
    def missing_opener(req: urllib.request.Request, timeout: float) -> bytes:
        return json.dumps(
            {"query": {"pages": [{"title": "File:Missing.pdf", "missing": True}]}}
        ).encode("utf-8")

    client_missing = WikimediaCommonsClient(rate_limit_delay=0.0, opener=missing_opener)
    with pytest.raises(FileNotFoundError):
        client_missing.get_volume_info("Missing.pdf")

    def error_opener(req: urllib.request.Request, timeout: float) -> bytes:
        return json.dumps(
            {"error": {"code": "badtitle", "info": "Invalid title"}}
        ).encode("utf-8")

    client_err = WikimediaCommonsClient(rate_limit_delay=0.0, opener=error_opener)
    with pytest.raises(RuntimeError, match="badtitle"):
        client_err.get_volume_info("Bad|Title.pdf")
