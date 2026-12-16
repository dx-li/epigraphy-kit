"""Tests for cached archaic corpus client and glyph matching (100% offline)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from epigraphy_kit.corpus_fetch import (
    ZiToolsClient,
    decode_glyph_b64,
    match_corpus_entries,
)
from tests.conftest import (
    draw_synthetic_glyph,
    encode_mask_to_b64_png,
    make_curved_artifact_image,
)


def test_decode_glyph_b64_handles_normal_inverted_and_rgba() -> None:
    gt = draw_synthetic_glyph("target_arch", size=48)
    for kwargs in ({}, {"inverted": True}, {"rgba": True}):
        b64 = encode_mask_to_b64_png(gt, **kwargs)
        mask, pil_im = decode_glyph_b64(b64)
        assert mask is not None and pil_im is not None
        assert mask.shape == (48, 48)
        assert mask.sum() > 200


def test_zitools_client_caching_filtering_and_matching(tmp_path: Path) -> None:
    target_b64 = encode_mask_to_b64_png(draw_synthetic_glyph("target_arch", size=48))
    grid_b64 = encode_mask_to_b64_png(draw_synthetic_glyph("grid_box", size=48))
    bars_b64 = encode_mask_to_b64_png(draw_synthetic_glyph("tri_bars", size=48))

    fake_api = {
        "虎": {
            "yi": {
                "tubrief": [
                    ["chuanchao", "cc001", "", "", target_b64],
                    ["jinwen", "jw002", "", "", target_b64],
                    ["ignored_script", "ig999", "", "", grid_b64],
                ]
            }
        },
        "田": {
            "yi": {
                "tubrief": [
                    ["chuanchao", "cc010", "", "", grid_b64],
                ]
            }
        },
        "三": {
            "yi": {
                "tubrief": [
                    ["chujian", "cj020", "", "", bars_b64],
                ]
            }
        },
    }

    calls: list[str] = []

    def mock_opener(req: urllib.request.Request, timeout: float) -> bytes:
        ch = urllib.parse.unquote(req.full_url.rsplit("/", 1)[-1])
        calls.append(ch)
        return json.dumps(fake_api.get(ch, {})).encode("utf-8")

    client = ZiToolsClient(
        cache_dir=tmp_path / "cache",
        scripts=("chuanchao", "jinwen", "chujian"),
        rate_limit_delay=0.0,
        opener=mock_opener,
    )

    first = client.fetch_pool(["虎", "田", "三"], max_workers=2)
    assert len(calls) == 3
    # 'ignored_script' must have been filtered out
    assert len(first["虎"]) == 2
    assert {e.script for e in first["虎"]} == {"chuanchao", "jinwen"}

    # Second fetch must hit disk cache exclusively (zero additional mock_opener calls!)
    second = client.fetch_pool(["虎", "田", "三"], max_workers=2)
    assert len(calls) == 3
    assert len(second["虎"]) == 2

    # Match a curved-artifact query of target_arch against the fetched corpus
    q_img = make_curved_artifact_image(draw_synthetic_glyph("target_arch", size=48), canvas_size=128)
    matches = match_corpus_entries(q_img, second, top_k=10, max_per_char=1)
    assert matches
    assert matches[0].char == "虎"
    assert matches[0].score > matches[1].score + 0.15
    # Verify max_per_char=1 enforced diversity
    assert sum(1 for m in matches if m.char == "虎") == 1
