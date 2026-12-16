"""Offline tests for CJK IDS structural decomposition parser and searcher."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest

from epigraphy_kit.ids_search import (
    IdsIndex,
    format_ids_results,
    parse_ids_tree,
    strip_ids_tags,
    tokenize_ids,
)

SAMPLE_IDS_TXT = """\
# Synthetic cjkvi-ids sample for offline unit tests
;; comment line
U+5BCC\t富\t⿱宀畐
U+7550\t畐\t⿳一口田
U+864E\t虎\t⿸虍几[GHTK]\t⿸虍𠘧[J]
U+865E\t虞\t⿸虍吳
U+5FB7\t德\t⿰彳惪[G]\t⿰彳𢛳[HTJK]
U+5FE0\t忠\t⿱中心
U+7469\t瑩\t⿱𤇾玉
U+241FE\t𤇾\t⿱炎冖
U+708E\t炎\t⿱火火
U+846C\t葬\t⿳艹死廾
U+570B\t國\t⿴囗或
U+3400\t㐀\t⿱一丘
U+20001\t𠀁\t⿰一&CDP-8BB0;
"""


def test_tokenize_strip_tags_and_parse_ids_tree() -> None:
    assert strip_ids_tags("⿸虍几[GHTK]") == "⿸虍几"
    assert tokenize_ids("⿰一&CDP-8BB0;[G]") == ["⿰", "一", "&CDP-8BB0;"]

    tree = parse_ids_tree("⿳艹死廾")
    assert tree is not None
    assert tree.value == "⿳"
    assert [c.value for c in tree.children] == ["艹", "死", "廾"]
    assert tree.all_leaves() == {"艹", "死", "廾"}
    assert tree.to_string() == "⿳艹死廾"

    nested = parse_ids_tree("⿱宀⿳一口田")
    assert nested is not None
    assert nested.value == "⿱"
    assert nested.children[0].value == "宀"
    assert nested.children[1].value == "⿳"
    assert nested.all_leaves() == {"宀", "一", "口", "田"}

    # Malformed truncated IDS returns None
    assert parse_ids_tree("⿱宀") is None


def test_ids_search_operators_positions_recursion_and_blocks() -> None:
    idx = IdsIndex.from_text(SAMPLE_IDS_TXT)
    assert len(idx) == 13
    assert idx.get("富") is not None

    # Layout operator + top component
    top_roof = idx.search(operators="⿱", top="宀")
    assert [e.char for e in top_roof] == ["富"]

    # Enclosing radical search (虎 + 虞)
    tiger_env = idx.search(operators="⿸", enclosing="虍")
    assert [e.char for e in tiger_env] == ["虎", "虞"]

    # Enclosing + enclosed (multiple IDS variants on 虎: matches [J] variant 𠘧 too)
    tiger_j = idx.search(enclosing="虍", enclosed="𠘧")
    assert [e.char for e in tiger_j] == ["虎"]

    # Ternary vertical operator (⿳) top & bottom
    tern = idx.search(operators="⿳", top="艹", bottom="廾")
    assert [e.char for e in tern] == ["葬"]

    # Left-right operator + entity token
    entity_hit = idx.search(operators="⿰", right="&CDP-8BB0;")
    assert [e.char for e in entity_hit] == ["𠀁"]

    # Direct vs recursive component search (富 -> 畐 -> 田; 瑩 -> 𤇾 -> 炎 -> 火)
    assert idx.search(operators="⿱", top="宀", bottom="田", recursive=False) == []
    rec_fu = idx.search(operators="⿱", top="宀", bottom="田", recursive=True)
    assert [e.char for e in rec_fu] == ["富"]

    rec_ying = idx.search(operators="⿱", bottom="玉", top="火", recursive=True)
    assert [e.char for e in rec_ying] == ["瑩"]

    # Unicode block filters (BMP vs ExtA vs ExtB)
    bmp_only = idx.search(operators="⿱", blocks=["BMP"])
    assert "㐀" not in {e.char for e in bmp_only}
    assert "𤇾" not in {e.char for e in bmp_only}
    assert "富" in {e.char for e in bmp_only}

    ext_a = idx.search(blocks=["ExtA"])
    assert [e.char for e in ext_a] == ["㐀"]

    ext_b = idx.search(blocks=["ExtB"])
    assert {e.char for e in ext_b} == {"𤇾", "𠀁"}

    with pytest.raises(ValueError, match="Unknown Unicode CJK block"):
        idx.search(blocks=["NoSuchBlock"])

    formatted = format_ids_results(tiger_env)
    assert "U+864E\t虎" in formatted


def test_ids_load_or_download_offline_caching(tmp_path: Path) -> None:
    calls: list[str] = []

    def mock_opener(req: urllib.request.Request, timeout: float) -> bytes:
        calls.append(req.full_url)
        return SAMPLE_IDS_TXT.encode("utf-8")

    cache_file = tmp_path / "ids_cache" / "ids.txt"
    idx1 = IdsIndex.load_or_download(cache_file, opener=mock_opener)
    assert len(calls) == 1
    assert cache_file.exists()
    assert len(idx1) == 13

    # Second load reads local cache without network call
    idx2 = IdsIndex.load_or_download(cache_file, opener=mock_opener)
    assert len(calls) == 1
    assert idx2.search_chars(enclosing="虍") == "虎虞"
