"""Tests for TrueType/OpenType seal/archaic font indexing and matching."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from epigraphy_kit.font_match import FontIndex
from tests.conftest import make_curved_artifact_image


def test_font_index_matches_target_character_at_rank_1(
    synthetic_ttf_path: Path, tmp_path: Path
) -> None:
    index = FontIndex.from_font(synthetic_ttf_path)
    assert len(index) == 5
    assert set(index.chars) == {"一", "口", "工", "山", "十"}

    # Render '山' from the font, degrade it with curved illumination gradient, and query!
    rendered = index.render_glyph("山", size=64)
    mask = (np.asarray(rendered.convert("L"), dtype=np.float32) < 160).astype(np.float32)
    curved_query = make_curved_artifact_image(mask, canvas_size=128, seed=19)
    qpath = tmp_path / "query_shan.png"
    curved_query.save(qpath)

    matches = index.match(qpath, top_k=5)
    assert len(matches) == 5
    assert matches[0].char == "山", f"Expected 山 at rank #1, got {matches[:3]}"
    assert matches[0].codepoint == "U+5C71"
    assert matches[0].score > matches[1].score + 0.10
