"""CJK Ideographic Description Sequence (IDS) structural decomposition searcher."""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEFAULT_CJKVI_IDS_URL = "https://raw.githubusercontent.com/cjkvi/cjkvi-ids/master/ids.txt"

IDS_OPERATORS: dict[str, int] = {
    "⿰": 2,  # U+2FF0 Left to Right
    "⿱": 2,  # U+2FF1 Above to Below
    "⿲": 3,  # U+2FF2 Left to Middle and Right
    "⿳": 3,  # U+2FF3 Above to Middle and Below
    "⿴": 2,  # U+2FF4 Full Surround
    "⿵": 2,  # U+2FF5 Surround from Above
    "⿶": 2,  # U+2FF6 Surround from Below
    "⿷": 2,  # U+2FF7 Surround from Left
    "⿸": 2,  # U+2FF8 Surround from Upper Left
    "⿹": 2,  # U+2FF9 Surround from Upper Right
    "⿺": 2,  # U+2FFA Surround from Lower Left
    "⿻": 2,  # U+2FFB Overlaid
    "⿼": 2,  # U+2FFC Surround from Right
    "⿽": 2,  # U+2FFD Surround from Lower Right
    "⿾": 1,  # U+2FFE Horizontal Reflection
    "⿿": 1,  # U+2FFF Rotation
}

_POSITION_CHILD_INDEX: dict[str, dict[str, int]] = {
    "top": {"⿱": 0, "⿳": 0, "⿵": 0},
    "bottom": {"⿱": 1, "⿳": 2, "⿶": 0},
    "left": {"⿰": 0, "⿲": 0, "⿷": 0},
    "right": {"⿰": 1, "⿲": 2, "⿼": 0},
    "middle": {"⿲": 1, "⿳": 1},
    "enclosing": {
        "⿴": 0,
        "⿵": 0,
        "⿶": 0,
        "⿷": 0,
        "⿸": 0,
        "⿹": 0,
        "⿺": 0,
        "⿼": 0,
        "⿽": 0,
    },
    "enclosed": {
        "⿴": 1,
        "⿵": 1,
        "⿶": 1,
        "⿷": 1,
        "⿸": 1,
        "⿹": 1,
        "⿺": 1,
        "⿼": 1,
        "⿽": 1,
    },
}

UNICODE_CJK_BLOCKS: dict[str, tuple[int, int]] = {
    "BMP": (0x4E00, 0x9FFF),
    "ExtA": (0x3400, 0x4DBF),
    "ExtB": (0x20000, 0x2A6DF),
    "ExtC": (0x2A700, 0x2B73F),
    "ExtD": (0x2B740, 0x2B81F),
    "ExtE": (0x2B820, 0x2CEAF),
    "ExtF": (0x2CEB0, 0x2EBEF),
    "ExtG": (0x30000, 0x3134F),
    "ExtH": (0x31350, 0x323AF),
    "ExtI": (0x2EBF0, 0x2EE5F),
    "Compat": (0xF900, 0xFAFF),
    "CompatSupp": (0x2F800, 0x2FA1F),
    "Radicals": (0x2E80, 0x2FDF),
}

_BLOCK_LOOKUP: dict[str, tuple[int, int]] = {k.lower(): v for k, v in UNICODE_CJK_BLOCKS.items()}
_TAG_SUFFIX_RE = re.compile(r"\[[^\]]*\]\s*$")
_TOKEN_RE = re.compile(r"&[^;]+;|\{[^}]+\}|.", re.DOTALL)


def strip_ids_tags(raw_seq: str) -> str:
    """Strip trailing regional source annotations (e.g. ``[GHTK]``) from an IDS sequence."""
    seq = raw_seq.strip()
    while True:
        cleaned = _TAG_SUFFIX_RE.sub("", seq).strip()
        if cleaned == seq:
            return cleaned
        seq = cleaned


def tokenize_ids(sequence: str) -> list[str]:
    """Tokenize an IDS string into operators, characters, and entity placeholders (``&CDP-...;``)."""
    clean = strip_ids_tags(sequence)
    if not clean:
        return []
    return [tok for tok in _TOKEN_RE.findall(clean) if not tok.isspace()]


@dataclass(frozen=True)
class IdsNode:
    """AST node representing either an IDC operator with children or a leaf component."""

    value: str
    children: tuple[IdsNode, ...] = ()

    @property
    def is_operator(self) -> bool:
        return self.value in IDS_OPERATORS and len(self.children) > 0

    def all_leaves(self) -> set[str]:
        """Collect all leaf component symbols in this subtree."""
        if not self.children:
            return {self.value}
        out: set[str] = set()
        for child in self.children:
            out.update(child.all_leaves())
        return out

    def all_operators(self) -> set[str]:
        """Collect all IDC operators appearing anywhere in this subtree."""
        if not self.children:
            return set()
        out = {self.value}
        for child in self.children:
            out.update(child.all_operators())
        return out

    def to_string(self) -> str:
        """Reconstruct the IDS string represented by this subtree."""
        if not self.children:
            return self.value
        return self.value + "".join(c.to_string() for c in self.children)


def parse_ids_tree(sequence: str) -> IdsNode | None:
    """Parse an IDS sequence into an ``IdsNode`` tree, returning ``None`` if invalid."""
    tokens = tokenize_ids(sequence)
    if not tokens:
        return None

    pos = 0

    def parse_one() -> IdsNode | None:
        nonlocal pos
        if pos >= len(tokens):
            return None
        tok = tokens[pos]
        pos += 1
        arity = IDS_OPERATORS.get(tok)
        if arity is None:
            return IdsNode(value=tok)
        children: list[IdsNode] = []
        for _ in range(arity):
            child = parse_one()
            if child is None:
                return None
            children.append(child)
        return IdsNode(value=tok, children=tuple(children))

    root = parse_one()
    if root is None or pos != len(tokens):
        return None
    return root


@dataclass(frozen=True)
class IdsEntry:
    """A single character entry parsed from ``cjkvi-ids`` ``ids.txt``."""

    char: str
    codepoint: str
    codepoint_int: int
    sequences: tuple[str, ...]
    raw_sequences: tuple[str, ...]
    trees: tuple[IdsNode, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "char": self.char,
            "codepoint": self.codepoint,
            "sequences": list(self.sequences),
            "raw_sequences": list(self.raw_sequences),
        }


def _normalize_component_set(values: Sequence[str] | str | None) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        # Allow either a compact string like "宀艹" or tokenized entities like "&CDP-8BB0;"
        return set(tokenize_ids(values))
    out: set[str] = set()
    for v in values:
        if not v:
            continue
        if v.startswith("&") and v.endswith(";"):
            out.add(v)
        elif len(v) == 1:
            out.add(v)
        else:
            out.update(tokenize_ids(v))
    return out


def resolve_unicode_blocks(
    blocks: Sequence[str] | None = None,
    codepoint_ranges: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Resolve named CJK Unicode blocks (e.g. ``'BMP'``, ``'ExtA'``, ``'ExtB'``) to integer ranges."""
    ranges: list[tuple[int, int]] = []
    if blocks:
        for name in blocks:
            key = name.strip().lower()
            if key not in _BLOCK_LOOKUP:
                valid = ", ".join(UNICODE_CJK_BLOCKS.keys())
                raise ValueError(f"Unknown Unicode CJK block '{name}'. Valid blocks: {valid}")
            ranges.append(_BLOCK_LOOKUP[key])
    if codepoint_ranges:
        for lo, hi in codepoint_ranges:
            ranges.append((int(lo), int(hi)))
    return ranges


class IdsIndex:
    """In-memory structural index over ``cjkvi-ids`` ``ids.txt`` character decompositions."""

    def __init__(self, entries: Sequence[IdsEntry]) -> None:
        self.entries: list[IdsEntry] = list(entries)
        self.by_char: dict[str, IdsEntry] = {e.char: e for e in self.entries}

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, char: str) -> IdsEntry | None:
        return self.by_char.get(char)

    @classmethod
    def from_text(cls, text: str) -> IdsIndex:
        """Parse ``cjkvi-ids`` ``ids.txt`` formatted text into an ``IdsIndex``."""
        entries: list[IdsEntry] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";;"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            cp_raw = parts[0].strip()
            ch = parts[1].strip()
            if not cp_raw.upper().startswith("U+") or not ch:
                continue
            try:
                cp_int = int(cp_raw[2:], 16)
            except ValueError:
                continue

            raw_seqs: list[str] = []
            clean_seqs: list[str] = []
            trees: list[IdsNode] = []
            for field in parts[2:]:
                f = field.strip()
                if not f or f.startswith("*"):
                    continue
                raw_seqs.append(f)
                clean = strip_ids_tags(f)
                if clean:
                    clean_seqs.append(clean)
                    tree = parse_ids_tree(clean)
                    if tree is not None:
                        trees.append(tree)

            if not clean_seqs:
                continue
            entries.append(
                IdsEntry(
                    char=ch,
                    codepoint=f"U+{cp_int:04X}",
                    codepoint_int=cp_int,
                    sequences=tuple(clean_seqs),
                    raw_sequences=tuple(raw_seqs),
                    trees=tuple(trees),
                )
            )
        return cls(entries)

    @classmethod
    def from_file(cls, path: PathLike[str] | str) -> IdsIndex:
        """Load an ``IdsIndex`` from a local ``ids.txt`` file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"IDS file not found: {p}")
        return cls.from_text(p.read_text(encoding="utf-8"))

    @classmethod
    def load_or_download(
        cls,
        cache_path: PathLike[str] | str,
        *,
        url: str = DEFAULT_CJKVI_IDS_URL,
        timeout: float = 30.0,
        force_refresh: bool = False,
        user_agent: str = "epigraphy-kit/0.2 (research client)",
        opener: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> IdsIndex:
        """Load ``ids.txt`` from ``cache_path``, downloading from ``cjkvi-ids`` if absent."""
        path = Path(cache_path)
        if not force_refresh and path.exists():
            return cls.from_file(path)

        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        if opener is not None:
            raw = opener(req, timeout)
        else:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        text = raw.decode("utf-8")
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return cls.from_text(text)

    def _node_components(
        self,
        node: IdsNode,
        *,
        recursive: bool,
        max_depth: int,
    ) -> set[str]:
        comps = node.all_leaves()
        if not recursive or max_depth <= 0:
            return comps

        visited: set[str] = set()
        frontier = list(comps)
        depth = 0
        while frontier and depth < max_depth:
            next_frontier: list[str] = []
            for sym in frontier:
                if sym in visited:
                    continue
                visited.add(sym)
                entry = self.by_char.get(sym)
                if entry is None:
                    continue
                for tree in entry.trees:
                    if not tree.is_operator and tree.value == sym:
                        continue
                    for leaf in tree.all_leaves():
                        if leaf not in comps:
                            comps.add(leaf)
                            next_frontier.append(leaf)
            frontier = next_frontier
            depth += 1
        return comps

    def _tree_matches(
        self,
        tree: IdsNode,
        *,
        op_set: set[str],
        root_only: bool,
        positional_sets: dict[str, set[str]],
        all_set: set[str],
        any_set: set[str],
        recursive: bool,
        max_depth: int,
    ) -> bool:
        if op_set:
            if root_only:
                if not tree.is_operator or tree.value not in op_set:
                    return False
            else:
                if not (tree.all_operators() & op_set):
                    return False

        for pos_name, target_comps in positional_sets.items():
            if not target_comps:
                continue
            if not tree.is_operator:
                return False
            child_idx = _POSITION_CHILD_INDEX[pos_name].get(tree.value)
            if child_idx is None or child_idx >= len(tree.children):
                return False
            child_node = tree.children[child_idx]
            child_comps = self._node_components(
                child_node, recursive=recursive, max_depth=max_depth
            )
            # Also match exact subtree string (e.g. if user passed a compound component)
            child_comps.add(child_node.to_string())
            if not (child_comps & target_comps):
                return False

        if all_set or any_set:
            whole_comps = self._node_components(tree, recursive=recursive, max_depth=max_depth)
            if all_set and not all_set.issubset(whole_comps):
                return False
            if any_set and not (whole_comps & any_set):
                return False

        return True

    def search(
        self,
        *,
        operators: Sequence[str] | str | None = None,
        root_only: bool = True,
        top: Sequence[str] | str | None = None,
        bottom: Sequence[str] | str | None = None,
        left: Sequence[str] | str | None = None,
        right: Sequence[str] | str | None = None,
        middle: Sequence[str] | str | None = None,
        enclosing: Sequence[str] | str | None = None,
        enclosed: Sequence[str] | str | None = None,
        contains_all: Sequence[str] | str | None = None,
        contains_any: Sequence[str] | str | None = None,
        blocks: Sequence[str] | None = None,
        codepoint_ranges: Sequence[tuple[int, int]] | None = None,
        recursive: bool = False,
        max_depth: int = 4,
        limit: int | None = None,
    ) -> list[IdsEntry]:
        """Filter Unicode characters by IDS layout operators, component slots, and codepoint ranges."""
        op_set = _normalize_component_set(operators)
        positional_sets = {
            "top": _normalize_component_set(top),
            "bottom": _normalize_component_set(bottom),
            "left": _normalize_component_set(left),
            "right": _normalize_component_set(right),
            "middle": _normalize_component_set(middle),
            "enclosing": _normalize_component_set(enclosing),
            "enclosed": _normalize_component_set(enclosed),
        }
        all_set = _normalize_component_set(contains_all)
        any_set = _normalize_component_set(contains_any)
        ranges = resolve_unicode_blocks(blocks=blocks, codepoint_ranges=codepoint_ranges)

        matches: list[IdsEntry] = []
        for entry in self.entries:
            if ranges and not any(lo <= entry.codepoint_int <= hi for lo, hi in ranges):
                continue
            if any(
                self._tree_matches(
                    tree,
                    op_set=op_set,
                    root_only=root_only,
                    positional_sets=positional_sets,
                    all_set=all_set,
                    any_set=any_set,
                    recursive=recursive,
                    max_depth=max_depth,
                )
                for tree in entry.trees
            ):
                matches.append(entry)
                if limit is not None and len(matches) >= limit:
                    break
        return matches

    def search_chars(self, **kwargs: object) -> str:
        """Convenience wrapper returning matching characters concatenated as a string."""
        entries = self.search(**kwargs)  # type: ignore[arg-type]
        return "".join(e.char for e in entries)


def format_ids_results(entries: Iterable[IdsEntry]) -> str:
    """Format matched ``IdsEntry`` objects as a readable tab-separated summary."""
    lines = [
        f"{e.codepoint}\t{e.char}\t{' '.join(e.sequences)}"
        for e in entries
    ]
    return "\n".join(lines)
