#!/usr/bin/env python3
"""Benchmark epigraphy-rs CLI configurations on EpiBench (CrossBook-600 & PhysDeg-300)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import compute_rank, format_summary_row, summarize_ranks


def run_split(
    binary: str,
    manifest: Dict,
    split_key: str,
    extra_args: List[str],
    top_k: int = 100,
    batch_size: int = 150,
    subcommand: str = "match-codh",
) -> Dict:
    queries = manifest[split_key]
    gallery_zips = manifest["gallery_zips"]

    ranks: List[Optional[int]] = []
    books: List[str] = []
    per_query_records = []
    t0_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="epibench_run_") as tmpdir:
        for start in range(0, len(queries), batch_size):
            batch = queries[start : start + batch_size]
            q_paths = [q["path"] for q in batch]
            json_out = str(Path(tmpdir) / f"batch_{start}.json")
            cmd = [
                binary,
                subcommand,
                "--query",
                *q_paths,
                "--zips",
                *gallery_zips,
                "--top",
                str(top_k),
                "--json-out",
                json_out,
                *extra_args,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Command failed (rc={proc.returncode}): {' '.join(cmd[:12])}...\nSTDERR:\n{proc.stderr}"
                )

            data = json.loads(Path(json_out).read_text())
            results = data.get("results")
            if results is None:
                # Single-query JSON fallback
                results = [data]

            assert len(results) == len(batch), f"Expected {len(batch)} results, got {len(results)}"
            for q, res in zip(batch, results):
                matches = res.get("matches") or []
                ranked_cps = []
                for m in matches:
                    cp = m.get("unicode") or ""
                    if cp and not cp.startswith("U+"):
                        cp = f"U+{cp}"
                    elif not cp and m.get("char"):
                        cp = f"U+{ord(m['char'][0]):04X}"
                    ranked_cps.append(cp)
                rk = compute_rank(ranked_cps, q["unicode"])
                ranks.append(rk)
                books.append(q["book_id"])
                per_query_records.append(
                    {
                        "id": q["id"],
                        "book_id": q["book_id"],
                        "target": q["unicode"],
                        "rank": rk,
                        "top3": ranked_cps[:3],
                    }
                )

    elapsed_s = time.perf_counter() - t0_all
    summary = summarize_ranks(ranks, books=books)
    return {
        "split": split_key,
        "subcommand": subcommand,
        "extra_args": extra_args,
        "elapsed_s": elapsed_s,
        "ms_per_query": (elapsed_s * 1000.0) / max(1, len(queries)),
        "summary": summary,
        "ranks": ranks,
        "records": per_query_records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run epigraphy-rs benchmark on EpiBench")
    p.add_argument("--binary", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="crossbook_queries", choices=["crossbook_queries", "physdeg_queries"])
    p.add_argument("--subcommand", default="match-codh")
    p.add_argument("--extra-args", default="", help="Extra CLI flags passed to epigraphy-rs (quoted string)")
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    res = run_split(
        binary=args.binary,
        manifest=manifest,
        split_key=args.split,
        extra_args=shlex.split(args.extra_args),
        top_k=args.top,
        batch_size=args.batch_size,
        subcommand=args.subcommand,
    )
    res["name"] = args.name
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(format_summary_row(args.name, res["summary"], latency_ms=res["ms_per_query"]))
    for b, stats in res["summary"].get("per_book", {}).items():
        print(
            f"    [{b}] R@1={stats['R@1']*100:5.1f}%  R@5={stats['R@5']*100:5.1f}%  "
            f"R@10={stats['R@10']*100:5.1f}%  R@20={stats['R@20']*100:5.1f}%  MRR={stats['MRR']:.4f}"
        )


if __name__ == "__main__":
    main()
