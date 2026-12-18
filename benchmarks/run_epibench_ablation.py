#!/usr/bin/env python3
"""Run the full EpiBench ablation ladder & statistical significance report for epigraphy-rs v0.15.0."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import compute_rank, format_summary_row, paired_significance, summarize_ranks


def run_query_index(
    binary: str,
    index_path: str,
    queries: List[Dict],
    extra_args: List[str],
    top_k: int = 100,
) -> Dict:
    q_paths = [q["path"] for q in queries]
    with tempfile.TemporaryDirectory(prefix="epibench_qi_") as tmpdir:
        json_out = str(Path(tmpdir) / "out.json")
        cmd = [
            binary,
            "query-index",
            "--index",
            index_path,
            "--query",
            *q_paths,
            "--top",
            str(top_k),
            "--json-out",
            json_out,
            *extra_args,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"query-index failed (rc={proc.returncode}):\n{proc.stderr}")

        data = json.loads(Path(json_out).read_text())
        results = data.get("results") or [data]
        assert len(results) == len(queries), f"Expected {len(queries)}, got {len(results)}"

        ranks: List[Optional[int]] = []
        books: List[str] = []
        for q, res in zip(queries, results):
            matches = res.get("matches") or []
            ranked_cps = []
            for m in matches:
                cp = m.get("codepoint") or m.get("unicode") or ""
                if cp and not cp.startswith("U+"):
                    cp = f"U+{cp}"
                elif not cp and m.get("char"):
                    cp = f"U+{ord(m['char'][0]):04X}"
                ranked_cps.append(cp)
            ranks.append(compute_rank(ranked_cps, q["unicode"]))
            books.append(q["book_id"])

    summary = summarize_ranks(ranks, books=books)
    return {
        "extra_args": extra_args,
        "elapsed_s": elapsed_s,
        "ms_per_query": (elapsed_s * 1000.0) / max(1, len(queries)),
        "summary": summary,
        "ranks": ranks,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run EpiBench v0.15.0 ablation ladder")
    p.add_argument("--binary", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", required=True, choices=["crossbook_queries", "physdeg_queries"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base-flags", default="--angles -8,0,8 --zscore-books")
    p.add_argument("--top", type=int, default=100)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    queries = manifest[args.split]
    base = shlex.split(args.base_flags)

    configs: List[Tuple[str, str, List[str]]] = [
        (
            "a_pyramid_only",
            "v0.15 (a) TopoPyramid only",
            base + ["--no-topo", "--no-quad", "--no-fgw", "--no-chamfer", "--no-consensus"],
        ),
        (
            "b_plus_topo",
            "v0.15 (b) + TopoInvariants",
            base + ["--no-quad", "--no-fgw", "--no-chamfer", "--no-consensus"],
        ),
        (
            "c_plus_quad",
            "v0.15 (c) + Built-in Quad/Strip",
            base + ["--no-fgw", "--no-chamfer", "--no-consensus"],
        ),
        (
            "d_plus_chamfer",
            "v0.15 (d) + Oriented Chamfer (128B)",
            base + ["--no-fgw", "--no-consensus"],
        ),
        (
            "e_plus_fgw",
            "v0.15 (e) + U-SG-FGW (24-node OT)",
            base + ["--no-consensus"],
        ),
        (
            "f_full_consensus",
            "v0.15 (f) Full (+Book Consensus)",
            base,
        ),
    ]

    print(f"=== EpiBench Ablation ({args.split}, n={len(queries)}) ===")
    print("| Method                               |   R@1  |   R@5  |  R@10  |  R@20  |   MRR  | Latency   |")
    print("|--------------------------------------|--------|--------|--------|--------|--------|-----------|")

    results_by_key: Dict[str, Dict] = {}
    for key, label, flags in configs:
        res = run_query_index(args.binary, args.index, queries, flags, top_k=args.top)
        res["name"] = label
        res["split"] = args.split
        (out_dir / f"{args.split}_{key}.json").write_text(json.dumps(res, indent=2))
        results_by_key[key] = res
        print(format_summary_row(label, res["summary"], latency_ms=res["ms_per_query"]), flush=True)

    # Paired bootstrap significance step-by-step and end-to-end
    print("\n=== Paired Statistical Significance (10,000 bootstrap / permutation) ===")
    pairs = [
        ("a_pyramid_only", "b_plus_topo"),
        ("b_plus_topo", "c_plus_quad"),
        ("c_plus_quad", "d_plus_chamfer"),
        ("d_plus_chamfer", "e_plus_fgw"),
        ("e_plus_fgw", "f_full_consensus"),
        ("a_pyramid_only", "f_full_consensus"),
    ]
    for ka, kb in pairs:
        sig_mrr = paired_significance(results_by_key[ka]["ranks"], results_by_key[kb]["ranks"], metric="MRR")
        sig_r1 = paired_significance(results_by_key[ka]["ranks"], results_by_key[kb]["ranks"], metric="R@1")
        print(
            f"  {ka:15s} -> {kb:15s} | "
            f"dR@1={sig_r1['delta']*100:+5.2f}% (p={sig_r1['p_value']:.4g}) | "
            f"dMRR={sig_mrr['delta']:+.4f} 95%CI=[{sig_mrr['ci95'][0]:+.4f},{sig_mrr['ci95'][1]:+.4f}] (p={sig_mrr['p_value']:.4g})"
        )


if __name__ == "__main__":
    main()
