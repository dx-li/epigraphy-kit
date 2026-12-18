#!/usr/bin/env python3
"""Standardized retrieval metrics and paired statistical significance tests for EpiBench.

Computes Recall@{1, 5, 10, 20, 50}, MRR, per-book breakdowns, and paired bootstrap
95% confidence intervals + two-sided paired sign-flip permutation p-values between
any two evaluated methods on the exact same query list.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_rank(ranked_unicodes: Sequence[str], target_unicode: str) -> Optional[int]:
    """Return 1-based rank of first occurrence of `target_unicode`, or None if absent."""
    target = target_unicode.upper()
    for idx, cp in enumerate(ranked_unicodes, start=1):
        if cp.upper() == target:
            return idx
    return None


def summarize_ranks(
    ranks: Sequence[Optional[int]],
    books: Optional[Sequence[str]] = None,
    ks: Tuple[int, ...] = (1, 5, 10, 20, 50),
) -> Dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    out: Dict = {"n": n}
    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        out[f"R@{k}"] = hits / n
    rr = [1.0 / r if r is not None else 0.0 for r in ranks]
    out["MRR"] = float(np.mean(rr))

    if books is not None:
        by_book: Dict[str, List[Optional[int]]] = defaultdict(list)
        for b, r in zip(books, ranks):
            by_book[b].append(r)
        out["per_book"] = {
            b: {
                **{f"R@{k}": sum(1 for r in rs if r is not None and r <= k) / len(rs) for k in ks},
                "MRR": float(np.mean([1.0 / r if r is not None else 0.0 for r in rs])),
                "n": len(rs),
            }
            for b, rs in sorted(by_book.items())
        }
    return out


def paired_significance(
    ranks_a: Sequence[Optional[int]],
    ranks_b: Sequence[Optional[int]],
    metric: str = "MRR",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict:
    """Paired bootstrap CI and two-sided paired sign-flip permutation p-value for (B - A)."""
    assert len(ranks_a) == len(ranks_b)
    n = len(ranks_a)

    def _to_vals(rs: Sequence[Optional[int]]) -> np.ndarray:
        if metric == "MRR":
            return np.array([1.0 / r if r is not None else 0.0 for r in rs], dtype=np.float64)
        if metric.startswith("R@"):
            k = int(metric[2:])
            return np.array([1.0 if (r is not None and r <= k) else 0.0 for r in rs], dtype=np.float64)
        raise ValueError(f"unsupported metric: {metric}")

    va = _to_vals(ranks_a)
    vb = _to_vals(ranks_b)
    diff = vb - va
    obs_delta = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    # Bootstrap 95% CI of (B - A)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

    # Two-sided paired permutation (sign-flip) test
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_deltas = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_deltas) >= abs(obs_delta)) + 1) / (n_boot + 1))

    return {
        "metric": metric,
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "delta": obs_delta,
        "ci95": [float(ci_lo), float(ci_hi)],
        "p_value": p_val,
        "wins_b": int(np.sum(diff > 1e-12)),
        "wins_a": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
    }


def format_summary_row(name: str, summary: Dict, latency_ms: Optional[float] = None) -> str:
    lat = f"{latency_ms:6.1f} ms" if latency_ms is not None else "    n/a  "
    return (
        f"| {name:<36s} | {summary['R@1']*100:5.1f}% | {summary['R@5']*100:5.1f}% | "
        f"{summary['R@10']*100:5.1f}% | {summary['R@20']*100:5.1f}% | {summary['MRR']:.4f} | {lat} |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Compare two EpiBench result JSON files")
    p.add_argument("baseline_json")
    p.add_argument("candidate_json")
    args = p.parse_args()

    a = json.load(open(args.baseline_json))
    b = json.load(open(args.candidate_json))
    ra = a["ranks"]
    rb = b["ranks"]
    for m in ("R@1", "R@5", "R@10", "R@20", "MRR"):
        sig = paired_significance(ra, rb, metric=m)
        print(
            f"{m:4s}: A={sig['mean_a']:.4f}  B={sig['mean_b']:.4f}  "
            f"delta={sig['delta']:+.4f}  95%CI=[{sig['ci95'][0]:+.4f}, {sig['ci95'][1]:+.4f}]  "
            f"p={sig['p_value']:.4g}  (W/L/T={sig['wins_b']}/{sig['wins_a']}/{sig['ties']})"
        )


if __name__ == "__main__":
    main()
