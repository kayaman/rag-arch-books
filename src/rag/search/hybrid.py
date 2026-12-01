"""Hybrid search: fuse keyword and vector rankings with Reciprocal Rank Fusion.

    RRF(d) = sum over rankers r of  1 / (k + rank_r(d))

RRF uses only ranks, so we never have to reconcile BM25 scores (unbounded)
with cosine similarities (in [-1, 1]). k=60 is the constant from the original
paper (Cormack et al., 2009); it damps the advantage of being #1 vs #2.
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: dict[str, list[int]], k: int = 60) -> list[tuple[int, float, dict[str, int]]]:
    """rankings: ranker name -> list of row ids, best first.

    Returns (row, fused score, {ranker: 1-based rank}) best first.
    """
    fused: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, rows in rankings.items():
        for rank, row in enumerate(rows, start=1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(row, {})[name] = rank
    return [(row, score, ranks[row]) for row, score in sorted(fused.items(), key=lambda kv: -kv[1])]
