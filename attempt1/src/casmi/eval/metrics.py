"""
Retrieval metrics (C12): MRR@K, Recall@K, candidate recall, validity.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np


def mrr_at_k(ranks: Iterable[Optional[int]], k: int = 25) -> float:
    """Mean reciprocal rank; ``None``/out-of-top-k ranks contribute 0."""
    ranks = list(ranks)
    if not ranks:
        return 0.0
    total = 0.0
    for rank in ranks:
        if rank is not None and 1 <= rank <= k:
            total += 1.0 / rank
    return float(total / len(ranks))


def recall_at_k(ranks: Iterable[Optional[int]], k: int = 25) -> float:
    ranks = list(ranks)
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and 1 <= r <= k)
    return float(hits / len(ranks))


def candidate_recall_at_k(
    candidate_lists: Iterable[Sequence[str]],
    gold_keys: Iterable[str],
    k: int,
) -> float:
    """Fraction of queries whose gold key is in the first ``k`` candidates."""
    lists = list(candidate_lists)
    golds = list(gold_keys)
    if len(lists) != len(golds):
        raise ValueError("candidate_lists and gold_keys must have equal length")
    if not lists:
        return 0.0
    hits = 0
    for cands, gold in zip(lists, golds):
        if gold in set(cands[:k]):
            hits += 1
    return float(hits / len(lists))


def gold_rank(
    ordered_keys: Sequence[str], gold_key: str, max_rank: Optional[int] = None
) -> Optional[int]:
    limit = len(ordered_keys) if max_rank is None else min(len(ordered_keys), max_rank)
    for pos in range(limit):
        if ordered_keys[pos] == gold_key:
            return pos + 1
    return None


def coverage_rate(
    candidate_lists: Iterable[Sequence[str]], gold_keys: Iterable[str]
) -> float:
    lists = list(candidate_lists)
    if not lists:
        return 0.0
    return float(sum(1 for c in lists if len(c) > 0) / len(lists))


def summarize_ranks(
    ranks: Sequence[Optional[int]],
    baseline_ranks: Optional[Sequence[Optional[int]]] = None,
    candidate_lists: Optional[Sequence[Sequence[str]]] = None,
    gold_keys: Optional[Sequence[str]] = None,
) -> dict:
    out = {
        "n_molecules": len(ranks),
        "mrr@25": mrr_at_k(ranks, 25),
        "recall@25": recall_at_k(ranks, 25),
    }
    if baseline_ranks is not None:
        out["baseline_mrr@25"] = mrr_at_k(baseline_ranks, 25)
        out["baseline_recall@25"] = recall_at_k(baseline_ranks, 25)
    if candidate_lists is not None and gold_keys is not None:
        out["coverage"] = coverage_rate(candidate_lists, gold_keys)
        for k in (50, 100, 500, 2000):
            out[f"candidate_recall@{k}"] = candidate_recall_at_k(
                candidate_lists, gold_keys, k
            )
    return out


def uniqueness_rate(key_lists: Sequence[Sequence[str]]) -> float:
    if not key_lists:
        return 0.0
    return float(np.mean([len(set(keys)) == len(keys) for keys in key_lists]))


def reciprocal_rank(rank: Optional[int]) -> float:
    """Reciprocal rank for a single hit; ``None`` contributes 0."""
    return 0.0 if rank is None else 1.0 / float(rank)


def unique_ranked_keys(ranked: Sequence) -> list[str]:
    """Order-preserving collapse of duplicate InChIKey14 entries."""
    seen: set[str] = set()
    out: list[str] = []
    for item in ranked:
        key = item.inchikey14
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out
