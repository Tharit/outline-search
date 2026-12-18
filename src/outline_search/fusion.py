"""Reciprocal rank fusion."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

RRF_K = 60


def reciprocal_rank_fusion[T: Hashable](
    rankings: Sequence[Sequence[T]], k: int = RRF_K
) -> list[tuple[T, float]]:
    """Fuse several best-first rankings into one.

    score(item) = sum over rankings of 1 / (k + rank), rank starting at 1. Items missing from a
    ranking contribute nothing for it. Ties are broken by the best single rank, then by first
    appearance, so the result is deterministic.
    """
    scores: dict[T, float] = {}
    best_rank: dict[T, int] = {}
    first_seen: dict[T, int] = {}
    order = 0
    for ranking in rankings:
        seen_here: set[T] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen_here:  # duplicates within one ranking count once (best rank)
                continue
            seen_here.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(
        scores.items(),
        key=lambda kv: (-kv[1], best_rank[kv[0]], first_seen[kv[0]]),
    )
