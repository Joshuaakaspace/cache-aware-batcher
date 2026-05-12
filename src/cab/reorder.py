"""Cache-aware reordering entry points."""

from __future__ import annotations

from typing import List, Sequence

from .trie import build_trie, dfs_order


def cache_aware_order(tokenized: Sequence[Sequence[int]]) -> List[int]:
    """Return a permutation of prompt indices that maximizes shared prefixes
    between consecutive prompts under a single-slot prompt cache.
    """
    if len(tokenized) <= 1:
        return list(range(len(tokenized)))
    root = build_trie(tokenized)
    return dfs_order(root)


def apply_order(items: Sequence, order: Sequence[int]) -> list:
    return [items[i] for i in order]
