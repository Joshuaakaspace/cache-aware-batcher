"""Cost model for prompt caching.

Multipliers follow Anthropic prompt caching pricing relative to the base
input-token rate:

    cache read    : 0.10x
    regular input : 1.00x
    cache write   : 1.25x

The single-slot model assumes the cache retains only the most recently sent
prompt. This is the conservative assumption that makes ordering critical and
matches sequential agent workflows where each request evicts its predecessor.
"""

from __future__ import annotations

from typing import Sequence

CACHE_READ_MULT = 0.10
CACHE_WRITE_MULT = 1.25
REGULAR_MULT = 1.00


def lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def cost_with_single_slot_cache(prompts: Sequence[Sequence[int]]) -> float:
    """Total normalized cost when prompts are sent in the given order through a
    single-slot prompt cache.
    """
    total = 0.0
    prev: Sequence[int] | None = None
    for tokens in prompts:
        hit = 0 if prev is None else lcp_len(tokens, prev)
        miss = len(tokens) - hit
        total += CACHE_READ_MULT * hit + CACHE_WRITE_MULT * miss
        prev = tokens
    return total


def cost_no_cache(prompts: Sequence[Sequence[int]]) -> float:
    return REGULAR_MULT * sum(len(p) for p in prompts)


def cache_hit_rate(prompts: Sequence[Sequence[int]]) -> float:
    total_tokens = sum(len(p) for p in prompts)
    if total_tokens == 0:
        return 0.0
    hits = 0
    prev: Sequence[int] | None = None
    for tokens in prompts:
        if prev is not None:
            hits += lcp_len(tokens, prev)
        prev = tokens
    return hits / total_tokens
