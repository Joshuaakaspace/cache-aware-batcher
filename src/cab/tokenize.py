"""Token encoding wrapper.

Uses tiktoken cl100k_base as a proxy tokenizer. Anthropic models use a different
BPE, but for counting and ordering decisions the proportional token boundaries
are close enough to drive the same reorder. Swap in the Anthropic tokenizer
when running cost projections against a specific model.
"""

from __future__ import annotations

from typing import Sequence

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def tokenize_prompt(prompt: str) -> list[int]:
    return _ENC.encode(prompt)


def tokenize_many(prompts: Sequence[str]) -> list[list[int]]:
    return [tokenize_prompt(p) for p in prompts]
