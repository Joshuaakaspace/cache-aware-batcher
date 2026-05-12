"""Token-prefix trie used to discover and exploit shared prompt prefixes.

Every prompt is inserted as a path from root to a leaf node, indexed by token id.
DFS over the trie emits prompts in an order where any two prompts that share a
deep prefix sit close together, which is exactly the property a downstream
prompt cache needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass
class TrieNode:
    children: Dict[int, "TrieNode"] = field(default_factory=dict)
    leaves: List[int] = field(default_factory=list)
    subtree_size: int = 0


def build_trie(tokenized: Sequence[Sequence[int]]) -> TrieNode:
    root = TrieNode()
    for prompt_id, tokens in enumerate(tokenized):
        node = root
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                child = TrieNode()
                node.children[token] = child
            node = child
        node.leaves.append(prompt_id)
    _compute_subtree_sizes(root)
    return root


def _compute_subtree_sizes(node: TrieNode) -> int:
    total = len(node.leaves)
    for child in node.children.values():
        total += _compute_subtree_sizes(child)
    node.subtree_size = total
    return total


def dfs_order(root: TrieNode) -> List[int]:
    """Iterative DFS that visits larger subtrees first.

    Visiting larger subtrees first keeps long shared prefixes adjacent in the
    output, which maximizes consecutive cache hits.
    """
    out: List[int] = []
    stack: List[TrieNode] = [root]
    while stack:
        node = stack.pop()
        out.extend(node.leaves)
        children = sorted(node.children.values(), key=lambda c: c.subtree_size)
        stack.extend(children)
    return out
