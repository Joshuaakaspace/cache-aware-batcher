---
title: Reordering LLM prompt batches to cut input-token cost by half
subtitle: A token-prefix trie, a depth-first walk, and a 58 percent drop in cost on a synthetic 200-prompt benchmark
tags:
  - python
  - llm
  - inference
  - prompt-caching
  - developer-tools
---

Prompt caching is one of the most under-used cost levers in the current generation of LLM APIs. The pricing math is straightforward. A cache read costs roughly one tenth of a regular input token. A cache write costs slightly more than regular input. If you can keep your batches structured so that the long, stable portions of each prompt land in cache and get reused, the input-token bill drops by an order of magnitude on the cached fraction.

The standard advice is correct but incomplete: put your stable content first, put a cache marker at the right boundary, and stop putting volatile timestamps in the system prompt. We followed all of that and still found we were paying more than we should have been. The reason turned out to be ordering, not structure.

The cache backing most providers has a short retention window, and within that window it does not hold an unbounded number of entries. In sequential agent workflows and many batch evaluation runs the effective state is closer to a single-slot cache: the most recently sent prompt is what you can plausibly hit. That means two well-structured prompts that share a 1,000 token prefix only collapse into a cheap cache read if you send them back to back. Interleave them with anything else and the second one has to write its prefix to cache all over again.

Most batches are populated in whatever order the data showed up. Real workloads do not naturally produce a sensible order for caching.

We wrote a small tool, `cache-aware-batcher`, that fixes the order. It takes a batch of prompts and returns a permutation that puts prompts with long shared prefixes next to each other. The algorithm is short: tokenize every prompt, insert each one as a path in a trie keyed by token id, and walk the trie depth first, visiting the larger subtree before the smaller one. The traversal order is what comes out the other side.

```python
from cab import tokenize_prompt, cache_aware_order, cost_with_single_slot_cache

tokenized = [tokenize_prompt(p) for p in prompts]
order = cache_aware_order(tokenized)
reordered_tokens = [tokenized[i] for i in order]
print(cost_with_single_slot_cache(reordered_tokens))
```

That is the entire integration. The trie does the work, and the cost model in `pricing.py` reports the difference.

We ran it on a synthetic benchmark that mirrors a customer-support agent workload: 50 conversations, four turns each, with a long shared system prompt and a per-conversation policy snippet. The 200 resulting prompts were shuffled to simulate prompts arriving out of order, the way they usually do. Numbers are normalized cost units against the base input rate (cache read at 0.1x, cache write at 1.25x, regular input at 1.0x).

Original shuffled order, caching enabled, 75.9 percent of input tokens hit cache, total cost 44,949.

Reordered, caching enabled, 95.2 percent of input tokens hit cache, total cost 18,536.

For reference, no caching at all costs 119,071 on the same batch.

The reorder lifted the hit rate by 19.3 points and cut total input-token cost by 58.8 percent against the already cached baseline. Against the no-caching baseline the savings are 84.4 percent. The full chart and a complete run report live on the repo: https://github.com/Joshuaakaspace/cache-aware-batcher.

The surprising part for us was how much room the shuffled-but-cached baseline already had on the table. We expected the gap between caching off and caching on to be the big one, with cache-aware ordering as a marginal refinement. It is the other way around for this workload. The bulk of the savings live in the ordering, not in the act of enabling caching. We suspect this generalizes to any batch with a moderate amount of repeated structure: RAG with a small document pool, prompt evaluations over a single system message, multi-turn replay over recorded conversations.

The cost model is conservative by design. It assumes a single-slot cache, where only the most recently sent prompt is reachable. Real cache backends retain more than one entry within their retention window. With a larger effective cache the absolute savings shrink because some accidental hits happen even in the shuffled order. The direction stays the same: ordering by shared prefix never makes the hit rate worse, and on workloads with deep shared structure the gap remains large.

To try it on your own batch:

```
git clone https://github.com/Joshuaakaspace/cache-aware-batcher.git
cd cache-aware-batcher
pip install -r requirements.txt
python examples/demo.py
python examples/generate_chart.py
```

The CLI takes a JSONL file with one `prompt` field per line and writes a reordered JSONL plus a cost report.

What is next. The trie-DFS heuristic is fast and close to optimal for the single-slot model. For multi-slot caches the right algorithm is different: you want to schedule cache evictions, not just reorder, and the problem starts looking like a graph-coloring or interval-scheduling variant. We are also curious whether the reorder applied at the conversation level rather than the request level changes the answer on real agent traces, where intra-conversation prefix overlap is high but inter-conversation overlap is mostly the system prompt. If anyone has a real production batch they would be willing to share anonymized token-length sketches of, we would love to run the analysis.
