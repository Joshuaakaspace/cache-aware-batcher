# cache-aware-batcher

Reorder a batch of LLM prompts to maximize prompt-cache hit rate.

## Problem

Modern LLM APIs price prompt-cache reads at roughly one tenth of the regular input token price and prompt-cache writes at slightly more than regular input. The cache itself is keyed by exact token-prefix match within a short retention window. In sequential agent workflows and batch evaluation pipelines the cache often holds only the most recently sent prompt, so two prompts with a 1,000 token shared prefix only collapse into a cheap cache read if they are sent back to back. Most batches are populated in arrival order, which throws that property away.

## What this does

Given a batch of prompts, `cache-aware-batcher` produces a permutation of the prompts that pulls prompts with long shared prefixes next to each other. The algorithm is a single pass over a token-prefix trie:

1. Tokenize every prompt.
2. Insert each prompt as a path in a trie keyed by token id.
3. Walk the trie depth-first, visiting larger subtrees first.

The output is an order that minimizes total input-token cost under a single-slot prompt-cache model (cache read 0.1x, regular input 1.0x, cache write 1.25x).

## Why it is interesting

Most prompt-cache discussions focus on prompt structure (put stable content first, put a `cache_control` marker in the right place). That is necessary but not sufficient. Two well-structured prompts that share a prefix still miss cache if you interleave them with unrelated prompts. The ordering problem is tractable: a trie plus DFS gets within a small constant factor of optimal for the single-slot model, and it is fast enough to apply inline before dispatching any batch larger than a handful of calls.

## Architecture

FigJam board: https://www.figma.com/board/nqJW1VTWT0Qyrj7VxGpU66

The diagram shows the path from a JSONL input batch through tokenization, trie construction, DFS reorder, and the pricing model that drives the cost report.

```mermaid
graph LR
  A["JSONL batch"] --> B["Tokenize"]
  B --> C["Build prefix trie"]
  C --> D["DFS, largest subtree first"]
  D --> E["Reordered batch"]
  B --> F["Cost model"]
  E --> F
  F --> G["Report"]
```

## Results

![Before vs After](docs/before_after.png)

Benchmark: 200 prompts drawn from 50 simulated customer-support conversations of 4 turns each, then shuffled to simulate prompts arriving out of order. Total input volume is 119,071 tokens (tiktoken cl100k_base). The metric is the total normalized input-token cost under a single-slot prompt cache, where cache reads cost 0.1x, cache writes cost 1.25x, and regular input costs 1.0x.

| Setting | Cache hit rate | Total cost units |
| --- | --- | --- |
| Original (shuffled) order, caching on | 75.9% | 44,948.9 |
| Reordered, caching on | 95.2% | 18,535.7 |
| No caching at all (reference) | 0% | 119,071.0 |

The reorder lifts the cache hit rate by 19.3 percentage points and cuts the total input-token cost by 58.8 percent versus the baseline order with caching already enabled. Against the no-caching baseline, the savings are 84.4 percent.

## How to run it

Requires Python 3.9 or newer.

```
pip install -r requirements.txt
python examples/demo.py
python examples/generate_chart.py
```

The first command prints the cost report. The second regenerates `docs/before_after.png` from the same numbers.

Run the test suite with:

```
pytest tests -q
```

To use the CLI on your own JSONL file where each line has a `prompt` field:

```
python -m cab.cli your_batch.jsonl --output reordered.jsonl --report
```

Use the library directly:

```python
from cab import tokenize_prompt, cache_aware_order, cost_with_single_slot_cache

prompts = [...]  # list of strings
tokenized = [tokenize_prompt(p) for p in prompts]
order = cache_aware_order(tokenized)
reordered = [prompts[i] for i in order]
print(cost_with_single_slot_cache([tokenized[i] for i in order]))
```

## Example output

```
prompts            : 200
total input tokens : 119071
baseline hit rate  : 75.9%
optimized hit rate : 95.2%
baseline cost      : 44948.9
optimized cost     : 18535.7
no-cache cost      : 119071.0
savings vs baseline: 58.8%
savings vs no-cache: 84.4%
```

## Notes and caveats

The tool uses tiktoken's `cl100k_base` as a proxy tokenizer because it is fast and dependency-light. Anthropic and OpenAI models use different BPE tables, so absolute token counts will differ from a model's billed counts. The proportional cost comparison stays valid because the same proxy is used for both the baseline and the optimized order. Swap in a model-specific tokenizer in `src/cab/tokenize.py` if you need exact numbers.

The cost model assumes a single-slot cache (one previously cached prompt at a time). Real cache backends typically retain more than one entry within a short window. With a larger effective cache the absolute savings shrink, but the direction holds: ordering by shared prefix never makes hit rate worse.
