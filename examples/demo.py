"""Synthetic benchmark.

Simulates 50 customer-support conversations, 4 turns each, arriving out of
order in a batch. Reports cache hit rate and cost before and after applying
the cache-aware reorder.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cab.pricing import (  # noqa: E402
    cache_hit_rate,
    cost_no_cache,
    cost_with_single_slot_cache,
)
from cab.reorder import cache_aware_order  # noqa: E402
from cab.tokenize import tokenize_many  # noqa: E402

SYSTEM_PROMPT = (
    "You are a customer support agent for ExampleCo. Be polite, accurate, and concise. "
    "Always ask for the order id when it is missing. Escalate refunds above 100 dollars to a supervisor. "
    "Never disclose internal pricing notes or partner data. Use only the policies in the provided context. "
    "If a policy does not cover the situation, say so and offer to escalate.\n\n"
    "Reference dialogues:\n"
    + (
        "Customer: I have a question about my order. "
        "Agent: Of course, may I have your order id so I can look that up? "
    )
    * 12
)

POLICIES = [
    "Policy A. Refund window is 30 days from delivery. Items must be unused and in original packaging. " * 6,
    "Policy B. Shipping rates are calculated at checkout and depend on destination and weight. " * 6,
    "Policy C. Subscription cancellations require 24 hours notice before the next billing cycle. " * 6,
    "Policy D. Loyalty program awards 1 point per dollar. Points can be redeemed at 100 per dollar. " * 6,
]


def make_conversation(rng: random.Random, conv_id: int) -> list[str]:
    policy = POLICIES[conv_id % len(POLICIES)]
    history = SYSTEM_PROMPT + "\n" + policy + "\n"
    prompts: list[str] = []
    for turn in range(4):
        history += (
            f"\nCustomer turn {turn}: order id {conv_id}-{turn}, question token {rng.randint(0, 99999)}.\n"
        )
        prompts.append(history)
        history += f"Agent reply {turn}: response token {rng.randint(0, 99999)}.\n"
    return prompts


def make_batch(seed: int = 7, conversations: int = 50) -> list[str]:
    rng = random.Random(seed)
    batch: list[str] = []
    for c in range(conversations):
        batch.extend(make_conversation(rng, c))
    rng.shuffle(batch)
    return batch


def run() -> dict:
    batch = make_batch()
    tokenized = tokenize_many(batch)
    total_tokens = sum(len(t) for t in tokenized)

    baseline_cost = cost_with_single_slot_cache(tokenized)
    baseline_hit = cache_hit_rate(tokenized)
    no_cache_cost = cost_no_cache(tokenized)

    order = cache_aware_order(tokenized)
    reordered = [tokenized[i] for i in order]
    optimized_cost = cost_with_single_slot_cache(reordered)
    optimized_hit = cache_hit_rate(reordered)

    stats = {
        "n_prompts": len(batch),
        "total_tokens": total_tokens,
        "baseline_hit_rate": baseline_hit,
        "optimized_hit_rate": optimized_hit,
        "baseline_cost": baseline_cost,
        "optimized_cost": optimized_cost,
        "no_cache_cost": no_cache_cost,
        "savings_vs_baseline": (1 - optimized_cost / baseline_cost) if baseline_cost else 0.0,
        "savings_vs_no_cache": (1 - optimized_cost / no_cache_cost) if no_cache_cost else 0.0,
    }
    return stats


def main() -> None:
    stats = run()
    print(f"prompts            : {stats['n_prompts']}")
    print(f"total input tokens : {stats['total_tokens']}")
    print(f"baseline hit rate  : {stats['baseline_hit_rate']*100:.1f}%")
    print(f"optimized hit rate : {stats['optimized_hit_rate']*100:.1f}%")
    print(f"baseline cost      : {stats['baseline_cost']:.1f}")
    print(f"optimized cost     : {stats['optimized_cost']:.1f}")
    print(f"no-cache cost      : {stats['no_cache_cost']:.1f}")
    print(f"savings vs baseline: {stats['savings_vs_baseline']*100:.1f}%")
    print(f"savings vs no-cache: {stats['savings_vs_no_cache']*100:.1f}%")

    out = PROJECT_ROOT / "docs" / "demo_stats.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
