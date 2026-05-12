"""Command-line entry point.

Reads a JSONL file of prompts (one object per line with a `prompt` string field),
emits a reordered JSONL file, and optionally prints a cost report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List

from .pricing import (
    cache_hit_rate,
    cost_no_cache,
    cost_with_single_slot_cache,
)
from .reorder import cache_aware_order
from .tokenize import tokenize_many


def _read_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cab",
        description="Reorder a batch of LLM prompts to maximize prompt-cache hit rate.",
    )
    parser.add_argument("input", type=Path, help="JSONL file, one record per line with a 'prompt' field")
    parser.add_argument("--output", "-o", type=Path, help="Where to write the reordered JSONL")
    parser.add_argument("--report", action="store_true", help="Print baseline vs optimized cost report")
    args = parser.parse_args(argv)

    records = _read_jsonl(args.input)
    if not records:
        print("input file is empty", file=sys.stderr)
        return 1

    texts = [r["prompt"] for r in records]
    tokenized = tokenize_many(texts)
    order = cache_aware_order(tokenized)
    reordered_records = [records[i] for i in order]
    reordered_tokens = [tokenized[i] for i in order]

    if args.output:
        _write_jsonl(args.output, reordered_records)

    if args.report:
        baseline_cost = cost_with_single_slot_cache(tokenized)
        optimized_cost = cost_with_single_slot_cache(reordered_tokens)
        no_cache = cost_no_cache(tokenized)
        baseline_hit = cache_hit_rate(tokenized) * 100
        optimized_hit = cache_hit_rate(reordered_tokens) * 100
        total_tokens = sum(len(t) for t in tokenized)
        savings = (1 - optimized_cost / baseline_cost) * 100 if baseline_cost else 0.0
        print(f"prompts            : {len(records)}")
        print(f"total input tokens : {total_tokens}")
        print(f"baseline hit rate  : {baseline_hit:.1f}%")
        print(f"optimized hit rate : {optimized_hit:.1f}%")
        print(f"baseline cost      : {baseline_cost:.1f}")
        print(f"optimized cost     : {optimized_cost:.1f}")
        print(f"no-cache cost      : {no_cache:.1f}")
        print(f"savings vs baseline: {savings:.1f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
