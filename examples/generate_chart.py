"""Run the demo and write docs/before_after.png from the resulting numbers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from demo import run as run_demo  # noqa: E402


def main() -> None:
    stats = run_demo()
    out_dir = PROJECT_ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "before_after.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    hit_labels = ["Original order", "Reordered"]
    hits_pct = [stats["baseline_hit_rate"] * 100, stats["optimized_hit_rate"] * 100]
    bars1 = ax1.bar(hit_labels, hits_pct, color=["#9aa0a6", "#1a73e8"], width=0.55)
    ax1.set_ylabel("Cache hit rate (percent of input tokens)")
    ax1.set_title("Prompt cache hit rate")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    for bar, value in zip(bars1, hits_pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.1f}%",
            ha="center",
            fontsize=10,
        )

    cost_labels = ["Original order\n(caching on)", "Reordered\n(caching on)", "No caching\n(reference)"]
    costs = [stats["baseline_cost"], stats["optimized_cost"], stats["no_cache_cost"]]
    bars2 = ax2.bar(cost_labels, costs, color=["#9aa0a6", "#1a73e8", "#cccccc"], width=0.6)
    ax2.set_ylabel("Total cost (normalized token-cost units)")
    ax2.set_title("Total input-token cost")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    for bar, value in zip(bars2, costs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.01,
            f"{value:,.0f}",
            ha="center",
            fontsize=10,
        )

    savings_baseline = stats["savings_vs_baseline"] * 100
    fig.suptitle(
        f"cache-aware-batcher: {savings_baseline:.1f} percent input-cost reduction "
        f"across {stats['n_prompts']} prompts ({stats['total_tokens']:,} tokens)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
