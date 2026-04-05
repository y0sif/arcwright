"""Prepare generation batches with category quotas and user-facing code prioritization.

Selects chunks biased toward user-facing code (examples, public APIs, components)
and assigns categories with hard quotas matching the target distribution.

Usage:
    uv run python scripts/generate/prepare_batches.py --crate leptos --total 3000 --batch-size 120
    uv run python scripts/generate/prepare_batches.py --all --total 3000 --batch-size 120
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# Category distribution targets (must sum to 100)
CATEGORY_WEIGHTS = {
    "code_generation": 35,
    "code_explanation": 18,
    "api_usage": 15,
    "bug_detection": 12,
    "test_generation": 10,
    "refactoring": 10,
}

# Chunk source priority tiers
# Tier 1 (high): User-facing code, examples, public APIs — 3x weight
# Tier 2 (medium): Router, stores, server functions — 2x weight
# Tier 3 (low): Deep internals — 1x weight
TIER1_PATTERNS = [
    "examples/",
    "leptos/src/",
    "projects/",
]
TIER2_PATTERNS = [
    "router/src/",
    "reactive_stores/src/",
    "server_fn/",
    "leptos_macro/",
    "leptos_dom/",
    "axum/src/",
    "axum-core/",
    "axum-extra/",
    "rig-core/src/",
]
# Everything else is tier 3


def get_tier(source_file: str) -> int:
    """Return priority tier (1=high, 2=medium, 3=low) for a source file."""
    for pattern in TIER1_PATTERNS:
        if pattern in source_file:
            return 1
    for pattern in TIER2_PATTERNS:
        if pattern in source_file:
            return 2
    return 3


def select_chunks(chunks: list[dict], total: int) -> list[dict]:
    """Select chunks with bias toward user-facing code."""
    # Assign weights based on tier
    tier_weights = {1: 3.0, 2: 2.0, 3: 1.0}
    weighted = [(c, tier_weights[get_tier(c["source_file"])]) for c in chunks]

    # Also boost chunks with more lines (more substance) but cap it
    for i, (c, w) in enumerate(weighted):
        line_boost = min(c["lines"] / 20.0, 2.0)  # Boost up to 2x for longer chunks
        weighted[i] = (c, w * max(line_boost, 0.5))

    # Weighted random sampling without replacement
    selected = []
    pool = list(weighted)
    random.shuffle(pool)

    while len(selected) < min(total, len(pool)):
        total_weight = sum(w for _, w in pool)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for idx, (c, w) in enumerate(pool):
            cumulative += w
            if cumulative >= r:
                selected.append(c)
                pool.pop(idx)
                break

    return selected


def assign_categories(chunks: list[dict], batch_size: int) -> list[list[dict]]:
    """Split chunks into batches with enforced category quotas per batch."""
    batches = []
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        actual_size = len(batch_chunks)

        # Calculate category counts for this batch
        category_counts = {}
        remaining = actual_size
        for cat, weight in sorted(CATEGORY_WEIGHTS.items(), key=lambda x: -x[1]):
            count = round(actual_size * weight / 100)
            count = min(count, remaining)
            category_counts[cat] = count
            remaining -= count

        # Distribute any remainder
        while remaining > 0:
            for cat in CATEGORY_WEIGHTS:
                if remaining <= 0:
                    break
                category_counts[cat] += 1
                remaining -= 1

        # Build category list and shuffle
        categories = []
        for cat, count in category_counts.items():
            categories.extend([cat] * count)
        random.shuffle(categories)

        # Assign categories to chunks
        batch = []
        for chunk, category in zip(batch_chunks, categories[: len(batch_chunks)]):
            batch.append({**chunk, "_category": category})
        batches.append(batch)

    return batches


def prepare_crate(crate_name: str, base_dir: Path, total: int, batch_size: int) -> None:
    """Prepare batches for a single crate."""
    chunks_path = base_dir / "datasets" / crate_name / "raw" / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"No chunks found for {crate_name}. Run chunking first.")
        return

    with open(chunks_path) as f:
        all_chunks = [json.loads(line) for line in f]

    print(f"\n{'='*60}")
    print(f"Preparing batches for {crate_name}")
    print(f"{'='*60}")
    print(f"Total chunks available: {len(all_chunks)}")

    # Tier distribution
    tier_counts = {1: 0, 2: 0, 3: 0}
    for c in all_chunks:
        tier_counts[get_tier(c["source_file"])] += 1
    print(f"Tier distribution: T1(user-facing)={tier_counts[1]}, "
          f"T2(medium)={tier_counts[2]}, T3(internals)={tier_counts[3]}")

    # Select chunks
    actual_total = min(total, len(all_chunks))
    selected = select_chunks(all_chunks, actual_total)
    print(f"Selected {len(selected)} chunks (target: {total})")

    # Show selection tier distribution
    sel_tiers = {1: 0, 2: 0, 3: 0}
    for c in selected:
        sel_tiers[get_tier(c["source_file"])] += 1
    print(f"Selected tier distribution: T1={sel_tiers[1]}, T2={sel_tiers[2]}, T3={sel_tiers[3]}")

    # Assign categories and batch
    batches = assign_categories(selected, batch_size)
    print(f"Created {len(batches)} batches (batch_size={batch_size})")

    # Show category distribution across all batches
    cat_totals = {}
    for batch in batches:
        for item in batch:
            cat = item["_category"]
            cat_totals[cat] = cat_totals.get(cat, 0) + 1
    print(f"\nCategory distribution:")
    for cat, count in sorted(cat_totals.items(), key=lambda x: -x[1]):
        pct = count / len(selected) * 100
        print(f"  {cat}: {count} ({pct:.1f}%) [target: {CATEGORY_WEIGHTS[cat]}%]")

    # Save batches
    output_dir = base_dir / "datasets" / crate_name / "raw" / "batches"
    output_dir.mkdir(exist_ok=True)

    for i, batch in enumerate(batches):
        batch_file = output_dir / f"batch_{i:03d}.jsonl"
        with open(batch_file, "w") as f:
            for item in batch:
                f.write(json.dumps(item) + "\n")

    # Save summary
    summary = {
        "crate": crate_name,
        "total_available": len(all_chunks),
        "total_selected": len(selected),
        "num_batches": len(batches),
        "batch_size": batch_size,
        "tier_distribution": sel_tiers,
        "category_distribution": cat_totals,
    }
    summary_file = output_dir / "summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBatches saved to {output_dir}")
    print(f"Summary saved to {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Prepare generation batches")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--total", type=int, default=3000,
                        help="Target number of pairs per crate")
    parser.add_argument("--batch-size", type=int, default=120,
                        help="Chunks per batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent)
    args = parser.parse_args()

    random.seed(args.seed)

    if args.all:
        for crate_name in ["leptos", "axum", "rig"]:
            prepare_crate(crate_name, args.base_dir, args.total, args.batch_size)
    elif args.crate:
        prepare_crate(args.crate, args.base_dir, args.total, args.batch_size)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
