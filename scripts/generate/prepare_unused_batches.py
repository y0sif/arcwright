"""Prepare generation batches from UNUSED chunks only.

Reads existing train.jsonl to identify already-used chunks,
then selects from remaining unused chunks with the same
category quotas and tier-based prioritization.

Usage:
    uv run python scripts/generate/prepare_unused_batches.py --crate axum --target 850
    uv run python scripts/generate/prepare_unused_batches.py --crate rig --target 1300
    uv run python scripts/generate/prepare_unused_batches.py --all
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.generate.prepare_batches import (
    CATEGORY_WEIGHTS,
    assign_categories,
    get_tier,
    select_chunks,
)


def get_used_keys(crate: str, base_dir: Path) -> set[str]:
    """Get source keys from already-generated pairs."""
    train_path = base_dir / "datasets" / crate / "processed" / "train.jsonl"
    used = set()
    if not train_path.exists():
        return used
    with open(train_path) as f:
        for line in f:
            entry = json.loads(line)
            src = entry.get("source", {})
            sf = src.get("source_file") or ""
            nm = src.get("name") or ""
            used.add(f"{sf}:{nm}")
    return used


def get_unused_chunks(crate: str, base_dir: Path) -> list[dict]:
    """Load chunks that haven't been used for generation yet."""
    chunks_path = base_dir / "datasets" / crate / "raw" / "chunks.jsonl"
    used_keys = get_used_keys(crate, base_dir)

    unused = []
    with open(chunks_path) as f:
        for line in f:
            chunk = json.loads(line)
            sf = chunk.get("source_file") or ""
            nm = chunk.get("name") or ""
            key = f"{sf}:{nm}"
            if key not in used_keys:
                unused.append(chunk)

    return unused


def prepare_crate(crate: str, base_dir: Path, target: int, batch_size: int) -> None:
    """Prepare batches from unused chunks for a single crate."""
    unused = get_unused_chunks(crate, base_dir)

    print(f"\n{'=' * 60}")
    print(f"Preparing UNUSED batches for {crate}")
    print(f"{'=' * 60}")
    print(f"Unused chunks available: {len(unused)}")

    if not unused:
        print("No unused chunks! All chunks have been processed.")
        return

    # Tier distribution of unused chunks
    tier_counts = {1: 0, 2: 0, 3: 0}
    for c in unused:
        tier_counts[get_tier(c["source_file"])] += 1
    print(f"Tier distribution: T1={tier_counts[1]}, T2={tier_counts[2]}, T3={tier_counts[3]}")

    # Select up to target. If target >= available, use all chunks (skip weighted sampling)
    actual_target = min(target, len(unused))
    if actual_target >= len(unused):
        selected = unused
    else:
        selected = select_chunks(unused, actual_target)
    print(f"Selected {len(selected)} chunks (target: {target})")

    # Assign categories and batch
    batches = assign_categories(selected, batch_size)
    print(f"Created {len(batches)} batches (batch_size={batch_size})")

    # Category distribution
    cat_totals: dict[str, int] = {}
    for batch in batches:
        for item in batch:
            cat = item["_category"]
            cat_totals[cat] = cat_totals.get(cat, 0) + 1
    print("\nCategory distribution:")
    for cat, count in sorted(cat_totals.items(), key=lambda x: -x[1]):
        pct = count / len(selected) * 100
        print(f"  {cat}: {count} ({pct:.1f}%) [target: {CATEGORY_WEIGHTS[cat]}%]")

    # Save batches to a separate directory to avoid overwriting originals
    output_dir = base_dir / "datasets" / crate / "raw" / "batches_v2"
    output_dir.mkdir(exist_ok=True)

    for i, batch in enumerate(batches):
        batch_file = output_dir / f"batch_{i:03d}.jsonl"
        with open(batch_file, "w") as f:
            for item in batch:
                f.write(json.dumps(item) + "\n")

    summary = {
        "crate": crate,
        "unused_available": len(unused),
        "total_selected": len(selected),
        "num_batches": len(batches),
        "batch_size": batch_size,
        "category_distribution": cat_totals,
    }
    summary_file = output_dir / "summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBatches saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare batches from unused chunks")
    parser.add_argument("--crate", choices=["axum", "rig"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--target", type=int, default=0, help="Target chunks (0 = use all unused)")
    parser.add_argument("--batch-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()
    random.seed(args.seed)

    # Default targets: generate enough to reach ~1,500 validated pairs
    # ~45% loss from quality filter + dedup, so generate ~1.8x what we need
    default_targets = {"axum": 843, "rig": 1300}

    if args.all:
        for crate in ["axum", "rig"]:
            t = args.target if args.target > 0 else default_targets[crate]
            prepare_crate(crate, args.base_dir, t, args.batch_size)
    elif args.crate:
        t = args.target if args.target > 0 else default_targets[args.crate]
        prepare_crate(args.crate, args.base_dir, t, args.batch_size)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
