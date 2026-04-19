"""Download and merge Strandset-Rust-v1 general Rust data.

Downloads the Fortytwo-Network/Strandset-Rust-v1 dataset from HuggingFace,
filters to relevant task categories, converts to ChatML format, and samples
a configurable subset for training mix.

Usage:
    # Download, filter, convert, and sample 2000 entries
    uv run python scripts/collect/merge_strandset.py --sample 2000

    # Just show stats without downloading
    uv run python scripts/collect/merge_strandset.py --info

    # Custom category filter
    uv run python scripts/collect/merge_strandset.py --categories code_generation,api_usage
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATASET_ID = "Fortytwo-Network/Strandset-Rust-v1"

# Categories to keep (most relevant to our training goals)
DEFAULT_CATEGORIES = {
    "code_generation",
    "code_explanation",
    "api_usage_prediction",
    "test_generation",
    "code_completion",
    "code_refactoring",
    "bug_detection",
    "code_review",
}

SYSTEM_PROMPT = (
    "You are an expert Rust programmer with deep knowledge of the Rust ecosystem "
    "and modern Rust development patterns."
)


def download_dataset(cache_dir: Path | None = None) -> list[dict]:
    """Download Strandset-Rust-v1 from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: `datasets` package required. Install with: uv add datasets")
        print("  Or: uv pip install datasets")
        return []

    print(f"Downloading {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, split="train", cache_dir=str(cache_dir) if cache_dir else None)
    return [dict(row) for row in ds]


def filter_categories(entries: list[dict], allowed: set[str]) -> list[dict]:
    """Filter entries to only allowed task categories."""
    return [e for e in entries if e.get("task_category", "") in allowed]


def _parse_json_field(raw: str) -> dict:
    """Parse a JSON-like string field from the dataset."""
    import ast

    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"text": raw}


def _format_input(category: str, data: dict) -> str:
    """Convert structured input data to a natural language prompt."""
    if category == "code_generation":
        title = data.get("title", "")
        desc = data.get("description", "")
        sig = data.get("function_signature", "")
        prompt = f"{title}\n\n{desc}"
        if sig:
            prompt += f"\n\nFunction signature:\n```rust\n{sig}\n```"
        return prompt.strip()

    if category == "code_explanation":
        code = data.get("code", "")
        return f"Explain what this Rust code does:\n\n```rust\n{code}\n```"

    if category == "bug_detection":
        code = data.get("buggy_code", "")
        ctx = data.get("code_context", "")
        prompt = f"Find and fix the bug in this Rust code:\n\n```rust\n{code}\n```"
        if ctx:
            prompt += f"\n\nContext:\n```rust\n{ctx}\n```"
        return prompt

    if category == "code_completion":
        prefix = data.get("prefix", "")
        suffix = data.get("suffix", "")
        return f"Complete the missing Rust code between the prefix and suffix:\n\nPrefix: `{prefix}`\nSuffix: `{suffix}`"

    if category == "code_refactoring":
        code = data.get("code_before", "")
        return f"Refactor this Rust code to improve its quality:\n\n```rust\n{code}\n```"

    if category == "code_review":
        code = data.get("code_before", "")
        return f"Review this Rust code and suggest improvements:\n\n```rust\n{code}\n```"

    if category == "test_generation":
        code = data.get("code_to_test", "")
        ctx = data.get("test_context", "")
        prompt = f"Write tests for this Rust code:\n\n```rust\n{code}\n```"
        if ctx:
            prompt += f"\n\nTest context:\n```rust\n{ctx}\n```"
        return prompt

    if category == "api_usage_prediction":
        code = data.get("code", "")
        return f"What API call should come next in this Rust code?\n\n```rust\n{code}\n```"

    # Fallback
    return data.get("text", str(data))


def _format_output(category: str, data: dict) -> str:
    """Convert structured output data to a natural language response."""
    if category == "code_generation":
        code = data.get("code", "")
        return f"```rust\n{code}\n```"

    if category == "code_explanation":
        return data.get("explanation", "")

    if category == "bug_detection":
        desc = data.get("bug_description", "")
        fixed = data.get("fixed_code", "")
        return f"{desc}\n\nFixed code:\n```rust\n{fixed}\n```"

    if category == "code_completion":
        return f"```rust\n{data.get('completion', '')}\n```"

    if category == "code_refactoring":
        rationale = data.get("rationale", "")
        code = data.get("code_after", "")
        return f"{rationale}\n\n```rust\n{code}\n```"

    if category == "code_review":
        comment = data.get("review_comment", "")
        code = data.get("code_after", "")
        return f"{comment}\n\nImproved code:\n```rust\n{code}\n```"

    if category == "test_generation":
        return f"```rust\n{data.get('test_cases', '')}\n```"

    if category == "api_usage_prediction":
        return f"```rust\n{data.get('next_api_call', '')}\n```"

    return data.get("text", str(data))


def convert_to_chatml(entry: dict) -> dict | None:
    """Convert a Strandset entry to ChatML format.

    Returns None if the entry can't be converted properly.
    """
    crate_name = entry.get("crate_name", "unknown")
    task_category = entry.get("task_category", "unknown")

    input_data = _parse_json_field(entry.get("input_data", "{}"))
    output_data = _parse_json_field(entry.get("output_data", "{}"))

    user_content = _format_input(task_category, input_data)
    assistant_content = _format_output(task_category, output_data)

    # Skip entries with very short content
    if len(user_content) < 20 or len(assistant_content) < 50:
        return None

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "category": task_category,
        "crate": crate_name,
        "source": {"type": "strandset", "dataset": DATASET_ID},
    }


def sample_stratified(entries: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Sample n entries stratified by task category."""
    rng = random.Random(seed)

    by_category: dict[str, list[dict]] = {}
    for entry in entries:
        cat = entry.get("task_category", "unknown")
        by_category.setdefault(cat, []).append(entry)

    # Calculate per-category sample size (proportional)
    total = len(entries)
    sampled = []
    for _cat, cat_entries in by_category.items():
        proportion = len(cat_entries) / total
        cat_n = max(1, round(n * proportion))
        cat_n = min(cat_n, len(cat_entries))
        sampled.extend(rng.sample(cat_entries, cat_n))

    # Trim to exact n if over
    if len(sampled) > n:
        sampled = rng.sample(sampled, n)

    rng.shuffle(sampled)
    return sampled


def show_info(entries: list[dict]) -> None:
    """Print dataset statistics."""
    print(f"\nTotal entries: {len(entries)}")

    cats: dict[str, int] = {}
    crates: dict[str, int] = {}
    for e in entries:
        cat = e.get("task_category", "unknown")
        cats[cat] = cats.get(cat, 0) + 1
        crate = e.get("crate_name", "unknown")
        crates[crate] = crates.get(crate, 0) + 1

    print(f"\nTask categories ({len(cats)}):")
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")

    print(f"\nTop crates ({min(20, len(crates))} of {len(crates)}):")
    for crate, count in sorted(crates.items(), key=lambda x: -x[1])[:20]:
        print(f"  {crate}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Merge Strandset-Rust-v1 dataset")
    parser.add_argument("--sample", type=int, default=2000, help="Number of entries to sample")
    parser.add_argument("--info", action="store_true", help="Show stats only")
    parser.add_argument(
        "--categories",
        type=str,
        help="Comma-separated category filter (default: relevant categories)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    # Download
    entries = download_dataset()
    if not entries:
        return

    if args.info:
        show_info(entries)
        return

    # Filter categories
    allowed = set(args.categories.split(",")) if args.categories else DEFAULT_CATEGORIES
    filtered = filter_categories(entries, allowed)
    print(f"After category filter: {len(filtered)} / {len(entries)}")

    # Exclude framework crates (we have dedicated data for these)
    excluded_crates = {"axum", "leptos", "leptos_router", "leptos_meta", "rig", "rig-core"}
    filtered = [e for e in filtered if e.get("crate_name", "") not in excluded_crates]
    print(f"After excluding framework crates: {len(filtered)}")

    # Sample
    sampled = sample_stratified(filtered, args.sample, seed=args.seed)
    print(f"Sampled: {len(sampled)} entries")

    # Convert to ChatML (filter out entries that fail conversion)
    converted = [c for e in sampled if (c := convert_to_chatml(e)) is not None]
    print(f"After conversion: {len(converted)} entries")

    # Save
    output_dir = args.base_dir / "datasets" / "general_rust" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "train_strandset.jsonl"

    with open(output_path, "w") as f:
        for entry in converted:
            f.write(json.dumps(entry) + "\n")

    print(f"\nSaved {len(converted)} entries to {output_path}")

    # Show category distribution of output
    cats: dict[str, int] = {}
    for e in converted:
        cat = e.get("category", "unknown")
        cats[cat] = cats.get(cat, 0) + 1
    print("\nOutput category distribution:")
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
