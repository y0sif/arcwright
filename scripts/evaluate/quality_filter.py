"""Quality filtering and deduplication for training datasets.

Performs:
1. Content quality filtering (length, Rust keywords, category-specific checks)
2. Exact deduplication (hash-based)
3. Near deduplication (Jaccard similarity on user messages)

Saves validated datasets and per-crate reports.

Usage:
    uv run python scripts/evaluate/quality_filter.py
    uv run python scripts/evaluate/quality_filter.py --crate leptos
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

RUST_KEYWORDS = {
    "fn",
    "struct",
    "impl",
    "use",
    "pub",
    "let",
    "mut",
    "async",
    "await",
    "enum",
    "trait",
    "mod",
    "match",
    "self",
    "Self",
    "where",
    "type",
    "const",
    "static",
    "unsafe",
    "move",
    "ref",
    "dyn",
    "crate",
    "super",
    "extern",
    "return",
    "if let",
    "while let",
}

# Categories exempt from Rust keyword requirement (prose-heavy)
KEYWORD_EXEMPT_CATEGORIES = {"code_explanation"}


def get_user_content(entry: dict) -> str:
    for msg in entry["messages"]:
        if msg["role"] == "user":
            return msg["content"]
    return ""


def get_assistant_content(entry: dict) -> str:
    for msg in entry["messages"]:
        if msg["role"] == "assistant":
            return msg["content"]
    return ""


def tokenize(text: str) -> set[str]:
    """Simple whitespace + punctuation tokenizer for Jaccard similarity."""
    return set(text.lower().split())


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def quality_filter(entries: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Apply quality filters. Returns (kept_entries, filter_reasons_counts)."""
    reasons: dict[str, int] = {
        "assistant_too_short": 0,
        "user_too_short": 0,
        "no_rust_keywords": 0,
        "bug_detection_no_bug_fix": 0,
        "test_generation_no_assert": 0,
    }
    kept = []

    for entry in entries:
        user = get_user_content(entry)
        assistant = get_assistant_content(entry)
        category = entry.get("category", "")

        # Check assistant response length
        if len(assistant) < 200:
            reasons["assistant_too_short"] += 1
            continue

        # Check user question length
        if len(user) < 50:
            reasons["user_too_short"] += 1
            continue

        # Check for Rust keywords (unless exempt category)
        if category not in KEYWORD_EXEMPT_CATEGORIES:
            assistant_lower = assistant.lower()
            has_keyword = any(kw in assistant_lower for kw in RUST_KEYWORDS)
            if not has_keyword:
                reasons["no_rust_keywords"] += 1
                continue

        # Category-specific checks
        if category == "bug_detection":
            assistant_lower = assistant.lower()
            if "bug" not in assistant_lower and "fix" not in assistant_lower:
                reasons["bug_detection_no_bug_fix"] += 1
                continue

        if category == "test_generation" and "assert" not in assistant.lower():
            reasons["test_generation_no_assert"] += 1
            continue

        kept.append(entry)

    return kept, reasons


def exact_dedup(entries: list[dict]) -> tuple[list[dict], int]:
    """Remove entries with identical user messages. Returns (deduped, count_removed)."""
    seen: set[str] = set()
    kept = []
    removed = 0

    for entry in entries:
        user = get_user_content(entry)
        h = hashlib.sha256(user.encode()).hexdigest()
        if h in seen:
            removed += 1
            continue
        seen.add(h)
        kept.append(entry)

    return kept, removed


def near_dedup(entries: list[dict], threshold: float = 0.8) -> tuple[list[dict], int]:
    """Remove near-duplicate user messages via Jaccard similarity.

    For each pair above threshold, remove the one with shorter assistant response.
    Returns (deduped, count_removed).
    """
    n = len(entries)
    # Pre-compute token sets and assistant lengths
    user_tokens = [tokenize(get_user_content(e)) for e in entries]
    assistant_lens = [len(get_assistant_content(e)) for e in entries]

    to_remove: set[int] = set()

    for i in range(n):
        if i in to_remove:
            continue
        for j in range(i + 1, n):
            if j in to_remove:
                continue
            sim = jaccard_similarity(user_tokens[i], user_tokens[j])
            if sim > threshold:
                # Remove the one with shorter assistant response
                if assistant_lens[i] < assistant_lens[j]:
                    to_remove.add(i)
                    break  # i is removed, no need to check more pairs for i
                else:
                    to_remove.add(j)

    kept = [e for idx, e in enumerate(entries) if idx not in to_remove]
    return kept, len(to_remove)


def process_crate(crate: str, datasets_dir: Path) -> dict:
    """Process a single crate's dataset. Returns the report dict."""
    input_path = datasets_dir / crate / "processed" / "train.jsonl"
    output_path = datasets_dir / crate / "processed" / "train_validated.jsonl"
    report_path = datasets_dir / crate / "processed" / "validation_report.json"

    # Load entries
    entries = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    original_count = len(entries)

    # Quality filter
    entries, filter_reasons = quality_filter(entries)
    after_quality = len(entries)

    # Exact dedup
    entries, exact_removed = exact_dedup(entries)

    # Near dedup
    entries, near_removed = near_dedup(entries)
    final_count = len(entries)

    total_quality_filtered = original_count - after_quality
    total_duplicates = exact_removed + near_removed

    # Save filtered dataset
    with open(output_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Build report
    report = {
        "crate": crate,
        "original_count": original_count,
        "quality_filtered": {
            "total": total_quality_filtered,
            **filter_reasons,
        },
        "duplicates_removed": {
            "total": total_duplicates,
            "exact": exact_removed,
            "near": near_removed,
        },
        "final_count": final_count,
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report


def print_summary(reports: list[dict]):
    """Print a summary table of all crate results."""
    print("\n" + "=" * 75)
    print("VALIDATION & DEDUP SUMMARY")
    print("=" * 75)
    header = (
        f"{'Crate':<10} {'Original':>10} {'Quality':>10} {'Dedup':>10} {'Final':>10} {'Kept%':>8}"
    )
    print(header)
    print("-" * 75)

    total_orig = 0
    total_final = 0

    for r in reports:
        orig = r["original_count"]
        qual_removed = r["quality_filtered"]["total"]
        dup_removed = r["duplicates_removed"]["total"]
        final = r["final_count"]
        pct = (final / orig * 100) if orig else 0
        after_qual = orig - qual_removed
        after_dedup = after_qual - dup_removed

        print(
            f"{r['crate']:<10} {orig:>10} {after_qual:>10} {after_dedup:>10}"
            f" {final:>10} {pct:>7.1f}%"
        )
        total_orig += orig
        total_final += final

    print("-" * 75)
    total_pct = (total_final / total_orig * 100) if total_orig else 0
    print(f"{'TOTAL':<10} {total_orig:>10} {'':>10} {'':>10} {total_final:>10} {total_pct:>7.1f}%")
    print("=" * 75)

    # Detail per crate
    for r in reports:
        print(f"\n--- {r['crate']} ---")
        print(f"  Quality filtered ({r['quality_filtered']['total']} total):")
        for reason, count in r["quality_filtered"].items():
            if reason != "total" and count > 0:
                print(f"    {reason}: {count}")
        print(f"  Duplicates removed ({r['duplicates_removed']['total']} total):")
        print(f"    exact: {r['duplicates_removed']['exact']}")
        print(f"    near:  {r['duplicates_removed']['near']}")


def main():
    parser = argparse.ArgumentParser(description="Quality filter and deduplicate datasets")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"])
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    datasets_dir = args.base_dir / "datasets"
    crates = [args.crate] if args.crate else ["leptos", "axum", "rig"]

    reports = []
    for crate in crates:
        input_path = datasets_dir / crate / "processed" / "train.jsonl"
        if not input_path.exists():
            print(f"Skipping {crate}: {input_path} not found")
            continue
        print(f"Processing {crate}...")
        report = process_crate(crate, datasets_dir)
        reports.append(report)

    if reports:
        print_summary(reports)


if __name__ == "__main__":
    main()
