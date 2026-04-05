"""Generate instruction-response pairs from a prepared batch file.

This script reads a batch JSONL file and generates instruction-response pairs
by outputting prompts that can be processed by Claude Code sub-agents.

For actual generation, this is called by the orchestrator (Claude Code) which
launches sub-agents. This script handles the bookkeeping:
- Reading batch files
- Formatting prompts for sub-agents
- Validating and saving results
- Tracking progress

Usage:
    # Show batch info
    uv run python scripts/generate/generate_batch.py --crate leptos --batch 0 --info

    # Output prompts for a range of chunks
    uv run python scripts/generate/generate_batch.py --crate leptos --batch 0 --start 0 --count 5

    # Validate and save results from a file
    uv run python scripts/generate/generate_batch.py --crate leptos --validate /tmp/results.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert Rust programmer specializing in the {crate} crate "
    "and modern Rust development patterns."
)

CATEGORY_INSTRUCTIONS = {
    "code_generation": (
        "Create a realistic coding task that requires understanding this code. "
        "Provide a complete, working Rust solution."
    ),
    "code_explanation": (
        "Ask a question about how this code works. "
        "Provide a clear, detailed explanation of the patterns and APIs used."
    ),
    "api_usage": (
        'Ask a practical "How do I..." question about the `{crate}` APIs shown. '
        "Provide a complete working example."
    ),
    "bug_detection": (
        "Create a subtly buggy version of similar code. "
        "Ask to find and fix the bug. Provide the fix with explanation."
    ),
    "test_generation": (
        "Ask to write tests for this type of functionality. "
        "Provide complete test code with `#[test]` functions."
    ),
    "refactoring": (
        "Present a slightly messy version of similar code. "
        "Ask to refactor it. Provide the clean, idiomatic version."
    ),
}


def build_prompt(item: dict, crate_name: str) -> str:
    """Build a sub-agent prompt for a single chunk."""
    category = item["_category"]
    cat_instruction = CATEGORY_INSTRUCTIONS[category].format(crate=crate_name)

    return f"""You are an expert Rust programmer with deep knowledge of the `{crate_name}` crate. Generate a single high-quality instruction-response pair from this code chunk.

**Task category**: {category}

**Code chunk** (from `{item['source_file']}`):
```rust
{item['code']}
```

**Category instructions**:
- **{category}**: {cat_instruction}

**Requirements**:
- All Rust code MUST be syntactically valid and use current `{crate_name}` APIs
- Include necessary `use` statements and imports
- Code must be idiomatic Rust (proper error handling, ownership, lifetimes)
- Do NOT hallucinate APIs that don't exist
- Keep explanations technically precise

**Output format**: Return ONLY valid JSON, no markdown fences, no extra text:
{{"messages": [{{"role": "system", "content": "{SYSTEM_PROMPT.format(crate=crate_name)}"}}, {{"role": "user", "content": "<the instruction/question>"}}, {{"role": "assistant", "content": "<the response/solution>"}}], "category": "{category}", "crate": "{crate_name}", "source": {{"type": "{item['type']}", "name": "{item.get('name', '')}", "source_file": "{item['source_file']}"}}}}"""


def load_batch(crate_name: str, batch_num: int, base_dir: Path) -> list[dict]:
    """Load a batch file."""
    batch_file = (
        base_dir / "datasets" / crate_name / "raw" / "batches" / f"batch_{batch_num:03d}.jsonl"
    )
    if not batch_file.exists():
        print(f"Batch file not found: {batch_file}")
        return []
    with open(batch_file) as f:
        return [json.loads(line) for line in f]


def validate_pair(pair: dict) -> tuple[bool, str]:
    """Validate a single instruction-response pair."""
    if not isinstance(pair, dict):
        return False, "Not a dict"
    if "messages" not in pair:
        return False, "Missing 'messages'"
    msgs = pair["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, f"Messages should be list with >=2 items, got {type(msgs).__name__}"
    roles = [m.get("role") for m in msgs]
    if "user" not in roles or "assistant" not in roles:
        return False, f"Missing required roles, got {roles}"
    for m in msgs:
        if not m.get("content", "").strip():
            return False, f"Empty content for role {m.get('role')}"
    if "category" not in pair:
        return False, "Missing 'category'"
    if "crate" not in pair:
        return False, "Missing 'crate'"
    return True, "OK"


def validate_results(results_file: Path, output_file: Path) -> None:
    """Validate results and append valid ones to the output file."""
    valid = 0
    invalid = 0
    with open(results_file) as f:
        lines = f.readlines()

    valid_pairs = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            pair = json.loads(line)
            ok, reason = validate_pair(pair)
            if ok:
                valid_pairs.append(pair)
                valid += 1
            else:
                print(f"  Line {i}: INVALID - {reason}")
                invalid += 1
        except json.JSONDecodeError as e:
            print(f"  Line {i}: JSON ERROR - {e}")
            invalid += 1

    # Append to output
    with open(output_file, "a") as f:
        for pair in valid_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"Validation: {valid} valid, {invalid} invalid")
    print(f"Appended {valid} pairs to {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crate", required=True, choices=["leptos", "axum", "rig"])
    parser.add_argument("--batch", type=int)
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--base-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent.parent)
    args = parser.parse_args()

    if args.validate:
        output = args.base_dir / "datasets" / args.crate / "processed" / "train.jsonl"
        validate_results(args.validate, output)
        return

    if args.batch is None:
        parser.error("--batch is required unless --validate is used")

    items = load_batch(args.crate, args.batch, args.base_dir)
    if not items:
        return

    if args.info:
        cats = {}
        for item in items:
            cats[item["_category"]] = cats.get(item["_category"], 0) + 1
        print(f"Batch {args.batch}: {len(items)} chunks")
        print(f"Categories: {dict(sorted(cats.items(), key=lambda x: -x[1]))}")
        return

    # Output prompts for the specified range
    subset = items[args.start : args.start + args.count]
    for i, item in enumerate(subset):
        idx = args.start + i
        print(f"=== CHUNK {idx} | {item['_category']} | {item['type']} | "
              f"{item.get('name', '(unnamed)')} | {item['source_file']} ===")
        print(build_prompt(item, args.crate))
        print("=== END ===\n")


if __name__ == "__main__":
    main()
