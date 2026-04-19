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
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert Rust programmer specializing in the {crate} crate "
    "and modern Rust development patterns."
)

CATEGORY_INSTRUCTIONS = {
    "code_generation": (
        "Create a realistic coding task based on this code. "
        "Provide a COMPLETE working Rust solution with all imports."
    ),
    "code_explanation": (
        "Ask how this code works. Explain the specific {crate} APIs, "
        "types, and patterns used. Name exact functions/traits from the VERIFIED list."
    ),
    "api_usage": (
        'Ask a practical "How do I..." question about the {crate} APIs shown. '
        "Provide a complete working example with imports."
    ),
    "bug_detection": (
        "Create a subtly buggy version of similar {crate} code. "
        "The bug must involve a REAL API misuse. Provide the fix."
    ),
    "test_generation": (
        "Write tests for this {crate} functionality using real {crate} types. "
        "Provide complete #[test] functions with real assert! macros — not generic string tests."
    ),
    "refactoring": (
        "Present a messier version of similar {crate} code that uses VERIFIED APIs. "
        "Refactor it — the refactored version MUST differ from the input and use {crate} APIs."
    ),
}

API_REFERENCE_PATH = Path(__file__).parent / "api_reference.md"


def load_api_reference(crate: str) -> tuple[str, str]:
    """Load the API reference and hallucination list for a crate.

    Returns (api_section, hallucination_section).
    """
    text = API_REFERENCE_PATH.read_text()

    # Extract the crate's API section
    crate_title = {"axum": "Axum", "leptos": "Leptos", "rig": "Rig"}[crate]
    api_pattern = rf"## {crate_title}.*?\n(.*?)(?=\n## |\Z)"
    api_match = re.search(api_pattern, text, re.DOTALL)
    api_section = api_match.group(1).strip() if api_match else ""

    # Extract the hallucination list for this crate
    does_not_exist = re.search(r"## DOES NOT EXIST.*?\n(.*)", text, re.DOTALL)
    hallucination_section = ""
    if does_not_exist:
        hall_pattern = rf"### {crate_title}\n(.*?)(?=### |\Z)"
        hall_match = re.search(hall_pattern, does_not_exist.group(1), re.DOTALL)
        if hall_match:
            hallucination_section = hall_match.group(1).strip()

    return api_section, hallucination_section


def build_prompt(item: dict, crate_name: str, api_ref: str, hallucinations: str) -> str:
    """Build a sub-agent prompt for a single chunk."""
    category = item["_category"]
    cat_instruction = CATEGORY_INSTRUCTIONS[category].format(crate=crate_name)
    sys_prompt = SYSTEM_PROMPT.format(crate=crate_name)
    return f"""Generate ONE high-quality {crate_name} training pair INSPIRED BY this code chunk.
Focus on the {crate_name} APIs and patterns shown, not the specific function name.

Category: {category}
{cat_instruction}

Source code ({item["source_file"]}):
```rust
{item["code"]}
```

VERIFIED {crate_name} APIs (only use these):
{api_ref}

DOES NOT EXIST (never use these):
{hallucinations}

Hard rules:
- Response MUST use at least one API from the VERIFIED list above
- If a type/function is not in the VERIFIED list, DO NOT use it
- Response must be COMPLETE working code with all `use` imports
- No placeholders ("// implementation here", todo!(), "/* ... */")
- Must directly answer the USER question — not a loosely related topic
- Response must differ from the input code (don't just echo it back)
- No generic Rust code — every response must teach {crate_name}-specific patterns
- At least 200 characters in the assistant response
- Code MUST compile — include ALL necessary use statements and derives
- Any struct used with .extractor::<T>() MUST derive: #[derive(Debug, serde::Deserialize, schemars::JsonSchema, serde::Serialize)]
- Use EXACT method signatures from the crate — do not change parameter types or add extra arguments
- Code must be COMPLETE — no truncation, no cutting off mid-function

Output ONLY valid JSON (no markdown fences). Format:
{{"messages": [
  {{"role": "system", "content": "{sys_prompt}"}},
  {{"role": "user", "content": "<question>"}},
  {{"role": "assistant", "content": "<answer>"}}
], "category": "{category}", "crate": "{crate_name}",
"source": {{"type": "{item["type"]}",
"name": "{item.get("name", "")}",
"source_file": "{item["source_file"]}"}}}}"""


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
    parser.add_argument(
        "--base-dir", type=Path, default=Path(__file__).resolve().parent.parent.parent
    )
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

    # Load API reference
    api_ref, hallucinations = load_api_reference(args.crate)
    if not api_ref:
        print(f"WARNING: No API reference found for {args.crate}")
    if not hallucinations:
        print(f"WARNING: No hallucination list found for {args.crate}")

    # Output prompts for the specified range
    subset = items[args.start : args.start + args.count]
    for i, item in enumerate(subset):
        idx = args.start + i
        print(
            f"=== CHUNK {idx} | {item['_category']} | {item['type']} | "
            f"{item.get('name', '(unnamed)')} | {item['source_file']} ==="
        )
        print(build_prompt(item, args.crate, api_ref, hallucinations))
        print("=== END ===\n")


if __name__ == "__main__":
    main()
