"""Generate multi-turn conversations from existing single-turn training pairs.

Takes high-quality single-turn pairs (LLM judge avg >= 8.0) and generates
contextual follow-up turns. Uses the same sub-agent pattern as generate_batch.py.

Follow-up categories:
  - error_handling: Add proper error handling with custom types
  - testing: Write comprehensive tests
  - production_readiness: Add logging, tracing, graceful shutdown
  - performance: Optimize for production load
  - refactoring: Refactor using a specific pattern

Usage:
    # Show info about available high-quality entries
    uv run python scripts/generate/generate_multiturn.py --crate axum --info

    # Output follow-up prompts for sub-agents
    uv run python scripts/generate/generate_multiturn.py --crate axum --start 0 --count 10

    # Validate and save multi-turn results
    uv run python scripts/generate/generate_multiturn.py --crate axum --validate /tmp/results.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.generate.generate_batch import load_api_reference

FOLLOWUP_CATEGORIES = {
    "error_handling": (
        "The user is happy with the code but wants it more robust. "
        "Generate a follow-up where the user asks to add comprehensive error handling: "
        "custom error types with thiserror, proper Result propagation, meaningful error messages, "
        "and graceful failure modes. The follow-up MUST NOT repeat patterns already present."
    ),
    "testing": (
        "Generate a follow-up where the user asks to write thorough tests for the code above. "
        "Include unit tests with #[test], use real {crate} testing utilities, "
        "and cover edge cases. Tests must have concrete assert! macros with expected values."
    ),
    "production_readiness": (
        "Generate a follow-up asking to make the code production-ready: "
        "add structured logging with tracing, configuration via environment variables, "
        "graceful shutdown handling, and health check endpoints. "
        "Use real crate APIs (tower, tracing, tower-http)."
    ),
    "performance": (
        "Generate a follow-up asking to optimize the code for production load: "
        "connection pooling, response caching, async optimization, reducing allocations, "
        "or batching operations. Improvements must be concrete with real APIs."
    ),
    "refactoring": (
        "Generate a follow-up asking to refactor the code using a specific pattern: "
        "extract into middleware/layers, use the type-state pattern, add dependency injection, "
        "split into modules, or improve the API surface. "
        "The refactored code must be functionally equivalent but structurally improved."
    ),
}

# Signals that a category is already addressed in the code
CATEGORY_SIGNALS = {
    "error_handling": ["thiserror", "anyhow", "Result<", "map_err", "impl From<"],
    "testing": ["#[test]", "#[tokio::test]", "assert!", "assert_eq!"],
    "production_readiness": ["tracing::", "#[instrument]", "Tower", "tower_http"],
    "performance": ["cache", "pool", "Buffer", "ConcurrencyLimit"],
    "refactoring": [],  # always available
}

MIN_SCORE = 8.0  # minimum average LLM judge score for seed selection


def get_content(entry: dict, role: str) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == role:
            return msg.get("content", "")
    return ""


def select_followup_category(entry: dict) -> str:
    """Select a follow-up category that isn't already addressed in the code."""
    assistant = get_content(entry, "assistant").lower()

    available = []
    for cat, signals in CATEGORY_SIGNALS.items():
        if not signals or not any(sig.lower() in assistant for sig in signals):
            available.append(cat)

    if not available:
        available = list(FOLLOWUP_CATEGORIES.keys())

    return random.choice(available)


def build_followup_prompt(
    entry: dict,
    category: str,
    crate_name: str,
    api_ref: str,
    hallucinations: str,
) -> str:
    """Build a sub-agent prompt for generating a follow-up turn."""
    cat_instruction = FOLLOWUP_CATEGORIES[category].format(crate=crate_name)
    conversation = json.dumps(entry["messages"], indent=2)

    msgs = entry.get("messages", [])
    if msgs and msgs[0].get("role") == "system":
        sys_content = msgs[0]["content"]
    else:
        sys_content = (
            f"You are an expert Rust programmer specializing in the "
            f"{crate_name} crate and modern Rust development patterns."
        )

    return f"""Generate a NATURAL multi-turn follow-up for this existing {crate_name} conversation.

EXISTING CONVERSATION:
{conversation}

FOLLOW-UP TYPE: {category}
{cat_instruction}

VERIFIED {crate_name} APIs (only use these):
{api_ref}

DOES NOT EXIST (never use these):
{hallucinations}

Hard rules:
- The follow-up user question must flow naturally from the conversation above
- The follow-up assistant response must BUILD ON the prior code, not start from scratch
- The follow-up response must include the MODIFIED complete code with all imports
- Response MUST use at least one API from the VERIFIED list
- No placeholders ("// implementation here", todo!(), "/* ... */")
- Follow-up assistant response must be at least 300 characters
- The follow-up must add something meaningfully new, not just rephrase existing code

Output ONLY valid JSON (no markdown fences). Format:
{{"messages": [
  {{"role": "system", "content": "{sys_content}"}},
  {{"role": "user", "content": "<original question>"}},
  {{"role": "assistant", "content": "<original answer>"}},
  {{"role": "user", "content": "<follow-up question>"}},
  {{"role": "assistant", "content": "<follow-up answer>"}}
], "category": "{entry.get("category", "code_generation")}", "followup_category": "{category}",
"crate": "{crate_name}",
"source": {json.dumps(entry.get("source", {{}}))}}}"""


def validate_multiturn_pair(pair: dict) -> tuple[bool, str]:
    """Validate a multi-turn conversation pair."""
    if not isinstance(pair, dict):
        return False, "Not a dict"
    if "messages" not in pair:
        return False, "Missing 'messages'"

    msgs = pair["messages"]
    if not isinstance(msgs, list) or len(msgs) < 4:
        count = len(msgs) if isinstance(msgs, list) else 0
        return False, f"Multi-turn needs >=4 messages, got {count}"

    # Check role alternation: system? → (user → assistant)+
    expected_roles = []
    start = 0
    if msgs[0].get("role") == "system":
        expected_roles.append("system")
        start = 1

    for i in range(start, len(msgs)):
        expected = "user" if (i - start) % 2 == 0 else "assistant"
        expected_roles.append(expected)

    for i, msg in enumerate(msgs):
        if not msg.get("content", "").strip():
            return False, f"Empty content for message {i}"
        if i < len(expected_roles) and msg.get("role") != expected_roles[i]:
            exp = expected_roles[i]
            got = msg.get("role")
            return False, f"Message {i}: expected '{exp}', got '{got}'"

    # Must have at least 2 user and 2 assistant messages
    roles = [m.get("role") for m in msgs]
    if roles.count("user") < 2:
        return False, "Need at least 2 user messages for multi-turn"
    if roles.count("assistant") < 2:
        return False, "Need at least 2 assistant messages for multi-turn"

    # Follow-up assistant should be substantial
    last_assistant = ""
    for msg in reversed(msgs):
        if msg.get("role") == "assistant":
            last_assistant = msg.get("content", "")
            break
    if len(last_assistant) < 300:
        return False, f"Follow-up assistant too short ({len(last_assistant)} chars, need 300+)"

    if "crate" not in pair:
        return False, "Missing 'crate'"

    return True, "OK"


def load_high_quality_entries(
    crate: str, base_dir: Path, min_score: float = MIN_SCORE
) -> list[dict]:
    """Load entries that passed the LLM judge with high scores.

    Tries judged file first (has scores), falls back to train_validated.jsonl.
    """
    datasets_dir = base_dir / "datasets" / crate / "processed"

    # Try judged file first (has _avg field)
    judged_path = datasets_dir / f"{crate}_judged.jsonl"
    if judged_path.exists():
        entries = []
        with open(judged_path) as f:
            for line in f:
                entry = json.loads(line.strip())
                if entry.get("_rejected"):
                    continue
                if entry.get("_avg", 0) >= min_score:
                    # Strip internal fields
                    clean = {k: v for k, v in entry.items() if not k.startswith("_")}
                    entries.append(clean)
        if entries:
            return entries

    # Fallback: use train_validated.jsonl (all entries, no score filter)
    validated_path = datasets_dir / "train_validated.jsonl"
    if validated_path.exists():
        with open(validated_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    # Last fallback: train.jsonl
    train_path = datasets_dir / "train.jsonl"
    if train_path.exists():
        with open(train_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    return []


def validate_results(results_file: Path, output_file: Path) -> None:
    """Validate multi-turn results and append valid ones to the output file."""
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
            ok, reason = validate_multiturn_pair(pair)
            if ok:
                valid_pairs.append(pair)
                valid += 1
            else:
                print(f"  Line {i}: INVALID - {reason}")
                invalid += 1
        except json.JSONDecodeError as e:
            print(f"  Line {i}: JSON ERROR - {e}")
            invalid += 1

    with open(output_file, "a") as f:
        for pair in valid_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"Validation: {valid} valid, {invalid} invalid")
    print(f"Appended {valid} pairs to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate multi-turn follow-ups")
    parser.add_argument("--crate", required=True, choices=["leptos", "axum", "rig"])
    parser.add_argument("--info", action="store_true", help="Show available entries")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--count", type=int, default=5, help="Number of entries to process")
    parser.add_argument("--validate", type=Path, help="Validate results file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()
    random.seed(args.seed)

    if args.validate:
        output = args.base_dir / "datasets" / args.crate / "processed" / "train_multiturn.jsonl"
        validate_results(args.validate, output)
        return

    entries = load_high_quality_entries(args.crate, args.base_dir)
    if not entries:
        print(f"No high-quality entries found for {args.crate}")
        return

    if args.info:
        print(f"Available high-quality entries for {args.crate}: {len(entries)}")
        cats = {}
        for e in entries:
            cat = e.get("category", "unknown")
            cats[cat] = cats.get(cat, 0) + 1
        print("Categories:")
        for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")
        return

    # Load API reference
    api_ref, hallucinations = load_api_reference(args.crate)
    if not api_ref:
        print(f"WARNING: No API reference found for {args.crate}")

    # Output prompts for the specified range
    subset = entries[args.start : args.start + args.count]
    for i, entry in enumerate(subset):
        idx = args.start + i
        category = select_followup_category(entry)
        source = entry.get("source", {})
        print(
            f"=== MULTITURN {idx} | {category} | "
            f"{source.get('type', '?')} | {source.get('name', '?')} | "
            f"{source.get('source_file', '?')} ==="
        )
        print(build_followup_prompt(entry, category, args.crate, api_ref, hallucinations))
        print("=== END ===\n")


if __name__ == "__main__":
    main()
