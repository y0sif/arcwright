"""Generate multi-turn conversations from existing single-turn training pairs.

For Arcwright v5: takes the 158 accepted v4 Rig entries (train_curated.jsonl)
and generates 1-2 contextual follow-up turns per seed.

Follow-up categories (v5):
  - refactor: "rewrite this to use X instead of Y"
  - edge_case: "what happens if the API key is missing?"
  - api_clarification: "explain why .build() is needed before .prompt()"
  - debug: "this code fails with <error>; fix it"
  - extend: "now add tool use to this agent"

Usage:
    # Show info about available seed entries
    uv run python scripts/generate/generate_multiturn.py --crate rig --info

    # Output follow-up prompts for sub-agents
    uv run python scripts/generate/generate_multiturn.py --crate rig --start 0 --count 10

    # Validate sub-agent results into a v5 batch file
    uv run python scripts/generate/generate_multiturn.py \\
        --crate rig --validate /tmp/results.jsonl --batch 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.generate.generate_batch import load_api_reference

FOLLOWUP_CATEGORIES = {
    "refactor": (
        "Generate a follow-up where the user asks to REWRITE the code to use a "
        "different but real {crate} pattern: e.g., switch the provider, swap an "
        "in-memory store for a different real backend, or rewrite to use a different "
        "verified API path. The follow-up MUST be a refactor — keep the same goal "
        "but change the structure or APIs used. Both APIs (the original and the "
        "replacement) must come from the VERIFIED list."
    ),
    "edge_case": (
        "Generate a follow-up where the user asks how the code behaves in a "
        "specific edge case (missing env var/API key, network failure, empty "
        "response, oversized input, rate limit, malformed schema). The assistant "
        "must MODIFY the code from turn 1 to handle that edge case explicitly "
        "with real {crate} APIs and real Rust error handling — not generic advice."
    ),
    "api_clarification": (
        "Generate a follow-up where the user asks why a specific verified {crate} "
        "API choice was made (why .build() before .prompt(), why .preamble() vs "
        "system message, why this trait, etc.). The assistant must explain using "
        "the EXACT verified APIs from the conversation, then show the SAME code "
        "(or a small variant) again to ground the explanation. No new fake APIs."
    ),
    "debug": (
        "Generate a follow-up where the user reports a concrete compile or "
        "runtime error against the turn-1 code (cite a real Rust/cargo error "
        "shape — E0277, E0599, missing trait, type mismatch, runtime panic). The "
        "assistant must diagnose and produce the FIXED complete code using only "
        "verified {crate} APIs."
    ),
    "extend": (
        "Generate a follow-up where the user asks to EXTEND the turn-1 code with "
        "an additional verified {crate} capability — add a tool, add a vector "
        "store, add streaming, add a second provider, add structured output via "
        ".extractor::<T>(), or add an additional preamble step. The extension "
        "must build on the existing code, not replace it."
    ),
}

# Signals that a category is already saturated in the seed and shouldn't repeat
CATEGORY_SIGNALS = {
    "refactor": [],  # always allowed
    "edge_case": ["thiserror::Error", "anyhow::Error", "match err", "Err(e) =>"],
    "api_clarification": [],  # always allowed
    "debug": [],  # always allowed
    "extend": [],  # always allowed
}

# Categories that REQUIRE a code block in the seed assistant response
CODE_REQUIRED = {"refactor", "debug", "extend"}

DEFAULT_MIN_SCORE = 8.0  # used when filtering judged seeds


def get_content(entry: dict, role: str) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == role:
            return msg.get("content", "")
    return ""


def has_code_block(entry: dict) -> bool:
    asst = get_content(entry, "assistant")
    return "```rust" in asst or "```rs" in asst or "```\n" in asst


def select_followup_category(entry: dict, rng: random.Random) -> str:
    """Pick a category that is allowed for this seed."""
    assistant = get_content(entry, "assistant").lower()
    code_present = has_code_block(entry)

    available = []
    for cat, signals in CATEGORY_SIGNALS.items():
        if cat in CODE_REQUIRED and not code_present:
            continue
        if signals and any(sig.lower() in assistant for sig in signals):
            continue
        available.append(cat)

    if not available:
        available = ["api_clarification"]

    return rng.choice(available)


def build_followup_prompt(
    entry: dict,
    category: str,
    crate_name: str,
    api_ref: str,
    hallucinations: str,
) -> str:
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

    seed_source = entry.get("source", {})
    if isinstance(seed_source, str):
        seed_source = {"source_file": seed_source}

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
- Code MUST compile — include ALL necessary use statements and derives
- Any struct used with .extractor::<T>() MUST derive:
  #[derive(Debug, serde::Deserialize, schemars::JsonSchema, serde::Serialize)]
- Use EXACT method signatures from the crate — do not change params or add extra args

Output ONLY valid JSON (no markdown fences). Format:
{{"messages": [
  {{"role": "system", "content": {json.dumps(sys_content)}}},
  {{"role": "user", "content": "<original question>"}},
  {{"role": "assistant", "content": "<original answer>"}},
  {{"role": "user", "content": "<follow-up question>"}},
  {{"role": "assistant", "content": "<follow-up answer>"}}
],
"category": {json.dumps(entry.get("category", "code_generation"))},
"followup_category": "{category}",
"crate": "{crate_name}",
"source": {json.dumps(seed_source)}}}"""


def validate_multiturn_pair(pair: dict) -> tuple[bool, str]:
    if not isinstance(pair, dict):
        return False, "Not a dict"
    if "messages" not in pair:
        return False, "Missing 'messages'"

    msgs = pair["messages"]
    if not isinstance(msgs, list) or len(msgs) < 4:
        count = len(msgs) if isinstance(msgs, list) else 0
        return False, f"Multi-turn needs >=4 messages, got {count}"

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

    roles = [m.get("role") for m in msgs]
    if roles.count("user") < 2:
        return False, "Need at least 2 user messages for multi-turn"
    if roles.count("assistant") < 2:
        return False, "Need at least 2 assistant messages for multi-turn"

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


def load_seed_entries(crate: str, base_dir: Path, seed_file: Path | None = None) -> list[dict]:
    """Load seed entries for multi-turn expansion.

    Resolution order:
      1. explicit --seed-file
      2. train_curated.jsonl (v4 accepted set — preferred)
      3. {crate}_judged.jsonl (only entries with _avg >= DEFAULT_MIN_SCORE)
      4. train_validated.jsonl
    """
    if seed_file is not None:
        with open(seed_file) as f:
            return [json.loads(line) for line in f if line.strip()]

    datasets_dir = base_dir / "datasets" / crate / "processed"

    curated = datasets_dir / "train_curated.jsonl"
    if curated.exists():
        with open(curated) as f:
            return [json.loads(line) for line in f if line.strip()]

    judged_path = datasets_dir / f"{crate}_judged.jsonl"
    if judged_path.exists():
        entries = []
        with open(judged_path) as f:
            for line in f:
                entry = json.loads(line.strip())
                if entry.get("_rejected"):
                    continue
                if entry.get("_avg", 0) >= DEFAULT_MIN_SCORE:
                    clean = {k: v for k, v in entry.items() if not k.startswith("_")}
                    entries.append(clean)
        if entries:
            return entries

    validated_path = datasets_dir / "train_validated.jsonl"
    if validated_path.exists():
        with open(validated_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    return []


def validate_results(results_file: Path, output_file: Path) -> tuple[int, int]:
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

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "a") as f:
        for pair in valid_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"Validation: {valid} valid, {invalid} invalid")
    print(f"Appended {valid} pairs to {output_file}")
    return valid, invalid


def main():
    parser = argparse.ArgumentParser(description="Generate multi-turn follow-ups (v5)")
    parser.add_argument("--crate", required=True, choices=["leptos", "axum", "rig"])
    parser.add_argument("--info", action="store_true", help="Show available entries")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--count", type=int, default=5, help="Number of entries to process")
    parser.add_argument("--validate", type=Path, help="Validate sub-agent results file")
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="When validating, write to train_v5_multiturn/batch_NNN.jsonl",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Override output file when validating",
    )
    parser.add_argument(
        "--seed-file",
        type=Path,
        default=None,
        help="Explicit seed file (overrides default curated lookup)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)

    if args.validate:
        if args.output_file is not None:
            output = args.output_file
        elif args.batch is not None:
            output = (
                args.base_dir
                / "datasets"
                / args.crate
                / "processed"
                / "train_v5_multiturn"
                / f"batch_{args.batch:03d}.jsonl"
            )
        else:
            output = args.base_dir / "datasets" / args.crate / "processed" / "train_multiturn.jsonl"
        validate_results(args.validate, output)
        return

    entries = sorted(
        load_seed_entries(args.crate, args.base_dir, args.seed_file),
        key=lambda e: json.dumps(e.get("source", ""), sort_keys=True),
    )
    if not entries:
        print(f"No seed entries found for {args.crate}")
        return

    if args.info:
        print(f"Available seed entries for {args.crate}: {len(entries)}")
        cats: dict[str, int] = {}
        with_code = 0
        for e in entries:
            cat = e.get("category", "unknown")
            cats[cat] = cats.get(cat, 0) + 1
            if has_code_block(e):
                with_code += 1
        print(f"With code block: {with_code} / {len(entries)}")
        print("Categories:")
        for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")
        return

    api_ref, hallucinations = load_api_reference(args.crate)
    if not api_ref:
        print(f"WARNING: No API reference found for {args.crate}")

    subset = entries[args.start : args.start + args.count]
    for i, entry in enumerate(subset):
        idx = args.start + i
        category = select_followup_category(entry, rng)
        source = entry.get("source", {})
        source_str = source if isinstance(source, str) else source.get("source_file", "?")
        print(f"=== MULTITURN {idx} | {category} | {entry.get('category', '?')} | {source_str} ===")
        print(build_followup_prompt(entry, category, args.crate, api_ref, hallucinations))
        print("=== END ===\n")


if __name__ == "__main__":
    main()
