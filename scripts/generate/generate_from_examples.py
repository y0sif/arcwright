"""Generate training pairs from real Rig example files.

Instead of asking models to invent Rig code (which they hallucinate),
this script uses the actual example files as ground truth and generates
instruction-response pairs where the response IS the real code.

For each example file, generates multiple training pair types:
  - code_generation: "Write a Rig program that does X" → real code
  - code_explanation: "Explain how this Rig code works" → explanation of real code
  - api_usage: "How do I use X in Rig?" → real code showing that API

The question generation requires a sub-agent (Claude Code), but the code
in the response is always real, verified source code.

Usage:
    # List available examples
    uv run python scripts/generate/generate_from_examples.py --crate rig --info

    # Output prompts for sub-agents (generates questions for real code)
    uv run python scripts/generate/generate_from_examples.py --crate rig --start 0 --count 20

    # Validate and save sub-agent results
    uv run python scripts/generate/generate_from_examples.py --crate rig --validate /tmp/results.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

SYSTEM_PROMPT = (
    "You are an expert Rust programmer specializing in the {crate} crate "
    "and modern Rust development patterns."
)

# Categories and how to generate questions from existing code
CATEGORIES = {
    "code_generation": (
        "Look at this real {crate} example code. Write a realistic instruction/question "
        "that a developer would ask, where this code (or a close adaptation) is the answer. "
        "The question should be natural — like something you'd ask on Stack Overflow. "
        "Then provide the code as the response, with a brief explanation of what it does."
    ),
    "code_explanation": (
        "Look at this real {crate} example code. Write an instruction asking to explain "
        "how this code works. Then provide a detailed explanation covering: what each "
        "{crate}-specific API does, the design patterns used, and how the pieces fit together."
    ),
    "api_usage": (
        "Look at this real {crate} example code. Identify the key {crate} APIs used "
        "(specific functions, traits, types). Write a 'How do I...' question about one "
        "of those APIs, then provide a complete working example using that API — based on "
        "the real code, not invented."
    ),
}


def find_examples(crate: str) -> list[dict]:
    """Find all example .rs files for a crate."""
    raw_dir = BASE_DIR / "datasets" / crate / "raw" / "repos"
    if not raw_dir.exists():
        return []

    examples = []
    for rs_file in sorted(raw_dir.rglob("examples/*.rs")):
        # Skip archived, mod.rs, lib.rs, fixtures
        rel = str(rs_file.relative_to(raw_dir))
        if any(skip in rel for skip in ["archived/", "mod.rs", "lib.rs", "fixtures/", "display/"]):
            continue

        content = rs_file.read_text(errors="replace").strip()
        if len(content) < 50:
            continue

        # Extract filename as topic
        name = rs_file.stem  # e.g. "agent_with_tools"
        topic = name.replace("_", " ")

        # Detect which APIs are used
        apis_used = []
        api_patterns = [
            (r"\.agent\(", "agent builder"),
            (r"\.preamble\(", "preamble"),
            (r"\.build\(\)", "build"),
            (r"\.prompt\(", "prompt"),
            (r"\.chat\(", "chat"),
            (r"impl Tool", "Tool trait"),
            (r"EmbeddingsBuilder", "embeddings"),
            (r"InMemoryVectorStore", "vector store"),
            (r"\.dynamic_context\(", "dynamic context / RAG"),
            (r"\.extractor", "extractor"),
            (r"\.stream\(", "streaming"),
            (r"FileLoader", "file loader"),
            (r"ProviderClient", "provider client"),
            (r"CompletionClient", "completion client"),
        ]
        for pattern, label in api_patterns:
            if re.search(pattern, content):
                apis_used.append(label)

        examples.append({
            "file": str(rs_file),
            "relative": rel,
            "name": name,
            "topic": topic,
            "content": content,
            "lines": content.count("\n") + 1,
            "apis_used": apis_used,
        })

    return examples


def build_subagent_prompt(example: dict, category: str, crate: str) -> str:
    """Build a prompt for a sub-agent to generate a training pair from real code."""
    instruction = CATEGORIES[category].format(crate=crate)
    system = SYSTEM_PROMPT.format(crate=crate)

    return f"""You are generating a training pair for fine-tuning a Rust code model.

TASK: {instruction}

SOURCE CODE (this is REAL, verified {crate} code from the official examples):
```rust
{example['content']}
```

FILE: {example['relative']}
TOPIC: {example['topic']}
APIs USED: {', '.join(example['apis_used']) if example['apis_used'] else 'various'}

RULES:
1. The response MUST use only APIs that appear in the source code above
2. Do NOT invent or hallucinate any {crate} APIs — only use what you see in the real code
3. The code in your response should be based on the source code, not made up
4. For code_generation: adapt the code slightly (different variable names, slight variations) so it's not a verbatim copy, but keep the same APIs
5. For code_explanation: explain what the actual code does, referencing real API names
6. For api_usage: pick a specific API from the code and show how to use it
7. Code MUST compile. Include ALL necessary imports (use statements) at the top
8. Any struct used with .extractor::<T>() MUST derive: #[derive(Debug, serde::Deserialize, schemars::JsonSchema, serde::Serialize)]
9. Use the EXACT method signatures from the source code — do not change parameter types or add extra arguments
10. The code must be COMPLETE — no truncation, no "..." comments, no cutting off mid-function

OUTPUT FORMAT — return a single JSON object:
{{
  "messages": [
    {{"role": "system", "content": "{system}"}},
    {{"role": "user", "content": "<your generated question>"}},
    {{"role": "assistant", "content": "<your response with real code + explanation>"}}
  ],
  "category": "{category}",
  "crate": "{crate}",
  "source": "{example['relative']}"
}}

Return ONLY the JSON object, nothing else."""


def validate_entry(entry: dict, crate: str) -> tuple[bool, str]:
    """Validate a generated training pair."""
    if not isinstance(entry, dict):
        return False, "not a dict"

    messages = entry.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return False, "missing messages"

    for msg in messages:
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            return False, "malformed message"

    # Check assistant response has substance
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    if len(assistant) < 100:
        return False, f"assistant response too short ({len(assistant)} chars)"

    # Check for common hallucinations
    hallucinations = [
        "rig_ai::", "Agent::new(", "EmbeddingModel::from_pretrained",
        "#[tool]", ".with_instructions(", "ProviderRequest",
    ]
    for h in hallucinations:
        if h in assistant:
            return False, f"hallucinated API: {h}"

    return True, "ok"


def main():
    parser = argparse.ArgumentParser(description="Generate training pairs from example files")
    parser.add_argument("--crate", required=True, choices=["rig", "axum", "leptos"])
    parser.add_argument("--info", action="store_true", help="Show available examples")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--count", type=int, default=10, help="Number of examples to process")
    parser.add_argument("--category", choices=list(CATEGORIES.keys()),
                        help="Generate only this category (default: all)")
    parser.add_argument("--validate", type=Path, help="Validate and save results from file")
    parser.add_argument("--output-dir", type=Path,
                        default=None, help="Output directory")
    args = parser.parse_args()

    examples = find_examples(args.crate)

    if not examples:
        print(f"No examples found for {args.crate}")
        return

    if args.info:
        print(f"Found {len(examples)} example files for {args.crate}\n")
        for i, ex in enumerate(examples):
            apis = ", ".join(ex["apis_used"][:4]) if ex["apis_used"] else "—"
            print(f"  [{i:3d}] {ex['name']:<40s} {ex['lines']:>4d} lines  APIs: {apis}")
        return

    if args.validate:
        output_dir = args.output_dir or (
            BASE_DIR / "datasets" / args.crate / "processed" / "train_from_examples"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        valid = []
        invalid = 0
        with open(args.validate) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    ok, reason = validate_entry(entry, args.crate)
                    if ok:
                        valid.append(entry)
                    else:
                        invalid += 1
                        print(f"  REJECTED: {reason}")
                except json.JSONDecodeError:
                    invalid += 1
                    print("  REJECTED: invalid JSON")

        # Save valid entries
        if valid:
            # Find next batch number
            existing = list(output_dir.glob("batch_*.jsonl"))
            next_num = len(existing)
            out_path = output_dir / f"batch_{next_num:03d}.jsonl"

            with open(out_path, "w") as f:
                for entry in valid:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            print(f"\nSaved {len(valid)} valid entries to {out_path}")
            print(f"Rejected: {invalid}")
        else:
            print(f"\nNo valid entries. All {invalid} rejected.")
        return

    # Output prompts for sub-agents
    subset = examples[args.start : args.start + args.count]
    categories = [args.category] if args.category else list(CATEGORIES.keys())

    print(f"Generating prompts for {len(subset)} examples × {len(categories)} categories "
          f"= {len(subset) * len(categories)} total prompts\n")

    for i, ex in enumerate(subset):
        for cat in categories:
            prompt = build_subagent_prompt(ex, cat, args.crate)
            idx = args.start + i
            print(f"=== PROMPT [{idx}] {ex['name']} / {cat} ===")
            print(prompt)
            print("=== END ===\n")


if __name__ == "__main__":
    main()
