"""Generate instruction-response pairs from code chunks using OSS-Instruct.

Takes code chunks extracted by chunk_code.py and feeds them to a strong LLM
to generate high-quality instruction-response pairs for fine-tuning.

Usage:
    uv run python scripts/generate/oss_instruct.py --crate leptos --provider anthropic
    uv run python scripts/generate/oss_instruct.py --crate axum --provider openai
    uv run python scripts/generate/oss_instruct.py --crate rig --provider anthropic --limit 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from tqdm import tqdm

# Task categories and their prompts
TASK_CATEGORIES = {
    "code_generation": {
        "weight": 0.35,
        "prompt": """Given this Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Create a realistic coding task that a developer working with `{crate}` might need to solve. The task should require understanding concepts shown in this code. Then provide a complete, working solution.

Format your response as:
TASK: [The coding task description]
SOLUTION: [Complete Rust code solution with brief explanation]""",
    },
    "code_explanation": {
        "weight": 0.18,
        "prompt": """Here is a Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Create a question asking to explain how this code works, then provide a clear, detailed explanation that would help a Rust developer understand the key concepts, patterns, and `{crate}`-specific APIs used.

Format your response as:
QUESTION: [A natural question about this code]
EXPLANATION: [Clear, detailed explanation]""",
    },
    "bug_detection": {
        "weight": 0.12,
        "prompt": """Here is a Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Based on this code, create a realistic buggy version (introduce a subtle but meaningful bug related to `{crate}` usage). Then write a task asking to find and fix the bug, and provide the corrected code with explanation.

Format your response as:
BUGGY_CODE: [The code with an introduced bug]
TASK: [Ask the developer to find and fix the bug]
FIX: [Corrected code with explanation of what was wrong]""",
    },
    "test_generation": {
        "weight": 0.10,
        "prompt": """Here is a Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Create a task asking a developer to write tests for this code (or code similar to it). Then provide comprehensive test code using standard Rust testing patterns.

Format your response as:
TASK: [Ask to write tests for this functionality]
TESTS: [Complete test code with #[test] functions]""",
    },
    "refactoring": {
        "weight": 0.10,
        "prompt": """Here is a Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Create a realistic refactoring task based on this code. The task should improve the code's structure, readability, or idiomatic Rust usage while maintaining functionality. Provide both the original (slightly messy) version and the refactored version.

Format your response as:
ORIGINAL: [A slightly less clean version of similar code]
TASK: [The refactoring task]
REFACTORED: [Clean, idiomatic version with explanation]""",
    },
    "api_usage": {
        "weight": 0.15,
        "prompt": """Here is a Rust code snippet from the `{crate}` crate:

```rust
{code}
```

Based on the APIs and patterns shown in this code, create a practical "how to" question about using `{crate}`. Then provide a complete, working example with explanation.

Format your response as:
QUESTION: [A practical "How do I..." question about {crate}]
ANSWER: [Complete working example with explanation]""",
    },
}

SYSTEM_PROMPT = """You are an expert Rust programmer with deep knowledge of the {crate} crate and the broader Rust ecosystem. Generate high-quality, accurate instruction-response pairs for training a code LLM.

Requirements:
- All Rust code must be syntactically valid and use current {crate} APIs
- Include necessary use statements and imports
- Code should be idiomatic Rust (proper error handling, ownership, lifetimes)
- Explanations should be technically precise and helpful
- Do not hallucinate APIs or functions that don't exist in {crate}"""


def select_category() -> str:
    """Randomly select a task category based on weights."""
    categories = list(TASK_CATEGORIES.keys())
    weights = [TASK_CATEGORIES[c]["weight"] for c in categories]
    return random.choices(categories, weights=weights, k=1)[0]


def generate_pair_anthropic(chunk: dict, crate: str, category: str, client) -> dict | None:
    """Generate an instruction pair using Claude."""
    task_config = TASK_CATEGORIES[category]
    user_prompt = task_config["prompt"].format(crate=crate, code=chunk["code"])

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=SYSTEM_PROMPT.format(crate=crate),
            messages=[{"role": "user", "content": user_prompt}],
        )
        return {
            "category": category,
            "crate": crate,
            "source_chunk": {
                "type": chunk["type"],
                "name": chunk.get("name"),
                "source_file": chunk["source_file"],
            },
            "raw_response": response.content[0].text,
            "model": "claude-sonnet-4-20250514",
        }
    except Exception as e:
        print(f"  Error generating pair: {e}")
        return None


def generate_pair_openai(chunk: dict, crate: str, category: str, client) -> dict | None:
    """Generate an instruction pair using GPT-4o."""
    task_config = TASK_CATEGORIES[category]
    user_prompt = task_config["prompt"].format(crate=crate, code=chunk["code"])

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=2000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(crate=crate)},
                {"role": "user", "content": user_prompt},
            ],
        )
        return {
            "category": category,
            "crate": crate,
            "source_chunk": {
                "type": chunk["type"],
                "name": chunk.get("name"),
                "source_file": chunk["source_file"],
            },
            "raw_response": response.choices[0].message.content,
            "model": "gpt-4o",
        }
    except Exception as e:
        print(f"  Error generating pair: {e}")
        return None


def parse_raw_to_chatml(raw_pair: dict) -> dict | None:
    """Convert raw LLM response into ChatML format."""
    crate = raw_pair["crate"]
    category = raw_pair["category"]
    response_text = raw_pair["raw_response"]

    system_content = (
        f"You are an expert Rust programmer specializing in the {crate} crate "
        f"and modern Rust development patterns."
    )

    # Parse based on category format
    if category in ("code_generation", "test_generation", "refactoring"):
        # Extract TASK and SOLUTION/TESTS/REFACTORED sections
        parts = response_text.split("TASK:", 1)
        if len(parts) < 2:
            return None
        task_and_rest = parts[1]

        # Find the response section
        for marker in ("SOLUTION:", "TESTS:", "REFACTORED:"):
            if marker in task_and_rest:
                task_text, response_part = task_and_rest.split(marker, 1)
                return {
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": task_text.strip()},
                        {"role": "assistant", "content": response_part.strip()},
                    ],
                    "category": category,
                    "crate": crate,
                    "source": raw_pair["source_chunk"],
                }

    elif category in ("code_explanation", "api_usage"):
        # Extract QUESTION and EXPLANATION/ANSWER sections
        parts = response_text.split("QUESTION:", 1)
        if len(parts) < 2:
            return None
        question_and_rest = parts[1]

        for marker in ("EXPLANATION:", "ANSWER:"):
            if marker in question_and_rest:
                question_text, answer_part = question_and_rest.split(marker, 1)
                return {
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": question_text.strip()},
                        {"role": "assistant", "content": answer_part.strip()},
                    ],
                    "category": category,
                    "crate": crate,
                    "source": raw_pair["source_chunk"],
                }

    elif category == "bug_detection":
        # Extract TASK and FIX sections
        if "TASK:" in response_text and "FIX:" in response_text:
            before_task = response_text.split("TASK:", 1)
            task_and_fix = before_task[1].split("FIX:", 1)
            if len(task_and_fix) == 2:
                # Include buggy code in the user message
                buggy_code = ""
                if "BUGGY_CODE:" in before_task[0]:
                    buggy_code = before_task[0].split("BUGGY_CODE:", 1)[1].strip()

                user_msg = task_and_fix[0].strip()
                if buggy_code:
                    user_msg = f"{user_msg}\n\n```rust\n{buggy_code}\n```"

                return {
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": task_and_fix[1].strip()},
                    ],
                    "category": category,
                    "crate": crate,
                    "source": raw_pair["source_chunk"],
                }

    return None


def generate_for_crate(
    crate_name: str,
    base_dir: Path,
    provider: str,
    limit: int | None = None,
    rate_limit_delay: float = 1.0,
) -> None:
    """Generate instruction pairs for a crate."""
    raw_dir = base_dir / "datasets" / crate_name / "raw"
    processed_dir = base_dir / "datasets" / crate_name / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = raw_dir / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"No chunks found for {crate_name}. Run chunk_code.py first.")
        return

    with open(chunks_path) as f:
        chunks = [json.loads(line) for line in f]

    if limit:
        chunks = random.sample(chunks, min(limit, len(chunks)))

    print(f"Generating pairs for {crate_name} ({len(chunks)} chunks, provider={provider})")

    # Initialize API client
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

        def generate_fn(chunk, cat):
            return generate_pair_anthropic(chunk, crate_name, cat, client)

    elif provider == "openai":
        import openai

        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

        def generate_fn(chunk, cat):
            return generate_pair_openai(chunk, crate_name, cat, client)
    else:
        print(f"Unknown provider: {provider}")
        return

    raw_pairs = []
    chatml_pairs = []

    for chunk in tqdm(chunks, desc=f"Generating {crate_name}"):
        category = select_category()
        raw_pair = generate_fn(chunk, category)

        if raw_pair:
            raw_pairs.append(raw_pair)
            chatml = parse_raw_to_chatml(raw_pair)
            if chatml:
                chatml_pairs.append(chatml)

        time.sleep(rate_limit_delay)

    # Save raw responses
    raw_output = processed_dir / "pairs_raw.jsonl"
    with open(raw_output, "w") as f:
        for pair in raw_pairs:
            f.write(json.dumps(pair) + "\n")

    # Save ChatML formatted pairs
    chatml_output = processed_dir / "train.jsonl"
    with open(chatml_output, "w") as f:
        for pair in chatml_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"\n{crate_name} generation complete:")
    print(f"  Raw pairs: {len(raw_pairs)}")
    print(f"  Valid ChatML pairs: {len(chatml_pairs)}")
    print(f"  Parse success rate: {len(chatml_pairs) / max(len(raw_pairs), 1) * 100:.1f}%")
    print(f"  Output: {processed_dir}")

    # Category distribution
    cat_counts = {}
    for pair in chatml_pairs:
        c = pair["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Generate instruction pairs via OSS-Instruct")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"], required=True)
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--limit", type=int, help="Limit number of chunks to process")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between API calls")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    generate_for_crate(args.crate, args.base_dir, args.provider, args.limit, args.delay)


if __name__ == "__main__":
    main()
