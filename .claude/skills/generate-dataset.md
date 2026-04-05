---
description: "Generate instruction-response pairs for OxideCoder datasets using Claude Code sub-agents. This is the primary dataset generation method (free, no API costs)."
argument-hint: "Crate name and optional limit (e.g., 'leptos 50', 'axum', 'rig 100')"
---

# Generate Dataset via Claude Code

You are generating high-quality instruction-response pairs for the OxideCoder project. This uses Claude Code sub-agents instead of paid API calls.

## Input

$ARGUMENTS should specify:
- **Crate name** (required): `leptos`, `axum`, or `rig`
- **Limit** (optional): Number of chunks to process (default: all)

## Prerequisites

Before running, verify that chunks exist:
1. Check if `datasets/{crate}/raw/chunks.jsonl` exists
2. If not, tell the user to run collection and chunking first:
   ```
   uv run python scripts/collect/clone_repos.py --crate {crate}
   uv run python scripts/collect/chunk_code.py --crate {crate}
   ```

## Process

1. **Load chunks**: Read `datasets/{crate}/raw/chunks.jsonl` and parse each line as JSON
2. **Select chunks**: If a limit was specified, randomly sample that many chunks. Otherwise use all.
3. **Generate in batches**: Launch sub-agents in parallel (batches of 3-5 agents at a time) where each agent:
   - Receives one code chunk
   - Is assigned a random task category (weighted: code_generation 35%, code_explanation 18%, api_usage 15%, bug_detection 12%, test_generation 10%, refactoring 10%)
   - Generates a high-quality instruction-response pair following the category template
   - Returns the result in ChatML JSON format
4. **Collect results**: Gather all valid pairs from sub-agents
5. **Write output**: Append results to `datasets/{crate}/processed/train.jsonl` (one JSON per line)
6. **Report**: Print statistics (total generated, per-category breakdown)

## Sub-Agent Prompt Template

For each chunk, send this to a sub-agent:

---

You are an expert Rust programmer with deep knowledge of the `{crate}` crate. Generate a single high-quality instruction-response pair from this code chunk.

**Task category**: {category}

**Code chunk** (from `{source_file}`):
```rust
{code}
```

**Category instructions**:

- **code_generation**: Create a realistic coding task that requires understanding this code. Provide a complete, working Rust solution.
- **code_explanation**: Ask a question about how this code works. Provide a clear, detailed explanation of the patterns and APIs used.
- **bug_detection**: Create a subtly buggy version of similar code. Ask to find and fix the bug. Provide the fix with explanation.
- **test_generation**: Ask to write tests for this type of functionality. Provide complete test code with `#[test]` functions.
- **refactoring**: Present a slightly messy version of similar code. Ask to refactor it. Provide the clean, idiomatic version.
- **api_usage**: Ask a practical "How do I..." question about the `{crate}` APIs shown. Provide a complete working example.

**Requirements**:
- All Rust code MUST be syntactically valid and use current `{crate}` APIs
- Include necessary `use` statements and imports
- Code must be idiomatic Rust (proper error handling, ownership, lifetimes)
- Do NOT hallucinate APIs that don't exist
- Keep explanations technically precise

**Output format**: Return ONLY valid JSON, no markdown fences, no extra text:
```
{
  "messages": [
    {"role": "system", "content": "You are an expert Rust programmer specializing in the {crate} crate and modern Rust development patterns."},
    {"role": "user", "content": "<the instruction/question>"},
    {"role": "assistant", "content": "<the response/solution>"}
  ],
  "category": "{category}",
  "crate": "{crate}",
  "source": {"type": "{chunk_type}", "name": "{chunk_name}", "source_file": "{source_file}"}
}
```

---

## Output Format

Each line in `train.jsonl` is a JSON object:
```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "category": "code_generation", "crate": "leptos", "source": {"type": "function_item", "name": "create_signal", "source_file": "leptos/src/signal.rs"}}
```

## Important Notes

- Launch sub-agents in parallel batches of 3-5 for efficiency
- If a sub-agent returns invalid JSON or empty results, skip it and move on
- Use `haiku` model for sub-agents to maximize speed (the prompts are structured enough)
- Track progress and report completion percentage
- If the chunks file is very large (>500 chunks), process in batches and save incrementally
