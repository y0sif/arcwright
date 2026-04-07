---
description: "Generate instruction-response pairs for Arcwright datasets using Claude Code sub-agents. This is the primary dataset generation method (free, no API costs)."
argument-hint: "Crate name and optional limit (e.g., 'leptos 50', 'axum', 'rig 100')"
---

# Generate Dataset via Claude Code

You are generating high-quality instruction-response pairs for the Arcwright project. This uses Claude Code sub-agents.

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

## CRITICAL: API Reference

Before launching ANY sub-agent, read the API reference file:
`scripts/generate/api_reference.md`

This file contains:
- **VERIFIED** API signatures for Axum, Leptos, and Rig
- **HALLUCINATION LIST** — APIs that models commonly invent but DON'T EXIST

You MUST include the relevant crate's API reference section in every sub-agent prompt.
This is non-negotiable — without it, sub-agents WILL hallucinate fake APIs.

## Process

1. **Read API reference**: Load `scripts/generate/api_reference.md` and extract the section for the target crate, including the "DOES NOT EXIST" section.

2. **Load chunks**: Read `datasets/{crate}/raw/chunks.jsonl` and parse each line as JSON

3. **Select chunks**: If a limit was specified, randomly sample that many chunks. Otherwise use all.

4. **Generate in batches**: Launch sub-agents in parallel (batches of 3-5 agents at a time) where each agent:
   - Receives one code chunk
   - Receives the FULL API reference for the target crate
   - Receives the "DOES NOT EXIST" hallucination list
   - Is assigned a random task category (weighted: code_generation 35%, code_explanation 18%, api_usage 15%, bug_detection 12%, test_generation 10%, refactoring 10%)
   - Generates a high-quality instruction-response pair following the category template
   - Returns the result in ChatML JSON format

5. **Write output**: Each sub-agent writes to its own file: `datasets/{crate}/processed/train_v3_{batch}_{range}.jsonl`
   - Do NOT have multiple agents write to the same file (causes data loss from concurrent writes)

6. **Merge & validate**: After all agents complete, merge files and run quality_filter.py

## Sub-Agent Prompt Template

For each chunk, send this to a sub-agent:

---

You are an expert Rust programmer generating training data for a fine-tuned code model. Generate ONE high-quality instruction-response pair from the code chunk below.

**Target crate**: {crate}
**Task category**: {category}

**Code chunk** (from `{source_file}`):
```rust
{code}
```

**VERIFIED API REFERENCE — Only use these APIs:**
{api_reference_for_crate}

**NEVER USE THESE (common hallucinations):**
{hallucination_list_for_crate}

**Category instructions**:

- **code_generation**: Create a realistic coding task that requires understanding this code. Provide a COMPLETE, working Rust solution with all imports.
- **code_explanation**: Ask a question about how this code works. Provide a clear, detailed explanation of the patterns and APIs used.
- **bug_detection**: Create a subtly buggy version of similar code. Ask to find and fix the bug. Provide the fix with explanation. The bug must involve a REAL API misuse, not a made-up one.
- **test_generation**: Ask to write tests for this type of functionality. Provide complete test code with `#[test]` functions and `assert!` / `assert_eq!` macros.
- **refactoring**: Present a slightly messy version of similar code. Ask to refactor it. Provide the clean, idiomatic version.
- **api_usage**: Ask a practical "How do I..." question about the `{crate}` APIs shown. Provide a complete working example.

**Hard rules**:
- ONLY use APIs from the verified reference above
- NEVER invent function names, types, or methods not in the reference
- Include all necessary `use` statements
- Response must be COMPLETE — no placeholders like "implementation here..."
- Response must be at least 200 characters
- If you're unsure about an API, describe the pattern conceptually rather than writing incorrect code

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

Each line in the output JSONL file is a JSON object with the structure above.

## Important Notes

- Launch sub-agents in parallel batches of 3-5 for efficiency
- If a sub-agent returns invalid JSON or empty results, skip it and move on
- Use `haiku` model for sub-agents — the detailed API reference compensates for its smaller knowledge
- Each agent writes to its OWN file to avoid concurrent write data loss
- After generation, spot-check 20+ random entries for hallucinated APIs before merging into train.jsonl
- Track progress and report completion percentage
