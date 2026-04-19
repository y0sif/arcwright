---
description: "Generate compile-verified training pairs for Arcwright using Claude Code as orchestrator with sub-agent workers."
argument-hint: "Crate name and count (e.g., 'rig 50', 'axum 30'). Add 'from-examples' for example-based generation."
---

# Generate Dataset — Claude Code Orchestrator

You ARE the orchestrator. You spawn sub-agents for generation and judging, validate results, run compile checks, and only keep entries that pass ALL gates.

## Pipeline

```
generate_batch.py / generate_from_examples.py   → prints prompts to stdout
                                                  ↓
Claude Code spawns 5 Haiku sub-agents             → each writes results to temp file
                                                  ↓
generate_batch.py --validate /tmp/results.jsonl   → validates JSON, saves batch JSONL
                                                  ↓
llm_judge.py --crate {crate}                      → prints judge prompts to stdout
                                                  ↓
Claude Code spawns Haiku judge sub-agents          → each writes scores to temp file
                                                  ↓
llm_judge.py --score /tmp/judge/                  → applies threshold (>=7.0), writes accepted.jsonl
                                                  ↓
compile_check.py --crate {crate} --input accepted → compiles code, writes compile_passed.jsonl
                                                  ↓
Final output: only entries that pass ALL 3 gates
```

## Input

$ARGUMENTS should specify:
- **Crate name** (required): `leptos`, `axum`, or `rig`
- **Count** (optional): Number of entries to generate (default: 20)
- **`from-examples`** (optional flag): Use `generate_from_examples.py` instead of `generate_batch.py`. Recommended for **rig** since it uses real example code as ground truth.

## Step 0: Setup

1. Parse $ARGUMENTS for crate, count, and mode (batch vs from-examples)
2. Read `scripts/generate/api_reference.md` — you need this context
3. Create temp directories:
   ```fish
   mkdir -p /tmp/oxidecoder/gen /tmp/oxidecoder/judge
   ```
4. Determine where to resume:
   - For batch mode: check `datasets/{crate}/raw/batches/` and find the next unprocessed batch
   - For from-examples: run `generate_from_examples.py --crate {crate} --info` to see available examples
5. Check existing output: `ls datasets/{crate}/processed/train_v4/` to find next batch number

## Step 1: Generate Prompts

### Batch mode (default):
```bash
uv run python scripts/generate/generate_batch.py --crate {crate} --batch {N} --start {S} --count 10
```

### From-examples mode (use for rig):
```bash
uv run python scripts/generate/generate_from_examples.py --crate {crate} --start {S} --count 10
```

This prints prompts to stdout, one per chunk, separated by `=== CHUNK ... ===` / `=== END ===` markers.

Parse the output and collect each prompt block.

## Step 2: Spawn Generation Sub-Agents

Launch **5 sub-agents in parallel** using the Agent tool:
- Model: `haiku`
- Each agent gets 2 prompts (for 10 total)
- Each agent writes results to its own temp file: `/tmp/oxidecoder/gen/agent_{i}.jsonl`

**Sub-agent instructions** (include in each agent's prompt):
```
You are generating training data for a Rust coding assistant.

For each prompt below, generate a training pair in this exact JSON format (one per line):
{"messages": [{"role": "system", "content": "You are an expert Rust programmer..."}, {"role": "user", "content": "THE QUESTION"}, {"role": "assistant", "content": "THE ANSWER"}], "category": "CATEGORY", "crate": "CRATE"}

Rules:
- Complete, compilable code — no placeholders, no `todo!()`, no `// ...`
- Use ONLY real APIs from the crate — if unsure, don't invent
- Assistant response must be >= 300 characters
- One JSON object per line, no trailing commas
- Write results to: /tmp/oxidecoder/gen/agent_{i}.jsonl
```

Include the full prompt text from Step 1 for each chunk assigned to the agent.

## Step 3: Validate & Collect

After all generation agents complete:

1. Merge temp files:
   ```bash
   cat /tmp/oxidecoder/gen/agent_*.jsonl > /tmp/oxidecoder/gen/merged.jsonl
   ```
2. Validate:
   ```bash
   uv run python scripts/generate/generate_batch.py --crate {crate} --validate /tmp/oxidecoder/gen/merged.jsonl
   ```
   Or for from-examples:
   ```bash
   uv run python scripts/generate/generate_from_examples.py --crate {crate} --validate /tmp/oxidecoder/gen/merged.jsonl
   ```
3. Report: "X/10 passed JSON validation"

If <50% pass validation, stop and show errors to user.

## Step 4: LLM Judge

1. Copy validated entries to the expected location for the judge:
   ```bash
   cp datasets/{crate}/processed/train.jsonl /tmp/oxidecoder/train_backup.jsonl  # backup
   ```
   The judge reads from `train.jsonl` by default, or use `--input` if available.

2. Generate judge prompts:
   ```bash
   uv run python scripts/evaluate/llm_judge.py --crate {crate}
   ```
   This prints judge prompts (3 entries per prompt) to stdout.

3. Spawn **judge sub-agents** (haiku model), one per judge prompt:
   - Each writes scores to `/tmp/oxidecoder/judge/judge_{i}.jsonl`
   - Judge returns JSON array: `[{"correctness":N,"relevance":N,"completeness":N,"specificity":N,"reject_reason":"..."}]`

4. Process scores:
   ```bash
   uv run python scripts/evaluate/llm_judge.py --crate {crate} --score /tmp/oxidecoder/judge/
   ```
   This writes `{crate}_accepted.jsonl` with entries scoring >= 7.0 average.

5. Report: "X/Y passed judge (threshold 7.0)"

## Step 5: Compile Check

1. Run compile verification on accepted entries:
   ```bash
   uv run python scripts/evaluate/compile_check.py --crate {crate} --input datasets/{crate}/processed/{crate}_accepted.jsonl
   ```

2. This produces:
   - `compile_passed.jsonl` — entries whose code compiles
   - `compile_failed.jsonl` — entries that failed
   - `compile_report.json` — stats

3. Report: "X/Y compiled successfully"

## Step 6: Save Final Output

1. Copy compile-passed entries to the v4 training directory:
   ```bash
   mkdir -p datasets/{crate}/processed/train_v4/
   cp datasets/{crate}/processed/compile_passed.jsonl datasets/{crate}/processed/train_v4/batch_{N}.jsonl
   ```

2. Restore backup if needed:
   ```bash
   mv /tmp/oxidecoder/train_backup.jsonl datasets/{crate}/processed/train.jsonl
   ```

3. Clean temp files:
   ```bash
   rm -rf /tmp/oxidecoder/gen/* /tmp/oxidecoder/judge/*
   ```

4. Print final summary:
   ```
   === Batch {N} Complete ===
   Generated:  10
   Validated:  X/10
   Judge pass: Y/X
   Compiled:   Z/Y
   Final yield: Z entries (Z/10 = NN%)
   Saved to: datasets/{crate}/processed/train_v4/batch_{N}.jsonl
   Running total: {total} entries for {crate}
   ```

## Step 7: First-Batch Checkpoint

After the FIRST batch only:
1. Show 3 random accepted+compiled entries with their judge scores
2. Show the yield pipeline: generated → validated → judged → compiled
3. **PAUSE and ask user** to confirm quality before continuing
4. If yield < 30%, stop and investigate

## Step 8: Loop Until Target

After user confirms first batch:
1. Repeat Steps 1-6 in batches of 10
2. Track running totals across all batches
3. Stop when target count is reached
4. Alert if any batch has <30% final yield (tighter than before since we have 3 gates now)

## Key Files

| File | Purpose |
|---|---|
| `scripts/generate/generate_batch.py` | Prompt builder (from chunks) + validator |
| `scripts/generate/generate_from_examples.py` | Prompt builder (from real examples) + validator |
| `scripts/generate/api_reference.md` | Verified APIs + hallucination blocklist |
| `scripts/evaluate/llm_judge.py` | Judge prompt builder + score parser |
| `scripts/evaluate/compile_check.py` | Cargo check verification |

## Quality Rules (NON-NEGOTIABLE)

- Every entry must pass ALL 3 gates: JSON validation, LLM judge (>=7.0), compile check
- First batch must be manually approved before scaling
- If yield drops below 30% for any batch, stop immediately
- Use `haiku` model for all sub-agents (generation and judging)
- Each sub-agent writes to its OWN file (prevents concurrent write data loss)
- For **rig**: prefer `from-examples` mode — real code as ground truth avoids hallucinations
- Output goes to `train_v4/` — never overwrite existing data

## Targets

| Crate | Current (curated) | Target | Gap |
|---|---|---|---|
| Rig | 41 | ~600 | ~559 |
| Leptos | 334 | 500 | ~166 |
| Axum | 317 | 500 | ~183 |
