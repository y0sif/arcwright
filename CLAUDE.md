# Arcwright

Fine-tuned Gemma 4 model + open-source Rust datasets for Leptos, Axum, and Rig.

## Quick Reference

```bash
# Install
uv sync --extra dev --extra collect --extra generate

# Lint + format
uv run ruff check .
uv run ruff format .

# Run tests
uv run pytest

# Run a script
uv run python scripts/collect/clone_repos.py
```

## Architecture

```
Data Pipeline:  Collect -> Chunk -> Generate -> Validate/Dedup -> Train -> Evaluate -> Export+Publish
```

### Data Pipeline (Steps 1-4 ✅ Complete)
1. `scripts/collect/` - Clone repos, extract .rs files, chunk with tree-sitter
2. `scripts/generate/` - Instruction pair generation via Claude Code sub-agents
   - `prepare_batches.py` - Chunk selection with category quotas + priority tiers
   - `generate_batch.py` - Prompt building and result validation
   - `oss_instruct.py` - Alternative: Claude/OpenAI API (paid)
3. `scripts/evaluate/` - Validation (`validate_dataset.py`) and dedup (`quality_filter.py`)

### Current Dataset Status
- Leptos: 2,034 validated pairs (v1, high quality)
- Axum: 1,153 validated pairs (v1 715 + v2 438, **v2 needs cleaning**)
- Rig: 1,527 validated pairs (v1 776 + v2 751, **v2 needs cleaning**)
- **Total: 4,714 pairs** — v2 data has quality issues, see below
- Combined files: `datasets/combined_train.jsonl` (4,242) + `combined_test.jsonl` (472)

### Training History
- **v1**: Gemma 4 E4B, QLoRA, 2 epochs, 3,525 pairs → scored 3.05/10
- **v2**: Gemma 4 E4B, QLoRA r=32, 4 epochs, 4,714 pairs → scored 2.40/10 (REGRESSED)
- v2 regression caused by bad training data from Haiku sub-agents (see Data Quality Rules)

### Next Steps
- Clean v2 data (remove hallucinated entries, placeholders, generic filler)
- Retrain with clean data using the v2 notebook hyperparams
- See `docs/v2-plan.md` for full plan

### Datasets
- `datasets/leptos/` - Leptos framework
- `datasets/axum/` - Axum framework
- `datasets/rig/` - Rig AI framework
- Format: ChatML (messages array with system/user/assistant roles)
- Each dataset has `raw/` (collected code) and `processed/` (instruction pairs)

## Data Quality Rules — CRITICAL

These rules exist because v2 training wasted hours and money due to bad data.

### Always provide API reference context when generating training data
- Sub-agents (including Haiku) WILL hallucinate APIs if not given explicit reference material
- The file `scripts/generate/api_reference.md` contains verified API signatures for all 3 crates
- This file MUST be included in every sub-agent prompt — see the `/generate-dataset` skill
- It also lists known hallucinations (fake APIs models commonly invent) as a blocklist
- v2 failed because sub-agents were given code chunks with no API context, so they made up APIs

### Every generated pair MUST be validated before training
- Run `quality_filter.py` — but it only checks length and keywords, not API correctness
- After generation, **spot-check at least 20 random entries per crate** for:
  - Hallucinated APIs (functions/types that don't exist in the crate)
  - Placeholder/template text instead of real code
  - Framework contamination (e.g., Leptos code in Axum responses)
  - Generic Rust that doesn't use the target crate at all
- If more than 5% of spot-checked entries are bad, reject the entire batch

### Rig is the highest-risk crate
- Most models (including Sonnet) have limited knowledge of Rig's API
- Rig training data should be verified against the actual Rig source code in `datasets/rig/raw/`
- Known real Rig APIs: `rig::providers::openai::Client`, `client.agent("model")`, `.preamble()`, `.build()`, `Tool` trait, `EmbeddingsBuilder`, `InMemoryVectorStore`, `.dynamic_context()`
- Known hallucinated APIs: `rig_ai::`, `#[tool]` macro, `EmbeddingModel::from_pretrained()`, `Agent::new()`, `.with_instructions()`

### Dataset balance matters but quality > quantity
- Don't sacrifice quality to hit a target count
- 500 correct pairs beat 1,500 pairs with 30% garbage
- v1 Leptos (2,034 pairs) was high quality; v2 Axum/Rig additions degraded overall quality

## Conventions

- Python 3.10+, managed with `uv`
- Ruff for linting and formatting (line length 100)
- All scripts should be runnable with `uv run python scripts/...`
- Dataset files use JSONL format (one JSON object per line)
- Commit messages: `feat:`, `fix:`, `chore:`, `docs:`, `data:`

## Pre-push Checklist

1. `uv run ruff check .` (zero warnings)
2. `uv run ruff format --check .`
3. `uv run pytest` (all pass)
