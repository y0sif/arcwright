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
- Leptos: 2,034 validated pairs (v1, high quality ~95%)
- Axum: 54 validated (v1 LLM-judged) + ~17 v3 generated = ~71 pairs
- Rig: ~20 v3 generated pairs (v1/v2 data was nuked — unsalvageable)
- **Total: ~2,125 pairs** — small but clean, ready for scaling
- v3 data in `datasets/{crate}/processed/train_v3/`

### Training History
- **v1**: Gemma 4 E4B, QLoRA, 2 epochs, 3,525 pairs → scored 3.05/10
- **v2**: Gemma 4 E4B, QLoRA r=32, 4 epochs, 4,714 pairs → scored 2.40/10 (REGRESSED)
- v2 regression caused by bad training data from Haiku sub-agents (see Data Quality Rules)
- **v3 cleaning**: All v1/v2 axum+rig data cleaned via regex + LLM judge. Only high-quality entries kept.

### v3 Generation Pipeline (validated, ready to scale)
- `generate_batch.py` builds prompts with API reference + hallucination blocklist
- `llm_judge.py` auto-evaluates on 4 dimensions (correctness, relevance, completeness, specificity)
- **Pass rates**: Axum ~90%, Rig ~90-100% (with filtered chunks from examples/tool/)
- Rig chunks filtered to `examples/` and `tool/` source files (internal provider code causes hallucinations)
- Use `/generate-dataset` skill to run the pipeline
- Target: ~800 entries per crate for balanced ~2,400 total

### Next Steps
- Scale v3 generation to ~800/crate using the validated pipeline
- Retrain with clean data
- See `docs/v2-plan.md` for background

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
