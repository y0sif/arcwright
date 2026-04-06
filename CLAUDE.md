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
- Leptos: 2,034 validated pairs
- Axum: 715 validated pairs
- Rig: 776 validated pairs
- **Total: 3,525 pairs** ready for training

### Next Steps (Steps 6-8)
6. Fine-tuning: Lightning.ai + Unsloth + QLoRA on Gemma 4 E4B-it (L40S GPU, bf16)
7. Evaluation: Qualitative prompts + Rust-specific benchmarks
8. Export + Publish: Upload datasets + model to HuggingFace, GGUF export

### Datasets
- `datasets/leptos/` - Leptos framework
- `datasets/axum/` - Axum framework
- `datasets/rig/` - Rig AI framework
- Format: ChatML (messages array with system/user/assistant roles)
- Each dataset has `raw/` (collected code) and `processed/` (instruction pairs)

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
