# OxideCoder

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
Data Pipeline:  Collect -> Chunk -> Generate -> Validate -> Deduplicate -> Format
Training:       Load 4-bit model -> Add LoRA -> SFTTrainer -> Merge -> Export GGUF
```

### Data Pipeline
1. `scripts/collect/` - Clone repos, extract .rs files and docs
2. `scripts/generate/` - Instruction pair generation:
   - **Primary**: Claude Code skill `/generate-dataset` (free, uses sub-agents)
   - **Alternative**: `oss_instruct.py` via Claude/OpenAI API (paid)
3. `scripts/evaluate/` - Validation (cargo check, LLM-as-judge) and deduplication

### Training
- Done in Google Colab via notebooks in `notebooks/training/`
- Uses Unsloth + QLoRA on Gemma 4 E4B-it
- T4 GPU (15 GB VRAM), fp16, paged_adamw_8bit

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
