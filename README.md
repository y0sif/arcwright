# Arcwright

**An open pipeline that builds instruction datasets and fine-tunes Gemma 4 for modern Rust frameworks — Leptos, Axum, and Rig — that mainstream code LLMs handle poorly.**

[![License](https://img.shields.io/badge/Code-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-y0sif%2FArcwright-yellow.svg)](https://huggingface.co/y0sif/Arcwright)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Arcwright--v4--Combined-yellow.svg)](https://huggingface.co/datasets/y0sif/Arcwright-v4-Combined)

Arcwright is an end-to-end, reproducible pipeline: it collects real Rust source with **tree-sitter** + scraping, generates instruction–response pairs, filters them through a **3-gate quality pipeline** (LLM judge + `cargo check` compile verification), fine-tunes **Gemma 4 E4B** with QLoRA, and evaluates the result on a custom multi-judge benchmark, **RustWebBench-15**.

The fine-tuned model and datasets are published on Hugging Face:

| Artifact | Link |
|----------|------|
| Fine-tuned model | https://huggingface.co/y0sif/Arcwright |
| LoRA adapter only | https://huggingface.co/y0sif/Arcwright-LoRA |
| Combined dataset (v4) | https://huggingface.co/datasets/y0sif/Arcwright-v4-Combined |
| Combined dataset (v5) | https://huggingface.co/datasets/y0sif/Arcwright-v5-Combined |
| Per-crate datasets | [Leptos](https://huggingface.co/datasets/y0sif/Arcwright-Leptos) · [Axum](https://huggingface.co/datasets/y0sif/Arcwright-Axum) · [Rig](https://huggingface.co/datasets/y0sif/Arcwright-Rig) |

> The canonical, always-up-to-date model card lives on the [Hugging Face model page](https://huggingface.co/y0sif/Arcwright). This repository holds the data pipeline, evaluation harness, and training notebooks that produced it.

## Why Arcwright?

Existing code LLMs struggle with fast-moving Rust crates because:

- Training data is dominated by Python, JavaScript, and older Rust patterns.
- Crates like Leptos, Axum, and Rig ship frequent breaking API changes, so models regurgitate deprecated 2023-era patterns or hallucinate APIs.
- There are no dedicated instruction-tuning datasets for these frameworks.

Arcwright targets exactly this gap with crate-specific, compile-verified instruction data and a small fine-tuned model that runs on consumer hardware.

### Frameworks targeted

| Crate | Domain | Focus |
|-------|--------|-------|
| **[Leptos](https://github.com/leptos-rs/leptos)** | Reactive web UI | Signals, components, SSR, `view!` macro |
| **[Axum](https://github.com/tokio-rs/axum)** | Web server | Routing, middleware, extractors, shared state |
| **[Rig](https://github.com/0xPlaygrounds/rig)** | AI / LLM apps in Rust | Agents, tools, embeddings, RAG, vector stores |

## The Model

- **Base model:** `unsloth/gemma-4-E4B-it` (Gemma 4 E4B — ~12B params, ~4.5B active via MoE)
- **Method:** QLoRA (4-bit NormalFloat + LoRA) via [Unsloth](https://unsloth.ai)
- **Config (published v4):** LoRA rank 8, alpha 16, learning rate 5e-5, 1 epoch, bf16
- **Runs in ~7 GB VRAM** with 4-bit quantization

Full training details, prompt format, and recommended system prompts are on the [Hugging Face model card](https://huggingface.co/y0sif/Arcwright).

## Data Pipeline

```
Collect → Chunk → Generate → Judge → Compile-check → Dedup → Format → Train → Evaluate → Publish
```

1. **Collect** (`scripts/collect/`) — clone target crate repos and scrape docs/examples; extract `.rs` sources.
2. **Chunk** (`scripts/collect/chunk_code.py`) — parse into meaningful units (functions, `impl` blocks, modules) with **tree-sitter** (`tree-sitter-rust`).
3. **Generate** (`scripts/generate/`) — build instruction–response pairs with the OSS-Instruct method, driven by Claude Code sub-agents (free) or the Anthropic/OpenAI API (paid). Every prompt is grounded with a verified API reference + a hallucination blocklist.
4. **Judge** (`scripts/evaluate/llm_judge.py`) — LLM-as-judge scores each pair on correctness, relevance, completeness, and specificity; entries below a **7.0** threshold are dropped.
5. **Compile-check** (`scripts/evaluate/compile_check.py`) — code snippets are run through `cargo check` so only compile-verified samples survive.
6. **Deduplicate** (`scripts/evaluate/quality_filter.py`) — MinHash near-dedup (Jaccard ≈ 0.7).
7. **Format** — emit ChatML (`system` / `user` / `assistant`) ready for fine-tuning.

This is the **3-gate quality pipeline**: sub-agent generation → LLM judge (≥ 7.0) → `cargo check` compile verification.

### Datasets

The published model was trained on **[Arcwright-v4-Combined](https://huggingface.co/datasets/y0sif/Arcwright-v4-Combined)** (~1,010 train / 109 eval pairs):

| Source | Pairs | Notes |
|--------|-------|-------|
| Leptos | 334 | Reactive UI, signals, components, SSR |
| Axum | 317 | HTTP routing, middleware, extractors, state |
| Rig | 158 | Compile-verified LLM-agent / RAG code |
| General Rust | 307 | Replay buffer to preserve base Rust ability |

Each pair falls into one of six task types: code generation, code explanation, API usage, bug detection, refactoring, and test generation. Per-crate datasets are published separately (linked above), and a newer [v5 combined set](https://huggingface.co/datasets/y0sif/Arcwright-v5-Combined) is also available.

## Evaluation — RustWebBench-15

**RustWebBench-15** is a custom, 15-prompt evaluation suite (5 prompts each for Leptos, Axum, and Rig) spanning code generation, explanation, API usage, and bug detection. Each response is scored 1–10 by an AI judge across five criteria — **correctness, completeness, idiomatic Rust, crate knowledge, and explanation quality** (temperature 0.7, max 1024 tokens). Prompts live in `scripts/evaluate/eval_prompts.json`; all responses and judge scores are in `scripts/evaluate/results/`.

Overall scores for the published model vs. reference models, **per this project's own eval**:

| Model | Overall (1–10) |
|-------|:--------------:|
| **Arcwright (this model)** | **6.87** |
| Claude Haiku 4.5 | 6.73 |
| Gemma 4 26B-A4B | 6.59 |
| Gemini 2.5 Flash | 5.96 |

Arcwright's per-framework scores: **Leptos 8.40**, **Axum 8.28**, **Rig 3.92**. It ranks **#1 overall on RustWebBench-15 in this project's evaluation** — narrowly ahead of a frontier API model and a much larger Gemma variant on the Leptos/Axum tasks, while Rig (the smallest, most niche dataset) remains the hardest category for every model.

> **Honest caveat:** RustWebBench-15 was designed by the same author who trained the model — the frameworks, prompts, competitors, and (AI) judge were all chosen here. Treat the numbers accordingly. That said, the prompts are genuine real-world tasks, the rubric is applied consistently, and every prompt, response, and score is public in this repo so you can re-judge them yourself.

## Stack

- **Data:** `tree-sitter` / `tree-sitter-rust`, `gitpython`, `beautifulsoup4`, `httpx`
- **Generation & judging:** Claude Code sub-agents, `anthropic`, `openai`
- **Compile verification:** the Rust toolchain (`cargo check`)
- **Fine-tuning:** [Unsloth](https://unsloth.ai), `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `torch`
- **Publishing / tracking:** `huggingface-hub`, `datasets`, `wandb`
- **Tooling:** [`uv`](https://docs.astral.sh/uv/) for env/deps, `ruff` (lint + format), `pytest`
- **Compute:** fine-tuning on Lightning.ai / Kaggle GPUs; evaluation via OpenRouter for competitor models

## Repository Structure

```
arcwright/
├── scripts/
│   ├── collect/     # clone repos, scrape docs, tree-sitter chunking
│   ├── generate/    # OSS-Instruct pair generation + API reference / blocklist
│   └── evaluate/    # LLM judge, cargo compile-check, dedup, RustWebBench-15 harness + results/
├── notebooks/
│   ├── training/    # QLoRA fine-tuning + publish notebooks (Unsloth)
│   └── eval/        # model evaluation notebooks (Kaggle / Colab)
├── datasets/        # curated ChatML instruction data (per-crate + combined)
├── tests/           # pytest checks for the dataset + compile tooling
└── pyproject.toml
```

## Quick Start

```bash
git clone https://github.com/y0sif/arcwright.git
cd arcwright

# Base install (uv)
uv sync

# Add optional extras as needed
uv sync --extra collect      # tree-sitter + scraping tools
uv sync --extra generate     # generation via Anthropic/OpenAI API
uv sync --extra train        # Unsloth / PEFT / TRL / bitsandbytes / transformers
uv sync --extra dev          # ruff + pytest
```

### Reproduce the pipeline

```bash
# 1. Collect & chunk a crate
uv run python scripts/collect/clone_repos.py --crate leptos
uv run python scripts/collect/chunk_code.py  --crate leptos

# 2. Generate instruction pairs
#    Primary (free): the /generate-dataset Claude Code skill, e.g. /generate-dataset leptos 50
#    Alternative (paid API):
uv run python scripts/generate/oss_instruct.py --crate leptos --provider anthropic --limit 100

# 3. Judge, compile-check, validate & dedup
uv run python scripts/evaluate/llm_judge.py
uv run python scripts/evaluate/compile_check.py
uv run python scripts/evaluate/validate_dataset.py

# 4. Fine-tune — see notebooks/training/ (Unsloth QLoRA on a GPU)

# 5. Evaluate on RustWebBench-15
uv run python scripts/evaluate/run_eval.py          # competitor models (needs OPENROUTER_API_KEY)
# Arcwright itself: run notebooks/eval/ on a GPU, then judge via scripts/evaluate/JUDGE_INSTRUCTIONS.md
```

See `scripts/generate/README.md` for both generation methods in detail.

### Configuration

Copy `.env.example` to `.env` and fill in the keys you need (`HF_TOKEN`, plus an `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` depending on which step you run). **`.env` is gitignored — never commit real tokens.**

## Development

```bash
uv sync --extra dev --extra collect --extra generate
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Roadmap

- [x] Data collection (tree-sitter + scraping) for Leptos, Axum, Rig
- [x] OSS-Instruct generation pipeline
- [x] 3-gate quality pipeline (LLM judge + `cargo check`) and MinHash dedup
- [x] Fine-tune Gemma 4 E4B (QLoRA) and publish model + datasets to Hugging Face
- [x] RustWebBench-15 multi-judge evaluation
- [x] GGUF export for local inference (Ollama / llama.cpp)
- [ ] Expand the Rig dataset — the weakest evaluated category
- [ ] Human-verified compile checks across the full dataset

## Acknowledgments

- [Google Gemma](https://ai.google.dev/gemma) for the base model
- [Unsloth](https://unsloth.ai) for efficient QLoRA fine-tuning
- [Lightning.ai](https://lightning.ai) and Kaggle for GPU compute
- [Strand-Rust-Coder](https://huggingface.co/Fortytwo-Network/Strand-Rust-Coder-14B-v1) and [Strandset-Rust-v1](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1) for proving Rust-specialized fine-tuning works and for methodology reference

## License

The **code and datasets** in this repository are released under **Apache 2.0** (see [LICENSE](LICENSE)). The **fine-tuned model weights** inherit the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), as noted on the Hugging Face model card.
