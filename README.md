# Arcwright

Fine-tuned Gemma 4 model and open-source datasets for modern Rust web and AI development.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Datasets](https://img.shields.io/badge/HuggingFace-Datasets-yellow.svg)](https://huggingface.co/y0sif)

Arcwright specializes in three modern Rust frameworks that are rapidly evolving and underrepresented in existing code LLMs: **Leptos** (reactive web framework), **Axum** (web server framework), and **Rig** (AI/LLM framework for Rust). The project produces both open-source instruction datasets and a fine-tuned model based on Google's Gemma 4.

## Why Arcwright?

Existing code LLMs struggle with modern Rust crates because:
- Training data is dominated by Python, JavaScript, and older Rust patterns
- Fast-moving crates like Leptos, Axum, and Rig have APIs that change frequently
- There are no dedicated instruction-tuning datasets for these frameworks

Arcwright fills this gap with high-quality, crate-specific instruction datasets and a fine-tuned model trained on real source code and documentation.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/y0sif/Arcwright.git
cd Arcwright

# Install dependencies (using uv)
uv sync

# Install with dataset collection tools
uv sync --extra collect

# Install with training dependencies (see notebooks/)
uv sync --extra train
```

## Project Structure

```
Arcwright/
├── scripts/
│   ├── collect/          # Data collection from GitHub repos and docs
│   ├── generate/         # Instruction-response pair generation (OSS-Instruct)
│   └── evaluate/         # Model evaluation and benchmarking
├── notebooks/
│   ├── data_generation/  # Notebooks for dataset creation
│   └── training/         # Fine-tuning notebooks (Lightning.ai)
├── datasets/
│   ├── leptos/           # Leptos framework dataset
│   ├── axum/             # Axum framework dataset
│   └── rig/              # Rig AI framework dataset
├── docs/
│   ├── architecture.md   # System design and data pipeline
│   ├── tech-stack.md     # Dependencies and their justifications
│   └── benchmarks.md     # Evaluation results and comparisons
└── assets/               # Branding materials
```

## Datasets

Three open-source instruction-tuning datasets, each focused on a specific Rust crate:

| Dataset | Crate | Focus | Format |
|---------|-------|-------|--------|
| `Arcwright-Leptos` | [Leptos](https://github.com/leptos-rs/leptos) | Reactive web UI, SSR, signals, components | ChatML |
| `Arcwright-Axum` | [Axum](https://github.com/tokio-rs/axum) | HTTP routing, middleware, extractors, state | ChatML |
| `Arcwright-Rig` | [Rig](https://github.com/0xPlaygrounds/rig) | LLM agents, embeddings, vector stores in Rust | ChatML |

Each dataset contains instruction-response pairs across these categories:
- **Code generation** (30-40%): "Write a function that..."
- **Code explanation** (15-20%): "Explain how this code works..."
- **Bug detection** (10-15%): "Find the bug in this code..."
- **Test generation** (10%): "Write tests for this function..."
- **Refactoring** (10%): "Refactor this code to..."
- **API usage** (5-10%): "Show how to use X with Y..."

### Dataset Generation Pipeline

1. **Collect**: Clone target crate repos, extract `.rs` files, docs, and examples
2. **Chunk**: Parse into meaningful units (functions, impl blocks, modules) using tree-sitter
3. **Generate**: Use OSS-Instruct method via Claude Code sub-agents (free) or API calls (paid alternative)
4. **Validate**: Run `cargo check` where possible, LLM-as-judge quality scoring
5. **Deduplicate**: MinHash-based near-deduplication (Jaccard threshold ~0.7)
6. **Format**: Output in ChatML format ready for fine-tuning

**Primary generation method** uses Claude Code directly:
```
/generate-dataset leptos 50
```
See `scripts/generate/README.md` for details on both methods.

## Model

**Base model**: Gemma 4 E4B-it (~12B parameters, ~4.5B active via MoE)
**Method**: QLoRA (4-bit quantization + LoRA adapters) via Unsloth
**Hardware**: Lightning.ai Studio (L40S, 48 GB VRAM)
**Training data**: 3,172 instruction pairs (train) / 353 (eval)

### Training Configuration

| Parameter | Value |
|-----------|-------|
| LoRA rank (r) | 16 |
| LoRA alpha | 16 |
| Target modules | q, k, v, o, gate, up, down projections |
| Learning rate | 2e-4 |
| Optimizer | paged_adamw_8bit |
| Batch size | 4 (effective 16 with grad accumulation) |
| Epochs | 2 |
| Max sequence length | 2048 |
| Precision | bf16 |

### Training Notebooks

- `notebooks/training/arcwright_finetune.ipynb` - Main fine-tuning notebook (Lightning.ai)
- `notebooks/data_generation/generate_pairs.ipynb` - Dataset generation notebook

## Evaluation

We evaluate against:
- **HumanEval** (general code generation baseline)
- **Custom Rust benchmarks** (Leptos/Axum/Rig specific tasks)
- **Qualitative review** of generated code for idiomatic patterns

Results will be published in `docs/benchmarks.md` as training progresses.

## Development

```bash
# Install all dev dependencies
uv sync --extra dev --extra collect --extra generate

# Run linter
uv run ruff check .

# Run formatter
uv run ruff format .

# Run tests
uv run pytest
```

## Roadmap

- [x] Project scaffolding and documentation
- [x] Data collection scripts for Leptos, Axum, Rig
- [x] Instruction pair generation pipeline
- [x] Dataset validation and deduplication
- [x] Fine-tune Gemma 4 E4B on combined dataset
- [ ] Evaluate model and publish benchmarks
- [ ] Upload datasets and model to HuggingFace Hub
- [ ] Export to GGUF for local inference
- [ ] Community feedback and dataset v2

## Acknowledgments

- [Google Gemma](https://ai.google.dev/gemma) for the base model (Apache 2.0)
- [Unsloth](https://unsloth.ai) for efficient fine-tuning on free hardware
- [Strand-Rust-Coder](https://huggingface.co/Fortytwo-Network/Strand-Rust-Coder-14B-v1) for proving Rust-specialized fine-tuning works
- [Strandset-Rust-v1](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1) for the dataset methodology reference

## License

Apache 2.0. See [LICENSE](LICENSE) for details.

Both the datasets and model weights are released under Apache 2.0 for unrestricted use, including commercial applications.
