"""Upload dataset cards (README.md) to HuggingFace dataset repos.

Usage:
    uv run python scripts/evaluate/upload_dataset_cards.py
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

# Load .env
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

DATASETS = {
    "leptos": {
        "repo": "y0sif/Arcwright-Leptos",
        "pairs": 2034,
        "crate_url": "https://github.com/leptos-rs/leptos",
        "description": "Leptos is a reactive web UI framework for Rust with fine-grained reactivity, server-side rendering, and a component model inspired by modern frontend frameworks.",
        "focus": "Reactive signals, components, `view!` macro, server functions, SSR, hydration, routing, and resource management",
        "example_prompt": "Write a Leptos component that displays a counter with increment and decrement buttons using reactive signals.",
    },
    "axum": {
        "repo": "y0sif/Arcwright-Axum",
        "pairs": 715,
        "crate_url": "https://github.com/tokio-rs/axum",
        "description": "Axum is a web application framework built on top of Tokio and Tower, focused on ergonomics and modularity.",
        "focus": "HTTP routing, middleware, extractors (Path, Query, Json, State), error handling, tower layers, and WebSocket support",
        "example_prompt": "Write an Axum web server with a POST /users endpoint that accepts JSON input, validates it, and returns a created user with a generated ID.",
    },
    "rig": {
        "repo": "y0sif/Arcwright-Rig",
        "pairs": 776,
        "crate_url": "https://github.com/0xPlaygrounds/rig",
        "description": "Rig is a Rust library for building LLM-powered applications with support for multiple providers, tool use, embeddings, and RAG pipelines.",
        "focus": "AI agents, tool use / function calling, embeddings, vector stores, RAG pipelines, and multi-provider support (OpenAI, Anthropic)",
        "example_prompt": "Show how to create a basic AI agent with Rig that uses OpenAI as the provider and can respond to user messages.",
    },
}

CATEGORIES = {
    "leptos": {"code_generation": 709, "code_explanation": 364, "api_usage": 320, "bug_detection": 232, "refactoring": 211, "test_generation": 198},
    "axum": {"code_generation": 142, "code_explanation": 174, "api_usage": 112, "bug_detection": 90, "refactoring": 101, "test_generation": 96},
    "rig": {"code_generation": 245, "code_explanation": 174, "api_usage": 109, "bug_detection": 56, "refactoring": 96, "test_generation": 96},
}


def make_card(crate: str, info: dict) -> str:
    cats = CATEGORIES[crate]
    cat_rows = "\n".join(f"| {cat.replace('_', ' ').title()} | {count} | {count * 100 // info['pairs']}% |" for cat, count in cats.items())

    return f"""---
license: apache-2.0
language:
  - en
tags:
  - rust
  - code
  - instruction-tuning
  - {crate}
  - chatml
size_categories:
  - 1K<n<10K
task_categories:
  - text-generation
---

# Arcwright-{crate.capitalize()}

An instruction-tuning dataset for the **[{crate.capitalize()}]({info['crate_url']})** Rust crate, built for the [Arcwright](https://huggingface.co/y0sif/arcwright-E4B-v1) fine-tuned model.

{info['description']}

## Dataset Summary

- **{info['pairs']:,} instruction-response pairs** covering {info['focus'].lower()}
- Generated from real source code using the **OSS-Instruct** methodology via Claude Code sub-agents
- Validated for structural correctness and deduplicated using MinHash (Jaccard threshold 0.7)
- Format: **ChatML** (messages array with system/user/assistant roles)

## Category Distribution

| Category | Count | % |
|----------|-------|---|
{cat_rows}

## Format

Each example is a JSON object with a `messages` array:

```json
{{
  "messages": [
    {{"role": "system", "content": "You are an expert Rust programmer specializing in the {crate} crate and modern Rust development patterns."}},
    {{"role": "user", "content": "{info['example_prompt']}"}},
    {{"role": "assistant", "content": "..."}}
  ],
  "category": "code_generation",
  "crate": "{crate}"
}}
```

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("y0sif/Arcwright-{crate.capitalize()}")
print(dataset["train"][0]["messages"])
```

## Part of Arcwright

This dataset is one of three crate-specific datasets used to train [Arcwright-E4B-v1](https://huggingface.co/y0sif/arcwright-E4B-v1):

| Dataset | Crate | Pairs |
|---------|-------|-------|
| **[Arcwright-Leptos](https://huggingface.co/datasets/y0sif/Arcwright-Leptos)** | Leptos | 2,034 |
| **[Arcwright-Axum](https://huggingface.co/datasets/y0sif/Arcwright-Axum)** | Axum | 715 |
| **[Arcwright-Rig](https://huggingface.co/datasets/y0sif/Arcwright-Rig)** | Rig | 776 |

## Source

All instruction pairs were generated from source code in the [{crate.capitalize()} repository]({info['crate_url']}). Code was chunked using tree-sitter into meaningful units (functions, impl blocks, modules), then used as seed material for instruction generation.

## License

Apache 2.0
"""


def main():
    api = HfApi()

    for crate, info in DATASETS.items():
        print(f"Uploading card for {info['repo']}...", end=" ")
        card = make_card(crate, info)

        api.upload_file(
            path_or_fileobj=card.encode(),
            path_in_repo="README.md",
            repo_id=info["repo"],
            repo_type="dataset",
            commit_message=f"Add dataset card for Arcwright-{crate.capitalize()}",
        )
        print("Done")

    print("\nAll dataset cards uploaded!")


if __name__ == "__main__":
    main()
