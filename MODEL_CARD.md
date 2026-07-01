# Arcwright

**A Gemma 4 E4B model fine-tuned for modern Rust web and AI development (Leptos, Axum, Rig).**

> The canonical, always-current model card lives on Hugging Face:
> **https://huggingface.co/y0sif/Arcwright**
> This file is a mirror of the published highlights for convenience.

- **Model:** [`y0sif/Arcwright`](https://huggingface.co/y0sif/Arcwright) (LoRA-only variant: [`y0sif/Arcwright-LoRA`](https://huggingface.co/y0sif/Arcwright-LoRA))
- **Base model:** `unsloth/gemma-4-E4B-it` (Gemma 4 E4B — ~12B params, ~4.5B active via MoE)
- **Method:** QLoRA (4-bit NormalFloat + LoRA)
- **License:** [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for the weights; training datasets are Apache 2.0

## Frameworks

- **[Leptos](https://github.com/leptos-rs/leptos)** — reactive web UI (signals, components, SSR)
- **[Axum](https://github.com/tokio-rs/axum)** — web server (routing, middleware, extractors)
- **[Rig](https://github.com/0xPlaygrounds/rig)** — AI/LLM framework for Rust (agents, tools, RAG)

## Training (published v4)

| Parameter | Value |
|-----------|-------|
| Base model | `unsloth/gemma-4-E4B-it` |
| Method | QLoRA (4-bit) |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Learning rate | 5e-5 |
| Epochs | 1 |
| Precision | bf16 |

## Dataset

Trained on [`y0sif/Arcwright-v4-Combined`](https://huggingface.co/datasets/y0sif/Arcwright-v4-Combined) — ~1,010 train / 109 eval instruction–response pairs, built with a 3-gate quality pipeline (sub-agent generation → LLM judge, threshold 7.0 → `cargo check` compile verification):

| Source | Pairs |
|--------|-------|
| Leptos | 334 |
| Axum | 317 |
| Rig (compile-verified) | 158 |
| General Rust (replay buffer) | 307 |

## Evaluation — RustWebBench-15

A custom 15-prompt suite (5 per crate), AI-judged on correctness, completeness, idiomatic Rust, crate knowledge, and explanation quality.

| Model | Overall |
|-------|:-------:|
| **Arcwright** | **6.87** |
| Claude Haiku 4.5 | 6.73 |
| Gemma 4 26B-A4B | 6.59 |
| Gemini 2.5 Flash | 5.96 |

Arcwright per-framework: Leptos **8.40**, Axum **8.28**, Rig **3.92**. It ranks #1 overall on RustWebBench-15 in this project's own evaluation. See the repository `docs`/`scripts/evaluate/results/` and the [benchmark section of the README](README.md#evaluation--rustwebbench-15) for methodology and the honest caveats about a self-authored, AI-judged benchmark.

## Limitations

- Specialized for Leptos, Axum, and Rig — general or non-Rust tasks may not improve over base Gemma 4.
- Rig performance (3.92) trails competitors: it has the smallest dataset and the most niche API surface.
- API patterns reflect crate versions at data-collection time (early 2026).
- Not suitable for safety-critical code without human review.

## Citation

```bibtex
@misc{arcwright2026,
  title  = {Arcwright: Fine-tuned Gemma 4 for Rust Web and AI Development},
  author = {y0sif},
  year   = {2026},
  url    = {https://huggingface.co/y0sif/Arcwright}
}
```
