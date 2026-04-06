---
license: gemma
base_model: google/gemma-4-E4B-it
language:
  - en
tags:
  - rust
  - unsloth
  - qlora
  - chatml
  - leptos
  - axum
  - rig
  - code
  - fine-tuned
datasets:
  - y0sif/Arcwright-Leptos
  - y0sif/Arcwright-Axum
  - y0sif/Arcwright-Rig
library_name: transformers
pipeline_tag: text-generation
model-index:
  - name: arcwright-E4B-v1
    results: []
---

# Arcwright-E4B-v1

**A Gemma 4 E4B model fine-tuned for modern Rust web and AI development.**

Arcwright specializes in three fast-moving Rust frameworks that are underrepresented in existing code LLMs:

- **[Leptos](https://github.com/leptos-rs/leptos)** — Reactive web UI framework (signals, components, SSR)
- **[Axum](https://github.com/tokio-rs/axum)** — Web server framework (routing, middleware, extractors)
- **[Rig](https://github.com/0xPlaygrounds/rig)** — AI/LLM framework for Rust (agents, tools, RAG)

Fine-tuned on **3,525 high-quality instruction pairs** generated from real source code using the OSS-Instruct methodology.

## Highlights

- Trained on current API patterns from Leptos 0.7+, Axum 0.7+, and Rig's latest release
- Covers 6 task types: code generation, explanation, bug detection, testing, refactoring, and API usage
- QLoRA fine-tuned — only 0.6% of parameters modified, preserving general capabilities
- Runs on consumer hardware with 4-bit quantization (~7 GB VRAM)

## Quickstart

```python
from unsloth import FastModel

model, tokenizer = FastModel.from_pretrained(
    model_name="y0sif/arcwright-E4B-v1",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastModel.for_inference(model)

messages = [
    {"role": "system", "content": [{"type": "text", "text": "You are an expert Rust programmer specializing in modern Rust web and AI frameworks."}]},
    {"role": "user", "content": [{"type": "text", "text": "How do I create a reactive signal in Leptos and use it in a component?"}]},
]

inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to("cuda")

outputs = model.generate(input_ids=inputs, max_new_tokens=1024, temperature=0.7, do_sample=True)
print(tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True))
```

Or with `transformers` directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("y0sif/arcwright-E4B-v1", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("y0sif/arcwright-E4B-v1")
```

## Prompt Format

Arcwright uses the Gemma 4 chat template. For best results, include a crate-specific system prompt:

```
<bos><|turn>system
You are an expert Rust programmer specializing in the leptos crate and modern Rust development patterns.<turn|>
<|turn>user
Write a Leptos component that displays a counter with increment and decrement buttons.<turn|>
<|turn>model
...
```

### Recommended System Prompts

| Crate | System Prompt |
|-------|--------------|
| Leptos | `You are an expert Rust programmer specializing in the Leptos crate and modern Rust web development patterns.` |
| Axum | `You are an expert Rust programmer specializing in the Axum crate and modern Rust web development patterns.` |
| Rig | `You are an expert Rust programmer specializing in the Rig AI framework and modern Rust development patterns.` |
| General | `You are an expert Rust programmer specializing in modern Rust web and AI frameworks.` |

## Training Details

| Parameter | Value |
|-----------|-------|
| Base model | `google/gemma-4-E4B-it` (12B params, 4.5B active) |
| Method | QLoRA (4-bit NormalFloat + LoRA rank 16) |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Target modules | q, k, v, o, gate, up, down projections |
| Trainable params | 31M / 5.15B (0.60%) |
| Learning rate | 2e-4 (cosine schedule) |
| Optimizer | paged_adamw_8bit |
| Batch size | 2 (effective 8 with gradient accumulation) |
| Epochs | 2 |
| Max sequence length | 2048 |
| Precision | bf16 |
| Hardware | Lightning.ai Studio — NVIDIA L40S (48 GB VRAM) |
| Training time | ~60 minutes |
| Final train loss | 0.85 |
| Final eval loss | 0.88 |

<details>
<summary>Full SFTConfig</summary>

```python
SFTConfig(
    output_dir="checkpoints",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=False,
    bf16=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=3,
    max_seq_length=2048,
    packing=True,
    dataset_text_field="text",
    seed=42,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)
```
</details>

## Dataset

Trained on **3,525 instruction-response pairs** (3,172 train / 353 eval) across three Rust crates:

| Dataset | Crate | Pairs | Focus |
|---------|-------|-------|-------|
| [Arcwright-Leptos](https://huggingface.co/datasets/y0sif/Arcwright-Leptos) | Leptos | 2,034 | Reactive UI, signals, components, SSR |
| [Arcwright-Axum](https://huggingface.co/datasets/y0sif/Arcwright-Axum) | Axum | 715 | HTTP routing, middleware, extractors, state |
| [Arcwright-Rig](https://huggingface.co/datasets/y0sif/Arcwright-Rig) | Rig | 776 | LLM agents, tool use, embeddings, RAG |

### Category Distribution

| Category | Count | % |
|----------|-------|---|
| Code Generation | 1,096 | 31% |
| Code Explanation | 712 | 20% |
| API Usage | 541 | 15% |
| Bug Detection | 378 | 11% |
| Refactoring | 408 | 12% |
| Test Generation | 390 | 11% |

All pairs were generated from real source code using the OSS-Instruct methodology via Claude Code sub-agents, then validated and deduplicated (MinHash, Jaccard threshold 0.7).

## Evaluation

See [RustWebBench-15](https://github.com/y0sif/Arcwright/blob/main/docs/benchmarks.md) — our 15-prompt evaluation suite covering code generation, explanation, API usage, and bug detection across all three frameworks.

## Limitations

- Specialized for Leptos, Axum, and Rig — general Rust or non-Rust tasks may not improve over base Gemma 4
- Training data was generated by an LLM, not verified by a human Rust compiler
- API patterns reflect crate versions at the time of data collection (early 2026)
- Not suitable for safety-critical code without human review

## Acknowledgments

- [Google Gemma](https://ai.google.dev/gemma) for the base model
- [Unsloth](https://unsloth.ai) for efficient QLoRA fine-tuning
- [Lightning.ai](https://lightning.ai) for free GPU compute
- [Strand-Rust-Coder](https://huggingface.co/Fortytwo-Network/Strand-Rust-Coder-14B-v1) for proving Rust-specialized fine-tuning works

## Citation

```bibtex
@misc{arcwright2026,
  title={Arcwright: Fine-tuned Gemma 4 for Rust Web and AI Development},
  author={y0sif},
  year={2026},
  url={https://huggingface.co/y0sif/arcwright-E4B-v1}
}
```

## License

This model is released under the [Gemma license](https://ai.google.dev/gemma/terms). The training datasets are released under Apache 2.0.
