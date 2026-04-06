# Eval Judge Instructions

Judge each model's response to the 15 Rust eval prompts. This is meant to be run by Claude Code sub-agents.

## How to Run

1. Make sure all result files are in `scripts/evaluate/results/`:
   - `eval_openrouter_*.json` — Haiku 4.5 and Gemini 2.5 Flash results
   - `arcwright_results.json` — Arcwright results from Kaggle

2. Ask Claude Code to judge. Example prompt:

```
Read the eval prompts from scripts/evaluate/eval_prompts.json and all result files in scripts/evaluate/results/. 
For each of the 15 prompts, launch a sub-agent that:

1. Reads the prompt and its key_expectations
2. Reads each model's response for that prompt
3. Scores each response on these criteria (1-10 scale):
   - **Correctness**: Does the code compile? Are the APIs real and current?
   - **Completeness**: Does it cover all key_expectations? Is it a full working example?
   - **Idiomatic Rust**: Proper error handling, ownership, lifetimes, no anti-patterns?
   - **Crate Knowledge**: Does it use the correct, current APIs for Leptos/Axum/Rig?
   - **Explanation Quality**: Is the reasoning clear and technically accurate?
4. Gives a brief justification for each score
5. Returns structured results

After all 15 sub-agents complete, aggregate scores by:
- Overall average per model
- Average per crate (leptos, axum, rig) per model
- Average per category (code_generation, code_explanation, api_usage, bug_detection) per model

Write the final results to docs/benchmarks.md using the template style already there.
```

## Scoring Rubric

| Score | Meaning |
|-------|---------|
| 9-10 | Production-ready, correct, idiomatic, complete |
| 7-8 | Good with minor issues (missing imports, slightly outdated API) |
| 5-6 | Functional but has notable gaps or uses deprecated patterns |
| 3-4 | Partially correct but significant errors or hallucinated APIs |
| 1-2 | Fundamentally wrong, won't compile, or completely off-topic |

## Key Things to Watch For

- **Leptos**: Does it use Leptos 0.7+ API (signals, `#[component]`, `view!`)? Or older 0.5/0.6 patterns?
- **Axum**: Does it use Axum 0.7+ API (`Router`, `State`, extractors)? Or pre-0.7 patterns?
- **Rig**: Does it actually know Rig's real API (`rig::providers::openai`, `Agent`, `Tool` trait)? Or is it hallucinating?
- Rig is the hardest — most models have never seen it in training. This is where Arcwright should shine.
