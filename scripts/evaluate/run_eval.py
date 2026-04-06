"""Evaluate models on Rust-specific prompts via OpenRouter.

Runs eval prompts against Haiku 4.5 and Gemini 3.0 Flash, saves results.
Arcwright results come from the Kaggle notebook separately.

Usage:
    uv run python scripts/evaluate/run_eval.py
    uv run python scripts/evaluate/run_eval.py --model haiku
    uv run python scripts/evaluate/run_eval.py --model gemini
    uv run python scripts/evaluate/run_eval.py --crate leptos
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI

# Load .env
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

MODELS = {
    "haiku": "anthropic/claude-haiku-4.5",
    "gemini": "google/gemini-2.5-flash",
    "gemma3n": "google/gemma-3n-e4b-it",
    "qwen25coder": "qwen/qwen2.5-coder-7b-instruct",
    "qwen3coder": "qwen/qwen3-coder-30b-a3b-instruct",
    "qwen3": "qwen/qwen3-8b",
    "llama": "meta-llama/llama-3.1-8b-instruct",
}

SYSTEM_PROMPTS = {
    "leptos": "You are an expert Rust programmer specializing in the Leptos crate and modern Rust web development patterns.",
    "axum": "You are an expert Rust programmer specializing in the Axum crate and modern Rust web development patterns.",
    "rig": "You are an expert Rust programmer specializing in the Rig AI framework and modern Rust development patterns.",
}

EVAL_DIR = Path(__file__).parent
PROMPTS_PATH = EVAL_DIR / "eval_prompts.json"
RESULTS_DIR = EVAL_DIR / "results"


def load_prompts(crate_filter: str | None = None) -> list[dict]:
    with open(PROMPTS_PATH) as f:
        prompts = json.load(f)
    if crate_filter:
        prompts = [p for p in prompts if p["crate"] == crate_filter]
    return prompts


def run_inference(client: OpenAI, model_id: str, prompt: dict) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt["crate"]]},
        {"role": "user", "content": prompt["prompt"]},
    ]

    start = time.time()
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_tokens=1024,
            temperature=0.7,
        )
        content = response.choices[0].message.content
        elapsed = time.time() - start
        return {
            "model": model_id,
            "prompt_id": prompt["id"],
            "crate": prompt["crate"],
            "category": prompt["category"],
            "prompt": prompt["prompt"],
            "response": content,
            "time_seconds": round(elapsed, 2),
            "error": None,
        }
    except Exception as e:
        elapsed = time.time() - start
        return {
            "model": model_id,
            "prompt_id": prompt["id"],
            "crate": prompt["crate"],
            "category": prompt["category"],
            "prompt": prompt["prompt"],
            "response": None,
            "time_seconds": round(elapsed, 2),
            "error": str(e),
        }


def run_eval(model_keys: list[str], crate_filter: str | None = None) -> list[dict]:
    prompts = load_prompts(crate_filter)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    results = []

    for key in model_keys:
        model_id = MODELS[key]
        print(f"\n--- {model_id} ---", flush=True)

        for i, prompt in enumerate(prompts):
            print(f"  [{i + 1}/{len(prompts)}] {prompt['id']} ({prompt['category']})...", end=" ", flush=True)
            result = run_inference(client, model_id, prompt)

            if result["error"]:
                print(f"ERROR: {result['error'][:80]}", flush=True)
            else:
                print(f"OK ({result['time_seconds']}s, {len(result['response'])} chars)", flush=True)

            results.append(result)
            time.sleep(2)  # Rate limit: 2s between calls

    return results


def save_results(results: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"eval_openrouter_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")
    return output_path


def print_summary(results: list[dict]) -> None:
    models = sorted(set(r["model"] for r in results))

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    for model in models:
        model_results = [r for r in results if r["model"] == model]
        successes = [r for r in model_results if r["error"] is None]
        errors = [r for r in model_results if r["error"] is not None]

        print(f"\n{model}:")
        print(f"  Success: {len(successes)}/{len(model_results)}")
        if successes:
            avg_time = sum(r["time_seconds"] for r in successes) / len(successes)
            avg_len = sum(len(r["response"]) for r in successes) / len(successes)
            print(f"  Avg response time: {avg_time:.1f}s")
            print(f"  Avg response length: {avg_len:.0f} chars")
        if errors:
            print(f"  Errors: {len(errors)}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate models via OpenRouter")
    parser.add_argument(
        "--model",
        choices=["all", "small"] + list(MODELS.keys()),
        default="all",
        help="'all' runs all models, 'small' runs only small/peer models",
    )
    parser.add_argument(
        "--crate",
        choices=["leptos", "axum", "rig"],
        default=None,
    )
    args = parser.parse_args()

    SMALL_MODELS = ["gemma3n", "qwen25coder", "qwen3coder", "qwen3", "llama"]
    if args.model == "all":
        model_keys = list(MODELS.keys())
    elif args.model == "small":
        model_keys = SMALL_MODELS
    else:
        model_keys = [args.model]

    results = run_eval(model_keys, args.crate)
    output_path = save_results(results)
    print_summary(results)

    print(f"\nNext: Run Arcwright eval on Kaggle, then judge with:")
    print(f"  uv run python scripts/evaluate/judge_eval.py")


if __name__ == "__main__":
    main()
