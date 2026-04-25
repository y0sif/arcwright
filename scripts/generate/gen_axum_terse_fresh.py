"""Generate fresh terse Axum training entries via OpenRouter (Haiku 4.5).

Track 1B2 second source. Pairs hand-curated user prompts with the explicit
terse system prompt, then has Haiku produce minimal complete examples.

The user prompts target axum sub-topics that are *underrepresented* in the
filtered v3 pool (typed-header extraction, websocket, sse streaming, custom
rejections, etc.) so the fresh examples add coverage rather than duplicate.

Usage:
    uv run python scripts/generate/gen_axum_terse_fresh.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import tiktoken
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = REPO_ROOT / ".env"
DEST_PATH = REPO_ROOT / "datasets" / "axum" / "processed" / "train_v5_terse" / "terse_v1_fresh.jsonl"
RAW_PATH = REPO_ROOT / "datasets" / "axum" / "processed" / "train_v5_terse" / "terse_v1_fresh_raw.jsonl"

# Match TERSE_SYSTEM_PROMPT in build_axum_terse.py
TERSE_SYSTEM_PROMPT = (
    "You are an expert Rust programmer specializing in the axum crate and "
    "modern Rust development patterns. Respond with the minimal complete "
    "example — no project scaffolding, no tests unless asked, no README. "
    "Show the focused snippet (with all needed `use` imports) plus one or "
    "two lines of context explaining the key API."
)

# 20 user prompts covering axum patterns underrepresented in compile_passed.jsonl.
# Categories tag each prompt for downstream balance reporting.
PROMPT_BANK = [
    ("api_usage", "How do I configure a CORS layer in axum so my browser-based frontend can call the API across origins?"),
    ("api_usage", "Show me how to use TypedHeader from axum-extra to extract a custom Authorization header value."),
    ("api_usage", "How do I add a tracing/log layer to an axum Router using tower-http's TraceLayer?"),
    ("api_usage", "How do I serve static files from a directory in axum, with a fallback to index.html for SPA routing?"),
    ("api_usage", "How do I set a request body size limit per route in axum?"),
    ("code_generation", "Write an axum WebSocket echo handler that upgrades the connection and echoes text messages back to the client."),
    ("code_generation", "Build an axum Server-Sent Events (SSE) endpoint that streams a counter every second using axum::response::sse."),
    ("code_generation", "Write an axum handler that returns an HTML response by reading a Tera or hand-built template, including the correct content-type."),
    ("code_generation", "Write an axum endpoint that streams a large file response using a tokio file and StreamBody-style body."),
    ("code_generation", "Build an axum route that takes a JSON body, validates one field, and returns a custom error type that implements IntoResponse."),
    ("code_explanation", "Explain how axum's IntoResponse trait works and why a tuple of (StatusCode, headers, body) automatically becomes a response."),
    ("code_explanation", "Explain the difference between Router::route_layer and Router::layer in axum — when do you reach for each?"),
    ("code_explanation", "Explain how nested Routers compose state via with_state in axum 0.8 — what does Router<S> mean for a sub-router?"),
    ("bug_detection", "Spot the bug: this axum handler takes Json<T> as the FIRST argument instead of the last. Why does that fail to compile, and how do I fix it?"),
    ("bug_detection", "I tried to use Result<Json<User>, StatusCode> as a return type but the compiler rejects it. What's wrong and what's the idiomatic axum fix?"),
    ("refactoring", "Refactor this axum endpoint that hand-builds a JSON response with String concatenation into one that uses Json<Value> properly."),
    ("refactoring", "Refactor this axum route setup that uses unwrap() everywhere into one that returns a proper IntoResponse error type."),
    ("test_generation", "Write a unit test for an axum handler using axum::body::to_bytes and the oneshot tower::ServiceExt trick — no live server."),
    ("test_generation", "Write a test for an axum handler with State by constructing the State directly and calling the handler function in-process."),
    ("api_usage", "How do I extract both Path and Query parameters in a single axum handler?"),
]

OPENROUTER_MODEL = "anthropic/claude-haiku-4.5"
MAX_TOKENS = 800  # hard ceiling per the terse spec


def load_env() -> None:
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def call_haiku(client: OpenAI, user_prompt: str) -> tuple[str | None, float]:
    start = time.time()
    try:
        resp = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=[
                {"role": "system", "content": TERSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.6,
        )
        return resp.choices[0].message.content, time.time() - start
    except Exception as e:
        print(f"    ERROR: {e}")
        return None, time.time() - start


def main():
    load_env()
    if "OPENROUTER_API_KEY" not in os.environ:
        raise SystemExit("OPENROUTER_API_KEY missing from environment")

    enc = tiktoken.get_encoding("cl100k_base")
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    DEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    raw = []
    print(f"Generating {len(PROMPT_BANK)} fresh terse axum entries via {OPENROUTER_MODEL}\n")

    for i, (category, user_prompt) in enumerate(PROMPT_BANK, start=1):
        print(f"  [{i}/{len(PROMPT_BANK)}] {category:<18} {user_prompt[:60]}...", flush=True)
        content, elapsed = call_haiku(client, user_prompt)
        raw.append({
            "category": category,
            "user": user_prompt,
            "assistant": content,
            "elapsed_s": round(elapsed, 2),
            "error": content is None,
        })
        if content is None:
            continue
        toks = len(enc.encode(content))
        print(f"      OK ({elapsed:.1f}s, {toks} tokens)")
        rows.append({
            "messages": [
                {"role": "system", "content": TERSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": content},
            ],
            "category": category,
            "crate": "axum",
            "_v5_track": "1B2_axum_terse",
            "_v5_origin": "haiku_fresh",
            "_assistant_tokens": toks,
        })
        time.sleep(1)  # gentle rate limit

    with open(DEST_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(RAW_PATH, "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {len(rows)} entries -> {DEST_PATH}")
    if rows:
        toks = [r["_assistant_tokens"] for r in rows]
        print(f"Token counts: min={min(toks)}  median={sorted(toks)[len(toks)//2]}  max={max(toks)}")


if __name__ == "__main__":
    main()
