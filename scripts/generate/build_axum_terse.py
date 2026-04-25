"""Build the v5 Axum terse training set (Track 1B2).

Curates 50-80 axum entries with COMPLETE-but-SHORTER assistant responses
(<800 tokens) and rewrites the system prompt so the model learns to produce
focused snippet + brief context — not full project scaffolding.

Source: ``datasets/axum/processed/compile_passed.jsonl`` (317 compile-verified
entries from the v3 pipeline). All are already <800 tokens; we balance by
category and bias toward the 400-700 token band so the target median lands
in the requested range.

Usage:
    uv run python scripts/generate/build_axum_terse.py \
        --target 80 --out terse_v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import tiktoken

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_PATH = REPO_ROOT / "datasets" / "axum" / "processed" / "compile_passed.jsonl"
DEST_DIR = REPO_ROOT / "datasets" / "axum" / "processed" / "train_v5_terse"

TERSE_SYSTEM_PROMPT = (
    "You are an expert Rust programmer specializing in the axum crate and "
    "modern Rust development patterns. Respond with the minimal complete "
    "example — no project scaffolding, no tests unless asked, no README. "
    "Show the focused snippet (with all needed `use` imports) plus one or "
    "two lines of context explaining the key API."
)

# Per-category target counts when target=80. Scaled proportionally for other targets.
CATEGORY_QUOTA_AT_80 = {
    "code_generation": 24,
    "api_usage": 18,
    "code_explanation": 12,
    "test_generation": 10,
    "refactoring": 8,
    "bug_detection": 8,
}


def load_pool(enc) -> list[dict]:
    entries = []
    for line in SRC_PATH.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        for m in e.get("messages", []):
            if m["role"] == "assistant":
                e["_assistant_tokens"] = len(enc.encode(m["content"]))
                break
        entries.append(e)
    return entries


def has_meaningful_code(entry: dict) -> bool:
    """Reject entries whose assistant content lacks a fenced rust block of any
    substance. compile_passed already enforces this, but we keep a fast guard."""
    for m in entry.get("messages", []):
        if m["role"] == "assistant":
            content = m["content"]
            return "```" in content and content.count("\n") >= 4
    return False


def select_balanced(pool: list[dict], target: int, rng: random.Random) -> list[dict]:
    """Select ``target`` entries balanced across categories, biased toward
    longer (but still <800 token) responses to hit a 400-700 median.

    We sort within each category by token count descending and round-robin
    through categories until quotas fill, falling back to a free pool when
    a category runs out."""
    quotas = scale_quotas(target)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for e in pool:
        if not has_meaningful_code(e):
            continue
        by_cat[e.get("category", "unknown")].append(e)

    # Within each category, sort descending by token count so the longest
    # (most substantive) terse entries get picked first. That pulls the
    # median up toward the 400-700 target.
    for cat, items in by_cat.items():
        items.sort(key=lambda x: x["_assistant_tokens"], reverse=True)

    chosen: list[dict] = []
    leftovers: list[dict] = []
    for cat, want in quotas.items():
        avail = by_cat.get(cat, [])
        chosen.extend(avail[:want])
        leftovers.extend(avail[want:])

    # Top up with leftovers (longest first) if we under-filled any category.
    leftovers.sort(key=lambda x: x["_assistant_tokens"], reverse=True)
    deficit = target - len(chosen)
    if deficit > 0:
        chosen.extend(leftovers[:deficit])

    rng.shuffle(chosen)
    return chosen[:target]


def scale_quotas(target: int) -> dict[str, int]:
    """Scale CATEGORY_QUOTA_AT_80 to the requested target, rounding to int and
    repairing any rounding drift on the largest category."""
    total_at_80 = sum(CATEGORY_QUOTA_AT_80.values())
    raw = {k: target * v / total_at_80 for k, v in CATEGORY_QUOTA_AT_80.items()}
    quotas = {k: int(round(v)) for k, v in raw.items()}
    drift = target - sum(quotas.values())
    if drift != 0:
        # Apply drift to the largest category.
        biggest = max(quotas, key=quotas.get)
        quotas[biggest] += drift
    return quotas


def rewrite_entry(entry: dict) -> dict:
    """Return a new entry with the terse system prompt and provenance metadata."""
    new_messages = []
    seen_system = False
    for m in entry["messages"]:
        if m["role"] == "system" and not seen_system:
            new_messages.append({"role": "system", "content": TERSE_SYSTEM_PROMPT})
            seen_system = True
        else:
            new_messages.append({"role": m["role"], "content": m["content"]})
    if not seen_system:
        new_messages.insert(0, {"role": "system", "content": TERSE_SYSTEM_PROMPT})

    return {
        "messages": new_messages,
        "category": entry.get("category", "unknown"),
        "crate": "axum",
        "source": entry.get("source"),
        "_v5_track": "1B2_axum_terse",
        "_v5_origin": "v3_filter",
        "_assistant_tokens": entry["_assistant_tokens"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=80)
    ap.add_argument("--out", default="terse_v1.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    enc = tiktoken.get_encoding("cl100k_base")
    rng = random.Random(args.seed)

    pool = load_pool(enc)
    print(f"Pool: {len(pool)} compile_passed axum entries")

    selected = select_balanced(pool, args.target, rng)
    toks = [e["_assistant_tokens"] for e in selected]
    cats = defaultdict(int)
    for e in selected:
        cats[e.get("category", "unknown")] += 1

    print(f"Selected: {len(selected)} entries")
    print(f"Token counts (cl100k proxy): min={min(toks)}  median={median(toks):.0f}  max={max(toks)}")
    print("By category:")
    for c, n in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {c}: {n}")

    rewritten = [rewrite_entry(e) for e in selected]

    if args.dry_run:
        print("\n[dry-run] First entry preview:")
        print(json.dumps(rewritten[0], indent=2)[:1200])
        return

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEST_DIR / args.out
    with open(out_path, "w") as f:
        for e in rewritten:
            f.write(json.dumps(e) + "\n")
    print(f"\nWrote {len(rewritten)} entries to {out_path}")


if __name__ == "__main__":
    main()
