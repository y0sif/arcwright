#!/usr/bin/env python3
"""Combine v4 carryover + v5 new entries → train/test split → push to HF.

Usage:
    uv run python scripts/generate/combine_v5.py             # local only (dry run on push)
    uv run python scripts/generate/combine_v5.py --push      # also push to HF

Push target: y0sif/Arcwright-v5-Combined (override with --repo-id).
The HF push step requires `HF_TOKEN` env or a prior `huggingface-cli login`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "datasets" / "combined" / "v5"
HF_REPO_ID = "y0sif/Arcwright-v5-Combined"
SEED = 42
TEST_FRAC = 0.10

# (crate, path, label) — `crate` is the stratification key; the entry's own
# `crate` field is preserved as-is in the published record.
SOURCES: list[tuple[str, Path, str]] = [
    # Leptos: 334 v4 carryover + 43 v5 corrections = 377
    ("leptos", REPO_ROOT / "datasets/leptos/processed/train_curated.jsonl", "v4_curated"),
    (
        "leptos",
        REPO_ROOT / "datasets/leptos/processed/train_v5_corrections/corrections.jsonl",
        "v5_corrections",
    ),
    # Axum: 317 v4 carryover + 79 v5 terse = 396
    ("axum", REPO_ROOT / "datasets/axum/processed/train_curated.jsonl", "v4_curated"),
    (
        "axum",
        REPO_ROOT / "datasets/axum/processed/train_v5_terse/terse_v1.jsonl",
        "v5_terse",
    ),
    # Rig: 158 v4 carryover + 113 multiturn + 66 hardneg + 22 chunked = 359
    ("rig", REPO_ROOT / "datasets/rig/processed/train_curated.jsonl", "v4_curated"),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_multiturn/batch_000.jsonl",
        "v5_multiturn",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_multiturn/batch_001.jsonl",
        "v5_multiturn",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_multiturn/batch_002.jsonl",
        "v5_multiturn",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_multiturn/batch_003.jsonl",
        "v5_multiturn",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_hardneg/hardneg.jsonl",
        "v5_hardneg",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_chunked/batch_001.jsonl",
        "v5_chunked",
    ),
    (
        "rig",
        REPO_ROOT / "datasets/rig/processed/train_v5_chunked/batch_002.jsonl",
        "v5_chunked",
    ),
    # General Rust replay buffer (Strandset): 307 entries
    (
        "general_rust",
        REPO_ROOT / "datasets/general_rust/processed/train_strandset.jsonl",
        "v4_strandset",
    ),
]

EXPECTED_TOTALS = {"leptos": 377, "axum": 396, "rig": 359, "general_rust": 307}


def fingerprint(messages: list[dict]) -> str:
    """Stable hash of (user prompts + assistant contents) for dedup."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(seg.get("text", "") for seg in content if isinstance(seg, dict))
        parts.append(f"{role}|{content.strip()}")
    return hashlib.sha256("\n---\n".join(parts).encode("utf-8")).hexdigest()


def load_all() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    by_crate: dict[str, list[dict]] = defaultdict(list)
    src_counts: dict[str, dict] = defaultdict(lambda: Counter())
    for stratum, path, label in SOURCES:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                entry["_split_crate"] = stratum
                entry["_v5_source"] = label
                by_crate[stratum].append(entry)
                src_counts[stratum][label] += 1
    return by_crate, src_counts


def dedup(by_crate: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Dedupe within each stratum on (user+assistant) message hash. Keep first."""
    out: dict[str, list[dict]] = {}
    dropped: dict[str, int] = {}
    for stratum, entries in by_crate.items():
        seen: set[str] = set()
        kept: list[dict] = []
        for e in entries:
            fp = fingerprint(e.get("messages", []))
            if fp in seen:
                continue
            seen.add(fp)
            kept.append(e)
        out[stratum] = kept
        dropped[stratum] = len(entries) - len(kept)
    return out, dropped


def split(by_crate: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    train: list[dict] = []
    test: list[dict] = []
    for entries in by_crate.values():
        idx = list(range(len(entries)))
        rng.shuffle(idx)
        n_test = max(1, round(len(entries) * TEST_FRAC))
        test_idx = set(idx[:n_test])
        for i, e in enumerate(entries):
            (test if i in test_idx else train).append(e)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def assert_no_leakage(train: list[dict], test: list[dict]) -> None:
    train_fp = {fingerprint(e["messages"]) for e in train}
    test_fp = {fingerprint(e["messages"]) for e in test}
    overlap = train_fp & test_fp
    assert not overlap, f"Leakage: {len(overlap)} entries appear in both splits"


def strip_internal(records: list[dict]) -> list[dict]:
    """Remove _-prefixed bookkeeping fields and normalize `source` to a string.

    The `source` field is a dict in v3/v4 entries (chunk metadata) and a string in
    v5 entries — PyArrow rejects mixed struct/non-struct columns, so JSON-serialize
    dicts to keep the column homogeneous on HF Hub.
    """
    cleaned = []
    for r in records:
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        src = out.get("source")
        if isinstance(src, dict):
            out["source"] = json.dumps(src, ensure_ascii=False)
        cleaned.append(out)
    return cleaned


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="Push to Hugging Face Hub")
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    parser.add_argument("--private", action="store_true", help="Push as a private dataset")
    args = parser.parse_args()

    print("Loading sources...")
    by_crate, src_counts = load_all()
    for stratum, total in EXPECTED_TOTALS.items():
        got = len(by_crate[stratum])
        srcs = dict(src_counts[stratum])
        print(f"  {stratum:14s} loaded={got:4d}  expected={total}  sources={srcs}")
        assert got == total, f"{stratum}: got {got}, expected {total}"

    print("Deduping by (user+assistant) hash within each crate...")
    by_crate, dropped = dedup(by_crate)
    for stratum, n_drop in dropped.items():
        print(f"  {stratum:14s} dropped_dups={n_drop}  remaining={len(by_crate[stratum])}")

    print(f"Splitting 90/10 stratified by crate (seed={SEED}, test_frac={TEST_FRAC})...")
    train, test = split(by_crate)
    print(f"  train={len(train)}  test={len(test)}  total={len(train) + len(test)}")
    print("  per-crate train counts:", Counter(e["_split_crate"] for e in train))
    print("  per-crate test  counts:", Counter(e["_split_crate"] for e in test))

    assert_no_leakage(train, test)
    print("  no-leakage check: ok")

    train_clean = strip_internal(train)
    test_clean = strip_internal(test)

    train_path = OUT_DIR / "train.jsonl"
    test_path = OUT_DIR / "test.jsonl"
    write_jsonl(train_path, train_clean)
    write_jsonl(test_path, test_clean)
    print(f"Wrote {train_path}")
    print(f"Wrote {test_path}")

    if not args.push:
        print("\n(Dry run — pass --push to upload to HF.)")
        return

    print(f"\nPushing to https://huggingface.co/datasets/{args.repo_id} ...")
    from datasets import Dataset, DatasetDict

    ds = DatasetDict(
        {
            "train": Dataset.from_list(train_clean),
            "test": Dataset.from_list(test_clean),
        }
    )
    ds.push_to_hub(args.repo_id, private=args.private)
    print("Push complete.")


if __name__ == "__main__":
    main()
