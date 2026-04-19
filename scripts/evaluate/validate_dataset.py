"""Validate dataset format and quality.

Checks that all JSONL files in processed directories have valid ChatML format
and reports statistics.

Usage:
    uv run python scripts/evaluate/validate_dataset.py
    uv run python scripts/evaluate/validate_dataset.py --crate leptos
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_ROLES = {"system", "user", "assistant"}


def validate_chatml_entry(entry: dict, line_num: int, file_path: str) -> list[str]:
    """Validate a single ChatML entry. Returns list of errors."""
    errors = []

    if "messages" not in entry:
        errors.append(f"{file_path}:{line_num}: Missing 'messages' field")
        return errors

    messages = entry["messages"]
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append(f"{file_path}:{line_num}: 'messages' must be a list with at least 2 entries")
        return errors

    roles_present = set()
    for i, msg in enumerate(messages):
        if "role" not in msg:
            errors.append(f"{file_path}:{line_num}: Message {i} missing 'role'")
        elif msg["role"] not in ("system", "user", "assistant"):
            errors.append(f"{file_path}:{line_num}: Message {i} invalid role '{msg['role']}'")
        else:
            roles_present.add(msg["role"])

        if "content" not in msg:
            errors.append(f"{file_path}:{line_num}: Message {i} missing 'content'")
        elif not msg["content"].strip():
            errors.append(f"{file_path}:{line_num}: Message {i} has empty content")

    if "user" not in roles_present:
        errors.append(f"{file_path}:{line_num}: Missing 'user' message")
    if "assistant" not in roles_present:
        errors.append(f"{file_path}:{line_num}: Missing 'assistant' message")

    # Check role alternation: system? → (user → assistant)+
    start = 0
    if messages[0].get("role") == "system":
        start = 1
    for i in range(start, len(messages)):
        expected = "user" if (i - start) % 2 == 0 else "assistant"
        actual = messages[i].get("role")
        if actual != expected:
            errors.append(
                f"{file_path}:{line_num}: Message {i} role '{actual}' "
                f"breaks alternation (expected '{expected}')"
            )
            break  # one alternation error is enough

    return errors


def validate_file(file_path: Path) -> tuple[int, int, list[str]]:
    """Validate a JSONL file. Returns (total, valid, errors)."""
    total = 0
    valid = 0
    errors = []

    with open(file_path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{file_path}:{line_num}: Invalid JSON: {e}")
                continue

            entry_errors = validate_chatml_entry(entry, line_num, str(file_path))
            if entry_errors:
                errors.extend(entry_errors)
            else:
                valid += 1

    return total, valid, errors


def main():
    parser = argparse.ArgumentParser(description="Validate dataset files")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"])
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    datasets_dir = args.base_dir / "datasets"
    crates = [args.crate] if args.crate else ["leptos", "axum", "rig"]

    total_errors = 0
    any_files_found = False

    for crate in crates:
        processed_dir = datasets_dir / crate / "processed"
        if not processed_dir.exists():
            continue

        jsonl_files = list(processed_dir.glob("*.jsonl"))
        if not jsonl_files:
            continue

        any_files_found = True
        print(f"\n=== {crate} ===")

        for file_path in jsonl_files:
            total, valid, errors = validate_file(file_path)
            status = "OK" if not errors else "ERRORS"
            print(f"  {file_path.name}: {valid}/{total} valid [{status}]")

            if errors:
                for error in errors[:5]:
                    print(f"    {error}")
                if len(errors) > 5:
                    print(f"    ... and {len(errors) - 5} more errors")
                total_errors += len(errors)

    if not any_files_found:
        print("No processed dataset files found. This is expected before data generation.")
        sys.exit(0)

    if total_errors > 0:
        print(f"\nTotal errors: {total_errors}")
        sys.exit(1)
    else:
        print("\nAll datasets valid.")


if __name__ == "__main__":
    main()
