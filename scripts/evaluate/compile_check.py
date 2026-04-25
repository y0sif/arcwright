"""Rust compilation verification for training data.

Extracts Rust code blocks from assistant responses, wraps incomplete snippets,
and runs `cargo check` to verify they compile. Reports compile rate per crate.

Creates a temporary Cargo project per crate with correct dependencies, reuses it
across all entries (only swaps src/main.rs). First run compiles deps (~30-60s),
subsequent checks take ~1-3s each.

Usage:
    # Check all entries for a crate
    uv run python scripts/evaluate/compile_check.py --crate axum

    # Check a specific file
    uv run python scripts/evaluate/compile_check.py --crate axum --input path/to/file.jsonl

    # Print report from prior run
    uv run python scripts/evaluate/compile_check.py --crate axum --report
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Cargo.toml templates per crate
CARGO_DEPS: dict[str, str] = {
    "axum": """\
[package]
name = "compile-check"
version = "0.1.0"
edition = "2024"

[dependencies]
axum = { version = "0.8", features = ["ws", "multipart"] }
axum-extra = { version = "0.12", features = ["typed-header"] }
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tower = "0.5"
tower-http = { version = "0.6", features = ["cors", "trace", "fs"] }
http = "1"
hyper = { version = "1", features = ["full"] }
bytes = "1"
futures = "0.3"
futures-util = "0.3"
async-trait = "0.1"
tracing = "0.1"
tracing-subscriber = "0.3"
uuid = { version = "1", features = ["v4", "serde"] }
sqlx = { version = "0.8", features = ["runtime-tokio", "sqlite"] }
chrono = { version = "0.4", features = ["serde"] }
tokio-util = "0.7"
""",
    "leptos": """\
[package]
name = "compile-check"
version = "0.1.0"
edition = "2024"

[dependencies]
leptos = { version = "0.8", features = ["csr"] }
leptos_router = "0.8"
leptos_meta = "0.8"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
""",
    "rig": """\
[package]
name = "compile-check"
version = "0.1.0"
edition = "2024"

[dependencies]
rig-core = { version = "0.34", features = ["derive", "all"] }
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
schemars = "0.8"
anyhow = "1"
thiserror = "2"
async-trait = "0.1"
futures = "0.3"
tracing = "0.1"
tracing-subscriber = "0.3"
reqwest = { version = "0.12", features = ["json"] }
""",
}

# Common imports prepended when wrapping snippets
CRATE_IMPORTS: dict[str, str] = {
    "axum": """\
use axum::{Router, Json, routing::{get, post}, response::IntoResponse};
use axum::extract::{State, Path, Query};
use serde::{Deserialize, Serialize};
""",
    "leptos": """\
use leptos::prelude::*;
use serde::{Deserialize, Serialize};
""",
    "rig": """\
use rig::prelude::*;
use serde::{Deserialize, Serialize};
""",
}

ALLOW_ATTRS = "#![allow(unused_imports, dead_code, unused_variables, unused_mut, unreachable_code)]"

CHECK_TIMEOUT = 60  # seconds per cargo check


@dataclass
class CompileResult:
    compiles: bool
    error: str | None = None
    wrapping: str = "none"
    time_ms: int = 0
    blocks_checked: int = 0
    blocks_passed: int = 0


@dataclass
class CompileReport:
    crate: str = ""
    total: int = 0
    checked: int = 0
    passed: int = 0
    failed: int = 0
    skipped_no_code: int = 0
    compile_rate: str = "0.0%"
    error_categories: dict[str, int] = field(default_factory=dict)


# ── Code extraction ──────────────────────────────────────────────────────


def extract_code_blocks(content: str) -> list[str]:
    """Extract fenced Rust code blocks from markdown content.

    Matches ```rust and ``` (untagged) blocks. Skips blocks tagged with
    other languages (```python, ```toml, etc.).
    """
    # Match ```rust or ``` (no lang tag) followed by code, ending with ```
    pattern = r"```(?:rust|rs)?\s*\n(.*?)```"
    blocks = re.findall(pattern, content, re.DOTALL)

    # Filter out very short blocks (likely inline examples or shell commands)
    return [b.strip() for b in blocks if len(b.strip()) > 20]


# ── Snippet classification ───────────────────────────────────────────────


def classify_snippet(code: str) -> str:
    """Classify a code snippet to determine wrapping strategy.

    Returns one of:
        "full_program"    - has fn main(), ready to compile as-is
        "needs_async_main" - has async code but no main
        "needs_main"      - has top-level items but no main
        "fragment"        - expression or incomplete code
    """
    has_main = re.search(r"\bfn\s+main\s*\(", code) is not None
    has_async = "async fn" in code or ".await" in code
    # Only count real item definitions, not just 'use' statements
    has_real_items = bool(
        re.search(r"\b(fn|struct|enum|trait|impl|type|const|static|mod)\s+\w", code)
    )
    has_use = bool(re.search(r"\buse\s+\w", code))
    has_items = has_real_items or has_use

    if has_main:
        return "full_program"
    if has_items and has_async:
        return "needs_async_main"
    if has_items:
        return "needs_main"
    return "fragment"


# ── Snippet wrapping ─────────────────────────────────────────────────────


def _split_items_and_stmts(code: str) -> tuple[str, str]:
    """Split code into top-level items and loose statements.

    Items (fn, struct, use, impl, etc.) stay at module level.
    Loose statements (let, expressions, etc.) go inside fn main().
    """
    item_lines: list[str] = []
    stmt_lines: list[str] = []
    in_block = 0  # brace depth tracker
    target = item_lines  # where we're appending

    for line in code.split("\n"):
        stripped = line.strip()

        # Track brace depth to keep multi-line items together
        if in_block > 0:
            in_block += stripped.count("{") - stripped.count("}")
            target.append(line)
            continue

        # Lines starting with item keywords go to items
        if re.match(
            r"^(use|fn|async\s+fn|struct|enum|trait|impl|type|const|static|mod|pub|#\[|///|//)",
            stripped,
        ):
            target = item_lines
            target.append(line)
            in_block = stripped.count("{") - stripped.count("}")
        elif stripped == "" and target is item_lines:
            target.append(line)  # keep blank lines with items
        elif stripped:
            target = stmt_lines
            target.append(line)
            in_block = stripped.count("{") - stripped.count("}")
        else:
            target.append(line)

    return "\n".join(item_lines), "\n".join(stmt_lines)


def wrap_snippet(code: str, kind: str, crate: str) -> str:
    """Wrap a code snippet to make it compilable.

    Adds allow attributes, common imports, and wraps in fn main() if needed.
    Skips adding crate imports if the code already has its own use statements
    for that crate (to avoid E0252 duplicate import errors).
    """
    # Only add crate imports if the code doesn't already import from the crate
    crate_import_name = {"axum": "axum", "leptos": "leptos", "rig": "rig"}[crate]
    has_own_imports = f"use {crate_import_name}" in code
    imports = "" if has_own_imports else CRATE_IMPORTS.get(crate, "")
    # For rig, always ensure the prelude is in scope — many trait methods
    # (`from_env`, `agent`, `embedding_model`, `extractor`, ...) require
    # `ProviderClient`, `CompletionClient`, `EmbeddingsClient`, etc., to be
    # imported. Duplicate `use rig::prelude::*;` is not a compile error.
    if crate == "rig" and "rig::prelude" not in code:
        imports += "use rig::prelude::*;\n"
    header = f"{ALLOW_ATTRS}\n{imports}\n"

    if kind == "full_program":
        return header + code

    if kind == "needs_async_main":
        items, stmts = _split_items_and_stmts(code)
        main_body = f"    {stmts}" if stmts.strip() else "    // compilation check"
        return (
            header + items + "\n\n"
            "#[tokio::main]\nasync fn main() {\n" + main_body + "\n}"
        )

    if kind == "needs_main":
        items, stmts = _split_items_and_stmts(code)
        main_body = f"    {stmts}" if stmts.strip() else "    // compilation check"
        return header + items + "\n\nfn main() {\n" + main_body + "\n}"

    # fragment — wrap everything in a function
    return header + "fn main() {\n    " + code + "\n}"


# ── Cargo project management ─────────────────────────────────────────────


def setup_cargo_project(crate: str, work_dir: Path) -> Path:
    """Create a Cargo project with correct dependencies for a crate.

    Returns the project directory path. The project is reusable — only
    src/main.rs needs to be swapped between checks.
    """
    project_dir = work_dir / f"compile-check-{crate}"
    src_dir = project_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    cargo_toml = CARGO_DEPS.get(crate)
    if not cargo_toml:
        raise ValueError(f"No Cargo.toml template for crate: {crate}")

    (project_dir / "Cargo.toml").write_text(cargo_toml)
    # Write a minimal main.rs to warm up the dependency cache
    (src_dir / "main.rs").write_text("fn main() {}\n")

    return project_dir


def warm_deps(project_dir: Path) -> bool:
    """Run cargo check once to compile dependencies. Returns True on success."""
    result = subprocess.run(
        ["cargo", "check"],
        cwd=project_dir,
        capture_output=True,
        text=True,
        timeout=300,  # 5 min for initial dep compile
    )
    return result.returncode == 0


# ── Compilation check ─────────────────────────────────────────────────────


def check_compiles(code: str, project_dir: Path, timeout: int = CHECK_TIMEOUT) -> dict:
    """Write code to src/main.rs and run cargo check.

    Returns {"compiles": bool, "error": str|None, "time_ms": int}.
    """
    main_rs = project_dir / "src" / "main.rs"
    main_rs.write_text(code)

    start = time.monotonic()
    try:
        result = subprocess.run(
            ["cargo", "check", "--message-format=short"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed_ms = int((time.monotonic() - start) * 1000)

        if result.returncode == 0:
            return {"compiles": True, "error": None, "time_ms": elapsed_ms}

        # Extract first meaningful error line (--message-format=short prefixes with file path)
        stderr = result.stderr.strip()
        error_lines = [
            line
            for line in stderr.split("\n")
            if ("error[" in line or line.startswith("error"))
            and "aborting" not in line
            and "could not compile" not in line
        ]
        error_msg = error_lines[0] if error_lines else stderr[:300]

        return {"compiles": False, "error": error_msg, "time_ms": elapsed_ms}

    except subprocess.TimeoutExpired:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        return {"compiles": False, "error": "timeout", "time_ms": elapsed_ms}


def categorize_error(error: str | None) -> str:
    """Categorize a compile error into a broad bucket."""
    if not error:
        return "unknown"
    if "timeout" in error:
        return "timeout"
    if "unresolved" in error or "undeclared" in error or "E0433" in error:
        return "unresolved_import"
    if "not found" in error or "E0412" in error or "E0425" in error:
        return "type_not_found"
    if "mismatched types" in error or "E0308" in error:
        return "type_mismatch"
    if "expected" in error and "found" in error:
        return "syntax_error"
    if "trait" in error and "not implemented" in error:
        return "missing_trait_impl"
    if "E0599" in error:
        return "method_not_found"
    return "other"


# ── Entry checking ────────────────────────────────────────────────────────


def get_assistant_content(entry: dict) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return ""


def check_entry(entry: dict, project_dir: Path, crate: str) -> dict:
    """Check a single training entry. Returns the entry with compile annotations."""
    assistant = get_assistant_content(entry)
    blocks = extract_code_blocks(assistant)

    if not blocks:
        return {
            **entry,
            "_compiles": None,
            "_compile_details": {"blocks_checked": 0, "reason": "no_code_blocks"},
        }

    # Sort by length descending — check the most substantial block first
    blocks.sort(key=len, reverse=True)
    # Only check blocks with >5 lines
    substantial = [b for b in blocks if b.count("\n") >= 4]
    if not substantial:
        substantial = blocks[:1]  # fallback to longest block

    best_result = None
    blocks_passed = 0

    for block in substantial[:3]:  # check up to 3 blocks
        kind = classify_snippet(block)
        wrapped = wrap_snippet(block, kind, crate)
        result = check_compiles(wrapped, project_dir)

        if result["compiles"]:
            blocks_passed += 1
            if best_result is None or not best_result["compiles"]:
                best_result = {**result, "wrapping": kind}
        elif best_result is None:
            best_result = {**result, "wrapping": kind}

    compiles = blocks_passed > 0

    return {
        **entry,
        "_compiles": compiles,
        "_compile_error": best_result.get("error") if not compiles else None,
        "_compile_details": {
            "blocks_checked": len(substantial[:3]),
            "blocks_passed": blocks_passed,
            "wrapping_strategy": best_result.get("wrapping", "none"),
            "time_ms": best_result.get("time_ms", 0),
        },
    }


# ── Main operations ───────────────────────────────────────────────────────


def load_entries(input_path: Path) -> list[dict]:
    """Load JSONL entries from a file."""
    entries = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def run_checks(
    entries: list[dict], crate: str, project_dir: Path
) -> tuple[list[dict], CompileReport]:
    """Run compile checks on all entries. Returns (annotated_entries, report)."""
    report = CompileReport(crate=crate, total=len(entries))
    annotated = []

    for i, entry in enumerate(entries):
        result = check_entry(entry, project_dir, crate)
        annotated.append(result)

        compiles = result.get("_compiles")
        if compiles is None:
            report.skipped_no_code += 1
        elif compiles:
            report.checked += 1
            report.passed += 1
        else:
            report.checked += 1
            report.failed += 1
            error_cat = categorize_error(result.get("_compile_error"))
            report.error_categories[error_cat] = report.error_categories.get(error_cat, 0) + 1

        # Progress every 50 entries
        if (i + 1) % 50 == 0 or i == len(entries) - 1:
            checked = report.passed + report.failed
            rate = f"{report.passed / max(checked, 1) * 100:.1f}%"
            print(f"  [{i + 1}/{len(entries)}] checked={checked} passed={report.passed} ({rate})")

    checked = report.passed + report.failed
    report.compile_rate = f"{report.passed / max(checked, 1) * 100:.1f}%"
    return annotated, report


def print_report(report: CompileReport) -> None:
    """Print a summary report."""
    print("\n" + "=" * 60)
    print(f"COMPILE CHECK REPORT — {report.crate.upper()}")
    print("=" * 60)
    print(f"Total entries:     {report.total}")
    print(f"Checked:           {report.checked}")
    print(f"Passed:            {report.passed}")
    print(f"Failed:            {report.failed}")
    print(f"Skipped (no code): {report.skipped_no_code}")
    print(f"Compile rate:      {report.compile_rate}")
    if report.error_categories:
        print("\nError categories:")
        for cat, count in sorted(report.error_categories.items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Rust compilation verification")
    parser.add_argument("--crate", required=True, choices=["leptos", "axum", "rig"])
    parser.add_argument("--input", type=Path, help="Input JSONL file (default: train.jsonl)")
    parser.add_argument("--report", action="store_true", help="Print report from prior run")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    datasets_dir = args.base_dir / "datasets"
    output_dir = datasets_dir / args.crate / "processed"

    # Report-only mode
    if args.report:
        report_path = output_dir / "compile_report.json"
        if report_path.exists():
            report_data = json.loads(report_path.read_text())
            report = CompileReport(**report_data)
            print_report(report)
        else:
            print(f"No compile report found at {report_path}")
        return

    # Determine input file
    # Prefer train_validated.jsonl if it exists, fall back to train.jsonl
    default_path = output_dir / "train_validated.jsonl"
    if not default_path.exists():
        default_path = output_dir / "train.jsonl"
    input_path = args.input or default_path
    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    entries = load_entries(input_path)
    print(f"Loaded {len(entries)} {args.crate} entries from {input_path}")

    # Set up Cargo project in a temp directory
    with tempfile.TemporaryDirectory(prefix="arcwright-compile-") as tmp:
        work_dir = Path(tmp)
        print(f"Setting up Cargo project for {args.crate}...")
        project_dir = setup_cargo_project(args.crate, work_dir)

        print("Warming dependency cache (first compile)...")
        if not warm_deps(project_dir):
            print("ERROR: Failed to compile dependencies. Check Cargo.toml.")
            return

        print("Running compile checks...\n")
        annotated, report = run_checks(entries, args.crate, project_dir)

    # Write outputs
    checked_path = output_dir / f"{args.crate}_compile_checked.jsonl"
    passed_path = output_dir / "compile_passed.jsonl"
    failed_path = output_dir / "compile_failed.jsonl"

    with (
        open(checked_path, "w") as f_all,
        open(passed_path, "w") as f_pass,
        open(failed_path, "w") as f_fail,
    ):
        for entry in annotated:
            line = json.dumps(entry) + "\n"
            f_all.write(line)
            if entry.get("_compiles") is True:
                f_pass.write(line)
            elif entry.get("_compiles") is False:
                f_fail.write(line)

    report_path = output_dir / "compile_report.json"
    with open(report_path, "w") as f:
        json.dump(asdict(report), f, indent=2)

    print_report(report)
    print("\nOutputs:")
    print(f"  Checked: {checked_path}")
    print(f"  Passed:  {passed_path}")
    print(f"  Failed:  {failed_path}")
    print(f"  Report:  {report_path}")


if __name__ == "__main__":
    main()
