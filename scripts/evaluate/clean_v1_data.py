"""Clean v1 training data for axum and rig by removing canned templates and bad entries.

Leptos v1 is clean (~95% good) — not touched here.
Axum v1: ~22% bad (canned templates, broken prompts, fake bugs, bad tests)
Rig v1: ~44% bad (canned templates, placeholder stubs, fake bugs, echo-backs)
"""

import json
import re
import sys
from pathlib import Path

# ── Axum v1 bad patterns ──────────────────────────────────────────────────

AXUM_PATTERNS = [
    # Canned code_explanation templates
    r"Handles extraction and processing of request data",
    r"The function handles core functionality related to HTTP routing, request extraction, or response generation",
    r"application state management",  # wrong description for extraction code
    # Generic api_usage skeleton
    r"or similar pattern",
    # Fabricated bug analysis
    r"Potential resource leak if operations fail mid-way",
    r"State synchronization - use appropriate locking",
    r"The issue was not properly handling error states",
    # Non-compilable test stubs
    r"setup_test_app\(\)",
    r"send_invalid_request\(\)",
    r"process_edge_case\(\)",
    r"create_test_data\(\)",
    r"expected_value\(\)",
    r"function_under_test\(\)",
    # Generic api_usage filler
    r"This API is ideal for scenarios in axum",
    # More canned filler
    r"catch-all handler when no other routes match",
    r"\*\*Key Insight\*\*.*composable, type-safe request handling pipeline",
    r"This pattern integrates seamlessly with axum.*preventing common web framework bugs",
    r"demonstrates best practices for axum development by",
    r"Handles async execution with proper lifetime management",
    # Hollow explanations
    r"async extraction",
    r"\.Arbitrary\(\)",
    # Fabricated refactoring abstractions
    r"HandlerExt",
]

# ── Rig v1 bad patterns ───────────────────────────────────────────────────

RIG_PATTERNS = [
    # Canned code_explanation template 1
    r"demonstrates several key patterns in the rig framework",
    # Canned code_explanation template 2
    r"handles core rig functionality for managing completions",
    # Placeholder stubs
    r"SomeType::new\(\)",
    r"process_items\(self\)",
    r"CustomType",
    # Fake process_input bug detection
    r"fn process_input\(input: String\) -> Result<Output, Error>",
    r"Missing error context.*Not handling edge cases",
    # Echo-back code_generation filler
    r"Follows the established pattern from the crate",
    # Echo-back refactoring filler
    r"These changes make the code production-ready",
    # Placeholder comment-only code
    r"// Implementation demonstrating the pattern",
    r"// Example usage demonstrating the API",
    r"// Extended implementation demonstrating",
    # Generic rig template
    r"\*\*API Client Setup\*\*: Shows how to initialize and configure AI model clients",
    r"These patterns ensure robust and performant AI applications",
    r"This shows the API pattern for this particular rig functionality",
    # Hallucinated APIs (also in v1)
    r"rig_ai::",
    r"Agent::new\s*\(",
    r"\.with_instructions\s*\(",
    r"#\[tool\]",
]

# ── Shared patterns ───────────────────────────────────────────────────────

SHARED_PATTERNS = [
    # Broken "None" prompts (source name is null)
    r"implementing None from",
    r"implementing None effectively",
    r"this None implementation",
    r"a None implementation",
    r"Create a None",
    r"Explain this None",
    r"fix.*bugs in this None code",
]


def get_content(entry: dict, role: str) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == role:
            return msg.get("content", "")
    return ""


def is_echo_back(entry: dict) -> bool:
    user = get_content(entry, "user")
    assistant = get_content(entry, "assistant")
    user_blocks = re.findall(r"```(?:rust)?\n(.*?)```", user, re.DOTALL)
    assistant_blocks = re.findall(r"```(?:rust)?\n(.*?)```", assistant, re.DOTALL)
    if not user_blocks or not assistant_blocks:
        return False
    for ub in user_blocks:
        ub_stripped = ub.strip()
        if len(ub_stripped) < 50:
            continue
        for ab in assistant_blocks:
            if ub_stripped == ab.strip():
                return True
    return False


def is_identity_refactor(entry: dict) -> bool:
    """Detect refactoring entries where the 'refactored' code is identical to input."""
    if entry.get("category") not in ("refactoring", "bug_detection"):
        return False
    user = get_content(entry, "user")
    assistant = get_content(entry, "assistant")
    user_blocks = re.findall(r"```(?:rust)?\n(.*?)```", user, re.DOTALL)
    assistant_blocks = re.findall(r"```(?:rust)?\n(.*?)```", assistant, re.DOTALL)
    if not user_blocks or not assistant_blocks:
        return False
    # If ALL assistant code blocks are subsets of user code blocks, it's a no-op
    for ab in assistant_blocks:
        ab_stripped = ab.strip()
        if len(ab_stripped) < 30:
            continue
        for ub in user_blocks:
            if ab_stripped == ub.strip():
                return True
    return False


def is_comment_only_code(entry: dict) -> bool:
    assistant = get_content(entry, "assistant")
    code_blocks = re.findall(r"```(?:rust)?\n(.*?)```", assistant, re.DOTALL)
    if not code_blocks:
        return False
    for block in code_blocks:
        lines = [l.strip() for l in block.strip().split("\n") if l.strip()]
        if not lines:
            continue
        if all(l.startswith("//") or l.startswith("/*") or l.endswith("*/") for l in lines):
            return True
    return False


def is_no_code_response(entry: dict) -> bool:
    category = entry.get("category", "")
    if category not in ("code_generation", "api_usage", "test_generation"):
        return False
    assistant = get_content(entry, "assistant")
    return "```" not in assistant


def check_patterns(text: str, patterns: list[str]) -> str | None:
    for p in patterns:
        if re.search(p, text, re.DOTALL | re.IGNORECASE):
            return p
    return None


def clean_dataset(filepath: Path, crate_patterns: list[str]) -> tuple[list, list]:
    with open(filepath) as f:
        entries = [json.loads(line) for line in f if line.strip()]

    kept = []
    removed = []

    for i, entry in enumerate(entries):
        line_num = i + 1
        assistant = get_content(entry, "assistant")
        user = get_content(entry, "user")

        # Crate-specific patterns
        match = check_patterns(assistant, crate_patterns)
        if match:
            removed.append((line_num, f"canned_template: {match}", entry))
            continue

        # Shared patterns (check user prompt for broken None prompts)
        match = check_patterns(user, SHARED_PATTERNS)
        if match:
            removed.append((line_num, f"broken_prompt: {match}", entry))
            continue

        # Echo-back detection
        if is_echo_back(entry):
            removed.append((line_num, "echo_back", entry))
            continue

        # Identity refactors (code unchanged)
        if is_identity_refactor(entry):
            removed.append((line_num, "identity_refactor", entry))
            continue

        # Comment-only code blocks
        if is_comment_only_code(entry):
            removed.append((line_num, "comment_only_code", entry))
            continue

        # No code in code-requiring categories
        if is_no_code_response(entry):
            removed.append((line_num, "no_code_response", entry))
            continue

        kept.append(entry)

    return kept, removed


def write_report(removed: list, crate: str, report_dir: Path):
    report_path = report_dir / f"{crate}_v1_removed.jsonl"
    with open(report_path, "w") as f:
        for line_num, reason, entry in removed:
            f.write(
                json.dumps(
                    {
                        "line": line_num,
                        "reason": reason,
                        "user_preview": get_content(entry, "user")[:120],
                        "assistant_preview": get_content(entry, "assistant")[:200],
                    }
                )
                + "\n"
            )
    return report_path


def main():
    project_root = Path(__file__).parent.parent.parent
    datasets = project_root / "datasets"
    report_dir = datasets / "cleaning_reports"
    report_dir.mkdir(exist_ok=True)

    results = {}

    # ── Axum: filter aggressively ──
    axum_path = datasets / "axum" / "processed" / "train.jsonl"
    axum_kept, axum_removed = clean_dataset(axum_path, AXUM_PATTERNS)
    axum_reasons = {}
    for _, reason, _ in axum_removed:
        cat = reason.split(":")[0]
        axum_reasons[cat] = axum_reasons.get(cat, 0) + 1
    results["axum"] = {
        "original": len(axum_kept) + len(axum_removed),
        "kept": len(axum_kept),
        "removed": len(axum_removed),
        "reasons": axum_reasons,
        "kept_entries": axum_kept,
        "removed_entries": axum_removed,
        "filepath": axum_path,
    }

    # ── Rig: nuke all (only ~1% good, unsalvageable) ──
    rig_path = datasets / "rig" / "processed" / "train.jsonl"
    with open(rig_path) as f:
        rig_all = [json.loads(line) for line in f if line.strip()]
    results["rig"] = {
        "original": len(rig_all),
        "kept": 0,
        "removed": len(rig_all),
        "reasons": {"nuked_all": len(rig_all)},
        "kept_entries": [],
        "removed_entries": [(i + 1, "nuked_all", e) for i, e in enumerate(rig_all)],
        "filepath": rig_path,
    }

    # ── Summary ──
    print("=" * 60)
    print("V1 DATA CLEANING REPORT")
    print("=" * 60)

    for crate, stats in results.items():
        pct = stats["removed"] * 100 // max(stats["original"], 1)
        print(f"\n{crate.upper()}:")
        print(f"  Original: {stats['original']}")
        print(f"  Kept:     {stats['kept']}")
        print(f"  Removed:  {stats['removed']} ({pct}%)")
        if crate != "rig":
            print("  Reasons:")
            for reason, count in sorted(stats["reasons"].items(), key=lambda x: -x[1]):
                print(f"    {reason}: {count}")
        else:
            print("  (all entries nuked — only ~1% were good, not worth the risk)")

    leptos = 2034
    total_kept = sum(s["kept"] for s in results.values())
    print(f"\nTOTAL: {total_kept} axum kept + {leptos} leptos = {total_kept + leptos}")
    print("Rig: 0 (needs full regeneration)")

    for crate, stats in results.items():
        if stats["removed_entries"] and crate != "rig":
            rpath = write_report(stats["removed_entries"], crate, report_dir)
            print(f"Report: {rpath}")

    if "--apply" in sys.argv:
        # Write axum
        with open(axum_path, "w") as f:
            for entry in axum_kept:
                f.write(json.dumps(entry) + "\n")
        print(f"\nWrote {len(axum_kept)} entries to {axum_path}")

        # Empty rig
        with open(rig_path, "w") as f:
            pass  # empty file
        print(f"Wrote 0 entries to {rig_path} (needs regeneration)")
    else:
        print("\nDry run — pass --apply to overwrite the training files.")


if __name__ == "__main__":
    main()
