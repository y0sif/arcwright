"""Clean v2 training data by removing entries with known bad patterns.

Targets:
- Axum: canned templates, echo-backs, hallucinated APIs, Leptos contamination
- Rig: hallucinated APIs, canned templates, comment-only code, wrong-crate responses
- Both: exact duplicate assistant responses (4+ occurrences), placeholder stubs

Outputs a report of removed entries and writes cleaned files.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

# ── Hallucinated API patterns ──────────────────────────────────────────────

AXUM_HALLUCINATED = [
    r"IntoResponseFailed",
    r"axum::extract::RequestParts",
    r"#\[axum::routing::get\]",
    r"#\[axum::routing::post\]",
]

RIG_HALLUCINATED = [
    r"rig_ai::",
    r"Agent::new\s*\(",
    r"\.with_instructions\s*\(",
    r"EmbeddingModel::from_pretrained\s*\(",
    r"#\[tool\]",
    r"ProviderRequest",
    r"send_to_provider\s*\(",
    r"preloaded_documents\s*\(",
    r"\.with_retriever\s*\(",
]

# ── Placeholder / stub patterns (both crates) ─────────────────────────────

PLACEHOLDER_PATTERNS = [
    r"(?i)\[complete implementation.*would be provided",
    r"(?i)complete implementation would be provided",
    r"(?i)implementation would go here",
    r"(?i)your implementation here",
    r"(?i)your impl\b",
    r'todo!\s*\(\s*"',
    r'todo!\("Implement based on the',
]

# ── Leptos contamination in axum ───────────────────────────────────────────

LEPTOS_IN_AXUM = [
    r"#\[component\]",
    r"view!\s*\{",
    r"create_signal",
    r"leptos::",
    r"IntoView",
]

# ── Axum canned template patterns ─────────────────────────────────────────

AXUM_CANNED = [
    # Pattern 1: Canned ApiError response (86 entries)
    r"To extend this with custom error handling.*MethodNotAllowed",
    # Pattern 2: Canned fallback explanation (45 entries)
    r"catch-all handler when no other routes match",
    # Pattern 5: Canned bug-fix about Method::POST (28 entries)
    r"The bug is in the conditional logic.*method != Method::POST",
    # Pattern 6: Generic integration boilerplate
    r"This pattern integrates seamlessly with axum.*preventing common web framework bugs",
    # Pattern 7: Key Insight template
    r"\*\*Key Insight\*\*.*composable, type-safe request handling pipeline",
    # Pattern 8: Peekable iterator mismatch (wrong topic entirely)
    r"cloning a peekable iterator wrapper",
    r"pub\(crate\) struct WithPosition",
    # Pattern 9: Nonsensical API usage template
    r"Initialize .* with appropriate configuration.*let item = ",
    # Pattern 12: Canned MethodRouter refactoring
    r"Consumes self to prevent accidental misuse.*Extracts common endpoint logic",
    # Pattern 13: Canned 3-item bug analysis
    r"Error handling gaps - potential panics on invalid input",
    r"Resource management - may leak connections or file handles",
    # Pattern 14: Other canned clusters
    r"The potential bug is in thread safety or improper error handling",
    r"The bug is the missing error handling for.*UrlParams",
    r"This function demonstrates axum's functional programming approach",
    r"This code provides a convenient method to iterate",
]

# ── Axum echo-back filler phrases (2+ = reject) ──────────────────────────

AXUM_FILLER_PHRASES = [
    r"(?i)uses axum's conventions",
    r"(?i)properly handles the relevant domain",
    r"(?i)includes appropriate error handling and type safety",
    r"(?i)maintaining performance through zero-copy",
    r"(?i)this api is ideal for scenarios",
    r"(?i)consider performance implications",
    r"(?i)integrating properly with the axum framework",
    r"(?i)follows axum's modular architecture",
    r"(?i)leverages Rust's type system for safety",
    r"demonstrates best practices for axum development by",
    r"Handles async execution with proper lifetime management",
    r"Implements type-safe request/response handling",
    r"Uses Rust's trait system for composability",
    r"Follows axum's pattern for function_items",
    r"Follows axum's pattern for impl_items",
    r"Using async/await for non-blocking I/O",
]

# ── Axum placeholder test patterns ────────────────────────────────────────

AXUM_BAD_TESTS = [
    r"let input = /\* create valid input \*/",
    r"let input = /\* invalid input \*/",
    r"/\*\s*\.\.\.\s*\*/",
]

# ── Rig canned template patterns ──────────────────────────────────────────

RIG_CANNED = [
    # Comment-only code blocks
    r"// Implementation demonstrating the pattern in a different context",
    r"// This would show a variant or extension of the original concept",
    r"// Example usage demonstrating the API in context",
    r"// Would show proper initialization, configuration, and error handling",
    r"// Extended implementation demonstrating the patterns",
    # Canned explanations
    r"Generic design allowing flexibility across different implementations",
    r"Type Construction\*\*: It builds a properly-typed",
    r"demonstrates several important rig design patterns",
    r"\*\*API Client Setup\*\*: Shows how to initialize and configure AI model clients",
    # Canned bug detection templates
    r"Version with a common bug \(e\.g\., unwrap without error handling\)",
    r"Review type conversions and ensure no silent losses of precision",
    r"The bug is in the return type annotation of get_inner",
    r"The bug and its fix:",
    r"The bug is Missing proper input validation",
    r"The bug is in the concurrent access pattern",
    r"The bug is in the error handling and type conversion logic",
    r"Display implementation only returns",
    r"Explicit lifetime parameter ensures borrow checker",
    r"Logging sensitive data: Headers may contain authentication",
    r"Infallible::impossible\(\)",
    # Skeleton test templates
    r"fn test_basic_functionality\(\)",
    r"let ctx = RequestContext::default\(\)",
    r"concurrent request handling",
    # Canned bullets
    r"Always handle errors with Result<T, E> patterns",
    # Wrong crate: Provider Display template
    r"impl fmt::Display for Provider",
    # Wrong crate: ResponseManager template
    r"fn parse_responses\(responses:",
    r"struct ResponseManager \{",
    # Wrong crate: AWS Bedrock template
    r"Client::with_profile_name",
    r"Lazy Initialization Pattern using Arc<OnceCell<>>",
    r"Key improvements: generic type parameters for flexibility",
    # Generic refactoring templates
    r"fn refactored_request\(\) -> CompletionRequest",
    r"fn extract_content\(response: &CompletionResponse\)",
    r"Extract Helper Functions:\*\*",
    # Generic code gen stubs
    r"async fn analyze_rust_files",
    r"pub async fn process_multiple_requests",
    r"async fn initialize_service\(\) -> Result<String, String>",
    r"pub struct ModelClients \{",
    r"async fn handle_request\(ctx: &RequestContext\)",
    r"use rig::\{/\* necessary imports \*/\}",
    # Boilerplate closers
    r"These patterns ensure robust and performant AI applications",
    r"This shows the API pattern for this particular rig functionality",
    r"Follow the example structure for your use case",
]

# ── Shared patterns (both crates) ─────────────────────────────────────────

SHARED_CANNED = [
    # Generic "Test basic behavior" template
    r"Test basic behavior.*Verify the component works correctly",
    # Generic "Quality improvements made"
    r"Quality improvements made",
    # Excessive cloning canned bug
    r"Excessive cloning reduces performance in hot paths",
    # Missing error handling canned
    r"Missing error handling in async context",
]


def get_assistant_content(entry: dict) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return ""


def get_user_content(entry: dict) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def check_patterns(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        if re.search(pattern, text, re.DOTALL):
            return pattern
    return None


def is_echo_back(entry: dict) -> bool:
    """Detect entries where the assistant just copies the user's code verbatim."""
    user = get_user_content(entry)
    assistant = get_assistant_content(entry)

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


def has_filler_phrases(text: str, phrases: list[str], threshold: int = 2) -> bool:
    """Return True if the text contains >= threshold filler phrases."""
    count = sum(1 for p in phrases if re.search(p, text, re.IGNORECASE))
    return count >= threshold


def is_comment_only_code(entry: dict) -> bool:
    """Detect entries where code blocks contain only comments, no actual code."""
    assistant = get_assistant_content(entry)
    code_blocks = re.findall(r"```(?:rust)?\n(.*?)```", assistant, re.DOTALL)

    if not code_blocks:
        return False

    for block in code_blocks:
        lines = [l.strip() for l in block.strip().split("\n") if l.strip()]
        if not lines:
            continue
        # If ALL lines are comments or empty
        if all(l.startswith("//") or l.startswith("/*") or l.endswith("*/") for l in lines):
            return True
    return False


def is_no_code_response(entry: dict) -> bool:
    """Detect code_generation/api_usage/test_generation entries with zero code blocks."""
    category = entry.get("category", "")
    if category not in ("code_generation", "api_usage", "test_generation"):
        return False
    assistant = get_assistant_content(entry)
    return "```" not in assistant


def build_duplicate_set(entries: list[dict], v2_start: int, min_count: int = 4) -> set[str]:
    """Find assistant responses that appear >= min_count times in v2 entries."""
    counter: Counter[str] = Counter()
    for i, entry in enumerate(entries):
        if i + 1 < v2_start:
            continue
        assistant = get_assistant_content(entry)
        if len(assistant) > 100:  # only count substantial responses
            counter[assistant] += 1
    return {text for text, count in counter.items() if count >= min_count}


def clean_file(
    filepath: Path,
    crate: str,
    hallucinated_patterns: list[str],
    canned_patterns: list[str],
    v2_start_line: int,
    filler_phrases: list[str] | None = None,
    bad_test_patterns: list[str] | None = None,
) -> tuple[list[dict], list[dict], list[tuple[int, str, dict]]]:
    """Clean a single JSONL file.

    Returns (kept_entries, all_original, removed_with_reasons).
    """
    with open(filepath) as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # Pre-compute duplicate set
    duplicate_texts = build_duplicate_set(entries, v2_start_line)

    kept = []
    removed = []

    for i, entry in enumerate(entries):
        line_num = i + 1
        assistant = get_assistant_content(entry)

        # Keep all v1 entries
        if line_num < v2_start_line:
            kept.append(entry)
            continue

        # 1. Hallucinated APIs
        match = check_patterns(assistant, hallucinated_patterns)
        if match:
            removed.append((line_num, f"hallucinated_api: {match}", entry))
            continue

        # 2. Placeholder / stub patterns
        match = check_patterns(assistant, PLACEHOLDER_PATTERNS)
        if match:
            removed.append((line_num, f"placeholder: {match}", entry))
            continue

        # 3. Crate-specific canned templates
        match = check_patterns(assistant, canned_patterns)
        if match:
            removed.append((line_num, f"canned_template: {match}", entry))
            continue

        # 4. Shared canned patterns
        match = check_patterns(assistant, SHARED_CANNED)
        if match:
            removed.append((line_num, f"canned_shared: {match}", entry))
            continue

        # 5. Leptos contamination (axum only)
        if crate == "axum":
            match = check_patterns(assistant, LEPTOS_IN_AXUM)
            if match:
                removed.append((line_num, f"leptos_contamination: {match}", entry))
                continue

        # 6. Echo-back detection
        if is_echo_back(entry):
            removed.append((line_num, "echo_back", entry))
            continue

        # 7. Filler phrase accumulation
        if filler_phrases and has_filler_phrases(assistant, filler_phrases):
            removed.append((line_num, "filler_phrases", entry))
            continue

        # 8. Comment-only code blocks
        if is_comment_only_code(entry):
            removed.append((line_num, "comment_only_code", entry))
            continue

        # 9. No code in code-requiring categories
        if is_no_code_response(entry):
            removed.append((line_num, "no_code_response", entry))
            continue

        # 10. Bad test patterns (axum)
        if bad_test_patterns:
            match = check_patterns(assistant, bad_test_patterns)
            if match:
                removed.append((line_num, f"bad_test: {match}", entry))
                continue

        # 11. Exact duplicate responses (4+ occurrences)
        if assistant in duplicate_texts:
            removed.append((line_num, "duplicate_response", entry))
            continue

        kept.append(entry)

    return kept, entries, removed


def write_report(removed: list[tuple[int, str, dict]], crate: str, report_dir: Path):
    report_path = report_dir / f"{crate}_removed.jsonl"
    with open(report_path, "w") as f:
        for line_num, reason, entry in removed:
            f.write(
                json.dumps(
                    {
                        "line": line_num,
                        "reason": reason,
                        "user_preview": get_user_content(entry)[:120],
                        "assistant_preview": get_assistant_content(entry)[:200],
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

    # ── Axum: drop all v2, keep v1 ──
    axum_path = datasets / "axum" / "processed" / "train.jsonl"
    with open(axum_path) as f:
        axum_all = [json.loads(line) for line in f if line.strip()]
    axum_v1 = axum_all[:715]
    axum_v2_dropped = len(axum_all) - 715
    results["axum"] = {
        "original": len(axum_all),
        "v1_kept": len(axum_v1),
        "v2_dropped": axum_v2_dropped,
    }

    # ── Rig: drop all v2, keep v1 ──
    rig_path = datasets / "rig" / "processed" / "train.jsonl"
    with open(rig_path) as f:
        rig_all = [json.loads(line) for line in f if line.strip()]
    rig_v1 = rig_all[:776]
    rig_v2_dropped = len(rig_all) - 776
    results["rig"] = {
        "original": len(rig_all),
        "v1_kept": len(rig_v1),
        "v2_dropped": rig_v2_dropped,
    }
    # ── Summary ──
    print("=" * 60)
    print("V2 DATA CLEANING — DROP ALL V2")
    print("=" * 60)
    for crate, stats in results.items():
        print(f"\n{crate.upper()}:")
        print(f"  Original entries:  {stats['original']}")
        print(f"  v1 kept:           {stats['v1_kept']}")
        print(f"  v2 dropped:        {stats['v2_dropped']}")

    total_kept = sum(s["v1_kept"] for s in results.values())
    leptos = 2034
    print(f"\nTOTAL: {total_kept} kept (+ {leptos} leptos = {total_kept + leptos})")

    if "--apply" in sys.argv:
        for path, kept in [(axum_path, axum_v1), (rig_path, rig_v1)]:
            with open(path, "w") as f:
                for entry in kept:
                    f.write(json.dumps(entry) + "\n")
            print(f"\nWrote {len(kept)} entries to {path}")
    else:
        print("\nDry run — pass --apply to overwrite the training files.")


if __name__ == "__main__":
    main()
