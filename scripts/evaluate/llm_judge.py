"""LLM-based semantic evaluation for training data quality.

Scores each training pair on 4 dimensions (1-10):
  - correctness: Real APIs? Code compiles?
  - relevance: Response addresses the question?
  - completeness: Full code with imports, no placeholders?
  - specificity: Uses crate-specific APIs, not generic Rust?

Outputs judge prompts for Claude Code sub-agents (free, default mode).

Usage:
    # Output judge prompts for sub-agents (batched 3 per prompt)
    uv run python scripts/evaluate/llm_judge.py --crate axum

    # Score from collected sub-agent responses
    uv run python scripts/evaluate/llm_judge.py --crate axum --score results/

    # Custom threshold (default 7.0)
    uv run python scripts/evaluate/llm_judge.py --crate axum --threshold 6.5
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

THRESHOLD_DEFAULT = 7.0
ENTRIES_PER_JUDGE = 3  # batch size per sub-agent prompt

SCORE_FIELDS = ["correctness", "relevance", "completeness", "specificity"]
MULTITURN_SCORE_FIELDS = [*SCORE_FIELDS, "coherence"]

API_REFERENCE_PATH = Path(__file__).parent.parent / "generate" / "api_reference.md"


# ── API reference parsing ──────────────────────────────────────────────────


def load_api_reference(crate: str) -> tuple[str, str]:
    """Load the verified API reference and hallucination list for a crate.

    Returns (verified_apis, hallucination_list).
    """
    text = API_REFERENCE_PATH.read_text()
    crate_title = {"axum": "Axum", "leptos": "Leptos", "rig": "Rig"}[crate]

    # Extract the verified API section
    api_pattern = rf"## {crate_title}.*?\n(.*?)(?=\n## |\Z)"
    api_match = re.search(api_pattern, text, re.DOTALL)
    verified = api_match.group(1).strip() if api_match else ""

    # Extract the hallucination list
    hallucination = ""
    does_not_exist = re.search(r"## DOES NOT EXIST.*?\n(.*)", text, re.DOTALL)
    if does_not_exist:
        hall_pattern = rf"### {crate_title}\n(.*?)(?=### |\Z)"
        hall_match = re.search(hall_pattern, does_not_exist.group(1), re.DOTALL)
        if hall_match:
            hallucination = hall_match.group(1).strip()

    return verified, hallucination


def load_hallucination_list(crate: str) -> str:
    """Legacy wrapper — returns just the hallucination list."""
    _, hallucinations = load_api_reference(crate)
    return hallucinations


# ── Judge prompt building ──────────────────────────────────────────────────


def get_content(entry: dict, role: str) -> str:
    for msg in entry.get("messages", []):
        if msg.get("role") == role:
            return msg.get("content", "")
    return ""


def build_judge_prompt(
    entries: list[dict],
    crate: str,
    verified_apis: str,
    hallucinations: str,
    multiturn: bool = False,
) -> str:
    """Build a judge prompt for a batch of entries."""
    entry_blocks = []
    for i, entry in enumerate(entries):
        if multiturn:
            # Include full conversation for multi-turn. Per-message limit must be high
            # enough that judges don't false-reject long assistant turns as "truncated".
            msgs = entry.get("messages", [])
            conv_parts = []
            for msg in msgs:
                role = msg.get("role", "?").upper()
                content = msg.get("content", "")[:5000]
                conv_parts.append(f"{role}: {content}")
            conversation = "\n".join(conv_parts)
            category = entry.get("category", "unknown")
            followup_cat = entry.get("followup_category", "unknown")
            entry_blocks.append(
                f"--- ENTRY {i} ---\nCATEGORY: {category}\n"
                f"FOLLOWUP TYPE: {followup_cat}\n{conversation}"
            )
        else:
            user = get_content(entry, "user")[:500]
            assistant = get_content(entry, "assistant")[:2500]
            category = entry.get("category", "unknown")
            entry_blocks.append(
                f"--- ENTRY {i} ---\nCATEGORY: {category}\nUSER: {user}\nASSISTANT: {assistant}"
            )

    entries_text = "\n\n".join(entry_blocks)
    num_criteria = 5 if multiturn else 4

    coherence_criterion = ""
    coherence_field = ""
    if multiturn:
        coherence_criterion = (
            "- coherence: Does the follow-up flow naturally? Does the response build on "
            "prior code rather than starting from scratch? Is the conversation realistic?\n"
        )
        coherence_field = '"coherence":N,'

    return f"""Score these {crate} training pairs on {num_criteria} criteria (1-10 each).

{entries_text}

VERIFIED {crate} APIs (these ARE real — do not penalize their use):
{verified_apis}

KNOWN FAKE APIs (score correctness=1 if any are used):
{hallucinations}

Score ranges:
- 9-10: Production-quality, teaches something useful
- 7-8: Good with minor issues
- 5-6: Functional but has gaps
- 3-4: Significant errors or hallucinated APIs
- 1-2: Canned template, echo-back, or completely off-topic

Criteria:
- correctness: Real, valid {crate} APIs? Check against VERIFIED list above. Code would compile?
- relevance: Response actually addresses the question asked? Not a generic template?
- completeness: Full working code with imports? No "// implementation here" placeholders?
- specificity: Uses {crate}-specific APIs, not generic Rust?
{coherence_criterion}
Return a JSON array with one object per entry, in order:
[{{"correctness":N,"relevance":N,"completeness":N,"specificity":N,{coherence_field}
"reject_reason":"reason or null"}}]"""


# ── Score parsing ──────────────────────────────────────────────────────────


def parse_judge_response(
    text: str, expected_count: int, multiturn: bool = False
) -> list[dict | None]:
    """Parse judge response into score dicts. Returns None for unparseable entries."""
    # Try to find a JSON array
    array_match = re.search(r"\[.*\]", text, re.DOTALL)
    if array_match:
        try:
            scores = json.loads(array_match.group())
            if isinstance(scores, list) and len(scores) == expected_count:
                return [_validate_scores(s, multiturn=multiturn) for s in scores]
        except json.JSONDecodeError:
            pass

    # Fallback: try to find individual JSON objects
    objects = re.findall(r"\{[^{}]+\}", text)
    results = []
    for obj_str in objects[:expected_count]:
        try:
            obj = json.loads(obj_str)
            results.append(_validate_scores(obj, multiturn=multiturn))
        except json.JSONDecodeError:
            results.append(None)

    # Pad with None if not enough
    while len(results) < expected_count:
        results.append(None)

    return results


def _validate_scores(scores: dict, multiturn: bool = False) -> dict | None:
    """Validate a score dict has all required fields with valid values."""
    if not isinstance(scores, dict):
        return None
    fields = MULTITURN_SCORE_FIELDS if multiturn else SCORE_FIELDS
    for f in fields:
        val = scores.get(f)
        if not isinstance(val, (int, float)) or val < 1 or val > 10:
            # coherence is optional for backwards compat when not in multiturn mode
            if f == "coherence" and not multiturn:
                continue
            return None
    return scores


def score_passes(scores: dict, threshold: float, multiturn: bool = False) -> tuple[bool, float]:
    """Check if scores pass the threshold. Returns (passed, average)."""
    fields = MULTITURN_SCORE_FIELDS if multiturn else SCORE_FIELDS
    present = [f for f in fields if f in scores]
    if not present:
        return False, 0.0
    avg = sum(scores[f] for f in present) / len(present)
    return avg >= threshold, avg


# ── Main operations ────────────────────────────────────────────────────────


def load_training_data(crate: str, base_dir: Path, multiturn: bool = False) -> list[dict]:
    """Load training data for a crate."""
    if multiturn:
        filepath = base_dir / "datasets" / crate / "processed" / "train_multiturn.jsonl"
    else:
        filepath = base_dir / "datasets" / crate / "processed" / "train.jsonl"
    if not filepath.exists():
        print(f"File not found: {filepath}")
        return []
    with open(filepath) as f:
        return [json.loads(line) for line in f if line.strip()]


def output_judge_prompts(
    entries: list[dict],
    crate: str,
    verified_apis: str,
    hallucinations: str,
    multiturn: bool = False,
) -> None:
    """Output judge prompts for Claude Code sub-agents."""
    batches = []
    for i in range(0, len(entries), ENTRIES_PER_JUDGE):
        batch = entries[i : i + ENTRIES_PER_JUDGE]
        batches.append(batch)

    mode = "multi-turn" if multiturn else "single-turn"
    print(
        f"Generated {len(batches)} judge prompts for {len(entries)} {mode} entries "
        f"({ENTRIES_PER_JUDGE} entries per prompt)\n"
    )

    for i, batch in enumerate(batches):
        prompt = build_judge_prompt(batch, crate, verified_apis, hallucinations, multiturn)
        entry_indices = list(range(i * ENTRIES_PER_JUDGE, i * ENTRIES_PER_JUDGE + len(batch)))
        print(f"=== JUDGE PROMPT {i} | entries {entry_indices} ===")
        print(prompt)
        print("=== END ===\n")


def score_from_results(
    entries: list[dict],
    results_dir: Path,
    crate: str,
    threshold: float,
    base_dir: Path,
    multiturn: bool = False,
) -> None:
    """Score entries from collected judge results and write output files."""
    # Load all result files
    result_files = sorted(results_dir.glob("*.jsonl")) + sorted(results_dir.glob("*.json"))
    if not result_files:
        print(f"No result files found in {results_dir}")
        return

    all_scores: list[dict | None] = []
    for rf in result_files:
        with open(rf) as f:
            text = f.read()
        batch_size = min(ENTRIES_PER_JUDGE, len(entries) - len(all_scores))
        parsed = parse_judge_response(text, batch_size, multiturn=multiturn)
        all_scores.extend(parsed)

    if len(all_scores) < len(entries):
        print(f"Warning: got {len(all_scores)} scores for {len(entries)} entries")

    # Process scores
    accepted = []
    rejected = []
    failed_parse = 0
    fields = MULTITURN_SCORE_FIELDS if multiturn else SCORE_FIELDS
    score_dist = {f: [] for f in fields}
    rejection_reasons: dict[str, int] = {}

    for i, entry in enumerate(entries):
        if i >= len(all_scores) or all_scores[i] is None:
            failed_parse += 1
            rejected.append({"entry": entry, "line": i + 1, "reason": "parse_failure"})
            continue

        scores = all_scores[i]
        passed, avg = score_passes(scores, threshold, multiturn=multiturn)

        for f in fields:
            if f in scores:
                score_dist[f].append(scores[f])

        entry_with_scores = {**entry, "_scores": scores, "_avg": round(avg, 2)}

        if passed:
            accepted.append(entry_with_scores)
        else:
            reason = scores.get("reject_reason") or f"avg={avg:.1f}<{threshold}"
            rejected.append(
                {
                    "entry": entry,
                    "line": i + 1,
                    "scores": scores,
                    "avg": round(avg, 2),
                    "reason": reason,
                }
            )
            cat = reason.split(":")[0] if ":" in reason else reason[:50]
            rejection_reasons[cat] = rejection_reasons.get(cat, 0) + 1

    # Write outputs
    output_dir = base_dir / "datasets" / crate / "processed"

    judged_path = output_dir / f"{crate}_judged.jsonl"
    with open(judged_path, "w") as f:
        for entry in accepted:
            f.write(json.dumps(entry) + "\n")
        for item in rejected:
            f.write(json.dumps({"_rejected": True, **item}) + "\n")

    accepted_path = output_dir / f"{crate}_accepted.jsonl"
    with open(accepted_path, "w") as f:
        for entry in accepted:
            # Strip internal score fields for clean output
            clean = {k: v for k, v in entry.items() if not k.startswith("_")}
            f.write(json.dumps(clean) + "\n")

    # Report
    report = {
        "crate": crate,
        "total": len(entries),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "failed_parse": failed_parse,
        "pass_rate": f"{len(accepted) / max(len(entries), 1) * 100:.1f}%",
        "threshold": threshold,
        "score_averages": {f: round(sum(v) / max(len(v), 1), 2) for f, v in score_dist.items()},
        "rejection_reasons": dict(sorted(rejection_reasons.items(), key=lambda x: -x[1])),
    }

    report_path = output_dir / "judging_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print("=" * 60)
    print(f"JUDGING REPORT — {crate.upper()}")
    print("=" * 60)
    print(f"Total entries:    {report['total']}")
    print(f"Accepted:         {report['accepted']} ({report['pass_rate']})")
    print(f"Rejected:         {report['rejected']}")
    print(f"Failed parse:     {report['failed_parse']}")
    print(f"Threshold:        {report['threshold']}")
    print("\nScore averages:")
    for f, avg in report["score_averages"].items():
        print(f"  {f}: {avg}")
    if report["rejection_reasons"]:
        print("\nTop rejection reasons:")
        for reason, count in list(report["rejection_reasons"].items())[:5]:
            print(f"  {reason}: {count}")
    print("\nOutputs:")
    print(f"  Judged:   {judged_path}")
    print(f"  Accepted: {accepted_path}")
    print(f"  Report:   {report_path}")


def main():
    parser = argparse.ArgumentParser(description="LLM-based training data judge")
    parser.add_argument("--crate", required=True, choices=["leptos", "axum", "rig"])
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD_DEFAULT,
        help=f"Rejection threshold (default {THRESHOLD_DEFAULT})",
    )
    parser.add_argument("--score", type=Path, help="Directory with judge result files to score")
    parser.add_argument(
        "--multiturn",
        action="store_true",
        help="Judge multi-turn conversations (adds coherence dimension)",
    )
    parser.add_argument(
        "--base-dir", type=Path, default=Path(__file__).resolve().parent.parent.parent
    )
    args = parser.parse_args()

    verified_apis, hallucinations = load_api_reference(args.crate)
    entries = load_training_data(args.crate, args.base_dir, multiturn=args.multiturn)

    if not entries:
        print("No entries to judge.")
        return

    mode = "multi-turn" if args.multiturn else "single-turn"
    print(f"Loaded {len(entries)} {args.crate} {mode} entries")
    print(f"Verified APIs: {len(verified_apis.splitlines())} lines")
    print(f"Hallucination list: {len(hallucinations.splitlines())} items\n")

    if args.score:
        score_from_results(
            entries,
            args.score,
            args.crate,
            args.threshold,
            args.base_dir,
            multiturn=args.multiturn,
        )
    else:
        output_judge_prompts(
            entries, args.crate, verified_apis, hallucinations, multiturn=args.multiturn
        )


if __name__ == "__main__":
    main()
