# v3 Data Generation Guide

**Created**: 2026-04-08
**Status**: Pipeline validated, ready to scale

## Quick Start

```bash
# Generate 10 entries for a crate (uses filtered chunks + auto-eval)
uv run python scripts/generate/generate_batch.py --crate rig --batch 0 --start 0 --count 10

# Judge generated entries
uv run python scripts/evaluate/llm_judge.py --crate rig
```

Or use Claude Code with the `/generate-dataset` skill:
```
/generate-dataset rig 10
```

## Validated Pass Rates

| Crate  | Pass Rate | Chunk Filter | Pool Size |
|--------|-----------|--------------|-----------|
| Rig    | 88-100%   | `examples/` + `tool/` only | 820 chunks |
| Axum   | 80-90%    | `examples/` + user-facing src (no tests/macros/de) | 1,127 chunks |
| Leptos | ~95%      | No filter needed (v1 data is clean) | 6,376 chunks |

## Pipeline Architecture

```
Chunk Selection → Prompt Building → Haiku Sub-Agent → LLM Judge → Accept/Reject
                  (API ref injected)  (generates pair)   (4-dim score)
```

### Key Files

| File | Purpose |
|------|---------|
| `scripts/generate/generate_batch.py` | Builds prompts with API ref + hallucination blocklist |
| `scripts/generate/api_reference.md` | Verified APIs + "DOES NOT EXIST" hallucination list |
| `scripts/evaluate/llm_judge.py` | 4-dimension scoring (correctness, relevance, completeness, specificity) |
| `scripts/evaluate/quality_filter.py` | Dedup + length checks (run after generation) |
| `.claude/skills/generate-dataset.md` | Claude Code skill for the full pipeline |

### Prompt Design (what makes it work)

1. **"INSPIRED BY" framing** — Haiku focuses on the crate pattern, not the specific function name
2. **Verified API list included** — every prompt has the full API reference for the crate
3. **Hallucination blocklist** — known fake APIs listed as "DOES NOT EXIST"
4. **Hard rules** — "MUST use at least one verified API", "no placeholders", "must differ from input"
5. **Category-specific instructions** — each category (code_gen, explanation, bug, test, refactor, api_usage) has targeted guidance

### Judge Design (what catches bad entries)

- **4 dimensions**: correctness (real APIs?), relevance (addresses question?), completeness (full code?), specificity (crate-specific?)
- **Threshold**: avg < 7.0 = rejected
- **Verified API list included in judge prompt** — prevents false rejections of real APIs
- **Assistant content limit**: 2500 chars (increased from 1000 after false "truncated" rejections)

## Chunk Filtering Rules

### Rig — Only use these source paths:
- `examples/` — user-facing examples with real API usage
- `src/tool/` — Tool trait implementations
- `src/completion/request.rs` — completion request types

**Exclude**: `src/providers/*/` internals, `src/pipeline/`, `src/http_client/`, `src/model/`, `src/client/`
**Why**: Haiku hallucates internal types (ProviderRequest, ModelListingError, GenericEventSource, etc.)

### Axum — Only use these source paths:
- `examples/` — example applications
- `axum/src/routing/` — Router, route handlers
- `axum/src/extract/` — Path, Query, Json, State, etc.
- `axum/src/middleware/` — from_fn, Next
- `axum/src/response/` — IntoResponse, Html, Redirect
- `axum/src/json.rs`, `axum/src/form.rs` — body extractors
- `axum-extra/src/extract/`, `axum-extra/src/response/`, `axum-extra/src/routing/`

**Exclude**: `test_helpers/`, `tests/`, `**/de.rs`, `**/de/`, `strip_prefix.rs`, `boxed.rs`, `axum-macros/`
**Why**: Internal test/deserializer/macro code produces generic Rust, not axum-specific training data

## Scaling Plan

**Target**: ~800 entries per crate

| Crate  | Current | Needed | Chunks to Process (at pass rate) |
|--------|---------|--------|----------------------------------|
| Leptos | 2,034   | 0      | Already at target |
| Axum   | ~71     | ~730   | ~910 chunks (at 80%) |
| Rig    | ~20     | ~780   | ~890 chunks (at 88%) |

**Process**: Generate in batches of 10, auto-eval each batch, accumulate accepted entries.
Each batch takes ~2 minutes (generate + judge). ~90 batches per crate = ~3 hours of sub-agent time.

## Iteration History

| Round | Change | Axum | Rig |
|-------|--------|------|-----|
| v1 original | No API ref, verbose prompts | 23% | 15% |
| v3 pilot | Added API ref injection | 70% | 60% |
| v3 improved | "Must use verified APIs" rule | 90% | 50% |
| v3 filtered | Rig: examples/tool chunks only | 90% | 88% |
| v3 validated | "INSPIRED BY" framing | 80-90% | 88-100% |

## Common Failure Modes (and how they're handled)

1. **Hallucinated APIs** → Caught by hallucination blocklist in prompt + judge's correctness score
2. **Generic Rust code** → "Must use at least one verified API" rule + judge's specificity score
3. **Echo-back** → "Must differ from input code" rule
4. **Placeholders** → "No placeholders" rule + judge's completeness score
5. **Question-answer mismatch** → "INSPIRED BY" framing + judge's relevance score
6. **Internal chunk confusion** → Chunk filtering (exclude provider internals, tests, macros)
