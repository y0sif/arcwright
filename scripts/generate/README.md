# Dataset Generation

Two methods are available for generating instruction-response pairs:

## Method 1: Claude Code (Primary, Free)

Use the Claude Code skill `/generate-dataset` which spawns sub-agents to generate pairs directly. No API costs.

```
# In Claude Code:
/generate-dataset leptos 50
/generate-dataset axum
/generate-dataset rig 100
```

This is the recommended approach. Claude Code handles batching, parallelism, and output formatting automatically.

## Method 2: API-based (Alternative, Paid)

For users who prefer programmatic generation or need to run at scale outside Claude Code:

```bash
# Set API key
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...

# Generate pairs
uv run python scripts/generate/oss_instruct.py --crate leptos --provider anthropic --limit 100
uv run python scripts/generate/oss_instruct.py --crate axum --provider openai
```

This calls the Claude or OpenAI API directly. You pay per token.

## Prerequisites

Both methods require collected and chunked data:

```bash
uv run python scripts/collect/clone_repos.py --crate leptos
uv run python scripts/collect/chunk_code.py --crate leptos
```
